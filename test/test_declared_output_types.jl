using ReactiveKernels
using ReactiveKernels: prepare, plate, scan, code_expr
using InteractiveUtils: code_typed
using LinearAlgebra: dot
using LogExpFunctions: logsumexp
using Statistics: mean
using Test

# Regression for snag `embedded-prepare-612e5944`: a prepared child called from
# a lazy arm of a parent recipe re-enters RK's generic call operators while they
# are already on the inference stack; Julia's recursion heuristic widens the
# re-entered signatures and the child's `Vector{Float64}` reaches the parent as
# an abstract `Vector`, so every consumer -- an embedded plate's per-cell call
# above all -- dispatches dynamically (2.4x read time, 3x bytes on the ShinyRK
# simulation graph). The native lowering now emits every annotated recipe
# output as a typed local, which restores the authored contract at the
# assignment and keeps the value inferable downstream.

const _DOT_RGF = ReactiveKernels.RuntimeGeneratedFunctions

@kernel _dot_child_scan(xs::Vector{Float64}, scale::Float64) = begin
    weights::Vector{Float64} = scan(xs; init = 0.0) do carry, x
        next = carry + scale * x
        (next, next)
    end
    return weights
end
const _DOT_CHILD = prepare(_dot_child_scan)

@kernel _dot_cell_plate(idx, units, weights) = begin
    values::Vector{Float64} = plate(idx) do i
        sum((units[max(i - j, 1)] * weights[j] for j in eachindex(weights)); init = 0.0)
    end
    return values
end
const _DOT_CELL = prepare(_dot_cell_plate)

@kernel _dot_parent(xs::Vector{Float64}, scale::Float64, idx, units, n::Int) = begin
    weights::Vector{Float64} = if n == 0
        Float64[]
    else
        _DOT_CHILD(xs, scale)
    end
    values = _DOT_CELL(idx, units, weights)
    total::Float64 = sum(values)
    return total
end

# A kernel with a plate is prepared as a native/tensorized pair, so its native
# body is host-only and may declare.
@kernel _dot_convert(n::Int, xs::Vector{Float64}, w::AbstractVector{Float64}) = begin
    y::Vector{Float64} = fill(n, 3)
    z::Float64 = 2 * n
    scaled::Vector{Float64} = plate(xs) do x
        x * z + w[1]
    end
    return (y, z, scaled)
end

# A plain kernel preserves explicitly authored local declarations too.
@kernel _dot_plain(n::Int, xs::Vector{Float64}) = begin
    y::Vector{Float64} = xs .* n
    return y
end

@kernel _dot_batched(position::Float64, xs::Vector{Float64}, n::Int) = begin
    weights::Vector{Float64} = if n == 0
        Float64[]
    else
        _DOT_CHILD(xs, position)
    end
    total::Float64 = sum(weights)
    return total
end

function _dot_native(k)
    f = k.f isa ReactiveKernels._ArrayFunction ? k.f.native : k.f
    f isa ReactiveKernels._PrecompileWarmFunction ? f.f : f
end
# `code_typed` (not `return_types`) reaches through the generated RGF entry.
_dot_return_type(k, argtypes...) = last(only(code_typed(
    _DOT_RGF.generated_callfunc,
    Tuple{typeof(_dot_native(k)), typeof(k.constants), typeof(k.callables), argtypes...})))
_dot_declarations(ast::Expr) = [s.args[1] for s in ast.args[2].args
                                if s isa Expr && s.head === :local]
# The emitted declaration carries the type OBJECT, not a `curly` expression.
_dot_decl(name::Symbol, T) = Expr(:(::), name, T)

@testset "declared output types are typed locals of the native product" begin
    xs = collect(1.0:14.0)
    idx = collect(1:2048)
    units = collect(range(0.0, 1.0; length = 2100))
    scale = 0.5
    p = prepare(_dot_parent; have = (:xs, :scale, :idx, :units, :n), want = :total,
                bound = (; idx, units))
    declarations = _dot_declarations(code_expr(p))
    @test _dot_decl(:weights, Vector{Float64}) in declarations
    @test _dot_decl(:total, Float64) in declarations
    # The prepared child's result stays concretely typed across the lazy arm, so
    # the parent infers exactly and the embedded plate loop dispatches statically.
    @test _dot_return_type(p, Vector{Float64}, Float64, Int) === Float64
    # The lazy branch runs inline in the body, so the table holds no entry for
    # it; its metadata on the plan is the branch over the same arguments.
    # `code_typed` includes the callable type when checking a generated method;
    # `return_types` omits it on Julia 1.10 and rejects this concrete signature.
    branch = only(r.op.f for r in p.lowered_recipes
                  if r.op isa ReactiveKernels._KernelSourceOp && r.op.f isa ReactiveKernels._KernelBranch)
    @test last(only(code_typed(branch, (Int, Vector{Float64}, Float64)))) === Vector{Float64}
    # Value parity with the typed-HAVE cut, and the empty arm.
    q = prepare(_dot_parent; have = (:weights, :idx, :units), want = :total,
                bound = (; idx, units))
    w = _DOT_CHILD(xs, scale)
    @test p(xs, scale, 14) == q(w)
    @test p(xs, scale, 0) == 0.0
    # The nested read allocates like the typed cut, not like a boxed per-cell loop
    # (measured before the fix: 908 KB against 131 KB at this size).
    p(xs, scale, 14); q(w)
    nested = @allocated p(xs, scale, 14)
    control = @allocated q(w)
    @test nested <= control + 4096
end

@testset "declared types convert at the assignment in kernels that own array regions" begin
    k = prepare(_dot_convert)
    y, z, scaled = k(2, [1.0, 2.0], [0.5])
    @test y isa Vector{Float64} && y == [2.0, 2.0, 2.0]
    @test z isa Float64 && z === 4.0
    @test scaled == [4.5, 8.5]
    p = plan(_dot_convert; have = (:n, :xs, :w), want = (:y, :z, :scaled))
    # `inline_embedded = true` is the product `prepare` compiles.
    native, _, _ = lower_with_ops(p; inline_embedded = true)
    @test Set(_dot_declarations(native)) == Set([
        _dot_decl(:y, Vector{Float64}), _dot_decl(:z, Float64),
        _dot_decl(:scaled, Vector{Float64})])
    @test Set(_dot_declarations(code_expr(k))) == Set(_dot_declarations(native))
    # Explicit locals convert consistently in a plain kernel too.
    plain = prepare(_dot_plain)
    @test _dot_decl(:y, Vector{Float64}) in _dot_declarations(code_expr(plain))
    @test plain(2, [1.0, 2.0]) == [2.0, 4.0]
    # A bound constant never declares, so a deliberately bound view stays a view.
    shifts = [0.5, 1.5, 2.5]
    bound = prepare(_dot_convert; have = (:n, :xs, :w), want = (:y, :z, :scaled),
                    bound = (; w = view(shifts, 2:3)))
    @test !(_dot_decl(:w, Vector{Float64}) in _dot_declarations(code_expr(bound)))
    @test any(value -> value isa SubArray, bound.constants)
    @test bound(2, [1.0, 2.0])[3] == [5.5, 9.5]
end

@testset "declared output types hold in position batching" begin
    batch = vectorize(_dot_batched; batched = :position, want = :total)
    positions = [0.5, 1.0, 2.0]
    xs = collect(1.0:5.0)
    @test batch(positions, xs, 5) == [sum(_DOT_CHILD(xs, s)) for s in positions]
    # The per-position body is spliced with renamed locals (`##embedded_weights#N`).
    @test any(_dot_declarations(code_expr(batch))) do declaration
        name, T = declaration.args
        T === Vector{Float64} &&
            (name === :weights || occursin(r"^##embedded_weights#\d+$", String(name)))
    end
end

# A reduction of a plate's array reads the cells its typed local converted, so
# it is not folded in the plate's loop over the cells' own type.
@kernel _dot_cells(n::Vector{Int}, w::Vector{Float64}) = begin
    cells::Vector{Float64} = plate(n) do ni
        2 * ni
    end
    total = sum(cells)
    average = mean(cells)
    weighted = dot(w, cells)
    largest = logsumexp(cells)
    return total
end
@kernel _dot_exact_cells(x::Vector{Float64}) = begin
    cells::Vector{Int} = plate(x) do xi
        2 * xi
    end
    total = sum(cells)
    return total
end
@kernel _dot_branch_cells(n::Vector{Int}, flag::Vector{Bool}) = begin
    cells::Vector{Float64} = plate(n, flag) do ni, f
        f ? 2 * ni : ni
    end
    total = sum(cells)
    return total
end
# The declaration changes nothing here, so the loop keeps the running sum.
@kernel _dot_same_cells(x::Vector{Float64}) = begin
    cells::Vector{Float64} = plate(x) do xi
        2 * xi
    end
    total = sum(cells)
    return total
end

@testset "a reduction reads the cells its plate's typed local converted" begin
    n, w = fill(2^61, 3), [1.0, 2.0, 3.0]
    @testset "$want" for (want, expected) in (:total => 3 * 2.0^62, :average => 2.0^62,
            :weighted => 6 * 2.0^62, :largest => 2.0^62,
            (:total, :average) => (3 * 2.0^62, 2.0^62))
        @test prepare(_dot_cells; want)(n, w) === expected
    end
    @test prepare(_dot_exact_cells)([1.0, 2.5]) === 7
    @test_throws InexactError prepare(_dot_exact_cells)([1.25])
    flag = [true, false, true]
    @test prepare(_dot_branch_cells)(n, flag) === 2.0^62 + 2.0^61 + 2.0^62
    @test prepare(_dot_branch_cells; bound = (; flag))(n) === 2.0^62 + 2.0^61 + 2.0^62
    same = prepare(_dot_same_cells)
    x = randn(1000)
    @test same(x) ≈ 2 * sum(x)
    @test (@allocated same(x)) < sizeof(x)
end

# The typed local holds its plate's or scan's array while the loop fills it, so
# the array has the declared element type from the start. One of the cells' own
# type would be converted before any cell is written: `Int` of leftover memory,
# an `InexactError` at random. Every loop that fills such an array is listed.
@kernel _dot_filled_plate(x::Vector{Float64}) = begin
    cells::Vector{Int} = plate(x) do xi
        2 * xi
    end
    return cells
end
@kernel _dot_filled_untyped(x) = begin
    cells::Vector{Int} = plate(x) do xi
        2 * xi
    end
    total = sum(cells)
    return (cells, total)
end
@kernel _dot_filled_scan(x::Vector{Float64}) = begin
    states::Vector{Int} = scan(x; init = 0.0) do carry, xi
        (carry + xi, carry + xi)
    end
    return states
end
@kernel _dot_filled_seeded(x::Vector{Float64}) = begin
    states::Vector{Int} = scan(x; init = 0.0, include_init = true) do carry, xi
        (carry + xi, carry + xi)
    end
    return states
end
@kernel _dot_filled_columns(x::Vector{Float64}) = begin
    rows = scan(x; init = 0.0) do carry, xi
        (carry + xi, (; state = carry + xi, twice = 2 * xi))
    end
    states::Vector{Int} = plate(rows) do row
        row.state
    end
    doubled::Vector{Int} = plate(rows) do row
        row.twice
    end
    return (states, doubled)
end
@kernel _dot_filled_consumer(x::Vector{Float64}) = begin
    states = scan(x; init = 0.0) do carry, xi
        (carry + xi, carry + xi)
    end
    cells::Vector{Int} = plate(states) do s
        2 * s
    end
    total = sum(cells)
    return (cells, total)
end
@kernel _dot_filled_strips(x::Vector{Float64}) = begin
    amounts::Vector{Int} = plate(x) do xi
        2 * xi
    end
    states::Vector{Int} = scan(amounts; init = 0.0) do carry, a
        (carry + a, carry + a)
    end
    return (amounts, states)
end

# Leave memory of the arrays' size filled with a value no `Int` holds.
_dot_dirty(n) = foreach(_ -> fill!(Vector{Float64}(undef, n), 0.3), 1:64)

@testset "a typed local's array is filled in the declared element type" begin
    x = [1.0, 2.0]
    @testset "$name" for (name, k, expected) in (
            ("plate", _dot_filled_plate, [2, 4]),
            ("plate of undeclared inputs", _dot_filled_untyped, ([2, 4], 6)),
            ("scan", _dot_filled_scan, [1, 3]),
            ("scan with its seed", _dot_filled_seeded, [0, 1, 3]),
            ("scan columns", _dot_filled_columns, ([1, 3], [2, 4])),
            ("plate fused with its scan", _dot_filled_consumer, ([2, 6], 8)),
            ("scan fed by a plate", _dot_filled_strips, ([2, 4], [2, 6])))
        f = prepare(k)
        @test all(1:50) do _
            _dot_dirty(2)
            _dot_dirty(3)
            isequal(f(x), expected)
        end
        result = f(x)
        arrays = result isa Tuple ? filter(v -> v isa AbstractArray, result) : (result,)
        @test all(v -> v isa Vector{Int}, arrays)
        # An entry the declared type cannot hold still raises.
        @test_throws InexactError f([0.3, 1.0])
    end
end

# A typed local is assigned the finished value, never the array that is still
# being filled: the steps of a `history =` scan read what they wrote, and a
# plate without axes returns its cell.
@kernel _dot_history(xs::Vector{Float64}) = begin
    ys::Vector{Float32} = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
        next = x + sum(earlier)
        (next, next)
    end
    return ys
end
function _dot_history_julia(xs)
    ys = zeros(length(xs))
    for i in eachindex(xs)
        ys[i] = xs[i] + sum(ys)
    end
    convert(Vector{Float32}, ys)
end
@kernel _dot_history_fill(xs::Vector{Float64}) = begin
    ys::Vector{Int} = scan(xs; init = 0.0, history = 0.5) do carry, x, earlier
        (x, x)
    end
    return ys
end
@kernel _dot_history_same(xs::Vector{Float64}) = begin
    ys::Vector{Float64} = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
        next = x + sum(earlier)
        (next, next)
    end
    return ys
end
@kernel _dot_history_undeclared(xs::Vector{Float64}) = begin
    ys = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
        next = x + sum(earlier)
        (next, next)
    end
    return ys
end
@kernel _dot_lone_cell(a::Vector{Float64}) = begin
    y::Vector{Float64} = plate(Ref(a)) do v
        2.0 .* v
    end
    return y
end

@testset "a typed local is assigned the finished value" begin
    xs = [0.1, 0.2, 0.3, 0.7, 1.1]
    whole = [1.0, 2.0, 3.0]
    @testset "$name" for (name, k, port, x, expected) in (
            ("history read back", _dot_history, :xs, xs, _dot_history_julia(xs)),
            ("history of another type", _dot_history_fill, :xs, whole, [1, 2, 3]),
            ("empty history", _dot_history_fill, :xs, Float64[], Int[]),
            ("plate without axes", _dot_lone_cell, :a, whole, [2.0, 4.0, 6.0]))
        result = prepare(k)(x)
        @test result == expected && typeof(result) === typeof(expected)
        isempty(x) && continue
        borrowed = ReactiveKernels.prepare_nonallocating(k, x)
        @test borrowed(x) == expected
        @test borrowed(x) == expected
        batch = ReactiveKernels.prepare_batched(k; batched = port)
        @test batch([x 2x]) == [expected prepare(k)(2x)]
    end
    # A local of the buffer's own type costs no copy.
    same, undeclared = prepare(_dot_history_same), prepare(_dot_history_undeclared)
    same(xs); undeclared(xs)
    @test (@allocated same(xs)) == (@allocated undeclared(xs))
    @test_throws InexactError prepare(_dot_history_fill)([0.3])
end
