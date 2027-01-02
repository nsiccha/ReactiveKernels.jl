using ReactiveKernels
using MutatingFunctions
using ReactiveKernels: LogExpFunctions
using LinearAlgebra: I
using Logging
using Test

function kernel_allocations(k, x)
    k(x)
    @allocated k(x)
end
# A local varargs closure boxes its argument tuple on Julia 1.10 (16 B for a
# matrix and a number), so two-argument kernels are measured through this.
function kernel_allocations(k, x, y)
    k(x, y)
    @allocated k(x, y)
end
function kernel_allocations(k, x, y, z)
    k(x, y, z)
    @allocated k(x, y, z)
end
function kernel_allocations(k, x, y, z, w)
    k(x, y, z, w)
    @allocated k(x, y, z, w)
end

include(joinpath(@__DIR__, "fixtures", "nonallocating_called_ops.jl"))

module TracedStepsFixture
using ReactiveKernels
@traceable function centered_squares(x, w)
    n, total = length(x), sum(x)
    c = x .- total / n
    c .* c .* w
end
const SPEC = @kernel traced_steps(x::Vector{Float64}, w::Float64) = begin
    y::Vector{Float64} = centered_squares(x, w)
    out::Float64 = sum(y)
end
@traceable column_stats(A) = (sum(A; dims = 1), all(isfinite, A))
const COLUMN_TOTAL = @kernel column_total(A::Matrix{Float64}, columns::Vector{Int}) = begin
    cells = plate(columns) do j
        stats = column_stats(A)
        stats[2] ? stats[1][j] : 0.0
    end
    total::Float64 = sum(cells)
end
end

# An argument check (`... ? s : throw(...)`) feeding a traced helper whose
# arms build arrays, read by every cell of a plate.
module ThrowGuardFixture
using ReactiveKernels
@traceable scaled_logs(s, n) = n == 0 ? float.(s) : log.(s)
const SPEC = @kernel throw_guard(x::Vector{Float64}, s::Vector{Float64}) = begin
    checked = length(s) == 2 ? s : throw(DimensionMismatch("two scales"))
    logs = scaled_logs(checked, length(x))
    cells = plate(1:length(x)) do i
        -logs[1 + i % 2] - x[i] / checked[1 + i % 2]
    end
    total::Float64 = sum(cells)
end
end

# The same shape over untyped HAVE ports: preparation cannot type the traced
# helper's step, so its slot is a `Ref{Any}`.
module UntypedTracedFixture
using ReactiveKernels
@traceable logs_of(x) = log.(x)
const SPEC = @kernel untyped_logs(x, w) = begin
    y = logs_of(x)
    cells = plate(1:length(y)) do i
        y[i] * w - x[i]
    end
    total::Float64 = sum(cells)
end
end

# Concretely typed arguments and result, and a call inside dispatched at run
# time: code only the `:all` audit enters.
module BoxedHelperFixture
using ReactiveKernels
@noinline function boxed_scale(v::Vector{Float64})
    r = Ref{Any}(v[1])
    return (r[] * 2.0)::Float64
end
const SPEC = @kernel boxed(x::Vector{Float64}) = begin
    total::Float64 = boxed_scale(x) + sum(x)
end
end

# Types used as values inside dotted calls whose results are buffered: a type
# argument (`floatmin(Float64)`, as DistributionKernels' Dirichlet log density
# reads it) and a type callee (`Float64.(...)`, as a contrast matrix is built).
module TypeValueFixture
using ReactiveKernels
const SPEC = @kernel type_values(x::Vector{Float64}, c::Matrix{Int},
                                 r::Vector{Int}) = begin
    lp::Float64 = sum((x .- 1) .* log.(max.(x, floatmin(Float64))))
    A::Matrix{Float64} = Float64.(c .>= r) .- Float64.(c .== (r .- 1)) .* Float64.(c)
    s::Vector{Float64} = A * x
    total::Float64 = lp + sum(s)
end
end

# A plate whose rows index two arrays ahead of shared work (`log(sigma)`): both
# may throw, so the program runs the first cell's reads and `a .+ b` once ahead
# of its loop. `1.0 * loc` keeps the reads as inlined statements, whose row is
# an expression and not a name.
module PlateHeadFixture
using ReactiveKernels
const SPEC = @kernel plate_head(mu::Vector{Float64}, field::Vector{Float64}, sigma::Float64,
                                rows::Vector{Int}, cols::Vector{Int},
                                y::Vector{Float64}) = begin
    cells = plate(rows, cols, y) do s, j, v
        a = mu[s]
        b = field[j]
        loc = a .+ b
        m = 1.0 * loc
        ls = log(sigma)
        -ls - 0.5 * ((v - m) / sigma)^2
    end
    total::Float64 = sum(cells)
end
end

# A scan whose integer seed the step turns into floats, so the native lowering
# runs its first step outside the loop (`_scan_unpeeled`). That peeled step's
# dotted call reads the scan's carry and sequence element, locals of the
# program rather than values of the plan.
module ScanPeelFixture
using ReactiveKernels
const SPEC = @kernel scan_peel(x::Vector{Float64}, m::Matrix{Float64},
                               s::Vector{Int}) = begin
    outs::Vector{Float64} = scan(eachrow(m); init = s) do carry, row
        shifted = carry .+ row .* x
        (shifted, sum(shifted))
    end
    total::Float64 = sum(outs)
end
end

# A forward recursion in log space, the shape of a hidden Markov model's
# filter: each step reads the previous carry through a dotted call, reduces the
# columns of a matrix with `logsumexp(...; dims = 1)`, and emits a number.
# `PEELED` seeds it with integers, so its first step runs before the loop.
# `ROWS` emits each step's array, which the scan keeps, and `SHIFT` carries
# the previous step's array beside the new one.
module ScanStepsFixture
using ReactiveKernels
using ReactiveKernels: LogExpFunctions
const logsumexp = LogExpFunctions.logsumexp
const SPEC = @kernel scan_steps(logtheta::Matrix{Float64}, w::Vector{Float64},
                                xs::Vector{Float64}, g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        emit = w .* x .- 0.5 .* x .* x
        transitioned = carry .+ x .* logtheta
        next = vec(logsumexp(transitioned; dims = 1)) .+ emit
        (next, logsumexp(next))
    end
    total::Float64 = sum(outs)
end
const PEELED = @kernel scan_steps_peeled(logtheta::Matrix{Float64}, w::Vector{Float64},
                                         xs::Vector{Float64}, g0::Vector{Int}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        emit = w .* x .- 0.5 .* x .* x
        transitioned = carry .+ x .* logtheta
        next = vec(logsumexp(transitioned; dims = 1)) .+ emit
        (next, logsumexp(next))
    end
    total::Float64 = sum(outs)
end
const ROWS = @kernel scan_rows(w::Vector{Float64}, xs::Vector{Float64},
                               g0::Vector{Float64}) = begin
    rows = scan(xs; init = g0) do carry, x
        next = 0.5 .* carry .+ w .* x
        (next, next .* 2.0)
    end
    total::Float64 = sum(sum, rows)
end
const SHIFT = @kernel scan_shift(w::Vector{Float64}, xs::Vector{Float64},
                                 g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = (; a = g0, b = g0)) do carry, x
        c = 0.5 .* carry.a .+ 0.25 .* carry.b .+ w .* x
        ((; a = carry.b, b = c), sum(c))
    end
    total::Float64 = sum(outs)
end
end

# A scan whose step builds its next state with a plate that reads the previous
# one: a register of numbers in which one entry takes a new value and the
# others are kept. `HISTORY` also reads the scan's `history =` buffer, and its
# first step runs before the loop. `ROWS` collects each step's plate array,
# and in `HELD` the plate's cells are arrays, one of them the carry itself.
# `LAGGED` and `GROWING` also weigh earlier outputs with a generator's `sum`
# inside a product, which lowers to a loop inside the step's statement: over a
# fixed number of lags, and over `1:min(length(w), L + t - 1)`, as a renewal
# sums its generation interval.
module ScanPlateStepsFixture
using ReactiveKernels
const REGISTER = @kernel scan_plate_register(x::Vector{Float64}, start::Vector{Float64}) = begin
    width = length(start)
    outs::Vector{Float64} = scan(eachindex(x); init = start) do regs, t
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] + x[t]
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, outs)
end
const HISTORY = @kernel scan_plate_history(x::Vector{Float64}, start::Vector{Float64},
                                           seed::Vector{Float64}) = begin
    width = length(start)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] + x[t] + 0.15 * earlier[t]
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
const ROWS = @kernel scan_plate_rows(x::Vector{Float64}, start::Vector{Float64}) = begin
    rows = scan(eachindex(x); init = start) do regs, t
        next_regs = plate(eachindex(regs)) do j
            0.5 * regs[j] + x[t]
        end
        (next_regs, next_regs)
    end
    total::Float64 = sum(sum, rows)
end
const HELD = @kernel scan_plate_held(x::Vector{Float64}, start::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(eachindex(x); init = start) do regs, t
        pair = plate(1:2) do j
            j == 1 ? regs : 0.5 .* regs
        end
        next = 0.5 .* pair[1] .+ pair[2] .+ x[t]
        (next, sum(next))
    end
    total::Float64 = sum(outs)
end
const LAGGED = @kernel scan_plate_lagged(x::Vector{Float64}, start::Vector{Float64},
                                         w::Vector{Float64}, seed::Vector{Float64}) = begin
    width = length(start)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] +
            x[t] * sum(w[s] * earlier[t + s - 1] for s in eachindex(w); init = 0.0)
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
const GROWING = @kernel scan_plate_growing(x::Vector{Float64}, start::Vector{Float64},
                                           w::Vector{Float64}, seed::Vector{Float64}) = begin
    width = length(start)
    L = length(seed)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] +
            x[t] * sum(w[s] * earlier[L + t - s] for s in 1:min(length(w), L + t - 1); init = 0.0)
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
end

# Dotted literal powers, which Julia lowers to `literal_pow(^, x, Val(k))`:
# at the top level, through the stable rewrite of `exp(x)^k`, and in a scan's
# steps (the carry contracts, so every length stays finite).
module LiteralPowerFixture
using ReactiveKernels
using LinearAlgebra
const SQUARE = @kernel literal_power_square(x) = begin
    y = x .^ 2
end
function structured_matrices()
    d = [2.0, -4.0, 3.0]
    m = [1.0 2.0 3.0; -2.0 -3.0 2.0; 7.0 -8.0 4.0]
    (Diagonal(d), UpperTriangular(m), LowerTriangular(m),
     UnitUpperTriangular(m), UnitLowerTriangular(m),
     Bidiagonal(d, d[1:2], :U), Bidiagonal(d, d[2:3], :L),
     Tridiagonal(d[1:2], d, d[2:3]), SymTridiagonal(d, d[1:2]))
end
const TOP = @kernel literal_power_top(x::Vector{Float64}, w::Vector{Float64}) = begin
    e = w .* x .- 0.5 .* x .^ 2 .+ x .^ -1
    total::Float64 = sum(e)
end
const EXP = @kernel literal_power_exp(x::Vector{Float64}) = begin
    e = exp.(x) .^ -2
    total::Float64 = sum(e)
end
const EXP_STABLE = @kernel literal_power_exp_stable(x::Vector{Float64}) = begin
    e = exp.(-2 .* x)
    total::Float64 = sum(e)
end
const SCAN = @kernel literal_power_scan(w::Vector{Float64}, xs::Vector{Float64},
                                        g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        next = 0.5 .* carry .+ w .* x .- 0.01 .* carry .^ 3
        (next, sum(next .^ 2))
    end
    total::Float64 = sum(outs)
end
end

# A traced helper returning a tuple of arrays, destructured by another one,
# whose pieces are a running sum along rows of a `hcat`, a column read with
# `end`, and a broadcast.
module TracedTupleFixture
using ReactiveKernels
@traceable function running_parts(U)
    z = 1.0 ./ (1.0 .+ exp.(-U))
    lr = cumsum(hcat(0.0 .* U[:, 1:1], log1p.(-z)); dims = 2)
    return z, lr
end
@traceable function tail_terms(U)
    z, lr = running_parts(U)
    sum(lr[:, 1:(end - 1)] .+ log.(z)) + sum(lr[:, begin])
end
@traceable mixed_slices(U, k) = sum(U[:, k]) + sum(U[k, 2:end])
const MIXED = @kernel mixed(U::Matrix{Float64}, k::Int) = begin
    total::Float64 = mixed_slices(U, k)
end
@traceable function first_part(U)
    z, _ = running_parts(U)
    exp.(z)
end
const SPEC = @kernel tuple_steps(U::Matrix{Float64}) = begin
    out::Float64 = tail_terms(U)
    head::Matrix{Float64} = first_part(U)
    total::Float64 = out + sum(head)
end
const ROWS = @kernel transposed(B::Matrix{Float64}, v::Vector{Float64}) = begin
    T::Matrix{Float64} = permutedims(B)
    H::Matrix{Float64} = hcat(v, 2.0 .* v, B[:, 1:1])
    out::Float64 = sum(T .* T) + sum(H)
end
# A vector's `permutedims` is the vector itself as one row (Base reshapes
# it, sharing its memory), so it must keep no buffer of its own.
const ROW = @kernel row_of(v::Vector{Float64}) = begin
    r::Matrix{Float64} = permutedims(v)
    out::Float64 = sum(r .* r) + sum(r)
end
end

# A traced helper whose trailing Vararg formal is the tuple of its arguments.
module TracedVarargFixture
using ReactiveKernels
@traceable function centered_parts(w, parts::Vararg{Any,N}) where {N}
    c = first(parts) .- last(parts)
    c .* c .* w
end
const SPEC = @kernel traced_vararg(x::Vector{Float64}, y::Vector{Float64},
                                   w::Float64) = begin
    d::Vector{Float64} = centered_parts(w, x, y)
    out::Float64 = sum(d)
end
end

module TracedDispatchFixture
using ReactiveKernels
@traceable scaled(x, s) = x .* s
scaled(x::Vector{Float64}, s::Float64) = x .* (2 * s)
const SPEC = @kernel traced_dispatch(x::Vector{Float64}, s::Float64) = begin
    y::Vector{Float64} = scaled(x, s)
    out::Float64 = sum(y)
end
end

# Fused captured sources resolve their free symbols in the authoring module.
# This module deliberately shadows `vcat`; a name-based Base.vcat rewrite would
# silently change semantics, so parity here pins exact-binding resolution.
module ShadowedVcatFixture
using ReactiveKernels
using MutatingFunctions
const vcat = (args...) -> Base.vcat(Base.reverse(args)...)
const SPEC = @kernel shadowed(a::Vector{Float64}, b::Vector{Float64}) = begin
    stacked = vcat(a, b)
    total::Float64 = sum(stacked)
end
function check_parity()
    ordinary = prepare(SPEC; have = (:a, :b), want = :total)
    k = prepare_nonallocating(SPEC; have = (:a, :b), want = :total)
    a, b = [1.0, 2.0], [10.0, 20.0, 30.0]
    ordinary(a, b) == k(a, b) == sum(Base.vcat(b, a))
end
end # module ShadowedVcatFixture

# A captured source reading a non-const global cannot be decomposed soundly
# (the binding may change between preparation and call); the whole-recipe
# fallback keeps the original closure semantics.
module NonConstGlobalFixture
using ReactiveKernels
using MutatingFunctions
scale = 2.0
const SPEC = @kernel scaled(x::Vector{Float64}) = begin
    grown = scale .* x
    total::Float64 = sum(grown)
end
function check_parity()
    ordinary = prepare(SPEC; have = (:x,), want = :total)
    k = prepare_nonallocating(SPEC; have = (:x,), want = :total)
    x = [1.0, 2.0, 3.0]
    first = ordinary(x) == k(x) == 2.0 * sum(x)
    global scale = 3.0
    second = ordinary(x) == k(x) == 3.0 * sum(x)
    global scale = 2.0
    first && second
end
end # module NonConstGlobalFixture

# Module-qualified callees resolve through the same const-binding rule as
# bare names; this fixture gives the tests a foreign module to path through.
module QualifiedCalleeFixture
export logistic, double
logistic(x) = 1 / (1 + exp(-x))
double(x) = 2 .* x
end

# Calls through a port. A port declared with a singleton function type holds
# that one function, so its call keeps the slot its by-name call keeps.
module PortCalleeFixture
using ReactiveKernels
using MutatingFunctions
select_exp(x, keep) = [keep[i] == 1 ? exp(x[i]) : 0.0 for i in eachindex(x)]
function MutatingFunctions.apply!!(cache::Vector{Float64}, ::typeof(select_exp),
                                   x::Vector{Float64}, keep::Vector{Int})
    length(cache) == length(x) || resize!(cache, length(x))
    for i in eachindex(x)
        cache[i] = keep[i] == 1 ? exp(x[i]) : 0.0
    end
    cache
end
const BY_NAME = @kernel port_by_name(x::Vector{Float64}, keep::Vector{Int}) = begin
    y::Vector{Float64} = select_exp(x, keep)
    total::Float64 = sum(y)
end
const BY_PORT = @kernel port_call(f::typeof(select_exp), x::Vector{Float64},
                                  keep::Vector{Int}) = begin
    y::Vector{Float64} = f(x, keep)
    total::Float64 = sum(y)
end
const NESTED = @kernel port_call_nested(f::typeof(select_exp), x::Vector{Float64},
                                        keep::Vector{Int}) = begin
    total::Float64 = sum(f(x .+ 1.0, keep))
end
const UNTYPED = @kernel port_untyped(f, x::Vector{Float64}, keep::Vector{Int}) = begin
    y::Vector{Float64} = f(x, keep)
    total::Float64 = sum(y)
end
end

# Specialized on the function argument, which the caller only passes on. Julia 1.10
# inlines the kernel here, and the `@allocated` of 1.12 does not.
port_allocations(k, f::F, x, y) where {F} = (k(f, x, y); @allocated k(f, x, y))
# The kernel compiled apart from its caller, on every version.
port_allocations_apart(k, f::F, x, y) where {F} =
    (k(f, x, y); @allocated @noinline k(f, x, y))

# Composed children whose formals are not the caller's argument names. The
# const binding shares the name of a formal, which shadows it in the child.
const na_child_scale = 3.0
@kernel na_child_product(A, w) = begin
    eta = A * w
    return sum(exp.(eta))
end
@kernel na_child_scaled(x, na_child_scale) = begin
    return sum(na_child_scale .* x)
end

function nonallocating_op_call_indices(ast)
    indices = Int[]
    function visit(node)
        node isa Expr || return
        if node.head === :ref && length(node.args) == 2 &&
           node.args[1] === :__callables__ && node.args[2] isa Int
            push!(indices, node.args[2])
        end
        foreach(visit, node.args)
    end
    visit(ast)
    indices
end

@testset "MutatingFunctions-backed non-allocating preparation" begin
    @test Base.get_extension(ReactiveKernels,
                             :ReactiveKernelsMutatingFunctionsExt) !== nothing
    @testset "registered operations reuse typed per-recipe caches" begin
        g = Graph()
        x = value!(g, :x, Vector{Float64})
        copied = value!(g, :copied, Vector{Float64})
        reversed = value!(g, :reversed, Vector{Float64})
        add!(g, x => copied, copy)
        add!(g, copied => reversed, reverse)

        p = plan(g; have = (x,), want = (reversed,))
        ordinary = prepare(p)
        k = prepare_nonallocating(p)
        input = [1.0, 2.0, 3.0]

        @test k isa NonAllocatingKernel
        @test inputs(k) == inputs(p)
        @test outputs(k) == outputs(p)
        @test ordinary(input) == k(input) == [3.0, 2.0, 1.0]
        @test @inferred(k(input)) == [3.0, 2.0, 1.0]

        first_result = k(input)
        @test first_result !== input
        @test k.caches[1][] !== input
        @test k.caches[2][] !== input
        second_result = k([4.0, 5.0])
        @test first_result === second_result
        @test second_result == [5.0, 4.0]
        allocated = kernel_allocations(k, input)
        println("NONALLOCATING_ALLOC_BYTES\tcopy_reverse\t", allocated)
        @test allocated == 0

        ast = code_expr(k)
        @test occursin("__caches__", string(ast))
        @test occursin("__cache_apply__", string(ast))
        @test nonallocating_op_call_indices(ast) == [1, 2]
        @test [r.id for r in k.plan.recipes] == [r.id for r in p.recipes]
    end

    @testset "no-recipe plans return the caller input directly" begin
        g = Graph()
        x = value!(g, :x, Vector{Float64})
        p = plan(g; have = (x,), want = (x,))
        k = prepare_nonallocating(p)
        input = [1.0, 2.0]

        @test isempty(k.caches)
        @test k(input) === input
        allocated = kernel_allocations(k, input)
        println("NONALLOCATING_ALLOC_BYTES\tempty_plan\t", allocated)
        @test allocated == 0
    end

    @testset "passes run before the cache rewrite" begin
        g = Graph()
        x = value!(g, :x, Vector{Int})
        y = value!(g, :y, Vector{Int})
        add!(g, x => y, copy)
        p = plan(g; have = (x,), want = (y,))
        ran = Ref(false)
        inspect_standard_lowering(ast) = begin
            ran[] = !occursin("__caches__", string(ast))
            ast
        end
        k = prepare_nonallocating(p; passes = (inspect_standard_lowering,))
        @test ran[]
        @test k([1, 2]) == [1, 2]
        @test occursin("__caches__", string(code_expr(k)))
    end

    @testset "hidden arguments cannot collide with graph value names" begin
        g = Graph()
        x = value!(g, :__caches__, Vector{Int})
        y = value!(g, :__cache_apply__, Vector{Int})
        add!(g, x => y, copy)
        k = prepare_nonallocating(g; have = (x,), want = (y,))
        @test k([1, 2, 3]) == [1, 2, 3]
    end

    @testset "fused captured sources decompose into destination-passing steps" begin
        # The four MNIST op classes in one authored kernel: lazy reshape/view
        # coefficient unpacking, range-slice extraction, matmul + broadcast,
        # and vcat over a zeros-constructed row.
        spec = @kernel mnist_shaped(u::Vector{Float64}, X::Matrix{Float64}) = begin
            d::Int = size(X, 2)
            r::Int = 3
            W::Matrix{Float64} = reshape(view(u, 1:(r * d)), r, d)
            b::Vector{Float64} = u[(r * d + 1):length(u)]
            scores = W * transpose(X) .+ b
            padded = vcat(zeros(1, size(scores, 2)), scores)
            total::Float64 = sum(padded)
        end
        steady(k, args...) = (k(args...); k(args...); @allocated k(args...))
        data(n, d) = (rand(3 * d + 3), rand(n, d))

        ordinary = prepare(spec; have = (:u, :X), want = :total)
        k = prepare_nonallocating(spec; have = (:u, :X), want = :total)
        u, X = data(8, 5)
        @test k(u, X) == ordinary(u, X)

        # Every fused captured source decomposed: the program calls no opaque
        # fused closure, and it calls the destination steps.
        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MaterializeStep, called_ops(k))
        @test any(op -> op isa ReactiveKernels._ConcatenateStep, called_ops(k))
        @test any(op -> op isa ReactiveKernels._FillConstructorStep, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MatMulStep, called_ops(k))

        small = steady(k, data(8, 5)...)
        large = steady(k, data(200, 5)...)
        println("NONALLOCATING_ALLOC_BYTES\tmnist_shaped_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\tmnist_shaped_large\t", large)
        @test small == large            # zero data-sized reallocation
        @test small <= 512              # fixed near-zero per-call residue

        # Cache reseeding on batch-size changes preserves exact parity.
        for n in (8, 32, 8, 200)
            un, Xn = data(n, 5)
            @test k(un, Xn) == ordinary(un, Xn)
        end
    end

    @testset "a product with a non-strided operand runs the native loop into its cache" begin
        # A view through an index vector is not strided, so BLAS cannot take
        # it: the native body sums it with its own loop (`_native_mul`). The
        # product step did so too only on a shape mismatch; with its cache it
        # ran the generic `mul!`, which allocates two tile buffers per call on
        # Julia 1.10 (snag `compact-cell-gra-ebf0a114`).
        spec = @kernel nonstrided_product(Z::Matrix{Float64}, rows::Vector{Int},
                                          L::Matrix{Float64}) = begin
            V = view(Z, rows, :)
            P = V * transpose(L)
            total::Float64 = sum(P)
        end
        ordinary = prepare(spec; have = (:Z, :rows, :L), want = :total)
        k = prepare_nonallocating(spec; have = (:Z, :rows, :L), want = :total)
        Z, rows, L = rand(40, 3), [2, 7, 7, 31], rand(3, 3)
        @test any(op -> op isa ReactiveKernels._MatMulStep, called_ops(k))
        @test k(Z, rows, L) === ordinary(Z, rows, L)
        k(Z, rows, L)
        bytes = @allocated k(Z, rows, L)
        println("NONALLOCATING_ALLOC_BYTES\tnonstrided_product\t", bytes)
        @test bytes <= 512
        # A changed row count recomputes through the step itself.
        @test k(Z, [5, 9], L) === ordinary(Z, [5, 9], L)
    end

    @testset "dotted-call f.(x) spelling decomposes like operator-dot" begin
        # `f.(x)` parses as `Expr(:.)`, not a dotted-callee `:call`: without
        # dotcall coverage it silently kept the whole-recipe fallback and
        # reallocated every call. Includes nesting in both directions.
        spec = @kernel dotted_calls(u::Vector{Float64}, X::Matrix{Float64}) = begin
            b::Vector{Float64} = u[1:3]
            eta::Vector{Float64} = u[4] .+ X * b
            mu::Vector{Float64} = exp.(eta)
            t::Vector{Float64} = log.(mu .+ 1.0)
            total::Float64 = sum(t) - sum(mu)
        end
        steady(k, args...) = (k(args...); k(args...); @allocated k(args...))
        data(n) = (rand(4), rand(n, 3))

        ordinary = prepare(spec; have = (:u, :X), want = :total)
        k = prepare_nonallocating(spec; have = (:u, :X), want = :total)
        u, X = data(8)
        @test k(u, X) == ordinary(u, X)

        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MaterializeStep, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MatMulStep, called_ops(k))

        small = steady(k, data(8)...)
        large = steady(k, data(200)...)
        println("NONALLOCATING_ALLOC_BYTES\tdotted_calls_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\tdotted_calls_large\t", large)
        @test small == large
        @test small <= 512
    end

    @testset "the negation of a dense array fills a buffer of its own" begin
        # Julia's `-A` is the elementwise negation of `A`
        # (`broadcast_preserving_zero_d(-, A)`): of a vector, a matrix and a
        # product it reuses one buffer, as a recipe of its own and inside a
        # composed one. A view's negation is Julia's call. The sum of floats joins
        # the negation's loop, which adds in another order than `sum`.
        same(a, b) = b isa Int ? a == b : a ≈ b
        steady(k, args...) = (k(args...); k(args...); @allocated k(args...))
        product = @kernel negated_product(X::Matrix{Float64}, b::Vector{Float64}) = begin
            mu::Vector{Float64} = -(X * b)
            total::Float64 = sum(abs2, mu)
        end
        vector = @kernel negated_vector(x::Vector{Float64}) = begin
            m = -x
            total::Float64 = sum(abs2, m)
        end
        matrix = @kernel negated_matrix(A::Matrix{Float64}) = begin
            m::Matrix{Float64} = -A
            total::Float64 = sum(m)
        end
        integers = @kernel negated_integers(x::Vector{Int}) = begin
            m::Vector{Int} = -x
            total::Int = sum(m)
        end
        for (spec, have, small, large) in (
                (product, (:X, :b), (rand(8, 3), rand(3)), (rand(200, 3), rand(3))),
                (vector, (:x,), (rand(8),), (rand(200),)),
                (matrix, (:A,), (rand(4, 3),), (rand(40, 30),)),
                (integers, (:x,), (collect(1:8),), (collect(1:200),)))
            ordinary = prepare(spec; have, want = :total)
            k = prepare_nonallocating(spec; have, want = :total)
            @test same(k(small...), ordinary(small...))
            @test same(k(large...), ordinary(large...))
            @test steady(k, small...) == steady(k, large...) <= 16
            @test steady(ordinary, large...) > 1000
        end
        # The negated array itself, returned and handed back as the argument.
        returned = prepare_nonallocating(
            @kernel(negation_returned(x::Vector{Float64}) = begin
                m::Vector{Float64} = -x
            end); have = (:x,), want = :m)
        x = [1.0, -2.0, 3.0]
        m = returned(x)
        @test m == [-1.0, 2.0, -3.0] && x == [1.0, -2.0, 3.0]
        @test returned(m) == [1.0, -2.0, 3.0]
        # A zero-dimensional array keeps its type; a view and a `Bool` array
        # keep Julia's call and its result.
        zero_dimensional = prepare_nonallocating(
            @kernel(negation_zero_dimensional(x::Array{Float64,0}) = begin
                m = -x
            end); have = (:x,), want = :m)
        @test zero_dimensional(fill(2.0)) == fill(-2.0)
        @test zero_dimensional(fill(2.0)) isa Array{Float64,0}
        bools = prepare_nonallocating(
            @kernel(negation_bools(x::Vector{Bool}) = begin
                m = -x
            end); have = (:x,), want = :m)
        @test bools([true, false]) == [-1, 0] && bools([true, false]) isa Vector{Int}
        viewed = prepare_nonallocating(
            @kernel(negation_viewed(x::Vector{Float64}) = begin
                m = -view(x, 2:length(x))
                total::Float64 = sum(m)
            end); have = (:x,), want = :total)
        @test viewed([1.0, 2.0, 3.0]) == -5.0
    end

    @testset "the zero of an array fills a buffer of its own" begin
        # On a line of its own and inside an expression.
        steady(k, args...) = (k(args...); k(args...); @allocated k(args...))
        alone = @kernel zero_alone(x) = z = zero(x)
        inside = @kernel zero_inside(x) = z = zero(x) .+ x
        for x in ([1.0, 2.0], [1.0 2.0; 3.0 4.0], [1, 2, 3], Float64[]), spec in (alone, inside)
            k = prepare_nonallocating(spec, x)
            @test k(x) == prepare(spec)(x) && typeof(k(x)) === typeof(x)
            @test steady(k, x) == 0
        end
    end

    @testset "the zero of Booleans keeps its type" begin
        spec = @kernel zero_flags(x) = z = zero(x)
        k = prepare_nonallocating(spec, [true, false])
        for _ in 1:2
            @test k([true, true]) == [false, false] && typeof(k([true, true])) === Vector{Bool}
        end
    end

    @testset "an array of arrays keeps what a scan's step put in it" begin
        # `held` is stored, and `z` lives on in it: neither may be refilled.
        holding(z, held) = @eval @kernel $(gensym(:holding))(x::Vector{Float64}, n::Int) = begin
            kept = scan(1:n; init = x) do state, t
                z = $z
                held = $held
                next = 0.5 .* z
                (next, held)
            end
        end
        for z in (:(cumsum(state)), :(state .+ t)), held in (:(fill(z, 1)), :(copy(fill(z, 2))), :(reverse(fill(z, 2))))
            spec, x = holding(z, held), [2.0, -1.0, 0.5]
            k, expected = prepare_nonallocating(spec), prepare(spec)(x, 5)
            @test k(x, 5) == expected && k(x, 5) == expected && allunique(first.(expected))
        end
        # So does the state itself, which the next two iterations would refill.
        for held in (:(fill(state, 1)), :state, :([state, x]))
            spec, x = @eval(@kernel $(gensym(:holding_state))(x::Vector{Float64}, n::Int) = begin
                kept = scan(1:n; init = x) do state, t
                    (0.5 .* state .+ t, $held)
                end
            end), [2.0, -1.0, 0.5]
            k, expected = prepare_nonallocating(spec), prepare(spec)(x, 5)
            @test k(x, 5) == expected && k(x, 5) == expected && allunique(expected)
        end
    end

    @testset "a line of a scan's step that is one call refills its buffer" begin
        steady(k::F, x, n) where {F} = (k(x, n); k(x, n); @allocated k(x, n))
        # The result of `f(state)` is read in its own iteration, and becomes
        # the next state in the second kernel, whose step needs two buffers.
        within(f) = @eval @kernel $(gensym(:called_within))(x::Vector{Float64}, n::Int) = begin
            first_entries = scan(1:n; init = x) do state, t
                changed = $f(state)
                next = 0.5 .* changed .+ t .+ state
                (next, next[1])
            end
            total::Float64 = sum(first_entries)
        end
        carried(f) = @eval @kernel $(gensym(:called_carried))(x::Vector{Float64}, n::Int) = begin
            first_entries = scan(1:n; init = x) do state, t
                next = $f(state)
                (next, next[1] + t)
            end
            total::Float64 = sum(first_entries)
        end
        for f in (:zero, :cumsum, :-, :copy, :sort), spec in (within(f), carried(f))
            k, x = prepare_nonallocating(spec), [2.0, -1.0, 0.5]
            @test k(x, 7) == prepare(spec)(x, 7) && x == [2.0, -1.0, 0.5]
            @test steady(k, x, 3) == steady(k, x, 60) == 0
        end
        # Outputs that only read the state: `!` negates, and `s += v` gives a local a new value.
        for output in (:(!any(isnan, state)), :(let s = 0.0; for v in state; s += v; end; s end))
            spec = @eval @kernel $(gensym(:read_only))(x::Vector{Float64}, n::Int) = begin
                read = scan(1:n; init = x) do state, t
                    next = 0.5 .* state .+ t
                    (next, $output)
                end
                total::Float64 = sum(read)
            end
            k, x = prepare_nonallocating(spec), [2.0, -1.0, 0.5]
            @test k(x, 7) == prepare(spec)(x, 7) && x == [2.0, -1.0, 0.5]
            @test steady(k, x, 3) == steady(k, x, 60) == 0
        end
    end

    @testset "a line of a scan's step that runs before the loop refills its buffer" begin
        steady(k::F, x, v) where {F} = (k(x, v); k(x, v); @allocated k(x, v))
        # `f(xs)` reads no step's value, so it runs once, before the first step.
        shared(f) = @eval @kernel $(gensym(:called_before))(x::Vector{Float64}, v::Vector{Float64}) = begin
            y::Vector{Float64} = scan(v, Ref(x); init = 0.0) do carry, vi, xs
                changed = $f(xs)
                next = carry + changed[1] * vi + sum(changed)
                (next, next)
            end
        end
        # The carry starts as an `Int`, so the first step runs before the loop.
        first_step(f) = @eval @kernel $(gensym(:called_first))(x::Vector{Float64}, v::Vector{Float64}) = begin
            y::Vector{Float64} = scan(v, Ref(x); init = 0) do carry, vi, xs
                scaled = vi .* xs
                changed = $f(scaled)
                next = carry + changed[1] * vi + sum(changed)
                (next, next)
            end
        end
        for f in (:zero, :cumsum, :-, :copy, :sort), spec in (shared(f), first_step(f))
            k, ordinary = prepare_nonallocating(spec), prepare(spec)
            # Julia's `sort!` itself takes scratch storage for some longer vectors.
            for x in ([2.0, -1.0, 0.5], collect(30.0:-1.0:1.0)), v in ([1.0, 10.0, 100.0], [3.0])
                before = copy(x)
                @test k(x, v) == ordinary(x, v) && x == before
                @test steady(k, x, v) == 0
                # The buffer takes the new entries of a changed input.
                x .+= 1.0
                @test k(x, v) == ordinary(x, v)
            end
            @test k([2.0], Float64[]) == Float64[]
        end
    end

    @testset "qualified callees decompose like bare names" begin
        spec = @kernel qualified_calls(x::Vector{Float64}) = begin
            l::Vector{Float64} = QualifiedCalleeFixture.logistic.(x)
            out::Float64 = sum(l)
        end
        ordinary = prepare(spec; have = (:x,), want = :out)
        k = prepare_nonallocating(spec; have = (:x,), want = :out)
        x = randn(64)
        @test k(x) == ordinary(x)
        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MaterializeStep, called_ops(k))
        steady(k, args...) = (k(args...); @allocated k(args...))
        small = steady(k, randn(64))
        large = steady(k, randn(256))
        println("NONALLOCATING_ALLOC_BYTES\tqualified_calls_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\tqualified_calls_large\t", large)
        @test small == large
        @test small <= 512
    end

    @testset "a matrix plus a scaled identity fills its cache" begin
        # `K + s * I`, as a covariance with a nugget is written: LinearAlgebra's
        # copy-then-add-the-diagonal, into the step's own matrix.
        spec = @kernel shifted_matrix(A::Matrix{Float64}, s::Float64) = begin
            K::Matrix{Float64} = 2.0 .* A + s * I
            out::Float64 = sum(K)
        end
        ordinary = prepare(spec; have = (:A, :s), want = :out)
        k = prepare_nonallocating(spec; have = (:A, :s), want = :out)
        A = [sin(i + 2j) for i in 1:7, j in 1:7]
        @test k(A, 0.3) == ordinary(A, 0.3)
        @test k(A, 1.7) == ordinary(A, 1.7)
        @test kernel_allocations(k, A, 0.3) == 0
        # A matrix that is not square keeps LinearAlgebra's error.
        @test_throws DimensionMismatch k([1.0 2.0 3.0; 4.0 5.0 6.0], 0.3)
    end

    @testset "vcat of operands of different array types fills its cache" begin
        # A fresh row over a parameter block read in place, as
        # `vcat(permutedims(c), D)` stacks them: a `Matrix` beside a reshaped
        # view (snag `rkppl-vcat-of-pa-decf6725`). Its step fills the cache
        # through inferred code, as do operands the native copy does not lay
        # out (an adjoint row, three-dimensional blocks).
        op = ReactiveKernels._ConcatenateStep(vcat)
        u = collect(1.0:8.0)
        for v in (view(u, 1:3), view(u, 1:0))
            dest = zeros(length(v) + 1)
            @test (@inferred MutatingFunctions.apply!!(dest, op, 0.0, v)) === dest
            @test dest == vcat(0.0, v)
            @test (@allocated MutatingFunctions.apply!!(dest, op, 0.0, v)) == 0
        end
        shared_tail = view(u, 1:7)
        expected_tail = vcat(-1.0, shared_tail)
        copied = MutatingFunctions.apply!!(u, op, -1.0, shared_tail)
        @test copied !== u && copied == expected_tail
        row = [10.0 20.0]
        block = reshape(view(u, 1:4), 2, 2)
        cache = zeros(3, 2)
        @test (@inferred MutatingFunctions.apply!!(cache, op, row, block)) === cache
        @test cache == vcat(row, block)
        @test (@allocated MutatingFunctions.apply!!(cache, op, row, block)) == 0
        c = [5.0, 6.0]
        @test (@inferred MutatingFunctions.apply!!(cache, op, c', block)) === cache
        @test cache == vcat(c', block)
        cube = zeros(3, 2, 2)
        top = ones(1, 2, 2)
        rest = reshape(view(u, 1:8), 2, 2, 2)
        @test (@inferred MutatingFunctions.apply!!(cube, op, top, rest)) === cube
        @test cube == vcat(top, rest)
        # Another height, or an operand that shares the cache's memory, takes
        # the step's own result; operands of other widths keep Base's error.
        taller = MutatingFunctions.apply!!(cache, op, row, row, block)
        @test taller !== cache && taller == vcat(row, row, block)
        shared = reshape(view(vec(cache), 1:4), 2, 2)
        expected = vcat(row, shared)
        aliased = MutatingFunctions.apply!!(cache, op, row, shared)
        @test aliased !== cache && aliased == expected
        @test_throws DimensionMismatch MutatingFunctions.apply!!(
            cache, op, [1.0 2.0 3.0], block)
    end

    @testset "a traced helper's statements fill buffers of their own" begin
        # A `@traceable` helper of assignments, a tuple assignment and a final
        # expression: each array it builds becomes a step with a buffer.
        spec = TracedStepsFixture.SPEC
        ordinary = prepare(spec; have = (:x, :w), want = :out)
        k = prepare_nonallocating(spec; have = (:x, :w), want = :out)
        x = [sin(3i) for i in 1:40]
        @test k(x, 0.7) == ordinary(x, 0.7)
        @test k(2 .* x, 1.3) == ordinary(2 .* x, 1.3)
        @test kernel_allocations(k, x, 0.7) == 0
    end

    @testset "a traced helper's tuple result, running sums and end indices fill buffers" begin
        # `z, lr = running_parts(U)` binds the fields of the helper's tuple
        # result. Both `tail_terms` and `first_part` call `running_parts`.
        # Inspect `out` alone for the single hcat/scan in `tail_terms`,
        # since `first_part` discards its scan. The slices `lr[:, 1:(end - 1)]`
        # and `lr[:, begin]` each fill a buffer of their own. Before, the
        # destructuring left the helper's whole call fresh on every
        # evaluation.
        spec = TracedTupleFixture.SPEC
        ordinary = prepare(spec; have = (:U,), want = :total)
        k = prepare_nonallocating(spec; have = (:U,), want = :total)
        ops = called_ops(k)
        @test !any(source_entry, ops)
        tail = prepare_nonallocating(spec; have = (:U,), want = :out)
        @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(tail)) == 1
        @test !any(op -> op isa ReactiveKernels._AccumulateStep, ops)
        @test !any(op -> op isa ReactiveKernels._ConcatenateStep{typeof(hcat)}, ops)
        matrices = ([0.3 * sin(i + 2j) for i in 1:6, j in 1:4],
                    [0.2 * cos(i * j) for i in 1:3, j in 1:9])
        # Reused buffers can vectorize log1p.(-z) inside running_parts,
        # whereas ordinary calls the Julia helper. The two large subtotals
        # nearly cancel for the first input, so measure the error in units
        # of the last place of the larger subtotal.
        totals = map(matrices) do U
            reference, unit = setprecision(BigFloat, 256) do
                z = inv.(1 .+ exp.(-BigFloat.(U)))
                # Each log in column j occurs in all later prefixes.
                out = sum(log, z) + sum((size(U, 2) - j) * log1p(-z[i, j])
                    for j in axes(U, 2), i in axes(U, 1))
                head = sum(exp, z)
                out + head, eps(Float64(max(abs(out), abs(head))))
            end
            map((k, ordinary)) do f
                x = copy(U)
                value = f(x)
                @test isequal(x, U)
                @test abs(value - reference) / unit <= 2
                @test isequal(f(x), value)
                @test isequal(x, U)
                value
            end
        end
        # Return to each size and require the same bits from each kernel.
        for (U, pair) in zip(matrices, totals), (f, value) in zip((k, ordinary), pair)
            x = copy(U)
            @test isequal(f(x), value)
            @test isequal(x, U)
        end
        @test kernel_allocations(k, first(matrices)) == 0
    end

    @testset "integer and range indices drop their scalar axes" begin
        k = prepare_nonallocating(TracedTupleFixture.MIXED; have = (:U, :k), want = :total)
        @test count(op -> op isa ReactiveKernels._GatherStep, called_ops(k)) == 2
        for U in (reshape(sin.(1:24), 4, 6), ones(1, 1)), i in 1:min(size(U)...)
            @test k(U, i) == sum(U[:, i]) + sum(U[i, 2:end])
            @test kernel_allocations(k, U, i) == 0
        end
        @test_throws BoundsError k(zeros(2, 3), 3)
    end

    @testset "permutedims and hcat fill buffers of their own" begin
        spec = TracedTupleFixture.ROWS
        ordinary = prepare(spec; have = (:B, :v), want = :out)
        k = prepare_nonallocating(spec; have = (:B, :v), want = :out)
        @test !any(source_entry, called_ops(k))
        B, v = [sin(i - j) for i in 1:5, j in 1:3], [cos(i) for i in 1:5]
        @test k(B, v) == ordinary(B, v)
        @test k(2 .* B, -v) == ordinary(2 .* B, -v)
        @test k(B, v) == ordinary(B, v)
        @test kernel_allocations(k, B, v) == 0
        # A vector's row shares the vector's memory: the kernel writes into
        # no caller vector, and each call reads its own argument.
        row = prepare(TracedTupleFixture.ROW; have = (:v,), want = :out)
        k_row = prepare_nonallocating(TracedTupleFixture.ROW; have = (:v,), want = :out)
        v1, v2 = copy(v), [sin(2i) for i in 1:5]
        # The sum over the row runs in the joined loop, whose last digits may differ.
        @test k_row(v1) ≈ row(v) rtol = 1e-14
        @test k_row(v2) ≈ row([sin(2i) for i in 1:5]) rtol = 1e-14
        @test k_row(v1) ≈ row(v) rtol = 1e-14
        @test v1 == v && v2 == [sin(2i) for i in 1:5]
        # A destination of another shape, or one sharing memory with the
        # argument, returns the call's own result.
        @test MutatingFunctions.apply!!(zeros(2, 2), permutedims, B) == permutedims(B)
        square = [1.0 2.0; 3.0 4.0]
        @test MutatingFunctions.apply!!(square, permutedims, square) == [1.0 3.0; 2.0 4.0]
        op = ReactiveKernels._ConcatenateStep(hcat)
        @test MutatingFunctions.apply!!(zeros(5, 2), op, v, v) == hcat(v, v)
        @test MutatingFunctions.apply!!(zeros(4, 2), op, v, v) == hcat(v, v)
        @test_throws DimensionMismatch MutatingFunctions.apply!!(zeros(5, 2), op, v, v[1:4])
        block = [1.0 2.0 3.0; 4.0 5.0 6.0]
        dest = zeros(3, 3)
        @test MutatingFunctions.apply!!(dest, op, transpose(block), v[1:3]) === dest
        @test dest == hcat(transpose(block), v[1:3])
        aliased = copy(square)
        copied = MutatingFunctions.apply!!(aliased, op, transpose(aliased))
        @test copied == transpose(square) && aliased == square
    end

    @testset "a traced helper's Vararg formal is the tuple of its arguments" begin
        spec = TracedVarargFixture.SPEC
        ordinary = prepare(spec; have = (:x, :y, :w), want = :out)
        k = prepare_nonallocating(spec; have = (:x, :y, :w), want = :out)
        x, y = [sin(3i) for i in 1:40], [cos(2i) for i in 1:40]
        @test k(x, y, 0.7) == ordinary(x, y, 0.7)
        @test k(y, 2 .* x, 1.3) == ordinary(y, 2 .* x, 1.3)
        @test kernel_allocations(k, x, y, 0.7) == 0
    end

    @testset "a branch's arms fill buffers of their own" begin
        # An authored `if` whose taken arm builds an array: each arm decomposes
        # into its own steps, which run only when the arm is taken.
        spec = @kernel branch_steps(x::Vector{Float64}, w::Vector{Float64},
                                    valid::Bool) = begin
            out::Float64 = if valid
                sum(w .* log.(x))
            else
                -Inf
            end
        end
        ordinary = prepare(spec; have = (:x, :w, :valid), want = :out)
        k = prepare_nonallocating(spec; have = (:x, :w, :valid), want = :out)
        x, w = [0.5 + 0.1i for i in 1:12], [cos(i) for i in 1:12]
        @test k(x, w, true) == ordinary(x, w, true)
        @test k(x, w, false) == ordinary(x, w, false) == -Inf
        @test kernel_allocations(k, x, w, true) == 0
    end

    @testset "a checked value keeps its type through a traced helper's arms" begin
        # The check's `throw` arm returns nothing, so `checked` keeps the
        # type of `s`, and the helper's broadcasts fill typed buffers. Typed
        # `Any`, their slots handed the plate an untyped `logs`, and every
        # cell dispatched at run time: allocations grew with the cell count.
        spec = ThrowGuardFixture.SPEC
        ordinary = prepare(spec; have = (:x, :s), want = :total)
        k = prepare_nonallocating(spec; have = (:x, :s), want = :total)
        x, s = [0.5 + 0.01i for i in 1:400], [0.7, 2.0]
        @test k(x, s) == ordinary(x, s)
        @test kernel_allocations(k, x, s) == 0
        @test !any(c -> c isa Base.RefValue{Any}, k.caches)
        @test_throws DimensionMismatch k(x, [0.7, 2.0, 1.0])
    end

    @testset "an untyped step keeps its buffer and its call's type" begin
        # The `Ref{Any}` slot's result is read as the type `log.(x)` infers
        # where it is called, so the plate cells reading it stay typed, and
        # the slot still keeps its buffer from call to call.
        spec = UntypedTracedFixture.SPEC
        ordinary = prepare(spec; have = (:x, :w), want = :total)
        k = prepare_nonallocating(spec; have = (:x, :w), want = :total)
        x = [0.5 + 0.01i for i in 1:400]
        @test k(x, 0.3) == ordinary(x, 0.3)
        untyped = [c for c in k.caches if c isa Base.RefValue{Any}]
        @test !isempty(untyped)
        buffers = map(c -> c[], untyped)
        @test kernel_allocations(k, x, 0.3) == 0
        @test all(map((c, b) -> c[] === b, untyped, buffers))
    end

    @testset "preparation checks the non-allocating program's types" begin
        # The program reads its values back from its caches' slots, so its
        # types can differ from the ordinary program's. Two untyped slots once
        # dispatched every HMM emission cell at run time while
        # `type_stability = :error` passed, because only the ordinary program
        # was checked (snag default-non-allo-a0c23dd8). Preparation checks the
        # non-allocating program as `prepare` checks its own
        # (CONTRIBUTING.md, "Concrete programs").
        x, s = [0.5 + 0.01i for i in 1:40], [0.7, 2.0]
        strict = (; type_stability = :error, type_stability_level = :all)
        # Concrete programs pass at the strictest setting: the `Ref{Any}` slot
        # of untyped HAVE ports typed by exemplars included.
        @test_logs min_level = Logging.Warn prepare_nonallocating(
            ThrowGuardFixture.SPEC, x, s; have = (:x, :s), want = :total, strict...)
        @test_logs min_level = Logging.Warn prepare_nonallocating(
            UntypedTracedFixture.SPEC, x, 0.3; have = (:x, :w), want = :total, strict...)
        # A call dispatched at run time: a warning, and a refusal under
        # `:error` through every entry point, the sampler's (a prepared
        # kernel and exemplars) included; `:rk` leaves client code unchecked.
        spec = BoxedHelperFixture.SPEC
        @test_logs (:warn, r"boxed_scale.*is not type stable") min_level = Logging.Warn prepare_nonallocating(
            spec; have = (:x,), want = :total, type_stability = :warn,
            type_stability_level = :all)
        @test_throws TypeInstabilityError prepare_nonallocating(
            spec; have = (:x,), want = :total, strict...)
        @test_throws TypeInstabilityError prepare_nonallocating(
            plan(spec; have = (:x,), want = :total); strict...)
        ordinary = prepare(spec; have = (:x,), want = :total, type_stability_level = :rk)
        @test_throws TypeInstabilityError prepare_nonallocating(ordinary, x; strict...)
        k = prepare_nonallocating(spec; have = (:x,), want = :total,
                                  type_stability = :error, type_stability_level = :rk)
        @test k(x) == ordinary(x)
    end

    @testset "a type used as a value keeps its step's slot typed" begin
        # `floatmin(Float64)` and `Float64.(...)` name the type `Float64`, a
        # `Type{Float64}` to inference. Typed by its `typeof`, `DataType`,
        # each broadcast inferred `Any`, kept a `Ref{Any}` slot, and the
        # program read its result back untyped.
        spec = TypeValueFixture.SPEC
        have = (:x, :c, :r)
        ordinary = prepare(spec; have, want = :total)
        # The program reads no value back untyped: the strictest check passes.
        k = @test_logs min_level = Logging.Warn prepare_nonallocating(
            spec; have, want = :total, type_stability = :error,
            type_stability_level = :all)
        n = 6
        x, c, r = [0.1 + 0.2i for i in 1:n], reshape(collect(1:n), 1, n), collect(1:n)
        @test k(x, c, r) == ordinary(x, c, r)
        @test !any(slot -> slot isa Base.RefValue{Any}, k.caches)
        @test kernel_allocations(k, x, c, r) == 0
    end

    @testset "a scan's peeled first step keeps its steps' slots typed" begin
        # The step walker typed only the plan's values. The peeled step's
        # `carry .+ row .* x` read the carry and the element untyped, and its
        # step kept a `Ref{Any}` slot (Covid19Imperial, HmmExample,
        # HmmGaussian and IohmmReg in ReactiveKernelsPPLExamples).
        spec = ScanPeelFixture.SPEC
        have = (:x, :m, :s)
        x, m, s = [0.5, -0.25, 1.0], [0.1i + 0.01j for i in 1:5, j in 1:3], [1, 2, 3]
        @test !ReactiveKernels._scan_unpeeled(Vector{Float64}, Float64, s)
        # The program reads no value back untyped: the strictest check passes.
        k = @test_logs min_level = Logging.Warn prepare_nonallocating(
            spec; have, want = :total, type_stability = :error,
            type_stability_level = :all)
        @test k(x, m, s) == prepare(spec; have, want = :total)(x, m, s)
        @test !any(slot -> slot isa Base.RefValue{Any}, k.caches)
        # A local assigned again takes the type of its new value, not of its
        # earlier one: the carry's update may change its type, as it does
        # here. A value the walker cannot type leaves the local untyped.
        prog = ReactiveKernels._StepProgram(Any[], Any[], nothing)
        types = Dict{Symbol,Any}(:seed => Vector{Int}, :next => Vector{Float64})
        value_names = Set([:seed, :next])
        ReactiveKernels._nonalloc_statement!(prog, ReactiveKernels.Recipe[], types,
                                             :(carry = seed), value_names)
        @test types[:carry] === Vector{Int}
        ReactiveKernels._nonalloc_statement!(prog, ReactiveKernels.Recipe[], types,
                                             :((carry, out) = (next, 1.0)), value_names)
        @test types[:carry] === Vector{Float64}
        @test types[:out] === Float64
        ReactiveKernels._nonalloc_statement!(prog, ReactiveKernels.Recipe[], types,
                                             :((carry, out) = (unknown, 1.0)), value_names)
        @test !haskey(types, :carry)
        @test types[:seed] === Vector{Int}
    end

    @testset "a plate's first cell ahead of its loop keeps its slots typed" begin
        # `a = mu[row]` was typed over its arguments' names. The row there is
        # the plate's read, an expression, and counted as `Any`: `a .+ b` over
        # two numbers kept a `Ref{Any}` slot and was reported as not type
        # stable (snag platecall-type-s-eea7b9ae).
        spec = PlateHeadFixture.SPEC
        have = (:mu, :field, :sigma, :rows, :cols, :y)
        args = ([0.3, -0.2, 0.9], [0.1, 0.4, -0.7], 1.7, [1, 3, 2, 3], [3, 2, 1, 2],
                [0.5, 0.1, -0.3, 2.0])
        # The program reads no value back untyped: the strictest check passes.
        k = @test_logs min_level = Logging.Warn prepare_nonallocating(
            spec; have, want = :total, type_stability = :error,
            type_stability_level = :all)
        @test occursin("plate_head_a", string(k.ast))
        # Every value of a cell is a number: the program needs no slot.
        @test all(isnothing, k.caches)
        ordinary = prepare(spec; have, want = :total)
        @test k(args...) === ordinary(args...)
        # The first cell still raises first, before the shared `log(sigma)`.
        outside = Base.setindex(args, [4, 3, 2, 3], 4)
        @test_throws BoundsError k(outside...)
        @test_throws BoundsError k(Base.setindex(outside, -1.0, 3)...)
        @test_throws DomainError k(Base.setindex(args, -1.0, 3)...)
    end

    @testset "a scan's steps refill buffers of their own as it advances" begin
        # A loop was kept whole: every array a scan's step built was allocated
        # afresh at every step (HmmDrive0 in ReactiveKernelsPPLExamples:
        # 213,408 B per call over 416 steps). The steps now refill buffers,
        # the carry alternating between two of them, so a warm call allocates
        # the same whatever the scan's length.
        F = ScanStepsFixture
        K = 3
        logtheta = [log(0.1 + 0.2i + 0.05j) for i in 1:K, j in 1:K]
        w = [0.3, -0.2, 0.5]
        xsof(n) = [sin(0.7t) for t in 1:n]
        have = (:logtheta, :w, :xs, :g0)
        for (spec, g0) in ((F.SPEC, [-1.0, -1.2, -0.9]), (F.PEELED, [0, 1, 0]))
            k = @test_logs min_level = Logging.Warn prepare_nonallocating(
                spec; have, want = :total, type_stability = :error,
                type_stability_level = :all)
            ordinary = prepare(spec; have, want = :total)
            for n in (0, 1, 2, 3, 40)
                @test k(logtheta, w, xsof(n), g0) == ordinary(logtheta, w, xsof(n), g0)
            end
            short = kernel_allocations(k, logtheta, w, xsof(8), g0)
            long = kernel_allocations(k, logtheta, w, xsof(400), g0)
            println("NONALLOCATING_ALLOC_BYTES\tscan_steps_", spec === F.SPEC ? "unpeeled" : "peeled",
                    "\t", short, "\t", long)
            @test short == long == 0
        end
        # The column `logsumexp` runs LogExpFunctions' own two stages, each into
        # a buffer: bit for bit its value.
        A = [0.1i - 0.3j for i in 1:4, j in 1:5]
        @test ReactiveKernels._LogSumExpPass(1)(A) ==
              reduce(LogExpFunctions._logsumexp_onepass_op, A; dims = 1,
                     init = (-Inf, 0.0))
        pairs = fill((NaN, NaN), 1, 5)
        @test ReactiveKernels._logsumexp_pass!(pairs, A) == ReactiveKernels._LogSumExpPass(1)(A)
        @test (x -> first(x) + log1p(last(x))).(pairs) == LogExpFunctions.logsumexp(A; dims = 1)
        # A step whose value the scan keeps fills a fresh array at every step,
        # so each kept row is its own.
        ordinary = prepare(F.ROWS; have = (:w, :xs, :g0), want = :rows)
        k = prepare_nonallocating(F.ROWS; have = (:w, :xs, :g0), want = :rows)
        for n in (1, 2, 5)
            rows = k(w, xsof(n), [1.0, 2.0, 3.0])
            @test rows == ordinary(w, xsof(n), [1.0, 2.0, 3.0])
            @test allunique(map(objectid, rows))
        end
        # A carry that holds the previous step's array beside the new one keeps
        # it: that step allocates at every step instead of alternating buffers.
        ordinary = prepare(F.SHIFT; have = (:w, :xs, :g0), want = :total)
        k = prepare_nonallocating(F.SHIFT; have = (:w, :xs, :g0), want = :total)
        for n in (1, 2, 3, 9)
            @test k(w, xsof(n), [1.0, 2.0, 3.0]) == ordinary(w, xsof(n), [1.0, 2.0, 3.0])
        end
    end

    @testset "a plate that builds a scan's next state refills two buffers" begin
        F = ScanPlateStepsFixture
        start = [0.3, -0.1, 0.7, 0.2]
        xsof(n) = [sin(0.7t) for t in 1:n]
        k = prepare_nonallocating(F.REGISTER; have = (:x, :start), want = :total)
        ordinary = prepare(F.REGISTER; have = (:x, :start), want = :total)
        for n in (0, 1, 2, 3, 40)
            @test k(xsof(n), start) == ordinary(xsof(n), start)
        end
        short = kernel_allocations(k, xsof(8), start)
        long = kernel_allocations(k, xsof(400), start)
        println("NONALLOCATING_ALLOC_BYTES\tscan_plate_register\t", short, "\t", long)
        @test short == long == 0
        # The step that runs before the loop allocates its plate's array once
        # per call. Every later step writes one of two buffers.
        k = prepare_nonallocating(F.HISTORY; have = (:x, :start, :seed), want = :total)
        ordinary = prepare(F.HISTORY; have = (:x, :start, :seed), want = :total)
        for n in (0, 1, 2, 3, 40)
            @test k(xsof(n), start, [0.1]) == ordinary(xsof(n), start, [0.1])
        end
        short = kernel_allocations(k, xsof(8), start, [0.1])
        long = kernel_allocations(k, xsof(400), start, [0.1])
        println("NONALLOCATING_ALLOC_BYTES\tscan_plate_history\t", short, "\t", long)
        @test short == long
        # A plate array the scan collects is its own at every step.
        k = prepare_nonallocating(F.ROWS; have = (:x, :start), want = :rows)
        ordinary = prepare(F.ROWS; have = (:x, :start), want = :rows)
        for n in (1, 2, 5)
            rows = k(xsof(n), start)
            @test rows == ordinary(xsof(n), start)
            @test allunique(map(objectid, rows))
        end
        # A plate whose cells can hold the carry allocates at every step.
        k = prepare_nonallocating(F.HELD; have = (:x, :start), want = :total)
        ordinary = prepare(F.HELD; have = (:x, :start), want = :total)
        for n in (1, 2, 3, 9)
            @test k(xsof(n), start) == ordinary(xsof(n), start)
        end
    end

    @testset "a step that sums over earlier steps still refills its plate's two buffers" begin
        # The generator's `sum` is a loop inside the step's statement; before,
        # the loop rule left such a scan whole and the plate's array was
        # allocated at every step.
        F = ScanPlateStepsFixture
        start = [0.3, -0.1, 0.7, 0.2]
        w = [0.2, -0.1, 0.05]
        seed = [0.1, -0.2, 0.3]
        xsof(n) = [sin(0.7t) for t in 1:n]
        for (label, spec) in (("lagged", F.LAGGED), ("growing", F.GROWING))
            k = prepare_nonallocating(spec; have = (:x, :start, :w, :seed), want = :total)
            ordinary = prepare(spec; have = (:x, :start, :w, :seed), want = :total)
            for n in (0, 1, 2, 3, 40)
                @test k(xsof(n), start, w, seed) == ordinary(xsof(n), start, w, seed)
            end
            short = kernel_allocations(k, xsof(8), start, w, seed)
            long = kernel_allocations(k, xsof(400), start, w, seed)
            println("NONALLOCATING_ALLOC_BYTES\tscan_plate_", label, "\t", short, "\t", long)
            @test short == long
        end
    end

    @testset "a dotted literal power preserves matrix structure" begin
        F = LiteralPowerFixture
        for x in F.structured_matrices()
            square = prepare_nonallocating(F.SQUARE, x)
            for a in (x, x .^ 2, x)
                expected = a .^ 2
                result = square(a)
                @test typeof(result) === typeof(expected)
                @test isequal(result, expected)
            end
        end
    end

    @testset "a dotted literal power allocates nothing" begin
        # `x .^ 2` broadcasts `literal_pow` over `^` and `Val(2)`, which Base
        # holds in two mutable `Ref`s: 16 B on every evaluation, and inside a
        # scan on every step (HmmGaussian and HmmExample in
        # ReactiveKernelsPPLExamples).
        F = LiteralPowerFixture
        x = [0.1, 0.2, 0.3]
        square = prepare_nonallocating(F.SQUARE, x)
        @test square(x) == x .^ 2
        @test kernel_allocations(square, x) == 0
        w = [1.0, 2.0, 3.0]
        k = prepare_nonallocating(F.TOP; have = (:x, :w), want = :total)
        @test k(x, w) == prepare(F.TOP; have = (:x, :w), want = :total)(x, w)
        @test kernel_allocations(k, x, w) == 0
        # The stable rewrite still reads the power as the source spells it:
        # `exp(x)^-2` is computed as `exp(-2x)` (a power of 1 or more stays a
        # power: `_rw_fused_power`).
        k = prepare_nonallocating(F.EXP; have = (:x,), want = :total)
        @test k(x) == prepare(F.EXP_STABLE; have = (:x,), want = :total)(x)
        @test kernel_allocations(k, x) == 0
        xsof(n) = [sin(0.7t) for t in 1:n]
        g0 = [0.1, -0.2, 0.3]
        have = (:w, :xs, :g0)
        k = @test_logs min_level = Logging.Warn prepare_nonallocating(
            F.SCAN; have, want = :total, type_stability = :error,
            type_stability_level = :all)
        ordinary = prepare(F.SCAN; have, want = :total)
        for n in (0, 1, 2, 3, 40)
            @test k(w, xsof(n), g0) == ordinary(w, xsof(n), g0)
        end
        short = kernel_allocations(k, w, xsof(8), g0)
        long = kernel_allocations(k, w, xsof(400), g0)
        println("NONALLOCATING_ALLOC_BYTES\tliteral_power_scan\t", short, "\t", long)
        @test short == long == 0
    end

    @testset "a traced helper's source stands only for its own method" begin
        # A more specific plain method is the one these arguments call, so the
        # generic method's recorded source must not replace it.
        spec = TracedDispatchFixture.SPEC
        ordinary = prepare(spec; have = (:x, :s), want = :out)
        k = prepare_nonallocating(spec; have = (:x, :s), want = :out)
        x = [cos(i) for i in 1:10]
        @test ordinary(x, 0.5) == sum(x .* 1.0)
        @test k(x, 0.5) == ordinary(x, 0.5)
    end

    @testset "postfix adjoint stays lazy inside broadcasts" begin
        spec = @kernel adjoint_broadcast(X::Matrix{Float64}, a::Vector{Float64}) = begin
            eta::Matrix{Float64} = X .+ a'
            out::Float64 = sum(eta)
        end
        reshape_spec = @kernel reshape_broadcast(X::Matrix{Float64}, a::Vector{Float64}) = begin
            eta::Matrix{Float64} = X .+ reshape(a, 1, length(a))
            out::Float64 = sum(eta)
        end
        ordinary = prepare(spec; have = (:X, :a), want = :out)
        ordinary_rs = prepare(reshape_spec; have = (:X, :a), want = :out)
        k = prepare_nonallocating(spec; have = (:X, :a), want = :out)
        k_rs = prepare_nonallocating(reshape_spec; have = (:X, :a), want = :out)
        X, a = randn(32, 3), randn(3)
        @test k(X, a) == ordinary(X, a) == k_rs(X, a) == ordinary_rs(X, a)
        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MaterializeStep, called_ops(k))
        steady(k, args...) = (k(args...); @allocated k(args...))
        small = steady(k, randn(32, 3), randn(3))
        large = steady(k, randn(200, 3), randn(3))
        println("NONALLOCATING_ALLOC_BYTES\tadjoint_broadcast_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\tadjoint_broadcast_large\t", large)
        @test small == large
        @test small <= 512
        # batch-size change reseeds the materialize cache with parity
        for n in (8, 64, 8, 200)
            Xn, an = randn(n, 3), randn(3)
            @test k(Xn, an) == ordinary(Xn, an)
        end
    end

    @testset "dims reductions with constant axes become destination steps" begin
        spec = @kernel rowmax_dims(m::Matrix{Float64}) = begin
            r::Vector{Float64} = vec(maximum(m; dims = 2))
            out::Float64 = sum(r)
        end
        # The mapped spelling reduces the same entries.
        squares = @kernel squared_dims(m::Matrix{Float64}, a::Float64) = begin
            rows::Vector{Float64} = vec(sum(abs2, m .- a; dims = 2))
            columns::Matrix{Float64} = maximum(abs, m; dims = 1)
            total::Float64 = sum(rows) + sum(columns)
        end
        k = prepare_nonallocating(squares; want = :total)
        for n in ((5, 4), (3, 7), (1, 1), (6, 2))
            m = [sin(i + 3j) for i in 1:n[1], j in 1:n[2]]
            @test k(m, 0.3) ≈ sum(sum(abs2, m .- 0.3; dims = 2)) + sum(maximum(abs, m; dims = 1)) rtol = 1e-14
            @test kernel_allocations(k, m, 0.3) == 0
        end
        colsum_spec = @kernel colsum_dims(m::Matrix{Float64}) = begin
            c::Vector{Float64} = vec(sum(m; dims = 1))
            out::Float64 = sum(c)
        end
        ordinary = prepare(spec; have = (:m,), want = :out)
        k = prepare_nonallocating(spec; have = (:m,), want = :out)
        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._RowReduceStep, called_ops(k))
        m = randn(64, 3)
        @test k(m) == ordinary(m)
        # Bit-identical to the plain reduction across sizes, including the
        # batch-size changes the guarded cache reseeds on.
        for n in (1, 5, 64, 257)
            mn = randn(n, 3)
            @test k(mn) == sum(vec(maximum(mn; dims = 2)))
        end
        steady(k, args...) = (k(args...); @allocated k(args...))
        # Julia 1.13's `@allocated` measures a splatted call through a fresh
        # closure, which compiles within the measurement on its first use
        # (644960 B here, then 32 B).
        steady(k, randn(2, 3))
        small = steady(k, randn(64, 3))
        large = steady(k, randn(257, 3))
        println("NONALLOCATING_ALLOC_BYTES\trowmax_dims_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\trowmax_dims_large\t", large)
        @test small == large
        @test small <= 512

        ordinary_cs = prepare(colsum_spec; have = (:m,), want = :out)
        k_cs = prepare_nonallocating(colsum_spec; have = (:m,), want = :out)
        @test k_cs(m) == ordinary_cs(m)
        @test any(op -> op isa ReactiveKernels._RowReduceStep, called_ops(k_cs))

        # Both wrapped operands have strided storage. A matching destination
        # is reused even when the input is displaced from its parent's start.
        reduction = ReactiveKernels._RowReduceStep(sum, 1)
        for A in (view(m, 2:2:64, :), reshape(view(vec(m), 7:18), 3, 4))
            dest = similar(sum(A; dims = 1))
            @test MutatingFunctions.apply!!(dest, reduction, A) === dest
            @test isequal(dest, sum(A; dims = 1))
        end

        collapsed = @kernel stream_sum(x::Array{Float64,3}) = begin
            r = dropdims(sum(x; dims = 3); dims = 3)
            total::Float64 = sum(abs2, r)
        end
        streams = prepare_nonallocating(collapsed; have = (:x,), want = :total)
        @test any(op -> op isa ReactiveKernels._RowReduceStep, called_ops(streams))
        for shape in ((2, 3, 4), (7, 1, 0), (0, 2, 3))
            x = reshape(sin.(1:prod(shape)), shape)
            @test streams(x) == sum(abs2, dropdims(sum(x; dims = 3); dims = 3))
        end
        singleton = @kernel singleton_sum(x::Vector{Float64}) = begin
            one_row = sum(view(x, 2:2); dims = 1)
            count::Int = ndims(one_row)
        end
        @test prepare_nonallocating(singleton; have = (:x,), want = :count)([1.0, 2.0]) == 1
    end

    @testset "running sums along a constant axis become destination steps" begin
        # `cumsum`/`cumprod` with a literal `dims` fill a buffer of their own
        # in the same order as the allocating call.
        cumsum_spec = @kernel cumsum_dims(m::Matrix{Float64}) = begin
            c::Matrix{Float64} = cumsum(m; dims = 2)
            p::Matrix{Float64} = cumprod(m; dims = 1)
            out::Float64 = sum(c) + sum(p)
        end
        ordinary = prepare(cumsum_spec; have = (:m,), want = :out)
        k = prepare_nonallocating(cumsum_spec; have = (:m,), want = :out)
        @test !any(source_entry, called_ops(k))
        @test count(op -> op isa ReactiveKernels._AccumulateStep, called_ops(k)) == 2
        for m in (randn(16, 3), randn(5, 7), randn(16, 3))
            @test k(m) == ordinary(m)
        end
        @test kernel_allocations(k, randn(16, 3)) == 0
    end

    @testset "running sums of a vector reuse one vector, with or without dims = 1" begin
        # Base defines `cumsum(v)` as `cumsum(v; dims = 1)`. Spelled with the
        # keyword, a vector missed the destination method the other spelling
        # fills and allocated its result on every call (snag
        # nonalloc-1d-cums-e804f1ed). Base sums floats pairwise, so the values
        # are compared exactly, past its 128-entry blocks.
        one_argument = @kernel running_vector(v::Vector{Float64}) = begin
            out::Float64 = sum(cumsum(exp.(v)) .* cumprod(v))
        end
        keyword = @kernel running_vector_dims(v::Vector{Float64}) = begin
            out::Float64 = sum(cumsum(exp.(v); dims = 1) .* cumprod(v; dims = 1))
        end
        totals = @kernel running_vector_result(v::Vector{Float64}) = begin
            out::Vector{Float64} = cumsum(v; dims = 1)
        end
        counts = @kernel running_counts(v::Vector{Int}) = begin
            out::Int = sum(cumsum(v; dims = 1))
        end
        beyond = @kernel running_past_last_axis(v::Vector{Float64}) = begin
            out::Float64 = sum(cumsum(v; dims = 2))
        end
        for spec in (one_argument, keyword)
            k = prepare_nonallocating(spec; have = (:v,), want = :out)
            ops = called_ops(k)
            @test !any(source_entry, ops)
            @test cumsum in ops && cumprod in ops
            @test !any(op -> op isa ReactiveKernels._AccumulateStep, ops)
            for n in (5, 300, 1, 0, 129)
                v = [1 + 0.1 * sin(i) for i in 1:n]
                # One loop may add the entries in another order than `sum` does.
                @test k(v) ≈ sum(cumsum(exp.(v)) .* cumprod(v)) rtol = 1e-14
            end
            @test kernel_allocations(k, [1 + 0.1 * sin(i) for i in 1:300]) == 0
        end
        k = prepare_nonallocating(totals; have = (:v,), want = :out)
        v = [sin(i) for i in 1:1000]
        @test k(v) == cumsum(v) && v == [sin(i) for i in 1:1000]
        @test prepare_nonallocating(counts; have = (:v,), want = :out)([3, 1, 2]) == 13
        @test prepare_nonallocating(beyond; have = (:v,), want = :out)(v) == sum(v)
    end

    @testset "a gather by an integer index matrix becomes a destination step" begin
        # Before, an index matrix left the whole statement to one opaque
        # allocating call, the running product beside it included. The
        # running product reads `1 .- h[W]` in its own loop, through `W`; the
        # sum's operand `U[D]` is a gather step of its own.
        spec = @kernel index_matrix_scan(h::Vector{Float64}, W::Matrix{Int},
                D::Matrix{Int}) = begin
            U = cumprod(1 .- h[W]; dims = 2)
            R = sum(U[D]; dims = 2)
            score = sum(abs2, R)
        end
        data(n, m) = ([0.1 + 0.05 * sin(t) for t in 1:n],
            [min(c + j - 1, n) for c in 1:n, j in 1:m],
            [t - l >= 1 ? l * n + t - l : 1 for t in 1:n, l in 0:(m - 1)])
        reference(h, W, D) = sum(abs2, sum(cumprod(1 .- h[W]; dims = 2)[D]; dims = 2))
        ordinary = prepare(spec; have = (:h, :W, :D), want = :score)
        k = prepare_nonallocating(spec; have = (:h, :W, :D), want = :score)
        ops = called_ops(k)
        @test !any(source_entry, ops)
        @test count(op -> op isa ReactiveKernels._GatherStep, ops) == 1
        @test count(op -> op isa ReactiveKernels._AccumulateStep, ops) == 1
        @test !any(op -> op isa ReactiveKernels._MaterializeStep, ops)
        for (n, m) in ((7, 3), (12, 5), (7, 3), (1, 1))
            h, W, D = data(n, m)
            @test k(h, W, D) == ordinary(h, W, D) == reference(h, W, D)
        end
        @test kernel_allocations(k, data(12, 5)...) == 0
        h, W, D = data(12, 5)
        W[2, 3] = 13
        @test_throws BoundsError k(h, W, D)
    end

    @testset "the gather step reads an index array of any rank in place" begin
        op = ReactiveKernels._GatherStep()
        x = collect(1.0:10.0)
        I2 = [3 1; 10 2; 4 4]
        cache = zeros(3, 2)
        @test MutatingFunctions.apply!!(cache, op, x, I2) === cache
        @test cache == x[I2]
        # A matrix read at linear indices, by a three-dimensional index.
        A = reshape(collect(1.0:12.0), 3, 4)
        I3 = reshape([12, 1, 5, 7, 2, 2, 9, 11], 2, 2, 2)
        c3 = zeros(2, 2, 2)
        @test MutatingFunctions.apply!!(c3, op, A, I3) === c3 && c3 == A[I3]
        # Another shape reseeds through the twin; a Bool mask keeps the view.
        other = MutatingFunctions.apply!!(zeros(2, 3), op, x, I2)
        @test other == x[I2] && size(other) == (3, 2)
        mask = reshape([true, false, true, true], 2, 2)
        B = reshape(collect(1.0:4.0), 2, 2)
        @test MutatingFunctions.apply!!(zeros(3), op, B, mask) == B[mask]
        @test_throws BoundsError MutatingFunctions.apply!!(zeros(3, 2), op, x, [3 1; 11 2; 4 4])
        @test_throws BoundsError MutatingFunctions.apply!!(zeros(3, 2), op, x, [3 1; 0 2; 4 4])
    end

    @testset "the gather step reads one index per axis in place" begin
        # `x[i, j]` with a scalar, range, colon or integer vector for each axis
        # fills the cache in the result's memory order, also from a reshaped
        # view (read by linear index) and over three axes.
        op = ReactiveKernels._GatherStep()
        X = reshape(collect(1.0:20.0), 4, 5)
        R = reshape(view(collect(0.0:40.0), 2:21), 4, 5)
        Y = reshape(collect(1.0:24.0), 2, 3, 4)
        cases = Any[(x, idx) for x in (X, R)
                 for idx in (([4, 1, 4], 2), (3, :), ([2, 2], :), (2:3, [5, 1]), (:, 1),
                             ([1, 4], 2:2), (Int[], :))]
        append!(cases, [(Y, ([2, 1], 3, [4, 4, 1])), (Y, (1, :, 2)), (Y, (:, [3], 4))])
        for (x, idx) in cases
            expected = x[idx...]
            cache = zeros(size(expected))
            @test MutatingFunctions.apply!!(cache, op, x, idx...) === cache
            @test cache == expected
        end
        # Every index is checked before an entry is read.
        @test_throws BoundsError MutatingFunctions.apply!!(zeros(2), op, X, [5, 1], 2)
        @test_throws BoundsError MutatingFunctions.apply!!(zeros(5), op, X, 0, :)
        @test_throws BoundsError MutatingFunctions.apply!!(zeros(2), op, X, 2:3, 6)
        # A cache of another shape returns a new result; a Bool index takes
        # the view.
        @test MutatingFunctions.apply!!(zeros(3), op, X, [1, 2], 3) == X[[1, 2], 3]
        @test MutatingFunctions.apply!!(zeros(2, 5), op, X,
                                        [true, false, true, false], :) == X[[1, 3], :]
        gather_bytes(cache, x, i, j) = @allocated MutatingFunctions.apply!!(cache, op, x, i, j)
        I = [4, 1, 4]
        cache = zeros(3, 5)
        gather_bytes(cache, R, I, :)
        @test gather_bytes(cache, R, I, :) == 0
    end

    @testset "a running sum reads an elementwise operand in its own loop" begin
        # The scan computes each entry of its broadcast operand where it reads
        # it: no buffer and no pass for the operand. A column vector and a row
        # extrude along the matrix as in Base's broadcast.
        spec = @kernel scan_of_broadcast(A::Matrix{Float64}, c::Vector{Float64},
                r::Matrix{Float64}, s::Float64) = begin
            P = cumprod(1 .- s .* A; dims = 2)
            Q = cumsum(exp.(A) .* c .+ r; dims = 1)
            total = sum(P) + sum(Q)
        end
        ordinary = prepare(spec; have = (:A, :c, :r, :s), want = :total)
        k = prepare_nonallocating(spec; have = (:A, :c, :r, :s), want = :total)
        ops = called_ops(k)
        @test count(op -> op isa ReactiveKernels._AccumulateStep, ops) == 2
        @test !any(op -> op isa ReactiveKernels._MaterializeStep, ops)
        data(m, n) = ([0.1 * sin(i + 3j) for i in 1:m, j in 1:n],
                      [cos(i) for i in 1:m], [0.5 * j for _ in 1:1, j in 1:n], 0.7)
        for (m, n) in ((5, 4), (1, 1), (3, 7), (0, 3), (2, 0), (5, 4))
            args = data(m, n)
            @test k(args...) === ordinary(args...)
            A, c, r, s = args
            @test k(args...) === sum(cumprod(1 .- s .* A; dims = 2)) +
                                 sum(cumsum(exp.(A) .* c .+ r; dims = 1))
        end
        @test kernel_allocations(k, data(5, 4)...) == 0
    end

    @testset "a gathered operand of a broadcast is read through its index array" begin
        # `x[I]` inside a broadcast is an index gather the broadcast's loop
        # reads, not a copy made first; it still checks every index first.
        spec = @kernel gathered_operand(x::Vector{Float64}, I::Vector{Int},
                J::Matrix{Int}) = begin
            u = exp.(x[I]) .+ 1
            v = x[J] .* 2
            total = sum(u) + sum(v)
        end
        ordinary = prepare(spec; have = (:x, :I, :J), want = :total)
        k = prepare_nonallocating(spec; have = (:x, :I, :J), want = :total)
        @test !any(op -> op isa ReactiveKernels._GatherStep, called_ops(k))
        x = collect(0.1:0.1:1.0)
        for (I, J) in (([3, 1, 10, 3], [2 4; 4 9; 1 1]), (Int[], zeros(Int, 0, 2)),
                       ([7], fill(5, 1, 1)))
            @test k(x, I, J) === ordinary(x, I, J)
        end
        @test kernel_allocations(k, x, [3, 1, 10, 3], [2 4; 4 9; 1 1]) == 0
        @test_throws BoundsError k(x, [3, 11], [1 1])
        @test_throws BoundsError k(x, [3, 1], [1 0])
        # A logical mask is a gather step of its own, as before.
        masked = @kernel masked_operand(x::Vector{Float64}, m::Vector{Bool}) = begin
            total = sum(x[m] .+ 1)
        end
        km = prepare_nonallocating(masked; have = (:x, :m), want = :total)
        m = Vector{Bool}(isodd.(1:10))
        @test km(x, m) == sum(x[m] .+ 1)
    end

    @testset "an index gather reads x[I] in place and checks I first" begin
        x = collect(1.0:10.0)
        I = [3 1; 10 2; 4 4]
        g = ReactiveKernels._IndexGather(x, I)
        @test size(g) == size(I) && g == x[I] && copy(g) == x[I]
        @test copy(g) isa Matrix{Float64}
        # Indexed as the index array is: by linear index, by one index per
        # axis, with trailing singletons, each read checked against `I`.
        @test IndexStyle(g) == IndexLinear()
        @test g[5] == x[I][5] && g[2, 1] == x[I][2, 1] && g[3, 2, 1] == x[I][3, 2]
        @test_throws BoundsError g[4, 1]
        @test_throws BoundsError g[7]
        @test sum(g; dims = 1) == sum(x[I]; dims = 1)
        @test ReactiveKernels._IndexGather(reshape(x, 2, 5), [10, 1]) == [10.0, 1.0]
        @test_throws BoundsError ReactiveKernels._IndexGather(x, [1, 11])
        @test_throws BoundsError ReactiveKernels._IndexGather(x, [0])
        @test_throws ArgumentError ReactiveKernels._IndexGather(x, [true, false])
        for bad in (typemin(Int), typemax(Int), -1, 11, typemin(Int) + 1)
            @test_throws BoundsError ReactiveKernels._IndexGather(x, [1 bad; 2 3])
        end
        @test ReactiveKernels._IndexGather(Float64[], Int[]) == Float64[]
        @test_throws BoundsError ReactiveKernels._IndexGather(Float64[], [1])
        # The dense check against the plain range test, including empty
        # ranges and the extreme integers on both sides of each bound.
        inbounds = ReactiveKernels._indices_in_bounds
        values = [typemin(Int), typemin(Int) + 1, -2, -1, 0, 1, 2, 3, 9, 10, 11,
                  typemax(Int) - 1, typemax(Int)]
        for lo in (-1, 0, 1, 2, 10), hi in (-2, 0, 1, 9, 10, 11), v in values
            for idx in (Int[], [v], [1 v; v 1], fill(v, 5, 3))
                @test inbounds(idx, lo, hi) == all(i -> lo <= i <= hi, idx)
            end
        end
        for t in 1:200
            r, c = t % 10, t % 6
            idx = reshape([Int(hash((t, k)) % 17) - 3 for k in 1:(r * c)], r, c)
            @test inbounds(idx, 1, 10) == all(i -> 1 <= i <= 10, idx)
        end
        @test Base.mightalias(x, g) && Base.mightalias(I, g)
        @test !Base.mightalias(copy(x), g)
        # A scan whose broadcast operand reads the scan's own buffer is
        # computed by its call, not over the buffer it reads.
        op = ReactiveKernels._AccumulateStep(cumprod, 2)
        cache = [0.1 * i + 0.01 * j for i in 1:3, j in 1:4]
        before = copy(cache)
        bc = Base.Broadcast.broadcasted(-, 1, cache)
        result = MutatingFunctions.apply!!(cache, op, bc)
        @test result == cumprod(1 .- before; dims = 2) && result !== cache
        @test cache == before
        fresh = zeros(3, 4)
        @test MutatingFunctions.apply!!(fresh, op, bc) === fresh
        @test fresh == cumprod(1 .- before; dims = 2)
        @test MutatingFunctions.apply!!(zeros(3, 2), op,
            ReactiveKernels._IndexGather(x, I)) == cumprod(x[I]; dims = 2)
    end

    @testset "a chain of scans, hcat and a broadcast is one row sweep" begin
        # The table combines two running products, a leading
        # column, and a broadcast against a column and a row. Only `Wt` has a
        # buffer; `U`, the second product and `P` are computed in its loop.
        spec = @kernel sweep_chain(h::Vector{Float64}, W::Matrix{Int},
                a::Vector{Float64}, r::Matrix{Float64}) = begin
            k = h[1]
            U = cumprod(1 .- h[W]; dims = 2)
            P = hcat(ones(size(U, 1)), cumprod(1 .- k .* U; dims = 2))
            Wt = (a .* P) .* r
            score = sum(Wt)
        end
        function reference(h, W, a, r)
            U = cumprod(1 .- h[W]; dims = 2)
            P = hcat(ones(size(U, 1)), cumprod(1 .- h[1] .* U; dims = 2))
            sum((a .* P) .* r)
        end
        data(n, m) = ([0.1 + 0.05 * sin(t) for t in 1:max(n, 2)],
            [min(c + j - 1, n) for c in 1:n, j in 1:m],
            [1.0 + 0.1 * c for c in 1:n],
            [j / (m + 1) for _ in 1:1, j in 1:(m + 1)])
        ordinary = prepare(spec; have = (:h, :W, :a, :r), want = :score)
        kernel = prepare_nonallocating(spec; have = (:h, :W, :a, :r), want = :score)
        ops = called_ops(kernel)
        @test count(op -> op isa ReactiveKernels._SweepStep, ops) == 1
        @test !any(op -> op isa Union{ReactiveKernels._AccumulateStep,
                                      ReactiveKernels._ConcatenateStep}, ops)
        # One row, no lag columns, no rows; then back to the first shape.
        for (n, m) in ((7, 3), (12, 5), (1, 1), (1, 4), (5, 0), (0, 3), (7, 3))
            args = data(n, m)
            @test kernel(args...) == ordinary(args...) == reference(args...)
        end
        @test kernel_allocations(kernel, data(12, 5)...) == 0
        h, W, a, r = data(7, 3)
        W[2, 3] = 9
        @test_throws BoundsError kernel(h, W, a, r)
        @test_throws DimensionMismatch kernel(data(7, 3)[1:3]..., ones(1, 3))
    end

    @testset "a row sweep reads a scan extruded along either axis" begin
        # `V` is read by the outer broadcast, `cumprod(y)` by a nested one:
        # Base evaluates `exp.(...)` at the indices of the whole broadcast,
        # and extrudes only its operand.
        spec = @kernel sweep_extruded(x::Matrix{Float64}, y::Matrix{Float64},
                M::Matrix{Float64}) = begin
            V = cumsum(x .* 2; dims = 2)
            Z = V .* M .+ exp.(cumprod(y; dims = 2))
            score = sum(abs2, Z)
        end
        reference(x, y, M) =
            sum(abs2, cumsum(x .* 2; dims = 2) .* M .+ exp.(cumprod(y; dims = 2)))
        ordinary = prepare(spec; have = (:x, :y, :M), want = :score)
        kernel = prepare_nonallocating(spec; have = (:x, :y, :M), want = :score)
        @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(kernel)) == 1
        for (xs, ys, (m, n)) in (((1, 3), (4, 1), (4, 3)), ((4, 3), (4, 3), (4, 3)),
                                 ((4, 1), (1, 3), (4, 3)), ((1, 1), (1, 1), (1, 1)))
            x = [0.3 + 0.1 * i - 0.05 * j for i in 1:xs[1], j in 1:xs[2]]
            y = [0.9 - 0.02 * i * j for i in 1:ys[1], j in 1:ys[2]]
            M = [sin(i + 3j) for i in 1:m, j in 1:n]
            @test kernel(x, y, M) == ordinary(x, y, M) == reference(x, y, M)
        end
    end

    @testset "queries on a dotted intermediate still see a matrix" begin
        spec = @kernel sweep_metadata(x::Matrix{Float64}) = begin
            U = cumsum(x; dims = 2)
            B = U .* 2
            P = hcat(ones(size(B, 1)), B)
            score = sum(P) + one(eltype(B))
        end
        kernel = prepare_nonallocating(spec; have = (:x,), want = :score)
        # The scan can still join the dotted call that fills B.
        @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(kernel)) == 1
        for x in (ones(3, 4), zeros(0, 3), ones(2, 0))
            B = cumsum(x; dims = 2) .* 2
            @test kernel(x) == sum(hcat(ones(size(B, 1)), B)) + one(eltype(B))
            @test kernel_allocations(kernel, x) == 0
        end
    end

    @testset "an empty broadcast cannot skip an earlier exception" begin
        spec = @kernel sweep_empty(x::Matrix{Float64}, y::Matrix{Float64}) = begin
            U = cumsum(log.(x); dims = 2)
            Z = U .+ y
            score = sum(Z)
        end
        ordinary = prepare(spec; have = (:x, :y), want = :score)
        kernel = prepare_nonallocating(spec; have = (:x, :y), want = :score)
        for (x, y) in ((ones(1, 4), zeros(0, 4)), (ones(3, 1), zeros(3, 0)))
            @test kernel(x, y) == ordinary(x, y) == 0.0
            @test_throws DomainError ordinary(-x, y)
            @test_throws DomainError kernel(-x, y)
        end
    end

    @testset "a value read twice keeps its step" begin
        spec = @kernel sweep_shared(x::Matrix{Float64}) = begin
            U = cumsum(x; dims = 2)
            V = cumprod(U .* 0.5; dims = 2)
            score = sum(V) + sum(U)
        end
        kernel = prepare_nonallocating(spec; have = (:x,), want = :score)
        ops = called_ops(kernel)
        @test count(op -> op isa ReactiveKernels._AccumulateStep, ops) == 2
        @test !any(op -> op isa ReactiveKernels._SweepStep, ops)
        x = [0.5 + 0.1 * i * j for i in 1:4, j in 1:3]
        U = cumsum(x; dims = 2)
        @test kernel(x) == sum(cumprod(U .* 0.5; dims = 2)) + sum(U)
    end

    @testset "sweep values compute Base's scans and hcat" begin
        A = [0.1 * sin(i + 2j) for i in 1:4, j in 1:3]
        s = ReactiveKernels._SweepScan(Base.mul_prod, Base.Broadcast.broadcasted(-, 1, A))
        expected = cumprod(1 .- A; dims = 2)
        @test size(s) == (4, 3) && eltype(s) == Float64
        @test copy(s) == expected && copy(s) isa Matrix{Float64} && s[3, 2] == expected[3, 2]
        h = ReactiveKernels._SweepHcat(ones(4), s, A)
        @test size(h) == (4, 7) && copy(h) == hcat(ones(4), expected, A)
        @test_throws DimensionMismatch ReactiveKernels._SweepHcat(ones(3), s)
        @test Base.mightalias(A, h) && !Base.mightalias(copy(A), h)
        step = ReactiveKernels._SweepStep()
        cache = zeros(4, 7)
        @test MutatingFunctions.apply!!(cache, step, h) === cache && cache == copy(h)
        # A sweep that reads its own destination is computed by its call.
        cache = copy(A)
        result = MutatingFunctions.apply!!(cache, step, ReactiveKernels._SweepScan(Base.add_sum, cache))
        @test result == cumsum(A; dims = 2) && result !== cache && cache == A
        # Another shape reseeds through the call.
        @test MutatingFunctions.apply!!(zeros(2, 2), step, s) == expected
    end

    @testset "a row sweep gives Base's entries for any number of rows" begin
        # The loop takes the rows in blocks and keeps one running value per row
        # of a block, so check no rows, one, and both sides of whole blocks.
        # Compare bits: a row adds its entries in order, and -0.0, Inf and NaN
        # come out as Base computes them.
        RK, bc = ReactiveKernels, Base.Broadcast.broadcasted
        same(a, b) = typeof(a) === typeof(b) && size(a) == size(b) && all(map(===, a, b))
        add(x) = RK._SweepScan(Base.add_sum, x)
        multiply(x) = RK._SweepScan(Base.mul_prod, x)
        B = RK._SWEEP_BLOCK
        for m in (0, 1, 2, B - 1, B, B + 1, 2B, 2B + 3)
            x, y = [sin(3.0i) for i in 1:m], [cos(5.0i) for i in 1:m]
            A = [sin(i + 7.0j) for i in 1:m, j in 1:3]
            if m > 4
                x[1:5] = [-0.0, Inf, NaN, -Inf, 1e300]
                y[1:5] = [-0.0, -Inf, 1.0, Inf, 1e300]
            end
            single, whole, none = Float32.(y), [mod(i, 5) for i in 1:m], zeros(m, 0)
            # Arrays alone, a broadcast, a scan, an `hcat`, no columns, and
            # pieces that convert.
            @test same(copy(add(RK._SweepHcat(x, A, y))), cumsum(hcat(x, A, y); dims = 2))
            @test same(copy(multiply(RK._SweepHcat(none, x, none, A, none))),
                       cumprod(hcat(none, x, none, A, none); dims = 2))
            inner = hcat(y, cumprod(1 .- A; dims = 2), A .* x)
            lazy = RK._SweepHcat(y, multiply(bc(-, 1, A)), bc(*, A, x))
            @test same(copy(lazy), inner)
            @test same(copy(add(RK._SweepHcat(lazy, x, lazy))), cumsum(hcat(inner, x, inner); dims = 2))
            @test same(copy(add(RK._SweepHcat(single, whole, A))), cumsum(hcat(single, whole, A); dims = 2))
            @test same(copy(multiply(RK._SweepHcat(single, single))), cumprod(hcat(single, single); dims = 2))
            # Two of them in one dotted call, each with its own columns.
            left, right = hcat(x, A), hcat(A, y)
            twice = bc(+, add(RK._SweepHcat(x, A)), bc(*, 2, multiply(RK._SweepHcat(A, y))))
            @test same(RK._SweepStep()(twice), cumsum(left; dims = 2) .+ 2 .* cumprod(right; dims = 2))
            m == 0 && continue
            # Repeated along either axis, the entries are not the block's own.
            for (r, c) in ((1:1, 1:4), (1:m, 1:1), (1:1, 1:1))
                few = left[r, c]
                part = c == 1:4 ? RK._SweepHcat(few[:, 1], few[:, 2:4]) : RK._SweepHcat(few[:, 1])
                nested = RK._SweepHcat(part, few[:, 1:0])
                @test same(RK._SweepStep()(bc(-, right, add(nested))), right .- cumsum(few; dims = 2))
            end
            full = add(RK._SweepHcat(x, A))
            @test full[m, 3] === cumsum(left; dims = 2)[m, 3] && full[1, 1] === left[1, 1]
        end
    end

    @testset "a running sum's own call has Base's values and type" begin
        for f in (cumsum, cumprod), d in (1, 2, 3),
                A in (randn(5, 4), randn(Float32, 3, 7), zeros(0, 3), zeros(2, 0), ones(1, 1))
            op = ReactiveKernels._AccumulateStep(f, d)
            expected = f(A; dims = d)
            result = @inferred op(A)
            @test result == expected && typeof(result) === typeof(expected)
            @test result !== A
        end
    end

    @testset "a reduction's destination check allocates nothing on any axis" begin
        # Base's `reduced_indices` with the step's `dims` boxes for the second
        # axis of a matrix (80 B a call on Julia 1.10).
        function reduce_bytes(cache, op, A)
            MutatingFunctions.apply!!(cache, op, A)
            @allocated MutatingFunctions.apply!!(cache, op, A)
        end
        for d in (1, 2, (1, 2))
            op = ReactiveKernels._RowReduceStep(sum, d)
            A = randn(6, 4)
            cache = sum(A; dims = d)
            @test reduce_bytes(cache, op, A) == 0
            @test cache == sum(A; dims = d)
        end
        @test_throws ArgumentError MutatingFunctions.apply!!(zeros(1, 4),
            ReactiveKernels._RowReduceStep(sum, 0), randn(6, 4))
    end

    @testset "port-valued dims keep the fallback" begin
        dyn_spec = @kernel rowmax_dyn(m::Matrix{Float64}, d::Int) = begin
            r::Vector{Float64} = vec(maximum(m; dims = d))
            out::Float64 = sum(r)
        end
        m = randn(16, 3)

        ordinary_dyn = prepare(dyn_spec; have = (:m, :d), want = :out)
        k_dyn = prepare_nonallocating(dyn_spec; have = (:m, :d), want = :out)
        @test k_dyn(m, 2) == ordinary_dyn(m, 2)
        @test any(source_entry, called_ops(k_dyn))
        @test !any(op -> op isa ReactiveKernels._RowReduceStep, called_ops(k_dyn))
    end

    @testset "a traced column reduction shared by the plate reuses its buffer" begin
        k = prepare_nonallocating(TracedStepsFixture.COLUMN_TOTAL; want = :total)
        for n in (2, 5, 1)
            A = reshape(collect(1.0:3n), 3, n)
            columns = [n, 1, n]
            @test k(A, columns) == sum(sum(A; dims = 1)[columns])
            @test kernel_allocations(k, A, columns) == 0
            @test k(A, Int[]) == 0.0
        end
    end

    @testset "authored plates keep exact pointwise semantics" begin
        # An untyped plate body materializes through an eltype-`Any` cache in
        # both execution paths, so only value semantics are pinned here; the
        # zero-allocation plate coverage for typed (Float64-endpoint) bodies
        # is exercised on the real MNIST graph in test_nonallocating_mnist.jl.
        spec = @kernel plated(x::Vector{Float64}) = begin
            terms = plate(x) do value
                value * value
            end
            total::Float64 = sum(terms)
        end
        k = prepare_nonallocating(spec; have = (:x,), want = :total)
        ordinary = prepare(spec; have = (:x,), want = :total)
        pointwise = prepare(spec; have = (:x,), want = :terms)
        x = rand(64)
        # Both kernels lower the same native program: the summed plate folds
        # into an accumulator loop, so the non-allocating total is bit-exactly
        # the ordinary one. Against `sum` of the materialized pointwise values
        # only association differs.
        @test k(x) == ordinary(x)
        @test isapprox(k(x), sum(pointwise(x)); rtol = 1e-12)
        for n in (64, 16, 256)
            xn = rand(n)
            @test k(xn) == ordinary(xn)
        end
    end

    @testset "a PreparedKernel reuses its selected plan" begin
        g = Graph()
        x = value!(g, :x, Vector{Float64})
        copied = value!(g, :copied, Vector{Float64})
        add!(g, x => copied, copy)
        prepared = prepare(g; have = (x,), want = (copied,))
        k = prepare_nonallocating(prepared)
        @test k isa NonAllocatingKernel
        @test k([1.0, 2.0]) == [1.0, 2.0]
        @test [r.id for r in k.plan.recipes] == [r.id for r in prepared.plan.recipes]
    end

    @testset "decomposition resolves the authoring module's own bindings" begin
        # A shadowed `vcat`: the decomposed step must call the module's
        # binding, never a name-based Base.vcat guess.
        parity = ShadowedVcatFixture.check_parity()
        @test parity
        # A non-const global in the captured source keeps the whole-recipe
        # fallback and stays correct.
        @test NonConstGlobalFixture.check_parity()
    end

    @testset "a composed child's sources decompose under its formal names" begin
        # A child's recipes read its formals (`A * w`) over the caller's
        # values (`X`, `b`): decomposition binds the source closure's
        # parameter names, never the input values' names. The formal
        # `na_child_scale` reads the caller's `s`, not the const binding of
        # that name, exactly as the child's closure does.
        spec = @kernel na_child_caller(X::Matrix{Float64}, b::Vector{Float64},
                                       x::Vector{Float64}, s::Float64) = begin
            fit::Float64 = na_child_product(X, b)
            scaled::Float64 = na_child_scaled(x, s)
            total::Float64 = fit + scaled
        end
        steady(k, args...) = (k(args...); k(args...); @allocated k(args...))
        data(n) = (rand(n, 3), rand(3), rand(n), 0.5)

        ordinary = prepare(spec; have = (:X, :b, :x, :s), want = :total)
        k = prepare_nonallocating(spec; have = (:X, :b, :x, :s), want = :total)
        args = data(8)
        @test k(args...) == ordinary(args...)
        @test !any(source_entry, called_ops(k))
        @test any(op -> op isa ReactiveKernels._MatMulStep, called_ops(k))

        small = steady(k, data(8)...)
        large = steady(k, data(200)...)
        println("NONALLOCATING_ALLOC_BYTES\tcomposed_child_small\t", small)
        println("NONALLOCATING_ALLOC_BYTES\tcomposed_child_large\t", large)
        @test small == large
        @test small <= 512
    end

    @testset "a recipe with several outputs" begin
        g = Graph()
        x = value!(g, :x, Float64)
        y = value!(g, :y, Float64)
        z = value!(g, :z, Float64)
        add!(g; inputs = x, outputs = (y, z), op = x -> (x + 1, x + 2))
        k = prepare_nonallocating(plan(g; have = (x,), want = (y, z)))
        @test k(1.5) == (2.5, 3.5)
        both(k, x) = sum(k(x))
        steady(k, x) = (both(k, x); both(k, x); @allocated both(k, x))
        @test steady(k, 1.5) == 0
    end

    @testset "partitioned lane gathers reuse their cache" begin
        gather = ReactiveKernels._LaneGather()
        n = Ref(4)
        x = [10.0, 20.0, 30.0, 40.0]
        lanes = [3, 1, 4]
        cache = Vector{Float64}(undef, 3)
        out = MutatingFunctions.apply!!(cache, gather, x, lanes, n)
        @test out === cache
        @test out == x[lanes]
        # A singleton argument fills (the twin's `x[ones(...)]` branch),
        # even for out-of-range lane indices that would throw on a gather.
        solo = [7.0]
        fill_cache = Vector{Float64}(undef, 2)
        filled = MutatingFunctions.apply!!(fill_cache, gather, solo, [9, 9], n)
        @test filled === fill_cache
        @test filled == [7.0, 7.0]
        # A lane-count change resizes the owned destination.
        wrong = Vector{Float64}(undef, 1)
        @test MutatingFunctions.apply!!(wrong, gather, x, lanes, n) === wrong
        @test wrong == x[lanes]
        @test MutatingFunctions.apply!!(wrong, gather, solo, [9, 9], n) === wrong
        @test wrong == [7.0, 7.0]
        # The twin's errors survive the rule unchanged.
        @test_throws DimensionMismatch MutatingFunctions.apply!!(
            cache, gather, [1.0, 2.0], lanes, n)
        @test_throws DimensionMismatch gather([1.0, 2.0], lanes, n)
        oob_cache = Vector{Float64}(undef, 2)
        @test_throws BoundsError MutatingFunctions.apply!!(
            oob_cache, gather, x, [1, 99], n)
        # Bool lanes take the twin's mask selection, never positional indexing.
        mask = [true, false, true, false]
        @test MutatingFunctions.apply!!(cache, gather, x, mask, n) ==
            gather(x, mask, n) == [10.0, 30.0]
        # One bound row takes every cell of a longer vector, or none of them.
        for lanes in ([1], Int[])
            whole = isempty(lanes) ? Float64[] : x
            @test MutatingFunctions.apply!!(zeros(1), gather, x, lanes, Ref(1)) == whole
            @test MutatingFunctions.apply_fixed!!(zeros(1), gather, x, lanes, Ref(1)) == whole
            @test gather(x, lanes, Ref(1)) == whole
        end
        # Scalar arguments pass through untouched.
        @test MutatingFunctions.apply!!(cache, gather, 2.0, lanes, n) == 2.0
        # Steady-state reuse allocates nothing.
        @test (@allocated MutatingFunctions.apply!!(cache, gather, x, lanes, n)) == 0
    end

    @testset "read-only parameter gathers never become writable caches" begin
        spec = @kernel parameter_gather(packed::Vector{Float64}, idx::Vector{Int}) = begin
            block = view(packed, 3:5)
            selected = ReactiveKernels._readonly_gather(block, idx)
            total::Float64 = sum(selected)
        end
        idx = [3, 1, 3, 2]
        k = prepare_nonallocating(spec; have = (:packed, :idx),
            want = (:selected, :total), bound = (; idx))
        packed = [90.0, 80.0, 1.0, 2.0, 3.0, 70.0]
        original = copy(packed)
        selected, total = k(packed)
        @test selected isa SubArray
        @test Base.mightalias(selected, packed)
        @test selected == [3.0, 1.0, 3.0, 2.0]
        @test total == 9.0
        changed = packed .+ 10
        changed_original = copy(changed)
        next_selected, next_total = k(changed)
        @test next_selected == [13.0, 11.0, 13.0, 12.0]
        @test next_total == 49.0
        @test selected == [3.0, 1.0, 3.0, 2.0]
        @test packed == original
        @test changed == changed_original
        @test idx == [3, 1, 3, 2]
        @test k(packed) == (selected, total)
    end

    @testset "partitioned plates stay allocation-free end to end" begin
        isdefined(@__MODULE__, :BranchPartition) ||
            include("fixtures/branch_partition.jl")
        C = BranchPartition
        x = [0.5, 1.5, 2.0, 0.25, 3.0, 1.25, 0.75]
        y = [1.0, -2.0, 0.5, -1.0, 2.0, -0.5, 1.5]
        reference = sum(yi > 0 ? log(xi * yi) : xi - 1.0
                        for (xi, yi) in zip(x, y))
        k = prepare_nonallocating(C.guarded; have = (:x, :y), want = :total,
                                  bound = (; y))
        @test any(op -> op isa ReactiveKernels._LaneGather, called_ops(k))
        @test k(x) ≈ reference
        # The ordinary gather returns a view; the non-allocating cache must
        # never retain that view and overwrite the caller's input on reuse.
        original = copy(x)
        @test k(x) ≈ reference
        @test x == original
        changed = reverse(copy(x))
        changed_original = copy(changed)
        changed_reference = sum(yi > 0 ? log(xi * yi) : xi - 1.0
                                for (xi, yi) in zip(changed, y))
        @test k(changed) ≈ changed_reference
        @test changed == changed_original
        @test k(x) ≈ reference
        @test x == original
        allocated = kernel_allocations(k, x)
        println("NONALLOCATING_ALLOC_BYTES\tlane_gather\t", allocated)
        @test allocated == 0
        # So does one bound row, whose arms gather the whole live vector or none.
        for y in ([2.0], [-2.0])
            one = ReactiveKernels._with_branch_arms(:all) do
                prepare_nonallocating(C.guarded; have = (:x, :y), want = :total,
                                      bound = (; y))
            end
            @test any(op -> op isa ReactiveKernels._LaneGather, called_ops(one))
            @test one([0.5]) ≈ (only(y) > 0 ? log(0.5 * only(y)) : -0.5)
            @test kernel_allocations(one, [0.5]) == 0
            @test one(x) ≈ sum(only(y) > 0 ? log(xi * only(y)) : xi - 1.0 for xi in x)
        end
    end
end

# A helper whose type parameter has the name of a module constant.
module HiddenTypeFixture
using ReactiveKernels
const T = Float32
@traceable hidden_levels(x::Vector{T}) where {T} = T[2v for v in x]
end

# What the comprehension rule takes, and that its values, types and errors are
# the native comprehension's (`_decompose_comprehension`).
@testset "comprehensions fill a reused buffer" begin
    collected(k) = count(op -> op isa ReactiveKernels._CollectStep, k.callables)
    warm(k, args...) = (k(args...); @allocated k(args...))
    covered = (
        (@kernel comp_vector(x::Vector{Float64}, n::Int) = begin y = [2x[i] for i in 1:n] end),
        (@kernel comp_three(x::Vector{Float64}, n::Int) = begin
            y = [x[i] + j * k for i in 1:n, j in 0:2, k in (n:-2:1)] end),
        (@kernel comp_index(x::Vector{Float64}, n::Int) = begin
            y = [min(i + j - 1, n) for i in eachindex(x), j in Base.OneTo(3)] end),
        (@kernel comp_bool(x::Vector{Float64}, n::Int) = begin
            y = [v > 0 && i < n for v in x, i in 1:n] end),
        (@kernel comp_converted(x::Vector{Float64}, n::Int) = begin
            y = Float32[v > 0 ? v : 0 for v in x] end),
        (@kernel comp_constant(x::Vector{Float64}, n::Int) = begin y = [pi * x[1] for _ in 1:n] end),
        (@kernel comp_scan(x::Vector{Float64}, n::Int) = begin
            y = cumsum([x[min(i + j, n)] for i in 1:n, j in 1:4]; dims = 1) end),
        (@kernel comp_nested(x::Vector{Float64}, n::Int) = begin
            y = [2x[i] for i in 1:n] .+ [x[j] for j in n:-1:1] end),
        # Julia's lowering, as generated sources write it (BRM's RKBRMI): the
        # same comprehensions (snag `cumprod-of-a-com-a332cb08`, co-report
        # `bfd4f2ed`).
        (@kernel comp_collect(x::Vector{Float64}, n::Int) = begin y = collect(2x[i] for i in 1:n) end),
        (@kernel comp_collect_typed(x::Vector{Float64}, n::Int) = begin
            y = collect(Float32, (v > 0 ? v : 0 for v in x)) end),
        (@kernel comp_collect_qualified(x::Vector{Float64}, n::Int) = begin
            y = Base.collect(x[Base.min(i + j - 1, n)] for i in 1:n, j in 1:3) end),
        (@kernel comp_collect_scan(x::Vector{Float64}, n::Int) = begin
            y = cumprod(Base.collect(1 - 0.1 * x[Base.min(i + j - 1, n)] for i in 1:n, j in 1:3);
                        dims = 2) end),
        # An entry that sums a generator over a range keeps Base's fold as a
        # loop: the first term seeds it, small integers widen, a filter runs
        # before the term, and `init` seeds an empty sum (todo `03rvawl`).
        (@kernel comp_sum(x::Vector{Float64}, n::Int) = begin
            y = [sum(x[i - l + 1] * l for l in 1:min(i, 3)) for i in 1:n] end),
        (@kernel comp_sum_init(x::Vector{Float64}, n::Int) = begin
            y = [sum(x[l] for l in 1:i if x[l] > 0; init = 0.0) for i in 0:n] end),
        (@kernel comp_sum_own(x::Vector{Float64}, n::Int) = begin
            y = [sum(l for l in 1:i) + sum(Int32(l) for l in 1:i + 1) for i in 0:n] end),
        (@kernel comp_sum_nested(x::Vector{Float64}, n::Int) = begin
            y = [sum(sum(x[k] for k in 1:l) / l for l in 1:i) for i in 1:n] end),
        (@kernel comp_sum_scan(x::Vector{Float64}, n::Int) = begin
            y = cumsum([sum(x[min(i + l, n)] for l in 1:j) for i in 1:n, j in 1:3]; dims = 2) end),
        (@kernel comp_sum_collect(x::Vector{Float64}, n::Int) = begin
            y = Base.collect(Base.sum(x[Base.min(t - l + 1, n)] * l for l in 1:Base.min(t, 3))
                             for t in 1:n) end),
    )
    for spec in covered
        plain, x = prepare(spec; have = (:x, :n), want = :y), [0.5, -1.0, 2.0, 0.25, -3.0]
        buffered = prepare_nonallocating(plain, x, 5)
        @test collected(buffered) >= 1
        for (point, n) in ((x, 5), (-x, 5), ([1.0, 2.0], 2), (x, 5))
            result, reference = buffered(point, n), plain(point, n)
            @test typeof(result) === typeof(reference)
            @test result == reference
        end
        @test warm(buffered, x, 5) == 0
    end
    # No iteration gives an empty array of the entries' type.
    empty = prepare(covered[1]; have = (:x, :n), want = :y)
    buffered = prepare_nonallocating(empty, [1.0, 2.0], 2)
    for n in (0, -3, 2)
        @test buffered([1.0, 2.0], n) == empty([1.0, 2.0], n)
        @test eltype(buffered([1.0, 2.0], n)) === Float64
    end
    # A read out of bounds fails as in the native comprehension.
    @test_throws BoundsError empty([1.0, 2.0], 3)
    @test_throws BoundsError buffered([1.0, 2.0], 3)
    # An empty sum of terms without `init` fails as Base's does, inside the
    # entry as at its top.
    unseeded = prepare(@kernel(comp_sum_empty(x::Vector{Float64}, n::Int) = begin
        y = [sum(x[l] for l in 1:i) for i in 0:n] end); have = (:x, :n), want = :y)
    buffered = prepare_nonallocating(unseeded, [1.0, 2.0], 2)
    @test collected(buffered) == 1
    base_error = try
        let x = [1.0, 2.0]; sum(x[l] for l in 1:0) end
    catch err
        err
    end
    @test base_error isa Union{MethodError, ArgumentError}
    # Julia 1.10 throws a `MethodError` that holds the summed function, so only
    # its type is compared. An `ArgumentError` has to have the same message.
    expected = base_error isa ArgumentError ? base_error : typeof(base_error)
    @test_throws expected unseeded([1.0, 2.0], 2)
    @test_throws expected buffered([1.0, 2.0], 2)
    # Other comprehensions keep Julia's own: a filter, dependent iterators, and
    # entries of several types.
    others = (
        (@kernel comp_filter(x::Vector{Float64}, n::Int) = begin y = [v for v in x if v > 0] end),
        (@kernel comp_flat(x::Vector{Float64}, n::Int) = begin y = [x[j] for i in 1:n for j in 1:i] end),
        (@kernel comp_mixed(x::Vector{Float64}, n::Int) = begin y = [v > 0 ? v : 0 for v in x] end),
        (@kernel comp_arrays(x::Vector{Float64}, n::Int) = begin y = [x[1:i] for i in 1:n] end),
        (@kernel comp_collect_filter(x::Vector{Float64}, n::Int) = begin
            y = collect(v for v in x if v > 0) end),
    )
    for spec in others
        plain, x = prepare(spec; have = (:x, :n), want = :y), [0.5, -1.0, 2.0]
        kept = prepare_nonallocating(plain, x, 3)
        @test collected(kept) == 0
        @test kept(x, 3) == plain(x, 3)
        @test typeof(kept(x, 3)) === typeof(plain(x, 3))
    end
    # `T` is the helper's parameter there, not the module's `Float32`.
    hidden = @kernel comp_hidden(x::Vector{Float64}) = begin y = HiddenTypeFixture.hidden_levels(x) end
    plain, x = prepare(hidden; have = :x, want = :y), [0.1, 0.2]
    @test prepare_nonallocating(plain, x)(x) == plain(x) == [0.2, 0.4]
end

# An entry reads an array of number arrays, such as the rows a plate collects,
# as it reads a matrix (snag `comprehension-su-fb5d9786`).
@testset "comprehension entries read arrays of arrays" begin
    collected(k) = count(op -> op isa ReactiveKernels._CollectStep, k.callables)
    warm(k, args...) = (k(args...); @allocated k(args...))
    rows = [[0.5, -1.0, 2.0], [0.25, -3.0], [1.5, 4.0, -0.5, 2.5]]
    other = [[1.0, 2.0], [-2.0, 0.5, 3.0], [0.75, -1.25]]
    summed = @kernel rows_sum(rows, n::Int) = begin
        y = [sum(rows[t - l + 1][l] * l for l in 1:min(t, 2)) for t in 1:n]
    end
    entry = @kernel rows_entry(rows, n::Int) = begin y = [rows[i][1] for i in 1:n] end
    ragged = @kernel rows_ragged(rows, n::Int) = begin
        y = [sum(rows[i][l] for l in 1:length(rows[i]); init = 0.0) for i in 1:n]
    end
    named = @kernel rows_named(rows, n::Int) = begin
        y = [begin row = rows[i]; row[1] + length(row) end for i in 1:n]
    end
    scanned = @kernel rows_scan(rows, n::Int) = begin
        y = cumsum([rows[i][j] for i in 1:n, j in 1:2]; dims = 2)
    end
    matrices = @kernel rows_matrices(rows, n::Int) = begin y = [rows[i][1, 2] for i in 1:n] end
    second = @kernel rows_second(rows, n::Int) = begin y = [rows[i][2] for i in 1:n] end
    nested = @kernel rows_nested(rows, n::Int) = begin y = [rows[1][i][2] for i in 1:n] end
    integers = @kernel rows_integers(rows, n::Int) = begin y = [rows[i][1] + 1 for i in 1:n] end
    collected_cells = @kernel rows_plate(rows, n::Int) = begin
        cells = plate(rows) do row
            2.0 .* row
        end
        y = [cells[i][1] * sum(cells[n - i + 1][l] for l in 1:2) for i in 1:n]
    end
    covered = (
        (summed, rows, other), (entry, rows, other), (named, rows, other),
        (scanned, rows, other), (collected_cells, rows, other), (nested, [rows], [other]),
        # Rows of their own lengths, an empty one included.
        (ragged, rows, [Float64[], [1.0], [2.0, 3.0]]),
        (matrices, [[i 2.0i] for i in 1.0:3.0], [[3.0i i; i i] for i in 1.0:3.0]),
        (second, collect(eachrow([1.0 2.0; 3.0 4.0; 5.0 6.0])), collect(eachrow(ones(3, 2)))),
        (integers, [[1, 2], [3], [4]], [[5], [6], [7]]),
    )
    for (spec, first_rows, second_rows) in covered
        plain = prepare(spec; have = (:rows, :n), want = :y)
        buffered = prepare_nonallocating(plain, first_rows, 3)
        @test collected(buffered) == 1
        for (point, n) in ((first_rows, 3), (second_rows, 3), (first_rows, 2), (first_rows, 0),
                           (first_rows, 3))
            result, reference = buffered(point, n), plain(point, n)
            @test typeof(result) === typeof(reference)
            @test result == reference
        end
        @test warm(buffered, first_rows, 3) == 0
    end
    # The loops run over the run time lengths, however many rows there are.
    plain = prepare(summed; have = (:rows, :n), want = :y)
    loops(n) = count("for ", string(code_expr(
        prepare_nonallocating(plain, [[1.0, i] for i in 1.0:n], n))))
    @test loops(4) == loops(40)
    # A row missing at run time fails as in the native comprehension, as does a
    # row that is too short.
    buffered = prepare_nonallocating(plain, rows, 3)
    for bad in (rows[1:2], [[0.5], [0.25], [1.5]])
        @test_throws BoundsError plain(bad, 3)
        @test_throws BoundsError buffered(bad, 3)
    end
    # Rows no entry reads may be undefined, also once the buffer is reused.
    partial = Vector{Vector{Float64}}(undef, 3)
    partial[1], partial[2] = rows[1], rows[2]
    for _ in 1:2
        @test buffered(partial, 2) == plain(partial, 2)
    end
    @test_throws UndefRefError plain(partial, 3)
    @test_throws UndefRefError buffered(partial, 3)
    # The result is the kernel's buffer. Passed back as a row, it is read, so
    # the entries go into another array.
    mirror = @kernel rows_mirrored(rows, n::Int) = begin
        y = [rows[1][n - i + 1] + rows[2][i] for i in 1:n]
    end
    mirrored = prepare(mirror; have = (:rows, :n), want = :y)
    inputs, fixed = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0.5, 0.25, 0.125]
    buffered = prepare_nonallocating(mirrored, inputs, 3)
    borrowed = buffered(inputs, 3)
    @test buffered(inputs, 3) === borrowed
    kept = copy(borrowed)
    @test buffered([borrowed, fixed], 3) == mirrored([kept, fixed], 3)
    @test borrowed == kept
    # Rows of no one concrete array type, or of values that are not bits
    # numbers, keep Julia's comprehension.
    first_entries = prepare(entry; have = (:rows, :n), want = :y)
    for kept_rows in (AbstractVector{Float64}[[1.0], 2.0:3.0], [Real[1.0], Real[2]],
                      [BigFloat[1], BigFloat[2]])
        kept = prepare_nonallocating(first_entries, kept_rows, 2)
        @test collected(kept) == 0
        @test kept(kept_rows, 2) == first_entries(kept_rows, 2)
    end
    # So does an entry that is a row: it is the input's own array, not a number.
    whole = @kernel rows_whole(rows, n::Int) = begin y = [rows[i] for i in 1:n] end
    kept = prepare_nonallocating(prepare(whole; have = (:rows, :n), want = :y), rows, 3)
    @test collected(kept) == 0
    @test all(splat(===), zip(kept(rows, 3), rows))
end

# Scan steps that build arrays with comprehensions, whose loops write numbers
# into their own array, so nothing they read outlives the iteration.
module ScanComprehensionFixture
using ReactiveKernels
const CARRY = @kernel comprehension_carry(w::Vector{Float64}, xs::Vector{Float64},
                                          g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        scaled = carry .* x
        next = [0.5 * scaled[i] + w[i] * carry[max(i - 1, 1)] for i in 1:length(carry)]
        (next, sum(next))
    end
    total::Float64 = sum(outs)
end
const ROWS = @kernel comprehension_rows(w::Vector{Float64}, xs::Vector{Float64},
                                        g0::Vector{Float64}) = begin
    rows = scan(xs; init = g0) do carry, x
        next = [0.5 * carry[i] + w[i] * x for i in 1:length(carry)]
        (next, next)
    end
end
end

@testset "comprehensions in a scan's step refill its buffers" begin
    F = ScanComprehensionFixture
    w, g0 = [0.3, -0.2, 0.5], [1.0, 2.0, 3.0]
    xsof(n) = [sin(0.7t) for t in 1:n]
    # The carry alternates between two buffers, and `scaled` keeps one.
    ordinary = prepare(F.CARRY; have = (:w, :xs, :g0), want = :total)
    k = prepare_nonallocating(F.CARRY; have = (:w, :xs, :g0), want = :total)
    for n in (0, 1, 2, 3, 40)
        @test k(w, xsof(n), g0) == ordinary(w, xsof(n), g0)
    end
    @test g0 == [1.0, 2.0, 3.0]
    @test kernel_allocations(k, w, xsof(8), g0) == 0
    @test kernel_allocations(k, w, xsof(400), g0) == 0
    # A value the scan keeps is a fresh array at every step.
    ordinary = prepare(F.ROWS; have = (:w, :xs, :g0), want = :rows)
    k = prepare_nonallocating(F.ROWS; have = (:w, :xs, :g0), want = :rows)
    for n in (1, 2, 5)
        rows = k(w, xsof(n), g0)
        @test rows == ordinary(w, xsof(n), g0)
        @test allunique(map(objectid, rows))
    end
end

@testset "partial evaluation through non-allocating preparation" begin
    data_calls = Ref(0)
    g = Graph()
    x = value!(g, :x, Vector{Float64})
    d = value!(g, :d, Vector{Float64})
    a = value!(g, :a, Vector{Float64})
    r = value!(g, :r, Vector{Float64})
    add!(g; inputs = (d,), outputs = (a,),
         op = (d -> (data_calls[] += 1; 2 .* d)))
    add!(g; inputs = (x, a), outputs = (r,), op = (x, a) -> x .+ a)

    dval = [1.0, 2.0, 3.0]
    plain = prepare_nonallocating(g; have = (x, d), want = (r,))
    expected = copy(plain([1.0, 1.0, 1.0], dval))

    data_calls[] = 0
    bound = prepare_nonallocating(g; have = (x, d), want = (r,),
                                  bound = (d => dval,))
    @test bound isa NonAllocatingKernel
    @test data_calls[] == 1                       # prefix ran at prepare time
    @test copy(bound([1.0, 1.0, 1.0])) == expected
    @test copy(bound([2.0, 2.0, 2.0])) == [4.0, 6.0, 8.0]
    @test data_calls[] == 1                       # and never per call
    @test Tuple(v.name for v in inputs(bound)) == (:x,)

    # The hoisted constant is fetched, not recomputed: the bound kernel's
    # steady-state allocation cannot exceed the unbound kernel's, which
    # re-runs the (generic-fallback, allocating) data operation per call.
    plain_allocated = (plain([3.0, 3.0, 3.0], dval);
                       @allocated plain([3.0, 3.0, 3.0], dval))
    bound_allocated = kernel_allocations(bound, [3.0, 3.0, 3.0])
    @test bound_allocated <= plain_allocated
end

# `prepare_nonallocating` computes the stable forms `prepare` does
# (`stable_rewrites.jl`), and `simplify = false` in scope keeps the written form.
# Each spelling the step rule keeps differently from `prepare`: a top-level
# statement, a fused source that decomposes (a composition, a branch), a fused
# dotted call and two dotted statements, which fill buffers.
@kernel na_stable_roundtrip(u::Float64) = begin
    a = exp(u)
    b = log(a)
    return LogExpFunctions.log1pexp(-b)
end
@kernel na_stable_sigmoid(u::Float64) = begin
    theta = 1 / (1 + exp(-u))
    a = log(theta)
    b = log1p(-theta)
    return a + b
end
@kernel na_stable_guard(u::Float64) = begin
    s = exp(u)
    logged = s <= 0 ? -Inf : log(s)
    return logged
end
@kernel na_stable_fused(x::Vector{Float64}) = begin
    out = log.(exp.(x))
    return sum(out)
end
@kernel na_stable_dotted(x::Vector{Float64}) = begin
    a = exp.(x)
    b = log.(a)
    return sum(b)
end
@testset "stable rewrites reach a non-allocating kernel" begin
    # With the value where the written program overflows and the stable one does not.
    for (spec, edge) in ((na_stable_roundtrip, -800.0), (na_stable_sigmoid, -800.0),
                         (na_stable_guard, 800.0))
        kernel = prepare(spec)
        reused = prepare_nonallocating(spec, 0.0)
        literal = prepare_nonallocating(spec, 0.0; simplify = false)
        for v in (-800.0, -30.0, 0.0, 3.0, 710.0, 800.0)
            @test isequal(reused(v), kernel(v))
        end
        @test isfinite(reused(edge))
        @test !isfinite(literal(edge))
    end
    x = [800.0, -800.0, 1.5]
    for spec in (na_stable_fused, na_stable_dotted)
        kernel = prepare(spec)
        reused = prepare_nonallocating(spec, x)
        literal = prepare_nonallocating(spec, x; simplify = false)
        @test isequal(reused(x), kernel(x)) && reused(x) == 1.5
        @test isnan(literal(x))
        # The rewritten elements still fill the step's buffer.
        @test kernel_allocations(reused, x) == 0
    end
end

# An input check (`ReactiveKernels.input_check!`) runs in a non-allocating
# kernel as in a prepared one (snag `rk-prepared-cut-0e0b98ed`).
nonallocating_input_length(x, total) = (length(x) == total ||
    throw(DimensionMismatch("packed length $(length(x)) ≠ total $total")); nothing)
@kernel _nonallocating_checked(x::AbstractVector{Float64}, n::Int) = begin
    stop::Int = n + 1
    total = sum(view(x, 1:n)) + 10 * x[stop]
end
ReactiveKernels.input_check!(_nonallocating_checked, :x, nonallocating_input_length, :x, :stop)
@testset "a non-allocating kernel runs its input checks" begin
    x3 = [1.0, 2.0, 3.0]
    cut = prepare(_nonallocating_checked; have = (:x, :n), want = :total, bound = (; n = 2))
    reused = prepare_nonallocating(cut, x3)
    @test reused(x3) == 33.0
    @test_throws "packed length" reused([x3; 4.0])
    @test_throws "packed length" reused(x3[1:2])
    # The input is bound, and the check's other argument is given at the call.
    cut = prepare(_nonallocating_checked; have = (:x, :n), want = :total, bound = (; x = x3))
    reused = prepare_nonallocating(cut, 2)
    @test reused(2) == 33.0
    @test_throws "packed length" reused(1)
end
include(joinpath(@__DIR__, "fixtures", "input_check_anywhere.jl"))
@testset "a non-allocating kernel's check can read any value" begin
    InputCheckAnywhere.input_check_everywhere(prepare_nonallocating)
end
include(joinpath(@__DIR__, "fixtures", "called_input_checks.jl"))
@testset "a non-allocating kernel runs the input checks of its calls" begin
    (; X, n, ts) = CalledInputChecks.data
    for (spec, expected) in CalledInputChecks.kernels
        reused = prepare_nonallocating(prepare(spec; want = :y), X, n, ts)
        @test reused(X, n, ts) ≈ expected
        @test_throws DimensionMismatch reused(X, n + 6, ts)
        @test reused(X, n, ts) ≈ expected
    end
end

function materialize_allocations(cache, bc)
    MutatingFunctions.apply!!(cache, ReactiveKernels._MaterializeStep(), bc)
    @allocated MutatingFunctions.apply!!(cache, ReactiveKernels._MaterializeStep(), bc)
end

# A materialize step that calls the vector softplus, and whose array operands
# all have its buffer's axes, reads each at the buffer's own index
# (`ReactiveKernels._materialize_direct!`): Base's loop chooses each operand's
# index cell by cell, and over a view (a nonallocating program's parameter)
# the vector softplus then stayed scalar code, at twice the cost of Base's
# softplus (todo 1l11ff9). Every other broadcast keeps Base's loop.
@testset "a materialize step reads unextruded operands at its own index" begin
    BC = Base.Broadcast
    RK = ReactiveKernels
    step = RK._MaterializeStep()
    direct(dest, bc) = RK._direct_broadcast(dest, BC.instantiate(bc))
    coordinates = collect(range(-40.0, 40.0; length = 259))
    m = reshape(collect(-6.0:5.0), 3, 4)
    zero_dim = fill(2.5)
    softplus = RK._vector_log1pexp
    sp(x) = BC.broadcasted(softplus, x)
    for b in (view(coordinates, 3:259), view(coordinates, 3:14), view(coordinates, 3:5), coordinates)
        shapes = Any[
            sp(b),
            BC.broadcasted(+, 0.3, sp(BC.broadcasted(*, Ref(1.7), b))),
            BC.broadcasted(*, sp(b), fill(2.0)),
            BC.broadcasted(Base.literal_pow, RK._CellSingletonRef(^), sp(b), RK._CellSingletonRef(Val(2))),
            BC.broadcasted(convert, BC.broadcastable(Float64), BC.broadcasted(*, sp(b), 2)),
            BC.broadcasted(-, b, BC.broadcasted(RK._vector_loglogistic, b)),
        ]
        for bc in shapes
            expected = BC.materialize(BC.instantiate(bc))
            cache = similar(expected)
            @test direct(cache, bc)
            @test MutatingFunctions.apply!!(cache, step, bc) === cache
            @test isequal(cache, expected)
        end
    end
    for bc in (BC.broadcasted(-, m, sp(m)), BC.broadcasted(+, sp(view(m, :, 2:3)), zero_dim),
               sp(view(coordinates, 1:0)))
        expected = BC.materialize(BC.instantiate(bc))
        cache = similar(expected)
        @test direct(cache, bc)
        @test MutatingFunctions.apply!!(cache, step, bc) === cache
        @test isequal(cache, expected)
    end
    # The destination itself, read where each cell writes.
    x = collect(-2.0:2.0)
    expected = softplus.(x)
    @test direct(x, sp(x))
    @test MutatingFunctions.apply!!(x, step, sp(x)) == expected
    # Base's loop: a broadcast without the vector softplus, an operand sharing
    # the buffer's memory, an extruded operand, and a tuple operand.
    b = view(coordinates, 3:14)
    @test !direct(zeros(12), BC.broadcasted(*, b, 2.0))
    @test MutatingFunctions.apply!!(zeros(12), step, BC.broadcasted(*, b, 2.0)) == b .* 2.0
    y = collect(1.0:6.0)
    shifted = view(y, 2:6)
    cache = view(y, 1:5)
    expected = softplus.(shifted)
    @test !direct(cache, sp(shifted))
    @test MutatingFunctions.apply!!(cache, step, sp(shifted)) == expected
    row = [1.0 2.0 3.0 4.0]
    @test !direct(zeros(3, 4), BC.broadcasted(+, sp(m), row))
    @test MutatingFunctions.apply!!(zeros(3, 4), step, BC.broadcasted(+, sp(m), row)) ==
        softplus.(m) .+ row
    @test !direct(zeros(3), BC.broadcasted(+, (1.0, 2.0, 3.0), sp(zeros(3))))
    @test MutatingFunctions.apply!!(zeros(3), step, BC.broadcasted(+, (1.0, 2.0, 3.0), sp(zeros(3)))) ==
        [1.0, 2.0, 3.0] .+ softplus.(zeros(3))
    # Over a parameter view the step allocates nothing, and where the vector
    # softplus is chosen at all its loop over the view is vector code.
    cache = zeros(length(b))
    @test materialize_allocations(cache, sp(b)) == 0
    @test materialize_allocations(cache, BC.broadcasted(+, 0.3, sp(BC.broadcasted(*, Ref(1.7), b)))) == 0
    # Its loop folds its last cells into a masked vector step only where this
    # process's compiler makes that vector code (`_vector_folds`); either loop
    # gives the same values.
    # `--check-bounds=yes` keeps the loop scalar, so
    # `run_nonallocating_integration.jl` runs this test set again without it.
    cell = RK._direct_hoist(BC.instantiate(sp(b)))
    @test isequal(RK._direct_fill_folded!(zeros(12), cell, Base.OneTo(12)),
                  RK._direct_fill!(zeros(12), cell, Base.OneTo(12)))
    if RK._vector_softplus_twin(LogExpFunctions.log1pexp) !== nothing && Base.JLOptions().check_bounds != 1
        llvm(f) = sprint(io -> RK.InteractiveUtils.code_llvm(io, f,
            (typeof(cache), typeof(cell), Base.OneTo{Int}); debuginfo = :none))
        @test occursin(r"<\d+ x double>", llvm(RK._direct_fill!))
        @test occursin(r"<\d+ x double>", llvm(RK._direct_fill_folded!)) == RK._vector_folds()
        @test RK._VECTOR_FOLDS[] in (1, 2)
    end
end

# A concatenation of `n` columns or numbers computed from the parameters, as a
# design matrix of that many population terms is.
module WideConcatenationFixture
using ReactiveKernels
for n in (32, 33, 40)
    columns = [:(exp.(b[$i] .* x)) for i in 1:n]
    @eval @kernel $(Symbol(:columns_, n))(b::Vector{Float64}, x::Vector{Float64}) = begin
        total::Float64 = sum(abs2, hcat($(columns...)))
    end
    @eval @kernel $(Symbol(:stacked_, n))(b::Vector{Float64}, x::Vector{Float64}) = begin
        total::Float64 = sum(abs2, vcat($(columns...)))
    end
    @eval @kernel $(Symbol(:literal_, n))(b::Vector{Float64}, x::Vector{Float64}) = begin
        total::Float64 = sum(abs2, [$([:(b[$i] * $(i / 8)) for i in 1:n]...)]) + sum(x)
    end
end
end

# Every method the step can take, an empty slot's and the fallbacks' included.
@testset "a concatenation step of $n operands holds no run-time splat" for n in (2, 18, 32, 33, 40, 200)
    splats(types) = count(
        x -> Meta.isexpr(x, :call) && x.args[1] in (Core._apply_iterate, GlobalRef(Core, :_apply_iterate)),
        only(code_typed(MutatingFunctions.apply!!, types)).first.code)
    vectors = ntuple(i -> collect(i .+ (1.0:3.0)), n)
    strided = ntuple(i -> view(reshape(collect(i .+ (1.0:8.0)), 4, 2), 1:2:3, :), n)
    for (f, args) in ((hcat, vectors), (hcat, strided), (vcat, vectors), (vcat, strided),
                      (ReactiveKernels._native_hcat, vectors), (ReactiveKernels._native_hcat, strided),
                      (ReactiveKernels._native_vcat, vectors))
        step, expected = ReactiveKernels._ConcatenateStep(f), f(args...)
        for cache in (nothing, fill!(similar(expected), NaN), similar(expected, 0, size(expected)[2:end]...))
            @test MutatingFunctions.apply!!(cache, step, args...) == expected
            @test splats((typeof(cache), typeof(step), map(typeof, args)...)) == 0
        end
    end
end

@testset "a concatenation of $n operands keeps its buffer and dispatches nothing" for n in (32, 33, 40)
    b, x = [sin(i) / 3 for i in 1:n], collect(range(-1.0, 1.0; length = 7))
    for (form, expected) in ((:columns_, sum(exp(2 * bi * xj) for bi in b, xj in x)),
                             (:stacked_, sum(exp(2 * bi * xj) for bi in b, xj in x)),
                             (:literal_, sum(abs2, b .* (1:n) ./ 8) + sum(x)))
        spec = getfield(WideConcatenationFixture, Symbol(form, n))
        k = prepare_nonallocating(spec; have = (:b, :x), want = :total,
                                  type_stability = :error)
        @test any(op -> op isa ReactiveKernels._ConcatenateStep, called_ops(k))
        @test k(b, x) ≈ expected rtol = 1e-12
        @test kernel_allocations(k, b, x) == 0
        # Another length reseeds the buffer.
        @test k(b, [x; x]) ≈ (form === :literal_ ? expected + sum(x) : 2 * expected) rtol = 1e-12
    end
end

@testset "a call through a singleton-typed port keeps its by-name slot" begin
    F = PortCalleeFixture
    xs = [0.01 .* sin.((1:40) .+ t) for t in 1:3]
    keeps = [Int.(isodd.(1:40)), Int.(iseven.(1:40)), Int.((1:40) .% 3 .== 0)]
    scale = 2.0
    closure = (x, keep) -> scale .* PortCalleeFixture.select_exp(x, keep)
    by_name = prepare_nonallocating(F.BY_NAME; have = (:x, :keep), want = :total)
    by_port = prepare_nonallocating(F.BY_PORT; have = (:f, :x, :keep), want = :total,
                                    type_stability = :error)
    nested = prepare_nonallocating(F.NESTED; have = (:f, :x, :keep), want = :total,
                                   type_stability = :error)
    untyped = prepare_nonallocating(F.UNTYPED; have = (:f, :x, :keep), want = :total)
    # An exemplar of the function itself types the untyped port as its singleton.
    by_exemplar = prepare_nonallocating(F.UNTYPED, F.select_exp, xs[1], keeps[1];
                                        have = (:f, :x, :keep), want = :total,
                                        type_stability = :error)
    # An exemplar types the port by a closure: concrete, but not a singleton.
    captured = prepare_nonallocating(F.UNTYPED, closure, xs[1], keeps[1];
                                     have = (:f, :x, :keep), want = :total)
    for t in (1, 2, 3, 1, 3, 2)
        expected = sum(F.select_exp(xs[t], keeps[t]))
        @test by_port(F.select_exp, xs[t], keeps[t]) == by_name(xs[t], keeps[t]) == expected
        @test nested(F.select_exp, xs[t], keeps[t]) == sum(F.select_exp(xs[t] .+ 1.0, keeps[t]))
        @test untyped(F.select_exp, xs[t], keeps[t]) == expected
        @test by_exemplar(F.select_exp, xs[t], keeps[t]) == expected
        @test untyped(closure, xs[t], keeps[t]) == captured(closure, xs[t], keeps[t]) ==
            2 * expected
    end
    # The port's declared type admits no other function.
    @test_throws MethodError by_port(closure, xs[1], keeps[1])
    # The registered form fills a slot, as for the call by name.
    @test F.select_exp in called_ops(by_port)
    @test F.select_exp in called_ops(nested)
    @test F.select_exp in called_ops(by_exemplar)
    @test kernel_allocations(by_name, xs[2], keeps[2]) == 0
    for bytes in (port_allocations, port_allocations_apart)
        @test bytes(by_port, F.select_exp, xs[2], keeps[2]) == 0
        @test bytes(nested, F.select_exp, xs[2], keeps[2]) == 0
        @test bytes(by_exemplar, F.select_exp, xs[2], keeps[2]) == 0
    end
    # A port whose type does not name its function keeps the plain call.
    @test !(F.select_exp in called_ops(untyped))
    @test !(F.select_exp in called_ops(captured))
    @test port_allocations(captured, closure, xs[2], keeps[2]) > 0
end

module NamedElementTypes
using ReactiveKernels
@kernel zeroed(xs::Vector{Float64}) = begin
    z::Vector{Float64} = zeros(eltype(xs), length(xs))
    out::Float64 = sum(z .+ xs)
    return out
end
@kernel looped(xs::Vector{Float64}, n::Int) = begin
    path = scan(1:n; init = 0.0) do carry, i
        cells = plate(xs) do x; x + carry; end
        s = sum(abs2, cells) + cells[1]
        (s / 1e6, s)
    end
    out::Float64 = sum(path)
    return out
end
end

# Julia 1.14 infers another type for a type that is an argument (`_type_value`). There
# each of these made its array anew: the plate in the scan at every step.
@testset "an array is reused where the program names its element type" begin
    F = NamedElementTypes
    xs = [1 / 3 + k / 7 for k in 1:100]
    zeroed = prepare_nonallocating(F.zeroed, xs)
    @test zeroed(xs) ≈ sum(xs)
    @test kernel_allocations(zeroed, xs) == 0
    looped = prepare_nonallocating(F.looped, xs, 50)
    @test looped(xs, 50) ≈ prepare(F.looped)(xs, 50)
    @test kernel_allocations(looped, xs, 100) == kernel_allocations(looped, xs, 50)
    # A type in a loop's body holds no array that an earlier pass made; a vector may.
    reached(x) = ReactiveKernels._body_reached!(Set{Int}(), x, Dict{Symbol,Any}(), Dict{Symbol,Any}())
    @test isempty(reached(GlobalRef(Core, :Float64)))
    @test !isempty(reached([1.0]))
end
