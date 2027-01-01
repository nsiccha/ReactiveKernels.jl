using Test, ReactiveKernels, MutatingFunctions
using DifferentiationInterface
import Enzyme

@kernel bound_arrays(S::Matrix{Float64}, q::Vector{Float64}, j::Int) = begin
    A = exp.(S)
    flat = vec(A)
    fixed = Base.maybeview(A, :, 1)
    selected = Base.maybeview(A, :, j)
    original = Base.maybeview(S, :, 1)
    product = A * q
    scaled = sum(A) .* q
    total::Float64 = sum(product)
    return A, flat, fixed, selected, original, S, q, product, scaled
end

@kernel conditional_array(S::Matrix{Float64}, keep::Bool) = begin
    chosen = keep ? S : exp.(S)
end

@kernel bound_record(S::Matrix{Float64}) = begin
    pair = (given = S, computed = exp.(S))
end

@kernel bound_rows(s::Vector{Float64}, q::Vector{Float64}) = begin
    a = exp.(s)
    fixed = [a, s]
    live = [a, q]
    return fixed, live, a
end

@kernel choose_column(S::Matrix{Float64}, j::Int) = begin
    A = exp.(S)
    col = j > 0 ? Base.maybeview(A, :, j) : Base.maybeview(S, :, 1)
end

@kernel bound_bits(S::Matrix{Float64}) = begin
    bits = S .>= 2
    flat = vec(bits)
    return bits, flat
end

@kernel bound_cell(s::Vector{Float64}, given::Base.RefValue{Vector{Float64}}) = begin
    row = exp.(s)
    cell = Ref(row)
    return row, cell, given
end

function cycle_with_row(row, other)
    result = Any[nothing, row, other]
    result[1] = Any[result, other]
    result
end

@kernel row_containers(s::Vector{Float64}, other::Vector{Any}) = begin
    row = exp.(s)
    opaque = Any[row, row]
    rows = AbstractVector[row, row]
    cell = Ref(row)
    live = cycle_with_row(row, other)
    return row, other, opaque, rows, cell, live
end

# Made at each call, around the stored row. A value of this function that binding
# keeps is a copy, in which the matrix and its vec are no longer connected.
function matrix_with_own_vec(row, live)
    a = Matrix{Any}(undef, 1, 2)
    a[1] = row
    a[2] = vec(a)
    a
end

@kernel bound_reshapes(s::Vector{Float64}, live::Float64) = begin
    row = exp.(s)
    matrix = matrix_with_own_vec(row, live)
    flat = vec(matrix)
    return matrix, flat
end

# Binding stores the weights, so the plate stops taking `n`.
@kernel stored_beside_plate(s::Vector{Float64}, n::Int, q::Vector{Float64}) = begin
    row = exp.(s)
    shifted = plate(s, Ref(n), Ref(q)) do x, m, p
        weight = log(x + m)
        weight * p[1]
    end
    total = sum(shifted)
    return row, total
end

# Binding settles `parts` completely, so nothing reads `live` any longer.
const WORK_CALLS = Ref(0)
counted_work(q) = (WORK_CALLS[] += 1; cumsum(q))
@kernel settled_beside_plate(kinds::Vector{Float64}, use::Bool, s::Vector{Float64}, n::Int,
                             q::Vector{Float64}) = begin
    live = counted_work(q)
    parts = plate(kinds, use, Ref(live)) do x, u, a
        u ? 2.0 * x : x * a[1]
    end
    shifted = plate(s, Ref(n), Ref(q)) do x, m, p
        weight = log(x + m)
        weight * p[1]
    end
    total = sum(parts) + sum(shifted)
    return total
end

@testset "a plate without an operand leaves no unread work" begin
    kinds, s, q = [1.0, 2.0], [1.0, 2.0, 3.0], [0.5, 0.7]
    for (use, calls) in ((true, 0), (false, 1))
        f = prepare(settled_beside_plate; bound = (; kinds, use, s, n = 7))
        WORK_CALLS[] = 0
        @test f(q) ≈ (use ? 2.0 : q[1]) * sum(kinds) + q[1] * sum(log.(s .+ 7))
        @test WORK_CALLS[] == calls
    end
end

@testset "a plate without an operand leaves the binding protected" begin
    s, q = [1.0, 2.0, 3.0], [0.5, 0.7]
    f = prepare(stored_beside_plate; bound = (; s, n = 7))
    row, total = f(q)
    @test row == exp.(s)
    @test total ≈ 0.5 * sum(log.(s .+ 7))
    fill!(row, NaN)
    @test first(f(q)) == exp.(s)
    @test all(isnan, row)
end

@testset "writing an ordinary result leaves the binding intact" begin
    S = [0.7 0.2; -0.4 1.1]
    q = [0.4, 0.3]
    expected = exp.(S)
    saved = copy(S)
    for (want, reference) in ((:A, expected), (:flat, vec(expected)),
                              (:fixed, expected[:, 1]), (:selected, expected[:, 2]),
                              (:product, expected * q))
        f = prepare(bound_arrays; bound = (; S), want)
        first_result = f(q, 2)
        @test first_result ≈ reference
        fill!(first_result, NaN)
        @test f(q, 2) ≈ reference
        @test all(isnan, first_result)
    end
    mixed = prepare(bound_arrays; bound = (; S), want = (:A, :scaled))
    a, scaled = mixed(q, 1)
    @test scaled ≈ sum(expected) .* q
    fill!(a, NaN)
    next_a, next_scaled = mixed(-q, 2)
    @test next_a ≈ expected
    @test next_scaled ≈ sum(expected) .* (-q)

    # A per-chain copy has new addresses, even for its bound constants.
    chain = deepcopy(prepare(bound_arrays; bound = (; S), want = (:A, :flat, :selected)))
    matrix, flat, col = chain(q, 2)
    @test parent(col) === matrix
    fill!(flat, NaN)
    @test all(isnan, matrix)
    @test first(chain(q, 1)) == expected

    record = prepare(bound_record; bound = (; S))
    pair = record()
    @test pair.given === S
    fill!(pair.computed, NaN)
    @test record().computed == expected

    # The type alone cannot distinguish borrowed and computed results.
    for keep in (true, false, true)
        f = prepare(conditional_array; bound = (; S, keep))
        if keep
            @test f() === S
        else
            fill!(f(), NaN)
            @test f() == expected
        end
    end
    @test S == saved
    @test q == [0.4, 0.3]
end

@testset "one backing array per call across views, bindings and live indices" begin
    q = [1.0, -0.5]
    body = nothing
    for rows in (0, 3, 37)
        S = reshape(collect(1.0:2rows), rows, 2) ./ 100
        T = S .- 1
        f = prepare(bound_arrays; bound = (; S), type_stability = :error)
        other = prepare(bound_arrays; bound = (; S = T), type_stability = :error)
        body === nothing && (body = code_expr(f))
        @test code_expr(other) == code_expr(f) == body
        for (call, data, j) in ((f, S, 1), (other, T, 2), (f, S, 2))
            a, flat, fixed, col, orig, given, live, z, scaled = call(q, j)
            @test given === data && live === q && parent(orig) === data
            @test parent(fixed) === parent(col) === a
            @test parentindices(col)[2] == j
            @test a == exp.(data)
            @test z ≈ a * q
            @test scaled ≈ sum(a) .* q
            fill!(col, NaN)
            @test all(isnan, a[:, j])
            @test all(isnan, flat[(j - 1) * rows + 1:j * rows])
            @test first(call(-q, 3 - j)) == exp.(data)
        end
        choose = prepare(choose_column; bound = (; S), type_stability = :error)
        @test parent(choose(0)) === S
        fill!(choose(1), NaN)
        @test parent(choose(2)) == exp.(S)
    end
end

@testset "a list can hold both stored and caller-owned rows" begin
    q = [1.0, 2.0]
    for s in (Float64[], [0.1], [1.0, 0.5, 0.2])
        f = prepare(bound_rows; bound = (; s), type_stability = :error)
        fixed, live, a = f(q)
        @test fixed[1] === live[1] === a
        @test fixed[2] === s && live[2] === q
        fill!(live[1], NaN)
        empty!(fixed)
        @test f(q) == ([exp.(s), s], [exp.(s), q], exp.(s))
    end
end

@testset "a residual plan still computes the stored value only once" begin
    g = Graph()
    s = value!(g, :s, Vector{Float64})
    a = value!(g, :a, Vector{Float64})
    calls = Ref(0)
    add!(g; inputs = (s,), outputs = (a,), op = v -> (calls[] += 1; exp.(v)))
    p = plan(g; have = (s,), want = (a,))
    data = [1.0, 2.0]
    f = prepare(partial_evaluation(p, (s,), (data,)))
    fill!(f(), NaN)
    @test f() == exp.(data)
    @test calls[] == 1
end

@testset "bit arrays, reference cells and opaque row storage" begin
    S = [1.0 2.0; 3.0 4.0]
    bits = prepare(bound_bits; bound = (; S), type_stability = :error)
    matrix, flat = bits()
    @test matrix isa BitMatrix && flat isa BitVector
    flat[1] = true
    @test matrix[1]
    @test !first(bits())[1]

    s = [0.1, 0.2]
    original = Ref(s)
    cell = prepare(bound_cell; bound = (; s), type_stability = :error)
    row, box, given = cell(original)
    @test row === box[] && given === original
    fill!(box[], NaN)
    @test first(cell(original)) == exp.(s)

    # These deliberately use abstract element types, which the default
    # audit warns about. Ask also for the lists without the row itself.
    other = Any[nothing]
    other[1] = other
    for want in (:opaque, :rows)
        f = @test_logs min_level = Base.CoreLogging.Error prepare(
            row_containers; bound = (; s), want, type_stability = :warn)
        list = f(other)
        @test list[1] === list[2]
        fill!(list[1], NaN)
        @test first(f(other)) == exp.(s)
    end
    both = @test_logs min_level = Base.CoreLogging.Error prepare(
        row_containers; bound = (; s), type_stability = :warn)
    row, given, opaque, rows, box, live = both(other)
    @test row === opaque[2] === rows[1] === box[] === live[2]
    @test live[1][1] === live
    @test live[3] === live[1][2] === given === other === other[1]
    fill!(box[], NaN)
    @test first(both(other)) == exp.(s)

    for want in ((:matrix, :flat), (:flat, :matrix))
        f = @test_logs min_level = Base.CoreLogging.Error prepare(
            bound_reshapes; bound = (; s), want, type_stability = :warn)
        i = findfirst(==(:matrix), want)
        result = f(1.0)
        matrix, flat = result[i], result[3 - i]
        fill!(matrix[1], NaN)
        matrix[1] = 5.0
        @test matrix[2] === flat === flat[2]
        @test flat[1] == 5.0
        flat[1] = 6.0
        @test matrix[1] == 6.0
        @test f(1.0)[i][1] == exp.(s)
    end
end

@testset "a bound intermediate stays private for live-only outputs" begin
    S = [0.5 0.2; 0.1 0.7]
    q = [0.2, 0.1]
    total = prepare(bound_arrays; bound = (; S), want = :total)
    @test total(q, 1) ≈ sum(exp.(S) * q)
    product = prepare_nonallocating(bound_arrays; bound = (; S), want = :product)
    @test product(q, 1) ≈ exp.(S) * q
    @test product(-q, 2) ≈ exp.(S) * (-q)
    borrowed = prepare_nonallocating(bound_arrays; bound = (; S), want = :A)
    saved = copy(borrowed(q, 1))
    fill!(saved, NaN)
    @test borrowed(-q, 2) == exp.(S)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    gradient = prepare_ad(bound_arrays, backend, q, 1; active = :q, bound = (; S), want = :total)
    value, slope = ad_value_and_gradient!(gradient, similar(q), -q, 2)
    @test value ≈ sum(exp.(S) * (-q))
    @test slope ≈ vec(sum(exp.(S); dims = 1))
end

# Kernels with bound data as steps of others, which run them in place.
@kernel live_and_stored(q::Vector{Float64}, y0::Vector{Float64}, S::Matrix{Float64}) = begin
    w = exp.(y0)
    A = exp.(S)
    x::Vector{Float64} = q .* w
    col = Base.maybeview(A, :, 1)
    flat = vec(A)
    listed = [w, x]
    cell = Ref(w)
    again = repeat(w)
    chain = 2 .* w
    held = identity.(fill(w))
    rows = [w for i in 1:2]
    nested = [[w, x], [x]]
    return x, w, A, col, flat, listed, cell, again, chain, held, rows, nested
end
const INNER = (; y0 = [0.5, 1.5], S = [0.7 0.2; -0.4 1.1])
inner(want) = prepare(live_and_stored; want, bound = map(copy, INNER))
const LIVE, STORED, OTHER = inner(:x), inner(:w), inner((:A, :col))
const BOTH = inner((:x, :w))

@kernel reads_live(q::Vector{Float64}) = begin; r = LIVE(q); lp::Float64 = sum(r) + sum(q); end
@kernel reads_stored(q::Vector{Float64}) = begin; r = STORED(q); lp::Float64 = sum(r .* q); end
@kernel reads_both(q::Vector{Float64}) = begin; (r, s) = BOTH(q); lp::Float64 = sum(r .* s) + sum(q); end
@kernel gives_inner(q::Vector{Float64}) = begin
    r = STORED(q)
    (A, col) = OTHER(q)
    chosen = q[1] > 0 ? STORED(q) : LIVE(q)
    rows = plate(q) do v; STORED([v, v]); end
    s = r .+ A[:, 1]
    return r, A, col, chosen, rows, s
end
@kernel stored_value(x::Vector{Float64}, seed::Vector{Float64}) = begin
    y::Vector{Float64} = STORED(x)
    dx::Vector{Float64} = 0 .* seed
    return y, dx
end
const inner_rule = derivative_rule(stored_value; primal = :y, covector = :seed, cotangents = (x = :dx,))

@testset "a kernel run in place keeps its stored arrays" begin
    q, w, A = [1.0, 0.5], exp.(INNER.y0), exp.(INNER.S)
    for want in (:r, :A, :col, :chosen, (:r, :A, :col), (:A, :chosen, :s))
        f = prepare(gives_inner; want)
        expected = deepcopy(f(q))
        foreach(x -> fill!(x, NaN), want isa Tuple ? f(q) : (f(q),))
        @test f(q) == expected
    end
    rows = prepare(gives_inner; want = :rows)
    foreach(row -> fill!(row, NaN), rows(q))
    @test rows(q) == [w, w]
    r, matrix, col = prepare(gives_inner; want = (:r, :A, :col))(q)
    @test r == w && matrix == A
    fill!(matrix, 2.0)
    @test col == [2.0, 2.0]
    @test STORED(q) == w
    @test OTHER(q) == (A, A[:, 1])
    # A derivative rule is called by itself, too.
    fill!(inner_rule(q), NaN)
    @test inner_rule(q) == STORED(q) == w
    # So is the program that `lower_with_ops` gives with the inner kernel spliced in.
    ast, constants, callables, _ = lower_with_ops(plan(gives_inner); inline_embedded = true)
    program = compile(ast)
    given = deepcopy(Base.invokelatest(program, constants, callables, q))
    foreach(a -> a isa Array{Float64} && fill!(a, NaN), Base.invokelatest(program, constants, callables, q))
    @test isequal(Base.invokelatest(program, constants, callables, q), given)
end

# Two calls give two arrays, and one result used twice is one array.
@noinline alike(a, b) = a === b ? 1.0 : 0.0
@kernel two_calls(q::Vector{Float64}) = begin; a = STORED(q); b = STORED(q); s::Float64 = alike(a, b); end
@kernel two_inputs(q::Vector{Float64}) = begin; a = STORED(q); b = STORED(2 .* q); s::Float64 = alike(a, b); end
@kernel one_call(q::Vector{Float64}) = begin; a = STORED(q); b = a; s::Float64 = alike(a, b); end
@kernel call_and_view(q::Vector{Float64}) = begin; (A, c) = OTHER(q); (B, d) = OTHER(q); s::Float64 = alike(A, parent(c)) + 10 * alike(A, B) + 100 * alike(A, parent(d)); end
@testset "a program sees the arrays of separate calls as separate" begin
    q = [1.0, 0.5]
    @test STORED(q) !== STORED(q) && STORED(q) == STORED(q)
    for (kernel, want) in ((two_calls, 0.0), (two_inputs, 0.0), (one_call, 1.0), (call_and_view, 1.0)),
        f in (prepare(kernel), prepare_nonallocating(kernel, q))
        @test only(f(q)) == only(f(q)) == want
    end
    give = prepare(two_calls; want = (:a, :b))
    a, b = give(q)
    fill!(a, NaN)
    @test b == STORED(q) == exp.(INNER.y0)
end

# Interpolated, `$child(q)`, or called through its module, `Mod.child(q)`, a prepared kernel is the
# one that its name gives: one program, whose results the caller owns.
@eval @kernel spliced_live(q::Vector{Float64}) = begin; r = $LIVE(q); lp::Float64 = sum(r) + sum(q); end
@eval @kernel spliced_stored(q::Vector{Float64}) = begin; r = $STORED(q); lp::Float64 = sum(r .* q); end
@eval @kernel spliced_both(q::Vector{Float64}) = begin; (r, s) = $BOTH(q); lp::Float64 = sum(r .* s) + sum(q); end
module Kept
    import ..STORED, ..BOTH
    module Inner; import ..STORED; end
end
@kernel module_stored(q::Vector{Float64}) = begin; r = Kept.STORED(q); lp::Float64 = sum(r .* q); end
@kernel inner_stored(q::Vector{Float64}) = begin; r = Kept.Inner.STORED(q); lp::Float64 = sum(r .* q); end
@kernel module_both(q::Vector{Float64}) = begin; (r, s) = Kept.BOTH(q); lp::Float64 = sum(r .* s) + sum(q); end
@eval @kernel global_stored(q::Vector{Float64}) = begin; r = $(GlobalRef(Kept, :STORED))(q); lp::Float64 = sum(r .* q); end
# Here `Kept` is the input, and the call goes through its field.
struct HasStored; STORED::Function; end
@kernel input_stored(Kept::HasStored) = begin; r = Kept.STORED(Kept); return r; end
@testset "an interpolated kernel, or one of a module, gives the program of its name" begin
    q, backend = [1.0, 0.5], AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
    written(kernel) = replace(string(code_expr(prepare(kernel))), r"#\d+" => "#")
    for (named, spliced) in ((reads_live, spliced_live), (reads_stored, spliced_stored), (reads_both, spliced_both),
                             (reads_stored, module_stored), (reads_stored, inner_stored), (reads_stored, global_stored), (reads_both, module_both))
        @test written(spliced) == written(named)
        f, expected = prepare(spliced; want = (:r, :lp)), prepare(named; want = (:r, :lp))(q)
        r, lp = f(q)
        @test (r, lp) == expected
        fill!(r, NaN)
        @test f(q) == expected && STORED(q) == exp.(INNER.y0)
        gradient(kernel) = ad_value_and_gradient_kernel(kernel, backend; active = :q, want = :lp)(q)
        @test gradient(spliced) == gradient(named)
    end
    @test prepare(input_stored)(HasStored(_ -> 7.0)) == 7.0
end

# Only the plan of a partition is lent. A kernel without a plan port, and one that is prepared
# while a planner binds its data, give their ordinary results.
const BUILT = Ref{Any}(nothing)
@noinline builds(w) = (BUILT[] = prepare(plain_stored; bound = (; y0 = w)); 2 .* w)
@kernel plain_stored(q::Vector{Float64}, y0::Vector{Float64}) = begin; w::Vector{Float64} = exp.(y0); return w; end
@kernel weighted_cells(q::Vector{Float64}, w::Vector{Float64}, group::Vector{Int}) = begin
    v::Vector{Float64} = builds(w)
    dens = plate(q[group], v) do a, b
        a * b
    end
    return dens
end
@testset "a kernel prepared as a planner still owns its ordinary results" begin
    q, w, group = [1.0, 0.5], [0.5, 1.5, 0.25], [1, 1, 2]
    spec = plate_partition(weighted_cells, :dens; by = :group, index = :label, plan = :plan)
    partition_plan_kernel(spec; have = (:q, :w, :group, :label, :plan), want = :partition_total, bound = (; w, group))
    for f in (partition_plan_kernel(plain_stored; bound = (; y0 = w)), BUILT[])
        @test f(q) == exp.(w)
        fill!(f(q), NaN)
        @test f(q) == exp.(w)
    end
end

@kernel counts_hidden(q::Vector{Float64}, y0::Vector{Float64}, none::Tuple) = begin
    w = exp.(y0)
    same_kw = repeat(w; inner = nothing, outer = nothing)
    same_splat = repeat(w, none...)
    plus = +(w, none...)
end
@testset "what the plan proves about a result" begin
    q, w = [1.0, 0.5], exp.(INNER.y0)
    # A result that each call makes is not looked up.
    @test !occursin("_own_bound_result", string(code_expr(LIVE)))
    # A dotted call over a `fill` is what that holds, and new rows can be a stored array.
    for want in (:held, :rows, (:w, :held), (:chain, :w))
        f = inner(want)
        expected = deepcopy(f(q))
        spoil!(x::AbstractArray{Float64}) = fill!(x, NaN)
        spoil!(x) = foreach(spoil!, x)
        spoil!(f(q))
        @test f(q) == expected
    end
    # Julia's `repeat(x)` is `x`, so it proves no new array.
    again = inner((:w, :again))
    a, b = again(q)
    @test a === b == w
    fill!(b, NaN)
    @test again(q) == (w, w)
    alone = inner(:again)
    fill!(alone(q), NaN)
    @test alone(q) == w
    # Keywords and splats hide how many arguments a call has.
    for want in (:same_kw, :same_splat, :plus)
        f = prepare(counts_hidden; want, bound = (; y0 = copy(INNER.y0), none = ()))
        fill!(f(q), NaN)
        @test f(q) == w
    end
end

# Methods of Julia's functions for a type of a package can return the array they are given,
# and so can `*` of one matrix. A stored array reaches the caller that way.
struct Keep end
Base.:*(a::Vector{Float64}, ::Keep) = a
Base.broadcasted(::typeof(*), a::Vector{Float64}, ::Keep) = a
const KEEP = Keep()
# A type of Julia can carry the package's: as a type, a parameter or an element.
const KeepValue = Val{KEEP}
Base.:*(a::Vector{Float64}, ::Union{Type{Keep},KeepValue,Vector{Keep}}) = a
@kernel keeps(q::Vector{Float64}, y0::Vector{Float64}, S::Matrix{Float64}, k::Keep, T::DataType, value::KeepValue, none::Tuple) = begin
    w = exp.(y0)
    m = exp.(S)
    kept = w * k
    twice = w * k * k
    dotted = w .* k
    global_kept = w * KEEP
    unary = *(m, none...)
    given = q * k
    by_type = w * T
    by_value = w * value
    tags = [Keep() for _ in q]
    turned = reverse(tags)
    by_tags = w * turned
    listed = [v * q[1] for v in w]
    new = w * listed[1]
end
@testset "a method that returns the array it is given" begin
    data = (; y0 = copy(INNER.y0), S = copy(INNER.S))
    q, w, m = [1.0, 0.5], exp.(data.y0), exp.(data.S)
    live = (KEEP, Keep, KeepValue(), ())
    for (stored, name, one) in ((:w, :kept, true), (:w, :twice, true), (:w, :dotted, true), (:m, :unary, true), (:w, :by_type, true),
                               (:w, :by_value, true), (:w, :by_tags, true), (:w, :given, false), (:w, :listed, false), (:w, :new, false))
        both, alone = prepare(keeps; want = (stored, name), bound = data), prepare(keeps; want = name, bound = data)
        expected = deepcopy(both(q, live...))
        @test first(expected) == (stored === :w ? w : m)
        a, b = both(q, live...)
        @test (a === b) == one
        @test (b === q) == (name === :given)
        name === :given && continue
        fill!(a, NaN); fill!(b, NaN); fill!(alone(q, live...), NaN)
        @test both(q, live...) == expected
        @test alone(q, live...) == last(expected)
    end
    # Every input of this one is bound, so binding computes it.
    alone = prepare(keeps; want = :global_kept, bound = data)
    fill!(alone(q, live...), NaN)
    @test alone(q, live...) == w
end

# A number, and an array without a dimension, give a comprehension none, and a dotted call over
# that gives what it holds.
@kernel without_dimension(s::Float64, y0::Vector{Float64}) = begin
    w = exp.(y0)
    box = [w for _ in s]
    held = identity.(box)
    filled = [w for _ in fill(s)]
    held_filled = identity.(filled)
    many = [v * s for v in w]
    new = 2.0 .* many
end
@testset "a dotted call over an array without a dimension" begin
    data = (; y0 = copy(INNER.y0))
    w = exp.(data.y0)
    for (name, one) in ((:held, true), (:held_filled, true), (:new, false))
        both, alone = prepare(without_dimension; want = (:w, name), bound = data), prepare(without_dimension; want = name, bound = data)
        expected = one ? (w, w) : (w, 6 .* w)
        a, b = both(3.0)
        @test (a, b) == expected && (a === b) == one
        fill!(a, NaN); fill!(b, NaN); fill!(alone(3.0), NaN)
        @test both(3.0) == expected
        @test alone(3.0) == last(expected)
    end
end

# Of the loops of a comprehension, `1:n` has a dimension. A package's `1:stop`, or a `:` of
# the module's own, perhaps has none.
# `*(m;)` is `m`. A plate over numbers alone gives what its only cell gives.
module OwnColon
using ReactiveKernels
const (:) = +
@kernel sum_for_range(s::Float64, n::Int, y0::Vector{Float64}) = begin
    w = exp.(y0)
    boxed = [w for _ in 1:n]
    held = identity.(boxed)
end
end
struct StopBeforeRange end
Base.:(:)(a::Int, ::StopBeforeRange) = a
@kernel ranges_and_plates(s::Float64, n::Int, stop::StopBeforeRange, q::Vector{Float64}, y0::Vector{Float64}, S::Matrix{Float64}) = begin
    w = exp.(y0)
    ranged = [w[i] * s for i in 1:n]
    doubled = 2.0 .* ranged
    to_length = 2.0 .* [w[i] * q[i] for i in 1:length(q)]
    boxed = [w for _ in 1:stop]
    held = identity.(boxed)
    A = exp.(S)
    m::Matrix{Float64} = s > 0 ? A : -A
    same = *(m;)
    split = plate(q, w) do a, b
        b > 2 ? a * b : 2.0 * a + 1.0
    end
    beside = plate(s, w) do a, b; a * b; end
    whole = plate(s, Ref(w)) do a, b; b; end
end
@testset "loops over a range, a call with an empty keyword list, and plates" begin
    q, data = [1.0, 0.5], (; y0 = copy(INNER.y0), S = copy(INNER.S))
    w, A, s = exp.(data.y0), exp.(data.S), 3.0
    # The value, whether it is the stored array, and whether the plan shows that it is new.
    for (name, stored, value, one, new) in ((:ranged, :w, n -> s .* w[1:n], false, true), (:doubled, :w, n -> 2s .* w[1:n], false, true),
                                            (:to_length, :w, n -> 2.0 .* w .* q, false, true), (:held, :w, n -> w, true, false),
                                            (:same, :A, n -> A, true, false), (:split, :w, n -> ifelse.(w .> 2, q .* w, 2.0 .* q .+ 1.0), false, true),
                                            (:beside, :w, n -> s .* w, false, true), (:whole, :w, n -> w, true, false))
        kept = stored === :w ? w : A
        both, alone = prepare(ranges_and_plates; want = (stored, name), bound = data), prepare(ranges_and_plates; want = name, bound = data)
        @test any(r -> r.op isa ReactiveKernels._BoundConstant && r.op.value isa ReactiveKernels._BoundStorage && 1 in r.op.value.made, alone.plan.recipes) == new
        live(k, n) = k(s, n, StopBeforeRange(), q)
        for n in (name in (:ranged, :doubled) ? (2, 0) : (2,))
            a, b = live(both, n)
            @test (a, b) == (kept, value(n)) && (a === b) == one
            fill!(a, NaN); fill!(b, NaN); fill!(live(alone, n), NaN)
            @test live(both, n) == (kept, value(n))
            @test live(alone, n) == value(n)
        end
    end
    own = prepare(OwnColon.sum_for_range; want = (:w, :held), bound = (; data.y0))
    a, b = own(s, 2)
    @test a === b == w
    fill!(a, NaN)
    @test own(s, 2) == (w, w)
end

# The reverse derivative of a kernel that returns arrays, by its caller and in place.
slope(f, q) = (g = zero(q); Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(copy(q), g)); g)
# Enzyme refuses two kinds of correct code here, each with a reproducer of its own under
# `benchmark/`: `repro_enzyme_address_or_number.jl` and `repro_enzyme_constant_copy_reshape.jl`.
# Any other error, and a wrong gradient, fails.
function slope_or_refusal(f, q)
    try
        slope(f, q)
    catch err
        text = sprint(showerror, err)
        # By the method that looks the result up: the frames of Julia's own below it have other names on each version.
        err isa Enzyme.Compiler.IllegalTypeAnalysisException && occursin("_look_up_result", text) && return :address_or_number
        err isa Enzyme.Compiler.EnzymeNoDerivativeError && occursin("(ijl_reshape_array)", text) &&
            return :constant_copy_reshape
        rethrow()
    end
end
@kernel fitted_and_kept(a::Float64, b::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    mu = exp.(a .+ b .* x)
    terms = plate(y, mu) do yi, m; (yi - m)^2; end
    ll::Float64 = sum(terms)
    return ll, mu
end
@kernel split_by_sign(x::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(x, y) do xi, yi
        yi > 0 ? xi * yi : 2.0 * xi + 1.0
    end
    return cells
end
# `repeat(x)` is `x`, and what is computed from any `repeat` is new.
@kernel times_repeated(q::Vector{Float64}, y0::Vector{Float64}) = begin
    w = exp.(y0)
    direct = repeat(w, 2) .* q
    r = repeat(w, 2)
    stepped = r .* q
    by_keyword = q .* repeat(w; outer = 2)
end
@testset "a result computed from a repeated stored array" begin
    q, twice = [1.0, 0.5, -2.0, 0.25], repeat(exp.(INNER.y0), 2)
    for name in (:direct, :stepped, :by_keyword)
        f = prepare(times_repeated; want = name, bound = (; y0 = copy(INNER.y0)))
        # 0 leaves a result as the call made it, and -1 would look it up.
        @test occursin("Val{(0,)}()", string(code_expr(f)))
        @test f(q) == twice .* q
        @test slope(q -> sum(f(q)), q) ≈ twice
    end
end

# An index that is an array with a dimension gives `x[i]` one. `boxes[k]` and `lists[point]`
# are arrays without one, and a dotted call over them gives the stored array they hold.
# `pair[rows]` is a tuple and `lists[rows]` a new list, both of stored arrays.
@kernel indexed(q::Vector{Float64}, s::Float64, y0::Vector{Float64}, rows::Vector{Int}, k::Int) = begin
    w = exp.(y0)
    lists = [w, 2 .* w]
    boxes = [fill(w), fill(w)]
    pair = (exp.(y0), 3 .* w)
    point = fill(k)
    declared::Array{Int,0} = fill(k)
    gathered = s .* q[rows]
    folded = w[rows] .* 2.0
    masked = s .* q[q .> 0.0]
    next = s .* q[rows .- 1]
    of_box = identity.(boxes[k])
    at_point = identity.(lists[point])
    at_declared = identity.(lists[declared])
    of_pair = identity.(pair[rows])
    of_list = identity.(lists[rows])
    total::Float64 = sum(abs2, q)
end
spoil_all!(x::AbstractArray{Float64}) = fill!(x, NaN)
spoil_all!(x) = foreach(spoil_all!, x)
@testset "a dotted call over an indexed array: $which" for (which, names) in (("bound indices", (:y0, :rows, :k)), ("live indices", (:y0,)))
    q, s, data = [1.0, 0.5], 3.0, (; y0 = copy(INNER.y0), rows = [2, 2], k = 1)
    w, bound = exp.(data.y0), NamedTuple{names}(data)
    live = Tuple(data[n] for n in (:rows, :k) if !(n in names))
    form(want) = prepare(indexed; want, bound)
    mark(f) = match(r"Val\{\(([^)]*)\)\}\(\)", string(code_expr(f)))[1]
    # Beside `w`, which binding computed: 0 leaves a result as the call made it, its own
    # position copies what binding computed, and -1 looks it up.
    folded = isempty(live) ? "1, 2" : "1, 0"
    for (name, value, marked) in ((:gathered, [1.5, 1.5], "1, 0"), (:masked, [3.0, 1.5], "1, 0"), (:next, [3.0, 3.0], "1, 0"),
                                  (:folded, 2.0 .* w[[2, 2]], folded), (:of_box, w, "1, -1"), (:at_point, w, "1, -1"), (:at_declared, w, "1, -1"))
        both, f = form((:w, name)), form(name)
        @test mark(both) == marked
        result, pair = f(q, s, live...), both(q, s, live...)
        @test result == value && pair == (w, value)
        foreach(x -> fill!(x, NaN), (result, pair...))
        @test f(q, s, live...) == value && both(q, s, live...) == (w, value)
    end
    # The type of these says that they hold arrays, which are the kernel's.
    for (name, value) in ((:of_pair, (3 .* w, 3 .* w)), (:of_list, [2 .* w, 2 .* w]))
        f = form(name)
        result = f(q, s, live...)
        @test result == value
        spoil_all!(result)
        @test f(q, s, live...) == value
    end
    kept = form((:w, :of_box, :at_point))(q, s, live...)
    @test kept[1] === kept[2] === kept[3]
    # Results that binding computed beside those of a call.
    both, summed = form((:gathered, :folded)), form((:folded, :total))
    @test slope(q -> (r = both(q, s, live...); sum(r[1]) + sum(r[2]) * q[1]), q) ≈ [4.0 * w[2], 2s]
    @test slope(q -> (r = summed(q, s, live...); sum(r[1]) * q[2] + r[2]), q) ≈ [2.0, 1.0 + 4.0 * w[2]]
end

# `x[i]` copies the entries of an array of numbers. Those of a list are stored arrays, and a
# `Shelf` gives the one that it holds.
struct Shelf <: AbstractVector{Float64}
    held::Vector{Float64}
end
Base.size(x::Shelf) = size(x.held)
Base.getindex(x::Shelf, i::Int) = x.held[i]
Base.getindex(x::Shelf, ::Vector{Int}) = x.held
@kernel copies(q::Vector{Float64}, s::Float64, x::Vector{Float64}, S::Matrix{Float64}, flags::BitVector, rows::Vector{Int},
               span::UnitRange{Int}, k::Int) = begin
    w = exp.(x)
    lists::Vector{Vector{Float64}} = [2 .* x, 3 .* x]
    shelf::Shelf = Shelf(4 .* x)
    declared::Vector{Float64} = exp.(x)
    scaled = s .* x[rows]
    of_declared = s .* declared[rows]
    column = s .* S[rows, k]
    both = q[rows] .* x[rows]
    alone = x[rows]
    flagged = s .* x[flags]
    spanned = s .* x[span]
    of_list = lists[rows]
    one_of_list = lists[k]
    of_shelf = shelf[rows]
    over_shelf = identity.(shelf[rows])
end
@testset "an indexed array of numbers is a copy" begin
    data() = (; x = [0.5, 1.5], S = [0.7 0.2; -0.4 1.1], flags = BitVector([false, true]), rows = [2, 2], span = 1:2, k = 1)
    q, s, given = [1.0, 0.5], 3.0, data()
    marks(want) = match(r"Val\{\(([^)]*)\)\}\(\)", string(code_expr(prepare(copies; want, bound = data()))))[1]
    for (name, value, slope_q, slope_s) in (
            (:scaled, [4.5, 4.5], [0.0, 0.0], 3.0), (:of_declared, 3 .* exp.([1.5, 1.5]), [0.0, 0.0], 2exp(1.5)),
            (:column, 3 .* [-0.4, -0.4], [0.0, 0.0], -0.8), (:both, [0.75, 0.75], [0.0, 3.0], 0.0),
            (:alone, [1.5, 1.5], [0.0, 0.0], 0.0), (:flagged, [4.5], [0.0, 0.0], 1.5), (:spanned, [1.5, 4.5], [0.0, 0.0], 2.0))
        @test marks((:w, name)) == (name === :alone ? "1, 2" : "1, 0")
        f = prepare(copies; want = name, bound = given)
        a, b = f(q, s), f(q, s)
        @test a == b == value
        @test !any(x -> Base.mightalias(x...), ((a, b), (a, q), (a, given.x), (a, given.S)))
        fill!(a, NaN)
        @test b == f(q, s) == value
        @test slope(q -> sum(f(q, s)), q) ≈ slope_q
        @test only(slope(s -> sum(f(q, s[1])), [s])) ≈ slope_s
    end
    for (name, value) in ((:of_list, [[1.5, 4.5], [1.5, 4.5]]), (:one_of_list, [1.0, 3.0]), (:of_shelf, [2.0, 6.0]), (:over_shelf, [2.0, 6.0]))
        @test marks((:w, name)) == "1, -1"
        f = prepare(copies; want = name, bound = data())
        result = f(q, s)
        @test result == value
        spoil_all!(result)
        @test f(q, s) == value
    end
end

@testset "reverse derivatives through results that may be stored" begin
    q, w, A = [1.0, 0.5], exp.(INNER.y0), exp.(INNER.S)
    two, chain = inner((:w, :A)), inner((:x, :chain))
    # What the plan proves is differentiated: new in each call, or computed at binding.
    for (f, want) in ((prepare(reads_live), 1 .+ w), (prepare(reads_stored), w), (prepare(reads_both), 1 .+ w .^ 2),
                      (q -> sum(LIVE(q)), w), (q -> sum(STORED(q) .* q), w),
                      (q -> (r = BOTH(q); sum(r[1] .* r[2])), w .^ 2),
                      (q -> (r = two(q); sum(r[1] .* q) + sum(r[2]) * q[1]), w .+ [sum(A), 0]),
                      (q -> (r = chain(q); sum(r[1] .* r[2])), 2 .* w .^ 2))
        @test slope(f, q) ≈ want
    end
    # Through `prepare_ad`: a fit that is kept beside the gradient, and a plate that the
    # binding splits by its branches.
    x, y, seed = [0.5, -1.0, 2.0, 0.25], [1.0, -0.5, 0.75, -2.0], [1.0, -2.0, 0.5, 3.0]
    backend, slopes = AutoEnzyme(; mode = Enzyme.Reverse), (Ref(NaN), Ref(NaN))
    fit = prepare_ad(prepare(fitted_and_kept; bound = (; x, y)), backend, 0.1, 0.2; active = (:a, :b), retain = (:mu,))
    snapshots = map(((0.1, 0.2), (-0.02, 0.13))) do (a, b)
        mu = exp.(a .+ b .* x)
        value, _, held = ReactiveKernels.ad_value_gradient_and_retained!(fit, slopes, a, b)
        @test value ≈ sum(abs2, mu .- y) && held.mu ≈ mu
        @test [slopes[1][], slopes[2][]] ≈ [sum(2 .* (mu .- y) .* mu), sum(2 .* (mu .- y) .* mu .* x)]
        held.mu => mu
    end
    @test all(((held, mu),) -> held ≈ mu, snapshots)
    branches = prepare_ad_pullback(prepare(split_by_sign; bound = (; y), want = :cells), backend, seed, x; active = :x)
    into = fill(NaN, 4)
    cells, _ = ReactiveKernels.ad_value_and_pullback!(branches, into, seed, x)
    @test cells ≈ ifelse.(y .> 0, x .* y, 2.0 .* x .+ 1.0)
    @test into ≈ seed .* ifelse.(y .> 0, y, 2.0)
    # The others are looked up.
    again, shapes, cell, lists, nested = inner(:again), inner((:A, :flat)), inner((:cell, :x)), inner(:listed), inner(:nested)
    for (f, want, known) in ((q -> sum(again(q) .* q), w, :address_or_number),
                             (q -> (r = cell(q); sum(r[1][] .* r[2])), w .^ 2, :address_or_number),
                             (q -> (r = lists(q); sum(r[1] .* r[2])), w .^ 2, :address_or_number),
                             (q -> (r = nested(q); sum(r[1][1] .* r[2][1])), w .^ 2, :address_or_number),
                             (q -> (r = OTHER(q); sum(r[1]) * q[1] + sum(r[2]) * q[2]), [sum(A), sum(A[:, 1])], :constant_copy_reshape),
                             (q -> (r = shapes(q); sum(r[1]) * q[1] + sum(r[2]) * q[2]), [sum(A), sum(A)], :constant_copy_reshape))
        found = slope_or_refusal(f, q)
        @test found isa Symbol ? found === known : found ≈ want
    end
end
