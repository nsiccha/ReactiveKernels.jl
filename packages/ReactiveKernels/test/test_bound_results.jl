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
