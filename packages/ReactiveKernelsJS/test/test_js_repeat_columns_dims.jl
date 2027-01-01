module TestJSRepeatColumnsDims
# `repeat`, products with a part of a vector, plates over the columns of a matrix,
# reductions over one dimension, and the reads and writes that go with them in the
# posteriordb models. Each kernel runs in Node and is compared with its native `prepare`.
using ReactiveKernels, Test
import ReactiveKernelsJS
using LogExpFunctions: logsumexp
using ReactiveKernels: js_source, js_run

@kernel repeated(v::Vector{Float64}, M::Matrix{Int}, n::Int, a::Int, b::Int) = begin
    rows = repeat(1:n, a, b)
    cols = repeat(permutedims(1:n), a, b)
    once = repeat(v, a)
    column = repeat(v, a, b)
    block = repeat(M, a, b)
    down = repeat(M, a)
    row = repeat(v', a, b)
    across = repeat(M', a, b)
    flags = repeat(v .> 0, a)
    part = repeat(view(v, 1:length(v)), a, b)
end
const REPEATED = (:rows, :cols, :once, :column, :block, :down, :row, :across, :flags, :part)

@kernel products(A::Matrix{Float64}, B::Matrix{Float64}, x::Vector{Float64}, a::Int, b::Int, j::Int) = begin
    window = A * view(x, a:b)
    turned = B' * view(x, a:b)
    chain = B * A * view(x, a:b)
    column = A * view(B, :, j)
end
@kernel with_integers(A::Matrix{Float64}, n::Vector{Int}, a::Int, b::Int) = begin
    out = A * view(n, a:b)
end
@kernel alike(M::Matrix{Float64}, x::Vector{Int}, n::Int) = begin
    of_window = length(similar(view(x, 1:length(x)), n))
    of_vector = length(similar(x, n))
    rows, cols = size(similar(M))
    turned_rows, turned_cols = size(similar(M'))
end

@kernel by_column(Z::Matrix{Float64}, w::Vector{Float64}, s::Float64) = begin
    normalizer = plate(eachcol(Z)) do z
        logsumexp(z)
    end
    weighted = plate(eachcol(Z), w, s) do z, wi, si
        sum(z) * wi + exp(si)
    end
    rows = plate(eachrow(Z)) do z
        sum(z) + length(z)
    end
    entries = plate(eachcol(Z)) do z
        inner = plate(z) do e
            e^2
        end
        sum(inner)
    end
end

@kernel reduced(M::Matrix{Float64}, N::Matrix{Int}, d::Int, from::Float64) = begin
    lse = logsumexp(M; dims = d)
    lse1 = logsumexp(M; dims = 1)
    lse2 = logsumexp(M; dims = 2)
    lse_int = logsumexp(N; dims = 1)
    total = reduce(+, M; dims = d, init = from)
    product = reduce(*, M; dims = 2, init = from)
    largest = reduce(max, M; dims = d, init = from)
    smallest = reduce(min, M'; dims = 1, init = from)
    count = reduce(+, N; dims = d, init = 3)
end
const REDUCED = (:lse, :lse1, :lse2, :lse_int, :total, :product, :count)
const EXTREMES = (:largest, :smallest)

@kernel read_at(M::Matrix{Float64}, x::Vector{Float64}, K::Matrix{Int}, p::Vector{Int}) = begin
    entries = M[K]
    across = M[K']
    window = view(x, 2:3)[p]
    window_matrix = view(x, 2:3)[K]
    column = view(M, :, 1)[p]
end

# Centered columns, as `gpcm_latent_reg_irt` scales its predictors.
function centered(W)
    out = similar(W)
    for k in 1:size(W, 2)
        col = @view W[:, k]
        mean = sum(col) / size(W, 1)
        @views @. out[:, k] = (col - mean) / 2
    end
    return out
end
function stored(W, v, j)
    out = copy(W)
    out[:, j] .= v
    out[1, :] .+= 1.0
    out[:, 1] .= 2
    return out
end
# Source and destination overlap: Julia reads the source as it was before the store.
function overlapping(W)
    out = copy(W)
    @views out[1, :] .= out[:, 1]
    @views out[:, 2] .= out[:, 1] .+ out[:, 2]
    out[:, 1] .*= out[1, 1]
    return out
end
@kernel written(W::Matrix{Float64}, v::Vector{Float64}, j::Int) = begin
    scaled = centered(W)
    moved = overlapping(W)
    changed = stored(W, v, j)
end

@kernel counted(n::Int, y::Vector{Int}) = begin
    from_zero = collect(0.0:n)
    from_two = collect(2.0:n)
    shifted = Int[k + y[k] for k in 1:length(y)]
    halves = Float64[0.5 * k for k in y]
end

@kernel transposed_data(x::Vector{Float64}, c::Vector{Float64}, M::Matrix{Float64}) = begin
    row = transpose(c)
    turned = M'
    out = x .* row .+ turned
end

@kernel minus(M::Matrix{Float64}) = begin
    out = reduce(-, M; dims = 1, init = 0.0)
end
@kernel both_dims(M::Matrix{Float64}) = begin
    out = reduce(+, M; dims = (1, 2), init = 0.0)
end
@kernel half_start(n::Int) = begin
    out = collect(0.5:n)
end
@kernel summed_range(n::Int) = begin
    out = sum(0.0:n)
end
@kernel three_counts(v::Vector{Float64}) = begin
    out = sum(repeat(v, 1, 2, 1))
end
@kernel kept_columns(M::Matrix{Float64}) = begin
    out = eachcol(M)
end

# Of one type and shape, entry by entry; `exp` may differ from Julia's in the last bits.
# A zero has Julia's sign.
agree(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(agree, a, b))
agree(a::AbstractArray, b::AbstractArray) = eltype(a) === eltype(b) && size(a) == size(b) && all(map(agree, a, b))
agree(a, b) = typeof(a) === typeof(b) && (isequal(a, b) || !iszero(a) && isapprox(a, b; rtol = 1e-14))
# `max` and `min` round nothing: the same numbers, with `0.0` and `-0.0` told apart.
same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a, b) = eltype(a) === eltype(b) && isequal(a, b)
native_error(f, args) = try f(args...); nothing catch e; string(nameof(typeof(e))) end

const Z = [0.1 -Inf 3.0; 2.0 -Inf 1.0]
const TALL = [sin(3.0i + j) for i in 1:40, j in 1:3]  # Julia folds more than 16 rows in blocks
const EMPTY = (zeros(0, 3), zeros(2, 0), zeros(0, 0))
const NO_INTS = zeros(Int, 0, 3)
const ZEROS = [0.0 -0.0 -0.0; -0.0 0.0 -0.0]  # both orders along a row and along a column

@testset "repeat, columns and one dimension in JavaScript" begin
    cases = [
        (repeated, REPEATED, [([0.5, -1.0], [1 2 3; 4 5 6], n, a, b) for n in (0, 3) for a in (0, 1, 2) for b in (0, 1, 3)]),
        (repeated, REPEATED, [(Float64[], NO_INTS, 1, 2, 2), ([1.0], zeros(Int, 2, 0), 1, 2, 2)]),
        ((repeated, want, [([0.5], [1 2], 2, a, b) for (a, b) in ((-1, 1), (1, -1), (-1, -2))]) for want in REPEATED)...,
        (products, (:window, :turned, :chain), [([1.0 2; 3 4], [1.0 0.5; 2 1], [1.0, 2, 3], a, a + 1, 1) for a in 1:2]),
        (products, :column, [([1.0 2; 3 4], [1.0 0.5; 2 1], [1.0], 1, 1, j) for j in 1:3]),
        (products, :window, [([1.0 2; 3 4], [1.0;;], [1.0, 2, 3], 1, 3, 1), ([1.0 2; 3 4], [1.0;;], [1.0, 2, 3], 3, 4, 1),
                             (zeros(0, 2), [1.0;;], [1.0, 2, 3], 1, 2, 1), (zeros(2, 0), [1.0;;], [1.0, 2, 3], 1, 0, 1)]),
        (with_integers, :out, [([1.0 2; 3 4], [1, 2, 3], 2, 3)]),
        (alike, (:of_window, :of_vector, :rows, :cols, :turned_rows, :turned_cols), [(M, [1, 2], n) for M in (Z, EMPTY...) for n in (0, 5)]),
        (alike, :of_window, [(Z, [1, 2], -1)]),
        (alike, :of_vector, [(Z, [1, 2], -1)]),
        (by_column, (:normalizer, :weighted, :rows, :entries), [(M, w, 0.5) for M in (Z, TALL, EMPTY...) for w in (ones(size(M, 2)), [2.0])]),
        (by_column, :weighted, [(Z, [1.0, 2.0], 0.5), ([1.0; 2.0;;], [1.0, 2.0], 0.5)]),
        (reduced, REDUCED, [(M, N, d, 0.25) for (M, N) in ((Z, [1 2; 3 4]), (TALL, [5 6 7]), ([Inf NaN; 1.0 Inf], NO_INTS),
                                                       ((M, NO_INTS) for M in EMPTY)...) for d in 1:3]),
        (reduced, EXTREMES, [(M, NO_INTS, d, from) for M in (Z, TALL, ZEROS, [Inf NaN; 1.0 Inf], EMPTY...) for d in 1:3
                             for from in (0.25, 0.0, -0.0)]),
        (reduced, :lse, [(Z, NO_INTS, d, 0.0) for d in (0, -1)]),
        (reduced, :total, [(Z, NO_INTS, 0, 0.0)]),
        (read_at, (:entries, :across, :window, :window_matrix, :column),
         [([1.0 2; 3 4], [1.0, 2, 3], K, p) for K in ([1 2; 2 1], NO_INTS, zeros(Int, 3, 0)) for p in ([2, 2, 1], Int[])]),
        ((read_at, want, [([1.0 2; 3 4], [1.0, 2, 3], [1 5], [3]), ([1.0 2; 3 4], [1.0, 2, 3], [0 1], [0])])
         for want in (:entries, :across, :window, :window_matrix, :column))...,
        (written, (:scaled, :changed, :moved), [(W, v, 2) for W in ([1.0 2; 3 5],) for v in ([7.0, 8.0], [9.0])]),
        (written, :changed, [([1.0 2; 3 5], v, j) for (v, j) in (([1.0, 2, 3], 1), ([1.0, 2.0], 3))]),
        (written, :scaled, [(M, [1.0], 1) for M in (zeros(2, 0), zeros(0, 2))]),
        (counted, (:from_zero, :from_two, :shifted, :halves), [(n, y) for n in (-1, 0, 1, 2, 7) for y in ([4, 5], Int[])]),
    ]
    sources = [js_source(kernel; want) for (kernel, want, _) in cases]
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        for vectors in (:array, :float64array), ((kernel, want, inputs), source) in zip(cases, sources)
            f = prepare(kernel; want)
            @testset "$want" for (given, outcome) in zip(inputs, js_run(source, :kernel, inputs; vectors))
                raised = native_error(f, given)
                @test outcome.error == raised && !outcome.inputs_mutated
                raised === nothing && @test (want === EXTREMES ? same : agree)(outcome.value, f(given...))
            end
        end
        message(kernel, want, given) = only(js_run(js_source(kernel; want), :kernel, [given])).message
        @test message(repeated, :once, ([0.5], [1;;], 1, -1, 1)) == "no outer repetition count may be negative; got (-1,)"
        @test message(repeated, :column, ([0.5], [1;;], 1, 1, -1)) == "no outer repetition count may be negative; got (1, -1)"
        @test message(reduced, :total, (Z, NO_INTS, 0, 0.0)) == "dimension must be ≥ 1, got 0"
        data = (; c = [1.0, 2.0], M = [1.0 2; 3 4])
        bound = prepare(transposed_data; bound = data, want = (:row, :turned, :out))
        @test agree(only(js_run(js_source(bound), :kernel, [([3.0, 4.0],)])).value, bound([3.0, 4.0]))
    end
end

@testset "the module does not grow with the data" begin
    lines(kernel, want, bound) = count(==('\n'), js_source(prepare(kernel; bound, want)))
    @test lines(repeated, :column, (; v = [1.0], a = 1, b = 1)) == lines(repeated, :column, (; v = ones(30), a = 20, b = 9))
    for want in (:normalizer, :rows)
        @test lines(by_column, want, (; Z = zeros(2, 2))) == lines(by_column, want, (; Z = zeros(30, 20)))
    end
    @test lines(reduced, :lse, (; M = zeros(2, 2), d = 1)) == lines(reduced, :lse, (; M = zeros(30, 20), d = 2))
end

@testset "still refused" begin
    for kernel in (minus, both_dims, half_start, summed_range, three_counts, kept_columns)
        @test_throws ReactiveKernels.JSEmissionError js_source(kernel)
    end
end
end
