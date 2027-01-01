module ReductionsAlongDimensionTests
# `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` along a dimension. The
# expected values are Base's: the first of equal entries, `-0.0` below `0.0`,
# and a `NaN` as both the smallest and the largest entry.
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

const M, V, F = Matrix{Float64}, Vector{Float64}, Float64

@kernel any_above(x::M, c::F) = begin
    rows = vec(any(x .> c; dims = 2))
    columns = vec(any(x .> c; dims = 1))
end
@kernel all_above(x::M, c::F) = begin
    rows = dropdims(all(x .> c; dims = 2); dims = 2)
    columns = vec(all(x .> c; dims = 1))
end
@kernel mask_reduced(mask::Matrix{Bool}) = begin
    some = any(mask; dims = 1)
    every = all(mask; dims = 2)
end
@kernel undefined_rows(x::M) = begin
    out = any(isnan, x; dims = 2)
end
@kernel smallest(x::M) = begin
    in_row = argmin(x; dims = 2)
    in_column = argmin(x; dims = 1)
end
@kernel largest(x::M) = begin
    in_row = argmax(x; dims = 2)
    in_column = argmax(x; dims = 1)
end
@kernel lowest(x::M) = begin
    (low, at) = findmin(x; dims = 2)
end
@kernel highest(x::M) = begin
    (high, at) = findmax(x; dims = 1)
end
# The usual use: the column of each row's smallest finite cost, and another
# matrix read there.
@kernel cheapest(cost::M, value::M) = begin
    at = argmin(ifelse.(isfinite.(cost), cost, Inf); dims = 2)
    column = getindex.(vec(at), 2)
    chosen = vec(value[at])
end
@kernel smallest_entry(x::V) = begin
    at = argmin(x; dims = 1)
    top = findmax(x; dims = 1)[1]
end

const TIES = [3.0 1.0 1.0; -0.0 0.0 2.0; 0.0 -0.0 1.0; 5.0 NaN 4.0; NaN NaN 2.0]
const COST = [Inf 2.0 2.0; NaN 7.0 6.0; Inf Inf Inf; 0.0 -0.0 1.0; 4.0 4.0 -Inf]
const CASES = [
    (:any_above, any_above, (; x = TIES, c = 1.5), (:rows, :columns)),
    (:all_above, all_above, (; x = TIES, c = -0.5), (:rows, :columns)),
    (:mask_reduced, mask_reduced, (; mask = Matrix(TIES .> 1.0)), (:some, :every)),
    (:undefined_rows, undefined_rows, (; x = TIES), (:out,)),
    (:smallest, smallest, (; x = TIES), (:in_row, :in_column)),
    (:largest, largest, (; x = TIES), (:in_row, :in_column)),
    (:lowest, lowest, (; x = TIES), (:low, :at)),
    (:highest, highest, (; x = TIES), (:high, :at)),
    (:cheapest, cheapest, (; cost = COST, value = reshape(1.0:15.0, 5, 3) |> collect), (:column, :chosen)),
    (:smallest_entry, smallest_entry, (; x = [2.0, 0.0, -0.0, 7.0]), (:at, :top)),
]
allocated(f, args) = (f(args...); f(args...); @allocated f(args...))
# A result that nobody reads can vanish with its bytes, so the count keeps it, and the call stays a call.
@noinline kept_call(f::F, args::T) where {F,T} = f(args...)
value_bytes(f::F, args::T) where {F,T} =
    (f(args...); f(args...); @allocated Base.donotdelete(kept_call(f, args)))

@testset "buffers of reductions along a dimension" begin
    @testset "$name" for (name, kernel, given, want) in CASES
        native = prepare(kernel; want)
        held = prepare_nonallocating(kernel, given...; want)
        # The first call returns the same type of array as the later ones.
        first_result, expected = held(given...), native(given...)
        @test isequal(first_result, expected) && typeof(first_result) === typeof(expected)
        @test isequal(held(given...), expected) && typeof(held(given...)) === typeof(expected)
        @test allocated(held, values(given)) == 0
        # Other entries of the same sizes, then other sizes.
        other = map(a -> a isa AbstractArray ? reverse(a) : a, given)
        @test isequal(held(other...), native(other...))
        more = map(a -> a isa AbstractArray ? cat(a, a; dims = 1) : a, given)
        @test isequal(held(more...), native(more...)) && typeof(held(more...)) === typeof(native(more...))
        one = map(a -> a isa AbstractMatrix ? a[1:1, :] : a isa AbstractVector ? a[1:1] : a, given)
        @test isequal(held(one...), native(one...)) && typeof(held(one...)) === typeof(native(one...))
    end
end
@testset "Base's answer for an empty dimension" begin
    held = prepare_nonallocating(smallest, TIES; want = :in_row)
    @test isequal(held(zeros(0, 3)), argmin(zeros(0, 3); dims = 2))
    @test_throws ArgumentError held(zeros(3, 0))
    held = prepare_nonallocating(any_above, TIES, 1.5; want = :rows)
    @test held(zeros(3, 0), 1.0) == falses(3)
    @test held(zeros(0, 3), 1.0) == falses(0)
    held = prepare_nonallocating(undefined_rows, TIES; want = :out)
    @test held(zeros(3, 0))::Matrix{Bool} == falses(3, 1)
    @test held(zeros(0, 3))::Matrix{Bool} == falses(0, 1)
end

# Forced bounds checks can change the SIMD rounding of short columns on Julia 1.10.
function same_square_sums(actual, expected)
    if Base.JLOptions().check_bounds == 1
        return size(actual) == size(expected) && isapprox(actual, expected; rtol = 1e-13)
    end
    isequal(actual, expected)
end

@kernel vector_column_squares(X::M, m::V) = begin
    s = sum(abs2, X .- m; dims = 1)
end
@testset "column sums with one offset per row" begin
    p = prepare(vector_column_squares)
    q = prepare_nonallocating(vector_column_squares, ones(5, 60), ones(5))
    for n in (5, 9, 12, 16, 17)
        X = [sin(i * j) for i in 1:n, j in 1:60]
        m = cos.(1:n)
        expected = sum(abs2, X .- m; dims = 1)
        @test same_square_sums(p(X, m), expected)
        @test same_square_sums(q(X, m), expected)
        @test value_bytes(q, (X, m)) == 0
    end
end

# The offset can be declared first. A comma and a semicolon both introduce dims.
@kernel column_squares(m::M, X::M) = begin
    s = sum(abs2, X .- m, dims = 1)
end
@kernel row_squares(m::V, X::M) = begin
    s = sum(abs2, X .- m; dims = 2)
end
@testset "squared differences along dimension $d" for (d, spec) in ((1, column_squares), (2, row_squares))
    sample(n, k) = (d == 1 ? [cos(j) for _ in 1:1, j in 1:k] : cos.(1:n),
                    [sin(i * j) for i in 1:n, j in 1:k])
    p = prepare(spec)
    q = prepare_nonallocating(spec, sample(10, 5)...)
    # Base changes the order of addition above 16 rows and again above 1024.
    for n in (0, 1, 2, 5, 15, 16, 17, 1024, 1025)
        m, X = sample(n, 29)
        for offset in (m, d == 1 ? reverse(X) : m[1:min(1, n)])
            expected = sum(abs2, X .- offset; dims = d)
            @test same_square_sums(p(offset, X), expected)
            @test same_square_sums(q(offset, X), expected)
            @test value_bytes(q, (offset, X)) == 0
        end
    end
    # One row of X expands against all rows of m.
    X = [sin(j * 1.1) for _ in 1:1, j in 1:60]
    for n in (4, 8, 12, 16, 17)
        m = d == 1 ? [cos(i * j) for i in 1:n, j in 1:60] : cos.(1:n)
        expected = sum(abs2, X .- m; dims = d)
        @test same_square_sums(p(m, X), expected)
        @test same_square_sums(q(m, X), expected)
        @test value_bytes(q, (m, X)) == 0
    end
    m, X = sample(23, 0)
    @test same_square_sums(q(m, X), sum(abs2, X .- m; dims = d))
    m, X = sample(23, 6)
    bad = d == 1 ? m[:, 1:2] : m[1:2]
    @test_throws DimensionMismatch p(bad, X)
    @test_throws DimensionMismatch q(bad, X)
    # Stress the alias check on both inputs with the kernel's own buffer.
    a = q(m, X)
    old = copy(a)
    @test same_square_sums(q(m, a), sum(abs2, old .- m; dims = d))
    @test isequal(a, old)
    a = q(m, X)
    offset = d == 1 ? a : vec(a)
    old = copy(offset)
    @test same_square_sums(q(offset, X), sum(abs2, X .- old; dims = d))
    @test isequal(offset, old)
end

@kernel single_row_squares(X::M, m::M) = begin
    s = sum(abs2, X .- m; dims = 2)
end
@testset "a singleton on either side of one row" begin
    p = prepare(single_row_squares)
    q = prepare_nonallocating(single_row_squares, ones(1, 60), ones(1, 1))
    for k in (0, 1, 15, 16, 17, 60, 1023, 1024, 1025, 2050)
        X = [sin(j * 1.1) for _ in 1:1, j in 1:k]
        m = [cos(j) for _ in 1:1, j in 1:k]
        for (x, b) in ((X, fill(cos(1.0), 1, 1)), (fill(sin(1.1), 1, 1), m))
            expected = sum(abs2, x .- b; dims = 2)
            @test same_square_sums(p(x, b), expected)
            @test same_square_sums(q(x, b), expected)
            @test value_bytes(q, (x, b)) == 0
        end
    end
end

@kernel vector_total_1(X::M, m::V) = begin
    s = sum(abs2, X .- m; dims = 1)
    total = sum(sin, s)
end
@kernel vector_total_2(X::M, m::V) = begin
    s = sum(abs2, X .- m; dims = 2)
    total = sum(sin, s)
end
@kernel matrix_total_1(X::M, m::M) = begin
    s = sum(abs2, X .- m; dims = 1)
    total = sum(sin, s)
end
@kernel matrix_total_2(X::M, m::M) = begin
    s = sum(abs2, X .- m; dims = 2)
    total = sum(sin, s)
end
# X and the offset have the same size, and on later calls either can be one row, one column or one entry.
with_singletons(A) = (A, A[1:min(1, end), :], A[:, 1:min(1, end)], A[1:min(1, end), 1:min(1, end)])
@testset "squared differences from a full matrix along dimension $d" for (d, spec) in ((1, matrix_total_1), (2, matrix_total_2))
    full(n, k) = ([sin(i * j) for i in 1:n, j in 1:k], [cos(i + 2j) for i in 1:n, j in 1:k])
    p = prepare(spec; want = :s)
    q = prepare_nonallocating(spec, full(10, 5)...; want = :s)
    for n in (0, 1, 2, 5, 15, 16, 17, 40, 1024, 1025), k in (0, 1, 5, 29)
        X, m = full(n, k)
        for x in with_singletons(X), offset in with_singletons(m)
            expected = sum(abs2, x .- offset; dims = d)
            @test same_square_sums(p(x, offset), expected)
            @test same_square_sums(q(x, offset), expected)
            @test value_bytes(q, (x, offset)) == 0
        end
    end
    X, m = full(23, 6)
    for bad in (m[1:22, :], m[:, 1:5])
        @test_throws DimensionMismatch p(X, bad)
        @test_throws DimensionMismatch q(X, bad)
    end
end
@testset "squared differences from a vector along dimension $d" for (d, spec) in ((1, vector_total_1), (2, vector_total_2))
    p = prepare(spec; want = :s)
    q = prepare_nonallocating(spec, ones(10, 5), ones(10); want = :s)
    for n in (1, 2, 16, 17, 40, 1025), k in (0, 1, 5, 29)
        for x in with_singletons([sin(i * j) for i in 1:n, j in 1:k]), offset in (cos.(1:n), [0.3])
            expected = sum(abs2, x .- offset; dims = d)
            @test same_square_sums(p(x, offset), expected)
            @test same_square_sums(q(x, offset), expected)
            @test value_bytes(q, (x, offset)) == 0
        end
    end
end
# The slopes are checked with either Enzyme, the bytes with its `dogfood` line and own library.
const ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) && Enzyme.dogfood_libenzyme().matches
gradient_bytes(ad::A, g, args::T) where {A,T} =
    @allocated Base.donotdelete(kept_call(ad_value_and_gradient!, (ad, g, args...)))
# With registered Enzyme 0.13.244 on Julia 1.10.12 and 1.12.7 some gradients along dimension 1
# stop with this error. Only this error, there and with registered Enzyme, counts as a broken
# check. The `dogfood` line has to give every gradient.
stops_in_registered(e, d) = d == 1 && !isdefined(Enzyme, :require_dogfood_repairs) &&
    e isa Enzyme.Compiler.EnzymeRuntimeActivityError
# An entry that stands for several entries collects their slopes.
function collected_slopes(a, slopes)
    a isa Vector && return vec(sum(slopes; dims = 2))
    sum(slopes; dims = Tuple(i for i in 1:2 if size(a, i) != size(slopes, i)))
end
const MATRIX = [sin(i * j) for i in 1:17, j in 1:5]
const OFFSETS = [cos(i + 2j) for i in 1:17, j in 1:5]
@testset "gradient of squared differences along dimension $d, $name" for (name, X, m) in (
            ("a vector", MATRIX, cos.(1:17)),
            ("one row", MATRIX, [cos(j) for _ in 1:1, j in 1:5]),
            ("one column", MATRIX, reshape(cos.(1:17), 17, 1)),
            ("a full matrix", MATRIX, OFFSETS),
            ("one row minus a full matrix", MATRIX[1:1, :], OFFSETS),
            ("one column minus a full matrix", MATRIX[:, 1:1], OFFSETS),
            ("one row minus a vector", MATRIX[1:1, :], cos.(1:17))), d in (1, 2)
    spec = m isa Vector ? (vector_total_1, vector_total_2)[d] : (matrix_total_1, matrix_total_2)[d]
    D = X .- m
    s = sum(abs2, D; dims = d)
    slopes = 2 .* D .* cos.(s)
    dX, dm = collected_slopes(X, slopes), -collected_slopes(m, slopes)
    k = prepare_nonallocating(spec, X, m; want = :total)
    for (active, slope) in ((:X, dX), (:m, dm))
        ad = prepare_ad(k, AutoEnzyme(), X, m; active)
        g, stopped = similar(slope), false
        for _ in 1:2
            fill!(g, NaN)
            value = try
                first(ad_value_and_gradient!(ad, g, X, m))
            catch e
                stops_in_registered(e, d) || rethrow()
                stopped = true
                break
            end
            @test value ≈ sum(sin, s) && g ≈ slope
        end
        if stopped
            @test_broken false
        else
            @test gradient_bytes(ad, g, (X, m)) == 0 skip = !ENZYME_REPAIRED
        end
    end
end

@kernel lowest_squares(x::M) = begin
    (low, at) = findmin(x; dims = 2)
    out = sum(abs2, low)
end
@kernel chosen_squares(value::M, cost::M) = begin
    out = sum(abs2, value[argmin(cost; dims = 1)])
end
# The entries at positions have a derivative; the positions have none.
@testset "derivatives of the entries at positions" begin
    x = [3.0 1.0; 2.0 5.0; -4.0 0.5]
    for (kernel, given, expected) in ((lowest_squares, (x,), [0.0 2.0; 4.0 0.0; -8.0 0.0]),
                                      (chosen_squares, (x, [1.0 2.0; 0.5 0.0; 3.0 1.0]), [0.0 0.0; 4.0 10.0; 0.0 0.0]))
        for prepared in (prepare(kernel; want = :out), prepare_nonallocating(kernel, given...; want = :out))
            slope = prepare_ad(prepared, AutoEnzyme(), given...; active = first(inputs(prepared)))
            value, gradient = ad_value_and_gradient(slope, given...)
            @test value == prepare(kernel; want = :out)(given...) && gradient == expected
        end
    end
end
end
