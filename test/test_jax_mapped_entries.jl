module JAXMappedEntryTests
# `sum(x[i] * y[i] for i in eachindex(x))` looked each entry up in the whole of `x` and
# `y`. The arrays are mapped beside the index now, also for `x[i - 1]` and `x[i + 1]`.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const CASES = NamedTuple[]
const KERNELS = Dict{Symbol,Any}()
@traceable products(x, y) = sum(x[i] * y[i] for i in eachindex(x))
@traceable neighbours(x, y) = sum(x[i] * x[i - 1] + y[i] for i in 2:length(x))
@traceable next_ones(x, y) = [x[i + 1] - x[i] for i in 1:length(x)-1]
@traceable two_back(x, y) = [x[i] * x[i - 2] for i in 3:length(x)]
@traceable by_the_index(x, y) = sum(i * x[i] for i in eachindex(x))
@traceable kept_ones(x, y) = sum(x[i] / y[i] for i in eachindex(x) if y[i] > 0)
@traceable in_a_branch(x, y) = sum(i <= length(y) ? x[i] * y[i] : x[i] for i in eachindex(x))
@traceable too_short(x, y) = sum(x[i] * y[i + 2] for i in eachindex(x))
@traceable before_the_first(x, y) = sum(x[i - 1] * y[i] for i in eachindex(x))
@traceable matrix_entries(x, y) = begin A = x * y'; sum(A[i, 2] * x[i] for i in axes(A, 1)) end
@traceable matrix_rows(x, y) = begin A = x * y'; [sum(abs2, A[i, :]) + maximum(A[i, 1:2]) for i in axes(A, 1)] end
@traceable matrix_columns(x, y) = begin A = x * y'; [sum(A[:, j]) * y[j] for j in axes(A, 2)] end
@traceable pairs_of(x, y) = sum(a * b for (a, b) in zip(x, y))
@traceable numbered(x, y) = sum(k * a - y[k] for (k, a) in enumerate(x))
@traceable no_elements(x, y) = sum((x[i] * y[i] for i in 1:0); init = 1.5) + length([x[i] for i in 3:2])
@traceable by_another_index(x, y) = begin p = [2, 1, 3]; sum(x[p[i]] * p[i] * y[i] for i in 1:3) end
@traceable nested(x, y) = sum(x[i] * sum(y[j] * x[j] for j in 1:i) for i in eachindex(x))
@traceable product_of(x, y) = vec([x[i] * y[j] for i in eachindex(x), j in eachindex(y)])
@traceable with_a_start(x, y) = sum((x[i] * y[i] for i in eachindex(x)); init = 0.5)
@traceable captured(x, y) = begin f = i -> x[i] * y[i]; sum(f(i) + x[i] for i in eachindex(x)) end
for f in (products, neighbours, next_ones, two_back, by_the_index, kept_ones, in_a_branch, too_short, before_the_first,
          matrix_entries, matrix_rows, matrix_columns, pairs_of, numbered, no_elements, by_another_index, nested,
          product_of, with_a_start, captured)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(x::V, y::V) = begin
        z = $f(x, y)
        total = sum(abs2, vcat(z, 0.5))
        return total
    end
    KERNELS[Symbol(f)] = k
    for (label, y) in ("as long" => [1.5, -0.5, 0.25, 3.0], "shorter" => [1.5, -0.5, 0.25]), data in ((), (:y,))
        f in (nested, product_of, captured) && data != () && continue
        push!(CASES, (; name = "$f, $label$(data == () ? "" : ", data")", kernel = k, args = ([0.5, 1.5, -0.25, 2.0], y),
                      have = (:x, :y), data, want = :total, grad = true))
    end
end
for f in (:next_ones, :two_back, :no_elements, :with_a_start)
    push!(CASES, (; name = "$f of nothing", kernel = KERNELS[f], args = (Float64[], Float64[]), have = (:x, :y), data = (),
                  want = :total, grad = false))
end

@testset "arrays read at the index of a map give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$name looks no entry up" for name in (:products, :neighbours, :next_ones, :two_back, :by_the_index,
        :kept_ones, :matrix_entries, :matrix_rows, :numbered)
    text = jax_source(KERNELS[name]; have = (:x, :y), want = :total).text
    @test occursin("_rk_entries(", text) || occursin(r"jax\.vmap\([^\n]*\)\(.*\b[xyA]\)", text)
    @test !occursin(r"\b[xyA]\[[ik](_\d+)?( [-+] \d+)?[\],]", text)
end

end
