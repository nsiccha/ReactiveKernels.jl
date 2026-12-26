module JAXNamedRangeTests
# A range with a name, `r = 2:length(x); x[r]`, and what Julia computes from one,
# `r .- 1`, read a vector entry by entry, with a check of every index at each call. They
# are slices now, as the written `x[2:length(x)]` is.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const M = Matrix{Float64}
const CASES = NamedTuple[]
const KERNELS = Dict{Symbol,Any}()
@traceable differences(x) = begin r = 2:length(x); x[r] .- x[r .- 1] end
@traceable ahead(x) = begin r = 1:length(x)-1; x[1 .+ r] .* x[r] end
@traceable twice_shifted(x) = begin r = 3:length(x); s = r .- 1; x[r] .+ x[s .- 1] .* x[s] end
@traceable empty_range(x) = begin r = 3:2; vcat(x[r], x[1:0], 1.0) end
@traceable one_entry(x) = begin r = 2:2; x[r] end
@traceable whole_axis(x) = begin r = eachindex(x); x[r] .* 2 end
@traceable past_the_end(x) = begin r = 2:length(x)+1; x[r] end
@traceable before_the_start(x) = begin r = 1:length(x); x[r .- 1] end
@traceable empty_outside(x) = begin r = 9:8; vcat(x[r], x) end
@traceable first_and_last(x) = vcat(first(x, 2), last(x, 3))
@traceable more_than_there_are(x) = vcat(first(x, 9), last(x, 9))
@traceable stored(x) = begin a = zeros(length(x)); r = 2:length(x); a[r] = x[r .- 1]; a[r .- 1] .+= x[r]; a end
@traceable of_a_matrix(x) = begin A = x * x'; r = 2:length(x); vec(sum(A[r, r .- 1]; dims = 1)) .+ A[1, r] end
@traceable with_positions(x) = begin A = x * x'; r = 2:3; vec(A[r, [3, 1]]) end
@traceable in_a_loop(x) = begin s = 0.0; r = 2:length(x); q = r .- 1; for i in q; s += x[i] * x[i + 1]; end; [s] end
@traceable in_a_function(x, r) = x[r] .^ 2
@traceable passed_on(x) = in_a_function(x, 2:length(x))
@traceable stepped(x) = begin r = 1:2:length(x); x[r] .* 3 end
@traceable by_floats(x) = begin r = 2:length(x); (r .- 0.5) .* x[r] end
for f in (differences, ahead, twice_shifted, empty_range, one_entry, whole_axis, past_the_end, before_the_start,
          empty_outside, first_and_last, more_than_there_are, stored, of_a_matrix, with_positions, in_a_loop,
          passed_on, stepped, by_floats)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(x::V) = begin
        y = $f(x)
        total = sum(y .* cos.(y)) + length(y)
        return total
    end
    KERNELS[Symbol(f)] = k
    push!(CASES, (; name = string(f), kernel = k, args = ([0.5, 1.5, -0.25, 2.0],), have = (:x,), data = (), want = :total, grad = true))
end
# Rows of different lengths in a plate.
@kernel in_rows(b::V, rows::Vector{V}) = begin
    cells = plate(rows, Ref(b)) do y, b
        r = 2:3
        n = 2:length(y)
        sum(y[r]) * b[1] + sum(y[n] .* y[n .- 1]) * b[2]
    end
    total = sum(cells)
    return total
end
for (name, rows) in ("rows" => [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]], "a short row" => [[1.0, 2.0, 3.0], [4.0, 5.0]])
    push!(CASES, (; name, kernel = in_rows, args = ([0.5, 0.2], rows), have = (:b, :rows), data = (:rows,), want = :total, grad = true))
end

@testset "ranges with a name give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$name reads a slice" for name in (:differences, :ahead, :twice_shifted, :one_entry, :whole_axis,
        :first_and_last, :stored, :of_a_matrix, :passed_on, :by_floats)
    text = split(jax_source(KERNELS[name]; have = (:x,), want = :total).text, "def kernel(")[2]
    @test !occursin(r"^ *_rk_check\("m, text)
end

end
