# One kernel per use of a reduction along a dimension that gives a truth value or
# a position, each with one vector of numbers as its result, so that every target
# is compared with native Julia in the same way.
using ReactiveKernels

@kernel along_truth(x::Matrix{Float64}, c::Float64) = begin
    above = x .> c
    out = vcat(vec(any(above; dims = 2)), vec(any(above; dims = 1)),
               vec(all(above; dims = 2)), vec(all(above; dims = 1)),
               vec(any(isnan, x; dims = 2)), vec(all(isfinite, x; dims = 1))) .* 1.0
end
@kernel along_positions(x::Matrix{Float64}) = begin
    low = argmin(x; dims = 2)
    high = argmax(x; dims = 1)
    out = vcat(getindex.(vec(low), 1), getindex.(vec(low), 2),
               getindex.(vec(high), 1), getindex.(vec(high), 2)) .* 1.0
end
@kernel along_entries(x::Matrix{Float64}) = begin
    (low, at) = findmin(x; dims = 1)
    (high, up) = findmax(x; dims = 2)
    out = vcat(vec(low), getindex.(vec(at), 1), vec(high), getindex.(vec(up), 2))
end
# The usual use: each row's smallest finite cost, and another matrix read there.
@kernel along_choice(cost::Matrix{Float64}, value::Matrix{Float64}) = begin
    at = argmin(ifelse.(isfinite.(cost), cost, Inf); dims = 2)
    out = vcat(vec(value[at]), getindex.(vec(at), 2))
end
@kernel along_vector(x::Vector{Float64}) = begin
    (low, first_low) = findmin(x)
    (high, first_high) = findmax(x)
    out = [low, first_low, high, first_high, argmin(x), argmax(x)]
end

# Ties, both zeros, `NaN`s, and rows without a finite entry.
const ALONG_X = [3.0 1.0 1.0; -0.0 0.0 2.0; 0.0 -0.0 1.0; 5.0 NaN 4.0; NaN NaN 2.0]
const ALONG_COST = [Inf 2.0 2.0; NaN 7.0 6.0; Inf Inf Inf; 0.0 -0.0 1.0; 4.0 4.0 -Inf]
const ALONG_VALUE = [10.0i + j for i in 1:5, j in 1:3]
const ALONG_CASES = [
    (:along_truth, along_truth, (ALONG_X, 1.5)),
    (:along_truth, along_truth, (ALONG_X[1:1, :], 1.0)),
    (:along_positions, along_positions, (ALONG_X,)),
    (:along_positions, along_positions, (ALONG_X[:, 2:2],)),
    (:along_entries, along_entries, (ALONG_X,)),
    (:along_entries, along_entries, (ALONG_X[2:2, :],)),
    (:along_choice, along_choice, (ALONG_COST, ALONG_VALUE)),
    (:along_vector, along_vector, ([2.0, 0.0, -0.0, 7.0, 7.0],)),
    (:along_vector, along_vector, ([2.0, NaN, -0.0, NaN],)),
    (:along_vector, along_vector, ([4.0],)),
]
# Written out by hand, so that the native kernels are checked too: which rows
# hold an entry above 1.5, and each row's first smallest entry.
const ALONG_ABOVE = [1, 1, 0, 1, 1]
const ALONG_LOWEST = [2, 1, 2, 2, 1]
