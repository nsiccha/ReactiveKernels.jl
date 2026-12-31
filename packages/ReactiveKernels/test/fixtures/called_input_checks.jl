# Kernels that call one with an input check (`input_check!`): in straight-line code,
# in the cells of plates and in the steps of scans. Each takes `X`, its length `n`
# and the numbers `ts`, and returns `y`.
module CalledInputChecks
using ReactiveKernels
const RK = ReactiveKernels

called_length(X, n) = (length(X) == n || throw(DimensionMismatch("X must have n entries")); nothing)
@kernel weighted(X::Vector{Float64}, n::Int, t::Float64) = begin
    s = sum(X)
    r = s * t
end
RK.input_check!(weighted, :X, called_length, :X, :n)
# The kernel computes the size that its check reads.
@kernel one_more(X::Vector{Float64}, m::Int, t::Float64) = begin
    size_of_X::Int = m + 1
    s = sum(X)
    r = s * t
    return r
end
RK.input_check!(one_more, :X, called_length, :X, :size_of_X)

# The value to check is computed.
@kernel straight(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    r = weighted(2 .* X, n, 2.0)
    y = r .* ts
end
# Every cell checks the same.
@kernel cells(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        weighted(X, n, t)
    end
end
@kernel zipped(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts, n) do t, k
        weighted(X, k, t)
    end
end
@kernel nested(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        inner = plate(X) do x
            weighted(X, n, t * x)
        end
        sum(inner)
    end
end
@kernel steps(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = scan(ts; init = 0.0) do total, t
        next = total + weighted(X, n, t)
        (next, next)
    end
end
# The size, the checked value or both belong to the cell or step.
@kernel computed_size(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        one_more(X, n - 1, t)
    end
end
@kernel cell_size(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        weighted(X, t > 0 ? n : n + 0, t)
    end
end
@kernel cell_value(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        weighted(t .* X, n, 1.0)
    end
end
@kernel branch(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        t > 0 ? weighted(X, n, t) : 0.0
    end
end
@kernel carried(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = scan(ts; init = 0.0) do last_value, t
        next = weighted(X .+ last_value, n, t)
        (next, next)
    end
end

const data = (; X = [1.0, 2.0, 3.0], n = 3, ts = [2.0, -1.0])
# Each kernel and its `y` for `data`.
const kernels = (; straight = (straight, [48.0, -24.0]), cells = (cells, [12.0, -6.0]),
    zipped = (zipped, [12.0, -6.0]), nested = (nested, [72.0, -36.0]), steps = (steps, [12.0, 6.0]),
    computed_size = (computed_size, [12.0, -6.0]), cell_size = (cell_size, [12.0, -6.0]),
    cell_value = (cell_value, [12.0, -6.0]), branch = (branch, [12.0, 0.0]),
    carried = (carried, [12.0, -42.0]))
# Those without a cell or step where `ts` is empty.
const in_cells = Base.structdiff(kernels, NamedTuple{(:straight,)})
end
