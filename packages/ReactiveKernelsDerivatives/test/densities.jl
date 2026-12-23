# Five small densities on toy data for the number type `T` of the module this
# file is included in. Together they use everything the first version covers.

using LinearAlgebra: dot
using LogExpFunctions: logaddexp, logsubexp, xlog1py, xlogy
using ReactiveKernels

const V, M, HALF = Vector{T}, Matrix{T}, T(1) / 2

# Reads of single entries and of a range, elementwise expressions, sums.
@kernel hierarchy(q::V, y::V, sigma::V) = begin
    mu = q[1]
    tau = exp(q[2])
    z = q[3:end]
    theta = mu .+ tau .* z
    prior = -mu^2 / 50 + q[2] - log1p((tau / 5)^2) - sum(abs2, z) / 2
    lp::T = prior - sum(((y .- theta) ./ sigma) .^ 2) / 2
end

# A matrix times a vector, a dot product, and a number read by all rows.
@kernel regression(q::V, X::M, y::V) = begin
    beta = q[1:end-1]
    log_sigma = q[end]
    eta = X * beta
    r = (y .- eta) ./ exp(log_sigma)
    lp::T = -dot(r, r) / 2 - length(y) * log_sigma - dot(beta, beta) / 2
end

# Effects read by group, with ones and zeros as the data.
@kernel groups(q::V, group::Vector{Int}, x::V, k::V) = begin
    effect = q[2:end]
    eta = q[1] .+ effect[group] .* x
    lp::T = sum(k .* eta .- log1p.(exp.(eta))) - sum(abs2, effect) / 2
end

# Branches: two of which one side runs, and one entry by entry.
@kernel branches(q::V, y::V, robust::Bool) = begin
    r = y .- q[1]
    width = exp(q[2])
    loss = if robust
        scaled = r ./ width
        sum(ifelse.(abs.(scaled) .< 1, scaled .^ 2 ./ 2, abs.(scaled) .- HALF))
    else
        sum(abs2, r) / 2
    end
    lp::T = -loss - (q[2] > 0 ? q[2]^2 : sqrt(1 + q[2]^2)) - q[1]^2 / 8
end

# Kernels called from the kernel, and a square matrix between two vectors.
@kernel normal(x::V, mean::V, precision::M) = begin
    d = x .- mean
    value::T = -dot(d, precision * d) / 2
end
@kernel curve(q::V, times::V) = begin
    level::V = q[1] .* exp.(-q[2] .* times) .+ q[3] .* tanh.(times)
end
@kernel nested(q::V, times::V, y::V, precision::M) = begin
    level = curve(q, times)
    fit = normal(y, level, precision)
    lp::T = fit - sum(cos, q) - sum(q .^ 2) / 2
end

# Derivatives that the table writes with branches, at the places where they branch.
# `z` is also a name that the table gives to steps of its own.
@kernel with_xlogy(q::V, z::V) = begin
    lp::T = sum(xlogy.(z, q)) + sum(xlogy.(q, z .+ 1))
end
@kernel with_xlog1py(q::V, z::V) = begin
    lp::T = sum(xlog1py.(z, q)) + sum(xlog1py.(q, z))
end
@kernel with_powers(q::V, z::V) = begin
    lp::T = sum(z .^ q) + sum(q .^ q)
end
@kernel with_logaddexp(q::V, z::V) = begin
    lp::T = sum(logaddexp.(q, z)) + sum(logaddexp.(z, 2 .* q))
end
@kernel with_logsubexp(q::V, z::V) = begin
    lp::T = sum(logsubexp.(q, z))
end
const BRANCHING = (; with_xlogy, with_xlog1py, with_powers, with_logaddexp, with_logsubexp)

const N, GROUPS, COLUMNS = 24, 4, 3
noise(i) = T(sin(12.9898 * i) / 2)
const X = T[sin(i * j) + (j == 1) for i in 1:N, j in 1:COLUMNS]
const Y = T[noise(i) + i / N for i in 1:N]
const TIMES = T[i / 4 for i in 1:6]
const PRECISION = T[i == j ? 2 : 1 / (1 + abs(i - j)) / 4 for i in 1:6, j in 1:6]
const GROUP, SCALE = [mod1(i, GROUPS) for i in 1:N], T[1 + noise(3i) for i in 1:N]
total(xs) = Float64(sum(abs, xs))

# `terms` is how many numbers are added up for one entry of the gradient, and
# `size` bounds the sum of their absolute values: rounding is measured against it.
const DENSITIES = (
    (name = :hierarchy, kernel = hierarchy, q = T[0.3, -0.4, 0.5, -1.2, 0.7, 0.1],
     data = (Y[1:4], T[1, 2, 1.5, 0.5]), terms = 4 + 6, size = 40.0),
    (name = :regression, kernel = regression, q = T[0.4, -0.2, 0.6, -0.3],
     data = (X, Y), terms = N + 6, size = 4total(Y) + 4total(X)),
    (name = :groups, kernel = groups, q = T[0.2, -0.3, 0.8, -0.5, 0.1],
     data = (GROUP, SCALE, T[iseven(i) for i in 1:N]), terms = N + 6, size = 2total(SCALE) + N),
    (name = :branches, kernel = branches, q = T[0.2, 0.3], data = (Y, true),
     terms = N + 6, size = 4total(Y) + N),
    (name = :nested, kernel = nested, q = T[1.1, 0.4, -0.3],
     data = (TIMES, Y[1:6], PRECISION), terms = 6 * 6 + 6, size = 4total(PRECISION) * maximum(TIMES)),
)
