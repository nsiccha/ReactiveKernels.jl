# Models as people write them, on toy data of any size. One model has one or more
# spellings of the same density: `arrays` (dotted expressions), `rows` (a plate,
# one row at a time), `loop` (a `for` loop) and `scan`. All take the same inputs
# and return the same number, so their gradients can be compared with each other.

using ReactiveKernels
using LinearAlgebra: Symmetric, cholesky, diag, dot, logdet, I
using LogExpFunctions: log1pexp, logaddexp, logistic, logsumexp
using SpecialFunctions: loggamma
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    normal, student_t, poisson, negative_binomial2, binomial, gamma

const V, M, Ints = Vector{Float64}, Matrix{Float64}, Vector{Int}

# --- one location and scale, a line, groups: the five of the first comparison --------

@kernel normal_arrays(q::V, y::V) = begin
    z = (y .- q[1]) ./ exp(q[2])
    lp::Float64 = -sum(abs2, z) / 2 - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel normal_rows(q::V, y::V) = begin
    mu = q[1]
    s = exp(q[2])
    cells = plate(y) do yi
        -((yi - mu) / s)^2 / 2
    end
    lp::Float64 = sum(cells) - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel normal_loop(q::V, y::V) = begin
    s = exp(q[2])
    rows::Float64 = let total = 0.0
        for i in 1:length(y)
            total -= ((y[i] - q[1]) / s)^2 / 2
        end
        total
    end
    lp::Float64 = rows - length(y) * q[2] - sum(abs2, q) / 2
end

@kernel linear_arrays(q::V, X::M, y::V) = begin
    beta = q[1:end-1]
    r = (y .- X * beta) ./ exp(q[end])
    lp::Float64 = -sum(abs2, r) / 2 - length(y) * q[end] - sum(abs2, q) / 2
end
@kernel linear_rows(q::V, X::M, y::V) = begin
    beta = q[1:end-1]
    s = exp(q[end])
    eta = X * beta
    cells = plate(y, eta) do yi, ei
        -((yi - ei) / s)^2 / 2
    end
    lp::Float64 = sum(cells) - length(y) * q[end] - sum(abs2, q) / 2
end

@kernel logistic_arrays(q::V, group::Ints, x::V, k::V) = begin
    effect = q[2:end]
    eta = q[1] .+ effect[group] .* x
    lp::Float64 = sum(k .* eta .- log1p.(exp.(eta))) - sum(abs2, q) / 2
end
@kernel logistic_rows(q::V, group::Ints, x::V, k::V) = begin
    a = q[1]
    effect = q[2:end]
    cells = plate(group, x, k) do g, xi, ki
        eta = a + effect[g] * xi
        ki * eta - log1p(exp(eta))
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end

@kernel schools_arrays(q::V, y::V, sigma::V) = begin
    tau = exp(q[2])
    theta = q[1] .+ tau .* q[3:end]
    lp::Float64 = -sum(((y .- theta) ./ sigma) .^ 2) / 2 - sum(abs2, q) / 2 - log1p(tau^2)
end
@kernel schools_rows(q::V, y::V, sigma::V) = begin
    mu = q[1]
    tau = exp(q[2])
    z = q[3:end]
    cells = plate(z, y, sigma) do zi, yi, si
        -((yi - (mu + tau * zi)) / si)^2 / 2
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2 - log1p(tau^2)
end

@kernel robust_arrays(q::V, y::V) = begin
    r = (y .- q[1]) ./ exp(q[2])
    lp::Float64 = -sum(ifelse.(abs.(r) .< 1, r .^ 2 ./ 2, abs.(r) .- 0.5)) - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel robust_rows(q::V, y::V) = begin
    mu = q[1]
    s = exp(q[2])
    cells = plate(y) do yi
        r = (yi - mu) / s
        -ifelse(abs(r) < 1, r^2 / 2, abs(r) - 0.5)
    end
    lp::Float64 = sum(cells) - length(y) * q[2] - sum(abs2, q) / 2
end

# --- a regression with group effects ----------------------------------------------------
# q = intercept, two slopes, log tau, log sigma, one effect per group.

@kernel hierarchical_arrays(q::V, X::M, group::Ints, y::V) = begin
    beta = q[2:3]
    tau = exp(q[4])
    sigma = exp(q[5])
    z = q[6:end]
    eta = q[1] .+ X * beta .+ tau .* z[group]
    lp::Float64 = -sum(((y .- eta) ./ sigma) .^ 2) / 2 - length(y) * q[5] - sum(abs2, z) / 2 -
        sum(abs2, beta) / 2 - q[1]^2 / 50 + q[4] - tau^2 / 2 + q[5] - sigma^2 / 2
end
@kernel hierarchical_rows(q::V, X::M, group::Ints, y::V) = begin
    alpha = q[1]
    beta = q[2:3]
    tau = exp(q[4])
    sigma = exp(q[5])
    z = q[6:end]
    fixed = X * beta
    cells = plate(y, fixed, group) do yi, fi, g
        -((yi - (alpha + fi + tau * z[g])) / sigma)^2 / 2
    end
    lp::Float64 = sum(cells) - length(y) * q[5] - sum(abs2, z) / 2 -
        sum(abs2, beta) / 2 - q[1]^2 / 50 + q[4] - tau^2 / 2 + q[5] - sigma^2 / 2
end
@kernel hierarchical_logpdf(q::V, X::M, group::Ints, y::V) = begin
    alpha = q[1]
    beta = q[2:3]
    tau = exp(q[4])
    sigma = exp(q[5])
    z = q[6:end]
    fixed = X * beta
    cells = plate(y, fixed, group) do yi, fi, g
        normal(alpha + fi + tau * z[g], sigma).logpdf(yi)
    end
    # The constants that the other spellings leave out.
    lp::Float64 = sum(cells) + length(y) * log(2pi) / 2 - sum(abs2, z) / 2 -
        sum(abs2, beta) / 2 - q[1]^2 / 50 + q[4] - tau^2 / 2 + q[5] - sigma^2 / 2
end

# --- time series ----------------------------------------------------------------------------
# AR(1): q = mean, atanh of the coefficient, log scale.

@kernel ar1_arrays(q::V, y::V) = begin
    phi = tanh(q[2])
    e = (y[2:end] .- q[1] .- phi .* (y[1:end-1] .- q[1])) ./ exp(q[3])
    lp::Float64 = -sum(abs2, e) / 2 - (length(y) - 1) * q[3] - sum(abs2, q) / 2
end
@kernel ar1_loop(q::V, y::V) = begin
    phi = tanh(q[2])
    s = exp(q[3])
    rows::Float64 = let total = 0.0
        for t in 2:length(y)
            total -= ((y[t] - q[1] - phi * (y[t-1] - q[1])) / s)^2 / 2
        end
        total
    end
    lp::Float64 = rows - (length(y) - 1) * q[3] - sum(abs2, q) / 2
end

# A hidden AR(1) state made from its innovations: q = log scale of the steps,
# log scale of the noise, atanh of the coefficient, one innovation per time.
@kernel state_loop(q::V, y::V) = begin
    step = exp(q[1])
    noise = exp(q[2])
    phi = tanh(q[3])
    rows::Float64 = let total = 0.0, x = 0.0
        for t in 1:length(y)
            x = phi * x + step * q[3+t]
            total -= ((y[t] - x) / noise)^2 / 2
        end
        total
    end
    lp::Float64 = rows - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel state_scan(q::V, y::V) = begin
    step = exp(q[1])
    noise = exp(q[2])
    phi = tanh(q[3])
    x = scan(q[4:end]; init = 0.0) do before, z
        now = phi * before + step * z
        (now, now)
    end
    lp::Float64 = -sum(((y .- x) ./ noise) .^ 2) / 2 - length(y) * q[2] - sum(abs2, q) / 2
end

# A random walk: the same without a coefficient.
@kernel walk_loop(q::V, y::V) = begin
    step = exp(q[1])
    noise = exp(q[2])
    rows::Float64 = let total = 0.0, x = 0.0
        for t in 1:length(y)
            x += step * q[2+t]
            total -= ((y[t] - x) / noise)^2 / 2
        end
        total
    end
    lp::Float64 = rows - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel walk_scan(q::V, y::V) = begin
    step = exp(q[1])
    noise = exp(q[2])
    x = scan(q[3:end]; init = 0.0) do before, z
        now = before + step * z
        (now, now)
    end
    lp::Float64 = -sum(((y .- x) ./ noise) .^ 2) / 2 - length(y) * q[2] - sum(abs2, q) / 2
end
@kernel walk_arrays(q::V, y::V) = begin
    x = exp(q[1]) .* cumsum(q[3:end])
    lp::Float64 = -sum(((y .- x) ./ exp(q[2])) .^ 2) / 2 - length(y) * q[2] - sum(abs2, q) / 2
end

# Two hidden states: q = the two means, the two logits of staying.
@kernel hmm_loop(q::V, y::V) = begin
    stay1, leave1 = -log1pexp(-q[3]), -log1pexp(q[3])
    stay2, leave2 = -log1pexp(-q[4]), -log1pexp(q[4])
    seen::Float64 = let a = -(y[1] - q[1])^2 / 2, b = -(y[1] - q[2])^2 / 2
        for t in 2:length(y)
            a, b = logaddexp(a + stay1, b + leave2) - (y[t] - q[1])^2 / 2,
                   logaddexp(a + leave1, b + stay2) - (y[t] - q[2])^2 / 2
        end
        logaddexp(a, b)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
@kernel hmm_scan(q::V, y::V) = begin
    stay1 = -log1pexp(-q[3])
    leave1 = -log1pexp(q[3])
    stay2 = -log1pexp(-q[4])
    leave2 = -log1pexp(q[4])
    start = (a = -(y[1] - q[1])^2 / 2, b = -(y[1] - q[2])^2 / 2)
    seen = scan(y[2:end]; init = start) do before, yt
        a = logaddexp(before.a + stay1, before.b + leave2) - (yt - q[1])^2 / 2
        b = logaddexp(before.a + leave1, before.b + stay2) - (yt - q[2])^2 / 2
        ((a = a, b = b), logaddexp(a, b))
    end
    lp::Float64 = seen[end] - sum(abs2, q) / 2
end

# Three hidden states with one vector of their log weights, as such a model is
# usually written: q = the means; `moves[i, j]` is the log probability from i to j.
@kernel hmm_states_in_place(q::V, y::V, moves::M) = begin
    seen::Float64 = let alpha = -(y[1] .- q) .^ 2 ./ 2, work = similar(q)
        for t in 2:length(y)
            for j in 1:length(q)
                work[j] = logsumexp(alpha .+ moves[:, j]) - (y[t] - q[j])^2 / 2
            end
            alpha .= work
        end
        logsumexp(alpha)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
@kernel hmm_states_carried(q::V, y::V, moves::M) = begin
    seen::Float64 = let alpha = -(y[1] .- q) .^ 2 ./ 2
        for t in 2:length(y)
            alpha = vec(logsumexp(alpha .+ moves; dims = 1)) .- (y[t] .- q) .^ 2 ./ 2
        end
        logsumexp(alpha)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
@kernel hmm_states_scan(q::V, y::V, moves::M) = begin
    start = -(y[1] .- q) .^ 2 ./ 2
    seen = scan(y[2:end]; init = start) do alpha, yt
        next = vec(logsumexp(alpha .+ moves; dims = 1)) .- (yt .- q) .^ 2 ./ 2
        (next, logsumexp(next))
    end
    lp::Float64 = seen[end] - sum(abs2, q) / 2
end

# --- matrices ------------------------------------------------------------------------------------
# Rows from a normal distribution in three dimensions: q = three means, three log
# scales, one logit of the common correlation.

@kernel mvnormal_cholesky(q::V, Y::M) = begin
    scale = exp.(q[4:6])
    rho = 0.9 * logistic(q[7])
    S::M = (scale * scale') .* (rho .+ (1 - rho) .* Matrix(1.0I, 3, 3))
    factor = cholesky(Symmetric(S))
    Z::M = factor.L \ (Y .- q[1:3])
    lp::Float64 = -sum(abs2, Z) / 2 - size(Y, 2) * sum(log, diag(factor.L)) - sum(abs2, q) / 2
end

@kernel mvnormal_plus_identity(q::V, Y::M) = begin
    scale = exp.(q[4:6])
    rho = 0.9 * logistic(q[7])
    factor = cholesky(Symmetric((scale * scale') .* (rho .+ (1 - rho) * I(3))))
    Z = factor.L \ (Y .- q[1:3])
    lp::Float64 = -sum(abs2, Z) / 2 - size(Y, 2) * logdet(factor) / 2 - sum(abs2, q) / 2
end

# A Gaussian process with a squared-exponential kernel: q = log length, log size, log noise.
@kernel gp_cholesky(q::V, D2::M, y::V) = begin
    K::M = exp(2 * q[2]) .* exp.(-D2 ./ (2 * exp(2 * q[1]))) .+ (exp(2 * q[3]) + 1e-8) .* Matrix(1.0I, length(y), length(y))
    factor = cholesky(Symmetric(K))
    z::V = factor.L \ y
    lp::Float64 = -sum(abs2, z) / 2 - sum(log, diag(factor.L)) - sum(abs2, q) / 2
end
@kernel gp_plus_identity(q::V, D2::M, y::V) = begin
    K = exp(2 * q[2]) * exp.(-D2 / (2 * exp(2 * q[1])))
    factor = cholesky(Symmetric(K + (exp(2 * q[3]) + 1e-8) * I))
    z = factor.L \ y
    lp::Float64 = -sum(abs2, z) / 2 - logdet(factor) / 2 - sum(abs2, q) / 2
end
@kernel gp_solve(q::V, D2::M, y::V) = begin
    K::M = exp(2 * q[2]) .* exp.(-D2 ./ (2 * exp(2 * q[1]))) .+ (exp(2 * q[3]) + 1e-8) .* Matrix(1.0I, length(y), length(y))
    factor = cholesky(Symmetric(K))
    lp::Float64 = -dot(y, factor \ y) / 2 - logdet(factor) / 2 - sum(abs2, q) / 2
end

# Softmax regression with three classes: q = a 2 by 3 matrix of weights.
@kernel softmax_arrays(q::V, X::M, class::M) = begin
    eta::M = X * reshape(q, 2, 3)
    lp::Float64 = sum(class .* eta) - sum(log.(sum(exp.(eta); dims = 2))) - sum(abs2, q) / 2
end

@kernel softmax_logsumexp(q::V, X::M, class::M) = begin
    eta = X * reshape(q, 2, 3)
    lp::Float64 = sum(class .* eta) - sum(logsumexp(eta; dims = 2)) - sum(abs2, q) / 2
end

# --- counts and other families, with `logpdf` ------------------------------------------------------

@kernel poisson_logpdf(q::V, X::M, k::Ints) = begin
    eta = X * q
    cells = plate(k, eta) do ki, ei
        poisson(; log_rate = ei).logpdf(ki)
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel poisson_arrays(q::V, X::M, k::Ints) = begin
    eta = X * q
    lp::Float64 = sum(k .* eta .- exp.(eta) .- loggamma.(k .+ 1.0)) - sum(abs2, q) / 2
end
@kernel negative_binomial_logpdf(q::V, X::M, k::Ints) = begin
    eta = X * q[1:end-1]
    phi = exp(q[end])
    cells = plate(k, eta) do ki, ei
        negative_binomial2(exp(ei), phi).logpdf(ki)
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel negative_binomial_arrays(q::V, X::M, k::Ints) = begin
    mu = exp.(X * q[1:end-1])
    phi = exp(q[end])
    lp::Float64 = sum(loggamma.(k .+ phi) .- loggamma.(k .+ 1.0) .- loggamma(phi) .+
        k .* log.(mu ./ (mu .+ phi)) .+ phi .* log.(phi ./ (mu .+ phi))) - sum(abs2, q) / 2
end
@kernel binomial_logpdf(q::V, X::M, trials::Ints, k::Ints) = begin
    eta = X * q
    cells = plate(k, trials, eta) do ki, ni, ei
        binomial(; n = ni, logit = ei).logpdf(ki)
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel binomial_arrays(q::V, X::M, trials::Ints, k::Ints) = begin
    eta = X * q
    lp::Float64 = sum(k .* eta .- trials .* log1pexp.(eta) .+ loggamma.(trials .+ 1.0) .-
        loggamma.(k .+ 1.0) .- loggamma.(trials .- k .+ 1.0)) - sum(abs2, q) / 2
end
@kernel student_logpdf(q::V, X::M, y::V) = begin
    eta = X * q[1:end-1]
    s = exp(q[end])
    cells = plate(y, eta) do yi, ei
        student_t(4.0, ei, s).logpdf(yi)
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel student_arrays(q::V, X::M, y::V) = begin
    r = (y .- X * q[1:end-1]) ./ exp(q[end])
    lp::Float64 = length(y) * (loggamma(2.5) - loggamma(2.0) - log(4pi) / 2 - q[end]) -
        2.5 * sum(log1p.(r .^ 2 ./ 4)) - sum(abs2, q) / 2
end
@kernel gamma_logpdf(q::V, X::M, w::V) = begin
    eta = X * q[1:end-1]
    shape = exp(q[end])
    cells = plate(w, eta) do wi, ei
        gamma(shape, shape * exp(-ei)).logpdf(wi)
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel gamma_arrays(q::V, X::M, w::V) = begin
    eta = X * q[1:end-1]
    shape = exp(q[end])
    lp::Float64 = sum(shape .* (q[end] .- eta) .- loggamma(shape) .+ (shape - 1) .* log.(w) .-
        shape .* exp.(-eta) .* w) - sum(abs2, q) / 2
end

# Two normal components: q = the two means, log scale, logit of the weight.
@kernel mixture_arrays(q::V, y::V) = begin
    s = exp(q[3])
    first_one = -log1pexp(-q[4]) .- ((y .- q[1]) ./ s) .^ 2 ./ 2
    other = -log1pexp(q[4]) .- ((y .- q[2]) ./ s) .^ 2 ./ 2
    lp::Float64 = sum(logaddexp.(first_one, other)) - length(y) * q[3] - sum(abs2, q) / 2
end
@kernel mixture_rows(q::V, y::V) = begin
    s = exp(q[3])
    in_first = -log1pexp(-q[4])
    in_other = -log1pexp(q[4])
    cells = plate(y) do yi
        logaddexp(in_first - ((yi - q[1]) / s)^2 / 2, in_other - ((yi - q[2]) / s)^2 / 2)
    end
    lp::Float64 = sum(cells) - length(y) * q[3] - sum(abs2, q) / 2
end

# --- toy data -----------------------------------------------------------------------------------------

toy(n, a) = [sin(a * i) + cos(1.7i) / 2 for i in 1:n]
design(n, p) = [j == 1 ? 1.0 : sin(0.3i * j) for i in 1:n, j in 1:p]
counts(n) = [mod(7i, 5) for i in 1:n]
groups_for(n) = max(2, n ÷ 10)
points(n) = [i / 5 for i in 1:n]

const SIZES = (10, 100, 1000)
model(name, spellings, q, data; sizes = SIZES) = (; name, spellings, q, data, sizes)

const WRITTEN = [
    model("normal", (arrays = normal_arrays, rows = normal_rows, loop = normal_loop), n -> [0.3, -0.2], n -> (toy(n, 0.7),)),
    model("linear", (arrays = linear_arrays, rows = linear_rows), n -> [0.2, -0.4, 0.1, 0.5, -0.3, 0.1],
        n -> ([sin(0.3i * j) for i in 1:n, j in 1:5], toy(n, 0.7))),
    model("logistic", (arrays = logistic_arrays, rows = logistic_rows), n -> toy(9, 0.4),
        n -> ([1 + (5i) % 8 for i in 1:n], toy(n, 0.7), [Float64(i % 3 == 0) for i in 1:n])),
    model("schools", (arrays = schools_arrays, rows = schools_rows), n -> toy(n + 2, 0.4),
        n -> (toy(n, 0.7), [1 + abs(cos(i)) for i in 1:n])),
    model("robust", (arrays = robust_arrays, rows = robust_rows), n -> [0.3, -0.2], n -> (toy(n, 0.7),)),
    model("hierarchical", (arrays = hierarchical_arrays, rows = hierarchical_rows, logpdf = hierarchical_logpdf),
        n -> toy(5 + groups_for(n), 0.4),
        n -> (design(n, 3)[:, 2:3], [mod1(3i, groups_for(n)) for i in 1:n], toy(n, 0.7))),
    model("ar1", (arrays = ar1_arrays, loop = ar1_loop), n -> [0.2, 0.4, -0.1], n -> (toy(n, 0.7),)),
    model("state", (loop = state_loop, scan = state_scan), n -> toy(n + 3, 0.4), n -> (toy(n, 0.7),)),
    model("walk", (arrays = walk_arrays, loop = walk_loop, scan = walk_scan), n -> toy(n + 2, 0.4), n -> (toy(n, 0.7),)),
    model("hmm", (loop = hmm_loop, scan = hmm_scan), n -> [-0.5, 0.8, 1.0, 0.5], n -> (toy(n, 0.7),)),
    model("hmm_states", (in_place = hmm_states_in_place, carried = hmm_states_carried, scan = hmm_states_scan), n -> [-0.9, 0.2, 1.1],
        n -> (toy(n, 0.7), log.([0.8 0.15 0.05; 0.1 0.7 0.2; 0.25 0.15 0.6]))),
    model("mvnormal", (arrays = mvnormal_cholesky, plus_identity = mvnormal_plus_identity), n -> [0.1, -0.2, 0.3, 0.1, -0.1, 0.2, 0.4],
        n -> ([sin(0.7i * j) + cos(1.7i) / 2 for j in 1:3, i in 1:n],)),
    # A gradient at 1,000 points factors a matrix of 1,000 by 1,000 numbers: about a
    # hundred milliseconds, and all of it LAPACK.
    model("gp", (cholesky = gp_cholesky, plus_identity = gp_plus_identity, solve = gp_solve), n -> [0.1, 0.2, -1.0],
        n -> ([abs2(a - b) for a in points(n), b in points(n)], toy(n, 0.7)); sizes = (10, 100, 300)),
    model("softmax", (arrays = softmax_arrays, logsumexp = softmax_logsumexp), n -> [0.2, -0.3, 0.1, 0.4, -0.2, 0.3],
        n -> (design(n, 2), [Float64(mod1(i, 3) == j) for i in 1:n, j in 1:3])),
    model("poisson", (arrays = poisson_arrays, logpdf = poisson_logpdf), n -> [0.2, -0.3, 0.1], n -> (design(n, 3), counts(n))),
    model("negative_binomial", (arrays = negative_binomial_arrays, logpdf = negative_binomial_logpdf),
        n -> [0.2, -0.3, 0.1, 0.5], n -> (design(n, 3), counts(n))),
    model("binomial", (arrays = binomial_arrays, logpdf = binomial_logpdf), n -> [0.2, -0.3, 0.1],
        n -> (design(n, 3), [8 + mod(i, 3) for i in 1:n], counts(n))),
    model("student", (arrays = student_arrays, logpdf = student_logpdf), n -> [0.2, -0.3, 0.1, 0.2],
        n -> (design(n, 3), toy(n, 0.7))),
    model("gamma", (arrays = gamma_arrays, logpdf = gamma_logpdf), n -> [0.2, -0.3, 0.1, 0.4],
        n -> (design(n, 3), [0.5 + abs(sin(i)) for i in 1:n])),
    model("mixture", (arrays = mixture_arrays, rows = mixture_rows), n -> [-0.5, 0.8, 0.1, 0.3], n -> (toy(n, 0.7),)),
]
