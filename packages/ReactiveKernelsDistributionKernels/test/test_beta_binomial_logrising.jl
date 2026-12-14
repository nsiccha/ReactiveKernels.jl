using ReactiveKernels, ReactiveKernelsDistributionKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: beta_binomial,
    negative_binomial2, negative_binomial
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme, SpecialFunctions

# The mean-precision spelling a regression model writes: logit mean and log
# precision, both unconstrained.
@kernel _beta_binomial_mean_precision(observed::Int, n::Int, theta::Vector{Float64}) = begin
    mu = 1 / (1 + exp(-theta[1]))
    phi = exp(theta[2])
    value = beta_binomial(n, mu * phi, (1 - mu) * phi).logpdf(observed)
    return value
end

@testset "beta-binomial product and logbeta paths" begin
    bb = prepare(beta_binomial.logpdf;
        have = (:observed, :n, :alpha, :beta), want = :logpdf)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (y, n) in ((0, 0), (0, 31), (17, 32), (33, 33), (29, 64),
                  (30, 65), (900, 1500)), (a, b) in ((0.01, 0.03), (2.0, 5.0), (20.0, 4.0))
        g = gradient(v -> bb(y, n, v[1], v[2]), backend, [a, b])
        # High-precision partials of the original beta-function identity.
        psi(x) = SpecialFunctions.digamma(big(x))
        shared = psi(a + b) - SpecialFunctions.digamma(big(a) + big(b) + n)
        expected = Float64[SpecialFunctions.digamma(big(a) + y) - psi(a) + shared,
            SpecialFunctions.digamma(big(b) + n - y) - psi(b) + shared]
        @test g ≈ expected rtol = 1e-10 atol = 1e-10
    end
    # Large precisions: the difference logbeta(y + a, n - y + b) - logbeta(a, b)
    # of two values near -(a + b) times the entropy of the mean cancels, and
    # returns 0 from a + b of about 1e20 (snag beta-binomial-lo-5f6a6a80). The
    # rising factorials keep the binomial limit and its 1/(a + b) correction.
    # The oracle holds a + b and the increments exactly.
    oracle(f) = setprecision(f, BigFloat, 1024)
    lbeta_ref(y, n, a, b) = oracle() do
        lg = SpecialFunctions.loggamma
        A, B = big(a), big(b)
        Float64(lg(y + A) + lg(n - y + B) - lg(n + A + B) - (lg(A) + lg(B) - lg(A + B)))
    end
    dlbeta_ref(y, n, a, b) = oracle() do
        psi = SpecialFunctions.digamma
        A, B = big(a), big(b)
        shared = psi(A + B) - psi(n + A + B)
        Float64[psi(y + A) - psi(A) + shared, psi(n - y + B) - psi(B) + shared]
    end
    lchoose(y, n) = SpecialFunctions.loggamma(n + 1.0) - SpecialFunctions.loggamma(y + 1.0) -
        SpecialFunctions.loggamma(n - y + 1.0)
    for mu in (1 / (1 + exp(3.5)), 0.5, 1 / (1 + exp(-6.1))),
            phi in (2.0^30, 3e9, 1e12, 1e16, 1e20, 2.5e23),
            (y, n) in ((0, 10), (3, 10), (64, 64), (1, 20), (7, 200), (60, 2000), (900, 35456))
        a, b = mu * phi, (1 - mu) * phi
        expected = lbeta_ref(y, n, a, b)
        value = bb(y, n, a, b)
        # Each rising factorial rounds at about n * log(a + b) * eps.
        @test value ≈ lchoose(y, n) + expected rtol = 1e-13 atol = 64 * eps() * n * log(phi)
        @test value <= 0
        # The partials themselves (no cancellation in `shared` for the
        # reference), in each shape, through the ordinary Enzyme reverse path.
        g = gradient(v -> bb(y, n, v[1], v[2]), backend, [a, b])
        @test g ≈ dlbeta_ref(y, n, a, b) rtol = 1e-10 atol = 64 * eps() * n / min(a, b)
    end
    # The law's density at a large precision tends to the binomial's, with the
    # mean, not the precision, deciding it. In the mean-precision spelling of
    # the snag's model, the density's distance from the binomial limit and its
    # slope in log phi are the 1/phi correction, at most
    # (y^2 / mu + (n - y)^2 / (1 - mu)) / phi, and the slope in the logit mean
    # is the binomial's, y - n * mu, up to that correction.
    bb_mp = prepare(_beta_binomial_mean_precision; have = (:observed, :n, :theta),
        want = :value)
    for (y, n, logit_mu) in ((1, 20, -3.5), (7, 200, -3.5), (60, 2000, 6.1)),
            log_phi in (20.0, 30.0, 40.0, 46.0, 50.0, 53.88)
        theta = [logit_mu, log_phi]
        mu = 1 / (1 + exp(-logit_mu))
        binomial = lchoose(y, n) + y * log(mu) + (n - y) * log1p(-mu)
        bound = (y^2 / mu + (n - y)^2 / (1 - mu)) * exp(-log_phi) +
            64 * eps() * n * log_phi
        @test abs(bb_mp(y, n, theta) - binomial) <= bound
        dmu, dphi = gradient(v -> bb_mp(y, n, v), backend, theta)
        @test abs(dmu - (y - n * mu)) <= bound
        @test abs(dphi) <= bound
    end
    for (y, n) in ((-1, 10), (11, 10), (-1, 100), (101, 100))
        @test bb(y, n, -1.0, -2.0) == -Inf
        @test gradient(v -> bb(y, n, v[1], v[2]), backend, [2.0, 5.0]) == [0.0, 0.0]
    end
    cells = plate(beta_binomial.logpdf;
        have = (:observed, :n, :alpha, :beta), want = :logpdf,
        batched = (:observed, :n))
    @test cells(Int[], Int[], 2.0, 5.0) == 0.0
    ns = [0, 31, 32, 33, 64, 65, 1500]
    ys = [0, 0, 16, 33, 29, 65, 900]
    saved = (copy(ns), copy(ys))
    @test cells(ys, ns, 2.0, 5.0) ≈ sum(bb(y, n, 2.0, 5.0) for (y, n) in zip(ys, ns))
    @test (ns, ys) == saved
    # The same cells at a large precision, where every row has more trials
    # than the product range or a shape beyond it.
    for phi in (1e12, 1e20, 2.5e23)
        a, b = 0.03 * phi, 0.97 * phi
        @test cells(ys, ns, a, b) ≈ sum(bb(y, n, a, b) for (y, n) in zip(ys, ns))
        @test cells(ys, ns, a, b) ≈ sum(lchoose(y, n) + lbeta_ref(y, n, a, b)
            for (y, n) in zip(ys, ns)) rtol = 1e-13
    end

    # The cdf sums the density's terms, so it had the same cancellation: at a
    # precision of 1e20 each term was exp(lchoose(n, j)). It tends to the
    # binomial cdf.
    bb_cdf = prepare(beta_binomial.cdf; have = (:observed, :n, :alpha, :beta), want = :cdf)
    for (y, n, mu) in ((1, 20, 0.0293), (7, 200, 0.0293), (1990, 2000, 0.9978)),
            phi in (1e16, 1e20, 2.5e23)
        binomial_cdf = sum(j -> exp(lchoose(j, n) + j * log(mu) + (n - j) * log1p(-mu)), 0:y)
        @test bb_cdf(y, n, mu * phi, (1 - mu) * phi) ≈ binomial_cdf rtol = 1e-8
    end
    @test bb_cdf(3, 10, 2.0, 5.0) ≈ sum(j -> exp(bb(j, 10, 2.0, 5.0)), 0:3) rtol = 1e-14
end

@testset "negative_binomial2 at a large dispersion" begin
    # The shared rising factorial took loggamma(phi + y) - loggamma(phi) past
    # the product range, which cancels at a large phi. The law tends to the
    # Poisson, and its slope in log phi to zero.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nb2 = prepare(negative_binomial2.logpdf; have = (:observed, :mu, :phi), want = :logpdf)
    for (y, mu) in ((0, 2.5), (3, 2.5), (40, 30.0), (70, 60.0), (900, 1000.0)),
            log_phi in (25.0, 35.0, 46.0, 53.88)
        phi = exp(log_phi)
        poisson = y * log(mu) - mu - SpecialFunctions.loggamma(y + 1.0)
        bound = (y^2 + mu^2) * exp(-log_phi) + 64 * eps() * max(y, 1) * log_phi
        @test abs(nb2(y, mu, phi) - poisson) <= bound
        slope = only(gradient(v -> nb2(y, mu, exp(v[1])), backend, [log_phi]))
        @test abs(slope) <= bound
    end
end

@testset "negative_binomial(r, p) at a large shape" begin
    # The shape term was loggamma(y + r) - loggamma(r), which cancels at a
    # large r (4 nats at r = 1e15, y = 3), and the reverse pass summed
    # digamma(y + r) + log(p) - digamma(r), which rounds the shape's slope to
    # 0 there. The oracle is the lpmf at the exact Float64 inputs; its slope
    # in log r is at fixed p. With p = r / (r + mu) the law tends to the
    # Poisson of its mean.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nb1 = prepare(negative_binomial.logpdf; have = (:observed, :r, :p), want = :logpdf)
    oracle(f) = setprecision(f, BigFloat, 1024)
    lg, psi = SpecialFunctions.loggamma, SpecialFunctions.digamma
    for (y, mu) in ((0, 2.5), (3, 2.5), (40, 30.0), (64, 60.0), (70, 60.0), (900, 1000.0)),
            r in (255.0, 256.0, 1e6, 1e9, 2.0^30 + 1, 1e12, 1e15)
        p = r / (r + mu)
        expected, slope, mean = oracle() do
            R, P = big(r), big(p)
            (Float64(lg(y + R) - lg(R) - lg(big(y) + 1) + R * log(P) + y * log1p(-P)),
             Float64(R * (psi(y + R) - psi(R) + log(P))),
             Float64(R * (1 - P) / P))
        end
        tol = 64 * eps() * (y + 1 + mu) * log(r)
        @test nb1(y, r, p) ≈ expected atol = tol
        g = only(gradient(v -> nb1(y, v[1], p), backend, [r]))
        @test r * g ≈ slope atol = tol
        poisson = y * log(mean) - mean - lg(y + 1.0)
        @test abs(nb1(y, r, p) - poisson) <= (y^2 + mean^2) / r + tol
    end
    # A shape beyond the product range at a probability away from 1.
    for (y, r) in ((0, 3e9), (5, 3e9), (65, 1e7), (2000, 1e12))
        p = 0.4
        expected = oracle() do
            R = big(r)
            Float64(lg(y + R) - lg(R) - lg(big(y) + 1) + R * log(big(p)) + y * log1p(-big(p)))
        end
        @test nb1(y, r, p) ≈ expected rtol = 1e-14
    end
end


# Zero-trial cells beside counted ones, on the logit route.
@kernel _beta_binomial_cells_with_zero_trials(
        ys::Vector{Int}, ns::Vector{Int}, theta::Vector{Float64}) = begin
    m::Int = length(ys)
    eta = theta[1:m]
    phi = exp.(theta[(m + 1):(2m)])
    pointwise = plate(ys, ns, eta, phi) do yi, ni, ei, fi
        beta_binomial(; n = ni, logit_mu = ei, precision = fi).logpdf(yi)
    end
    total::Float64 = sum(pointwise)
    return total
end

@testset "beta-binomial with no trials" begin
    # With no trials the law puts all its mass on 0: every rising factorial is
    # empty, so at valid parameters the density is exactly 0 with a zero
    # gradient, on the shape route and on the logit route, which the mean
    # route reaches (snag betabinomial-zer-c475e0e6). Invalid parameters keep
    # the results the factorials gave: NaN for an infinite shape, sum or
    # precision or a NaN mean logit, -Inf for a nonpositive precision or a
    # count off its support.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    by_shapes = prepare(beta_binomial.logpdf;
        have = (:observed, :n, :alpha, :beta), want = :logpdf)
    by_logit = prepare(beta_binomial.logpdf;
        have = (:observed, :n, :logit_mu, :precision), want = :logpdf)
    by_mean = prepare(beta_binomial.logpdf;
        have = (:observed, :n, :mu, :precision), want = :logpdf)
    for (a, b) in ((1e-320, 2.0), (0.3, 7.5), (2.0, 5.0), (1e15, 3.0), (1e300, 1e300))
        @test by_shapes(0, 0, a, b) === 0.0
        @test gradient(v -> by_shapes(0, 0, v[1], v[2]), backend, [a, b]) == [0.0, 0.0]
        @test by_shapes(1, 0, a, b) == -Inf
    end
    @test isnan(by_shapes(0, 0, Inf, 2.0))
    @test isnan(by_shapes(0, 0, 1e308, 1e308))
    for eta in (-800.0, -2.0, 0.0, 3.0, 36.0, 800.0), phi in (1e-320, 0.5, 7.5, 1e300)
        @test by_logit(0, 0, eta, phi) === 0.0
        @test gradient(v -> by_logit(0, 0, v[1], v[2]), backend, [eta, phi]) == [0.0, 0.0]
        @test by_logit(1, 0, eta, phi) == -Inf
    end
    @test by_logit(0, 0, Inf, 2.0) === 0.0
    @test by_logit(0, 0, -Inf, 2.0) === 0.0
    @test isnan(by_logit(0, 0, NaN, 2.0))
    @test isnan(by_logit(0, 0, 1.0, Inf))
    @test by_logit(0, 0, 1.0, 0.0) == -Inf
    @test by_logit(0, 0, 1.0, -1.0) == -Inf
    for mu in (1e-300, 0.2, 0.5, 0.9), phi in (0.5, 7.5, 1e12)
        @test by_mean(0, 0, mu, phi) === 0.0
        @test gradient(v -> by_mean(0, 0, v[1], v[2]), backend, [mu, phi]) == [0.0, 0.0]
    end
    # A plate with zero-trial cells: the total and its gradient are those of
    # the other cells alone.
    cells = prepare(_beta_binomial_cells_with_zero_trials; have = (:ys, :ns, :theta),
        want = :total)
    ys, ns = [0, 3, 0, 0, 5, 0], [0, 7, 0, 4, 9, 0]
    theta = [0.4, -1.2, 2.0, 0.1, -0.3, 0.7, 1.5, 0.2, -0.4, 2.5, 0.9, -1.0]
    kept = findall(>(0), ns)
    total = cells(ys, ns, theta)
    @test total ≈ sum(by_logit(ys[i], ns[i], theta[i], exp(theta[6 + i])) for i in kept) rtol = 1e-14
    g = gradient(v -> cells(ys, ns, v), backend, theta)
    @test all(iszero, g[setdiff(1:6, kept)]) && all(iszero, g[6 .+ setdiff(1:6, kept)])
    @test all(!iszero, g[kept])
end
