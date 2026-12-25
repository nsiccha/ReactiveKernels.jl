using DifferentiationInterface: AutoEnzyme, gradient
using Distributions: Bernoulli, BetaBinomial, Binomial, Cauchy, Dirichlet, Exponential,
    Geometric, InverseGamma, Laplace, LKJCholesky, Logistic, LogNormal,
    MvNormal, NegativeBinomial, Normal, Poisson,
    TDist, Uniform, Weibull, cdf, logpdf, quantile
import Enzyme
using LinearAlgebra: Cholesky, LowerTriangular, Symmetric, cholesky, norm
using LogExpFunctions: log1pexp
using ReactiveKernels: @kernel, KernelObjectSpec, KernelSpec, ad_gradient, canon_id, code_expr,
    explain, extract, plan, plate, prepare, prepare_ad
import ReactiveKernels
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    LOCATION_SCALE_SOURCE,
    standard_normal, standard_cauchy, standard_laplace, standard_student_t,
    standard_logistic, location_scale, student_t,
    BERNOULLI_KERNEL_SOURCE, LOGNORMAL_KERNEL_SOURCE,
    EXPONENTIAL_KERNEL_SOURCE, GEOMETRIC_KERNEL_SOURCE, UNIFORM_KERNEL_SOURCE,
    MVNORMAL_KERNEL_SOURCE, AR1_KERNEL_SOURCE,
    CATEGORICAL_LOGIT_KERNEL_SOURCE, CATEGORICAL_LOGIT_REF_KERNEL_SOURCE,
    BETA_BINOMIAL_KERNEL_SOURCE,
    INVERSE_GAMMA_KERNEL_SOURCE, DIRICHLET_KERNEL_SOURCE,
    LKJ_CORR_CHOLESKY_KERNEL_SOURCE,
    NEGATIVE_BINOMIAL_KERNEL_SOURCE,
    WEIBULL_KERNEL_SOURCE,
    ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE,
    normal, cauchy, laplace, logistic, bernoulli, binomial, poisson, lognormal,
    exponential, geometric, uniform, mvnormal, ar1,
    categorical_logit, categorical_logit_ref,
    negative_binomial2, beta_binomial, negative_binomial, weibull,
    inverse_gamma, dirichlet, lkj_corr_cholesky, zero_inflated_poisson,
    zero_inflated_binomial,
    NORMAL_LOGDENSITY, CAUCHY_LOGDENSITY, LAPLACE_LOGDENSITY
using Test

@kernel _public_normal_plate_total(
        x::Vector{Float64}, location::Vector{Float64},
        scale::Vector{Float64}) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        normal(li, si).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel _binomial_normalizer_total(observed::Vector{Int}, n::Vector{Int}) = begin
    pointwise = plate(observed, n) do y, trials
        binomial(; n = trials).lognormalizer(y)
    end
    return sum(pointwise)
end

function _public_normal_plate_allocated(kernel, x, location, scale)
    kernel(x, location, scale)
    @allocated kernel(x, location, scale)
end

@testset "distribution kernel foundation" begin
    @test all(object -> hasproperty(object, :logpdf),
        (normal, cauchy, laplace, logistic, bernoulli, lognormal,
         exponential, geometric, uniform, mvnormal, ar1,
         categorical_logit, categorical_logit_ref, lkj_corr_cholesky))
    @test all(object -> object isa KernelObjectSpec,
        (normal, cauchy, laplace, logistic))
    @test all(template -> !isnothing(template),
        (standard_normal, standard_cauchy, standard_laplace, standard_logistic,
         location_scale))
    @test all(spec -> spec isa KernelSpec,
        (NORMAL_LOGDENSITY, CAUCHY_LOGDENSITY, LAPLACE_LOGDENSITY))
    @test !isdefined(DistributionKernelSources, :Distributions)
    @test occursin("@kernel location_scale", LOCATION_SCALE_SOURCE)
    @test occursin("@kernel normal = location_scale(standard_normal)",
        LOCATION_SCALE_SOURCE)
    # No hand-set planning options (`@recipe (cost = ...)`): planning chooses
    # among alternatives. Since ReactiveKernels 0.1.674 an alternative is
    # declared with a bare `@recipe`, which ReactiveKernels 0.2 requires.
    @test all(source -> !occursin(r"@recipe\s*\(", source),
        (LOCATION_SCALE_SOURCE, BERNOULLI_KERNEL_SOURCE,
         LOGNORMAL_KERNEL_SOURCE, EXPONENTIAL_KERNEL_SOURCE,
         GEOMETRIC_KERNEL_SOURCE, UNIFORM_KERNEL_SOURCE,
         MVNORMAL_KERNEL_SOURCE, AR1_KERNEL_SOURCE,
         CATEGORICAL_LOGIT_KERNEL_SOURCE,
         CATEGORICAL_LOGIT_REF_KERNEL_SOURCE))

    @testset "public location-scale plate is allocation-free" begin
        xs = [-1.2, -0.1, 0.7, 1.8]
        locations = [0.1, 0.2, 0.4, 0.5]
        scales = [0.8, 1.0, 1.3, 1.5]
        total = prepare(_public_normal_plate_total)
        reference = sum(logpdf.(Normal.(locations, scales), xs))

        @test total(xs, locations, scales) ≈ reference
        @test !occursin("similar", string(code_expr(total)))
        @test _public_normal_plate_allocated(
            total, xs, locations, scales) == 0
    end

    x, location, scale = 0.4, -0.2, 1.3
    p = 0.73
    for (object, reference) in (
            (normal, Normal(location, scale)),
            (cauchy, Cauchy(location, scale)),
            (laplace, Laplace(location, scale)),
            (logistic, Logistic(location, scale)))
        @test prepare(object.logpdf)(location, scale, x) ≈ logpdf(reference, x)
        @test prepare(object.cdf)(location, scale, x) ≈ cdf(reference, x)
        @test prepare(object.quantile)(location, scale, p) ≈ quantile(reference, p)
    end

    @testset "all public families are method-bearing objects" begin
        bernoulli_p = 0.37
        bernoulli_logit = log(bernoulli_p) - log1p(-bernoulli_p)
        bernoulli_reference = Bernoulli(bernoulli_p)
        @test prepare(bernoulli.logpdf;
            have = (:observed, :logit), want = :logpdf)(true, bernoulli_logit) ≈
            logpdf(bernoulli_reference, true)
        @test prepare(bernoulli.cdf;
            have = (:observed, :p), want = :cdf)(false, bernoulli_p) ≈
            cdf(bernoulli_reference, false)
        @test prepare(bernoulli.quantile;
            have = (:q, :p), want = :quantile)(0.8, bernoulli_p) ==
            quantile(bernoulli_reference, 0.8)

        lognormal_reference = LogNormal(location, scale)
        positive_x = 1.4
        @test prepare(lognormal.logpdf;
            have = (:x, :location, :log_scale), want = :logpdf)(
                positive_x, location, log(scale)) ≈
            logpdf(lognormal_reference, positive_x)
        @test prepare(lognormal.cdf)(location, scale, positive_x) ≈
              cdf(lognormal_reference, positive_x)
        @test prepare(lognormal.quantile)(location, scale, p) ≈
              quantile(lognormal_reference, p)

        exponential_reference = Exponential(scale)
        @test prepare(exponential.logpdf;
            have = (:x, :log_scale), want = :logpdf)(positive_x, log(scale)) ≈
            logpdf(exponential_reference, positive_x)
        @test prepare(exponential.cdf)(scale, positive_x) ≈
              cdf(exponential_reference, positive_x)
        @test prepare(exponential.quantile)(scale, p) ≈
              quantile(exponential_reference, p)

        geometric_p = 0.6
        geometric_reference = Geometric(geometric_p)
        @test prepare(geometric.logpdf;
            have = (:observed, :p), want = :logpdf)(3, geometric_p) ≈
            logpdf(geometric_reference, 3)
        @test prepare(geometric.cdf)(geometric_p, 3) ≈
              cdf(geometric_reference, 3)
        @test prepare(geometric.quantile)(geometric_p, 0.8) ==
              quantile(geometric_reference, 0.8)

        lower, upper = -1.0, 2.0
        uniform_reference = Uniform(lower, upper)
        @test prepare(uniform.logpdf)(lower, upper, x) ≈
              logpdf(uniform_reference, x)
        @test prepare(uniform.cdf)(lower, upper, x) ≈ cdf(uniform_reference, x)
        @test prepare(uniform.quantile)(lower, upper, p) ≈
              quantile(uniform_reference, p)

        μ = [-0.2, 0.3, 0.5]
        observation = [0.4, -1.1, 0.7]
        chol = [1.2 0.0 0.0; 0.25 0.8 0.0; -0.1 0.35 1.1]
        covariance = chol * chol'
        precision = inv(covariance)
        precision_chol = Matrix(cholesky(Symmetric(precision)).L)
        mvnormal_reference = MvNormal(μ, covariance)
        for (have, parameter) in (
                ((:x, :μ, :covariance), covariance),
                ((:x, :μ, :chol), chol),
                ((:x, :μ, :precision), precision),
                ((:x, :μ, :precision_chol), precision_chol))
            @test prepare(mvnormal.logpdf; have, want = :logpdf)(
                observation, μ, parameter) ≈ logpdf(mvnormal_reference, observation)
        end

        @test hasproperty(ar1, :logpdf)
        @test occursin("@kernel ar1", AR1_KERNEL_SOURCE)

    end

    @testset "transparent cuts and shared work" begin
        outputs_of(p) = [only(recipe.outputs).name for recipe in p.recipes]
        density_inputs(p) = [v.name for v in p.producer[canon_id(p.graph, only(p.want).id)].inputs]
        scale_plan = plan(normal.logpdf;
            have = (:x, :location, :scale), want = :logpdf)
        logscale_plan = plan(normal.logpdf;
            have = (:x, :location, :log_scale), want = :logpdf)
        both_plan = plan(normal.logpdf;
            have = (:x, :location, :scale, :log_scale), want = :logpdf)

        @test :log_scale in outputs_of(scale_plan)
        @test !(:scale in outputs_of(scale_plan))
        # `logpdf`'s typed local `z::Float64 = standardized(x)` is declared
        # under its endpoint-scoped name and keeps its conversion from the
        # call's result, as a caller's typed assignment of a call does.
        @test outputs_of(scale_plan)[1:end-1] ==
              [:log_scale, :standardized__z, :logpdf__z, Symbol("standard.logpdf")]
        @test only(scale_plan.recipes[3].outputs).declaration.type === Float64
        @test only(scale_plan.recipes[3].outputs).declaration.role === :local
        @test :scale in density_inputs(scale_plan)
        # A supplied log scale converts nothing: the density multiplies the
        # residual by the reciprocal scale, which is the value of the helper
        # kernel `_reciprocal_link`, taken under the test that the helper
        # kernel `_representable_link` names (the first value: a plate whose
        # cells share the log scale holds it before its cells and decides the
        # density's selection on it once).
        # The two helper calls take `log_scale`, an owner value without a
        # declaration in `logpdf`'s own graph, so each keeps the private
        # identity boundary of a guarded call; the plan proves the argument
        # and runs no call check. A guarded call's result and its boundary
        # are named under the caller's typed local (RK 0.1.580):
        # `logpdf__representable.value` and `logpdf__representable.checked_call`,
        # so no generated name remains. The typed locals `representable`,
        # `reciprocal` and `linked` keep their conversions from the calls'
        # results, as `z` does above.
        generated(recipe) = ReactiveKernels._generated_value_name(only(recipe.outputs).name)
        boundary(recipe) = endswith(String(only(recipe.outputs).name), ".checked_call")
        @test [only(recipe.outputs).name for recipe in logscale_plan.recipes][1:end-1] ==
              [Symbol("logpdf__representable.value"),
               Symbol("logpdf__representable.checked_call"), :logpdf__representable,
               Symbol("logpdf__reciprocal.value"),
               Symbol("logpdf__reciprocal.checked_call"), :logpdf__reciprocal,
               :logpdf__product, Symbol("standard.logpdf"), :logpdf__linked]
        @test !any(generated, logscale_plan.recipes)
        @test count(boundary, logscale_plan.recipes) == 2
        @test all(recipe -> recipe.op === identity, filter(boundary, logscale_plan.recipes))
        @test !any(check -> ReactiveKernels._call_check_types(check) !== nothing,
                   logscale_plan.checks)
        @test logscale_plan.recipes[1].op === DistributionKernelSources._representable_log_scale
        @test :log_scale in density_inputs(logscale_plan)
        @test !(:scale in density_inputs(logscale_plan))
        @test !(:scale in outputs_of(logscale_plan))
        @test !(:log_scale in outputs_of(logscale_plan))
        @test !(:scale in outputs_of(both_plan))
        @test !(:log_scale in outputs_of(both_plan))

        expected = logpdf(Normal(location, scale), x)
        @test prepare(scale_plan)(x, location, scale) ≈ expected
        @test prepare(logscale_plan)(x, location, log(scale)) ≈ expected
        @test prepare(both_plan)(x, location, scale, log(scale)) ≈ expected

        joint = extract(normal;
            have = (:x, :location, :scale), want = (:logpdf, :cdf))
        selected = plan(joint)
        standardized = canon_id(selected.graph, joint.ports[:standardized].id)
        producers = count(selected.recipes) do recipe
            any(v -> canon_id(selected.graph, v.id) == standardized, recipe.outputs)
        end
        @test producers == 1
        @test all(isapprox.(prepare(joint)(x, location, scale),
            (logpdf(Normal(location, scale), x),
             cdf(Normal(location, scale), x))))

        standard_term = extract(normal;
            have = (:x, :location, :scale),
            want = Symbol("standard.logpdf"))
        @test haskey(normal, Symbol("standard.logpdf"))
        @test prepare(standard_term)(x, location, scale) ≈
              logpdf(Normal(), (x - location) / scale)

        scale_from_log = extract(normal;
            have = (:log_scale,), want = :scale)
        log_from_scale = extract(normal;
            have = (:scale,), want = :log_scale)
        @test prepare(scale_from_log)(log(scale)) ≈ scale
        @test prepare(log_from_scale)(scale) ≈ log(scale)

        quantile_plan = plan(normal.quantile)
        @test :x in outputs_of(quantile_plan)
        @test !(:standardized in outputs_of(quantile_plan))
    end
end

@testset "joint scale and location derivatives at the center of a narrow law" begin
    for (law, extra_ports, extra) in ((normal, (), ()), (logistic, (), ()),
            (student_t, (:nu,), (3.0,)))
        have = (:log_scale, :location, :x, extra_ports...)
        density = prepare(extract(law; have, want = :logpdf))
        for log_scale in (-800.0, -1500.0)
            derivatives = only(Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
                Enzyme.Active(log_scale), Enzyme.Active(0.0), Enzyme.Const(0.0),
                map(Enzyme.Const, extra)...))
            @test derivatives[1] == -1.0
            @test iszero(derivatives[2])
        end
    end
end

@testset "student_t location-scale family" begin
    @test hasproperty(standard_student_t, :logpdf)
    @test hasproperty(student_t, :logpdf)
    @test occursin("@kernel standard_student_t(nu", LOCATION_SCALE_SOURCE)
    @test occursin("@kernel student_t(nu", LOCATION_SCALE_SOURCE)

    # Standardized t against Distributions.TDist across degrees of freedom.
    for nu in (1.0, 2.5, 3.0, 8.0, 30.0)
        reference = TDist(nu)
        for z in (-2.3, -0.4, 0.0, 0.7, 1.9)
            @test prepare(standard_student_t.logpdf;
                have = (:z, :nu), want = :logpdf)(z, nu) ≈ logpdf(reference, z)
            @test prepare(standard_student_t.cdf;
                have = (:z, :nu), want = :cdf)(z, nu) ≈ cdf(reference, z)
        end
        for p in (0.05, 0.27, 0.5, 0.73, 0.95)
            @test prepare(standard_student_t.quantile;
                have = (:p, :nu), want = :quantile)(p, nu) ≈ quantile(reference, p)
        end
    end

    # df=1 recovers the standard Cauchy.
    @test prepare(standard_student_t.logpdf; have = (:z, :nu), want = :logpdf)(
        0.7, 1.0) ≈ prepare(standard_cauchy.logpdf)(0.7)

    # Location-scale t: nu is lifted alongside location/scale, and scale and
    # log_scale are equivalent HAVE routes for the one graph.
    for (nu, location, scale) in ((3.0, 8.0, 10.0), (2.5, -1.0, 0.7), (30.0, 0.2, 2.0))
        for x in (-3.0, 0.4, 8.0, 12.0)
            reference = logpdf(TDist(nu), (x - location) / scale) - log(scale)
            @test prepare(student_t.logpdf;
                have = (:x, :location, :scale, :nu), want = :logpdf)(
                    x, location, scale, nu) ≈ reference
            @test prepare(student_t.logpdf;
                have = (:x, :location, :log_scale, :nu), want = :logpdf)(
                    x, location, log(scale), nu) ≈ reference
            @test prepare(student_t.cdf;
                have = (:x, :location, :scale, :nu), want = :cdf)(
                    x, location, scale, nu) ≈ cdf(TDist(nu), (x - location) / scale)
        end
        for p in (0.1, 0.4, 0.6, 0.9)
            @test prepare(student_t.quantile;
                have = (:p, :location, :scale, :nu), want = :quantile)(
                    p, location, scale, nu) ≈ location + scale * quantile(TDist(nu), p)
        end
    end

    # brms half-t truncation constant: student_t_lccdf(0 | nu, 0, scale) = log(0.5)
    # by symmetry, so cdf(0) = 0.5 for any nu/scale.
    @test prepare(student_t.cdf; have = (:x, :location, :scale, :nu), want = :cdf)(
        0.0, 0.0, 10.0, 3.0) ≈ 0.5

    # Lifts through the generic plate path; the compiled kernel is
    # Distributions.jl-free.
    plated = plate(student_t.logpdf;
        have = (:x, :location, :scale, :nu), want = :logpdf, batched = (:x,))
    observations = [0.4, 8.0, 12.0, -2.0]
    @test plated(observations, 0.0, 10.0, 3.0) ≈
        sum(logpdf(TDist(3.0), xi / 10.0) - log(10.0) for xi in observations)
    @test !occursin("Distributions", string(code_expr(plated)))
end

@testset "inverse_gamma and dirichlet conjugate-prior objects" begin
    @test hasproperty(inverse_gamma, :logpdf)
    @test hasproperty(dirichlet, :logpdf)
    @test occursin("@kernel inverse_gamma(", INVERSE_GAMMA_KERNEL_SOURCE)
    @test occursin("@kernel dirichlet(", DIRICHLET_KERNEL_SOURCE)
    @test all(source -> !occursin(r"@recipe\s*\(", source),
        (INVERSE_GAMMA_KERNEL_SOURCE, DIRICHLET_KERNEL_SOURCE))

    @testset "Inverse-Gamma-Normal variance prior" begin
        shape, scale, x, p = 3.0, 2.0, 1.4, 0.6
        reference = InverseGamma(shape, scale)
        # Scale and log-scale are authoritative HAVE routes for one graph.
        @test prepare(inverse_gamma.logpdf;
            have = (:x, :shape, :scale), want = :logpdf)(x, shape, scale) ≈
            logpdf(reference, x)
        @test prepare(inverse_gamma.logpdf;
            have = (:x, :shape, :log_scale), want = :logpdf)(
                x, shape, log(scale)) ≈ logpdf(reference, x)
        @test prepare(inverse_gamma.cdf;
            have = (:x, :shape, :scale), want = :cdf)(x, shape, scale) ≈
            cdf(reference, x)
        @test prepare(inverse_gamma.quantile;
            have = (:p, :shape, :scale), want = :quantile)(p, shape, scale) ≈
            quantile(reference, p)
        # Domain guard: non-positive support is -Inf without control flow.
        @test prepare(inverse_gamma.logpdf;
            have = (:x, :shape, :scale), want = :logpdf)(-1.0, shape, scale) ==
            -Inf
        # Lifts through the generic plate path; the compiled kernel is
        # Distributions.jl-free.
        plated = plate(inverse_gamma.logpdf;
            have = (:x, :shape, :log_scale), want = :logpdf, batched = (:x,))
        observations = [0.6, 1.4, 2.2, 3.1]
        @test plated(observations, shape, log(scale)) ≈
            sum(logpdf(reference, xi) for xi in observations)
        @test !occursin("Distributions", string(code_expr(plated)))
    end

    @testset "Dirichlet-Categorical/Multinomial simplex prior" begin
        alpha = [2.0, 3.0, 1.5]
        x = [0.2, 0.5, 0.3]
        reference = Dirichlet(alpha)
        # One whole-vector graph (like mvnormal), not a scalar plate.
        kernel = prepare(dirichlet.logpdf; have = (:x, :alpha), want = :logpdf)
        @test kernel(x, alpha) ≈ logpdf(reference, x)
        # Off the positive orthant the density guard returns -Inf.
        @test kernel([-0.1, 0.6, 0.5], alpha) == -Inf
        @test occursin("@kernel dirichlet", DIRICHLET_KERNEL_SOURCE)
        @test !occursin("Distributions", string(code_expr(kernel)))
    end
end

@testset "LKJ correlation-Cholesky prior" begin
    # One whole-matrix graph (like mvnormal/dirichlet): the observation is a
    # single K×K lower-triangular correlation Cholesky factor `L`. Density parity
    # is checked against Distributions.LKJCholesky (== Stan's lkj_corr_cholesky).
    kernel = prepare(lkj_corr_cholesky.logpdf; have = (:L, :eta), want = :logpdf)
    # Valid correlation Cholesky factors (unit-norm rows) at K = 2, 3, 4.
    Ls = (
        [1.0 0.0; 0.6 0.8],
        [1.0 0.0 0.0; 0.6 0.8 0.0; 0.3 0.4 0.8660254037844386],
        [1.0 0.0 0.0 0.0;
         0.6 0.8 0.0 0.0;
         0.3 0.4 0.8660254037844386 0.0;
         0.2 0.3 0.4 0.8426149773176359],
    )
    for L in Ls, eta in (0.5, 1.0, 2.0, 4.0)
        reference = LKJCholesky(size(L, 1), eta, :L)
        @test kernel(L, eta) ≈ logpdf(reference, Cholesky(LowerTriangular(L)))
    end
    # dogs_nonhierarchical's exact prior: L_logit_ab ~ lkj_corr_cholesky(2), K = 2.
    let L = [1.0 0.0; 0.6 0.8]
        @test kernel(L, 2.0) ≈ logpdf(LKJCholesky(2, 2.0, :L),
                                      Cholesky(LowerTriangular(L)))
    end
    # Native reverse Enzyme through the LKJ density (snag lkj-corr-cholesk-44503bef):
    # the index vectors are materialized before float scaling, so no TwicePrecision
    # StepRangeLen is built. Oracle: d/dL[i,i] Σⱼ wⱼ log L[j,j] = wᵢ/L[i,i] with
    # wᵢ = K + 2(eta - 1) - i; off-diagonals are 0. K = 2 covers the empty
    # normalizer sum; K = 3 the nonempty one. With eta active the oracle is a
    # central difference of Distributions' density in eta (the range spelling
    # failed this leg too, at every K).
    @testset "native Enzyme gradient" begin
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        for (L, eta) in (([1.0 0.0; 0.6 0.8], 2.0),
                ([1.0 0.0 0.0; 0.6 0.8 0.0; 0.3 0.4 0.8660254037844386], 2.0))
            K = size(L, 1)
            w = (K + 2 * (eta - 1)) .- collect(1:K)
            expected = [i == j ? w[i] / L[i, i] : 0.0 for i in 1:K, j in 1:K]
            @test gradient(L_ -> kernel(L_, eta), backend, L) ≈ expected
            prepared = prepare_ad(kernel, backend, L, eta; active = :L)
            @test ad_gradient(prepared, L, eta) ≈ expected
            density_at(e) = logpdf(LKJCholesky(K, e, :L), Cholesky(LowerTriangular(L)))
            h = 1e-6
            prepared_eta = prepare_ad(kernel, backend, L, eta; active = :eta)
            @test ad_gradient(prepared_eta, L, eta) ≈
                  (density_at(eta + h) - density_at(eta - h)) / (2h) rtol = 1e-6
        end
    end
    @test occursin("@kernel lkj_corr_cholesky", LKJ_CORR_CHOLESKY_KERNEL_SOURCE)
    @test !occursin("Distributions", string(code_expr(kernel)))
end

# The bernoulli object carries a per-HAVE `logpdf` route (a direct-p HAVE is not
# routed through the singular `logit = log(p) - log1p(-p)`); the stable logit-HAVE
# log-sum-exp form and the `logp`/`log1mp` object ports are retained. Gradient
# finiteness at the boundary is exercised under AD in `test/test_ad.jl`; this
# covers the primal, ports, and route shape.
@testset "bernoulli direct-p boundary and logit-route stability" begin
    logp_at(have, args...) = prepare(bernoulli.logpdf; have, want = :logpdf)(args...)

    @testset "boundary and impossible-event primal" begin
        # The probability-1 event, when observed, has logpdf log(1) = 0.
        @test logp_at((:observed, :p), true, 1.0) == 0.0
        @test logp_at((:observed, :p), false, 0.0) == 0.0
        # Impossible events stay -Inf.
        @test logp_at((:observed, :p), false, 1.0) == -Inf
        @test logp_at((:observed, :p), true, 0.0) == -Inf
        # Interior direct-p values match the reference exactly-enough.
        for p in (0.1, 0.37, 0.6, 0.92), observed in (true, false)
            @test logp_at((:observed, :p), observed, p) ≈ logpdf(Bernoulli(p), observed)
        end
    end

    @testset "logit HAVE stays the stable log-sum-exp form (saturating tails)" begin
        for logit in (-30.0, -20.0, -1.3, 0.0, 0.7, 20.0, 30.0), observed in (true, false)
            reference = observed ? -log1pexp(-logit) : -log1pexp(logit)
            # The owned softplus shares its exponential with its derivative;
            # its equivalent stable arithmetic can differ by a rounding bit.
            @test logp_at((:observed, :logit), observed, logit) ≈ reference rtol=2eps(Float64)
        end
    end

    @testset "logp / log1mp remain extractable object ports" begin
        @test prepare(extract(bernoulli; have = (:logit,), want = :logp))(0.8) ≈
            -log1pexp(-0.8)
        @test prepare(extract(bernoulli; have = (:logit,), want = :log1mp))(0.8) ≈
            -log1pexp(0.8)
        joint = prepare(extract(bernoulli; have = (:logit,), want = (:logp, :log1mp)))
        @test collect(joint(0.8)) ≈ [-log1pexp(-0.8), -log1pexp(0.8)]
        # A direct-p HAVE can still reach logp (routes p -> logit -> logp).
        @test prepare(extract(bernoulli; have = (:p,), want = :logp))(0.6) ≈ log(0.6)
    end

    @testset "each HAVE selects its own fused logpdf recipe (no cross round-trip)" begin
        selected(plan_str) = split(plan_str, "Alternatives not selected:")[1]
        logit_plan = selected(
            explain(plan(bernoulli.logpdf; have = (:observed, :logit), want = :logpdf)))
        p_plan = selected(
            explain(plan(bernoulli.logpdf; have = (:observed, :p), want = :logpdf)))
        # logit HAVE selects the (observed, logit) recipe and never the direct-p one.
        @test occursin("(observed, logit)", logit_plan)
        @test !occursin("(observed, p)", logit_plan)
        # p HAVE selects the (observed, p) recipe and never forms `logit`.
        @test occursin("(observed, p)", p_plan)
        @test !occursin("(observed, logit)", p_plan)
    end
end

@testset "poisson and binomial selected HAVE tails" begin
    bm = prepare(binomial.logpdf; have = (:observed, :n, :logit), want = :logpdf)
    ps = prepare(poisson.logpdf; have = (:observed, :log_rate), want = :logpdf)
    for eta in (-1000.0, -80.0, 80.0, 1000.0), y in (0, 1, 3)
        combination = y == 1 ? log(3.0) : 0.0
        expected = combination - y * log1pexp(-eta) - (3 - y) * log1pexp(eta)
        @test bm(y, 3, eta) ≈ expected
    end
    @test ps(1, 1000.0) == -Inf
    @test ps(1, -1000.0) ≈ -1000.0
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    bm_ad = prepare_ad(bm, backend, 1, 3, 0.0; active = :logit)
    zib = prepare(zero_inflated_binomial.logpdf;
        have = (:observed, :n, :logit, :zi), want = :logpdf)
    zib_ad = prepare_ad(zib, backend, 1, 3, 0.0, 0.2; active = :logit)
    # `±0.0` is where the interior count arm switches which `log1pexp` it
    # evaluates; its value and score match on both sides.
    for eta in (-1000.0, -80.0, -0.0, 0.0, 80.0, 1000.0), y in (0, 1, 3)
        p = 1 / (1 + exp(-eta))
        combination = y == 1 ? log(3.0) : 0.0
        binomial_mass = combination - y * log1pexp(-eta) - (3 - y) * log1pexp(eta)
        score = y / (1 + exp(eta)) - (3 - y) * p
        @test ad_gradient(bm_ad, y, 3, eta) ≈ score
        binomial_arm = log1p(-0.2) + binomial_mass
        expected = y == 0 ? log1p(0.8 * expm1(binomial_mass)) : binomial_arm
        @test zib(y, 3, eta, 0.2) ≈ expected
        expected_gradient = y == 0 ?
            -3p * exp(binomial_arm - expected) : score
        @test ad_gradient(zib_ad, y, 3, eta, 0.2) ≈ expected_gradient atol = 1e-13
    end
    for eta in (-1000.0, 1000.0), zi in (0.0, 1.0)
        @test bm(0, 0, eta) == 0.0
        @test zib(0, 0, eta, zi) == 0.0
    end
    # An interior count has zero mass at an infinite logit, on either side.
    for eta in (-Inf, Inf)
        @test bm(1, 3, eta) == -Inf
        @test zib(1, 3, eta, 0.2) == -Inf
        @test isnan(bm(1, 3, NaN)) && isnan(zib(1, 3, NaN, 0.2))
    end
end

@testset "Poisson log mass at an infinite rate" begin
    for (endpoint, want, offset) in ((poisson.logpdf, :logpdf, -log(6.0)),
                                     (poisson.logkernel, :logkernel, 0.0))
        by_rate = prepare(endpoint; have = (:observed, :rate), want)
        by_log_rate = prepare(endpoint; have = (:observed, :log_rate), want)
        for y in (0, 1, 3, 3.0)
            @test by_rate(y, Inf) == -Inf
            @test by_log_rate(y, Inf) == -Inf
        end
        @test by_log_rate(3, 800.0) == -Inf
        @test by_log_rate(3, floatmax(Float64)) == -Inf
        @test by_log_rate(3, -800.0) ≈ -2400.0 + offset
        expected = 3 * log(2.0) - 2.0 + offset
        @test by_rate(3, 2.0) ≈ expected
        @test by_log_rate(3, log(2.0)) ≈ expected
        @test isnan(by_rate(3, NaN))
        @test isnan(by_log_rate(3, NaN))
    end
end

@testset "count objects split logpdf into logkernel and data-only lognormalizer" begin
    # `logpdf == logkernel + lognormalizer` on every HAVE route (`logpdf` is
    # written out, so equal to rounding). The normalizer
    # reads only the count and the trials, and it is zero wherever `logpdf`
    # never forms it (zero, full and invalid counts).
    sigmoid(x) = 1 / (1 + exp(-x))
    lchoose(n, y) = logpdf(Binomial(n, 0.5), y) + n * log(2)  # log C(n, y)
    lfactorial(y) = -(logpdf(Poisson(1.0), y) + 1.0)          # log(y!)
    zib_mass(n, p, zi, y) = 0 <= y <= n ?
        log((y == 0) * zi + (1 - zi) * exp(logpdf(Binomial(n, p), y))) : -Inf
    binomial_norm(n) = y -> 0 < y < n ? lchoose(n, y) : 0.0
    cases = (
        (binomial, (:observed, :n, :logit), (5, 0.4), (5,),
            y -> logpdf(Binomial(5, sigmoid(0.4)), y), binomial_norm(5)),
        (binomial, (:observed, :n, :p), (5, 0.3), (5,),
            y -> logpdf(Binomial(5, 0.3), y), binomial_norm(5)),
        (poisson, (:observed, :log_rate), (0.4,), (),
            y -> logpdf(Poisson(exp(0.4)), y), y -> y > 0 ? -lfactorial(y) : 0.0),
        (poisson, (:observed, :rate), (1.5,), (),
            y -> logpdf(Poisson(1.5), y), y -> y > 0 ? -lfactorial(y) : 0.0),
        (zero_inflated_binomial, (:observed, :n, :logit, :zi), (5, 0.4, 0.2), (5,),
            y -> zib_mass(5, sigmoid(0.4), 0.2, y), binomial_norm(5)),
        (zero_inflated_binomial, (:observed, :n, :p, :zi), (5, 0.3, 0.2), (5,),
            y -> zib_mass(5, 0.3, 0.2, y), binomial_norm(5)),
    )
    for (object, have, args, norm_args, oracle, normalizer) in cases
        full = prepare(object.logpdf; have, want = :logpdf)
        kernel = prepare(object.logkernel; have, want = :logkernel)
        norm = prepare(object.lognormalizer;
            have = (:observed, have[2:1+length(norm_args)]...), want = :lognormalizer)
        for y in (-1, 0, 1, 3, 5, 6)
            @test full(y, args...) ≈ oracle(y) atol = 1e-12
            @test norm(y, norm_args...) ≈ normalizer(y) atol = 1e-12
            @test full(y, args...) ≈ kernel(y, args...) + norm(y, norm_args...) atol = 1e-12
        end
        @test norm(0, norm_args...) === 0.0
        @test norm(-1, norm_args...) === 0.0
    end
    # Over bound counts and trials a plate of normalizers is a bind-time
    # value: the prepared program evaluates no `loggamma`.
    counts, trials = [0, 1, 3, 5, 2], [5, 5, 4, 5, 2]
    folded = prepare(_binomial_normalizer_total;
        bound = (; observed = counts, n = trials))
    @test folded() ≈ sum(binomial_norm(n)(y) for (y, n) in zip(counts, trials))
    @test !occursin("loggamma", string(code_expr(folded)))
end

@testset "negative_binomial2 Stan lpmf parity" begin
    # NB2(mu, phi) is Stan's neg_binomial_2: var = mu + mu^2/phi, which is
    # exactly NegativeBinomial(phi, phi/(phi+mu)) — the independent oracle.
    nb2 = prepare(negative_binomial2.logpdf;
        have = (:observed, :mu, :phi), want = :logpdf)
    kernel = prepare(negative_binomial2.logkernel;
        have = (:observed, :mu, :phi), want = :logkernel)
    normalizer = prepare(negative_binomial2.lognormalizer;
        have = (:observed,), want = :lognormalizer)
    @test normalizer(-1) == normalizer(0) == 0.0
    @test normalizer(5) ≈ -log(120)
    for (y, mu, phi) in ((0, 2.5, 1.5), (3, 2.5, 1.5), (7, 0.4, 3.0),
            (1, 10.0, 0.5), (5, 3.0, 3.0), (16, 5.0, 240.0),
            (17, 5.0, 240.0), (32, 5.0, 10.0), (64, 3.0, 4.0),
            (65, 3.0, 4.0), (250, 5.0, 0.125))
        ref = logpdf(NegativeBinomial(phi, phi / (phi + mu)), y)
        @test nb2(y, mu, phi) ≈ ref
        @test kernel(y, mu, phi) + normalizer(y) ≈ ref
        dshape = sum(i -> inv(phi + i), 0:(y - 1); init = 0.0) -
            log1p(mu / phi) + (mu - y) / (mu + phi)
        dphi = only(only(Enzyme.autodiff(Enzyme.Reverse, p -> nb2(y, mu, p),
            Enzyme.Active, Enzyme.Active(phi))))
        @test dphi ≈ dshape rtol = 2e-12 atol = 2e-12
    end
    # Impossible events are -Inf, never NaN (branchless ifelse guards).
    @test nb2(3, 0.0, 1.5) == -Inf
    @test nb2(0, 0.0, 2.0) == 0.0
    @test nb2(2, Inf, 1.5) == -Inf
    @test nb2(-1, 2.5, 1.5) == -Inf
    @test nb2(2, -1.0, 1.5) == -Inf
    @test nb2(2, 2.5, 0.0) == -Inf
    @test nb2(2, 2.5, -1.0) == -Inf
    for v in (nb2(3, 0.0, 1.5), nb2(2, Inf, 1.5), nb2(-1, 2.5, 1.5),
            nb2(2, -1.0, 1.5), nb2(2, 2.5, 0.0))
        @test !isnan(v)
    end
end

@testset "negative_binomial Stan lpmf parity" begin
    # NB1(r, p) is Stan's neg_binomial(alpha = r, beta = p/(1-p)):
    # failures before r successes — Distributions.NegativeBinomial is
    # the direct independent oracle.
    nb1 = prepare(negative_binomial.logpdf;
        have = (:observed, :r, :p), want = :logpdf)
    for (y, r, p) in ((0, 2.5, 0.4), (3, 2.5, 0.4), (7, 0.4, 0.9),
            (1, 10.0, 0.05), (5, 3.0, 0.7))
        @test nb1(y, r, p) ≈ logpdf(NegativeBinomial(r, p), y)
    end
    # Impossible events are -Inf, never NaN (lazy support guard).
    @test nb1(-1, 2.5, 0.4) == -Inf
    @test nb1(2, 0.0, 0.4) == -Inf
    @test nb1(2, -1.0, 0.4) == -Inf
    @test nb1(2, 2.5, 0.0) == -Inf
    @test nb1(2, 2.5, 1.0) == -Inf
    @test nb1(0, 2.5, 1.0) == -Inf
    @test nb1(2, 2.5, 1.5) == -Inf
    for v in (nb1(-1, 2.5, 0.4), nb1(2, 0.0, 0.4), nb1(2, -1.0, 0.4),
            nb1(2, 2.5, 0.0), nb1(2, 2.5, 1.0), nb1(2, 2.5, 1.5))
        @test !isnan(v)
    end
    @test occursin("@kernel negative_binomial", NEGATIVE_BINOMIAL_KERNEL_SOURCE)
end

@testset "weibull Stan lpdf parity" begin
    # Weibull(k, theta) is Stan's weibull(alpha = k, sigma = theta):
    # Julia→Stan passthrough — Distributions.Weibull is the direct
    # independent oracle.
    wb = prepare(weibull.logpdf;
        have = (:x, :k, :theta), want = :logpdf)
    for (x, k, th) in ((1.5, 2.0, 1.2), (0.5, 0.7, 2.0), (3.0, 5.0, 0.5),
            (0.1, 1.0, 1.0), (2.0, 3.0, 4.0))
        @test wb(x, k, th) ≈ logpdf(Weibull(k, th), x)
    end
    # The log_theta HAVE route agrees (the Poisson log_rate precedent).
    wbl = prepare(weibull.logpdf;
        have = (:x, :k, :log_theta), want = :logpdf)
    for (x, k, th) in ((1.5, 2.0, 1.2), (0.5, 0.7, 2.0), (3.0, 5.0, 0.5))
        @test wbl(x, k, log(th)) ≈ logpdf(Weibull(k, th), x)
    end
    # Closed-form cdf/quantile (the exponential precedent). The
    # roundtrip points keep cdf strictly inside (0, 1) (at (3.0, 5.0,
    # 0.5) cdf saturates to exactly 1.0 and quantile rightly returns
    # Inf, like Distributions').
    wbc = prepare(weibull.cdf; have = (:x, :k, :theta), want = :cdf)
    wbq = prepare(weibull.quantile; have = (:p, :k, :theta), want = :quantile)
    for (x, k, th) in ((1.5, 2.0, 1.2), (0.5, 0.7, 2.0), (3.0, 5.0, 0.5))
        @test wbc(x, k, th) ≈ cdf(Weibull(k, th), x)
    end
    for (x, k, th) in ((1.5, 2.0, 1.2), (0.5, 0.7, 2.0))
        @test wbq(cdf(Weibull(k, th), x), k, th) ≈ x
    end
    for (p, k, th) in ((0.1, 2.0, 1.2), (0.5, 0.7, 2.0), (0.9, 5.0, 0.5))
        @test wbq(p, k, th) ≈ quantile(Weibull(k, th), p)
    end
    @test wbc(0.0, 2.0, 1.2) == 0.0
    @test wbc(-1.0, 2.0, 1.2) == 0.0
    # Impossible events and invalid parameters reject with -Inf.
    @test wb(0.0, 2.0, 1.2) == -Inf
    @test wb(-1.0, 2.0, 1.2) == -Inf
    @test wb(1.5, 0.0, 1.2) == -Inf
    @test wb(1.5, -1.0, 1.2) == -Inf
    @test wb(1.5, 2.0, 0.0) == -Inf
    @test wb(1.5, 2.0, -1.0) == -Inf
    for v in (wb(0.0, 2.0, 1.2), wb(-1.0, 2.0, 1.2), wb(1.5, 0.0, 1.2),
            wb(1.5, -1.0, 1.2), wb(1.5, 2.0, 0.0))
        @test !isnan(v)
    end
    # Generic-Enzyme reverse through the prepared kernel (no rule: the
    # body is transparent math) vs the closed-form partials — which are
    # Stan's published `weibull_lpdf` partials
    # (`stan/math/prim/prob/weibull_lpdf.hpp`).
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (x, k, th) in ((1.5, 2.0, 1.2), (0.5, 0.7, 2.0), (3.0, 5.0, 0.5))
        z = x / th
        P = z^k
        lz = log(z)
        @test gradient(v -> wb(v, k, th), backend, x) ≈ ((k - 1) - k * P) / x
        @test gradient(v -> wb(x, v, th), backend, k) ≈ 1 / k + (1 - P) * lz
        @test gradient(v -> wb(x, k, v), backend, th) ≈ k * (P - 1) / th
        @test gradient(v -> wbl(v, k, log(th)), backend, x) ≈
            ((k - 1) - k * P) / x
    end
    @test occursin("@kernel weibull", WEIBULL_KERNEL_SOURCE)
end

@testset "zero_inflated_poisson Stan lpmf parity" begin
    # ZIP(rate, zi) is Stan's zero_inflated_poisson: a structural-zero
    # mass zi mixed with Poisson(rate) counts — the independent oracle
    # is the stable two-arm form over Distributions' Poisson.
    zip = prepare(zero_inflated_poisson.logpdf;
        have = (:observed, :log_rate, :zi), want = :logpdf)
    _zip_logaddexp(a, b) = max(a, b) + log1p(exp(-abs(a - b)))
    for (y, lam, zi) in ((0, 2.5, 0.2), (3, 2.5, 0.2), (0, 0.0, 0.2),
            (1, 10.0, 0.0), (0, 1.0, 0.0), (2, 0.4, 0.9), (0, 3.0, 1.0))
        pp = logpdf(Poisson(lam), y)
        ref = y == 0 ? _zip_logaddexp(log(zi), log1p(-zi) + pp) :
            log1p(-zi) + pp
        @test zip(y, log(lam), zi) ≈ ref
    end
    # A certain structural zero forbids positive counts.
    @test zip(3, log(3.0), 1.0) == -Inf
    # Impossible events are -Inf, never NaN (lazy support guard).
    @test zip(-1, log(2.5), 0.2) == -Inf
    @test zip(2, log(2.5), -0.1) == -Inf
    @test zip(2, log(2.5), 1.5) == -Inf
    @test zip(0, log(2.5), NaN) == -Inf
    for v in (zip(-1, log(2.5), 0.2),
            zip(2, log(2.5), -0.1), zip(2, log(2.5), 1.5),
            zip(0, log(2.5), NaN))
        @test !isnan(v)
    end
    # Direct rate inputs use the lazy parameter guard, including NaN
    # and negative rates, without evaluating log(rate) in the inactive arm.
    zip_rate = prepare(zero_inflated_poisson.logpdf;
        have = (:observed, :rate, :zi), want = :logpdf)
    @test zip_rate(2, NaN, 0.2) == -Inf
    @test !isnan(zip_rate(2, NaN, 0.2))
    @test zip_rate(2, -1.0, 0.2) == -Inf
end

@testset "zero_inflated_binomial Stan lpmf parity" begin
    # ZIB(n, p, zi) is a structural-zero mass zi mixed with Binomial(n, p)
    # counts (the m0 capture-recapture marginal shape) — the independent
    # oracle is the stable two-arm form over Distributions' Binomial.
    zib = prepare(zero_inflated_binomial.logpdf;
        have = (:observed, :n, :p, :zi), want = :logpdf)
    _zib_logaddexp(a, b) = max(a, b) + log1p(exp(-abs(a - b)))
    for (y, n, p, zi) in ((0, 3, 0.5, 0.2), (2, 3, 0.5, 0.2),
            (0, 3, 0.5, 0.0), (1, 10, 0.3, 0.0), (0, 5, 0.9, 0.0),
            (3, 3, 0.4, 0.9), (0, 3, 0.5, 1.0))
        bb = logpdf(Binomial(n, p), y)
        ref = y == 0 ? _zib_logaddexp(log(zi), log1p(-zi) + bb) :
            log1p(-zi) + bb
        @test zib(y, n, p, zi) ≈ ref
    end
    # A tiny ordinary-binomial zero mass stays finite in log space.
    @test zib(0, 2000, 0.5, 0.0) ≈ 2000log1p(-0.5)
    @test zib(0, 2000, 0.5, 1e-20) ≈ log(1e-20)
    # A certain structural zero forbids positive counts.
    @test zib(2, 3, 0.5, 1.0) == -Inf
    # Impossible events are -Inf, never NaN (lazy support guard).
    @test zib(-1, 3, 0.5, 0.2) == -Inf
    @test zib(4, 3, 0.5, 0.2) == -Inf
    @test zib(2, 3, 0.5, -0.1) == -Inf
    @test zib(2, 3, 0.5, 1.5) == -Inf
    @test zib(0, 3, 0.5, NaN) == -Inf
    for v in (zib(-1, 3, 0.5, 0.2), zib(4, 3, 0.5, 0.2),
            zib(2, 3, 0.5, -0.1), zib(2, 3, 0.5, 1.5),
            zib(0, 3, 0.5, NaN))
        @test !isnan(v)
    end
    @test occursin("@kernel zero_inflated_binomial",
        ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE)
end

include("test_zero_inflated_binomial_logit_zi.jl")

@testset "beta_binomial Stan lpmf parity" begin
    # beta_binomial(n, alpha, beta) is Stan's beta_binomial: the FULL
    # lpmf (binomial coefficient + lbeta terms), checked against
    # Distributions.BetaBinomial — the independent oracle.
    bb = prepare(beta_binomial.logpdf;
        have = (:observed, :n, :alpha, :beta), want = :logpdf)
    for (y, n, a, b) in ((3, 10, 2.0, 5.0), (0, 10, 2.0, 5.0),
            (10, 10, 2.0, 5.0), (7, 12, 0.5, 0.5), (1, 4, 8.0, 3.0))
        @test bb(y, n, a, b) ≈ logpdf(BetaBinomial(n, a, b), y)
    end
    # Both arms of the trial-count split: log rising factorials up to 64
    # trials, the two logbeta calls above.
    for (y, n, a, b) in ((30, 64, 2.0, 5.0), (64, 64, 0.3, 7.0), (0, 64, 40.0, 0.2),
            (30, 65, 2.0, 5.0), (65, 65, 0.3, 7.0), (40, 100, 2.0, 5.0),
            (900, 1500, 1e-3, 3e3))
        @test bb(y, n, a, b) ≈ logpdf(BetaBinomial(n, a, b), y) rtol = 1e-12
    end
    # Out-of-support observations are -Inf, never NaN.
    @test bb(-1, 10, 2.0, 5.0) == -Inf
    @test bb(11, 10, 2.0, 5.0) == -Inf
    # Lifts through the generic plate path; the compiled kernel is
    # Distributions.jl-free.
    plated = plate(beta_binomial.logpdf;
        have = (:observed, :n, :alpha, :beta), want = :logpdf,
        batched = (:observed,))
    observations = [0, 3, 7, 10]
    @test plated(observations, 10, 2.0, 5.0) ≈
        sum(logpdf(BetaBinomial(10, 2.0, 5.0), y) for y in observations)
    @test !occursin("Distributions", string(code_expr(plated)))
    @test occursin("@kernel beta_binomial", BETA_BINOMIAL_KERNEL_SOURCE)
end

include("test_bernoulli_shared_softplus.jl")
include("test_binomial_logit_kernel.jl")
include("test_student_kernel.jl")
include("test_enzyme_rules.jl")
include("test_rk_beta_inc.jl")
include("test_logtails.jl")
include("test_positive_families.jl")
include("test_distribution_parameter_failure.jl")
include("test_gamma_logtails.jl")
include("test_gamma_binding.jl")
include("test_product_mixture.jl")
include("test_bound_binomial_mixture.jl")
include("test_zero_inflated_product_mixture.jl")
include("test_product_mixture_rows.jl")
include("test_bernoulli_mixture_counts.jl")
include("test_hmm.jl")
include("test_icar.jl")
include("test_tail_boundaries.jl")
include("test_lognormal_moments.jl")
include("test_lognormal_docs_source.jl")
include("test_dirichlet_multinomial.jl")
include("test_multinomial.jl")
include("test_chinese_restaurant_process.jl")
include("test_js_source.jl")
include("test_flatppl_law.jl")
include("test_law_docs.jl")
include("test_shared_log_scale.jl")
include("test_bound_with_both_coordinates.jl")

include("test_beta_binomial_logrising.jl")
include("test_gamma_increments.jl")
include("test_straight_rule_graphs.jl")
include("test_probit_inputs.jl")
include("test_cpp_nb2.jl")
include("test_nb2_real_observations.jl")
include("test_cpp_cdfs.jl")
include("test_cpp_link_scale_laws.jl")
include("test_beta_binomial_jax.jl")
