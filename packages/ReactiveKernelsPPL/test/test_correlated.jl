# Correlated outcomes: joint MvNormalCholesky responses over an LKJ
# covariance factor with explicitly declared scale and LKJCholesky priors.
# Each row of the outcome columns is one draw:
# `eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))`.

import LinearAlgebra
using LinearAlgebra: Diagonal, LowerTriangular, diagm
using Distributions: MvNormal, Normal, Exponential, logpdf

_corr_data2() = Dict{Symbol,AbstractVector}(
    :y1 => [0.5, -0.2, 0.8, 0.1],
    :y2 => [0.1, 0.4, -0.3, 0.2],
    :x => [0.5, -1.0, 1.5, 0.0])

function _corr_plan2()
    return lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            a2 ~ Normal(0, 1)
            b2 ~ Normal(0, 1)
            mu1 = a1 .+ b1 .* x
            mu2 = a2 .+ b2 .* x
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
end

function _corr_oracle2(nt, cols)
    s = Vector(nt.L_scales)
    Lc = Matrix(nt.L_L_corr)
    L = Diagonal(s) * Lc
    c1, c2 = [nt.a1, nt.b1], [nt.a2, nt.b2]
    m1 = c1[1] .+ c1[2] .* cols[:x]
    m2 = c2[1] .+ c2[2] .* cols[:x]
    Σ = L * L'
    ll = sum(logpdf(MvNormal([m1[i], m2[i]], Σ), [cols[:y1][i], cols[:y2][i]])
        for i in 1:length(cols[:x]))
    pr = sum(logpdf(Normal(0, 1), c) for c in [c1; c2]) +
        sum(logpdf(Exponential(1.0), si) for si in s) +
        lkj_corr_cholesky_logpdf(Lc, 2.0)
    return ll, pr
end

@testset "correlated factor lowering" begin
    plan = _corr_plan2()
    @test length(plan.responses) == 1
    r = only(plan.responses)
    @test r.family === MvNormalCholeskyFam
    @test r.link === IdentityLink
    @test r.response === :y1
    @test r.extra_responses == [:y2]
    @test r.predictor === :mu1
    @test r.extra_predictors == [:mu2]
    @test r.factor_scales === :L_scales
    @test r.factor_corr === :L_L_corr
    @test r.label === :y1_y2_resp
    @test isempty(plan.vector_parameters)
    sc, cr = plan.array_parameters
    @test (sc.name, sc.family, sc.args, sc.dims) ==
        (:L_scales, :exponential, (arg1 = 1.0,), Any[2])
    @test (cr.name, cr.family, cr.args, cr.dims) ==
        (:L_L_corr, :lkj_cholesky, (arg1 = 2.0,), Any[2, 2])
    # A sampled scale hyperparameter rides through as a symbol.
    hier = lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            a2 ~ Normal(0, 1)
            b2 ~ Normal(0, 1)
            tau ~ Exponential(0.5)
            mu1 = a1 .+ b1 .* x
            mu2 = a2 .+ b2 .* x
            L_scales[1:2] .~ Exponential.(tau)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    @test hier.array_parameters[1].args == (arg1 = :tau,)
    # An assignment-valued scale survives absorption (param-arg edge).
    det = lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            a2 ~ Normal(0, 1)
            b2 ~ Normal(0, 1)
            t0 ~ Normal(0, 1)
            tau = exp(t0)
            mu1 = a1 .+ b1 .* x
            mu2 = a2 .+ b2 .* x
            L_scales[1:2] .~ Exponential.(tau)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    @test any(a -> a.name === :tau, det.assignments)
    # K=1 lowers uniformly (single outcome, no tail).
    one = lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            mu1 = a1 .+ b1 .* x
            L_scales[1:1] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(1, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1)) .~ MvNormalCholesky.(eachrow(hcat(mu1)), Ref(L))
        end, (:y1, :x); conditioned = (:y1, :x))
    r1 = only(one.responses)
    @test r1.extra_responses == Symbol[] && r1.extra_predictors == Symbol[]
    @test [p.dims for p in one.array_parameters] == [Any[1], Any[1, 1]]
end

@testset "correlated layout edges" begin
    bound = bind_data(_corr_plan2(), _corr_data2())
    layout = assign_layout(bound)
    @test layout.total == 7 # 2+2 coefs + 2 scales + 1 theta
    kinds = [(e.kind, e.name, e.size, e.transform) for e in layout.entries]
    @test only(k for k in kinds if k[2] === :L_scales) ==
        (:array, :L_scales, 2, :exp)
    @test only(k for k in kinds if k[2] === :L_L_corr) ==
        (:cholesky_corr, :L_L_corr, 1, :lkj)
    u = [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7]
    nt = constrain(layout, u)
    @test Vector(nt.L_scales) ≈ exp.([0.3, -0.1])
    @test Matrix(nt.L_L_corr) ≈ lkj_chol_constrain([0.7], 2)
    @test !haskey(nt, :b_corr) # no varying derived draws leak
    @test unconstrain(layout, nt) ≈ u
    @test logjac(layout, u) ≈ (0.3 + -0.1) + lkj_chol_logjac([0.7], 2)
    @test length(coordinate_names(layout)) == 7
end

@testset "correlated build value and gradient" begin
    bound = bind_data(_corr_plan2(), _corr_data2())
    built = build_kernel(bound)
    u = [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7]
    nt = constrain(built.layout, u)
    ll, pr = _corr_oracle2(nt, bound.columns)
    jac = logjac(built.layout, u)
    @test _query(built.spec, bound, :likelihood, u) ≈ ll
    @test _query(built.spec, bound, :prior, u) ≈ pr
    @test _query(built.spec, bound, :log_jacobian, u) ≈ jac
    @test _query(built.spec, bound, :posterior, u) ≈ ll + pr + jac
    _check_gradient(built.spec, bound, u)
end

@testset "correlated K=1 degenerates to Normal" begin
    plan = lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            mu1 = a1 .+ b1 .* x
            L_scales[1:1] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(1, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1)) .~ MvNormalCholesky.(eachrow(hcat(mu1)), Ref(L))
        end, (:y1, :x); conditioned = (:y1, :x))
    cols = Dict{Symbol,AbstractVector}(
        :y1 => [0.5, -0.2, 0.8, 0.1], :x => [0.5, -1.0, 1.5, 0.0])
    bound = bind_data(plan, cols)
    built = build_kernel(bound)
    @test built.layout.total == 3 # 2 coefs + 1 scale + 0 thetas
    u = [0.5, -0.25, 0.3]
    nt = constrain(built.layout, u)
    s1 = only(Vector(nt.L_scales))
    c1 = [nt.a1, nt.b1]
    m1 = c1[1] .+ c1[2] .* cols[:x]
    ll = sum(logpdf(Normal(m1[i], s1), cols[:y1][i]) for i in 1:4)
    pr = sum(logpdf(Normal(0, 1), c) for c in c1) +
        logpdf(Exponential(1.0), s1) # LKJ K=1 term is 0.0
    @test _query(built.spec, bound, :likelihood, u) ≈ ll
    @test _query(built.spec, bound, :prior, u) ≈ pr
    @test _query(built.spec, bound, :posterior, u) ≈ ll + pr + u[3]
    _check_gradient(built.spec, bound, u)
end

@testset "correlated K=3 eta=1 sampled scale" begin
    plan = lower_rkppl(quote
            a1 ~ Normal(0, 1)
            b1 ~ Normal(0, 1)
            a2 ~ Normal(0, 1)
            b2 ~ Normal(0, 1)
            a3 ~ Normal(0, 1)
            b3 ~ Normal(0, 1)
            tau ~ Exponential(0.5)
            mu1 = a1 .+ b1 .* x
            mu2 = a2 .+ b2 .* x
            mu3 = a3 .+ b3 .* x
            L_scales[1:3] .~ Exponential.(tau)
            L_L_corr ~ LKJCholesky(3, 1.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1, y2, y3)) .~
                MvNormalCholesky.(eachrow(hcat(mu1, mu2, mu3)), Ref(L))
        end, (:y1, :y2, :y3, :x); conditioned = (:y1, :y2, :y3, :x))
    cols = Dict{Symbol,AbstractVector}(
        :y1 => [0.5, -0.2, 0.8, 0.1],
        :y2 => [0.1, 0.4, -0.3, 0.2],
        :y3 => [-0.4, 0.6, 0.0, -0.1],
        :x => [0.5, -1.0, 1.5, 0.0])
    bound = bind_data(plan, cols)
    built = build_kernel(bound)
    @test built.layout.total == 13 # 6 coefs + tau + 3 scales + 3 thetas
    u = [0.5, -0.25, 0.1, 0.2, -0.15, 0.05, 0.0, 0.3, -0.1, 0.2,
        0.7, -0.4, 0.1]
    nt = constrain(built.layout, u)
    tau = nt.tau
    s = Vector(nt.L_scales)
    Lc = Matrix(nt.L_L_corr)
    L = Diagonal(s) * Lc
    cs = [[nt.a1, nt.b1], [nt.a2, nt.b2], [nt.a3, nt.b3]]
    ms = [c[1] .+ c[2] .* cols[:x] for c in cs]
    ys = [cols[:y1], cols[:y2], cols[:y3]]
    Σ = L * L'
    ll = sum(logpdf(MvNormal([ms[1][i], ms[2][i], ms[3][i]], Σ),
            [ys[1][i], ys[2][i], ys[3][i]]) for i in 1:4)
    pr = sum(logpdf(Normal(0, 1), c) for c in vcat(cs...)) +
        logpdf(Exponential(0.5), tau) +
        sum(logpdf(Exponential(tau), si) for si in s) +
        lkj_corr_cholesky_logpdf(Lc, 1.0)
    jac = logjac(built.layout, u)
    @test _query(built.spec, bound, :likelihood, u) ≈ ll
    @test _query(built.spec, bound, :prior, u) ≈ pr
    @test _query(built.spec, bound, :posterior, u) ≈ ll + pr + jac
    _check_gradient(built.spec, bound, u)
end

# Hand-built vector IR remains a generic prior representation. These
# declarations state both pieces explicitly; they exercise contract validation
# independently of the surface array representation used by `_corr_plan2`.
function _corr_contract_plan2()
    p = _corr_plan2()
    return StructuralPlan(p.responses, p.predictors, p.population_priors,
        p.parameters, AssignmentSpec[], p.columns, p.n_obs; roles = p.roles,
        vector_parameters = [
            VectorParameter(:L_scales, :positive_exponential, (arg1=1.0,), 2, :L_scales),
            VectorParameter(:L_L_corr, :cholesky_corr_lkj, (arg1=2.0,), 2, :L_L_corr)])
end

# Plan-level admission: mutate the explicit K=2 IR and pin the failure.
function _corr_mutate(; resp = nothing, vps = nothing)
    plan = _corr_contract_plan2()
    rs = resp === nothing ? plan.responses : resp
    vs = vps === nothing ? plan.vector_parameters : vps
    return StructuralPlan(rs, plan.predictors, plan.population_priors,
        plan.parameters, plan.assignments, plan.columns, plan.n_obs;
        roles = plan.roles, vector_parameters = vs)
end
_corr_r() = only(_corr_contract_plan2().responses)

@testset "correlated contract admission" begin
    base = _corr_r()
    # Link / predictor shape.
    # refused: joint MvNormalCholesky requires identity link (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [LikelihoodSpec(base.family, LogitLink, base.response,
            base.predictor, base.scale, base.weights, base.evidence,
            base.label, base.trials, base.range;
            extra_responses = base.extra_responses,
            extra_predictors = base.extra_predictors,
            factor_scales = base.factor_scales, factor_corr = base.factor_corr)]))
    no_tail = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, base.weights, base.evidence, base.label,
        base.trials, base.range; extra_responses = base.extra_responses,
        extra_predictors = Symbol[], factor_scales = base.factor_scales,
        factor_corr = base.factor_corr)
    # refused: extra predictors must match extra responses (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [no_tail]))
    dup_out = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, base.weights, base.evidence, base.label,
        base.trials, base.range; extra_responses = [:y1],
        extra_predictors = base.extra_predictors,
        factor_scales = base.factor_scales, factor_corr = base.factor_corr)
    # refused: duplicate outcome in joint response (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [dup_out]))
    dup_pred = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, base.weights, base.evidence, base.label,
        base.trials, base.range; extra_responses = base.extra_responses,
        extra_predictors = [:mu1], factor_scales = base.factor_scales,
        factor_corr = base.factor_corr)
    # refused: duplicate predictor in joint response (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [dup_pred]))
    unknown_pred = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, base.weights, base.evidence, base.label,
        base.trials, base.range; extra_responses = base.extra_responses,
        extra_predictors = [:nope], factor_scales = base.factor_scales,
        factor_corr = base.factor_corr)
    # refused: unknown extra predictor (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [unknown_pred]))
    # Each mean predictor keeps its written link; the joint response itself
    # consumes those values on the identity scale (rkppl-use, value locations).
    plan = _corr_contract_plan2()
    preds = PredictorSpec[p for p in plan.predictors]
    preds[2] = PredictorSpec(:mu2, LogitLink, preds[2].terms, preds[2].label)
    @test validate_structure(StructuralPlan(
        plan.responses, preds, plan.population_priors, plan.parameters,
        plan.assignments, plan.columns, plan.n_obs; roles = plan.roles,
        vector_parameters = plan.vector_parameters)) === nothing
    # Factor linkage.
    # refused: missing factor scales (IR contract)
    for (sc, cr) in ((nothing, base.factor_corr),
            # refused: missing factor corr (IR contract)
            (base.factor_scales, nothing),
            # refused: unknown factor scales (IR contract)
            (:nope, base.factor_corr),
            # refused: unknown factor corr (IR contract)
            (base.factor_scales, :nope),
            # refused: swapped factor pieces (IR contract)
            (base.factor_corr, base.factor_scales))
        bad = LikelihoodSpec(base.family, base.link, base.response,
            base.predictor, base.scale, base.weights, base.evidence,
            base.label, base.trials, base.range;
            extra_responses = base.extra_responses,
            extra_predictors = base.extra_predictors, factor_scales = sc,
            factor_corr = cr)
        # refused: factor linkage exactly-once (IR contract); see per-entry lines
        @test_throws ContractValidationError validate_structure(
            _corr_mutate(; resp = [bad]))
    end
    # Factor sizes disagree with the joint width.
    vs = VectorParameter[p for p in plan.vector_parameters]
    vs[1] = VectorParameter(vs[1].name, vs[1].family, vs[1].args, 3,
        vs[1].label)
    # refused: factor size disagrees with joint width (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        vps = vs))
    # A declared parameter may contribute its prior without a likelihood use.
    vs2 = vcat(plan.vector_parameters,
        [VectorParameter(:stray, :positive_exponential, (arg1 = 1.0,), 2,
            :stray)])
    @test validate_structure(_corr_mutate(; vps = vs2)) === nothing
    # Two joint responses may consume the same covariance factor.
    r2 = LikelihoodSpec(base.family, base.link, :y3, :mu3, base.scale,
        base.weights, base.evidence, :y3_y4_resp, base.trials, base.range;
        extra_responses = [:y4], extra_predictors = [:mu4],
        factor_scales = base.factor_scales, factor_corr = base.factor_corr)
    preds34 = vcat(plan.predictors,
        [PredictorSpec(:mu3, IdentityLink, plan.predictors[1].terms, :mu3),
            PredictorSpec(:mu4, IdentityLink, plan.predictors[1].terms, :mu4)])
    priors34 = vcat(plan.population_priors,
        [PopulationPrior(:mu3, :Intercept, 0.0, 1.0),
            PopulationPrior(:mu3, :x, 0.0, 1.0),
            PopulationPrior(:mu4, :Intercept, 0.0, 1.0),
            PopulationPrior(:mu4, :x, 0.0, 1.0)])
    @test validate_structure(StructuralPlan(
        [base, r2], preds34, priors34, plan.parameters, plan.assignments,
        Dict{Symbol,AbstractVector}(), 0;
        vector_parameters = plan.vector_parameters)) === nothing
    # Joint-only fields on a Gaussian response fail.
    g = LikelihoodSpec(GaussianFam, IdentityLink, :y1, :mu1, :sigma, nothing,
        ResponseEvidence(:none, nothing, nothing), :y_resp, nothing, nothing;
        extra_responses = [:y2])
    gplan = StructuralPlan([g], [plan.predictors[1]],
        PopulationPrior[],
        [filter(p -> p.name in (:a1, :b1), plan.parameters)...,
            SampledParameter(:sigma, :exponential, (arg1 = 1.0,), nothing,
                :sigma)],
        AssignmentSpec[], Dict{Symbol,AbstractVector}(), 0)
    # refused: joint-only fields on a Gaussian response (IR contract)
    @test_throws ContractValidationError validate_structure(gplan)
    # Non-joint extras on a joint response fail.
    # refused: n_levels on joint response (IR contract)
    for kw in (Dict(:n_levels => 2), Dict(:thresholds => :t),
            # refused: count_columns on joint response (IR contract)
            Dict(:count_columns => [:c2]))
        bad = LikelihoodSpec(base.family, base.link, base.response,
            base.predictor, base.scale, base.weights, base.evidence,
            base.label, base.trials, base.range;
            extra_responses = base.extra_responses,
            extra_predictors = base.extra_predictors,
            factor_scales = base.factor_scales, factor_corr = base.factor_corr,
            kw...)
        # refused: non-joint extras on a joint response (IR contract); see per-entry lines
        @test_throws ContractValidationError validate_structure(
            _corr_mutate(; resp = [bad]))
    end
    weights_bad = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, :w, base.evidence, base.label,
        base.trials, base.range; extra_responses = base.extra_responses,
        extra_predictors = base.extra_predictors,
        factor_scales = base.factor_scales, factor_corr = base.factor_corr)
    # refused: weights on joint response (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [weights_bad]))
    trials_bad = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, base.scale, base.weights, base.evidence, base.label,
        :n, base.range; extra_responses = base.extra_responses,
        extra_predictors = base.extra_predictors,
        factor_scales = base.factor_scales, factor_corr = base.factor_corr)
    # refused: trials on joint response (IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [trials_bad]))
    scale_bad = LikelihoodSpec(base.family, base.link, base.response,
        base.predictor, :sigma, base.weights, base.evidence, base.label,
        base.trials, base.range; extra_responses = base.extra_responses,
        extra_predictors = base.extra_predictors,
        factor_scales = base.factor_scales, factor_corr = base.factor_corr)
    # refused: scalar scale on joint response (scale lives in the factor; IR contract)
    @test_throws ContractValidationError validate_structure(_corr_mutate(;
        resp = [scale_bad]))
    # Factor args: bad scale, unknown scale name, bad shape, missing size.
    for bad_vp in (
            # refused: negative exponential scale (IR contract)
            VectorParameter(:L_scales, :positive_exponential, (arg1 = -1.0,),
                2, :L),
            # refused: unknown scale name (IR contract)
            VectorParameter(:L_scales, :positive_exponential,
                (arg1 = :nope,), 2, :L),
            # refused: LKJ eta 0.0 (IR contract)
            VectorParameter(:L_L_corr, :cholesky_corr_lkj, (arg1 = 0.0,), 2,
                :L),
            # refused: each factor entry has valid dimensions, distribution arguments and declared names (IR contract; P6, 05oe96l)
            VectorParameter(:L_L_corr, :cholesky_corr_lkj, (arg1 = :eta,), 2,
                :L),
            # refused: missing factor size (IR contract)
            VectorParameter(:L_scales, :positive_exponential, (arg1 = 1.0,),
                nothing, :L))
        vsbad = bad_vp.name === :L_scales ?
            VectorParameter[bad_vp, plan.vector_parameters[2]] :
            VectorParameter[plan.vector_parameters[1], bad_vp]
        # refused: factor arg validation (IR contract); see per-entry lines
        @test_throws ContractValidationError validate_structure(_corr_mutate(;
            vps = vsbad))
    end
end

@testset "correlated data admission" begin
    plan = _corr_plan2()
    good = _corr_data2()
    # A tail outcome the data omit binds absent (decision `1spnf7v`): the
    # binding generates the same program, and queries reading `y2` are
    # refused (test_absent_observations.jl).
    missing_tail = copy(good)
    delete!(missing_tail, :y2)
    @test ReactiveKernelsPPL._absent_observations(bind_data(plan, missing_tail)) == [:y2]
    # A non-numeric tail outcome fails.
    bad_tail = copy(good)
    bad_tail[:y2] = ["a", "b", "c", "d"]
    # refused: wrong eltype (non-numeric tail outcome)
    @test_throws ContractValidationError bind_data(plan, bad_tail)
    # A ragged tail outcome fails the uniform-n_obs rule.
    ragged = copy(good)
    ragged[:y2] = [0.1, 0.4]
    # refused: length mismatch for observation-aligned outcome
    @test_throws ContractValidationError bind_data(plan, ragged)
end

# Shared two-mean block, spliced (flat) in front of each admission case.
_corr_mu() = quote
    a1 ~ Normal(0, 1)
    b1 ~ Normal(0, 1)
    a2 ~ Normal(0, 1)
    b2 ~ Normal(0, 1)
    mu1 = a1 .+ b1 .* x
    mu2 = a2 .+ b2 .* x
end
_corr_surface(extra...) =
    Expr(:block, _corr_mu().args..., extra...)

@testset "correlated surface admission" begin
    F2 = quote
        L_scales[1:2] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(2, 2.0)
        L = L_scales .* L_L_corr
    end
    J2 = :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))
    # Joint form errors.
    # refused: each row is one draw, so rows of outcome columns broadcast (P3)
    plain = try
        lower_rkppl(_corr_surface(F2.args..., :(eachrow(hcat(y1, y2)) ~
            MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
            (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    catch e
        e
    end
    @test plain isa SurfaceLoweringError
    @test occursin("rows of outcome columns broadcast with `.~`",
        sprint(showerror, plain))
    # refused: undeclared factor `L` (P6, 05oe96l). Without its declarations
    # the statement is a general row density, whose unknown name is refused
    # when the kernel is built.
    @test_throws ContractValidationError build_kernel(bind_data(lower_rkppl(
        _corr_surface(J2), (:y1, :y2, :x); conditioned = (:y1, :y2, :x)),
        _corr_data2()))
    # refused: mean width != outcome width (malformed distribution)
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(F2.args..., :(eachrow(hcat(y1, y2)) .~
            MvNormalCholesky.(eachrow(hcat(mu1)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    # refused: `y3` is not data (missing data name / undeclared, P6)
    unbound = try
        lower_rkppl(_corr_surface(F2.args..., :(eachrow(hcat(y1, y3)) .~
            MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
            (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    catch e
        e
    end
    @test unbound isa SurfaceLoweringError
    @test occursin("joint outcome y3 is not data", sprint(showerror, unbound))
    # refused: outcome listed twice (single assignment)
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(F2.args..., :(eachrow(hcat(y1, y1)) .~
            MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    # refused: `Normal` over a mean row and a matrix factor is a Julia MethodError (P3; malformed distribution)
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(F2.args..., :(eachrow(hcat(y1, y2)) .~
            Normal.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    # refused: `hcat` joins columns of one length, so a number beside a
    # column is a Julia error; it is not broadcast down the rows (P3)
    for number in (:a1, 0.2, :(2 * a1))
        mixed = try
            lower_rkppl(_corr_surface(F2.args..., :(eachrow(hcat(y1, y2)) .~
                MvNormalCholesky.(eachrow(hcat($number, mu2)), Ref(L)))),
                (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
        catch e
            e
        end
        @test mixed isa SurfaceLoweringError
        @test occursin("`hcat` joins columns of one length", sprint(showerror, mixed))
    end
    # refused: broadcasting a multivariate constructor over two mean vectors
    # and an unshared factor for one outcome is Julia's broadcast error (P3).
    # Since 0.1.291 the dotted constructor keeps its Julia meaning, so the
    # error is raised when the density is evaluated.
    unshared = bind_data(lower_rkppl(
        _corr_surface(F2.args..., :(y1 .~ MvNormalCholesky.([mu1, mu2], L))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x)), _corr_data2())
    unshared_built = build_kernel(unshared)
    @test_throws DimensionMismatch _query(unshared_built.spec, unshared,
        :likelihood, [0.1 * i for i in 1:unshared_built.layout.total])
    # Factor-statement errors.
    # refused: LKJ dimension K = 0 (mathematically invalid)
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(:(L_scales[1:2] .~ Exponential.(1.0)),
            :(L_L_corr ~ LKJCholesky(0, 2.0)), :(L = L_scales .* L_L_corr), J2), (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    # The covariance factor is an explicit value with ordinary scale priors.
    @test validate_structure(lower_rkppl(_corr_surface(
        :(sd[1:2] .~ Gamma.(2.0, 1.0)), :(C ~ LKJCholesky(2, 2.0)),
        :(L = sd .* C), J2), (:y1, :y2, :x);
        conditioned = (:y1, :y2, :x))) === nothing
    # refused: LKJ eta must be > 0 (mathematically invalid input)
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(:(L_scales[1:2] .~ Exponential.(1.0)),
            :(L_L_corr ~ LKJCholesky(2, 0.0)), :(L = L_scales .* L_L_corr), J2), (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    @test validate_structure(lower_rkppl(_corr_surface(
        :(eta ~ Exponential(1.0)), :(sd[1:2] .~ Exponential.(1.0)),
        :(C ~ LKJCholesky(2, eta)), :(L = sd .* C), J2),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))) === nothing
    # A factor K that disagrees with the joint width fails contract
    # validation inside lowering.
    # refused: factor K != joint width (dimension mismatch)
    @test_throws ContractValidationError lower_rkppl(
        _corr_surface(:(L_scales[1:3] .~ Exponential.(1.0)),
            :(L_L_corr ~ LKJCholesky(3, 2.0)), :(L = L_scales .* L_L_corr), J2), (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    # Refused: USER 1cmodra/05oe96l require authored quantities and priors.
    # The retired shortcut has no privileged allocation or minted names.
    err = try
        lower_rkppl(_corr_surface(
            :(L ~ LKJCovarianceFactor(2, Exponential(1), 2)), J2),
            (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    catch e
        e
    end
    @test err isa SurfaceLoweringError
    @test occursin("explicit", sprint(showerror, err))
    @test occursin("sd .* C", sprint(showerror, err))
    standalone = try
        lower_rkppl(quote L ~ LKJCovarianceFactor(2, Exponential(1), 2) end, ())
    catch e
        e
    end
    @test standalone isa SurfaceLoweringError
    @test occursin("LKJCholesky", sprint(showerror, standalone))
    # An explicitly defined factor is also an ordinary value in its means.
    value_mean = lower_rkppl(_corr_surface(F2.args...,
        :(mu3 = L[1, 1] .+ b1 .* x),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu3, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
    @test validate_structure(bind_data(value_mean, _corr_data2())) === nothing
    # Refused: duplicate explicit declarations still violate single assignment.
    @test_throws SurfaceLoweringError lower_rkppl(
        _corr_surface(:(L_scales ~ Normal(0, 1)), F2.args..., J2),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x))

end

@testset "correlated emission shape" begin
    bound = bind_data(_corr_plan2(), _corr_data2())
    built = build_kernel(bound)
    src = string(kernel_expr(bound, built.layout))
    @test occursin("_ppl_mvn_Le_", src) # row-scaled L entries
    @test occursin("_ppl_prior_L_L_corr", src) # LKJ prior node
    @test occursin("plate", src) # the row-grouped plate
end

# The mean columns follow `hcat`: columns of one value per row, or one row of
# numbers that broadcasts over the outcome rows. A filled column states a
# shared mean beside a varying one.
@testset "correlated mean columns follow hcat" begin
    cols = _corr_data2()
    factor = quote
        L_scales[1:2] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(2, 2.0)
        L = L_scales .* L_L_corr
    end
    function likelihood(means...; definitions = ())
        plan = lower_rkppl(Expr(:block, :(a1 ~ Normal(0, 1)), :(a2 ~ Normal(0, 1)),
            :(b2 ~ Normal(0, 1)), definitions..., factor.args...,
            :(eachrow(hcat(y1, y2)) .~
                MvNormalCholesky.(eachrow(hcat($(means...))), Ref(L)))),
            (:y1, :y2, :x); conditioned = (:y1, :y2, :x))
        bound = bind_data(plan, cols)
        built = build_kernel(bound)
        u = [0.5, -0.25, 0.1, 0.3, -0.1, 0.7]
        nt = constrain(built.layout, u)
        @test only(plan.responses).family === MvNormalCholeskyFam
        _check_gradient(built.spec, bound, u)
        return _query(built.spec, bound, :likelihood, u), nt
    end
    function oracle(nt, m1, m2)
        L = Diagonal(Vector(nt.L_scales)) * Matrix(nt.L_L_corr)
        return sum(logpdf(MvNormal([m1(i), m2(i)], L * L'),
            [cols[:y1][i], cols[:y2][i]]) for i in eachindex(cols[:x]))
    end
    # One row of numbers is the mean of every outcome row.
    value, nt = likelihood(:a1, :(2 * a2))
    @test value ≈ oracle(nt, _ -> nt.a1, _ -> 2 * nt.a2)
    # A filled column beside a varying column, inline and as a definition.
    varying(nt) = i -> nt.a2 + nt.b2 * cols[:x][i]
    value, nt = likelihood(:(fill(a1, length(x))), :(a2 .+ b2 .* x))
    @test value ≈ oracle(nt, _ -> nt.a1, varying(nt))
    value, nt = likelihood(:mu1, :mu2; definitions = (
        :(mu1 = fill(a1, length(x))), :(mu2 = a2 .+ b2 .* x)))
    @test value ≈ oracle(nt, _ -> nt.a1, varying(nt))
    # A filled column of another length fails as `hcat` does.
    short = bind_data(lower_rkppl(Expr(:block, :(a1 ~ Normal(0, 1)),
        :(a2 ~ Normal(0, 1)), :(b2 ~ Normal(0, 1)), :(mu1 = fill(a1, 3)),
        :(mu2 = a2 .+ b2 .* x), factor.args...,
        :(eachrow(hcat(y1, y2)) .~
            MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x)), cols)
    short_built = build_kernel(short)
    # refused: columns of 3 and 4 values (Julia DimensionMismatch)
    @test_throws DimensionMismatch _query(short_built.spec, short, :likelihood,
        [0.5, -0.25, 0.1, 0.3, -0.1, 0.7])
end

@testset "a docstring before joint rows documents each outcome column" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        L_scales[1:2] .~ Exponential.(1)
        L_L_corr ~ LKJCholesky(2, 2)
        L = L_scales .* L_L_corr
        "Correlated outcomes."
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(a, a)), Ref(L))
    end
    documented = Dict(d.path => d.markdown for d in rkppl_documentation(model))
    @test occursin("Correlated outcomes.", documented[(:y1,)])
    @test occursin("Correlated outcomes.", documented[(:y2,)])
    plan = model() | (; y1 = [0.2, 0.4], y2 = [0.1, -0.3])
    @test only(plan.responses).family === MvNormalCholeskyFam
end

# Model code states the rows it draws. RKPPL once also read a vector of
# outcome columns under an undotted law as one joint draw per row; in Julia
# `[mu1, mu2]` is a vector of columns, which `MvNormalCholesky` does not
# accept. That spelling is refused. Requirement: the user direction
# `julian-model-syntax` (the explicit Julia spelling "becomes the only way"),
# `Portfolio:vortest/decisions/2026-11-21T14-32-22-844-0jqnomb`.
@testset "a vector of outcome columns is refused" begin
    F2 = quote
        L_scales[1:2] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(2, 2.0)
        L = L_scales .* L_L_corr
    end
    names = (:y1, :y2, :x)
    refusal(statement; kwargs...) = try
        lower_rkppl(_corr_surface(F2.args..., statement), names; kwargs...)
        nothing
    catch e
        e
    end
    former = :([y1, y2] ~ MvNormalCholesky([mu1, mu2], L))
    # refused: the former joint statement, with its own rows in the message
    e = refusal(former; conditioned = names)
    @test e isa SurfaceLoweringError
    @test occursin("`[y1, y2] ~ MvNormalCholesky([mu1, mu2], L)`: a vector " *
        "literal left of `~` is not a sampling target", e.message)
    @test occursin("`eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(" *
        "eachrow(hcat(mu1, mu2)), Ref(L))`", e.message)
    # refused: the same statement over names that are bound but not conditioned
    e = refusal(former)
    @test e isa SurfaceLoweringError
    @test occursin("is not a sampling target", e.message)
    # refused: every other statement with a vector target
    for statement in (:([y1, y2] .~ MvNormalCholesky([mu1, mu2], L)),
            :([y1, y2] ~ Normal([mu1, mu2], L)),
            :([y1, y2] ~ MvNormalCholesky([mu1], L)),
            :([y1] ~ MvNormalCholesky([mu1], L)),
            :([] ~ MvNormalCholesky([], L)))
        e = refusal(statement; conditioned = names)
        @test e isa SurfaceLoweringError
        @test occursin("is not a sampling target", e.message)
    end
    # refused: a model call that supplies the outcome values
    model = RKPPLModel(_corr_surface(F2.args..., former), @__MODULE__)
    e = try
        model() | (; y1 = [0.5, -0.2], y2 = [0.1, 0.4], x = [0.5, -1.0])
        nothing
    catch e
        e
    end
    @test e isa SurfaceLoweringError
    @test occursin("is not a sampling target", e.message)
    # refused: a merge override in the former spelling
    rows = RKPPLModel(_corr_surface(F2.args..., :(eachrow(hcat(y1, y2)) .~
        MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))), @__MODULE__)
    e = try
        merge(rows, former)
        nothing
    catch e
        e
    end
    @test e isa SurfaceLoweringError
    @test occursin("is not a sampling target", e.message)
end

# Warm bytes of one gradient call, behind a function barrier so that the
# sampler's type is known where it is called.
function _corr_gradient_bytes(q, g, u)
    sampler_value_and_gradient!(q, g, u)
    @allocated sampler_value_and_gradient!(q, g, u)
end

# The constrained LKJ factor, its log diagonal and the dynamic-K triangular
# inverse are built from reusable buffers (`_ppl_lkj_lower`,
# `_ppl_lkj_logdiagonal`, `_ppl_mvn_cholesky_inv_*`). The default
# non-allocating sampler keeps one buffer for each, so its native Reverse
# gradient allocates nothing at any point, for any K, using one model and one
# generated program with K bound as data.
@testset "correlated sampler gradient reuses the LKJ factor's storage" begin
    corr_model = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        b[1:K] .~ Normal.(0, 1)
        M = a' .+ x .* b'
        L_scales[1:K] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(K, 2.0)
        L = L_scales .* L_L_corr
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L))
    end
    function corr_plan(K)
        x = [0.5, -1.0, 1.5, 0.0, 0.3]
        Y = [0.1k * sin(i + k) for i in 1:5, k in 1:K]
        plan = lower_rkppl(corr_model.ast, (:x, :K, :Y);
            conditioned = (:Y,), mod = @__MODULE__)
        return plan, Dict{Symbol,Any}(:x => x, :K => K, :Y => Y)
    end
    programs = Dict{Int,Any}()
    for K in (2, 3)
        plan, data = corr_plan(K)
        bound = bind_data(plan, data)
        @test only(bound.responses).family === MvNormalCholeskyFam
        @test only(bound.responses).joint_outcomes === :matrix_means
        built = build_kernel(bound)
        programs[K] = Base.remove_linenums!(deepcopy(built.program))
        u = [0.1sin(i) for i in 1:built.layout.total]
        v = [0.2cos(i) for i in 1:built.layout.total]
        # Independent Distributions.MvNormal oracle agreement + pointwise parity.
        nt = constrain(built.layout, u)
        L = Diagonal(Vector(nt.L_scales)) * Matrix(nt.L_L_corr)
        Σ = L * L'
        M = Vector(nt.a)' .+ data[:x] .* Vector(nt.b)'
        Y = data[:Y]
        ll_oracle = sum(logpdf(MvNormal(M[i, :], Σ), Y[i, :]) for i in 1:size(Y, 1))
        @test _query(built.spec, bound, :likelihood, u) ≈ ll_oracle
        pw = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        @test sum(pw.Y) ≈ ll_oracle
        q = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        ordinary = prepare_sampler(built, bound, u; backend = _GEN_BACKEND,
            nonallocating = false)
        g, reference = similar(u), similar(u)
        for point in (u, v, u)
            value, _ = sampler_value_and_gradient!(q, g, point)
            oracle, _ = sampler_value_and_gradient!(ordinary, reference, point)
            @test value ≈ oracle
            @test g ≈ reference
        end
        if VERSION < v"1.12"
            @test _corr_gradient_bytes(q, g, v) == 0
            @test _corr_gradient_bytes(q, g, u) == 0
        else
            # On Julia 1.12+ with registered Enzyme 0.13.221, active LKJ/2D
            # fill buffers carry small O(1) Tuple{@NamedTuple{var"1"}} tape
            # tuples (independent of n, like existing latent-slice MvNormal).
            b_v = _corr_gradient_bytes(q, g, v)
            b_u = _corr_gradient_bytes(q, g, u)
            @test b_v == b_u
            @test b_u <= 512
            x50 = collect(range(-1.0, 1.0; length = 50))
            Y50 = [0.1k * sin(i + k) for i in 1:50, k in 1:K]
            bound50 = bind_data(plan, Dict{Symbol,Any}(:x => x50, :K => K, :Y => Y50))
            built50 = build_kernel(bound50)
            q50 = prepare_sampler(built50, bound50, u; backend = _GEN_BACKEND)
            @test _corr_gradient_bytes(q50, g, u) == b_u
        end
    end
    @test programs[2] == programs[3]
end

@testset "correlated factor spellings, outcome shapes, and K as data" begin
    cols = _corr_data2()
    Y2 = hcat(cols[:y1], cols[:y2])
    u = [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7]
    base_bound = bind_data(_corr_plan2(), cols)
    base_built = build_kernel(base_bound)
    base_q = prepare_sampler(base_built, base_bound, u; backend = _GEN_BACKEND)
    base_g = similar(u)
    base_val, _ = sampler_value_and_gradient!(base_q, base_g, u)

    # All row-scaled R8 siblings take MvNormalCholeskyFam with identical value,
    # identical gradient, and zero gradient bytes.
    siblings = (
        ("Diagonal(sd) * C", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = Diagonal(L_scales) * L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("LinearAlgebra.Diagonal(sd) * C", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = LinearAlgebra.Diagonal(L_scales) * L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("diagm(sd) * C", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = diagm(L_scales) * L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("C .* sd (reversed elementwise)", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = L_L_corr .* L_scales
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("alias chain + LowerTriangular", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            D = Diagonal(L_scales)
            L1 = LowerTriangular(D * L_L_corr)
            L = L1
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("inline Ref(sd .* C)", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)),
                Ref(L_scales .* L_L_corr))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("inline Base.Ref(Diagonal(sd) * C)", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)),
                Base.Ref(Diagonal(L_scales) * L_L_corr))
        end, (:y1, :y2, :x), (:y1, :y2, :x), cols, nothing),
        ("K as data with hcat outcomes", quote
            L_scales[1:K] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(K, 2.0)
            L = L_scales .* L_L_corr
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:y1, :y2, :x, :K), (:y1, :y2, :x),
            Dict{Symbol,Any}(:y1 => cols[:y1], :y2 => cols[:y2], :x => cols[:x], :K => 2),
            nothing),
        ("eachrow(Y) matrix outcome", quote
            L_scales[1:2] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(2, 2.0)
            L = L_scales .* L_L_corr
            eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, (:Y, :x), (:Y, :x), Dict{Symbol,Any}(:Y => Y2, :x => cols[:x]), :matrix),
        ("eachrow(Y) + Diagonal + K as data + inline Ref", quote
            L_scales[1:K] .~ Exponential.(1.0)
            L_L_corr ~ LKJCholesky(K, 2.0)
            eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)),
                Ref(Diagonal(L_scales) * L_L_corr))
        end, (:Y, :x, :K), (:Y, :x),
            Dict{Symbol,Any}(:Y => Y2, :x => cols[:x], :K => 2), :matrix),
    )
    for (label, extra, names, cond, data, expected_kind) in siblings
        plan = lower_rkppl(_corr_surface(extra.args...), names;
            conditioned = cond, mod = @__MODULE__)
        bound = bind_data(plan, data)
        r = only(bound.responses)
        @test r.family === MvNormalCholeskyFam
        @test r.joint_outcomes === expected_kind
        built = build_kernel(bound)
        q = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        g = similar(u)
        val, _ = sampler_value_and_gradient!(q, g, u)
        @test val ≈ base_val
        @test g ≈ base_g
        @test _corr_gradient_bytes(q, g, u) == 0
    end

    # Column-scaled (`C * Diagonal(sd)` and `C .* sd'`) computes L[i,j] = C[i,j] * sd[j]
    # (distinct from row-scaled `Diagonal(sd) * C`) and never silently swaps them.
    for expr in (:(L = L_L_corr * Diagonal(L_scales)), :(L = L_L_corr .* L_scales'))
        plan = lower_rkppl(_corr_surface(
            :(L_scales[1:2] .~ Exponential.(1.0)),
            :(L_L_corr ~ LKJCholesky(2, 2.0)), expr,
            :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
            (:y1, :y2, :x); conditioned = (:y1, :y2, :x), mod = @__MODULE__)
        bound = bind_data(plan, cols)
        r = only(bound.responses)
        @test r.family === MvNormalCholeskyFam
        @test r.factor_kind === :col_scale
        built = build_kernel(bound)
        nt = constrain(built.layout, u)
        L_col = Matrix(nt.L_L_corr) * Diagonal(Vector(nt.L_scales))
        m1 = nt.a1 .+ nt.b1 .* cols[:x]
        m2 = nt.a2 .+ nt.b2 .* cols[:x]
        ll_col = sum(logpdf(MvNormal([m1[i], m2[i]], L_col * L_col'),
            [cols[:y1][i], cols[:y2][i]]) for i in eachindex(cols[:x]))
        @test _query(built.spec, bound, :likelihood, u) ≈ ll_col
        @test !(ll_col ≈ _corr_oracle2(nt, cols)[1])
        _check_gradient(built.spec, bound, u)
        q = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        @test _corr_gradient_bytes(q, similar(u), u) == 0
    end

    # Scalar-scaled (`s * C`) and unit-scale (`Ref(C)`) lower structurally too.
    p_sc = lower_rkppl(_corr_surface(
        :(s ~ Exponential(1.0)), :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(s * L_L_corr)))),
        (:Y, :x); conditioned = (:Y, :x), mod = @__MODULE__)
    b_sc = bind_data(p_sc, Dict{Symbol,Any}(:Y => Y2, :x => cols[:x]))
    @test only(b_sc.responses).family === MvNormalCholeskyFam
    @test only(b_sc.responses).factor_kind === :scalar_scale
    blt_sc = build_kernel(b_sc)
    u_sc = [0.5, -0.25, 0.1, 0.2, 0.3, 0.7]
    nt_sc = constrain(blt_sc.layout, u_sc)
    L_sc = nt_sc.s * Matrix(nt_sc.L_L_corr)
    @test _query(blt_sc.spec, b_sc, :likelihood, u_sc) ≈ sum(
        logpdf(MvNormal([nt_sc.a1 + nt_sc.b1 * cols[:x][i], nt_sc.a2 + nt_sc.b2 * cols[:x][i]],
            L_sc * L_sc'), [cols[:y1][i], cols[:y2][i]]) for i in eachindex(cols[:x]))
    _check_gradient(blt_sc.spec, b_sc, u_sc)

    p_unit = lower_rkppl(_corr_surface(
        :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L_L_corr)))),
        (:Y, :x); conditioned = (:Y, :x), mod = @__MODULE__)
    b_unit = bind_data(p_unit, Dict{Symbol,Any}(:Y => Y2, :x => cols[:x]))
    @test only(b_unit.responses).family === MvNormalCholeskyFam
    @test only(b_unit.responses).factor_kind === :unit
    blt_unit = build_kernel(b_unit)
    u_unit = [0.5, -0.25, 0.1, 0.2, 0.7]
    nt_unit = constrain(blt_unit.layout, u_unit)
    L_u = Matrix(nt_unit.L_L_corr)
    @test _query(blt_unit.spec, b_unit, :likelihood, u_unit) ≈ sum(
        logpdf(MvNormal([nt_unit.a1 + nt_unit.b1 * cols[:x][i], nt_unit.a2 + nt_unit.b2 * cols[:x][i]],
            L_u * L_u'), [cols[:y1][i], cols[:y2][i]]) for i in eachindex(cols[:x]))
    _check_gradient(blt_unit.spec, b_unit, u_unit)

    # Matrix outcome with absent Y replays cleanly, and empty 0×K matrix gives 0.0.
    m_mat = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        b[1:K] .~ Normal.(0, 1)
        L_scales[1:K] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(K, 2.0)
        eachrow(Y) .~ MvNormalCholesky.(eachrow(a' .+ x .* b'), Ref(Diagonal(L_scales) * L_L_corr))
    end
    design_abs = m_mat(; x = cols[:x], K = 2)
    @test ReactiveKernelsPPL._absent_observations(ReactiveKernelsPPL._bound_plan(design_abs)) == [:Y]
    p_full = m_mat(; x = cols[:x], K = 2) | (; Y = Y2)
    @test Base.remove_linenums!(deepcopy(build_kernel(design_abs).program)) ==
          Base.remove_linenums!(deepcopy(build_kernel(p_full).program))
    p_empty = m_mat(; x = Float64[], K = 2) | (; Y = zeros(0, 2))
    blt_empty = build_kernel(p_empty)
    @test _query(blt_empty.spec, p_empty, :likelihood, fill(0.1, blt_empty.layout.total)) == 0.0

    # Matrix-mean with single-row (1×K) broadcast M works.
    m_row1 = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        M = reshape(a, 1, K)
        L_scales[1:K] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(K, 2.0)
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L_scales .* L_L_corr))
    end
    p_row1 = m_row1(; K = 2) | (; Y = Y2)
    @test only(p_row1.responses).family === MvNormalCholeskyFam
    blt_row1 = build_kernel(p_row1)
    u_r1 = [0.2, -0.3, 0.1, -0.2, 0.4]
    nt_r1 = constrain(blt_row1.layout, u_r1)
    L_r1 = Diagonal(Vector(nt_r1.L_scales)) * Matrix(nt_r1.L_L_corr)
    @test _query(blt_row1.spec, p_row1, :likelihood, u_r1) ≈
        sum(logpdf(MvNormal(Vector(nt_r1.a), L_r1 * L_r1'), Y2[i, :]) for i in 1:size(Y2, 1))
    _check_gradient(blt_row1.spec, p_row1, u_r1)

    # JAX source translates all structural modes cleanly.
    for (p_jax, b_jax) in (
            (p_full, build_kernel(p_full)),
            (bind_data(lower_rkppl(_corr_surface(
                :(L_scales[1:K] .~ Exponential.(1.0)),
                :(L_L_corr ~ LKJCholesky(K, 2.0)),
                :(eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)),
                    Ref(Diagonal(L_scales) * L_L_corr)))),
                (:Y, :x, :K); conditioned = (:Y, :x), mod = @__MODULE__),
                Dict{Symbol,Any}(:Y => Y2, :x => cols[:x], :K => 2)), nothing))
        blt = b_jax === nothing ? build_kernel(p_jax) : b_jax
        src = jax_source(blt, p_jax)
        @test !isempty(src.text)
    end
end

@testset "correlated width mismatches and non-proven factors fail closed or keep general density" begin
    cols = _corr_data2()
    Y2 = hcat(cols[:y1], cols[:y2])
    Y3 = hcat(cols[:y1], cols[:y2], cols[:x])

    # Refused at bind: data-sized K != outcome column count.
    p_k = lower_rkppl(_corr_surface(
        :(L_scales[1:K] .~ Exponential.(1.0)),
        :(L_L_corr ~ LKJCholesky(K, 2.0)),
        :(L = L_scales .* L_L_corr),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x, :K); conditioned = (:y1, :y2, :x), mod = @__MODULE__)
    @test_throws ContractValidationError bind_data(p_k,
        Dict{Symbol,Any}(:y1 => cols[:y1], :y2 => cols[:y2], :x => cols[:x], :K => 3))

    # Refused at bind: matrix outcome column count != mean column count.
    p_ym = lower_rkppl(_corr_surface(
        :(L_scales[1:2] .~ Exponential.(1.0)),
        :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(L = L_scales .* L_L_corr),
        :(eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:Y, :x); conditioned = (:Y, :x), mod = @__MODULE__)
    @test_throws ContractValidationError bind_data(p_ym,
        Dict{Symbol,Any}(:Y => Y3, :x => cols[:x]))
    # Refused at bind: 1D vector bound to matrix outcome.
    @test_throws ContractValidationError bind_data(p_ym,
        Dict{Symbol,Any}(:Y => cols[:y1], :x => cols[:x]))
    # Refused at bind: missing component inside matrix outcome.
    Y_miss = Matrix{Union{Float64,Missing}}(Y2)
    Y_miss[1, 2] = missing
    @test_throws ContractValidationError bind_data(p_ym,
        Dict{Symbol,Any}(:Y => Y_miss, :x => cols[:x]))

    # Refused at bind: matrix-mean K disagrees with Y width.
    m_dyn = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        M = a' .+ zero.(x) .* a'
        L_scales[1:K] .~ Exponential.(1.0)
        L_L_corr ~ LKJCholesky(K, 2.0)
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L_scales .* L_L_corr))
    end
    @test_throws ContractValidationError (m_dyn(; x = cols[:x], K = 3) | (; Y = Y2))

    # Refused at lowering: upper LKJCholesky is not lower-triangular.
    @test_throws ContractValidationError lower_rkppl(_corr_surface(
        :(L_scales[1:2] .~ Exponential.(1.0)),
        :(L_L_corr ~ LKJCholesky(2, 2.0, 'U')),
        :(L = L_scales .* L_L_corr),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x), mod = @__MODULE__)

    # Non-proven factor (`L_L_corr' .* L_scales`, upper triangular) stays on general
    # density and is refused at runtime with ArgumentError (never silently lower).
    p_upper = lower_rkppl(_corr_surface(
        :(L_scales[1:2] .~ Exponential.(1.0)),
        :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(L = L_L_corr' .* L_scales),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x), mod = @__MODULE__)
    @test isempty(p_upper.responses)
    b_upper = bind_data(p_upper, cols)
    blt_upper = build_kernel(b_upper)
    @test_throws ArgumentError _query(blt_upper.spec, b_upper, :likelihood,
        [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7])

    # Derived scales (`exp.(raw_sd) .* C`) are not declared positive scales, so they
    # keep the general density and evaluate accurately.
    p_der = lower_rkppl(_corr_surface(
        :(raw_sd[1:2] .~ Normal.(0.0, 1.0)),
        :(sd = exp.(raw_sd)),
        :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(L = sd .* L_L_corr),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x), mod = @__MODULE__)
    @test isempty(p_der.responses)
    b_der = bind_data(p_der, cols)
    blt_der = build_kernel(b_der)
    u_der = [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7]
    @test _query(blt_der.spec, b_der, :likelihood, u_der) ≈
        _corr_oracle2(constrain(build_kernel(bind_data(_corr_plan2(), cols)).layout, u_der), cols)[1]

    # A module-local shadowed `Diagonal` that returns an upper-triangular matrix
    # is NOT mistaken for `LinearAlgebra.Diagonal` — keeps general density and fails closed.
    shadow_mod = Module()
    Core.eval(shadow_mod, :(Diagonal(v) = [v[1] 0.5; 0.0 v[2]]))
    p_shad = lower_rkppl(_corr_surface(
        :(L_scales[1:2] .~ Exponential.(1.0)),
        :(L_L_corr ~ LKJCholesky(2, 2.0)),
        :(L = Diagonal(L_scales) * L_L_corr),
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L)))),
        (:y1, :y2, :x); conditioned = (:y1, :y2, :x), mod = shadow_mod)
    @test isempty(p_shad.responses)
    b_shad = bind_data(p_shad, cols)
    blt_shad = build_kernel(b_shad)
    @test_throws ArgumentError _query(blt_shad.spec, b_shad, :likelihood,
        [0.5, -0.25, 0.1, 0.2, 0.3, -0.1, 0.7])
end
