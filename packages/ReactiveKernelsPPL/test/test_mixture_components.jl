module MixtureComponentTests
using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
# Distributions.jl is only the oracle here. The module binds no unqualified
# family constructor: a component's `Gamma` or `Exponential` is RKPPL's own.
import Distributions as D
import DifferentiationInterface as DI
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "type_stability_audit.jl"))

struct ShiftedLaw end
struct KeywordLaw end
function ReactiveKernelsPPL.sampling_distribution_graph(::Type{ShiftedLaw}, args::Tuple)
    # A fresh local graph tests replay without a global graph registry. Its
    # four arguments intentionally differ from the neighboring two-arg laws.
    @kernel shifted(value, mu, logscale, shift, extra) = begin
        scale = sqrt(exp(2logscale) + extra^2)
        center = mu + sin(shift)
        return normal(center, scale).logpdf(value)
    end
    shifted
end
@kernel keyword_score(value, mu; scale=1.0) = begin
    return normal(mu, scale).logpdf(value)
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{KeywordLaw}, args::Tuple) = keyword_score

# Diagnostic instrumentation of one graph recipe, used only by value checks.
const NORMALIZERS = Ref(0)
counted_normalizer(s) = (NORMALIZERS[] += 1; s + log(2pi)/2)
struct CountedLaw end
@kernel counted_score(value, mu, logscale) = begin
    normalizer = counted_normalizer(logscale)
    z = (value-mu)*exp(-logscale)
    return -normalizer-z^2/2
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{CountedLaw}, args::Tuple) = counted_score

observations(n) = (; x = [0.2sin(i) for i in 1:n], y = [0.4cos(i) for i in 1:n])

# The second component of each fixture kind and its oracle law at `(mu, s)`.
# Unqualified constructors are RKPPL families, with Distributions.jl's
# parameterization and defaults; a positive-support family has density zero
# at the negative observations, where the Normal component carries them.
const FAMILIES = Dict(
    :builtin => (:(Cauchy.(mu, exp(s))), (mu, s) -> D.Cauchy(mu, exp(s))),
    :student => (:(D.TDist.(exp(s))), (mu, s) -> D.TDist(exp(s))),
    :tdist => (:(TDist.(exp(s))), (mu, s) -> D.TDist(exp(s))),
    :studentt => (:(StudentT.(exp(s), mu, 0.5)), (mu, s) -> mu + 0.5 * D.TDist(exp(s))),
    :gamma => (:(Gamma.(exp(s), 1.5)), (mu, s) -> D.Gamma(exp(s), 1.5)),
    :gamma_default => (:(Gamma.(exp(s))), (mu, s) -> D.Gamma(exp(s))),
    :exponential => (:(Exponential.(exp(s))), (mu, s) -> D.Exponential(exp(s))),
    :lognormal => (:(LogNormal.(mu, exp(s))), (mu, s) -> D.LogNormal(mu, exp(s))),
    :beta => (:(Beta.(exp(s), 2.0)), (mu, s) -> D.Beta(exp(s), 2.0)),
    :beta_default => (:(Beta.(exp(s))), (mu, s) -> D.Beta(exp(s))),
    :inverse_gamma => (:(InverseGamma.(exp(s), 0.5)), (mu, s) -> D.InverseGamma(exp(s), 0.5)),
    :weibull => (:(Weibull.(exp(s), 0.8)), (mu, s) -> D.Weibull(exp(s), 0.8)),
    :laplace => (:(Laplace.(mu, exp(s))), (mu, s) -> D.Laplace(mu, exp(s))),
    :logistic => (:(Logistic.(mu, exp(s))), (mu, s) -> D.Logistic(mu, exp(s))),
    :uniform => (:(Uniform.(-0.5, exp(s))), (mu, s) -> D.Uniform(-0.5, exp(s))),
)

function fixture(n; kind=:builtin, shared=false, weights=[0.8,0.2], scale=0.7,
        rowweights=false, sharedweights=:none)
    (; x, y) = observations(n)
    data = rowweights || sharedweights === :parameter ? (;x,y,scale) : (;x,y,scale,weights)
    weight_expression = rowweights ?
        :(vcat.(1 .- logistic.(b .+ x), logistic.(b .+ x))) :
        sharedweights === :parameter ? :(Ref([1-logistic(b), logistic(b)])) :
        sharedweights === :data ? :(Ref(weights ./ sum(weights))) : :(Ref(weights))
    location = shared ? :a : :(a .+ b .* curved)
    other = kind === :custom ? :(ShiftedLaw.(mu, s, b, 0.3)) :
        kind === :keyword ? :(KeywordLaw.(mu; scale=exp(s))) : first(FAMILIES[kind])
    ast = quote
        a ~ Normal(0,1)
        b ~ Normal(0,1)
        s ~ Normal(0,1)
        curved = sin.(x)
        mu = $location
        y .~ MixtureModel.(vcat.(Normal.(mu, scale), $other), $weight_expression)
    end
    plan = lower_rkppl(ast,data;mod=@__MODULE__,conditioned=(:y,))
    bound = bind_data(plan,data)
    built = build_kernel(bound)
    (;data,plan,bound,built,u=[0.2,-0.3,-0.1],kind,shared,rowweights,sharedweights)
end
function oracle(fx,u)
    a,b,s = u
    points = map(eachindex(fx.data.y)) do i
        mu = fx.shared ? a : a+b*sin(fx.data.x[i])
        law = fx.kind === :custom ? D.Normal(mu+sin(b),sqrt(exp(2s)+0.3^2)) :
            fx.kind === :keyword ? D.Normal(mu,exp(s)) : last(FAMILIES[fx.kind])(mu,s)
        # An independent probability sum suffices for these moderate toy values.
        w = fx.rowweights ? inv(1+exp(-b-fx.data.x[i])) :
            fx.sharedweights === :parameter ? inv(1+exp(-b)) :
            fx.sharedweights === :data ? fx.data.weights[2]/sum(fx.data.weights) :
            fx.data.weights[2]
        first_weight = fx.rowweights || fx.sharedweights !== :none ? 1-w : fx.data.weights[1]
        log(first_weight*D.pdf(D.Normal(mu,fx.data.scale),fx.data.y[i]) +
            w*density(law,fx.data.y[i]))
    end
    prior = sum(D.logpdf(D.Normal(),v) for v in u)
    (;points,prior,total=prior+sum(points;init=0.0))
end
# The oracle's density, zero off the support: Distributions.jl's
# `pdf(InverseGamma(...), x)` throws a DomainError at a negative `x`.
density(law,y) = D.insupport(law,y) ? D.pdf(law,y) : 0.0
function finite_gradient(f,u)
    map(eachindex(u)) do i
        p,m = copy(u),copy(u)
        p[i]+=1e-5; m[i]-=1e-5
        (f(p)-f(m))/2e-5
    end
end
query(fx,cut) = prepare_query(fx.built,fx.bound,cut)
recipe_count(spec::KernelSpec) = recipe_count(spec.graph)
recipe_count(graph) = sum(graph.recipes;init=0) do recipe
    1 + (recipe_kind(recipe) === :plate ? recipe_count(plate_body(recipe)) : 0)
end
function check(fx; reverse=false)
    saved = deepcopy((fx.data,fx.u))
    sampler,pointwise,prior = query(fx,:sampler),query(fx,:pointwise),query(fx,:prior)
    source = string(Base.remove_linenums!(deepcopy(kernel_expr(fx.bound,fx.built.layout))))
    replayed = ReactiveKernelsPPL._eval_kernel_def(Meta.parse(source))
    replay = prepare_query((;spec=replayed,layout=fx.built.layout),fx.bound,:sampler)
    native_source = string(Base.remove_linenums!(deepcopy(code_expr(sampler))))
    native_replay = Core.eval(@__MODULE__,code_expr(sampler))
    @test !occursin("sampling_logdensity",source)
    @test !occursin("MixtureModel",string(code_expr(sampler)))
    @test !occursin("sampling_logdensity",string(code_expr(sampler)))
    if fx.kind === :builtin
        @test !occursin("sin(",native_source) # data-only curved column is bound once
    end
    for shift in (0.0,0.09)
        u = fx.u .+ shift
        expected = oracle(fx,u)
        @test Base.invokelatest(sampler,u) ≈ expected.total rtol=2e-12
        @test Base.invokelatest(replay,u) ≈ expected.total rtol=2e-12
        @test Base.invokelatest(native_replay,sampler.constants,sampler.callables,u) ≈ expected.total rtol=2e-12
        @test Base.invokelatest(pointwise,u).y ≈ expected.points rtol=2e-12
        @test Base.invokelatest(prior,u) ≈ expected.prior rtol=2e-12
    end
    if reverse
        prepared = prepare_sampler(fx.built,fx.bound,fx.u;
            backend=DI.AutoEnzyme(;mode=Enzyme.Reverse))
        @test isempty(TypeStabilityAudit.findings(prepared.kernel, (Vector{Float64},)))
        @test isempty(TypeStabilityAudit.ad_call_findings(prepared.ad, fx.u))
        for shift in (0.0,0.09)
            u = fx.u .+ shift
            value,gradient = sampler_value_and_gradient!(prepared,similar(u),u)
            @test value ≈ oracle(fx,u).total
            @test gradient ≈ finite_gradient(v->oracle(fx,v).total,u) atol=2e-8 rtol=2e-7
        end
    end
    @test (fx.data,fx.u) == saved
    fx
end

@testset "heterogeneous mixtures reuse a graph across empty observation domains" begin
    for kind in (:builtin, :student, :custom, :keyword), shared in (false, true)
        for initial in (0, 3)
            original = fixture(initial; kind, shared)
            for n in (0, 1, 7)
                changed = merge(original.data, observations(n))
                rebound = bind_data(original.plan, changed)
                check(merge(original, (; data = changed, bound = rebound)); reverse = true)
            end
        end
    end
end

@testset "native heterogeneous component graphs" begin
    @test Base.get_extension(ReactiveKernels,:ReactiveKernelsEnzymeExt) !== nothing
    @test Base.get_extension(ReactiveKernelsPPL,:ReactiveKernelsPPLDistributionsExt) !== nothing
    for kind in (:builtin,:student,:custom,:keyword,:gamma), shared in (false,true)
        for n in (0,1,5)
            check(fixture(n;kind,shared);reverse=n==5)
        end
    end
    for weights in ([0.0,1.0],[1.0,0.0])
        check(fixture(3;kind=:custom,weights);reverse=true)
    end
    for kind in (:builtin,:custom)
        check(fixture(5;kind,rowweights=true);reverse=true)
        check(fixture(5;kind,sharedweights=:parameter);reverse=true)
        fx = check(fixture(5;kind,sharedweights=:data,weights=[2.0,3.0]);reverse=true)
        changed = merge(fx.data,(;weights=[4.0,1.0]))
        rebound = bind_data(fx.plan,changed)
        check(merge(fx,(;data=changed,bound=rebound,built=build_kernel(rebound))))
        for weights in ([1.0], [1.0,2.0,3.0], [0.0,0.0], [2.0,-1.0])
            @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(
                fx.plan,merge(fx.data,(;weights)))
        end
    end
    small,large = fixture(3;kind=:custom),fixture(19;kind=:custom)
    @test recipe_count(small.built.spec) == recipe_count(large.built.spec)
    check(large)
    changed = merge(small.data,(;x=small.data.x .+ 0.4,y=small.data.y .- 0.2,
        scale=0.9,weights=[0.3,0.7]))
    rebound = bind_data(small.plan,changed)
    check(merge(small,(;data=changed,bound=rebound,built=build_kernel(rebound)));
        reverse=true)
    invalid = fixture(3;scale=-0.1)
    @test Base.invokelatest(query(invalid,:likelihood),invalid.u) == -Inf
end

@testset "unqualified continuous families are RKPPL components" begin
    # No binding in this module supplies them: lowering never resolves them.
    for name in (:Normal, :Cauchy, :StudentT, :TDist, :Gamma, :Exponential, :LogNormal,
            :Beta, :InverseGamma, :Weibull, :Laplace, :Logistic, :Uniform)
        @test !isdefined(@__MODULE__, name)
    end
    for kind in (:tdist, :studentt, :gamma_default, :exponential, :lognormal, :beta,
            :beta_default, :inverse_gamma, :weibull, :laplace, :logistic, :uniform)
        check(fixture(5; kind); reverse=true)
    end
    for kind in (:exponential, :beta)
        check(fixture(0; kind))
        check(fixture(5; kind, shared=true))
        check(fixture(5; kind, rowweights=true); reverse=true)
        small, large = fixture(3; kind), fixture(19; kind)
        @test recipe_count(small.built.spec) == recipe_count(large.built.spec)
    end
    # A shape or scale outside its domain makes the observation impossible,
    # as for the Normal component's scale above.
    data = (; y = [0.2, -0.3, 0.5])
    mixture(theta) = begin
        observed = merge(data, (; theta))
        bound = bind_data(lower_rkppl(quote
            mu ~ Normal(0, 1)
            y .~ MixtureModel.(vcat.(Normal.(mu, 1.0), Gamma.(2.0, theta)), Ref([0.5, 0.5]))
        end, observed; mod=@__MODULE__, conditioned=(:y,)), observed)
        Base.invokelatest(prepare_query(build_kernel(bound), bound, :likelihood), [0.1])
    end
    @test mixture(-1.0) == -Inf
    @test mixture(0.0) == -Inf
    @test mixture(1.5) ≈ sum(y -> log(0.5D.pdf(D.Normal(0.1, 1), y) +
        0.5density(D.Gamma(2.0, 1.5), y)), data.y)
    @test_throws ReactiveKernelsPPL.SurfaceLoweringError lower_rkppl(quote
        mu ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(mu, 1.0), Gamma.(2.0, 1.0, 3.0)), Ref([0.5, 0.5]))
    end, data; mod=@__MODULE__, conditioned=(:y,))
end

# FlatPPL's dissimilar-mixture and signal-background-counting examples
# (flatppl/flatppl-examples, MIT), in a module that loads only RKPPL.
module FlatPPLShapes
using ReactiveKernelsPPL
const dissimilar = @rkppl begin
    p ~ Beta(2.0, 2.0)
    mu ~ Normal(0.0, 1.0)
    sigma_sq ~ InverseGamma(2.0, 2.0)
    shape ~ Gamma(2.0, 2.0)
    rate ~ Gamma(2.0, 2.0)
    y .~ MixtureModel.(vcat.(Normal.(mu, sqrt(sigma_sq)), Gamma.(shape, 1 / rate)), Ref([p, 1 - p]))
end
const counting = @rkppl begin
    S ~ Gamma(2.0, 2.0)
    lam ~ Gamma(2.0, 20.0)
    B[1:K] .~ Gamma.(2.0, 1.0)
    nu_B = exposure .* B
    nu_S = exposure .* S
    w = nu_S[dataset] ./ (nu_B[dataset] .+ nu_S[dataset])
    E .~ MixtureModel.(vcat.(Exponential.(lam), Normal.(peak_location, peak_scale)), vcat.(1 .- w, w))
end
end

@testset "FlatPPL's heterogeneous mixtures lower with RKPPL alone" begin
    @test !isdefined(FlatPPLShapes, :Gamma) && !isdefined(FlatPPLShapes, :Exponential)
    cases = (
        (FlatPPLShapes.dissimilar(), (; y = [7.23, 5.13, 1.20, -0.33, 0.23, 12.11]), v ->
            sum(y -> log(v.p * D.pdf(D.Normal(v.mu, sqrt(v.sigma_sq)), y) +
                (1 - v.p) * density(D.Gamma(v.shape, 1 / v.rate), y)), [7.23, 5.13, 1.20, -0.33, 0.23, 12.11])),
        (FlatPPLShapes.counting(; K = 2, exposure = [1.6, 0.7], dataset = [1, 1, 2, 2, 2],
                peak_location = 100.0, peak_scale = 2.0),
            (; E = [32.3, 99.1, 7.9, 101.8, 3.3]), v -> begin
                nu_B, nu_S = [1.6, 0.7] .* v.B, [1.6, 0.7] .* v.S
                w = nu_S[[1, 1, 2, 2, 2]] ./ (nu_B[[1, 1, 2, 2, 2]] .+ nu_S[[1, 1, 2, 2, 2]])
                sum(log.((1 .- w) .* D.pdf.(D.Exponential(v.lam), [32.3, 99.1, 7.9, 101.8, 3.3]) .+
                    w .* D.pdf.(D.Normal(100.0, 2.0), [32.3, 99.1, 7.9, 101.8, 3.3])))
            end),
    )
    for (model, observed, oracle) in cases
        bound = model | observed
        built = build_kernel(bound)
        likelihood = prepare_query(built, bound, :likelihood)
        sampler = prepare_sampler(built, bound, zeros(length(coordinate_names(built.layout)));
            backend=DI.AutoEnzyme(;mode=Enzyme.Reverse))
        for shift in (-0.2, 0.0, 0.3)
            u = collect(shift .+ 0.1 .* (1:length(coordinate_names(built.layout))))
            draws = restore_draws(built.layout, reshape(u, :, 1))
            values = map(x -> size(x, 1) == 1 ? x[1] : x[:, 1], draws)
            @test Base.invokelatest(likelihood, u) ≈ oracle(values) rtol=1e-12
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test gradient ≈ finite_gradient(v -> Base.invokelatest(sampler, v), u) atol=1e-6 rtol=1e-6
        end
    end
end

@testset "heterogeneous mixture evidence" begin
    data = (;y=[-0.3,0.2,0.8])
    bound = bind_data(lower_rkppl(quote
        mu ~ Normal(0,1)
        y .~ truncated.(MixtureModel.(vcat.(Normal.(mu,0.7),Cauchy.(mu,1.2)),
            Ref([0.8,0.2])), -1.0, 1.0)
    end,data;mod=@__MODULE__,conditioned=(:y,)),data)
    built = build_kernel(bound)
    prepared = prepare_sampler(built,bound,[0.15];backend=DI.AutoEnzyme(;mode=Enzyme.Reverse))
    function expected(u)
        normal,cauchy = D.Normal(u[1],0.7),D.Cauchy(u[1],1.2)
        mass = 0.8*(D.cdf(normal,1)-D.cdf(normal,-1))+
            0.2*(D.cdf(cauchy,1)-D.cdf(cauchy,-1))
        D.logpdf(D.Normal(),u[1])+sum(log(0.8*D.pdf(normal,y)+0.2*D.pdf(cauchy,y))-log(mass)
            for y in data.y)
    end
    for u in ([0.15],[-0.2])
        value,gradient = sampler_value_and_gradient!(prepared,similar(u),u)
        @test value ≈ expected(u)
        @test gradient ≈ finite_gradient(expected,u) atol=2e-8 rtol=2e-7
    end
end

@testset "component graph work follows its dependencies" begin
    for n in (3,11), scope in (:bound,:shared,:row)
        data = (;x=[0.1i for i in 1:n], y=[0.2sin(i) for i in 1:n])
        scale = scope === :bound ? 0.2 : scope === :shared ? :s : :(s .+ x)
        bound = bind_data(lower_rkppl(quote
            s ~ Normal(0,1)
            y .~ MixtureModel.(vcat.(Normal.(0.0,1.0),
                CountedLaw.(0.0,$scale)), Ref([0.0,1.0]))
        end,data;mod=@__MODULE__,conditioned=(:y,)),data)
        built = build_kernel(bound)
        prepared = prepare_query(built,bound,:sampler)
        for s in (0.3,-0.2,800.0)
            NORMALIZERS[] = 0
            value = Base.invokelatest(prepared,[s])
            @test isfinite(value)
            @test NORMALIZERS[] == (scope === :bound ? 0 : scope === :shared ? 1 : n)
            if s == 800 && scope !== :bound
                # The component consumes log-scale directly; no exp(800)
                # physical scale may be introduced by mixture lowering.
                expected = D.logpdf(D.Normal(),s)-n*(s+log(2pi)/2)-
                    (scope === :row ? sum(data.x) : 0.0)
                @test value ≈ expected
            end
        end
    end
end

# The literal weights above fold away. A computed probability vector that
# every row shares is checked once per evaluation, before the rows: a check
# that loops over a vector is never proved the same at every row, so inside
# the row it kept each component's shared work in the row loop.
@testset "computed shared probabilities keep component work shared" begin
    for n in (0,1,6), scope in (:shared,:row), form in (:inline,:named,:data,:three)
        data = (;x=[0.1i for i in 1:n], y=[0.2sin(i) for i in 1:n], mass=[3.0,7.0])
        scale = scope === :shared ? :s : :(s .+ x)
        weights = form === :inline ? :(Ref([1 .- w, w])) :
            form in (:named,:data) ? :(Ref(p)) : :(Ref([w/2, w/2, 1 .- w]))
        components = Any[:(Normal.(0.0,1.0)), :(CountedLaw.(0.0,$scale))]
        form === :three && push!(components, :(Normal.(1.0,2.0)))
        ast = quote
            s ~ Normal(0,1)
            t ~ Normal(0,1)
            w = logistic(t)
        end
        form === :named && push!(ast.args, :(p = [1 - w, w]))
        form === :data && push!(ast.args, :(p = mass ./ sum(mass)))
        push!(ast.args, :(y .~ MixtureModel.(vcat.($(components...)), $weights)))
        bound = bind_data(lower_rkppl(ast,data;mod=@__MODULE__,conditioned=(:y,)),data)
        built = build_kernel(bound)
        likelihood = prepare_query(built,bound,:likelihood)
        for (s,t) in ((0.3,-0.4),(-0.2,1.1))
            u = unconstrain(built.layout,(;s,t))
            w = inv(1+exp(-t))
            probabilities = form === :three ? [w/2,w/2,1-w] :
                form === :data ? data.mass ./ sum(data.mass) : [1-w,w]
            expected = sum(eachindex(data.y);init=0.0) do i
                laws = [D.Normal(0,1), D.Normal(0,exp(scope === :shared ? s : s+data.x[i])),
                    D.Normal(1,2)][eachindex(probabilities)]
                log(sum(probabilities .* D.pdf.(laws,data.y[i])))
            end
            NORMALIZERS[] = 0
            @test Base.invokelatest(likelihood,u) ≈ expected rtol=1e-12 atol=1e-12
            # Shared work runs once per evaluation; with no rows, at most once.
            calls = NORMALIZERS[]
            @test scope === :row ? calls == n : n == 0 ? calls <= 1 : calls == 1
        end
    end
    # Invalid probabilities still evaluate no component.
    data = (;y=[0.2sin(i) for i in 1:6])
    bound = bind_data(lower_rkppl(quote
        s ~ Normal(0,1)
        t ~ Normal(0,1)
        y .~ MixtureModel.(vcat.(Normal.(0.0,1.0),CountedLaw.(0.0,s)),Ref([t, 1 .- t]))
    end,data;mod=@__MODULE__,conditioned=(:y,)),data)
    built = build_kernel(bound)
    likelihood = prepare_query(built,bound,:likelihood)
    for (t,valid) in ((0.3,true),(1.5,false),(NaN,false))
        NORMALIZERS[] = 0
        value = Base.invokelatest(likelihood,unconstrain(built.layout,(;s=0.2,t)))
        @test valid ? isfinite(value) : value == -Inf
        @test NORMALIZERS[] == (valid ? 1 : 0)
    end
end
end
