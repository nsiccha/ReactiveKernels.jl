# Hurdle-Poisson response (SB `hurdle_poisson` mirror): surface admission,
# value parity vs a BRM-math hand oracle (literal / Beta-sampled /
# predictor-fed / per-observation p_zero), Enzyme-vs-findiff gradients, and SB-parity
# constants (filled with the peer
# lane's BridgeStan numbers before landing). (`_findiff_grad` /
# `_GEN_BACKEND` come from test_generator.jl, included first.)
using DifferentiationInterface
using Distributions: Poisson, Normal, Beta, Exponential, LogNormal, logpdf
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using ReactiveKernelsPPL: LogitLink, LogLink
using Test

# Lower + bind + build + query a hurdle program; return
# `(bound, built, kern, layout)`.
function _hur_query(prog::Expr, cols::Dict{Symbol,AbstractVector})
    plan = lower_rkppl(prog, keys(cols); conditioned = keys(cols))
    bound = bind_data(plan, cols)
    built = build_kernel(bound)
    kern = prepare_query(built, bound, :sampler)
    return bound, built, kern, built.layout
end

# Posterior at a constrained probe (world-age-safe call).
_hur_posterior(kern, lay, q::NamedTuple) =
    Base.invokelatest(kern, unconstrain(lay, q))

# Scalar hurdle log-density (BRM `HurdlePoisson` math, Base-only:
# `log(-expm1(-λ))` is the `log1mexp(-λ)` truncation correction).
_hur_ref(y::Integer, lam::Real, p0::Real) =
    y == 0 ? log(p0) :
        log1p(-p0) + logpdf(Poisson(lam), y) - log(-expm1(-lam))

const _HUR_X = [0.5, -1.0, 1.5, 0.0, -0.5, 1.0]
const _HUR_Y = [0, 1, 2, 0, 3, 1]
_hur_cols() = Dict{Symbol,AbstractVector}(:y => copy(_HUR_Y), :x => copy(_HUR_X))

@testset "hurdle surface admission" begin
    @testset "literal p_zero" begin
        plan = lower_rkppl(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 0.35)
            end, (:y, :x); conditioned = (:y, :x))
        r = only(plan.responses)
        @test r.family === HurdlePoissonFam
        @test r.link === LogLink
        @test r.predictor === :eta
        @test r.scale === 0.35
        @test r.weights === nothing
        @test r.evidence.kind === :none
        @test r.trials === nothing
        @test r.range === nothing
    end
    @testset "Beta-sampled p_zero" begin
        plan = lower_rkppl(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                p_zero ~ Beta(2.0, 2.0)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), p_zero)
            end, (:y, :x); conditioned = (:y, :x))
        r = only(plan.responses)
        @test (r.family, r.scale) === (HurdlePoissonFam, :p_zero)
        @test only(p for p in plan.parameters if p.name === :p_zero).family === :beta
    end
    @testset "predictor-fed p_zero (hu submodel)" begin
        plan = lower_rkppl(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                c ~ Normal(0, 1)
                d ~ Normal(0, 1)
                eta = a .+ b .* x
                hu = c .+ d .* x
                y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
            end, (:y, :x); conditioned = (:y, :x))
        r = only(plan.responses)
        @test r.scale == ScalePredictorRef(:hu, LogitLink)
        pred = only(p for p in plan.predictors if p.name === :hu)
        @test pred.link === LogitLink
        @test count(p -> p.name === :hu, plan.predictors) == 1
    end
    @testset "per-observation p_zero column" begin
        plan = lower_rkppl(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), p0c)
            end, (:y, :x, :p0c); conditioned = (:y, :x, :p0c))
        @test only(plan.responses).scale === :p0c
    end
end

@testset "hurdle value parity" begin
    @testset "literal p_zero" begin
        _, _, kern, lay = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 0.35)
            end, _hur_cols())
        q = (a = 0.5, b = -0.25,)
        got = _hur_posterior(kern, lay, q)
        lam = exp.(q.a .+ q.b .* _HUR_X)
        want = sum(_hur_ref(y, l, 0.35) for (y, l) in zip(_HUR_Y, lam)) +
            logpdf(Normal(0, 1), q.a) + logpdf(Normal(0, 1), q.b)
        @test got ≈ want rtol = 1e-12
    end
    @testset "Beta-sampled p_zero" begin
        _, _, kern, lay = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                p_zero ~ Beta(2.0, 2.0)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), p_zero)
            end, _hur_cols())
        q = (a = 0.5, b = -0.25, p_zero = 0.4)
        got = _hur_posterior(kern, lay, q)
        lam = exp.(q.a .+ q.b .* _HUR_X)
        want = sum(_hur_ref(y, l, q.p_zero) for (y, l) in zip(_HUR_Y, lam)) +
            logpdf(Normal(0, 1), q.a) + logpdf(Normal(0, 1), q.b) +
            logpdf(Beta(2.0, 2.0), q.p_zero) +
            logjac(lay, unconstrain(lay, q))
        @test got ≈ want rtol = 1e-12
    end
    @testset "predictor-fed p_zero" begin
        _, _, kern, lay = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                c ~ Normal(0, 1)
                d ~ Normal(0, 1)
                eta = a .+ b .* x
                hu = c .+ d .* x
                y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
            end, _hur_cols())
        q = (a = 0.5, b = -0.25, c = 0.1, d = 0.2)
        got = _hur_posterior(kern, lay, q)
        lam = exp.(q.a .+ q.b .* _HUR_X)
        p0 = 1 ./ (1 .+ exp.(-(q.c .+ q.d .* _HUR_X)))
        want = sum(_hur_ref(y, l, p) for (y, l, p) in zip(_HUR_Y, lam, p0)) +
            logpdf(Normal(0, 1), q.a) + logpdf(Normal(0, 1), q.b) +
            logpdf(Normal(0, 1), q.c) + logpdf(Normal(0, 1), q.d)
        @test got ≈ want rtol = 1e-12
    end
    @testset "per-observation p_zero column" begin
        cols = _hur_cols()
        cols[:p0c] = [0.1, 0.5, 0.9, 0.2, 0.6, 0.3]
        _, _, kern, lay = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), p0c)
            end, cols)
        q = (a = 0.5, b = -0.25,)
        got = _hur_posterior(kern, lay, q)
        lam = exp.(q.a .+ q.b .* _HUR_X)
        want = sum(_hur_ref(y, l, p)
            for (y, l, p) in zip(_HUR_Y, lam, cols[:p0c])) +
            logpdf(Normal(0, 1), q.a) + logpdf(Normal(0, 1), q.b)
        @test got ≈ want rtol = 1e-12
    end
    @testset "degenerate endpoints" begin
        # p_zero = 0 with a zero in y is -Inf (impossible zero); without
        # zeros it is the zero-truncated Poisson. p_zero = 1 with any
        # positive y is -Inf; all-zero y is 0.0 likelihood.
        _, _, kern0, lay0 = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 0.0)
            end, _hur_cols())
        @test _hur_posterior(kern0, lay0, (a = 0.5, b = -0.25,)) === -Inf
        _, _, kern1, lay1 = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 1.0)
            end, _hur_cols())
        @test _hur_posterior(kern1, lay1, (a = 0.5, b = -0.25,)) === -Inf
        allzero = Dict{Symbol,AbstractVector}(:y => zeros(Int, 6),
            :x => copy(_HUR_X))
        _, _, kernz, layz = _hur_query(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 1.0)
            end, allzero)
        q = (a = 0.5, b = -0.25,)
        @test _hur_posterior(kernz, layz, q) ≈
            logpdf(Normal(0, 1), 0.5) + logpdf(Normal(0, 1), -0.25)
    end
end

# One Enzyme-vs-findiff gradient check at a constrained probe (no oracle
# needed).
function _hur_enzyme_check(prog::Expr, cols::Dict{Symbol,AbstractVector},
        q::NamedTuple)
    bound, built, kern, lay = _hur_query(prog, cols)
    u = unconstrain(lay, q)
    prep = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
    g = similar(u)
    _, _ = sampler_value_and_gradient!(prep, g, u)
    @test all(isfinite, g)
    @test isapprox(g, _findiff_grad(w -> Base.invokelatest(kern, w), u);
        rtol = 1e-5, atol = 1e-7)
    return g
end

@testset "hurdle Enzyme gradients" begin
    @testset "literal p_zero" begin
        _hur_enzyme_check(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), 0.35)
            end, _hur_cols(), (a = 0.5, b = -0.25,))
    end
    @testset "Beta-sampled p_zero" begin
        _hur_enzyme_check(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                p_zero ~ Beta(2.0, 2.0)
                eta = a .+ b .* x
                y .~ HurdlePoisson.(exp.(eta), p_zero)
            end, _hur_cols(), (a = 0.5, b = -0.25, p_zero = 0.4))
    end
    @testset "predictor-fed p_zero" begin
        _hur_enzyme_check(quote
                a ~ Normal(0, 1)
                b ~ Normal(0, 1)
                c ~ Normal(0, 1)
                d ~ Normal(0, 1)
                eta = a .+ b .* x
                hu = c .+ d .* x
                y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
            end, _hur_cols(), (a = 0.5, b = -0.25, c = 0.1, d = 0.2))
    end
end

# Statement-head histogram of the generated kernel (the joint-parity
# O(1) pattern): the hurdle plate must not unroll over observations.
function _hur_statement_heads(prog::Expr, cols::Dict{Symbol,AbstractVector})
    plan = lower_rkppl(prog, keys(cols); conditioned = keys(cols))
    bound = bind_data(plan, cols)
    def = ReactiveKernelsPPL.kernel_expr(bound, assign_layout(bound))
    heads = Dict{String,Int}()
    for st in def.args[2].args
        st isa Expr || continue
        heads[string(st.head)] = get(heads, string(st.head), 0) + 1
    end
    return heads
end

@testset "hurdle emission is O(1) in n_obs" begin
    prog = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        c ~ Normal(0, 1)
        d ~ Normal(0, 1)
        eta = a .+ b .* x
        hu = c .+ d .* x
        y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
    end
    h6 = _hur_statement_heads(prog, _hur_cols())
    h12 = _hur_statement_heads(prog, Dict{Symbol,AbstractVector}(
        :y => vcat(_HUR_Y, _HUR_Y), :x => vcat(_HUR_X, _HUR_X)))
    @test h6 == h12
end

# H1/H2 parity probes (N=80, Xoshiro(4211) recipe; vectors inlined so
# the test is immune to RNG/Distributions drift. Stable byte hash:
# bytes2hex(sha256(vcat(reinterpret(UInt8, x), reinterpret(UInt8, c))))
# = cb9ccadf33620f2844b7d2570537935ebac92e6908ae37362b53970604ee1cbd).
const _HUR_SB_X = Float64[
    0.9837873347024353, 1.3491479133518705, 0.7480825186505949, 0.4338740403072874, -0.24966484869109215, 1.7526069125930988, 0.9100427500707413, -0.25767555320894064,
    -1.0350056504512781, 1.177438947983114, 1.1154247332266418, 0.7607473731735107, 0.7903550188287592, -0.09185959378089231, -0.16656818635698228, -0.20834173549238025,
    -0.25803557462462406, 0.8406296326835577, -0.4588563068240871, -0.45535850776529835, -0.3826390062476282, -1.3099187262374075, -0.2766032589531281, -0.8225420405243117,
    -0.9479309628396352, -0.08778222447881914, -0.5837554075083797, -1.082245719576448, 0.36289006711880234, 1.0680570668843297, -0.7221153446786728, -0.25106904134020824,
    -1.0281402796849062, -0.1194420745387459, 0.5202748500084848, -1.4011147400410797, -0.06092005369784217, -0.562508647497987, -0.44866576360142796, -0.5933973093670949,
    2.580294217469867, -0.8195940925725246, 0.3748022433073232, -0.3196649829221519, 0.43448676993591007, 0.5534089066896147, 0.9263410395573026, -2.518478754012927,
    0.8634199915422403, 0.9496788930790794, -0.25189648863480507, -0.9944719957345776, 0.342611158636834, -1.8163573991875952, 2.323391824218478, -1.3132024935000632,
    -1.3526280587538253, -0.35415480334656335, -0.43025239324308096, -0.28332118373456744, -0.47222260430454587, 0.4106423967357119, 0.7298643452846362, -0.6007708999562463,
    0.02772759701451284, -1.1903882239364307, 0.13707433214754683, -0.4878429594510239, 2.2383309233972395, 0.5389989204367317, -3.375605746006839, -0.1214747101274856,
    0.3000704863402071, 0.5484218423277005, 0.7027764259208151, 1.3336235422458966, -0.1690236082407551, 0.8870211897124464, 1.1689799768537046, -0.3012288936987706
]
const _HUR_SB_Y = Int[
    0, 7, 4, 4, 1, 0, 2, 1,
    0, 0, 0, 2, 4, 4, 2, 1,
    3, 0, 3, 0, 2, 0, 1, 0,
    1, 1, 1, 0, 2, 1, 1, 2,
    1, 1, 1, 1, 2, 1, 1, 2,
    6, 0, 0, 2, 0, 1, 2, 3,
    5, 1, 3, 1, 2, 0, 0, 1,
    1, 3, 1, 0, 1, 1, 3, 2,
    2, 1, 1, 3, 0, 3, 1, 4,
    3, 2, 1, 0, 1, 0, 1, 3
]
_hur_sb_cols() = Dict{Symbol,AbstractVector}(:y => copy(_HUR_SB_Y),
    :x => copy(_HUR_SB_X))

# SB parity vs the peer lane's BridgeStan numbers (brief
# 2026-09-26T04-43-16-677-151ssw5 on
# BayesianRegressionModels:rk:parity-fam-hurdle, BRM 571afb8, StanBlocks
# 24578c3, BridgeStan 2.9.0, Julia 1.10.11): full posterior at u_unc,
# propto=false, zero Jacobian (all-identity layout), BridgeStan AD
# grads. RK layout order matches SB declaration order by coordinate
# name (SB pins below are in SB u-order).
_hur_sb_vec(names, pairs) = [Dict(pairs)[n] for n in names]

@testset "hurdle SB parity" begin
    @testset "H1 hurdle_full" begin
        # SB: log(lambda) ~ 1 + x; logit(p_zero) ~ 1 + x;
        # effect(lambda, Intercept) ~ Normal(0, 5);
        # effect(lambda, x) ~ Normal(0, 2.5);
        # effect(p_zero, Intercept) ~ Normal(0, 2);
        # effect(p_zero, x) ~ Normal(0, 1);
        # c ~ HurdlePoisson(lambda, p_zero);
        # u = [0.5, -0.25, 0.1, 0.2].
        prog = quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 2.5)
            e ~ Normal(0, 2)
            f ~ Normal(0, 1)
            eta = a .+ b .* x
            hu = e .+ f .* x
            y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
        end
        bound, built, kern, lay = _hur_query(prog, _hur_sb_cols())
        names = coordinate_names(lay)
        u = _hur_sb_vec(names, [:a => 0.5,
            :b => -0.25, :e => 0.1,
            :f => 0.2])
        # H1 and H2 were bit-exact against SB when fam-hurdle landed
        # (8dfe240). Later mainline changes reordered the emitted arithmetic:
        # at main 97737cc2 the values sit -3.98e-13 (H1) and -5.97e-13 (H2)
        # and the gradients 2.75e-12 from these pins (verdict
        # 2026-09-27T20-14-37-417-1aindy4 first reported the H1 drift). That
        # is floating-point reordering of the same math, not a regression;
        # do not re-assert bit-exactness against SB.
        @test abs(Base.invokelatest(kern, u) - (-162.24640396336227)) < 1e-12
        prep = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        g = similar(u)
        sampler_value_and_gradient!(prep, g, u)
        @test all(isfinite, g)
        want = _hur_sb_vec(names, [:a => -4.126658097925048,
            :b => 50.24468439856483,
            :e => -23.01367609421922,
            :f => 1.6109183772172553])
        @test maximum(abs.(g .- want)) < 1e-10
    end
    @testset "H2 hurdle_hu1" begin
        # SB: same lambda block; logit(p_zero) ~ 1 with
        # effect(p_zero, Intercept) ~ Normal(0, 2);
        # u = [0.5, -0.25, 0.1].
        prog = quote
            a ~ Normal(0, 5)
            b ~ Normal(0, 2.5)
            e ~ Normal(0, 2)
            eta = a .+ b .* x
            hu = e
            y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
        end
        bound, built, kern, lay = _hur_query(prog, _hur_sb_cols())
        names = coordinate_names(lay)
        u = _hur_sb_vec(names, [:a => 0.5,
            :b => -0.25, :e => 0.1])
        @test abs(Base.invokelatest(kern, u) - (-162.0618341297221)) < 1e-12
        prep = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        g = similar(u)
        sampler_value_and_gradient!(prep, g, u)
        @test all(isfinite, g)
        want = _hur_sb_vec(names, [:a => -4.126658097925048,
            :b => 50.24468439856483,
            :e => -23.02333499831524])
        @test maximum(abs.(g .- want)) < 1e-10
    end
    @testset "Z2 p_zero on its own predictor column" begin
        # SB (brief 2026-09-28T05-14-33-679-1jfyeo3 on
        # BayesianRegressionModels:rk:parity-nuisance-hurdle-p0, BRM 869db5c,
        # StanBlocks 342436de, BridgeStan 2.9.0, Julia 1.10.11):
        # log(lambda) ~ 1 + x; logit(p_zero) ~ 1 + z; every effect
        # ~ Normal(0, 1); c ~ HurdlePoisson(lambda, p_zero);
        # u = [0.2, -0.1, -0.5, 0.3]. Pinned at the oracle bar (rtol 1e-8
        # value, 1e-6 gradient), not bit-exact: RK sits 1 ulp from SB here
        # because the hurdle cell reuses the eta-direct Poisson endpoint
        # (`observed * log_rate`, no `log(exp(eta))` round trip)
        # (verdict 2026-09-27T20-14-37-417-1aindy4).
        prog = quote
            a ~ Normal(0, 1)
            b ~ Normal(0, 1)
            e ~ Normal(0, 1)
            f ~ Normal(0, 1)
            eta = a .+ b .* x
            hu = e .+ f .* z
            y .~ HurdlePoisson.(exp.(eta), logistic.(hu))
        end
        cols = Dict{Symbol,AbstractVector}(:y => [0, 1, 3, 0, 2, 1],
            :x => copy(_HUR_X), :z => [1.0, 0.5, -0.5, 1.5, 0.0, -1.0])
        bound, built, kern, lay = _hur_query(prog, cols)
        names = coordinate_names(lay)
        u = _hur_sb_vec(names, [:a => 0.2,
            :b => -0.1, :e => -0.5,
            :f => 0.3])
        @test isapprox(Base.invokelatest(kern, u), -11.954631019953592;
            rtol = 1e-8)
        prep = prepare_sampler(built, bound, u; backend = _GEN_BACKEND)
        g = similar(u)
        sampler_value_and_gradient!(prep, g, u)
        @test all(isfinite, g)
        want = _hur_sb_vec(names, [:a => -0.06656148569502013,
            :b => 2.2337634843341343,
            :e => 0.11839324771698401,
            :f => 1.2934091690330964])
        @test isapprox(g, want; rtol = 1e-6)
    end
end

# A hurdle regression with a group effect, at `n` rows over `levels` values of
# the covariate (times six groups: the sampler's cells).
function _hur_group_build(n::Int, levels::Int)
    groups = 6
    data = Dict{Symbol,Any}(:x => Float64[mod1(7 * i, levels) for i in 1:n],
        :g => [mod1(i, groups) for i in 1:n], :J => groups,
        :y => [mod(i, 3) == 0 ? 0 : 1 + mod(i, 4) for i in 1:n])
    names = Tuple(keys(data))
    plan = lower_rkppl(quote
            a ~ Normal(0, 1)
            b ~ Normal(0, 2)
            p ~ Beta(2, 2)
            sd ~ Exponential(1)
            z[1:J] .~ Normal.(0, 1)
            eta = a .+ b .* x .+ sd .* z[g]
            y .~ HurdlePoisson.(exp.(eta), p)
        end, names; conditioned = names)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    u = [0.02 * k - 0.1 for k in 1:built.layout.total]
    (; bound, built, u)
end
# `Float64` parameters in a container that the plates' run-time type guard does
# not read (`ReactiveKernels._plate_guard_argument_type`).
struct _HurOpaqueParameters <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(x::_HurOpaqueParameters) = size(x.values)
Base.IndexStyle(::Type{_HurOpaqueParameters}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(x::_HurOpaqueParameters, i::Int) = x.values[i]
_hur_bytes(f, u) = @allocated f(u)
_hur_allocations(f, u) = @allocations f(u)

@testset "hurdle with a group effect keeps its numbers unboxed" begin
    # The sampler's cells: the gathered effect `z[g]` is a view of the
    # parameter block, which the guard reads, so the cells run in the loop
    # without checks, and a density call allocates the same at any number of
    # cells. (Before the guard read views, every call ran the checked loop, and
    # that loop boxed about twenty numbers a cell.)
    cells = map((5, 50)) do levels
        m = _hur_group_build(600, levels)
        q = prepare_sampler(m.built, m.bound, m.u; backend = _GEN_BACKEND)
        kern = prepare_query(m.built, m.bound, :sampler)
        @test Base.invokelatest(q, m.u) ≈ Base.invokelatest(kern, m.u) rtol = 1e-12
        Base.invokelatest(_hur_bytes, q, m.u)
        Base.invokelatest(_hur_bytes, q, m.u)
    end
    @test cells[1] == cells[2]
    # The checked loop itself, reached with parameters the guard does not
    # read: it calls the cell's lazy branch on concrete types, so the number
    # of allocations does not grow with the rows.
    @test ReactiveKernels._plate_guard_argument_type(
        typeof(view(_HurOpaqueParameters([1.0, 2.0]), 1:2))) === Any
    rows = map((120, 480)) do n
        m = _hur_group_build(n, 5)
        kern = prepare_query(m.built, m.bound, :sampler)
        opaque = _HurOpaqueParameters(m.u)
        @test Base.invokelatest(kern, opaque) ≈ Base.invokelatest(kern, m.u) rtol = 1e-12
        Base.invokelatest(_hur_allocations, kern, opaque)
        Base.invokelatest(_hur_allocations, kern, opaque)
    end
    @test rows[1] == rows[2]
end
