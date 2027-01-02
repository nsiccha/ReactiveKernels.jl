module PositiveFamilyTests
using Test, ReactiveKernels
import Distributions as D
import Enzyme
import SpecialFunctions
import ReactiveKernelsDistributionKernels.DistributionKernelSources as S
include("beta_end_slopes.jl")

const cases = (
    (S.gumbel, D.Gumbel, (:location, :scale), (0.2, 0.7)),
    (S.rayleigh, D.Rayleigh, (:scale,), (0.7,)),
    (S.chi, D.Chi, (:nu,), (2.7,)),
    (S.chi_squared, D.Chisq, (:nu,), (2.7,)),
    (S.inverse_gaussian, D.InverseGaussian, (:mu, :lambda), (1.3, 0.7)),
    (S.beta_prime, D.BetaPrime, (:alpha, :beta), (1.3, 0.7)),
    (S.f_dist, D.FDist, (:nu1, :nu2), (2.7, 4.1)),
    (S.inverse_gamma, D.InverseGamma, (:shape, :scale), (1.3, 0.7)),
    (S.weibull, D.Weibull, (:k, :theta), (1.3, 0.7)),
    (S.student_t, (nu, location, scale) -> location + scale * D.TDist(nu),
        (:nu, :location, :scale), (2.7, 0.2, 0.7)),
)

function difference(f, args, i)
    h = 1e-5 * max(1.0, abs(args[i]))
    plus = ntuple(j -> args[j] + (j == i ? h : 0.0), length(args))
    minus = ntuple(j -> args[j] - (j == i ? h : 0.0), length(args))
    (f(plus...) - f(minus...)) / (2h)
end

# The ends of [0, 1] are in the support. A density there is finite where the
# shape on that side is one, infinite below one and zero above it.
@testset "beta density at and next to the ends of its interval" begin
    shapes = prepare(S.beta.logpdf; have = (:x, :a, :b), want = :logpdf)
    linked = prepare(S.beta.logpdf; have = (:x, :logit_mu, :precision), want = :logpdf)
    points = (0.0, -0.0, 1.0, nextfloat(0.0), prevfloat(1.0), 0.25,
              -nextfloat(0.0), nextfloat(1.0), -0.1, 1.1, -Inf, Inf)
    for (a, b) in [vec([(a, b) for a in (0.5, 1.0, 2.0), b in (0.5, 1.0, 2.0)]); (2.0, 3.0)], x in points
        logit_mu, precision = log(a) - log(b), a + b
        @test shapes(x, a, b) ≈ D.logpdf(D.Beta(a, b), x)
        # The log odds state shapes that can be one rounding away from (a, b),
        # and the density at an end depends on whether a shape is one.
        linked_a, linked_b = S._beta_logit_shapes(logit_mu, precision)
        @test linked(x, logit_mu, precision) ≈ D.logpdf(D.Beta(linked_a, linked_b), x)
    end
    @test shapes(0.0, 1.0, 2.0) == log(2.0)
    @test linked(0.0, 0.0, 2.0) == linked(1.0, 0.0, 2.0) == 0.0
    @test shapes(0.0, -1.0, 2.0) === shapes(1.0, 1.0, NaN) === -Inf
    # `logbeta` overflows for two shapes near the largest number, also where one
    # is much smaller. The density at an end is zero there as for all above one.
    large = (1.0e289, 1.01e290, 2.0^970, 1.0e293, 1.0e300, 1.0e305, 2.55e305, 2.555e305, 1.0e306, 1.7e308, floatmax(Float64))
    @testset "large shapes $a and $b" for a in large, b in large
        @test shapes(0.0, a, b) === shapes(1.0, a, b) === -Inf
        isfinite(a + b) && @test linked(0.0, log(a) - log(b), a + b) === linked(1.0, log(a) - log(b), a + b) === -Inf
    end
    # Once these two pass, the stand-in `_subtract_large_logbeta` can go.
    @testset "`logbeta` of SpecialFunctions for two large shapes" begin
        @test_broken SpecialFunctions.logbeta(1.0e306, 1.0e306) ≈ -1.3862943611198906e306
        @test_broken SpecialFunctions.logbeta(2.555e305, 2.555e305) ≈ -3.541982092661321e305
    end
    # Infinite log odds leave a shape of zero and NaN ones no shape.
    @testset "log odds $logit_mu" for logit_mu in (Inf, -Inf, NaN), precision in (1e-310, 1.0, 2.0, Inf), x in points
        @test linked(x, logit_mu, precision) === -Inf
    end
    # An infinite shape leaves NaN at the ends as it does between them.
    @testset "shapes $a and $b" for (a, b) in ((Inf, 1.0), (1.0, Inf), (Inf, Inf), (Inf, 2.0), (2.0, Inf)), x in (0.0, 0.25, 1.0)
        @test isequal(shapes(x, a, b), D.logpdf(D.Beta(a, b), x))
    end
    # Finite log odds leave two positive shapes, also where one rounds to zero.
    # The other shape rounds to the precision, so a precision of 1 makes it
    # exactly one here and the density at its end finite.
    for (logit_mu, near, far) in ((1000.0, 1.0, 0.0), (-1000.0, 0.0, 1.0))
        @test linked(near, logit_mu, 2.0) === linked(near, logit_mu, 1.0) === Inf
        @test linked(far, logit_mu, 2.0) === -Inf
        @test linked(far, logit_mu, 1.0) ≈ linked(0.25, logit_mu, 1.0) + (logit_mu > 0 ? log1p(-0.25) : log(0.25)) rtol = 1e-12
    end
    from_mean = prepare(S.beta.logpdf; have = (:x, :mu, :precision), want = :logpdf)
    for x in (0.0, 0.25, 1.0)
        @test from_mean(x, 0.0, 2.0) === from_mean(x, 1.0, 2.0) === from_mean(x, NaN, 2.0) === -Inf
        @test from_mean(x, 0.5, 2.0) == 0.0
    end
end

# A plate binds the logarithms with the observations. The shared normalization
# precedes the loop by default and is inside the checked loop with forced bounds.
@kernel beta_rows_by_shapes(x::Vector{Float64}, a::Float64, b::Float64) = begin
    rows = plate(x) do xi
        S.beta(a, b).logpdf(xi)
    end
    lp::Float64 = sum(rows)
end
@kernel beta_rows_by_log_odds(x::Vector{Float64}, t::Float64, p::Float64) = begin
    rows = plate(x) do xi
        S.beta(; logit_mu = t, precision = p).logpdf(xi)
    end
    lp::Float64 = sum(rows)
end
# The program as one tree: a plate's loop stands in it as an object that holds its code.
opened(ex) = ex isa Expr ? Expr(ex.head, map(opened, ex.args)...) :
    ex isa ReactiveKernels._PlateProgram ? opened(ex.ast) : ex
expressions(ex) = ex isa Expr ? Any[ex; mapreduce(expressions, vcat, ex.args; init = Any[])] : Any[ex]
reads(ex, name) = any(x -> x isa Symbol && contains(String(x), name), expressions(ex))
calls(ex, name) = any(x -> Meta.isexpr(x, :call) && x.args[1] isa GlobalRef && x.args[1].name === name, expressions(ex))
# Collect assignments outside loops and first arms inside them. Keep the enclosing
# loop only for the checked alternative of the plate's argument type guard.
function outside_and_arms!(set, arms, ex, loop = nothing, fallback = false)
    ex isa Expr || return set, arms
    if loop === nothing
        ex.head === :(=) && ex.args[1] isa Symbol && push!(set, ex.args[1] => ex.args[2])
        if Meta.isexpr(ex, :if, 3) && calls(ex.args[1], :isconcretetype) && calls(ex.args[1], :_cell_array_authored_type)
            outside_and_arms!(set, arms, ex.args[2], nothing, fallback)
            return outside_and_arms!(set, arms, ex.args[3], nothing, true)
        end
        ex.head in (:while, :for) && (loop = ex)
    elseif ex.head === :if
        push!(arms, (ex.args[2], fallback ? loop : nothing))
    end
    foreach(arg -> outside_and_arms!(set, arms, arg, loop, fallback), ex.args)
    set, arms
end
# The arms of an ordinary row: the innermost ones that read a logarithm bound with the
# observations. The program can hold several copies of its loop.
function ordinary_arms(program)
    set, arms = outside_and_arms!(Pair{Symbol,Any}[], Any[], opened(program))
    logs(arm) = reads(arm, r"log_x|log1m_x")
    ordinary(arm) = logs(arm) && !any(x -> Meta.isexpr(x, (:if, :elseif)) && logs(x), expressions(arm))
    set, filter(pair -> ordinary(first(pair)), arms)
end
only_arithmetic(arm) = reads(arm, "log_x") && reads(arm, "log1m_x") &&
    all(x -> x.args[1] isa GlobalRef && x.args[1].name in (:+, :-, :*, :_plate_read, :_plate_row_read, :_broadcast_getindex, :_native_mul),
        filter(x -> Meta.isexpr(x, :call), expressions(arm)))
uses_normalization(arm, names) = any(in(names), filter(x -> x isa Symbol, expressions(arm)))
# With forced bounds checks, a read of the bound BitVector cannot be omitted.
# The checked loop computes logbeta per row and passes it into the arm via a let.
function checked_normalization(arm, loop, normalization)
    calls(loop, :_input_check) || return false
    assignments = [x.args for x in expressions(loop) if Meta.isexpr(x, :(=)) && x.args[1] isa Symbol]
    local_values = [n for (n, rhs) in assignments if contains(String(n), normalization) && calls(rhs, :logbeta)]
    uses_normalization(arm, [n for (n, rhs) in assignments if rhs in local_values])
end
@testset "beta over fixed observations: what a call still computes, $name" for (name, density, parameters, normalization) in (
        ("by the shapes", beta_rows_by_shapes, (2.5, 4.0), "log_beta"),
        ("by the log odds", beta_rows_by_log_odds, (-0.4, 6.0), "shared_normalization"))
    xs = [0.02, 0.3, 0.5, 0.97, 0.0, 1.0, -0.1]
    f = prepare(density; want = :lp, bound = (; x = xs))
    logs = [0 < x < 1 ? log(x) : 0.0 for x in xs], [0 < x < 1 ? log1p(-x) : 0.0 for x in xs]
    @test all(in(filter(c -> c isa Vector{Float64}, collect(Any, f.constants))), logs)
    set, arms = ordinary_arms(code_expr(f))
    @test !isempty(arms) && all(pair -> only_arithmetic(first(pair)), arms)
    before = [name for (name, value) in set if contains(String(name), normalization) && value isa Expr]
    @test any(pair -> last(pair) === nothing, arms)
    @test all(arms) do (arm, fallback)
        uses_normalization(arm, before) && return true
        Base.JLOptions().check_bounds == 1 && fallback !== nothing &&
            any(c -> c isa BitVector && ReactiveKernels._plate_guard_argument_type(typeof(c)) === Any, f.constants) &&
            checked_normalization(arm, fallback, normalization)
    end
    inner = prepare(density; want = :lp, bound = (; x = xs[1:4]))
    @test inner(parameters...) ≈ sum(prepare(density; want = :lp)([x], parameters...) for x in xs[1:4])
    @test f(parameters...) === -Inf
end
# With log odds and precision given, the density is not taken from the two shapes,
# of which one can be too small for a `Float64`. For log odds `t` far from 0, or a
# very small precision `p`, the smaller shape `s` is about `p * exp(-abs(t))`, and
# the density `s * x^(a - 1) * (1 - x)^(b - 1)`.
@testset "beta by log odds where a shape is too small: $x, $t, $p" for (x, t, p) in (
        (0.5, 745.0, 1.0), (0.97, 745.0, 1.0), (0.02, -745.0, 1.0), (0.5, -800.0, 2.0), (0.02, 40.0, 1.0e-310))
    near, far = t > 0 ? (log(x), log1p(-x)) : (log1p(-x), log(x))
    @test prepare(beta_rows_by_log_odds; want = :lp)([x], t, p) ≈ (p - 1) * near - far + log(p) - abs(t) rtol = 1e-12
end

# Registered Enzyme may give a recorded `fault` or the limit. On the `dogfood` line,
# pin the faults seen on that line and allow either answer only for the cases in
# `or_right_on_dogfood`. The law itself gives the slopes in `known` on every line.
dogfood_repairs(name) = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(name)
function test_enzyme_beta_slopes(name, slopes, points, limits, faults;
        on_dogfood = Dict(), or_right_on_dogfood = Dict(), known = Dict())
    ours = isdefined(Enzyme, :require_dogfood_repairs)
    build = ours ? " of the `dogfood` line with the library $(first(basename(dirname(dirname(Enzyme.dogfood_libenzyme().loaded))), 9))" : ""
    got = map(slopes, points)
    test_beta_slopes(got, points, limits, ours ? merge(known, on_dogfood) : known;
        or_right = ours ? or_right_on_dogfood : faults)
    right = count(((point, i),) -> beta_slope_agrees(got[findfirst(==(point), points)][i], limits(point...)[i]), collect(keys(faults)))
    println("  Slopes of `beta` ", name, ": Enzyme has ", right, " of ", length(faults), " right that were read as wrong (Julia ", VERSION,
        ", Enzyme ", pkgversion(Enzyme), build, ", EnzymeCore ", pkgversion(Enzyme.EnzymeCore), ")")
end

@testset "beta slopes at the ends of its interval are the limits from inside" begin
    law = prepare(S.beta.logpdf; have = (:x, :a, :b), want = :logpdf)
    slopes(f) = point -> Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Active.(point)...)[1]
    # The reference: just inside, the slopes are near these numbers or grow without a bound.
    for (x, a, b) in BETA_END_POINTS
        inside = slopes(law)((x == 0 ? 1e-300 : prevfloat(1.0), a, b))
        @test all(isinf(limit) ? sign(near) == sign(limit) && abs(near) > 15 : isapprox(near, limit; atol = 1e-10)
            for (near, limit) in zip(inside, beta_end_slopes(x, a, b)))
    end
    @testset "by the shapes" begin
        # The previous formula gave the wrong sign with Enzyme 0.13.235 on Julia 1.10.12.
        # This one gave all five limits. Older builds without the signed-zero repair
        # may still give the wrong sign (see `benchmark/enzyme_log1p_sign.jl`).
        wrong_sign = Dict(((1.0, a, b), 1) => (b > 1 ? Inf : -Inf) for (a, b) in ((1.0, 2.0), (2.0, 3.0), (1.0, 0.5), (0.5, 0.5), (0.5, 2.0)))
        test_enzyme_beta_slopes("by the shapes", slopes(law), BETA_END_POINTS, beta_end_slopes, wrong_sign;
            or_right_on_dogfood = dogfood_repairs(:signed_zero_divisors) ? Dict() : wrong_sign)
    end
    @testset "by two extremely large shapes" begin
        # For the slope of `b / a`, an ordinary number, registered Enzyme divides by
        # `a * a`, which overflows: `benchmark/enzyme_quotient_of_large_numbers.jl`.
        @test all(point -> law(point...) == -Inf, BETA_LARGE_POINTS)
        lost = Dict((point, i) => NaN for point in BETA_LARGE_POINTS for i in 2:3)
        # By `x` at 1 it has the wrong sign here too.
        wrong_sign = Dict(((1.0, a, b), 1) => Inf for (a, b) in BETA_LARGE_SHAPES)
        test_enzyme_beta_slopes("by two extremely large shapes", slopes(law), BETA_LARGE_POINTS, beta_end_slopes,
            merge(lost, wrong_sign); on_dogfood = dogfood_repairs(:signed_zero_divisors) ? Dict() : wrong_sign)
    end
    @testset "by the log odds" begin
        linked = prepare(S.beta.logpdf; have = (:x, :logit_mu, :precision), want = :logpdf)
        wrong_sign = Dict(((1.0, 0.0, 1.0), 1) => -Inf, ((1.0, 0.0, 4.0), 1) => Inf)
        # Two infinite parts of the shapes' slopes cancel in the law's own arithmetic,
        # which promises no slopes there. The generated gradient and `jax.grad` have it too.
        test_enzyme_beta_slopes("by the log odds", slopes(linked), BETA_ODDS_END_POINTS, beta_odds_end_slopes, wrong_sign;
            on_dogfood = dogfood_repairs(:signed_zero_divisors) ? Dict() : wrong_sign, known = BETA_ODDS_KNOWN)
    end
end

@testset "owned families: densities, probability tails and ordinary Reverse" begin
    for (object, constructor, haves, params) in cases
        @testset "$constructor $endpoint" for endpoint in (:logpdf, :cdf, :ccdf, :logcdf, :logccdf)
            f = prepare(getproperty(object, endpoint); have=(haves..., :x), want=endpoint)
            reference = getproperty(D, endpoint)
            @testset "x=$x" for x in (0.03, 0.7, 1.3, 1.8, 10.0)
                oracle(args...) = reference(constructor(args[1:end-1]...), args[end])
                args = (params..., x)
                @test f(args...) ≈ oracle(args...) rtol=2e-10 atol=1e-12
                if endpoint in (:logpdf, :logcdf, :logccdf)
                    derivatives = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                        Enzyme.Active.(args)...)[1]
                    for i in eachindex(args)
                        @test derivatives[i] ≈ difference(oracle, args, i) rtol=3e-5 atol=2e-7
                    end
                end
            end
        end
    end
end

@testset "support and exact zero limits" begin
    for (object, constructor, haves, params) in cases
        density = prepare(object.logpdf; have=(haves..., :x), want=:logpdf)
        lower = prepare(object.logcdf; have=(haves..., :x), want=:logcdf)
        upper = prepare(object.logccdf; have=(haves..., :x), want=:logccdf)
        @test density(params..., Inf) == -Inf
        @test lower(params..., Inf) == 0.0
        @test upper(params..., Inf) == -Inf
        @test lower(params..., -Inf) == -Inf
        @test upper(params..., -Inf) == 0.0
        if !(object in (S.gumbel, S.student_t))
            @test density(params..., -1.0) == -Inf
            @test lower(params..., 0.0) == -Inf
            @test upper(params..., 0.0) == 0.0
        end
    end
    for shape in (0.4, 1.0, 2.7), x in (-0.0, 0.0)
        for (object, haves, params, law) in (
            (S.weibull, (:k,:theta), (shape,0.7), D.Weibull(shape,0.7)),
            (S.chi, (:nu,), (shape,), D.Chi(shape)),
            (S.chi_squared, (:nu,), (2shape,), D.Chisq(2shape)),
            (S.beta_prime, (:alpha,:beta), (shape,0.7), D.BetaPrime(shape,0.7)),
            (S.f_dist, (:nu1,:nu2), (2shape,4.1), D.FDist(2shape,4.1)))
            f = prepare(object.logpdf; have=(haves...,:x), want=:logpdf)
            @test f(params...,x) ≈ D.logpdf(law,x)
        end
    end
end

@testset "shape parameters outside their domain reject as gamma's do" begin
    # A sampled shape can leave the domain. chi and inverse_gamma evaluated
    # loggamma of it unguarded: finite where Gamma(shape) > 0 (nu = -3,
    # shape = -1.5), a DomainError where it is negative (nu = -1,
    # shape = -0.5). Their densities now reject it, -Inf with a zero slope,
    # as chi_squared's and gamma's do; their tails are those laws' at x^2
    # and at 1/x, whatever those give there.
    outcome(f, args...) = try
        f(args...)
    catch e
        typeof(e)
    end
    shapes = (-3.0, -2.5, -1.5, -1.0, -0.5, -0.0, 0.0, NaN)
    # logbeta and loggamma can be finite at negative shapes, or throw.
    # Check each shape separately, including the laws with constant density
    # on valid parameters (zero trials or a one-dimensional factor).
    beta = prepare(S.beta.logpdf; have=(:a,:b,:x), want=:logpdf)
    counts = prepare(S.beta_binomial.logpdf; have=(:n,:alpha,:beta,:observed), want=:logpdf)
    simplex = prepare(S.dirichlet.logpdf; have=(:alpha,:x), want=:logpdf)
    corr = prepare(S.lkj_corr_cholesky.logpdf; have=(:eta,:L), want=:logpdf)
    x3 = [0.2, 0.5, 0.3]
    L = [1.0 0.0; 0.6 0.8]
    @test beta(1.5, 3.0, 0.5) ≈ D.logpdf(D.Beta(1.5, 3.0), 0.5)
    @test counts(4, 1.5, 3.0, 2) ≈ D.logpdf(D.BetaBinomial(4, 1.5, 3.0), 2)
    @test simplex([1.5, 3.0, 2.0], x3) ≈ D.logpdf(D.Dirichlet([1.5, 3.0, 2.0]), x3)
    # Positive entries keep their logarithm even below floatmin. For two
    # dimensions, the normalizer's shape is eta itself, however small.
    tiny = nextfloat(0.0)
    @test simplex([2.0, 1.0], [tiny, 1.0]) ≈ log(2.0) + log(tiny)
    @test corr(1e-20, [1.0 0.0; 0.0 1.0]) ≈ -SpecialFunctions.logbeta(0.5, 1e-20)
    @test corr(1.0, L) ≈ -log(2.0)
    @test corr(1.0, [1.0;;]) == 0.0
    for shape in shapes
        for (a, b) in ((shape, 3.0), (3.0, shape))
            @test outcome(beta, a, b, 0.5) === -Inf
            @test outcome(counts, 4, a, b, 2) === -Inf
            @test outcome(counts, 0, a, b, 0) === -Inf
            @test outcome(simplex, [a, b, 2.0], x3) === -Inf
        end
        @test outcome(corr, shape, [1.0;;]) === -Inf
        @test outcome(corr, shape, L) === -Inf
    end
    @test Enzyme.autodiff(Enzyme.Reverse, beta, Enzyme.Active,
        Enzyme.Active(-1.5), Enzyme.Active(3.0), Enzyme.Active(0.5))[1] == (0.0, 0.0, 0.0)
    @test Enzyme.autodiff(Enzyme.Reverse, counts, Enzyme.Active, Enzyme.Const(4),
        Enzyme.Active(-1.5), Enzyme.Active(3.0), Enzyme.Const(2))[1][2:3] == (0.0, 0.0)
    da = zeros(3)
    Enzyme.autodiff(Enzyme.Reverse, simplex, Enzyme.Active,
        Enzyme.Duplicated([-1.5, 3.0, 2.0], da), Enzyme.Const(x3))
    @test all(iszero, da)
    @test Enzyme.autodiff(Enzyme.Reverse, corr, Enzyme.Active,
        Enzyme.Active(-1.5), Enzyme.Const(L))[1][1] == 0.0
    points = (-1.0, 0.0, 0.5, 1.0, 2.0, Inf)
    density = prepare(S.chi.logpdf; have=(:nu,:x), want=:logpdf)
    squared = prepare(S.chi_squared.logpdf; have=(:nu,:x), want=:logpdf)
    inverse = prepare(S.inverse_gamma.logpdf; have=(:shape,:scale,:x), want=:logpdf)
    direct = prepare(S.gamma.logpdf; have=(:shape,:rate,:x), want=:logpdf)
    for shape in shapes, x in points
        @test outcome(density, 2shape, x) === -Inf
        @test outcome(squared, 2shape, x^2) === -Inf
        @test outcome(inverse, shape, 0.7, x) === -Inf
        @test outcome(direct, shape, 0.7, x) === -Inf
        isnan(shape) && continue
        @test Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
            Enzyme.Active(2shape), Enzyme.Active(x))[1] == (0.0, 0.0)
        @test Enzyme.autodiff(Enzyme.Reverse, inverse, Enzyme.Active,
            Enzyme.Active(shape), Enzyme.Active(0.7), Enzyme.Active(x))[1] ==
            (0.0, 0.0, 0.0)
    end
    for endpoint in (:logcdf, :logccdf, :cdf, :ccdf)
        f = prepare(getproperty(S.chi, endpoint); have=(:nu,:x), want=endpoint)
        g = prepare(getproperty(S.chi_squared, endpoint); have=(:nu,:x), want=endpoint)
        for shape in shapes, x in (-1.0, 0.0, 0.5, 1.0, 2.0)
            @test isequal(outcome(f, 2shape, x), outcome(g, 2shape, abs(x) * x))
        end
    end
    # 1/X ~ Gamma(shape, rate = scale): each log tail is gamma's other one,
    # the same gamma tail call at scale / x.
    for (endpoint, reflected) in ((:logcdf, :logccdf), (:logccdf, :logcdf))
        h = prepare(getproperty(S.inverse_gamma, endpoint);
            have=(:shape,:scale,:x), want=endpoint)
        k = prepare(getproperty(S.gamma, reflected); have=(:shape,:rate,:x), want=reflected)
        for shape in shapes, x in (0.5, 1.0, 2.0)
            @test isequal(outcome(h, shape, 1.0, x), outcome(k, shape, 1.0, 1 / x))
        end
    end
    q = prepare(S.chi.quantile; have=(:nu,:p), want=:quantile)
    q_squared = prepare(S.chi_squared.quantile; have=(:nu,:p), want=:quantile)
    for shape in shapes, p in (0.3, 0.9)
        expected = outcome(q_squared, 2shape, p)
        @test isequal(outcome(q, 2shape, p),
            expected isa Float64 ? outcome(sqrt, expected) : expected)
    end
end

# At an observation of ±Inf or NaN the zero slope also needs Enzyme's select
# repairs. LLVM computes the discarded arm anyway, such as log(x) at x = NaN in
# chi_squared or (x - location) / scale at x = Inf in student_t, and Enzyme
# without these repairs reverses it as 0 * Inf = NaN in the x or scale slot
# (skill enzyme-use, "Reverse NaN through guarded arithmetic"). The repairs are
# on Enzyme's dogfood line, and RK does not route around a backend defect
# (CONTRIBUTING.md, "Derivative authority"). With registered Enzyme 0.13.221
# that NaN is recorded as broken, and only at those observations.
const SELECT_REPAIRS = (:select_strong_zero, :select_nonfinite_products, :strong_zero_rules)
const select_repaired = isdefined(Enzyme, :has_dogfood_repair) &&
    all(Enzyme.has_dogfood_repair, SELECT_REPAIRS)

function check_rejection(density, params, i)
    # Nonintegers expose finite wrong answers that poles of loggamma hide.
    for bad in (-Inf, -2.5, -1.5, -0.5, -0.0, 0.0, NaN), x in (-1.0, 0.0, 1.0, Inf, NaN)
        args = (Base.setindex(params, bad, i)..., x)
        @test density(args...) == -Inf
        derivatives = Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
            Enzyme.Active.(args)...)[1]
        zero_slope = all(iszero, derivatives)
        if zero_slope || select_repaired || isfinite(x)
            @test zero_slope
        else
            @test_broken zero_slope
        end
    end
end

@testset "invalid positive parameters reject with zero gradient" begin
    for (object, constructor, haves, params) in cases
        density = prepare(object.logpdf; have=(haves..., :x), want=:logpdf)
        for i in eachindex(haves)
            haves[i] === :location && continue
            @testset "$constructor $(haves[i])" begin
                check_rejection(density, params, i)
            end
        end
    end
    standard = prepare(S.standard_student_t.logpdf; have=(:nu, :z), want=:logpdf)
    check_rejection(standard, (2.7,), 1)
end

@testset "a negative log parameter still represents a positive value" begin
    for (object, constructor, haves, params) in cases
        indices = findall(p -> p in (:scale, :mu, :theta, :k), haves)
        @testset "$constructor log_$(haves[i])" for i in indices
            linked = Base.setindex(haves, Symbol(:log_, haves[i]), i)
            density = prepare(object.logpdf; have=(linked..., :x), want=:logpdf)
            values = Base.setindex(params, -1.5, i)
            args = (values..., 1.0)
            oracle(a...) = D.logpdf(constructor(Base.setindex(a[1:end-1], exp(a[i]), i)...), a[end])
            @test density(args...) ≈ oracle(args...)
            derivatives = Enzyme.autodiff(Enzyme.Reverse, density, Enzyme.Active,
                Enzyme.Active.(args)...)[1]
            for j in eachindex(args)
                @test derivatives[j] ≈ difference(oracle, args, j) rtol=3e-5 atol=2e-7
            end
            for j in eachindex(haves)
                (j == i || haves[j] === :location) && continue
                check_rejection(density, values, j)
            end
        end
    end
    # A finite log scale can exponentiate to zero. At shape 2 and x = 1
    # the inverse gamma log density is 2log_scale - exp(log_scale).
    inverse = prepare(S.inverse_gamma.logpdf; have=(:shape, :log_scale, :x), want=:logpdf)
    @test inverse(2.0, -800.0, 1.0) == -1600.0
    @test Enzyme.autodiff(Enzyme.Reverse, inverse, Enzyme.Active,
        Enzyme.Active(2.0), Enzyme.Active(-800.0), Enzyme.Active(1.0))[1][2] == 2.0
end

@testset "log tails beyond probability range" begin
    for endpoint in (:logpdf,:logcdf,:logccdf)
        f = prepare(getproperty(S.standard_student_t,endpoint);have=(:nu,:z),want=endpoint)
        for z in (-40.0,-1.0,0.0,1.0,40.0)
            @test f(Inf,z) ≈ getproperty(D,endpoint)(D.Normal(),z)
        end
    end
    # Analytic independent controls: Cauchy = T(1), BetaPrime(1,1), F(2,2).
    for object in (S.beta_prime, S.f_dist)
        ports = object === S.beta_prime ? (:alpha,:beta,:x) : (:nu1,:nu2,:x)
        shapes = object === S.beta_prime ? (1.0,1.0) : (2.0,2.0)
        for endpoint in (:logpdf,:logcdf,:logccdf)
            f = prepare(getproperty(object,endpoint);have=ports,want=endpoint)
            for x in (1e-200,1e-20,1.0,1e20,1e200)
                expected = setprecision(BigFloat, 1024) do
                    b = BigFloat(x)
                    Float64(endpoint === :logpdf ? -2log1p(b) :
                        endpoint === :logcdf ? log(b)-log1p(b) : -log1p(b))
                end
                @test f(shapes...,x) ≈ expected atol=1e-12 rtol=2e-14
            end
        end
    end
    for endpoint in (:logcdf,:logccdf)
        t = prepare(getproperty(S.standard_student_t, endpoint);have=(:nu,:z),want=endpoint)
        for z in (-1e200,-1e20,-1.0,0.0,1.0,1e20,1e200)
            expected = setprecision(BigFloat, 1024) do
                b = BigFloat(z)
                p = b < 0 ? atan(-inv(b))/big(pi) : 1-atan(inv(b))/big(pi)
                Float64(log(endpoint === :logcdf ? p : 1-p))
            end
            @test t(1.0,z) ≈ expected atol=1e-12 rtol=2e-14
        end
    end
    upper = prepare(S.gumbel.logccdf;have=(:location,:scale,:x),want=:logccdf)
    @test upper(0.0,1.0,1000.0) == -1000.0
    @test Enzyme.autodiff(Enzyme.Reverse, upper, Enzyme.Active,
        Enzyme.Const(0.0), Enzyme.Const(1.0), Enzyme.Active(1000.0))[1][3] == -1.0
end

@testset "inverse Gaussian tails retain the scaled-normal difference" begin
    f = prepare(S.inverse_gaussian.logccdf; have=(:mu,:lambda,:x), want=:logccdf)
    for (mu,lambda) in ((1.0,1.0),(1.3,0.7),(1.0,1e-200)),
        x in (0.03,1.0,128.0,130.0,1e6,1e20,1e200)
        expected = setprecision(BigFloat, 1536) do
            m,l,y = BigFloat.((mu,lambda,x))
            u = sqrt(l/(2y))
            a,b = u*(y/m-1),u*(y/m+1)
            Float64(-a^2-log(big(2)) + log(SpecialFunctions.erfcx(a)-SpecialFunctions.erfcx(b)))
        end
        @test Base.invokelatest(f,mu,lambda,x) ≈ expected rtol=3e-13 atol=2e-12
    end
    # Both sides of the large-a series branch, including the active endpoint.
    for x in (128.0,130.0,1e6)
        derivative = Enzyme.autodiff(Enzyme.Reverse,f,Enzyme.Active,
            Enzyme.Const(1.0),Enzyme.Const(1.0),Enzyme.Active(x))[1][3]
        h = 1e-5*x
        fd = (f(1.0,1.0,x+h)-f(1.0,1.0,x-h))/(2h)
        @test derivative ≈ fd rtol=2e-8
    end
end

@testset "general beta log-tail normalization" begin
    # Broader than the original Student-t slice: independent library values
    # across both shape axes, including integer-shape termination points.
    for a in (0.05,0.5,1.,2.,10.,100.,1000.), b in (0.05,0.5,1.,3.,10.,100.,1000.),
        x in (1e-10,1e-4,0.1,0.4,0.5,0.9,1-1e-4,1-1e-10), upper in (false,true)
        got = S._beta_log_tail(a,b,log(x),log1p(-x),SpecialFunctions.logbeta(a,b),upper)
        probability = SpecialFunctions.beta_inc(a,b,x)[upper ? 2 : 1]
        if probability > 1e-200
            @test got ≈ log(probability) atol=5e-11 rtol=5e-11
        end
        @test !isnan(got)
    end
end
end
