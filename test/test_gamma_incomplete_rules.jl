using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_evaluate) || include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

module GammaIncompleteRuleTests

using ReactiveKernels, Test
import SpecialFunctions, Enzyme
const RK = ReactiveKernels

# (tail, shape a, argument z, log of the tail, its partial in a at a fixed
# log-gamma normalization, its partial in z). The lower tail is log P(a, z) for
# z < a + 1, the upper tail log Q(a, z) for z >= a + 1. Computed with mpmath
# 1.3.0 at 60 digits: the regularized incomplete gamma function, its numerical
# derivative, and digamma(a) added to the shape derivative because the rule
# takes the normalization as its own input. Integer and half-integer shapes
# are included: a library routine takes a finite sum there.
const REFERENCE = [
    (:lower, 0.3, 0.0003, -2.3254128427807899779, -11.44523892671042987, 999.76925392220082902),
    (:lower, 0.3, 0.21, -0.40681798233768660168, -5.0158867829142816233, 1.2134571218811078249),
    (:lower, 0.3, 0.3, -0.31888747757117461008, -4.7099857667407981231, 0.79125929827471884994),
    (:upper, 0.3, 1.3013, -2.8987089799337628779, 0.67627910569660400856, -1.3733545859162003933),
    (:upper, 0.3, 2.4, -4.3134739133406380192, 1.148548290565421215, -1.2273382527800027616),
    (:upper, 0.3, 9.0, -11.702429231916739711, 2.2923835255219701289, -1.0709799098324667763),
    (:lower, 1.0, 0.001, -6.9082552373154707118, -7.9080052928675533971, 999.50008333333192363),
    (:lower, 1.0, 0.7, -0.6863410028083851535, -1.5372315877401218575, 0.9864338636344633852),
    (:lower, 1.0, 1.0, -0.45867514538708189102, -1.2602020107893771142, 0.58197670686932642439),
    (:upper, 1.0, 2.002, -2.0019999999999997797, 1.0551981774875238074, -1.0),
    (:upper, 1.0, 8.0, -8.0, 2.1917211809333352401, -1.0),
    (:upper, 1.0, 30.0, -30.0, 3.4334871204211355006, -1.0),
    (:lower, 1.5, 0.0015, -10.039018049637593361, -7.1691968698638814164, 999.40010286399746742),
    (:lower, 1.5, 1.0499999999999998, -0.80276734083539617473, -0.80025767685706950114, 0.90297957989770947514),
    (:lower, 1.5, 1.5, -0.4969641005694095616, -0.5289044906510326268, 0.5068596654238647635),
    (:upper, 1.5, 2.5024999999999995, -1.763572176140968672, 1.2527233177048183707, -0.85256956658618254711),
    (:upper, 1.5, 12.0, -10.59743594499454158, 2.5649213777387601462, -0.96143483315870270893),
    (:upper, 1.5, 45.0, -42.964954928497246028, 3.8286406169547059162, -0.98912794371004516102),
    (:lower, 2.0, 0.002, -13.123696599616675667, -6.7148303669402139026, 999.33344445925676813),
    (:lower, 2.0, 1.4, -0.89607817258181263964, -0.34095632552426213915, 0.84581925328867370945),
    (:lower, 2.0, 2.0, -0.52088580766434435568, -0.072177931116800622091, 0.45567884185560536945),
    (:upper, 2.0, 3.0029999999999997, -1.6159559199895631874, 1.4148429083364650705, -0.7501873594803896871),
    (:upper, 2.0, 6.0, -4.0540898509446866949, 1.9553691305471816999, -0.85714285714285714286),
    (:upper, 2.0, 60.0, -55.889126135826688751, 4.1110068198238719394, -0.98360655737704918033),
    (:lower, 7.0, 0.007, -43.264201972705885511, -5.1048117127964010636, 999.12508511412259529),
    (:lower, 7.0, 4.8999999999999995, -1.499036153375698287, 1.3265826134543405757, 0.64095000018528334778),
    (:lower, 7.0, 7.0, -0.59731178570283056223, 1.5954812506993781697, 0.27077189403494500405),
    (:upper, 7.0, 8.4, -1.3205340234712664034, 2.3331604178129775877, -0.41093223622544216261),
    (:upper, 7.0, 21.0, -8.9982297546510981475, 3.1048613405667829841, -0.73060170493196855158),
    (:upper, 7.0, 210.0, -184.46776122289767003, 5.3519843190577715601, -0.9715672353308439268),
    (:lower, 31.0, 0.031, -185.80906467167108639, -3.5060564391609064706, 999.03127846301200381),
    (:lower, 31.0, 21.7, -3.3547232131229555107, 2.995634285027430239, 0.50452124992379060695),
    (:lower, 31.0, 31.0, -0.64647731943014406079, 3.2806329808748862247, 0.1364028151514326919),
    (:upper, 31.0, 37.199999999999996, -2.0070584782474161733, 3.6995132065521334528, -0.25616973363067648936),
    (:upper, 31.0, 93.0, -31.29799214909317891, 4.5480146854253167017, -0.68231803344194761033),
    (:upper, 31.0, 248.0, -157.12706486596806323, 5.5179894189298530482, -0.87958146032865872072),
    (:lower, 1000.0, 300.0, -507.98963933001367498, 5.7023556434606356079, 2.3347581328114115421),
    (:lower, 1000.0, 950.0, -2.8994282926292987066, 6.8427533810362202386, 0.066173691356587190984),
    (:lower, 1000.0, 1000.0, -0.68477186329031014615, 6.8822322230802044609, 0.025018802351474003174),
    (:upper, 1000.0, 1200.0, -20.470050520898303881, 7.0948124455144522483, -0.1714242590760753324),
    (:upper, 1000.0, 1500.0, -98.220568183364614566, 7.3151970106427651198, -0.33531384914987842934),
]

# One kernel per rule for the source backends.
@kernel lower_kernel(u::Vector{Float64}) = begin
    total = ReactiveKernels._rk_gamma_log_lower(u[1], u[2], u[3])
    return total
end
@kernel upper_kernel(u::Vector{Float64}) = begin
    total = ReactiveKernels._rk_gamma_log_upper(u[1], u[2], u[3])
    return total
end

rule_and_helper(tail) = tail === :lower ?
    (RK._rk_gamma_log_lower, RK._gamma_log_lower_series) :
    (RK._rk_gamma_log_upper, RK._gamma_log_upper_cf)

@testset "Gamma tail rules: value and partials from one pass" begin
    for (tail, a, z, v, va, vz) in REFERENCE
        rule, helper = rule_and_helper(tail)
        lg = SpecialFunctions.loggamma(a)
        value = rule(a, z, lg)
        cut = derivative_cut(rule, (true, true, true), a, z, lg)
        # The rule's primal is the plain loop, and asking for partials does
        # not change its bits.
        @test value === helper(a, z, lg)
        @test cut[1] === value
        @test value ≈ v rtol = 1e-13 atol = 1e-12
        @test cut[2] ≈ va rtol = 1e-12
        @test cut[3] ≈ vz rtol = 5e-12
        @test cut[4] == -1.0
        # A narrower activity pattern selects a narrower cut of the same graph.
        @test derivative_cut(rule, (true, false, false), a, z, lg) == (value, cut[2])
        @test derivative_cut(rule, (false, true, false), a, z, lg) == (value, cut[3])
    end
end

@testset "Gamma tail rules under Enzyme reverse" begin
    gradient(f, a, z, lg) = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
        Enzyme.Active(a), Enzyme.Active(z), Enzyme.Active(lg))[1]
    for (tail, a, z, v, va, vz) in REFERENCE[1:3:end]
        rule, helper = rule_and_helper(tail)
        lg = SpecialFunctions.loggamma(a)
        from_rule = gradient((a, z, lg) -> rule(a, z, lg), a, z, lg)
        ordinary = gradient((a, z, lg) -> helper(a, z, lg), a, z, lg)
        @test from_rule[1] ≈ va rtol = 1e-12
        @test from_rule[2] ≈ vz rtol = 5e-12
        @test from_rule[3] == -1.0
        # Ordinary Enzyme differentiates the same loops. Its shape derivative
        # of the continued fraction stops when the value has settled, which at
        # an integer shape is early: there it is the less accurate of the two
        # (about 6e-8 from the reference), hence the loose bound.
        @test from_rule[1] ≈ ordinary[1] rtol = 1e-6
        @test from_rule[2] ≈ ordinary[2] rtol = 1e-10
        @test ordinary[3] ≈ -1.0
    end
end

end

# The same graph through `jax_source`: one generated `custom_jvp` adapter per
# rule, whose value and gradient are the joint cut's.
@testset "Gamma tail rules through jax_source" begin
    T = GammaIncompleteRuleTests
    for (spec, rule, points) in (
            (T.lower_kernel, ReactiveKernels._rk_gamma_log_lower, ((0.3, 0.21), (2.0, 1.4), (19.5, 19.5))),
            (T.upper_kernel, ReactiveKernels._rk_gamma_log_upper, ((0.3, 2.4), (2.0, 6.0), (60.4, 90.6))))
        src = jax_source(spec; have = (:u,), want = :total)
        @test count("@jax.custom_jvp", string(src)) == 1
        if rk_jax_available()
            for (a, z) in points
                u = [a, z, T.SpecialFunctions.loggamma(a)]
                cut = derivative_cut(rule, (true, true, true), u...)
                result = rk_jax_evaluate(src, "kernel", (u,); grad = true)
                @test result.value ≈ cut[1] rtol = 1e-13
                @test result.grad ≈ collect(cut[2:end]) rtol = 1e-12
            end
        else
            @test_skip false
        end
    end
end

@testset "Incomplete-beta continued fraction converges early with bit-exact cut parity" begin
    rule = ReactiveKernels._rk_beta_inc_cf
    # Include integer and half-integer shapes `b` where an even numerator vanishes
    # while shape partials still accumulate.
    for (a, b, x) in ((0.5, 1.5, 0.2), (1.5, 0.5, 0.3), (2.5, 3.0, 0.25),
                      (1.0, 4.0, 0.15), (8.2, 9.1, 0.4), (50.0, 0.5, 0.9))
        value = rule(a, b, x)
        cut = derivative_cut(rule, (true, true, true), a, b, x)
        @test value === ReactiveKernels._beta_cf_value(a, b, x)
        @test cut[1] === value
        # Regularized incomplete beta I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * h
        front = exp(a * log(x) + b * log1p(-x) - GammaIncompleteRuleTests.SpecialFunctions.logbeta(a, b)) / a
        @test front * value ≈ GammaIncompleteRuleTests.SpecialFunctions.beta_inc(a, b, x)[1] rtol = 1e-13
        fd_a = (rule(a + 1e-6, b, x) - rule(a - 1e-6, b, x)) / 2e-6
        fd_b = (rule(a, b + 1e-6, x) - rule(a, b - 1e-6, x)) / 2e-6
        fd_x = (rule(a, b, x + 1e-6) - rule(a, b, x - 1e-6)) / 2e-6
        @test cut[2] ≈ fd_a rtol = 1e-6 atol = 1e-8
        @test cut[3] ≈ fd_b rtol = 1e-6 atol = 1e-8
        @test cut[4] ≈ fd_x rtol = 1e-6 atol = 1e-8
    end
end
