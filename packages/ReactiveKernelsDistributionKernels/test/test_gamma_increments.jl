module GammaIncrementTests
using Test, ReactiveKernels
using ReactiveKernelsDistributionKernels: DistributionKernelSources
import ReactiveKernelsJS
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, negative_binomial
import Enzyme, SpecialFunctions
import DifferentiationInterface as DI
include(joinpath(@__DIR__, "../../ReactiveKernelsJAX/test/jax_python.jl"))

@kernel increment(a, m) = begin
    value = loggamma(m + a) - loggamma(a)
    return value
end

@kernel reverse_increment(a, m) = begin
    value = SpecialFunctions.loggamma(a) - SpecialFunctions.loggamma(a + m)
    return value
end

const stable_count = prepare(increment; have=(:a,:m), want=:value, bound=(; m=71), simplify=true)
const literal_count = prepare(increment; have=(:a,:m), want=:value, bound=(; m=71), simplify=false)
@kernel stable_first(a::Float64) = begin
    left = stable_count(a)
    right = literal_count(a)
    return (left, right)
end
@kernel literal_first(a::Float64) = begin
    left = literal_count(a)
    right = stable_count(a)
    return (left, right)
end

@kernel supported(a::Float64, m::Int) = begin
    value = a > 0 ? loggamma(a + m) - loggamma(a) : -Inf
    return value
end

@kernel mixed_literals(m) = begin
    value = loggamma(1.5f0 + m) - loggamma(1.5)
    return value
end

module Other
loggamma(x) = 3x
end

@kernel unrelated(a, m) = Other.loggamma(a + m) - Other.loggamma(a)

@kernel scalar_call(a, m) =
    SpecialFunctions.loggamma(a + m) .- SpecialFunctions.loggamma.(a)

@kernel shared_call(a, m) =
    SpecialFunctions.loggamma.(a .+ m) .- SpecialFunctions.loggamma(a)

@kernel gamma_pairs(a::Vector{Float64}, counts::Vector{Int}) = begin
    terms = plate(a, counts) do shape, n
        loggamma(shape + n) - loggamma(shape)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel guarded_counts(counts::Vector{Int}, shapes::Vector{Float64}, p::Float64) = begin
    cells = plate(counts, shapes, Ref(p)) do n, a, prob
        a > 0 && 0 <= prob <= 1 ? negative_binomial(a, prob).logpdf(n) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end

@testset "log-gamma differences in an authored scalar kernel" begin
    ad = DI.AutoEnzyme(; mode=Enzyme.Reverse)
    for (spec, sign) in ((increment, 1), (reverse_increment, -1))
        k = prepare(spec)
        @test occursin("_rk_gamma_increment", string(code_expr(k)))
        @test !occursin("_rk_gamma_increment", string(code_expr(prepare(spec; simplify=false))))
        for a in (1e-5, 2.5, 5e8), m in (0, 1, 4, 32)
            reference = sign * (SpecialFunctions.loggamma(big(a) + m) - SpecialFunctions.loggamma(big(a)))
            slope = sign * (SpecialFunctions.digamma(big(a) + m) - SpecialFunctions.digamma(big(a)))
            @test k(a, m) ≈ reference rtol=2e-14 atol=1e-13
            @test DI.derivative(x -> k(x, m), ad, a) ≈ slope rtol=2e-14 atol=1e-13
            @test DI.derivative(n -> k(a, n), ad, float(m)) ≈ sign * SpecialFunctions.digamma(a + m)
        end
        @test isequal(k(3.1, 0), 0.0)
        for (a, m) in ((2.0, 40), (2.0, 0.3), (2.0, -1), (-1.5, 70))
            @test k(a, m) == sign * (SpecialFunctions.loggamma(a + m) - SpecialFunctions.loggamma(a))
        end
        # From a shape of 256 on, a fractional count above 32 and a count below zero
        # take the differenced expansion, which is closer to the exact value than
        # the difference of the two log-gammas.
        for (a, m) in ((512.0, 71.5), (512.0, -70))
            exact = sign * (SpecialFunctions.loggamma(big(a) + m) - SpecialFunctions.loggamma(big(a)))
            @test k(a, m) ≈ exact rtol=4e-16
        end
        # A shape of another number type keeps the difference as written: its
        # value and its type where the written function takes that type
        # (`SpecialFunctions.loggamma`), and the `MethodError` of a function that
        # declares `Float64` (the laws' `loggamma`, ReactiveKernels 0.1.443).
        literal = prepare(spec; simplify=false)
        outcome(f, a, m) = try f(a, m) catch err; err end
        for (a, m) in ((big"2.5", big"1.3"), (1.3 + im, 0.5), (2.5f0, 4f0), (1000f0, 16f0))
            got, written = outcome(k, a, m), outcome(literal, a, m)
            if written isa Exception
                @test spec === increment
                @test written isa MethodError && got isa MethodError
            else
                @test spec === reverse_increment
                @test got == written && typeof(got) == typeof(written)
            end
        end
        if spec === reverse_increment
            @test k(2.5f0, 4f0) isa Float32
            @test k(2.5f0, 4f0) ≈ sign * sum(log, 2.5f0:5.5f0)
        end
        @test_throws DomainError k(-0.5, 0.2)
    end
    guarded = prepare(supported)
    @test guarded(-0.5, 1) == -Inf
    @test iszero(DI.derivative(x -> guarded(x, 1), ad, -0.5))
    mixed = prepare(mixed_literals)
    @test mixed(2.0) === loggamma(1.5f0 + 2.0) - loggamma(1.5)
    @test !occursin("_rk_gamma_increment", string(code_expr(mixed)))
    @test prepare(unrelated)(2.0, 3) == 9.0
    @test_throws MethodError prepare(scalar_call)([2.0, 3.0], [2, 4])
    shared = prepare(shared_call)
    @test !occursin("_rk_gamma_increment", string(code_expr(shared)))
    @test shared(2.0, [2, 64]) ≈ SpecialFunctions.loggamma.([4.0, 66.0])
    for counts in (Int[], [0, 2, 5], [1, 32, 33, 70])
        shapes = [1.5 + i for i in eachindex(counts)]
        rows = prepare(gamma_pairs; bound = (; counts))
        @test rows(shapes) ≈ sum((sum(j -> log(a + j), 0:n-1; init=0.0)
                                  for (a, n) in zip(shapes, counts)); init=0.0)
        @test DI.gradient(rows, ad, shapes) ≈
            [sum(j -> inv(a + j), 0:n-1; init=0.0) for (a, n) in zip(shapes, counts)]
    end
end

@testset "a bound branch retains the stable shape increment" begin
    counts = [1, 0, 3, 2]
    shapes = [1e9, 2.3, 4.7, 1e8]
    p = 1 - 1e-10
    k = prepare(guarded_counts; bound = (; counts, p))
    reference = sum(zip(shapes, counts)) do (a, n)
        sum(j -> log(big(a) + j), 0:n-1; init = big"0") -
            SpecialFunctions.loggamma(big(n) + 1) + big(a) * log(big(p)) + n * log1p(-big(p))
    end
    @test k(shapes) ≈ Float64(reference) atol=3e-13 rtol=0
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    slopes = [sum(j -> inv(a + j), 0:n-1; init=0.0) + log(p) for (a, n) in zip(shapes, counts)]
    @test DI.gradient(k, ad, shapes) ≈ slopes atol=1e-13
    invalid = prepare(guarded_counts; bound = (; counts = [-2], p))
    @test invalid([-1.0]) == -Inf
    @test DI.gradient(invalid, ad, [-1.0]) == [0.0]

    source = jax_source(guarded_counts; have = (:counts, :shapes, :p), want = :total,
                        data = (:counts, :p))
    @test occursin("_logrising_product", string(source))
    if rk_jax_available()
        result = rk_jax_evaluate(source, :kernel, (shapes, counts, p); prepare = true, grad = true)
        @test result.value ≈ Float64(reference) atol=3e-13 rtol=0
        @test result.grad ≈ slopes atol=1e-13
        inactive = rk_jax_evaluate(source, :kernel, ([-1.0], [-2], p); prepare = true, grad = true)
        @test inactive.value == -Inf
        @test inactive.grad == [0.0]

        prob = prevfloat(1.0)
        ns = [1, 64, 65, 200]
        wide_shapes = [exp(40.0), exp(40.0), exp(40.0), 2048.0]
        wide = rk_jax_evaluate(source, :kernel, (wide_shapes, ns, prob); prepare = true, grad = true)
        expected = sum(zip(wide_shapes, ns)) do (a, n)
            sum(j -> log(big(a) + j), 0:n-1) - SpecialFunctions.loggamma(big(n) + 1) +
                big(a) * log(big(prob)) + n * log1p(-big(prob))
        end
        @test wide.value ≈ Float64(expected) rtol=4eps()
        for (got, a, n) in zip(wide.grad, wide_shapes, ns)
            @test got ≈ Float64(sum(j -> inv(big(a) + j), 0:n-1) + log(big(prob))) rtol=8eps()
        end
    end
end

@testset "a native caller preserves its prepared children's arithmetic" begin
    a = exp2(62.0)
    ad = DI.AutoEnzyme(; mode=Enzyme.Reverse)
    @test literal_count(a) == 0.0
    @test stable_count(a) ≈ Float64(sum(i -> log(big(a) + i), 0:70))
    for (spec, l, r) in ((stable_first, stable_count, literal_count),
                         (literal_first, literal_count, stable_count)), simplify in (false, true)
        k = prepare(spec; have=(:a,), want=(:left,:right), simplify)
        @test @inferred(k(a)) == (l(a), r(a))
        for (project, child) in ((first, l), (last, r))
            @test DI.derivative(x -> project(k(x)), ad, a) == DI.derivative(child, ad, a)
        end
        # The reverse of a combined call can accumulate its terms in a
        # different order from subtracting two separately computed slopes.
        @test DI.derivative(x -> -(k(x)...), ad, a) ==
            DI.derivative(x -> l(x) - r(x), ad, a)
    end
end

@testset "small increments at large finite shapes" begin
    k = prepare(increment)
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    # A written difference takes the shared graph at a Float64 shape only; the
    # graph's own value and slope keep the increment at Float32 shapes too.
    for a in [2.0^e for e in 20:60], m in (1, 3, 32)
        value = sum(j -> log(big(a) + j), 0:m-1)
        slope = sum(j -> inv(big(a) + j), 0:m-1)
        @test k(a, m) ≈ Float64(value) rtol=8eps() atol=0
        @test DI.derivative(x -> k(x, m), ad, a) ≈ Float64(slope) rtol=8eps() atol=0
    end
    for (T, threshold) in ((Float64, ReactiveKernels._LOGRISING_LARGE64),
                           (Float32, ReactiveKernels._LOGRISING_LARGE32))
        for a in [T(2)^e for e in 20:60], m in (1, 3, 32)
            value = sum(j -> log(big(a) + j), 0:m-1)
            slope = sum(j -> inv(big(a) + j), 0:m-1)
            got, partial = ReactiveKernels._logrising_joint(a, m)
            @test got ≈ T(value) rtol=8eps(T) atol=0
            @test partial ≈ T(slope) rtol=8eps(T) atol=0
        end
        for a in (prevfloat(threshold), threshold, nextfloat(threshold), floatmax(T)), m in (1, 32, 64)
            value = sum(j -> log(big(a) + j), 0:m-1)
            slope = sum(j -> inv(big(a) + j), 0:m-1)
            got, partial = ReactiveKernels._logrising_joint(a, m)
            @test got ≈ T(value) rtol=8eps(T) atol=0
            @test partial ≈ T(slope) rtol=8eps(T) atol=0
            if T === Float64 && m == 64 && a > threshold
                @test k(a, m) ≈ T(value) rtol=8eps(T) atol=0
                @test DI.derivative(x -> k(x, m), ad, a) ≈ T(slope) rtol=8eps(T) atol=0
            end
        end
    end
    @test k(exp(40.0), 0) === 0.0
    @test isnan(k(Inf, 1))

    # At this shape a + 1 == a, although the log of the rising factorial is 40.
    a, p = exp(40.0), prevfloat(1.0)
    law = prepare(guarded_counts; bound = (; counts = [1], p))
    reference = Float64(log(big(a)) + big(a) * log(big(p)) + log1p(-big(p)))
    @test law([a]) ≈ reference atol=1e-14 rtol=0
    @test only(DI.gradient(law, ad, [a])) ≈ inv(a) + log(p) rtol=4eps() atol=0
end

@testset "whole counts across the product boundary" begin
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    rising = ReactiveKernels._rk_logrising
    for T in (Float32, Float64), a in (prevfloat(T(256)), T(256), T(2048), T(1e7), floatmax(T)),
            m in (63, 64, 65, 71, 400)
        value = sum(j -> log(big(a) + j), 0:m-1)
        slope = sum(j -> inv(big(a) + j), 0:m-1)
        @test rising(a, m) ≈ T(value) rtol=16eps(T)
        # The rule's reverse at an active Float32 argument fails on `main`
        # (`ReverseRuleReturnError`, snag `owned-scalar-rul-6574116b`); its
        # slope at a Float32 shape is read from the graph's own function.
        if T === Float64
            @test DI.derivative(x -> rising(x, m), ad, a) ≈ T(slope) rtol=20eps(T)
        else
            @test last(ReactiveKernels._logrising_joint(a, m)) ≈ T(slope) rtol=20eps(T)
        end
    end
    # Too many factors to multiply. At a = 2^62 the shifted argument is
    # three times the shape and the leading digamma difference is log(3).
    a, m = 2.0^62, typemax(Int64)
    @test rising(a, m) ≈ Float64(SpecialFunctions.loggamma(big(a) + m) -
                                 SpecialFunctions.loggamma(big(a))) rtol=4eps()
    @test DI.derivative(x -> rising(x, m), ad, a) ≈ log(3) rtol=4eps()
    @test DI.derivative(n -> rising(1024.0, n), ad, 71.0) ≈ SpecialFunctions.digamma(1095.0)

    law = prepare(extract(negative_binomial; have=(:r, :p, :observed), want=:logpdf))
    p = prevfloat(1.0)
    for t in (20.0, 30.0, 40.0), n in (63, 64, 65, 71, 200)
        r = exp(big(t))
        expected = sum(j -> log(r + j), 0:n-1) - sum(j -> log(big(j)), 1:n) +
            r * log(big(p)) + n * log1p(-big(p))
        expected_dt = sum(j -> r / (r + j), 0:n-1) + r * log(big(p))
        f(z) = law(exp(z), p, n)
        @test f(t) ≈ Float64(expected) atol=2e-12 rtol=0
        @test DI.derivative(f, ad, t) ≈ Float64(expected_dt) rtol=8eps()
    end
end

# Below a shape of 256 the product runs through one chunk of factors, where it
# is no slower than two log-gammas; a longer count takes the two log-gammas.
# From 256 on the product keeps the whole range. The value and the value with
# its slope take the same path, so both return the same value.
@testset "the rising factorial multiplies through one chunk below a shape of 256" begin
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    multiplies = ReactiveKernels._logrising_multiply_domain
    cut = ReactiveKernels._LOGRISING_SHORT_MAX
    @test cut == 32
    for a in (0.3, 1.5, 37.5, prevfloat(256.0))
        @test multiplies(a, cut) && !multiplies(a, cut + 1) && !multiplies(a, 64)
    end
    @test multiplies(256.0, 33) && multiplies(2048.0, 64) && !multiplies(2048.0, 65)
    rising = ReactiveKernels._rk_logrising
    for a in (1e-3, 0.3, 1.5, 37.5, prevfloat(256.0), 256.0, 300.0), m in (0, 1, 31, 32, 33, 40, 64, 65, 71)
        value = sum(j -> log(big(a) + j), 0:m-1; init = big(0.0))
        slope = sum(j -> inv(big(a) + j), 0:m-1; init = big(0.0))
        @test rising(a, m) ≈ Float64(value) rtol=32eps() atol=4eps()
        got, partial = ReactiveKernels._logrising_joint(a, m)
        @test got === rising(a, m)
        @test partial ≈ Float64(slope) rtol=32eps()
        @test DI.derivative(x -> rising(x, m), ad, a) ≈ Float64(slope) rtol=32eps()
    end
end

# The shape in its log coordinate. An ordinary shape is its own leading
# factor; a shape below the smallest normal number has the factor taken out as
# `log_r`, so the mass and its derivative stay finite where the shape rounds
# to zero. Both forms meet at the boundary.
@testset "a negative-binomial shape in its log coordinate" begin
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    law = prepare(extract(negative_binomial; have=(:log_r, :p, :observed), want=:logpdf))
    p = 0.35
    boundary = log(floatmin(Float64))
    for t in (-800.0, -745.2, prevfloat(boundary), boundary, nextfloat(boundary), -700.0, -30.0,
            -1.0, 0.0, 0.4, 3.0, 30.0), n in (0, 1, 5, 32, 33, 40, 64, 65, 71)
        r = exp(big(t))
        expected = sum(j -> log(r + j), 0:n-1; init = big(0.0)) -
            sum(j -> log(big(j)), 1:n; init = big(0.0)) + r * log(big(p)) + n * log1p(-big(p))
        expected_dt = sum(j -> r / (r + j), 0:n-1; init = big(0.0)) + r * log(big(p))
        f(z) = law(z, p, n)
        @test f(t) ≈ Float64(expected) rtol=64eps() atol=1e-12
        @test DI.derivative(f, ad, t) ≈ Float64(expected_dt) rtol=64eps() atol=1e-300
    end
    # The shape changes its formula once more, where its logarithm is near 703.
    # The slope at that very number was 0.
    large = log(floatmax(Float64)) - log(log(floatmax(Float64)))
    # The closure reads a name that is set once: Enzyme refuses a boxed variable.
    near_one = prevfloat(1.0)
    for t in (prevfloat(large), large, nextfloat(large)), n in (0, 3, 70)
        r = exp(big(t))
        expected_dt = sum(j -> r / (r + j), 0:n-1; init = big(0.0)) + r * log(big(near_one))
        @test DI.derivative(z -> law(z, near_one, n), ad, t) ≈ Float64(expected_dt) rtol=1e-12
    end
    source = jax_source(negative_binomial.logpdf; have=(:log_r, :p, :observed), want=:logpdf)
    if rk_jax_available()
        q = prevfloat(1.0)
        result = rk_jax_evaluate(source, :kernel, (large, q, 3); grad = true)
        @test result.value ≈ law(large, q, 3) rtol=1e-12
        @test result.grad ≈ Float64(exp(big(large)) * log(big(q))) rtol=1e-12
    end
end

# Three more places hold a value at a limit. At the limit itself the slope was
# that of the constant.
@testset "slopes where a law reaches a limit of Float64" begin
    ad = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    limit = log(floatmax(Float64))
    # The negative binomial's penalty r * log(p) is the largest number.
    law, p = prepare(negative_binomial.logpdf; have=(:log_r, :p, :observed), want=:logpdf), 0.3
    t = limit - log(-log(p))
    while t + log(-log(p)) < limit; t = nextfloat(t); end
    while t + log(-log(p)) > limit; t = prevfloat(t); end
    @test t + log(-log(p)) == limit
    f(z) = law(z, p, 0)
    @test DI.derivative(f, ad, t) ≈ DI.derivative(f, ad, prevfloat(t)) rtol=1e-12
    # The largest Weibull shape that is a number itself.
    x = prevfloat(1.0)
    density = prepare(DistributionKernelSources.weibull.logpdf; have=(:log_k, :theta, :x), want=:logpdf)
    for s in (prevfloat(limit), limit, nextfloat(limit))
        power = exp(big(s)) * log(big(x))
        @test DI.derivative(z -> density(z, 1.0, x), ad, s) ≈ Float64(1 + power * (1 - exp(power))) rtol=1e-12
    end
    # The displacement of a location-scale law by the smallest scale it splits.
    moved(s) = DistributionKernelSources._standardized_logscale(5.0e-324, s)
    @test DI.derivative(moved, ad, -2limit) ≈ -moved(-2limit) rtol=1e-12
end

@testset "JavaScript evaluates the shared log-gamma increment inside a law" begin
    a, p = exp(40.0), prevfloat(1.0)
    law = negative_binomial.logpdf
    have = (:r, :p, :observed)
    source = ReactiveKernels.js_source(law; have, want=:logpdf)
    if ReactiveKernelsJS.default_node() !== nothing
        run(src, cases) = ReactiveKernels.js_run(src, :kernel, cases)
        for (spec, sign) in ((increment, 1), (reverse_increment, -1))
            js = ReactiveKernels.js_source(spec; types=(Float64, Float64))
            cases = [(a, 64.0), (a, 71.0), (2048.0, 200.0), (2.5, -1.0), (3.2, 0.5)]
            for ((shape, m), result) in zip(cases, run(js, cases))
                expected = isinteger(m) && m > 0 ?
                    sum(j -> log(big(shape) + j), 0:Int(m)-1) :
                    SpecialFunctions.loggamma(big(shape) + m) - SpecialFunctions.loggamma(big(shape))
                @test result.error === nothing
                @test result.value ≈ Float64(sign * expected) rtol=8eps()
            end
        end
        cases = [(a, p, 71), (a, p, -1), (-1.5, p, 71)]
        values = run(source, cases)
        @test all(r -> r.error === nothing, values)
        @test values[1].value ≈ -29.147578179892047 atol=2e-12 rtol=0
        @test values[2].value == values[3].value == -Inf

        bound = prepare(law; have, want=:logpdf, bound=(; p, observed=71))
        bound_value = only(run(ReactiveKernels.js_source(bound), [(a,)]))
        @test bound_value.error === nothing
        @test bound_value.value ≈ values[1].value atol=2e-12 rtol=0

        # Here r + 71 rounds back to r, so the literal log-gamma difference
        # is exactly zero and the two preparation settings are observable.
        r = exp2(62.0)
        for simplify in (false, true), data in ((;), (; p, observed=71))
            k = prepare(law; have, want=:logpdf, bound=data, simplify)
            args = isempty(data) ? (r, p, 71) : (r,)
            got = only(run(ReactiveKernels.js_source(k), [args]))
            @test got.error === nothing
            @test got.value ≈ k(args...) atol=2e-12 rtol=0
        end
    else
        @test_skip false
    end
end
end
