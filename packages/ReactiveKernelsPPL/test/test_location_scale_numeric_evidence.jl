module LocationScaleNumericEvidenceTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
import SpecialFunctions
const PPL = ReactiveKernelsPPL
const DKS = PPL.DistributionKernelSources

# Independent MPFR probability and analytic location derivative. The tested
# intervals are central, with widths greater than the direct-path threshold.
function normal_interval_reference(lo, hi, location, scale)
    setprecision(BigFloat, 256) do
        m, s = BigFloat(location), BigFloat(scale)
        a, b = (BigFloat(lo) - m) / s, (BigFloat(hi) - m) / s
        upper(z) = SpecialFunctions.erfc(z / sqrt(big(2))) / 2
        mass = upper(a) - upper(b)
        phi(z) = exp(-z * z / 2) / sqrt(2big(pi))
        Float64(log(mass)), Float64((phi(a) - phi(b)) / (s * mass))
    end
end

const INTERVALS = @rkppl begin
    m ~ Normal(0.0, 10.0)
    y .~ interval_censored.(Normal.(m, s), hi)
end

@testset "owned Normal evidence promotes runtime bounds at its ports" begin
    for (lower, upper, scale) in (([-1, 0, 2], [1, 2, 3], 1.25f0),
            (Float32[-1.25, 0.125, 1.5], Float32[-0.25, 0.625, 2.25], 0.75f0))
        original = deepcopy((lower, upper, scale))
        bound = INTERVALS(; s = scale, hi = upper) | (; y = lower)
        built = build_kernel(bound)
        density = prepare_query(built, bound, :sampler)
        pointwise = prepare_query(built, bound, :pointwise)
        observations = prepare_query(built, bound, :observations)
        sampler = prepare_sampler(built, bound, unconstrain(built.layout, (; m = 0.2));
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        for location in (0.2, -0.35)
            u = unconstrain(built.layout, (; m = location))
            refs = [normal_interval_reference(lo, hi, location, scale)
                    for (lo, hi) in zip(lower, upper)]
            prior = -log(2pi) / 2 - log(10.0) - location^2 / 200
            Base.invokelatest() do
                @test pointwise(u).y ≈ first.(refs) rtol = 2e-12 atol = 2e-13
                @test density(u) ≈ prior + sum(first, refs) rtol = 2e-12 atol = 2e-13
                value, gradient = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
                @test value ≈ prior + sum(first, refs) rtol = 2e-12 atol = 2e-13
                @test only(gradient) ≈ sum(last, refs) - location / 100 rtol = 2e-11 atol = 2e-12
                @test observations(u).y.scale === scale
            end
        end
        @test isequal((lower, upper, scale), original)
    end
end

# A custom endpoint deliberately differs from a Normal with its declared
# location. Its interval must retain the custom tail computation.
@kernel shifted_normal(location::Float64, scale::Float64) = begin
    logcdf(x::Float64)::Float64 = DKS.normal(location + 1.0, scale).logcdf(x)
    logccdf(x::Float64)::Float64 = DKS.normal(location + 1.0, scale).logccdf(x)
end

function interval_expression(law; multiplier = nothing)
    endpoint(method, bound) = Expr(:call,
        Expr(:., Expr(:call, law, :m, 1.0), QuoteNode(method)),
        multiplier === nothing ? bound : :($multiplier * $bound))
    PPL._evidence_logmass(b -> endpoint(:logcdf, b),
                          b -> endpoint(:logccdf, b), :lo, :hi)
end

# These are executed numerical controls, not assertions about an AST's
# spelling. Incorrectly selecting the ordinary Normal coordinates changes
# both their probability and their location derivative.
const TRANSFORMED_INTERVAL = interval_expression(GlobalRef(DKS, :normal); multiplier = 2.0)
const CUSTOM_INTERVAL = interval_expression(GlobalRef(@__MODULE__, :shifted_normal))
@eval @kernel transformed_interval(q::Vector{Float64}, lo::Float64, hi::Float64) = begin
    m = q[1]
    value = $TRANSFORMED_INTERVAL
    return value
end
@eval @kernel custom_interval(q::Vector{Float64}, lo::Float64, hi::Float64) = begin
    m = q[1]
    value = $CUSTOM_INTERVAL
    return value
end

@testset "custom and transformed evidence endpoints keep their coordinates" begin
    lo, hi, location = -0.5, 0.8, 0.2
    for (spec, reference) in (
            (transformed_interval, normal_interval_reference(2lo, 2hi, location, 1.0)),
            (custom_interval, normal_interval_reference(lo, hi, location + 1.0, 1.0)))
        density = prepare(spec; bound = (; lo, hi), want = :value)
        q = [location]
        Base.invokelatest() do
            @test density(q) ≈ first(reference) rtol = 2e-12 atol = 2e-13
            gradient = only(Enzyme.gradient(Enzyme.Reverse, density, q))
            @test only(gradient) ≈ last(reference) rtol = 2e-11 atol = 2e-12
        end
    end
end

end # module
