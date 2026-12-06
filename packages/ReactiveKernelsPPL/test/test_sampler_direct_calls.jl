module SamplerDirectCallTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme

# `q(u)` and `sampler_value_and_gradient!(q, g, u)` enter the prepared kernel
# and gradient directly when the caller runs in the latest world:
# no `Base.invokelatest` and no boxed value. A
# caller in an older world cannot see what the build or the caller itself
# defined after it started, so it keeps the `invokelatest` path; the direct
# path must never be taken there. Both answer `-Inf` (gradient `NaN`) at a
# `ReactiveKernels.NumericalFailure`.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const PPL = ReactiveKernelsPPL

const RATE = @rkppl begin
    theta ~ Uniform(0, 1)
    k ~ Binomial(n, theta)
end

const NONCENTRED = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    z[1:J] .~ Normal.(0, 1)
    theta = mu .+ tau .* z
    y .~ Normal.(theta, sigma)
end

const GROUPS = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    @plate for j in eachindex(y)
        theta[j] ~ Normal(mu, tau)
        y[j] ~ Normal(theta[j], sigma[j])
    end
end

# Measured from the latest world, which is never older than the query.
_measure(f::F) where {F} = (f(); f(); @allocated f())
_density_allocations(q, u) = _measure(() -> q(u))
_kernel_allocations(q, u) = _measure(() -> q.kernel(u))
_gradient_allocations(q, g, u) = _measure(() -> sampler_value_and_gradient!(q, g, u))
_ad_allocations(q, g, u) = _measure(() -> ad_value_and_gradient!(q.ad, g, u))

@testset "sampler calls from the latest world allocate nothing of their own" begin
    cases = (
        RATE(; n = 12) | (; k = 5),
        NONCENTRED(; J = 4, sigma = [1.5, 0.8, 2.0, 1.1]) | (; y = [0.4, -1.2, 2.3, 0.1]),
        GROUPS(; sigma = [1.5, 0.8, 2.0]) | (; y = [0.4, -1.2, 2.3]),
    )
    for plan in cases
        built = build_kernel(plan)
        n = built.layout.total
        u = [0.1 * sin(k) for k in 1:n]
        q = prepare_sampler(built, plan, u; backend = BACKEND, warm = true)
        g = zeros(n)
        value, returned = sampler_value_and_gradient!(q, g, u)
        @test returned === g
        @test (value, g) == Base.invokelatest(ad_value_and_gradient!, q.ad, zeros(n), u)
        @test q(u) == value == Base.invokelatest(q.kernel, u)
        @test Base.invokelatest(_density_allocations, q, u) == 0
        @test Base.invokelatest(_kernel_allocations, q, u) == 0
        @test Base.invokelatest(_gradient_allocations, q, g, u) == 0
        @test Base.invokelatest(_ad_allocations, q, g, u) == 0
    end
end

# A helper evaluated by the caller is newer than the caller's compiled code,
# so the query must be called through the latest world there.
function _caller_evaluated(u, failing)
    mod = Module(gensym(:CallerEvaluated))
    Core.eval(mod, :(using ReactiveKernels, ReactiveKernelsPPL))
    Core.eval(mod, :(location(m) = m > 1.5 ?
        throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m)) : 2m))
    model = Core.eval(mod, :(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(location(mu), 1.0)
    end))
    plan = model() | (; y = [0.3, -0.1, 0.5])
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    older = !PPL._sampler_direct(q)
    g = zeros(1)
    value, _ = sampler_value_and_gradient!(q, g, u)
    gradient = copy(g)
    failed_value, _ = sampler_value_and_gradient!(q, g, failing)
    return (; q, older, density = q(u), value, gradient, failed_density = q(failing),
            failed_value, failed_gradient = copy(g))
end

@testset "a caller that evaluated code first calls through the latest world" begin
    u, failing = [0.4], [2.0]
    r = _caller_evaluated(u, failing)
    @test r.older
    y = [0.3, -0.1, 0.5]
    mu = u[1]
    expected = -mu^2 / 2 - log(2pi) / 2 + sum(-(y .- 2mu) .^ 2 ./ 2 .- log(2pi) / 2)
    @test r.density ≈ expected
    @test r.value ≈ expected
    @test r.gradient ≈ [-mu + sum(2 .* (y .- 2mu))]
    @test r.failed_density == -Inf
    @test r.failed_value == -Inf && all(isnan, r.failed_gradient)
    # From the latest world the same query enters directly and allocates
    # nothing of its own. This gradient allocates, so compare with it.
    @test r.q(u) == r.density
    @test Base.invokelatest(_density_allocations, r.q, u) <=
          Base.invokelatest(_kernel_allocations, r.q, u)
    g = zeros(1)
    @test Base.invokelatest(_gradient_allocations, r.q, g, u) <=
          Base.invokelatest(_ad_allocations, r.q, g, u)
end

# A kernel and gradient whose value type inference cannot see: the public calls
# still return a `Float64` value, as the barrier path's `value` field made them.
struct HiddenValueGradient end
function ReactiveKernels.ad_value_and_gradient!(::HiddenValueGradient, g, u)
    g[1] = 2u[1]
    return (Base.inferencebarrier(u[1]^2), g)
end
_hidden_value_density(u) = Base.inferencebarrier(u[1]^2)

@testset "an uninferred value still returns a Float64" begin
    q = SamplerQuery(_hidden_value_density, HiddenValueGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    @test Base.return_types(q, (Vector{Float64},)) == [Float64]
    @test Base.return_types(sampler_value_and_gradient!,
        (typeof(q), Vector{Float64}, Vector{Float64})) == [Tuple{Float64,Vector{Float64}}]
    @test q(u) == 0.4^2
    @test sampler_value_and_gradient!(q, g, u) == (0.4^2, [0.8])
    @test Base.invokelatest(_gradient_allocations, q, g, u) <=
          Base.invokelatest(_ad_allocations, q, g, u)
end

# Hiding the whole pair also hides the layout of its unboxed Float64 field.
# Extracting it through dynamically dispatched `first` would add another box.
struct HiddenPairGradient end
Base.@noinline function ReactiveKernels.ad_value_and_gradient!(::HiddenPairGradient, g, u)
    g[1] = 2u[1]
    return Base.inferencebarrier((u[1]^2, g))
end

@testset "an uninferred pair adds no value box" begin
    q = SamplerQuery(_hidden_value_density, HiddenPairGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    value, returned = Base.invokelatest(sampler_value_and_gradient!, q, g, u)
    @test value === 0.4^2
    @test returned === g
    @test g == [0.8]
    @test Base.invokelatest(_gradient_allocations, q, g, u) <=
          Base.invokelatest(_ad_allocations, q, g, u)
end

# The value field on the old barrier path converted other real types. Keep
# that behavior on the direct path, including an uninferred return value.
struct Float32ValueGradient end
function ReactiveKernels.ad_value_and_gradient!(::Float32ValueGradient, g, u)
    g[1] = 2u[1]
    return (Base.inferencebarrier(Float32(u[1]^2)), g)
end

@testset "the direct gradient preserves value conversion" begin
    q = SamplerQuery(_hidden_value_density, Float32ValueGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    value, returned = Base.invokelatest(sampler_value_and_gradient!, q, g, u)
    @test value === Float64(Float32(u[1]^2))
    @test returned === g
    @test g == [0.8]
end

# A caller may still be in the preparation world after redefining a helper.
# It must see the latest method just as the original public barrier did.
_changed_in_caller(u) = u[1]^2
struct ChangedInCallerGradient end
function ReactiveKernels.ad_value_and_gradient!(::ChangedInCallerGradient, g, u)
    g[1] = 2u[1]
    return (_changed_in_caller(u), g)
end
function _redefine_and_call(q, u)
    @eval _changed_in_caller(u) = throw(
        ReactiveKernels.ODESolveFailure("test solver", :Unstable, u[1]))
    g = zeros(length(u))
    value, _ = sampler_value_and_gradient!(q, g, u)
    return (; direct = PPL._sampler_direct(q), density = q(u), value, g)
end

@testset "a still-running caller sees a post-preparation redefinition" begin
    q = SamplerQuery(_changed_in_caller, ChangedInCallerGradient(), (; total = 1))
    u = [0.4]
    @test q(u) == u[1]^2
    result = _redefine_and_call(q, u)
    @test !result.direct
    @test result.density == -Inf
    @test result.value == -Inf
    @test all(isnan, result.g)
end

# Folds over a generator inside a plate cell and inside a scan step: at this
# version the build evaluates them as closures, which defines methods newer
# than the function that builds, prepares and calls.
const GENERATOR_CELL = @rkppl begin
    b ~ Normal(0, 1)
    @plate for j in eachindex(y)
        m = sum(b * x[t, j] for t in 2:H)
        y[j] ~ Normal(m, 1)
    end
end

const GENERATOR_STEP = @rkppl begin
    r ~ LogNormal(0, 0.3)
    @scan begin
        p[1] = 1.0
        for t in 2:T
            p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
        end
    end
    y .~ Normal.(p, 1.0)
end

function _built_and_called(plan, u)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    older = !PPL._sampler_direct(q)
    g = zeros(length(u))
    value, _ = sampler_value_and_gradient!(q, g, u)
    return (; q, older, density = q(u), value, gradient = copy(g))
end

@testset "generator folds built, prepared and called in one function" begin
    x = [0.1 * i + 0.05 * j for i in 1:5, j in 1:3]
    ycell = [0.3, -0.2, 0.6]
    cell = GENERATOR_CELL(; x, H = 5) | (; y = ycell)
    w = [0.5, 0.3, 0.2, 0.1, 0.05]
    ystep = [1.0, 0.6, 0.5, 0.4, 0.3, 0.3]
    step = GENERATOR_STEP(; T = 6, w) | (; y = ystep)
    for (plan, u, expected) in (
            (cell, [0.7], function (u)
                b = u[1]
                -b^2 / 2 - log(2pi) / 2 + sum(1:3) do j
                    m = sum(b * x[t, j] for t in 2:5)
                    -(ycell[j] - m)^2 / 2 - log(2pi) / 2
                end
            end),
            (step, [0.2], function (u)
                r = exp(u[1])
                p = ones(6)
                for t in 2:6
                    p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
                end
                lp = -log(r) - log(0.3) - log(2pi) / 2 - (u[1] / 0.3)^2 / 2 + u[1]  # LogNormal(0, 0.3) at r = exp(u), with its Jacobian u
                lp + sum(-(ystep .- p) .^ 2 ./ 2 .- log(2pi) / 2)
            end))
        r = _built_and_called(plan, u)
        @test r.older
        @test r.density ≈ expected(u)
        @test r.value ≈ expected(u)
        step_size = 1e-6
        finite = (expected(u .+ step_size) - expected(u .- step_size)) / 2step_size
        @test r.gradient[1] ≈ finite rtol = 1e-5
        @test r.q(u) == r.density
    end
end

# A method the program calls, redefined after preparation: a caller in the
# new world runs the new method, as `Base.invokelatest` would, and its
# numerical failure is still a point outside the support.
_redefined_location(m) = 2m
const REDEFINED = @rkppl begin
    mu ~ Normal(0, 1)
    y .~ Normal.(_redefined_location(mu), 1.0)
end

@testset "a redefinition after preparation is seen by later callers" begin
    plan = REDEFINED() | (; y = [0.3, -0.1, 0.5])
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.4]; backend = BACKEND)
    @test isfinite(Base.invokelatest(q, [2.0]))
    @eval _redefined_location(m) = m > 1.5 ?
        throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m)) : 2m
    @test Base.invokelatest(q, [2.0]) == -Inf
    value, g = Base.invokelatest(sampler_value_and_gradient!, q, zeros(1), [2.0])
    @test value == -Inf && all(isnan, g)
    @test isfinite(Base.invokelatest(q, [0.4]))
end

end
