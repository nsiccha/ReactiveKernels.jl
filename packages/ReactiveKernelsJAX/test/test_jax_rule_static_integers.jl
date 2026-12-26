module JAXRuleStaticIntegerTests
# A derivative rule's JAX helpers take traced arguments, so a prepared integer
# known while tracing (a `StaticInt`) reaches them as a JAX value. Before, a
# count the rule returns from a branch arm (`count = product ? m : zero(m)` in
# `_logrising_value`) raised "cond branch outputs must have the same pytree
# structure" (snag jax-logrising-co-bb43c92a). Derivatives are checked against
# the analytic rising-factorial partials, `digamma(a + m) - digamma(a)`.
using ReactiveKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: beta_binomial, loggamma
import Distributions, SpecialFunctions
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# A rule's argument makes the prepared count a `StaticInt`; in a Float32
# module an `Int` is one whatever reads it.
@kernel increment(x::Float64, n::Int) = begin
    a = exp(x)
    value = loggamma(a + n) - loggamma(a)
    return value
end
# The reported model: a ~ Normal(0, 1), y ~ BetaBinomial(n, logistic(a), b)
# with the trial count as data and as a literal. The observed count is a
# rising factorial's count too.
@kernel counted(u::Vector{Float64}, n::Int, b::Float64, y::Int) = begin
    a = u[1]
    w = exp(a)
    alpha = w / (1.0 + w)
    lp = -0.5 * a^2 - 0.5 * log(2pi) + beta_binomial(n, alpha, b).logpdf(y)
    return lp
end
@kernel literal(u::Vector{Float64}, b::Float64, y::Int) = begin
    a = u[1]
    w = exp(a)
    alpha = w / (1.0 + w)
    lp = -0.5 * a^2 - 0.5 * log(2pi) + beta_binomial(5, alpha, b).logpdf(y)
    return lp
end
# A `derivative_rule` whose primal returns its integer input from a branch.
@kernel scaled_graph(x::Float64, n::Int, dx::Float64, bar::Float64) = begin
    k = x > 0 ? n : zero(n)
    y = k * x
    tangent = k * dx
    xbar = k * bar
    return y, tangent, xbar
end
const scaled = derivative_rule(scaled_graph; primal = :y, directions = (x = :dx, n = nothing),
    tangent = :tangent, covector = :bar, cotangents = (x = :xbar, n = nothing),
    name = :static_count_rule)
@kernel scaled_call(x::Float64, n::Int) = begin
    value = scaled(x, n)
    return value
end

dlogrising(a, m) = SpecialFunctions.digamma(a + m) - SpecialFunctions.digamma(a)
function counted_reference(u, n, b, y)
    a = u[1]
    alpha = exp(a) / (1 + exp(a))
    value = Distributions.logpdf(Distributions.Normal(0, 1), a) +
        Distributions.logpdf(Distributions.BetaBinomial(n, alpha, b), y)
    dalpha = dlogrising(alpha, y) - dlogrising(alpha + b, n)
    value, -a + alpha * (1 - alpha) * dalpha
end
prepared_entry(src, key) =
    (m = match(Regex("\"" * key * "\": (StaticInt|np\\.asarray)\\("), string(src));
     m === nothing ? nothing : m.captures[1])

@testset "a rule's integer argument known while tracing reaches it as a JAX value" begin
    sources = Dict(
        :increment => jax_source(increment; have = (:x, :n), want = :value, data = (:n,)),
        :increment32 => jax_source(increment; have = (:x, :n), want = :value, data = (:n,),
                                   float_type = Float32),
        :counted => jax_source(counted; have = (:u, :n, :b, :y), want = :lp, data = (:n, :b, :y)),
        :literal => jax_source(literal; have = (:u, :b, :y), want = :lp, data = (:b, :y)),
        :scaled => jax_source(scaled_call; have = (:x, :n), want = :value, data = (:n,)))
    for key in (:increment, :increment32, :scaled)
        @test prepared_entry(sources[key], "n") == "StaticInt"
    end
    @test prepared_entry(sources[:counted], "n") == "StaticInt"
    @test prepared_entry(sources[:literal], "y") == "StaticInt"
    # The rule's call converts the count; its helpers' branch is unchanged.
    @test occursin("jnp.asarray(m, dtype=jnp.int64)", string(sources[:increment]))
    # Without 64-bit mode an `Int` is JAX's default integer (`_jax_int_dtype`).
    @test occursin("jnp.asarray(m, dtype=int)", string(sources[:increment32]))
    @test occursin("jnp.asarray(n, dtype=jnp.int64)", string(sources[:scaled]))
    if rk_jax_available()
        native = prepare(increment; have = (:x, :n), want = :value)
        for (x, n) in ((0.2, 5), (-1.3, 40), (3.0, 1), (0.5, 0))
            a = exp(x)
            want = SpecialFunctions.loggamma(a + n) - SpecialFunctions.loggamma(a)
            got = rk_jax_evaluate(sources[:increment], :kernel, (x, n); prepare = :arguments, grad = :joint)
            @test got.joint_value ≈ native(x, n) rtol = 1e-14
            @test got.joint_value ≈ want rtol = 1e-12 atol = 1e-14
            @test got.grad ≈ a * dlogrising(a, n) rtol = 1e-12 atol = 1e-14
            got32 = rk_jax_evaluate(sources[:increment32], :kernel, (x, n); prepare = :arguments, grad = :joint)
            @test got32.joint_value ≈ want rtol = 1e-5 atol = 1e-6
            @test got32.grad ≈ a * dlogrising(a, n) rtol = 1e-5 atol = 1e-6
        end
        counted_native = prepare(counted; have = (:u, :n, :b, :y), want = :lp)
        literal_native = prepare(literal; have = (:u, :b, :y), want = :lp)
        for u in ([0.2], [-1.7], [4.0])
            for (n, y) in ((5, 2), (40, 33), (5, 0))
                value, derivative = counted_reference(u, n, 2.0, y)
                got = rk_jax_evaluate(sources[:counted], :kernel, (u, n, 2.0, y);
                                      prepare = :arguments, grad = :joint)
                @test got.joint_value ≈ counted_native(u, n, 2.0, y) rtol = 1e-14
                @test got.joint_value ≈ value rtol = 1e-12
                @test only(got.grad) ≈ derivative rtol = 1e-10 atol = 1e-12
            end
            value, derivative = counted_reference(u, 5, 2.0, 2)
            got = rk_jax_evaluate(sources[:literal], :kernel, (u, 2.0, 2);
                                  prepare = :arguments, grad = :joint)
            @test got.joint_value ≈ literal_native(u, 2.0, 2) rtol = 1e-14
            @test got.joint_value ≈ value rtol = 1e-12
            @test only(got.grad) ≈ derivative rtol = 1e-10 atol = 1e-12
        end
        scaled_native = prepare(scaled_call; have = (:x, :n), want = :value)
        for (x, n) in ((0.7, 5), (-0.4, 3))
            got = rk_jax_evaluate(sources[:scaled], :kernel, (x, n); prepare = :arguments, grad = :joint)
            @test got.joint_value == scaled_native(x, n)
            @test got.grad == (x > 0 ? n : 0)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
