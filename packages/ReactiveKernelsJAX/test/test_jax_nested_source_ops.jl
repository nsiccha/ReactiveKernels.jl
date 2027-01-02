module JAXNestedSourceOpTests
# A kernel called inside another kernel's authored loop is embedded there as
# one source operation, translated from its generated body. That body holds
# execution copies of the objects it embeds (`_canonical_embedded`), and the
# copy of a prepared child (a law's `standardized` step in a lazy arm, or a
# child of two outputs under an arm) keeps no plan. `jax_source` translates the
# body with each copy replaced by the object its retained recipe source embeds
# (`_embedded_originals`), as `cpp_source` does, and reads its qualified range
# `1:Base.length(ts)` as a range. Before RK 0.1.605 it refused the first with
# "a prepared kernel of 0 inputs called with 3" and the second with "the loop
# range ... has no JAX translation" (snag jax-source-a-pre-0239076f:
# PreWarmupHMC's first-step search over a chart's frame density).
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")

# A law whose endpoint calls a sibling endpoint inside a lazy arm.
@kernel jn_shifted(location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    squared(x::Float64)::Float64 = begin
        z::Float64 = scale == 0 ? 0.0 : standardized(x)
        z * z
    end
end
@kernel jn_looped_law(a::Float64, b::Float64, ts::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for t in ts
            total += jn_shifted(a, b).squared(log(t))
        end
        total
    end
end
@kernel jn_guarded_looped_law(a::Float64, b::Float64, ts::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for t in ts
            # The else arm takes log(a - t): it must not run for t >= a.
            total += t >= a ? 0.25 : jn_shifted(a, b).squared(log(a - t))
        end
        total
    end
end
# The looping kernels called inside another loop, and one level deeper.
@kernel jn_nested_looped_law(a::Float64, b::Float64, ts::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(ts)
            total += k * jn_looped_law(a, b, ts)
        end
        total
    end
end
@kernel jn_deeply_nested_law(a::Float64, b::Float64, ts::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(ts)
            total += k * jn_nested_looped_law(a, b, ts)
        end
        total
    end
end
@kernel jn_nested_guarded_law(a::Float64, b::Float64, ts::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(ts)
            total += k * jn_guarded_looped_law(a, b, ts)
        end
        total
    end
end
# A child of two outputs called in a lazy arm is prepared on its own, not
# inlined; the arm's loop kernel is called inside another loop.
@kernel jn_two(s::Float64, x::Vector{Float64}) = begin
    lp = sum(x .* s)
    gx = x .+ s
end
@kernel jn_looped_two(s::Float64, x::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(x)
            total += s > 0 ? jn_two(s * k, x)[1] : 0.0
        end
        total
    end
end
@kernel jn_nested_two(s::Float64, x::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(x)
            total += k * jn_looped_two(s, x)
        end
        total
    end
end

# Inside a loop the emitter gets the child's operation as a value. The
# generator is part of its retained source, even though its Julia companion
# now contains a loop with a private accumulator.
@kernel jn_sum(s::Float64, x::Vector{Float64}) = begin
    result = s <= 0.0 ? 0.0 : sum(s * x[i] for i in eachindex(x))
end
@kernel jn_looped_sum(s::Float64, x::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(x)
            total += jn_sum(s * k, x)
        end
        total
    end
end

const LAWS = (jn_looped_law, jn_guarded_looped_law, jn_nested_looped_law,
              jn_deeply_nested_law, jn_nested_guarded_law)
const TWO_INPUTS = (jn_looped_two, jn_nested_two, jn_looped_sum)
fd(f, x; h = 1e-6) = (f(x + h) - f(x - h)) / 2h

@testset "jax_source: a kernel's loop embedded in another kernel's loop" begin
    for spec in (LAWS..., TWO_INPUTS...)
        src = string(jax_source(spec; want = :result))
        @test occursin("def kernel(", src)
        if spec === jn_looped_sum
            @test occursin("jnp.sum(", src)
        end
    end
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON is needed for parity"
    else
        for spec in LAWS
            native = prepare(spec; want = :result)
            src = jax_source(spec; want = :result)
            # A zero scale takes the endpoint's guarded arm, not its prepared
            # child; a = 2.5 reaches the guarded kernel's t >= a arm.
            for a in (0.5, 2.5), b in (0.0, 0.4, 3.0), ts in ([1.0, 2.0, 3.5], [0.25])
                r = rk_jax_evaluate(src, "kernel", (a, b, ts); grad = true)
                @test r.value ≈ native(a, b, ts) rtol = 1e-10
                @test only(r.grad) ≈ fd(u -> native(u, b, ts), a) rtol = 1e-5 atol = 1e-6
            end
        end
        for spec in TWO_INPUTS
            native = prepare(spec; want = :result)
            src = jax_source(spec; want = :result)
            for s in (-0.5, 0.75), x in ([1.0, 2.0, 3.5], [0.25])
                r = rk_jax_evaluate(src, "kernel", (s, x); grad = true)
                @test r.value ≈ native(s, x) rtol = 1e-10
                @test only(r.grad) ≈ fd(u -> native(u, x), s) rtol = 1e-5 atol = 1e-6
            end
        end
    end
end

# A source record called without its operation (a derivative rule's primal
# cut calls a lowering's callables table, which holds the record alone)
# reaches no recipe source, so an execution copy in its body cannot be
# replaced. There is no plan to translate it from: the refusal names the
# kernel by its outputs, instead of as a prepared kernel of 0 inputs called
# with 2.
@testset "jax_source: an execution copy without its source is named" begin
    RK = ReactiveKernels
    copy = RK._execution_copy(RK._ExecutionCopier(), prepare(jn_two; want = (:lp, :gx)))
    @test copy.plan === RK._EXECUTION_PLAN
    ctx = ReactiveKernelsJAX.Context(ReactiveKernelsJAX._JaxModule(), ReactiveKernelsJAX._JaxScope(), nothing, Main,
                         Dict{Symbol,ReactiveKernelsJAX.Operand}(), nothing)
    args = [ReactiveKernelsJAX.Operand("s", Float64, false), ReactiveKernelsJAX.Operand("x", Vector{Float64}, false)]
    @test_throws r"embedded prepared kernel for `lp, gx` \(called with 2 arguments\) is an execution copy" ReactiveKernelsJAX.translate_positional(
        ctx, copy, args)
end

end
