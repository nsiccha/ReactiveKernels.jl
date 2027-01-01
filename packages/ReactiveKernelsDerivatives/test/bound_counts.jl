# The value and the slope of a law at one bound count, outside a plate. The two are a block with an
# `if` on the count, and preparation computes the log factorial of its arm.
module BoundCounts
using Test, ReactiveKernels, MutatingFunctions
using ReactiveKernelsDerivatives
using ReactiveKernelsDistributionKernels.DistributionKernelSources: poisson, loggamma
include(joinpath(@__DIR__, "..", "..", "ReactiveKernelsDistributionKernels", "test", "prepared_program_calls.jl"))
using .PreparedProgramCalls: calls_of

@kernel whole(y::Int, m::Float64) = begin lp::Float64 = poisson(m).logpdf(y) end
@kernel whole_log_rate(y::Int, m::Float64) = begin lp::Float64 = poisson(; log_rate = m).logpdf(y) end
@kernel part(y::Float64, m::Float64) = begin lp::Float64 = poisson(m).logpdf(y) end
@kernel part_log_rate(y::Float64, m::Float64) = begin lp::Float64 = poisson(; log_rate = m).logpdf(y) end

# What a call allocates. Its result is kept, and the call stays a call.
@noinline kept_call(f::F, args::T) where {F,T} = f(args...)
bytes(f::F, args::T) where {F,T} = (kept_call(f, args); @allocated Base.donotdelete(kept_call(f, args)))
same(a, b) = all(isequal(x, y) || x == y for (x, y) in zip(a, b))
@testset "a bound count, $density" for (density, log_rate, counts) in ((whole, false, (11, -1, 0, 1, 11)),
        (whole_log_rate, true, (11, -1, 0, 1, 11)), (part, false, (11.0, 11.5, -1.0, 0.0, NaN, 11.0)),
        (part_log_rate, true, (11.0, 11.5, -1.0, 0.0, NaN, 11.0)))
    gradient = gradient_kernel(density; active = :m, want = :lp)
    want = (:lp, :m_bar)
    free, cache = prepare(gradient; want), PreparationCache()
    @test length(calls_of(loggamma, free)) == 1
    for y in counts
        alone = prepare(gradient; want, bound = (; y))
        @test isempty(calls_of(loggamma, alone))
        own, again = prepare_nonallocating(gradient; want, bound = (; y)), prepare!(cache, gradient; want, bound = (; y))
        @test bytes(own, (7.3,)) == 0
        for bound in (alone, own, again, prepare_nonallocating(again))
            @test all(same(bound(m), free(y, m)) for m in (1e-10, 0.5, 1.5, 7.3, Inf))
        end
        # The slopes by hand, and `-Inf` with slope 0 for what is no count.
        m = log_rate ? log(7.3) : 7.3
        lp, slope = alone(m)
        isinteger(y) && y >= 0 ? (@test slope ≈ (log_rate ? y - 7.3 : y / 7.3 - 1) rtol = 1e-14) : (@test lp == -Inf && slope == 0)
    end
end

# The slope of a kernel that calls one with a bound count is written from the source of that one.
# Its branch reads a local of the function that defines it, here under the name of a constant too.
const offset = (; a = [100.0, 200.0], least = 50)
function capturing_counts()
    offset = (; a = [0.5, 1.5], least = 0)
    @kernel in_arm(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? x * offset.a[1] - loggamma(n + 1.0) : -x end
    @kernel in_condition(x::Float64, n::Int) = begin y::Float64 = n >= offset.least ? x - loggamma(n + 1.0) : -x end
    @kernel in_nested(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? (x > offset.a[1] ? x * offset.a[2] - loggamma(n + 1.0) : x) : -x end
    @kernel in_sequence(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? (let s = x * offset.a[1]; s * s - loggamma(n + 1.0) end) : -x end
    (in_arm, in_condition, in_nested, in_sequence)
end
const IN_ARM, IN_CONDITION, IN_NESTED, IN_SEQUENCE = map(k -> prepare(k; want = :y, bound = (; n = 3)), capturing_counts())
@kernel calls_in_arm(x::Float64) = begin y::Float64 = IN_ARM(x) + 2.0 * x end
@kernel calls_in_condition(x::Float64) = begin y::Float64 = IN_CONDITION(x) + 2.0 * x end
@kernel calls_in_nested(x::Float64) = begin y::Float64 = IN_NESTED(x) + 2.0 * x end
@kernel calls_in_sequence(x::Float64) = begin y::Float64 = IN_SEQUENCE(x) + 2.0 * x end
@testset "a caller of a bound count, $name" for (name, kernel, value, slope) in (("arm", calls_in_arm, 0.65, 0.5),
        ("condition", calls_in_condition, 1.3, 1.0), ("nested", calls_in_nested, 1.95, 1.5), ("sequence", calls_in_sequence, 0.65^2, 0.65))
    y, x_bar = prepare(gradient_kernel(kernel; active = :x, want = :y); want = (:y, :x_bar))(1.3)
    @test y ≈ value - loggamma(4.0) + 2.6 rtol = 1e-14
    @test x_bar ≈ slope + 2.0 rtol = 1e-14
end

# A condition that also reads something else than the count. Binding asks it once, and every call
# of the value and slope keeps to that answer. Binding the same count again asks it again.
const ASKED, LEAST = Ref(0), Ref(0)
reaches(y) = (ASKED[] += 1; y >= LEAST[])
@kernel from_least(y::Int, m::Float64) = begin lp::Float64 = reaches(y) ? y * log(m) - m - loggamma(y + 1.0) : -m end
@testset "a condition that changes between bindings" begin
    gradient, want, cache = gradient_kernel(from_least; active = :m, want = :lp), (:lp, :m_bar), PreparationCache()
    LEAST[] = 0
    density = prepare(gradient; want)(11, 7.3)
    @test density[2] ≈ 11 / 7.3 - 1 rtol = 1e-14
    for bind in (() -> prepare(gradient; want, bound = (; y = 11)), () -> prepare_nonallocating(gradient; want, bound = (; y = 11)),
            () -> prepare!(cache, gradient; want, bound = (; y = 11)))
        bound = map((0, 20, 0)) do least
            LEAST[], ASKED[] = least, 0
            f = bind()
            @test ASKED[] == 1
            f
        end
        for least in (0, 20)
            LEAST[], ASKED[] = least, 0
            @test map(f -> same(f(7.3), density), bound) == (true, false, true)
            @test bound[2](7.3) == (-7.3, -1.0)
            @test ASKED[] == 0
        end
    end
end
end
