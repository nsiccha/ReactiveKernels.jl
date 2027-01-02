# One Poisson count bound outside a plate: preparation computes its log factorial, and a call
# none. A count that is negative or no whole number gives `-Inf`, and nothing is computed for it.
module BoundCountsTests

using Test, ReactiveKernels, MutatingFunctions
using ReactiveKernelsDistributionKernels.DistributionKernelSources: poisson
import ReactiveKernelsJS

# A count that says how often its factorial is asked for: the law computes it as
# `loggamma(observed + 1.0)`, and adds to the count nowhere else.
const ASKED = Ref(0)
struct Count{T<:Real} <: Real
    n::T
end
Base.:+(a::Count, b::Float64) = (ASKED[] += 1; a.n + b)
Base.:*(a::Count, b::Float64) = a.n * b
Base.isfinite(a::Count) = isfinite(a.n)
# Whether the law takes the count for a whole number.
const IS_WHOLE = Ref(true)
Base.floor(a::Count) = Count(IS_WHOLE[] ? floor(a.n) : a.n - 0.5)
Base.:(==)(a::Count, b::Count) = a.n == b.n
Base.:(==)(a::Count, b::Int) = a.n == b
Base.:<(a::Int, b::Count) = a < b.n
Base.:<=(a::Int, b::Count) = a <= b.n
Base.:>=(a::Count, b::Int) = a.n >= b
Base.Float64(a::Count) = Float64(a.n)
Base.promote_rule(::Type{<:Count}, ::Type{T}) where {T<:Real} = T
@kernel counted(y, m::Float64) = begin lp::Float64 = poisson(m).logpdf(y) end
@kernel counted_log_rate(y, m::Float64) = begin lp::Float64 = poisson(; log_rate = m).logpdf(y) end

# Zero has a branch without the factorial.
const COUNTS = ((11, 1), (1, 1), (0, 0), (-1, 0), (11.0, 1), (11.5, 0), (-1.5, 0), (NaN, 0))
@testset "the factorial of a bound count, $kernel" for kernel in (counted, counted_log_rate)
    free = prepare(kernel)
    for (n, times) in COUNTS
        y = Count(n)
        ASKED[] = 0
        bound = prepare(kernel; bound = (; y))
        @test ASKED[] == times
        ASKED[] = 0
        values = map(bound, (0.5, 7.3, Inf))
        @test ASKED[] == 0
        @test all(isequal.(values, map(m -> free(y, m), (0.5, 7.3, Inf))))
        # The same count for each call would be asked for its factorial each time.
        ASKED[] = 0
        free(y, 7.3)
        @test ASKED[] == times
    end
end

# The law's own condition changes after binding. A call gives the density or `-Inf`, and never a
# number made with what stands for a factorial that was not computed, also where the law is
# called in an arm.
@kernel counted_in_arm(y, m::Float64) = begin lp::Float64 = y >= 0 ? poisson(m).logpdf(y) : -m end
@testset "a law's condition that changes after binding, $kernel" for kernel in (counted, counted_log_rate, counted_in_arm)
    y = Count(11)
    density = prepare(kernel)(y, 1.5)
    @test isfinite(density)
    for taken in (false, true)
        IS_WHOLE[] = taken
        bound = prepare(kernel; bound = (; y))
        @test bound(1.5) == (taken ? density : -Inf)
        IS_WHOLE[] = !taken
        @test bound(1.5) in (density, -Inf)
    end
    IS_WHOLE[] = true
end

@kernel whole(y::Int, m::Float64) = begin lp::Float64 = poisson(m).logpdf(y) end
@kernel whole_log_rate(y::Int, m::Float64) = begin lp::Float64 = poisson(; log_rate = m).logpdf(y) end
@kernel part(y::Float64, m::Float64) = begin lp::Float64 = poisson(m).logpdf(y) end
@kernel part_log_rate(y::Float64, m::Float64) = begin lp::Float64 = poisson(; log_rate = m).logpdf(y) end
const WHOLE, PARTS = (11, -1, 0, 1, 11), (11.0, 11.5, -1.0, 0.0, -0.0, NaN, Inf, -Inf, 11.0)
const RATES = (0.0, -0.0, 1e-10, 1.5, 7.3, Inf, -Inf, NaN, -1.0)
# A value, or the type of what is thrown.
outcome(f, args...) = try f(args...) catch err; typeof(err) end
@testset "values of a bound count, $kernel" for (kernel, counts) in
        ((whole, WHOLE), (whole_log_rate, WHOLE), (part, PARTS), (part_log_rate, PARTS))
    free, cache = prepare(kernel), PreparationCache()
    for y in counts
        # The same kernel prepared alone, without allocations, and for one count after another.
        for bound in (prepare(kernel; bound = (; y)), prepare_nonallocating(kernel; bound = (; y)), prepare!(cache, kernel; bound = (; y)))
            @test all(isequal(outcome(bound, m), outcome(free, y, m)) for m in RATES)
        end
    end
end

@testset "a bound count in JavaScript" begin
    for y in (11, 0, -1)
        bound = prepare(whole; bound = (; y))
        source = ReactiveKernels.js_source(bound; name = :density)
        ReactiveKernelsJS.default_node() === nothing && (@test_skip "no node on the PATH"; continue)
        for (m, outcome) in zip((0.5, 7.3), ReactiveKernels.js_run(source, :density, [(0.5,), (7.3,)]))
            @test outcome.error === nothing
            @test outcome.value ≈ bound(m) rtol = 1e-14
        end
    end
end

end
