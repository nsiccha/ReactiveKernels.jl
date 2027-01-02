module BoundStatisticsStreamedSumTests

using ReactiveKernels, Test
using ReactiveKernels.LogExpFunctions: logsumexp
const RK = ReactiveKernels

@kernel both_last(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                  a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(p)
    neighbour = sum(q)
    return (total, neighbour)
end

@kernel log_first(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                  a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = logsumexp(p)
    neighbour = sum(q)
    return (total, neighbour)
end

@kernel log_last(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                  a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    neighbour = sum(q)
    total = logsumexp(p)
    return (neighbour, total)
end

@kernel three_last(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                   a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    r = plate(x, m) do xi, mi
        abs(xi + mi)
    end
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(p)
    second = sum(r)
    neighbour = sum(q)
    return (total, second, neighbour)
end

# The sum of p moves to its plate. The `logsumexp` of r stays and reads stored cells.
@kernel sum_and_log(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                    a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    r = plate(x, m) do xi, mi
        abs(xi + mi)
    end
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(p)
    second = logsumexp(r)
    neighbour = sum(q)
    return (total, second, neighbour)
end

# Two different reductions of p become one loop that returns both. It reads stored cells.
@kernel competing(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                  a::Float64, b::Float64, log_s::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    s = exp(log_s)
    p = plate(y, m) do yi, mi
        abs((yi - mi) / s) - log(s)
    end
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(p)
    second = logsumexp(p)
    neighbour = sum(q)
    return (total, second, neighbour)
end

# The trace makes the reduction itself observable, independently of
# when the first plate computes its cells.
const trace = Symbol[]
struct Recorded <: Real
    x::Float64
end
Base.zero(::Type{Recorded}) = Recorded(0.0)
function Base.:+(x::Recorded, y::Recorded)
    push!(trace, :add)
    Recorded(x.x + y.x)
end
function record(t)
    push!(trace, :write)
    t
end
function check(t)
    push!(trace, :check)
    t < 0 && throw(ArgumentError("between plate and sum"))
    t
end

@kernel between(x::Vector{Float64}, y::Vector{Float64}, other::Vector{Float64},
                a::Float64, b::Float64, t::Float64, sigma::Float64) = begin
    m = a .+ b .* x
    p = plate(y, m) do yi, mi
        Recorded(abs(yi - mi))
    end
    wrote = record(t)
    checked = check(wrote)
    q = plate(other, m) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total = sum(p)
    neighbour = sum(q)
    return (total, checked, neighbour)
end

function observe(k, t)
    empty!(trace)
    result = try
        k(0.0, 0.0, t, 1.0)
    catch e
        e isa ArgumentError || rethrow()
        e.msg
    end
    (result, copy(trace))
end

data() = let x = Float64.(1:1000), y = repeat([1.,-1.,-1.,1.,2.,-2.,-2.,2.],125)
    (; x, y, other = 2 .* y)
end
const args = (0.0, 0.0, 0.0, 1.0)

function call_bytes(k, args)
    k(args...)
    @allocated k(args...)
end

@testset "sums ahead of the second plate's fitted region" begin
    @testset "$name wants $(join(want, ", "))" for (name, want) in (
            (:both_last, (:total,:neighbour)),
            (:both_last, (:p,:total,:neighbour)),
            (:three_last, (:total,:second,:neighbour)),
            (:sum_and_log, (:total,:second,:neighbour)),
            (:competing, (:total,:second,:neighbour)))
        spec = getfield(@__MODULE__, name)
        bound = data()
        k = prepare(spec; want, bound)
        rows = prepare(spec; want, bound, bound_statistics = false)
        expected = name === :three_last ? (1500., 500500., -5000.) :
                   name === :sum_and_log ? (1500., logsumexp(bound.x), -5000.) :
                   name === :competing ? (1500., logsumexp(abs.(bound.y)), -5000.) :
                   (:p in want) ? (abs.(bound.y), 1500., -5000.) : (1500., -5000.)
        @test k(args...) == expected
        @test count(r -> r.op isa RK._LSRegion, k.plan.recipes) == 1
        arrays = count("_plate_similar_output", string(code_expr(k)))
        stored = :p in want || name in (:competing, :sum_and_log)
        @test stored ? arrays > 0 : arrays == 0
        # Only a wanted p takes memory, as without the fit.
        name in (:competing, :sum_and_log) || @test call_bytes(k, args) == call_bytes(rows, args)
        # The outer plan owns the streamed sum immediately after its plate.
        at(name) = findfirst(r -> any(v -> v.name === name, r.outputs), k.plan.recipes)
        name === :competing || @test at(:total) == at(:p) + 1
        name === :three_last && @test at(:second) == at(:r) + 1
        bound.other[1] = NaN
        @test last(k(args...)) === -5000.0
    end
end

# A `logsumexp` is faster over stored cells, so it stays where it was written.
@testset "logsumexp across either edge of a fitted region" begin
    for (spec, index) in ((log_first, 2), (log_last, 1))
        bound = data()
        k = prepare(spec; bound)
        rows = prepare(spec; bound, bound_statistics = false)
        reference = rows(args...)
        @test k(args...) === reference
        @test reference[index] === -5000.0
        @test reference[3-index] ≈ logsumexp(abs.(bound.y))
        @test occursin("_plate_similar_output", string(code_expr(k)))
        bound.other[1] = NaN
        @test isnan(rows(args...)[index])
        @test k(args...)[index] === -5000.0
    end
end

@testset "a write and an exception keep the order of the streamed sum" begin
    bound = data()
    rows = prepare(between; bound, bound_statistics = false)
    k = prepare(between; bound)
    @test any(r -> r.op isa RK._LSRegion, k.plan.recipes)
    for t in (1.0, -1.0)
        reference = observe(rows, t)
        observed = observe(k, t)
        @test last(observed) == last(reference)
        @test t > 0 ? first(observed) === first(reference) : first(observed) == first(reference)
        value, events = reference
        if t > 0
            @test value === (Recorded(1500.), t, -5000.)
        else
            @test value == "between plate and sum"
        end
        @test length(events) > 2
        @test events[end-1:end] == [:write, :check]
        @test all(==(:add), events[1:end-2])
    end
    bound.other[1] = NaN
    @test last(first(observe(k, 1.0))) === -5000.0
end

end
