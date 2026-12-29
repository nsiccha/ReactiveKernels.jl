module AdditiveEndpointTests
using Test, ReactiveKernels

ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel parts(a::Float64) = begin
    score(x::Float64)::Float64 = x > 0 ? sin(a + x) - log(x) : -Inf
end

ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel guarded(a::Float64) = begin
    score(x::Float64)::Float64 = a > 0 ? sin(a) + log(x) : -Inf
end

ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel routes(a::Float64) = begin
    b::Float64 = exp(a)
    @recipe a::Float64 = log(b)
    score(x::Float64)::Float64 = begin
        total::Float64 = sin(a) + log(x)
        @recipe total::Float64 = sin(log(b)) + log(x)
        return total
    end
end

ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel different(a::Float64) = begin
    b::Float64 = exp(a)
    @recipe a::Float64 = log(b)
    score(x::Float64)::Float64 = begin
        total::Float64 = a + log(x)
        @recipe total::Float64 = log(b * x)
        return total
    end
end

# Two producers whose fixed terms differ only in the type of a written number, and so in value.
typed(x, ::Int) = x
typed(x, ::Float64) = 2x
ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel two_types(a::Float64) = begin
    b::Float64 = exp(a)
    score(x::Float64)::Float64 = begin
        total::Float64 = sin(a) + typed(x, 1)
        @recipe total::Float64 = (sin(log(b)) - x * (b / b)) + typed(x, 1.0)
        return total
    end
end
ReactiveKernels.@additive_endpoints score (kernel, offset) (x,) @kernel one_type(a::Float64) = begin
    b::Float64 = exp(a)
    score(x::Float64)::Float64 = begin
        total::Float64 = sin(a) + typed(x, 1.0)
        @recipe total::Float64 = sin(log(b)) + typed(x, 1.0)
        return total
    end
end

@testset "additive projections preserve data and parameter guards" begin
    full = prepare(parts.score; have = (:a, :x), want = :score)
    k = prepare(parts.kernel; have = (:a, :x), want = :kernel)
    z = prepare(parts.offset; have = (:x,), want = :offset)
    for x in (-1.0, 0.0, 0.2, 3.0)
        @test k(0.7, x) + z(x) == full(0.7, x)
        @test z(x) == (x > 0 ? -log(x) : 0.0)
    end
    # A logarithm guarded by a live parameter cannot run when data binds.
    k = prepare(guarded.kernel; have = (:a, :x), want = :kernel)
    z = prepare(guarded.offset; have = (:x,), want = :offset)
    @test k(-1.0, -1.0) == -Inf
    @test z(-1.0) == 0.0
    @test_throws DomainError k(1.0, -1.0)
end

@testset "alternative recipes and explicit returns" begin
    # `two_types` has no fixed term in common (row 0711l8p).
    for (spec, offset) in ((routes, log(1.5)), (different, 0.0), (two_types, 0.0), (one_type, 3.0))
        z = prepare(spec.offset; have = (:x,), want = :offset)
        @test z(1.5) == offset
        for (name, value) in ((:a, 0.7), (:b, exp(0.7)))
            k = prepare(spec.kernel; have = (name, :x), want = :kernel)
            full = prepare(spec.score; have = (name, :x), want = :score)
            @test k(value, 1.5) + z(1.5) ≈ full(value, 1.5)
        end
    end
end
end
