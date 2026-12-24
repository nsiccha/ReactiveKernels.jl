module StatementDrawTests
# A statement of a kernel that draws from one of Julia's random generators is refused.
# `e = randn()` in a plate cell gave every cell one number.
using ReactiveKernels, Random, Test
import Random: randexp
const V = Vector{Float64}

refusal(definition; mod = @__MODULE__) = try
    Core.eval(mod, definition)
    "accepted"
catch e
    e = e isa LoadError ? e.error : e
    e isa ArgumentError ? e.msg : rethrow()
end

@testset "refused: $(draw)" for (draw, definition) in (
    "randn()" => :(@kernel k(x::Float64) = begin e = randn(); y = x + e end),
    "rand()" => :(@kernel k(x::Float64) = x + rand()),
    "Random.randn(3)" => :(@kernel k(x::Float64) = begin y = x .+ Random.randn(3) end),
    "Base.rand(1:6)" => :(@kernel k(x::Float64) = begin y = x + Base.rand(1:6) end),
    "randexp(rng)" => :(@kernel k(rng, x::Float64) = begin y = x + randexp(rng) end),
    "shuffle(x)" => :(@kernel k(x::V) = begin y = shuffle(x) end),
    "randn!(buf)" => :(@kernel k(x::V) = begin y = begin buf = similar(x); randn!(buf); buf .+ x end end),
    "rand.(x)" => :(@kernel k(x::Vector{Int}) = begin y = rand.(x) end),
    "map(randn, n)" => :(@kernel k(n::Vector{Int}) = begin y = map(randn, n) end),
    "randn()" => :(@kernel k(x::V) = begin y = [xi + randn() for xi in x] end),
    "randn()" => :(@kernel k(x::V) = begin y = map(x) do xi; xi + randn(); end end),
    "randn()" => :(@kernel k(xs::V) = begin
        cells = plate(xs) do x
            e = randn()
            x + e
        end
    end),
    "randn(rng)" => :(@kernel k(rng, xs::V) = begin
        path = scan(xs; init = 0.0) do carry, x
            next = carry + x + randn(rng)
            (next, next)
        end
    end),
    "rand(Xoshiro(), 2)" => :(@kernel k(x::Float64) = begin y = x .+ rand(Xoshiro(), 2) end),
    "randn(rng)" => :(@kernel k(seed::Int) = begin rng = Xoshiro(seed); y = randn(rng) end),
    "randn(rng)" => :(@kernel k(rng) = begin y = begin g = rng; randn(rng) end end),
    "rand(Int)" => :(@kernel k(x::Float64, seed = rand(Int)) = begin y = x + seed end),
    "randn(rng)" => :(@kernel k(x::Float64) = begin
        noisy(rng)::Float64 = x + randn(rng)
    end))
    message = refusal(definition)
    @test occursin("`$(draw)` in `", message)
    @test occursin("random_normal(key, i)", message)
end

# These give the same numbers for the same inputs.
@kernel seeded(seed::Int, n::Int) = begin
    direct = randn(Xoshiro(seed), n)
    named = begin rng = Xoshiro(seed); [rand(rng, 1:6) + randn(rng) for _ in 1:n] end
    both = (direct, named)
    return both
end
@kernel keyed(key::Int, n::Int) = begin
    draws = [random_normal(key, i) for i in 1:n]
end
# A name of the kernel, a field, and a quoted name are no draw.
@kernel named(rand, record) = begin
    y = rand(2.0) + record.randn
end
@kernel numbers(rand::Float64, randn = 2 * rand) = begin
    shuffle = max(rand, randn)
    y = +(shuffle, rand)
end
@testset "accepted" begin
    k = prepare(seeded)
    @test k(3, 4) == k(3, 4) != k(4, 4)
    @test first(k(3, 4)) == randn(Xoshiro(3), 4)
    @test prepare(keyed)(7, 3) == random_normals(7, 1, 3)
    @test prepare(named)(sqrt, (; randn = 1.0)) == sqrt(2.0) + 1.0
    @test prepare(numbers)(1.5) == 4.5
end
@testset "kernel_from_expr refuses it too" begin
    @test_throws "random_normal(key, i)" kernel_from_expr(:(k(x) = begin y = x + randn() end); mod = @__MODULE__)
end
end
