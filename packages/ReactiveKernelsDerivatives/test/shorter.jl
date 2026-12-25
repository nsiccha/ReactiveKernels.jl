# What the reverse leaves out: a quotient that is multiplied back, a second total,
# the side of an `ifelse` that is not chosen.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

module Shorter
using ReactiveKernels
const V = Vector{Float64}
@kernel scaled(q::V, y::V) = begin
    z = (y .- q[1]) ./ exp(q[2])
    lp = -sum(abs2, z) / 2 - length(y) * q[2]
end
@kernel sum_of_quotients(q::V, y::V) = begin
    lp = sum((y .- q[1]) ./ exp(q[2]))
end
@kernel weighted(q::V, y::V, w::Float64) = begin
    lp = sum((y .- q[1]) .* w)
end
@kernel weighted_twice(q::V, y::V, x::V, w::Float64) = begin
    lp = sum((y .- q[1] .* x) .* w)
end
# The scale cancels, and what is left is a product with `w`.
@kernel scale_cancels(q::V, y::V, u::V, w::Float64) = begin
    s = exp(q[2])
    m = q[1] * s
    lp = sum(((y .- m) ./ s) .* u .* w)
end
@kernel mean_distance(q::V, y::V) = begin
    lp = sum(y .- q[1]) / length(y)
end
@kernel mean_of_two(q::V, y::V, flag::Bool) = begin
    m = ifelse(flag, q[1], q[2])
    lp = sum(y .- m) / length(y)
end
@kernel sum_beside_mean(q::V, y::V, a::V) = begin
    lp = sum(a) * (sum(y .- q[1]) / length(y))
end
@kernel weights32(q::V, w::Vector{Float32}) = begin
    lp = sum(ifelse.(q .> 0, q, 2 .* q) .* w)
end
@kernel two_types(q::V, p::Vector{Float32}, w::Vector{Float32}, z::V) = begin
    lp = sum(ifelse.(z .> 0, q .* w, q .* z))
end
@kernel same_entry(q::V) = begin
    lp = q[1] * 2 + q[end]^2 + sum(q[1:1]) * 3
end
# `view` and `getindex` are two calls that read the same entries.
@kernel by_group(q::V, group::Vector{Int}, k) = begin
    lp = sum(q[group] .* k) + sum(view(q, group) .^ 2) + sum(q[group])
end
@kernel one_side(x::V, y::V) = begin
    lp = sum(ifelse.(x .> 0, sqrt.(x) .* y, 3 .* x)) + sum(ifelse.(y .> 0, x, 0.0))
end
@kernel huber(q::V, y::V) = begin
    r = y .- q[1]
    lp = -sum(ifelse.(abs.(r) .< 1, r .^ 2 ./ 2, abs.(r) .- 0.5))
end
end

source_of(g) = join((string(r.source) for r in g.graph.recipes), "\n")
# The slope of `f` in every entry of `q`, from two values close by.
function by_differences(f, q; h = 1e-6)
    map(eachindex(q)) do i
        up, down = copy(q), copy(q)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / 2h
    end
end
function agrees(kernel, q, args...; name = :q)
    g = gradient_kernel(kernel; active = name)
    value, slopes = prepare(g)(q, args...)
    f(x) = prepare(kernel)(x, args...)
    value ≈ f(q) && isapprox(slopes, by_differences(f, q); rtol = 1e-7, atol = 1e-7)
end

@testset "a quotient multiplied back, and one total for two" begin
    g = gradient_kernel(Shorter.scaled; active = :q)
    # `sum(abs2, z)` of the density is also the slope in the scale.
    @test !occursin("dot", source_of(g)) && count("abs2", source_of(g)) == 1
    @test agrees(Shorter.scaled, [0.3, -0.2], [0.5, -1.0, 2.0]) && agrees(Shorter.scaled, [0.3, -0.2], [0.5])
    @test prepare(g)([0.3, -0.2], Float64[]) == (0.0, [0.0, 0.0])
    # Where `exp(q[2])` is infinite, `z / s * s` would be `NaN`.
    @test prepare(g)([0.3, 800.0], [0.5, 1.0]) == (-1600.0, [0.0, -2.0])
    @test all(isnan, last(prepare(g)([0.3, 0.1], [0.5, NaN])))
end

@testset "a scale of 0, infinite or NaN, and rows that are not finite, as Enzyme has them" begin
    g = prepare(gradient_kernel(Shorter.scaled; active = :q))
    enzyme = ad_value_and_gradient_kernel(Shorter.scaled, AutoEnzyme(); active = :q, want = :lp)
    for (scale, y) in ((-800.0, [0.5, 1.0]), (-800.0, [0.3, 0.3]), (800.0, [0.5, 1.0]), (NaN, [0.5, 1.0]),
            (Inf, [0.5, 1.0]), (-Inf, [0.5, 1.0]), (0.1, [0.5, NaN]), (0.1, [0.5, Inf]), (0.1, [0.5, 1.0]))
        value, slopes = g([0.3, scale], y)
        theirs, expected = enzyme([0.3, scale], y)
        @test isapprox(value, theirs; nans = true) && isapprox(slopes, expected; nans = true)
    end
end

# `x / s * s` would be infinite, or 0, where only the quotient is out of range.
@testset "a quotient that is out of range by itself" begin
    g = prepare(gradient_kernel(Shorter.sum_of_quotients; active = :q))
    for power in (200, -200)
        s, y = exp(log(10.0) * power), [2.0, 3.0]
        x = y ./ s                                      # 1e-200, or 1e200
        value, slopes = g([0.0, log(10.0) * power], y)
        @test !(sum(x) / s * s ≈ sum(x))
        @test value ≈ sum(x) && slopes ≈ [-2 / s, -sum(x)]
    end
end

@testset "no entries give 0, whatever they would be multiplied by" begin
    none = Float64[]
    @test last(prepare(gradient_kernel(Shorter.weighted; active = :q))([0.3], none, Inf)) == [0.0]
    @test last(prepare(gradient_kernel(Shorter.weighted; active = :q))([0.3], [1.0, 2.0], Inf)) == [-Inf]
    @test last(prepare(gradient_kernel(Shorter.weighted_twice; active = :q))([0.3], none, none, Inf)) == [0.0]
    for scale in (-800.0, 800.0, Inf, 0.0), kernel in (Shorter.scaled, Shorter.sum_of_quotients)
        @test last(prepare(gradient_kernel(kernel; active = :q))([0.3, scale], none)) == [0.0, 0.0]
    end
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.scale_cancels, [0.3, 0.1], none, none, Inf) == [0.0, 0.0]
    @test slopes(Shorter.sum_beside_mean, [0.3], none, [1.0, 2.0]) == [0.0]
    @test agrees(Shorter.scale_cancels, [0.3, 0.1], [1.0, 2.0], [0.5, -1.0], 2.0)
    @test agrees(Shorter.sum_beside_mean, [0.3], [1.0, 2.0], [1.0, 2.0])
end

@testset "a cotangent is a floating-point number, and the two sides of an ifelse have one type" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.mean_distance, [0.3], [1.0, 2.0]) == [-1.0]
    @test slopes(Shorter.mean_of_two, [0.3, 0.1], [1.0, 2.0], true) == [-1.0, 0.0]
    @test slopes(Shorter.mean_of_two, [0.3, 0.1], [1.0, 2.0], false) == [0.0, -1.0]
    w = Float32[0.1, 0.3]
    @test slopes(Shorter.weights32, [0.5, -0.5], w) == [Float64(w[1]), 2 * Float64(w[2])]
    # One side is in 32 bits and the other in 64: both keep their digits.
    @test slopes(Shorter.two_types, [0.5, -0.5], w, w, [0.1, -0.3]) == [Float64(w[1]), -0.3]
end

@testset "one addition for each place" begin
    g = gradient_kernel(Shorter.same_entry; active = :q)
    @test last(prepare(g)([0.5])) == [2 + 2 * 0.5 + 3]       # `q[1]` is `q[end]`
    @test last(prepare(g)([0.5, 0.25])) == [5.0, 0.5]
    g = gradient_kernel(Shorter.by_group; active = :q, types = (; k = Vector{Int32}))
    @test count("add_at!", source_of(g)) == 1
    q, group = [0.5, -1.0, 2.0], [3, 1, 3, 3]
    k = Int32[2_000_000_000, 1, 2_000_000_000, 5]             # their sum is no `Int32`
    # Each read gives `k`, `2 * q` and 1.
    @test last(prepare(g)(q, group, k)) == [1 + 2 * 0.5 + 1, 0.0, (4.0e9 + 5) + 3 * 2 * 2.0 + 3]
    @test last(prepare(g)(q, Int[], Int32[])) == zeros(3)
end

@testset "the side that is not chosen adds nothing" begin
    # The slope of `sqrt` at 0 is infinite, and `0 * Inf` is `NaN`.
    g = prepare(gradient_kernel(Shorter.one_side; active = :x))
    @test last(g([0.0, 4.0, 0.0], [2.0, -1.0, 0.5])) == [3 + 1, -0.25, 3 + 1]
    @test agrees(Shorter.huber, [0.2], [0.5, 3.0, -2.0]) && agrees(Shorter.huber, [0.2], Float64[])
end
