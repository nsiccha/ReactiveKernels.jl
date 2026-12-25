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
@kernel same_entry(q::V) = begin
    lp = q[1] * 2 + q[end]^2 + sum(q[1:1]) * 3
end
@kernel by_group(q::V, group::Vector{Int}, k) = begin
    lp = sum(q[group] .* k) + sum(q[group] .^ 2) + sum(q[group])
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
