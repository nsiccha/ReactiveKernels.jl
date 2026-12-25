# What the reverse leaves out: a quotient that is multiplied back, a second total,
# the side of an `ifelse` that is not chosen, a second run of a branch.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice

module Shorter
using ReactiveKernels
using ReactiveKernels: _rk_logrising as logrising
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
# The derivative of `logrising` comes from a rule of ReactiveKernels.
@kernel weighted_rule(q::V, k::Vector{Int}, w::Float64) = begin
    lp = w * sum(logrising.(q[1], k))
end
@kernel weights32(q::V, w::Vector{Float32}) = begin
    lp = sum(ifelse.(q .> 0, q, 2 .* q) .* w)
end
@kernel two_types(q::V, p::Vector{Float32}, w::Vector{Float32}, z::V) = begin
    lp = sum(ifelse.(z .> 0, q .* w, q .* z))
end
# `loggamma` stands for any function that a loop calls entry by entry.
@noinline called(x) = x < 0 ? -x : log(x + 1)
@kernel counts(q::V, k) = begin
    lp = sum(k .* q .- exp.(q) .- called.(k .+ 1.0))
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
# --- branches
@kernel entries(q::V, flag::Bool) = begin
    lp = 3 * (flag ? tanh(q[1]) * q[2] : q[2]^2)
end
@kernel later_factor(q::V, y::V, flag::Bool) = begin
    s = flag ? sum(tanh.(q .* y)) : sum(q)
    lp = s * exp(s / 10) + q[1]
end
# In `s`, only the size of `w` is known to be that of `q`, and `w` comes later.
@kernel size_known_later(q::V, y::V, flag::Bool) = begin
    s = flag ? sum(q[1] .* y) + sum(q .+ 1) : 0.0
    w = exp.(y)
    lp = s + sum(w .* q) + sum(q .+ s)
end
@kernel gives_an_array(q::V, y::V, flag::Bool) = begin
    a = flag ? tanh.(q) : q .* y
    lp = sum(a .* a .* y)
end
@kernel in_each_other(q::V, y::V, flag::Bool, other::Bool) = begin
    s = flag ? (other ? sum(tanh.(q)) * q[1] : q[2]) : (other ? q[1] : sum(q .* y))
    lp = s^2 + s
end
@kernel array_of_branches(q::V, y::V, flag::Bool, other::Bool) = begin
    a = flag ? q .* (other ? q[1] : sum(tanh.(q))) : q .+ y
    lp = sum(a .^ 2 .* y)
end
@kernel counts_in_a_branch(q::V, k, flag::Bool) = begin
    lp = flag ? sum(k .* (k .* q)) : q[1] * k[1] * k[1]
end
@kernel different_sizes(q::V, y::V, flag::Bool) = begin
    lp = flag ? sum(q .* y) : q[1]
end
# Only one arm reads the entry, and it may not be there when the other one runs.
@kernel third_or_first(q::V, third::Bool) = begin
    lp = third ? q[3] * 2 : q[1] * q[1]
end
@kernel one_or_none(q::V, k::Int, flag::Bool) = begin
    lp = flag ? q[k]^2 : 0.5 * length(q)
end
@kernel one_of_a_matrix(q::Matrix{Float64}, flag::Bool) = begin
    lp = 3 * (flag ? q[2, 1]^2 : 1.0)
end
@kernel read_by_both(q::V, flag::Bool) = begin
    lp = exp(q[1]) * (flag ? q[2] * q[1] : q[1] + tanh(q[2]))
end
# What is multiplied in after the branch can be infinite.
@kernel weighted_arm(q::V, y::V, w::Float64, flag::Bool) = begin
    s = flag ? sum(tanh.(q)) : sum(y)
    lp = w * s
end
@kernel weighted_rows(q::V, y::V, w::Float64, flag::Bool) = begin
    s = flag ? sum(q[1] .* y) : 0.0
    lp = -(w * s)
end
@kernel weighted_group(q::V, group::Vector{Int}, w::Float64, flag::Bool) = begin
    s = flag ? sum(q[group]) : sum(ifelse.(q .> 0, 2 .* q, 1.0))
    lp = w * s
end
@kernel one_arm_throws(q::V, flag::Bool) = begin
    lp = 2 * (flag ? q[2]^2 : throw(ArgumentError("not this one")))
end
@kernel two_results(q::V, y::V, flag::Bool) = begin
    lp = begin
        if flag
            a = q[1] * q[1]
            b = sum(tanh.(q .* y))
        else
            a = q[2]
            b = a * 3
        end
        a * b + a
    end
end
end
module Shorter32
using ReactiveKernels
const V = Vector{Float32}
@kernel branch(q::V, y::V, flag::Bool) = begin
    s = flag ? q[1] : sum(ifelse.(q .> 0, q .^ 2 ./ 2, 0.1f0 .* y))
    lp::Float32 = 3 * s * s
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
    @test slopes(Shorter.weighted_rule, [0.3], Int[], Inf) == [0.0]
    @test slopes(Shorter.weighted_rule, [0.3], [2, 1], 2.0) ≈ [2 * (1 / 0.3 + 1 / 1.3 + 1 / 0.3)]
    @test agrees(Shorter.scale_cancels, [0.3, 0.1], [1.0, 2.0], [0.5, -1.0], 2.0)
    @test agrees(Shorter.sum_beside_mean, [0.3], [1.0, 2.0], [1.0, 2.0])
end

@testset "no entries, in JavaScript and in the form that runs on a GPU" begin
    g = gradient_kernel(Shorter.sum_of_quotients; active = :q)
    @test occursin("unless_empty", source_of(g))
    V = Vector{Float64}
    p = update_in_place(Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, :y => V], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, :y))]))
    for (q, y) in (([0.3, 800.0], Float64[]), ([0.3, 0.5], [1.0, 2.0]))
        value, slopes = prepare(g)(q, y)
        @test isempty(y) ? slopes == [0.0, 0.0] : slopes ≈ [-2, 2 * 0.3 - 3] ./ exp(0.5)
        lp, slope = zeros(1), zeros(2, 1)
        m = prepare_device(p, 1; storage = storage_needed(p, q, y))
        @test all(iszero, launch!(m, [-1], (lp, slope), (reshape(q, :, 1), reshape(y, :, 1))))
        @test only(lp) ≈ value && vec(slope) ≈ slopes
        ReactiveKernelsJS.default_node() === nothing && continue
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value
        @test first(there) ≈ value && last(there) ≈ slopes
    end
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

@testset "a branch runs once" begin
    q, y = [0.3, -0.7, 1.1], [0.2, 0.9, -0.4]
    for flag in (true, false)
        @test agrees(Shorter.entries, q, flag)
        @test agrees(Shorter.later_factor, q, y, flag) && agrees(Shorter.later_factor, q[1:1], y[1:1], flag)
        @test agrees(Shorter.size_known_later, q, y, flag)
        @test agrees(Shorter.gives_an_array, q, y, flag)
        for other in (true, false)
            @test agrees(Shorter.in_each_other, q, y, flag, other)
            @test agrees(Shorter.array_of_branches, q, y, flag, other)
        end
        for K in (UInt8, Int32)
            k = K[K === UInt8 ? 200 : 50_000, 3, 7]
            g = prepare(gradient_kernel(Shorter.counts_in_a_branch; active = :q, types = (; k = Vector{K})))
            @test last(g(q, k, flag)) == (flag ? Float64.(k) .^ 2 : [Float64(k[1])^2, 0.0, 0.0])
        end
        q32, y32 = Float32.(q), Float32.(y)
        value, slopes = prepare(gradient_kernel(Shorter32.branch; active = :q))(q32, y32, flag)
        s = flag ? q32[1] : sum(ifelse.(q32 .> 0, q32 .^ 2 ./ 2, 0.1f0 .* y32))
        @test value isa Float32 && slopes isa Vector{Float32}
        @test slopes ≈ 6s .* (flag ? Float32[1, 0, 0] : ifelse.(q32 .> 0, q32, 0.0f0))
    end
    later = source_of(gradient_kernel(Shorter.later_factor; active = :q))
    @test count("tanh", later) == 1
    # A single entry read in a branch comes back as a number.
    @test count("zero", source_of(gradient_kernel(Shorter.entries; active = :q))) == 1
    different = prepare(gradient_kernel(Shorter.different_sizes; active = :q))
    @test_throws DimensionMismatch different([1.0], y, true)
    @test last(different([1.0], y, false)) == [1.0]
end

@testset "an entry that only one arm reads" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.third_or_first, [0.5], false) == [1.0]
    @test slopes(Shorter.third_or_first, [0.5, 0.1, 0.2], true) == [0.0, 0.0, 2.0]
    @test_throws BoundsError slopes(Shorter.third_or_first, [0.5], true)
    @test_throws BoundsError slopes(Shorter.third_or_first, Float64[], false)
    @test slopes(Shorter.one_or_none, Float64[], 1, false) == Float64[]
    @test slopes(Shorter.one_or_none, [0.5, 0.25], 7, false) == [0.0, 0.0]
    @test slopes(Shorter.one_or_none, [0.5, 0.25], 2, true) == [0.0, 0.5]
    @test slopes(Shorter.one_of_a_matrix, [1.0 2.0], false) == [0.0 0.0]
    @test slopes(Shorter.one_of_a_matrix, [1.0 2.0; 3.0 4.0], true) == [0.0 0.0; 18.0 0.0]
    @test !occursin("add_if!", source_of(gradient_kernel(Shorter.read_by_both; active = :q)))
    @test_throws ArgumentError slopes(Shorter.one_arm_throws, [0.5, 0.25], false)
    @test slopes(Shorter.one_arm_throws, [0.5, 0.25], true) == [0.0, 1.0]
    for flag in (true, false)
        @test agrees(Shorter.read_by_both, [0.3, 0.7], flag)
        @test agrees(Shorter.two_results, [0.3, -0.7], [0.2, 0.9], flag)
    end
    if ReactiveKernelsJS.default_node() !== nothing
        source = ReactiveKernels.js_source(gradient_kernel(Shorter.third_or_first; active = :q); name = :f)
        for args in (([0.5], false), ([0.5, 0.1, 0.2], true))
            @test last(only(ReactiveKernels.js_run(source, :f, [args])).value) == slopes(Shorter.third_or_first, args...)
        end
    end
end

@testset "a loop that calls a function converts no whole numbers" begin
    q = [0.3, -1.2, 0.7]
    for k in ([3, 0, 2], Int32[3, 0, 2], UInt8[3, 0, 2], [3.0, 0.0, 2.0])
        g = gradient_kernel(Shorter.counts; active = :q, types = (; k = typeof(k)))
        text = source_of(g)
        @test occursin(r"^(\w+ = )?k \.\+ 1\.0$"m, text) == (eltype(k) <: Integer)
        @test occursin(r"^(\w+ = )?\S*called\.\(v\w*\)$"m, text) == (eltype(k) <: Integer)
        value, slopes = prepare(g)(q, k)
        @test value ≈ sum(k .* q .- exp.(q) .- log.(k .+ 2.0)) && slopes ≈ k .- exp.(q)
    end
    @test prepare(gradient_kernel(Shorter.counts; active = :q, types = (; k = Vector{Int})))(Float64[], Int[]) == (0.0, Float64[])
end

@testset "what an arm does not read gets 0, also times infinity" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    q, y = [0.3, -0.7], [1.0, 2.0]
    @test slopes(Shorter.weighted_arm, q, y, Inf, false) == [0.0, 0.0]
    @test slopes(Shorter.weighted_arm, q, y, Inf, true) == [Inf, Inf]
    @test slopes(Shorter.weighted_rows, q, Float64[], Inf, true) == [0.0, 0.0]
    @test slopes(Shorter.weighted_rows, q, y, Inf, true) == [-Inf, 0.0]
    @test slopes(Shorter.weighted_group, q, [1, 1], Inf, true) == [Inf, 0.0]
    @test slopes(Shorter.weighted_group, q, [1, 1], Inf, false) == [Inf, 0.0]
    @test all(isnan, slopes(Shorter.weighted_arm, q, y, NaN, true))
    for flag in (true, false)
        @test agrees(Shorter.weighted_arm, q, y, 1.5, flag)
        @test agrees(Shorter.weighted_rows, q, y, 1.5, flag)
        @test agrees(Shorter.weighted_group, q, [1, 2, 1], -1.5, flag)
    end
    enzyme = ad_value_and_gradient_kernel(Shorter.weighted_arm, AutoEnzyme(); active = :q, want = :lp)
    for (w, flag) in ((1.5, true), (1.5, false), (Inf, true), (Inf, false))
        @test slopes(Shorter.weighted_arm, q, y, w, flag) ≈ last(enzyme(q, y, w, flag))
    end
    if ReactiveKernelsJS.default_node() !== nothing
        source = ReactiveKernels.js_source(gradient_kernel(Shorter.weighted_rows; active = :q); name = :f)
        for flag in (true, false)
            @test last(only(ReactiveKernels.js_run(source, :f, [(q, y, 1.5, flag)])).value) ≈ slopes(Shorter.weighted_rows, q, y, 1.5, flag)
        end
    end
end
