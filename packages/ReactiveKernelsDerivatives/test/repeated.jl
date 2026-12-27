# A call that the reverse needs twice is computed once, and only where the two
# are the same: `src/repeated.jl`.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

module Repeated
using ReactiveKernels
const V = Vector{Float64}
# The author writes `exp.(q)` twice, and the reverse needs it for each of the two.
@kernel shared(q::V, y::V) = begin
    lp = sum(exp.(q) .* y) - sum(exp.(q)) - sum(abs2, y .- q) / 2
end
# `1 * k` is a whole number and `1.0 * k` is not.
@kernel whole_beside_float(q::V, k::Int) = begin
    lp = atan(q[1], k) + (1 * k) * q[2]
end
@kernel zeros_of_both_signs(q::V) = begin
    lp = atan(0.0 * q[1], q[2]) + atan(-0.0 * q[1], q[2])
end
# What a branch computes is there only when the branch runs.
@kernel in_a_branch(q::V, z::V, flag::Bool) = begin
    lp = (flag ? sum(exp.(q) .* z) : 0.0) + sum(exp.(q))
end
@kernel in_both_branches(q::V, z::V, flag::Bool) = begin
    lp = (flag ? sum(tanh.(q) .* z) : sum(tanh.(q))) + sum(abs2, q)
end
# The recipe of `m` cannot be taken apart: its steps are taken back.
@kernel taken_back(q::V, z::V) = begin
    m = sort(exp.(z))[1] + sum(x -> x^2, z)
    lp = sum(q .* exp.(z)) + m
end
# It gives another value each time, as `rand` does.
const CALLS = Ref(0)
counted(y) = (CALLS[] += 1; y .* CALLS[])
@kernel of_the_author(q::V, y::V) = begin
    lp = sum(q .* counted(y)) + sum(q .* counted(y))
end
@kernel robust(q::V, y::V) = begin
    r = (y .- q[1]) ./ exp(q[2])
    lp = -sum(ifelse.(abs.(r) .< 1, r .^ 2 ./ 2, abs.(r) .- 0.5))
end
@kernel three_inputs(x::V, y::V, z::V) = begin
    lp = sum(abs2, (x .+ y) .+ z)
end
end

# The same gradient with every call written each time it is needed.
function with_repeats(kernel; active)
    D = ReactiveKernelsDerivatives
    @eval D written_already(::Calls, ::Vector{Any}, f, args::Vector{Any}, ::Bool) = nothing
    signature = (D.Calls, Vector{Any}, Any, Vector{Any}, Bool)
    try
        Base.invokelatest(gradient_kernel, kernel; active)
    finally
        Base.delete_method(which(D.written_already, signature))
    end
end
steps_of(kernel) = join((string(r.source) for r in kernel.graph.recipes), "\n")
# Where the author's two calls become one, their cotangents are added up before
# they are multiplied by its derivative, and not after. That moves the last digits.
nearly(a::Number, b::Number) = a === b || abs(a - b) <= 8 * eps(max(1.0, abs(a), abs(b)))
nearly(a, b) = length(a) == length(b) && all(splat(nearly), zip(a, b))
enzyme_slopes(kernel, args...) =
    ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(args...)

@testset "a repeated call is found" begin
    q, y = [0.3, -0.7, 1.1], [0.2, 0.9, -0.4]
    once, each = gradient_kernel(Repeated.shared; active = :q), with_repeats(Repeated.shared; active = :q)
    @test count("exp", steps_of(once)) == 1 < count("exp", steps_of(each))
    for args in ((q, y), (q[1:1], y[1:1]), (Float64[], Float64[]), ([NaN, 1.0], [1.0, 2.0]))
        @test nearly(prepare(once)(args...), prepare(each)(args...))
    end
    value, slopes = prepare(once)(q, y)
    @test value ≈ prepare(Repeated.shared)(q, y)
    like_enzyme((slopes,), (last(enzyme_slopes(Repeated.shared, q, y)),), (exp.(q) .* (y .- 1) .+ y .- q,))
end

@testset "what only looks the same stays apart" begin
    g = prepare(gradient_kernel(Repeated.whole_beside_float; active = :q))
    k = 4_000_000_000
    @test last(g([1.0, 0.5], k)) ≈ [k / (1 + Float64(k)^2), k]
    g = prepare(gradient_kernel(Repeated.zeros_of_both_signs; active = :q))
    @test g([1.0, -2.0])[1] === atan(0.0, -2.0) + atan(-0.0, -2.0)
    g = prepare(gradient_kernel(Repeated.in_a_branch; active = :q))
    q, z = [0.3, -0.2], [2.0, 3.0]
    @test last(g(q, z, false)) ≈ exp.(q) && last(g(q, z, true)) ≈ exp.(q) .* (z .+ 1)
    g = prepare(gradient_kernel(Repeated.in_both_branches; active = :q))
    slope = 1 .- tanh.(q) .^ 2
    @test last(g(q, z, true)) ≈ slope .* z .+ 2 .* q && last(g(q, z, false)) ≈ slope .+ 2 .* q
    g = prepare(gradient_kernel(Repeated.taken_back; active = :q))
    @test last(g(q, z)) ≈ exp.(z)
    g = prepare(gradient_kernel(Repeated.three_inputs; active = (:x, :y, :z)))
    _, x_bar, y_bar, z_bar = g([1.0], [2.0], [3.0])
    @test x_bar == y_bar == z_bar == [12.0]
    @test allunique(map(objectid, (x_bar, y_bar, z_bar)))
end

@testset "a function of the author keeps each of its calls" begin
    @test count("counted", steps_of(gradient_kernel(Repeated.of_the_author; active = :q))) == 2
end

# Kinds of steps that another file adds are left alone until they say otherwise.
struct UnknownStep end
@testset "behind a step that may write, nothing is found again" begin
    D = ReactiveKernelsDerivatives
    b = D.Builder(@__MODULE__)
    b.types[:x] = Float64
    b.forward = false
    first_ = D.write!(b, sin, :x)
    @test D.write!(b, sin, :x) === first_
    push!(b.steps, UnknownStep())
    second = D.write!(b, sin, :x)
    @test second !== first_ && D.write!(b, sin, :x) === second
    @test D.write!(D.nested(b), sin, :x) ∉ (first_, second)
end

@testset "steps taken back are not found, and an array is equal only to itself" begin
    D = ReactiveKernelsDerivatives
    b = D.Builder(@__MODULE__)
    b.types[:x] = Float64
    b.forward = false
    kept = D.write!(b, sin, :x)
    gone = D.write!(b, cos, :x)
    # Nothing is said to the table, and as many steps are there as before.
    pop!(b.steps)
    D.write!(b, tan, :x)
    @test D.write!(b, sin, :x) === kept && D.write!(b, cos, :x) !== gone
    one_array, other = [1.0, 2.0], [1.0, 2.0]
    @test D.atom_key(one_array) == D.atom_key(one_array) != D.atom_key(other)
    @test D.atom_key(QuoteNode(one_array)) != D.atom_key(QuoteNode(other)) != D.atom_key(other)
    @test D.atom_key((one_array,)) == D.atom_key((one_array,)) != D.atom_key((other,))
    @test D.atom_key(NaN) == D.atom_key(NaN) && D.atom_key(0.0) != D.atom_key(-0.0)
    @test D.atom_key(:x) == D.atom_key(Symbol("x")) && D.atom_key(1) != D.atom_key(1.0)
end

@testset "cheap arithmetic that two loops read gets no array of its own" begin
    source = steps_of(gradient_kernel(Repeated.robust; active = :q))
    @test !occursin("= abs", source) && count("abs.(", source) >= 2
end
