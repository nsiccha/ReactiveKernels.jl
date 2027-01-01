# `log(1 + exp(x))`: its value and slope far out in both directions, for both
# number types, and its loop.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, MutatingFunctions, Test
import ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
import Enzyme
using LogExpFunctions: log1pexp, logistic, loglogistic
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module Softplus
using ReactiveKernels
using LogExpFunctions: log1pexp, logaddexp, loglogistic, log1mlogistic, logistic
for T in (Float64, Float32)
    V = Vector{T}
    named(name) = Symbol(name, T === Float64 ? "" : "32")
    @eval begin
        @kernel $(named(:as_written))(q::$V, y::$V) = begin
            lp::$T = sum(y .* q .- log1p.(exp.(q)))
        end
        @kernel $(named(:with_log))(q::$V, y::$V) = begin
            lp::$T = sum(y .* q .- log.(1 .+ exp.(q)))
        end
        @kernel $(named(:one_number))(q::$V, y::$V) = begin
            lp::$T = y[1] * q[1] - log1p(exp(q[1])) - log(exp(q[1]) + 1)
        end
        @kernel $(named(:just_one))(q::$V) = begin
            lp::$T = log1pexp(q[1])
        end
        @kernel $(named(:by_name))(q::$V, y::$V) = begin
            lp::$T = sum(y .* q .- log1pexp.(q))
        end
        @kernel $(named(:two_ways))(q::$V, y::$V) = begin
            lp::$T = sum(logaddexp.(q .* 2, y))
        end
        @kernel $(named(:one_beside_many))(q::$V, y::$V) = begin
            lp::$T = sum(logaddexp.(q[1], y))
        end
        @kernel $(named(:log_odds))(q::$V, y::$V) = begin
            lp::$T = sum(y .* loglogistic.(q)) + sum((1 .- y) .* log1mlogistic.(q))
        end
        # The steps of `logaddexp`, written by the author too, before it and after it.
        @kernel $(named(:apart_before))(q::$V, y::$V) = begin
            apart = ifelse.(q .== y, $(zero(T)), q .- y)
            rest = log1pexp.(.-abs.(apart))
            lp::$T = 3 * sum(apart) + sum(rest) + sum(logaddexp.(q, y))
        end
        @kernel $(named(:apart_after))(q::$V, y::$V) = begin
            both = logaddexp.(q, y)
            apart = ifelse.(q .== y, $(zero(T)), q .- y)
            rest = log1pexp.(.-abs.(apart))
            lp::$T = sum(both) + 3 * sum(apart) + sum(rest)
        end
        # The 1 has 64 bits, whatever `q` has, and so has the density.
        @kernel $(named(:wide_one))(q::$V, y::$V) = begin
            lp = sum(y .* q .- log.(1.0 .+ exp.(q)))
        end
        # Two numbers: by themselves, and in a loop where each pass reads the last one's.
        @kernel $(named(:one_pair))(q::$V, y::$V) = begin
            lp::$T = logaddexp(q[1], q[2]) + y[1] * q[1]
        end
        @kernel $(named(:one_by_one))(q::$V, y::$V) = begin
            lp::$T = let total = 2 * q[1]
                for k in 1:length(y)
                    total = logaddexp(total, y[k] * q[2]) - q[1] / 4
                end
                total
            end
        end
        @kernel $(named(:no_dot))(q::$V, y::$V) = begin
            lp::$T = sum(logaddexp(q, y))
        end
        @kernel $(named(:no_dot_one))(q::$V, y::$V) = begin
            lp::$T = sum(log1pexp(q)) + y[1]
        end
        # Data that the gradient does not flow through, in whole numbers.
        @kernel $(named(:whole_numbers))(q::$V, k::Vector{Int}, m::Vector{Int}) = begin
            lp = sum(q .* logaddexp.(k, m))
        end
        # The exponential is needed besides.
        @kernel $(named(:exp_too))(q::$V, y::$V) = begin
            e = exp.(q)
            lp::$T = sum(y .* e) - sum(log1p.(e))
        end
    end
end
end

# `logistic` and `tanh` themselves. LogExpFunctions' `logistic` branches, and so does Julia's `cosh`.
module FlatLoops
using ReactiveKernels, ReactiveKernelsDerivatives
using LogExpFunctions: logistic
# The `logistic` of a model in ReactiveKernelsPPL, which tells the core that it is one.
function turned(x::Real)
    y = float(x)
    y >= zero(y) && return inv(one(y) + exp(-y))
    e = exp(y)
    e / (one(y) + e)
end
ReactiveKernels._metadata_function(::typeof(turned)) = logistic
for T in (Float64, Float32)
    V = Vector{T}
    named(name) = Symbol(name, T === Float64 ? "" : "32")
    @eval begin
        @kernel $(named(:chance))(q::$V, y::$V) = begin
            lp::$T = -sum(abs2, y .- logistic.(q))
        end
        @kernel $(named(:chance_in_a_loop))(q::$V, y::$V) = begin
            lp::$T = begin; s = zero($T); for i in eachindex(y); s -= (y[i] - logistic(q[i]))^2; end; s; end
        end
        @kernel $(named(:bent))(q::$V, y::$V) = begin
            lp::$T = -sum(abs2, y .- tanh.(q))
        end
        @kernel $(named(:growth))(q::$V, y::$V) = begin
            lp::$T = -sum(abs2, y .- turned.(q))
        end
        @kernel $(named(:growth_in_a_loop))(q::$V, y::$V) = begin
            lp::$T = begin; s = zero($T); for i in eachindex(y); s -= (y[i] - turned(q[i]))^2; end; s; end
        end
        @kernel $(named(:turned_shapes))(q::$V) = begin
            p = turned.(q)
            lp::$T = sum(log.((1 .- p) .* 5) .- log.(p .* 5))
        end
        # Both shapes of a beta distribution with the mean `p`, and its standard deviation.
        @kernel $(named(:shapes))(q::$V) = begin
            p = logistic.(q)
            lp::$T = sum(log.((1 .- p) .* 5) .- log.(p .* 5))
        end
        @kernel $(named(:deviation))(q::$V) = begin
            p = logistic.(q)
            lp::$T = sum(sqrt.(p .* (1 .- p)))
        end
    end
end
const chance_once = gradient_kernel(chance; active = :q, want = :lp)
@kernel chance_outer(q::Vector{Float64}, y::Vector{Float64}) = begin
    (value, slopes) = chance_once(q, y)
    lp::Float64 = sum(abs2, slopes)
end
end
@testset "logistic without a branch has its bits: $T" for T in (Float64, Float32)
    flat = ReactiveKernelsDerivatives.flat_logistic
    one_side = T === Float64 ? vcat(-800:0.37:800, 36.5:0.001:37, -746:0.01:-743) : vcat(-110:0.037:110, 16.5:0.0001:16.7, -104:0.001:-103)
    @test all(x -> flat(x) === logistic(x), T.(one_side))
    for x in T[-Inf, Inf, -0.0, 0, floatmin(T), -floatmax(T), floatmax(T)]; @test flat(x) === logistic(x); end
    @test isnan(flat(T(NaN)))
end
@testset "slopes through logistic and tanh: $name, $T" for T in (Float64, Float32), name in (:chance, :chance_in_a_loop, :bent, :growth, :growth_in_a_loop)
    kernel = getglobal(FlatLoops, Symbol(name, T === Float64 ? "" : "32"))
    generated = gradient_kernel(kernel; active = :q, want = :lp)
    f, slope = name === :bent ? (tanh, x -> 1 / cosh(x)^2) : (logistic, x -> 1 / ((1 + exp(x)) * (1 + exp(-x))))
    # Where the value is rounded to 1 or -1 the slope is still a number.
    q, y = T[0.3, -1.2, 20, -20, 30, 0, -0.0], T[1, 0, 0.5, 0.25, 0, 1, 1]
    value, slopes = prepare(generated)(q, y)
    own = only(prepare(extract(kernel; want = (:lp,)))(q, y))
    # `turned` rounds otherwise than `logistic`.
    @test name in (:growth, :growth_in_a_loop) ? value isa T && isapprox(value, own; rtol = 4 * eps(T)) : value === own
    exact = [Float64(2 * (big(yi) - big(f(x))) * slope(big(x))) for (x, yi) in zip(q, y)]
    @test slopes isa Vector{T} && all(@. abs(slopes - exact) <= 8 * eps(T) * abs(exact))
    text = join((string(r.source) for r in generated.graph.recipes), "\n")
    @test !occursin("cosh", text) && occursin("flat_logistic", text) == (name !== :bent)
    fixed = prepare_nonallocating(generated, q, y)
    bytes(f, q, y) = (kept = Ref(f(q, y)); @allocated kept[] = f(q, y))
    @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0
end
@testset "what is left of 1 beside logistic: $name, $T" for T in (Float64, Float32), name in (:shapes, :deviation, :turned_shapes)
    kernel = getglobal(FlatLoops, Symbol(name, T === Float64 ? "" : "32"))
    generated = gradient_kernel(kernel; active = :q, want = :lp)
    @test occursin("flat_logistic", join((string(r.source) for r in generated.graph.recipes), "\n"))
    # `logistic` is 1 at all but the first two.
    q = T === Float64 ? T[0.3, -1.2, 37.5, 40, 100, 300, 700] : T[0.3, -1.2, 17, 20, 40, 80]
    value, slopes = prepare(generated)(q)
    own = only(prepare(extract(kernel; want = (:lp,)))(q))
    @test name === :turned_shapes ? isapprox(value, own; rtol = 4 * eps(T)) : value === own
    p(x) = 1 / (1 + exp(-x))
    left(x) = 1 / (1 + exp(x))
    exact = name !== :deviation ? fill(-1.0, length(q)) : [Float64(sqrt(p(x) * left(x)) * (left(x) - p(x)) / 2) for x in big.(q)]
    @test value ≈ Float64(sum(x -> name !== :deviation ? -x : sqrt(p(x) * left(x)), big.(q))) rtol = 8 * eps(T)
    @test all(@. abs(slopes - exact) <= 16 * eps(T) * abs(exact))
end
@testset "logistic far out: $name, $T" for T in (Float64, Float32), name in (:chance, :growth)
    kernel = getglobal(FlatLoops, Symbol(name, T === Float64 ? "" : "32"))
    q = T === Float64 ? T[37, 100, 700, 800, -37, -740, -744.5, -760, -800] : T[17, 80, 100, -17, -100, -103.5, -120]
    y = fill(T(0.5), length(q))
    value, slopes = prepare(gradient_kernel(kernel; active = :q, want = :lp))(q, y)
    @test value ≈ only(prepare(extract(kernel; want = (:lp,)))(q, y)) rtol = 4 * eps(T)
    exact = [2 * (big(yi) - 1 / (1 + exp(-big(x)))) / ((1 + exp(big(x))) * (1 + exp(-big(x)))) for (x, yi) in zip(q, y)]
    # Next to 0 the numbers themselves are this far apart.
    @test all(@. abs(slopes - exact) <= 8 * eps(T) * abs(exact) + 2 * nextfloat(zero(T)))
end
@testset "slopes through logistic and tanh in JavaScript: $name" for name in (:chance, :chance_in_a_loop, :bent)
    g, q, y = gradient_kernel(getglobal(FlatLoops, name); active = :q, want = :lp), [0.3, -1.2, 40, -800], [1, 0, 0.5, 0.25]
    there, here = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value, prepare(g)(q, y)
    @test first(there) ≈ first(here) && last(there) ≈ last(here)
end
@testset "the gradient of a gradient with logistic" begin
    q, y = [0.3, -1.2, 2.5], [1.0, 0.0, 0.5]
    got = last(prepare(gradient_kernel(FlatLoops.chance_outer; active = :q, want = :lp))(q, y))
    @test got ≈ difference(prepare(FlatLoops.chance_outer; want = :lp), (q, y), 1) rtol = 1e-7
end

const SLOPE = ReactiveKernelsDerivatives.softplus_slope
@testset "the slope of log(1 + exp(x)): $T" for T in (Float64, Float32)
    for x in T[-745, -710, -100, -88, -37, -1, -0.0, 0, 1e-3, 1, 34, 88, 100, 710, 1e300, -Inf, Inf, T(-1e-30)]
        exact = T(1 / (1 + exp(-big(x))))
        @test SLOPE(x) isa T && abs(SLOPE(x) - exact) <= 2 * eps(exact)
    end
    @test isnan(SLOPE(T(NaN)))
end

@testset "log(1 + exp(x)) in a gradient: $name, $T" for T in (Float64, Float32),
        name in (:as_written, :with_log, :one_number, :by_name)
    kernel = getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32"))
    generated = gradient_kernel(kernel; active = :q)
    g = prepare(generated)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    density = prepare(extract(kernel; want = :lp))
    whole = name !== :one_number
    far = T === Float64 ? 745 : 100
    for q in (T[0.3, -1.2, 4.0], T[-0.0], T[far, -far, 0], T[710, -710])
        y = T.(1:length(q)) ./ 2
        value, slopes = g(q, y)
        s = T.(1 ./ (1 .+ exp.(-big.(q))))
        expected = whole ? y .- s : [y[1] - 2s[1]; zeros(T, length(q) - 1)]
        @test value isa T && slopes isa Vector{T}
        @test slopes ≈ expected && isfinite(value)
        theirs, their_slopes = enzyme(q, y)
        @test value ≈ first(density(q, y))
        @test value ≈ theirs
        like_enzyme((slopes,), (their_slopes,), (expected,); tolerance = sqrt(eps(T)))
    end
    whole && @test g(T[], T[]) == (0, T[])
    @test isequal(last(g(T[NaN], T[1])), T[NaN])
    # Nothing is allocated, and the loop of the density stands by itself.
    q, y = T.(randn(100)), T.(rand(100))
    fixed = prepare_nonallocating(generated, q, y)
    fixed(q, y)
    bytes(f, q, y) = kept_bytes(f, q, y)
    @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0
    @test last(fixed(q, y)) ≈ last(g(q, y))
end

@testset "what is written for log(1 + exp(x)), $T" for T in (Float64, Float32)
    of(name) = gradient_kernel(getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32")); active = :q)
    text(g) = join((string(r.source) for r in g.graph.recipes), "\n")
    q, y = T[0.3, -1.2], T[0.5, 1]
    # Its loop is its own, and the exponential is written out in the loop.
    @test occursin(r"^(\w+ = )?log1pexp\.\(q\)$"m, text(of(:by_name)))
    @test occursin("_native_exp.(q)", text(of(:exp_too)))
    # One number has no loop, and its value and its slope share the exponential.
    @test length(collect(eachmatch(r"\b(_native_)?exp\(", text(of(:one_number))))) == 1
    wide = getglobal(Softplus, T === Float64 ? :wide_one : :wide_one32)
    value, slopes = prepare(of(:wide_one))(q, y)
    @test value isa Float64
    @test value ≈ only(prepare(extract(wide; want = (:lp,)))(q, y)) rtol = 4eps()
    @test slopes isa Vector{T} && slopes ≈ y .- 1 ./ (1 .+ exp.(-q))
    for name in (:apart_before, :apart_after)
        value, slopes = prepare(of(name))(q, y)
        d = q .- y
        @test slopes ≈ 3 .- sign.(d) ./ (1 .+ exp.(abs.(d))) .+ 1 ./ (1 .+ exp.(-d))
        @test value ≈ 3 * sum(d) + sum(log1p.(exp.(.-abs.(d)))) + sum(Softplus.logaddexp.(q, y))
    end
    k, m = [1, 5, 2], [1, 2, 700]
    value, slopes = prepare(of(:whole_numbers))(T[1, 2, 3], k, m)
    @test slopes isa Vector{T} && slopes ≈ T.(Softplus.logaddexp.(k, m)) && value ≈ sum(T[1, 2, 3] .* Softplus.logaddexp.(k, m))
end

@testset "log(1 + exp(x)) in JavaScript, and beside its exponential" begin
    q, y = [0.3, -1.2, 710.0, -745.0], [0.5, 1.0, 0.25, 0.75]
    generated = gradient_kernel(Softplus.as_written; active = :q)
    value, slopes = only(ReactiveKernels.js_run(ReactiveKernels.js_source(generated; name = :f), :f, [(q, y)])).value
    expected = prepare(generated)(q, y)
    @test value ≈ first(expected) && slopes ≈ last(expected)
    q = q[1:2]
    value, slopes = prepare(gradient_kernel(Softplus.exp_too; active = :q))(q, y[1:2])
    @test slopes ≈ y[1:2] .* exp.(q) .- 1 ./ (1 .+ exp.(-q))
end

@testset "logaddexp and its relatives, $T" for T in (Float64, Float32)
    of(name) = prepare(gradient_kernel(getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32")); active = :q))
    share(a, b) = T(1 / (1 + exp(big(b) - big(a))))
    far = T === Float64 ? 400 : 60
    for (q, y) in ((T[0.5, -1, 2], T[1, 1, 1]), (T[far, -far, 0], T[0, 0, 0]), (T[0.25], T[-3]), (T[], T[]))
        value, slopes = of(:two_ways)(q, y)
        @test value isa T && value ≈ T(sum(Softplus.logaddexp.(big.(2q), big.(y)); init = big(0.0)))
        @test slopes ≈ T[2 * share(2a, b) for (a, b) in zip(q, y)]
        isempty(q) && continue
        value, slopes = of(:one_beside_many)(q, y)
        @test value ≈ sum(Softplus.logaddexp.(q[1], y)) && slopes ≈ [sum(share.(q[1], y)); zeros(T, length(q) - 1)]
        value, slopes = of(:log_odds)(q, y)
        @test value ≈ sum(y .* Softplus.loglogistic.(q) .+ (1 .- y) .* Softplus.log1mlogistic.(q))
        @test slopes ≈ y .- T.(1 ./ (1 .+ exp.(-big.(q))))
    end
    # As `logaddexp` has it, and each of two equal ones gets a half.
    g = of(:two_ways)
    @test g(T[Inf, -Inf, 1], T[1, 1, Inf]) == (Inf, [2, 0, 0])
    @test g(T[-Inf], T[-Inf]) == (-Inf, [1]) && g(T[Inf], T[Inf]) == (Inf, [1]) && last(g(T[1], T[2])) == [1]
    @test all(isnan, (first(g(T[NaN], T[1])), only(last(g(T[NaN], T[1])))))
    # An array of `Bool` would allocate from 256 entries on.
    q, y = T.(randn(1000)), T.(randn(1000))
    for name in (:two_ways, :one_beside_many, :log_odds)
        fixed = prepare_nonallocating(gradient_kernel(getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32")); active = :q), q, y)
        bytes(f, q, y) = kept_bytes(f, q, y)
        @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0
        @test last(fixed(q, y)) ≈ last(of(name)(q, y))
    end
end

@testset "logaddexp of two numbers, $T" for T in (Float64, Float32)
    spec(name) = getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32"))
    pair = prepare(gradient_kernel(spec(:one_pair); active = :q))
    share(a, b) = T(1 / (1 + exp(big(b) - big(a))))
    # The value is the one that `logaddexp` gives, to the last bit.
    for (a, b) in ((0.5, -1), (-1, 0.5), (3, 3), (0, -0.0), (40, 1), (1, 40), (-700, -701), (1e-3, 90), (2, 2.0001))
        value, slopes = pair(T[a, b], T[0.25])
        @test value === Softplus.logaddexp(T(a), T(b)) + T(0.25) * T(a)
        @test slopes ≈ [share(T(a), T(b)) + T(0.25), share(T(b), T(a))]
    end
    for (a, b) in ((Inf, 1), (1, Inf), (-Inf, 1), (Inf, Inf), (-Inf, -Inf), (Inf, -Inf))
        value, slopes = pair(T[a, b], T[0])
        @test isequal(value, Softplus.logaddexp(T(a), T(b)) + 0 * T(a))
        @test slopes == (a == b ? [0.5, 0.5] : a > b ? [1, 0] : [0, 1])
    end
    @test all(isnan, [first(pair(T[NaN, 1], T[1])); last(pair(T[NaN, 1], T[1]))])
    # Julia has no such call either, and the refusal names what the author wrote.
    for (name, called) in (:no_dot => "logaddexp", :no_dot_one => "log1pexp")
        refusal = try gradient_kernel(spec(name); active = :q) catch e; e end
        @test refusal isa GradientError && occursin("`$called` cannot be called with", sprint(showerror, refusal))
    end
    # The value and both slopes read one exponential.
    @test count(r"\b(_native_)?exp\(", join((string(r.source) for r in gradient_kernel(spec(:one_pair); active = :q).graph.recipes), "\n")) == 1

    loop = gradient_kernel(spec(:one_by_one); active = :q)
    enzyme = ad_value_and_gradient_kernel(Softplus.one_by_one, AutoEnzyme(); active = :q, want = :lp)
    bytes(f, q, y) = kept_bytes(f, q, y)
    for (q, y) in ((T[0.3, 0.7], T[0.5, 1, -2]), (T[0.3, 0.7], T[]), (T[0.3, -90], T[1, 1]), (T[0.3, 0.7], T.(randn(1000))))
        value, slopes = prepare(loop)(q, y)
        there = enzyme(Float64.(q), Float64.(y))
        # In 32 bits a long loop loses digits on both ways.
        rtol = T === Float64 ? 1e-10 : 1e-3
        # The loop once more in more digits, and the difference of its values.
        by_hand(a, b) = foldl((total, yk) -> (x = yk * b; max(total, x) + log1p(exp(-abs(total - x))) - a / 4), big.(y); init = 2a)
        a, b, h = big(q[1]), big(q[2]), big"1e-20"
        exact = [by_hand(a + h, b) - by_hand(a - h, b), by_hand(a, b + h) - by_hand(a, b - h)] ./ 2h
        @test isapprox(value, by_hand(a, b); rtol) && isapprox(slopes, exact; rtol, atol = rtol / 100)
        @test isapprox(value, first(there); rtol)
        like_enzyme((slopes,), (last(there),), (Float64.(exact),); tolerance = rtol)
        fixed = prepare_nonallocating(loop, q, y)
        @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0 && isapprox(last(fixed(q, y)), slopes)
        # JavaScript takes numbers of 64 bits only.
        T === Float64 && length(y) < 1000 && for g in (loop, gradient_kernel(spec(:one_pair); active = :q))
            isempty(y) && g !== loop && continue
            there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value
            here = prepare(g)(q, y)
            @test first(there) ≈ first(here) && last(there) ≈ last(here)
        end
    end
end

# Beside its slope the value is not the core's `log1pexp` bit for bit: both use one exponential.
@testset "how far `log1pexp` of a number is off beside its slope, $T" for (T, name) in ((Float64, :just_one), (Float32, :just_one32))
    ours = prepare(gradient_kernel(getglobal(Softplus, name); active = :q))
    # The last two: next to the largest number whose exponential is finite, and to the smallest that has one.
    for x in T[range(-80, 80; length = 2001); range(-1, 1; length = 1001); T === Float64 ? [700, -745] : [88, -100]]
        value, slope = ours([x])
        exact, exact_slope = setprecision(() -> (log1p(exp(big(x))), inv(1 + exp(-big(x)))), 256)
        @test abs(value - exact) <= 2 * eps(T(exact)) && abs(only(slope) - exact_slope) <= 2 * eps(T(exact_slope))
        @test abs(value - Softplus.log1pexp(x)) <= 3 * eps(value)
    end
end

# A shader computes with 32 bits.
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "logaddexp of two numbers in WebGPU: $name" for name in (:one_pair32, :one_by_one32)
    g = gradient_kernel(getglobal(Softplus, name); active = :q)
    y = Float32[0.5, 1, -2]
    source = wgsl_source(g, Float32[0.3, -1.2], y)
    if rk_wgsl_available(source)
        for q in (Float32[0.3, -1.2], Float32[-1.2, 0.3], Float32[2, 2], Float32[60, 1])
            got = rk_wgsl_evaluate(source, (; q, y), 1)
            value, slopes = prepare(g)(q, y)
            @test all(iszero, got["failures"])
            @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(got["q_bar"], slopes; rtol = 1e-4)
        end
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

# A comparison of one entry with a number computed elsewhere turns on the last
# digit, and the vector softplus and `LogExpFunctions.log1pexp` can differ there.
# So the routes need not take the same arm. In every call the slope belongs to
# the value that the call returns.
@kernel arm_of_logistic(x::Vector{Float64}, t::Float64, c::Float64, i::Int) = begin
    y = log.(logistic.(x))
    s::Float64 = y[i] == c ? t : -t
end
@kernel arm_of_softplus(x::Vector{Float64}, t::Float64, c::Float64, i::Int) = begin
    y = log1pexp.(x)
    s::Float64 = y[i] == c ? t : -t
end

# Report 1s2qruk. The nine calls without marks are in
# benchmark/repro_enzyme_branch_on_constant_broadcast.jl. The two Julia 1.12
# instruction patterns have a separate reproducer in
# benchmark/repro_enzyme_branch_broadcast_ref.jl.
# Only t is active. The vector used for the comparison depends on x alone.
# Match the failing instruction and method without depending on LLVM's numbering.
# Any registered Enzyme may raise these, and our own build must not.
function branch_activity_error(err, name, route, input)
    input in (:threshold, :equal, :unequal) || return false
    isdefined(Enzyme, :dogfood_libenzyme) && return false
    err isa Enzyme.Compiler.EnzymeRuntimeActivityError || return false
    msg = sprint(showerror, err)
    occursin("Unknown object of type Vector{Float64}", msg) || return false
    julia = (VERSION.major, VERSION.minor)
    if julia == (1, 10) && name == "softplus" && route === :direct_reused
        return occursin("NonAllocatingKernel{", msg) &&
               occursin(r"Mismatched activity for:\s+store \{\} addrspace\(10\)\*", msg)
    end
    julia == (1, 12) && name == "logistic" || return false
    occursin(r"Mismatched activity for:.* = phi ptr addrspace\(10\)", msg) || return false
    if route === :public_reused
        return occursin("_ADNonAllocatingKernelCall{2, false", msg) &&
               occursin(r"const val:\s+ptr addrspace\(10\)", msg)
    end
    route === :direct_reused && occursin("_MaterializeStep", msg) &&
        occursin(r"const val:.*load atomic ptr.*::Broadcasted", msg)
end

function report_branch_call(name, route, input, outcome)
    println("1s2qruk ", name, " ", route, " ", input, " Julia ", VERSION,
            " Enzyme ", pkgversion(Enzyme), " EnzymeCore ", pkgversion(Enzyme.EnzymeCore),
            " ", outcome)
end

@testset "a branch on the last digit of one entry: $name" for (name, kernel, x, c, i) in (
        ("logistic", arm_of_logistic, [-800.0, -745.2, -40.0, -37.0, -5.0, -0.5, -0.0, 0.0, 0.3, 1.0, 12.0, 34.0, 36.5, 40.0, 710.0],
         loglogistic(34.0), 12),
        ("softplus", arm_of_softplus, repeat([0.001488, 0.006222, 0.010214], 8), log1pexp(0.001488), 1))
    # The last entry is exactly 0 by both functions: there the arm is known.
    x = [x; name == "logistic" ? Inf : -Inf]; last_entry = length(x)
    args = (x, 2.0, c, i)
    mode = AutoEnzyme(; mode = Enzyme.Reverse)
    by_backend(f) = (op = prepare_ad(f, mode, args...; active = :t); (a...) -> ad_value_and_gradient(op, a...))
    by_enzyme(f) = function (x, t, c, i)
        slopes, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active, Enzyme.Const(x),
                                        Enzyme.Active(t), Enzyme.Const(c), Enzyme.Const(i))
        value, slopes[2]
    end
    plain, reused = prepare(kernel), prepare_nonallocating(kernel, args...)
    generated = gradient_kernel(kernel; active = :t)
    arms = ((2.0, 1.0), (-2.0, -1.0))
    for route in (plain, reused)
        @test route(args...) in first.(arms)
        @test route(x, 2.0, 0.0, last_entry) === 2.0
        @test route(x, 2.0, 1.0, last_entry) === -2.0
    end
    # Each route has a test set of its own, so that an unknown error in one leaves the others tested.
    @testset "$label" for (label, route) in (
            (:public_plain, by_backend(plain)), (:public_reused, by_backend(reused)),
            (:direct_plain, by_enzyme(plain)), (:direct_reused, by_enzyme(reused)),
            (:generated, prepare(generated)),
            (:generated_reused, prepare_nonallocating(generated, args...)))
        for (input, call) in ((:threshold, args), (:equal, (x, 2.0, 0.0, last_entry)),
                              (:unequal, (x, 2.0, 1.0, last_entry)))
            result = try
                route(call...)
            catch err
                branch_activity_error(err, name, label, input) || rethrow()
                report_branch_call(name, label, input, "EnzymeRuntimeActivityError")
                for line in eachline(IOBuffer(sprint(showerror, err)))
                    occursin("Mismatched activity for:", line) && println(strip(line))
                end
                @test_broken false
                continue
            end
            if (name == "softplus" && label === :direct_reused) ||
               (name == "logistic" && label in (:public_reused, :direct_reused))
                report_branch_call(name, label, input, result)
            end
            if input === :threshold
                @test result in arms
            elseif input === :equal
                @test result === (2.0, 1.0)
            else
                @test result === (-2.0, -1.0)
            end
        end
    end
end
@testset "slopes through logistic and tanh in WebGPU: $name" for name in (:chance32, :bent32)
    g, y = gradient_kernel(getglobal(FlatLoops, name); active = :q, want = :lp), Float32[1, 0, 0.5]
    source = wgsl_source(g, Float32[0.3, -1.2, 4], y)
    if rk_wgsl_available(source)
        for q in (Float32[0.3, -1.2, 4], Float32[20, -20, 0])
            got = rk_wgsl_evaluate(source, (; q, y), 1)
            value, slopes = prepare(g)(q, y)
            @test all(iszero, got["failures"])
            @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(got["q_bar"], slopes; rtol = 1e-4)
        end
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end
