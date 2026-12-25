# `log(1 + exp(x))`: its value and slope far out in both directions, for both
# number types, and its loop.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

module Softplus
using ReactiveKernels
using LogExpFunctions: log1pexp, logaddexp, loglogistic, log1mlogistic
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
        @test value ≈ theirs && slopes ≈ their_slopes
    end
    whole && @test g(T[], T[]) == (0, T[])
    @test isequal(last(g(T[NaN], T[1])), T[NaN])
    # Nothing is allocated, and the loop of the density stands by itself.
    q, y = T.(randn(100)), T.(rand(100))
    fixed = prepare_nonallocating(generated, q, y)
    fixed(q, y)
    bytes(f, q, y) = @allocated f(q, y)
    @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0
    @test last(fixed(q, y)) ≈ last(g(q, y))
end

@testset "what is written for log(1 + exp(x)), $T" for T in (Float64, Float32)
    of(name) = gradient_kernel(getglobal(Softplus, Symbol(name, T === Float64 ? "" : "32")); active = :q)
    text(g) = join((string(r.source) for r in g.graph.recipes), "\n")
    q, y = T[0.3, -1.2], T[0.5, 1]
    # Its loop is its own, and the exponential is written out in the loop.
    @test occursin(r"^(\w+ = )?log1pexp\.\(q\)$"m, text(of(:by_name)))
    @test occursin("_native_scalar_exp.(q)", text(of(:exp_too)))
    # One number has no loop, and its value and its slope share the exponential.
    @test length(collect(eachmatch(r"\bexp\(", text(of(:one_number))))) == 1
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
        bytes(f, q, y) = @allocated f(q, y)
        @test (bytes(fixed, q, y); bytes(fixed, q, y)) == 0
        @test last(fixed(q, y)) ≈ last(of(name)(q, y))
    end
end
