# Arrays with different axes in one step, and `K + s * I`. Toy data. Each gradient
# is compared with a central difference of the density and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
using DifferentiationInterface: AutoEnzyme
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice

module Axes
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}

@kernel by_column(A::M, x::V, y::V) = begin
    lp::Float64 = sum(sin, A .- x) + sum(A .* x) + sum(cos, y[1] .* (x .+ A .* A))
end
@kernel by_row(A::M, x::V, y::V) = begin
    lp::Float64 = sum(sin, A .- y') + sum(A .* y') + sum(y' ./ exp.(A)) + sum(abs2, x .* y')
end
@kernel column_and_row(A::M, x::V, y::V) = begin
    D = abs2.(x .- x')
    lp::Float64 = sum(exp, -D) + sum(x .+ y') + sum(sin, x .+ A .* transpose(y))
end
@kernel sums_of_rows(A::M, x::V, y::V) = begin
    s = sum(exp.(A); dims = 2)
    lp::Float64 = sum(log.(s)) + sum(sin, A ./ s) + sum(abs2, A; dims = 2)[1, 1] * y[2]
end
@kernel sums_of_columns(A::M, x::V, y::V) = begin
    s = sum(A, dims = 1)
    lp::Float64 = sum(sin, s) + sum(A .* s) + sum(vec(s) .* y) + sum(abs2, exp.(s) .- y')
end
@kernel log_softmax(A::M, x::V, y::V) = begin
    P = A .- logsumexp(A; dims = 2)
    lp::Float64 = sum(P .* A) + sum(sin, logsumexp(A; dims = 1)) - sum(logsumexp(A .* x; dims = 2))
end
@kernel shapes(A::M, x::V, y::V) = begin
    X = reshape(y, 1, length(y))
    lp::Float64 = sum(sin, A .* reshape(vec(A), size(A, 1), size(A, 2))) + sum(X) + sum(cos, vec(A)[2:end]) + sum(abs2, A * reshape(y, :, 1))
end
@kernel products(A::M, x::V, y::V) = begin
    lp::Float64 = dot(A, A .* 2) + dot(x, A, y) + sum(sin, x' * A) + dot(x, x) * tr(A * A') + sum(cos, x * y') + dot(A, sin.(A))
end
@kernel plus_identity(A::M, x::V, y::V) = begin
    K = A * A' + exp(x[1]) * I
    H = 2.0 * (x * x') - I
    lp::Float64 = logdet(cholesky(Symmetric(K))) + sum(sin, H) + sum(cos, K .* (x[1] .+ (1 - x[1]) * I(length(x)))) + sum(sin, I + K)
end
# `2 * y'` is a row, and `2 .* y'` a matrix with one row.
@kernel rows(A::M, x::V, y::V) = begin
    lp::Float64 = (2 * y') * (A' * x) + (x[1] * y' - y' / 3) * y + sum(sin, (y' - x' * A) * A') + sum(-y') +
        sum(exp.(y') .* A) + sum(sin, exp.(y') * A') + sum((2 .* y') * y)
end
const KERNELS = (; by_column, by_row, column_and_row, sums_of_rows, sums_of_columns, log_softmax, shapes, products, plus_identity, rows)
end

include("differences.jl")

points_with(n, k) = (Float64[sin(i + 2j) + (i == j) for i in 1:n, j in 1:k], Float64[cos(i) for i in 1:n], Float64[1 / 2 + sin(i) for i in 1:k])
@testset "several axes" begin
@testset "$name, $n rows and $k columns" for (name, kernel) in pairs(Axes.KERNELS), (n, k) in ((4, 3), (1, 2), (3, 5), (5, 5))
    args = points_with(n, k)
    g = gradient_kernel(kernel; active = (:A, :x, :y))
    value, slopes... = prepare(g)(args...)
    density = prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    @test value ≈ f(args...)
    for i in 1:3
        @test size(slopes[i]) == size(args[i])
        @test close_to(slopes[i], difference(f, args, i); tolerance = 1e-8)
    end
    theirs = try ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :x, :y), want = :lp)(args...) catch e; e end
    theirs isa Exception ? println("  Enzyme does not take ", name, ": ", first(sprint(showerror, theirs), 150)) :
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    reusing = prepare_nonallocating(g, points_with(4, 3)...)
    @test all(close_to(a, b; tolerance = 1e-13) for (a, b) in zip(Tuple(reusing(args...))[2:end], slopes))
end
@testset "no bytes: $name" for (name, kernel) in pairs(Axes.KERNELS)
    args = points_with(4, 3)
    reusing = prepare_nonallocating(gradient_kernel(kernel; active = (:A, :x, :y)), args...)
    reusing(args...); reusing(args...)
    if name === :shapes && VERSION < v"1.11"
        # Julia 1.10 makes an array header for each `reshape` and `vec`, also in the
        # density. Six of them, and no numbers.
        @test allocated(reusing, args) <= 6 * 96
    else
        @test allocated(reusing, args) == 0
    end
end

if ReactiveKernelsJS.default_node() !== nothing
    @testset "the same gradient in JavaScript: $name" for name in (:by_column, :by_row, :column_and_row, :sums_of_rows, :sums_of_columns)
        g, args = gradient_kernel(Axes.KERNELS[name]; active = (:A, :x, :y)), points_with(4, 3)
        printed = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test all(close_to(a, b; tolerance = 1e-12) for (a, b) in zip(Tuple(printed)[2:end], Tuple(prepare(g)(args...))[2:end]))
    end
end
@testset "no JavaScript: $name" for name in (:log_softmax, :shapes, :products, :plus_identity, :rows)
    @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(gradient_kernel(Axes.KERNELS[name]; active = (:A, :x, :y)); name = :f)
end
@testset "no WebGPU: $name" for (name, kernel) in pairs(Axes.KERNELS)
    args = map(x -> Float32.(x), points_with(4, 3))
    @test_throws ProcedureError wgsl_source(gradient_kernel(kernel; active = (:A, :x, :y)), args...)
end
end

# The rules that ReactiveKernels owns, over arrays with different axes and over a triangle.
module RulesOverAxes
using ReactiveKernels, LinearAlgebra
using ReactiveKernels: rk_log1pexp
using ReactiveKernelsDistributionKernels.DistributionKernelSources: logbeta
const V, M = Vector{Float64}, Matrix{Float64}
@kernel beside_a_column(A::M, x::V, y::V) = begin
    a, b = exp.(A), exp.(x)
    lp::Float64 = sum(logbeta.(a, b)) + sum(sin, logbeta.(b, a)) + sum(A .* logbeta.(x[1]^2 + 1, b))
end
@kernel beside_a_row(A::M, x::V, y::V) = begin
    lp::Float64 = sum(logbeta.(exp.(A), exp.(y'))) + sum(sin, rk_log1pexp.(A .* y')) + sum(rk_log1pexp.(y') .* A)
end
@kernel along_an_axis(A::M, x::V, y::V) = begin
    lp::Float64 = sum(abs2, sum(rk_log1pexp, A; dims = 1)) + sum(rk_log1pexp.(sum(A; dims = 2)) .* A)
end
@kernel over_a_triangle(A::M, x::V, y::V) = begin
    L = LowerTriangular(A * A')
    lp::Float64 = sum(rk_log1pexp.(L)) + sum(sin, rk_log1pexp.(L .* x)) + rk_log1pexp(logdet(cholesky(Symmetric(A * A' + I))))
end
const KERNELS = (; beside_a_column, beside_a_row, along_an_axis, over_a_triangle)
end
@testset "rules over several axes" begin
@testset "$name, $n rows and $k columns" for (name, kernel) in pairs(RulesOverAxes.KERNELS), (n, k) in ((4, 3), (1, 2), (3, 5))
    args = points_with(n, k)
    g, density = gradient_kernel(kernel; active = (:A, :x, :y)), prepare(extract(kernel; want = :lp))
    value, slopes... = prepare(g)(args...)
    f(args...) = density(args...)
    @test value ≈ f(args...)
    @test all(i -> close_to(slopes[i], difference(f, args, i); tolerance = 1e-8), 1:3)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :x, :y), want = :lp)(args...)
    @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
    reusing = prepare_nonallocating(g, points_with(4, 3)...)
    @test all(close_to(a, b; tolerance = 1e-13) for (a, b) in zip(Tuple(reusing(args...))[2:end], slopes))
    reusing(args...)
    @test allocated(reusing, args) == 0
end
end
