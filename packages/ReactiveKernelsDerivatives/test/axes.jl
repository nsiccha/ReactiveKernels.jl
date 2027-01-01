# Arrays with different axes in one step, and `K + s * I`. Toy data. Each gradient
# is compared with a central difference of the density and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
import ReactiveKernelsWGSL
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
    if name === :shapes
        # Julia makes an array header for each `reshape` and `vec`, also in the density. At most six of them, and no
        # numbers. On 1.12.7 it is 48 bytes for a `reshape` and 32 for a `vec`: 208 for the three and the two here, and
        # 128 for the two and the one in the density alone.
        @test allocated(reusing, args) <= 6 * (VERSION < v"1.11" ? 96 : 48)
    else
        @test allocated(reusing, args) == 0
    end
end

if ReactiveKernelsJS.default_node() !== nothing
    @testset "the same gradient in JavaScript: $name" for name in (:by_column, :by_row, :column_and_row, :sums_of_rows, :sums_of_columns, :log_softmax)
        g, args = gradient_kernel(Axes.KERNELS[name]; active = (:A, :x, :y)), points_with(4, 3)
        printed = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test all(close_to(a, b; tolerance = 1e-12) for (a, b) in zip(Tuple(printed)[2:end], Tuple(prepare(g)(args...))[2:end]))
    end
end
@testset "no JavaScript: $name" for name in (:shapes, :products, :plus_identity, :rows)
    @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(gradient_kernel(Axes.KERNELS[name]; active = (:A, :x, :y)); name = :f)
end
# This shows nothing about the printer of WebGPU: these kernels are declared for numbers of
# 64 bits and get 32 here, which is refused before.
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

# What stands for a sum over one axis, or for its cotangent, still has one row or one
# column: behind a branch, a minus without a dot, a check, or a plate.
module AxesKept
using ReactiveKernels
const V, M = Vector{Float64}, Matrix{Float64}
# A sum of the columns that a branch reads from outside.
@kernel read_in_an_arm(A::M, y::V, flag::Bool) = begin
    s = sum(A; dims = 1)
    lp::Float64 = if flag
        sum(sin.(s) .* A)
    else
        sum(abs2, s)
    end
end
# A sum of the columns that a branch gives.
@kernel given_by_the_arms(A::M, y::V, flag::Bool) = begin
    s = if flag
        sum(A; dims = 1)
    else
        2 .* sum(A; dims = 1)
    end
    lp::Float64 = sum(s .* sin.(A))
end
@kernel columns_given(A::M, y::V, flag::Bool) = begin
    s = if flag
        sum(A; dims = 2)
    else
        sum(sin, A; dims = 2)
    end
    lp::Float64 = sum(s .* A) + sum(y)
end
@kernel negated(A::M, y::V, flag::Bool) = begin
    s = -sum(A; dims = 1)
    r = -(sum(A; dims = 2))
    lp::Float64 = sum(s .* sin.(A)) + sum(r .* A) + sum(y)
end
# A branch that the cells share, in a plate over a row.
@kernel a_plate_over_a_row(A::M, y::V, flag::Bool) = begin
    totals = sum(A; dims = 1)
    cells = plate(totals) do t
        if flag
            sin(t)
        else
            t * t
        end
    end
    lp::Float64 = sum(cells .* A) + sum(y)
end
@kernel shared_work_that_may_throw(A::M, y::V, flag::Bool) = begin
    totals = sum(abs2, A; dims = 1)
    k = y[1]
    cells = plate(totals) do t
        t * log(k)
    end
    lp::Float64 = sum(cells .* A) + sum(y)
end
const KERNELS = (; read_in_an_arm, given_by_the_arms, columns_given, negated, a_plate_over_a_row, shared_work_that_may_throw)
end
@testset "axes are kept" begin
@testset "$name, $flag, $n rows and $k columns" for (name, kernel) in pairs(AxesKept.KERNELS), flag in (true, false), (n, k) in ((3, 4), (1, 3), (3, 1))
    args = (Float64[1 + sin(i + 2j) / 2 for i in 1:n, j in 1:k], Float64[3 / 2 + cos(i) for i in 1:n], flag)
    g, density = gradient_kernel(kernel; active = (:A, :y)), prepare(extract(kernel; want = :lp))
    value, slopes... = prepare(g)(args...)
    f(args...) = density(args...)
    @test value ≈ f(args...)
    @test all(i -> close_to(slopes[i], difference(f, args, i); tolerance = 1e-8), 1:2)
    reusing = prepare_nonallocating(g, args...)
    @test all(close_to(a, b; tolerance = 1e-13) for (a, b) in zip(Tuple(reusing(args...))[2:end], slopes))
    @test allocated(reusing, args) == 0
end
@testset "Enzyme: $name" for (name, kernel) in pairs(AxesKept.KERNELS)
    args = (Float64[1 + sin(i + 2j) / 2 for i in 1:3, j in 1:4], Float64[3 / 2 + cos(i) for i in 1:3], true)
    _, slopes... = prepare(gradient_kernel(kernel; active = (:A, :y)))(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :y), want = :lp)(args...)
    @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, Tuple(theirs[2])))
end
end

# A sum over rows or columns gives one number for each, and so does the slope of what follows.
# A call in that slope runs once for each of them, and not for every entry of the matrix.
module ThinSlopes
using ReactiveKernels
const V, M = Vector{Float64}, Matrix{Float64}
@kernel of_columns(A::M, x::V, n::Int) = begin
    s = sum(abs2, A .- x; dims = 1)
    lp::Float64 = sum(sin, s)
end
@kernel of_rows(A::M, x::V, n::Int) = begin
    s = sum(abs2, A .- x; dims = 2)
    lp::Float64 = sum(sin, s)
end
@kernel of_roots(A::M, x::V, n::Int) = begin
    s = sum(abs2, A; dims = 1)
    lp::Float64 = sum(sin.(sqrt.(s)))
end
@kernel in_a_loop(A::M, x::V, n::Int) = begin
    lp::Float64 = begin
        t = 0.0
        for i in 1:n
            s = sum(A .* x[i]; dims = 1)
            t += sum(sin, s)
        end
        t
    end
end
@kernel in_an_arm(A::M, x::V, n::Int) = begin
    lp::Float64 = if n > 2
        sum(sin, sum(abs2, A .- x; dims = 1))
    else
        sum(sin, sum(A .* x; dims = 2))
    end
end
# The `sin` has an array of its own, as the slope reads it too. So it runs for each column, and its slope may.
@kernel gated(A::M, x::V, n::Int) = begin
    s = sum(A; dims = 1)
    lp::Float64 = sum(A .* sin.(s)) + n
end
# The squares are read again, so they have an array.
@kernel squares_read_twice(A::M, x::V, n::Int) = begin
    q = abs2.(A .- x)
    lp::Float64 = sum(sin, sum(q; dims = 1)) + sum(abs2, q)
end
const KERNELS = (; of_columns, of_rows, of_roots, in_a_loop, in_an_arm, gated, squares_read_twice)
# Arithmetic takes less time in the loop over the matrix than an array of its own does.
@kernel squared(A::M, x::V, n::Int) = begin
    s = sum(A; dims = 1)
    lp::Float64 = sum(abs2, s)
end
@kernel divided(A::M, x::V, n::Int) = begin
    s = sum(A; dims = 1)
    lp::Float64 = sum(log, s)
end
# The author's own line, which Julia runs for each entry of `B`, and for none if there is none.
@kernel authors(A::M, x::V, B::M) = begin
    lp::Float64 = sum(log.(x) .* B) + sum(abs2, A)
end
# So does the slope of a function in such a line: with no columns in `B`, neither runs.
@kernel sine_in_a_matrix(A::M, B::M, c::Float64) = begin
    u = sum(A; dims = 2) .+ c
    lp::Float64 = sum(sin.(u) .* B)
end
# Its slope takes the `sqrt` of `(1 .- u) .* (1 .+ u)`.
@kernel arcsine_in_a_matrix(A::M, B::M, c::Float64) = begin
    u = sum(A; dims = 2) ./ 20 .- c
    lp::Float64 = sum(asin.(u) .* B)
end
# The inner `asin` has an array of its own. Its slope may, but not together with that of the outer one.
@kernel arcsine_of_an_arcsine(A::M, B::M, c::Float64) = begin
    u = sum(A; dims = 2) ./ 20 .- c
    lp::Float64 = sum(asin.(asin.(u)) .* B)
end
@kernel power_in_a_matrix(A::M, B::M, c::Float64) = begin
    lp::Float64 = sum(2 .* (sum(A; dims = 2) .- 1) .^ 1.5 .* B) + c
end
@kernel in_a_loop_over_passes(A::M, B::M, c::Float64) = begin
    lp::Float64 = begin
        t = c
        for i in 1:2
            u = sum(A; dims = 2) .- i
            t += sum(u .^ 1.5 .* B) * t
        end
        t
    end
end
# Each with a `c` for which the function would throw, if it ran.
const IN_A_MATRIX = (; sine_in_a_matrix = (sine_in_a_matrix, Inf), arcsine_in_a_matrix = (arcsine_in_a_matrix, 2.0),
    arcsine_of_an_arcsine = (arcsine_of_an_arcsine, 1.0), power_in_a_matrix = (power_in_a_matrix, 2.0),
    in_a_loop_over_passes = (in_a_loop_over_passes, 2.0))
end
@testset "a call for each row or column runs once for each" begin
slope_lines(kernel) = split(join((string(r.source) for r in gradient_kernel(kernel; active = :A).graph.recipes), "\n"), "\n")
points(n) = ([sin(i + 2j) + 2 for i in 1:4, j in 1:3], [0.3, 1.2, 0.7, 2.0], n)
@testset "$name, $n" for (name, kernel) in pairs(ThinSlopes.KERNELS), n in (1, 3)
    args, g, density = points(n), gradient_kernel(kernel; active = :A), prepare(kernel)
    value, slope = prepare(g)(args...)
    @test value ≈ density(args...)
    @test close_to(slope, difference(density, args, 1); tolerance = 1e-8)
    reusing = prepare_nonallocating(g, args...)
    @test same_with_reused(reusing(args...), (value, slope))
    @test allocated(reusing, args) == 0
    # The line that makes an array of the cosines reads no matrix, and no other line has one.
    cosines = filter(contains("cos."), slope_lines(kernel))
    @test !isempty(cosines) && !any(contains("of_kind"), cosines)
end
# The slopes are as large as `A`. The squares would be too.
@testset "no array for the squares: $name, $n rows" for name in (:of_columns, :of_rows, :of_roots), n in (1, 2, 40)
    kernel = ThinSlopes.KERNELS[name]
    args = ([sin(i + 2j) + 2 for i in 1:n, j in 1:60], [cos(i) for i in 1:n], 1)
    g, density = gradient_kernel(kernel; active = :A), prepare(kernel)
    value, slope = prepare(g)(args...)
    @test value ≈ density(args...)
    @test close_to(slope, difference(density, args, 1); tolerance = 1e-7)
    @test same_with_reused(prepare_nonallocating(g, args...)(args...), (value, slope))
    n == 40 && @test allocated(prepare(g), args) < 1.5 * sizeof(args[1])
end
@testset "Enzyme: $name" for name in (:of_columns, :of_rows)
    args, kernel = points(1), ThinSlopes.KERNELS[name]
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :A, want = :lp)(args...)
    @test close_to(prepare(gradient_kernel(kernel; active = :A))(args...)[2], last(theirs); tolerance = 1e-11)
end
@testset "what stays in its loop" begin
    @test any(contains("of_kind.(A, 2 .* "), slope_lines(ThinSlopes.squared))
    @test any(contains(r"of_kind\.\(A, .* \./ v\)"), slope_lines(ThinSlopes.divided))
    @test any(contains("log.(x) .* B"), slope_lines(ThinSlopes.authors))
    A, x, B = ones(2, 3), [-1.0, 1.0], zeros(2, 0)
    @test prepare(gradient_kernel(ThinSlopes.authors; active = :A))(A, x, B) == (6.0, 2 .* A)
end
@testset "no columns, and a function that runs in a matrix: $name" for (name, (kernel, c)) in pairs(ThinSlopes.IN_A_MATRIX)
    g = prepare(gradient_kernel(kernel; active = :A))
    empty = (zeros(4, 0), zeros(4, 0), c)
    value, slope = g(empty...)
    @test value === prepare(kernel)(empty...) && size(slope) == (4, 0)
    args = ([sin(i + 2j) + 4 for i in 1:4, j in 1:3], [cos(i * j) for i in 1:4, j in 1:3], 0.5)
    @test close_to(g(args...)[2], difference(prepare(kernel), args, 1); tolerance = 1e-7)
end
end

# The gradient writes the sum of squares as its author does, so `cpp_source` has to know it with a broadcast inside.
module SquaresInCpp
using ReactiveKernels, ReactiveKernelsDerivatives
import ReactiveKernelsCpp
const V, M = Vector{Float64}, Matrix{Float64}
@kernel of_columns(X::M, m::V) = begin lp::Float64 = sum(sin, sum(abs2, X .- m; dims = 1)) end
@kernel of_rows(X::M, m::V) = begin lp::Float64 = sum(sin, sum(abs2, X .- m; dims = 2)) end
const COLUMNS, ROWS = gradient_kernel(of_columns; active = :X), gradient_kernel(of_rows; active = :X)
# The value and all slopes as one number.
@kernel columns_in_one(X::M, m::V, w::M) = begin both = COLUMNS(X, m); result::Float64 = both[1] + sum(both[2] .* w) end
@kernel rows_in_one(X::M, m::V, w::M) = begin both = ROWS(X, m); result::Float64 = both[1] + sum(both[2] .* w) end
end
@testset "the gradient with a sum of squares in C++: $name" for (name, kernel, gradient) in ((:columns_in_one, SquaresInCpp.columns_in_one, SquaresInCpp.COLUMNS), (:rows_in_one, SquaresInCpp.rows_in_one, SquaresInCpp.ROWS))
    source, native, compiler = ReactiveKernels.cpp_source(kernel; want = :result, name, runtime = :portable), prepare(kernel; want = :result), Sys.which("c++")
    @test any(r -> occursin("sum(abs2, X .- m;", string(r.source)), gradient.graph.recipes)
    compiler === nothing ? (@test_skip "running the gradient requires a C++ compiler") : mktempdir() do folder
        file(ending) = joinpath(folder, "kernel." * ending)
        write(file("cpp"), source)
        run(`$compiler -std=c++17 -O1 -fPIC -shared $(file("cpp")) -o $(file("so"))`)
        library = Libc.Libdl.dlopen(file("so"))
        try
            for n in (1, 3, 40), k in (1, 4)
                X, m, w, there = [sin(i + 2j) for i in 1:n, j in 1:k], cos.(1:n), [cos(3i - j) for i in 1:n, j in 1:k], Ref(NaN)
                # The record of the inputs: each array's address and its sizes.
                status = GC.@preserve X m w begin
                    inputs = Ref(((pointer(X), n, k), (pointer(m), n), (pointer(w), n, k)))
                    ccall(Libc.Libdl.dlsym(library, name), Cint, (Ptr{Cvoid}, Ref{Float64}), inputs, there)
                end
                @test status == 0 && isapprox(there[], native(X, m, w); rtol = 1e-12)
            end
        finally
            Libc.Libdl.dlclose(library)
        end
    end
end

@testset "a number that counts for each of no rows" begin
    @kernel no_columns(A::Matrix{Float64}, x::Vector{Float64}, w::Vector{Float64}) = begin
        lp::Float64 = sum(A .+ x) * w[1] + sum(abs2, x)
    end
    A, x = zeros(3, 0), [1.0, 2.0, 3.0]
    @test prepare(gradient_kernel(no_columns; active = :x))(A, x, [Inf])[2] == 2 .* x
    @test prepare(gradient_kernel(no_columns; active = :x))(A, x, [2.0]) == (14, 2 .* x)
end
@testset "rows of two kinds" begin
    @kernel two_kinds(x::Vector{Float64}, m::Vector{Float64}, y::Vector{Float64}) = begin
        r = (x' + transpose(m)) * y
        # The other one first, and a row of data between two others.
        t = (transpose(m) + x') * y + (x' - transpose([3.0, 4.0]) + x') * y
        lp::Float64 = sum(sin, r) + sum(cos, t) + (x' + m') * y
    end
    args = ([1.0, 2.0], [0.5, -1.0], [0.3, 0.7])
    f(args...) = Base.invokelatest(prepare(extract(two_kinds; want = :lp)), args...)
    value, slopes... = prepare(gradient_kernel(two_kinds; active = (:x, :m, :y)))(args...)
    @test value ≈ f(args...)
    @test all(k -> close_to(slopes[k], difference(f, args, k); tolerance = 1e-8), 1:3)
end

# The slope of each is a sum over other rows, and is counted along an axis or a diagonal.
module CountsOfTwoKinds
using ReactiveKernels, LinearAlgebra
const M, V = Matrix{Float64}, Vector{Float64}
@kernel along_an_axis(A::M, m::V, y::V) = begin; lp::Float64 = sum(y) * sum(m .+ A); end
@kernel along_both(A::M, m::V, y::V) = begin; lp::Float64 = sum(y) * sum(m .+ A) + sum(y) * sum(A .* 2 .- m) * m[1]; end
@kernel on_a_diagonal(A::M, m::V, y::V) = begin
    lp::Float64 = sum(y) * sum(Matrix(m[1] * I, length(m), 2)) + sum(y) * sum(A * A' + m[1] * I)
end
@kernel by_a_quotient(A::M, m::V, y::V) = begin; lp::Float64 = sum(sum(y) / m[1] .* (m .+ A)); end
const KERNELS = (; along_an_axis, along_both, on_a_diagonal, by_a_quotient)
end
@testset "a sum over rows meets a count along an axis: $name" for (name, kernel) in pairs(CountsOfTwoKinds.KERNELS)
    g = gradient_kernel(kernel; active = (:A, :m, :y))
    density = prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    for (rows, columns, others) in ((3, 2, 4), (1, 1, 1), (3, 0, 4), (3, 2, 0))
        args = (Float64[sin(i + 2j) for i in 1:rows, j in 1:columns], Float64[cos(i) for i in 1:rows], Float64[1 / 2 + i for i in 1:others])
        value, slopes... = prepare(g)(args...)
        @test value ≈ f(args...)
        theirs = Tuple(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :m, :y), want = :lp)(args...)[2])
        @test all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(slopes, theirs))
        @test all(k -> isempty(args[k]) || close_to(slopes[k], difference(f, args, k); tolerance = 1e-7), 1:3)
        reusing = prepare_nonallocating(g, args...)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
    end
end

# A matrix without rows or columns beside a vector: no entries, whatever the vector has.
# The slope behind each sum is infinite at `q[2] == 0`.
module NoEntries
using ReactiveKernels
const M, V = Matrix{Float64}, Vector{Float64}
@kernel vector_first(q::V, m::V, A::M) = begin; lp::Float64 = sum(m .* (A .* (1 / q[2]))); end
@kernel matrix_first(q::V, m::V, A::M) = begin; lp::Float64 = sum((A .* (1 / q[2])) .* m); end
@kernel both_active(q::V, m::V, A::M) = begin; lp::Float64 = sum((m .* q[1]) .* (A .* (1 / q[2]))); end
@kernel by_row(q::V, m::V, A::M) = begin; lp::Float64 = sum(m' .* (A' .* (1 / q[2]))); end
@kernel two_sums(q::V, m::V, A::M) = begin; lp::Float64 = sum(sin.(m .+ q[1]) .* A) * q[1] + sum(m .* (A .* (2 / q[2]))); end
@kernel column_and_row(q::V, x::V, y::V) = begin; lp::Float64 = sum(x .+ y') * q[1]^0.5; end
const KERNELS = (; vector_first, matrix_first, both_active, by_row, two_sums)
end
@testset "a matrix without entries beside a vector: $name" for (name, kernel) in pairs(NoEntries.KERNELS)
    g, density = gradient_kernel(kernel; active = :q), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for (rows, columns) in ((3, 0), (0, 2), (0, 0))
        args = ([0.5, 0.0], ones(rows), ones(rows, columns))
        @test prepare(g)(args...) == (0.0, [0.0, 0.0])
        like_enzyme(([0.0, 0.0],), (enzyme(args...)[2],), ([0.0, 0.0],))
    end
    args = ([0.5, 0.7], [0.3, -1.0, 2.0], [1.0 2.0; 0.5 -1.0; 3.0 0.1])
    value, slope = prepare(g)(args...)
    @test value ≈ f(args...)
    @test close_to(slope, difference(f, args, 1); tolerance = 1e-8)
    @test close_to(slope, enzyme(args...)[2]; tolerance = 1e-11)
    reusing = prepare_nonallocating(g, args...)
    reusing(args...); reusing(args...)
    @test allocated(reusing, args) == 0
end
@testset "a column and a row without entries" begin
    # Enzyme gives `NaN` for a number outside the sum; the true slope is 0.
    ours, density = prepare(gradient_kernel(NoEntries.column_and_row; active = :q)), prepare(extract(NoEntries.column_and_row; want = :lp))
    @test ours([0.0], [1.0, 2.0], Float64[]) == (0.0, [0.0])
    @test ours([0.0], Float64[], [1.0, 2.0]) == (0.0, [0.0])
    args = ([0.4], [1.0, 2.0], [0.5, 0.1, -3.0])
    @test close_to(ours(args...)[2], difference((a...) -> density(a...), args, 1); tolerance = 1e-8)
end

# Without rows `s` counts for nothing, also where the slope behind the sum is infinite.
@testset "a shift of a matrix without rows" begin
    @kernel shifted_sum(q::Vector{Float64}, B::Matrix{Float64}) = begin; lp::Float64 = sqrt(sum(B + q[1] * I)); end
    ours = prepare(gradient_kernel(shifted_sum; active = :q))
    @test ours([0.3], zeros(0, 0)) == (0.0, [0.0])
    @test ours([0.3], ones(2, 2))[2] ≈ [2 / (2 * sqrt(4.6))]
end

# A row, a column or a block of a matrix: read from data and from a matrix that moves.
module Slices
using ReactiveKernels
const V, M = Vector{Float64}, Matrix{Float64}
@kernel columns(q::V, X::M, k::Int) = begin; lp::Float64 = sum(abs2, X[:, 1] .* q[1] .+ X[:, k] .* q[2]); end
@kernel rows(q::V, X::M, k::Int) = begin; lp::Float64 = sum(sin.(X[1, :] .* q[1])) + sum(abs2, X[k, :] .* q[2]); end
@kernel blocks(q::V, X::M, k::Int) = begin; lp::Float64 = sum(abs2, X[:, 1:2] * q) + sum(abs2, X[1:k, :] .* q[1]) + sum(X[1:2, 1:k]) * q[2]; end
@kernel read_twice(q::V, X::M, k::Int) = begin
    x = X[:, k]
    lp::Float64 = sum(abs2, x .* q[1]) + sum(x) * q[2]
end
@kernel of_moving(q::V, X::M, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float64 = sum(abs2, A[:, 1]) + sum(sin.(A[k, :])) + sum(A[1:2, 1:k] .* X[1:2, 1:k])
end
@kernel lists_of_moving(q::V, X::M, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float64 = sum(abs2, A[[2, 1, 2], k]) + sum(A[:, [k, 1, k]] .* X[:, 1:3]) + sum(A[:, k]) * q[1] + sum(abs2, A[1:2:3, :])
end
@kernel column_in_a_pass(q::V, X::M, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float64 = begin
        s = 0.0
        for j in 1:size(A, 2)
            s += sum(abs2, A[:, j]) * q[1] + sum(sin.(A[k, :]))
        end
        s
    end
end
@kernel column_in_an_arm(q::V, X::M, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float64 = sum(abs2, A) + (k > 1 ? sum(abs2, A[:, k]) + A[1, 1] : sum(A[k, :]))
end
@kernel view_beside(q::V, X::M, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float64 = sum(view(A, :, k)) + sum(abs2, A[:, k]) + sum(abs2, view(A, 1, :))
end
@kernel gathered(q::V, X::M, rows::Vector{Int}, cols::Vector{Int}) = begin; lp::Float64 = sum(getindex.(Ref(X), rows, cols) .* q[1]); end
@kernel one_of_each(q::V, Xs::Vector{M}) = begin; lp::Float64 = sum(getindex.(Xs, 2, 1) .* q[1]); end
@kernel in_32_bits(q::Vector{Float32}, X::Matrix{Float32}, k::Int) = begin
    A = X .* q[1] .+ q[2]
    lp::Float32 = sum(abs2, X[:, 1] .* q[1]) + sum(abs2, A[:, k]) + sum(A[1:2, :])
end
@kernel parts_only(q::V, X::M, k::Int) = begin
    A = exp.(X .* q[1] .- q[2]) .* X .+ X .^ 2
    lp::Float64 = sum(A[:, k]) * A[2, 1] + sum(sin, A[1, :] .* X[1, :]) + sum(abs2, A[:, k]) + A[2, 1]
end
# Parts that share entries, a part beside the whole matrix, and parts without entries at `k == 2`.
@kernel overlapping(q::V, X::M, k::Int) = begin
    A = sin.(X .* q[1]) .+ q[2]
    lp::Float64 = sum(abs2, A[1:2, :]) + sum(cos, A[:, 1]) + A[1, 1]^3 + sum(abs2, A[[1, 1, 2], k])
end
@kernel beside_the_whole(q::V, X::M, k::Int) = begin
    A = sin.(X .* q[1]) .+ q[2]
    lp::Float64 = sum(abs2, A) + sum(A[:, k]) * q[1] + sum(abs2, A[1, :])
end
@kernel without_entries(q::V, X::M, k::Int) = begin
    A = sin.(X .* q[1]) .+ q[2]
    lp::Float64 = sum(A[:, 1:k-2]) + sum(abs2, A[3:k, :]) + A[1, 1] * q[1]
end
# Julia repeats the one row of the first matrix.
@kernel repeated_row(q::V, X::M, k::Int) = begin
    A = (X[1:1, :] .* X) .* q[1]
    lp::Float64 = sum(sin, A[k, :]) + sum(abs2, A[:, 1]) * q[2]
end
@kernel parts_in_an_arm(q::V, X::M, k::Int) = begin
    lp::Float64 = if k > 1
        A = sin.(X .* q[1]) .+ q[2]
        sum(abs2, A[:, k]) + A[1, 1]
    else
        sum(X) * q[1]
    end
end
# In one statement, where the way back keeps its matrix of zeros: column 1 has the entry written to.
@kernel written_between(q::V, X::M, k::Int) = begin
    lp::Float64 = begin
        B = X .* 2.0
        B[1, 1] = 7.0
        A = B .* q[1]
        sum(A[:, k]) + sum(abs2, A[:, 1])
    end
end
# Another call would give another value.
const calls = Ref(0)
counted(x) = (calls[] += 1; x + calls[])
@kernel another_each_time(q::V, X::M, k::Int) = begin
    A = counted.(X) .* q[1]
    lp::Float64 = sum(A[:, k]) + sum(A[2, :])
end
@kernel loop_over_a_part(q::V, X::M, k::Int) = begin
    A = sin.(X .* q[1]) .+ q[2]
    column = view(A, :, k)
    lp::Float64 = begin
        s = 0.0
        for a in column
            s += a^2
        end
        s
    end
end
const KERNELS = (; columns, rows, blocks, read_twice, of_moving, lists_of_moving, column_in_a_pass, column_in_an_arm, view_beside, parts_only, overlapping, beside_the_whole, without_entries, repeated_row, parts_in_an_arm, written_between, loop_over_a_part)
end
@testset "a slice of a matrix: $name" for (name, kernel) in pairs(Slices.KERNELS)
    g, density = gradient_kernel(kernel; active = :q), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    first_ones = ([0.3, -0.4], Float64[sin(i + 2j) for i in 1:5, j in 1:4], 2)
    reusing = prepare_nonallocating(g, first_ones...)
    for args in (first_ones, ([0.3, -0.4], Float64[cos(i * j) for i in 1:300, j in 1:400], 3))
        value, slope = prepare(g)(args...)
        @test value ≈ f(args...)
        @test close_to(slope, difference(f, args, 1); tolerance = 1e-7)
        @test close_to(slope, theirs(args...)[2]; tolerance = 1e-11)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        # A sum of products is added up in the loop here and by BLAS there.
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-11)
    end
    @test_throws BoundsError prepare(g)([0.3, -0.4], ones(5, 4), 6)
end
@testset "a slice of a matrix: under a dot, empty, in 32 bits, and of what the gradient is taken in" begin
    q, X = [1.3, -0.4], Float64[sin(i + 2j) for i in 1:5, j in 1:4]
    function theirs(kernel, args...; active = :q)
        value, slopes = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)(args...)
        slopes isa NamedTuple ? (value, slopes...) : (value, slopes)
    end
    same(ours, reference) = ours[1] ≈ reference[1] && all(close_to(a, b; tolerance = 1e-11) for (a, b) in zip(ours[2:end], reference[2:end]))
    for (kernel, args) in ((Slices.gathered, (q, X, [1, 2, 5], [4, 4, 1])), (Slices.one_of_each, (q, [X, 2X, 3X])),
            (Slices.blocks, (q, X, 0)), (Slices.columns, (q, zeros(0, 4), 2)), (Slices.of_moving, (q, X[:, 1:1], 1)))
        g, density = gradient_kernel(kernel; active = :q, want = :lp), prepare(extract(kernel; want = :lp))
        @test prepare(g)(args...)[1] ≈ density(args...)
        like_enzyme(prepare(g)(args...)[2:2], theirs(kernel, args...)[2:2], (difference((a...) -> density(a...), args, 1),); known = 1e-7)
        @test same(prepare_nonallocating(g, args...)(args...), prepare(g)(args...))
        # Both are linear in `q[1]`.
        kernel in (Slices.gathered, Slices.one_of_each) && @test prepare(g)(args...)[2] ≈ [prepare(g)(args...)[1] / q[1], 0]
    end
    args = Float32.(q), Float32.(X), 2
    value, slope = prepare(gradient_kernel(Slices.in_32_bits; active = :q))(args...)
    @test value isa Float32 && slope isa Vector{Float32}
    @test isapprox(slope, theirs(Slices.in_32_bits, args...)[2]; rtol = 1e-5)
    A = X .* q[1] .+ q[2]
    @test isapprox(slope, [2 * q[1] * sum(abs2, X[:, 1]) + 2 * dot(A[:, 2], X[:, 2]) + sum(X[1:2, :]), 2 * sum(A[:, 2]) + 2 * size(X, 2)]; rtol = 1e-5)
    for name in (:columns, :blocks, :of_moving, :lists_of_moving, :column_in_a_pass, :column_in_an_arm, :view_beside)
        kernel, args = Slices.KERNELS[name], (q, X, 2)
        density = prepare(extract(kernel; want = :lp))
        ours = prepare(gradient_kernel(kernel; active = (:q, :X), want = :lp))(args...)
        @test same(ours, theirs(kernel, args...; active = (:q, :X)))
        @test all(k -> close_to(ours[k+1], difference((a...) -> density(a...), args, k); tolerance = 1e-7), 1:2)
    end
end
@testset "parts of a matrix: the gradient in the matrix, and no zeros for the whole of it" begin
    q, X = [0.3, -0.4], Float64[sin(i + 2j) for i in 1:5, j in 1:4]
    for kernel in (Slices.parts_only, Slices.of_moving, Slices.view_beside, Slices.overlapping, Slices.beside_the_whole, Slices.without_entries, Slices.parts_in_an_arm)
        density = prepare(extract(kernel; want = :lp))
        f(args...) = density(args...)
        slope = prepare(gradient_kernel(kernel; active = :X))(q, X, 2)[2]
        @test close_to(slope, difference(f, (q, X, 2), 2); tolerance = 1e-7)
        @test close_to(slope, ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :X, want = :lp)(q, X, 2)[2]; tolerance = 1e-11)
    end
    # What a loop hands back to a part, by hand.
    A = sin.(X .* q[1]) .+ q[2]
    @test close_to(prepare(gradient_kernel(Slices.loop_over_a_part; active = :q))(q, X, 2)[2],
        [2 * sum(A[:, 2] .* cos.(X[:, 2] .* q[1]) .* X[:, 2]), 2 * sum(A[:, 2])]; tolerance = 1e-13)
    # The arm that makes no matrix, after the one that does.
    in_an_arm = prepare_nonallocating(gradient_kernel(Slices.parts_in_an_arm; active = :q, want = :lp), q, X, 2)
    in_an_arm(q, X, 2); in_an_arm(q, X, 1); in_an_arm(q, X, 1)
    @test close_to(in_an_arm(q, X, 1)[2], [sum(X), 0.0]; tolerance = 1e-13)
    @test allocated(in_an_arm, (q, X, 1)) == 0
    # The matrix as it was made once, not made anew for the way back.
    made_once = prepare(gradient_kernel(Slices.another_each_time; active = :q, want = :lp))
    primal = prepare(extract(Slices.another_each_time; want = :lp))
    from_zero(call, args...) = (Slices.calls[] = 0; call(args...))
    for k in (1, 2)
        @test close_to(from_zero(made_once, q, X, k)[2], difference((a...) -> from_zero(primal, a...), (q, X, k), 1); tolerance = 1e-7)
    end
    # An entry that is not read has no say, also where it is infinite.
    X[5, 4] = Inf
    @test all(isfinite, prepare(gradient_kernel(Slices.parts_only; active = :q))(q, X, 2)[2])
    steps(kernel) = [string(r.source) for r in gradient_kernel(kernel; active = :q).graph.recipes]
    @test !any(contains("add_at!(Base.zero.(v"), steps(Slices.parts_only)) && !any(contains("add_at!(Base.zero.(v"), steps(Slices.view_beside))
end

# A chain of three states, given by the logarithms of its steps. With steps of probability 0 nothing
# leads to the third one: a whole column of logarithms is `-Inf`, and so is its `logsumexp`.
module Unreachable
using ReactiveKernels
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}
@kernel by_column(q::V, steps::M, y::V) = begin
    before = steps[1, :] .+ q .* y
    after = vec(logsumexp(before .+ steps; dims = 1)) .+ q .* y .^ 2
    lp::Float64 = logsumexp(after)
end
@kernel by_row(q::V, steps::M, y::V) = begin
    before = steps[1, :] .+ q .* y
    after = vec(logsumexp(before' .+ steps'; dims = 2)) .+ q .* y .^ 2
    lp::Float64 = logsumexp(after)
end
@kernel alone(q::V, steps::M, y::V) = begin
    lp::Float64 = logsumexp(steps[:, 1] .+ q) + exp(logsumexp(steps[:, 3] .+ q .* y)) + log(sum(exp.(steps[:, 2] .+ q)))
end
@kernel nowhere(q::V, steps::M) = begin; lp::Float64 = logsumexp(steps[:, 3] .+ q); end
@kernel nowhere_in_a_column(q::V, steps::M) = begin; lp::Float64 = sum(logsumexp(steps .+ q; dims = 1)); end
@kernel printed(q::V, p::V, none::V) = begin
    lp::Float64 = log(sum(exp.(log.(p) .+ q))) + exp(log(sum(exp.(log.(none) .+ q))))
end
@kernel printed32(q::Vector{Float32}, p::Vector{Float32}, none::Vector{Float32}) = begin
    lp::Float32 = log(sum(exp.(log.(p) .+ q))) + exp(log(sum(exp.(log.(none) .+ q))))
end
end
@testset "a state that nothing leads to: $name" for name in (:by_column, :by_row, :alone)
    kernel, args = getglobal(Unreachable, name), ([0.3, 0.7, -0.2], log.([0.6 0.4 0.0; 0.3 0.7 0.0; 0.5 0.5 0.0]), [0.5, -1.0, 2.0])
    density = prepare(extract(kernel; want = :lp))
    reusing = prepare_nonallocating(gradient_kernel(kernel; active = :q, want = :lp), args...)
    value, slope = reusing(args...)
    slope = copy(slope)
    @test isfinite(value) && value ≈ density(args...)
    @test close_to(slope, difference((a...) -> density(a...), args, 1); tolerance = 1e-7)
    reusing(args...)
    @test allocated(reusing, args) == 0
end
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
isdefined(@__MODULE__, :shader_unless) || include("shaders.jl")
@testset "nothing leads anywhere: $name" for name in (:nowhere, :nowhere_in_a_column)
    # The density is `-Inf` and has no slope. The entries of `-Inf` hand on 0, as with Enzyme.
    args = ([0.3, 0.7, -0.2], log.([0.6 0.4 0.0; 0.3 0.7 0.0; 0.5 0.5 0.0]))
    kernel = getglobal(Unreachable, name)
    value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(args...)
    softmax(x) = exp.(x) ./ sum(exp.(x))
    true_one = name === :nowhere ? zeros(3) : softmax(args[2][:, 1] .+ args[1]) .+ softmax(args[2][:, 2] .+ args[1])
    @test value == -Inf
    like_enzyme((slope,), (last(theirs),), (true_one,))
end
@testset "a state that nothing leads to, in JavaScript and WebGPU" begin
    q, p, none = [0.3, 0.7, -0.2], [0.6, 0.4, 0.0], zeros(3)
    shares = p .* exp.(q) ./ sum(p .* exp.(q))
    g = gradient_kernel(Unreachable.printed; active = :q, want = :lp)
    @test last(prepare(g)(q, p, none)) ≈ shares
    if ReactiveKernelsJS.default_node() !== nothing
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, p, none)])).value
        @test last(there) ≈ shares
    end
    g32, args = gradient_kernel(Unreachable.printed32; active = :q, want = :lp), map(x -> Float32.(x), (q, p, none))
    value, slope = prepare(g32)(args...)
    @test slope isa Vector{Float32} && slope ≈ shares
    source = wgsl_source(g32, args...)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q = args[1], p = args[2], none = args[3]), 1)
        @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(Float32.(vec(got["q_bar"])), slope; rtol = 1e-4)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

# Arrays beside and below each other: each gets its own columns or rows of the gradient.
module BesideKernels
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
@kernel columns(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin.(hcat(x .* q[1], x, x .* q[2]) .* q[3])); end
@kernel matrix_and_vector(q::V, x::V, X::M) = begin
    H = hcat(X .* q[1], x .* q[2], X)
    lp::Float64 = sum(sin.(H)) + sum(abs2, H[:, 1])
end
@kernel counted_only(q::V, x::V, X::M) = begin; lp::Float64 = sum(hcat(X .* q[1], x .* q[2])) + sum(vcat(q[1], x .* q[3])); end
@kernel numbers(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin.(vcat(q[1], q[2]^2, 1.0) .* q[3])) + sum(cos.(hcat(q[2], q[1]))); end
@kernel vectors(q::V, x::V, X::M) = begin; v = vcat([0.0], x .* q[1], q, x); lp::Float64 = sum(sin.(v .* v)); end
@kernel literal(q::V, x::V, X::M) = begin; v = [q[1]; x .* q[2]]; H = [v v .* q[3]]; lp::Float64 = sum(sin.(H)); end
@kernel row_above(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin.(vcat(zeros(1, size(X, 2)), X .* q[1], X))); end
@kernel rows_below(q::V, x::V, X::M) = begin; a = x .* q[1]; lp::Float64 = sum(sin.(vcat(a', x', (a .* q[2])'))) + sum(cos.(hcat(a', x', q[2]))); end
@kernel turned(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin.(permutedims(hcat(x .* q[1], x .* q[2])) .* q[3])) + sum(cos.(permutedims(x .* q[1]))); end
@kernel turned_after(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin.(hcat(x .* q[1], X .* q[2])') .* q[3]) + sum(cos.(transpose(vcat(X .* q[1], X)))); end
@kernel used_twice(q::V, x::V, X::M) = begin; a = x .* q[1]; lp::Float64 = sum(sin.(hcat(a, a))) + sum(abs2, vcat(a, a)); end
@kernel in_a_loop(q::V, x::V, X::M) = begin
    v = vcat(q[1], x .* q[2], x)
    lp::Float64 = begin
        total = 0.0
        for i in eachindex(v)
            total += sin(v[i]) * i
        end
        total
    end
end
# Running totals, as in a vector whose entries add up to 0.
@kernel running(q::V, x::V, X::M) = begin
    w = x .* q[1]
    total = sum(w) .- cumsum(w) .+ w
    lp::Float64 = sum(sin.(vcat(sum(total) * q[3], total .* q[2], cumsum(q)))) + sum(cumsum(w; dims = 1))
end
@kernel running_along_axes(q::V, x::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(sin.(cumsum(A; dims = 1))) + sum(cos.(cumsum(A; dims = 2) .* q[2])) + sum(cumsum(A; dims = 2)) * q[3]
end
const KERNELS = (; running, running_along_axes, in_a_loop, columns, matrix_and_vector, counted_only, numbers, vectors, literal, row_above, rows_below, turned, turned_after, used_twice)
@kernel of_inputs(A::M, B::M, x::V) = begin; lp::Float64 = sum(sin, hcat(A, x, B) .* 2) + sum(cos, vcat(A', B')); end
@kernel triangles(q::V, X::M) = begin
    L = LowerTriangular(X .* q[1])
    lp::Float64 = sum(sin.(hcat(L, X .* q[2]))) + sum(sin.(vcat(X, Symmetric(X .* q[2]))) .* q[1]) + sum(cos.(permutedims(L)))
end
@kernel several_rows(q::V, X::M) = begin; A = X .* q[1]; lp::Float64 = sum(sin.([A A; A A])); end
@kernel splat(q::V, X::M) = begin; xs = (q .* 2, q); lp::Float64 = sum(sin.(vcat(xs...))); end
# Like a sparse vector: what it gives beside a vector is no plain array. These methods are the
# author's own, so the gradient follows their steps.
struct Thin <: AbstractVector{Float64}
    entries::Vector{Float64}
end
Base.size(t::Thin) = size(t.entries)
Base.getindex(t::Thin, i::Int) = t.entries[i]
Base.vcat(t::Thin, v::Vector{Float64}) = Thin(vcat(t.entries, v))
Base.hcat(t::Thin, v::Vector{Float64}) = view(hcat(t.entries, v), :, :)
Base.hcat(L::LowerTriangular{Float64,M}, t::Thin) = view(hcat(M(L), t.entries), :, :)
@kernel beside_a_triangle(q::V, t::Thin) = begin; lp::Float64 = sum(sin.(hcat(LowerTriangular(q * q'), t))); end
@kernel beside_a_thin_one(q::V, t::Thin) = begin; lp::Float64 = sum(sin.(hcat(t, q))); end
# Loaded by its number, since it need not be named in the environment the tests run in.
const SparseVector = Base.require(Base.PkgId(Base.UUID("2f01184e-e22b-5df5-ae63-d93ebab69eaf"), "SparseArrays")).SparseVector
@kernel beside_a_sparse_one(q::V, t::SparseVector{Float64,Int}) = begin; lp::Float64 = sum(sin.(hcat(t, q))); end
@kernel below_a_sparse_one(q::V, t::SparseVector{Float64,Int}) = begin; lp::Float64 = sum(sin.(vcat(t, q))); end
@kernel below_a_thin_one(q::V, t::Thin) = begin; lp::Float64 = sum(sin.(vcat(t, q))); end
# `permutedims(x)` of a vector shows the memory of `x`, and `hcat(x, x)` does not.
@kernel shown_and_written(q::V) = begin
    lp::Float64 = begin
        x = zeros(2)
        x[1] = q[1]
        x[2] = q[2]
        P = permutedims(x)
        x[1] = q[3]
        P[1, 1]^2 + x[2]
    end
end
@kernel copied_and_written(q::V) = begin
    lp::Float64 = begin
        x = zeros(2)
        x[1] = q[1]
        x[2] = q[2]
        P = hcat(x, x)
        x[1] = q[3]
        P[1, 1]^2 + x[2] + 3 * x[1]
    end
end
# Two kinds of rows beside each other: Julia makes a matrix, and the core has no buffer for it.
@kernel two_kinds(x::V) = begin; a = x .* 2; lp::Float64 = sum(sin.(hcat(a', transpose(x), a'))); end
@kernel in_32_bits(q::Vector{Float32}, x::Vector{Float32}) = begin; lp::Float32 = sum(sin, hcat(x .* q[1], x)) + sum(abs2, vcat(q, x)); end
end
@testset "triangles beside and below a matrix, and what is refused" begin
    args = ([0.3, -0.4], [1.0 2 -1; 3 0.5 2; 0.2 1 4])
    density = prepare(extract(BesideKernels.triangles; want = :lp))
    slope = prepare(gradient_kernel(BesideKernels.triangles; active = :q))(args...)[2]
    @test close_to(slope, difference((a...) -> density(a...), args, 1); tolerance = 1e-7)
    @test_throws GradientError gradient_kernel(BesideKernels.several_rows; active = :q)
    @test_throws GradientError gradient_kernel(BesideKernels.splat; active = :q)
end
@testset "an own method for arrays beside each other gives its own slope: $name" for name in (:beside_a_thin_one, :beside_a_triangle)
    kernel, args = getglobal(BesideKernels, name), ([0.3, 0.8], BesideKernels.Thin([1.5, 2.5]))
    density = prepare(extract(kernel; want = :lp))
    @test close_to(prepare(gradient_kernel(kernel; active = :q))(args...)[2], difference((a...) -> density(a...), args, 1); tolerance = 1e-7)
end
@testset "arrays beside each other that give no plain array" begin
    @test_throws "reads a `Thin` with Julia's code" gradient_kernel(BesideKernels.below_a_thin_one; active = :q)
    for (name, f) in ((:beside_a_sparse_one, "hcat"), (:below_a_sparse_one, "vcat"))
        @test_throws "`$f` that gives a" gradient_kernel(getglobal(BesideKernels, name); active = :q)
    end
end
@testset "a write into a vector that an array was made of" begin
    @test prepare(extract(BesideKernels.shown_and_written; want = :lp))([2.0, 5, 7]) == 54
    @test_throws "another value may share" gradient_kernel(BesideKernels.shown_and_written; active = :q)
    @test prepare(gradient_kernel(BesideKernels.copied_and_written; active = :q))([2.0, 5, 7]) == (30, [4, 1, 3])
end
@testset "arrays beside each other: $name" for (name, kernel) in pairs(BesideKernels.KERNELS)
    g, density = gradient_kernel(kernel; active = :q), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    input(rows, columns) = ([0.3, -0.4, 1.2], Float64[cos(i) for i in 1:rows], Float64[sin(i + 2j) for i in 1:rows, j in 1:columns])
    reusing = prepare_nonallocating(g, input(5, 4)...)
    for args in (input(5, 4), input(1, 1), input(3, 0), input(0, 2), input(0, 0), input(40, 7))
        value, slope = prepare(g)(args...)
        @test value ≈ f(args...)
        @test close_to(slope, difference(f, args, 1); tolerance = 1e-7)
        # Registered Enzyme refuses `rows_below`.
        enzyme = ask_enzyme(theirs, args...)
        enzyme === nothing || @test close_to(slope, enzyme[2]; tolerance = 1e-11)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-13)
    end
end
@testset "arrays beside each other: the gradient in several of them, in 32 bits, and what does not fit" begin
    kernel = BesideKernels.of_inputs
    args = (Float64[sin(i + 2j) for i in 1:3, j in 1:4], Float64[cos(i * j) for i in 1:3, j in 1:2], [0.5, 0.1, -1.0])
    ours, density = prepare(gradient_kernel(kernel; active = (:A, :B, :x)))(args...), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = Tuple(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = (:A, :B, :x), want = :lp)(args...)[2])
    for k in 1:3
        @test size(ours[k+1]) == size(args[k])
        @test close_to(ours[k+1], difference(f, args, k); tolerance = 1e-7)
        @test close_to(ours[k+1], theirs[k]; tolerance = 1e-11)
    end
    @test_throws DimensionMismatch prepare(gradient_kernel(kernel; active = :A))(args[1], args[2], [1.0])
    x = [0.3, -0.4, 1.2]
    @test prepare(gradient_kernel(BesideKernels.two_kinds; active = :x))(x)[2] ≈ 4 .* cos.(2 .* x) .+ cos.(x)
    q, x = Float32[0.3, -0.4], Float32[1, 2, 3]
    value, slope = prepare(gradient_kernel(BesideKernels.in_32_bits; active = :q))(q, x)
    @test (typeof(value), typeof(slope)) == (Float32, Vector{Float32})
    @test slope ≈ [sum(x .* cos.(x .* q[1])) + 2q[1], 2q[2]]
end

# The largest and the smallest entry: the slope goes to that entry.
module Extremes
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
@kernel of_a_triangle(q::V, X::M) = begin
    L = LowerTriangular(X .* q[1])
    lp::Float64 = maximum(L) + sum(sin.(maximum(L; dims = 2))) * q[2] + sum(sin.(cumsum(L; dims = 1)))
end
@kernel largest(q::V, x::V, X::M) = begin; m = maximum(x .* q[1] .+ q[2]); lp::Float64 = m + log(sum(exp.(x .* q[1] .+ q[2] .- m))); end
@kernel by_a_function(q::V, x::V, X::M) = begin; lp::Float64 = maximum(abs, x .* q[1]) * q[2] + minimum(abs2, x .- q[2]); end
@kernel smallest(q::V, x::V, X::M) = begin; lp::Float64 = minimum(x .* q[1]) * q[2] - minimum(X .* q[1]); end
@kernel by_row(q::V, x::V, X::M) = begin
    L = X .* q[1] .+ q[2]
    m = vec(maximum(L; dims = 2))
    lp::Float64 = sum(m .+ log.(vec(sum(exp.(L .- m); dims = 2)))) + sum(sin, minimum(L; dims = 2))
end
@kernel by_column(q::V, x::V, X::M) = begin; lp::Float64 = sum(sin, maximum(X .* q[1]; dims = 1)) + sum(minimum(abs2, X .- q[2]; dims = 1)); end
@kernel magnitude(q::V, X::M) = begin; lp::Float64 = maximum(abs, X .* q[1]) + maximum(abs2, vec(X) .* q[2]) + maximum(abs, X) + q[1]; end
@kernel magnitudes_by_row(q::V, X::M) = begin; lp::Float64 = sum(sin.(maximum(abs, X .* q[1]; dims = 2))) + sum(maximum(abs2, X; dims = 2)) * q[2]; end
@kernel magnitudes_by_column(q::V, X::M) = begin; lp::Float64 = sum(sin.(maximum(abs2, X .* q[1]; dims = 1))) + q[2]; end
# An assignment inside an operand runs once.
@kernel assigned_inside(q::V, y::V) = begin
    lp::Float64 = begin
        c = 1.0
        m = maximum(abs, begin c = c + 1.0; y .* c end)
        n = minimum(abs, begin c = c * 3.0; y .* q[1] .* c end)
        q[1] * m + n + q[2] * c
    end
end
@kernel first_largest(x::Vector{Float64}) = begin; lp::Float64 = maximum(x) * 2; end
@kernel of_a_vector(x::Vector{Float64}) = begin; lp::Float64 = sum(maximum(abs, x; dims = 1)); end
@kernel last_smallest(x::Vector{Float64}) = begin; lp::Float64 = minimum(x) * 2; end
@kernel along_both(A::Matrix{Float64}) = begin
    lp::Float64 = sum(sin, maximum(A; dims = 2)) + sum(cos, minimum(A; dims = 2)) + sum(exp, maximum(A; dims = 1)) + sum(abs2, minimum(A; dims = 1))
end
@kernel of_each_row(A::Matrix{Float64}) = begin; lp::Float64 = sum(sin, maximum(A; dims = 2)); end
const KERNELS = (; largest, by_a_function, smallest, by_row, by_column)
end
@testset "the largest and the smallest entry: $name" for (name, kernel) in pairs(Extremes.KERNELS)
    g, density = gradient_kernel(kernel; active = :q), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    input(rows, columns) = ([0.7, -0.4], Float64[cos(i) for i in 1:rows], Float64[sin(i + 2j) for i in 1:rows, j in 1:columns])
    reusing = prepare_nonallocating(g, input(5, 4)...)
    for args in (input(5, 4), input(1, 1), input(1, 6), input(40, 7), input(300, 3))
        value, slope = prepare(g)(args...)
        @test value ≈ f(args...)
        @test close_to(slope, difference(f, args, 1); tolerance = 1e-6)
        @test close_to(slope, theirs(args...)[2]; tolerance = 1e-11)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-13)
    end
end
@testset "extremes and running totals of a triangle" begin
    args = ([0.3, -0.4], [1.0 2 -1; 3 0.5 2; 0.2 1 4])
    density = prepare(extract(Extremes.of_a_triangle; want = :lp))
    slope = prepare(gradient_kernel(Extremes.of_a_triangle; active = :q))(args...)[2]
    @test close_to(slope, difference((a...) -> density(a...), args, 1); tolerance = 1e-7)
end
@testset "equal entries: the slope is where Enzyme has it" begin
    enzyme(kernel, active, x) = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)(x)[2]
    ours(kernel, active, x) = prepare(gradient_kernel(kernel; active))(x)[2]
    for (n, at) in ((3, [1, 2]), (5, [1, 3, 5]), (17, [4, 12]), (300, [7, 150, 290]))
        x = [sin(1.0i) / 2 for i in 1:n]
        x[at] .= 2
        @test ours(Extremes.first_largest, :x, x) == enzyme(Extremes.first_largest, :x, x) == [i == first(at) ? 2 : 0 for i in 1:n]
        x[at] .= -2
        @test ours(Extremes.last_smallest, :x, x) == enzyme(Extremes.last_smallest, :x, x) == [i == last(at) ? 2 : 0 for i in 1:n]
    end
    for x in ([-0.0, 0.0, -1.0], [0.0, -0.0, -1.0], [0.0, -0.0, 1.0], [-0.0, 0.0, 1.0])
        largest, smallest = [isequal(e, maximum(x)) ? 2 : 0 for e in x], [isequal(e, minimum(x)) ? 2 : 0 for e in x]
        @test ours(Extremes.first_largest, :x, x) == largest
        @test ours(Extremes.last_smallest, :x, x) == smallest
        # On Julia 1.12 Enzyme gives the slope to the other of the two zeros.
        VERSION < v"1.12-" || continue
        @test enzyme(Extremes.first_largest, :x, x) == largest
        @test enzyme(Extremes.last_smallest, :x, x) == smallest
    end
    A = [1.0 3 3 0; 2 2 1 2; 0 0.5 0.25 0.5; 3 1 0 0; 3 0 1 2]
    # By hand, with the first of the largest and the last of the smallest entries.
    true_one = zeros(size(A))
    for (lines, by_largest, by_smallest) in ((eachrow, cos, x -> -sin(x)), (eachcol, exp, x -> 2x)), (line, its) in zip(lines(A), lines(true_one))
        its[findfirst(==(maximum(line)), line)] += by_largest(maximum(line))
        its[findlast(==(minimum(line)), line)] += by_smallest(minimum(line))
    end
    @test ours(Extremes.along_both, :A, A) ≈ enzyme(Extremes.along_both, :A, A) ≈ true_one
    @test all(isnan, ours(Extremes.first_largest, :x, [1.0, NaN, 2.0]))
    # Without rows there is nothing to find in any of them, and Julia has no `sum(sin, x)` of no numbers.
    of_each_row = prepare(gradient_kernel(Extremes.of_each_row; active = :A))
    @test_throws "reducing over an empty collection" prepare(Extremes.of_each_row)(zeros(0, 3))
    @test_throws "reducing over an empty collection" of_each_row(zeros(0, 3))
    @test_throws ArgumentError of_each_row(zeros(0, 3))
    # Nothing is the largest of no entries: the error is the kernel's own.
    @test_throws Union{MethodError,ArgumentError} prepare(Extremes.first_largest)(Float64[])
    @test_throws Union{MethodError,ArgumentError} ours(Extremes.first_largest, :x, Float64[])
    @test_throws "`maximum` over an axis of a" gradient_kernel(Extremes.of_a_vector; active = :x)
end
@testset "the largest `abs` of no entries is 0, as in Julia: $name" for name in (:magnitude, :magnitudes_by_row, :magnitudes_by_column)
    kernel = getglobal(Extremes, name)
    density, g = prepare(extract(kernel; want = :lp)), prepare(gradient_kernel(kernel; active = :q, want = :lp))
    for (rows, columns) in ((0, 3), (3, 0), (0, 0), (1, 1), (4, 6))
        q, X = [0.7, -0.4], Float64[sin(i + 2j) for i in 1:rows, j in 1:columns]
        value, slope = g(q, X)
        @test value ≈ density(q, X)
        @test close_to(slope, difference(density, (q, X), 1); tolerance = 1e-6)
    end
end
@testset "an assignment inside the operand of an extremum runs once" begin
    @test prepare(extract(Extremes.assigned_inside; want = :lp))([0.5, 2.0], [1.0, -3.0, 2.0]) == 18
    @test prepare(gradient_kernel(Extremes.assigned_inside; active = :q))([0.5, 2.0], [1.0, -3.0, 2.0]) == (18, [12, 6])
end
@testset "an extremum that is not among the entries is an error" begin
    D = ReactiveKernelsDerivatives
    @test_throws BoundsError D.add_at_maximum!(zeros(3), [1.0, 2, 3], 4.0, 1.0)
    @test_throws BoundsError D.add_at_minimum!(zeros(3), [1.0, 2, 3], 4.0, 1.0)
    @test_throws BoundsError D.add_at_maximum!(zeros(1, 3), [1.0 2 3], 4.0, 1.0)
    @test_throws BoundsError D.add_at_minimum!(zeros(1, 3), [1.0 2 3], 4.0, 1.0)
    @test_throws BoundsError D.add_at_minimum!(zeros(2, 2), [1.0 2; 3 4], 5.0, 1.0)
    @test D.add_at_maximum!(zeros(2, 3), [1.0 2 9; 3 4 5], 9.0, 7.0) == [0 0 7; 0 0 0]
    @test_throws BoundsError D.add_at_maximum_of_rows!(zeros(2, 2), [1.0 2; 3 4], [2.0, 5], 1.0)
    @test_throws BoundsError D.add_at_minimum_of_columns!(zeros(2, 2), [1.0 2; 3 4], [0.0, 2], 1.0)
end

# The printers.
module Printed
using ReactiveKernels
for T in (Float64, Float32)
    here(name) = T === Float64 ? name : Symbol(name, 32)
    V, M = Vector{T}, Matrix{T}
    @eval begin
        @kernel $(here(:beside))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(hcat(x .* q[1], X))) + sum(sin.(vcat(X .* q[2], X))); end
        @kernel $(here(:end_to_end))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(vcat(q[1], x .* q[2], q))); end
        @kernel $(here(:turned))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(permutedims(X .* q[1]) .* q[2])); end
        @kernel $(here(:extremes))(q::$V, x::$V, X::$M) = begin; lp::$T = maximum(x .* q[1]) + minimum(X .* q[2]) * q[1]; end
        @kernel $(here(:along))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(maximum(X .* q[1]; dims = 2))) + sum(sin.(minimum(X .* q[2]; dims = 1))); end
        @kernel $(here(:magnitude))(q::$V, x::$V, X::$M) = begin; lp::$T = maximum(abs, x .* q[1]) * q[2]; end
        @kernel $(here(:magnitude_along))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(maximum(abs, X .* q[1]; dims = 2)) * q[2]; end
        @kernel $(here(:running))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(cumsum(x .* q[1]) .* q[2])); end
        @kernel $(here(:running_along))(q::$V, x::$V, X::$M) = begin; lp::$T = sum(sin.(cumsum(X .* q[1]; dims = 1) .* q[2])); end
    end
end
end
@testset "in JavaScript and WebGPU: $name" for (name, in_js, on_gpu) in ((:beside, false, false), (:end_to_end, true, true), (:turned, true, false),
        (:extremes, true, true), (:along, true, true), (:magnitude, true, true), (:magnitude_along, false, true), (:running, true, true), (:running_along, false, true))
    args = ([0.3, -0.4], [0.5, -1.0, 2.0], [sin(i + 2j) for i in 1.0:3, j in 1.0:2])
    g = gradient_kernel(getglobal(Printed, name); active = :q, want = :lp)
    value, slope = prepare(g)(args...)
    if !in_js
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test first(there) ≈ value && last(there) ≈ slope
    end
    g32, args32 = gradient_kernel(getglobal(Printed, Symbol(name, 32)); active = :q, want = :lp), map(x -> Float32.(x), args)
    # WebGPU does not take the two whose last entry is `false` yet.
    source = shader_unless(e -> !on_gpu && e isa WGSLEmissionError, g32, args32...)
    source === nothing && continue
    @test occursin("@compute", source.shader)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q = args32[1], x = args32[2], X = args32[3]), 1)
        @test all(iszero, got["failures"]) && isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(Float32.(vec(got["q_bar"])), slope; rtol = 1e-4)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end
