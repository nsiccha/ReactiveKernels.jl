# Plates over the columns or the rows of a matrix that the gradient flows through. Toy data.
# Each gradient is compared with a central difference of the density and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
import ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))

module ColumnPlates
import ..@both
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: logsumexp, logistic
using ReactiveKernelsDistributionKernels.DistributionKernelSources: categorical_logit, categorical_logit_ref, normal
const V, M = Vector{Float64}, Matrix{Float64}
const V32, M32 = Vector{Float32}, Matrix{Float32}
# The law of a class for each column, as in a regression with several classes.
@kernel classes(q::V, X::M, y::Vector{Int}, a::V) = begin
    logits = X .* q[1] .+ a .* q[2]
    lp::Float64 = sum(plate(eachcol(logits), y) do column, class
        categorical_logit(column).logpdf(class)
    end)
end
@both @kernel shares(q::V, X::M, y::Vector{Int}, a::V) = begin
    Z = X .* q[1]
    totals = plate(eachcol(Z)) do z
        logsumexp(z)
    end
    P = exp.(Z .- transpose(totals))
    lp::Float64 = sum(plate(eachcol(P)) do p
        sum((a .- 1) .* log.(max.(p, floatmin(Float64)))) * (minimum(p) > 0)
    end) + sum(abs2, P)
end
# Elementwise steps of a column with a shared vector, a number of the cell and shared numbers.
@both @kernel by_entries(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        s = sum((column .- a) .* sin.(column .* k .+ q[2])) / length(column)
        s + dot(column, a) + column[2] * column[k] + maximum(column) - minimum(abs2, column) * q[2]
    end)
end
@both @kernel by_row(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X' .* q[1]
    lp::Float64 = sum(plate(eachrow(A), y) do row, k
        sum(cos, row .* a) * k + row[k]
    end)
end
# `log(sum(exp.(z)))` where an `exp` is infinite and the density is not.
@both @kernel far_out(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1] .+ 800
    lp::Float64 = sum(plate(eachcol(A)) do z
        log(sum(exp.(z)))
    end)
end
@both @kernel two_matrices(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    B = sin.(X) .+ q[2]
    lp::Float64 = sum(plate(eachcol(A), eachcol(B), eachcol(X)) do u, v, x
        sum(u .* v .* x) + logsumexp(v)
    end)
end
# What a cell gives is a number for each column, used once more outside.
@both @kernel used_outside(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    s = plate(eachcol(A)) do column
        sum(column .^ 2) + q[2]
    end
    lp::Float64 = sum(sin.(s)) + sum(A .* s')
end
# Each cell decides by its number whether it reads its column: a loop over the cells.
@both @kernel decides(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        (k == 1 ? q[2] : column[k - 1]) - logsumexp(column)
    end)
end
@both @kernel decides_by_row(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X' .* q[1]
    lp::Float64 = sum(plate(eachrow(A), y) do row, k
        k == 1 ? sum(row .* a) * q[2] : row[k - 1]^2
    end)
end
@kernel reference(q::V, X::M, y::Vector{Int}, a::V) = begin
    logits = X .* q[1] .+ a .* q[2]
    lp::Float64 = sum(plate(eachcol(logits), y) do column, class
        categorical_logit_ref(column).logpdf(class)
    end)
end
# What all cells share runs only if there is a cell: an array and a number.
@both @kernel shared_work(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        w = a .* q[2]
        t = log(q[1])
        sum(w .* column) * t
    end)
end
# The number of columns comes from `reshape`, not from the entries of `q`.
@kernel weights(q::V, X::M, y::Vector{Int}, a::V) = begin
    W::M = reshape(view(q[1] .* X[1, :], 1:size(X, 2)), 1, size(X, 2))
    logits = reshape(a .* q[2], length(a), 1) * W .+ a
    lp::Float64 = sum(plate(eachcol(logits), y) do column, class
        categorical_logit_ref(column).logpdf(class)
    end)
end
# A law of numbers for each entry of a column.
@kernel law_of_entries(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        sum(normal(q[2] * k, 1.5).logpdf.(column))
    end)
end
# The derivative of an entry is chosen, and the cell gives the column a name.
decided(x) = x > 0 ? x : 2x
@kernel by_name(q::V, X::M, y::Vector{Int}, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        l = decided.(column)
        sum(l) * q[2] * k
    end)
end
const KERNELS = (; by_name, law_of_entries, weights, shared_work, decides, decides_by_row, reference, classes, shares, by_entries, by_row, far_out, two_matrices, used_outside)
# What a cell makes from a shared branch has an entry for each cell, not for each row.
@kernel after_a_choice(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        t = sum(column) * (q[2] > 0 ? q[2] : 1.0)
        exp(t)
    end)
end
@kernel after_a_choice_twice(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        t = sum(column) * (q[2] > 0 ? q[2] : 1.0)
        t * sum(column)
    end)
end
# Without a dot this `exp` is that of the matrix.
@kernel of_a_matrix_exponential(q::V, X::M, Y::M) = begin
    E = exp(Y)
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(E), eachcol(A)) do e, a
        log(sum(e)) * sum(a) * q[2]
    end)
end
# The core keeps a sum of powers finite where the cell takes the `exp`, and nowhere else.
@kernel exp_outside(q::V, X::M) = begin
    E = exp.(X .* q[1])
    lp::Float64 = sum(plate(eachcol(E)) do e
        log(sum(e)) * q[2]
    end)
end
@kernel sum_outside(q::V, X::M) = begin
    s = vec(sum(exp.(X .* q[1]); dims = 1))
    lp::Float64 = sum(plate(s) do x
        log(x) * q[2]
    end)
end
@kernel chosen(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        z = c ? 2 .* column : 3 .* column
        sum(z) * q[2]
    end)
end
@kernel chosen_of_data(q::V, X::M, Y::M, c::Bool) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), eachcol(Y)) do column, y
        z = c ? 2 .* y : 3 .* y
        sum(z) * sum(column) * q[2]
    end)
end
# `dot` repeats no entry, also where no gradient flows into it.
@kernel dot_with_a_vector(q::V, X::M, Y::M, a::V) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), eachcol(Y)) do column, y
        dot(y, a) * sum(column) * q[2]
    end)
end
@kernel dot_of_columns(q::V, X::M, Y::M, Z::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), eachcol(Y), eachcol(Z)) do column, y, z
        dot(y, z) * sum(column) * q[2]
    end)
end
# Nobody reads the roots, and the error of a negative entry stays.
@kernel unread_root(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        begin
            sqrt.(column)
            sum(column) * q[2]
        end
    end)
end
# Without a column the density has no value here: the core cannot tell the type of a cell.
@kernel law_by_name(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A)) do column
        l = normal(q[2], 1.5).logpdf.(column)
        sum(l)
    end)
end
@kernel gives_a_column(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(sum(plate(eachcol(A)) do column
        2 .* column
    end))
end
@kernel one_length_too_many(q::V, X::M, y::Vector{Int}) = begin
    A = X .* q[1]
    lp::Float64 = sum(plate(eachcol(A), y) do column, k
        sum(column) * k
    end)
end
@kernel of_the_input(A::M, y::Vector{Int}) = begin
    lp::Float64 = sum(plate(eachcol(A), y) do column, class
        column[class] - logsumexp(column)
    end)
end
end
@testset "a plate over columns: $name" for (name, kernel) in pairs(ColumnPlates.KERNELS)
    g, density = gradient_kernel(kernel; active = :q), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    input(rows, columns) = ([0.3, -0.4], Float64[sin(i + 2j) for i in 1:rows, j in 1:columns],
        Int[1 + j % rows for j in 1:columns], Float64[1 + cos(i)^2 for i in 1:rows])
    reusing = prepare_nonallocating(g, input(5, 4)...)
    for args in (input(5, 4), input(2, 1), input(3, 0), input(4, 60), input(70, 3))
        value, slope = prepare(g)(args...)
        if name === :law_of_entries && isempty(args[2])
            # The density has no value here: the core cannot tell the type of a cell.
            @test_throws ArgumentError f(args...)
            @test (value, slope) == (0, [0, 0]) == reusing(args...)
            continue
        end
        @test value ≈ f(args...) && all(isfinite, slope)
        # On Julia 1.12.7 the registered Enzyme 0.13.233 puts the slope of `maximum(c)` over a column `c` into another row where a second term reads `c`, as in
        # `dot(c, a) + maximum(c)`, also in plain Julia without a kernel. Here it gives -1.63 where the difference is -0.477, and then Julia crashes:
        # snag `registered-enzym-b182d925`. Enzyme's `dogfood` line has it right in the cases tried.
        if name === :by_entries && VERSION >= v"1.12-"
            @test close_to(slope, difference(f, args, 1); tolerance = 1e-6)
        else
            like_enzyme((slope,), (theirs(args...)[2],), (difference(f, args, 1),); known = 1e-6)
        end
        reusing(args...); reusing(args...)
        # The whole cell of `law_of_entries` is one statement, so all of it stands in the branch
        # for a matrix without columns. The core makes the header of `vec` anew there, and no
        # numbers: 80 bytes on Julia 1.10, and 32 expected from 1.11 on, not measured. The goal
        # is 0 on each, and the limit becomes 0 when `_nonalloc_headers!` keeps that header.
        @test allocated(reusing, args) <= (name === :law_of_entries ? 80 : 0)
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-13)
    end
    # The printer has no `logsumexp` of a column, and no `convert` of a view.
    if !(name in (:by_name, :law_of_entries, :shared_work, :decides_by_row, :by_entries, :by_row, :used_outside))
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        args = input(5, 4)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test first(there) ≈ f(args...) && last(there) ≈ prepare(g)(args...)[2]
    end
    # The laws take numbers of 64 bits alone. The printer of WebGPU has no `logsumexp` over an
    # axis, for which it throws a `MethodError`, and no array of `Bool` of the program's own.
    isdefined(ColumnPlates, Symbol(name, 32)) || continue
    args = input(5, 4)
    g32, args32 = gradient_kernel(getglobal(ColumnPlates, Symbol(name, 32)); active = :q, want = :lp), map(x -> eltype(x) === Int ? x : Float32.(x), args)
    if !(name in (:shared_work, :decides, :decides_by_row, :by_entries, :used_outside))
        @test_throws Union{WGSLEmissionError,MethodError} wgsl_source(g32, args32...)
    else
        source = wgsl_source(g32, args32...)
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; q = args32[1], X = args32[2], y = args32[3], a = args32[4]), 1)
            @test all(iszero, got["failures"]) && isapprox(only(got["lp"]), f(args...); rtol = 1e-4) &&
                isapprox(Float32.(vec(got["q_bar"])), prepare(g)(args...)[2]; rtol = 1e-4)
        else
            @warn "no Chrome with WebGPU: the shader was printed and did not run"
            @test_broken false
        end
    end
end
@testset "columns: the matrix itself in `active`, and what does not fit" begin
    A, y = [0.1 2 -1; 3 0.5 2], [2, 1, 1]
    P = exp.(A) ./ sum(exp.(A); dims = 1)
    @test prepare(gradient_kernel(ColumnPlates.of_the_input; active = :A))(A, y)[2] ≈ [(y[k] == i) - P[i, k] for i in 1:2, k in 1:3]
    @test_throws BoundsError prepare(gradient_kernel(ColumnPlates.of_the_input; active = :A))(A, [2, 3, 1])
    @test_throws GradientError gradient_kernel(ColumnPlates.gives_a_column; active = :q)
    @test_throws DimensionMismatch prepare(gradient_kernel(ColumnPlates.one_length_too_many; active = :q))([1.0], A, [1, 2])
    @test_throws DimensionMismatch prepare(gradient_kernel(ColumnPlates.by_entries; active = :q))([1.0, 2.0], A, [1, 2, 1], [1.0])
end
@testset "columns: what the cell makes, and what comes from outside" begin
    P = ColumnPlates
    q, X, none, single = [0.3, 1.4], [0.1 2; 3 0.5; -1 0.2], zeros(3, 0), zeros(1, 0)
    both(kernel) = prepare(gradient_kernel(kernel; active = :q, want = :lp)), prepare(kernel; want = :lp)
    function agrees(kernel, args...)
        g, f = both(kernel)
        value, slope = g(args...)
        isapprox(value, f(args...); atol = 1e-14) && close_to(slope, difference(f, args, 1); tolerance = 1e-6)
    end
    for kernel in (P.after_a_choice, P.after_a_choice_twice), A in (X, none, single)
        @test agrees(kernel, q, A)
    end
    @test agrees(P.unread_root, q, abs.(X)) && agrees(P.unread_root, q, none)
    @test_throws DomainError both(P.unread_root)[2](q, X)
    @test_throws DomainError both(P.unread_root)[1](q, X)
    @test agrees(P.law_by_name, q, X) && agrees(P.law_by_name, q, X[1:1, :])
    @test agrees(P.of_a_matrix_exponential, q, X[1:2, :], [0.0 1; 0 0])
    for c in (true, false)
        @test agrees(P.chosen, q, X, c) && agrees(P.chosen, q, none, c)
        @test agrees(P.chosen_of_data, q, X, 2 .* X, c) && agrees(P.chosen_of_data, q, none, none, c)
    end
    for kernel in (P.exp_outside, P.sum_outside)
        @test agrees(kernel, q, X)
        g, f = both(kernel)
        @test first(g([1.0, 1.0], [800.0 1; 800 2])) == f([1.0, 1.0], [800.0 1; 800 2]) == Inf
    end
    @test agrees(P.dot_with_a_vector, q, X, 2 .* X, [1.0, 2, 3]) && agrees(P.dot_of_columns, q, X, 2 .* X, X)
    for (kernel, args) in ((P.dot_with_a_vector, (X, X, [2.0])), (P.dot_with_a_vector, (X, X[1:1, :], [1.0, 2])), (P.dot_of_columns, (X, X, X[1:1, :])))
        g, f = both(kernel)
        @test_throws DimensionMismatch f(q, args...)
        @test_throws DimensionMismatch g(q, args...)
    end
end
