module JAXRaggedStorageTests
# Cells over rows of different lengths. The cells of one branch run side by side where the
# module knows their operations; `loggamma`, `sin`, `erf` and others were missing, so those
# cells ran one after another. A column of a matrix per cell was stored as wide as the
# whole matrix; it is as long as the longest column now.

using ReactiveKernels, SpecialFunctions, LogExpFunctions, Test
include("jax_python.jl")

const V = Vector{Float64}
const M = Matrix{Float64}
const Rows = Vector{V}
const CASES = NamedTuple[]
@kernel count_rows(a::Float64, x::Rows, y::Rows) = begin
    b = 0.6 + a^2
    totals = plate(x, y) do xs, ys
        terms = plate(xs, ys, a, b) do xi, yi, a, b
            eta = a + b * xi
            yi > 0 ? yi * eta - exp(eta) - loggamma(yi + b) : -exp(eta)
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
@kernel wave_rows(a::Float64, x::Rows, y::Rows) = begin
    b = 0.6 + a^2
    totals = plate(x, y) do xs, ys
        terms = plate(xs, ys, a, b) do xi, yi, a, b
            yi > 0 ? sin(a * xi) + cos(b * yi) * erf(a + xi) : logistic(a + b * xi) * tan(b) + floor(yi)
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
let x = [[0.5, -1.0, 2.0], [0.25], [1.0, 1.5]], y = [[1.0, 0.0, 3.0], [2.0], [0.0, 1.0]]
    for (name, k) in ("counts" => count_rows, "waves" => wave_rows)
        push!(CASES, (; name, kernel = k, args = (0.3, x, y), have = (:a, :x, :y), data = (:x, :y), want = :total, grad = true))
        push!(CASES, (; name = "$name, one branch alone", kernel = k, args = (0.3, x, map(r -> r .+ 1, y)),
                      have = (:a, :x, :y), data = (:x, :y), want = :total, grad = true))
    end
end
@kernel column_terms(u::V, Xs::Vector{M}, ys::Rows) = begin
    terms = plate(Xs, ys, Ref(u)) do X, y, u
        sum(abs2, y .- (u[1] .+ u[2] .* X[:, 2])) + maximum(X[:, 1]) * u[1]
    end
    total = sum(terms)
    return total
end
@kernel chosen_column(u::V, Xs::Vector{M}, js::Vector{Int}) = begin
    terms = plate(Xs, js, Ref(u)) do X, j, u
        c = X[:, j]
        sum(c .* c) * u[1] + c[1] * u[2] + length(c)
    end
    total = sum(terms)
    return total
end
@kernel made_matrix(u::V, Xs::Vector{M}) = begin
    terms = plate(Xs, Ref(u)) do X, u
        A = u[1] .* X
        sum(A[:, 1]) + sum(abs2, A[:, 2] .- u[2])
    end
    total = sum(terms)
    return total
end
let Xs = [[1.0 2.0 0.5; 3.0 4.0 -1.0], [0.5 -1.0 2.0], [1.0 0.0 1.0; 2.0 1.5 0.5; -1.0 3.0 2.0]]
    ys = [[1.0, 2.0], [0.5], [1.0, -1.0, 0.0]]
    given = (; have = (:u, :Xs, :ys), data = (:Xs, :ys), want = :total, grad = true)
    push!(CASES, (; name = "a column of each matrix", kernel = column_terms, args = ([0.3, 0.7], Xs, ys), given...))
    push!(CASES, (; name = "a chosen column", kernel = chosen_column, args = ([0.3, 0.7], Xs, [3, 1, 2]),
                  have = (:u, :Xs, :js), data = (:Xs, :js), want = :total, grad = true))
    push!(CASES, (; name = "a column that is not there", kernel = chosen_column, args = ([0.3, 0.7], Xs, [3, 4, 2]),
                  have = (:u, :Xs, :js), data = (:Xs, :js), want = :total, grad = true))
    push!(CASES, (; name = "a column of a computed matrix", kernel = made_matrix, args = ([0.3, 0.7], Xs),
                  have = (:u, :Xs), data = (:Xs,), want = :total, grad = true))
    push!(CASES, (; name = "a matrix without rows", kernel = made_matrix, args = ([0.3, 0.7], [Xs; [zeros(0, 3)]]),
                  have = (:u, :Xs), data = (:Xs,), want = :total, grad = true))
end

@testset "cells over rows of different lengths give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "every pointwise operation may run side by side" begin
    quoted(text, from, to) = Set(m[1] for m in eachmatch(r"['\"](\w+)['\"]", split(split(text, from)[2], to)[1]))
    shared = read(joinpath(pkgdir(ReactiveKernelsJAX), "src", "jax_indexed.py"), String)
    pointwise = quoted(shared, "_RK_POINTWISE = {", "}")
    # Complex numbers are not translated.
    known = quoted(jax_source(count_rows; have = (:a, :x, :y), data = (:x, :y), want = :total).text, "elementwise = {", "}")
    @test setdiff(pointwise, known) == Set(["conj", "imag", "real"])
end
@testset "$name is as long as the rows" for (name, k) in ("a column" => column_terms, "a chosen column" => chosen_column)
    have = k === column_terms ? (:u, :Xs, :ys) : (:u, :Xs, :js)
    text = jax_source(k; have, data = have[2:3], want = :total).text
    @test occursin(r"_rk_packed_column\([^\n]*, _rk_max_rows", text)
end

end
