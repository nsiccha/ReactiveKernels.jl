module JAXCellProductTests
# `X * beta` in a plate over a list of data matrices. The matrices are packed, and the
# product looked up every entry of every matrix again in each call, although only the data
# say where they are. `prepare_data` does that once now, where the matrices have one number
# of columns.

using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

const V, M, Ms, Rows = Vector{Float64}, Matrix{Float64}, Vector{Matrix{Float64}}, Vector{Vector{Float64}}
const CASES = NamedTuple[]
case(name, kernel, args, have; grad = true) =
    push!(CASES, (; name, kernel, args, have, data = have[2:end], want = :total, grad))

@kernel regression(beta::V, Xs::Ms, ys::Rows) = begin
    terms = plate(Xs, ys, Ref(beta)) do X, y, beta
        sum(abs2, y .- X * beta)
    end
    total = sum(terms)
    return total
end
const X1, X2, X3 = [1.0 2.0; 3.0 4.0; 5.0 6.0], [0.5 -1.0], [2.0 0.0; -1.0 1.5]
const Y = [[1.0, 2.0, 3.0], [0.3], [0.1, -0.2]]
const B = [0.7, -0.4]
case("groups of different sizes", regression, (B, [X1, X2, X3], Y), (:beta, :Xs, :ys))
case("groups of one size", regression, (B, [X3, X3 .+ 1], [Y[3], Y[3]]), (:beta, :Xs, :ys))
case("a group without rows", regression, (B, [X1, zeros(0, 2), X3], [Y[1], Float64[], Y[3]]), (:beta, :Xs, :ys))
case("one group", regression, (B, [X1], [Y[1]]), (:beta, :Xs, :ys))
case("another number of columns", regression, (B, [X1, [1.0 2.0 3.0]], [Y[1], [0.3]]), (:beta, :Xs, :ys))
case("no matching number of columns", regression, ([0.1, 0.2, 0.3], [X1, X3], [Y[1], Y[3]]), (:beta, :Xs, :ys))
case("one matrix for all rows", regression, (B, [X3], [Y[3], 2 .* Y[3]]), (:beta, :Xs, :ys))

# A product that only some cells need.
@kernel some_cells(beta::V, Xs::Ms) = begin
    terms = plate(Xs, Ref(beta)) do X, beta
        size(X, 2) == length(beta) ? sum(abs2, X * beta) : beta[1]
    end
    total = sum(terms)
    return total
end
case("matrices of several widths", some_cells, (B, [X1, [1.0 2.0 3.0], X3]), (:beta, :Xs))
case("a branch with one width", some_cells, (B, [X1, X3]), (:beta, :Xs))

@kernel two_factors(beta::V, Xs::Ms) = begin
    terms = plate(Xs, Ref(beta)) do X, beta
        C = [beta 2 .* beta]
        sum(X * beta) + sum(abs2, X * C) + sum(X[:, 1]) * sum(X' * (X * beta))
    end
    total = sum(terms)
    return total
end
case("several products of one matrix", two_factors, (B, [X1, X2, X3]), (:beta, :Xs))

# Not the list as it was given.
@kernel selected(beta::V, Xs::Ms, which::Vector{Int}) = begin
    terms = plate(Xs[which], Ref(beta)) do X, beta
        sum(abs2, X * beta)
    end
    total = sum(terms)
    return total
end
case("selected matrices", selected, (B, [X1, X2, X3], [3, 1, 3]), (:beta, :Xs, :which))
@kernel twice(beta::V, Xs::Ms) = begin
    a = plate(Xs, Ref(beta)) do X, beta
        sum(X * beta)
    end
    b = plate(Xs, Ref(beta), a) do X, beta, a
        a * sum(abs2, X * (2 .* beta))
    end
    total = sum(b)
    return total
end
case("two plates over one list", twice, (B, [X1, X2, X3]), (:beta, :Xs))
@traceable fitted(X, beta) = X * beta
@traceable function fitted_thrice(X, beta)
    s = 0.0
    for k in 1:3
        s += sum(fitted(X, k .* beta))^2
    end
    s
end
@kernel in_a_function(beta::V, Xs::Ms) = begin
    terms = plate(Xs, Ref(beta)) do X, beta
        fitted_thrice(X, beta)
    end
    total = sum(terms)
    return total
end
case("a product in a loop and a function", in_a_function, (B, [X1, X2, X3]), (:beta, :Xs))

@testset "products of a matrix per cell" begin
    rk_jax_test_cases(CASES)
end
@testset "the entries are looked up once" begin
    text(k, have) = jax_source(k; have, want = :total, data = have[2:end]).text
    @test occursin("table=X_table", text(regression, (:beta, :Xs, :ys)))
    # A function that the cell calls takes the matrix as it was.
    @test !occursin("_rk_matrix_table", text(in_a_function, (:beta, :Xs)))
    @test count("_rk_matrix_table(_rk_prepared", text(twice, (:beta, :Xs))) == 1
    @test !occursin("_rk_matrix_table", text(selected, (:beta, :Xs, :which)))
end
end
