module JAXMatrixProductTests
# Products of matrices in `jax_source`. `Diagonal(w) * x` was a product with the
# dense matrix: n^2 numbers for n, and NaN where `x` is infinite, as the zeros beside
# the diagonal were multiplied too. `A * B * x` was multiplied from the left, a full
# matrix product that Julia does not make.

using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

const V, M, Rows = Vector{Float64}, Matrix{Float64}, Vector{Vector{Float64}}
const CASES = NamedTuple[]
case(name, kernel, args; have, data = (), want = :total, grad = false) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

# --- a diagonal matrix -----------------------------------------------------

@kernel diagonal_vector(w::V, x::V) = begin
    z = Diagonal(w) * x
    total = sum(z)
    return total
end
@kernel diagonal_named(w::V, x::V) = begin
    D = Diagonal(exp.(w))
    z = D * x
    total = sum(abs2, z) + sum(abs2, x' * D) + dot(x, D, z) + x' * D * z
    return total
end
@kernel diagonal_left(w::V, A::M) = begin
    total = sum(abs2, Diagonal(w) * A) + sum(abs2, Diagonal(w) * A')
    return total
end
@kernel diagonal_right(w::V, A::M) = begin
    total = sum(abs2, A * Diagonal(w)) + sum(abs2, A' * Diagonal(w))
    return total
end
@kernel diagonal_gram(w::V, X::M) = begin
    G = X' * Diagonal(w) * X
    total = sum(abs2, G)
    return total
end
@kernel diagonal_twice(w::V, x::V) = begin
    D = Diagonal(w) * Diagonal(x)
    total = sum(abs2, D * x) + sum(abs2, D)
    return total
end
@kernel diagonal_scaled(w::V, s::Float64, x::V) = begin
    total = sum(abs2, s * Diagonal(w) * x) + sum((Diagonal(w) * s) * x) + sum((Diagonal(w) / s) * x)
    return total
end
@kernel diagonal_flags(x::V, f::Vector{Bool}) = begin
    total = sum(Diagonal(f) * x)
    return total
end
@kernel diagonal_added(w::V, A::M, x::V) = begin
    D = Diagonal(w)
    total = sum(abs2, (A + D) * x) + sum(abs2, D * x)
    return total
end
@kernel diagonal_in_a_loop(w::V, x::V, n::Int) = begin
    total = let D = Diagonal(w), z = 1 .* x
        for _ in 1:n
            z = D * z .+ x
        end
        sum(z)
    end
    return total
end
@kernel diagonal_changed_in_a_loop(w::V, x::V, n::Int) = begin
    total = let D = Diagonal(w), z = 1 .* x
        for i in 1:n
            z = D * z
            D = Diagonal(z .+ i)
        end
        sum(D * z)
    end
    return total
end
@kernel diagonal_chosen(w::V, x::V) = begin
    D = w[1] > 0 ? Diagonal(w) : Diagonal(x)
    total = sum(abs2, D * x)
    return total
end
weighted_norm(D, x) = sum(abs2, D * x)
@kernel diagonal_argument(w::V, x::V) = begin
    total = weighted_norm(Diagonal(w), x) + weighted_norm(Diagonal(x), w)
    return total
end
@kernel diagonal_cells(s::Float64, rows::Rows, others::Rows) = begin
    cells = plate(rows, others, Ref(s)) do r, o, s
        D = Diagonal(s .* r)
        sum(abs2, D * o) + dot(o, D, o)
    end
    total = sum(cells)
    return total
end
@kernel diagonal_shared_by_cells(w::V, A::M) = begin
    cells = plate(1:size(A, 2), Ref(w), Ref(A)) do j, w, A
        a = A[:, j]
        sum(abs2, Diagonal(w) * a)
    end
    total = sum(cells)
    return total
end
@kernel diagonal_data(s::Float64, w::V, X::M) = begin
    G = X' * Diagonal(w) * X
    z = Diagonal(w) * X[:, 1]
    total = s * (sum(G) + sum(z))
    return total
end

const W, X3 = [0.5, 0.0, 2.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]
case("a diagonal times a vector", diagonal_vector, (W, [1.0, 2.0, -1.0]); have = (:w, :x), grad = true)
case("a diagonal times Inf", diagonal_vector, (W, [1.0, 2.0, Inf]); have = (:w, :x))
case("a diagonal times NaN", diagonal_vector, (W, [1.0, NaN, 3.0]); have = (:w, :x))
case("a diagonal with Inf", diagonal_vector, ([0.5, Inf, 2.0], [1.0, 2.0, 3.0]); have = (:w, :x))
case("a diagonal of one entry times a vector", diagonal_vector, ([0.5], [1.0, 2.0]); have = (:w, :x))
case("a diagonal times a vector of one entry", diagonal_vector, ([1.0, 2.0], [0.5]); have = (:w, :x))
case("a named diagonal", diagonal_named, (W, [1.0, 2.0, -1.0]); have = (:w, :x), grad = true)
case("a diagonal at the left", diagonal_left, ([0.5, 2.0], [1.0 2.0; 3.0 4.0]); have = (:w, :A), grad = true)
case("a diagonal at the left of too few rows", diagonal_left, ([0.5], [1.0 2.0; 3.0 4.0]); have = (:w, :A))
case("a diagonal at the right", diagonal_right, ([0.5, 2.0], [1.0 2.0; 3.0 4.0]); have = (:w, :A), grad = true)
case("a diagonal at the right of too few columns", diagonal_right, ([0.5], [1.0 2.0; 3.0 4.0]); have = (:w, :A))
case("a weighted Gram matrix", diagonal_gram, (W, X3); have = (:w, :X), grad = true)
case("a weighted Gram matrix with NaN", diagonal_gram, (W, [1.0 2.0; 3.0 4.0; NaN 6.0]); have = (:w, :X))
case("a product of diagonals", diagonal_twice, (W, [1.0, 2.0, -1.0]); have = (:w, :x), grad = true)
case("a scaled diagonal", diagonal_scaled, (W, 0.5, [1.0, 2.0, -1.0]); have = (:w, :s, :x), grad = true)
case("an infinitely scaled diagonal", diagonal_scaled, ([1.0, 2.0], Inf, [1.0, 2.0]); have = (:w, :s, :x))
case("a diagonal of flags", diagonal_flags, ([Inf, 2.0], [false, true]); have = (:x, :f))
case("a diagonal also added", diagonal_added, ([0.5, 2.0], [1.0 2.0; 3.0 4.0], [1.0, -1.0]); have = (:w, :A, :x), grad = true)
case("a diagonal in a loop", diagonal_in_a_loop, (W, [1.0, 2.0, -1.0], 4); have = (:w, :x, :n), data = (:x, :n), grad = true)
case("a diagonal changed in a loop", diagonal_changed_in_a_loop, (W, [1.0, 2.0, -1.0], 3); have = (:w, :x, :n),
     data = (:x, :n), grad = true)
case("one of two diagonals", diagonal_chosen, (W, [1.0, 2.0, -1.0]); have = (:w, :x), grad = true)
case("the other of two diagonals", diagonal_chosen, (-W, [1.0, 2.0, -1.0]); have = (:w, :x))
case("a diagonal argument", diagonal_argument, (W, [1.0, 2.0, -1.0]); have = (:w, :x), grad = true)
case("diagonals of ragged rows", diagonal_cells, (0.5, [[1.0, 2.0], [3.0], Float64[]], [[1.0, -1.0], [2.0], Float64[]]);
     have = (:s, :rows, :others), data = (:rows, :others), grad = true)
case("a diagonal of a row of another length", diagonal_cells, (0.5, [[1.0, 2.0], [3.0]], [[1.0, -1.0], [2.0, 1.0]]);
     have = (:s, :rows, :others), data = (:rows, :others))
case("a diagonal shared by cells", diagonal_shared_by_cells, (W, X3); have = (:w, :A), data = (:A,), grad = true)
case("a diagonal in prepare_data", diagonal_data, (2.0, W, X3); have = (:s, :w, :X), data = (:w, :X), grad = true)

# --- longer products -------------------------------------------------------

const A32, B23, C32, D23 = [1.0 2; 3 4; 5 6], [1.0 0.5 2; 0.25 1 1], [1.0 2; 0.5 1; 3 1], [1.0 2 0.5; 2 1 4]

@kernel three_to_a_vector(b::V, A::M, B::M) = begin
    total = sum(abs2, A * B * b)
    return total
end
@kernel three_from_a_row(b::V, A::M, B::M) = begin
    total = sum(abs2, b' * A * B) + b' * A * B * b
    return total
end
@kernel three_matrices(b::V, A::M, B::M, C::M) = begin
    total = sum(abs2, (b[1] .* A) * B * C) + sum(abs2, A * B * (b[2] .* C))
    return total
end
@kernel four_to_a_vector(b::V, A::M, B::M, C::M) = begin
    total = sum(abs2, A * B * C * b)
    return total
end
@kernel four_matrices(b::V, A::M, B::M, C::M, D::M) = begin
    total = sum(abs2, (b[1] .* A) * B * C * (b[2] .* D))
    return total
end
@kernel five_factors(b::V, A::M, B::M, C::M, D::M) = begin
    total = sum(abs2, A * B * C * D * b)
    return total
end
@kernel scaled_products(b::V, s::Float64, A::M, B::M) = begin
    total = sum(abs2, s * A * B * b) + sum(abs2, A * B * b * s) + sum(abs2, 2 * s * A * B) +
        sum(abs2, A * B * s * 2) + sum(abs2, s * b * b') + sum(b * b' * A)
    return total
end
@kernel products_of_integers(b::V, A::Matrix{Int}, B::Matrix{Int}) = begin
    total = sum(A * B * A) * sum(b)
    return total
end

case("a product with a vector", three_to_a_vector, ([1.0, 2, 3], A32, B23); have = (:b, :A, :B), grad = true)
case("a product of wrong sizes", three_to_a_vector, ([1.0, 2], A32, B23); have = (:b, :A, :B))
case("a product with a row", three_from_a_row, ([1.0, 2, 3], A32, B23); have = (:b, :A, :B), grad = true)
case("a product of three matrices", three_matrices, ([0.5, 2.0], A32, B23, C32); have = (:b, :A, :B, :C), grad = true)
# (2 x 3)(3 x 2)(2 x 3) is multiplied from the left, the wide one above from the right.
case("a product of three others", three_matrices, ([0.5, 2.0], B23, A32, B23); have = (:b, :A, :B, :C), grad = true)
case("a product of four with a vector", four_to_a_vector, ([1.0, 2], A32, B23, C32); have = (:b, :A, :B, :C), grad = true)
case("a product of five", five_factors, ([1.0, 2, 3], A32, B23, C32, D23); have = (:b, :A, :B, :C, :D), grad = true)
case("scaled products", scaled_products, ([1.0, 2, 3], 0.5, A32, B23); have = (:b, :s, :A, :B), grad = true)
case("a product of integers", products_of_integers, ([1.0, 2], [1 2; 3 4], [0 1; 1 5]); have = (:b, :A, :B), grad = true)
# Each of the five orders of four matrices is the cheapest for one of these.
for sizes in ((2, 9, 2, 9, 2), (1, 2, 3, 4, 5), (5, 4, 3, 2, 1), (4, 9, 9, 1, 9), (9, 1, 9, 9, 4))
    m(i) = [sin(3i + 5j + 7k) for j in 1:sizes[i], k in 1:sizes[i+1]]
    case("four matrices of sizes $(join(sizes, ", "))", four_matrices, ([0.5, 2.0], m(1), m(2), m(3), m(4));
         have = (:b, :A, :B, :C, :D), grad = true)
end

@testset "products in a generated module give Julia's results" begin
    rk_jax_test_cases(CASES)
end

@testset "a product with a diagonal builds no matrix" begin
    text(k; have) = jax_source(k; have, want = :total).text
    @test !occursin("jnp.diag", text(diagonal_vector; have = (:w, :x)))
    @test !occursin("jnp.diag", text(diagonal_gram; have = (:w, :X)))
    @test !occursin("D @", text(diagonal_named; have = (:w, :x)))
end

end
