module JAXPaddedMatrixGatherTests
using ReactiveKernels, Test
include("jax_python.jl")

# A plate cell reads its matrix at the cell's own row indices (snag
# export-a-plate-c-a694c0c5): `B[idx, k]` is column `k` at `idx`, and
# `B[idx, :]` the rows at `idx`, as in Julia. Each authored index is checked
# against the cell's row count, the result is padded as `idx` is, and every
# cell's matrix may be empty.
@kernel parameter_column_gather(Bs::Vector{Matrix{Float64}}, idxs::Vector{Vector{Int}}) = begin
    vals = plate(Bs, idxs) do B, idx
        sum(abs2, B[idx, end]) + sum(B[idx, 1]) + length(B[idx, 1])
    end
    total = sum(vals)
    return total
end
@kernel parameter_row_gather(Bs::Vector{Matrix{Float64}}, idxs::Vector{Vector{Int}}) = begin
    vals = plate(Bs, idxs) do B, idx
        rows = B[idx, :]
        sum(abs2, rows) + size(rows, 1)
    end
    total = sum(vals)
    return total
end
# A column chosen at run time is checked against the matrix's columns.
@kernel parameter_chosen_column(Bs::Vector{Matrix{Float64}}, idxs::Vector{Vector{Int}},
                                k::Int) = begin
    vals = plate(Bs, idxs) do B, idx
        sum(abs2, B[idx, k])
    end
    total = sum(vals)
    return total
end
@kernel parameter_third_column(Bs::Vector{Matrix{Float64}}, idxs::Vector{Vector{Int}}) = begin
    vals = plate(Bs, idxs) do B, idx
        sum(B[idx, 3])
    end
    total = sum(vals)
    return total
end
# Data matrices cross packed by default, also with column counts that differ
# by cell.
@kernel scaled_column_gather(a::Float64, Bs::Vector{Matrix{Float64}},
                             idxs::Vector{Vector{Int}}, k::Int) = begin
    vals = plate(Bs, idxs) do B, idx
        column = (a .* B)[idx, k]
        sum(abs2, column) + length(column)
    end
    total = sum(vals)
    return total
end

# A vector of matrices with common columns as the functions take it: padded
# along the rows (repeating a cell's last row), and the row counts. Cells
# without rows store none, as the module's own `pad_ragged` stores them.
function pad_matrix_rows(Bs, K)
    G = maximum(size.(Bs, 1); init = 0)
    P = zeros(length(Bs), G, K)
    for (c, B) in enumerate(Bs), r in 1:G
        isempty(B) || (P[c, r, :] = B[min(r, size(B, 1)), :])
    end
    P, size.(Bs, 1)
end

# Gradient with respect to every stored matrix entry, by finite differences
# of the native kernel; padding rows receive none.
function matrix_gradient(native, Bs, idxs, P)
    G = zeros(size(P))
    for (c, B) in enumerate(Bs), j in axes(B, 2), r in axes(B, 1)
        bump(h) = native([d == c ? B .+ h .* ((1:size(B, 1)) .== r) .* ((1:size(B, 2))' .== j) : D
                          for (d, D) in enumerate(Bs)], idxs)
        G[c, r, j] = (bump(1e-6) - bump(-1e-6)) / 2e-6
    end
    G
end

ragged_rows(K) = [reshape(collect(1.0:3K) ./ 4, 3, K), reshape(collect(-2.0:-1:-2K-1) ./ 3, 2, K)]
const IDXS = [[1, 2, 3, 1], [2, 1, 2, 2, 1, 2]]

# The rows of Z and the rows of the scaled factor become separate axes.
# Even with a common factor size, the cell receives two runtime lengths.
@kernel product_cells(Z::Vector{Matrix{Float64}}, scales::Vector{Vector{Float64}},
                      factors::Vector{Matrix{Float64}}, indices::Vector{Vector{Int}}) = begin
    products = plate(Z, scales, factors) do z, tau, L
        z * transpose(tau .* L)
    end
    scores = plate(products, indices) do B, idx
        selected = size(B, 2) == 0 ? 0.0 : sum(B[idx, end])
        sum(abs2, B) + selected + size(B, 1) + 10 * size(B, 2) + length(B)
    end
    total = sum(scores)
    return total
end

@testset "jax_source: a plate product keeps the left rows and right columns" begin
    have = (:Z, :scales, :factors, :indices)
    src = jax_source(product_cells; have, want = :total)
    @test occursin("jax.vmap", string(src))
    if rk_jax_available()
        native = prepare(product_cells; have, want = :total)
        for (K, rows, cols) in ((2, [3, 2], [2, 2]), (3, [1, 4], [3, 1]),
                                (2, [0, 3, 1], [1, 0, 2]), (2, [0, 0], [1, 2]),
                                (2, [2, 1], [0, 0]))
            Z = [reshape(collect(1.0:n*K) ./ 7, n, K) for n in rows]
            factors = [reshape(collect(1.0:m*K) ./ 5, m, K) for m in cols]
            scales = [collect(1.0:m) ./ 3 for m in cols]
            indices = [n == 0 ? Int[] : [n, 1, n] for n in rows]
            P, lengths = pad_matrix_rows(Z, K)
            args = (P, lengths, scales, pad_matrix_rows(factors, K)..., indices)
            r = rk_jax_evaluate(src, :kernel, args; grad = :joint)
            expected = native(Z, scales, factors, indices)
            @test r.value ≈ expected
            @test r.joint_value ≈ expected
            grad = [r.grad[c][i][j] for c in axes(P, 1), i in axes(P, 2), j in axes(P, 3)]
            ref = matrix_gradient((z, idx) -> native(z, scales, factors, idx), Z, indices, P)
            @test grad ≈ ref atol = 1e-6
        end
    else
        @test_skip false
    end
end

@testset "jax_source: row gathers of matrices padded along their rows" begin
    have = (:Bs, :idxs)
    for spec in (parameter_column_gather, parameter_row_gather)
        src = jax_source(spec; have, want = :total)
        text = string(src)
        @test occursin("BoundsError: index outside selected row", text)
        @test occursin("BoundsError: cannot gather rows from an empty axis", text)
        rk_jax_available() || (@test_skip false; continue)
        native = prepare(spec; have, want = :total)
        for K in (1, 2), (Bs, idxs) in ((ragged_rows(K), IDXS),
                ([ragged_rows(K); [zeros(0, K)]], [IDXS; [Int[]]]),
                ([zeros(0, K), zeros(0, K)], [Int[], Int[]]))
            P, lengths = pad_matrix_rows(Bs, K)
            r = rk_jax_evaluate(src, :kernel, (P, lengths, idxs); grad = :joint)
            expected = native(Bs, idxs)
            @test r.value ≈ expected rtol = 1e-12
            @test r.joint_value ≈ expected rtol = 1e-12
            grad = [r.grad[c][i][j] for c in axes(P, 1), i in axes(P, 2), j in axes(P, 3)]
            @test grad ≈ matrix_gradient(native, Bs, idxs, P) atol = 1e-6
        end
        # An index past a cell's rows raises Julia's BoundsError, also when
        # every cell's matrix is empty.
        Bs = ragged_rows(2)
        @test_throws BoundsError native(Bs, [[1], [3]])
        P, lengths = pad_matrix_rows(Bs, 2)
        @test_throws "index outside selected row" rk_jax_evaluate(src, :kernel, (P, lengths, [[1], [3]]))
        P, lengths = pad_matrix_rows([zeros(0, 2), zeros(0, 2)], 2)
        @test_throws BoundsError native([zeros(0, 2), zeros(0, 2)], [[1], Int[]])
        @test_throws "BoundsError" rk_jax_evaluate(src, :kernel, (P, lengths, [[1], Int[]]))
    end
end

@testset "jax_source: a chosen column of matrices padded along their rows" begin
    have = (:Bs, :idxs, :k)
    src = jax_source(parameter_chosen_column; have, want = :total)
    @test occursin("BoundsError: index outside array axis 2", string(src))
    if rk_jax_available()
        native = prepare(parameter_chosen_column; have, want = :total)
        Bs = ragged_rows(2)
        P, lengths = pad_matrix_rows(Bs, 2)
        for k in 1:2
            r = rk_jax_evaluate(src, :kernel, (P, lengths, IDXS, k); grad = true)
            @test r.value ≈ native(Bs, IDXS, k) rtol = 1e-12
            grad = [r.grad[c][i][j] for c in axes(P, 1), i in axes(P, 2), j in axes(P, 3)]
            @test grad ≈ matrix_gradient((B, I) -> native(B, I, k), Bs, IDXS, P) atol = 1e-6
        end
        for k in (0, 3)
            @test_throws BoundsError native(Bs, IDXS, k)
            @test_throws "index outside array axis 2" rk_jax_evaluate(src, :kernel, (P, lengths, IDXS, k))
        end
        # A column written in the source is checked while JAX traces.
        third = jax_source(parameter_third_column; have = (:Bs, :idxs), want = :total)
        native = prepare(parameter_third_column; have = (:Bs, :idxs), want = :total)
        @test rk_jax_evaluate(third, :kernel, (pad_matrix_rows(ragged_rows(3), 3)..., IDXS)).value ≈
              native(ragged_rows(3), IDXS) rtol = 1e-12
        @test_throws BoundsError native(Bs, IDXS)
        @test_throws "index outside array axis 2" rk_jax_evaluate(third, :kernel, (P, lengths, IDXS))
    else
        @test_skip false
    end
end

@testset "jax_source: packed matrix columns at row indices" begin
    have = (:a, :Bs, :idxs, :k)
    data = (; Bs = ragged_rows(2), idxs = IDXS, k = 1)
    src = jax_source(scaled_column_gather; have, want = :total, data)
    text = string(src)
    @test occursin("_rk_packed_column", text)
    # The module does not depend on the data's sizes.
    larger = (; Bs = repeat([ragged_rows(3); [zeros(0, 3)]], 4), idxs = repeat([IDXS; [Int[]]], 4), k = 3)
    @test text == string(jax_source(scaled_column_gather; have, want = :total, data = larger))
    if rk_jax_available()
        native = prepare(scaled_column_gather; have, want = :total)
        uneven = [reshape(collect(1.0:6), 3, 2), reshape(collect(-6.0:-1), 2, 3)]
        for (Bs, idxs, k) in ((ragged_rows(2), IDXS, 2), (ragged_rows(1), IDXS, 1),
                              (uneven, IDXS, 2), ([uneven; [zeros(0, 4)]], [IDXS; [Int[]]], 1),
                              ([zeros(0, 2), zeros(0, 3)], [Int[], Int[]], 1))
            r = rk_jax_evaluate(src, :kernel, (0.7, Bs, idxs, k); grad = :joint, prepare = :arguments)
            expected = native(0.7, Bs, idxs, k)
            @test r.value ≈ expected rtol = 1e-12
            @test r.joint_value ≈ expected rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), Bs, idxs, k), [0.7])) rtol = 1e-6
        end
        @test_throws BoundsError native(0.7, uneven, [[1], [3]], 1)
        @test_throws "index outside selected row" rk_jax_evaluate(src, :kernel,
            (0.7, uneven, [[1], [3]], 1); prepare = :arguments)
        # Julia checks the column even when no row is read.
        for (Bs, idxs, k) in ((uneven, [[1], [1]], 3), ([zeros(0, 2), zeros(3, 0)], [Int[], Int[]], 1))
            @test_throws BoundsError native(0.7, Bs, idxs, k)
            @test_throws "column outside packed matrix" rk_jax_evaluate(src, :kernel,
                (0.7, Bs, idxs, k); prepare = :arguments)
        end
    else
        @test_skip false
    end
end

end
