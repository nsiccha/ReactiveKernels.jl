module JAXPaddedHcatTests
using ReactiveKernels, Test
include("jax_python.jl")

# `hcat` of columns padded along their rows (snag plate-hcat-drops-c3addaf7):
# a plate cell's matrices have their own row counts, and `W * beta` is padded
# as `W`'s rows are. Julia's `hcat` of such columns has that many rows. The
# translation dropped the row count, so the cell's matrix counted its padding
# rows, inside the cell and as the plate's row lengths after it.
@kernel hcat_cell_rows(beta::Vector{Float64}, W1s::Vector{Matrix{Float64}},
                       W2s::Vector{Matrix{Float64}}) = begin
    vals = plate(W1s, W2s) do W1, W2
        L = hcat(W1 * beta, W2 * beta)
        sum(abs2, L) + size(L, 1) + 10 * size(L, 2) + 100 * length(L)
    end
    total = sum(vals)
    return total
end
# The matrix leaves its plate: the next plate reads each cell's rows.
@kernel hcat_plate_rows(beta::Vector{Float64}, W1s::Vector{Matrix{Float64}},
                        W2s::Vector{Matrix{Float64}}) = begin
    locations = plate(W1s, W2s) do W1, W2
        hcat(W1 * beta, W2 * beta)
    end
    scores = plate(locations) do L
        sum(abs2, L) + size(L, 1) + 10 * size(L, 2) + L[end, 1] - L[1, 2]
    end
    total = sum(scores)
    return total
end
# A matrix padded along its rows beside a padded column, the column first.
@kernel hcat_column_matrix(beta::Vector{Float64}, W1s::Vector{Matrix{Float64}},
                           W2s::Vector{Matrix{Float64}}) = begin
    vals = plate(W1s, W2s) do W1, W2
        L = hcat(W1 * beta, 2.0 .* W2)
        sum(abs2, L) + size(L, 1) + 10 * size(L, 2)
    end
    total = sum(vals)
    return total
end

# Rows padded by repeating a cell's last row, and the row counts, as the
# module's own `pad_ragged` stores them.
function pad_matrix_rows(Bs, K)
    G = maximum(size.(Bs, 1); init = 0)
    P = zeros(length(Bs), G, K)
    for (c, B) in enumerate(Bs), r in 1:G
        isempty(B) || (P[c, r, :] = B[min(r, size(B, 1)), :])
    end
    P, size.(Bs, 1)
end
weights(rows, K, scale) = [reshape(collect(1.0:n*K) ./ scale, n, K) for n in rows]

@testset "jax_source: hcat of row-padded columns keeps each cell's rows" begin
    have = (:beta, :W1s, :W2s)
    beta = [0.5, -1.25]
    for spec in (hcat_cell_rows, hcat_plate_rows, hcat_column_matrix)
        src = jax_source(spec; have, want = :total)
        @test occursin("hcat: the arguments differ in their number of rows", string(src))
        rk_jax_available() || (@test_skip false; continue)
        native = prepare(spec; have, want = :total)
        for rows in ([3, 2], [1, 4, 2], [2, 2], [0, 3])
            spec === hcat_plate_rows && any(==(0), rows) && continue
            W1s, W2s = weights(rows, 2, 4), weights(rows, 2, -3)
            args = (beta, pad_matrix_rows(W1s, 2)..., pad_matrix_rows(W2s, 2)...)
            r = rk_jax_evaluate(src, :kernel, args; grad = :joint)
            expected = native(beta, W1s, W2s)
            @test r.value ≈ expected rtol = 1e-12
            @test r.joint_value ≈ expected rtol = 1e-12
            # The gradient with respect to `beta` is exact from the native kernel.
            h = 1e-6
            ref = [(native(beta .+ h .* (1:2 .== k), W1s, W2s) -
                    native(beta .- h .* (1:2 .== k), W1s, W2s)) / 2h for k in 1:2]
            @test r.grad ≈ ref rtol = 1e-6
        end
    end
end

@testset "jax_source: hcat of row-padded columns checks their row counts" begin
    have = (:beta, :W1s, :W2s)
    beta = [0.5, -1.25]
    src = jax_source(hcat_cell_rows; have, want = :total)
    native = prepare(hcat_cell_rows; have, want = :total)
    W1s, W2s = weights([3, 2], 2, 4), weights([3, 1], 2, -3)
    @test_throws DimensionMismatch native(beta, W1s, W2s)
    if rk_jax_available()
        args = (beta, pad_matrix_rows(W1s, 2)..., pad_matrix_rows(W2s, 2)...)
        err = try
            rk_jax_evaluate(src, :kernel, args)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("hcat: the arguments differ in their number of rows", sprint(showerror, err))
    else
        @test_skip false
    end
end

# Ragged vectors as columns, also from a `plate_layout = :chains` module,
# whose packed rows concatenation reads into array storage.
@kernel hcat_vector_rows(a::Float64, xs::Vector{Vector{Float64}},
                         ys::Vector{Vector{Float64}}) = begin
    vals = plate(xs, ys) do x, y
        M = hcat(x, a .* y)
        sum(abs2, M) + size(M, 1) + 10 * size(M, 2)
    end
    total = sum(vals)
    return total
end
# An adjoint vector last is a row padded along its columns, which follow
# the others' (`[a x']`); before another value its padding would sit
# between valid columns.
@kernel hcat_padded_last(a::Float64, xs::Vector{Vector{Float64}}) = begin
    vals = plate(xs) do x
        M = hcat(a, 2.0, x')
        sum(abs2, M) + size(M, 1) + 10 * size(M, 2) + M[1, end]
    end
    total = sum(vals)
    return total
end
@kernel hcat_padded_first(a::Float64, xs::Vector{Vector{Float64}}) = begin
    vals = plate(xs) do x
        sum(hcat(x', a))
    end
    total = sum(vals)
    return total
end
# A column beside a row padded along its columns: Julia requires one row.
@kernel hcat_row_and_column(a::Float64, xs::Vector{Vector{Float64}}) = begin
    vals = plate(xs) do x
        sum(hcat(a .* x, x'))
    end
    total = sum(vals)
    return total
end
# The row leaves its plate with its column count.
@kernel hcat_row_plate(a::Float64, xs::Vector{Vector{Float64}}) = begin
    rows = plate(xs) do x
        hcat(a, x')
    end
    scores = plate(rows) do M
        sum(abs2, M) + 10 * size(M, 2) + M[1, end]
    end
    total = sum(scores)
    return total
end

@testset "jax_source: hcat of ragged rows and of a padded row last" begin
    xs, ys = [[1.0, -2.0, 0.5], [3.0, 0.25]], [[0.5, 1.5, -1.0], [2.0, -0.75]]
    have = (:a, :xs, :ys)
    native = prepare(hcat_vector_rows; have, want = :total)
    padded = jax_source(hcat_vector_rows; have, want = :total)
    chains = jax_source(hcat_vector_rows; have, want = :total, data = (:xs, :ys),
                        plate_layout = :chains)
    last_row = jax_source(hcat_padded_last; have = (:a, :xs), want = :total)
    last_chain = jax_source(hcat_padded_last; have = (:a, :xs), want = :total, data = (:xs,),
                            plate_layout = :chains)
    @test occursin("_rk_repeated_row(", string(chains))
    @test_throws "padded along its columns before other values" jax_source(hcat_padded_first;
        have = (:a, :xs), want = :total)
    @test_throws "beside values padded along their rows" jax_source(hcat_row_and_column;
        have = (:a, :xs), want = :total)
    row_plate = jax_source(hcat_row_plate; have = (:a, :xs), want = :total)
    if rk_jax_available()
        for a in (0.5, -1.25)
            expected = native(a, xs, ys)
            # The derivative of `sum(abs2, a .* y)` with respect to `a`.
            derivative = sum(y -> 2a * sum(abs2, y), ys)
            r = rk_jax_evaluate(padded, :kernel, (a, xs, ys); grad = true)
            @test r.value ≈ expected rtol = 1e-12
            @test r.grad ≈ derivative rtol = 1e-12
            r = rk_jax_evaluate(chains, :kernel, (a, xs, ys); prepare = :arguments, grad = true)
            @test r.value ≈ expected rtol = 1e-12
            @test r.grad ≈ derivative rtol = 1e-12
            for rows in (xs, [[1.0, -2.0, 0.5], Float64[], [4.0]])
                expected = prepare(hcat_padded_last; have = (:a, :xs), want = :total)(a, rows)
                for r in (rk_jax_evaluate(last_row, :kernel, (a, rows); grad = true),
                          rk_jax_evaluate(last_chain, :kernel, (a, rows); prepare = :arguments,
                                          grad = true))
                    @test r.value ≈ expected rtol = 1e-12
                    @test r.grad ≈ 2a * length(rows) rtol = 1e-12
                end
                r = rk_jax_evaluate(row_plate, :kernel, (a, rows); grad = true)
                @test r.value ≈ prepare(hcat_row_plate; have = (:a, :xs), want = :total)(a, rows) rtol = 1e-12
                @test r.grad ≈ 2a * length(rows) + count(isempty, rows) rtol = 1e-12
            end
        end
        @test_throws "hcat: the arguments differ in their number of rows" rk_jax_evaluate(
            padded, :kernel, (0.5, xs, [[1.0], [2.0, 3.0]]))
    else
        @test_skip false
    end
end
end
