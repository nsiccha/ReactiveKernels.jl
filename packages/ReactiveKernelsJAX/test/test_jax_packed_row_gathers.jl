module JAXPackedRowGatherTests
using ReactiveKernels, Test
include("jax_python.jl")

# Rows of a packed matrix with all their columns (snag
# jax-source-gathe-b11a6bba): `M[rows, :]` and `M[i, :]` of a matrix reshaped
# in a plate cell, whose row and column counts may differ by cell. A table of
# one coefficient row per group, gathered at each row's group and summed
# against a basis matrix, is the gathered row sum every target fuses.
@kernel gathered_table(a::Float64, us::Vector{Vector{Float64}}, Gs::Vector{Int},
                       Ks::Vector{Int}, Xs::Vector{Vector{Float64}},
                       ws::Vector{Vector{Float64}}, gis::Vector{Vector{Int}}) = begin
    vals = plate(us, Gs, Ks, Xs, ws, gis) do u, G, K, X, w, gi
        PHI = sin.(X .* transpose(w))
        z = reshape(a .* u, G, K)
        rows = z[gi, :]
        value = vec(sum(PHI .* rows; dims = 2))
        sum(abs2, value) + length(value)
    end
    total = sum(vals)
    return total
end

# The rows read by other operations, and one row as a vector.
@kernel table_rows(a::Float64, us::Vector{Vector{Float64}}, Gs::Vector{Int},
                   Ks::Vector{Int}, gis::Vector{Vector{Int}}) = begin
    vals = plate(us, Gs, Ks, gis) do u, G, K, gi
        z = reshape(a .* u, G, K)
        rows = z[gi, :]
        first_row = z[1, :]
        sum(abs2, rows) + size(rows, 1) + 10 * size(rows, 2) + sum(exp.(first_row)) +
            100 * length(first_row)
    end
    total = sum(vals)
    return total
end

# Without data the module has no bound on the columns: the rows take the
# index's storage times the block's.
@kernel shared_basis(a::Float64, us::Vector{Vector{Float64}}, Gs::Vector{Int},
                     Ks::Vector{Int}, Xs::Vector{Vector{Float64}}, w::Vector{Float64},
                     gis::Vector{Vector{Int}}) = begin
    vals = plate(us, Gs, Ks, Xs, gis) do u, G, K, X, gi
        PHI = sin.(X .* transpose(w))
        z = reshape(a .* u, G, K)
        value = vec(sum(PHI .* z[gi, :]; dims = 2))
        sum(abs2, value)
    end
    total = sum(vals)
    return total
end

# Rows read from data alone: `prepare_data` computes them for every cell,
# as before rows of a packed matrix were translated.
@kernel data_rows(a::Float64, us::Vector{Vector{Float64}}, Gs::Vector{Int},
                  Ks::Vector{Int}, gis::Vector{Vector{Int}}) = begin
    vals = plate(us, Gs, Ks, gis) do u, G, K, gi
        rows = reshape(u, G, K)[gi, :]
        a * sum(abs2, rows)
    end
    total = sum(vals)
    return total
end

# A list of data matrices keeps its storage with a common column count.
@kernel data_matrix_rows(a::Float64, Bs::Vector{Matrix{Float64}},
                         idxs::Vector{Vector{Int}}) = begin
    vals = plate(Bs, idxs) do B, idx
        rows = (a .* B)[idx, :]
        sum(abs2, rows) + size(rows, 1)
    end
    total = sum(vals)
    return total
end

# Two cells, or three with an empty table and no rows: `Gs` groups, `Ks`
# columns, and every row's group.
function cells(Ks; empty = false)
    Gs = [3, 2]
    us = [collect(1.0:G*K) ./ 7 for (G, K) in zip(Gs, Ks)]
    Xs = [collect(range(0.0, 2.0; length = 6)), collect(range(-2.0, 2.0; length = 8))]
    ws = [collect(1.0:K) ./ 2 for K in Ks]
    gis = [repeat([1, 2, 3], 2), repeat([2, 1], 4)]
    if empty
        push!(Gs, 0); push!(us, Float64[]); push!(Xs, Float64[])
        push!(ws, [0.5, 1.0]); push!(gis, Int[]); Ks = [Ks; 2]
    end
    (; us, Gs, Ks, Xs, ws, gis)
end
evaluate(src, native, a, d) = rk_jax_evaluate(src, :kernel, (a, values(d)...);
                                              grad = :joint, prepare = :arguments)
fd(native, a, d) = only(rk_fd_gradient(u -> native(only(u), values(d)...), [a]))

@testset "jax_source: a gathered row sum over rows of a packed matrix" begin
    have = (:a, :us, :Gs, :Ks, :Xs, :ws, :gis)
    src = jax_source(gathered_table; have, want = :total, data = cells([3, 3]))
    text = string(src)
    @test occursin("_rk_packed_rows(", text)
    @test occursin("BoundsError: index outside packed matrix", text)
    # The module does not depend on the data's sizes.
    larger = cells([4, 2]; empty = true)
    @test text == string(jax_source(gathered_table; have, want = :total,
                                    data = map(x -> repeat(x, 3), larger)))
    if rk_jax_available()
        native = prepare(gathered_table; have, want = :total)
        for plate_layout in (:padded, :chains)
            layout_src = plate_layout === :padded ? src :
                jax_source(gathered_table; have, want = :total, data = cells([3, 3]), plate_layout)
            for d in (cells([3, 3]), cells([3, 4]), cells([2, 5]; empty = true))
                r = evaluate(layout_src, native, 0.7, d)
                @test r.value ≈ native(0.7, values(d)...) rtol = 1e-12
                @test r.joint_value ≈ r.value rtol = 1e-12
                @test r.grad ≈ fd(native, 0.7, d) rtol = 1e-6
            end
        end
        # A group past a cell's table raises Julia's BoundsError.
        bad = merge(cells([3, 3]), (; gis = [[1, 2, 3, 4, 1, 2], repeat([2, 1], 4)]))
        @test_throws BoundsError native(0.7, values(bad)...)
        @test_throws "BoundsError: index outside packed matrix" evaluate(src, native, 0.7, bad)
    else
        @test_skip false
    end
end

@testset "jax_source: rows and one row of a packed matrix" begin
    have = (:a, :us, :Gs, :Ks, :gis)
    data(d) = (; d.us, d.Gs, d.Ks, d.gis)
    src = jax_source(table_rows; have, want = :total, data = data(cells([3, 3])))
    @test occursin("_rk_packed_rows(", string(src))
    if rk_jax_available()
        native = prepare(table_rows; have, want = :total)
        for plate_layout in (:padded, :chains)
            layout_src = plate_layout === :padded ? src :
                jax_source(table_rows; have, want = :total, data = data(cells([3, 3])), plate_layout)
            for d in (cells([3, 3]), cells([2, 4]))
                d = data(d)
                r = evaluate(layout_src, native, 0.6, d)
                @test r.value ≈ native(0.6, values(d)...) rtol = 1e-12
                @test r.joint_value ≈ r.value rtol = 1e-12
                @test r.grad ≈ fd(native, 0.6, d) rtol = 1e-6
            end
        end
        # One row of a cell without rows raises Julia's BoundsError.
        d = data(cells([2, 5]; empty = true))
        @test_throws BoundsError native(0.6, values(d)...)
        @test_throws "BoundsError: index outside packed matrix" evaluate(src, native, 0.6, d)
    else
        @test_skip false
    end
end

@testset "jax_source: rows of a packed matrix without data" begin
    have = (:a, :us, :Gs, :Ks, :Xs, :w, :gis)
    src = jax_source(shared_basis; have, want = :total)
    @test occursin("_rk_packed_rows(", string(src))
    if rk_jax_available()
        native = prepare(shared_basis; have, want = :total)
        d = cells([3, 3])
        args = (0.8, d.us, d.Gs, d.Ks, d.Xs, [0.5, 1.0, 1.5], d.gis)
        r = rk_jax_evaluate(src, :kernel, args; grad = :joint)
        @test r.value ≈ native(args...) rtol = 1e-12
        @test r.joint_value ≈ r.value rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), args[2:end]...), [0.8])) rtol = 1e-6
    else
        @test_skip false
    end
end

@testset "jax_source: rows read from data keep their host and storage fallbacks" begin
    have = (:a, :us, :Gs, :Ks, :gis)
    d = cells([3, 4])
    d = (; d.us, d.Gs, d.Ks, d.gis)
    src = jax_source(data_rows; have, want = :total, data = d)
    @test !occursin("_rk_packed_rows(", string(src))
    have = (:a, :Bs, :idxs)
    Bs = [reshape(collect(1.0:6) ./ 4, 3, 2), reshape(collect(-2.0:-1:-5) ./ 3, 2, 2)]
    idxs = [[1, 2, 3, 1], [2, 1, 2]]
    matrices = jax_source(data_matrix_rows; have, want = :total, data = (; Bs, idxs))
    @test occursin("_rk_common_columns", string(matrices))
    @test !occursin("_rk_packed_rows(", string(matrices))
    if rk_jax_available()
        native = prepare(data_rows; have = (:a, :us, :Gs, :Ks, :gis), want = :total)
        r = evaluate(src, native, 0.9, d)
        @test r.value ≈ native(0.9, values(d)...) rtol = 1e-12
        @test r.grad ≈ fd(native, 0.9, d) rtol = 1e-6
        native = prepare(data_matrix_rows; have, want = :total)
        r = evaluate(matrices, native, 0.9, (; Bs, idxs))
        @test r.value ≈ native(0.9, Bs, idxs) rtol = 1e-12
        @test r.grad ≈ fd(native, 0.9, (; Bs, idxs)) rtol = 1e-6
    else
        @test_skip false
    end
end

end
