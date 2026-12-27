import ReactiveKernelsJAX
using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# BRM's grouped HSGP term (`brm_grouped_hsgp`): each row reads its group's
# weighted coefficients and takes a row-wise product with the basis.
@kernel function jax_grouped_rowdot(z::Matrix{Float64}, s::Matrix{Float64}, PHI::Matrix{Float64},
                                    g::Vector{Int}, w::Vector{Float64})
    scaled = z .* s
    rows = scaled[g, :]
    value = vec(sum(PHI .* rows; dims=2))
    total = sum(w .* value)
    return total
end

# The same product with its operands swapped and without `vec`.
@kernel function jax_grouped_rowsum(z::Matrix{Float64}, PHI::Matrix{Float64}, g::Vector{Int},
                                    w::Vector{Float64})
    rows = z[g, :]
    value = sum(rows .* PHI; dims=2)
    total = sum(w .* vec(value))
    return total
end

# d total / d z for `total = sum(w .* vec(sum(PHI .* (z .* s)[g, :]; dims=2)))`.
function grouped_rowdot_gradient(z, s, PHI, g, w)
    grad = zero(z)
    for (r, k) in enumerate(g)
        grad[k, :] .+= w[r] .* PHI[r, :] .* s[k, :]
    end
    grad
end

function grouped_rowdot_cases()
    K, G = 5, 4
    cases = []
    unsorted = repeat(1:G, inner = 18)[sortperm(sin.(1:G*18))]
    # Groups averaging at least 16 rows are blocked (the first three); smaller
    # ones keep the literal gather.
    for g in (reduce(vcat, fill.(1:G, [18, 3, 40, 9])),   # sorted runs, padded blocks
              unsorted,                                   # unsorted
              fill(2, 37),                                # one group
              [3, 1, 4, 1, 2, 3, 3, 1, 4, 4, 2, 3],       # small groups
              [2, 4, 1, 3],                               # one row each
              Int[])                                      # no rows
        R = length(g)
        PHI = reshape(sin.(1:R*K) .+ 0.1, R, K)
        w = cos.(1:R)
        # A `Matrix`, as the kernel declares (a range's reshape is not one;
        # RK 0.1.443 refuses it at the declared formal, as Julia does).
        s = reshape(collect(0.5 .+ 0.1 .* (1:G*K)), G, K)
        z = reshape(0.3 .* cos.(1:G*K), G, K)
        push!(cases, (; z, s, PHI, g, w))
    end
    cases
end

@testset "Row products with rows gathered by a prepared index read each group's row once" begin
    have = (:z, :s, :PHI, :g, :w)
    native = prepare(jax_grouped_rowdot; have, want = :total)
    cases = grouped_rowdot_cases()
    region = ReactiveKernelsJAX.SourceRegion(:grouped_term, [:z, :s, :PHI, :g], [:value, :rows],
        Dict(:value => :value, :rows => :rows), "A grouped term.")
    for regions in (ReactiveKernelsJAX.SourceRegion[], [region]), layout in (:default, :padded, :chains)
        options = layout === :default ? (;) : (; plate_layout = layout)
        src = jax_source(jax_grouped_rowdot; have, want = :total, data = have[2:end],
                         source_regions = regions, options...)
        @test occursin("_rk_grouped_rowdot(", src.text)
        @test occursin("_rk_row_groups(", src.text)
        isempty(regions) || @test occursin("def grouped_term", src.text)
        rk_jax_available() || continue
        for c in cases
            args = (c.z, c.s, c.PHI, c.g, c.w)
            result = rk_jax_evaluate(src, :kernel, args; grad = true, prepare = :arguments)
            @test result.value ≈ native(args...) atol = 1e-12
            @test reduce(hcat, result.grad)' ≈ grouped_rowdot_gradient(args...) atol = 1e-12
        end
    end
end

@testset "A row sum with the gathered rows first keeps its matrix shape" begin
    have = (:z, :PHI, :g, :w)
    native = prepare(jax_grouped_rowsum; have, want = :total)
    src = jax_source(jax_grouped_rowsum; have, want = :total, data = have[2:end])
    @test occursin("_rk_grouped_rowdot(", src.text)
    if rk_jax_available()
        for c in grouped_rowdot_cases()
            args = (c.z, c.PHI, c.g, c.w)
            result = rk_jax_evaluate(src, :kernel, args; grad = true, prepare = :arguments)
            @test result.value ≈ native(args...) atol = 1e-12
            @test reduce(hcat, result.grad)' ≈
                  grouped_rowdot_gradient(c.z, one.(c.s), c.PHI, c.g, c.w) atol = 1e-12
        end
    end
end

# The gathered sum changes the cell plan even though the range is a
# separate recipe. Its length determines the columns of the weights, while
# each index vector determines the number of rows of the product.
@kernel function jax_grouped_range(z::Matrix{Float64}, groups::Vector{Vector{Int}},
                                   shapes::Vector{Vector{Int}})
    cells = plate(groups, shapes, Ref(z)) do g, dims, table
        indices = 1:prod(dims)
        weights = 2.0 .* transpose(indices)
        rows = table[g, :]
        products = vec(sum(weights .* rows; dims = 2))
        sum(products)
    end
    total = sum(cells)
    return total
end

@testset "A grouped row sum prepares its data-only range and matrix" begin
    have = (:z, :groups, :shapes)
    native = prepare(jax_grouped_range; have, want = :total)
    small = (; groups = [[2, 1, 2], [1]], shapes = [[2, 3], [6]])
    larger = (; groups = [[2, 1, 2, 1], Int[], [1, 2, 1], [1]],
                shapes = [[2, 4], [8], [2, 2, 2], [4, 2]])
    source(data) = jax_source(jax_grouped_range; have, want = :total, data)
    src = source(small)
    @test haskey(src.prepared, :weights)
    @test src.text == source(larger).text
    if rk_jax_available()
        for data in (small, larger, (; groups = [Int[]], shapes = [[3]]))
            k = prod(first(data.shapes))
            z = reshape(sin.(1:2k), 2, k)
            args = (z, data.groups, data.shapes)
            result = rk_jax_evaluate(src, :kernel, args; prepare = :arguments, grad = :joint)
            @test result.value ≈ native(args...)
            @test result.joint_value ≈ result.value
            # Each occurrence of row i contributes its weights to that row.
            counts = [sum(count(==(i), g) for g in data.groups) for i in axes(z, 1)]
            @test reduce(hcat, result.grad)' ≈ counts * (2.0 .* (1:k))'
        end
    end
end

# Column scaling in a preceding cell computation must leave the table's
# row count available for the gather, even with a padded scale vector.
@kernel function jax_scaled_gather(a::Float64, tables::Vector{Matrix{Float64}},
                                   scales::Vector{Vector{Float64}}, groups::Vector{Vector{Int}})
    cells = plate(tables, scales, groups, Ref(a)) do m, s, g, x
        z = x .* m
        scaled = z .* transpose(s)
        rows = scaled[g, :]
        sum(rows)
    end
    total = sum(cells)
    return total
end

@testset "A grouped gather checks column scales and retains table row counts" begin
    have = (:a, :tables, :scales, :groups)
    data = (; tables = [[1.0 2.0 3.0; 4.0 5.0 6.0], [1.0 2.0 4.0]],
              scales = [[2.0, 3.0, 4.0], [5.0]], groups = [[2, 1, 2], [1]])
    single = (; tables = [reshape([2.0, 1.0], 2, 1)], scales = [[3.0, 5.0]], groups = [[2, 1]])
    native = prepare(jax_scaled_gather; have, want = :total)
    src = jax_source(jax_scaled_gather; have, want = :total, data)
    @test src.text == jax_source(jax_scaled_gather; have, want = :total, data = single).text
    if rk_jax_available()
        for d in (data, single)
            args = (0.25, d.tables, d.scales, d.groups)
            result = rk_jax_evaluate(src, :kernel, args; prepare = :arguments, grad = true)
            @test result.value ≈ native(args...)
            @test result.grad ≈ native(1.0, d.tables, d.scales, d.groups)
        end
        bad = (0.25, data.tables, [[2.0, 3.0, 4.0], [2.0, 4.0]], data.groups)
        @test_throws DimensionMismatch native(bad...)
        @test_throws "DimensionMismatch" rk_jax_evaluate(src, :kernel, bad; prepare = :arguments)
    end
end

# The plan rewrite (`_lane_fuse_gathered_sums`) is the one recognizer: what it
# fuses is read in blocks, whichever spelling the source uses, also when the
# gathered rows have another reader, which then reads them as gathered.
# Rows with a declared type keep the literal gather on every target, since
# their conversion can change what the sum reads.
@kernel function jax_grouped_productline(z::Matrix{Float64}, s::Matrix{Float64}, PHI::Matrix{Float64},
                                         g::Vector{Int}, w::Vector{Float64})
    scaled = z .* s
    rows = scaled[g, :]
    product = PHI .* rows
    value = dropdims(sum(product; dims=2); dims=2)
    total = sum(w .* value)
    return total
end
@kernel function jax_grouped_twice(z::Matrix{Float64}, s::Matrix{Float64}, PHI::Matrix{Float64},
                                   g::Vector{Int}, w::Vector{Float64})
    scaled = z .* s
    rows = scaled[g, :]
    value = vec(sum(PHI .* rows; dims=2))
    total = sum(w .* value) + sum(rows)
    return total
end
@kernel function jax_grouped_typed(z::Matrix{Float64}, s::Matrix{Float64}, PHI::Matrix{Float64},
                                   g::Vector{Int}, w::Vector{Float64})
    scaled = z .* s
    rows::Matrix{Float64} = scaled[g, :]
    value = vec(sum(PHI .* rows; dims=2))
    total = sum(w .* value)
    return total
end

@testset "Every spelling the plan rewrite fuses is read in blocks" begin
    have = (:z, :s, :PHI, :g, :w)
    c = first(grouped_rowdot_cases())
    args = (c.z, c.s, c.PHI, c.g, c.w)
    for (spec, blocked) in ((jax_grouped_productline, true), (jax_grouped_twice, true),
                            (jax_grouped_typed, false))
        src = jax_source(spec; have, want = :total, data = have[2:end])
        @test occursin("_rk_grouped_rowdot(", src.text) == blocked
        # The second reader still reads the gathered rows.
        spec === jax_grouped_twice && @test occursin("scaled[g - 1, :]", src.text)
        rk_jax_available() || continue
        result = rk_jax_evaluate(src, :kernel, args; grad = true, prepare = :arguments)
        native = prepare(spec; have, want = :total)
        @test result.value ≈ native(args...) atol = 1e-12
    end
end

@testset "An index that is not prepared data keeps the literal gather" begin
    have = (:z, :s, :PHI, :g, :w)
    src = jax_source(jax_grouped_rowdot; have, want = :total, data = (:s, :PHI, :w))
    @test !occursin("_rk_grouped_rowdot(", src.text)
end

# `_rk_row_groups` blocks an index whose groups average at least 16 rows (here
# exactly 16), and `_rk_grouped_rowdot` contracts those blocks. Smaller groups
# and an empty index get no layout, so the functions receive no extra arrays,
# and take the literal gather. All agree with the literal product.
const GROUPED_ROWDOT_PATHS = raw"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
out = []
for index in (np.repeat([3, 1, 2], [20, 16, 12]), np.array([3, 1, 2, 2, 1]), np.zeros(0, dtype=np.int64)):
    layout = _rk_row_groups(index)
    a = rng.standard_normal((len(index), 4))
    table = rng.standard_normal((3, 4))
    f = lambda t: _rk_grouped_rowdot(jnp.asarray(a), t, jnp.asarray(index), layout)
    blocked = "dot_general" in str(jax.make_jaxpr(f)(table))
    literal = np.sum(a * table[index - 1, :], axis=1)
    out.append((len(jax.tree_util.tree_leaves(layout)), blocked,
                bool(np.allclose(f(table), literal, rtol=0, atol=1e-12))))
print(out)
"""

@testset "Only groups averaging 16 rows or more are read in blocks" begin
    if rk_jax_available()
        script = ReactiveKernelsJAX._JAX_ROW_GROUPS * ReactiveKernelsJAX._JAX_GROUPED_ROWDOT *
                 GROUPED_ROWDOT_PATHS
        @test strip(read(`$RK_JAX_PYTHON -c $script`, String)) ==
              "[(3, True, True), (0, False, True), (0, False, True)]"
    else
        @test_skip "needs RK_JAX_PYTHON"
    end
end
