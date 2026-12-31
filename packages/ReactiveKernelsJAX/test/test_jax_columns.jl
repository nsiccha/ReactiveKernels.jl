using ReactiveKernels, Test, Enzyme

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# Column assembly (snag jax-reduce-hcat-c647a1a8): an ordinary helper turns a
# vector of columns, such as a plate's per-cell vectors, into Julia's matrix.
jax_columns_matrix(columns) = reduce(hcat, columns)
jax_columns_weighted(columns, W) = sum(jax_columns_matrix(columns) .* W)

@kernel jax_columns_assembled(columns::Vector{Vector{Float64}}) = begin
    result = jax_columns_matrix(columns)
    return result
end
@kernel jax_columns_total(columns::Vector{Vector{Float64}}, W::Matrix{Float64}) = begin
    matrix = jax_columns_matrix(columns)
    total = sum(matrix .* W)
    return total
end
# Plate cells become the columns; a row gather reads the matrix afterwards.
@kernel jax_columns_cells(a::Float64, xs::Vector{Vector{Float64}}, idx::Vector{Int},
                          W::Matrix{Float64}) = begin
    cells = plate(xs) do x
        a .* x .+ 1.0
    end
    matrix = jax_columns_matrix(cells)
    expanded = matrix[idx, :]
    total = sum(expanded .* W)
    return total
end
# Matrix cells contribute their columns in turn.
@kernel jax_columns_blocks(s::Vector{Float64}) = begin
    cells = plate(s) do v
        hcat([v, 3.0 * v], [2.0 * v, v^2])
    end
    matrix = jax_columns_matrix(cells)
    return matrix
end
@kernel jax_columns_blocks_total(s::Vector{Float64}, W::Matrix{Float64}) = begin
    cells = plate(s) do v
        hcat([v, 3.0 * v], [2.0 * v, v^2])
    end
    matrix = jax_columns_matrix(cells)
    total = sum(matrix .* W)
    return total
end
# Data-only assembly runs in host `prepare_data`.
@kernel jax_columns_prepared(a::Float64, columns::Vector{Vector{Float64}}) = begin
    matrix = jax_columns_matrix(columns)
    total = a * sum(matrix .* matrix) + matrix[2, 1]
    return total
end
# The same reducer value reaches `reduce(vcat, ·)` from inside a helper.
jax_columns_flat(cells) = reduce(vcat, cells)
@kernel jax_columns_flat_total(R::Vector{Vector{Float64}}, a::Float64) = begin
    scaled = plate(R) do r
        a .* r
    end
    flat = jax_columns_flat(scaled)
    total = sum(abs2, flat)
    return total
end
@kernel jax_columns_numbers(x::Vector{Float64}) = begin
    result = jax_columns_matrix(x)
    return result
end
# A prepared vector of tuples crosses as the tuple of its columns, here from the
# host comprehension's list of rows; each plate cell reads its entry by the
# traced cell index (snag jax-source-ragge-979061c7).
@kernel jax_columns_cell_pairs(a::Float64, R::Vector{Vector{Float64}}) = begin
    pairs = [(sum(r), Float64(length(r))) for r in R]
    cells = plate(eachindex(R), Ref(pairs)) do i, ps
        a * ps[i][1] + ps[i][2]
    end
    total = sum(cells)
    return total
end

@testset "jax_source: reduce(hcat, columns)" begin
    columns = [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    saved = deepcopy(columns)
    @test jax_columns_matrix(columns) == [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test prepare(jax_columns_assembled)(columns) == [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test isequal(columns, saved)
    @test_throws DimensionMismatch jax_columns_matrix([[1.0, 2.0], [3.0]])

    assembled = jax_source(jax_columns_assembled; have = (:columns,), want = :result)
    @test occursin("jnp.transpose(", string(assembled))
    @test occursin("each must fill the padded width", string(assembled))
    @test !occursin("IndexStyle", string(assembled))
    blocks = jax_source(jax_columns_blocks; have = (:s,), want = :matrix)
    @test occursin("(1, 0, 2)", string(blocks))
    numbers = try
        jax_source(jax_columns_numbers; have = (:x,), want = :result)
        nothing
    catch e
        e
    end
    @test numbers isa JAXEmissionError
    @test occursin("permutedims", sprint(showerror, numbers))

    # Native ordinary Reverse is the derivative reference.
    W = [0.5 -1.0; 2.0 0.25; -0.75 1.5]
    dcolumns = [zeros(3), zeros(3)]
    Enzyme.autodiff(Enzyme.Reverse, jax_columns_weighted, Enzyme.Active,
                    Enzyme.Duplicated(deepcopy(columns), dcolumns), Enzyme.Const(W))
    @test dcolumns == [W[:, 1], W[:, 2]]

    if !rk_jax_available()
        @test_skip false
    else
        # Julia's orientation: column k of the matrix is columns[k].
        for cols in (columns, [[0.5], [1.5], [2.5]], [[1.0, 2.0, 3.0, 4.0]])
            r = rk_jax_evaluate(assembled, :kernel, (cols,))
            @test r.value == collect(eachrow(jax_columns_matrix(cols)))
        end

        total = jax_source(jax_columns_total; have = (:columns, :W), want = :total)
        r = rk_jax_evaluate(total, :kernel, (columns, W); grad = true)
        @test r.value ≈ prepare(jax_columns_total)(columns, W)
        @test r.grad ≈ dcolumns

        cells = jax_source(jax_columns_cells; have = (:a, :xs, :idx, :W), want = :total)
        xs = [[0.2, -0.4, 0.9], [1.1, 0.3, -0.6]]
        idx = [1, 1, 2, 3, 3, 2]
        Wc = reshape(collect(range(-1.0, 1.0; length = 12)), 6, 2)
        for a in (0.3, -1.2)
            r = rk_jax_evaluate(cells, :kernel, (a, xs, idx, Wc); grad = true)
            @test r.value ≈ prepare(jax_columns_cells)(a, xs, idx, Wc) rtol = 1e-12
            @test r.grad ≈ sum(reduce(hcat, xs)[idx, :] .* Wc) rtol = 1e-12
        end

        s = [0.4, -1.3, 2.0]
        r = rk_jax_evaluate(blocks, :kernel, (s,))
        @test r.value ≈ collect(eachrow(prepare(jax_columns_blocks)(s)))
        @test size(prepare(jax_columns_blocks)(s)) == (2, 6)
        Wb = reshape(collect(range(-2.0, 2.0; length = 12)), 2, 6)
        blocks_total = jax_source(jax_columns_blocks_total; have = (:s, :W), want = :total)
        r = rk_jax_evaluate(blocks_total, :kernel, (s, Wb); grad = true)
        @test r.value ≈ prepare(jax_columns_blocks_total)(s, Wb)
        ds = zeros(length(s))
        Enzyme.autodiff(Enzyme.Reverse,
                        (s, W) -> sum(reduce(hcat, [hcat([v, 3.0 * v], [2.0 * v, v^2]) for v in s]) .* W),
                        Enzyme.Active, Enzyme.Duplicated(copy(s), ds), Enzyme.Const(Wb))
        @test r.grad ≈ ds

        # No columns: Julia's reduce over an empty collection raises, and the
        # module raises while JAX traces it.
        @test_throws MethodError prepare(jax_columns_blocks)(Float64[])
        err = try
            rk_jax_evaluate(blocks, :kernel, (Float64[],))
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("reducing over an empty collection", sprint(showerror, err))

        prep = jax_source(jax_columns_prepared; have = (:a, :columns), want = :total,
                          data = (columns = columns,))
        @test occursin("np.column_stack(", string(prep))
        for cols in (columns, [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
            r = rk_jax_evaluate(prep, :kernel, (0.7, cols); grad = true, prepare = true)
            @test r.value ≈ prepare(jax_columns_prepared)(0.7, cols)
            @test r.grad ≈ sum(abs2, jax_columns_matrix(cols))
        end

        R = [[0.5, 1.0], [2.0], [0.1, 0.2, 0.3]]
        flat = jax_source(jax_columns_flat_total; have = (:a, :R), want = :total, data = (; R))
        @test occursin("jnp.nonzero(", string(flat))
        r = rk_jax_evaluate(flat, :kernel, (0.7, R); grad = true, prepare = true)
        @test r.value ≈ prepare(jax_columns_flat_total)(R, 0.7) rtol = 1e-12
        @test r.grad ≈ 2 * 0.7 * sum(abs2, reduce(vcat, R)) rtol = 1e-10

        # Columns of different lengths are Julia's DimensionMismatch: the module
        # raises when it runs on them, on the device and on the host.
        for (source, args, preparation) in ((assembled, ([[1.0, 2.0], [3.0]],), false),
                                            (prep, (0.7, [[1.0, 2.0], [3.0]]), true))
            err = try
                rk_jax_evaluate(source, :kernel, args; prepare = preparation)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin(preparation === false ?
                           "reduce(hcat, columns): the columns differ in length" :
                           "ValueError", sprint(showerror, err))
        end
    end
end

# The inner plate shares one width across all rows of a group. The number
# of rows can differ between groups, independently of that width.
@kernel jax_nested_stack(a::Float64, xs::Vector{Vector{Float64}}, ys::Vector{Vector{Float64}}) = begin
    scores = plate(xs, ys) do x, y
        rows = plate(x) do xi
            row = plate(1:length(y)) do j
                a * xi + y[j]
            end
            row
        end
        matrix = stack(rows; dims = 1)
        size(matrix, 1) + sum(matrix)
    end
    total = sum(scores)
end

# A group from a nested input carries a vector of row lengths, including
# zeroes for absent rows. Only the active rows participate in the check.
@kernel jax_nested_columns(a::Float64, groups::Vector{Vector{Vector{Float64}}}) = begin
    scores = plate(groups) do rows
        if isempty(rows)
            0.0
        else
            matrix = stack(rows; dims = 2)
            columns = reduce(hcat, rows)
            a * sum(matrix) + size(columns, 2) + sum(columns)
        end
    end
    total = sum(scores)
end

# The zero-row arm carries the column count. The stack carries the row
# count, which must survive both the branch and the matrix product.
@kernel jax_nested_design(a::Float64, groups::Vector{Vector{Vector{Float64}}},
                          weights::Vector{Vector{Float64}}) = begin
    scores = plate(groups, weights) do rows, w
        matrix = isempty(rows) ? zeros(0, length(w)) : stack(rows; dims = 1)
        values = matrix * (a .* w)
        length(values) + sum(values)
    end
    total = sum(scores)
end

@testset "jax_source: stack rows inside a plate" begin
    xs = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    ys = [[0.5], [-1.0]]
    have = (:a, :xs, :ys)
    native = prepare(jax_nested_stack; have, want = :total)
    stacked = jax_source(jax_nested_stack; have, want = :total, data = (; xs, ys))
    groups = [[[1.0, 2.0], [3.0, 4.0]], [[8.0, -3.0]], Vector{Float64}[]]
    columns = jax_source(jax_nested_columns; have = (:a, :groups), want = :total, data = (; groups))
    weights = [[3.0, -4.0], [1.0, 2.0], [4.0, 2.0]]
    design = jax_source(jax_nested_design; have = (:a, :groups, :weights), want = :total,
                        data = (; groups, weights))
    @test occursin("jax.vmap(", model_code(stacked))
    if !rk_jax_available()
        @test_skip false
    else
        a = 0.25
        # The last two give the groups rows of different lengths: each group
        # stacks its own width, shorter than the longest row of the plate.
        for (x, y) in ((xs, ys), (xs[1:1], [[-1.0, 0.5]]), ([xs[1], [4.0]], ys),
                       (xs, [[0.5], [-1.0, 2.0]]), ([xs[1], [4.0]], [[0.5, 1.5, 2.5], [-1.0]]))
            result = rk_jax_evaluate(stacked, :kernel, (a, x, y); prepare = :arguments, grad = true)
            @test result.value ≈ native(a, x, y)
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                                         Enzyme.Active(a), Enzyme.Const(x), Enzyme.Const(y))[1][1]
            @test result.grad ≈ derivative
        end
        assembled = prepare(jax_nested_columns; have = (:a, :groups), want = :total)
        wide = [groups[1], [[8.0, -3.0, 1.0]], groups[3]]
        for g in (groups, wide)
            result = rk_jax_evaluate(columns, :kernel, (a, g); prepare = :arguments, grad = true)
            @test result.value ≈ assembled(a, g)
            derivative = Enzyme.autodiff(Enzyme.Reverse, assembled, Enzyme.Active,
                                         Enzyme.Active(a), Enzyme.Const(g))[1][1]
            @test result.grad ≈ derivative
        end

        model = prepare(jax_nested_design; have = (:a, :groups, :weights), want = :total)
        for (g, w) in ((groups, weights), (groups[3:3], weights[3:3]),
                       (groups, [weights[1], weights[2], [1.0]]),
                       (wide, [weights[1], [1.0, 2.0, 5.0], weights[3]]),
                       ([[[1.0, 2.0, 3.0, 4.0]], wide[2]], [[1.0, 0.0, -1.0, 2.0], [1.0, 2.0, 5.0]]))
            result = rk_jax_evaluate(design, :kernel, (a, g, w); prepare = :arguments, grad = true)
            @test result.value ≈ model(a, g, w)
            @test result.grad ≈ sum((sum(row .* wi) for (group, wi) in zip(g, w) for row in group);
                                    init = 0.0)
        end

        # Julia requires equal lengths within a stack. Here the short row
        # belongs to the group, unlike the zero-length padding above.
        uneven = [[[1.0, 2.0], [3.0]]]
        @test_throws DimensionMismatch stack(only(uneven); dims = 2)
        @test_throws "stack: the vectors differ in length" begin
            rk_jax_evaluate(columns, :kernel, (a, uneven); prepare = true, jit = false)
        end
        # Also when another group is wider than both of its rows.
        @test_throws "stack: the vectors differ in length" begin
            rk_jax_evaluate(columns, :kernel, (a, [only(uneven), [[1.0, 2.0, 3.0]]]);
                            prepare = true, jit = false)
        end
        @test_throws "empty collection" begin
            rk_jax_evaluate(stacked, :kernel, (a, [Float64[], xs[2]], ys); prepare = true, jit = false)
        end
        @test_throws "matrix multiplication: incompatible dimensions" begin
            rk_jax_evaluate(design, :kernel, (a, groups, [[1.0], weights[2], weights[3]]);
                            prepare = true, jit = false)
        end
    end
end

# A sine basis per cell, with `k` functions at the cell's points. Each cell
# stacks rows of its own length `k`, which differs between cells (snag
# plate-stack-padd-e2535de5). The frequency rows have one entry in every cell.
@kernel jax_cell_basis(s::Float64, times::Vector{Vector{Float64}}, ks::Vector{Int},
                       zs::Vector{Vector{Float64}}) = begin
    half = 2.5
    totals = plate(times, ks, zs) do t, k, z
        frequencies = plate(1:k) do b
            row = plate(1:1) do j
                (b * pi / (2 * half))^2
            end
            row
        end
        omega2 = stack(frequencies; dims = 1)
        rows = plate(1:length(t)) do i
            values = plate(1:k) do b
                sin(sqrt(omega2[b, 1]) * (t[i] + half)) / sqrt(half)
            end
            values
        end
        basis = isempty(rows) ? zeros(0, k) : stack(rows; dims = 1)
        fitted = basis * (s .* z)
        sum(fitted .^ 2) + size(basis, 2)
    end
    total = sum(totals)
end

@testset "jax_source: stacks whose width differs between cells" begin
    have = (:s, :times, :ks, :zs)
    cells(n) = [(collect(range(-2.0 + 0.1 * r, 2.0; length = 3 + 2 * r)), 1 + (r + 2) % 5,
                 [0.3 * sin(r + b) for b in 1:(1 + (r + 2) % 5)]) for r in 1:n]
    data(cs) = (; times = first.(cs), ks = getindex.(cs, 2), zs = last.(cs))
    small = data(cells(2))
    src = jax_source(jax_cell_basis; have, want = :total, data = small)
    # The module reads every size from the prepared data.
    @test string(src) == string(jax_source(jax_cell_basis; have, want = :total, data = data(cells(9))))
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_cell_basis; have, want = :total)
        empty_cell = (; times = [Float64[], small.times[2]], ks = [3, small.ks[2]],
                        zs = [[0.1, 0.2, 0.3], small.zs[2]])
        for d in (small, data(cells(4)), empty_cell)
            @test length(unique(d.ks)) > 1
            args = (0.7, values(d)...)
            result = rk_jax_evaluate(src, :kernel, args; prepare = :arguments, grad = true)
            @test result.value ≈ native(args...)
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active, Enzyme.Active(0.7),
                                         map(Enzyme.Const, values(d))...)[1][1]
            @test result.grad ≈ derivative
        end
        # More cells, points and basis functions trace the same program.
        mktempdir() do dir
            write(joinpath(dir, "basis.py"), src)
            driver = joinpath(dir, "trace.py")
            write(driver, raw"""
import jax
import numpy as np
import basis

def count(jaxpr):
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    equations = len(jaxpr.eqns)
    for eq in jaxpr.eqns:
        for value in eq.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    equations += count(child)
    return equations

counts = []
for n, longest in [(2, 3), (11, 17)]:
    ks = [1 + r % longest for r in range(n)]
    times = [np.linspace(-2.0, 2.0, 3 + 2 * r) for r in range(n)]
    zs = [np.linspace(-1.0, 1.0, k) for k in ks]
    data = basis.prepare_data(times=times, ks=ks, zs=zs)
    counts.append(count(jax.make_jaxpr(jax.value_and_grad(basis.kernel))(0.7, **data)))
print("value and gradient equation counts", counts)
assert counts[0] > 0 and counts[0] == counts[1], counts
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    end
end

@testset "jax_source: a cell indexes a prepared vector of tuples" begin
    R = [[0.5, 1.0], [2.0], [0.1, 0.2, 0.3]]
    src = jax_source(jax_columns_cell_pairs; have = (:a, :R), want = :total, data = (; R))
    # `prepare_data` returns the columns; the functions convert each one.
    @test occursin("\"pairs\": _rk_columns_np(", src.text)
    @test occursin("pairs = _rk_columns(pairs, (None, None, ))", src.text)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_columns_cell_pairs)
        for data in (R, [[1.5, -0.5, 2.0], Float64[], [0.25]])
            # `prepare = true` closes the host NumPy prepared data over.
            for preparation in (true, :arguments)
                r = rk_jax_evaluate(src, :kernel, (0.7, data); grad = true, prepare = preparation)
                @test r.value ≈ native(0.7, data) rtol = 1e-12
                @test r.grad ≈ sum(sum, data) rtol = 1e-12
            end
        end
    end
end

# A prepared vector of records whose fields are vectors of a different length
# in each record, as a model's per-subject design: a data-only plate computes
# them in `prepare_data`, and a later plate maps them with the parameters.
# Each vector field crosses padded with its own lengths.
@traceable function jax_columns_design(times, kinds)
    early = times[kinds .== 1]
    late = times[kinds .== 2]
    (; early, late, count = length(early), steps = diff(vcat(0.0, late)))
end
@kernel jax_columns_records(a::Float64, times::Vector{Vector{Float64}},
                            kinds::Vector{Vector{Int}}) = begin
    designs = plate(times, kinds) do t, k
        jax_columns_design(t, k)
    end
    cells = plate(designs, Ref(a)) do d, a
        sum(exp.(-a .* d.early)) + d.count * a + sum(a .* d.steps .^ 2) + length(d.late)
    end
    total = sum(cells)
    return total
end
function jax_columns_records_native(a, times, kinds)
    total = 0.0
    for (t, k) in zip(times, kinds)
        d = jax_columns_design(t, k)
        total += sum(exp.(-a .* d.early)) + d.count * a + sum(a .* d.steps .^ 2) + length(d.late)
    end
    total
end

@testset "jax_source: prepared records whose vector fields differ in length" begin
    times = [[0.5, 1.0, 1.5, 3.0], [2.0], [0.1, 0.2, 0.3, 0.7, 0.9], Float64[]]
    kinds = [[1, 2, 2, 1], [2], [1, 1, 2, 1, 2], Int[]]
    have = (:a, :times, :kinds)
    src = jax_source(jax_columns_records; have, want = :total, data = (; times, kinds))
    # `prepare_data` pads each vector field and returns their lengths.
    @test occursin("_rk_record_columns_np(", src.text)
    @test occursin("\"designs_lengths\"", src.text)
    native = prepare(jax_columns_records; have, want = :total)
    datasets = ((times, kinds), ([[1.0, 2.0, 3.0]], [[2, 2, 2]]), ([[4.0]], [[1]]),
                (Vector{Float64}[], Vector{Int}[]),
                ([collect(0.1:0.1:4.0), [0.3]], [repeat([1, 2], 20), [2]]))
    for data in datasets
        # Row counts and field lengths are data: they never specialize the source.
        @test src.text == jax_source(jax_columns_records; have, want = :total,
                                     data = (; times = data[1], kinds = data[2])).text
        value = native(0.7, data...)
        @test value ≈ jax_columns_records_native(0.7, data...)
        derivative = Enzyme.autodiff(Enzyme.Reverse, jax_columns_records_native, Enzyme.Active,
            Enzyme.Active(0.7), map(Enzyme.Const, data)...)[1][1]
        if rk_jax_available()
            for preparation in (true, :arguments)
                r = rk_jax_evaluate(src, :kernel, (0.7, data...); grad = true, prepare = preparation)
                @test r.value ≈ value rtol = 1e-12 atol = 1e-12
                @test r.grad ≈ derivative rtol = 1e-12 atol = 1e-12
            end
        else
            @test_skip false
        end
    end
end

# A cell's stack is packed because another cell's vectors can be longer. An
# operation without a packed lowering reads the matrix in its stored layout,
# which needs every cell's vectors to fill the stored width, as before 0.2.2.
# With equal widths each translates as it did then.
@kernel jax_stacked_storage_ops(a::Float64, xs::Vector{Vector{Float64}}, ks::Vector{Int}) = begin
    parts = plate(xs, ks) do x, k
        rows = plate(1:length(x)) do i
            row = plate(1:k) do b
                a * x[i] + b
            end
            row
        end
        M = stack(rows; dims = 1)
        scaled = 2.0 .* M
        row_sums = sum(scaled; dims = 2)
        repeated = M[:, [1, 1]]
        back = transpose(M) * fill(1.0, length(x))
        captured = plate(1:k) do b
            sum(M[:, [b, b]])
        end
        sum(row_sums) + sum(repeated) + sum(back) + sum(captured) + sum(scaled * fill(1.0, k))
    end
    total = sum(parts)
end
@kernel jax_stacked_storage_boundaries(a::Float64, xs::Vector{Vector{Float64}}, ks::Vector{Int}) = begin
    mats = plate(xs, ks) do x, k
        rows = plate(1:length(x)) do i
            row = plate(1:k) do b
                a * x[i] + b
            end
            row
        end
        length(x) > 2 ? stack(rows; dims = 1) : 2.0 .* stack(rows; dims = 1)
    end
    first_cell = mats[1]
    second_cell = mats[2]
    column_sums = sum(second_cell; dims = 1)
    total = sum(first_cell) + sum(column_sums)
end

@testset "jax_source: other operations read a stacked cell matrix's storage" begin
    have = (:a, :xs, :ks)
    xs = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    if !rk_jax_available()
        @test_skip false
    else
        for k in (jax_stacked_storage_ops, jax_stacked_storage_boundaries)
            src = jax_source(k; have, want = :total, data = (; xs, ks = [2, 2]))
            @test occursin("_rk_stacked_storage(", src.text)
            native = prepare(k; have, want = :total)
            result = rk_jax_evaluate(src, :kernel, (0.5, xs, [2, 2]); prepare = :arguments, grad = true)
            @test result.value ≈ native(0.5, xs, [2, 2])
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active, Enzyme.Active(0.5),
                                         Enzyme.Const(xs), Enzyme.Const([2, 2]))[1][1]
            @test result.grad ≈ derivative
            @test_throws "needs each to fill the padded width" begin
                rk_jax_evaluate(src, :kernel, (0.5, xs, [2, 3]); prepare = true, jit = false)
            end
        end
    end
end
