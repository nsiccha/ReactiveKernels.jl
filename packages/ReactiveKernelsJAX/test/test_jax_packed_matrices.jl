module JAXPackedMatrixTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")
const RK = ReactiveKernels

# The same reshape is available to an extension that owns the block read.
read_block(block, shape) = reshape(block, shape)
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context, ::typeof(read_block),
                               args::Vector{ReactiveKernelsJAX.Operand})
    ReactiveKernelsJAX.translate_call(ctx, reshape, args)
end
double_entries(M) = 2 .* M
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context, ::typeof(double_entries),
                               args::Vector{ReactiveKernelsJAX.Operand})
    ReactiveKernelsJAX.elementwise_result(double_entries, args, "2 * (" * only(args).code * ")")
end

# One shape per block. Read it again in a separate plate, including an
# order-sensitive entry: M[1,2] is at offset size(M,1), even for short rows.
@traceable function matrix_score(M)
    first_second = length(M) > 0 && size(M, 2) > 1 ? M[1, 2] : 0.0
    last_entry = length(M) > 0 ? M[end] : 0.0
    sum(exp.(M)) + first_second + last_entry + size(M, 1) + 10 * size(M, 2) + length(M)
end
@kernel packed_cells(a::Float64, blocks::Vector{Vector{Float64}},
                     shapes::Vector{Tuple{Int,Int}}) = begin
    matrices = plate(blocks, shapes) do block, shape
        reshape(a .* block, shape)
    end
    scores = plate(matrices) do M
        matrix_score(M)
    end
    total = sum(scores)
    return total
end

@kernel packed_pair(a::Float64, blocks::Vector{Vector{Float64}},
                    shapes::Vector{Tuple{Int,Int}}) = begin
    scores = plate(blocks, shapes) do block, shape
        M = reshape(a .* block, shape[1], shape[2])
        A = read_block(block, shape)
        sum(abs2, M .- A) + sum(vec(M))
    end
    total = sum(scores)
    return total
end

@kernel second_column(a::Float64, blocks::Vector{Vector{Float64}},
                      shapes::Vector{Tuple{Int,Int}}) = begin
    scores = plate(blocks, shapes) do block, shape
        M = reshape(a .* block, shape)
        sum(M[:, 2])
    end
    total = sum(scores)
    return total
end

# Read a runtime column after crossing a plate boundary. A zero skips the
# read, including for a matrix with no columns.
@kernel selected_columns(a::Float64, blocks::Vector{Vector{Float64}},
                         shapes::Vector{Tuple{Int,Int}}, indices::Vector{Int},
                         columns::Vector{Int}) = begin
    matrices = plate(blocks, shapes) do block, shape
        read_block(a .* block, shape)
    end
    scores = plate(indices, columns) do i, j
        M = matrices[i]
        j == 0 ? 0.0 : sum(abs2, view(M, :, j)) + length(M[:, end])
    end
    total = sum(scores)
    return total
end

# Square cells have one logical length shared by two physical axes.
# Passing them to a second plate must preserve that distinction too.
@kernel square_cells(a::Float64, blocks::Vector{Vector{Float64}}) = begin
    matrices = plate(blocks) do block
        (a .* block) .* block'
    end
    scores = plate(matrices) do M
        sum(M) + size(M, 2) + length(M)
    end
    total = sum(scores)
    return total
end

@kernel selected_cells(a::Float64, blocks::Vector{Vector{Float64}},
                       shapes::Vector{Tuple{Int,Int}}, indices::Vector{Int}) = begin
    matrices = plate(blocks, shapes) do block, shape
        read_block(a .* block, shape)
    end
    scores = plate(indices) do i
        M = double_entries(matrices[i])
        sum(M) + size(M, 2)
    end
    total = sum(scores)
    return total
end

@kernel raw_total(a::Float64, matrices::Vector{Matrix{Float64}}) = begin
    scores = plate(matrices) do M
        a * sum(M)
    end
    total = sum(scores)
    return total
end

# The functions multiply each entry, so they take the entries (`sum(M)` alone is prepared).
@kernel raw_scaled(a::Float64, matrices::Vector{Matrix{Float64}}) = begin
    scores = plate(matrices) do M
        sum(a .* M)
    end
    total = sum(scores)
    return total
end

@kernel raw_score(a::Float64, matrices::Vector{Matrix{Float64}}) = begin
    scores = plate(matrices) do M
        a * matrix_score(M)
    end
    total = sum(scores)
    return total
end

# Check both singleton axes, and make the result sensitive to the order of
# the sums, not just the grand total. A zero-width matrix still has row sums.
@kernel axis_sums(a::Float64, matrices::Vector{Matrix{Float64}}) = begin
    scores = plate(matrices) do M
        rows = sum(a .* M; dims = 2)
        cols = sum(a .* M; dims = 1)
        first_row = isempty(rows) ? 0.0 : rows[1, 1]
        last_col = isempty(cols) ? 0.0 : cols[1, end]
        sum(abs2, vec(rows)) + 2 * sum(abs2, vec(cols)) + first_row + last_col +
            size(rows, 1) + 10 * size(rows, 2) + 100 * size(cols, 1) + 1000 * size(cols, 2)
    end
    total = sum(scores)
end

# Read the packed matrix in a second plate, where the original storage
# bounds are no longer available. Only the valid sums enter the broadcast.
@kernel member_sums(rho::Float64, blocks::Vector{Vector{Float64}},
                    shapes::Vector{Tuple{Int,Int}}) = begin
    matrices = plate(blocks, shapes) do block, shape
        reshape(rho .* block, shape)
    end
    scores = plate(matrices) do omega2
        exponent = rho^2 .* vec(sum(omega2; dims = 2))
        sum(exp.(-exponent)) + length(exponent)
    end
    total = sum(scores)
end

@kernel matrix_at(i::Int, matrices::Vector{Matrix{Float64}}) = begin
    chosen = matrices[i]
    return chosen
end

@testset "jax_source: packed matrix results" begin
    blocks = [[1., 2., 3.], [4., 5., 6., 7.], Float64[], Float64[], Float64[]]
    shapes = [(3, 1), (2, 2), (0, 2), (3, 0), (0, 0)]
    have = (:a, :blocks, :shapes)
    functions = (direct = :matrices, pair = (:matrices, :a),
                 named = (inner = (matrices = :matrices, matrices_lengths = :a),))
    native = prepare(packed_cells; have, want = :matrices)
    expected = native(2., blocks, shapes)
    for plate_layout in (:padded, :groups, :chains)
        src = jax_source(packed_cells; have, functions, data = (; blocks, shapes), plate_layout)
        more = (; blocks = repeat(blocks, 8), shapes = repeat(shapes, 8))
        @test src.text == jax_source(packed_cells; have, functions, data = more, plate_layout).text
        @test occursin(r"def direct\(.*\) -> tuple:", src.text)
        direct = only(f for f in src.functions if f.name == "direct")
        @test last(only(direct.outputs)) == Vector{Matrix{Float64}}
        raw = jax_source(matrix_at; have = (:i, :matrices), want = (:matrices, :chosen),
                         data = (:matrices,), plate_layout)
        rk_jax_available() || (@test_skip false; continue)
        mktempdir() do dir
            write(joinpath(dir, "draw.py"), src)
            write(joinpath(dir, "select_matrix.py"), raw)
            driver = joinpath(dir, "results.py")
            write(driver, """
import jax
import jax.numpy as jnp
import numpy as np
import draw, select_matrix

def check(result, matrices):
    values, shapes = result
    assert isinstance(values, jax.Array) and values.dtype == np.float64
    assert isinstance(shapes, jax.Array) and np.issubdtype(shapes.dtype, np.integer)
    assert values.ndim == 2 and values.shape[0] == len(matrices)
    assert shapes.shape == (len(matrices), 2)
    for row, shape, reference in zip(values, shapes, matrices):
        np.testing.assert_array_equal(shape, reference.shape)
        actual = np.asarray(row[:reference.size]).reshape(reference.shape, order="F")
        np.testing.assert_array_equal(actual, reference)

expected = $(_rk_py_input(expected))
data = draw.prepare_data(blocks=$(_rk_py_input(blocks)), shapes=$(_rk_py_input(shapes)))
check(draw.direct(2., **data), expected)
if hasattr(draw, "GROUPED_PLATES"):
    grouped = draw.prepare_plate_layout(data, groups=2)
    check(jax.jit(draw.direct)(2., **grouped), expected)
matrices, a = jax.jit(draw.pair)(2., **data)
check(matrices, expected)
assert a == 2.
inner = jax.jit(draw.named)(2., **data)["inner"]
check(inner["matrices"], expected)
assert inner["matrices_lengths"] == 2.
batched = jax.jit(jax.vmap(lambda a: draw.direct(a, **data)))(jnp.array([2., -2.]))
check(tuple(x[1] for x in batched), [-m for m in expected])

def loss(a):
    values, shapes = draw.direct(a, **data)
    valid = jnp.arange(values.shape[1]) < jnp.prod(shapes, axis=1)[:, None]
    return jnp.where(valid, values, 0.).sum()

np.testing.assert_allclose(jax.jit(jax.value_and_grad(loss))(2.), (56., 28.))
direct = jax.jit(draw.direct)
for ms in ([m.T for m in expected], [np.array([[3., 1., 2.]])], expected[2:], []):
    changed = draw.prepare_data(blocks=[m.ravel(order="F") for m in ms],
                                shapes=[m.shape for m in ms])
    check(direct(1., **changed), ms)

raw = select_matrix.prepare_data(matrices=expected)
for i in (0, 1, 2, 3):
    all_matrices, (values, shape) = jax.jit(select_matrix.kernel)(i + 1, **raw)
    check(all_matrices, expected)
    check((values[None, :], shape[None, :]), [expected[i]])
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    end
    if rk_jax_available()
        src = jax_source(packed_cells; have, want = :matrices, data = (:blocks, :shapes))
        @test_throws "DimensionMismatch" rk_jax_evaluate(src, :kernel,
            (2., blocks[1:2], [(2, 2), (2, 2)]); prepare = :arguments)
    end
end

@testset "jax_source: sums by row and column of packed matrices" begin
    mixed = [[1.0 2.0 3.0; 4.0 5.0 6.0], [1.0 -3.0; 2.0 0.0; 7.0 -1.0],
             fill(2.0, 1, 1), zeros(0, 2), zeros(3, 0), zeros(0, 0)]
    a = 0.5
    for plate_layout in (:padded, :chains)
        have = (:a, :matrices)
        src = jax_source(axis_sums; have, want = :total, data = (; matrices = mixed), plate_layout)
        @test occursin("_rk_packed_sum(", src.text)
        @test src.text == jax_source(axis_sums; have, want = :total, plate_layout,
                                    data = (; matrices = [ones(7, 1), ones(1, 9)])).text
        rk_jax_available() || (@test_skip false; continue)
        native = prepare(axis_sums; have, want = :total)
        for ms in (mixed, [zeros(7, 0), zeros(0, 5)], Matrix{Float64}[])
            r = rk_jax_evaluate(src, :kernel, (a, ms); grad = :joint, prepare = :arguments)
            @test r.value ≈ native(a, ms)
            @test r.joint_value ≈ r.value
            derivative = sum(ms; init = 0.0) do M
                rows, cols = vec(sum(M; dims = 2)), vec(sum(M; dims = 1))
                2a * (sum(abs2, rows) + 2 * sum(abs2, cols)) +
                    (isempty(rows) ? 0.0 : first(rows)) + (isempty(cols) ? 0.0 : last(cols))
            end
            @test r.grad ≈ derivative
        end

        have = (:rho, :blocks, :shapes)
        data = (; blocks = vec.(mixed), shapes = size.(mixed))
        src = jax_source(member_sums; have, want = :total, data, plate_layout)
        r = rk_jax_evaluate(src, :kernel, (a, values(data)...); grad = :joint, prepare = :arguments)
        @test r.value ≈ prepare(member_sums; have, want = :total)(a, values(data)...)
        @test r.joint_value ≈ r.value
        derivative = sum(mixed) do M
            rows = vec(sum(M; dims = 2))
            sum(-3a^2 .* rows .* exp.(-a^3 .* rows))
        end
        @test r.grad ≈ derivative
    end
end

@testset "jax_source: prepare raw matrix lists with independent axes" begin
    matrices = [[1. 2.; 3. 4.], [5. 6. 7.]]
    have = (:a, :matrices)
    src = jax_source(raw_total; have, want=:total, data=(; matrices))
    @test string(src) == string(jax_source(raw_total; have, want=:total,
                                          data=(; matrices=Matrix{Float64}[])))
    if rk_jax_available()
        r = rk_jax_evaluate(src, :kernel, (0.5, matrices); grad=:joint, prepare=:arguments)
        @test r.value == r.joint_value == 14
        @test r.grad == 28
        score = jax_source(raw_score; have, want=:total, data=(:matrices,))
        native = prepare(raw_score; have, want=:total)
        for ms in (matrices, [zeros(0, 3), matrices[2]], [zeros(0, 5), zeros(7, 0)],
                   Matrix{Float64}[])
            r = rk_jax_evaluate(score, :kernel, (0.5, ms); grad=:joint, prepare=:arguments)
            @test r.value ≈ native(0.5, ms)
            @test r.joint_value ≈ r.value
            @test r.grad ≈ native(1.0, ms)
        end
    else
        @test_skip false
    end
end

@testset "jax_source: independent row and column counts in one plate" begin
    blocks = [[0.1, 0.2, 0.3, 0.4], [-0.3, 0.7, 0.5]]
    shapes = [(2, 2), (1, 3)]
    data = (; blocks, shapes)
    have = (:a, :blocks, :shapes)
    src = jax_source(packed_cells; have, want = :total, data)
    @test occursin("jax.vmap", string(src))
    more = (; blocks = repeat(blocks, 8), shapes = repeat(shapes, 8))
    @test string(src) == string(jax_source(packed_cells; have, want = :total, data = more))
    if rk_jax_available()
        a = 0.7
        pair = jax_source(packed_pair; have, want = :total, data)
        for (spec, module_src) in ((packed_cells, src), (packed_pair, pair))
            native = prepare(spec; have, want = :total)
            for (xs, ds) in ((blocks, shapes),
                    ([blocks; [Float64[], Float64[]]], [(1, 4), (3, 1), (0, 5), (7, 0)]),
                    ([Float64[]], [(0, 0)]))
                result = rk_jax_evaluate(module_src, :kernel, (a, xs, ds);
                                         grad = :joint, prepare = :arguments)
                expected = native(a, xs, ds)
                @test result.value ≈ expected
                @test result.joint_value ≈ expected
                derivative = sum(zip(xs, ds)) do (x, (m, n))
                    spec === packed_cells ?
                        sum(x .* exp.(a .* x)) + (m > 0 && n > 1 ? x[m + 1] : 0.0) +
                            (isempty(x) ? 0.0 : last(x)) :
                        2 * (a - 1) * sum(abs2, x) + sum(x)
                end
                @test result.grad ≈ derivative atol = 1e-12
            end
        end
        # A product equal to the padded width is not enough for the short block.
        bad = try
            rk_jax_evaluate(src, :kernel, (a, blocks, [(2, 2), (2, 2)]); prepare = :arguments)
        catch err
            err
        end
        @test bad isa ErrorException
        @test occursin("DimensionMismatch", sprint(showerror, bad))

        square = jax_source(square_cells; have = (:a, :blocks), want = :total)
        result = rk_jax_evaluate(square, :kernel, (a, blocks); grad = true)
        @test result.value ≈ sum(a * sum(x)^2 + length(x) + length(x)^2 for x in blocks)
        @test result.grad ≈ sum(sum(x)^2 for x in blocks)

        indices = [2, 1, 1]
        selected = jax_source(selected_cells; have = (have..., :indices), want = :total,
                              data = (; blocks, shapes, indices))
        result = rk_jax_evaluate(selected, :kernel, (a, blocks, shapes, indices);
                                 grad = true, prepare = :arguments)
        @test result.value ≈ sum(2 * a * sum(blocks[i]) + shapes[i][2] for i in indices)
        @test result.grad ≈ 2 * sum(sum(blocks[i]) for i in indices)

        # A pair of opposite skinny matrices needs n entries each. Check
        # both physical storage and the size of the differentiated program.
        mktempdir() do dir
            write(joinpath(dir, "raw.py"),
                  jax_source(raw_scaled; have=(:a, :matrices), want=:total, data=(:matrices,),
                             plate_layout=:groups))
            write(joinpath(dir, "packed.py"), src)
            write(joinpath(dir, "draw.py"), jax_source(packed_cells; have, want = :matrices, data))
            write(joinpath(dir, "axis_sums.py"),
                  jax_source(axis_sums; have=(:a, :matrices), want=:total, data=(:matrices,)))
            write(joinpath(dir, "columns.py"), jax_source(second_column; have, want = :total, data))
            driver = joinpath(dir, "structure.py")
            write(driver, raw"""
import jax
import jax.numpy as jnp
import numpy as np
import raw
import axis_sums
import packed
import draw
import columns

for module in (packed, columns):
    empty = module.prepare_data(blocks=[], shapes=[])
    value, derivative = jax.jit(jax.value_and_grad(module.kernel))(0.7, **empty)
    assert value == 0.0 and derivative == 0.0

with np.testing.assert_raises(ValueError):
    raw.prepare_data(matrices=[np.ones(3)])
# Cut each group to its number of entries, preserving both logical axes.
prepared = raw.prepare_data(matrices=[np.ones((2, 2)), np.full((1, 3), 2.)])
grouped = raw.prepare_plate_layout(prepared, groups=2)
np.testing.assert_allclose(jax.jit(jax.value_and_grad(raw.kernel))(0.5, **grouped), (5, 10))

def inspect(jaxpr, width):
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    equations = len(jaxpr.eqns)
    for eq in jaxpr.eqns:
        for out in eq.outvars:
            shape = getattr(out.aval, "shape", ())
            assert shape.count(width) < 2 and width**2 not in shape, shape
        for value in eq.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    equations += inspect(child, width)
    return equations

raw_counts = []
sum_counts = []
for n, pairs in [(17, 1), (53, 8)]:
    data = raw.prepare_data(matrices=[np.ones((1, n)), np.ones((n, 1))] * pairs)
    assert data["matrices"].shape == (2 * pairs, n)
    np.testing.assert_array_equal(data["matrices_lengths"], [(1, n), (n, 1)] * pairs)
    trace = jax.make_jaxpr(jax.value_and_grad(raw.kernel))(0.7, **data)
    raw_counts.append(inspect(trace, n))
    data = axis_sums.prepare_data(matrices=[np.ones((1, n)), np.ones((n, 1))] * pairs)
    trace = jax.make_jaxpr(jax.value_and_grad(axis_sums.kernel))(0.7, **data)
    sum_counts.append(inspect(trace, n))
print("Raw matrix value and gradient equation counts", raw_counts)
assert raw_counts[0] > 0 and max(raw_counts) <= 2 * min(raw_counts), raw_counts
print("Axis sum value and gradient equation counts", sum_counts)
assert sum_counts[0] > 0 and max(sum_counts) <= 2 * min(sum_counts), sum_counts

def draw_sum(a, **data):
    values, shapes = draw.kernel(a, **data)
    valid = jnp.arange(values.shape[1]) < jnp.prod(shapes, axis=1)[:, None]
    return jnp.where(valid, values, 0.).sum()

for module, k in [(packed, 1), (columns, 2), (draw, 1)]:
    counts = []
    for n, pairs in [(17, 1), (53, 8)]:
        data = module.prepare_data(blocks=[np.ones(k*n)] * (2 * pairs),
                                   shapes=[(k, n), (n, k)] * pairs)
        kernel = draw_sum if module is draw else module.kernel
        trace = jax.make_jaxpr(jax.value_and_grad(kernel))(0.7, **data)
        counts.append(inspect(trace, n))
    print(module.__name__, "value and gradient equation counts", counts)
    assert counts[0] > 0 and max(counts) <= 2 * min(counts), counts
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    else
        @test_skip false
    end
end

@testset "jax_source: columns of packed matrices" begin
    blocks = [[1., 3., 2., 4.], [5., 6., 7.]]
    shapes = [(2, 2), (1, 3)]
    data = (; blocks, shapes)
    have = (:a, :blocks, :shapes)
    src = jax_source(second_column; have, want = :total, data)
    more = (; blocks = fill(ones(34), 16), shapes = repeat([(2, 17), (17, 2)], 8))
    @test string(src) == string(jax_source(second_column; have, want = :total, data = more))
    if rk_jax_available()
        native = prepare(second_column; have, want = :total)
        for (xs, ds) in ((blocks, shapes),
                         ([blocks[1], [5., 6.], Float64[]], [(2, 2), (1, 2), (0, 2)]),
                         ([Float64[]], [(0, 2)]))
            result = rk_jax_evaluate(src, :kernel, (0.5, xs, ds); grad = :joint, prepare = :arguments)
            @test result.value == result.joint_value == native(0.5, xs, ds)
            @test result.grad == native(1.0, xs, ds)  # linear in a
        end
        # The column bound applies even when the slice would have no rows.
        @test_throws "BoundsError: column outside packed matrix" begin
            rk_jax_evaluate(src, :kernel, (0.5, [blocks[1], Float64[]], [(2, 2), (0, 1)]);
                            prepare = :arguments)
        end

        inputs = (; blocks = [blocks; [Float64[]]], shapes = [shapes; (3, 0)],
                    indices = [2, 1, 3], columns = [3, 1, 0])
        ports = (have..., :indices, :columns)
        selected = jax_source(selected_columns; have = ports, want = :total, data = inputs)
        result = rk_jax_evaluate(selected, :kernel, (0.5, values(inputs)...);
                                 grad = :joint, prepare = :arguments)
        reference = prepare(selected_columns; have = ports, want = :total)
        @test result.value == result.joint_value == reference(0.5, values(inputs)...)
        @test result.grad == 1^2 + 3^2 + 7^2
        @test_throws "BoundsError: column outside packed matrix" begin
            rk_jax_evaluate(selected, :kernel, (0.5, blocks, shapes, [1], [-1]);
                            prepare = :arguments)
        end
    else
        @test_skip false
    end
end

# A cell's matrix beside arrays that are not packed (snag
# jax-packed-matri-36823ed7): a column vector, a row, a row-padded matrix and
# one-entry arrays. `scale` is unsymmetric in both axes, so reading an entry
# at another position changes the sum.
@kernel packed_broadcasts(a::Float64, blocks::Vector{Vector{Float64}},
                          shapes::Vector{Tuple{Int,Int}}, rows::Vector{Vector{Float64}},
                          columns::Vector{Vector{Float64}}) = begin
    scaled = plate(blocks, shapes, rows, columns) do block, shape, w, s
        M = reshape(a .* block, shape)
        sqrt.(w) .* (M .* transpose(a .* s))
    end
    scores = plate(scaled, rows, columns) do M, w, s
        sum(abs2, M .- a .* w) + sum(exp.(s' .+ M) ./ (1 .+ w)) + sum(M .* [a]) +
            sum(M .+ [a]') + size(M, 1) + 10 * size(M, 2)
    end
    total = sum(scores)
    return total
end

# Products with a dense factor, a triple product and a vector. Every cell has
# the factor's row count as its column count.
@kernel packed_products(a::Float64, blocks::Vector{Vector{Float64}},
                        shapes::Vector{Tuple{Int,Int}}, tau::Vector{Float64},
                        L::Matrix{Float64}, B::Matrix{Float64}) = begin
    products = plate(blocks, shapes) do block, shape
        M = reshape(a .* block, shape)
        M * transpose((a .* tau) .* L)
    end
    scores = plate(blocks, shapes, products) do block, shape, P
        M = reshape(a .* block, shape)
        Q = M * B
        sum(abs2, P .- M) + sum(exp.(Q)) + sum(M * L * B) + sum(abs2, M * tau) +
            size(P, 1) + 10 * size(Q, 2)
    end
    total = sum(scores)
    return total
end

# The factor is the cell's own, so its sizes vary with the matrix's columns.
@kernel packed_cell_products(a::Float64, blocks::Vector{Vector{Float64}},
                             shapes::Vector{Tuple{Int,Int}},
                             columns::Vector{Vector{Float64}}) = begin
    scores = plate(blocks, shapes, columns) do block, shape, s
        M = reshape(a .* block, shape)
        P = M * (s .* s')
        sum(abs2, P .- M) + sum(P .* s') + sum(abs2, M * (a .* s)) + 10 * size(P, 2)
    end
    total = sum(scores)
    return total
end

@testset "jax_source: a packed matrix beside unpacked arrays" begin
    entries(n, k) = [sin(1.3 * i + k) for i in 1:n]
    cells(shapes) = (; blocks = [entries(m * n, i) for (i, (m, n)) in enumerate(shapes)], shapes,
                       rows = [abs.(entries(m, 2i)) .+ 0.1 for (i, (m, _)) in enumerate(shapes)],
                       columns = [entries(n, 3i) for (i, (_, n)) in enumerate(shapes)])
    ragged = [(2, 2), (1, 3), (4, 1)]
    L = [1.0 0.0; 0.3 0.9]
    B = [0.5 -0.2 0.1; 0.4 0.7 -0.6]
    common(shapes) = (; cells(shapes)[(:blocks, :shapes)]..., tau = [0.8, 1.4], L, B)
    cases = (
        (packed_broadcasts, cells,
         (ragged, [ragged; [(0, 2), (3, 0), (0, 0)]], [(0, 0)], [(0, 4)])),
        (packed_products, common,
         ([(3, 2), (2, 2)], [(0, 2), (1, 2), (4, 2)], [(0, 2)])),
        (packed_cell_products, d -> cells(d)[(:blocks, :shapes, :columns)],
         (ragged, [ragged; [(0, 2), (0, 0)]], [(0, 3)])))
    for (spec, data, shape_lists) in cases
        small = data(first(shape_lists))
        have = (:a, keys(small)...)
        src = jax_source(spec; have, want = :total, data = small)
        # No size of the data appears in the module.
        larger = data(repeat(first(shape_lists), 5))
        @test string(src) == string(jax_source(spec; have, want = :total, data = larger))
        rk_jax_available() || (@test_skip false; continue)
        native = prepare(spec; have, want = :total)
        for shapes in shape_lists
            args = values(data(shapes))
            result = rk_jax_evaluate(src, :kernel, (0.7, args...); grad = :joint, prepare = :arguments)
            @test result.value ≈ native(0.7, args...)
            @test result.joint_value ≈ result.value
            h = 1e-5
            @test result.grad ≈ (native(0.7 + h, args...) - native(0.7 - h, args...)) / 2h rtol = 1e-7 atol = 1e-7
        end
    end
    if rk_jax_available()
        # Longer data and more cells trace the same program. Cells of opposite
        # skinny shapes broadcast without a rectangle of both largest sizes.
        mktempdir() do dir
            names = ("packed_broadcasts", "packed_products", "packed_cell_products")
            for (name, (spec, data, shape_lists)) in zip(names, cases)
                d = data(first(shape_lists))
                write(joinpath(dir, name * ".py"),
                      jax_source(spec; have = (:a, keys(d)...), want = :total, data = d))
            end
            driver = joinpath(dir, "trace.py")
            write(driver, raw"""
import jax
import numpy as np
import packed_broadcasts
import packed_cell_products
import packed_products

def shapes(jaxpr):
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    for eq in jaxpr.eqns:
        yield [getattr(out.aval, "shape", ()) for out in eq.outvars]
        for value in eq.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from shapes(child)

def traced(module, sizes, **extra):
    blocks = [np.linspace(0.1, 1.0, m * n) for m, n in sizes]
    data = module.prepare_data(blocks=blocks, shapes=sizes, **extra)
    return list(shapes(jax.make_jaxpr(jax.value_and_grad(module.kernel))(0.7, **data)))

counts = {"broadcasts": [], "cells": [], "products": []}
for n, pairs in [(17, 1), (53, 8)]:
    sizes = [(1, n), (n, 1)] * pairs
    rows = [np.ones(m) for m, _ in sizes]
    columns = [np.ones(k) for _, k in sizes]
    trace = traced(packed_broadcasts, sizes, rows=rows, columns=columns)
    for shape in sum(trace, []):
        assert shape.count(n) < 2 and n**2 not in shape, shape
    counts["broadcasts"].append(len(trace))
    counts["cells"].append(len(traced(packed_cell_products, sizes, columns=columns)))
    sizes = [(n, 2), (1, 2)] * pairs
    counts["products"].append(len(traced(packed_products, sizes, tau=np.ones(2), L=np.eye(2),
                                         B=np.ones((2, 3)))))
print("value and gradient equation counts", counts)
for small, large in counts.values():
    assert small > 0 and small == large, counts
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
        function refused(spec, message, data)
            src = jax_source(spec; have = (:a, keys(data)...), want = :total, data)
            @test_throws message rk_jax_evaluate(src, :kernel, (0.7, values(data)...);
                                                 prepare = :arguments)
        end
        # Two rows against three entries, and a one-row matrix against a
        # column of two: Julia gives a 2×3 matrix, more entries than either
        # operand stores, and the result is stored like an operand.
        d = cells([(2, 2), (1, 3)])
        refused(packed_broadcasts, "DimensionMismatch", merge(d, (; rows = [ones(3), ones(1)])))
        refused(packed_broadcasts, "no operand has the result's shape",
                merge(d, (; rows = [ones(2), ones(2)])))
        refused(packed_products, "matrix multiplication: incompatible dimensions",
                common([(3, 2), (1, 3)]))
        refused(packed_cell_products, "matrix multiplication: incompatible dimensions",
                merge(cells([(3, 2), (1, 3)])[(:blocks, :shapes, :columns)],
                      (; columns = [ones(2), ones(2)])))
    end
end

# A one-row or one-column matrix broadcast against a larger array has that
# array's shape (todo 0xrha3d): a cell's matrix against rows gathered from a
# table, against a matrix of another block, against a column and against a
# row. The result is stored like its widest operand.
@kernel packed_widened(a::Float64, blocks::Vector{Vector{Float64}},
                       shapes::Vector{Tuple{Int,Int}}, groups::Vector{Vector{Int}},
                       others::Vector{Vector{Float64}}, other_shapes::Vector{Tuple{Int,Int}},
                       Z::Matrix{Float64}) = begin
    scores = plate(blocks, shapes, groups, others, other_shapes, Ref(Z)) do block, shape, g, other, other_shape, table
        M = reshape(a .* block, shape)
        P = M .* table[g, :]
        Q = M .- a .* reshape(other, other_shape)
        sum(abs2, P) + sum(exp.(vec(sum(P; dims = 2)))) + sum(abs2, Q) +
            size(P, 1) + 10 * size(P, 2) + 100 * size(Q, 1) + 1000 * size(Q, 2)
    end
    total = sum(scores)
    return total
end

@kernel packed_vector_widened(a::Float64, blocks::Vector{Vector{Float64}},
                              shapes::Vector{Tuple{Int,Int}}, rows::Vector{Vector{Float64}},
                              columns::Vector{Vector{Float64}}) = begin
    scores = plate(blocks, shapes, rows, columns) do block, shape, w, s
        M = reshape(a .* block, shape)
        C = M .* w
        R = M .+ transpose(a .* s)
        sum(abs2, C) + sum(exp.(R)) + size(C, 1) + 10 * size(R, 2)
    end
    total = sum(scores)
    return total
end

@testset "jax_source: a one-row or one-column packed matrix against a larger array" begin
    entries(n, k) = [sin(1.3 * i + k) for i in 1:n]
    Z = reshape(cos.(1:9) .+ 0.2, 3, 3)
    # Matrix shape, gathered rows (three columns each), the other block's shape.
    matrix_cells = [((1, 3), [2, 1, 2], (2, 3)), ((2, 1), [1, 3], (1, 1)),
                    ((2, 3), [3, 3], (1, 3)), ((1, 1), [1, 2], (2, 2)),
                    ((1, 3), Int[], (1, 1)), ((0, 3), Int[], (1, 3))]
    widened(cells) = (; blocks = [entries(prod(s), i) for (i, (s, _, _)) in enumerate(cells)],
                        shapes = first.(cells), groups = [g for (_, g, _) in cells],
                        others = [entries(prod(o), 2i) for (i, (_, _, o)) in enumerate(cells)],
                        other_shapes = last.(cells), Z)
    # Matrix shape, the column's length and the row's.
    vector_cells = [((1, 1), 3, 3), ((2, 1), 2, 1), ((1, 1), 0, 2), ((0, 1), 1, 1), ((1, 2), 1, 2)]
    vectors(cells) = (; blocks = [entries(prod(s), i) for (i, (s, _, _)) in enumerate(cells)],
                        shapes = first.(cells),
                        rows = [abs.(entries(m, 2i)) for (i, (_, m, _)) in enumerate(cells)],
                        columns = [entries(n, 3i) for (i, (_, _, n)) in enumerate(cells)])
    for (spec, data, cells) in ((packed_widened, widened, matrix_cells),
                                (packed_vector_widened, vectors, vector_cells))
        small = data(cells[1:3])
        have = (:a, keys(small)...)
        src = jax_source(spec; have, want = :total, data = small)
        # No size of the data appears in the module.
        @test string(src) == string(jax_source(spec; have, want = :total,
                                               data = data(repeat(cells, 3))))
        rk_jax_available() || (@test_skip false; continue)
        native = prepare(spec; have, want = :total)
        for subset in (cells[1:3], cells, cells[end:end])
            args = values(data(subset))
            result = rk_jax_evaluate(src, :kernel, (0.7, args...); grad = :joint,
                                     prepare = :arguments)
            @test result.value ≈ native(0.7, args...)
            @test result.joint_value ≈ result.value
            h = 1e-5
            @test result.grad ≈ (native(0.7 + h, args...) - native(0.7 - h, args...)) / 2h rtol = 1e-7 atol = 1e-7
        end
    end
    if rk_jax_available()
        # Longer gathers and blocks and more cells trace the same program,
        # with storage that grows with the widest operand only.
        mktempdir() do dir
            d = widened(matrix_cells[1:3])
            write(joinpath(dir, "packed_widened.py"),
                  jax_source(packed_widened; have = (:a, keys(d)...), want = :total, data = d))
            driver = joinpath(dir, "trace.py")
            write(driver, raw"""
import jax
import numpy as np
import packed_widened

def shapes(jaxpr):
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    for eq in jaxpr.eqns:
        yield [getattr(out.aval, "shape", ()) for out in eq.outvars]
        for value in eq.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from shapes(child)

counts = []
for n, cells in [(17, 1), (53, 8)]:
    sizes = [((1, 3), n), ((2, 1), 2), ((n, 3), n)] * cells
    data = packed_widened.prepare_data(
        blocks=[np.linspace(0.1, 1.0, m * k) for (m, k), _ in sizes],
        shapes=[s for s, _ in sizes], groups=[[1 + i % 3 for i in range(r)] for _, r in sizes],
        others=[np.ones(1) for _ in sizes], other_shapes=[(1, 1) for _ in sizes],
        Z=np.ones((3, 3)))
    trace = list(shapes(jax.make_jaxpr(jax.value_and_grad(packed_widened.kernel))(0.7, **data)))
    for shape in sum(trace, []):
        assert shape.count(n) < 2 and n**2 not in shape, shape
    counts.append(len(trace))
print("widened value and gradient equation counts", counts)
assert counts[0] > 0 and counts[0] == counts[1], counts
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    end
end

# Products and transposes of a cell's matrices whose sizes differ by cell
# (snag jax-source-rk-ja-6e00afd4): `z` from a block, `L` and `A` from lists of
# data matrices. The sizes are entries of prepared integer vectors, which
# bound the storage of the products.
@kernel member_correlated(a::Float64, blocks::Vector{Vector{Float64}}, m::Vector{Int},
                          n::Vector{Int}, taus::Vector{Vector{Float64}},
                          L::Vector{Matrix{Float64}}) = begin
    scores = plate(eachindex(m)) do i
        z = reshape(a .* blocks[i], (m[i], n[i]))
        b = z * transpose(taus[i] .* L[i])
        sum(exp.(b)) + size(b, 1) + 10 * size(b, 2)
    end
    total = sum(scores)
    return total
end
@kernel member_products(a::Float64, blocks::Vector{Vector{Float64}}, m::Vector{Int},
                        n::Vector{Int}, taus::Vector{Vector{Float64}},
                        L::Vector{Matrix{Float64}}, A::Vector{Matrix{Float64}},
                        w::Vector{Vector{Float64}}) = begin
    scores = plate(eachindex(m)) do i
        z = reshape(a .* blocks[i], m[i], n[i])
        c = A[i] * z
        d = z' * z
        e = (a .* w[i])' * z
        g = transpose(L[i]) * (L[i] * taus[i])
        sum(exp.(c)) + sum(abs2, d .- L[i]) + sum(vec(e) .* taus[i]) + sum(g) +
            sum(abs2, z' .* taus[i]) + size(c, 1) + 10 * size(d, 2) + 100 * size(z', 1)
    end
    total = sum(scores)
    return total
end
# Matrices of another plate, with sizes from a vector of tuples, have no
# static bound but their entries. A vector times a one-row matrix is an
# outer product.
@kernel unbounded_products(a::Float64, blocks::Vector{Vector{Float64}},
                           shapes::Vector{Tuple{Int,Int}}, L::Vector{Matrix{Float64}},
                           w::Vector{Vector{Float64}}) = begin
    matrices = plate(blocks, shapes) do block, shape
        reshape(a .* block, shape)
    end
    scores = plate(matrices, L, w) do z, l, v
        b = z * transpose(l)
        d = z * z'
        row = reshape(v, 1, :)
        sum(exp.(b)) + sum(abs2, d) + sum((a .* v) * row) + size(b, 2) + 10 * size(d, 1)
    end
    total = sum(scores)
    return total
end
# The left factor is padded along both of its axes.
@kernel outer_products(a::Float64, blocks::Vector{Vector{Float64}}, m::Vector{Int},
                       n::Vector{Int}, w::Vector{Vector{Float64}}) = begin
    scores = plate(eachindex(m)) do i
        z = reshape(a .* blocks[i], m[i], n[i])
        sum((w[i] .* w[i]') * z .* z)
    end
    total = sum(scores)
    return total
end
# Stacked vectors: the group's count and the vectors' length differ by cell.
@kernel stacked_products(a::Float64, xs::Vector{Vector{Float64}}, ks::Vector{Int}) = begin
    scores = plate(xs, ks) do x, k
        rows = plate(1:length(x)) do i
            row = plate(1:k) do b
                a * x[i] + b
            end
            row
        end
        M = stack(rows; dims = 1)
        sum(abs2, M * transpose(M)) + sum(abs2, M' * M) + sum(abs2, transpose(M) * x) +
            size(transpose(M), 1) + sum(abs2, vec(sum(M; dims = 2)))
    end
    total = sum(scores)
    return total
end

@testset "jax_source: products of matrices whose sizes differ by cell" begin
    entries(n, k) = [sin(1.3 * i + k) for i in 1:n]
    cells(sizes) = (; blocks = [entries(m * n, i) for (i, (m, n)) in enumerate(sizes)],
        shapes = sizes, m = first.(sizes), n = last.(sizes),
        taus = [entries(n, 2i) for (i, (_, n)) in enumerate(sizes)],
        L = [reshape(entries(n^2, 3i), n, n) for (i, (_, n)) in enumerate(sizes)],
        A = [reshape(entries(m * (i + 1), 4i), i + 1, m) for (i, (m, _)) in enumerate(sizes)],
        w = [entries(m, 5i) for (i, (m, _)) in enumerate(sizes)],
        xs = [entries(m, 6i) for (i, (m, _)) in enumerate(sizes)], ks = last.(sizes))
    ragged = [(3, 2), (2, 3), (1, 1)]
    # Rectangles of both largest sizes are much larger than these blocks.
    skinny = [(1, 9), (9, 1), (4, 4)]
    bounded = (ragged, skinny, [ragged; [(0, 2), (3, 0), (0, 0)]], [(2, 0), (3, 0)], [(0, 2)])
    both = (:padded, :chains)
    for (spec, names, size_lists, plate_layouts) in (
            (member_correlated, (:blocks, :m, :n, :taus, :L), bounded, both),
            (member_products, (:blocks, :m, :n, :taus, :L, :A, :w), bounded, both),
            (outer_products, (:blocks, :m, :n, :w), bounded, (:padded,)),
            (unbounded_products, (:blocks, :shapes, :L, :w),
             (ragged, skinny, [ragged; [(0, 2), (3, 0), (0, 0)]]), both),
            (stacked_products, (:xs, :ks), (ragged, skinny), (:padded,)))
        data(sizes) = cells(sizes)[names]
        have = (:a, names...)
        for plate_layout in plate_layouts
            src = jax_source(spec; have, want = :total, data = data(ragged), plate_layout)
            @test string(src) == string(jax_source(spec; have, want = :total,
                                                   data = data(repeat(skinny, 3)), plate_layout))
            rk_jax_available() || (@test_skip false; continue)
            native = prepare(spec; have, want = :total)
            for sizes in size_lists
                args = values(data(sizes))
                r = rk_jax_evaluate(src, :kernel, (0.7, args...); grad = :joint, prepare = :arguments)
                @test r.value ≈ native(0.7, args...)
                @test r.joint_value ≈ r.value
                h = 1e-5
                @test r.grad ≈ (native(0.7 + h, args...) - native(0.7 - h, args...)) / 2h rtol = 1e-7 atol = 1e-7
            end
        end
    end
    if rk_jax_available()
        d = cells(ragged)[(:blocks, :m, :n, :taus, :L)]
        src = jax_source(member_correlated; have = (:a, keys(d)...), want = :total, data = d)
        wrong = merge(d, (; L = [d.L[1:2]; [ones(1, 2)]]))
        @test_throws "matrix multiplication: incompatible dimensions" rk_jax_evaluate(
            src, :kernel, (0.7, values(wrong)...); prepare = :arguments)
    end
end

# A product along one axis still reads matrices of one column count. The
# error names the argument and the operation.
@kernel column_products(a::Float64, matrices::Vector{Matrix{Float64}}) = begin
    scores = plate(matrices) do M
        sum(abs2, prod(a .* M; dims = 1))
    end
    total = sum(scores)
    return total
end
@testset "jax_source: an operation that needs a common column count names it" begin
    common = [[1.0 2.0; 3.0 4.0], [5.0 6.0]]
    have = (:a, :matrices)
    src = jax_source(column_products; have, want = :total, data = (; matrices = common))
    if rk_jax_available()
        native = prepare(column_products; have, want = :total)
        r = rk_jax_evaluate(src, :kernel, (0.5, common); grad = :joint, prepare = :arguments)
        @test r.value ≈ native(0.5, common)
        mixed = [common[1], [5.0 6.0 7.0]]
        for message in ("`matrices`: the matrices have 2 to 3 columns",
                        "a dimension reduction on a packed matrix")
            @test_throws message rk_jax_evaluate(src, :kernel, (0.5, mixed); prepare = :arguments)
        end
    else
        @test_skip false
    end
end
end
