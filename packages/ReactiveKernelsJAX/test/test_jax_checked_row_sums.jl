module JAXCheckedRowSumTests
# A sum over ragged rows visits the observed entries once when its cell runs
# a domain check too, not the subjects-by-longest-row block (snag
# jax-compact-padd-09a01522). Almost every law takes a logarithm, so the
# checks RK 0.2.0 added to `log` and `log1p` had closed both compact forms.
using ReactiveKernels, Test
include("jax_python.jl")

# Two checks in one cell.
@kernel checked_rows(a::Float64, x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    totals = plate(x, y) do xr, yr
        terms = plate(xr, yr, a) do u, v, s
            log(s * u) + log1p(s * v)
        end
        sum(terms)
    end
    total = sum(totals)
end
# Data decide each cell's branch, and each arm has its own check.
@kernel checked_lanes(a::Float64, x::Vector{Vector{Float64}}, mode::Vector{Vector{Float64}}) = begin
    totals = plate(x, mode) do xr, mr
        terms = plate(xr, mr, a) do u, m, s
            m > 0 ? log(s * u) : log1p(s * u)
        end
        sum(terms)
    end
    total = sum(totals)
end

# The branch the data decide proves the logarithm's domain, for a flat plate
# and for rows.
@kernel decided_flat(a::Float64, m::Vector{Float64}) = begin
    terms = plate(m, a) do v, s
        v > 0 ? s * log(v) : (v < 0 ? s * sqrt(-v) : s)
    end
    total = sum(terms)
end
@kernel decided_rows(a::Float64, m::Vector{Vector{Float64}}) = begin
    totals = plate(m) do row
        terms = plate(row, a) do v, s
            v > 0 ? s * log(v) : (v < 0 ? s * sqrt(-v) : s)
        end
        sum(terms)
    end
    total = sum(totals)
end

@testset "a branch the data decide proves its arm's domain checks" begin
    for (spec, m, form) in ((decided_flat, [2.0, 0.0, -4.0], "jnp.concatenate(("),
                            (decided_rows, [[2.0, 0.0], Float64[], [-4.0]], " = _rk_ragged_lane_sum("))
        src = jax_source(spec; have = (:a, :m), data = (; m), functions = (; total = :total))
        @test occursin(form, src.text)
        @test !occursin("DomainError", src.text)
        native = prepare(spec; have = (:a, :m), want = :total)
        if rk_jax_available()
            got = rk_jax_evaluate(src, :total, (0.7, m); grad = :joint, prepare = :arguments)
            @test got.joint_value ≈ native(0.7, m) rtol = 1e-12
            @test got.grad ≈ native(1.0, m) rtol = 1e-12
        else
            @test_skip false
        end
    end
end

@testset "row sums whose cells run domain checks visit the observed entries" begin
    functions = (; total = :total)
    rows_have, lanes_have = (:a, :x, :y), (:a, :x, :mode)
    rows = (; x = [[1.0, 2.0, 0.5], Float64[], [3.0]], y = [[0.5, 2.0, -0.25], Float64[], [1.5]])
    # A negative entry is outside `log`'s domain and inside `log1p`'s.
    lanes = (; x = [[2.0, -0.5], Float64[], [-0.25]], mode = [[1.0, -1.0], Float64[], [-1.0]])
    # A mode row of one entry decides a longer row, and the other way round.
    broadcast = (; x = [[2.0, 0.5], [0.25]], mode = [[1.0], [-1.0, 1.0, -1.0]])
    row_source(data; kw...) = jax_source(checked_rows; have = rows_have, data, functions, kw...)
    lane_source(data; kw...) = jax_source(checked_lanes; have = lanes_have, data, functions, kw...)
    repeated(d) = map(column -> repeat(column, 7), d)
    row_src, lane_src = row_source(rows), lane_source(lanes)
    @test occursin(" = _rk_padded_row_sums(", row_src.text)
    @test occursin(" = _rk_ragged_lane_sum(", lane_src.text)
    @test all(occursin("DomainError: $f", src.text) for src in (row_src, lane_src)
              for f in ("log of a negative", "log1p below -1"))
    # The emitted cells do not depend on the data's size.
    @test row_src.text == row_source(repeated(rows)).text
    @test lane_src.text == lane_source(repeated(lanes)).text
    grouped = lane_source(lanes; plate_layout = :groups)
    @test occursin(" = _rk_ragged_lane_sum(", grouped.text)
    native_rows = prepare(checked_rows; have = rows_have, want = :total)
    native_lanes = prepare(checked_lanes; have = lanes_have, want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        slope(f, a, args...) = only(rk_fd_gradient(u -> f(only(u), args...), [a]))
        for (native, src, cases) in ((native_rows, row_src, (rows, repeated(rows))),
                                     (native_lanes, lane_src, (lanes, repeated(lanes), broadcast)),
                                     (native_lanes, grouped, (lanes, broadcast))), d in cases
            args = (0.7, values(d)...)
            got = rk_jax_evaluate(src, :total, args; grad = :joint, prepare = :arguments)
            @test got.joint_value ≈ native(args...) rtol = 1e-12
            @test got.grad ≈ slope(native, args...) rtol = 1e-6
        end
        # One entry outside the domain of one check raises that check, at any
        # row and in either arm.
        for (native, src, args, message) in (
                (native_rows, row_src, (1.0, [[1.0], [2.0, -1.0]], [[0.5], [0.5, 0.5]]), "DomainError: log of a negative"),
                (native_rows, row_src, (1.0, [[1.0, 2.0], [1.0]], [[0.5, -2.0], [0.5]]), "DomainError: log1p below -1"),
                (native_lanes, lane_src, (1.0, [[-0.5], [0.5, -1.0]], [[-1.0], [-1.0, 1.0]]), "DomainError: log of a negative"),
                (native_lanes, lane_src, (1.0, [[-2.0, 1.0], [1.0]], [[-1.0, 1.0], [1.0]]), "DomainError: log1p below -1"))
            @test_throws DomainError native(args...)
            @test_throws message rk_jax_evaluate(src, :total, args; prepare = :arguments)
        end
        # Rows passed when the function runs, so a map over datasets batches
        # the choice of layout and of arm. JAX then evaluates the paths not
        # taken, whose checks must not fail the datasets that never take them.
        live = lane_source((; mode = [[1.0, -1.0], [-1.0]]))
        @test occursin(" = _rk_ragged_lane_sum(", live.text)
        in_band = map((row_source(rows; rejecting = (:total,), runtime_checks = :nan),
                       lane_source(lanes; rejecting = (:total,), runtime_checks = :nan))) do src
            src.text
        end
        datasets = [[[2.0, -0.5], [-0.25]], [[0.5], [0.1, -0.3]]]
        expected = [native_lanes(0.7, x, [[1.0, -1.0], [-1.0]]) for x in datasets]
        mktempdir() do dir
            for (name, text) in ("rows" => row_src.text, "live" => live.text,
                                 "band_rows" => in_band[1], "band_lanes" => in_band[2])
                write(joinpath(dir, name * ".py"), text)
            end
            program = "import numpy as np\n" *
                "rows_x, rows_y = " * _rk_py_input(values(rows)) * "\n" *
                "lanes_x, lanes_mode = " * _rk_py_input(values(lanes)) * "\n" *
                "datasets = [" * join(map(_rk_py_input, datasets), ", ") * "]\n" *
                "expected = " * _rk_py_input(expected) * "\n" *
                "at_rows, at_lanes = " * _rk_py_input((native_rows(0.7, values(rows)...),
                                                       native_lanes(0.7, values(lanes)...))) * "\n"
            write(joinpath(dir, "check.py"), program * raw"""
import jax, jax.numpy as jnp
import rows, live, band_rows, band_lanes

def log_shapes(item, found):
    if hasattr(item, "eqns"):
        for eq in item.eqns:
            if eq.primitive.name == "log":
                found.append(eq.outvars[0].aval.shape)
            log_shapes(eq.params, found)
    elif hasattr(item, "jaxpr"):
        log_shapes(item.jaxpr, found)
    elif isinstance(item, (dict, list, tuple)):
        for v in (item.values() if isinstance(item, dict) else item):
            log_shapes(v, found)
    return found

# The cell runs once per observed entry: 4 of them, not 3 rows of 3.
p = rows.prepare_data(x=rows_x, y=rows_y)
shapes = log_shapes(jax.make_jaxpr(lambda a: rows.total(a, **p))(0.7), [])
assert shapes == [(4,)], shapes

padded = [live._rk_pad_rows(x, np.float64) for x in datasets]
x, lengths, flat = (np.stack(v) for v in zip(*padded))
p = live.prepare_data(mode=[np.array([1., -1.]), np.array([-1.])])
score = lambda a, x, n, f: live.total(a, x=x, x_lengths=n, x_flat=f, **p)
value, slope = jax.jit(jax.vmap(jax.value_and_grad(score), (None, 0, 0, 0)))(0.7, x, lengths, flat)
jax.effects_barrier()
np.testing.assert_allclose(value, expected, rtol=1e-12)
assert np.isfinite(slope).all(), slope

# Only the chains whose own entries leave a domain answer NaN.
for module, p, at in ((band_rows, band_rows.prepare_data(x=rows_x, y=rows_y), at_rows),
                      (band_lanes, band_lanes.prepare_data(x=lanes_x, mode=lanes_mode), at_lanes)):
    chains = jax.jit(jax.vmap(lambda a: module.total(a, **p)))(jnp.array([0.7, -0.7, 0.7]))
    np.testing.assert_allclose(chains, [at, np.nan, at], rtol=1e-12)
    try:
        module.explain(module.total, -0.7, **p)
    except Exception as e:
        assert "DomainError: log of a negative real value" in str(e), str(e)
    else:
        raise AssertionError("explain found no failed check")
""")
            # `explain` logs the check it raises: show that only on failure.
            errors = joinpath(dir, "stderr.txt")
            passed = success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; stderr = errors))
            passed || print(stderr, read(errors, String))
            @test passed
        end
    end
end
end
