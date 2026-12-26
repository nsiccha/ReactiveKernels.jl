module JAXRowScalarLaneTests
using ReactiveKernels, Test, Enzyme
include("jax_python.jl")

@kernel row_scalar_lanes(w::Vector{Float64}, x::Vector{Vector{Float64}},
                         edge::Vector{Float64}) = begin
    totals = plate(x, w, edge) do row, weight, cutoff
        values = plate(row, weight, cutoff) do v, a, b
            b > 0 ? exp(a * v) : a + v
        end
        sum(values)
    end
    score = sum(totals)
end

@kernel row_scalar_empty(w::Vector{Float64}, x::Vector{Vector{Float64}},
                         flags::Vector{Vector{Float64}}) = begin
    totals = plate(x, w, flags) do row, weight, mode
        values = plate(row, weight, mode) do v, a, b
            b > 0 ? exp(a * v) : a + v
        end
        sum(values)
    end
    score = sum(totals)
end

@kernel row_scalar_captured(w::Vector{Float64}, x::Vector{Vector{Float64}},
                            edge::Vector{Float64}) = begin
    totals = plate(x, w, edge) do row, weight, cutoff
        values = plate(row, cutoff) do v, b
            b > 0 ? exp(weight * v) : weight + v
        end
        sum(values)
    end
    score = sum(totals)
end

@testset "ragged lanes read a scalar from each outer row" begin
    have = (:w, :x, :edge)
    emit(data) = jax_source(row_scalar_lanes; have, data, functions=(score=:score,))
    mixed = (; x=[[-1., 2.], Float64[], [0.5]], edge=[0., 0.3, 1.])
    larger = (; x=repeat(mixed.x, 7), edge=repeat(mixed.edge, 7))
    longer = (; x=[repeat(row, 7) for row in mixed.x], edge=mixed.edge)
    src, live = emit(mixed), emit((:edge,))
    @test src.text == emit(larger).text
    @test src.text == emit(longer).text
    @test occursin(" = _rk_ragged_lane_sum(", src.text)
    @test occursin(" = _rk_ragged_lane_sum(", live.text)
    captured(data) = jax_source(row_scalar_captured; have, data, functions=(score=:score,))
    captured_fixed, captured_live = captured(mixed), captured((:edge,))
    @test captured_fixed.text == captured(larger).text
    @test captured_fixed.text == captured(longer).text
    @test occursin(" = _rk_ragged_lane_sum(", captured_fixed.text)
    @test occursin(" = _rk_ragged_lane_sum(", captured_live.text)
    native = prepare(row_scalar_lanes; have, want=:score)
    cases = [([0.2, -0.4, 0.7], mixed),
             (repeat([0.2, -0.4, 0.7], 7), larger),
             ([0.2, -0.4, 0.7], longer),
             ([0.4], mixed),
             ([0.2, 0.3, 0.4], (; x=[[-1., 2.]], edge=[-0.5, 0.5, 3.])),
             ([0.2, -0.4, 0.7], (; x=mixed.x, edge=[0.])),
             # The untaken exponential would overflow, including its derivative.
             ([1000.], (; x=[[1., 2.]], edge=[-1.])),
             (Float64[], (; x=[Float64[]], edge=[0.])),
             ([0.5], (; x=Vector{Float64}[], edge=Float64[]))]
    if rk_jax_available()
        expected = map(cases) do (w, d)
            gradient = zero(w)
            Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                            Enzyme.Duplicated(copy(w), gradient),
                            Enzyme.Const(d.x), Enzyme.Const(d.edge))
            native(w, d.x, d.edge), gradient
        end
        mktempdir() do dir
            write(joinpath(dir, "fixed.py"), src)
            write(joinpath(dir, "live.py"), live)
            write(joinpath(dir, "captured_fixed.py"), captured_fixed)
            write(joinpath(dir, "captured_live.py"), captured_live)
            arguments = [_rk_py_input((w, d.x, d.edge, e...)) for ((w,d),e) in zip(cases,expected)]
            program = "import numpy as np\ncases = [" * join(arguments, ", ") * "]\n"
            write(joinpath(dir, "check.py"), program * raw"""
import fixed, live, captured_fixed, captured_live, jax
from collections import Counter

def inventory(item):
    result = Counter()
    def walk(x):
        if hasattr(x, "eqns"):
            for eq in x.eqns:
                result[eq.primitive.name] += 1
                walk(eq.params)
        elif hasattr(x, "jaxpr"):
            walk(x.jaxpr)
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x: walk(v)
    walk(item)
    return result

for module, bound_rows in ((fixed, True), (live, False),
                           (captured_fixed, True), (captured_live, False)):
    vg = jax.value_and_grad(module.score)
    compiled = jax.jit(vg)
    traces = []
    for w, rows, edges, value, gradient in cases:
        if bound_rows:
            args = module.prepare_data(x=rows, edge=edges)
        else:
            padded, lengths, flat = fixed._rk_pad_rows(rows, np.float64)
            args = dict(x=padded, x_lengths=lengths, x_flat=flat,
                        **module.prepare_data(edge=edges))
        got, grad = compiled(w, **args)
        np.testing.assert_allclose(got, value, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(grad, gradient, rtol=2e-12, atol=2e-12)
        if len(traces) < 3:
            traces.append(inventory(jax.make_jaxpr(vg)(w, **args)))
    # Data lengths grow array axes, not copies of arithmetic or branch bodies.
    for op in ("exp", "cond", "scan"):
        assert all(t[op] == traces[0][op] for t in traces[1:]), (module, op, traces)

    # Check both empty and populated data against an incompatible live axis.
    for rows, edges in (([], np.array([])), (cases[0][1], cases[0][2])):
        if bound_rows:
            args = module.prepare_data(x=rows, edge=edges)
        else:
            padded, lengths, flat = fixed._rk_pad_rows(rows, np.float64)
            args = dict(x=padded, x_lengths=lengths, x_flat=flat,
                        **module.prepare_data(edge=edges))
        try:
            jax.block_until_ready(compiled(np.array([0.2, 0.3]), **args))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted incompatible outer row counts")
""")
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`, stderr=stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "an empty scalar outer axis skips incompatible inner data" begin
    data = (; x=[[1., 2.]], flags=[[1., -1., 1.]])
    have = (:w, :x, :flags)
    native = prepare(row_scalar_empty; have, want=:score)
    @test native(Float64[], data.x, data.flags) == 0
    @test_throws DimensionMismatch native([0.2], data.x, data.flags)
    src = jax_source(row_scalar_empty; have, data, functions=(score=:score,))
    @test occursin(" = _rk_ragged_lane_sum(", src.text)
    if rk_jax_available()
        got = rk_jax_evaluate(src, "score", (Float64[], data.x, data.flags);
                              grad=:joint, prepare=:arguments)
        @test got.joint_value == 0
        @test isempty(got.grad)
        @test_throws r"incompatible ragged plate axes" rk_jax_evaluate(
            src, "score", ([0.2], data.x, data.flags); prepare=:arguments)
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
