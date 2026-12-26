module JAXCheckBatchingTests
using ReactiveKernels, Test, DifferentiationInterface
import Enzyme
include("jax_python.jl")

@traceable function checked_square(x)
    x > 0 || throw(ArgumentError("checked input must be positive"))
    x * x
end

@kernel checked_rows(a::Float64, xs::Vector{Vector{Float64}}) = begin
    rows = plate(xs) do row
        values = plate(row) do x
            x < 0 ? a * x : checked_square(a * x)
        end
        sum(values)
    end
    total = sum(rows)
end

@testset "JAX runtime checks batch across nested and ragged plates" begin
    datasets = (Vector{Float64}[], [Float64[]], [[-2.0, 0.5, 3.0]],
                [[-2.0, 0.5], Float64[], [3.0]],
                [fill(0.5, 97), [-2.0, 3.0]])
    sources = [jax_source(checked_rows; have = (:a, :xs), want = :total,
                          data = (; xs)) for xs in datasets]
    @test all(s -> s.text == first(sources).text, sources)
    in_band = jax_source(checked_rows; have = (:a, :xs), functions = (density = :total,),
                         data = (; xs = last(datasets)), rejecting = (:density,), runtime_checks = :nan)
    native = prepare(checked_rows; have = (:a, :xs), want = :total)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    a = 0.7
    values = [native(a, xs) for xs in datasets]
    gradients = [ad_gradient(checked_rows, backend, a, xs; active = :a, want = :total)
                 for xs in datasets]
    @test_throws ArgumentError native(a, [[0.0]])
    # The negative branch never calls checked_square, including when a < 0.
    @test native(-a, [[-2.0]]) ≈ 2a

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "checks.py")
            write(path, first(sources))
            fast_path = joinpath(dir, "in_band.py")
            write(fast_path, in_band)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('checks', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                spec = importlib.util.spec_from_file_location('in_band', $(_rk_py(fast_path)))
                fast = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(fast)
                callbacks = []
                original_callback = jax.debug.callback
                def record_callback(callback, *args, **kwargs):
                    def recorded(*values):
                        callbacks.append(1)
                        callback(*values)
                    return original_callback(recorded, *args, **kwargs)
                jax.debug.callback = record_callback

                def callback_regions(x):
                    if hasattr(x, 'eqns'):
                        return sum((e.primitive.name == 'debug_callback') +
                                   callback_regions(e.params) for e in x.eqns)
                    if hasattr(x, 'jaxpr'):
                        return callback_regions(x.jaxpr)
                    if isinstance(x, dict):
                        return sum(map(callback_regions, x.values()))
                    if isinstance(x, (list, tuple)):
                        return sum(map(callback_regions, x))
                    return 0

                data = $(_rk_py(collect(datasets)))
                for rows, value, gradient in zip(data, $(_rk_py(values)), $(_rk_py(gradients))):
                    # Checkified cells reduce across both plate axes, skipping
                    # padding and inactive branches, never across chains.
                    p = fast.prepare_data(xs=[np.asarray(r, dtype=float) for r in rows])
                    vg = jax.vmap(jax.value_and_grad(lambda a: fast.density(a, **p)))
                    values, grads = jax.jit(vg)(jnp.array([$a, -$a]))
                    np.testing.assert_allclose((values[0], grads[0]), (value, gradient), atol=1e-12)
                    assert bool(np.isnan(values[1])) == any(x > 0 for row in rows for x in row)
                    prepared = m.prepare_data(xs=[np.asarray(r, dtype=float) for r in rows])
                    f = lambda a: m.kernel(a, **prepared)
                    # A diagnostic for this regression: the trace contains
                    # at most one callback for this one source-level check.
                    for fn, expected in ((f, value), (jax.grad(f), gradient)):
                        assert callback_regions(jax.make_jaxpr(fn)($a)) <= 1
                        callbacks.clear()
                        result = jax.jit(fn)($a)
                        jax.block_until_ready(result)
                        jax.effects_barrier()
                        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
                        assert len(callbacks) <= 1, len(callbacks)
                    # A consumer can batch complete evaluations, and either
                    # compose grad with vmap or vmap with grad.
                    points = jnp.array([$a, 2 * $a])
                    for fn in (jax.vmap(jax.grad(f)), jax.grad(lambda z: jax.vmap(f)(z).sum())):
                        callbacks.clear()
                        result = jax.jit(fn)(points)
                        jax.block_until_ready(result)
                        jax.effects_barrier()
                        assert np.all(np.isfinite(result))
                        assert len(callbacks) <= 1, len(callbacks)
                # A check inside a scan used to call Python at every step,
                # even after batching the chains and compiling the gradient.
                prepared = m.prepare_data(xs=[np.array([-2.0, 1.0])])
                def trajectory(a, offsets):
                    def step(total, offset):
                        return total + m.kernel(a + offset, **prepared), None
                    return jax.lax.scan(step, 0.0, offsets)[0]

                evaluate = jax.jit(jax.vmap(jax.value_and_grad(trajectory), in_axes=(0, None)))
                starts = jnp.array([1., 2.])
                offsets = jnp.arange(8.)
                for delta in (0., 0.5):
                    callbacks.clear()
                    v, g = jax.block_until_ready(evaluate(starts + delta, offsets))
                    jax.effects_barrier()
                    z = np.asarray(starts + delta)[:, None] + np.asarray(offsets)
                    np.testing.assert_allclose(v, (z*z - 2*z).sum(axis=1))
                    np.testing.assert_allclose(g, (2*z - 2).sum(axis=1))
                    assert len(callbacks) <= 1, len(callbacks)
                # The chains' flags are stored before they are reduced to one.
                # Without that a GPU compiler puts what computes them into the
                # reducing kernel: seconds of compile time and half of a
                # sampler round's run time (snag raise-mode-runti-9cd126fc).
                def equations(x):
                    if hasattr(x, 'eqns'):
                        for e in x.eqns:
                            yield e
                            yield from equations(e.params)
                    elif hasattr(x, 'jaxpr'):
                        yield from equations(x.jaxpr)
                    elif isinstance(x, (dict, list, tuple)):
                        for v in (x.values() if isinstance(x, dict) else x):
                            yield from equations(v)
                graph = list(equations(jax.make_jaxpr(jax.vmap(trajectory, in_axes=(0, None)))(starts, offsets)))
                stored = {id(v) for e in graph if e.primitive.name == 'optimization_barrier' for v in e.outvars}
                reduced = [e.invars[0] for e in graph if e.primitive.name == 'reduce_and'
                           and e.invars[0].aval.shape[:1] == starts.shape]
                assert reduced and all(id(v) in stored for v in reduced), graph
                # Only the second chain fails, and only on the last step.
                try:
                    jax.block_until_ready(evaluate(starts[::-1], offsets.at[-1].set(-1.)))
                    jax.effects_barrier()
                except Exception as e:
                    assert 'checked input must be positive' in str(e), str(e)
                else:
                    raise AssertionError('invalid step in a batched gradient did not fail')
                # Padded zeros and inactive negative lanes above must not
                # fail; an active zero must still raise the original error.
                bad = m.prepare_data(xs=[np.array([0.0])])
                try:
                    result = jax.jit(m.kernel)($a, **bad)
                    jax.block_until_ready(result)
                    jax.effects_barrier()
                except Exception as e:
                    assert 'checked input must be positive' in str(e), str(e)
                else:
                    raise AssertionError('active invalid input did not fail')
                inactive = m.prepare_data(xs=[np.array([-2.0])])
                np.testing.assert_allclose(jax.jit(m.kernel)(-$a, **inactive), 2 * $a)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

# A tuple read at a loop's index. On a GPU a run-time check is a branch the
# device waits on at every step (snag transit-series-l-9d376f8b), so a read
# whose index range lies in the tuple has none.
@traceable function tuple_products(x::Float64, M::Matrix{Float64})
    a = (x, 2x, 3x)
    b = (1.0, x * x, 0.5)
    total = 0.0
    for j in 1:3
        total += a[j] * b[j]
    end
    for j in 1:length(a)
        total += a[j]
    end
    for j in 1:size(M, 2)
        total += M[1, j] * a[j]
    end
    total
end
@kernel tuple_reads(x::Float64, M::Matrix{Float64}) = begin
    products = tuple_products(x, M)
    return products
end

@testset "JAX tuple reads at a loop index within the tuple" begin
    src = string(jax_source(tuple_reads; have = (:x, :M), functions = (products = :products,)))
    checks = [l for l in split(src, '\n') if occursin("tuple index out of bounds", l)]
    # Only the read over `1:size(M, 2)` keeps a check, decided while tracing.
    @test length(checks) == 1
    @test occursin(r"^\s*holds\w* = \(.*\) if not \(\(M\.shape\[1\]\) <= 3\) else None$"m, src)
    x = 0.7
    expected(M) = x + 2x * x^2 + 1.5x + 6x + sum(M[1, j] * (j * x) for j in axes(M, 2); init = 0.0)
    for M in (zeros(1, 0), [0.5 -1.0], [0.5 -1.0 2.0])
        @test tuple_products(x, M) ≈ expected(M)
    end
    @test_throws BoundsError tuple_products(x, [0.5 -1.0 2.0 1.0])
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "tuples.py")
            write(path, src)
            program = """
                import importlib.util
                import jax, numpy as np
                spec = importlib.util.spec_from_file_location('tuples', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                def callbacks(x):
                    if hasattr(x, 'eqns'):
                        return sum((e.primitive.name == 'debug_callback') + callbacks(e.params)
                                   for e in x.eqns)
                    if hasattr(x, 'jaxpr'):
                        return callbacks(x.jaxpr)
                    if isinstance(x, dict):
                        return sum(map(callbacks, x.values()))
                    if isinstance(x, (list, tuple)):
                        return sum(map(callbacks, x))
                    return 0
                x = $x
                for M in (np.zeros((1, 0)), np.array([[0.5, -1.0]]), np.array([[0.5, -1.0, 2.0]])):
                    js = np.arange(1, M.shape[1] + 1)
                    value = x + 2*x*x**2 + 1.5*x + 6*x + np.dot(M[0], js*x)
                    derivative = 1 + 6*x**2 + 1.5 + 6 + np.dot(M[0], js)
                    for fn, want in ((m.products, value), (jax.grad(m.products), derivative)):
                        assert callbacks(jax.make_jaxpr(fn)(x, M)) == 0
                        np.testing.assert_allclose(jax.jit(fn)(x, M), want, rtol=1e-12)
                # A fourth column leaves the tuple: the check is traced and raises.
                M = np.array([[0.5, -1.0, 2.0, 1.0]])
                assert callbacks(jax.make_jaxpr(m.products)(x, M)) == 1
                try:
                    jax.block_until_ready(jax.jit(m.products)(x, M))
                    jax.effects_barrier()
                except Exception as e:
                    assert 'tuple index out of bounds' in str(e), str(e)
                else:
                    raise AssertionError('a read past the tuple did not fail')
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
