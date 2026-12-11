module JAXInBandCheckTests
using ReactiveKernels, Test
include("jax_python.jl")

# Parameter-dependent runtime checks: `sqrt` in a counted loop (a JAX loop
# body) throws a DomainError natively where `a` is too small, and a plate
# cell's check throws an ArgumentError where it is too large, at finite
# arithmetic, so only the check can make the value NaN there.
@traceable function in_band_checked_gap(y, a)
    y > a || throw(ArgumentError("the cell bound must exceed a"))
    return y - a
end
@traceable function in_band_loop_roots(a, xs)
    acc = zero(a)
    for i in eachindex(xs)
        acc = acc + sqrt(a - xs[i])
    end
    return acc
end
@kernel in_band_roots(a::Float64, xs::Vector{Float64}, ys::Vector{Float64}) = begin
    cells = plate(ys) do y
        in_band_checked_gap(y, a)
    end
    total = in_band_loop_roots(a, xs) + sum(cells)
end

in_band_source(; kwargs...) =
    jax_source(in_band_roots; have = (:a, :xs, :ys), functions = (density = :total, value = :total),
               data = (; xs = [0.5, 1.5], ys = [3.0, 4.0]), kwargs...)

@testset "runtime_checks = :nan: a density function answers NaN without a host callback" begin
    native = prepare(in_band_roots; have = (:a, :xs, :ys), want = :total)
    xs, ys = [0.5, 1.5], [3.0, 4.0]
    @test isfinite(native(2.0, xs, ys))
    # a = 3.5 fails only in the plate, a = 1.2 only in the loop.
    @test_throws ArgumentError native(3.5, xs, ys)
    @test_throws DomainError native(1.2, xs, ys)

    # The default keeps every check raising, the module as before.
    raising = in_band_source(rejecting = (:density,))
    @test raising.text == in_band_source(rejecting = (:density,), runtime_checks = :raise).text
    @test !occursin("_rk_in_band", raising.text) && !occursin("checkify", raising.text)
    source = in_band_source(rejecting = (:density,), runtime_checks = :nan)
    text = source.text
    @test occursin("return _rk_in_band(", text) && occursin("return _rk_raising(", text)
    @test occursin("def explain(f, *args, **kwargs):", text)
    @test occursin("if not hasattr(checkify.Error, \"has_error\"):", text)

    @test_throws r"`runtime_checks` is `:raise` or `:nan`" in_band_source(
        rejecting = (:density,), runtime_checks = :quiet)
    # Necessary: the setting changes only the functions `rejecting` names.
    @test_throws r"names none" in_band_source(runtime_checks = :nan)
    # Necessary: the module's own `explain` would shadow the function.
    @test_throws r"defines `explain`" jax_source(in_band_roots; have = (:a, :xs, :ys),
        functions = (explain = :total,), rejecting = (:explain,), runtime_checks = :nan)

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "in_band.py")
            write(path, source)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('in_band', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)

                def callbacks(x):
                    if hasattr(x, 'eqns'):
                        return sum(('callback' in e.primitive.name) + callbacks(e.params)
                                   for e in x.eqns)
                    if hasattr(x, 'jaxpr'):
                        return callbacks(x.jaxpr)
                    if isinstance(x, dict):
                        return sum(map(callbacks, x.values()))
                    if isinstance(x, (list, tuple)):
                        return sum(map(callbacks, x))
                    return 0

                prepared = m.prepare_data(xs=np.array([0.5, 1.5]), ys=np.array([3.0, 4.0]))
                density = lambda a: m.density(a, **prepared)
                value = lambda a: m.value(a, **prepared)
                native = $(_rk_py(native(2.0, xs, ys)))
                def gradient(a):
                    return (0.5 / np.sqrt(a - np.array([0.5, 1.5]))).sum() - 2

                # Chains as a sampler batches them: a jitted per-chain value
                # and gradient, with no host callback and no effect, so JAX
                # dispatches each call on its C++ path.
                chains = jax.jit(jax.vmap(jax.value_and_grad(density)))
                points = jnp.array([2.0, 3.5, 1.2, 2.5])
                jaxpr = jax.make_jaxpr(jax.vmap(jax.value_and_grad(density)))(points)
                assert callbacks(jaxpr) == 0 and not jaxpr.effects, jaxpr.effects
                v, g = jax.block_until_ready(chains(points))
                np.testing.assert_allclose(v[0], native, rtol=1e-12)
                np.testing.assert_allclose(g[[0, 3]], [gradient(2.0), gradient(2.5)], rtol=1e-12)
                # Each failing chain alone answers NaN: the plate check
                # (3.5, at finite arithmetic) and the loop check (1.2).
                assert np.isfinite(v[[0, 3]]).all() and np.isnan(v[[1, 2]]).all(), v
                np.testing.assert_allclose(jax.jit(density)(2.0), native, rtol=1e-12)
                assert np.isnan(jax.jit(density)(1.2))

                # The other functions still raise, as natively.
                assert callbacks(jax.make_jaxpr(value)(2.0)) > 0
                np.testing.assert_allclose(jax.jit(value)(2.0), native, rtol=1e-12)
                try:
                    jax.block_until_ready(jax.jit(value)(3.5))
                    jax.effects_barrier()
                except Exception as e:
                    assert 'the cell bound must exceed a' in str(e), str(e)
                else:
                    raise AssertionError('a failed check in value did not raise')

                # explain raises the check a NaN stands for, also through a
                # composition, and is silent where every check passes.
                assert m.explain(m.density, 2.0, **prepared) is None
                for f, args, message in ((m.density, (1.2,), 'DomainError'),
                                         (m.density, (3.5,), 'the cell bound must exceed a'),
                                         (jax.vmap(density), (points,), 'the cell bound must exceed a')):
                    try:
                        m.explain(f, *args, **(prepared if f is m.density else {}))
                    except Exception as e:
                        assert message in str(e), str(e)
                    else:
                        raise AssertionError('explain did not raise at ' + repr(args))
                # explain leaves the compiled density answering NaN.
                assert np.isnan(chains(points)[0][1])
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

end
