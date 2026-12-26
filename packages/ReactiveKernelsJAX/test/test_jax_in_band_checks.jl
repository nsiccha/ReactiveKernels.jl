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
@kernel in_band_square(a::Float64) = begin
    squared = a * a
end

in_band_source(; xs = [0.5, 1.5], ys = [3.0, 4.0], kwargs...) =
    jax_source(in_band_roots; have = (:a, :xs, :ys), functions = (density = :total, value = :total),
               data = (; xs, ys), kwargs...)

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
    @test occursin("def explain(", text)
    @test occursin("if not hasattr(checkify.Error, \"has_error\"):", text)
    @test text == in_band_source(rejecting = (:density,), runtime_checks = :nan,
                                 xs = repeat(xs, 16), ys = repeat(ys, 32)).text
    plain = jax_source(in_band_square; have = (:a,), functions = (density = :squared,),
                       rejecting = (:density,), runtime_checks = :nan)
    @test occursin("def explain(", plain.text) && !occursin("checkify", plain.text)

    @test_throws r"`runtime_checks` is `:raise`, `:nan`, `:checkify` or `:debug_check`" in_band_source(
        rejecting = (:density,), runtime_checks = :quiet)
    # Necessary: the setting changes only the functions `rejecting` names.
    @test_throws r"names none" in_band_source(runtime_checks = :nan)
    # Necessary: the module's own `explain` would shadow the function.
    @test_throws r"defines `explain`" jax_source(in_band_roots; have = (:a, :xs, :ys),
        functions = (explain = :total,), rejecting = (:explain,), runtime_checks = :nan)
    for name in (:checked_value_and_grad, :raise_failed)
        @test_throws ArgumentError jax_source(in_band_square; have = (:a,),
            functions = NamedTuple{(name,)}((:squared,)), rejecting = (name,), runtime_checks = :nan)
    end

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "in_band.py")
            write(path, source)
            write(joinpath(dir, "plain.py"), plain)
            write(joinpath(dir, "raising.py"), raising)
            program = """
                import importlib.util
                from contextvars import Context
                import jax, jax.numpy as jnp, numpy as np
                def load(name):
                    spec = importlib.util.spec_from_file_location(name, $(_rk_py(dir)) + '/' + name + '.py')
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    return m
                m, plain, raising = map(load, ('in_band', 'plain', 'raising'))
                assert plain.explain(plain.density, 3.0) is None
                assert jax.jit(plain.checked_value_and_grad(plain.density))(3.0) == (9., 6., 0)
                assert plain.raise_failed(0) is None
                assert not hasattr(raising, 'checked_value_and_grad')
                for other in (m.value, plain.density, jax.jit(m.density)):
                    try:
                        m.checked_value_and_grad(other)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('accepted a function outside rejecting')

                def count(x, hit):
                    if hasattr(x, 'eqns'):
                        return sum(hit(e.primitive.name) + count(e.params, hit)
                                   for e in x.eqns)
                    if hasattr(x, 'jaxpr'):
                        return count(x.jaxpr, hit)
                    if isinstance(x, dict):
                        return sum(count(v, hit) for v in x.values())
                    if isinstance(x, (list, tuple)):
                        return sum(count(v, hit) for v in x)
                    return 0
                callbacks = lambda x: count(x, lambda name: 'callback' in name)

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
                # The plate's check reduces its cells before checkify sees it,
                # which would otherwise sort the cells of each mapped check.
                assert count(jaxpr, lambda name: name == 'sort') == 0
                v, g = map(np.asarray, jax.block_until_ready(chains(points)))
                np.testing.assert_allclose(v[0], native, rtol=1e-12)
                np.testing.assert_allclose(g[[0, 3]], [gradient(2.0), gradient(2.5)], rtol=1e-12)
                reference = raising.prepare_data(xs=np.array([0.5, 1.5]), ys=np.array([3.0, 4.0]))
                ref = jax.value_and_grad(lambda a: raising.density(a, **reference))
                np.testing.assert_allclose((v[0], g[0]), ref(2.0), rtol=1e-12)
                # Each failing chain alone answers NaN: the plate check
                # (3.5, at finite arithmetic) and the loop check (1.2).
                assert np.isfinite(v[[0, 3]]).all() and np.isnan(v[[1, 2]]).all(), v
                checked = m.checked_value_and_grad(m.density)
                batch = jax.jit(jax.vmap(lambda a: checked(a, **prepared)))
                cv, cg, codes = map(np.asarray, batch(points))
                np.testing.assert_allclose(cv, v)
                np.testing.assert_allclose(cg, g)
                np.testing.assert_array_equal(codes > 0, [False, True, True, False])
                for code, message in zip(codes[1:3], ('the cell bound must exceed a', 'DomainError')):
                    try:
                        m.raise_failed(code)
                    except RuntimeError as e:
                        assert message in str(e), e
                    else:
                        raise AssertionError('missing failure: ' + message)
                np.testing.assert_allclose(jax.jit(density)(2.0), native, rtol=1e-12)
                assert np.isnan(jax.jit(density)(1.2))
                # The same emitted loop handles longer inputs with one scan.
                for n in (2, 32):
                    data = m.prepare_data(xs=np.full(n, 0.5), ys=np.full(2*n, 4.0))
                    f = lambda a: m.density(a, **data)
                    trace = jax.make_jaxpr(f)(2.0)
                    assert count(trace, lambda name: name == 'scan') == 1
                    np.testing.assert_allclose(f(2.0), n * (np.sqrt(1.5) + 4.0))
                    trace = jax.make_jaxpr(lambda a: checked(a, **data))(2.0)
                    # The forward and reverse scans each keep one body.
                    assert count(trace, lambda name: name == 'scan') == 2
                    v, g, status = checked(2.0, **data)
                    np.testing.assert_allclose((v, g), jax.value_and_grad(f)(2.0))
                    assert status == 0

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
                # An independent evaluation during an explanation keeps its
                # own failure policy, even if it is traced for the first time.
                def independent():
                    assert np.isnan(Context().run(density, 3.5))
                    return density(2.0)
                assert m.explain(independent) is None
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

@kernel in_band_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows) do row
        terms = plate(row) do y
            y < 0 ? y * a : in_band_checked_gap(y, a)
        end
        sum(terms)
    end
    total = sum(totals)
end

@testset "only active entries of ragged rows contribute a check" begin
    cases = (Vector{Float64}[], [Float64[]], [[-1.0], Float64[]],
             [[-1.0, 3.0], Float64[], [4.0]], [fill(3.0, 32), [4.0]])
    source(rows) = jax_source(in_band_rows; functions = (density = :total,),
        data = (; rows), rejecting = (:density,), runtime_checks = :nan)
    src = source(first(cases))
    @test all(rows -> source(rows).text == src.text, cases)
    native = prepare(in_band_rows; want = :total)
    values = [native(2.0, rows) for rows in cases]
    @test_throws ArgumentError native(3.5, last(cases))
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "model.py")
            write(path, src)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('model', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                checked = m.checked_value_and_grad(m.density)
                for rows, value in zip($(_rk_py(collect(cases))), $(_rk_py(values))):
                    p = m.prepare_data(rows=[np.asarray(r, dtype=float) for r in rows])
                    points = jnp.array([2., 3.5])
                    v, g, s = jax.jit(jax.vmap(lambda a: checked(a, **p)))(points)
                    np.testing.assert_allclose(v[0], value)
                    expected = sum(y if y < 0 else -1 for row in rows for y in row)
                    np.testing.assert_allclose(g[0], expected)
                    assert s[0] == 0 and bool(s[1] > 0) == any(0 <= y <= 3.5 for row in rows for y in row)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end


# A numerical failure and a runtime check in one module: an ODE solve per
# plate cell with the cell's own step budget, after a check on its rate.
in_band_decay(t, y, k) = -k .* y
@traceable function in_band_checked_rate(k)
    k < 100 || throw(ArgumentError("the decay rate must be below 100"))
    k
end
@kernel in_band_solves(u::Vector{Float64}, limits::Vector{Int}, ts::Vector{Float64}) = begin
    k = in_band_checked_rate(exp(u[1]))
    values = plate(limits) do limit
        sum(rk_ode_rk45_tol(in_band_decay, [1.0], 0.0, ts, 1e-10, 1e-10, limit, k))
    end
    total = sum(values) - u[1]^2
end

@testset "runtime_checks = :nan: -inf where a numerical failure comes first, NaN where a check does" begin
    sources = map((:raise, :nan)) do runtime_checks
        jax_source(in_band_solves; have = (:u, :limits, :ts), functions = (density = :total, value = :total),
                   rejecting = (:density,), runtime_checks)
    end
    # A module with ODE solves counts the copies of its function first.
    @test occursin("return _rk_counting_chains(_rk_rejecting, ", sources[1].text) && !occursin("_rk_in_band", sources[1].text)
    @test occursin("return _rk_counting_chains(_rk_in_band, ", sources[2].text)
    if !(rk_jax_available() && success(`$RK_JAX_PYTHON -c "import diffrax"`))
        @test_skip "RK_JAX_PYTHON with diffrax not set"
    else
        mktempdir() do dir
            paths = [joinpath(dir, name * ".py") for name in ("raising", "in_band")]
            foreach(write, paths, sources)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                def load(name, path):
                    spec = importlib.util.spec_from_file_location(name, path)
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    return m
                raising, m = load('raising', $(_rk_py(paths[1]))), load('in_band', $(_rk_py(paths[2])))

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

                good, bad = np.array([10000, 10000, 10000]), np.array([10000, 2, 10000])
                ts, unordered = np.array([1.0, 2.0, 30.0]), np.array([1.0, 0.5, 2.0])
                fast, slow = np.array([np.log(200.0)]), np.array([0.7])
                def raises(f, message, *args):
                    try:
                        jax.block_until_ready(f(*args))
                        jax.effects_barrier()
                    except Exception as e:
                        messages = (message,) if isinstance(message, str) else message
                        assert any(x in str(e) for x in messages), str(e)
                    else:
                        raise AssertionError('no error: ' + repr(message))

                density = jax.jit(m.density)
                checked = jax.jit(m.checked_value_and_grad(m.density))
                assert checked(slow, good, ts)[2] == 0
                assert checked(slow, bad, ts)[2] < 0
                assert checked(fast, bad, ts)[2] > 0
                assert callbacks(jax.make_jaxpr(jax.value_and_grad(m.density))(slow, good, ts)) == 0
                np.testing.assert_allclose(density(slow, good, ts), raising.density(slow, good, ts), rtol=1e-12)
                # The solve failure answers -inf in both modes.
                assert density(slow, bad, ts) == -np.inf == raising.density(slow, bad, ts)
                # A failed check answers NaN, also before a failing solve,
                # where the raising module raises.
                for limits, times in ((good, ts), (bad, ts)):
                    assert np.isnan(density(fast, limits, times))
                    raises(raising.density, 'the decay rate must be below 100', fast, limits, times)
                assert np.isnan(density(slow, good, unordered))
                # The function `rejecting` does not name still raises.
                raises(m.value, 'the decay rate must be below 100', fast, good, ts)
                # explain raises what each answer stands for.
                raises(lambda *a: m.explain(m.density, *a), 'the decay rate must be below 100', fast, bad, ts)
                raises(lambda *a: m.explain(m.density, *a), ('exceeded maxsteps', ') failed'), slow, bad, ts)
                assert m.explain(m.density, slow, good, ts) is None
                # Failure kind is independent of the diagnostic's wording.
                def same_message(x):
                    m._rk_check(x > 0, 'same')
                    m._rk_reject(x < 2, 'same')
                    return x
                result = jax.jit(jax.vmap(lambda x: m._rk_in_band(same_message, x)))(
                    jnp.array([-1., 1., 3.]))
                np.testing.assert_equal(np.asarray(result), [np.nan, 1., -np.inf])
                """
            # diffrax's own runtime errors are Equinox `error_if` host
            # callbacks unless Equinox answers NaN there too.
            @test success(pipeline(addenv(`$RK_JAX_PYTHON -c $program`, "EQX_ON_ERROR" => "nan");
                                   stdout, stderr))
        end
    end
end

end
