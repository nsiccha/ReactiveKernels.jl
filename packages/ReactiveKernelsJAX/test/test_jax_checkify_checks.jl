module JAXCheckifyCheckTests
using ReactiveKernels, Test
using ReactiveKernels: FactorizationFailure
include("jax_python.jl")

# `runtime_checks = :checkify`: a module function leaves its failed check to
# the caller's `checkify`, which JAX selects with the rest of a batched
# `cond` arm or loop step. A host callback cannot tell a lane that does not
# take the arm.

# A write whose index check fails for a lane that must not run it.
@kernel carried_store(x::Vector{Float64}, i::Int, v::Float64) = begin
    y = begin
        out = copy(x)
        out[i] = v
        out
    end
end

# `sqrt` in a counted loop (a JAX scan body) and a check in each plate cell.
@traceable function carried_gap(y, a)
    y > a || throw(ArgumentError("the {cell} bound must exceed a"))
    y - a
end
@traceable function carried_roots(a, xs)
    acc = zero(a)
    for i in eachindex(xs)
        acc = acc + sqrt(a - xs[i])
    end
    acc
end
@kernel carried_density(a::Float64, xs::Vector{Float64}, ys::Vector{Float64}) = begin
    cells = plate(ys) do y
        carried_gap(y, a)
    end
    total = carried_roots(a, xs) + sum(cells)
end

# A numerical failure between two ordinary checks, and a check only the
# reverse branch of a derivative rule runs.
@traceable function carried_pullback(x, bar)
    x[1] * bar >= 0 || throw(ArgumentError("reverse check failed"))
    bar .* one.(x)
end
@kernel carried_sum_graph(x::Vector{Float64}, bar::Float64) = begin
    y = sum(x)
    dx = carried_pullback(x, bar)
    return y, dx
end
const carried_sum = derivative_rule(carried_sum_graph; primal = :y, covector = :bar,
                                    cotangents = (x = :dx,), name = :carried_sum)
@traceable function carried_ordered(x)
    a = x[1]
    a > -5 || throw(ArgumentError("early check"))
    a > -4 || throw(FactorizationFailure("numerical rejection"))
    a > -3 || throw(ArgumentError("late check"))
    carried_sum(x)
end
@kernel carried_order(x::Vector{Float64}) = begin
    lp = carried_ordered(x)
end
@kernel carried_square(a::Float64) = begin
    squared = a * a
end

@testset "runtime_checks = :checkify: the caller's checkify receives a failed check" begin
    store(; kwargs...) = jax_source(carried_store; have = (:x, :i, :v), functions = (store = :y,), kwargs...)
    density(; kwargs...) = jax_source(carried_density; have = (:a, :xs, :ys),
        functions = (density = :total,), data = (; xs = [0.5, 1.5], ys = [3.0, 4.0]), kwargs...)
    order(; kwargs...) = jax_source(carried_order; functions = (density = :lp, value = :lp),
                                    rejecting = (:density,), kwargs...)
    square(; kwargs...) = jax_source(carried_square; have = (:a,), functions = (square = :squared,), kwargs...)

    @test store().text == store(runtime_checks = :raise).text
    sources = (; store = store(runtime_checks = :checkify), density = density(runtime_checks = :checkify),
               order = order(runtime_checks = :checkify))
    for source in sources
        @test occursin("return _rk_carrying(", source.text)
        # No check calls the host.
        @test !occursin("callback", source.text)
    end
    @test occursin("return _rk_carrying_rejecting(", sources.order.text)
    # A module without a check is the same in every mode.
    @test square(runtime_checks = :checkify).text == square().text
    @test_throws r"`runtime_checks` is `:raise`, `:nan`, `:checkify` or `:debug_check`" store(runtime_checks = :quiet)

    native = prepare(carried_density; have = (:a, :xs, :ys), want = :total)
    xs, ys = [0.5, 1.5], [3.0, 4.0]
    @test_throws ArgumentError native(3.5, xs, ys)
    @test_throws DomainError native(1.2, xs, ys)
    @test_throws BoundsError prepare(carried_store; want = :y)([1.0, 2.0], 3, 9.0)

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            for (name, source) in pairs(sources)
                write(joinpath(dir, "$name.py"), source)
            end
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                from jax.experimental import checkify
                def load(name):
                    spec = importlib.util.spec_from_file_location(name, $(_rk_py(dir)) + '/' + name + '.py')
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    return m
                store, density, order = load('store').store, load('density'), load('order')

                def lanes(f):
                    return jax.jit(jax.vmap(checkify.checkify(f)))
                def failed(error):
                    return np.asarray(error.has_error()).tolist()
                def fails(f, message, kind=Exception):
                    try:
                        jax.block_until_ready(f())
                    except kind as e:
                        assert message in str(e), str(e)
                    else:
                        raise AssertionError('no error: ' + message)

                # The caller's own cond: the second lane's index is invalid,
                # and it does not store.
                x, i, v = jnp.array([[1., 2.], [3., 4.]]), jnp.array([2, 3]), jnp.array([9., 9.])
                def keep(x, write, i, v):
                    return jax.lax.cond(write, lambda: store(x, i, v), lambda: x)
                error, y = lanes(keep)(x, jnp.array([True, False]), i, v)
                error.throw()
                np.testing.assert_array_equal(y, [[1., 9.], [3., 4.]])
                # The lane that stores there fails, alone.
                error, y = lanes(keep)(x, jnp.array([True, True]), i, v)
                assert failed(error) == [False, True]
                fails(error.throw, 'BoundsError')
                np.testing.assert_array_equal(y[0], [1., 9.])

                # A gradient through the cond.
                def loss(x, write, i, v):
                    return jnp.sum(keep(x, write, i, v) ** 2)
                error, g = lanes(jax.grad(loss))(x, jnp.array([True, False]), i, v)
                error.throw()
                np.testing.assert_array_equal(g, [[2., 0.], [6., 8.]])

                # A gradient through the caller's own scan, its checks collected
                # inside the gradient.
                def rounds(x, i):
                    y, _ = jax.lax.scan(lambda c, k: (store(c, k, 9 * c[0]), None), x, i)
                    return jnp.sum(y ** 2)
                def collected(x, i):
                    error, value = checkify.checkify(rounds)(x, i)
                    return value, error
                both = jax.jit(jax.vmap(jax.value_and_grad(collected, has_aux=True)))
                (_, error), g = both(x, jnp.array([[2, 2], [2, 3]]))
                assert failed(error) == [False, True]
                np.testing.assert_array_equal(g[0], [2. + 2 * 81., 0.])

                # Lanes that finish a while_loop early keep running its body,
                # with the next index past the end.
                def fill(x, n):
                    return jax.lax.while_loop(lambda s: s[1] <= n,
                        lambda s: (store(s[0], s[1], 9.), s[1] + 1), (x, jnp.asarray(1)))[0]
                wide = jnp.zeros((2, 3))
                error, y = lanes(fill)(wide, jnp.array([1, 3]))
                error.throw()
                np.testing.assert_array_equal(y, [[9., 0., 0.], [9., 9., 9.]])
                error, _ = lanes(fill)(wide, jnp.array([3, 4]))
                assert failed(error) == [False, True]

                # An inner vmap whose lanes branch passes its error outward.
                def nested(x, write, i, v):
                    error, y = jax.vmap(checkify.checkify(keep))(x, write, i, v)
                    checkify.check_error(error)
                    return y
                xx, ii, vv = jnp.stack([x, x]), jnp.stack([i, i]), jnp.stack([v, v])
                error, y = lanes(nested)(xx, jnp.array([[True, False], [False, False]]), ii, vv)
                error.throw()
                np.testing.assert_array_equal(y, [[[1., 9.], [3., 4.]], x])
                error, _ = lanes(nested)(xx, jnp.array([[True, False], [False, True]]), ii, vv)
                assert failed(error) == [False, True]

                # Without checkify an eager call raises, and JAX refuses to
                # compile one.
                fails(lambda: store(x[0], 3, 9.), 'BoundsError')
                np.testing.assert_array_equal(store(x[0], 2, 9.), [1., 9.])
                fails(lambda: jax.jit(store)(x[0], 2, 9.), 'checkify', ValueError)

                # A check in a scan body and one in each plate cell, also
                # where only the gradient is computed.
                data = density.prepare_data(xs=np.array([0.5, 1.5]), ys=np.array([3.0, 4.0]))
                f = lambda a: density.density(a, **data)
                points = jnp.array([2.0, 3.5, 1.2])
                for program in (f, jax.value_and_grad(f), jax.grad(f)):
                    error, out = lanes(program)(points)
                    assert failed(error) == [False, True, True]
                    assert not jax.make_jaxpr(jax.vmap(checkify.checkify(program)))(points).effects
                    for lane, message in ((1, 'the {cell} bound must exceed a'), (2, 'DomainError')):
                        one, _ = jax.jit(checkify.checkify(program))(points[lane])
                        fails(one.throw, message)
                _, (value, grad) = lanes(jax.value_and_grad(f))(points)
                np.testing.assert_allclose(value[0], $(_rk_py(native(2.0, xs, ys))), rtol=1e-12)
                np.testing.assert_allclose(grad[0], 0.5 / np.sqrt(1.5) + 0.5 / np.sqrt(0.5) - 2, rtol=1e-12)

                # bind_gradient compiles the density itself, so it raises.
                bound = density.bind_gradient(density.density, data)
                value, grad = bound(points[:1])
                np.testing.assert_allclose((value[0], grad[0]), jax.value_and_grad(f)(2.0), rtol=1e-12)
                assert bound.calibrate(points[:1]) == []
                fails(lambda: bound(points[jnp.array([1])]), 'the {cell} bound must exceed a')

                # The first failure in program order counts: `rejecting`
                # answers -inf at a numerical one and leaves the others.
                xs = jnp.array([[1.], [-4.5], [-3.5], [-6.]])
                error, y = lanes(order.density)(xs)
                assert failed(error) == [False, False, True, True]
                assert y[0] == 1. and y[1] == -np.inf, y
                for lane, message in ((2, 'late check'), (3, 'early check')):
                    one, _ = checkify.checkify(order.density)(xs[lane])
                    fails(one.throw, message)
                assert order.density(xs[1]) == -np.inf
                error, _ = lanes(order.value)(xs)
                assert failed(error) == [False, True, True, True]
                one, _ = checkify.checkify(order.value)(xs[1])
                fails(one.throw, 'numerical rejection')

                # A check only the reverse branch runs reaches the caller too.
                error, (y, g) = lanes(jax.value_and_grad(order.density))(jnp.array([[1.], [-1.]]))
                assert failed(error) == [False, True]
                np.testing.assert_array_equal(y, [1., -1.])
                assert g[0, 0] == 1. and np.isnan(g[1, 0]), g
                fails(error.throw, 'reverse check failed')
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

@testset "runtime_checks = :debug_check: checks only a caller's checkify asks for" begin
    emit(spec; kwargs...) = jax_source(spec; runtime_checks = :debug_check, kwargs...)
    sources = (; store = emit(carried_store; have = (:x, :i, :v), functions = (store = :y,)),
               density = emit(carried_density; have = (:a, :xs, :ys), functions = (density = :total,),
                              data = (; xs = [0.5, 1.5], ys = [3.0, 4.0])),
               order = emit(carried_order; functions = (value = :lp,)))
    for source in sources
        @test occursin("checkify.debug_check(", source.text)
        # The functions stay unwrapped, and nothing calls the host.
        @test !occursin("_rk_carrying", source.text) && !occursin("callback", source.text)
        @test !occursin("checkify.check(", source.text)
    end
    @test emit(carried_square; want = :squared).text == jax_source(carried_square; want = :squared).text
    @test_throws "use `:nan` or `:checkify`" emit(carried_order; functions = (density = :lp,), rejecting = (:density,))

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            foreach(((name, source),) -> write(joinpath(dir, "$name.py"), source), pairs(sources))
            write(joinpath(dir, "check.py"), """
import re
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import checkify
import store, density, order

def lanes(f):
    return jax.jit(jax.vmap(checkify.checkify(f)))
def failed(error):
    return np.asarray(error.has_error()).tolist()
def fails(error, message):
    assert message in (error.get() or ''), error.get()

# An ordinary call, compiled, mapped or neither, checks nothing, and compiles
# to the program of a module whose check helper does nothing.
x = jnp.array([1., 2.])
for f in (store.store, jax.jit(store.store)):
    np.testing.assert_array_equal(f(x, 2, 9.), [1., 9.])
    f(x, 3, 9.)
jax.jit(jax.vmap(store.store))(jnp.stack([x, x]), jnp.array([2, 3]), x)
def compiled():
    text = jax.jit(lambda *args: store.store(*args)).lower(x, 3, 9.).compile().as_text()
    return re.sub(r', metadata=\\{[^}]*\\}', '', text[text.index('%'):])
checked, helper = compiled(), store._rk_check
store._rk_check = lambda valid, message: None
unchecked = compiled()
store._rk_check = helper
assert checked == unchecked, checked + unchecked

# The caller's checkify gets the first failure, also from a loop, a plate's
# cell and a numerical method, and only for a lane that takes the branch.
error, _ = jax.jit(checkify.checkify(store.store))(x, 3, 9.)
fails(error, 'BoundsError')
def keep(x, write, i, v):
    return jax.lax.cond(write, lambda: store.store(x, i, v), lambda: x)
two, i, v = jnp.stack([x, x]), jnp.array([2, 3]), jnp.array([9., 9.])
assert failed(lanes(keep)(two, jnp.array([True, False]), i, v)[0]) == [False, False]
assert failed(lanes(keep)(two, jnp.array([True, True]), i, v)[0]) == [False, True]
data = density.prepare_data(xs=np.array([0.5, 1.5]), ys=np.array([3.0, 4.0]))
f = lambda a: density.density(a, **data)
assert failed(lanes(f)(jnp.array([2.0, 3.5, 1.2]))[0]) == [False, True, True]
fails(jax.jit(checkify.checkify(f))(3.5)[0], 'the {cell} bound must exceed a')
fails(jax.jit(checkify.checkify(f))(1.2)[0], 'DomainError')
points = jnp.array([[1.], [-4.5], [-3.5], [-6.]])
assert failed(lanes(order.value)(points)[0]) == [False, True, True, True]
for lane, message in ((1, 'numerical rejection'), (2, 'late check'), (3, 'early check')):
    fails(checkify.checkify(order.value)(points[lane])[0], message)

# A gradient is the same with and without checks, and its checks are
# collected inside it.
def collected(a):
    error, value = checkify.checkify(f)(a)
    return value, error
(value, error), slope = jax.jit(jax.vmap(jax.value_and_grad(collected, has_aux=True)))(jnp.array([2.0, 1.2]))
assert failed(error) == [False, True]
assert (value[0], slope[0]) == jax.jit(jax.value_and_grad(f))(2.0)
# A check only a derivative rule runs is reported around the gradient.
error, (y, g) = checkify.checkify(jax.value_and_grad(order.value))(jnp.array([-1.]))
fails(error, 'reverse check failed')
assert y == -1. and g[0] == 1.
error, _ = jax.jit(jax.vmap(checkify.checkify(jax.value_and_grad(order.value))))(jnp.array([[1.], [-1.]]))
assert failed(error) == [False, True]
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON check.py`; dir); stdout, stderr))
        end
    end
end

end
