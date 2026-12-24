module JAXTritonTests
using ReactiveKernels, Test
include("jax_python.jl")

# JAX 0.12.2 has no Pallas Triton backend. A kernel traced with JAX then runs as a Triton
# function that the module writes itself (`jax_lane_triton.py`). On an NVIDIA GPU with the
# package jax-triton these checks run that; elsewhere `triton_numpy.py` runs the same
# source in NumPy.
@traceable function falling_power(x, limit)
    term, count = 1.0, 0
    for i in 1:limit
        term *= x
        count += 1
        term <= 0.04 && break
    end
    term + count
end
@kernel falling(x::Float64, limit::Int) = begin
    power = falling_power(x, limit)
    return power
end

const _JAX_TRITON_SETUP = raw"""
import importlib.util, os, sys
import jax, jax.numpy as jnp, numpy as np
from jax import lax
jax.config.update('jax_enable_x64', True)
sys.modules['jax.experimental.pallas.triton'] = None  # as in JAX 0.12.2
real = jax.default_backend() == 'gpu' and importlib.util.find_spec('jax_triton') is not None
if not real:
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    sys.path.insert(0, sys.argv[2])
    import triton_numpy
    triton_numpy.install()
    lax.platform_dependent = lambda *xs, cuda, default: cuda(*xs)
spec = importlib.util.spec_from_file_location('rk_module', sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
kernels, call = [], m._rk_triton_call
def counted(*args, **options):
    kernels.append(1)
    return call(*args, **options)
m._rk_triton_call = counted
"""

const _JAX_TRITON_OPERATIONS = _JAX_TRITON_SETUP * raw"""
# Every elementwise operation a right-hand side may use (`_RK_SOA_ELEMENTWISE`), with the
# comparisons, selections and conversions around it, against JAX.
unary = '''abs acos acosh asin asinh atan atanh cbrt ceil cos cosh erf_inv exp exp2 expm1 floor is_finite log log1p
logistic neg rsqrt sign sin sinh sqrt square tan tanh'''.split()
binary = 'add atan2 div eq ge gt le lt max min mul ne nextafter pow rem sub'.split()
whole = lambda: jnp.arange(-16, 16)
checks = {name: lambda x, y, name=name: getattr(lax, name)(x) for name in unary}
checks |= {name: lambda x, y, name=name: getattr(lax, name)(x, y) for name in binary}
checks |= {
    'powers': lambda x, y: x ** 11 + x ** -2, 'power zero': lambda x, y: lax.integer_pow(x, 0),
    'clamp': lambda x, y: lax.clamp(x.dtype.type(-1), x, x.dtype.type(2)),
    'logic': lambda x, y: ((x > 0) & ~(y > 0)) | ((x < 1) ^ (y < 1)), 'where': lambda x, y: jnp.where(x > y, x, 2.0),
    'constants': lambda x, y: x * (1 / 3) + jnp.where(y > 0, jnp.inf, -jnp.inf),
    'conversions': lambda x, y: jnp.where(jnp.abs(x) < 9, x, 0).astype(jnp.int32).astype(x.dtype),
    'integer div': lambda x, y: lax.div(whole(), jnp.full(32, 3)), 'integer rem': lambda x, y: lax.rem(whole(), jnp.full(32, 3)),
    'blocks': lambda x, y: (lambda rows: rows.max(axis=0) + rows.sum(axis=0) + rows.min(axis=0))(
        jnp.broadcast_to(y, (4, 32)) * jnp.arange(4)[:, None].astype(x.dtype)),
    'loop': lambda x, y: lax.while_loop(lambda s: jnp.max((s[0] < 5).astype(jnp.int32)) > 0, lambda s: (s[0] + 1, s[1] / 2),
                                        (jnp.arange(32) % 4, x))[1],
    'branch': lambda x, y: lax.cond(jnp.max(jnp.arange(32)) > 3, lambda v: v + 1, lambda v: v, x)}
points = [*np.linspace(-3, 3, 24), 0.0, -0.0, np.nan, np.inf, -np.inf, 1.0, -1.0, 0.5]
for T in (np.float64, np.float32):
    x, y = np.array(points, T), np.roll(np.array(points, T), 5)
    def kernel(a, b, out):
        for k, f in enumerate(checks.values()):
            out[k, :] = f(a[0, :], b[0, :]).astype(T)
    got, = m._rk_triton_call(kernel, (jnp.asarray(x)[None], jnp.asarray(y)[None]),
                             [jax.ShapeDtypeStruct((len(checks), 32), T)], 32)
    for row, (name, f) in zip(np.asarray(got), checks.items()):
        want = np.asarray(f(jnp.asarray(x), jnp.asarray(y))).astype(T)
        np.testing.assert_allclose(row, want, rtol=64 * np.finfo(T).eps, atol=4 * np.finfo(T).tiny, err_msg=f'{name} {T}')
print(len(kernels))
"""

const _JAX_TRITON_LOOPS = _JAX_TRITON_SETUP * raw"""
def expected(x, limit):
    term = 1.0
    for count in range(1, limit + 1):
        term *= x
        if term <= 0.04:
            break
    return term + count
xs, limits = np.array([0.3, 0.5, 0.9, 0.99, 1.0]), np.array([9, 3, 40])
f = m.power
def check(got, *args):
    np.testing.assert_allclose(got, np.vectorize(expected)(*args), rtol=1e-13)
    assert kernels
    kernels.clear()
check(jax.jit(f)(0.9, 40), 0.9, 40)
check(jax.jit(jax.vmap(f, (0, None)))(xs, 40), xs, 40)
check(jax.jit(jax.vmap(f, (None, 0)))(0.9, limits), 0.9, limits)
check(jax.jit(jax.vmap(jax.vmap(f, (0, None)), (None, 0)))(xs, limits), xs, limits[:, None])
check(jax.jit(jax.vmap(jax.vmap(f)))(np.tile(xs, (2, 1)), np.full((2, 5), 7)), np.tile(xs, (2, 1)), 7)
check(jax.jit(jax.vmap(jax.vmap(f, (0, None)), (None, None), axis_size=2))(xs, 40), np.tile(xs, (2, 1)), 40)
print('ok')
"""

function triton_run(program, source)
    dir = mktempdir()
    write(joinpath(dir, "module.py"), source)
    write(joinpath(dir, "check.py"), program)
    readchomp(`$RK_JAX_PYTHON $(joinpath(dir, "check.py")) $(joinpath(dir, "module.py")) $(@__DIR__)`)
end

@testset "a kernel traced with JAX as a Triton function" begin
    source = string(jax_source(falling; have = (:x, :limit), functions = (power = :power,)))
    @test occursin("def _rk_triton_call(", source)
    if rk_jax_available() && success(`$RK_JAX_PYTHON -c "import scipy"`)
        @test triton_run(_JAX_TRITON_OPERATIONS, source) == "2"
        @test triton_run(_JAX_TRITON_LOOPS, source) == "ok"
    else
        @test_skip false
    end
end
end
