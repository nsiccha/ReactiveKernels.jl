# `triton.language` and `jax_triton.triton_call` in NumPy: enough to run the functions that
# `_rk_triton_call` writes, on a machine without a GPU. `install()` puts them in the place of
# the packages. As in jax-triton, a call does not take `jax.vmap`.
import importlib.machinery
import inspect
import sys
import types
import jax
import numpy as np
from scipy.special import erfinv


class Block(np.ndarray):
    def __array_wrap__(self, out, context=None, return_scalar=False):
        return np.asarray(out).view(Block)

    def to(self, dtype):
        return block(self.astype(dtype))

    def __floordiv__(self, other):  # toward zero, as Triton rounds
        return block(np.trunc(np.asarray(self) / np.asarray(other)).astype(self.dtype))

    def __mod__(self, other):
        return block(np.fmod(np.asarray(self), np.asarray(other)))


def block(x):
    return np.asarray(x).view(Block)


class Pointer:
    def __init__(self, array, at=0):
        self.array, self.at = array, at

    def __add__(self, offset):
        return Pointer(self.array, self.at + offset)


def store(pointer, value):
    pointer.array[pointer.at] = value


tl = types.SimpleNamespace(
    constexpr=int, int1=np.bool_, int32=np.int32, int64=np.int64, uint32=np.uint32, uint64=np.uint64,
    float32=np.float32, float64=np.float64, program=0,
    program_id=lambda axis: block(np.int32(tl.program)), arange=lambda a, b: block(np.arange(a, b, dtype=np.int32)),
    full=lambda shape, value, dtype: block(np.full(shape, value, dtype)), abs=lambda x: block(np.abs(x)),
    load=lambda pointer: block(pointer.array[pointer.at]), store=store,
    where=lambda c, a, b: block(np.where(c, a, b)), reshape=lambda x, shape: block(np.reshape(x, shape)),
    broadcast_to=lambda x, shape: block(np.broadcast_to(x, shape)),
    sum=lambda x, axis: block(np.sum(np.asarray(x), axis)), max=lambda x, axis: block(np.max(np.asarray(x), axis)),
    min=lambda x, axis: block(np.min(np.asarray(x), axis)))
libdevice = types.SimpleNamespace(
    acos=np.arccos, acosh=np.arccosh, asin=np.arcsin, asinh=np.arcsinh, atan=np.arctan, atan2=np.arctan2,
    atanh=np.arctanh, erfinv=lambda x: block(erfinv(np.asarray(x))), rsqrt=lambda x: 1 / np.sqrt(x),
    **{name: getattr(np, name) for name in
       "cbrt ceil cos cosh exp exp2 expm1 floor fmod log log1p nextafter pow sin sinh sqrt tan tanh".split()})
calls = []  # the number of programs of every kernel call that ran


def jit(function):
    assert inspect.getsource(function).startswith("def ")  # Triton compiles the source
    return function


def triton_call(*inputs, kernel, out_type, grid, num_warps, num_stages, backend_options, **constants):
    programs, = grid

    def run(*xs):
        calls.append(programs)
        arrays = [np.array(x).reshape(-1) for x in xs] + [np.zeros(int(np.prod(o.shape)), o.dtype) for o in out_type]
        with np.errstate(all="ignore"):
            for tl.program in range(programs):
                kernel(*map(Pointer, arrays), **constants)
        return [a.reshape(o.shape) for a, o in zip(arrays[len(xs):], out_type)]
    return jax.pure_callback(run, out_type, *inputs)


def install():
    def module(name, **contents):
        sys.modules[name] = found = types.ModuleType(name)
        found.__spec__ = importlib.machinery.ModuleSpec(name, None)
        found.__dict__.update(contents)
        return found
    language = module("triton.language", **vars(tl), extra=module("triton.language.extra", libdevice=libdevice))
    language.program_id = tl.program_id
    module("triton", jit=jit, language=language)
    module("jax_triton", triton_call=triton_call)
