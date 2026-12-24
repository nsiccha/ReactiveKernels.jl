# ==== a kernel of lanes as a Triton function ====
# Pallas lost its Triton backend in JAX 0.12.2. Here JAX traces the same kernel, and its
# program is written out as the source of a Triton function, which jax-triton runs. The
# kernel's arrays have one column per lane. A program holds a block of lanes and reads and
# writes only their columns, so an index is a row for every lane. Without a block a program
# is one lane, and each of its arrays is a single number for every lane or for all of them.
import itertools as _itertools
import linecache as _linecache
from importlib.util import find_spec as _find_spec
import numpy as np
try:
    from jax.extend.core import Literal as _RKTritonLiteral, Primitive as _RKPrimitive
except ImportError:
    from jax.core import Literal as _RKTritonLiteral, Primitive as _RKPrimitive

_rk_load, _rk_store = _RKPrimitive("rk_lane_load"), _RKPrimitive("rk_lane_store")
_rk_load.def_abstract_eval(lambda row, *, ref, dtype: jax.core.ShapedArray(row.shape, dtype))
_rk_store.multiple_results = True
_rk_store.def_abstract_eval(lambda row, value, *, ref: [])


class _RKRef:
    def __init__(self, ref, shape, dtype):
        self.ref, self.shape, self.dtype = ref, shape, np.dtype(dtype)

    def __getitem__(self, index):
        row = jnp.broadcast_to(jnp.asarray(index[0] if index else 0, jnp.int32), self.shape[1:])
        return _rk_load.bind(row, ref=self.ref, dtype=self.dtype)

    def __setitem__(self, index, value):
        row = jnp.arange(self.shape[0], dtype=jnp.int32)[:, None] if index is Ellipsis else index[0] if index else 0
        _rk_store.bind(jnp.broadcast_to(jnp.asarray(row, jnp.int32), value.shape), value.astype(self.dtype), ref=self.ref)


_RK_TRITON_INFIX = {"add": "+", "add_any": "+", "sub": "-", "mul": "*", "eq": "==", "ne": "!=", "lt": "<",
                    "le": "<=", "gt": ">", "ge": ">=", "and": "&", "or": "|", "xor": "^"}
_RK_TRITON_DEVICE = {name: name for name in '''
acos acosh asin asinh atan atan2 atanh cbrt ceil cos cosh exp exp2 expm1 floor log log1p nextafter pow rsqrt sin sinh
sqrt tan tanh'''.split()} | {"erf_inv": "erfinv", "rem": "fmod"}
_RK_TRITON_SAME = frozenset("copy copy_p stop_gradient optimization_barrier".split())
_RK_TRITON_CALLS = frozenset('''
pjit jit closed_call core_call remat checkpoint custom_jvp_call custom_vjp_call custom_vjp_call_jaxpr'''.split())


class _RKTritonWriter:
    # Every value of the traced program gets a name of its own; loops assign their state again.
    def __init__(self, address):
        self.address, self.lines, self.numbers = address, [], _itertools.count()

    def line(self, depth, text):
        self.lines.append("    " * depth + text)

    def name(self):
        return f"v{next(self.numbers)}"

    def put(self, depth, text):
        name = self.name()
        self.line(depth, f"{name} = {text}")
        return name

    def type(self, dtype):
        return "tl.int1" if dtype == bool else f"tl.{np.dtype(dtype).name}"

    def constant(self, depth, value, dtype=None):
        # A bare number would pass through float32.
        value = np.asarray(value, dtype)
        if value.size == 0 or not (np.isnan(value).all() if value.dtype.kind == "f" and np.isnan(value.flat[0])
                                   else (value == value.flat[0]).all()):
            raise NotImplementedError("ReactiveKernels: an array constant in a Triton kernel")
        number = value.flat[0].item()
        text = f"float('{number}')" if isinstance(number, float) and not np.isfinite(number) else repr(number)
        return self.put(depth, f"tl.full({value.shape}, {text}, {self.type(value.dtype)})")

    def program(self, depth, jaxpr, consts, args):
        env = dict(zip(jaxpr.constvars, consts)) | dict(zip(jaxpr.invars, args))

        def read(v):
            return self.constant(depth, v.val, v.aval.dtype) if isinstance(v, _RKTritonLiteral) else env[v]
        for eqn in jaxpr.eqns:
            env.update(zip(eqn.outvars, self.equation(depth, eqn, [read(v) for v in eqn.invars])))
        return [read(v) for v in jaxpr.outvars]

    def closed(self, depth, closed, args):
        return self.program(depth, closed.jaxpr, [self.constant(depth, c) for c in closed.consts], args)

    def equation(self, depth, eqn, x):
        op, params = eqn.primitive.name, eqn.params
        if op in _RK_TRITON_SAME:
            return x
        if op in _RK_TRITON_CALLS:
            inner = next(params[k] for k in ("jaxpr", "call_jaxpr", "fun_jaxpr") if k in params)
            return self.closed(depth, inner, x) if hasattr(inner, "consts") else self.program(depth, inner, [], x)
        if op == "rk_lane_store":
            self.line(depth, f"tl.store({self.address(params['ref'], x[0])}, {x[1]})")
            return []
        if op == "cond":
            return self.branches(depth, eqn, x[0], x[1:])
        if op == "while":
            return self.loop(depth, params, x)
        if op in ("reduce_sum", "reduce_max", "reduce_min"):
            for axis in sorted(params["axes"], reverse=True):
                x = [self.put(depth, f"tl.{op[7:]}({x[0]}, axis={axis})")]
            return x
        old, new = eqn.invars[0].aval if x else None, eqn.outvars[0].aval
        if op == "integer_pow":
            return [self.power(depth, x[0], params["y"], new)]
        if op in ("broadcast_in_dim", "broadcast_to", "reshape", "squeeze", "expand_dims"):
            return [self.shaped(depth, op, params, x[0], old.shape, new.shape, new.dtype)]
        return [self.put(depth, self.elementwise(op, params, x, old, new))]

    def elementwise(self, op, params, x, old, new):
        floats, a = old is not None and np.dtype(old.dtype).kind == "f", x[0] if x else None
        if op in _RK_TRITON_INFIX:
            return f"{a} {_RK_TRITON_INFIX[op]} {x[1]}"
        if op in ("div", "rem") and not floats:  # these round toward zero in Triton too
            return f"{a} {'//' if op == 'div' else '%'} {x[1]}"
        if op in _RK_TRITON_DEVICE and floats:
            return f"libdevice.{_RK_TRITON_DEVICE[op]}({', '.join(x)})"
        if op in ("max", "min"):  # NaN stays, as in JAX
            return f"tl.where(({a} {'>' if op == 'max' else '<'} {x[1]}) | ({a} != {a}), {a}, {x[1]})"
        if op == "select_n" and len(x) == 3 and old.dtype == bool:
            return f"tl.where({a}, {x[2]}, {x[1]})"
        if op == "clamp":
            low = f"tl.where({x[1]} < {a}, {a}, {x[1]})"
            return f"tl.where({low} > {x[2]}, {x[2]}, {low})"
        if op == "iota":
            shape, along = new.shape, params["dimension"]
            index = ", ".join(":" if k == along else "None" for k in range(len(shape)))
            return f"tl.broadcast_to(tl.arange(0, {shape[along]})[{index}], {shape}).to({self.type(new.dtype)})"
        if op == "rk_lane_load":
            return f"tl.load({self.address(params['ref'], a)})"
        if op == "convert_element_type":
            return f"{a} != 0" if new.dtype == bool else f"{a}.to({self.type(new.dtype)})"
        forms = {"div": "{0} / {1}", "neg": "-{0}", "not": "~{0}", "abs": "tl.abs({0})", "square": "{0} * {0}",
                 "logistic": "1 / (1 + libdevice.exp(-{0}))", "is_finite": "tl.abs({0}) < float('inf')",
                 "sign": "tl.where({0} > 0, 1, tl.where({0} < 0, -1, {0}))"}
        if op not in forms:
            raise NotImplementedError(f"ReactiveKernels: `{op}` in a Triton kernel")
        return forms[op].format(*x)

    def power(self, depth, x, exponent, new):
        # By squaring, as XLA does.
        n, out = abs(exponent), None
        while n:
            if n & 1:
                out = x if out is None else self.put(depth, f"{out} * {x}")
            n >>= 1
            if n:
                x = self.put(depth, f"{x} * {x}")
        if out is None:
            return self.constant(depth, np.ones(new.shape, new.dtype))
        return out if exponent > 0 else self.put(depth, f"1 / {out}")

    def shaped(self, depth, op, params, x, old, new, dtype):
        if old == new:
            return x
        if not old:
            return self.put(depth, f"tl.full({new}, {x}, {self.type(dtype)})")
        if not op.startswith("broadcast"):
            return self.put(depth, f"tl.reshape({x}, {new})")
        kept = params.get("broadcast_dimensions", range(len(new) - len(old), len(new)))
        index = ", ".join(":" if k in kept else "None" for k in range(len(new)))
        return self.put(depth, f"tl.broadcast_to({x if len(old) == len(new) else f'{x}[{index}]'}, {new})")

    def branches(self, depth, eqn, index, args):
        if len(eqn.params["branches"]) != 2:
            raise NotImplementedError("ReactiveKernels: a branch with more than two arms in a Triton kernel")
        names = [self.name() for _ in eqn.outvars]
        for test, arm in zip((f"if {index} != 0:", "else:"), reversed(eqn.params["branches"])):
            self.line(depth, test)
            for name, value in zip(names, self.closed(depth + 1, arm, args)):
                self.line(depth + 1, f"{name} = {value}")
        return names

    def loop(self, depth, params, x):
        first, last = params["cond_nconsts"], params["cond_nconsts"] + params["body_nconsts"]
        state = [self.put(depth, v) for v in x[last:]]

        def goes_on(at):
            return self.closed(at, params["cond_jaxpr"], x[:first] + state)[0]
        live = self.put(depth, goes_on(depth))
        self.line(depth, f"while {live}:")
        new = [self.put(depth + 1, v) for v in self.closed(depth + 1, params["body_jaxpr"], x[first:last] + state)]
        for name, value in zip(state, new):
            self.line(depth + 1, f"{name} = {value}")
        self.line(depth + 1, f"{live} = {goes_on(depth + 1)}")
        return state


_RK_TRITON_KERNELS = {}  # the compiled functions, by source


def _rk_has_triton():
    return _find_spec("jax_triton") is not None


def _rk_triton_call(kernel, inputs, outputs, block=None, warps=1):
    '''Run `kernel(*refs)` once for every `block` columns of `inputs`, or for every number of
    each input that is a vector; the arrays it fills, shaped as `outputs`.'''
    import jax_triton
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    arrays = [*inputs, *outputs]
    if block is None:
        lanes = max((a.shape[0] for a in arrays if a.shape), default=1)
        programs, lane = lanes, "tl.program_id(0)"
        refs = [_RKRef(k, (), a.dtype) for k, a in enumerate(arrays)]
        writer = _RKTritonWriter(lambda ref, row: f"r{ref} + lane" if arrays[ref].shape else f"r{ref}")
    else:
        lanes = inputs[0].shape[1]
        programs, lane = lanes // block, f"tl.program_id(0) * {block} + tl.arange(0, {block})"
        refs = [_RKRef(k, (a.shape[0], block), a.dtype) for k, a in enumerate(arrays)]
        writer = _RKTritonWriter(lambda ref, row: f"r{ref} + {row} * LANES + lane")
    writer.closed(1, jax.make_jaxpr(lambda: kernel(*refs))(), [])
    source = "\n".join([f"def rk_lane_kernel({', '.join(f'r{k}' for k in range(len(refs)))}, LANES: tl.constexpr):",
                        f"    lane = {lane}", *writer.lines, ""])
    if source not in _RK_TRITON_KERNELS:
        # Triton reads a function's source from its file; linecache answers for one that has none.
        file = f"<rk_lane_kernel {len(_RK_TRITON_KERNELS)} of {__name__}>"
        _linecache.cache[file] = (len(source), None, source.splitlines(True), file)
        scope = {"tl": tl, "libdevice": libdevice, "__name__": __name__}
        exec(compile(source, file, "exec"), scope)
        _RK_TRITON_KERNELS[source] = triton.jit(scope["rk_lane_kernel"])
    # Fused multiply-adds are Triton's default until 3.10.
    return jax_triton.triton_call(*inputs, kernel=_RK_TRITON_KERNELS[source], out_type=list(outputs),
                                  grid=(programs,), num_warps=warps, num_stages=1,
                                  backend_options={"enable_fp_fusion": True}, LANES=lanes)
