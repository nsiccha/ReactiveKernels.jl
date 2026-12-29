from contextvars import ContextVar as _ContextVar
from functools import wraps as _rk_wraps
from jax.extend.core import get_opaque_trace_state as _rk_trace_state


# A single Boolean on the device says whether all preceding checks passed.
# The context connects calls in one trace. Each map or conditional returns
# the flag explicitly, so none of its local tracers escape.
_RK_PASSED = _ContextVar("rk_passed", default=None)


def _rk_run_checks(f, passed, args, kwargs):
    token = _RK_PASSED.set((_rk_trace_state(), passed))
    try:
        return f(*args, **kwargs), _RK_PASSED.get()[1]
    finally:
        _RK_PASSED.reset(token)


def _rk_passed():
    state = _RK_PASSED.get()
    return state[1] if state is not None else True


def _rk_record(passed):
    # Other nested traces, e.g. a scan step, may read the enclosing
    # guard but cannot write a step's tracer into the enclosing function.
    state = _RK_PASSED.get()
    if state is not None and state[0] == _rk_trace_state():
        _RK_PASSED.set((state[0], passed))


@jax.custom_batching.custom_vmap
def _rk_has_lanes(inputs):
    # Under shard_map the flag must be able to vary on all the axes a
    # check can read, even in a branch without checks. Only the scalar
    # takes on the inputs' sharding. No input values are read.
    def like_input(active, x):
        return jax.lax.full_like(x, active, dtype=jnp.bool_, shape=())
    return jax.tree.reduce(like_input, inputs, jnp.bool_(True))


@_rk_has_lanes.def_vmap
def _rk_has_lanes_batch(axis_size, in_batched, inputs):
    return (_rk_has_lanes(inputs) if axis_size else jnp.bool_(False)), False


def _rk_check_order(f):
    @_rk_wraps(f)
    def run(*args, **kwargs):
        # A check of a shape can be constant over an empty caller's vmap.
        inputs = [x for x in jax.tree.leaves((args, kwargs)) if isinstance(x, jax.core.Tracer)]
        active = _rk_has_lanes(jax.lax.stop_gradient(inputs)) if inputs else True
        return _rk_run_checks(f, active, args, kwargs)[0]
    return run


def _rk_vmap(f, in_axes=0, out_axes=0):
    def run(*args):
        def cell(*xs):
            return _rk_run_checks(f, _rk_passed(), xs, {})
        value, passed = jax.vmap(cell, in_axes, (out_axes, None))(*args)
        _rk_record(passed)
        return value
    return run


@jax.custom_batching.custom_vmap
def _rk_all_passed(passed):
    return passed


@_rk_all_passed.def_vmap
def _rk_all_passed_batch(axis_size, in_batched, passed):
    return _rk_all_passed(jnp.all(jax.lax.optimization_barrier(passed))), False


def _rk_cond(predicate, yes, no, *args):
    # A vmap over an explicitly sharded predicate also batches the closed
    # operands of both branches. Give the incoming flag the same mesh.
    prior = jax.lax.full_like(predicate, _rk_passed(), dtype=jnp.bool_)
    def branch(f):
        return lambda *xs: _rk_run_checks(f, prior, xs, {})
    value, passed = jax.lax.cond(predicate, branch(yes), branch(no), *args)
    # An empty mapped predicate reduces to true. It must not re-enable
    # a later check on a shared input when the outer map has no lanes.
    _rk_record(jnp.logical_and(prior, _rk_all_passed(passed)))
    return value
