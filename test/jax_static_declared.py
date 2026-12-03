# A prepared `StaticInt` of a Bool or sized integer keeps its declared dtype
# through jax.jit arguments, pytrees, copies and pickles, and the functions'
# declared-argument checks still refuse a value of another type
# (test_jax_prepared_scalar_types.jl). A sized integer read only in arithmetic
# is a traced NumPy scalar of its declared dtype, checked the same way.
import copy, importlib.util, pickle, sys
import numpy as np


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[tag] = m  # pickle finds a class by its module's name
    spec.loader.exec_module(m)
    return m


boolean, sized = load(sys.argv[1], "rk_bool"), load(sys.argv[2], "rk_sized")
import jax


def refuses(call, message):
    try:
        call()
    except ValueError as e:
        assert message in str(e), str(e)
    else:
        raise AssertionError("accepted a value that is not " + message)


StaticInt = boolean.StaticInt
valid = boolean.prepare_data(valid=True)["valid"]
assert type(valid) is StaticInt and int(valid) == 1 and valid.declared_dtype == np.bool_
assert repr(valid) == "StaticInt(1, 'bool')"
assert repr(StaticInt(4)) == "StaticInt(4)" and StaticInt(4).declared_dtype is None
for other in (copy.copy(valid), copy.deepcopy(valid), pickle.loads(pickle.dumps(valid)),
              jax.tree_util.tree_map(lambda x: x, valid)):
    assert type(other) is StaticInt and other == 1 and other.declared_dtype == np.bool_, repr(other)
# A pytree node without leaves: static under jax.jit, retraced for a new value.
assert jax.tree_util.tree_leaves(valid) == []
for flag, expected in ((True, 3.4), (False, 1.7)):
    prepared = boolean.prepare_data(valid=flag)
    assert abs(float(jax.jit(boolean.kernel)(1.7, **prepared)) - expected) < 1e-12
# Converted to the declared dtype as a prepared array is; out of range refused.
assert StaticInt(3, "int32") == 3 and StaticInt(np.int64(2), "uint8").declared_dtype == np.uint8
try:
    StaticInt(-1, "uint8")
except OverflowError:
    pass
else:
    raise AssertionError("StaticInt(-1, 'uint8') accepted")

# The checks read the declared dtype, not the `int`: an undeclared StaticInt
# is the default integer, so a Bool formal refuses it.
refuses(lambda: boolean.kernel(1.7, valid=StaticInt(1)), "requires Bool")
refuses(lambda: boolean.kernel(1.7, valid=StaticInt(1, "int32")), "requires Bool")
refuses(lambda: boolean.kernel(1.7, valid=np.int32(1)), "requires Bool")
assert abs(float(boolean.kernel(1.7, valid=StaticInt(1, "bool"))) - 3.4) < 1e-12
raw = dict(n=3, m=2, k=5)
prepared = sized.prepare_data(**raw)
assert [type(prepared[x]) for x in "nmk"] == [np.int32, np.uint8, np.int64], prepared
assert abs(float(sized.kernel(1.7, **prepared)) - (3 * 1.7 + 2 * 1.7**2 + 5 * 1.7**3)) < 1e-9
# Out of the declared dtype's range: refused while preparing, as a StaticInt is.
try:
    sized.prepare_data(**{**raw, "m": -1})
except OverflowError:
    pass
else:
    raise AssertionError("m = -1 accepted for UInt8")
refuses(lambda: sized.kernel(1.7, **{**prepared, "n": np.int64(3)}), "requires Int32")
refuses(lambda: sized.kernel(1.7, **{**sized.prepare_data(**raw), "n": StaticInt(3)}), "requires Int32")
refuses(lambda: sized.kernel(1.7, **{**sized.prepare_data(**raw), "m": StaticInt(2, "int8")}), "requires UInt8")
print("ok")
