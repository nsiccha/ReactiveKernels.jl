module JAXPreparedDataTests
# `prepare_data` returns `PreparedData`: a read-only mapping whose JAX pytree
# is one flat array per dtype, so a jitted function that takes the prepared
# data as an argument passes a few arrays instead of one per prepared value
# (snag `data-as-argument-73d58747`).
using ReactiveKernels, Test
include("jax_python.jl")

@kernel prepared_rows(w::Float64, x::Vector{Vector{Float64}}, k::Vector{Int}, s::Float64) = begin
    totals = plate(x) do row
        sum(w .* row .- exp.(w .* row) ./ 4)
    end
    score = sum(totals) + s * sum(k) * w
end

@testset "prepare_data returns PreparedData, packed one array per dtype" begin
    have = (:w, :x, :k, :s)
    data = (; x = [[0.5, -1.0], Float64[], [2.0, 0.25, -0.5]], k = [1, 2, 3], s = 0.75)
    src = jax_source(prepared_rows; have, data, functions = (score = :score,))
    @test occursin("\nclass PreparedData(collections.abc.Mapping):", src.text)
    @test occursin("\nimport collections.abc\n", src.text)
    @test occursin(r"\n    return PreparedData\(", src.text)
    @test occursin("-> PreparedData:", src.text)
    # A Python number passed through as data is packed at the dtype PREPARED
    # declares for it, the module's float type in a float32 module (decision `1y10hhp`).
    @test occursin(r"\n_RK_PREPARED_SCALARS = \{[^\n]*\"s\": \"float64\"", src.text)
    src32 = jax_source(prepared_rows; have, data, functions = (score = :score,), float_type = Float32)
    @test occursin(r"\n_RK_PREPARED_SCALARS = \{[^\n]*\"s\": \"float32\"", src32.text)
    native = prepare(prepared_rows; have, want = :score)
    w = 0.3
    expected = native(w, data.x, data.k, data.s)
    h = 1e-6
    slope = (native(w + h, data.x, data.k, data.s) - native(w - h, data.x, data.k, data.s)) / 2h
    rows = "[" * join(("[" * join(repr.(r), ", ") * "]" for r in data.x), ", ") * "]"
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "rows.py"), src)
            write(joinpath(dir, "check.py"), """
import copy, numpy as np, jax, jax.numpy as jnp
import rows
x = [np.array(r, dtype=np.float64) for r in $rows]
prepared = rows.prepare_data(x=x, k=np.array($(repr(data.k))), s=$(data.s))
assert isinstance(prepared, rows.PreparedData), type(prepared)
names = list(prepared)
# PREPARED describes a ragged input once; prepare_data also returns its padded parts.
assert set(rows.PREPARED) <= set(names), (names, list(rows.PREPARED))
leaves = jax.tree_util.tree_leaves(prepared)
plain = dict(prepared)
assert len(leaves) < len(jax.tree_util.tree_leaves(plain)), (len(leaves), len(jax.tree_util.tree_leaves(plain)))
# One array per dtype, the Python-float data input `s` included.
assert all(isinstance(l, np.ndarray) for l in leaves), leaves
assert len(set(l.dtype for l in leaves)) == len(leaves), [l.dtype for l in leaves]
assert type(prepared["s"]) is float and prepared["s"] == $(data.s)
traced = jax.jit(lambda d: d["s"])(prepared)
assert traced.dtype == np.float64 and not traced.weak_type, (traced.dtype, traced.weak_type)
expected, slope = $(expected), $(slope)
vg = jax.value_and_grad(lambda w, d: rows.score(w, **d))
for data in (prepared, plain, jax.device_put(prepared), jax.tree_util.tree_map(np.asarray, prepared),
             copy.deepcopy(prepared)):
    value, grad = jax.jit(vg)(0.3, data)
    assert np.isclose(value, expected, rtol=1e-12, atol=1e-12), (value, expected)
    assert np.isclose(grad, slope, rtol=1e-6), (grad, slope)
    np.testing.assert_allclose(jax.jit(jax.vmap(vg, in_axes=(0, None)))(jnp.array([0.3, 0.3]), data)[0], expected, rtol=1e-12)
# A read inside a branch or a loop body belongs to that body's trace, also when it is
# the first one: what follows reads the data again (snag `prepared-data-fi-11c6b209`).
def branches(w, d):
    w = jax.lax.cond(w > 0, lambda: w + 0.01 * rows.score(w, **d), lambda: w)
    return jax.lax.cond(w < 9, lambda: w + rows.score(w, **d), lambda: w)
def loop(w, d):
    step = lambda s: (s[0] + 1, s[1] + 0.01 * rows.score(s[1], **d))
    w = jax.lax.while_loop(lambda s: s[0] < 2, step, (0, w))[1]
    return w + rows.score(w, **d)
start = jnp.float64(0.3)
unread = lambda: jax.tree_util.tree_map(np.asarray, prepared)
for f in (branches, loop):
    want = jax.jit(f)(start, plain)
    np.testing.assert_allclose(jax.jit(f)(start, unread()), want, rtol=1e-12)
    data = unread()
    np.testing.assert_allclose(jax.jit(f).lower(start, data).compile()(start, data), want, rtol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.vmap(f, in_axes=(0, None)))(start[None], unread())[0], want, rtol=1e-12)
# So does a read of device arrays that two jitted functions close over.
held = jax.device_put(prepared)
for scale in (1.0, 2.0):
    np.testing.assert_allclose(jax.jit(lambda w: scale * rows.score(w, **held))(start), scale * expected, rtol=1e-12)
# Values are the dict's, as read-only views of the packed arrays.
for name in names:
    for a, b in zip(jax.tree_util.tree_leaves(prepared[name]), jax.tree_util.tree_leaves(plain[name])):
        assert np.array_equal(a, b) and np.asarray(a).dtype == np.asarray(b).dtype, name
# Inside a trace, a packed value of two or more dimensions is read with the row-major
# layout an argument has, not left to XLA (snag `packed-preparedd-20adb5a4`); a scalar
# or vector needs no pin. The traced reads equal the dict's values.
wide = sum(np.ndim(l) >= 2 for l in jax.tree_util.tree_leaves(plain) if isinstance(l, np.ndarray))
assert wide >= 1, "the toy's prepared data should hold an array of two or more dimensions"
lowered = jax.jit(lambda d: dict(d)).lower(prepared)
assert lowered.as_text().count("@LayoutConstraint") == wide, (lowered.as_text().count("@LayoutConstraint"), wide)
for a, b in zip(jax.tree_util.tree_leaves(jax.jit(lambda d: dict(d))(prepared)), jax.tree_util.tree_leaves(plain)):
    assert np.array_equal(np.asarray(a), np.asarray(b)), (a, b)
np.testing.assert_allclose(jax.jit(rows.score)(0.3, **prepared), expected, rtol=1e-12)
try:
    prepared[names[0]] = 1
    raise AssertionError("assigning into PreparedData should raise")
except TypeError:
    pass
try:
    next(v for v in prepared.values() if isinstance(v, np.ndarray) and v.size)[...] = 0
    raise AssertionError("a prepared array should be read-only")
except ValueError:
    pass
edited = rows.PreparedData({**prepared, "s": 2.0})
assert edited["s"] == 2.0 and type(edited["s"]) is float and isinstance(edited, rows.PreparedData)
assert len(jax.tree_util.tree_leaves(edited)) == len(leaves)
print("PREPARED_DATA_CHECKED")
""")
            out = read(Cmd(`$RK_JAX_PYTHON check.py`; dir), String)
            @test occursin("PREPARED_DATA_CHECKED", out)
        end
    end
end

end
