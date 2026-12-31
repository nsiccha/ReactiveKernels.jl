module JAXGatheredCheckTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")

# The runtime checks in one straight run of a function's code are reported
# once, by the first that failed, which is the error Julia throws.
@kernel gathered(x::Float64, y::Float64, w::Vector{Float64}) = begin
    double = x > 0 ? 2x : throw(ArgumentError("x is not positive"))
    scaled = y > 1 ? double * y : throw(ArgumentError("y is not above one"))
    root = sqrt(3.0 + scaled - x * y)
    total = root + w[floor(Int, y)] * x
    return total
end
# A loop whose number of steps is a value of the program: after a failed check
# that number can be anything, so the check is reported before the loop.
@traceable function countdown(n::Float64, x::Float64)
    n < 50 || throw(ArgumentError("too many steps"))
    x > 0 || throw(ArgumentError("x is not positive"))
    left, total = n, 0.0
    while left > 0
        total += x * left
        left -= 1
    end
    total > 1 || throw(ArgumentError("total too small"))
    total < 1e6 || throw(ArgumentError("total too large"))
    total
end
@kernel counted(n::Float64, x::Float64) = begin
    total = countdown(n, x)
    return total
end
# The helper reports its own check, after the two before it.
@traceable function positive_log(x::Float64)
    x > 0 || throw(ArgumentError("log of a number that is not positive"))
    log(x)
end
@kernel nested(x::Float64, ys::Vector{Float64}) = begin
    a = x < 10 ? x : throw(ArgumentError("x is too large"))
    b = a > -10 ? a + 1 : throw(ArgumentError("x is too small"))
    logs = plate(ys) do y
        positive_log(y - b)
    end
    total = sum(logs)
    return total
end
# A read in a branch may be of an array without entries, which is decided while
# JAX traces. The inner branch has two checks, under a condition that reads `w`.
@kernel guarded(v::Vector{Float64}, w::Vector{Float64}, i::Int) = begin
    total = v[i] > 1 ? (w[i] > 1 ? w[i + 1] * v[i + 1] : 0.0) : 0.0
    return total
end
# `first` and `last` bring the check that `w[i]` and `v[i]` have beside them.
@kernel ends(v::Vector{Float64}, w::Vector{Float64}, i::Int) = begin
    a = first(v) * w[i]
    total = a + last(w) * log(v[i])
    return total
end
# The functions of a module return from `if` blocks at the end of the shared code.
@kernel entries(x::Float64, y::Float64) = begin
    double = x > 0 ? 2x : throw(ArgumentError("x is not positive"))
    scaled = y > 1 ? double * y : throw(ArgumentError("y is not above one"))
    more = scaled + 1
end

# With a single element the check in the map can still fail first under
# jit. Its result depends only on the shape, the other check on a value.
@traceable function before_map(x::Float64, v::Vector{Float64}, w::Vector{Float64})
    t = log(-x)
    s = sum((x * w[2] * a for a in v); init = 0.0)
    t + s
end
@traceable function after_map(x::Float64, v::Vector{Float64}, w::Vector{Float64})
    s = sum((x * w[2] * a for a in v); init = 0.0)
    t = log(-x)
    t + s
end
@traceable function after_branch(x::Float64, v::Vector{Float64}, w::Vector{Float64})
    s = sum((a > 0 ? x * w[2] * a : 0.0 for a in v); init = 0.0)
    t = log(-x)
    t + s
end
@traceable function after_selection(x::Float64, v::Vector{Float64}, w::Vector{Float64})
    kept = v[x .* v .> 0.0]
    s = sum(map(a -> a * x * w[2], kept))
    t = log(-x)
    s + t
end
@kernel mapped(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    y = before_map(x, v, w)
    z = after_map(x, v, w)
    b = after_branch(x, v, w)
    c = after_selection(x, v, w)
end

message(f, args...) = try f(args...) catch e; e isa ArgumentError ? e.msg : string(nameof(typeof(e))) end
# The function `name` of a module, and how many reports of checks it has.
body(source, name) = match(Regex("^def $name\\(.*?(?=^def |\\z)", "ms"), string(source)).match
reports(text) = count("_rk_check(", text)

@testset "first failure across a map" begin
    have = (:x, :v, :w)
    functions = (before = :y, after = :z, guarded = :b, selected = :c)
    source = jax_source(mapped; have, functions)
    for (name, want) in pairs(functions)
        native = prepare(mapped; have, want)
        @test message(native, 2.0, [1.0], [1.0]) == (name === :before ? "DomainError" : "BoundsError")
        @test native(-2.0, Float64[], [1.0]) ≈ log(2.0)
    end
    @test jax_has_checks(source)
    # Other files look for a branch or a map in the model alone (`model_code`).
    text, own = string(source), model_code(source)
    @test occursin("\ndef _rk_vmap(", text) && occursin("\ndef _rk_cond(", text)
    @test occursin("jax.vmap(", own) && occursin("jax.lax.cond(", own)
    @test !occursin(r"_rk_(vmap|cond)\(|jax\.vmap\(cell, in_axes|jax\.lax\.cond\(predicate, ", own)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            write(joinpath(dir, "mapped.py"), source)
            write(joinpath(dir, "driver.py"), raw"""
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
import numpy as np
import mapped

def fails(expected, run, *args):
    try:
        jax.block_until_ready(run(*args))
        jax.effects_barrier()
    except Exception as error:
        assert expected in str(error), (expected, str(error))
    else:
        raise AssertionError(expected)

one, two = jnp.ones(1), jnp.ones(2)
for f in mapped.before, mapped.after, mapped.guarded:
    both = "DomainError" if f is mapped.before else "BoundsError"
    for run, grad in ((f, False), (jax.jit(f), False), (jax.jit(jax.grad(f)), True)):
        fails(both, run, 2., one, one)
        fails("DomainError", run, 2., one, two)
        fails("BoundsError", run, -2., one, one)
        np.testing.assert_allclose(run(-2., one, two), 0.5 if grad else np.log(2.) - 2.)
        np.testing.assert_allclose(run(-2., one[:0], one), -0.5 if grad else np.log(2.))
    batch = jax.jit(jax.vmap(jax.grad(jax.checkpoint(f)), in_axes=(0, None, None)))
    fails(both, batch, jnp.array([2.]), one, one)
    assert batch(one[:0], one, one).shape == (0,)
    np.testing.assert_allclose(batch(-two, one, two), 0.)

# The map reports only active failures, even inside a batched branch.
guarded = jax.jit(mapped.guarded)
np.testing.assert_allclose(guarded(-2., -one, one), np.log(2.))
fails("DomainError", guarded, 2., -one, one)
fails("BoundsError", guarded, 2., jnp.array([-1., 1.]), one)

# The map lives inside a helper that skips the computation if the mask
# selects nothing. Only an active map can fail before the logarithm.
for run, grad in ((mapped.selected, False), (jax.jit(mapped.selected), False),
                  (jax.jit(jax.grad(mapped.selected)), True)):
    fails("BoundsError", run, 2., one, one)
    fails("DomainError", run, 2., -one, one)
    np.testing.assert_allclose(run(-2., one, one), -0.5 if grad else np.log(2.))
    np.testing.assert_allclose(run(-2., -one, two), -1.5 if grad else np.log(2.) + 2.)

# The logarithm reads the shared x. With no lanes, even that check is inactive.
for f in (mapped.selected, jax.grad(mapped.selected)):
    batch = jax.jit(jax.vmap(f, in_axes=(None, 0, None)))
    assert jax.block_until_ready(batch(2., jnp.empty((0, 1)), one)).shape == (0,)

# A single device suffices to check a named mesh. The flag must accept
# a batch on that mesh and the empty arm must preserve manual axes.
specs = (P("d"), P("d", None), P())
vals = (-2. * two, jnp.array([[-1.], [1.]]), two)
mesh = jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,))
with jax.set_mesh(mesh):
    inputs = [jax.device_put(x, NamedSharding(mesh, s)) for x, s in zip(vals, specs)]
    for f, expected in ((mapped.selected, [np.log(2.) + 2., np.log(2.)]),
                        (jax.grad(mapped.selected), [-1.5, -0.5])):
        batch = jax.vmap(f, in_axes=(0, 0, None))
        np.testing.assert_allclose(jax.jit(batch)(*inputs), expected)

def local(x, v, w):
    return jnp.reshape(mapped.selected(x[0], v[0], w), (1,))
mesh = jax.make_mesh((1,), ("d",), axis_types=(AxisType.Auto,))
manual = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=P("d"))
np.testing.assert_allclose(jax.jit(manual)(*vals), [np.log(2.) + 2.])
""")
            @test rk_jax_passes(`$(joinpath(dir, "driver.py"))`)
        end
    end
end

@testset "the checks of a straight run of code are reported once" begin
    source = jax_source(gathered; have = (:x, :y, :w), want = :total)
    text = body(source, "kernel")
    @test reports(text) == 1
    @test occursin(r"_rk_check\(\(holds[^\n]*\(\"x is not positive\", \"y is not above one\", \"DomainError", text)
    @test jax_has_checks(source)
    counted_source = jax_source(counted; have = (:n, :x), want = :total)
    # Two before the loop, two after it.
    loop = body(counted_source, "countdown")
    at = first.(findall("_rk_check((holds", loop))
    @test length(at) == reports(loop) == 2
    @test at[1] < first(findfirst("while_loop(", loop)) < at[2]
    nested_source = jax_source(nested; have = (:x, :ys), want = :total)
    # Reported before the plate, whose cells report their own check.
    text = body(nested_source, "kernel")
    @test first(findfirst("_rk_check((holds", text)) < first(findfirst("logs = ", text))
    # One in the kernel and one in each branch.
    guarded_source = jax_source(guarded; have = (:v, :w, :i), want = :total)
    @test reports(body(guarded_source, "kernel")) == 3
    ends_source = jax_source(ends; have = (:v, :w, :i), want = :total)
    @test reports(body(ends_source, "kernel")) == 1
    # Both checks are reported before the first function returns.
    entries_source = jax_source(entries; have = (:x, :y), functions = (scaled = :scaled, more = :more))
    text = string(entries_source)
    @test count("_rk_check((holds", text) == 1
    @test first(findfirst("_rk_check((holds", text)) < first(findfirst("if _entry == ", text))
    @test ReactiveKernelsJAX._jax_returns(["if a:", "    if b:", "        return c"])
    @test !ReactiveKernelsJAX._jax_returns(["if a:", "    def f(b):", "        return b", "    c = f(a)"])
    @test ReactiveKernelsJAX._jax_returns(["if a:", "    def f(b):", "        return b", "    return f(a)"])
    # The other modes read nothing on the host, and keep each check.
    for mode in (:checkify, :debug_check)
        other = string(jax_source(gathered; have = (:x, :y, :w), want = :total, runtime_checks = mode))
        @test count(r"^    _rk_check\("m, other) >= 4 && !occursin("_rk_check((holds", other)
    end

    w = [0.5, 0.25]
    points = [(1.0, 1.5), (1.0, 2.5), (-1.0, 1.5), (1.0, 0.5), (-1.0, 0.5), (40.0, 9.0), (-1.0, 9.0), (1.0, NaN)]
    native = prepare(gathered; have = (:x, :y, :w), want = :total)
    expected = [message(native, x, y, w) for (x, y) in points]
    @test expected[3:5] == ["x is not positive", "y is not above one", "x is not positive"]
    steps = prepare(counted; have = (:n, :x), want = :total)
    runs = [(3.0, 1.0), (1e18, 1.0), (1e18, -1.0), (3.0, -1.0), (1.0, 0.5), (40.0, 1e5)]
    counts = [n > 50 ? "too many steps" : message(steps, n, x) for (n, x) in runs]
    cells = prepare(nested; have = (:x, :ys), want = :total)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        @test cells(1.0, [3.0, 4.0]) ≈ rk_jax_evaluate(nested_source, "kernel", (1.0, [3.0, 4.0])).value
        mktempdir() do dir
            write(joinpath(dir, "gathered.py"), source)
            write(joinpath(dir, "nested.py"), nested_source)
            write(joinpath(dir, "counted.py"), counted_source)
            write(joinpath(dir, "guarded.py"), guarded_source)
            write(joinpath(dir, "entries.py"), entries_source)
            rows(ps, es) = "[" * join(("(" * join(_rk_py.((p..., e)), ", ") * ")" for (p, e) in zip(ps, es)), ", ") * "]"
            write(joinpath(dir, "cases.py"), "POINTS = " * rows(points, expected) * "\nRUNS = " * rows(runs, counts) * "\n")
            write(joinpath(dir, "driver.py"), raw"""
import faulthandler, re
import jax
import jax.numpy as jnp
import numpy as np
import gathered, counted, guarded, entries, nested
from cases import POINTS, RUNS

w = jnp.array([0.5, 0.25])
f = lambda x, y: gathered.kernel(x, y, w)

def outcome(run, *args):
    try:
        value = jax.block_until_ready(run(*args))
        jax.effects_barrier()
        return value
    except Exception as e:
        found = re.search(r"ValueError: (\w+Error|[\w ]+)", str(e))
        assert found, str(e)
        return found[1]

def callbacks(x):
    if hasattr(x, "eqns"):
        return sum((e.primitive.name == "debug_callback") + callbacks(e.params) for e in x.eqns)
    if hasattr(x, "jaxpr"):
        return callbacks(x.jaxpr)
    values = x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()
    return sum(map(callbacks, values))

def trajectory(x, y):
    # A failure at the second of three steps.
    def step(total, k):
        at = jnp.where(k == 1, x, 1.0), jnp.where(k == 1, y, 1.5)
        return total + jax.grad(f)(*at), None
    return jax.lax.scan(step, 0.0, jnp.arange(3))[0]

transforms = {
    "eager": f, "jit": jax.jit(f), "grad": jax.jit(jax.grad(f)), "scan": jax.jit(trajectory),
    "vmap": lambda x, y: jax.jit(jax.vmap(f))(jnp.array([1.0, x]), jnp.array([1.5, y])),
    "vmap(grad)": lambda x, y: jax.jit(jax.vmap(jax.grad(f)))(jnp.array([1.0, x]), jnp.array([1.5, y])),
    "vmap(scan)": lambda x, y: jax.jit(jax.vmap(trajectory))(jnp.array([1.0, x]), jnp.array([1.5, y])),
}
for x, y, expected in POINTS:
    for name, run in transforms.items():
        got = outcome(run, x, y)
        if isinstance(expected, str):
            assert got == expected, (name, x, y, got, expected)
        else:
            assert not isinstance(got, str), (name, x, y, got)
            if name in ("eager", "jit"):
                np.testing.assert_allclose(got, expected, rtol=1e-13)
for name, plus in (("scaled", 0.0), ("more", 1.0)):
    for run in (getattr(entries, name), jax.jit(getattr(entries, name))):
        assert outcome(run, 2.0, 1.5) == 6.0 + plus, name
        assert outcome(run, 2.0, 0.5) == "y is not above one", name
        assert outcome(run, -1.0, 0.5) == "x is not positive", name
# The two gathered checks precede the helper inside the plate.
for run in (jax.jit(nested.kernel), jax.jit(jax.grad(nested.kernel))):
    assert outcome(run, 11., jnp.array([1.])) == "x is too large"
    assert outcome(run, -11., jnp.array([-12.])) == "x is too small"
    assert outcome(run, 1., jnp.array([1.])) == "log of a number that is not positive"
# One read on the host for all checks, also of a batched gradient.
assert callbacks(jax.make_jaxpr(f)(1.0, 1.5)) == 1
assert callbacks(jax.make_jaxpr(jax.vmap(jax.grad(f)))(jnp.ones(3), jnp.full(3, 1.5))) == 1
# Lanes that fail different checks: the first check in the program's order.
assert outcome(jax.jit(jax.vmap(f)), jnp.array([1.0, -1.0]), jnp.array([0.5, 1.5])) == "x is not positive"
# Without lanes nothing is checked.
assert jax.vmap(f)(jnp.zeros(0), jnp.zeros(0)).shape == (0,)

def read(run, *args):
    try:
        value = jax.block_until_ready(run(*args))
        jax.effects_barrier()
        return np.asarray(value).tolist()
    except Exception as e:
        found = re.search(r"BoundsError: (index outside|attempt to access an empty axis)", str(e))
        assert found, str(e)
        return found[1]

lanes = jax.vmap(guarded.kernel, in_axes=(None, None, 0))
outside, empty = "index outside", "attempt to access an empty axis"
for v, u, i, expected in (([2, 3], [2, 3], 1, 9.0), ([2, 3], [2, 3], 2, outside), ([2], [2, 3], 1, outside),
                          ([2, 3], [], 1, empty), ([0.5, 3], [], 1, 0.0), ([2, 3], [0.5], 1, 0.0),
                          ([2, 0.5], [2, 3], [1, 2], [1.5, 0.0]), ([2, 3], [2, 3], [1, 2], outside)):
    run = lanes if isinstance(i, list) else guarded.kernel
    args = jnp.array(v, float), jnp.array(u, float), jnp.array(i)
    for call in (run, jax.jit(run)):
        got = read(call, *args)
        assert got == expected, (v, u, i, got, expected)

# An endless loop that starts must not keep the tests waiting.
faulthandler.dump_traceback_later(300, exit=True)
for n, x, expected in RUNS:
    # Without `jax.jit` a check raises where it stands, before an endless loop.
    for run in (counted.kernel, jax.jit(counted.kernel)) if n < 50 else (counted.kernel,):
        got = outcome(run, n, x)
        assert got == expected if isinstance(expected, str) else abs(got - expected) < 1e-9, (n, x, got, expected)
""")
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "driver.py"))`; stdout, stderr))
        end
    end
end
end
