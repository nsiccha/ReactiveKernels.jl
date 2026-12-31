module JAXRowBoundsTests
using ReactiveKernels, Test
include("jax_python.jl")

# A read `rows[k]` of the rows that a kernel computes has Julia's bounds check.
# JAX clamps an index past the end and counts a negative one from the end, so
# without the check another row's values come back.
const V = Vector{Float64}
@traceable function rowbounds_loop(rows::Vector{Vector{Float64}})
    s = 0.0
    for i in eachindex(rows)
        s += sum(rows[i])
    end
    s
end
@traceable function rowbounds_live(rows::Vector{Vector{Float64}}, k::Int)
    s = 0.0
    for _ in 1:3
        s += sum(rows[k])
    end
    s
end
# Indices that a function receives.
@traceable rowbounds_given(s::V, w::V, ids) = sum(map(i -> sqrt(s[i]) * w[i], ids))
@traceable function rowbounds_walk(rows::Vector{Vector{Float64}}, ids)
    s = 0.0
    for i in ids
        s += sum(rows[i])
    end
    s
end
@kernel rowbounds_reads(x::V, y::V, k::Int, ks::Vector{Int}, use::Bool) = begin
    rows = map(v -> v .* y, x)
    # As many rows as entries are positive: a number that is data.
    some = map(v -> v .* y, x[x .> 0])
    rowk = sum(rows[k])
    row2 = sum(rows[2])
    getk = sum(getindex(rows, k))
    armk = use ? sum(rows[k]) : -1.0
    livek = rowbounds_live(rows, k)
    somek = sum(some[k])
    some1 = sum(some[1])
    someend = sum(some[end])
    rowks = sum(map(sum, rows[ks]))
    getks = sum(map(sum, getindex(rows, ks)))
    armks = use ? sum(map(sum, rows[ks])) : -1.0
    someks = sum(map(sum, some[ks]))
    # Two checks with different messages: the first that fails is reported.
    early = y[k] + sum(map(sum, some[ks]))
    late = sum(map(sum, some[ks])) + y[k]
    # Every index names a row.
    each = rowbounds_loop(rows)
    eachsome = rowbounds_loop(some)
    mapeach = sum(map(i -> sum(rows[i]), eachindex(rows)))
    mapsome = sum(map(i -> sum(some[i]), eachindex(some)))
    doteach = sum((i -> sum(rows[i])).(eachindex(rows)))
    dotsome = sum((i -> sum(some[i])).(eachindex(some)))
    compeach = sum([sum(rows[i]) for i in eachindex(rows)])
    compsome = sum([sum(some[i]) for i in eachindex(some)])
    nestsome = sum(map(i -> sum([sum(some[i]) * sum(some[j]) for j in eachindex(some)]), eachindex(some)))
    # Another index of such a map can miss, and its last elements repeat one that Julia reads.
    before = sum(map(i -> i > 1 ? sum(some[i - 1]) : 0.0, eachindex(some)))
    odd = sum(map(i -> sum(rows[2 * i - 1]), eachindex(some)))
    entries = x[x .> 0]
    plain = sum(map(i -> entries[i], eachindex(entries)))
    dotplain = sum((i -> entries[i]).(eachindex(entries)))
    # Indices with a name. `short` can have fewer entries than `entries` stores.
    ids = eachindex(entries)
    idr = eachindex(some)
    idf = eachindex(rows)
    short = y[1:2]
    named = sum(map(i -> sqrt(entries[i]) * short[i], ids)) + sum(map(i -> entries[i]^2, ids))
    dotnamed = sum((i -> sqrt(entries[i]) * short[i]).(ids)) + sum(ids)
    compnamed = sum([sqrt(entries[i]) * short[i] for i in ids]) + sum(ids)
    given = rowbounds_given(entries, short, ids) + rowbounds_given(entries, short, eachindex(entries))
    oddnamed = sum(map(i -> x[2 * i - 1], ids)) + sum(ids)
    missnamed = sum(map(i -> sum(some[i + 1]), idr)) + sum(idr)
    rowsnamed = sum(map(i -> sum(some[i]), idr)) + sum([sum(some[i]) for i in idr]) + sum((i -> sum(some[i])).(idr))
    fullnamed = sum(map(i -> sum(rows[i]), idf)) + sum([sum(rows[i]) for i in idf]) + sum((i -> sum(rows[i])).(idf))
    walked = rowbounds_walk(rows, idf)
    walksome = rowbounds_walk(some, idr)
    # The inner `i` is another index.
    nested = sum(map(i -> sum([sum(rows[i]) for i in ks]) + sum(rows[i]), idf))
    # The indices of another array.
    mapx = sum(map(i -> sum(rows[i]), eachindex(x)))
    ends = sum(rows[1]) + sum(rows[end]) + sum(rows[begin])
end
# Subjects read the rows at prepared indices: in a scan whose history each returns, where `0`
# marks no visit, and in a helper's loop.
const VI = Vector{Vector{Int}}
@kernel function rowbounds_visits(gain::Float64, x::V, w::V, steps::VI)
    rows = map(v -> (gain * v) .* w, x)
    histories = plate(steps, Ref(rows)) do ks, table
        scan(ks, Ref(table); init = 0.0) do carry, i, t
            n = carry + (i > 0 ? sum(t[i]) : 1.0)
            (n, n)
        end
    end
    scores = plate(histories) do h
        sum(h)
    end
    total = sum(scores)
    return total
end
# Each subject computes its own rows, and the index depends on the position.
@kernel function rowbounds_moved(gain::Float64, x::V, w::V, steps::VI)
    histories = plate(steps, Ref(x), Ref(w), Ref(gain)) do ks, xs, ws, g
        rows = map(v -> (g * v) .* ws, xs)
        scan(ks, Ref(rows), Ref(g); init = 0.0) do carry, i, t, a
            n = carry + sum(t[ifelse(a > 1.0, i + 1, i)])
            (n, n)
        end
    end
    scores = plate(histories) do h
        sum(h)
    end
    total = sum(scores)
    return total
end
# A numerical failure in the step, or one before the scan where an index in it misses too.
@traceable function rowbounds_pivot(p)
    p > 0 || throw(ReactiveKernels.FactorizationFailure("the pivot is not positive"))
    sqrt(p)
end
@kernel function rowbounds_pivots(gain::Float64, x::V, w::V, steps::VI)
    scale = rowbounds_pivot(4.0 - gain)
    rows = map(v -> (gain * v) .* w, x)
    histories = plate(steps, Ref(rows), Ref(gain), Ref(scale)) do ks, table, g, c
        scan(ks, Ref(table), Ref(g), Ref(c); init = 0.0) do carry, i, t, a, b
            n = carry + b * rowbounds_pivot(sum(t[ifelse(a > 4.0, i + 1, i)]) + 1.0)
            (n, n)
        end
    end
    scores = plate(histories) do h
        sum(h)
    end
    total = sum(scores)
    return total
end
@traceable function rowbounds_step(rows::Vector{Vector{Float64}}, ks)
    s = 0.0
    for i in ks
        s += sum(rows[i]) * s + 1.0
    end
    s
end
@kernel function rowbounds_steps(gain::Float64, x::V, w::V, steps::VI)
    rows = map(v -> (gain * v) .* w, x)
    results = plate(steps, Ref(rows), Ref(gain)) do ks, table, g
        (g .* ks, rowbounds_step(table, ks))
    end
    scores = plate(results) do r
        sum(r[1]) + r[2]
    end
    total = sum(scores)
    return total
end
const HAVE = (:x, :y, :k, :ks, :use)
const CHECKED = (:rowk, :row2, :getk, :armk, :livek, :somek, :some1, :someend, :rowks, :getks, :armks, :someks, :early, :late)
const PROVED = (:each, :eachsome, :mapeach, :mapsome, :doteach, :dotsome, :compeach, :compsome, :nestsome, :rowsnamed, :fullnamed, :walked)
const NAMED = (:named, :dotnamed, :compnamed, :given)
const OTHERS = (:mapx, :before, :odd, :plain, :dotplain, :ends, :oddnamed, :missnamed, :nested, :walksome)
rowbounds_source(mode, want) = mode === :chains ?
    jax_source(rowbounds_reads; have = HAVE, functions = (; density = want), plate_layout = :chains) :
    jax_source(rowbounds_reads; have = HAVE, functions = (; density = want), runtime_checks = mode,
        (mode === :nan ? (; rejecting = (:density,)) : (;))...)
# The checks of the module's own functions, without those of its helpers.
index_checks(src) = count("\"BoundsError: index outside", src.text)

@testset "an index that can miss has one check, one that cannot has none" begin
    for want in CHECKED
        src = rowbounds_source(:raise, want)
        @test (want, index_checks(src), jax_has_checks(src)) == (want, want in (:early, :late) ? 2 : 1, true)
    end
    for want in PROVED
        src = rowbounds_source(:raise, want)
        @test (want, index_checks(src), jax_has_checks(src)) == (want, 0, false)
    end
    # That of `walksome` is of the position in `ids`, not of the row.
    for want in (:mapx, :oddnamed, :missnamed, :nested, :walksome)
        @test (want, index_checks(rowbounds_source(:raise, want))) == (want, 1)
    end
    # The first and the last row are missing only from a table without rows.
    src = rowbounds_source(:raise, :ends)
    @test index_checks(src) == 0 && jax_has_checks(src)
    # A JAX without our fork imports that module, and none that checks an index.
    for mode in (:nan, :checkify)
        @test !occursin("\n    raise ImportError(", rowbounds_source(mode, :ends).text)
        @test occursin("\n    raise ImportError(", rowbounds_source(mode, :rowks).text)
    end
end

@testset "subjects that read rows at prepared indices" begin
    have = (:gain, :x, :w, :steps)
    emit(kernel; kw...) = jax_source(kernel; have, want = :total, data = Base.tail(have), kw...)
    steps = emit(rowbounds_steps)
    # The loop carries its failure, also of a check that the prepared indices can rule out.
    @test occursin(r"if not \(1 <= _rk_min_steps and .*\): failed = jnp\.where\(", steps.text)
    if rk_jax_available()
        x, w = [0.7, -0.4, 1.3], [0.5, 1.1]
        nan = (; runtime_checks = :nan, rejecting = (:kernel,))
        for (kernel, src, first_steps) in (
                (rowbounds_visits, emit(rowbounds_visits), [2, 0, 3]),
                (rowbounds_visits, emit(rowbounds_visits; plate_layout = :chains), [2, 0, 3]),
                (rowbounds_visits, emit(rowbounds_visits; nan...), [2, 0, 3]),
                (rowbounds_steps, steps, [2, 1, 3]),
                (rowbounds_steps, emit(rowbounds_steps; plate_layout = :chains), [2, 1, 3]),
                (rowbounds_steps, emit(rowbounds_steps; nan...), [2, 1, 3]))
            native = prepare(kernel; have, want = :total)
            good, bad = [first_steps, Int[], [3, 3]], [first_steps, Int[], [3, 4]]
            r = rk_jax_evaluate(src, "kernel", (0.6, x, w, good); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.6, x, w, good)
            @test r.grad ≈ first(rk_fd_gradient(v -> native(v[1], x, w, good), [0.6])) rtol = 1e-6
            @test_throws BoundsError native(0.6, x, w, bad)
            missed() = rk_jax_evaluate(src, "kernel", (0.6, x, w, bad); prepare = :arguments).value
            if occursin("return _rk_in_band(_kernel", src.text)
                @test isnan(missed())
            else
                @test_throws "BoundsError: index outside" missed()
            end
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

# Python literals
python(x::Bool) = x ? "True" : "False"
python(::Nothing) = "None"
python(x::Real) = isfinite(x) ? repr(x) : "float(\"$x\")"
python(x::AbstractVector) = "[" * join(map(python, x), ", ") * "]"
python(x::Tuple) = "(" * join(map(python, x), ", ") * ",)"
const SCAN_DRIVER = raw"""
import importlib, math, sys
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
from cases import CASES
for name, (x, w, steps), good, bad in CASES:
    module, default = (importlib.import_module(name + layout) for layout in ("", "_default"))
    data = dict(x=np.array(x), w=np.array(w), steps=[np.array(s, int) for s in steps])
    prepared = module.prepare_data(**data)
    checked = module.checked_value_and_grad(module.kernel)
    for q, value, slope in good:
        got = jax.jit(checked)(q, **prepared)
        np.testing.assert_allclose(got[:2], (value, slope), rtol=1e-6, err_msg=name)
        assert int(got[2]) == 0, (name, got)
    for q, value in bad:
        assert (int(checked(q, **prepared)[2]) > 0) == math.isnan(value), (name, q)
    # Each chain reports its own failure and leaves the others as they are, also through
    # the caller's own function of the density, and as without the checkpoint.
    chains = [good[0], *((q, value, None) for q, value in bad), *good[1:]]
    kept = np.array([c[2] is not None for c in chains])
    for sign in (1, -1):
        def signed(m):
            return m.kernel if sign == 1 else lambda q, **p: -m.kernel(q, **p)
        bound = module.bind_gradient(signed(module), prepared)
        reference = default.bind_gradient(signed(default), default.prepare_data(**data))
        np.testing.assert_allclose(bound(jnp.array([good[0][0]])), ([sign * good[0][1]], [sign * good[0][2]]), rtol=1e-6, err_msg=name)
        positions = jnp.array([c[0] for c in chains])
        values, slopes = bound(positions)
        np.testing.assert_allclose(values, [sign * c[1] for c in chains], rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(values, reference(positions)[0], rtol=1e-6, err_msg=name)
        np.testing.assert_allclose(slopes[kept], [sign * c[2] for c in chains if c[2] is not None], rtol=1e-6, err_msg=name)
    # Plain `jax.grad` names what works.
    try:
        jax.grad(lambda q: module.kernel(q, **prepared))(good[0][0])
    except ValueError as e:
        assert "Use this module's checked_value_and_grad" in str(e), e
    else:
        raise AssertionError(name + ": update the guide, plain jax.grad works")
print("scans bind")
"""
@testset "a checked scan in a subject's checkpoint has a gradient" begin
    have = (:gain, :x, :w, :steps)
    emit(kernel; kw...) = jax_source(kernel; have, want = :total, data = Base.tail(have), kw...)
    nan = (; runtime_checks = :nan, rejecting = (:kernel,))
    named = "Use this module's checked_value_and_grad"
    @test occursin("return _rk_status_chains(", emit(rowbounds_pivots; plate_layout = :chains, nan...).text)
    for kernel in (rowbounds_visits, rowbounds_moved)
        # The check of the computed row is the only one, and it selects the fork.
        src = emit(kernel; plate_layout = :chains)
        @test index_checks(src) == 1 && occursin(ReactiveKernels._JAX_CHECKED_SCAN, src.text)
        @test first(jax_requirements(src)) == ReactiveKernels._JAX_FORK
        text = emit(kernel; plate_layout = :chains, nan...).text
        @test occursin("return _rk_status_chains(lambda p: density(p, **data), positions)", text) && occursin(named, text)
        # Without a checkpoint the binding is JAX's own gradient.
        text = emit(kernel; nan...).text
        @test !occursin("_rk_status_chains", text) && !occursin(named, text)
    end
    if rk_jax_available()
        x, w = [0.7, -0.4, 1.3], [0.5, 1.1]
        mktempdir() do dir
            cases = map((("visits", rowbounds_visits, [[2, 0, 3], Int[], [3, 3]], ()),
                         ("moved", rowbounds_moved, [[2, 1, 3], Int[], [3, 3]], (1.2,)),
                         ("pivots", rowbounds_pivots, [[2, 1, 3], Int[], [3, 3]], (2.0, 4.5)))) do (name, kernel, steps, failing)
                write(joinpath(dir, name * ".py"), emit(kernel; plate_layout = :chains, nan...))
                write(joinpath(dir, name * "_default.py"), emit(kernel; nan...))
                f = prepare(kernel; have, want = :total)
                good = [(q, f(q, x, w, steps), only(rk_fd_gradient(v -> f(v[1], x, w, steps), [q]))) for q in (0.6, 0.8)]
                bad = map(failing) do q
                    e = try f(q, x, w, steps) catch e; e end
                    @test e isa Union{BoundsError,ReactiveKernels.FactorizationFailure}
                    (q, e isa BoundsError ? NaN : -Inf)
                end
                "(\"$name\", " * python((x, w, steps)) * ", " * python(good) * ", " * python(collect(Any, bad)) * "),"
            end
            write(joinpath(dir, "cases.py"), "CASES = [\n" * join(cases, "\n") * "\n]\n")
            write(joinpath(dir, "driver.py"), SCAN_DRIVER)
            @test rk_jax_passes(`$(joinpath(dir, "driver.py")) $dir`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

const DRIVER = raw"""
import importlib, logging, math, sys
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jax.experimental import checkify
sys.path.insert(0, sys.argv[1])
# JAX logs each error of a callback before it raises it.
logging.disable(logging.CRITICAL)
from cases import CASES


def raised(call):
    # The call's value, or None where it raises the error of an index.
    try:
        value = jax.block_until_ready(call())
        jax.effects_barrier()
    except Exception as e:
        assert "BoundsError" in str(e), e
        return None
    return value


def outcome(module, mode, f, args):
    # The value, or None for the error of an index as this mode reports it.
    if mode in ("raise", "chains"):
        value = raised(lambda: f(*args))
        assert value is None or not math.isnan(value)
        return None if value is None else float(value)
    if mode == "nan":
        value, _, status = f(*args)
        if int(status) == 0:
            return float(value)
        assert math.isnan(value) and int(status) > 0, (value, status)
        try:
            module.raise_failed(int(status))
        except RuntimeError as e:
            assert "BoundsError: " in str(e), e
            return None
        raise AssertionError(f"status {status} has no error")
    error, value = f(*args)
    message = error.get()
    assert message is None or "BoundsError" in message, message
    return float(value) if message is None else None


def callee(module, mode):
    if mode == "nan":
        return module.checked_value_and_grad(module.density)
    return module.density if mode in ("raise", "chains") else checkify.checkify(module.density)


wrong = []
for name, mode, cases in CASES:
    module = importlib.import_module(f"{name}_{mode}")
    f = callee(module, mode)
    jitted = jax.jit(f)
    for (x, y, k, ks, use), want in cases:
        args = (jnp.array(x, float), jnp.array(y, float), k, jnp.array(ks, int), use)
        for g in (f, jitted) if mode == "raise" and name in ("rowk", "rowks", "someks") else (jitted,):
            got = outcome(module, mode, g, args)
            if not (got is None if want is None else got is not None and abs(got - want) < 1e-12):
                wrong.append((name, mode, "jit" if g is jitted else "eager", x, y, k, ks, use, got, want))
assert not wrong, "\n".join(map(str, wrong))

# An entry that the mask leaves out reaches no gradient: it is that of the others alone.
x, y, ks = jnp.array([2.0, -1.0, 3.0]), jnp.array([0.5, 2.0, 1.0]), jnp.array([1, 1])
for name in ("named", "dotnamed", "compnamed", "given"):
    slope = jax.grad(importlib.import_module(f"{name}_raise").density)
    few = slope(x[jnp.array([0, 2])], y, 1, ks, True)
    np.testing.assert_allclose(slope(x, y, 1, ks, True), [few[0], 0.0, few[1]], err_msg=name)
    np.testing.assert_array_equal(slope(-abs(x), y, 1, ks, True), jnp.zeros(3), err_msg=name)

# One lane of a map misses; the others keep their values, and valid indices their gradients.
x, y, ks = jnp.array([2.0, 2.5, -7.0]), jnp.array([0.5, 2.0, 1.0]), jnp.array([1, 3])
rowk, rowks = (importlib.import_module(f"{name}_nan") for name in ("rowk", "rowks"))
value, grads, status = jax.jit(jax.vmap(lambda k: rowk.checked_value_and_grad(rowk.density)(x, y, k, ks, True)))(jnp.array([1, 0, 3, 4]))
np.testing.assert_allclose(value, [7.0, np.nan, -24.5, np.nan])
assert [int(s) != 0 for s in status] == [False, True, False, True], status
value, grads, status = jax.jit(jax.vmap(lambda k: rowks.checked_value_and_grad(rowks.density)(x, y, 1, k, True)))(jnp.array([[1, 3], [1, 0], [2, 2], [4, 1]]))
np.testing.assert_allclose(value, [-17.5, np.nan, 17.5, np.nan])
assert [int(s) != 0 for s in status] == [False, True, False, True], status
for k in (1, 2, 3):
    np.testing.assert_allclose(jax.grad(rowk.density)(x, y, k, ks, True), 3.5 * np.eye(3)[k - 1])
np.testing.assert_allclose(jax.grad(rowks.density)(x, y, 1, ks, True), [3.5, 0.0, 3.5])
# Both indices miss: the error is that of the read Julia runs first.
for name, first in (("early", "outside array axis 1"), ("late", "outside selected row")):
    f = importlib.import_module(f"{name}_raise").density
    for g in (f, jax.jit(f)):
        try:
            jax.block_until_ready(g(x, y, 0, jnp.array([0, 1]), True)), jax.effects_barrier()
        except Exception as e:
            assert first in str(e), (name, e)
        else:
            raise AssertionError(name)
print("row bounds as in Julia")
"""
if !rk_jax_available()
    @test_skip "RK_JAX_PYTHON not set"
else
    @testset "each index as in Julia" begin
        tables = ([2.0, 2.5, -7.0], [-2.0, -2.5, -7.0], [2.0], Float64[])
        indices = [(k, ks) for (k, ks) in ((1, [1, 1]), (2, [2, 1]), (3, [1, 3]), (0, [1, 0]), (-1, [-1, 1]), (4, [4, 1]), (1, Int[]))]
        mktempdir() do dir
            lines = String[]
            for want in (CHECKED..., PROVED..., NAMED..., OTHERS...)
                f = prepare(rowbounds_reads; have = HAVE, want)
                cases = String[]
                # Each shape compiles once more: rows without entries and no indices where they matter.
                for x in tables, y in (want in (:rowk, :rowks) ? ([0.5, 2.0, 1.0], Float64[]) : ([0.5, 2.0, 1.0],)),
                    (k, ks) in indices, use in (want in (:armk, :armks) ? (true, false) : (true,))
                    isempty(ks) && !(want in (:rowks, :getks, :armks, :someks)) && continue
                    value = try
                        f(x, y, k, ks, use)
                    catch e
                        e isa BoundsError || rethrow()
                        nothing
                    end
                    push!(cases, "(" * python((x, y, k, ks, use)) * ", " * python(value) * ")")
                end
                for mode in (want in (:somek, :someks) ? (:raise, :nan, :chains, :checkify, :debug_check) :
                             want in (:rowk, :rowks) ? (:raise, :nan, :checkify, :debug_check) :
                             want === :some1 ? (:raise, :nan, :chains) :
                             want in (CHECKED..., :before, :odd) ? (:raise, :nan) : (:raise,))
                    write(joinpath(dir, "$(want)_$mode.py"), rowbounds_source(mode, want))
                    push!(lines, "(\"$want\", \"$mode\", [" * join(cases, ", ") * "]),")
                end
            end
            write(joinpath(dir, "cases.py"), "CASES = [\n" * join(lines, "\n") * "\n]\n")
            write(joinpath(dir, "driver.py"), DRIVER)
            @test rk_jax_passes(`$(joinpath(dir, "driver.py")) $dir`)
        end
    end
end
end
