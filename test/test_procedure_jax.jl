module ProcedureJAXTests

# The JAX printer of the structured method form, on the shared cases and a few
# of its own. One Python process runs every case eagerly, under `jax.jit` and
# under `jax.vmap`; the results are compared with `interpret`.
#
# `RK_JAX_PYTHON` names a Python with `jax` installed (a path, or a command on
# `PATH`). Without it the runs are skipped and what is printed is still tested.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresJAX
using Test

include("procedure_cases.jl")

const PYTHON = let python = get(ENV, "RK_JAX_PYTHON", "")
    isempty(python) ? python : something(Sys.which(python), python)
end
python_available() = !isempty(PYTHON) && isfile(PYTHON)

# The ten functions of `CASE_FUNCTIONS`, in Python.
const CASE_PYTHON = """
def add(x, delta):
    return x + delta


def under(x, limit):
    return x < limit


def pair(x, y):
    return 10 * x + y


def scale(row, factor):
    return row * factor


def total(row):
    return jnp.sum(row)


def gradient(q):
    return -jnp.sum(q * q) / 2, -q


def kick(p, g, h):
    return p + (h / 2) * g


def drift(q, p, h):
    return q + h * p


def zero_columns(col, n):
    return jnp.zeros((col.shape[0], n))


def scale_index(col, i):
    return col * i
"""

const NOT_ALLOWED = ErrorSite(:failure, "the value must be allowed")
const NO_SLICE = ErrorSite(:argument, "a mapped kernel needs at least one slice")
const UNEQUAL_SLICES = ErrorSite(:dimension, "mapped inputs differ in their last-axis lengths")

# Cases for what the shared ones leave out: a mapped callee, sizes, a `while`
# whose state is more than what is needed after it, an index of a narrower
# integer type, a check inside a branch, a loop that only says which pass
# comes next, and a loop left by a condition its body never assigns.
const JAX_CASES = let
    V, M = Vector{Float64}, Matrix{Float64}
    add = External(:add; inputs = (Float64, Float64), outputs = (Float64,))
    under = External(:under; inputs = (Float64, Float64), outputs = (Bool,))
    scale = External(:scale; inputs = (V, Float64), outputs = (V,))
    total = External(:total; inputs = (V,), outputs = (Float64,))
    zero_columns = External(:zero_columns; inputs = (V, Int), outputs = (M,))
    ProcedureCase[
        ProcedureCase(Procedure(:columns; inputs = [:m => M, :factor => Float64], outputs = (:scaled, :sums),
                body = [Call(:scaled, Mapped(scale; mapped = (true, false)), (:m, :factor)),
                    Call(:sums, Mapped(total; mapped = (true,)), :scaled)]),
            [([1.0 2 3; 4 5 6], 2.0)];
            failures = [(zeros(2, 0), 2.0) => NO_SLICE]),
        ProcedureCase(Procedure(:entries; inputs = [:a => V, :b => V], outputs = :c,
                body = [Call(:c, Mapped(add; mapped = (true, true)), (:a, :b))]),
            [([1.0, 2.0], [3.0, 4.0])];
            failures = [([1.0, 2.0], [3.0]) => UNEQUAL_SLICES]),
        ProcedureCase(Procedure(:sized; inputs = [:col => V, :n => Int, :k => Int], outputs = (:buf, :written),
                body = [Reserve(:buf; size = (:col => 1, :n)), Literal(:written, false),
                    Repeat(:k, [Call(:buf, zero_columns, (:col, :n)), Literal(:written, true)])],
                types = (; buf = M)),
            [([1.0, 2.0], 3, k) for k in (1, 2)]),
        ProcedureCase(Procedure(:lookahead; inputs = [:x => Float64, :delta => Float64, :limit => Float64],
                outputs = :x,
                body = [While([Call(:next, add, (:x, :delta)), Call(:running, under, (:next, :limit))], :running,
                    [Assign(:x, :next)])]),
            [(x, 0.5, 2.0) for x in (0.0, 1.9, 3.0)]),
        ProcedureCase(Procedure(:last; inputs = [:count => Int32], outputs = :i,
                body = [Literal(:i, 0), Repeat(:count, Step[]; index = :i)], types = (; i = Int32)),
            [(Int32(count),) for count in (0, 3)]),
        ProcedureCase(Procedure(:guarded; inputs = [:take => Bool, :ok => Bool, :x => Float64], outputs = :x,
                body = [If(:take, [Check(:ok, NOT_ALLOWED), Call(:x, add, (:x, :x))])]),
            [(false, false, 1.0), (true, true, 1.0), (false, true, 1.0)];
            failures = [(true, false, 1.0) => NOT_ALLOWED]),
        ProcedureCase(Procedure(:counted; inputs = [:x => Float64, :delta => Float64, :n => Int32],
                outputs = (:x, :next, :i),
                body = [Literal(:i, 0), Repeat(:n, [Call(:x, add, (:x, :delta))]; index = :i, first = 2, next = :next)],
                types = (; i = Int32)),
            [(0.0, 0.5, Int32(n)) for n in (0, 1, 4)]),
        ProcedureCase(Procedure(:held; inputs = [:x => Float64, :delta => Float64, :n => Int, :stop => Bool], outputs = :x,
                body = [Repeat(:n, [Call(:x, add, (:x, :delta))]; until = :stop)]),
            [(0.0, 0.5, 3, stop) for stop in (false, true)]),
    ]
end

# The inputs that are static, by procedure. The open call `zero_columns` makes
# an array of `n` columns, so `n` is a Python integer while JAX traces and
# `jax.vmap` batches the other inputs only. Every other input is batched.
const STATIC = Dict(:filled => [:n], :sized => [:n])
# A failure JAX decides from shapes, while it traces: it raises in every mode.
const SHAPE_FAILURES = ("replacement slice axes", NO_SLICE.message, UNEQUAL_SLICES.message)
# A procedure whose failing check is inside a branch: only `checkify` reports it.
const CHECK_IN_BRANCH = (:guarded,)

# Each case with the inputs that are static. A case with a static input gets
# every argument list again with its arrays doubled, so that its batches have
# more than one lane.
const TARGETS = map([PROCEDURE_CASES; JAX_CASES]) do case
    static = get(STATIC, case.procedure.name, Symbol[])
    doubled = [map(a -> a isa Array ? 2 .* a : a, args) for args in case.arguments]
    (; case, static, arguments = isempty(static) ? case.arguments : [case.arguments; doubled])
end
target(name) = TARGETS[findfirst(t -> t.case.procedure.name === name, TARGETS)]
printed(name) = (t = target(name); jax_function(t.case.procedure; static = t.static))

# --- one Python process -------------------------------------------------------------

py(x::Bool) = x ? "jnp.bool_(True)" : "jnp.bool_(False)"
py(x::Union{Int32,Int64}) = string("jnp.int", 8 * sizeof(x), "(", x, ")")
py(x::Float64) = "jnp.float64(" * repr(x) * ")"
py(x::Vector{Float64}) = "jnp.asarray([" * join(repr.(x), ", ") * "], dtype=jnp.float64)"
py(x::Matrix{Float64}) = isempty(x) ? "jnp.zeros($(size(x)), dtype=jnp.float64)" :
    "jnp.asarray([" * join(("[" * join(repr.(row), ", ") * "]" for row in eachrow(x)), ", ") * "], dtype=jnp.float64)"
py_tuple(items) = isempty(items) ? "()" : "(" * join(items, ", ") * ",)"

# The Python callable a caller passes for a callee.
passed(c::External) = String(c.name)
passed(c::Mapped) = passed(c.callee)

function spec(t)
    p = t.case.procedure
    arguments(args) = py_tuple([n in t.static ? string(a) : py(a) for (n, a) in zip(p.inputs, args)])
    string("    {\"name\": \"", p.name, "\", \"function\": ", p.name, ", \"callees\": ", py_tuple(passed.(callees(p))),
        ", \"static\": ", py_tuple([i - 1 for (i, n) in enumerate(p.inputs) if n in t.static]),
        ",\n     \"calls\": [", join(arguments.(t.arguments), ", "),
        "],\n     \"failures\": [", join((arguments(first(f)) for f in t.case.failures), ", "), "]},\n")
end

# Every call as the function is, under `jax.jit`, and through `checkify`; every
# group of calls with the same static inputs as one batch under `jax.vmap`,
# plain and with `checkify` inside; every failing call in those modes, batched
# beside a call that succeeds where one has its shapes. Prints one Julia
# expression.
const DRIVER = raw"""
import math
import numpy as np


def number(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))
    return repr(v)


def jl(x):
    if isinstance(x, (tuple, list)):
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    a = np.asarray(x)
    kind = {"b": "Bool", "i": "Int64", "u": "UInt64", "f": "Float64"}[a.dtype.kind]
    return '(dtype = "%s", size = (%s), data = %s[%s])' % (
        a.dtype.name, "".join("%d, " % n for n in a.shape), kind,
        ", ".join(number(v) for v in a.flatten(order="F").tolist()))


BACKSLASH = chr(92)


def text(s):
    # A Julia string literal of the first line of `s`.
    s = s.splitlines()[0][:300] if s else ""
    for special in (BACKSLASH, '"', "$"):
        s = s.replace(special, BACKSLASH + special)
    return '"' + s + '"'


def outcome(thunk, report=False, lanes=None):
    try:
        value = thunk()
        if report:
            error, value = value
        if lanes is not None:
            value = [jax.tree.map(lambda a: a[k], value) for k in range(lanes)]
        out = "(value = " + jl(value)
        if report:
            out += ", report = " + ("nothing" if error.get() is None else text(error.get().replace("\n", "; ")))
        return out + ",)"
    except Exception as e:
        return "(error = %s, message = %s)" % (text(type(e).__name__), text(str(e)))


def bound(entry, args):
    # The function of the inputs JAX traces, the static ones closed over.
    fixed = {i: args[i] for i in entry["static"]}

    def traced(*moving):
        moving = iter(moving)
        return entry["function"](entry["callees"], *(fixed[i] if i in fixed else next(moving) for i in range(len(args))))

    return traced, [a for i, a in enumerate(args) if i not in fixed], tuple(fixed.values())


def stacked(lanes):
    return [jnp.stack(column) for column in zip(*lanes)]


records = []
for entry in SPEC:
    name, groups = entry["name"], {}
    for index, args in enumerate(entry["calls"]):
        traced, moving, fixed = bound(entry, args)
        groups.setdefault(fixed, (traced, [], []))
        groups[fixed][1].append(index + 1)
        groups[fixed][2].append(moving)
        records.append('(name = "%s", kind = "call", index = %d, eager = %s, jit = %s, checked = %s)' % (
            name, index + 1, outcome(lambda: entry["function"](entry["callees"], *args)),
            outcome(lambda: jax.jit(traced)(*moving)),
            outcome(lambda: jax.jit(checkify.checkify(traced))(*moving), report=True)))
    for traced, indices, lanes in groups.values():
        records.append('(name = "%s", kind = "batch", indices = %s, plain = %s, checked = %s)' % (
            name, indices, outcome(lambda: jax.jit(jax.vmap(traced))(*stacked(lanes)), lanes=len(lanes)),
            outcome(lambda: jax.jit(jax.vmap(checkify.checkify(traced)))(*stacked(lanes)), report=True, lanes=len(lanes))))
    for index, args in enumerate(entry["failures"]):
        traced, moving, fixed = bound(entry, args)
        shapes = [np.shape(a) for a in moving]
        beside = [lane for lane in groups.get(fixed, (None, [], []))[2] if [np.shape(a) for a in lane] == shapes]
        lanes = [beside[0] if beside else moving, moving]
        records.append('(name = "%s", kind = "failure", index = %d, mixed = %s, eager = %s, jit = %s, checked = %s, lanes = %s)' % (
            name, index + 1, "true" if beside else "false",
            outcome(lambda: entry["function"](entry["callees"], *args)),
            outcome(lambda: jax.jit(traced)(*moving)),
            outcome(lambda: jax.jit(checkify.checkify(traced))(*moving), report=True),
            outcome(lambda: jax.jit(jax.vmap(checkify.checkify(traced)))(*stacked(lanes)), report=True, lanes=2)))
print("Any[" + ",\n".join(records) + "]")
"""

function run_python()
    dir = mktempdir()
    path = joinpath(dir, "procedures_jax.py")
    write(path, jax_prelude(), "\n\n", CASE_PYTHON,
        ("\n\n" * jax_function(t.case.procedure; static = t.static) for t in TARGETS)...,
        "\n\nSPEC = [\n", (spec(t) for t in TARGETS)..., "]\n", DRIVER)
    errors = joinpath(dir, "stderr.txt")
    output = try
        read(pipeline(`$PYTHON $path`; stderr = errors), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("the printed procedures failed in Python (module at ", path, "):\n", join(last(readlines(errors), 15), "\n"))
    end
    records = Core.eval(Module(), Meta.parse(output))
    Dict((Symbol(r.name), Symbol(r.kind), r.kind == "batch" ? first(r.indices) : r.index) => r for r in records)
end

const DTYPE_NAMES = Dict(Bool => "bool", Int32 => "int32", Int64 => "int64", Float64 => "float64")
same(a::AbstractFloat, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-12)
same(a, b) = a == b
# A JAX value as the driver prints it against a Julia value: its element
# type, its shape and its entries.
matches(expected::NamedTuple, got) = got isa Vector && length(got) == length(expected) &&
    all(matches(e, g) for (e, g) in zip(values(expected), got))
matches(expected::Union{Number,AbstractArray}, got) = got isa NamedTuple &&
    got.dtype == DTYPE_NAMES[expected isa Number ? typeof(expected) : eltype(expected)] &&
    got.size == size(expected) && all(same(e, g) for (e, g) in zip(expected, got.data))
# Whether a run gave `expected`; a run that did not is shown.
function gave(expected, run, context...)
    ok = hasproperty(run, :value) && matches(expected, run.value)
    ok || @error "JAX gave another result" context expected run
    ok
end
raised(run, site) = hasproperty(run, :error) && run.error == "ValueError" && run.message == site.message
reported(run) = hasproperty(run, :report) ? run.report : missing

const RECORDS = python_available() ? run_python() : nothing

# --- tests ----------------------------------------------------------------------------

@testset "what is printed reads as JAX code" begin
    @test printed(:leapfrog) == """
        def leapfrog(callees, q, p, h, steps):
            gradient, kick, drift = callees
            value, g = gradient(q)
            _check(steps >= 0, "repeat count must be nonnegative")
            def repeat_steps(_, carried):
                g, p, q, value = carried
                p = kick(p, g, h)
                q = drift(q, p, h)
                value, g = gradient(q)
                p = kick(p, g, h)
                return g, p, q, value
            g, p, q, value = jax.lax.fori_loop(0, steps, repeat_steps, (g, p, q, value))
            return q, p, value
        """
    # The test runs once before the loop, and the body ends with the next test.
    @test printed(:advance) == """
        def advance(callees, x, delta, limit):
            under, add = callees
            def test_running(x):
                running = under(x, limit)
                return running, x
            def while_running(state):
                running, x = state
                x = add(x, delta)
                return test_running(x)
            running, x = jax.lax.while_loop(lambda state: state[0], while_running, test_running(x))
            return x, running
        """
    # The state of a `while` holds what its test assigns for the body, not
    # only what is needed after the loop.
    @test printed(:lookahead) == """
        def lookahead(callees, x, delta, limit):
            add, under = callees
            def test_running(x):
                next = add(x, delta)
                running = under(next, limit)
                return running, next, x
            def while_running(state):
                running, next, x = state
                x = next
                return test_running(x)
            running, next, x = jax.lax.while_loop(lambda state: state[0], while_running, test_running(x))
            return x
        """
    # A branch takes what its arms read and assign as operands; an arm with
    # no step is a lambda. A check inside the arm is carried, never raised.
    @test printed(:guarded) == """
        def guarded(callees, take, ok, x):
            (add,) = callees
            def when_take(x):
                _check_traced(ok, "the value must be allowed")
                x = add(x, x)
                return x
            x = jax.lax.cond(take, when_take, lambda x: x, x)
            return x
        """
    # A switch counts its cases from one; a case with no step is a lambda.
    @test printed(:chosen) == """
        def chosen(callees, k, x, delta):
            (add,) = callees
            _check((k >= 1) & (k <= 3), "switch selector is out of range")
            def when_k_is_1(x):
                x = jnp.float64(1.0)
                return x
            def when_k_is_3(x):
                x = add(x, delta)
                x = add(x, delta)
                return x
            x = jax.lax.switch(k - 1, (when_k_is_1, lambda x: x, when_k_is_3), x)
            return x
        """
    # A counted loop that is left early: the state starts with the number of
    # the pass, which stays where the pass ends with `stop`.
    @test printed(:partial) == """
        def partial(callees, x, delta, limit, n, from_, stop):
            add, under = callees
            _check(n >= 0, "repeat count must be nonnegative")
            def repeat_n(state):
                iteration, stop, x = state
                x = add(x, delta)
                stop = under(limit, x)
                return jnp.where(stop, iteration, iteration + 1), stop, x
            next, stop, x = jax.lax.while_loop(
                lambda state: (state[0] <= n) & jnp.logical_not(state[1]), repeat_n, (from_, stop, x))
            return x, next, stop
        """
    @test occursin("""
                i = iteration
                x = add(x, delta)
                return iteration + 1, i, x
            next, i, x = jax.lax.while_loop(lambda state: state[0] <= n, repeat_n, (jnp.int32(2), i, x))
        """, printed(:counted))
    @test occursin("""
                return jnp.where(stop, iteration, iteration + 1), x
            _, x = jax.lax.while_loop(
                lambda state: (state[0] <= n) & jnp.logical_not(stop), repeat_n, (jnp.int64(1), x))
        """, printed(:held))
    rows = printed(:rows)
    @test occursin("    scale, total_function = callees\n", rows)
    @test occursin("""
            _check((level >= 0) & (level < bank.shape[0]), "indexed storage index is out of range")
            row = _read_slice(bank, 0, level)
        """, rows)
    @test occursin("    bank = _replace_slice(bank, 0, level, row)\n", rows)
    @test occursin("    return bank, total, row  # (bank, sum, row)\n", rows)
    column = printed(:column)
    @test occursin("""
            if jnp.shape(v) != m.shape[:-1]:
                raise ValueError("replacement slice axes")
            m = _replace_slice(m, 1, j - 1, v)
        """, column)
    # A static input, a size read from it and from an axis, and a numbered pass.
    @test occursin("    n = _static(n, \"n\")\n    buf = jnp.zeros((col.shape[0], n), jnp.float64)\n", printed(:sized))
    @test occursin("    buf, sum = jax.lax.fori_loop(1, n + 1, repeat_n, (buf, sum))\n", printed(:filled))
    @test occursin("    last = jnp.zeros_like(q)\n    found = False\n", printed(:reserved))
    # The index has the type of the count, also where the loop carries it.
    @test occursin("""
            i = jnp.int32(0)
            _check(count >= 0, "repeat count must be nonnegative")
            def repeat_count(iteration, i):
                i = jnp.int32(iteration)
                return i
            i = jax.lax.fori_loop(1, count + 1, repeat_count, i)
        """, printed(:last))
    @test occursin("    mapped_scale = jax.vmap(mapped_scale, in_axes=(-1, None), out_axes=-1)\n", printed(:columns))
    @test occursin("""
            if not a.shape[-1] == b.shape[-1]:
                raise ValueError("mapped inputs differ in their last-axis lengths")
            if a.shape[-1] < 1:
                raise ValueError("a mapped kernel needs at least one slice")
            c = mapped_add(a, b)
        """, printed(:entries))
    @test jax_function(target(:checked).case.procedure; name = :verify) ==
        "def verify(callees, ok, x):\n    _check(ok, \"the step size must be positive\")\n    return x\n"
    @test occursin("jax.config.update(\"jax_enable_x64\", True)", jax_prelude())
    @test !occursin("jax_enable_x64", jax_prelude(; x64 = false))
end

@testset "what JAX cannot run is refused by name" begin
    V, M = Vector{Float64}, Matrix{Float64}
    scale = External(:scale; inputs = (V, Float64), outputs = (V,))
    refused(f) = try
        f()
        ""
    catch e
        e isa ProcedureError ? e.message : rethrow()
    end
    # A reserved array that a loop carries needs its sizes.
    carried(reserve) = Procedure(:reserved; inputs = [:q => V, :h => Float64, :n => Int], outputs = :q,
        body = [reserve, Literal(:found, false),
            Repeat(:n, [Call(:last, scale, (:q, :h)), Literal(:found, true)]), If(:found, Assign(:q, :last))],
        types = (; last = V))
    @test occursin("the reserved `last` is carried by the loop over `n` and has no sizes",
        refused(() -> jax_function(carried(Reserve(:last)))))
    @test occursin("last = jnp.zeros((q.shape[0],), jnp.float64)", jax_function(carried(Reserve(:last; size = (:q => 1,)))))
    # One that is written before anything carries it needs none.
    p = Procedure(:fresh; inputs = [:q => V, :h => Float64], outputs = :t,
        body = [Reserve(:t), Call(:t, scale, (:q, :h))], types = (; t = V))
    @test occursin("    t = None\n    t = scale(q, h)\n", jax_function(p))
    # A size is known while JAX traces.
    sized = target(:sized).case.procedure
    @test occursin("the reserved `buf` takes a size from `n`, which JAX does not know while it traces",
        refused(() -> jax_function(sized)))
    p = Procedure(:grown; inputs = [:n => Int, :k => Int], outputs = :buf,
        body = [Repeat(:k, [Literal(:n, 2)]; carried = (:n,)), Reserve(:buf; size = (:n,))], types = (; buf = V))
    @test occursin("takes a size from `n`", refused(() -> jax_function(p; static = :n)))
    @test occursin("`static` names `h`, which is Float64, not an integer",
        refused(() -> jax_function(carried(Reserve(:last; like = :q)); static = (:h,))))
    @test occursin("`static` names `m`, which is not an input", refused(() -> jax_function(sized; static = :m)))
    p = Procedure(:native; inputs = [:x => Float64], outputs = :x, body = [Call(:x, FunctionCallee(:double, x -> 2x), :x)])
    @test occursin("`double` is a Julia function", refused(() -> jax_function(p)))
    @test occursin("`lambda` is not a name a Python function can have", refused(() -> jax_function(p; name = :lambda)))
    # A name Python reserves, and one that is no identifier.
    p = Procedure(:spelled; inputs = [:lambda => Float64, Symbol("x′") => Float64], outputs = :lambda,
        body = [Assign(:lambda, Symbol("x′"))])
    @test jax_function(p) == "def spelled(callees, lambda_, v_x_):\n    lambda_ = v_x_\n    return lambda_\n"
end

if RECORDS === nothing
    @info "RK_JAX_PYTHON names no Python with JAX: the procedures are printed and not run"
    @testset "the cases run in JAX" begin
        @test_skip false
    end
else
    @testset "the cases run in JAX" begin
    @testset "JAX gives the reference results: $(t.case.procedure.name)" for t in TARGETS
        p, name = t.case.procedure, t.case.procedure.name
        expected = [interpret(p, args...; externals = CASE_FUNCTIONS) for args in t.arguments]
        for (index, value) in enumerate(expected)
            r = RECORDS[(name, :call, index)]
            @test gave(value, r.eager, name, index, :eager)
            @test gave(value, r.jit, name, index, :jit)
            @test gave(value, r.checked, name, index, :checkify)
            @test reported(r.checked) === nothing
        end
        # One batch for each choice of the static inputs, its lanes the calls.
        batched = Int[]
        for r in values(RECORDS)
            r.name == String(name) && r.kind == "batch" || continue
            append!(batched, r.indices)
            for run in (r.plain, r.checked)
                @test hasproperty(run, :value) && length(run.value) == length(r.indices)
                hasproperty(run, :value) || continue
                for (lane, index) in zip(run.value, r.indices)
                    @test gave(expected[index], (; value = lane), name, index, :vmap)
                end
            end
            @test reported(r.checked) === nothing
        end
        @test sort(batched) == eachindex(expected)
        @test isempty(t.static) || length(batched) > length(unique(a -> [a[i] for i in eachindex(a) if p.inputs[i] in t.static], t.arguments))
    end

    @testset "what a caller sees of a failure: $(t.case.procedure.name)" for t in TARGETS
        name = t.case.procedure.name
        for (index, (arguments, site)) in enumerate(t.case.failures)
            @test_throws Procedures.exception(site) interpret(t.case.procedure, arguments...; externals = CASE_FUNCTIONS)
            r = RECORDS[(name, :failure, index)]
            if site.message in SHAPE_FAILURES
                # Decided from shapes while JAX traces: `ValueError` in every mode.
                @test all(run -> raised(run, site), (r.eager, r.jit, r.checked, r.lanes))
                continue
            end
            # Outside every branch and loop a value JAX knows raises at once.
            @test name in CHECK_IN_BRANCH ? hasproperty(r.eager, :value) : raised(r.eager, site)
            # A traced value: plain `jax.jit` reports nothing, `checkify` the failure.
            @test hasproperty(r.jit, :value)
            @test occursin(site.message, something(reported(r.checked), ""))
            # Under `jax.vmap` with `checkify` inside, each lane reports its own.
            report = something(reported(r.lanes), "")
            @test occursin("at mapped index 1: " * site.message, report)
            @test occursin("at mapped index 0", report) == !r.mixed
        end
    end
    end
end

end
