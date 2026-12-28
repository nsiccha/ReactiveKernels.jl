module ProcedureJAXTests

# The JAX printer of the structured method form, on the shared cases and a few
# of its own. One Python process runs every case eagerly, under `jax.jit` and
# under `jax.vmap`; the results are compared with `interpret`.
#
# Without a Python with JAX (`RK_JAX_PYTHON`) the runs are skipped and what is
# printed is still tested.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernelsJAX.ProceduresJAX
using Test

include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "procedure_cases.jl"))
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "procedure_jax_runs.jl"))

const NOT_ALLOWED = ErrorSite(:failure, "the value must be allowed")
const NO_SLICE = ErrorSite(:argument, "a mapped kernel needs at least one slice")
const UNEQUAL_SLICES = ErrorSite(:dimension, "mapped inputs differ in their last-axis lengths")
# What a callee reports itself, as a function of a `jax_source` module with
# `runtime_checks = :checkify` does.
const NOT_POSITIVE = ErrorSite(:failure, "log of a nonpositive number")
const JAX_FUNCTIONS = merge(CASE_FUNCTIONS, (; log_of = x -> x > 0 ? log(x) : error(NOT_POSITIVE.message)))
const LOG_PYTHON = """
def log_of(x):
    def checked(x):
        checkify.check(x > 0, "log of a nonpositive number")
        return jnp.log(x)
    error, value = checkify.checkify(checked)(x)
    checkify.check_error(error)
    return value


"""

# Cases for what the shared ones leave out: a mapped callee, sizes, a `while`
# whose state is more than what is needed after it, an index of a narrower
# integer type, a check inside a branch, a loop that only says which pass
# comes next, a loop left by a condition its body never assigns, and a size
# from a literal.
const JAX_CASES = let
    V, M = Vector{Float64}, Matrix{Float64}
    add = External(:add; inputs = (Float64, Float64), outputs = (Float64,))
    under = External(:under; inputs = (Float64, Float64), outputs = (Bool,))
    scale = External(:scale; inputs = (V, Float64), outputs = (V,))
    total = External(:total; inputs = (V,), outputs = (Float64,))
    zero_columns = External(:zero_columns; inputs = (V, Int), outputs = (M,), sizes = 2)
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
        ProcedureCase(Procedure(:literal; inputs = [:col => V], outputs = :buf,
                body = [Literal(:k, 3), Assign(:n, :k), Call(:buf, zero_columns, (:col, :n)),
                    ReplaceSlice(:buf, :buf, :k, :col; dimension = 2)], types = (; k = Int)),
            [([1.0, 2.0],)]),
    ]
end

# Loops whose passes are independent. `:columns_of` and what `batched` makes
# have one slice for each pass; `:chosen_columns` and `:moved` read or replace
# slices at indices from an array; `:active_columns` replaces its own slice in
# a branch; in `:again` the map is inside an ordinary loop. In `:chosen_active`
# and `:chosen_twice_active` a pass may replace none, whatever its index is, and
# in `:either_column` each arm replaces one; `:chosen_active` and
# `:either_column` read back what they replaced. In `:binned_active` several
# passes add to one slice, and some to none; each also adds to a slice of its own.
const MAP_CASES = let
    V, M = Vector{Float64}, Matrix{Float64}
    scale = External(:scale; inputs = (V, Float64), outputs = (V,))
    add = External(:add; inputs = (Float64, Float64), outputs = (Float64,))
    log_of = External(:log_of; inputs = (Float64,), outputs = (Float64,))
    out_of_range = ErrorSite(:argument, "indexed storage index is out of range")
    negative = ErrorSite(:argument, "repeat count must be nonnegative")
    scaled(index) = [ReadSlice(:col, :m, index; dimension = 2), Call(:col, scale, (:col, :factor)),
        ReplaceSlice(:m, :m, index, :col; dimension = 2)]
    chosen = [ReadSlice(:k, :which, :j; dimension = 1); scaled(:k)]
    each(body...) = Repeat(:n, Step[body...]; index = :j, independent = true)
    m = [1.0 2 3; 4 5 6]
    shared(name) = PROCEDURE_CASES[findfirst(c -> c.procedure.name === name, PROCEDURE_CASES)].procedure
    guarded = JAX_CASES[findfirst(c -> c.procedure.name === :guarded, JAX_CASES)].procedure
    logs = Procedure(:logs; inputs = [:take => Bool, :x => Float64], outputs = :x, body = [If(:take, Call(:x, log_of, :x))])
    ProcedureCase[
        ProcedureCase(Procedure(:columns_of; inputs = [:m => M, :n => Int, :factor => Float64], outputs = :m,
                body = [each(scaled(:j)...)]),
            [(m, n, 2.0) for n in (0, 2, 3)];
            failures = [(m, 4, 2.0) => out_of_range, (m, -1, 2.0) => negative]),
        ProcedureCase(Procedure(:chosen_columns; inputs = [:m => M, :which => Vector{Int}, :n => Int, :factor => Float64],
                outputs = :m, body = [each(chosen...)]),
            [(m, [3, 1], n, 2.0) for n in (0, 1, 2)];
            failures = [(m, [3, 4], 2, 2.0) => out_of_range, (m, [0, 1], 2, 2.0) => out_of_range]),
        ProcedureCase(Procedure(:moved; inputs = [:m => M, :which => Vector{Int}, :n => Int], outputs = :m,
                body = [each(ReadSlice(:k, :which, :j; dimension = 1), ReadSlice(:col, :m, :k; dimension = 2),
                    ReplaceSlice(:m, :m, :j, :col; dimension = 2))]),
            [(m, [1, 2, 3], 3), (m, [3, 3, 3], 2)]),
        ProcedureCase(Procedure(:active_columns; inputs = [:m => M, :active => Vector{Bool}, :n => Int, :factor => Float64],
                outputs = :m, body = [each(ReadSlice(:go, :active, :j; dimension = 1), If(:go, scaled(:j)))]),
            [(m, [true, false, true], 3, 2.0), (m, [false, true, true], 2, 2.0)]),
        ProcedureCase(Procedure(:chosen_active; inputs = [:m => M, :count => V, :which => Vector{Int}, :active => Vector{Bool}, :n => Int, :step => Float64],
                outputs = (:m, :count), body = [each(ReadSlice(:go, :active, :j; dimension = 1), If(:go, [
                    ReadSlice(:k, :which, :j; dimension = 1), ReadSlice(:c, :count, :k; dimension = 1), Call(:c, add, (:c, :step)),
                    ReplaceSlice(:count, :count, :k, :c; dimension = 1), ReadSlice(:factor, :count, :k; dimension = 1), scaled(:k)...]))]),
            [(m, [1.0, 2, 3], [3, 0, 1], [true, false, true], n, 0.5) for n in (0, 1, 3)];
            failures = [(m, [1.0, 2, 3], [3, 0, 4], [true, false, true], 3, 0.5) => out_of_range]),
        ProcedureCase(Procedure(:chosen_twice_active; inputs = [:m => M, :which => Vector{Int}, :active => Vector{Bool}, :more => Vector{Bool}, :n => Int, :factor => Float64],
                outputs = :m, body = [each(ReadSlice(:go, :active, :j; dimension = 1), If(:go, [
                    ReadSlice(:further, :more, :j; dimension = 1), If(:further, chosen)]))]),
            [(m, [3, 3, 1], [true, false, true], [true, true, more], 3, 2.0) for more in (false, true)]),
        ProcedureCase(Procedure(:either_column; inputs = [:m => M, :read => M, :which => Vector{Int}, :other => Vector{Int}, :active => Vector{Bool}, :n => Int, :factor => Float64],
                outputs = (:m, :read), body = [each(ReadSlice(:go, :active, :j; dimension = 1), ReadSlice(:spare, :read, :j; dimension = 2),
                    If(:go, chosen, [ReadSlice(:k, :other, :j; dimension = 1), ReplaceSlice(:m, :m, :k, :spare; dimension = 2)]),
                    ReadSlice(:back, :m, :k; dimension = 2), ReplaceSlice(:read, :read, :j, :back; dimension = 2))]),
            [(m, [7.0 8; 9 10], [3, 1], [2, 2], [true, false], n, 2.0) for n in (0, 2)]),
        ProcedureCase(Procedure(:binned_active; inputs = [:m => M, :sums => V, :own => V, :values => M, :values_1 => V, :bin => Vector{Int}, :active => Vector{Bool}, :n => Int],
                outputs = (:m, :sums, :own), body = [each(ReadSlice(:go, :active, :j; dimension = 1), If(:go, [
                    ReadSlice(:k, :bin, :j; dimension = 1), ReadSlice(:col, :values, :j; dimension = 2), ReadSlice(:part, :values_1, :j; dimension = 1),
                    ReplaceSlice(:m, :m, :k, :col; dimension = 2, add = true), ReplaceSlice(:sums, :sums, :k, :part; dimension = 1, add = true),
                    ReplaceSlice(:own, :own, :j, :part; dimension = 1, add = true)]))]),
            [(m, [1.0, 2, 3], ones(4), [1.0 2 3 4; 5 6 7 8], [0.5, 1.5, 2.5, 3.5], [3, 3, 9, 1], [true, true, false, true], n) for n in (0, 2, 4)];
            failures = [(m, [1.0, 2, 3], ones(4), [1.0 2 3 4; 5 6 7 8], [0.5, 1.5, 2.5, 3.5], [3, 4, 9, 1], [true, true, false, true], 4) => out_of_range]),
        # An index of a narrow type, and one arm of three that replaces nothing.
        ProcedureCase(Procedure(:switched_column; inputs = [:m => M, :other => M, :which => Vector{Int8}, :kind => Vector{Int}, :n => Int, :factor => Float64],
                outputs = :m, body = [each(ReadSlice(:way, :kind, :j; dimension = 1), ReadSlice(:k, :which, :j; dimension = 1),
                    Switch(:way, [scaled(:k), Step[], [ReadSlice(:col, :other, :j; dimension = 2), ReplaceSlice(:m, :m, :k, :col; dimension = 2)]]))]),
            [(m, 10 .* m, Int8[3, 9, 1], [1, 2, 3], 3, 2.0), (m, 10 .* m, Int8[2, 1, 3], [3, 3, 1], 3, 2.0)];
            failures = [(m, 10 .* m, Int8[3, 9, 1], [1, 1, 3], 3, 2.0) => out_of_range]),
        ProcedureCase(Procedure(:again; inputs = [:m => M, :which => Vector{Int}, :n => Int, :factor => Float64, :times => Int],
                outputs = :m, body = [Repeat(:times, [each(chosen...)])]),
            [(m, [3, 1], 2, 2.0, times) for times in (0, 2)];
            failures = [(m, [3, 4], 2, 2.0, 1) => out_of_range]),
        ProcedureCase(batched(guarded),
            [(3, [false, true, false], [false, true, true], [1.0, 2.0, 3.0])];
            failures = [(3, [false, true, true], [false, true, false], [1.0, 2.0, 3.0]) => NOT_ALLOWED]),
        ProcedureCase(batched(logs),
            [(3, [false, true, true], [-1.0, 2.0, 3.0])];
            failures = [(3, [false, true, true], [-1.0, 2.0, -3.0]) => NOT_POSITIVE]),
        # Items of items, and a batch of arrays that all have the same static size.
        ProcedureCase(batched(batched(guarded); whole = :items, count = :groups, item = :group, suffix = "_by_group"),
            [(2, 3, [false false; true true; false true], [false true; true true; true true], [1.0 2; 3 4; 5 6])];
            failures = [(2, 3, [false false; true true; false true], [false true; true true; true false], [1.0 2; 3 4; 5 6]) => NOT_ALLOWED]),
        ProcedureCase(batched(shared(:filled); whole = :n),
            [(2, [1.0 5; 2 6; 3 7], n, zeros(3, n, 2), zeros(2)) for n in (0, 2)]),
    ]
end

# A failure JAX decides from shapes, while it traces: it raises in every mode.
const SHAPE_FAILURES = ("replacement slice axes", NO_SLICE.message, UNEQUAL_SLICES.message)
# So does a check of the number of passes of a map, and of the array it maps over.
const KNOWN_FAILURES = (:columns_of,)
# Procedures whose failing check is inside a branch or a loop: only `checkify` reports it.
const CHECK_INSIDE = (:guarded, :binned, :stations)
# What is one map returns the error value itself; one with a map among other
# steps is only compiled through `checkify`.
returns_error(p) = length(p.body) == 1 && only(p.body) isa Repeat && only(p.body).independent
const ONLY_CHECKED = (:again,)

# Each case with the inputs that are static: a size or a number of independent
# passes is read from them, so they are Python integers while JAX traces, and
# `jax.vmap` batches the other inputs only. A case with a static input gets
# every argument list again with its arrays doubled, so that its batches have
# more than one lane.
const TARGETS = map([PROCEDURE_CASES; JAX_CASES; MAP_CASES]) do case
    static = jax_static(case.procedure)
    doubled = [map(a -> a isa Array{Float64} ? 2 .* a : a, args) for args in case.arguments]
    (; case, static, arguments = isempty(static) ? case.arguments : [case.arguments; doubled])
end
target(name) = TARGETS[findfirst(t -> t.case.procedure.name === name, TARGETS)]
printed(name) = jax_function(target(name).case.procedure)

# --- one Python process -------------------------------------------------------------

function spec(t)
    p = t.case.procedure
    arguments(args) = py_tuple([n in t.static ? string(a) : py(a) for (n, a) in zip(p.inputs, args)])
    string("    {\"name\": \"", p.name, "\", \"function\": ", p.name, ", \"callees\": ", py_tuple(passed.(callees(p))),
        ", \"returns_error\": ", returns_error(p) ? "True" : "False", ", \"static\": ", py_tuple([i - 1 for (i, n) in enumerate(p.inputs) if n in t.static]),
        ",\n     \"calls\": [", join(arguments.(t.arguments), ", "),
        "],\n     \"failures\": [", join((arguments(first(f)) for f in t.case.failures), ", "), "]},\n")
end

# Every call as the function is, under `jax.jit`, and through `checkify`; every
# group of calls with the same static inputs as one batch under `jax.vmap`,
# plain and with `checkify` inside; every failing call in those modes, batched
# beside a call that succeeds where one has its shapes. A function that returns
# its error value is never put through `checkify`. Prints one Julia expression.
const DRIVER = raw"""
import math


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


def sites(exception):
    # The numbers of the checks that failed, of every lane and pass.
    if exception is None:
        return []
    nested = list(getattr(exception, "error_mapping", {}).values())
    kwargs = getattr(exception, "kwargs", {})
    if "error" in kwargs:
        nested.append(kwargs["error"].get_exception())
    return [int(kwargs[key]) for key in kwargs if key == "site"] + [n for e in nested for n in sites(e)]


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
            out += ", sites = Int[%s]" % ", ".join(map(str, sites(error.get_exception())))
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
    name, groups, returned = entry["name"], {}, entry["returns_error"]
    check = (lambda f: f) if returned else checkify.checkify
    calls, failures = ([[a if isinstance(a, int) else jnp.asarray(a) for a in args] for args in entry[kind]]
                       for kind in ("calls", "failures"))
    for index, args in enumerate(calls):
        traced, moving, fixed = bound(entry, args)
        groups.setdefault(fixed, (traced, [], []))
        groups[fixed][1].append(index + 1)
        groups[fixed][2].append(moving)
        records.append('(name = "%s", kind = "call", index = %d, eager = %s, jit = %s, checked = %s)' % (
            name, index + 1, outcome(lambda: entry["function"](entry["callees"], *args), report=returned),
            outcome(lambda: jax.jit(traced)(*moving), report=returned),
            outcome(lambda: jax.jit(check(traced))(*moving), report=True)))
    for traced, indices, lanes in groups.values():
        records.append('(name = "%s", kind = "batch", indices = %s, plain = %s, checked = %s)' % (
            name, indices, outcome(lambda: jax.jit(jax.vmap(traced))(*stacked(lanes)), report=returned, lanes=len(lanes)),
            outcome(lambda: jax.jit(jax.vmap(check(traced)))(*stacked(lanes)), report=True, lanes=len(lanes))))
    for index, args in enumerate(failures):
        traced, moving, fixed = bound(entry, args)
        shapes = [np.shape(a) for a in moving]
        beside = [lane for lane in groups.get(fixed, (None, [], []))[2] if [np.shape(a) for a in lane] == shapes]
        lanes = [beside[0] if beside else moving, moving]
        records.append('(name = "%s", kind = "failure", index = %d, mixed = %s, eager = %s, jit = %s, checked = %s, lanes = %s)' % (
            name, index + 1, "true" if beside else "false",
            outcome(lambda: entry["function"](entry["callees"], *args), report=returned),
            outcome(lambda: jax.jit(traced)(*moving), report=returned),
            outcome(lambda: jax.jit(check(traced))(*moving), report=True),
            outcome(lambda: jax.jit(jax.vmap(check(traced)))(*stacked(lanes)), report=True, lanes=2)))
print("Any[" + ",\n".join(records) + "]")
"""

function run_targets()
    output = run_python(LOG_PYTHON, (jax_function(t.case.procedure) * "\n\n" for t in TARGETS)...,
        "SPEC = [\n", (spec(t) for t in TARGETS)..., "]\n", DRIVER)
    records = Core.eval(Module(), Meta.parse(output))
    Dict((Symbol(r.name), Symbol(r.kind), r.kind == "batch" ? first(r.indices) : r.index) => r for r in records)
end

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
# JAX compiles no function with a `checkify.check` that nothing functionalizes.
function not_compiled(run)
    ok = hasproperty(run, :error) && run.error == "ValueError" && occursin("without functionalizing it", run.message)
    ok || @error "JAX compiled a check that nothing functionalizes" run
    ok
end

const RECORDS = python_available() ? run_targets() : nothing

# --- tests ----------------------------------------------------------------------------

@testset "what is printed reads as JAX code" begin
    @test printed(:leapfrog) == """
        def leapfrog(callees, q, p, h, steps):
            gradient, kick, drift = callees
            value, g = gradient(q)
            _check(steps >= 0, "repeat count must be nonnegative", site=2)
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
    # A loop that runs at least once: its body stands there once, and what only
    # the passes make starts as zeros, of the shape that a pass gives an array.
    @test printed(:rounds) == """
        def rounds(callees, q, p, h, steps):
            drift, gradient, kick = callees
            captured = steps
            _check(captured >= 0, "repeat count must be nonnegative", site=1)
            any = captured > 0
            def when_any(p, q):
                _check_traced(captured >= 1, "repeat count must be positive", site=2)
                def repeat_captured(_, carried):
                    g, p, q, value = carried
                    q = drift(q, p, h)
                    value, g = gradient(q)
                    p = kick(p, g, h)
                    return g, p, q, value
                g, p, q, value = jax.lax.fori_loop(0, captured, repeat_captured, _start(repeat_captured, 0, (None, p, q, jnp.float64(0.0))))
                p = kick(p, g, h)
                return p, q, value
            def unless_any(p, q):
                value = jnp.float64(-1.0)
                return p, q, value
            p, q, value = jax.lax.cond(any, when_any, unless_any, p, q)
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
                _check_traced(ok, "the value must be allowed", site=1)
                x = add(x, x)
                return x
            x = jax.lax.cond(take, when_take, lambda x: x, x)
            return x
        """
    # A switch counts its cases from one; a case with no step is a lambda.
    @test printed(:chosen) == """
        def chosen(callees, k, x, delta):
            (add,) = callees
            _check((k >= 1) & (k <= 3), "switch selector is out of range", site=1)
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
            _check(n >= 0, "repeat count must be nonnegative", site=1)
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
            _check((level >= 0) & (level < bank.shape[0]), "indexed storage index is out of range", site=1)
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
            i = np.int32(0)
            _check(count >= 0, "repeat count must be nonnegative", site=1)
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
        "def verify(callees, ok, x):\n    _check(ok, \"the step size must be positive\", site=1)\n    return x\n"
    # A literal is a NumPy integer, which JAX knows while it traces.
    @test occursin("    k = np.int64(3)\n    n = k\n    buf = zero_columns(col, n)\n", printed(:literal))
    @test occursin("jax.config.update(\"jax_enable_x64\", True)", jax_prelude())
    @test !occursin("jax_enable_x64", jax_prelude(; x64 = false))
end

@testset "a loop with independent passes is one map" begin
    # A pass that skips its replacement writes nothing: one write for all passes.
    text = printed(:chosen_active)
    @test count("jax.vmap(", text) == 1 && !occursin("fori_loop", text)
    @test count("_replace_some_slices(", text) == 2 && occursin("m = _replace_some_slices(m, 1, m_positions, m_slices)", text)
    advance = batched(target(:advance).case.procedure)
    @test jax_static(advance) == [:items]
    # A pass takes its slices as arguments and returns those it replaces, and
    # the error value of the map comes before the results.
    text = jax_function(advance)
    @test text == """
        def advance_batched(callees, items, x_all, delta_all, limit_all, running_all):
            under, add = callees
            items = _static(items, "items")
            _check(items >= 0, "repeat count must be nonnegative", site=1)
            def each_item(x, delta, limit):
                def test_running(x):
                    running = under(x, limit)
                    return running, x
                def while_running(state):
                    running, x = state
                    x = add(x, delta)
                    return test_running(x)
                running, x = jax.lax.while_loop(lambda state: state[0], while_running, test_running(x))
                return x, running
            error, (x_all_slices, running_all_slices) = jax.vmap(checkify.checkify(each_item))(
                _slices(x_all, 0, 0, items), _slices(delta_all, 0, 0, items), _slices(limit_all, 0, 0, items))
            x_all = _replace_slices(x_all, 0, 0, items, x_all_slices)
            running_all = _replace_slices(running_all, 0, 0, items, running_all_slices)
            return error, (x_all, running_all)  # (x, running)
        """
    # What passes add to one slice is one operation, a skipped pass included.
    binned = printed(:binned_active)
    @test count("jax.vmap(", binned) == 1 && !occursin("fori_loop", binned) && !occursin("_replace_some", binned)
    @test occursin("    m = _add_to_slice(m, 1, m_positions, m_slices)\n    sums = _add_to_slice(sums, 0, sums_positions, sums_slices)\n", binned)
    @test occursin("own_slice = own_slice + part\n", binned)
    # Arrays are mapped along the axis they are sliced on. Where storage is
    # reused changes nothing.
    @test occursin("jax.vmap(checkify.checkify(each_item), in_axes=-1, out_axes=(0, -1))(",
        jax_function(batched(target(:leapfrog).case.procedure)))
    @test jax_function(update_in_place(advance)) == text
    # Slices at an index that is data: read before the map writes, written after it.
    @test printed(:chosen_columns) == """
        def chosen_columns(callees, m, which, n, factor):
            (scale,) = callees
            n = _static(n, "n")
            _check(n >= 0, "repeat count must be nonnegative", site=1)
            def each_j(k):
                _check_traced((k >= 1) & (k <= m.shape[1]), "indexed storage index is out of range", site=3)
                col = _read_slice(m, 1, k - 1)
                col = scale(col, factor)
                _check_traced((k >= 1) & (k <= m.shape[1]), "indexed storage index is out of range", site=5)
                if jnp.shape(col) != m.shape[:-1]:
                    raise ValueError("replacement slice axes")
                m_position, m_slice = k - 1, col
                return m_position, m_slice
            error, (m_positions, m_slices) = jax.vmap(checkify.checkify(each_j), out_axes=(0, -1))(
                _slices(which, 0, 0, n))
            m = _replace_slice(m, 1, m_positions, m_slices)
            return error, m
        """
    # A slice replaced in a branch is threaded like any other value.
    @test occursin("""
            def each_j(go, m_slice):
                def when_go(m_slice):
                    col = m_slice
                    col = scale(col, factor)
                    if jnp.shape(col) != m.shape[:-1]:
                        raise ValueError("replacement slice axes")
                    m_slice = col
                    return m_slice
                m_slice = jax.lax.cond(go, when_go, lambda m_slice: m_slice, m_slice)
                return m_slice
        """, printed(:active_columns))
    # A map among other steps hands its failures to the function around it.
    @test occursin("        _check_passes(error)\n        m = _replace_slice(m, 1, m_positions, m_slices)\n        return m\n",
        printed(:again))
    # So does a map inside a map, to the pass around it.
    nested = printed(:guarded_batched_batched)
    @test occursin("        _check_passes(error)\n        x_all = _replace_slices(", nested)
    @test occursin("\n    return error_2, x_all_by_group  # x\n", nested)
    # Without the number of passes the loop runs in order.
    p = target(:columns_of).case.procedure
    @test jax_static(p) == [:n]
    @test occursin("jax.lax.fori_loop(1, n + 1, repeat_n, m)\n    return m\n", jax_function(p; static = ()))
    @test !occursin("vmap", jax_function(p; static = ()))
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
    @test jax_static(sized) == [:n] && jax_function(sized) == jax_function(sized; static = :n)
    @test occursin("`buf = reserve of size (col[axis 1], n)` takes a size from `n`, which JAX does not know while it traces",
        refused(() -> jax_function(sized; static = ())))
    p = Procedure(:grown; inputs = [:n => Int, :k => Int], outputs = :buf,
        body = [Repeat(:k, [Literal(:n, 2)]; carried = (:n,)), Reserve(:buf; size = (:n,))], types = (; buf = V))
    @test occursin("takes a size from `n`", refused(() -> jax_function(p; static = :n)))
    @test occursin("`static` names `h`, which is Float64, not an integer",
        refused(() -> jax_function(carried(Reserve(:last; like = :q)); static = (:h,))))
    @test occursin("`static` names `m`, which is not an input", refused(() -> jax_function(sized; static = :m)))
    # The size of what an open call makes, where every item has its own.
    @test occursin("`buf = zero_columns(col, n)` takes a size from `n`", refused(() -> jax_function(batched(target(:filled).case.procedure))))
    # The passes of a map each write one slice, and all of them after the map.
    M = Matrix{Float64}
    taken = ReadSlice(:k, :which, :j; dimension = 1)
    replace_column(index) = ReplaceSlice(:m, :m, index, :v; dimension = 2)
    passes(body...) = Procedure(:passes; inputs = [:m => M, :which => Vector{Int}, :v => V, :go => Bool, :n => Int], outputs = :m,
        body = [Repeat(:n, Step[taken; body...]; index = :j, independent = true)])
    for (body, reason) in ([replace_column(:k), replace_column(:j)] => "replaces slices of `m` in two steps",
            [Repeat(:n, [replace_column(:k)])] => "replaces a slice of `m` in a loop inside it",
            [If(:go, replace_column(:k)), ReadSlice(:u, :m, :k; dimension = 2)] => "reads a slice of `m` after it replaced one",
            [replace_column(:k), ReadSlice(:u, :m, :j; dimension = 2)] => "reads a slice of `m` after it replaced one")
        @test occursin(reason, refused(() -> jax_function(passes(body...))))
        @test occursin("fori_loop", jax_function(passes(body...); static = ()))
    end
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
        expected = [interpret(p, args...; externals = JAX_FUNCTIONS) for args in t.arguments]
        only_checked = name in ONLY_CHECKED
        for (index, value) in enumerate(expected)
            r = RECORDS[(name, :call, index)]
            only_checked && @test not_compiled(r.jit)
            for (mode, run) in (only_checked ? () : (:eager => r.eager, :jit => r.jit))
                @test gave(value, run, name, index, mode)
                @test coalesce(reported(run), nothing) === nothing
            end
            @test gave(value, r.checked, name, index, :checkify)
            @test reported(r.checked) === nothing
        end
        # One batch for each choice of the static inputs, its lanes the calls.
        lanes = Int[]
        for r in values(RECORDS)
            r.name == String(name) && r.kind == "batch" || continue
            append!(lanes, r.indices)
            only_checked && @test not_compiled(r.plain)
            for run in (only_checked ? (r.checked,) : (r.plain, r.checked))
                @test hasproperty(run, :value) && length(run.value) == length(r.indices)
                hasproperty(run, :value) || continue
                for (lane, index) in zip(run.value, r.indices)
                    @test gave(expected[index], (; value = lane), name, index, :vmap)
                end
            end
            @test reported(r.checked) === nothing
        end
        @test sort(lanes) == eachindex(expected)
        @test isempty(t.static) || length(lanes) > length(unique(a -> [a[i] for i in eachindex(a) if p.inputs[i] in t.static], t.arguments))
    end

    @testset "what a caller sees of a failure: $(t.case.procedure.name)" for t in TARGETS
        name = t.case.procedure.name
        for (index, (arguments, site)) in enumerate(t.case.failures)
            @test_throws Procedures.exception(site) interpret(t.case.procedure, arguments...; externals = JAX_FUNCTIONS)
            r = RECORDS[(name, :failure, index)]
            if site.message in SHAPE_FAILURES || name in KNOWN_FAILURES
                # Decided from shapes while JAX traces: `ValueError` in every mode.
                @test all(run -> raised(run, site), (r.eager, r.jit, r.checked, r.lanes))
                continue
            end
            # The number a failure has in `error_sites`; a callee's own check has none.
            numbered = site == NOT_POSITIVE ? Int[] : [k for (k, e) in enumerate(error_sites(t.case.procedure)) if e == site]
            if returns_error(t.case.procedure)
                # The error value comes with the results in every mode.
                @test all(run -> occursin(site.message, something(reported(run), "")), (r.eager, r.jit, r.checked))
            elseif name in ONLY_CHECKED
                @test not_compiled(r.eager) && not_compiled(r.jit)
            else
                # Outside every branch and loop a value JAX knows raises at once.
                @test name in CHECK_INSIDE ? hasproperty(r.eager, :value) : raised(r.eager, site)
                # A traced value: plain `jax.jit` reports nothing, `checkify` the failure.
                @test hasproperty(r.jit, :value)
            end
            @test occursin(site.message, something(reported(r.checked), ""))
            @test all(in(numbered), r.checked.sites) && isempty(r.checked.sites) == isempty(numbered)
            # Under `jax.vmap` with `checkify` inside, each lane reports its own.
            report = something(reported(r.lanes), "")
            @test occursin(site.message, report) && occursin("at mapped index 1", report)
            @test occursin("at mapped index 0", report) == !r.mixed
        end
    end

    # A failure in a branch that a pass does not take is not reported, and the
    # report names every pass that failed: of the three items the first has a
    # value that is not allowed and does not take the branch.
    @testset "a map reports the passes that failed" begin
        run(name, kind) = RECORDS[(name, kind, 1)]
        @test reported(run(:guarded_batched, :call).jit) === nothing
        @test reported(run(:guarded_batched, :failure).jit) == "at mapped index 2: the value must be allowed (`check` failed)"
        # So does the check of a callee that uses `checkify` itself.
        @test reported(run(:logs_batched, :call).jit) === nothing
        @test reported(run(:logs_batched, :failure).jit) == "at mapped index 2: log of a nonpositive number (`check` failed)"
        # The group, then the item in it.
        @test startswith(reported(run(:guarded_batched_batched, :failure).jit),
            "at mapped index 1: Error(at mapped index 2: the value must be allowed")
        @test startswith(reported(run(:again, :failure).checked), "Error(at mapped index 1: indexed storage index is out of range")
    end

    # The key of a random number generator is an integer natively and a JAX key here.
    @testset "a value that only open calls read has the type of its target" begin
        draw = External(:draw; inputs = (UInt64, Vector{Float64}), outputs = (UInt64, Vector{Float64}))
        walk = Procedure(:walk; inputs = [:key => UInt64, :x => Vector{Float64}, :n => Int], outputs = (:x, :key),
            body = [Repeat(:n, [Call((:key, :x), draw, (:key, :x))])])
        @test interpret(walk, UInt64(3), [1.0], 2; externals = (; draw = (key, x) -> (key + 1, x .+ key))) == (; x = [8.0], key = UInt64(5))
        @test run_python(jax_function(walk), """

            def draw(key, x):
                key, used = jax.random.split(key)
                return key, x + jax.random.normal(used, x.shape)

            key = first = jax.random.key(1)
            x = start = jnp.arange(3.0)
            for _ in range(4):
                key, x = draw(key, x)
            moved, last = jax.jit(lambda key, x: walk((draw,), key, x, 4))(first, start)
            print(bool(jnp.allclose(moved, x)), bool(jnp.all(jax.random.key_data(last) == jax.random.key_data(key))))
            """) == "True True\n"
    end
    end
end

end
