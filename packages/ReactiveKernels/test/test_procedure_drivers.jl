module ProcedureDriverTests

# The printed loops that drive a cut method: `jax_driver` in Python and
# `js_driver` in JavaScript. They make the calls of host functions, which no
# target prints, and give what `interpret` gives for the whole method.
#
# `RK_JAX_PYTHON` names a Python with JAX. Node.js is found as `js_run` finds it.

using ReactiveKernels
import ReactiveKernelsJS
using ReactiveKernels: Emission, js_driver, js_run, js_source
using ReactiveKernels.Procedures
using ReactiveKernelsJAX.ProceduresJAX
using Test

include("procedure_cases.jl")
include("procedure_jax_runs.jl")

const NODE = ReactiveKernelsJS.default_node() !== nothing
const V, M = Vector{Float64}, Matrix{Float64}

# A descent that asks for a slope before its loop and in it, and for another
# step size in a branch of the loop. It keeps its path in a table.
@kernel table(x::Vector{Float64}, room::Int) = begin
    columns = zeros(length(x), room)
end
@kernel beyond(value::Float64, limit::Float64) = begin
    far = value > limit
end
@kernel moved(x::Vector{Float64}, g::Vector{Float64}, h::Float64) = begin
    y = x .- h .* g
end
const SLOPE = External(:slope; inputs = (V,), outputs = (Float64, V))
const SCALE = External(:scale; inputs = (Float64,), outputs = (Float64,))
const DESCENT = Procedure(:descent; inputs = [:x => V, :h => Float64, :limit => Float64, :n => Int, :room => Int],
    outputs = (:x, :value, :h, :path), output_names = (:x, :value, :step, :path),
    body = [Call(:path, KernelCallee(table), (:x, :room)), Call((:value, :g), SLOPE, :x), Repeat(:n, [
        Call(:far, KernelCallee(beyond), (:value, :limit)), If(:far, [Call(:h, SCALE, :h)]),
        Call(:x, KernelCallee(moved), (:x, :g, :h)), Call((:value, :g), SLOPE, :x),
        ReplaceSlice(:path, :path, :k, :x; dimension = 2)]; index = :k)])
const GIVEN = (; slope = x -> (sum(abs2, x) / 2, 1x), scale = h -> h / 2)
const CUT = cut_at(DESCENT, :slope, :scale)
const RUNS = [([3.0, -4.0], 0.5, 2.0, n, 5) for n in (0, 1, 4)]
const EXPECTED = [interpret(DESCENT, a...; externals = GIVEN) for a in RUNS]

# Every shared case that calls anything, cut at all of its calls.
const CASES = [(cut_at(case.procedure, (c.name for c in externals(case.procedure))...), case.arguments,
        [interpret(case.procedure, a...; externals = CASE_FUNCTIONS) for a in case.arguments])
    for case in PROCEDURE_CASES if !isempty(externals(case.procedure))]

# How often a run asks for another step size.
function count_of_scale(run)
    asked = Ref(0)
    interpret(DESCENT, run...; externals = (; GIVEN.slope, scale = h -> (asked[] += 1; GIVEN.scale(h))))
    asked[]
end

# The functions of `CASE_FUNCTIONS`. A matrix is an array of rows.
const CASE_JS = """
const total = (row) => row.reduce((s, v) => s + v, 0);
const HOST = {
  add: (x, delta) => x + delta,
  under: (x, limit) => x < limit,
  pair: (x, y) => 10 * x + y,
  scale: (row, factor) => row.map((v) => v * factor),
  total,
  gradient: (q) => [-total(q.map((v) => v * v)) / 2, q.map((v) => -v)],
  kick: (p, g, h) => p.map((v, i) => v + (h / 2) * g[i]),
  drift: (q, p, h) => q.map((v, i) => v + h * p[i]),
  zero_columns: (col, n) => col.map(() => new Array(n).fill(0)),
  scale_index: (col, i) => col.map((v) => v * i),
};
"""

# `js_run` gives every number as `Float64`, and a matrix as its rows.
as_js(x::Number) = x isa Bool ? x : Float64(x)
as_js(x::AbstractVector) = as_js.(x)
as_js(x::AbstractMatrix) = [as_js(collect(r)) for r in eachrow(x)]
as_js(x::NamedTuple) = map(as_js, x)
near(a::Number, b::Number) = a == b || isapprox(a, b; rtol = 1e-12)
near(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(map(near, a, b))
near(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(map(near, values(a), values(b)))
near(a, b) = false

function check_js(c, arguments, expected, host)
    # `RETURNS` declares what the kernel returns, and `run` returns what the driver does.
    # Without it `js_run` reads the driver's values as they are.
    kernel = js_source(KernelSpec(c.procedure))
    @test count("\nexport const RETURNS = ", kernel) == 1
    kernel = replace(kernel, "\nexport const RETURNS = " => "\nconst RETURNS = ")
    source = string(kernel, "\n", js_driver(c; name = :driven), "\n", host,
        "\nexport const run = (...given) => driven(kernel, HOST, ...given);\n")
    for (outcome, e) in zip(js_run(source, :run, arguments), expected)
        @test outcome.error === nothing && !outcome.inputs_mutated && near(outcome.value, as_js(e))
    end
end

const PYTHON_RUNS = raw"""
def host(function, calls):
    def called(*arguments):
        # An ordinary Python function: it never sees a value that JAX traces.
        assert not any(isinstance(a, jax.core.Tracer) for a in arguments)
        calls.append(function.__name__)
        return function(*arguments)
    return called


def check(got, want):
    got = got if isinstance(got, tuple) else (got,)
    for g, w in zip(got, want, strict=True):
        g = np.asarray(g)
        assert g.dtype == w.dtype and g.shape == w.shape and np.allclose(g, w, rtol=1e-12, atol=0), (g, w)
"""

@testset "a driver is asked of its back end like every other source" begin
    for (target, driver, package) in ((:jax, ReactiveKernels.jax_driver, "ReactiveKernelsJAX"), (:js, js_driver, "ReactiveKernelsJS"))
        @test Base.return_types(driver, Tuple{Cut}) == [String]
        backend = pop!(Emission.TARGETS, target)
        try
            @test_throws Emission.MissingTargetError(target, nameof(driver)) driver(CUT)
            @test_throws "using $package" driver(CUT)
        finally
            Emission.register_target!(target, backend)
        end
    end
end

@testset "a Python loop makes the calls of two host functions" begin
    source, driver = jax_source(CUT.procedure; static = :room), jax_driver(CUT)
    @test startswith(driver, "import contextlib\n") && occursin("def run_descent_at_slope_and_scale(enter, supply, x, h, limit, n, room, kept=None):", driver)
    # One call of each host function in the text, though the method calls `slope` at two places.
    @test count("supply[\"slope\"](", driver) == 1 && count("supply[\"scale\"](", driver) == 1 && !occursin("callback", source.text * driver)
    @test occursin("def go(", jax_driver(CUT; name = :go))
    @test_throws "is not a name a Python function can have" jax_driver(CUT; name = Symbol("a b"))
    @test_throws "is not a name a Python function can have" jax_driver(CUT; name = :supply)
    if python_available()
        text = """
        calls, entered, kept = [], [], {}


        def slope(x):
            return float(np.sum(np.asarray(x) ** 2)) / 2, np.asarray(x)


        def scale(h):
            return float(h) / 2


        @functools.partial(jax.jit, static_argnums=($(findfirst(==(:room), CUT.procedure.inputs) - 1),))
        def enter(*arguments):
            entered.append(isinstance(arguments[0], jax.core.Tracer))
            return descent_at_slope_and_scale(*arguments)


        supply = {"slope": host(slope, calls), "scale": host(scale, calls)}
        for arguments, want, asked in $(py_tuple([py_tuple([py_tuple([a isa Vector ? py(a) : string(a) for a in run]), py_tuple(py.(values(e))),
            py_tuple([run[4] + 1, count_of_scale(run)])]) for (run, e) in zip(RUNS, EXPECTED)])):
            for keep in (None, kept, kept):
                calls.clear(), entered.clear()
                check(run_descent_at_slope_and_scale(enter, supply, *arguments, kept=keep), want)
                assert (calls.count("slope"), calls.count("scale")) == asked, calls
                print(*entered)
        """
        # Uncompiled entries say `False`, compilations `True`; an entry that runs compiled says nothing.
        # The first run compiles once, and none does that knows the sizes.
        lines = split(run_python(source.text, "\n\n", driver, "\n\n", PYTHON_RUNS, "\n\n", text), "\n")
        @test count("True", join(lines)) == 1 && all(isempty, lines[8:9])
    else
        @test_skip "no Python with JAX"
    end
end

@testset "a JavaScript loop makes the calls of two host functions" begin
    driver = js_driver(CUT)
    @test occursin("export function run_descent_at_slope_and_scale(enter, supply, x, h, limit, n, room) {", driver)
    @test occursin("return { x, value, step: h, path };", driver) && count("supply.slope(", driver) == 1 && count("supply.scale(", driver) == 1
    @test occursin("export function go(", js_driver(CUT; name = :go))
    @test_throws "is not a JavaScript function name" js_driver(CUT; name = Symbol("a b"))
    if NODE
        check_js(CUT, RUNS, EXPECTED, """
        const slope = (x) => [x.reduce((s, v) => s + v * v, 0) / 2, Array.from(x)];
        const scale = (h) => h / 2;
        const HOST = { slope, scale };
        """)
    else
        @test_skip "no node on the PATH"
    end
end

# A walk with a random number generator, whose key only open calls read, and
# results of a host function as a tuple.
const KEY, PAIR = UInt64, Tuple{Float64,Int}
const WALK = Procedure(:walk; inputs = [:key => KEY, :x => V, :n => Int], outputs = (:x, :seen), body = [
    Call(:seen, External(:look; inputs = (V,), outputs = (PAIR,)), :x),
    Repeat(:n, [Call((:key, :sub), External(:split; inputs = (KEY,), outputs = (KEY, KEY)), :key),
        Call(:g, External(:pull; inputs = (V,), outputs = (V,)), :x), Call(:x, External(:noise; inputs = (KEY, V, PAIR), outputs = (V,)), (:sub, :g, :seen))])])

@testset "a random key and a tuple in the Python loop" begin
    c = cut_at(WALK, :look, :pull)
    if python_available()
        run_python(jax_function(c.procedure; name = "method"), "\n\n", jax_driver(c; name = "run"), "\n\n", raw"""
def split(key):
    return tuple(jax.random.split(key))


def noise(key, x, seen):
    return x * seen[0] + jax.random.normal(key, x.shape) + seen[1]


def counted(*arguments):
    traced.append(isinstance(arguments[0], jax.core.Tracer))
    return method((split, noise), *arguments)


supply = {"look": lambda x: (0.5, 2), "pull": lambda x: np.asarray(x) / 2}
for make in (jax.random.key, jax.random.PRNGKey):
    enter, kept, start, traced = jax.jit(counted), {}, [1.0, -2.0], []
    key, x = make(3), jnp.asarray(start)
    for _ in range(4):
        key, sub = split(key)
        x = noise(sub, x / 2, (0.5, 2))
    for _ in range(3):
        got, seen = run(enter, supply, make(3), start, 4, kept=kept)
        assert np.allclose(got, x, rtol=1e-12) and seen == (0.5, 2), (got, x, seen)
    assert sum(traced) == 1, traced
""")
        @test true
    else
        @test_skip "no Python with JAX"
    end
end

@testset "a tuple of one, keys in a tuple and an empty list in the Python loop" begin
    F, KEYS = Float64, Tuple{KEY,KEY}
    one = Procedure(:one; inputs = [:x => F, :n => Int], outputs = :x, body = [Repeat(:n, [
        Call(:t, External(:wrap; inputs = (F,), outputs = (Tuple{F},)), :x), Call(:x, External(:unwrap; inputs = (Tuple{F},), outputs = (F,)), :t)])])
    keys = Procedure(:keys; inputs = [:key => KEY, :x => F, :n => Int], outputs = :x, body = [Repeat(:n, [
        Call(:pair, External(:split; inputs = (KEY,), outputs = (KEYS,)), :key), Call(:v, External(:ask; inputs = (F,), outputs = (F,)), :x),
        Call((:key, :x), External(:noise; inputs = (KEYS, F), outputs = (KEY, F)), (:pair, :v))])])
    list = Procedure(:list; inputs = [:x => F, :n => Int], outputs = :x, body = [Repeat(:n, [
        Call(:t, External(:find; inputs = (F,), outputs = (Vector{Int},)), :x), Call(:x, External(:grow; inputs = (F, Vector{Int}), outputs = (F,)), (:x, :t))])])
    if python_available()
        parts = [string(jax_function(c.procedure; name = "m_$n"), "\n\n", jax_driver(c; name = "r_$n"), "\n\n")
            for (n, c) in (("one", cut_at(one, :wrap)), ("keys", cut_at(keys, :ask)), ("list", cut_at(list, :find)))]
        run_python(parts..., raw"""
enter = jax.jit(functools.partial(m_one, (lambda t: t[0] + 1,)))
assert r_one(enter, {"wrap": lambda x: (float(x) / 2,)}, 1.0, 2) == 1.75


def split(key):
    return tuple(jax.random.split(key))


def noise(keys, x):
    return keys[0], x + jax.random.normal(keys[1])


enter = jax.jit(functools.partial(m_keys, (split, noise)))
for make in (jax.random.key, jax.random.PRNGKey):
    key, x = make(3), 1.0
    for _ in range(3):
        pair = split(key)
        key, x = noise(pair, x / 2)
    got = r_keys(enter, {"ask": lambda x: x / 2}, make(3), 1.0, 3)
    assert np.allclose(got, x, rtol=1e-12), (got, x)

enter = jax.jit(functools.partial(m_list, (lambda x, t: x + 1 + t.shape[0],)))
for found, want in (([], 3.0), ([4, 5], 7.0), (np.array([4, 5]), 7.0)):
    assert r_list(enter, {"find": lambda x: found}, 1.0, 2) == want
""")
        @test true
    else
        @test_skip "no Python with JAX"
    end
end

@testset "a call keeps its own name in `supply`" begin
    double = External(:double; inputs = (Float64,), outputs = (Float64,))
    grown = External(:grown!; inputs = (Float64,), outputs = (Float64,))
    named(callee) = Procedure(:named; inputs = [:x => Float64, :n => Int], outputs = :x, body = [Repeat(:n, [Call(:x, double, :x), Call(:x, callee, :x)])])
    c = cut_at(named(grown), :double, :grown!)
    @test occursin("supply.double(", js_driver(c)) && occursin("supply[\"grown!\"](", js_driver(c))
    @test occursin("supply[\"double\"](", jax_driver(c)) && occursin("supply[\"grown!\"](", jax_driver(c))
    if NODE
        # A kernel's input cannot be named after `grown!`.
        p = named(External(:new; inputs = (Float64,), outputs = (Float64,)))
        host = "\nconst HOST = { double: (x) => 2 * x, new: (x) => x + 1 };\n"
        check_js(cut_at(p, :double, :new), [(1.5, n) for n in (0, 3)],
            [interpret(p, 1.5, n; externals = (; double = x -> 2x, new = x -> x + 1)) for n in (0, 3)], host)
    else
        @test_skip "no node on the PATH"
    end
end

@testset "every shared case, with all of its calls made by the printed loops" begin
    if python_available()
        source, runs = IOBuffer(), String[]
        for (k, (c, arguments, expected)) in enumerate(CASES)
            print(source, jax_function(c.procedure; name = "method_$k"), "\n\n", jax_driver(c; name = "run_$k"), "\n\n")
            push!(runs, string("(method_$k, run_$k, ", py_tuple([py_tuple([py_tuple(py.(a)), py_tuple(py.(results_of(e)))]) for (a, e) in zip(arguments, expected)]), ")"))
        end
        names = unique(call.callee.name for (c, _, _) in CASES for call in c.calls)
        run_python(String(take!(source)), PYTHON_RUNS, "\n\nsupply = {", join(("\"$n\": host($n, [])" for n in names), ", "), "}\n",
            "for method, run, runs in (", join(runs, ",\n    "), ",):\n",
            "    enter = jax.jit(functools.partial(method, ()))\n    for arguments, want in runs:\n",
            "        check(run(enter, supply, *arguments), want)\n")
        @test true
    else
        @test_skip "no Python with JAX"
    end
    if NODE
        unprinted = Symbol[]
        for (c, arguments, expected) in CASES
            try
                check_js(c, arguments, expected, CASE_JS)
            catch e
                e isa Union{ReactiveKernels.JSEmissionError,ProcedureError} || rethrow()
                push!(unprinted, c.procedure.name)
            end
        end
        # A kernel's input cannot have the name `result`.
        @test unprinted == [:swaps_at_pair]
    else
        @test_skip "no node on the PATH"
    end
end

end
