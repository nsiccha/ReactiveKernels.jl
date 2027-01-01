module JAXGlobalTests
# Julia reads a global that is not `const` at each call, so its value can change after the
# export. The module had the value it held at the export, and kept giving the old result. Such a
# global is an input: a keyword of the exported functions, and an input of `prepare_data` in a
# module with data. A `const` global is written as its value.
#
# Each module is exported once and called with the first and with changed values, and compared
# with a native kernel that was prepared before the change.

using ReactiveKernels, ReactiveKernelsJAX, Test
using ReactiveKernels.Procedures
using LinearAlgebra: I
include("jax_python.jl")

module Rates
export RATE
RATE = 1.5
const FIXED = 4.0
end
using .Rates
SCALE = 2.0
COUNT = 3
# Julia infers the result of a function that reads a global of a declared type.
LIMIT::Float64 = 0.4
FLAG = true
WEIGHTS = [1.0, 2.0, 3.0]
MATRIX = [1.0 2.0 3.0; 0.5 -1.0 2.0]
INDEX = [3, 1, 2]
PAIR = (2.0, 3)
RECORD = (; a = 2.0, w = [1.0, 0.5, 0.25])
NESTED = (; a = (; b = 2.0, n = 2), w = [1, 2, 3])
MASK = [true, false, true]
SMALL = 1.5f0
SPAN = 2:3
const KEPT = 2.5
const KEPT_WEIGHTS = [1.0, 2.0, 3.0]
NAME = "a"
MODE = :double
RULE = Val(2)
CHOICE = abs
const FIRST = (; SCALE, COUNT, LIMIT, FLAG, WEIGHTS, MATRIX, INDEX, PAIR, RECORD, NESTED, MASK, SMALL, SPAN, RATE)
const CHANGED = (; SCALE = -3.5, COUNT = 5, LIMIT = 0.7, FLAG = false, WEIGHTS = [0.5, -1.0, 4.0],
                 MATRIX = [2.0 0.0 1.0; 1.5 1.0 -2.0], INDEX = [2, 3, 1], PAIR = (0.5, 7),
                 RECORD = (; a = -1.0, w = [2.0, 0.0, 1.0]), NESTED = (; a = (; b = -0.5, n = 4), w = [3, 0, -1]),
                 MASK = [false, true, true], SMALL = -0.25f0, SPAN = 1:2, RATE = 0.25)
function set_globals(values)
    for (name, value) in pairs(values)
        Core.eval(name === :RATE ? Rates : @__MODULE__, :($name = $value))
    end
end

# A helper that reads the global, one that calls it, and one whose argument has its name.
scaled(v) = SCALE * v
limited(v) = LIMIT * v
twice_limited(v) = limited(v) + limited(2 * v) * LIMIT
twice_scaled(v) = scaled(v) + scaled(2 * v) * SCALE
shadowed(SCALE) = scaled(SCALE) + SCALE
@traceable source_scaled(v) = SCALE * v
@traceable source_twice(v) = source_scaled(v) + scaled(v)
@traceable by_default(v; by = SCALE, n = COUNT) = by * v + n
@traceable guarded(v) = v < SCALE - 10 ? throw(DomainError(v)) : v * SCALE

# Each program is a `@traceable` helper and a plain function, which is translated from its
# lowered code, on the device and in `prepare_data`. Its arguments here are the globals it needs.
const PROGRAMS = Pair{Symbol,Vector{Symbol}}[]
macro programs(block)
    definitions = Any[]
    for ex in block.args
        ex isa LineNumberNode && continue
        call, body = ex.args
        name, reads = call.args[1], call.args[2:end]
        push!(definitions, :(@traceable $(Symbol(name, :_source))(x) = $body), :($(Symbol(name, :_plain))(x) = $body),
              :(push!(PROGRAMS, $(QuoteNode(name)) => Symbol[$(QuoteNode.(reads)...)])))
    end
    esc(Expr(:block, definitions...))
end
@programs begin
    number(SCALE) = sum(SCALE .* x)
    twice_read(SCALE) = SCALE * x[1] + SCALE * x[2]
    integer(COUNT) = sum(COUNT .* x)
    typed(LIMIT) = LIMIT * sum(x)
    vector(WEIGHTS) = sum(WEIGHTS .* x)
    matrix(MATRIX) = sum(MATRIX * x)
    entry(WEIGHTS) = WEIGHTS[2] * x[1]
    positions(INDEX) = x[INDEX[1]] * x[1]
    of_a_tuple(PAIR) = PAIR[1] * x[1] + PAIR[2] * x[2]
    of_a_record(RECORD) = RECORD.a * sum(RECORD.w .* x)
    condition(FLAG) = FLAG ? sum(x) : 2 * x[1]
    limit(LIMIT) = x[1] > LIMIT ? x[1] : 3 * x[2]
    imported(RATE) = RATE * sum(x)
    qualified(RATE) = Rates.RATE * sum(x) + Rates.FIXED
    several(SCALE, WEIGHTS) = SCALE * sum(WEIGHTS .* x)
    in_a_helper(SCALE) = scaled(x[1])
    in_a_helper_of_a_helper(SCALE) = twice_scaled(x[1]) + scaled(x[2])
    in_a_source_helper(SCALE) = source_twice(x[1])
    beside_its_name(SCALE) = shadowed(x[1]) + shadowed(x[2])
    dotted_helper(LIMIT) = sum(limited.(x))
    dotted_helper_of_a_helper(LIMIT) = sum(twice_limited.(x) .* x)
    mapped(SCALE) = sum(map(scaled, x))
    mapped_closure(SCALE) = sum(map(v -> SCALE * v, x))
    comprehension(SCALE) = sum([SCALE * v for v in x])
    in_a_loop(SCALE) = begin s = 0.0; for i in eachindex(x); s += SCALE * x[i] + scaled(s); end; s end
    in_a_typed_loop(LIMIT) = begin s = 0.0; for i in 1:length(x); s += LIMIT * x[i] + limited(s); end; s end
    a_filled_vector(LIMIT) = begin y = zeros(3); for i in eachindex(x); y[i] = LIMIT * x[i]; end; sum(y .* x) end
    added_entries(LIMIT) = begin y = zeros(3); for i in 1:3; y[i] += LIMIT * x[i]; end; sum(y .* x) end
    nested(NESTED) = NESTED.a.b * x[1] + NESTED.a.n + sum(NESTED.w .* x)
    selected(MASK) = sum(x[MASK])
    span(SPAN) = sum(x[SPAN])
    single(SMALL) = SMALL * x[1]
    power(COUNT) = x[1]^COUNT
    a_length(WEIGHTS) = length(WEIGHTS) * x[1]
    a_default(SCALE, COUNT) = by_default(x[1])
    no_default(COUNT) = by_default(x[1]; by = 3.0)
    a_check(SCALE) = guarded(x[1])
    folded(LIMIT) = sum(limited, x)
    generated(WEIGHTS) = sum(WEIGHTS[i] * x[i] for i in 1:length(x))
    filtered(LIMIT) = sum(v for v in x if v > LIMIT - 0.4; init = 0.0)
    kept(SCALE) = KEPT * scaled(x[1]) + sum(KEPT_WEIGHTS .* x)
end
# A plain function with a comprehension or a generator is not translated.
ways(name) = name in (:comprehension, :generated, :filtered) ? (:source,) : (:source, :plain)
for (name, _) in PROGRAMS, way in ways(name)
    f = Symbol(name, :_, way)
    @eval @kernel $(Symbol(f, :_device))(q::Vector{Float64}) = begin
        total::Float64 = $f(q)
        return total
    end
    @eval @kernel $(Symbol(f, :_host))(s::Float64, q::Vector{Float64}) = begin
        held::Float64 = $f(q)
        total::Float64 = s * held
        return total
    end
end
const X = [0.5, -1.0, 0.25]
kernel_of(names...) = getglobal(@__MODULE__, Symbol(join(names, "_")))

# The recipes themselves, a plate whose cell has an input of the global's name, a scan and an
# ODE's right-hand side.
@kernel recipe(q::Vector{Float64}) = begin
    y = SCALE .* q .+ Rates.RATE
    total::Float64 = sum(y)
end
@kernel cells(q::Vector{Float64}) = begin
    y = plate(q) do SCALE
        shadowed(SCALE) * SCALE
    end
    total::Float64 = sum(y)
end

@kernel running(q::Vector{Float64}) = begin
    state::Vector{Float64} = scan(q; init = 0.0) do carry, v
        next = carry * LIMIT + scaled(v)
        next, next
    end
    total::Float64 = sum(state)
end
decay(t, y, k) = -k .* y .+ limited.(y) .* SCALE
@kernel solved(q::Vector{Float64}) = begin
    states = rk_ode_rk45_tol(decay, q, 0.0, [0.1, 0.4], 1e-10, 1e-10, 10_000, 0.5)
    total::Float64 = sum(states)
end
solution(q) = sum(q) * sum(exp((LIMIT * SCALE - 0.5) * t) for t in (0.1, 0.4))
@kernel ragged(q::Vector{Float64}, rows::Vector{Vector{Float64}}, group::Vector{Int}) = begin
    y = plate(rows, group) do row, k
        sum(limited.(row)) * q[k] + SCALE
    end
    total::Float64 = sum(y)
end
@kernel sine_graph(x::Float64) = begin
    y::Float64 = sin(SCALE * x)
    dy::Float64 = SCALE * cos(SCALE * x)
end
const sine = scalar_derivative_rule(sine_graph; primal = :y, partials = (x = :dy,))
@kernel by_a_rule(q::Vector{Float64}) = begin
    total::Float64 = sine(q[1])
end
# The global decides a length, a number of steps, a type or a method.
@kernel sized(q::Vector{Float64}) = begin
    total::Float64 = sum(q[1] .* ones(COUNT)) + sum(q)
end
@kernel stepped(s::Float64, q::Vector{Float64}) = begin
    held::Vector{Float64} = q .* COUNT
    total::Float64 = begin a = s; for i in 1:COUNT; a = a * 0.5 + held[1]; end; a end
end
@kernel looped(q::Vector{Float64}) = begin
    total::Float64 = begin a = q[1]; for i in 1:COUNT; a = a * 0.5 + q[2]; end; a end
end
@kernel by_type(q::Vector{Float64}) = begin
    total::Float64 = sum(q) * (Val(COUNT) isa Val{3} ? 2 : 1)
end

const CASES = NamedTuple[]
native(kernel, exact) = something(exact, prepare(kernel; want = :total, type_stability_level = :rk))
case(name, kernel, args, reads; have = (:q,), data = (), exact = nothing, tolerance = 1e-12, options...) =
    push!(CASES, (; name, args, reads, kernel, native = native(kernel, exact), have, data, tolerance, options = NamedTuple(options)))
for (name, reads) in PROGRAMS, way in ways(name)
    case("$name, $way", kernel_of(name, way, :device), (X,), reads)
    case("$name, $way, in prepare_data", kernel_of(name, way, :host), (2.0, X), reads; have = (:s, :q), data = (:q,))
end
case("a recipe", recipe, (X,), [:SCALE, :RATE])
case("a cell's input of the same name", cells, (X,), [:SCALE])
case("a scan", running, (X,), [:LIMIT, :SCALE])
case("an ODE", solved, (X,), [:SCALE, :LIMIT]; exact = solution, tolerance = 1e-8)
case("a length named in `static`", sized, (X,), [:COUNT]; static = :COUNT)
case("a number of steps named in `static`", looped, (X,), [:COUNT]; static = :COUNT)
case("a number of steps from prepare_data", stepped, (2.0, X), [:COUNT]; have = (:s, :q), data = (:q,))

for plate_layout in (:padded, :groups, :chains)
    case("a plate of ragged rows, $plate_layout", ragged, (X, [[1.0, 2.0], Float64[], [3.0]], [2, 1, 2]), [:LIMIT, :SCALE];
         have = (:q, :rows, :group), data = (:rows, :group), plate_layout)
end

@testset "a global that is not constant is an input" begin
    sources = [try
                   jax_source(c.kernel; c.have, want = :total, (isempty(c.data) ? (;) : (; c.data))..., c.options...)
               catch e
                   e
               end for c in CASES]
    emitted = findall(s -> s isa JAXSource, sources)
    runs = [(k, values) for k in emitted for values in (FIRST, CHANGED)]
    results = rk_jax_available() ? rk_jax_evaluate_cases([(; src = sources[k], CASES[k].args, grad = true,
        prepare = !isempty(CASES[k].data), globals = values[Tuple(CASES[k].reads)]) for (k, values) in runs]) : []
    got = Dict((k, values === FIRST) => r for ((k, values), r) in zip(runs, results))
    @testset "$(c.name)" for (k, (c, src)) in enumerate(zip(CASES, sources))
        src isa JAXSource || (showerror(stdout, src); println())
        @test src isa JAXSource
        src isa JAXSource || continue
        takes = only(f for f in src.functions if f.name == (isempty(c.data) ? "kernel" : "prepare_data")).inputs
        @test Set(first.(takes)) == Set([String.(isempty(c.data) ? c.have : c.data)...; String.(c.reads)])
        rk_jax_available() || continue
        for values in (FIRST, CHANGED)
            set_globals(values)
            f(u) = Base.invokelatest(c.native, u, c.args[2:end]...)
            r = got[(k, values === FIRST)]
            @test haskey(r, :value) && isapprox(r.value, f(c.args[1]); rtol = c.tolerance)
            haskey(r, :error) && println(c.name, ": ", r.error)
            slope = c.args[1] isa Number ? only(rk_fd_gradient(v -> f(only(v)), [c.args[1]])) : rk_fd_gradient(f, c.args[1])
            @test haskey(r, :grad) && isapprox(r.grad, slope; rtol = 1e-5, atol = 1e-6)
        end
        set_globals(FIRST)
    end
end

# The derivative in a global, here through a helper, a plate and an ODE's sensitivities, beside
# the differences of the native kernel. One value serves two functions of a module, and
# `bind_gradient` takes it with the data.
function python(script, sources::Pair...)
    dir = mktempdir()
    for (name, src) in sources
        write(joinpath(dir, "$name.py"), src)
    end
    path = joinpath(dir, "run.py")
    write(path, "import sys, jax, numpy as np\nsys.path.insert(0, " * repr(dir) * ")\nclose = lambda a, b, tol=1e-6: np.testing.assert_allclose(a, b, rtol=tol)\n" * script)
    rk_jax_passes(`$path`)
end
function slope_in_scale(f, args...; h = 1e-5)
    at(v) = (set_globals((; SCALE = v)); Base.invokelatest(f, args...))
    slope = (at(CHANGED.SCALE + h) - at(CHANGED.SCALE - h)) / 2h
    set_globals(FIRST)
    slope
end
@testset "the derivative in a global" begin
    for (kernel, exact, more) in ((recipe, nothing, ", RATE=1.5"), (cells, nothing, ""),
                                  (running, nothing, ", LIMIT=0.4"), (solved, solution, ", LIMIT=0.4"))
        src = jax_source(kernel; want = :total)
        rk_jax_available() && @test python("""
            import model
            x = np.asarray($(repr(X)))
            slope = jax.jit(jax.grad(lambda SCALE: model.kernel(x, SCALE=SCALE$more)))($(CHANGED.SCALE))
            close(slope, $(slope_in_scale(native(kernel, exact), X)), 1e-5)
            """, "model" => src)
    end
end

# JAX has no reverse-mode gradient of a loop whose number of steps is an input.
@testset "a number of steps as an input" begin
    set_globals(CHANGED)
    value = Base.invokelatest(prepare(looped; want = :total), X)
    set_globals(FIRST)
    src = jax_source(looped; want = :total)
    rk_jax_available() && @test python("import model\nclose(jax.jit(model.kernel)(np.asarray($(repr(X))), COUNT=$(CHANGED.COUNT)), $value, 1e-12)\n",
                                       "model" => src)
end

@kernel posterior(q::Vector{Float64}, s::Float64, w::Vector{Float64}) = begin
    centred::Vector{Float64} = w .- SCALE
    parts::Vector{Float64} = scaled(q) .* centred .+ s
    total::Float64 = -sum(abs2, parts) + WEIGHTS[1]
end
@testset "several functions of a module" begin
    want = (; have = (:q, :s, :w), functions = (log_density = :total, parts = :parts))
    s, w = 0.7, [2.0, -1.0, 0.5]
    set_globals(CHANGED)
    natives = [Base.invokelatest(prepare(posterior; have = want.have, want = v), X, s, w) for v in (:total, :parts)]
    set_globals(FIRST)
    plain, split = jax_source(posterior; want...), jax_source(posterior; want..., data = (:s, :w))
    inputs = Dict(f.name => first.(f.inputs) for f in plain.functions)
    @test inputs["log_density"] == ["q", "s", "w", "SCALE", "WEIGHTS"]
    # The functions share one computation, so they take the same globals, as they take `w`.
    @test inputs["parts"] == inputs["log_density"]
    @test [last(p) for p in jax_data_inputs(split)] == [:s, :w, :SCALE, :WEIGHTS]
    rk_jax_available() && @test python("""
        import plain, split
        s, q, w = $s, np.asarray($(repr(X))), np.asarray($(repr(w)))
        named = dict(SCALE=$(CHANGED.SCALE), WEIGHTS=np.asarray($(repr(CHANGED.WEIGHTS))))
        prepared = split.prepare_data(s=s, w=w, **named)
        close(plain.log_density(q, s, w, **named), $(natives[1]), 1e-12)
        close(split.log_density(q, **prepared), $(natives[1]), 1e-12)
        close(plain.parts(q, s, w, **named), $(repr(natives[2])), 1e-12)
        close(split.parts(q, **prepared), $(repr(natives[2])), 1e-12)
        value, slope = split.bind_gradient(split.log_density, prepared)(q[None])
        close(value[0], $(natives[1]), 1e-12)
        close(slope[0], jax.grad(plain.log_density)(q, s, w, **named), 1e-12)
        """, "plain" => plain, "split" => split)
end

# An input check (`input_check!`) sees the value that the module is given, not that of the export:
# where `prepare_data` runs it, where a function does as it has the check's other argument, and
# where the checked kernel is called in the cells of a plate.
@traceable counted(w) = (length(w) == COUNT || throw(DimensionMismatch("w must have COUNT entries")); nothing)
@traceable counted_beside(w, n) = (length(w) == n + COUNT || throw(DimensionMismatch("w must have n + COUNT entries")); nothing)
@kernel checked(c::Float64, w::Vector{Float64}) = begin
    s::Float64 = sum(w)
    total::Float64 = s * c
end
ReactiveKernels.input_check!(checked, :w, counted, :w)
@kernel checked_beside(c::Float64, n::Int64, w::Vector{Float64}) = begin
    s::Float64 = sum(w)
    total::Float64 = s * c + n
end
ReactiveKernels.input_check!(checked_beside, :w, counted_beside, :w, :n)
@kernel checked_child(w::Vector{Float64}, t::Float64) = begin
    s = sum(w)
    r = s * t
end
ReactiveKernels.input_check!(checked_child, :w, counted, :w)
@kernel checked_cells(c::Float64, w::Vector{Float64}, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        checked_child(w, t)
    end
    total::Float64 = c * sum(y)
end
@testset "an input check that reads a global" begin
    modules, lines, expected = Pair{String,Any}[], String[], Any[]
    for (kernel, more, datas) in ((checked, (;), ((), (:w,))), (checked_beside, (; n = 1), ((), (:w,), (:n, :w))),
                                  (checked_cells, (; ts = [0.5, -2.0]), ((), (:w,), (:w, :ts))),
                                  (checked_cells, (; ts = Float64[]), ((), (:w,), (:w, :ts)))), data in datas
        have = (:c, (kernel === checked_beside ? (:n, :w) : kernel === checked_cells ? (:w, :ts) : (:w,))...)
        src = jax_source(kernel; have, want = :total, (isempty(data) ? (;) : (; data))...)
        name = "model" * string(length(modules))
        push!(modules, name => src)
        takes = only(f for f in src.functions if f.name == (isempty(data) ? "kernel" : "prepare_data")).inputs
        @test "COUNT" in first.(takes)
        f = prepare(kernel; have, want = :total)
        for count in (FIRST.COUNT, CHANGED.COUNT), entries in (FIRST.COUNT, CHANGED.COUNT) .+ get(more, :n, 0)
            given = (; c = 1.5, more..., w = collect(1.0:entries))
            set_globals((; COUNT = count))
            native = try
                Base.invokelatest(f, (given[h] for h in have)...)
            catch e
                e isa DimensionMismatch || rethrow()
                "refused"
            end
            set_globals(FIRST)
            # A plate without cells makes no call, so it runs no check.
            @test (native == "refused") == (entries != count + get(more, :n, 0) && get(more, :ts, 1:1) != [])
            value(h) = given[h] isa Vector ? "np.asarray([" * join(given[h], ", ") * "], dtype=float)" : repr(given[h])
            live = join((value(h) for h in have if !(h in data)), ", ")
            named = join([String(h) * "=" * value(h) for h in data], ", ")
            push!(lines, isempty(data) ? "lambda: $name.kernel($live, COUNT=$count)" :
                "lambda: $name.kernel($live, **$name.prepare_data($named, COUNT=$count))")
            push!(expected, native)
            isempty(data) && continue
            # `prepare_data` alone refuses the data if it has all that the check reads, and in a
            # plate also what decides whether there are cells.
            knows = kernel === checked || (kernel === checked_beside ? :n : :ts) in data
            push!(lines, "lambda: ($name.prepare_data($named, COUNT=$count), 0.0)[1]")
            push!(expected, native == "refused" && knows ? "refused" : 0.0)
        end
    end
    rk_jax_available() && @test python("""
        import $(join(first.(modules), ", "))
        def outcome(call):
            try:
                value = jax.block_until_ready(call())
                jax.effects_barrier()
                return float(value)
            except Exception as e:
                return "refused" if "COUNT entries" in str(e) else "another error: " + repr(e)
        calls = [$(join(lines, ",\n         "))]
        expected = [$(join(repr.(expected), ", "))]
        got = [outcome(call) for call in calls]
        wrong = [(k, a, b) for k, (a, b) in enumerate(zip(got, expected))
                 if (a != b if "refused" in (a, b) or isinstance(a, str) else abs(a - b) > 1e-12 * abs(b))]
        assert not wrong, wrong
        """, modules...)
end

@testset "`$checks` checks, $T" for checks in (:checkify, :nan), T in (Float64, Float32)
    src = jax_source(running; want = :total, runtime_checks = checks, float_type = T,
                     (checks === :nan ? (; rejecting = (:kernel,)) : (;))...)
    @test occursin("SCALE: ArrayLike", string(src))
    set_globals(CHANGED)
    value = Base.invokelatest(prepare(running; want = :total), X)
    set_globals(FIRST)
    rk_jax_available() && @test python("""
        import model
        from jax.experimental import checkify
        f = lambda x: model.kernel(x, SCALE=$(CHANGED.SCALE), LIMIT=$(CHANGED.LIMIT))
        got = checkify.checkify(f)(np.asarray($(repr(X)), dtype=np.$(lowercase(string(T)))))[1]
        close(got, $value, 1e-5)
        """, "model" => src)
end

# A module that has no check but those of `first` and `last` imports on a JAX without our fork, and
# calls its functions there through helpers that take the globals too (`_JAX_WITHOUT_FORK`).
@kernel ended(q::Vector{Float64}, y::Vector{Float64}) = begin
    total::Float64 = SCALE * first(q) + limited(last(q)) * sum(WEIGHTS .* y)
end
@testset "`$checks` checks without our JAX fork" for checks in (:checkify, :nan)
    src = jax_source(ended; want = :total, runtime_checks = checks,
                     (checks === :nan ? (; rejecting = (:kernel,)) : (;))...)
    y = [0.5, 2.0, 1.0]
    set_globals(CHANGED)
    value = Base.invokelatest(prepare(ended; want = :total), X, y)
    set_globals(FIRST)
    slope = [CHANGED.SCALE; zeros(length(X) - 2); CHANGED.LIMIT * sum(CHANGED.WEIGHTS .* y)]
    @test occursin("_rk_unchecked", src.text)
    rk_jax_available() && @test python("""
        from jax.experimental import checkify
        if hasattr(checkify.Error, "has_error"):
            del checkify.Error.has_error
        import jax.numpy as jnp
        import model
        q, y = np.asarray($(repr(X))), np.asarray($(repr(y)))
        named = dict(SCALE=$(CHANGED.SCALE), LIMIT=$(CHANGED.LIMIT), WEIGHTS=np.asarray($(repr(CHANGED.WEIGHTS))))
        f = lambda q: model.kernel(q, y, **named)
        for g in (jax.value_and_grad(f), jax.jit(jax.value_and_grad(f))):
            got, slope = g(q)
            close(got, $value, 1e-12), close(slope, $(repr(slope)), 1e-12)
        got, slope = jax.vmap(jax.value_and_grad(f))(jnp.stack([q, q]))
        close(got[1], $value, 1e-12), close(slope[1], $(repr(slope)), 1e-12)
        try:
            f(jnp.zeros(0))
        except ImportError as e:
            assert "to trace this access" in str(e), e
        else:
            raise AssertionError("an array without entries did not ask for the fork")
        if "$checks" == "nan":
            got, slope, status = model.checked_value_and_grad(model.kernel)(q, y, **named)
            close(got, $value, 1e-12), close(slope, $(repr(slope)), 1e-12)
            assert int(status) == 0 and model.explain(model.kernel, q, y, **named) is None
        """, "model" => src)
end

# A method made of kernels passes the globals on, also where the kernel is mapped. An input of the
# method or of one of its kernels has the global's name.
const V = Vector{Float64}
@kernel stretched(q::Vector{Float64}) = begin y::Vector{Float64} = SCALE .* q end
@kernel shifted(q::Vector{Float64}, SCALE::Float64) = begin y::Vector{Float64} = limited.(q) .* scaled(1.0) .+ SCALE end
const METHOD = Procedure(:method; inputs = [:q => V, :steps => Int, :SCALE => Float64], outputs = :q, body = [
    Repeat(:steps, [Call(:q, KernelCallee(stretched), :q)]), Call(:q, KernelCallee(shifted), (:q, :SCALE))])
const MAPPED = Procedure(:mapped; inputs = [:q => Matrix{Float64}], outputs = :y, body = [
    Call(:y, Mapped(KernelCallee(stretched); mapped = (true,)), :q)])
@testset "a method made of kernels" begin
    method, mapped = jax_source(METHOD), jax_source(MAPPED)
    @test first.(only(method.functions).inputs) == ["q", "steps", "SCALE", "SCALE_2", "LIMIT"]
    @test first.(only(mapped.functions).inputs) == ["q", "SCALE"]
    set_globals(CHANGED)
    expected = Base.invokelatest(interpret, METHOD, X, 2, 0.5)
    set_globals(FIRST)
    rk_jax_available() && @test python("""
        import method, mapped
        x = np.asarray($(repr(X)))
        close(jax.jit(method.method)(x, 2, 0.5, SCALE_2=$(CHANGED.SCALE), LIMIT=$(CHANGED.LIMIT)), $(repr(expected)), 1e-12)
        close(mapped.mapped(np.stack([x, 2 * x], 1), SCALE=$(CHANGED.SCALE)), $(CHANGED.SCALE) * np.stack([x, 2 * x], 1), 1e-12)
        """, "method" => method, "mapped" => mapped)
end

# Python's scopes: which of the names in a function's text are the module's.
@testset "names in a function's text" begin
    reads(text) = [count(==('\n'), text[1:first(r)]) + 1 for r in ReactiveKernelsJAX._py_reads(text, ("f",))]
    @test reads("def g(x):\n    y = f(x)\n    return jax.vmap(f)(y)\n") == [2, 3]
    @test reads("def f(f):\n    return f(1)\n") == []
    @test reads("def g(x, f=f):\n    return f(1)\n") == [1]
    @test reads("def g(x):\n    f, (y, z) = x\n    return f\n") == []
    @test reads("def g(x):\n    x[f(1)] = 2\n    x.f = f\n    return h(f=3, a=\"f\")  # f\n") == [2, 3]
    @test reads("def g(x):\n    def cell(f):\n        return f\n    return f(cell(x))\n") == [4]
    @test reads("def g(x):\n    def cell(y):\n        f = y\n        return f\n    return f(cell(x))\n") == [5]
    @test reads("def g(x):\n    f = x\n    def cell(y):\n        return f\n    return cell(x)\n") == []
    @test reads("def g(x):\n    y = h(lambda f: f, f)\n    z = lambda f, n=1: f == n\n    return f\n") == [2, 4]
    @test reads("def g(x):\n    y = [f for f in x]\n    y = [f(z) for z in x]\n    return y\n") == [3]
    @test reads("def g(x):\n    for i, f in x:\n        pass\n    return f\n") == []
    @test reads("def g(x):\n    y = (x\n         == f)\n    y += f\n    return y == f\n") == [3, 4, 5]
    @test reads("def g(x):\n    import a.b as f\n    return f\n") == []
end

# --- what stays as it was, and what is refused ---

module Constants
using ReactiveKernels
const SCALE = 2.0
const WEIGHTS = [1.0, 2.0, 3.0]
CHOICE = abs
Kept = Float64
f(x) = SCALE * sum(CHOICE.(WEIGHTS .* x)) * one(Kept)
@kernel constant(q::Vector{Float64}) = begin
    total::Float64 = f(q)
end
end
@testset "constants, functions and types are no inputs" begin
    src = jax_source(Constants.constant; want = :total)
    @test first.(only(src.functions).inputs) == ["q"]
    @test occursin("2.0", string(src))
end

message(k; options...) =
    try
        jax_source(k; want = :total, options...)
        ""
    catch e
        e isa Union{JAXEmissionError,ArgumentError} || rethrow()
        sprint(showerror, e)
    end
named(x) = NAME == "a" ? x : 2x
moded(x) = MODE === :double ? 2x : x
ruled(x) = RULE isa Val{2} ? 2x : x
chosen(x) = CHOICE(x)
named_in_a_loop(x) = begin s = 0.0; for i in 1:length(x); s += NAME == "a" ? x[i] : 0.0; end; s end
@kernel of_a_string_in_a_loop(q::Vector{Float64}) = begin total::Float64 = named_in_a_loop(q) end
@kernel of_a_string(q::Vector{Float64}) = begin total::Float64 = sum(named(q)) end
@kernel of_a_symbol(q::Vector{Float64}) = begin total::Float64 = sum(moded(q)) end
@kernel of_a_val(q::Vector{Float64}) = begin total::Float64 = sum(ruled(q)) end
@kernel of_a_function(q::Vector{Float64}) = begin total::Float64 = chosen(q[1]) end
# A struct is no input either, and the number read from it would be written as its value.
struct Settings
    rate::Float64
    weights::Vector{Float64}
    steps::Int
end
struct Nested
    settings::Settings
end
module Records
OPEN = Ref(7.25)
end
SETTINGS = Settings(7.25, [7.25, 1.0, 2.0], 3)
NESTED_SETTINGS = Nested(SETTINGS)
IDENTITY = 7.25 * I
const KEPT_SETTINGS = Settings(7.25, [7.25, 1.0, 2.0], 3)
@traceable settled(x) = SETTINGS.rate * x
# Plain functions are translated from their lowered code.
settled_plain(x) = SETTINGS.rate * x
identity_plain(x) = sum(IDENTITY(3) * x)
identity_matrix_plain(x) = sum(Matrix(IDENTITY, 3, 3) * x)
identity_number_plain(x) = IDENTITY.λ * x[1]
@kernel of_a_field(q::Vector{Float64}) = begin total::Float64 = SETTINGS.rate * q[1] end
@kernel of_a_vector_field(q::Vector{Float64}) = begin total::Float64 = sum(SETTINGS.weights .* q) end
@kernel of_a_count_field(q::Vector{Float64}) = begin total::Float64 = q[1]^SETTINGS.steps end
@kernel of_a_field_in_a_helper(q::Vector{Float64}) = begin total::Float64 = settled(q[1]) end
@kernel of_a_nested_field(q::Vector{Float64}) = begin total::Float64 = NESTED_SETTINGS.settings.rate * q[1] end
@kernel of_a_field_in_a_module(q::Vector{Float64}) = begin total::Float64 = Records.OPEN.x * q[1] end
@kernel of_an_identity(q::Vector{Float64}) = begin total::Float64 = sum(IDENTITY(3) * q) end
@kernel of_an_identity_matrix(q::Vector{Float64}) = begin total::Float64 = sum(Matrix(IDENTITY, 3, 3) * q) end
@kernel of_the_number_of_an_identity(q::Vector{Float64}) = begin total::Float64 = IDENTITY.λ * q[1] end
@kernel of_a_field_in_a_function(q::Vector{Float64}) = begin total::Float64 = settled_plain(q[1]) end
@kernel of_an_identity_in_a_function(q::Vector{Float64}) = begin total::Float64 = identity_plain(q) end
@kernel of_an_identity_matrix_in_a_function(q::Vector{Float64}) = begin total::Float64 = identity_matrix_plain(q) end
@kernel of_the_number_in_a_function(q::Vector{Float64}) = begin total::Float64 = identity_number_plain(q) end
@kernel of_a_constant_struct(q::Vector{Float64}) = begin total::Float64 = KEPT_SETTINGS.rate * q[1] end
@testset "a number in a struct is refused by the global's name" begin
    for (kernel, name) in ((of_a_field, "SETTINGS"), (of_a_vector_field, "SETTINGS"), (of_a_count_field, "SETTINGS"),
                           (of_a_field_in_a_helper, "SETTINGS"), (of_an_identity, "IDENTITY"),
                           (of_an_identity_matrix, "IDENTITY"), (of_the_number_of_an_identity, "IDENTITY"),
                           (of_an_identity_in_a_function, "IDENTITY"), (of_an_identity_matrix_in_a_function, "IDENTITY"),
                           (of_the_number_in_a_function, "IDENTITY"))
        @test occursin("the global `$name` is not `const`", message(kernel))
    end
    # These have no translation, whether the global is `const` or not.
    for kernel in (of_a_nested_field, of_a_field_in_a_module, of_a_field_in_a_function)
        @test message(kernel) != ""
    end
    @test occursin("7.25", jax_source(of_a_constant_struct; want = :total).text)
end
@testset "a value that JAX cannot take is refused by name" begin
    for (kernel, name) in ((of_a_string, "NAME"), (of_a_symbol, "MODE"), (of_a_val, "RULE"))
        @test occursin("the global `$name` is not `const`", message(kernel))
    end
    in_a_loop = message(of_a_string_in_a_loop)
    @test occursin("the global `NAME` is not `const`", in_a_loop) && !occursin("@traceable", in_a_loop)
    @test message(of_a_function) == ""
    @test occursin("a derivative rule reads the global `SCALE`, which is not `const`", message(by_a_rule))
end
@testset "a value that JAX needs while it traces is refused by name" begin
    @test occursin("`COUNT` is not `const`", message(sized))
    @test occursin("name it in `static`", message(sized))
    @test occursin("`COUNT` is not `const`", message(by_type))
    @test message(sized; static = :COUNT) == ""
    @test message(sized; data = (:q,)) == ""
    @test occursin("`static` names `MISSING`", message(sized; static = (:COUNT, :MISSING)))
    # A mistyped name is reported also where the length it was to fix stops the translation.
    mistyped = message(sized; static = :COUNTS)
    @test occursin("`static` names `COUNTS`, which is not an input", mistyped)
    @test occursin("array", mistyped) && !occursin("ArgumentError", mistyped)
    @test occursin("`static` names `LIMIT`, a `Float64`, not an integer", message(running; static = :LIMIT))
    # The first error is not about a global.
    @test !occursin("`const`", message(@kernel function unrelated(q::Vector{Float64})
        total::Float64 = SCALE * undefined_function(q)
    end))
end

end
