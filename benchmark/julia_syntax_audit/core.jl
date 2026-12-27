# Julia-syntax audit of ReactiveKernels itself: one `@kernel` recipe per form,
# evaluated natively, through `jax_source` and through `js_source`, against the
# same expression in plain Julia.
#
#   RK_JAX_PYTHON=kb-jax-python julia --project=<env> benchmark/julia_syntax_audit/core.jl [group] [limit]
#
# Classes per target: same, encoded (same value in the target's wire format),
# DIFFERENT (both give a value and they differ),
# ACCEPTS (Julia rejects, the target gives a value), refuse (both reject),
# unsupported (Julia gives a value, the target refuses to emit or run it).
using ReactiveKernels, LinearAlgebra, Statistics
import ReactiveKernelsJS
# The package ReactiveKernels itself loads: the probe environment need not name it.
const LogExpFunctions = ReactiveKernels.LogExpFunctions
for f in (:logistic, :logaddexp, :log1pexp, :logsumexp, :logit)
    @eval const $f = $(getfield(LogExpFunctions, f))
end
using Test  # the JAX test helper reports a missing interpreter through it
# The fleet's CPU build of JAX, unless the caller names another interpreter.
haskey(ENV, "RK_JAX_PYTHON") || (ENV["RK_JAX_PYTHON"] = "kb-jax-python")
include(joinpath(pkgdir(ReactiveKernels), "packages", "ReactiveKernelsJAX", "test", "jax_python.jl"))

const INPUTS = (;
    a = 1.5, b = -0.7, n = 3, k = 2,
    v = [0.5, 1.5, 2.5], w = [1.0, -2.0, 0.25],
    M = [2.0 0.5 0.0; 0.5 3.0 1.0; 0.0 1.0 4.0],
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0], c2 = [0.3, -0.4],
    iv = [1, 2, 3], bv = [true, false, true],
)

const LEFT = (:a, :v, :M, :X)
const RIGHT = (:b, :w, :M, :c2)
binary(ops) = Any[Expr(:call, op, l, r) for op in ops for l in LEFT for r in RIGHT]
dotted(ops) = Any[Expr(:call, Symbol(".", op), l, r) for op in ops for l in LEFT for r in RIGHT]
unary(fns) = Any[Expr(:call, f, x) for f in fns for x in LEFT]
unary_dotted(fns) = Any[Expr(:., f, Expr(:tuple, x)) for f in fns for x in LEFT]

function special()
    text = read(joinpath(@__DIR__, "run.jl"), String)
    block = match(r"const SPECIAL = split\(\"\"\"\n(.*?)\n\"\"\", '\\n'; keepempty = false\)"s, text)
    block === nothing && error("the SPECIAL list of run.jl was not found")
    Any[Meta.parse(replace(line, "\\\\" => "\\")) for line in split(block.captures[1], '\n'; keepempty = false)]
end

const GROUPS = Dict{String,Function}(
    "pilot" => () -> Any[:(a + b), :(v + w), :(v * w), :(M * v), :(v + a), :(exp(v)), :(exp.(v)),
        :(M ^ 2), :(v / w), :(v == w), :(exp(M)), :(v .* w), :(sum(v)), :(v .+ w'), :(M[1, :])],
    "operators" => () -> vcat(binary((:+, :-, :*, :/, :\, :^, :(==), :<)),
        dotted((:+, :*, :/, :^, :(==), :<))),
    "functions" => () -> vcat(unary((:exp, :log, :sqrt, :abs, :sin, :abs2, :inv, :-, :logistic,
            :sum, :mean, :maximum, :length, :prod, :cumsum, :size, :norm, :transpose, :adjoint,
            :vec, :reverse, :first, :last, :diff, :sort)),
        unary_dotted((:exp, :log, :sqrt, :abs, :logistic))),
    # Keep the shared list, then probe failures with runtime operands as
    # well. A Python literal can raise where a device operation returns NaN.
    "special" => () -> vcat(special(), Any[
        :(log(b)), :(log2(b)), :(log10(b)), :(log1p(-a)), :(asin(a)), :(acos(a)),
        :(acosh(b)), :(atanh(a)), :(log.(w)), :(log1p.(w)), :(asin.(v)),
        :(b ^ 0.5), :(w .^ 0.5), :(n ÷ (k-k)), :(n % (k-k)), :(mod(n,k-k)),
        :(1:0), :(v[1:-1]), :(X[2:1, :]), :(v[n+1]), :(v[[0, n]]), :(v[1:4])]),
    "transpose" => () -> Any[:(v'), :(transpose(v)), :(adjoint(v)), :(v' * w),
        :(v * v'), :(v * w'), :(v * transpose(w)), :(transpose(v) * w),
        :(v' * M), :(v' * M * w), :(M * v), :(sum(v * v')), :(size(v')),
        :(length(v')), :((v')[1, 2]), :(v' .+ w), :(v .+ w'), :(X'), :(X' * X),
        :(X' * c2[1:2]), :(c2' * X'), :(vec(v')), :(permutedims(v)),
        :(reshape(v, 1, 3)), :(v' * v), :(dot(v, w))],
)

_mentions(ex, name::Symbol) = ex === name ||
    (ex isa Expr && any(a -> _mentions(a, name), ex.args))
_short(e) = first(replace(sprint(showerror, e), '\n' => ' ', '\t' => ' '), 240)
_shape(x::Number) = "scalar"
_shape(x::AbstractArray) = string(join(size(x), "x"), ndims(x) == 1 ? " vector" :
    ndims(x) == 2 ? " matrix" : " array")
_shape(x) = string(nameof(typeof(x)))
_show(x) = first(replace(repr(x; context = :compact => true), '\n' => ' '), 100)

function _same(x, y)
    x isa Number && y isa Number &&
        return isequal(x, y) || isapprox(x, y; rtol = 1e-9, atol = 1e-11, nans = true)
    x isa AbstractArray && y isa AbstractArray || return isequal(x, y)
    size(x) == size(y) || return false
    eltype(x) <: Number && eltype(y) <: Number || return isequal(x, y)
    isapprox(collect(x), collect(y); rtol = 1e-9, atol = 1e-11, nans = true)
end

function julia_outcome(ex)
    m = Module()
    Core.eval(m, :(using LinearAlgebra, Statistics))
    for f in (:logistic, :logaddexp, :log1pexp, :logsumexp, :logit)
        Core.eval(m, :(const $f = $(getfield(LogExpFunctions, f))))
    end
    for (name, value) in pairs(INPUTS)
        Core.eval(m, :(const $name = $(QuoteNode(deepcopy(value)))))
    end
    try
        (true, Core.eval(m, ex), "")
    catch e
        (false, nothing, string(nameof(typeof(e)), ": ", _short(e)))
    end
end

# Keep the raw value and a separate count for a verified wire encoding.
# Never squeeze matrix axes or discard entries to make two arrays agree.
_encoded(target, x, y) = false
_encoded(::Val{:js}, x::Tuple, y::AbstractVector) = _same(x, Tuple(y))
_encoded(::Val{:js}, x::AbstractUnitRange, y::NamedTuple{(:start, :stop)}) =
    y.start == first(x) && y.stop == last(x)
_encoded(::Val{:jax}, x::NamedTuple, y::Dict) =
    length(x) == length(y) && all(haskey(y, string(k)) && _same(v, y[string(k)]) for (k,v) in pairs(x))
_encoded(::Val{:jax}, x::Char, y::Integer) = y == reinterpret(UInt32, x)
_encoded(::Val{:jax}, x::Symbol, y::String) = y == string(x)
function classify(jl, ok, value, message; target = :native, declared = nothing)
    jlok, jlvalue, _ = jl
    if ok && jlok
        _same(value, jlvalue) && return "same"
        _encoded(Val(target), jlvalue, value) && return "encoded"
        # JAX uses None for singleton values. The declared output type
        # distinguishes Julia's missing from nothing.
        target === :jax && jlvalue === missing && value === nothing &&
            declared === Missing && return "encoded"
        # Stacked rows encode nested vectors only when the module still
        # declares nested vectors. A change to a matrix would lose an axis
        # of Julia's indexing semantics even if its entries matched.
        if target === :jax && jlvalue isa AbstractVector{<:AbstractVector} &&
           declared isa Type && declared <: AbstractVector{<:AbstractVector} &&
           value isa AbstractMatrix && size(value, 1) == length(jlvalue) &&
           all(_same(jlvalue[i], value[i, :]) for i in eachindex(jlvalue))
            return "encoded"
        end
        return "DIFFERENT"
    end
    ok && return "ACCEPTS"
    jlok && return "unsupported"
    return "refuse"
end

_describe(ok, value, message) = ok ? string(_shape(value), " ", _show(value)) : message

# A nested `Any[...]` the Python driver prints becomes the array it stands for.
_unnest(x) = x
function _unnest(x::AbstractVector)
    items = map(_unnest, x)
    isempty(items) && return Float64[]
    all(i -> i isa Number, items) && return [i for i in items]
    all(i -> i isa AbstractVector && length(i) == length(first(items)), items) &&
        all(i -> eltype(i) <: Number, items) &&
        return permutedims(reduce(hcat, items))
    return items
end

const JAX_DRIVER = raw"""
import importlib.util, math, sys
import numpy as np
def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def jl(x):
    if x is None:
        return "nothing"
    if isinstance(x, dict):
        return "Dict(" + ", ".join(repr(k).replace("'", '"') + " => " + jl(v) for k, v in x.items()) + ")"
    if isinstance(x, tuple):
        return "(" + "".join(jl(v) + ", " for v in x) + ")"
    if isinstance(x, list):
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    x = np.asarray(x)
    if x.ndim > 1:
        # A list of rows loses the trailing dimensions of a 0-by-n result.
        entries = ", ".join(jl(v) for v in x.ravel(order="F"))
        return "reshape([" + entries + "], " + repr(x.shape) + ")"
    if x.ndim > 0:
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    v = x.item()
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))
    if isinstance(v, str):
        b, q = chr(92), chr(34)  # backslash and quote: a raw Julia string would halve a backslash before a quote
        return q + v.replace(b, b + b).replace(q, b + q).replace("$", b + "$") + q
    return repr(v)
exec(open(sys.argv[1]).read())
for i, (path, args) in enumerate(CASES):
    try:
        m = load(path, "rk_%d" % i)
        value = m.kernel(*args)
        shape = "tuple" if isinstance(value, (tuple, list, dict)) else "x".join(str(d) for d in np.asarray(value).shape)
        print("%d\tok\t%s\t%s" % (i, shape, jl(value)), flush=True)
    except BaseException as e:
        print("%d\terror\t\t%s: %s" % (i, type(e).__name__, " ".join(str(e).split())[:220]), flush=True)
"""

# A value the JAX driver printed that does not read back as Julia stays its text,
# so the row says what Python returned instead of the run stopping.
struct _Unparsed
    text::String
end
function _python_value(text::String)
    try
        _unnest(Base.eval(Module(), Meta.parse(text)))
    catch
        _Unparsed(text)
    end
end

_js_argument(x::AbstractMatrix) = [collect(x[i, :]) for i in axes(x, 1)]
_js_argument(x) = x

function main(args)
    limit = length(args) >= 2 ? parse(Int, args[2]) : typemax(Int)
    for group in split(isempty(args) ? "pilot" : args[1], ',')
        run_group(String(group), limit)
    end
end

function run_group(group::String, limit::Int)
    forms = GROUPS[group]()
    forms = forms[1:min(limit, length(forms))]
    dir = mktempdir()
    rows = Vector{Any}(undef, length(forms))
    jax_cases = Tuple{Int,String,String}[]
    started = time()
    for (i, ex) in enumerate(forms)
        names = Symbol[n for n in keys(INPUTS) if _mentions(ex, n)]
        isempty(names) && push!(names, :a)
        values = [INPUTS[n] for n in names]
        jl = julia_outcome(ex)
        row = Dict{Symbol,Any}(:expr => replace(string(ex), r"\s*\n\s*" => " "), :julia => _describe(jl...))
        spec = try
            formals = [:($n::$(typeof(INPUTS[n]))) for n in names]
            # Expand in the module that imports the operators under test.
            # A session may include this script from a module other than Main.
            Core.eval(@__MODULE__, :(@kernel $(gensym(:audit))($(formals...)) = begin
                out = $ex
                return out
            end))
        catch e
            e
        end
        if spec isa Exception
            message = string("[@kernel] ", nameof(typeof(spec)), ": ", _short(spec))
            for target in (:native, :jax, :js)
                row[target] = (classify(jl, false, nothing, message), message)
            end
            rows[i] = row
            continue
        end
        # Native
        native = try
            value = Base.invokelatest(spec, map(deepcopy, values)...)
            value isa NamedTuple && haskey(value, :out) && (value = value.out)
            (true, value, "")
        catch e
            (false, nothing, string(nameof(typeof(e)), ": ", _short(e)))
        end
        row[:native] = (classify(jl, native...), _describe(native...))
        # JAX: emitted now, evaluated in one Python process below
        try
            src = Base.invokelatest(jax_source, spec; have = Tuple(names), want = :out)
            entry = only(f for f in src.functions if f.name == "kernel")
            row[:declared] = last(only(entry.outputs))
            path = joinpath(dir, "form_$i.py")
            write(path, src)
            push!(jax_cases, (i, path, "[" * join(map(_rk_py_input, values), ", ") * "]"))
        catch e
            message = string("[jax_source] ", nameof(typeof(e)), ": ", _short(e))
            row[:jax] = (classify(jl, false, nothing, message), message)
        end
        # JavaScript
        row[:js] = try
            src = Base.invokelatest(ReactiveKernels.js_source, spec; have = Tuple(names), want = :out, name = :f)
            outcome = only(ReactiveKernels.js_run(src, :f, [Tuple(map(_js_argument, values))]))
            if outcome.error === nothing
                (classify(jl, true, outcome.value, ""; target = :js), _describe(true, outcome.value, ""))
            else
                message = string("[node] ", outcome.error, ": ", first(outcome.message, 200))
                (classify(jl, false, nothing, message), message)
            end
        catch e
            message = string("[js_source] ", nameof(typeof(e)), ": ", _short(e))
            (classify(jl, false, nothing, message), message)
        end
        rows[i] = row
        println("emitted ", i, "/", length(forms), " ", row[:expr], "  native=", row[:native][1],
            " js=", row[:js][1])
    end
    if !isempty(jax_cases)
        cases_path = joinpath(dir, "cases.py")
        write(cases_path, "CASES = [" * join(("(" * repr(path) * ", " * arguments * ")"
            for (_, path, arguments) in jax_cases), ",\n") * "]\n")
        driver = joinpath(dir, "driver.py")
        write(driver, JAX_DRIVER)
        errors = joinpath(dir, "stderr.txt")
        output = if rk_jax_available()
            try
                read(pipeline(`$RK_JAX_PYTHON $driver $cases_path`; stderr = errors), String)
            catch e
                println("the JAX driver failed: ", join(last(readlines(errors), 12), "\n"))
                ""
            end
        else
            println("RK_JAX_PYTHON names no interpreter: the JAX modules were emitted, not run")
            ""
        end
        seen = Set{Int}()
        for line in split(output, '\n'; keepempty = false)
            parts = split(line, '\t')
            length(parts) == 4 || continue
            i = jax_cases[parse(Int, parts[1]) + 1][1]
            push!(seen, i)
            jl = julia_outcome(forms[i])
            value = parts[2] == "ok" ? _python_value(String(parts[4])) : nothing
            if value isa _Unparsed
                message = string("[python value] ", value.text)
                rows[i][:jax] = (classify(jl, false, nothing, message), message)
            elseif parts[2] == "ok"
                rows[i][:jax] = (classify(jl, true, value, ""; target = :jax,
                    declared = rows[i][:declared]), _describe(true, value, ""))
            else
                message = string("[python] ", parts[4])
                rows[i][:jax] = (classify(jl, false, nothing, message), message)
            end
        end
        for (i, _, _) in jax_cases
            i in seen || (rows[i][:jax] = ("not run", "the JAX module was emitted and not evaluated"))
        end
    end
    out = joinpath(@__DIR__, "results", "core_$group.tsv")
    mkpath(dirname(out))
    counts = Dict{String,Int}()
    open(out, "w") do io
        println(io, join(("expr", "julia", "native", "native_value", "jax", "jax_value", "js", "js_value"), '\t'))
        for row in rows
            println(io, join((row[:expr], row[:julia], row[:native]..., row[:jax]..., row[:js]...), '\t'))
            for target in (:native, :jax, :js)
                key = string(target, ":", row[target][1])
                counts[key] = get(counts, key, 0) + 1
                row[target][1] in ("DIFFERENT", "ACCEPTS") &&
                    println(row[target][1], " ", target, " ", row[:expr], "\n    julia: ", row[:julia],
                        "\n    ", target, ": ", row[target][2])
            end
        end
    end
    println("GROUP core_", group, " forms=", length(rows), " seconds=", round(time() - started; digits = 1),
        " ", join(("$k=$v" for (k, v) in sort!(collect(counts))), " "))
end

main(ARGS)
