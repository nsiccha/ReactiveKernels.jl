# Executing a `js_source` module with Node.js: `js_run` calls the module's
# entry function on a batch of cases in one Node process and decodes each
# returned WANT into the Julia shape the native kernel returns. Consumers own
# their comparisons with native values; this file owns only execution.

# The Node.js `js_run` uses by default: `ENV["RK_JS_NODE"]`, else `node` on the PATH.
function _js_default_node()
    node = get(ENV, "RK_JS_NODE", "")
    isempty(node) || return node
    Sys.which("node")
end

const _JS_RUN_DRIVER = raw"""
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [, , modulePath, casesPath] = process.argv;
const out = (x) => process.stdout.write(JSON.stringify(x) + "\n");
// A matrix is an array of rows; one without rows carries its column count as
// `cols`, which crosses JSON as `{ __cols: n }`. A complex number is `{ re, im }`.
// A 64-bit BigInt (e.g. from `random_fold` or a 64-bit seed) crosses JSON as
// `{ __bigint: "<decimal>" }`.
const floats = new Float64Array(1), bits = new BigUint64Array(floats.buffer);
function decode(x, arrays, type) {
  if (type === "String") return x;
  if (typeof x === "string") {
    return x === "Infinity" ? Infinity : x === "-Infinity" ? -Infinity : x === "-0" ? -0 : x;
  }
  if (x === null || typeof x !== "object") return x;
  if (typeof x.__nan === "string") { bits[0] = BigInt(x.__nan); return floats[0]; }
  if (Number.isInteger(x.__ref)) return arrays[x.__ref];
  if (Number.isInteger(x.__array)) {
    const a = decode(x.items, arrays, type);
    arrays[x.__array] = a;
    return a;
  }
  if (Number.isInteger(x.__cols)) return Object.assign([], { cols: x.__cols });
  if (typeof x.__bigint === "string") return BigInt(x.__bigint);
  if (Array.isArray(x)) {
    const inner = type.startsWith("Vector{") ? type.slice(7, -1) :
      type.startsWith("Matrix{") ? "Vector" + type.slice(6) : "";
    const a = x.map(v => decode(v, arrays, inner));
    return vectors === "float64array" && /^Vector\{(Float64|Int64)\}$/.test(type) &&
      a.every(v => typeof v === "number") ? Float64Array.from(a) : a;
  }
  return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, decode(v, arrays, "")]));
}
function encodeNaN(x) { floats[0] = x; return "NaN:" + bits[0]; }
const encode = (x) => typeof x === "bigint" ? { __bigint: x.toString() } :
  typeof x === "number" ?
  (Number.isNaN(x) ? encodeNaN(x) : x === Infinity ? "Infinity" : x === -Infinity ? "-Infinity" : Object.is(x, -0) ? "-0" : x) :
  Array.isArray(x) && x.length === 0 && Number.isInteger(x.cols) && x.cols > 0 ? { __cols: x.cols } :
  Array.isArray(x) || ArrayBuffer.isView(x) ? Array.from(x, encode) :
  x !== null && typeof x === "object" ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, encode(v)])) :
  x === undefined ? null : x;
const { entry, vectors, cases } = JSON.parse(readFileSync(casesPath, "utf8"));
let m;
try {
  m = await import(pathToFileURL(modulePath).href);
} catch (e) {
  out({ fatal: "the module does not import: " + (e && e.stack || String(e)) });
  process.exit(0);
}
if (typeof m[entry] !== "function") {
  out({ fatal: "the module exports no function `" + entry + "`; it exports " +
    Object.keys(m).map((k) => "`" + k + "`").join(", ") });
  process.exit(0);
}
const inputs = Array.isArray(m.INPUTS) ? m.INPUTS : [];
const results = cases.map((raw) => {
  const arrays = [];
  const args = raw.map((x, i) => decode(x, arrays, inputs[i]?.type ?? ""));
  const before = JSON.stringify(encode(args));
  let r;
  try {
    r = { value: encode(m[entry](...args)) };
  } catch (e) {
    const julia = typeof m.JuliaError === "function" && e instanceof m.JuliaError;
    r = { error: e && e.name ? String(e.name) : typeof e, message: e && e.message !== undefined ? String(e.message) : String(e), julia };
  }
  r.mutated = JSON.stringify(encode(args)) !== before;
  return r;
});
out({ outputs: m.OUTPUTS ?? null, returns: m.RETURNS ?? null, results });
"""

_js_run_json(x::Bool) = x ? "true" : "false"
_js_run_json(x::BigInt) = "{\"__bigint\":\"" * string(x) * "\"}"
function _js_run_json(x::Integer)
    -(Int64(1) << 53) <= x <= (Int64(1) << 53) ||
        throw(ArgumentError("js_run: the integer $x is not exact as a JavaScript number"))
    string(x)
end
_js_run_json(x::AbstractFloat) = isnan(x) ? "{\"__nan\":\"$(reinterpret(UInt64, Float64(x)))\"}" :
    isinf(x) ? (x > 0 ? "\"Infinity\"" : "\"-Infinity\"") :
    iszero(x) && signbit(x) ? "\"-0\"" : repr(Float64(x))
_js_run_json(x::Complex) = "{\"re\":" * _js_run_json(float(real(x))) * ",\"im\":" * _js_run_json(float(imag(x))) * "}"
function _js_run_json(x::Union{AbstractString,Symbol})
    isvalid(String(x)) || throw(ArgumentError("js_run: the text $(repr(x)) is not valid UTF-8, so JavaScript cannot hold it"))
    _js_string_literal(x)
end
_js_run_json(x) = throw(ArgumentError(
    "js_run: an argument of type $(typeof(x)) has no JavaScript form; arguments are numbers, Booleans, strings, complex numbers and vectors of them"))

# JSON alone would turn two references to one input into two copies. Number
# the arrays in each call, including rows shared across ragged inputs.
_js_run_input(x, arrays) = _js_run_json(x)
_js_run_items(xs, arrays) = "[" * join((_js_run_input(x, arrays) for x in xs), ",") * "]"
_js_run_input(x::Tuple, arrays) = _js_run_items(x, arrays)
function _js_run_input(x::Union{AbstractVector,AbstractMatrix}, arrays)
    haskey(arrays, x) && return "{\"__ref\":$(arrays[x])}"
    id = arrays[x] = length(arrays)
    items = x isa AbstractVector ? _js_run_items(x, arrays) :
        size(x, 1) == 0 ? "{\"__cols\":$(size(x, 2))}" :
        "[" * join((_js_run_items(r, arrays) for r in eachrow(x)), ",") * "]"
    "{\"__array\":$id,\"items\":$items}"
end

"""
    js_run(source, entry, cases; node, vectors = :array, timeout = 60) -> Vector{JSOutcome}

Call the function `entry` of the JavaScript module `source` (the text
[`js_source`](@ref ReactiveKernels.js_source) returns) once per case in
`cases`, each a tuple of the HAVE values in the module's `INPUTS` order, in
one Node.js process, and return one [`JSOutcome`](@ref ReactiveKernels.JSOutcome)
per case, in order. Prototype; not exported.

Arguments are `String`s and vectors of them, and `Float64`, `Int64` and `Bool` values and nested vectors of them, also
nonfinite numbers and `-0.0` (a `BigInt` crosses as a JavaScript `BigInt`, for
64-bit random keys beyond `2^53`, and a `BigInt` returned from `random_fold`
decodes back to `Int64`); they are copied, so the caller's arrays are never
changed. Repeated references to an array within a case share that copy.
`vectors = :float64array` passes `Vector{Float64}` and
`Vector{Int64}` inputs (including nested leaves) as `Float64Array`s. A call that
throws inside the module is reported in its outcome; `js_run` throws a
[`JSRunError`](@ref ReactiveKernels.JSRunError) only when the run itself
fails: no Node.js, a module that does not import, a missing `entry`, a crash
or no answer within `timeout` seconds.

`node` is the Node.js executable or a `Cmd` running it (such as a
`NodeJS_*_jll` package's `node()`); by default `ENV["RK_JS_NODE"]`, else
`node` on the PATH. Each call writes the module to a fresh temporary
directory, runs Node.js there and removes the directory; no process outlives
the call.
"""
js_run

function Emission.emission(::JSTarget, ::typeof(js_run), source::AbstractString, entry::Union{Symbol,AbstractString}, cases::AbstractVector;
                node = _js_default_node(), vectors::Symbol = :array, timeout::Real = 60)
    vectors in (:array, :float64array) ||
        throw(ArgumentError("js_run: `vectors` is :array or :float64array; got :$vectors"))
    node === nothing && throw(JSRunError(
        "Node.js is not available: put `node` on the PATH, set ENV[\"RK_JS_NODE\"], or pass `node`"))
    cmd = node isa Cmd ? node : `$node`
    payload = "{\"entry\":" * _js_run_json(String(entry)) * ",\"vectors\":\"" * String(vectors) *
              "\",\"cases\":[" * join((_js_run_items(c, IdDict{Any,Int}()) for c in cases), ",") * "]}"
    stdout_text, stderr_text = mktempdir() do dir
        modpath = joinpath(dir, "module.mjs")
        driver = joinpath(dir, "driver.mjs")
        casespath = joinpath(dir, "cases.json")
        write(modpath, source)
        write(driver, _JS_RUN_DRIVER)
        write(casespath, payload)
        out, err = IOBuffer(), IOBuffer()
        proc = try
            run(pipeline(`$cmd $driver $modpath $casespath`; stdout = out, stderr = err); wait = false)
        catch e
            throw(JSRunError("Node.js (`$(cmd)`) could not be started: " * sprint(showerror, e)))
        end
        timed_out = Ref(false)
        timer = Timer(timeout) do _
            process_running(proc) || return
            timed_out[] = true
            kill(proc)
        end
        try
            wait(proc)
        finally
            close(timer)
        end
        timed_out[] && throw(JSRunError("Node.js gave no answer within $(timeout) s"))
        success(proc) || throw(JSRunError("Node.js exited with " *
            (proc.termsignal != 0 ? "signal $(proc.termsignal)" : "code $(proc.exitcode)") *
            ": " * String(take!(err))))
        String(take!(out)), String(take!(err))
    end
    line = strip(stdout_text)
    reply = try
        _js_run_parse(line)
    catch
        throw(JSRunError("Node.js answered no result: " * repr(first(line, 500)) * " " * stderr_text))
    end
    reply isa Dict || throw(JSRunError("Node.js answered no result: " * repr(first(line, 500))))
    haskey(reply, "fatal") && throw(JSRunError(reply["fatal"]))
    types = _js_run_output_types(reply["outputs"])
    returns = reply["returns"]
    [_js_run_outcome(r, types, returns) for r in reply["results"]]
end

function _js_run_output_types(outputs)
    types = Dict{String,Any}()
    outputs isa Vector || return types
    for o in outputs
        o isa Dict && haskey(o, "type") || continue
        T = _js_run_type(get(o, "storage_type", o["type"]))
        T === nothing || (types[o["name"]] = T)
    end
    types
end
const _JS_RUN_TYPES = Dict{String,Any}(string(T) => T for T in
    (Float64, Int64, Bool, ComplexF64, String, SubString{String}, Char, Symbol, Vector{Float64}, Vector{Int64}, Vector{Bool}, Vector{ComplexF64},
     Matrix{Float64}, Matrix{Int64}, Matrix{Bool}, BitVector, BitMatrix))
function _js_run_type(name)
    T = get(_JS_RUN_TYPES, name, nothing)
    T === nothing || return T
    # Parse only the supported vector and tuple grammar, never evaluate module text.
    endswith(name, "}") || return nothing
    startswith(name, "@NamedTuple{") && return _js_run_named_tuple_type(name)
    (startswith(name, "Tuple{") || startswith(name, "NTuple{")) && return _js_run_tuple_type(name)
    startswith(name, "Vector{") || return nothing
    # A nonreturning plate cell or scan step can still yield an empty buffer.
    element = name[8:end-1]
    element == "Any" && return Vector{Any}
    element == "Union{}" && return Vector{Union{}}
    E = _js_run_type(element)
    E === nothing || !(_js_isvector_type(E) || _js_istext_type(E)) ? nothing : Vector{E}
end
# The parameters of a printed type: `Tuple{Int64, @NamedTuple{a::Bool, b::Bool}}` has two.
function _js_run_parameters(name)
    parameters, depth, start = String[], 0, 0
    for i in eachindex(name)
        c = name[i]
        c == '{' && (depth += 1) == 1 && (start = i + 1)
        if depth == 1 && (c == ',' || c == '}')
            part = strip(name[start:prevind(name, i)])
            isempty(part) || push!(parameters, part)
            start = i + 1
        end
        c == '}' && (depth -= 1)
    end
    parameters
end
# A tuple with an element of another type has no type here, and is read as before.
function _js_run_tuple_type(name)
    # More than three equal types at the end print as `NTuple{4, T}` or `Tuple{A, Vararg{T, 4}}`.
    all_equal = match(r"^NTuple\{(\d+), (.*)\}$", name)
    parameters = all_equal === nothing ? _js_run_parameters(name) : fill(all_equal[2], parse(Int, all_equal[1]))
    tail = isempty(parameters) ? nothing : match(r"^Vararg\{(.*), (\d+)\}$", last(parameters))
    tail === nothing || (parameters = [parameters[1:end-1]; fill(tail[1], parse(Int, tail[2]))])
    types = map(_js_run_type, parameters)
    nothing in types ? nothing : Tuple{types...}
end
function _js_run_named_tuple_type(name)
    fields = [split(p, "::"; limit = 2) for p in _js_run_parameters(name)]
    all(f -> length(f) == 2, fields) || return nothing
    types = map(f -> _js_run_type(f[2]), fields)
    # Julia 1.12 prints a name that is no identifier as `var"a b"`, and 1.10 as `a b`.
    names = [startswith(f[1], "var\"") ? unescape_string(chop(f[1]; head = 4, tail = 1)) : f[1] for f in fields]
    nothing in types ? nothing : NamedTuple{Tuple(Symbol.(names)),Tuple{types...}}
end

function _js_run_outcome(r::Dict, types, returns)
    mutated = get(r, "mutated", false) === true
    haskey(r, "error") &&
        return JSOutcome(nothing, string(r["error"]), string(get(r, "message", "")), get(r, "julia", false) === true, mutated)
    JSOutcome(_js_run_native_shape(returns, r["value"], types), nothing, "", false, mutated)
end

# A tuple of one name is a native kernel's flat boundary of one value, which it
# returns bare; the module returns a one-element array.
_js_run_native_shape(returns::Vector, x, types) =
    length(returns) == 1 && only(returns) isa String ?
    _js_run_shape(only(returns), only(x), types) : _js_run_shape(returns, x, types)
_js_run_native_shape(returns, x, types) = _js_run_shape(returns, x, types)

# The returned value in the WANT's shape, each output converted to its type.
_js_run_shape(returns::String, x, types) = _js_run_value(get(types, returns, nothing), x)
_js_run_shape(returns::Vector, x, types) = Tuple(_js_run_shape(s, e, types) for (s, e) in zip(returns, x))
_js_run_shape(returns::Dict, x, types) =
    (; (Symbol(k) => _js_run_shape(returns[k], x[k], types) for k in _js_run_keys(returns))...)
_js_run_shape(returns, x, types) = _js_run_value(nothing, x)
_js_run_keys(d::Dict) = get(d, :__order, collect(keys(d)))

_js_run_number(x::Real) = Float64(x)
_js_run_number(x::String) = startswith(x, "NaN:") ? reinterpret(Float64, parse(UInt64, x[5:end])) :
    x == "Infinity" ? Inf : x == "-Infinity" ? -Inf :
    x == "-0" ? -0.0 : throw(JSRunError("the module returned the string $(repr(x)) where a number was expected"))
_js_run_value(::Type{Float64}, x) = _js_run_number(x)
_js_run_value(::Type{String}, x::String) = x
_js_run_value(::Type{SubString{String}}, x::String) = SubString(x)
_js_run_value(::Type{Char}, x::String) = only(x)
_js_run_value(::Type{Symbol}, x::String) = Symbol(x)
_js_run_value(::Type{Int64}, x::Dict) = haskey(x, "__bigint") ? parse(Int64, x["__bigint"]) :
    throw(JSRunError("the module returned an object where an Int64 was expected"))
_js_run_value(::Type{Int64}, x) = (v = _js_run_number(x); isinteger(v) ? Int64(v) :
    throw(JSRunError("the module returned $v where an Int64 was expected")))
_js_run_value(::Type{ComplexF64}, x::Dict) = ComplexF64(_js_run_number(x["re"]), _js_run_number(x["im"]))
_js_run_value(::Type{Bool}, x) = x isa Bool ? x :
    throw(JSRunError("the module returned $(repr(x)) where a Bool was expected"))
# An empty plate with a nonreturning, unannotated cell has no elements
# from which to narrow the native buffer. Preserve its declared type.
_js_run_value(::Type{Vector{Any}}, x) = isempty(x) ? Any[] : _js_run_value(nothing, x)
_js_run_value(::Type{Vector{T}}, x) where {T} = T[_js_run_value(T, e) for e in x]
# A comparison broadcast (`x .> 0`) is a `BitArray` natively and Booleans in the module.
_js_run_value(::Type{BitVector}, x) = BitVector(_js_run_value(Vector{Bool}, x))
_js_run_value(::Type{BitMatrix}, x) = BitMatrix(_js_run_value(Matrix{Bool}, x))
_js_run_value(::Type{Matrix{T}}, x::Dict) where {T} = haskey(x, "__cols") ? Matrix{T}(undef, 0, Int(x["__cols"])) :
    throw(JSRunError("the module returned an object where a Matrix{$T} was expected"))
function _js_run_value(::Type{Matrix{T}}, x::Vector) where {T}
    rows = [T[_js_run_value(T, e) for e in r] for r in x]
    all(r -> length(r) == length(first(rows)), rows) ||
        throw(JSRunError("the module returned rows of different lengths where a Matrix{$T} was expected"))
    m = Matrix{T}(undef, length(rows), isempty(rows) ? 0 : length(first(rows)))
    for (i, r) in enumerate(rows), j in eachindex(r)
        m[i, j] = r[j]
    end
    m
end
_js_run_value(::Type{T}, x) where {T<:Tuple} = x isa Vector && length(x) == fieldcount(T) ?
    ntuple(i -> _js_run_value(fieldtype(T, i), x[i]), fieldcount(T)) :
    throw(JSRunError("the module returned $(repr(x)) where a $T was expected"))
_js_run_value(::Type{T}, x) where {T<:NamedTuple} =
    x isa Dict && length(_js_run_keys(x)) == fieldcount(T) && all(n -> haskey(x, String(n)), fieldnames(T)) ?
    T(ntuple(i -> _js_run_value(fieldtype(T, i), x[String(fieldname(T, i))]), fieldcount(T))) :
    throw(JSRunError("the module returned $(repr(x)) where a $T was expected"))
# Without a declared type: numbers as Float64, arrays element by element.
_js_run_value(::Nothing, x::Union{Real,String}) = x isa Bool ? x : _js_run_number(x)
_js_run_value(::Nothing, x::Vector) = isempty(x) ? Float64[] : all(e -> e isa Bool, x) ? Bool[x...] :
    all(e -> e isa Union{Real,String}, x) ? Float64[_js_run_number(e) for e in x] : Any[_js_run_value(nothing, e) for e in x]
_js_run_value(::Nothing, x::Dict) = haskey(x, "__bigint") ? parse(Int64, x["__bigint"]) :
    (; (Symbol(k) => _js_run_value(nothing, x[k]) for k in _js_run_keys(x))...)
_js_run_value(::Nothing, x) = x

# A JSON reader for the driver's one-line answer. Objects keep their key order
# (`:__order`), which a named-tuple WANT reads.
function _js_run_parse(s::AbstractString)
    i, v = _js_run_read(s, firstindex(s))
    i = _js_run_skip(s, i)
    i <= lastindex(s) && error("trailing text")
    v
end
function _js_run_skip(s, i)
    while i <= lastindex(s) && isspace(s[i])
        i = nextind(s, i)
    end
    i
end
function _js_run_read(s, i)
    i = _js_run_skip(s, i)
    c = s[i]
    if c == '['
        items = Any[]
        i = _js_run_skip(s, i + 1)
        s[i] == ']' && return i + 1, items
        while true
            i, v = _js_run_read(s, i)
            push!(items, v)
            i = _js_run_skip(s, i)
            s[i] == ']' && return i + 1, items
            s[i] == ',' || error("expected , in an array")
            i += 1
        end
    elseif c == '{'
        d = Dict{Any,Any}()
        order = String[]
        i = _js_run_skip(s, i + 1)
        s[i] == '}' && (d[:__order] = order; return i + 1, d)
        while true
            i, k = _js_run_read(s, i)
            i = _js_run_skip(s, i)
            s[i] == ':' || error("expected : in an object")
            i, v = _js_run_read(s, i + 1)
            d[k] = v
            push!(order, k)
            i = _js_run_skip(s, i)
            s[i] == '}' && (d[:__order] = order; return i + 1, d)
            s[i] == ',' || error("expected , in an object")
            i += 1
        end
    elseif c == '"'
        io = IOBuffer()
        i = nextind(s, i)
        while s[i] != '"'
            if s[i] == '\\'
                i = nextind(s, i)
                e = s[i]
                if e == 'u'
                    u = parse(UInt16, s[i+1:i+4]; base = 16)
                    i += 4
                    if 0xd800 <= u <= 0xdbff && i + 6 <= lastindex(s) && s[i+1] == '\\' && s[i+2] == 'u'
                        low = parse(UInt16, s[i+3:i+6]; base = 16)
                        if 0xdc00 <= low <= 0xdfff
                            print(io, Char(0x10000 + ((UInt32(u) - 0xd800) << 10) + (UInt32(low) - 0xdc00)))
                            i += 6
                        else
                            print(io, '�')
                        end
                    else
                        print(io, 0xd800 <= u <= 0xdfff ? '�' : Char(u))
                    end
                else
                    print(io, e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' :
                              e == 'f' ? '\f' : e)
                end
            else
                print(io, s[i])
            end
            i = nextind(s, i)
        end
        return nextind(s, i), String(take!(io))
    elseif startswith(SubString(s, i), "true")
        return i + 4, true
    elseif startswith(SubString(s, i), "false")
        return i + 5, false
    elseif startswith(SubString(s, i), "null")
        return i + 4, nothing
    end
    m = match(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?", s, i)
    (m === nothing || m.offset != i) && error("unexpected text")
    i + ncodeunits(m.match), parse(Float64, m.match)
end
