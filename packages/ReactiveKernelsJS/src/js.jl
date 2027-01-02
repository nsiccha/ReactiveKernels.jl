# JavaScript source target (prototype).
#
# `js_source` emits a self-contained ES module from a kernel plan. Each recipe's
# typed Julia code is translated statement by statement, and so are the plain
# Julia helpers it calls: a helper needs no annotation, because its control flow
# (branches, early returns, loops) is rebuilt as structured JavaScript from the
# typed code's basic blocks. Julia's own functions translate only through the
# table below (`_js_function_call`); a function without a translation, C calls
# among them, raises `JSEmissionError` naming it and the call chain.
#
# Values. `Float64` and `Int64` are JavaScript numbers (an `Int64` is exact
# while its magnitude stays below 2^53), `Bool` a boolean, a vector a JavaScript
# array (any array-like on input), a tuple an array and a named tuple an object.
# Indexing is checked and 1-based in the source, as in Julia. Sizes and numeric
# inputs stay runtime arguments; nothing is specialized on a value. An
# irrational constant written in the source (`π`) is known from its type: a
# call with it translates Julia's method for it, which rounds it to a float.

# The target JavaScript requests are answered by (`Emission.emit`).
struct JSTarget <: Emission.Target end
Emission.register_target!(:js, JSTarget())

# --- JavaScript values -------------------------------------------------------

const _JS_ATOM, _JS_UNARY, _JS_EXP, _JS_MUL, _JS_ADD = 20, 15, 14, 13, 12
const _JS_REL, _JS_EQ, _JS_AND, _JS_OR, _JS_COND = 10, 9, 5, 4, 3

# A value during translation: runtime JavaScript code of Julia type `T`, or a
# Julia value known while translating (`static`), such as a function, a type or
# a literal. `pure` code has no effect, so it may move to its single use;
# `prec` is the precedence of its outermost operator; `ref` marks a name or
# literal that is never reassigned, which may be read again freely.
struct _JsVal
    code::String
    T::Any
    static::Bool
    value::Any
    pure::Bool
    prec::Int
    ref::Bool
    bigint::Bool
    param::Int
end
_js_rt(code, T; pure = true, prec = _JS_ATOM, ref = false, bigint = false, param = 0) =
    _JsVal(code, T, false, nothing, pure, prec, ref, bigint, param)
_js_static(x) = _JsVal("", Core.Typeof(x), true, x, true, _JS_ATOM, true, false, 0)

# Translation-time aggregates: a tuple of values, and a lazy broadcast.
struct _JsTuple
    items::Vector{Any}
    T::Any
end
struct _JsBroadcast
    f::Any
    args::Vector{Any}
    T::Any
end
struct _JsStruct
    T::Any          # the type constructed (Base.Generator, a closure type)
    fields::Vector{Any}
    RT::Any         # the Julia type of the value
end
_js_type(v::_JsStruct) = v.RT
_js_type(v::_JsVal) = v.T
_js_type(v::_JsTuple) = v.T
_js_type(v::_JsBroadcast) = v.T
_js_isbigint(v::_JsVal) = v.bigint
_js_isbigint(v::_JsTuple) = any(_js_isbigint, v.items)
_js_isbigint(::Any) = false
_js_param(v::_JsVal) = v.param
_js_param(::Any) = 0

# --- module and function contexts ----------------------------------------------

# A module's names and the functions it calls. A helper is named after its
# Julia function and numbered within the module (`_js_helper_name!`), never by
# a counter of Julia's. No local of a function that calls a helper shares its
# name: a local avoids every helper named before it (`callables`), and a
# helper avoids the locals of every function being translated when it is
# named (`scopes`, their `taken` sets), which are the functions that can call it.
mutable struct _JsModule
    defs::Vector{String}
    helpers::Dict{Any,Tuple{String,Any}}  # specialization => (name, return type)
    helper_meta::Dict{String,Tuple{Bool,BitVector}}  # name => (returns_bigint, key_only_params)
    taken::Set{String}
    runtime::Set{Symbol}
    stack::Vector{String}
    # The signatures of the Julia functions being translated, outermost first,
    # each with the length of `stack` where its translation began.
    signatures::Vector{Any}
    depths::Vector{Int}
    callables::Set{String}
    scopes::Vector{Set{String}}
    # Whether the module writes into an array: `vec(m)` and `reshape(x, m, n)`
    # then share the entries of `m` and `x`.
    stores::Bool
    total::Set{String}  # translated Julia functions that raise no error
end
_JsModule() = _JsModule(String[], Dict{Any,Tuple{String,Any}}(), Dict{String,Tuple{Bool,BitVector}}(),
                        Set{String}(), Set{Symbol}(), String[], Any[], Int[], Set{String}(), Set{String}[], false,
                        Set{String}())

# Work on values a loop does not change, inside a branch of its body: the names
# of those values, and the locals ahead of the loop that hold the work's result
# from the first pass that needs it.
struct _JsOnce
    keeps::Set{String}
    held::Vector{String}
end

mutable struct _JsFn
    mod::_JsModule
    lines::Vector{String}
    indent::Int
    taken::Set{String}
    key_params::BitVector
    nonkey_params::BitVector
    # The matrices that only rearrange the entries of another value, by name in
    # the order made: the runtime helper that makes each, and what from.
    rearranged::Vector{Pair{String,Tuple{Symbol,Vector{Any}}}}
    once::Union{Nothing,_JsOnce}
end
_JsFn(mod, lines, indent, taken, key_params, nonkey_params) =
    _JsFn(mod, lines, indent, taken, key_params, nonkey_params, Pair{String,Tuple{Symbol,Vector{Any}}}[], nothing)
_JsFn(mod, nparams::Int = 0) = _JsFn(mod, String[], 1, Set{String}(), falses(nparams), falses(nparams))

function _js_mark_key_param!(fn::_JsFn, v)
    p = _js_param(v)
    p > 0 && p <= length(fn.key_params) && (fn.key_params[p] = true)
    nothing
end
function _js_mark_nonkey_param!(fn::_JsFn, v)
    if v isa _JsVal
        p = v.param
        p > 0 && p <= length(fn.nonkey_params) && (fn.nonkey_params[p] = true)
    elseif v isa _JsTuple
        foreach(e -> _js_mark_nonkey_param!(fn, e), v.items)
    elseif v isa _JsStruct
        foreach(e -> _js_mark_nonkey_param!(fn, e), v.fields)
    elseif v isa _JsBroadcast
        foreach(e -> _js_mark_nonkey_param!(fn, e), v.args)
    end
    nothing
end

function _js_error(mod::_JsModule, parts...)
    where = isempty(mod.stack) ? "" : " (in " * join(reverse(mod.stack), ", called from ") * ")"
    throw(JSEmissionError(string(parts...) * where))
end

_js_line!(fn::_JsFn, s) = push!(fn.lines, "  "^fn.indent * s)

const _JS_RESERVED = Set(split("""
    abstract arguments await boolean break byte case catch char class const continue
    debugger default delete do double else enum eval export extends false final finally
    float for function goto if implements import in instanceof int interface let long
    native new null package private protected public return short static super switch
    synchronized this throw throws transient true try typeof undefined var void volatile
    while with yield Infinity NaN Math Number Array Object String Error JuliaError"""))

function _js_identifier(name)
    s = String(name)
    s = replace(s, r"^#+" => "", "#" => "_", "!" => "_b")
    s = join(c in ('_', '$') || isletter(c) || (isascii(c) && isdigit(c)) ? c : '_' for c in s)
    # RK's generated names (`__plate_value__`, `##captures#1`) read as words
    t = strip(s, '_')
    isempty(t) || isdigit(first(t)) || (s = String(t))
    isempty(s) && (s = "v")
    isdigit(first(s)) && (s = "_" * s)
    s in _JS_RESERVED && (s = s * "_")
    s
end
# `base` or `base_k` for the least `k` that neither `taken` nor a set in
# `avoid` holds, added to `taken`.
function _js_unique!(taken::Set{String}, name, prefix = ""; avoid = ())
    base = prefix * _js_identifier(name)
    s, k = base, 1
    while s in taken || any(a -> s in a, avoid)
        k += 1
        s = base * "_" * string(k)
    end
    push!(taken, s)
    s
end
function _js_local!(fn::_JsFn, name)
    # Inferring the same generated method twice can give one slot names
    # like `z#123` and `z#456`. Use the binding's position in this function
    # instead. The prefix keeps e.g. a generated `twice` from shadowing a
    # call to the helper `twice` in its own initializer.
    avoid = (fn.mod.callables,)
    if occursin(r"#\d+", String(name))
        return _js_unique!(fn.taken, _stable_generated_name(name), "_local_$(length(fn.taken) + 1)_"; avoid)
    end
    _js_unique!(fn.taken, name; avoid)
end
# A helper's name: its Julia function's name without the numbers lowering
# gives a generated function (a keyword function's body `#washout#3418` is
# `washout`), numbered within the module. Those numbers count every function
# lowered before it in its package, so they change whenever code ahead of it
# does (snag `js-source-helper-9ded7ee1`).
function _js_helper_name!(mod::_JsModule, f)
    name = _js_unique!(mod.taken, _stable_generated_name(nameof(f)); avoid = mod.scopes)
    push!(mod.callables, name)
    name
end

# --- literals ----------------------------------------------------------------------

function _js_number(x::Float64)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Infinity" : "-Infinity"
    repr(x)
end
_js_number(x::Float32) = _js_number(Float64(x))
function _js_number(x::Integer)
    -(Int64(1) << 53) <= x <= (Int64(1) << 53) ||
        throw(JSEmissionError("the integer $x is not exact as a JavaScript number"))
    string(x)
end
_js_string_literal(s) = "\"" * escape_string(String(s)) * "\""

# A Number literal loses a NaN's payload, and an optimizer can merge NaN
# and -NaN. Load the original bits from module storage at the point of use.
function _js_nan(mod, x)
    bits = reinterpret(UInt64, Float64(x))
    name, _ = get!(mod.helpers, (:nan, bits)) do
        name = _js_module_name!(mod, "_rk_", "nan")
        push!(mod.defs, "const $name = new Float64Array(new BigUint64Array([$(bits)n]).buffer);")
        (name, bits)
    end
    _js_rt(name * "[0]", typeof(x); ref = true)
end

# The runtime code of a value known while translating.
function _js_runtime(mod::_JsModule, v::_JsVal)
    v.static || return v
    x = v.value
    if x isa Bool
        return _js_rt(x ? "true" : "false", Bool; ref = true)
    elseif x isa Union{Float64,Float32,Int64,Int32,UInt8,UInt32}
        isnan(x) && return _js_nan(mod, x)
        code = _js_number(x)
        return _js_rt(code, typeof(x); prec = startswith(code, "-") ? _JS_UNARY : _JS_ATOM, ref = true)
    elseif x === nothing
        return _js_rt("null", Nothing; ref = true)
    elseif x isa _NoFoldInit
        # The accumulator of a kernel's own `sum(term for i in 1:n)` before its
        # first term (`_kernel_native_fold_loop`).
        return _js_rt("null", _NoFoldInit; ref = true)
    elseif x isa Complex && _js_iscomplex_type(typeof(x))
        return _js_rt(_js_complex_literal(x), typeof(x); ref = false)
    elseif x isa Union{String,Symbol}
        return _js_rt(_js_string_literal(x), typeof(x); ref = true)
    elseif x isa Tuple
        # Nested tuples use the same representation as runtime tuple values;
        # each leaf still goes through its ordinary translation/checks.
        items = [_js_runtime(mod, _js_static(e)).code for e in x]
        return _js_rt("[" * join(items, ", ") * "]", typeof(x); ref = false)
    elseif _js_isrange(v)
        # A range known while translating (`1:60`), where a value is needed:
        # the runtime range, as `a:b` builds it.
        return _js_rt(_js_use!(mod, :_rk_range) * "(" * _js_number(first(x)) * ", " * _js_number(last(x)) * ")",
                      typeof(x); ref = false)
    elseif x isa StepRange{Int64,Int64}
        return _js_rt(_js_use!(mod, :_rk_steprange) * "(" * _js_number(first(x)) * ", " * _js_number(step(x)) *
                      ", " * _js_number(last(x)) * ")", typeof(x); ref = false)
    elseif x isa Exception
        return _js_rt(_js_exception(mod, x), typeof(x); pure = true)
    elseif _js_isconstant_array(x)
        # An array known while translating (a `const` global the code reads):
        # a module-level array holding its value at emission, which the module
        # reads and writes as the kernel does the global.
        hint = get(mod.helpers, (:global, objectid(x)), ("constant", nothing))[1]
        return _js_constant(mod, x, "_rk_const_", hint; frozen = false)
    end
    _js_error(mod, "the value `", repr(x; context = :limit => true), "` of type `", typeof(x),
              "` is needed at run time and has no JavaScript translation; pass it as a kernel input")
end
function _js_runtime(mod::_JsModule, v::_JsTuple)
    v.T <: NamedTuple || return _js_rt("[" * join((_js_runtime(mod, e).code for e in v.items), ", ") * "]", v.T)
    fields = (_js_identifier(k) * ": " * _js_runtime(mod, e).code for (k, e) in zip(fieldnames(v.T), v.items))
    _js_rt("{ " * join(fields, ", ") * " }", v.T)
end
_js_runtime(mod::_JsModule, v::_JsStruct) =
    _js_error(mod, "a `", v.T, "` value is used at run time; only calls of it are translated")
_js_runtime(mod::_JsModule, v::_JsBroadcast) =
    _js_error(mod, "a lazy broadcast is used as a value; only its materialization is translated")

function _js_exception(mod::_JsModule, e::Exception)
    push!(mod.runtime, :JuliaError)
    # Inference can fold an ArgumentError constructor. The dynamic constructor
    # gives JuliaError the type and the message separately, and so must this one.
    msg = e isa ArgumentError ? e.msg : sprint(showerror, e)
    "new JuliaError(" * _js_string_literal(nameof(typeof(e))) * ", " * _js_string_literal(msg) * ")"
end

# The negation of a Boolean value, without a double negation.
function _js_not(mod, v)
    r = _js_runtime(mod, v)
    if r.prec == _JS_UNARY && startswith(r.code, "!")
        return _js_rt(r.code[2:end], Bool; prec = _JS_ATOM)
    end
    m = match(r"^([A-Za-z_$][A-Za-z_$0-9]*) (===|!==) null$", r.code)
    m === nothing || return _js_rt(m[1] * (m[2] == "===" ? " !== " : " === ") * "null", Bool; prec = _JS_EQ)
    _js_rt("!" * (r.prec < _JS_UNARY + 1 ? "(" * r.code * ")" : r.code), Bool; prec = _JS_UNARY)
end

_js_code(mod, v, prec) = (r = _js_runtime(mod, v); r.prec < prec ? "(" * r.code * ")" : r.code)

# --- the runtime ---------------------------------------------------------------------

# Special functions JavaScript lacks, as stdlib-js implements them (prebuilt and
# pinned in `js_vendor/`, whose README says how to regenerate them). The file
# defines `_rk_stdlib_<name>`; `ReactiveKernelsJSSpecialFunctionsExt` maps
# SpecialFunctions' functions to it.
function _js_vendored(name::Symbol)
    file = joinpath(@__DIR__, "js_vendor", string(name, ".js"))
    include_dependency(file)
    (String(rstrip(read(file, String))), Symbol[])
end

# Each helper: (definition, helpers it uses). Emitted only when used.
const _JS_RUNTIME = Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    :_rk_egal => (raw"""
const _rk_floats = new Float64Array(2);
const _rk_words = new Uint32Array(_rk_floats.buffer);
function _rk_egal(x, y) {
  if (!Object.is(x, y)) return false;
  if (x === x) return true;
  // Only two NaNs reach here. Compare both words, in either byte order.
  _rk_floats[0] = x;
  _rk_floats[1] = y;
  return _rk_words[0] === _rk_words[2] && _rk_words[1] === _rk_words[3];
}""", Symbol[]),
    :JuliaError => ("""
export class JuliaError extends Error {
  constructor(type, message, value) {
    super(message);
    this.name = type;
    if (value !== undefined) this.value = value;
  }
}""", Symbol[]),
    :_rk_float_string => (raw"""
function _rk_float_string(x) {
  if (Number.isNaN(x)) return "NaN";
  if (!Number.isFinite(x)) return x < 0 ? "-Inf" : "Inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const sign = x < 0 ? "-" : "";
  // Reuse the engine's shortest round-trip digits. Only their presentation
  // differs from Julia Float64: decimal point, exponent threshold and sign.
  const parts = Math.abs(x).toString().split("e");
  const dot = parts[0].indexOf(".");
  let point = (dot < 0 ? parts[0].length : dot) + Number(parts[1] || 0);
  let digits = parts[0].replace(".", "");
  const leading = digits.match(/^0*/)[0].length;
  point -= leading;
  digits = digits.slice(leading).replace(/0+$/, "");
  if (point > -4 && point <= 6) {
    if (point <= 0) return sign + "0." + "0".repeat(-point) + digits;
    if (point >= digits.length)
      return sign + digits + "0".repeat(point - digits.length) + ".0";
    return sign + digits.slice(0, point) + "." + digits.slice(point);
  }
  return sign + digits[0] + "." + (digits.slice(1) || "0") + "e" + (point - 1);
}""", Symbol[]),
    :_rk_at => ("""
function _rk_at(x, i) {
  if (!((typeof i === "bigint" || Number.isInteger(i)) && i >= 1 && i <= x.length))
    throw new JuliaError("BoundsError", "attempt to access " + x.length + "-element array at index [" + i + "]");
  const k = Number(i) - 1;
  if (x[k] === undefined) throw new JuliaError("UndefRefError", "access to undefined reference");
  return x[k];
}""", [:JuliaError]),
    :_rk_sort => ("""
function _rk_sort(x) {
  return Array.from(x).sort((a, b) => {
    if (a === 0 && b === 0) return Object.is(b, -0) - Object.is(a, -0);
    if (Number.isNaN(a)) return Number.isNaN(b) ? 0 : 1;
    if (Number.isNaN(b)) return -1;
    return a - b;
  });
}""", Symbol[]),
    :_rk_first_places => ("""
function _rk_first_places(x) {
  const found = new Map();
  return Array.from(x, (v, i) => {
    if (!found.has(v)) found.set(v, i + 1);
    return found.get(v);
  });
}""", Symbol[]),
    :_rk_set => ("""
function _rk_set(x, v, i) {
  if (!(Number.isInteger(i) && i >= 1 && i <= x.length))
    throw new JuliaError("BoundsError", "attempt to access " + x.length + "-element array at index [" + i + "]");
  x[i - 1] = v;
  return x;
}""", [:JuliaError]),
    :_rk_domain => ("""
function _rk_domain(name, x, condition) {
  throw new JuliaError("DomainError", name + " was called with the argument " + x + "; " + condition, x);
}""", [:JuliaError]),
    :_rk_log => ("""
function _rk_log(x) { return x < 0 ? _rk_domain("log", x, "it must be nonnegative") : Math.log(x); }""", [:_rk_domain]),
    :_rk_log2 => ("""
function _rk_log2(x) { return x < 0 ? _rk_domain("log2", x, "it must be nonnegative") : Math.log2(x); }""", [:_rk_domain]),
    :_rk_log10 => ("""
function _rk_log10(x) { return x < 0 ? _rk_domain("log10", x, "it must be nonnegative") : Math.log10(x); }""", [:_rk_domain]),
    :_rk_log1p => ("""
function _rk_log1p(x) { return x < -1 ? _rk_domain("log1p", x, "it must be at least -1") : Math.log1p(x); }""", [:_rk_domain]),
    :_rk_sqrt => ("""
function _rk_sqrt(x) { return x < 0 ? _rk_domain("sqrt", x, "it must be nonnegative") : Math.sqrt(x); }""", [:_rk_domain]),
    :_rk_asin => ("""
function _rk_asin(x) { return Math.abs(x) > 1 ? _rk_domain("asin", x, "it must be in [-1, 1]") : Math.asin(x); }""", [:_rk_domain]),
    :_rk_acos => ("""
function _rk_acos(x) { return Math.abs(x) > 1 ? _rk_domain("acos", x, "it must be in [-1, 1]") : Math.acos(x); }""", [:_rk_domain]),
    :_rk_acosh => ("""
function _rk_acosh(x) { return x < 1 ? _rk_domain("acosh", x, "it must be at least 1") : Math.acosh(x); }""", [:_rk_domain]),
    :_rk_atanh => ("""
function _rk_atanh(x) { return Math.abs(x) > 1 ? _rk_domain("atanh", x, "it must be in [-1, 1]") : Math.atanh(x); }""", [:_rk_domain]),
    # Julia's sin, cos and tan raise a DomainError for an infinite argument,
    # where Math.sin, Math.cos and Math.tan return NaN. A NaN argument gives
    # NaN in both.
    :_rk_sin => ("""
function _rk_sin(x) { return Math.abs(x) === Infinity ? _rk_domain("sin", x, "it must be finite") : Math.sin(x); }""", [:_rk_domain]),
    :_rk_cos => ("""
function _rk_cos(x) { return Math.abs(x) === Infinity ? _rk_domain("cos", x, "it must be finite") : Math.cos(x); }""", [:_rk_domain]),
    :_rk_tan => ("""
function _rk_tan(x) { return Math.abs(x) === Infinity ? _rk_domain("tan", x, "it must be finite") : Math.tan(x); }""", [:_rk_domain]),
    :_rk_tanpi => ("""
function _rk_tanpi(x) {
  if (Number.isNaN(x) || x === 0) return x;
  if (!Number.isFinite(x)) return _rk_domain("tanpi", x, "it must be finite");
  const a = Math.abs(x), r = a % 1;
  let y;
  // Julia retains the quadrant's sign at exact zeros and poles.
  if (r === 0) y = a % 2 === 0 ? 0 : -0;
  else if (r === 0.5) y = a % 2 === 0.5 ? Infinity : -Infinity;
  else if (r < 0.25 || r > 0.75) y = Math.tan(Math.PI * (r > 0.75 ? r - 1 : r));
  else y = 1 / Math.tan(Math.PI * (0.5 - r));
  return x < 0 ? -y : y;
}""", [:_rk_domain]),
    :_rk_pow => ("""
function _rk_pow(x, y) {
  if (x === 1 || y === 0) return 1;
  if (x === -1 && (y === Infinity || y === -Infinity)) return 1;
  if (x < 0 && Number.isFinite(y) && !Number.isInteger(y))
    _rk_domain("^", x, "a negative number raised to a non-integer power is complex");
  return x ** y;
}""", [:_rk_domain]),
    :_rk_ipow => ("""
function _rk_ipow(x, n) {
  if (n < 0 && x !== 1 && x !== -1)
    _rk_domain("^", n, "an integer raised to a negative integer power is not an integer");
  return x ** n;
}""", [:_rk_domain]),
    :_rk_round => ("""
function _rk_round(x) {
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
}""", Symbol[]),
    :_rk_int => ("""
function _rk_int(x) {
  if (!(Number.isInteger(x) && Math.abs(x) <= 9007199254740992))
    throw new JuliaError("InexactError", "Int64(" + x + ")", x);
  return x;
}""", [:JuliaError]),
    :_rk_div => ("""
function _rk_div(a, b) {
  if (b === 0) throw new JuliaError("DivideError", "integer division error");
  return Math.trunc(a / b);
}""", [:JuliaError]),
    :_rk_rem => ("""
function _rk_rem(a, b) {
  if (b === 0) throw new JuliaError("DivideError", "integer division error");
  return a % b;
}""", [:JuliaError]),
    :_rk_mod => ("""
function _rk_mod(a, b) {
  if (b === 0) throw new JuliaError("DivideError", "integer division error");
  const r = a % b;
  return r !== 0 && (r < 0) !== (b < 0) ? r + b : r;
}""", [:JuliaError]),
    :_rk_fmod => ("""
function _rk_fmod(x, y) {
  const r = x % y;
  if (r === 0) return y < 0 || Object.is(y, -0) ? -0 : 0;
  return (r > 0) !== (y > 0) ? r + y : r;
}""", Symbol[]),
    :_rk_isinf => ("""
function _rk_isinf(x) { return x === Infinity || x === -Infinity; }""", Symbol[]),
    :_rk_sum => ("""
function _rk_sum(x) {
  const n = x.length;
  if (n === 0) return 0;
  return _rk_pairwise(x, 0, n - 1);
}
function _rk_pairwise(x, first, last) {
  if (last - first < 1024) {
    let s = x[first];
    for (let i = first + 1; i <= last; i++) s += x[i];
    return s;
  }
  const mid = first + Math.floor((last - first) / 2);
  return _rk_pairwise(x, first, mid) + _rk_pairwise(x, mid + 1, last);
}""", Symbol[]),
    :_rk_window => ("""
function _rk_window(x, start, stop) {
  if (stop >= start && !(Number.isInteger(start) && Number.isInteger(stop) && start >= 1 && stop <= x.length))
    throw new JuliaError("BoundsError", "attempt to access " + x.length + "-element array at index [" + start + ":" + stop + "]");
}""", [:JuliaError]),
    :_rk_sumrange => ("""
function _rk_sumrange(x, start, stop) {
  return stop < start ? 0 : _rk_pairwise(x, start - 1, stop - 1);
}""", [:_rk_sum]),
    :_rk_gather => ("""
function _rk_gather(x, index) {
  const n = index.length, z = new Array(n);
  let j = 0;
  for (; j < n; j++) {
    const v = x[Number(index[j]) - 1];
    if (v === undefined) break;
    z[j] = v;
  }
  if (j === n) return z;
  // An index outside `x`, or an entry not yet written.
  for (let k = 0; k < index.length; k++)
    if (!(index[k] >= 1 && index[k] <= x.length))
      throw new JuliaError("BoundsError", "attempt to access " + x.length + "-element array at index [[" + Array.from(index).join(", ") + "]]");
  const y = new Array(index.length);
  for (let k = 0; k < index.length; k++) y[k] = x[Number(index[k]) - 1];
  return y;
}""", [:JuliaError]),
    :_rk_gather_matrix => ("""
function _rk_gather_matrix(x, index) {
  const rows = index.length, cols = _rk_ncols(index), z = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const at = index[i], row = new Array(cols);
    for (let j = 0; j < cols; j++) {
      const k = at[j];
      if (!(k >= 1 && k <= x.length))
        throw new JuliaError("BoundsError", "attempt to access " + x.length + "-element array at index [[" +
          index.map((r) => Array.from(r).join(" ")).join("; ") + "]]");
      row[j] = x[k - 1];
    }
    z[i] = row;
  }
  if (rows === 0) z.cols = cols;
  return z;
}""", [:JuliaError, :_rk_ncols]),
    :_rk_extremum => ("""
function _rk_extremum(pick, x, empty) {
  if (x.length === 0) throw empty();
  let m = x[0];
  for (let i = 1; i < x.length; i++) m = pick(m, x[i]);
  return m;
}""", [:JuliaError]),
    :_rk_bclen => ("""
function _rk_bclen(...lengths) {
  let n = 1;
  for (const m of lengths) {
    if (m === 1 || m === n) continue;
    if (n !== 1) throw new JuliaError("DimensionMismatch", "arrays could not be broadcast to a common size; got a dimension with lengths " + n + " and " + m);
    n = m;
  }
  return n;
}""", [:JuliaError]),
    :_rk_storelen => ("""
function _rk_storelen(n, ...lengths) {
  const m = _rk_bclen(...lengths);
  if (m !== 1 && m !== n)
    throw new JuliaError("DimensionMismatch", "array could not be broadcast to match destination; a dimension of length " + n + " cannot hold " + m + " entries");
  return n;
}""", [:JuliaError, :_rk_bclen]),
    :_rk_samelen => ("""
function _rk_samelen(x, y) {
  if (x.length !== y.length)
    throw new JuliaError("DimensionMismatch", "dimensions must match: a has dims (" + x.length + ",), b has dims (" + y.length + ",)");
}""", [:JuliaError]),
    :_rk_bcat => ("""
function _rk_bcat(x, i) { return x.length === 1 ? x[0] : x[i]; }""", Symbol[]),
    :_rk_range => ("""
function _rk_range(start, stop) { return { start, stop: Math.max(start - 1, stop) }; }""", Symbol[]),
    # Matrices as arrays of row arrays (`js_arrays.jl`)
    :_rk_ncols => ("""
function _rk_ncols(m) { return m.length > 0 ? m[0].length : Number.isInteger(m.cols) ? m.cols : 0; }""", Symbol[]),
    :_rk_mcopy => ("""
function _rk_mcopy(m) {
  const c = m.map((r) => Array.from(r));
  if (m.length === 0) c.cols = _rk_ncols(m);
  return c;
}""", [:_rk_ncols]),
    :_rk_at2 => ("""
function _rk_at2(m, i, j) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(i) && i >= 1 && i <= m.length && Number.isInteger(j) && j >= 1 && j <= cols))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [" + i + ", " + j + "]");
  return m[i - 1][j - 1];
}""", [:JuliaError, :_rk_ncols]),
    :_rk_at_linear => ("""
function _rk_at_linear(m, k) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(k) && k >= 1 && k <= m.length * cols))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [" + k + "]");
  return m[(k - 1) % m.length][Math.floor((k - 1) / m.length)];
}""", [:JuliaError, :_rk_ncols]),
    :_rk_col => ("""
function _rk_col(m, j) {
  const cols = _rk_ncols(m);
  if (!(Number.isInteger(j) && j >= 1 && j <= cols))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + cols + " array at index [:, " + j + "]");
  const out = new Array(m.length);
  for (let i = 0; i < m.length; i++) out[i] = m[i][j - 1];
  return out;
}""", [:JuliaError, :_rk_ncols]),
    :_rk_row => ("""
function _rk_row(m, i) {
  if (!(Number.isInteger(i) && i >= 1 && i <= m.length))
    throw new JuliaError("BoundsError", "attempt to access " + m.length + "×" + _rk_ncols(m) + " array at index [" + i + ", :]");
  return Array.from(m[i - 1]);
}""", [:JuliaError, :_rk_ncols]),
    :_rk_matrix => ("""
function _rk_matrix(name, x, element, integer) {
  if (!Array.isArray(x))
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be an array of rows; got " + x);
  if (x.length === 0 && x.cols !== undefined && !(Number.isInteger(x.cols) && x.cols >= 0))
    throw new JuliaError("ArgumentError", "the input `" + name + "` has no rows and a column count `cols` of " + x.cols);
  for (let i = 0; i < x.length; i++) {
    const r = x[i];
    if (!(Array.isArray(r) || ArrayBuffer.isView(r)))
      throw new JuliaError("ArgumentError", "the input `" + name + "` must be an array of rows; row " + (i + 1) + " is " + r);
    if (r.length !== x[0].length)
      throw new JuliaError("ArgumentError", "the input `" + name + "` must have rows of one length; row " + (i + 1) +
        " has " + r.length + " entries and row 1 has " + x[0].length);
    if (element === "number" && _rk_all_numbers(r, integer)) continue;
    for (let j = 0; j < r.length; j++)
      if (typeof r[j] !== element || (integer && !Number.isInteger(r[j])))
        throw new JuliaError("ArgumentError", "the input `" + name + "` must hold " + element + "s; entry [" +
          (i + 1) + ", " + (j + 1) + "] is " + r[j]);
  }
}""", [:JuliaError, :_rk_all_numbers]),
    # Whether an array holds numbers alone (`integer`: whole ones), the common
    # case of an input. Four entries in a pass cost half of one at a time.
    :_rk_all_numbers => ("""
function _rk_all_numbers(x, integer) {
  const n = x.length;
  let i = 0;
  if (integer) {
    while (i + 3 < n && Number.isInteger(x[i]) && Number.isInteger(x[i + 1]) &&
           Number.isInteger(x[i + 2]) && Number.isInteger(x[i + 3])) i += 4;
    while (i < n && Number.isInteger(x[i])) i++;
  } else {
    while (i + 3 < n && typeof x[i] === "number" && typeof x[i + 1] === "number" &&
           typeof x[i + 2] === "number" && typeof x[i + 3] === "number") i += 4;
    while (i < n && typeof x[i] === "number") i++;
  }
  return i === n;
}""", Symbol[]),
    # `rk_ode_rk45_tol` (`js_ode.jl`)
    :_rk_ode_rk45 => ("""
function _rk_ode_rk45(f, y0, t0, ts, rt, at, mx) {
  const name = "JavaScript DP5";
  const domain = (x, what) => { throw new JuliaError("DomainError", name + " " + what + "; got " + x, x); };
  if (y0.length === 0) throw new JuliaError("ArgumentError", name + " initial state is empty");
  if (ts.length === 0) throw new JuliaError("ArgumentError", name + " output times are empty");
  if (!Number.isFinite(t0)) domain(t0, "initial time");
  for (let j = 0; j < y0.length; j++) if (!Number.isFinite(y0[j])) domain(y0[j], "initial state");
  if (!(Number.isFinite(rt) && rt >= 0)) domain(rt, "relative tolerance");
  if (!(Number.isFinite(at) && at >= 0)) domain(at, "absolute tolerance");
  if (!(rt > 0 || at > 0)) domain("(" + rt + ", " + at + ")", "tolerances are both zero");
  if (!(mx > 0)) domain(mx, "step limit");
  let previous = t0;
  for (let i = 0; i < ts.length; i++) {
    if (!(Number.isFinite(ts[i]) && ts[i] > previous)) domain(ts[i], "output times");
    previous = ts[i];
  }
  const w = ts[ts.length - 1] - t0, n = y0.length;
  if (!Number.isFinite(w)) domain(ts[ts.length - 1], "time span");
  // The library's step size turns NaN after a NaN error estimate, and reaches
  // the right-hand side as a NaN time.
  const nan = {};
  const rhs = (s, y, dy) => {
    if (s !== s) throw nan;
    const d = f(t0 + s * w, y);
    if (!((Array.isArray(d) || ArrayBuffer.isView(d)) && d.length === n))
      throw new JuliaError("DimensionMismatch", "the ODE right-hand side must return a state-length vector");
    for (let j = 0; j < n; j++) dy[j] = w * d[j];
  };
  const solver = new _rk_dopri.Dopri(rhs, n, { atol: 1, rtol: 1, maxSteps: Infinity,
    stepSizeMin: 0, stepSizeMax: 1, tcrit: [1] });
  // The constructor refuses a zero tolerance, which is valid here.
  solver._control.atol = at;
  solver._control.rtol = rt;
  const failure = (retcode) => {
    const t = t0 + solver._t * w;
    const e = new JuliaError("ODESolveFailure", retcode === "MaxIters" ?
      name + " exceeded maxsteps between requested outputs at t = " + t : name + " failed: " + retcode + " at t = " + t);
    e.method = name;
    e.retcode = retcode;
    e.t = t;
    return e;
  };
  const run = (step) => {
    try {
      step();
    } catch (e) {
      // Native's step size shrinks below eps(t) in both cases: a NaN error
      // estimate rejects the step with the smallest step factor there.
      if (e === nan || (e instanceof Error && !(e instanceof JuliaError) &&
                        String(e.message).startsWith("Integration failure: step size vanished")))
        throw failure("Unstable");
      throw e;
    }
  };
  run(() => solver.initialise(0, Array.from(y0)));
  const history = solver._history, out = new Array(ts.length);
  let k = 0;
  for (let i = 0; i < ts.length; i++) {
    const s = (ts[i] - t0) / w, last = i === ts.length - 1;
    let steps = 0;
    // The last step lands on 1 to within rounding of its length.
    while (solver._t < s && !(last && 1 - solver._t <= 2.220446049250313e-16)) {
      run(() => solver._step());
      history.push(solver._stepper.history.clone());
      if (++steps > mx) throw failure("MaxIters");
    }
    while (k < history.length - 1 && history[k].t + history[k].h < s) k++;
    out[i] = solver._stepper.interpolate(s, history[k]);
  }
  return out;
}""", [:JuliaError, :_rk_dopri]),
    :_rk_cumprod => ("""
function _rk_cumprod(x, start = 0, end = x.length) { const r = x.slice(start, end); for (let i = 1; i < r.length; i++) r[i] = r[i - 1] * r[i]; return r; }""", Symbol[]),
    :_rk_cumsum => ("""
function _rk_cumsum(x, start = 0, end = x.length) { const r = x.slice(start, end); for (let i = 1; i < r.length; i++) r[i] = r[i - 1] + r[i]; return r; }""", Symbol[]),
    # `start:step:stop` as Julia builds it: `stop` becomes the last element reached.
    :_rk_steprange => ("""
function _rk_steprange(start, step, stop) {
  if (step === 0) throw new JuliaError("ArgumentError", "step cannot be zero");
  let last = stop;
  if (stop !== start) {
    if ((step > 0) !== (stop > start)) last = start - step;
    else { const remain = Math.abs(stop - start) % Math.abs(step); last = stop > start ? stop - remain : stop + remain; }
  }
  return { start, step, stop: last };
}""", [:JuliaError]),
    # `r[i]`: Julia's bounds check, then the element. `type` is the range's
    # Julia type, which the error names.
    :_rk_range_at => ("""
function _rk_range_at(start, stop, i, type) {
  if (!(Number.isInteger(i) && i >= 1 && i <= stop - start + 1))
    throw new JuliaError("BoundsError", "attempt to access " + (stop - start + 1) + "-element " + type + " at index [" + i + "]");
  return start + i - 1;
}""", [:JuliaError]),
    :_rk_steprange_at => ("""
function _rk_steprange_at(r, i, type) {
  const n = r.start !== r.stop && (r.step > 0) !== (r.stop > r.start) ? 0 : (r.stop - r.start) / r.step + 1;
  if (!(Number.isInteger(i) && i >= 1 && i <= n))
    throw new JuliaError("BoundsError", "attempt to access " + n + "-element " + type + " at index [" + i + "]");
  return r.start + (i - 1) * r.step;
}""", [:JuliaError]),
    :_rk_number => ("""
function _rk_number(name, x, integer) {
  if (typeof x !== "number" || (integer && !Number.isInteger(x)))
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be " + (integer ? "an integer" : "a number") + "; got " + x);
}""", [:JuliaError]),
    :_rk_boolean => ("""
function _rk_boolean(name, x) {
  if (typeof x !== "boolean")
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be a boolean; got " + x);
}""", [:JuliaError]),
    :_rk_vector => ("""
function _rk_vector(name, x, element, integer = false, depth = 1) {
  if (!(Array.isArray(x) || ArrayBuffer.isView(x)))
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be an array; got " + x);
  if (depth === 1 && element === "number" && _rk_all_numbers(x, integer)) return;
  for (let i = 0; i < x.length; i++) {
    if (depth > 1) {
      _rk_vector(name + "[" + (i + 1) + "]", x[i], element, integer, depth - 1);
    } else if (element === "complex" ? !(x[i] !== null && typeof x[i] === "object" && typeof x[i].re === "number" && typeof x[i].im === "number") :
               typeof x[i] !== element || (element === "number" && integer && !Number.isInteger(x[i])))
      throw new JuliaError("ArgumentError", "the input `" + name + "` must hold " + element + "s; entry " + (i + 1) + " is " + x[i]);
  }
}""", [:JuliaError, :_rk_all_numbers]),
    :_rk_text => ("""
function _rk_text(name, x) {
  if (typeof x !== "string") throw new JuliaError("ArgumentError", "the input `" + name + "` must be a string; got " + x);
}""", [:JuliaError]),
    # A decimal number or an infinity or NaN by name. `Number` alone also reads "" and "0x10".
    :_rk_tryparse => (raw"""
function _rk_tryparse(x) {
  const text = x.trim().toLowerCase(), y = Number(text);
  if (/^[+-]?(inf|infinity|nan)$/.test(text)) return text.endsWith("n") ? NaN : text[0] === "-" ? -Infinity : Infinity;
  return /^[+-]?[.\d]/.test(text) && !/^[+-]?0[xbo]/.test(text) && Number.isFinite(y) ? y : null;
}""", Symbol[]),
    :_rk_parse => ("""
function _rk_parse(x) {
  const y = _rk_tryparse(x);
  if (y === null) throw new JuliaError("ArgumentError", "cannot parse " + JSON.stringify(x) + " as Float64");
  return y;
}""", [:_rk_tryparse, :JuliaError]),
    # As Julia rounds to digits: scale by a power of ten, round to even, scale back.
    :_rk_round_digits => ("""
function _rk_round_digits(x, digits) {
  const scale = 10 ** Math.abs(digits);
  const y = digits < 0 ? _rk_round(x / scale) * scale : _rk_round(x * scale) / scale;
  return Number.isFinite(y) ? y : x;
}""", [:_rk_round]),
    :_rk_round_sigdigits => ("""
function _rk_round_sigdigits(x, sigdigits) {
  return x === 0 ? x : _rk_round_digits(x, sigdigits - 1 - Math.floor(Math.log10(Math.abs(x))));
}""", [:_rk_round_digits]),
    # As Julia's `iseven`/`isodd` of a float: every integer above `maxintfloat` (2^53) is even.
    :_rk_iseven => ("""
function _rk_iseven(x) { return Number.isInteger(x) && (Math.abs(x) > 9007199254740992 || x % 2 === 0); }""", Symbol[]),
    :_rk_isodd => ("""
function _rk_isodd(x) { return Number.isInteger(x) && Math.abs(x) <= 9007199254740992 && x % 2 !== 0; }""", Symbol[]),
    :_rk_stdlib_erf => _js_vendored(:erf),
    :_rk_stdlib_erfc => _js_vendored(:erfc),
    :_rk_stdlib_erfcx => _js_vendored(:erfcx),
    :_rk_stdlib_gamma => _js_vendored(:gamma),
    :_rk_stdlib_gammaln => _js_vendored(:gammaln),
    # `rk_ode_rk45_tol`'s integrator, `@reside-ic/dopri` (`js_ode.jl`)
    :_rk_dopri => _js_vendored(:dopri),
    :_rk_stdlib_betainc => _js_vendored(:betainc),
    :_rk_stdlib_betaincinv => _js_vendored(:betaincinv),
    # SpecialFunctions' incomplete beta function and its inverse, with Julia's
    # argument checks and special cases. Each tail comes from its own
    # evaluation, so the smaller one keeps its precision.
    :_rk_beta_inc => ("""
function _rk_beta_inc(a, b, x, y) {
  if (a < 0 || b < 0) _rk_domain("beta_inc", [a, b], "a or b is negative");
  if (a === 0 && b === 0) _rk_domain("beta_inc", [a, b], "a and b are 0.0");
  if (x < 0 || x > 1) _rk_domain("beta_inc", x, "x < 0 or x > 1");
  if (y < 0 || y > 1) _rk_domain("beta_inc", y, "y < 0 or y > 1");
  if (Math.abs(x + y - 1) > 3 * 2.220446049250313e-16) _rk_domain("beta_inc", [x, y], "x + y != 1.0");
  if (Number.isNaN(x) || Number.isNaN(y) || Number.isNaN(a) || Number.isNaN(b)) return [NaN, NaN];
  if (x === 0) return [0, 1];
  if (y === 0 || a === 0) return [1, 0];
  if (b === 0) return [0, 1];
  return x <= 0.5 ? [_rk_stdlib_betainc(x, a, b, true, false), _rk_stdlib_betainc(x, a, b, true, true)]
                  : [_rk_stdlib_betainc(y, b, a, true, true), _rk_stdlib_betainc(y, b, a, true, false)];
}""", [:_rk_stdlib_betainc, :_rk_domain]),
    :_rk_beta_inc_inv => ("""
function _rk_beta_inc_inv(a, b, p, q) {
  if (p > 0.5) { const z = _rk_beta_inc_inv(b, a, q, p); return [z[1], z[0]]; }
  if (p === 0) return [0, 1];
  if (p < 0) _rk_domain("log", p, "it must be nonnegative");
  const x = _rk_stdlib_betaincinv(p, a, b, false);
  return [x, 1 - x];
}""", [:_rk_stdlib_betaincinv, :_rk_domain]),
    # `copysign` reads the sign of a NaN as positive: JavaScript keeps no sign of a NaN.
    :_rk_copysign => ("""
function _rk_copysign(x, y) { return y < 0 || Object.is(y, -0) ? -Math.abs(x) : Math.abs(x); }""", Symbol[]),
    # Julia's special cases of SpecialFunctions' `gamma`, `logabsgamma` and
    # `loggamma` (the latter two from FreeBSD `e_lgamma_r.c`, as stdlib's `gammaln`).
    :_rk_gamma => ("""
function _rk_gamma(x) {
  const y = _rk_stdlib_gamma(x);
  return Number.isNaN(y) && !Number.isNaN(x) ? _rk_domain("gamma", x, "NaN result for non-NaN input") : y;
}""", [:_rk_stdlib_gamma, :_rk_domain]),
    :_rk_logabsgamma => ("""
function _rk_logabsgamma(x) {
  if (!Number.isFinite(x)) return [x * x, 1];
  if (x === 0) return [Infinity, 1];
  if (x > 0) return [_rk_stdlib_gammaln(x), 1];
  if (x > -8.470329472543003e-22) return [-Math.log(-x), -1];
  const f = Math.floor(x);
  return f === x ? [Infinity, 1] : [_rk_stdlib_gammaln(x), f % 2 === 0 ? 1 : -1];
}""", [:_rk_stdlib_gammaln]),
    :_rk_loggamma => ("""
function _rk_loggamma(x) {
  const [y, s] = _rk_logabsgamma(x);
  return s < 0 ? _rk_domain("loggamma", x, "`gamma(x)` must be non-negative") : y;
}""", [:_rk_logabsgamma, :_rk_domain]),
)

function _js_runtime_closure(mod::_JsModule)
    seen = Set{Symbol}()
    order = Symbol[]
    visit(s) = s in seen ? nothing : (push!(seen, s); foreach(visit, _JS_RUNTIME[s][2]); push!(order, s))
    foreach(visit, sort!(collect(mod.runtime)))
    order
end

_js_use!(mod::_JsModule, s::Symbol) = (push!(mod.runtime, s); String(s))

# --- supported Julia types -----------------------------------------------------------

const _JsNumber = Union{Float64,Int64}
# an element of a vector or matrix the module holds (`js_arrays.jl`)
const _JsMatrixElement = Union{Float64,Int64,Bool}
_js_isnumber(v) = _js_type(v) <: _JsNumber
_js_isfloat(v) = _js_type(v) === Float64
_js_isint(v) = _js_type(v) === Int64
_js_isbool(v) = _js_type(v) === Bool
# A comparison broadcast (`x .> c`) is a `BitVector` natively: an array of
# Booleans here, read like a `Vector{Bool}`.
_js_isvector_type(::Any) = false
_js_isvector_type(::Type{BitVector}) = true
_js_isvector_type(::Type{Vector{E}}) where {E} = E in (Float64, Int64, Bool) || _js_isvector_type(E)
_js_isvector(v) = _js_isvector_type(_js_type(v))
_js_same_vector(@nospecialize(A), @nospecialize(B)) = A === B || A in (BitVector, Vector{Bool}) && B in (BitVector, Vector{Bool})
# Numerical array helpers operate on scalar elements; indexing and iteration
# also accept nested vectors, whose entries remain arrays (possibly ragged).
_js_isflatvector(v) = _js_isvector(v) && eltype(_js_type(v)) <: _JsMatrixElement
_js_isrange(v) = _js_type(v) in (UnitRange{Int64}, Base.OneTo{Int64})
# A stepped range (`n:-1:1`): iterated, measured and read at its ends or at a
# position (`r[i]`).
_js_isstep(v) = _js_type(v) === StepRange{Int64,Int64}
_js_istuple(v) = v isa _JsTuple || (v isa _JsVal && (v.static ? v.value isa Tuple : v.T <: Tuple))
_js_tuple_length(v::_JsTuple) = length(v.items)
_js_tuple_length(v::_JsVal) = v.static ? length(v.value) : fieldcount(v.T)
# A nonempty tuple whose elements all have the type `T`, a value a module holds
# at run time: a number, a `Bool`, a vector or matrix of them, or a tuple of
# such values (`domain = ((lo1, hi1), (lo2, hi2))`, a tuple of axis vectors).
_js_runtime_type(T) = T isa DataType && isconcretetype(T) &&
    (T <: Union{_JsNumber,Bool,String,SubString{String}} || _js_iscomplex_type(T) || _js_isvector_type(T) || _js_ismatrix_type(T) ||
     (T <: Tuple && !(T <: NamedTuple) && all(_js_runtime_type, fieldtypes(T))))
# A text, or a part of one that `strip` or `split` gives: a JavaScript string.
_js_istext(v) = _js_type(v) in (String, SubString{String})
_js_uniform_tuple(S, T = eltype(S)) = S <: Tuple && !(S <: NamedTuple) && isconcretetype(S) && fieldcount(S) > 0 &&
    _js_runtime_type(T) && all(==(T), fieldtypes(S))
# A nonempty tuple whose elements all have the number type `T`.
_js_number_tuple(S, T) = T <: _JsNumber && _js_uniform_tuple(S, T)

# A preceding plate, or a comprehension of a function returning a tuple or a
# named tuple (`[k(d) for d in dose]` with a prepared kernel `k` whose WANT is
# `(; a, b)`), can produce concrete records of runtime values: an array of the
# records' values. Such a vector (`_js_isanyvector`) is read, indexed and
# iterated with the same array and field operations as the vectors above
# (`length`, `x[i]`, `for`, generators, filters and their reductions,
# broadcasts, `map`, `findfirst`, copies, `push!`); numerical array helpers,
# constants and external input validation keep `_js_isvector`'s types.
_js_plate_element(T) = _js_runtime_type(T) ||
    (T isa DataType && isconcretetype(T) && T <: Union{Tuple,NamedTuple} &&
     all(_js_plate_element, fieldtypes(T)))
_js_isanyvector_type(T) = _js_isvector_type(T) ||
    (T isa DataType && T <: Vector && (_js_plate_element(eltype(T)) || _js_position(eltype(T))))
# A position in an array (`js_positions.jl`).
_js_position(T) = T isa DataType && T <: CartesianIndex && isconcretetype(T)
_js_isanyvector(v) = _js_isanyvector_type(_js_type(v))
_js_vector_view(v) = v isa _JsStruct && v.T === view && length(v.fields) == 2
_js_gather_view(v) = v isa _JsStruct && v.T === _readonly_gather
# The columns or rows of a matrix, `eachcol(m)` and `eachrow(m)`, as a plate reads them.
_js_isslices(v) = v isa _JsStruct && (v.T === eachcol || v.T === eachrow)
_js_plate_axis(v) = _js_isanyvector(v) || _js_vector_view(v) || _js_gather_view(v) || _js_isslice(v) ||
    _js_isslices(v) || _js_isrange(v) || (_js_istuple(v) && _js_uniform_tuple(_js_type(v)))
_js_plate_length(mod, v) = _js_isrange(v) ? _js_range_length(v) :
    _js_vector_view(v) ? _js_range_length(v.fields[2]) :
    _js_gather_view(v) ? v.fields[2].code * ".length" :
    _js_isslice(v) ? _js_slice_length(mod, v) :
    _js_isslices(v) ? _js_slices_length(mod, v) : v.code * ".length"

# A range is read through its first element, last element and length. A range
# known while translating (`for _ in 1:60` in a helper) is read as literals; a
# runtime one is a `{ start, stop }` object, bound to a name by `_js_range!`.
_js_range!(ir, v, hint = "r") = v isa _JsVal && v.static ? v : _js_simple!(ir, v, hint)
_js_range_start(r::_JsVal) = r.static ? _js_number(first(r.value)) : r.code * ".start"
_js_range_stop(r::_JsVal) = r.static ? _js_number(last(r.value)) : r.code * ".stop"
_js_range_length(r::_JsVal) =
    r.static ? _js_number(length(r.value)) : "(" * r.code * ".stop - " * r.code * ".start + 1)"

# --- typed code ------------------------------------------------------------------------

# The translation of `f`'s code begins here and ends at `_js_leave!`.
function _js_enter!(mod::_JsModule, f, argtypes)
    tt = Tuple{f isa _JsStruct ? f.T : Core.Typeof(f),argtypes...}
    results = try
        Base.code_typed_by_type(tt; optimize = false)
    catch e
        _js_error(mod, "`", f, "` with argument types (", join(argtypes, ", "), ") could not be inferred: ",
                  sprint(showerror, e))
    end
    length(results) == 1 ||
        _js_error(mod, "`", f, "` has ", length(results), " methods for argument types (",
                  join(argtypes, ", "), "); a translated call needs exactly one")
    ci, rt = only(results)
    ci isa Core.CodeInfo ||
        _js_error(mod, "`", f, "` has no Julia code to translate for argument types (",
                  join(argtypes, ", "), ")")
    # A missing native FFT provider can make a Julia call look like a
    # throw even inside a helper or just one arm of a branch. Re-infer the
    # caller before reconstructing control flow. Genuine throws stay bottom.
    interp = Core.Compiler.NativeInterpreter
    if any(i -> ci.code[i] isa Expr && _js_noreturn(ci, i), eachindex(ci.code))
        ext = Base.get_extension(@__MODULE__, :ReactiveKernelsJSAbstractFFTsExt)
        if ext !== nothing
            interp = ext._JsFFTInference
            ci, rt = only(Base.code_typed_by_type(tt; optimize = false, interp = interp()))
        end
    end
    match = Base._which(tt)
    m = match.method
    ci = _js_typed_slots(ci, match, interp)
    for st in ci.code
        st isa Expr && st.head === :foreigncall || continue
        name = st.args[1]
        # Julia 1.13 wraps a bare symbol in a one-element tuple.
        Meta.isexpr(name, :tuple, 1) && (name = only(name.args))
        name isa QuoteNode && (name = name.value)
        _js_error(mod, "`", f isa _JsStruct ? f.T : f, "` calls the C function `", name,
                  "`, which has no JavaScript translation")
    end
    # More levels than the other exports: a count known here can end the recursion.
    endless = _translation_endless(mod.signatures, tt, 100)
    if endless !== nothing
        reason, outermost = endless
        resize!(mod.stack, mod.depths[outermost])  # the place named is the outermost call's
        _js_error(mod, "`", f isa _JsStruct ? f.T : f, "` ", reason, ". Its translation writes the code for each ",
                  "of these types and has no end. Use a loop, or arguments that keep their types")
    end
    push!(mod.signatures, tt)
    push!(mod.depths, length(mod.stack))
    (ci, rt, m, match.sparams)
end
_js_leave!(mod::_JsModule) = (pop!(mod.signatures); pop!(mod.depths); nothing)

function _js_return_type(f, argtypes)
    if !(f isa _JsStruct)
        rt = Core.Compiler.return_type(f, Tuple{argtypes...})
        rt === Union{} || return rt
        ext = Base.get_extension(@__MODULE__, :ReactiveKernelsJSAbstractFFTsExt)
        return ext === nothing ? rt : ext._js_fft_return_type(f, argtypes)
    end
    results = Base.code_typed_by_type(Tuple{f.T,argtypes...}; optimize = false)
    length(results) == 1 ? last(only(results)) : Any
end

# Functions of these modules translate through the table only: their methods
# reach Julia's internals, C libraries or BLAS.
const _JS_TABLE_ONLY = (Base, Core, Base.Math, Base.Broadcast, Base.Iterators, Base.Checked,
                        Core.Intrinsics, LinearAlgebra, Random)
function _js_table_only(f)
    m = f isa Function && Base.issingletontype(typeof(f)) ? parentmodule(f) : parentmodule(typeof(f))
    while true
        m in _JS_TABLE_ONLY && return true
        p = parentmodule(m)
        p === m && return false
        m = p
    end
end

# --- the IR translator ---------------------------------------------------------------------

mutable struct _JsIR
    fn::_JsFn
    ci::Core.CodeInfo
    nargs::Int
    ssa::Vector{Any}
    slots::Vector{Any}
    slot_names::Vector{String}
    slot_assigns::Vector{Int}
    slot_bigint::BitVector
    uses::Vector{Int}
    use_block::Vector{Int}
    block_of::Vector{Int}
    multiblock::Bool
    stable::Set{String}            # names every block of the code sees
    decl_at::Int
    decl_indent::Int
    pending::Vector{Int}
    result::Union{Nothing,String}  # inline: the variable a return assigns
    exit_label::String
    returned::Vector{Any}
    sparams::Core.SimpleVector     # the method's static parameters (`where T`)
    labels::Dict{Int,String}       # unique within the enclosing JS function
    read::Vector{String}           # the code of the current statement's operands that may raise
    set::Dict{Int,String}          # slots that may be unassigned where they are read => the flag that they have a value
    unset::Dict{Int,Vector{Int}}   # statement => the slots it reads that may be unassigned there
end

# A read of a slot where inference knows a narrower type than the slot has. Julia 1.10's
# typed code has a `TypedSlot` there, and the versions up to 1.13 a statement of its own
# (`%4 = k::Int64`). From 1.14 on a call names the slot itself (`getindex(v, k)`), and
# `_js_typed_slots` writes the type back.
struct _JsTypedSlot
    id::Int
    typ::Any
end
_js_typedslot(x) = x isa _JsTypedSlot ||
    isdefined(Core.Compiler, :TypedSlot) && x isa getfield(Core.Compiler, :TypedSlot)

# `ci` with the types of its slots where it reads them. Inference keeps them for the start
# of each block. Within one only an assignment and a type assertion change them. Without that
# state `ci` stays as it is, and a read has the type that the slot has everywhere.
function _js_typed_slots(ci, match, interp)
    VERSION >= v"1.14-" || return ci
    frame = Core.Compiler.typeinf_frame(interp(), match.method, match.spec_types, match.sparams, false)
    frame === nothing && return ci
    blocks = frame.cfg.blocks
    last(last(blocks).stmts) == length(ci.code) || return ci
    ci = copy(ci)
    types = ci.ssavaluetypes
    for (block, state) in zip(blocks, frame.bb_states)
        state === nothing && continue
        known = Any[v.typ for v in state.vartable]
        for i in block.stmts
            st = ci.code[i]
            ci.code[i] = _js_type_slots(st, known, ci.slottypes)
            assigned = Meta.isexpr(st, :(=), 2) && st.args[1] isa Core.SlotNumber
            value = assigned ? st.args[2] : st
            if Meta.isexpr(value, :call, 3) && value.args[2] isa Core.SlotNumber &&
               value.args[1] in (GlobalRef(Core, :typeassert), Core.typeassert)
                known[value.args[2].id] = types[i]
            end
            assigned && (known[st.args[1].id] = types[i])
        end
    end
    ci
end
function _js_type_slots(x, known, types)
    read(a) = _js_type_slots(a, known, types)
    if x isa Core.SlotNumber
        T = known[x.id]
        return T === Union{} || T === types[x.id] ? x : _JsTypedSlot(x.id, T)
    elseif Meta.isexpr(x, :(=), 2)
        return Expr(:(=), x.args[1], read(x.args[2]))
    elseif x isa Expr && !(x.head in (:isdefined, :meta, :quote, :inert))
        return Expr(x.head, Any[read(a) for a in x.args]...)
    elseif x isa Core.GotoIfNot
        return Core.GotoIfNot(read(x.cond), x.dest)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        return Core.ReturnNode(read(x.val))
    end
    x
end

_js_ssatype(ir::_JsIR, i) = ir.ci.ssavaluetypes isa Vector ? ir.ci.ssavaluetypes[i] : Any

function _js_operand(ir::_JsIR, x)
    mod = ir.fn.mod
    if x isa Core.SSAValue
        v = ir.ssa[x.id]
        v === nothing && _js_error(mod, "internal: SSA value %", x.id, " read before its definition")
        k = findfirst(==(x.id), ir.pending)
        if k !== nothing
            deleteat!(ir.pending, k)
            _js_each_part(p -> _js_raises(ir.fn.mod, p) && push!(ir.read, p.code), v)
        end
        return v
    elseif x isa Core.SlotNumber || x isa Core.Argument || _js_typedslot(x)
        n = x isa Core.Argument ? x.n : x.id
        v = ir.slots[n]
        v === nothing && _js_error(mod, "the local `", ir.ci.slotnames[n], "` may be read before it is assigned")
        return _js_typedslot(x) ? _js_narrow(v, x.typ) : v
    elseif x isa GlobalRef
        isdefined(x.mod, x.name) || _js_error(mod, "`", x, "` is not defined")
        isconst(x.mod, x.name) ||
            _js_error(mod, "the global `", x, "` is not constant; pass its value as a kernel input")
        v = getglobal(x.mod, x.name)
        # an array names the module constant it may become (`_js_runtime`)
        v isa Array && get!(mod.helpers, (:global, objectid(v)), (string(x.name), v))
        return _js_static(v)
    elseif x isa QuoteNode
        return _js_static(x.value)
    elseif x isa Expr && x.head === :boundscheck
        return _js_static(true)
    elseif x isa Expr && x.head === :static_parameter
        # `T` of a method `where T`: known for the argument types translated.
        k = x.args[1]
        k <= length(ir.sparams) && !(ir.sparams[k] isa TypeVar) ||
            _js_error(mod, "a static parameter whose value the argument types do not determine")
        return _js_static(ir.sparams[k])
    elseif x isa Expr
        _js_error(mod, "the expression `", x, "` as an operand has no JavaScript translation")
    else
        return _js_static(x)
    end
end

# A runtime value read where inference knows a narrower type than the local
# holding it (one slot reused for values of several types, as a keyword sorter
# reuses one for every keyword), or its constant value.
function _js_narrow(v, T)
    v isa _JsVal && !v.static || return v
    if T isa Core.Const
        x = T.val
        (isbits(x) || x isa Union{Symbol,String,Type}) && return _js_static(x)
    end
    RT = Core.Compiler.widenconst(T)
    RT !== v.T && RT <: v.T && isconcretetype(RT) || return v
    _JsVal(v.code, RT, false, nothing, v.pure, v.prec, v.ref, v.bigint, v.param)
end

# --- when a value is computed ---------------------------------------------------------------
#
# Julia computes every operand of a call, in order, before the call, and an
# error raised there ends the kernel whether or not the call reads the operand.
# A value read once stays JavaScript code and is written where it is read, so
# three rules keep Julia's evaluation:
#
# - An operand whose code can raise an error is computed ahead of code that may
#   skip it: a branch of `? :`, the right side of `&&`, `||` and `??`, a loop
#   that may run no pass (`_js_strict!`, `_js_numbers_first!`).
# - One that the translation does not read (`zero(log(x))`, an unused value) is
#   computed as a statement (`_js_unread!`).
# - Calls that raise run in Julia's order (`_js_in_order!`).
#
# Code that cannot raise stays where it is read, also in a branch that skips it.

# A runtime helper that raises no error: neither it nor those it calls throw.
function _js_total_runtime(s::Symbol)
    code, uses = get(_JS_RUNTIME, s) do
        return "throw ", Symbol[]
    end
    !occursin("throw ", code) && all(_js_total_runtime, uses)
end

# Whether evaluating JavaScript code of this module can raise an error: whether
# it calls anything not known to return for every argument.
function _js_raises(mod::_JsModule, code::AbstractString)
    for m in eachmatch(r"([\w$.\])]+)\(", code)
        name = m.captures[1]
        startswith(name, "Math.") || startswith(name, "Number.") || name in ("Number", "Object.is") ||
            name in mod.total || (startswith(name, "_rk_") && _js_total_runtime(Symbol(name))) || return true
    end
    occursin("throw ", code)
end
_js_raises(mod::_JsModule, v::_JsVal) = !v.static && !v.ref && _js_raises(mod, v.code)
_js_raises(mod::_JsModule, v) = _js_any_part(p -> _js_raises(mod, p), v)

# The values a value known in part while translating consists of: a tuple's
# elements, a closure's captures, a broadcast's operands.
_js_parts(v::_JsTuple) = v.items
_js_parts(v::_JsStruct) = v.fields
_js_parts(v::_JsBroadcast) = v.args
_js_parts(v) = ()
_js_with_parts(v::_JsTuple, parts) = _JsTuple(parts, v.T)
_js_with_parts(v::_JsStruct, parts) = _JsStruct(v.T, parts, v.RT)
_js_with_parts(v::_JsBroadcast, parts) = _JsBroadcast(v.f, parts, v.T)
const _JsComposite = Union{_JsTuple,_JsStruct,_JsBroadcast}
_js_each_part(f, v::_JsVal) = (f(v); nothing)
_js_each_part(f, v) = foreach(p -> _js_each_part(f, p), _js_parts(v))
_js_any_part(f, v::_JsVal) = f(v)::Bool
_js_any_part(f, v) = any(p -> _js_any_part(f, p), _js_parts(v))

# Whether a value may be read again, later and (`everywhere`) from every block.
_js_settled(ir::_JsIR, v::_JsVal, everywhere) =
    v.static || (v.ref && !(v.code in ir.slot_names) &&
                 (!everywhere || v.code in ir.stable || startswith(v.code, "_rk_")))
_js_settled(ir::_JsIR, v, everywhere) = !_js_any_part(p -> !_js_settled(ir, p, everywhere), v)

# A value computed here, once: each part that is still code, or that names a
# local assigned again, is bound to a name of its own.
function _js_settle!(ir::_JsIR, v::_JsVal, hint; everywhere = false)
    _js_settled(ir, v, everywhere) && return v
    name = everywhere ? _js_hoist!(ir, hint) : _js_local!(ir.fn, hint)
    _js_line!(ir.fn, (everywhere ? "" : "const ") * name * " = " * v.code * ";")
    everywhere && push!(ir.stable, name)
    _js_rt(name, v.T; ref = true, bigint = v.bigint, param = v.param)
end
function _js_settle!(ir::_JsIR, v::_JsComposite, hint; everywhere = false)
    _js_settled(ir, v, everywhere) && return v
    names = v isa _JsTuple && v.T isa Type && v.T <: NamedTuple && isconcretetype(v.T) ? fieldnames(v.T) :
        eachindex(_js_parts(v))
    _js_with_parts(v, Any[_js_settle!(ir, p, string(hint, "_", k); everywhere)
                          for (k, p) in zip(names, _js_parts(v))])
end
_js_settle!(ir::_JsIR, v, hint; everywhere = false) = v

# The operands of a call that JavaScript would evaluate only in part: where one
# after the first can raise, each that can is computed here, in order.
function _js_strict!(ir::_JsIR, args)
    any(a -> _js_raises(ir.fn.mod, a), args[2:end]) || return args
    _js_flush!(ir)
    Any[_js_raises(ir.fn.mod, a) ? _js_settle!(ir, a, "t") : a for a in args]
end

# Before a statement reads its operands: where it would not raise their errors
# after those of every value still pending, the pending values are computed.
function _js_in_order!(ir::_JsIR, st)
    length(ir.pending) > 1 || return
    raising = filter(i -> _js_raises(ir.fn.mod, ir.ssa[i]), ir.pending)
    length(raising) > 1 || return
    read = Int[]
    visit(x) = x isa Core.SSAValue ? (x.id in raising && push!(read, x.id)) :
        x isa Expr ? foreach(visit, x.args) : nothing
    visit(st)
    n = length(raising) - length(read)
    n >= 0 && read == raising[n+1:end] || _js_flush!(ir)
    nothing
end

# After a statement: an operand that can raise and that its translation, `v` or
# the lines from `start` on, does not read is computed all the same.
function _js_unread!(ir::_JsIR, v, start::Int)
    isempty(ir.read) && return
    for code in ir.read
        (_js_any_part(p -> occursin(code, p.code), v) ||
         any(l -> occursin(code, l), view(ir.fn.lines, start+1:length(ir.fn.lines)))) && continue
        _js_flush!(ir)
        _js_line!(ir.fn, code * ";")
    end
    empty!(ir.read)
    nothing
end

# Whether the function being printed makes the array `name` itself.
_js_makes(fn::_JsFn, name) =
    any(l -> startswith(lstrip(l), Regex("const \\Q$name\\E = (new Array\\(|_rk_)")), fn.lines)

# `x[i]` with Julia's bounds check. Outside the array, and at an entry not yet
# written, JavaScript reads `undefined`: only then does `_rk_at` look at the
# index, and raise the error. A BigInt index, or one that may be, goes there
# at once, as does one known while translating.
#
# An array made by `new Array(n)` may have holes to V8, so that `??` makes an
# object of each number read. A `Float64` of such an array is read as a number,
# `NaN` for `undefined`. For an array without holes, as most inputs are, V8
# drops the `??` and not the test for `NaN`.
function _js_entry!(ir::_JsIR, x, i, T)
    at = _js_use!(ir.fn.mod, :_rk_at)
    i isa _JsVal && !i.static && !_js_isbigint(i) && _js_param(i) == 0 && x isa _JsVal && !x.static ||
        return _js_fcall(ir, at, Any[x, i], T)
    x, i = _js_simple!(ir, x, "x"), _js_simple!(ir, i, "i")
    r = _js_fcall(ir, at, Any[x, i], T)
    if T === Float64 && !x.bigint && _js_makes(ir.fn, x.code)
        _js_flush!(ir)
        v = _js_simple!(ir, _js_rt("+" * x.code * "[" * i.code * " - 1]", T; prec = _JS_UNARY), "x")
        _js_line!(ir.fn, "if (" * v.code * " !== " * v.code * ") " * r.code * ";")
        return v
    end
    _js_rt("(" * x.code * "[" * i.code * " - 1] ?? " * r.code * ")", r.T; pure = r.pure, prec = _JS_ATOM)
end

# --- a loop over a range ---------------------------------------------------------------------
#
# `for i in a:b` keeps `iterate(a:b, state)`: `nothing`, or a tuple whose two
# entries are both the current number. Where a local holds nothing else, that
# number alone is kept: it starts at `a`, and past the range's end it stands
# for `nothing`. A pass then creates no array.
struct _JsCounter{stop} end        # `stop` is the code of the range's end

_js_ir_type(ir::_JsIR, x) = Core.Compiler.widenconst(
    x isa Core.SSAValue ? _js_ssatype(ir, x.id) : _js_typedslot(x) ? x.typ :
    x isa Core.SlotNumber ? ir.ci.slottypes[x.id] : Any)

# A global function can be read in its own statement before the call.
function _js_calls(ir::_JsIR, x, f)
    Meta.isexpr(x, :call) && !isempty(x.args) || return false
    callee = x.args[1]
    callee isa Core.SSAValue && (callee = ir.ci.code[callee.id])
    callee isa GlobalRef && isdefined(callee.mod, callee.name) && getglobal(callee.mod, callee.name) === f
end

# Whether local `n` holds only the state of a loop over one range: it is
# assigned from `iterate` of that range alone, and read to test it against
# `nothing` and to take an entry.
function _js_counts(ir::_JsIR, n::Int)
    n > ir.nargs && ir.slot_assigns[n] >= 2 || return false
    code = ir.ci.code
    isslot(x) = (x isa Core.SlotNumber || _js_typedslot(x)) && x.id == n
    reads(x, test) = test(x) || (x isa Expr && any(a -> reads(a, test), x.args)) ||
        (x isa Core.GotoIfNot && reads(x.cond, test)) ||
        (x isa Core.ReturnNode && isdefined(x, :val) && reads(x.val, test))
    finished(st, state) = _js_calls(ir, st, ===) && length(st.args) == 3 &&
        state(st.args[2]) && st.args[3] === nothing
    # Julia may read the slot into an SSA value even for the end test.
    function use(st, k)
        Meta.isexpr(st, :(=)) && return use(st.args[2], k)
        value = Core.SSAValue(k)
        finished(st, ==(value)) ||
            (_js_calls(ir, st, Core.getfield) && length(st.args) == 3 &&
             st.args[2] == value && st.args[3] in (1, 2))
    end
    range = nothing
    for (k, st) in enumerate(code)
        if st isa Expr && st.head === :(=) && isslot(st.args[1])
            c = st.args[2]
            _js_calls(ir, c, iterate) && length(c.args) in (2, 3) || return false
            range === nothing && (range = c.args[2])
            c.args[2] == range && _js_ir_type(ir, range) <: Union{UnitRange{Int64},Base.OneTo{Int64}} || return false
            range isa Core.SSAValue || ir.slot_assigns[range.id] == 1 || return false
        elseif isslot(st)
            all(q -> !reads(q, ==(Core.SSAValue(k))) || use(q, k), code) || return false
        elseif reads(st, isslot)
            finished(st, isslot) || return false
        end
    end
    true
end

# The total of a kernel's own `sum(term for i in a:b)` without `init`
# (`_kernel_native_fold_loop`), of type `Union{_NoFoldInit,Float64}`. Where each
# pass adds a term, only an empty range leaves it without one, and the total is
# a number throughout: it starts at `-0`, for `-0 + x` is `x` for every `x`.
struct _JsTotal end

function _js_totals(ir::_JsIR, n::Int)
    Core.Compiler.widenconst(ir.ci.slottypes[n]) === Union{_NoFoldInit,Float64} || return false
    code = ir.ci.code
    isslot(x) = (x isa Core.SlotNumber || _js_typedslot(x)) && x.id == n
    # The statements that read the total, also through a value that is only it.
    copies = Core.SSAValue[Core.SSAValue(k) for (k, st) in enumerate(code) if isslot(st)]
    istotal(x) = isslot(x) || x in copies
    reads(x) = istotal(x) || (x isa Expr && any(reads, x.args)) || (x isa Core.GotoIfNot && reads(x.cond)) ||
        (x isa Core.ReturnNode && isdefined(x, :val) && reads(x.val))
    step(st) = st isa Expr && st.head === :(=) && st.args[1] isa Core.SlotNumber && _js_calls(ir, st.args[2], iterate) &&
        length(st.args[2].args) == 3 && _js_counts(ir, st.args[1].id)
    adds = 0
    for (k, st) in enumerate(code)
        isslot(st) && continue
        assigned = st isa Expr && st.head === :(=)
        value = assigned ? st.args[2] : st
        if _js_calls(ir, value, _native_sum_add)
            istotal(value.args[2]) && !reads(value.args[3]) && assigned && isslot(st.args[1]) || (reads(st) && return false; continue)
            any(j -> ir.block_of[j] == ir.block_of[k] && step(code[j]), k+1:length(code)) || return false
            adds += 1
        elseif _js_calls(ir, value, _native_sum_value)
            (reads(value.args[3]) || reads(value.args[4])) && return false
        elseif assigned && isslot(st.args[1])
            _js_calls(ir, value isa Core.SSAValue ? code[value.id] : value, _NoFoldInit) || return false
        elseif reads(value)
            return false
        end
    end
    adds == 1
end

function _js_count!(ir::_JsIR, call)
    args = Any[_js_operand(ir, a) for a in call.args[2:end]]
    r = _js_range!(ir, args[1])
    T = _JsCounter{Symbol(_js_range_stop(r))}
    length(args) == 1 && return _js_rt(r.static ? _js_number(first(r.value)) : _js_range_start(r), T; prec = _JS_ATOM)
    _js_rt(_js_code(ir.fn.mod, args[2], _JS_ADD) * " + 1", T; prec = _JS_ADD)
end

# --- work a loop repeats ---------------------------------------------------------------------
#
# A plate's cell and a scan's step run their work on shared values once, ahead
# of the loop (`_source_plate_split`). Inside a branch that work must stay where
# it is, for a pass that skips the branch skips its errors too. There its value
# is kept from the first pass that needs it.

# Whether code reads nothing but numbers the loop keeps, and calls nothing but
# the module's own functions and `Math`.
function _js_kept(mod::_JsModule, once::_JsOnce, code::AbstractString)
    occursin(r"[\[\"{]|=>", code) && return false
    for m in eachmatch(r"(?<![\w$.])[A-Za-z_$][\w$]*(?!\w)(\(|\.)?", code)
        name = rstrip(m.match, ('(', '.'))
        m.captures[1] == "." && (name in ("Math", "Number") ? continue : return false)
        m.captures[1] == "(" && (name in mod.callables || startswith(name, "_rk_") ? continue : return false)
        m.match in once.keeps || m.match in ("Infinity", "NaN", "true", "false") || return false
    end
    true
end
_js_kept(mod::_JsModule, once::_JsOnce, v::_JsVal) = v.static || _js_kept(mod, once, v.code)
_js_kept(::_JsModule, ::_JsOnce, v) = false

# The value `v`, computed on the first pass alone where that saves a call.
function _js_keep!(ir::_JsIR, v, hint = "kept")
    once = ir.fn.once
    once !== nothing && v isa _JsVal && !v.static && !v.ref && v.pure && !v.bigint && v.T === Float64 &&
        occursin(r"[\w$]\(", replace(v.code, r"Math\.(abs|sqrt|max|min|floor)\(" => "(")) &&
        _js_kept(ir.fn.mod, once, v) || return v
    name = _js_local!(ir.fn, hint)
    push!(once.held, name)
    _js_line!(ir.fn, "if (" * name * " === undefined) " * name * " = " * v.code * ";")
    _js_rt(name, v.T; ref = true, param = v.param)
end

# Before a statement that reads values the loop changes: its operands that do
# not, in order.
function _js_keep_operands!(ir::_JsIR, st)
    ir.fn.once === nothing && return
    ids = Int[]
    all_kept = true
    visit(x) = if x isa Core.SSAValue
        all_kept &= _js_kept(ir.fn.mod, ir.fn.once, ir.ssa[x.id])
        x.id in ir.pending && push!(ids, x.id)
    elseif x isa Core.SlotNumber || _js_typedslot(x)
        all_kept &= _js_kept(ir.fn.mod, ir.fn.once, ir.slots[x.id])
    end
    call = st isa Expr && st.head === :(=) ? st.args[2] : st
    call isa Expr && call.head === :call || return
    foreach(visit, call.args)
    all_kept && return
    for k in sort!(unique!(ids))
        v = ir.ssa[k]
        held = length(ir.fn.once.held)
        lines = length(ir.fn.lines)
        kept = _js_keep!(ir, v)
        length(ir.fn.once.held) == held && continue
        line = pop!(ir.fn.lines)
        @assert length(ir.fn.lines) == lines
        for p in filter(<(k), ir.pending)
            ir.ssa[p] = _js_settle!(ir, ir.ssa[p], "t" * string(p))
        end
        push!(ir.fn.lines, line)
        filter!(>(k), ir.pending)
        ir.ssa[k] = kept
    end
end

# Print the body of a loop, whose values `values` it does not change.
function _js_looped!(body, fn::_JsFn, values, held)
    before = fn.once
    fn.once = _JsOnce(Set{String}(v.code for v in values if v isa _JsVal && !v.static && v.ref && v.T <: _JsNumber), held)
    result = body()
    fn.once = before
    result
end

# Bind a value to a name when its code is not simple, so it may be read twice.
function _js_simple!(ir::_JsIR, v::_JsVal, hint = "t")
    v.static && return _js_runtime(ir.fn.mod, v)
    v.ref && return v
    isempty(ir.pending) || !_js_raises(ir.fn.mod, v) || _js_flush!(ir)
    name = _js_local!(ir.fn, hint)
    _js_line!(ir.fn, "const " * name * " = " * v.code * ";")
    _js_rt(name, v.T; ref = true, bigint = v.bigint, param = v.param)
end
_js_simple!(ir::_JsIR, v, hint = "t") = v

# Before an effect, a pending pure value is computed where it was defined.
function _js_flush!(ir::_JsIR)
    for i in ir.pending
        ir.ssa[i] = _js_settle!(ir, ir.ssa[i], "t" * string(i))
    end
    empty!(ir.pending)
end

function _js_statement!(ir::_JsIR, i, st)
    mod = ir.fn.mod
    T = _js_ssatype(ir, i)
    _js_check_set!(ir, i)
    if st isa Core.NewvarNode
        # A local of a loop's body has no value at the start of each pass.
        if haskey(ir.set, st.slot.id) && _js_repeats(ir.ci, i)
            _js_flush!(ir)
            _js_line!(ir.fn, ir.set[st.slot.id] * " = false;")
        end
        ir.ssa[i] = _js_static(nothing)
        return
    end
    _js_in_order!(ir, st)
    _js_keep_operands!(ir, st)
    start = length(ir.fn.lines)
    empty!(ir.read)
    if st isa Expr && st.head === :(=)
        lhs, rhs = st.args
        v = lhs isa Core.SlotNumber && _js_calls(ir, rhs, iterate) && _js_counts(ir, lhs.id) ?
            _js_count!(ir, rhs) : _js_expr!(ir, i, rhs, T)
        v isa _JsVal && v.static && v.value isa _NoFoldInit && lhs isa Core.SlotNumber && _js_totals(ir, lhs.id) &&
            (v = _js_rt("-0", _JsTotal; prec = _JS_UNARY))
        _js_unread!(ir, v, start)
        n = lhs isa Core.SlotNumber ? lhs.id : _js_error(mod, "assignment to `", lhs, "`")
        isempty(ir.slot_names[n]) || isempty(ir.pending) && (v = _js_keep!(ir, v))
        _js_assign_slot!(ir, n, v)
        if haskey(ir.set, n) && !_js_noreturn(ir.ci, i)
            _js_flush!(ir)  # an `@isdefined` before this one reads the flag as it was
            _js_line!(ir.fn, ir.set[n] * " = true;")
        end
        ir.ssa[i] = v
        return
    end
    if st isa Expr && st.head in (:meta, :code_coverage_effect, :inbounds, :loopinfo,
                                   :aliasscope, :popaliasscope, :gc_preserve_end)
        ir.ssa[i] = _js_static(nothing)
        return
    end
    st === nothing && (ir.ssa[i] = _js_static(nothing); return)
    st isa Core.Const && (ir.ssa[i] = _js_static(nothing); return)
    v = _js_expr!(ir, i, st, T)
    _js_unread!(ir, v, start)
    _js_define_ssa!(ir, i, v, T)
end

function _js_define_ssa!(ir::_JsIR, i, v, T)
    # An SSA value is a snapshot, including when its expression is just a
    # read of a reassigned local. Keyword sorters reuse such a local for
    # several arguments; retaining its name would read the last argument.
    if v isa _JsComposite
        elsewhere = ir.multiblock && ir.use_block[i] != ir.block_of[i]
        if ir.uses[i] == 0
            _js_raises(ir.fn.mod, v) && (_js_flush!(ir); _js_settle!(ir, v, "t" * string(i)))
        elseif !_js_settled(ir, v, elsewhere)
            if ir.uses[i] == 1 && !elsewhere && !_js_isclosure(v)
                ir.ssa[i] = v
                push!(ir.pending, i)
                return
            end
            _js_flush!(ir)
            v = _js_settle!(ir, v, "t" * string(i); everywhere = elsewhere)
        end
    elseif v isa _JsVal && !v.static && (!v.ref || v.code in ir.slot_names)
        if T === Union{}
            _js_flush!(ir)
            _js_line!(ir.fn, v.code * ";")
        elseif ir.uses[i] == 0
            _js_flush!(ir)
            v.pure && !_js_raises(ir.fn.mod, v) || _js_line!(ir.fn, v.code * ";")
        elseif v.pure && ir.uses[i] == 1 && ir.use_block[i] == ir.block_of[i]
            ir.ssa[i] = v
            push!(ir.pending, i)
            return
        else
            v.pure && !_js_raises(ir.fn.mod, v) || _js_flush!(ir)
            if ir.multiblock && ir.use_block[i] != ir.block_of[i]
                name = _js_hoist!(ir, "t" * string(i))
                _js_line!(ir.fn, name * " = " * v.code * ";")
            else
                name = _js_local!(ir.fn, "t" * string(i))
                _js_line!(ir.fn, "const " * name * " = " * v.code * ";")
            end
            v = _js_rt(name, v.T; ref = true, bigint = v.bigint, param = v.param)
        end
    end
    ir.ssa[i] = v
end

# A closure holds the values it captured when it was built, and may be called
# many times.
_js_isclosure(v) = v isa _JsStruct && v.T isa Type && v.T <: Function

function _js_assign_slot!(ir::_JsIR, n, v)
    name = ir.slot_names[n]
    if v isa _JsVal && !v.static && !v.ref && v.T === Union{}
        # `x = throw(e)` assigns nothing, and JavaScript's `throw` is a statement.
        _js_flush!(ir)
        _js_line!(ir.fn, v.code * ";")
        # A local that another arm assigns too keeps what that arm gives it.
        isempty(name) && (ir.slots[n] = v)
    elseif isempty(name) && v isa _JsComposite
        if !_js_settled(ir, v, ir.multiblock)
            _js_flush!(ir)
            v = _js_settle!(ir, v, ir.ci.slotnames[n]; everywhere = ir.multiblock)
        end
        ir.slots[n] = v
    elseif isempty(name)
        # Assigned once: alias a value that is safe to read again, else bind it.
        # In code of several blocks, only a value every block sees is aliased
        # (a JavaScript `const` lives in its block); another is declared on top.
        if v isa _JsVal && !v.static &&
           (!v.ref || v.code in ir.slot_names || (ir.multiblock && !(v.code in ir.stable)))
            _js_flush!(ir)
            if ir.multiblock
                name = _js_hoist!(ir, ir.ci.slotnames[n])
                _js_line!(ir.fn, name * " = " * v.code * ";")
                push!(ir.stable, name)
            else
                name = _js_local!(ir.fn, ir.ci.slotnames[n])
                _js_line!(ir.fn, "const " * name * " = " * v.code * ";")
            end
            v = _js_rt(name, v.T; ref = true, bigint = v.bigint, param = v.param)
        end
        ir.slots[n] = v
    elseif v isa _JsStruct && all(f -> f isa _JsVal, v.fields)
        # A closure assigned on every pass of a loop (`all(x -> lo <= x <= hi, v)`
        # inside `for j in 1:d`) stays a value known while translating, called
        # where it is read. Julia's closure holds the values it captured when it
        # was built, so each runtime capture is copied there, into a local of
        # this slot that every block sees (`<slot>$<field>`: `$` is in no
        # translated Julia name).
        _js_flush!(ir)
        fields = Any[]
        for (k, f) in enumerate(v.fields)
            if f.static
                push!(fields, f)
                continue
            end
            copy = name * "\$" * string(k)
            if !(copy in ir.fn.taken)
                push!(ir.fn.taken, copy)
                insert!(ir.fn.lines, ir.decl_at + 1, "  "^ir.decl_indent * "let " * copy * ";")
                ir.decl_at += 1
            end
            _js_line!(ir.fn, copy * " = " * _js_runtime(ir.fn.mod, f).code * ";")
            push!(fields, _js_rt(copy, f.T; ref = true, bigint = f.bigint, param = f.param))
        end
        ir.slots[n] = _JsStruct(v.T, fields, v.RT)
    else
        r = _js_runtime(ir.fn.mod, v)
        _js_flush!(ir)
        _js_line!(ir.fn, name * " = " * r.code * ";")
        _js_mark_nonkey_param!(ir.fn, v)
        ir.slot_bigint[n] |= _js_isbigint(v)
        old = ir.slots[n]
        T = v isa _JsVal && v.T <: Union{_JsCounter,_JsTotal} ? v.T :
            old isa _JsVal && old.T === _JsTotal ? _JsTotal : Core.Compiler.widenconst(ir.ci.slottypes[n])
        ir.slots[n] = _js_rt(name, T; ref = true, bigint = ir.slot_bigint[n])
    end
end

function _js_expr!(ir::_JsIR, i, ex, T)
    mod = ir.fn.mod
    ex isa Expr || return _js_narrow(_js_operand(ir, ex), T)
    if ex.head === :call
        fv = _js_operand(ir, ex.args[1])
        args = Any[_js_operand(ir, a) for a in ex.args[2:end]]
        if T isa Core.Const && _js_foldable(fv, args) && !_js_lazy_broadcast(fv, args)
            return _js_static(T.val)
        end
        folded = _js_lazy_broadcast(fv, args) ? nothing : _js_fold(fv, args)
        folded === nothing || return folded
        RT = Core.Compiler.widenconst(T)
        # A closure an inlined helper was passed (`get(() -> log(d), A, i)`),
        # with the values it captures.
        fv isa _JsStruct && fv.T isa Type && fv.T <: Function && return _js_call!(ir, fv, args, RT)
        fv isa _JsVal && fv.static ||
            _js_error(mod, "a call through the runtime value `", fv isa _JsVal ? fv.code : fv,
                      "` has no JavaScript translation")
        return _js_call!(ir, fv.value, args, RT)
    elseif ex.head === :new
        S = _js_operand(ir, ex.args[1])
        S isa _JsVal && S.static && S.value isa DataType ||
            _js_error(mod, "constructing a value of a runtime type")
        fields = Any[_js_operand(ir, a) for a in ex.args[2:end]]
        _js_record_type(S.value) && return _js_new_record(ir, S.value, fields)
        # `NamedTuple{names}(tuple)`, inlined.
        S.value <: NamedTuple &&
            return _js_call!(ir, S.value, Any[_JsTuple(fields, Tuple{fieldtypes(S.value)...})], S.value)
        S.value <: Function ||
            _js_error(mod, "constructing a `", S.value, "` has no JavaScript translation")
        all(a -> a isa _JsVal && a.static, fields) && return _js_static(ccall(:jl_new_structv, Any,
            (Any, Ptr{Any}, UInt32), S.value, Any[a.value for a in fields], length(fields)))
        # A closure over runtime values: its captures are read where it is called.
        return _JsStruct(S.value, fields, S.value)
    elseif ex.head === :foreigncall
        _js_error(mod, "a C call (`", ex.args[1], "`) has no JavaScript translation")
    elseif ex.head === :static_parameter
        T isa Core.Const && return _js_static(T.val)
        return _js_operand(ir, ex)
    elseif ex.head === :boundscheck
        return _js_static(true)
    elseif ex.head in (:enter, :leave, :pop_exception)
        _js_error(mod, "try/catch has no JavaScript translation")
    elseif ex.head === :isdefined
        # `@isdefined(a)`: the flag of a local that may have no value here.
        T isa Core.Const && return _js_static(T.val)
        flag = get(ir.set, _js_isdefined_slot(ex), nothing)
        return flag === nothing ? _js_static(true) : _js_rt(flag, Bool)
    elseif ex.head === :throw_undef_if_not
        return _js_static(nothing)
    end
    _js_error(mod, "the expression `", ex, "` has no JavaScript translation")
end

# A call inference folded to a constant, without an effect to keep. Its
# arguments may be runtime values: a constant that depends only on their types
# (`LogExpFunctions._log1pexp_thresholds(x)`, the keyword check of a keyword
# call) is the same constant for every input.
function _js_foldable(fv, args)
    fv isa _JsVal && fv.static || return false
    f = fv.value
    # Do not constant-fold random draws: `random_fold` produces arbitrary 64-bit
    # Int64s (beyond JS Number's 2^53 limit), and literal calls emit the
    # Threefry runtime consistently with `cpp_source` and `jax_source`.
    _js_random_primitive(f) && return false
    # These hand their arguments to a function, whose effects are theirs.
    f === Core._apply_iterate && return length(args) >= 2 &&
        (items = _js_splatted(args[3:end]); items !== nothing && _js_foldable(args[2], items))
    f === invoke && return length(args) >= 2 && _js_foldable(args[1], args[3:end])
    f isa Core.Builtin && return f === applicable ||
        Core.Compiler.is_effect_free(Base.infer_effects(f, Tuple{map(_js_argtype, args)...}))
    f isa Type && return true
    types = Any[a isa _JsVal && a.static ? Core.Typeof(a.value) : _js_argtype(a) for a in args]
    effects = try
        Base.infer_effects(f, Tuple{types...})
    catch
        return false
    end
    Core.Compiler.is_removable_if_unused(effects)
end

# The entries of splatted `args`, for their types alone: those of a tuple computed at run
# time have no code. `nothing` if an argument has another number of entries at each call.
function _js_splatted(args)
    items = Any[]
    for a in args
        if a isa _JsTuple
            append!(items, a.items)
        elseif a isa _JsVal && a.static && a.value isa Tuple
            append!(items, (_js_static(x) for x in a.value))
        elseif a isa _JsVal && !a.static && a.T <: Tuple && isconcretetype(a.T)
            append!(items, (_js_rt("", T) for T in fieldtypes(a.T)))
        else
            return nothing
        end
    end
    items
end

# A call of a known function on known arguments that Julia's compiler may
# evaluate ahead of time (consistent, without effects): evaluated now. Reads
# of RK's own operation objects (`split.call`) are such calls.
function _js_fold(fv, args)
    fv isa _JsVal && fv.static || return nothing
    all(a -> a isa _JsVal && a.static, args) || return nothing
    f = fv.value
    _js_random_primitive(f) && return nothing
    vals = Any[a.value for a in args]
    ok = if f === getproperty || f === getfield || f === Core.getfield
        # a constant of a module (`Iterators.filter` in a helper), as a global reads
        !ismutable(vals[1]) || (vals[1] isa Module && vals[2] isa Symbol && isconst(vals[1], vals[2]))
    elseif f isa Core.Builtin || f isa Type
        f in (Core.tuple, Core.apply_type, typeof, fieldtype, nfields, (===), isa, Core.sizeof)
    else
        effects = try
            Base.infer_effects(f, Tuple{(Core.Typeof(v) for v in vals)...})
        catch
            return nothing
        end
        Core.Compiler.is_foldable(effects) && Core.Compiler.is_nothrow(effects)
    end
    ok || return nothing
    v = try
        f(vals...)
    catch
        return nothing
    end
    _js_static(v)
end

# --- control flow ------------------------------------------------------------------------

struct _JsCFG
    blocks::Vector{UnitRange{Int}}
    block_of::Vector{Int}
    succ::Vector{Vector{Int}}
    reach::Vector{Bool}
    loop_end::Dict{Int,Int}        # loop header => last block of its body
    labeled::Set{Int}              # blocks a `break` reaches
    ifs::Dict{Int,Int}             # block an `if` ends => its condition block
    scopes::Vector{Tuple{Int,Int,Symbol,Int}}  # (first block, last block, :loop/:block, target)
end

_js_noreturn(ci, i) = ci.ssavaluetypes isa Vector && ci.ssavaluetypes[i] === Union{} &&
    !(ci.code[i] isa Union{Core.GotoNode,Core.GotoIfNot,Core.ReturnNode})

# The value inference knows a branch condition to have (`if FLAG` on a constant
# global, the entry test of a loop over `1:0`), or `nothing`. Such a branch
# takes one edge only, and the code on the other is unreachable.
function _js_known_cond(ci::Core.CodeInfo, st::Core.GotoIfNot)
    c = st.cond
    c isa Bool && return c
    if c isa Core.SSAValue && ci.ssavaluetypes isa Vector
        t = ci.ssavaluetypes[c.id]
        t isa Core.Const && t.val isa Bool && return t.val
    elseif c isa GlobalRef && isdefined(c.mod, c.name) && isconst(c.mod, c.name)
        v = getglobal(c.mod, c.name)
        v isa Bool && return v
    end
    nothing
end

# A forward jump over unreachable blocks only is a fall-through.
_js_falls_to(reach, from, to) = all(b -> !reach[b], (from + 1):(to - 1))

# The basic blocks of typed code: each starts at a jump target or after a
# jump, a return or a call that never returns.
function _js_partition(ci::Core.CodeInfo)
    code = ci.code
    n = length(code)
    starts = Set{Int}(1)
    for (i, st) in enumerate(code)
        if st isa Core.GotoNode
            push!(starts, st.label)
            i < n && push!(starts, i + 1)
        elseif st isa Core.GotoIfNot
            push!(starts, st.dest)
            i < n && push!(starts, i + 1)
        elseif st isa Core.ReturnNode || _js_noreturn(ci, i)
            i < n && push!(starts, i + 1)
        end
    end
    s = sort!(collect(starts))
    blocks = [s[k]:(k < length(s) ? s[k+1] - 1 : n) for k in eachindex(s)]
    block_of = zeros(Int, n)
    for (b, r) in enumerate(blocks), i in r
        block_of[i] = b
    end
    blocks, block_of
end

function _js_cfg(mod::_JsModule, ci::Core.CodeInfo)
    code = ci.code
    any(st -> st isa Expr && st.head === :enter, code) &&
        _js_error(mod, "try/catch has no JavaScript translation")
    blocks, block_of = _js_partition(ci)
    nb = length(blocks)
    succ = [Int[] for _ in 1:nb]
    for (b, r) in enumerate(blocks)
        i = last(r)
        st = code[i]
        if st isa Core.GotoNode
            push!(succ[b], block_of[st.label])
        elseif st isa Core.GotoIfNot
            known = _js_known_cond(ci, st)
            known === true || push!(succ[b], block_of[st.dest])
            known === false || (b < nb && push!(succ[b], b + 1))
        elseif st isa Core.ReturnNode || _js_noreturn(ci, i)
        elseif b < nb
            push!(succ[b], b + 1)
        end
    end
    reach = falses(nb)
    work = [1]
    while !isempty(work)
        b = pop!(work)
        reach[b] && continue
        reach[b] = true
        append!(work, succ[b])
    end
    loop_end = Dict{Int,Int}()
    for b in 1:nb, t in succ[b]
        reach[b] && t <= b && (loop_end[t] = max(get(loop_end, t, t), b))
    end
    for (h, e) in loop_end, b in 1:nb, t in succ[b]
        reach[b] && h < t <= e && !(h <= b <= e) &&
            _js_error(mod, "control flow enters a loop other than at its start; it has no structured JavaScript translation")
    end
    # Forward edges that need a jump to their target.
    ends_loop(b) = any(e == b for e in values(loop_end))
    sources = Dict{Int,Set{Int}}()
    for b in 1:nb
        reach[b] || continue
        st = code[last(blocks[b])]
        for t in succ[b]
            t > b || continue
            fall = !(st isa Core.GotoIfNot && t == block_of[st.dest] && t != b + 1) && t == b + 1
            (fall && !ends_loop(b)) && continue
            (_js_falls_to(reach, b, t) && !ends_loop(b)) && continue
            push!(get!(Set{Int}, sources, t), b)
        end
    end
    # A target reached only by the conditional jump of one block `o` is the
    # end of `if (condition) { ... }` over the blocks after `o`; every other
    # target ends a labeled block a `break` leaves.
    ifs = Dict{Int,Int}()
    for (t, srcs) in sources
        length(srcs) == 1 || continue
        o = only(srcs)
        st = code[last(blocks[o])]
        st isa Core.GotoIfNot && block_of[st.dest] == t && t != o + 1 && _js_known_cond(ci, st) === nothing &&
            (ifs[t] = o)
    end
    function nest()
        # Open each labeled block early enough to nest with the loops, the
        # `if`s (which enclose their condition block) and the other labeled blocks.
        opens = Dict{Int,Int}(t => minimum(srcs) for (t, srcs) in sources if !haskey(ifs, t))
        fixed = [(h, e) for (h, e) in loop_end]
        append!(fixed, [(o, t - 1) for (t, o) in ifs])
        changed = true
        while changed
            changed = false
            for (t, o) in opens
                for (h, e) in fixed
                    if h < o <= e && e <= t - 1
                        opens[t] = h; changed = true; o = h
                    elseif o < h <= t - 1 < e
                        haskey(loop_end, h) && e == loop_end[h] && _js_error(mod,
                            "control flow enters a loop other than at its start; it has no structured JavaScript translation")
                        return nothing, findfirst(==(h), ifs)
                    end
                end
                for (t2, o2) in opens
                    if o < o2 <= t - 1 < t2 - 1
                        opens[t2] = o; changed = true
                    end
                end
            end
        end
        # An `if` opens at the end of its condition block and must not cross a
        # scope; the jump past it must not land inside a loop it ends with.
        others = vcat([(Float64(h), Float64(e), true) for (h, e) in loop_end],
                      [(Float64(o), Float64(t - 1), false) for (t, o) in opens],
                      [(o + 0.5, Float64(t - 1), false) for (t, o) in ifs])
        for (t, o) in ifs
            a, z = o + 0.5, Float64(t - 1)
            for (s1, s2, isloop) in others
                (s1, s2) == (a, z) && continue
                nested = s2 < a || z < s1 || (s1 <= a && z <= s2) || (a <= s1 && s2 <= z)
                (!nested || (isloop && s1 <= a && s2 == z)) && return nothing, t
            end
        end
        opens, nothing
    end
    opens = nothing
    while true
        opens, bad = nest()
        opens === nothing || break
        delete!(ifs, bad)
    end
    scopes = Tuple{Int,Int,Symbol,Int}[]
    for (h, e) in loop_end
        push!(scopes, (h, e, :loop, h))
    end
    for (t, o) in opens
        push!(scopes, (o, t - 1, :block, t))
    end
    # Outer scopes open first: larger extent; a block before a loop of the same extent.
    sort!(scopes; by = s -> (s[1], -s[2], s[3] === :block ? 0 : 1))
    _JsCFG(blocks, block_of, succ, reach, loop_end, Set(keys(opens)), ifs, scopes)
end

# The slots `x` reads, in order. `visit` takes each one's number.
function _js_slot_reads(visit, x)
    if x isa Core.SlotNumber || _js_typedslot(x)
        visit(x.id)
    elseif x isa Core.Argument
        visit(x.n)
    elseif x isa Expr
        x.head === :isdefined && return
        foreach(a -> _js_slot_reads(visit, a), x.head === :(=) ? x.args[2:end] : x.args)
    elseif x isa Core.GotoIfNot
        _js_slot_reads(visit, x.cond)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        _js_slot_reads(visit, x.val)
    end
    nothing
end

# The slot whose value `@isdefined` asks for in the statement `st`, or 0.
function _js_isdefined_slot(st)
    st isa Expr && st.head === :(=) && (st = st.args[2])
    st isa Expr && st.head === :isdefined && (st.args[1] isa Core.SlotNumber || _js_typedslot(st.args[1])) ? st.args[1].id : 0
end

# Julia throws `UndefVarError` where a local is read that the path taken has not
# assigned: one that only one arm of an `if` assigns, or only a loop that took no
# step. JavaScript has no such error, so the module keeps a flag for each local
# with a read like that, and tests it there (`_js_check_set!`). The analysis goes
# forward over the blocks: a local is known to have a value where every path has
# assigned it, or has read it, since such a read passed its test. `@isdefined`
# reads the flag itself.
function _js_find_unset!(ir::_JsIR, cfg::_JsCFG)
    code, nslots = ir.ci.code, length(ir.ci.slotnames)
    step!(unset, has, i) = begin
        st = code[i]
        _js_slot_reads(st) do n
            has[n] || unset(i, n)
            has[n] = true
        end
        st isa Core.NewvarNode && (has[st.slot.id] = false)
        st isa Expr && st.head === :(=) && st.args[1] isa Core.SlotNumber && (has[st.args[1].id] = true)
    end
    entry = Vector{Union{Nothing,BitVector}}(nothing, length(cfg.blocks))
    entry[1] = BitVector(n <= ir.nargs for n in 1:nslots)
    work = [1]
    while !isempty(work)
        b = pop!(work)
        has = copy(entry[b])
        foreach(i -> step!((_, _) -> nothing, has, i), cfg.blocks[b])
        for t in cfg.succ[b]
            old = entry[t]
            new = old === nothing ? copy(has) : old .& has
            new == old && continue
            entry[t] = new
            push!(work, t)
        end
    end
    asked = Int[]
    for (b, r) in enumerate(cfg.blocks)
        entry[b] === nothing && continue
        has = copy(entry[b])
        for i in r
            n = _js_isdefined_slot(code[i])
            n == 0 || has[n] || push!(asked, n)
            step!((i, n) -> push!(get!(Vector{Int}, ir.unset, i), n), has, i)
        end
    end
    for n in sort!(union!(asked, values(ir.unset)...))
        ir.set[n] = _js_hoist!(ir, string(ir.ci.slotnames[n], "_set"), "false")
    end
end

# Before statement `i`: a read of a local without a value throws as in Julia.
function _js_check_set!(ir::_JsIR, i)
    for n in get(ir.unset, i, ())
        # No assignment comes before it at all: `_js_operand` refuses the read.
        ir.slots[n] === nothing && continue
        _js_flush!(ir)
        push!(ir.fn.mod.runtime, :JuliaError)
        _js_line!(ir.fn, "if (!" * ir.set[n] * ") throw new JuliaError(\"UndefVarError\", " *
                         _js_string_literal("`" * string(ir.ci.slotnames[n]) * "` not defined") * ");")
    end
end

function _js_edge!(ir::_JsIR, cfg::_JsCFG, from, to; conditional = false)
    if to <= from
        _js_line!(ir.fn, "continue " * _js_block_label!(ir, to) * ";")
    elseif to in cfg.labeled && (conditional || to != from + 1 ||
                                 any(e == from for e in values(cfg.loop_end)))
        _js_line!(ir.fn, "break " * _js_block_label!(ir, to) * ";")
    elseif to != from + 1 && !_js_falls_to(cfg.reach, from, to)
        _js_error(ir.fn.mod, "internal: no label for a jump to block ", to)
    end
end

_js_block_label!(ir::_JsIR, block) = get!(ir.labels, block) do
    _js_local!(ir.fn, "L" * string(block))
end

function _js_body!(ir::_JsIR)
    mod = ir.fn.mod
    ci = ir.ci
    cfg = _js_cfg(mod, ci)
    ir.block_of = cfg.block_of
    _js_find_unset!(ir, cfg)
    stack = Tuple{Int,Int,Symbol,Int}[]
    shown = Bool[]   # whether each open scope was written
    k = 1
    # The blocks an emitted edge reaches: a condition known only while
    # translating (a test of a value a helper is specialized on) takes one
    # edge. Control enters a scope only at its first block, so a scope that
    # starts at a block no edge reaches is dead throughout and is not written.
    live = falses(length(cfg.blocks))
    live[1] = true
    dead_until = 0
    for (b, r) in enumerate(cfg.blocks)
        while !isempty(stack) && last(stack)[2] == b - 1
            pop!(stack)
            if pop!(shown)
                ir.fn.indent -= 1
                _js_line!(ir.fn, "}")
            end
        end
        reached = cfg.reach[b] && live[b]
        while k <= length(cfg.scopes) && cfg.scopes[k][1] == b
            s = cfg.scopes[k]
            k += 1
            show = reached && b > dead_until
            if show
                label = _js_block_label!(ir, s[4])
                _js_line!(ir.fn, s[3] === :loop ? label * ": while (true) {" : label * ": {")
                ir.fn.indent += 1
            else
                dead_until = max(dead_until, s[2])
            end
            push!(stack, s)
            push!(shown, show)
        end
        reached || continue
        b <= dead_until && _js_error(mod, "internal: block ", b, " is reached inside a scope that starts in dead code")
        ended = false
        for i in r
            st = ci.code[i]
            if st isa Core.GotoNode
                _js_flush!(ir)
                live[cfg.block_of[st.label]] = true
                _js_edge!(ir, cfg, b, cfg.block_of[st.label])
                ended = true
            elseif st isa Core.GotoIfNot
                _js_check_set!(ir, i)
                _js_in_order!(ir, st.cond)
                empty!(ir.read)
                c = _js_operand(ir, st.cond)
                dest = cfg.block_of[st.dest]
                known = _js_known_cond(ci, st)
                known === nothing && c isa _JsVal && c.static && (known = c.value::Bool)
                if known !== nothing
                    # An `if` planned over b+1:dest-1 needs no code: its body
                    # runs by falling through, or is skipped as dead code.
                    _js_unread!(ir, _js_static(nothing), length(ir.fn.lines))
                    _js_flush!(ir)
                    if known === false
                        live[dest] = true
                        get(cfg.ifs, dest, 0) == b || _js_edge!(ir, cfg, b, dest)
                        ended = true
                    end
                elseif get(cfg.ifs, dest, 0) == b
                    code = _js_runtime(mod, c).code
                    _js_flush!(ir)
                    _js_line!(ir.fn, "if (" * code * ") {")
                    ir.fn.indent += 1
                    push!(stack, (b + 1, dest - 1, :if, dest))
                    push!(shown, true)
                    live[dest] = true
                else
                    code = _js_not(mod, c).code
                    _js_flush!(ir)
                    _js_line!(ir.fn, "if (" * code * ") {")
                    ir.fn.indent += 1
                    _js_edge!(ir, cfg, b, dest; conditional = true)
                    ir.fn.indent -= 1
                    _js_line!(ir.fn, "}")
                    live[dest] = true
                end
            elseif st isa Core.ReturnNode
                if !isdefined(st, :val)
                    _js_flush!(ir)
                    push!(mod.runtime, :JuliaError)
                    _js_line!(ir.fn, "throw new JuliaError(\"ErrorException\", \"unreachable code was reached\");")
                else
                    _js_check_set!(ir, i)
                    _js_in_order!(ir, st.val)
                    _js_return!(ir, _js_keep!(ir, _js_operand(ir, st.val)))
                end
                ended = true
            else
                _js_statement!(ir, i, st)
                if _js_noreturn(ci, i)
                    ended = true
                    break
                end
            end
        end
        _js_flush!(ir)
        if !(ended || b == length(cfg.blocks))
            live[b+1] = true
            _js_edge!(ir, cfg, b, b + 1)
        end
    end
    while !isempty(stack)
        pop!(stack)
        if pop!(shown)
            ir.fn.indent -= 1
            _js_line!(ir.fn, "}")
        end
    end
end

function _js_return!(ir::_JsIR, v)
    push!(ir.returned, v)
    if ir.result === nothing
        code = v isa _JsVal && v.static && v.value === nothing ? "" : " " * _js_runtime(ir.fn.mod, v).code
        _js_flush!(ir)
        _js_line!(ir.fn, "return" * code * ";")
    else
        r = _js_runtime(ir.fn.mod, v)
        _js_flush!(ir)
        _js_line!(ir.fn, ir.result * " = " * r.code * ";")
        _js_line!(ir.fn, "break " * ir.exit_label * ";")
    end
end

function _js_ir(fn::_JsFn, ci::Core.CodeInfo, nargs::Int, sparams::Core.SimpleVector = Core.svec())
    n = length(ci.code)
    uses = zeros(Int, n)
    use_block = zeros(Int, n)
    blocks, cfg_blocks = _js_partition(ci)
    function count!(x, i)
        if x isa Core.SSAValue
            uses[x.id] += 1
            use_block[x.id] = use_block[x.id] == 0 ? cfg_blocks[i] : -1
        elseif x isa Expr
            foreach(a -> count!(a, i), x.args)
        elseif x isa Core.GotoIfNot
            count!(x.cond, i)
        elseif x isa Core.ReturnNode && isdefined(x, :val)
            count!(x.val, i)
        end
    end
    for (i, st) in enumerate(ci.code)
        count!(st, i)
    end
    for i in 1:n
        use_block[i] == -1 && (use_block[i] = 0)
    end
    nslots = length(ci.slotnames)
    assigns = zeros(Int, nslots)
    for st in ci.code
        st isa Expr && st.head === :(=) && st.args[1] isa Core.SlotNumber && (assigns[st.args[1].id] += 1)
    end
    _JsIR(fn, ci, nargs, Vector{Any}(nothing, n), Vector{Any}(nothing, nslots),
          fill("", nslots), assigns, falses(nslots), uses, use_block, cfg_blocks, length(blocks) > 1, Set{String}(), 0, 0, Int[],
          nothing, "", Any[], sparams, Dict{Int,String}(), String[], Dict{Int,String}(), Dict{Int,Vector{Int}}())
end

# Whether statement `i` is in a loop: a later one jumps back to it or before it.
_js_repeats(ci::Core.CodeInfo, i) =
    any(s -> (s isa Core.GotoNode && s.label <= i) || (s isa Core.GotoIfNot && s.dest <= i), ci.code[i:end])

# Declare the locals assigned more than once (or in a loop) at the top.
function _js_declare_slots!(ir::_JsIR)
    for n in 1:min(ir.nargs, length(ir.slots))
        v = ir.slots[n]
        v isa _JsVal && v.ref && !v.static && push!(ir.stable, v.code)
        v isa _JsComposite &&
            _js_each_part(e -> e.ref && !e.static && push!(ir.stable, e.code), v)
    end
    for n in 1:length(ir.ci.slotnames)
        multiple = ir.slot_assigns[n] > 1 || (n <= ir.nargs && ir.slot_assigns[n] > 0)
        if ir.slot_assigns[n] == 1 && n > ir.nargs
            # A single assignment inside a loop is reassigned on every iteration.
            for (i, st) in enumerate(ir.ci.code)
                st isa Expr && st.head === :(=) && st.args[1] == Core.SlotNumber(n) || continue
                _js_repeats(ir.ci, i) && (multiple = true)
            end
        end
        multiple || continue
        if n <= ir.nargs && ir.slots[n] isa _JsVal && !ir.slots[n].static
            # a reassigned argument: copy it into a local
            name = _js_local!(ir.fn, ir.ci.slotnames[n])
            _js_line!(ir.fn, "let " * name * " = " * ir.slots[n].code * ";")
        else
            name = _js_local!(ir.fn, ir.ci.slotnames[n])
            _js_line!(ir.fn, "let " * name * ";")
        end
        ir.slot_names[n] = name
        if n <= ir.nargs
            old = ir.slots[n]
            ir.slot_bigint[n] = _js_isbigint(old)
            ir.slots[n] = _js_rt(name, Core.Compiler.widenconst(ir.ci.slottypes[n]); ref = true,
                                 bigint = ir.slot_bigint[n], param = _js_param(old))
        end
    end
    ir.decl_at = length(ir.fn.lines)
    ir.decl_indent = ir.fn.indent
end

# A local declared at the top of the code, for a value read in another block.
function _js_hoist!(ir::_JsIR, hint, value = nothing)
    name = _js_local!(ir.fn, hint)
    insert!(ir.fn.lines, ir.decl_at + 1, "  "^ir.decl_indent * "let " * name * (value === nothing ? "" : " = " * value) * ";")
    ir.decl_at += 1
    name
end

# --- calls -------------------------------------------------------------------------------------

"""
    _js_function_call(ir, f, args, T)

The JavaScript translation of the call `f(args...)` whose result has Julia type
`T`, or `nothing` when this method does not translate it. A package adds a
method for its own function type.
"""
_js_function_call(ir, f, args, T) = nothing

function _js_authored_argument(ir, T, value)
    S = _js_argtype(value)
    S <: T && return _js_static(nothing)
    typeintersect(S, T) === Union{} ||
        _js_error(ir.fn.mod, "checking authored argument type ", T, " from ", S,
                  " is unsupported by this target representation")
    # JS Number and Array are the module's existing numeric ABI. Their
    # Julia types come from the translated operation, never inferred ports.
    _js_use!(ir.fn.mod, :JuliaError)
    _js_rt("throw new JuliaError(\"MethodError\", " *
           _js_string_literal("authored argument requires " * string(T) * ", received " * string(S)) *
           ")", Union{}; pure = false)
end
_js_function_call(ir, ::_AuthoredInputCheck{T}, args, RT) where {T} =
    _js_authored_argument(ir, T, only(args))
function _js_function_call(ir::_JsIR, ::typeof(_input_check), args, RT)
    check = first(args)
    check isa _JsVal && check.static && _authored_check(check.value) || return nothing
    _js_function_call(ir, check.value, Any[args[2:end]...], Nothing)
end
function _js_function_call(ir, check::_AuthoredCallCheck, args, RT)
    for (each, value) in zip(_authored_argument_checks(check), args)
        result = _js_function_call(ir, each, Any[value], RT)
        result isa _JsVal && result.T === Union{} && return result
    end
    _js_static(nothing)
end
function _js_declared_conversion(ir, T, value)
    S = _js_argtype(value)
    S <: T && return value
    if T <: Array && S <: AbstractArray && ndims(T) == ndims(S) &&
       eltype(T) in (Float64, Int64) && eltype(S) <: Real
        return _js_materialize!(ir, _JsBroadcast(eltype(T), Any[value], Nothing), T)
    end
    _js_call!(ir, convert, Any[_js_static(T), value], T)
end

# Output `v` of `recipe` as its assignment leaves it (`_assigned_type`).
function _js_assigned!(ir, recipe::Recipe, v::Value, value)
    T = _assigned_type(recipe, v)
    T === Any && return value
    value = _js_declared_conversion(ir, T, value)
    _js_flush!(ir)
    value
end

# The `MethodError` of a keyword call `f(x; a, b)` that no method of `f`
# takes: `args` are the keywords, `f` and the positional arguments.
function _js_kwerr(mod::_JsModule, args)
    NT = _js_type(args[1])
    f = args[2] isa _JsVal && args[2].static ? args[2].value : _js_type(args[2])
    msg = "no method matching " * string(f isa Function ? nameof(f) : f) * "(" *
          join(("::" * string(_js_argtype(a)) for a in args[3:end]), ", ") * "; " *
          join((string(k) * "::" * string(S) for (k, S) in zip(fieldnames(NT), fieldtypes(NT))), ", ") * ")"
    push!(mod.runtime, :JuliaError)
    _js_rt("throw new JuliaError(\"MethodError\", " * _js_string_literal(msg) * ")", Union{}; pure = false)
end

# Track how a function's `Int64` parameters are used (key-only vs general
# JavaScript `Number` operations) and refuse `Number`-only operations on a
# 64-bit `BigInt` from `random_fold` or `random_index` at emit time rather than
# letting JavaScript throw a runtime `TypeError`.
function _js_check_bigint_and_params!(ir::_JsIR, f, args::Vector{Any})
    mod = ir.fn.mod
    # Random primitives, user/RK helpers, closures, authored records and
    # prepared kernels propagate key/BigInt state themselves.
    (_js_random_primitive(f) || f isa PreparedKernel) && return nothing
    (f isa _AuthoredInputCheck || f isa _AuthoredCallCheck || f === _input_check) && return nothing
    if f === Core.kwcall && length(args) >= 2 && _js_type(args[1]) <: NamedTuple &&
       args[2] isa _JsVal && args[2].static && !_js_table_only(args[2].value)
        return nothing
    end
    if !(f isa Core.Builtin) && !(f isa Type) && !(f isa Core.IntrinsicFunction) && !_js_table_only(f)
        return nothing
    end
    if f isa Type && _js_record_type(f)
        foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args)
        return nothing
    end
    # Structural pass-throughs that forward values without coercing to Number.
    if f in (Core.tuple, tuple, Core.getfield, getfield, getproperty, Base.indexed_iterate,
             _kernel_destructure_element, Core._apply_iterate, Core.typeassert, isa,
             identity, real, Int64, Base.Broadcast.broadcasted, _native_broadcasted,
             Base.Broadcast.materialize, _native_broadcast_materialize, Base.Broadcast.materialize!,
             Core.throw, throw, Base.structdiff, pairs, Base.Generator, collect, map,
             first, last, length, size, eachindex, LinearIndices, axes, firstindex, lastindex,
             view, Base.not_sametype, Core._hasmethod) ||
       (f isa Type && f <: NamedTuple) ||
       (f === convert && length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value === Int64)
        return nothing
    end
    refuse(op) = _js_error(mod, "a 64-bit result from `random_fold` or `random_index` is a BigInt in JavaScript and cannot be used with `",
                           op, "`")
    if f === getindex
        if !isempty(args) && args[1] isa _JsVal && args[1].static && args[1].value isa Type
            # Typed array literal `T[a, b, ...]`: Int64/Float64 allow BigInt elements.
            args[1].value in (Int64, Float64) || (any(_js_isbigint, args[2:end]) && refuse(f))
            foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args[2:end])
            return nothing
        end
        # _rk_at and _rk_gather check bounds before converting a BigInt
        # to a Number. Every in-bounds JavaScript array index is exact.
        if length(args) == 2 && _js_isanyvector(args[1]) &&
           (_js_isint(args[2]) || _js_type(args[2]) === Vector{Int64})
            _js_mark_nonkey_param!(ir.fn, args[2])
            return nothing
        end
        length(args) >= 2 && any(_js_isbigint, args[2:end]) && refuse(f)
        length(args) >= 2 && foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args[2:end])
        return nothing
    elseif f === setindex!
        length(args) >= 3 && any(_js_isbigint, args[3:end]) && refuse(f)
        length(args) >= 2 && foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args[2:end])
        return nothing
    elseif f === fill
        length(args) >= 2 && _js_isbigint(args[2]) && refuse(f)
        foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args)
        return nothing
    elseif f in (Base.vect, vcat, _native_vcat, copy, push!, ==, !=, ===, !==, <, <=, >, >=,
                 iszero, ifelse, Core.ifelse, string, LazyString, Float64, float, something) ||
           (f isa Type && f <: Exception) ||
           (f === convert && length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value === Float64) ||
           (f isa Type && f in (Vector{Int64}, Vector{Float64}) && length(args) == 1)
        foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args)
        return nothing
    end
    any(_js_isbigint, args) && refuse(f)
    foreach(a -> _js_mark_nonkey_param!(ir.fn, a), args)
    nothing
end

function _js_call!(ir::_JsIR, f, args::Vector{Any}, T)
    mod = ir.fn.mod
    f isa Function && f !== (!) && endswith(string(nameof(f)), "!") && (mod.stores = true)
    # A sub-kernel's derivative needs the backend's own AD, which no JavaScript
    # module has (`ad_derivative_kernels.jl`).
    f isa ADDerivativeKernel && throw(JSEmissionError(
        "an $(_ad_kernel_constructor(f)) has no JavaScript translation: a JavaScript " *
        "module has no automatic differentiation; jax_source" *
        (f isa ADValueAndGradientKernel ? " and cpp_source(runtime = :portable) translate it" :
                                          " translates it")))
    _js_check_bigint_and_params!(ir, f, args)
    v = _js_record_call(ir, f, args, T)
    v === nothing || return v
    v = _js_complex_call(ir, f, args, T)
    v === nothing || return v
    v = _js_function_call(ir, f, args, T)
    v === nothing || return v
    if f === Core.kwcall && length(args) >= 2 && _js_type(args[1]) <: NamedTuple &&
       args[2] isa _JsVal && args[2].static && !_js_table_only(args[2].value)
        # `f(x; a, b)`: the keyword sorter of `f`, whose checks of the keyword
        # names inference decides, then calls `f`'s body function. Without a
        # keyword method, the call is Julia's `MethodError`.
        isempty(methods(Core.kwcall, Tuple{(_js_argtype(a) for a in args)...})) &&
            return _js_kwerr(mod, args)
        _js_flush!(ir)
        v, _ = _js_inline!(ir.fn, f, args, "value")
        return v
    end
    if f isa Type && f <: Exception
        push!(mod.runtime, :JuliaError)
        rargs = [_js_runtime(mod, a).code for a in args]
        return _js_rt("new JuliaError(" * _js_string_literal(nameof(f)) * ", [" * join(rargs, ", ") *
                      "].join(\", \"))", f)
    end
    _js_distributions_law(f, args) &&
        _js_error(mod, "`", f, "` is part of a Distributions.jl law, which has no JavaScript translation. ",
                  "Write the law with ReactiveKernels' distribution stack (ReactiveKernelsDistributionKernels), ",
                  "as RK, RKPPL and BRM models do: for example `standard_student_t(nu).cdf(z)`, ",
                  "`student_t(nu, location, scale).logpdf(x)`, `normal`, `lognormal`, `exponential` or `gamma`")
    if !(f isa Core.Builtin) && !(f isa Type) && !_js_table_only(f)
        # A function becomes a named JavaScript function; a callable object
        # (RK's own operations, closures) is inlined where it is called. So is
        # a function RK generated, whose call reaches here by its own name.
        _js_named_function(f) && f !== RuntimeGeneratedFunctions.generated_callfunc &&
            return _js_helper_call!(ir, f, args, T)
        _js_flush!(ir)
        v, _ = _js_inline!(ir.fn, f, args, "value")
        return v
    end
    !(f isa Core.Builtin) && any(_js_isirrational, args) && return _js_irrational_call!(ir, f, args)
    !(f isa Core.Builtin) && _js_bool_operands(args) && return _js_bool_call!(ir, f, args)
    if f === Core.kwcall && length(args) >= 2 && args[2] isa _JsVal && args[2].static
        types = join((_js_type(a) isa Type ? _js_type(a) : typeof(_js_type(a)) for a in args[3:end]), ", ")
        _js_error(mod, "`", args[2].value, "` with argument types (", types, ") and keywords `",
                  _js_type(args[1]), "` has no JavaScript translation")
    end
    types = join((_js_type(a) isa Type ? _js_type(a) : typeof(_js_type(a)) for a in args), ", ")
    _js_error(mod, "`", f, "` with argument types (", types, ") has no JavaScript translation")
end

# An irrational constant (`π`, `ℯ`, `IrrationalConstants.log2π`) is a value
# known while translating; its type is its value.
_js_isirrational(a) = a isa _JsVal && a.static && a.value isa AbstractIrrational

# A function of Julia's own with an irrational constant among its operands,
# where the table has no entry: Julia's method for these operands, translated
# from its typed code. Most promote the constant to the float it rounds to
# (`tail * π` multiplies by `Float64(π)`); comparisons round it up or down
# (`x < π` holds for `x == Float64(π)`), `==` is false, and some are exact
# (`ℯ^x` is `exp(x)`, `sin(π)` is `0.0`), as natively.
function _js_irrational_call!(ir::_JsIR, f, args::Vector{Any})
    mod = ir.fn.mod
    _js_flush!(ir)
    push!(mod.stack, "`" * string(f) * "(" * join(("::" * string(_js_argtype(a)) for a in args), ", ") * ")`")
    v, _ = _js_inline!(ir.fn, f, args, "value")
    pop!(mod.stack)
    v
end

# A `Bool` is a number in Julia: `true + true == 2`, `0.2 * true == 0.2`. A
# function of Julia's own with a `Bool` among numeric operands, where the table
# has no entry, is Julia's method for these operands, translated from its typed
# code. Those methods convert the `Bool` to `0` or `1` (`Int(x) + Int(y)`) or
# choose between the other operand and its zero (`false * y` is `0.0` even for
# an infinite or `NaN` `y`, and `false + -0.0` stays `-0.0`), as natively.
_js_bool_operands(args) = any(_js_isbool, args) && all(a -> _js_isnumber(a) || _js_isbool(a), args)

function _js_bool_call!(ir::_JsIR, f, args::Vector{Any})
    mod = ir.fn.mod
    where = "`" * string(f) * "(" * join(("::" * string(_js_argtype(a)) for a in args), ", ") * ")`"
    # a method that calls itself for the same operands has no translation
    where in mod.stack && _js_error(mod, "`", f, "` with argument types (",
                                    join((_js_argtype(a) for a in args), ", "), ") has no JavaScript translation")
    _js_flush!(ir)
    push!(mod.stack, where)
    v, _ = _js_inline!(ir.fn, f, args, "value")
    pop!(mod.stack)
    v
end

# A constructor or function of Distributions.jl, or a call on one of its
# objects. Its laws reach C libraries and StatsFuns' tails; the browser computes
# RK's own laws instead (`reactivekernels-use` §4k).
function _js_distributions_law(f, args)
    root(m::Module) = nameof(Base.moduleroot(m))
    owner(x) = x isa Type ? root(parentmodule(x)) :
        x isa Function && Base.issingletontype(typeof(x)) ? root(parentmodule(x)) : root(parentmodule(typeof(x)))
    owner(f) === :Distributions && return true
    any(a -> a isa _JsVal && a.static && !(a.value isa Union{Number,Nothing,String,Symbol,Type}) &&
             owner(a.value) === :Distributions, args)
end

# A function bound to its name in its module (not a closure or callable object).
function _js_named_function(f)
    f isa Function && Base.issingletontype(typeof(f)) || return false
    m, n = parentmodule(f), nameof(f)
    isdefined(m, n) && getglobal(m, n) === f
end

_js_argtype(a::_JsVal) = a.static && !(a.value isa Union{Number,Nothing,String,Symbol}) ?
    Core.Typeof(a.value) : (a.static ? typeof(a.value) : a.T)
_js_argtype(a) = _js_type(a)

# A value known while translating that a helper is specialized on instead of
# taking it as a parameter: a function, a type, or an irrational constant such
# as `π`, whose type is its value. Other numbers, strings and symbols are passed.
_js_specialized(a) = a isa _JsVal && a.static &&
    (!(a.value isa Union{Number,Nothing,String,Symbol}) || a.value isa AbstractIrrational)

# A plain Julia function: its typed code becomes a JavaScript function, once
# per argument types (and static arguments such as functions or types).
function _js_helper_call!(ir::_JsIR, f, args::Vector{Any}, T)
    mod = ir.fn.mod
    argtypes = Any[_js_argtype(a) for a in args]
    if any(a -> _js_vector_view(a) || _js_gather_view(a) || _js_isslice(a) ||
                (a isa _JsStruct && a.T === pairs), args)
        # A view carries its parent and indices, and keyword pairs carry the
        # translated named tuple. Keep those values through the call, including
        # a keyword sorter's call to the body with `kwargs...`.
        context = "`" * string(f) * "(" * join(("::" * string(S) for S in argtypes), ", ") * ")`"
        context in mod.stack && _js_error(mod, "recursive helper with a view or pairs argument: ", context)
        push!(mod.stack, context)
        _js_flush!(ir)
        value, _ = _js_inline!(ir.fn, f, args, "value")
        pop!(mod.stack)
        return value
    end
    statics = Tuple(_js_specialized(a) ? a.value : nothing for a in args)
    arg_bigints = Tuple(_js_isbigint(a) for a in args)
    base_key = (f, Tuple(argtypes), statics)
    name, RT = get(mod.helpers, base_key, ("", nothing))
    reusable = if !isempty(name) && any(arg_bigints)
        kp = get(mod.helper_meta, name, (false, falses(0)))[2]
        all(k -> !arg_bigints[k] || (k <= length(kp) && kp[k]), eachindex(arg_bigints))
    else
        !isempty(name)
    end
    if !reusable
        key = any(arg_bigints) ? (f, Tuple(argtypes), statics, arg_bigints) : base_key
        name, RT = get(mod.helpers, key, ("", nothing))
        if isempty(name)
            name, RT = _js_helper!(mod, f, args, argtypes, key, arg_bigints)
        end
    end
    ret_bigint, h_key_params = get(mod.helper_meta, name, (false, falses(0)))
    rargs = String[]
    for (k, a) in enumerate(args)
        _js_specialized(a) && continue
        if k <= length(h_key_params) && h_key_params[k]
            _js_mark_key_param!(ir.fn, a)
        else
            _js_mark_nonkey_param!(ir.fn, a)
        end
        push!(rargs, _js_runtime(mod, a).code)
    end
    pure = all(a -> _js_type(a) <: Union{Number,Bool}, args)
    _js_rt(name * "(" * join(rargs, ", ") * ")", RT; pure, bigint = ret_bigint)
end

function _js_helper!(mod::_JsModule, f, args, argtypes, key, arg_bigints = falses(length(args)))
    ci, RT, m, sparams = _js_enter!(mod, f, argtypes)
    name = _js_helper_name!(mod, f)
    mod.helpers[key] = (name, RT)
    push!(mod.stack, "`" * string(nameof(f)) * "(" * join(("::" * string(T) for T in argtypes), ", ") * ")`")
    fn = _JsFn(mod, length(args))
    push!(mod.scopes, fn.taken)
    nargs = Int(m.nargs)
    ir = _js_ir(fn, ci, nargs, sparams)
    ir.slots[1] = _js_static(f)
    params = String[]
    nfixed = m.isva ? nargs - 2 : nargs - 1
    for k in 1:nfixed
        a = args[k]
        if _js_specialized(a)
            ir.slots[k+1] = a
        else
            p = _js_local!(fn, ci.slotnames[k+1])
            push!(params, p)
            ir.slots[k+1] = _js_rt(p, argtypes[k]; ref = true, bigint = arg_bigints[k],
                                   param = argtypes[k] === Int64 ? k : 0)
        end
    end
    if m.isva
        items = Any[]
        for k in nfixed+1:length(args)
            a = args[k]
            if _js_specialized(a)
                push!(items, a)
            else
                p = _js_local!(fn, string(ci.slotnames[nargs]) * "_" * string(k - nfixed))
                push!(params, p)
                push!(items, _js_rt(p, argtypes[k]; ref = true, bigint = arg_bigints[k],
                                    param = argtypes[k] === Int64 ? k : 0))
            end
        end
        ir.slots[nargs] = _JsTuple(items, Tuple{argtypes[nfixed+1:end]...})
    end
    lines = String[]
    _js_declare_slots!(ir)
    _js_body!(ir)
    pop!(mod.scopes)
    pop!(mod.stack)
    _js_leave!(mod)
    ret_bigint = any(_js_isbigint, ir.returned)
    h_key_params = BitVector(fn.key_params[k] && !fn.nonkey_params[k] for k in 1:length(args))
    mod.helper_meta[name] = (ret_bigint, h_key_params)
    _js_finish!(fn)
    any(l -> _js_raises(mod, l), fn.lines) || push!(mod.total, name)
    push!(mod.defs, "function " * name * "(" * join(params, ", ") * ") {\n" * join(fn.lines, "\n") * "\n}")
    (name, RT)
end

# Whether code calls nothing but `Math` and reads no array: it raises no error,
# and a store into an array does not change its value.
_js_isarithmetic(code::AbstractString) = !occursin(r"[\w$.\])]\(|\[|throw ", replace(code, r"\bMath\.\w+\(" => "("))

# Whether a function's code reads slot `n` at most once, never assigns it and
# does not read it in a loop: code written at that read then runs at most once.
function _js_reads_once(ci::Core.CodeInfo, n::Int)
    reads(x) = x isa Core.SlotNumber || _js_typedslot(x) ? Int(x.id == n) :
        x isa Core.Argument ? Int(x.n == n) :
        x isa Expr ? sum(reads, x.args; init = 0) :
        x isa Core.GotoIfNot ? reads(x.cond) :
        x isa Core.ReturnNode && isdefined(x, :val) ? reads(x.val) : 0
    at = findall(st -> reads(st) > 0, ci.code)
    isempty(at) && return true
    length(at) == 1 && reads(ci.code[only(at)]) == 1 || return false
    i = only(at)
    st = ci.code[i]
    st isa Expr && st.head === :(=) && st.args[1] == Core.SlotNumber(n) && return false
    !_js_repeats(ci, i)
end

# Inline a callable's typed code into the current function, assigning its
# result to a fresh local `hint`.
function _js_inline!(fn::_JsFn, f, args::Vector{Any}, hint)
    mod = fn.mod
    argtypes = Any[_js_argtype(a) for a in args]
    ci, RT, m, sparams = _js_enter!(mod, f, argtypes)
    nargs = Int(m.nargs)
    ir = _js_ir(fn, ci, nargs, sparams)
    # Its body may read an argument in a loop or a branch, more than once or not at all.
    # Arithmetic on numbers that it reads once stays code, written at that read.
    args = Any[a isa _JsVal && _js_isarithmetic(a.code) && _js_reads_once(ci, min(k + 1, nargs)) ? a :
               _js_settle!(ir, a, ci.slotnames[min(k + 1, nargs)]) for (k, a) in enumerate(args)]
    ir.slots[1] = f isa _JsStruct ? _js_settle!(ir, f, "f") : _js_static(f)
    nfixed = m.isva ? nargs - 2 : nargs - 1
    for k in 1:nfixed
        ir.slots[k+1] = args[k]
    end
    m.isva && (ir.slots[nargs] = _JsTuple(Any[args[nfixed+1:end]...], Tuple{argtypes[nfixed+1:end]...}))
    cfg_nblocks = count(st -> st isa Union{Core.GotoNode,Core.GotoIfNot}, ci.code)
    if cfg_nblocks == 0 && count(st -> st isa Core.ReturnNode, ci.code) == 1
        # straight-line code: its return value is the result (what follows the
        # return, as a kernel's `return nothing`, never runs)
        ir.multiblock = false
        _js_declare_slots!(ir)
        _js_straight!(ir)
        _js_leave!(mod)
        v = only(ir.returned)
        return v, RT
    end
    name = _js_local!(fn, hint)
    label = _js_local!(fn, "R_" * name)
    _js_line!(fn, "let " * name * ";")
    _js_line!(fn, label * ": {")
    fn.indent += 1
    ir.result = name
    ir.exit_label = label
    _js_declare_slots!(ir)
    _js_body!(ir)
    _js_leave!(mod)
    fn.indent -= 1
    # The last jump out of the region is its end; a region left by no other
    # jump needs no label.
    strip(last(fn.lines)) == "break " * label * ";" && pop!(fn.lines)
    k = findlast(l -> strip(l) == label * ": {", fn.lines)
    any(l -> occursin("break " * label * ";", l), fn.lines[k+1:end]) ||
        (fn.lines[k] = replace(fn.lines[k], label * ": {" => "{"))
    _js_line!(fn, "}")
    _js_rt(name, RT; ref = true, bigint = any(_js_isbigint, ir.returned)), RT
end

# Straight-line inlined code: statements in order, the return value kept as a value.
function _js_straight!(ir::_JsIR)
    ir.block_of = ones(Int, length(ir.ci.code))
    fill!(ir.use_block, 1)
    for (i, st) in enumerate(ir.ci.code)
        if st isa Core.ReturnNode
            _js_in_order!(ir, st.val)
            v = _js_operand(ir, st.val)
            _js_flush!(ir)
            push!(ir.returned, v)
            return
        end
        _js_statement!(ir, i, st)
        _js_noreturn(ir.ci, i) && (_js_flush!(ir); push!(ir.returned, _js_static(nothing)); return)
    end
end

# --- broadcasting ------------------------------------------------------------------------------------

function _js_broadcasted(ir, f, args, T)
    fv = first(args)
    # A closure over runtime values: its captures are read where it is called, as in a comprehension.
    _js_isclosure(fv) && return _JsBroadcast(fv, Any[args[2:end]...], T)
    fv isa _JsVal && fv.static || _js_error(ir.fn.mod, "a broadcast of a runtime function value")
    _JsBroadcast(fv.value, Any[args[2:end]...], T)
end
# `f.(x; k = v)` calls `f(entry; k = v)` for each entry: `v` is computed once, before the
# entries, and passed whole. Julia makes a closure over `f` and the keywords, as here.
struct _JsWithKeywords{F,K<:NamedTuple} <: Function
    f::F
    keywords::K
end
(c::_JsWithKeywords)(args...) = Core.kwcall(getfield(c, :keywords), getfield(c, :f), args...)
function _js_broadcasted_with_keywords(ir, args, T)
    keywords, f = args[1], args[3]
    K = _js_type(keywords)
    fieldcount(K) == 0 && return _js_broadcasted(ir, Base.Broadcast.broadcasted, args[3:end], T)
    C = _JsWithKeywords{_js_argtype(f),K}
    _js_flush!(ir)
    _JsBroadcast(_js_settle!(ir, _JsStruct(C, Any[f, keywords], C), "k"), Any[args[4:end]...], T)
end

# The first argument is the operand. The other arguments serve the
# tuple path, which the printer refuses here.
function _js_function_call(ir::_JsIR, ::typeof(_rw_negatable), args, T)
    S = _js_type(first(args))
    S isa Type && S !== Nothing || return nothing
    S <: _RwNoMinus && _js_error(ir.fn.mod, "Julia has no `-` of a tuple; write `.-` for that of each entry")
    typeintersect(S, _RwNoMinus) === Union{} ? first(args) : nothing
end

# An array known while translating (a `const` global), not a range.
_js_static_array(x) = x isa AbstractArray && !(x isa AbstractRange)
_js_holds_array(x) = _js_static_array(x) || (x isa Base.RefValue && _js_holds_array(x[])) ||
    (x isa Base.Broadcast.Broadcasted && any(_js_holds_array, x.args))
# A broadcast over such an array stays a broadcast while translating, to be
# read from the module constant the array becomes; one over numbers and
# ranges alone folds (`(1:3) .+ 1` is the range `2:4`).
_js_lazy_broadcast(fv, args) =
    fv isa _JsVal && fv.static && (fv.value === Base.Broadcast.broadcasted || fv.value === _native_broadcasted) &&
    any(a -> a isa _JsVal && a.static && _js_holds_array(a.value), args)

# A broadcast's operands that are arrays known while translating are read like
# runtime arrays, from the module constants they become (`_js_runtime`, which
# refuses an array it cannot emit), and a broadcast known while translating
# (`2 .* 3` inside `x .+ 2 .* 3`) is fused like any other; numbers, ranges
# and `Ref`s stay as they are.
function _js_bcvalues(mod::_JsModule, v)
    v isa _JsBroadcast && return _JsBroadcast(v.f, Any[_js_bcvalues(mod, a) for a in v.args], v.T)
    v isa _JsVal && v.static || return v
    x = v.value
    x isa Base.Broadcast.Broadcasted &&
        return _js_bcvalues(mod, _JsBroadcast(x.f, Any[_js_static(a) for a in x.args], Nothing))
    _js_static_array(x) ? _js_runtime(mod, v) : v
end

function _js_leaves!(leaves, v)
    if v isa _JsBroadcast
        foreach(a -> _js_leaves!(leaves, a), v.args)
    else
        push!(leaves, v)
    end
    leaves
end

# A broadcast computes the numbers it reads once, before its loop: every entry
# of `w ./ sum(w)` is divided by the one sum, also where `w ./= sum(w)` stores
# into `w`, and `v .+ log(x)` raises `log`'s error for an empty `v` too.
_js_numbers_first!(ir::_JsIR, v::_JsBroadcast) =
    _JsBroadcast(v.f, Any[_js_numbers_first!(ir, a) for a in v.args], v.T)
_js_numbers_first!(ir::_JsIR, v) =
    v isa _JsVal && !v.static && v.T isa Type && v.T <: Number ? _js_simple!(ir, v, "s") : v

# A broadcast reads a matrix slice, `view(m, :, k) .+ 1`, and a part of a vector,
# `view(x, 2:n) .+ 1`, from a copy taken before its loop, as the functions of a
# whole slice do (`_js_slice_copy`).
_js_slices_first!(ir::_JsIR, v::_JsBroadcast) =
    _JsBroadcast(v.f, Any[_js_slices_first!(ir, a) for a in v.args], v.T)
_js_slices_first!(ir::_JsIR, v) = _js_window_copy(ir, v)
function _js_view_copy(ir, v)
    x, r = v.fields
    start = "(" * _js_range_start(r) * " - 1)"
    _js_rt(_js_runtime(ir.fn.mod, x).code * ".slice(" * start * ", " * start * " + " * _js_range_length(r) * ")",
           Vector{eltype(_js_type(x))}; pure = false, bigint = _js_isbigint(x))
end

function _js_materialize!(ir::_JsIR, bc::_JsBroadcast, T; dest = nothing)
    mod = ir.fn.mod
    bc = _js_slices_first!(ir, _js_bcvalues(mod, bc))
    dest === nothing && _js_bc2d(bc) && return _js_materialize2!(ir, bc, T)
    leaves = _js_leaves!(Any[], bc)
    for l in leaves
        t = _js_type(l)
        (l isa _JsVal && (l.static || t <: Union{Number,Bool} || _js_isanyvector(l) || _js_isrange(l) ||
                          t <: Ref)) ||
            _js_error(mod, "a broadcast over a `", t, "` has no JavaScript translation (scalars, vectors and ranges are supported)")
    end
    arrays = filter(l -> l isa _JsVal && ((!l.static && _js_isanyvector(l)) || _js_isrange(l)), leaves)
    if isempty(arrays) && dest === nothing
        return _js_element!(ir, bc, Dict{Any,String}(), "")
    end
    bc = _js_numbers_first!(ir, bc)
    # bind every array operand to a name (a range known while translating is
    # read as literals)
    names = Dict{Any,_JsVal}()
    for l in arrays
        haskey(names, l) && continue
        names[l] = _js_isrange(l) ? _js_range!(ir, l, "x") : _js_simple!(ir, l, "x")
    end
    # A value still pending is read after the loop too: the element's own
    # statements would otherwise bind it inside the loop's block.
    _js_flush!(ir)
    lengths = unique([_js_isrange(l) ? _js_range_length(names[l]) : names[l].code * ".length" for l in arrays])
    dest === nothing || (lengths = unique!(pushfirst!(lengths, _js_plate_length(mod, dest))))
    single = length(lengths) == 1
    n = _js_local!(ir.fn, "n")
    _js_line!(ir.fn, "const " * n * " = " * (single ? lengths[1] :
              _js_use!(mod, dest === nothing ? :_rk_bclen : :_rk_storelen) * "(" * join(lengths, ", ") * ")") * ";")
    # `dest` is a vector, or a matrix's column or row (`m[:, j] .= x`).
    out = dest === nothing ? _js_local!(ir.fn, "out") : _js_isslice(dest) ? "" : dest.code
    dest === nothing && _js_line!(ir.fn, "const " * out * " = new Array(" * n * ");")
    i = _js_local!(ir.fn, "i")
    entry = isempty(out) ? _js_slice_entry(dest, i) : out * "[" * i * "]"
    _js_line!(ir.fn, "for (let " * i * " = 0; " * i * " < " * n * "; " * i * "++) {")
    ir.fn.indent += 1
    elements = Dict{Any,String}()
    for l in arrays
        a = names[l]
        # a range of length one is broadcast like a vector of length one
        elements[l] = _js_isrange(l) ?
            (single ? "(" * _js_range_start(a) * " + " * i * ")" :
             "(" * _js_range_start(a) * " + (" * _js_range_length(a) * " === 1 ? 0 : " * i * "))") :
            single ? a.code * "[" * i * "]" : _js_use!(mod, :_rk_bcat) * "(" * a.code * ", " * i * ")"
    end
    e = _js_element!(ir, bc, elements, i)
    dest === nothing || (e = _js_convert(ir, eltype(_js_type(dest)), e))
    _js_line!(ir.fn, entry * " = " * _js_runtime(mod, e).code * ";")
    ir.fn.indent -= 1
    _js_line!(ir.fn, "}")
    isempty(out) && return dest
    _js_rt(out, dest === nothing ? T : dest.T; ref = true, bigint = _js_isbigint(e))
end

function _js_element!(ir::_JsIR, v, elements, i)
    if v isa _JsBroadcast
        args = Any[_js_element!(ir, a, elements, i) for a in v.args]
        ET = _js_bc_eltype(v.f, args)
        isconcretetype(ET) || _js_error(ir.fn.mod, "the broadcast element type of `", v.f,
                                        "` is not concrete (", ET, ")")
        return _js_call!(ir, v.f, args, ET)
    elseif haskey(elements, v)
        T = _js_type(v)
        ET = _js_isrange(v) ? Int64 : eltype(T)
        return _js_rt(elements[v], ET; pure = true, bigint = !_js_isrange(v) && _js_isbigint(v))
    elseif v isa _JsVal && v.static && v.value isa Ref
        # Any `Ref` type: the function of a dotted stable form is in a `_RwFn`.
        return _js_static(v.value[])
    elseif v isa _JsVal && v.T <: Base.RefValue
        _js_error(ir.fn.mod, "a runtime `Ref` in a broadcast has no JavaScript translation")
    elseif v isa _JsVal && v.T <: Ref
        # An immutable `Ref` made while the module runs is a record, read by
        # its own method: the parameter part of `_rk_at_exp.(f, e, x, part, …)`.
        return _js_call!(ir, getindex, Any[v], _js_return_type(getindex, Any[v.T]))
    end
    v
end

# The element type of a broadcast call. A field read by a name or position
# written in the source (`getproperty.(records, :a)`) has that field's type,
# as Julia's constant propagation finds natively; the call's types alone give
# the union of every field's type.
function _js_bc_eltype(f, args)
    if f in (getproperty, getfield) && length(args) == 2 && args[2] isa _JsVal && args[2].static
        S, key = _js_argtype(args[1]), args[2].value
        S isa DataType && isconcretetype(S) && S <: Union{Tuple,NamedTuple} &&
            ((key isa Symbol && S <: NamedTuple && hasfield(S, key)) || (key isa Int && 1 <= key <= fieldcount(S))) &&
            return fieldtype(S, key)
    end
    _js_return_type(f, Any[_js_argtype(a) for a in args])
end

# --- the call table ---------------------------------------------------------------------------------

function _js_infix(ir, op, prec, a, b, T; right_prec = prec + 1)
    mod = ir.fn.mod
    _js_rt(_js_code(mod, a, prec) * " " * op * " " * _js_code(mod, b, right_prec), T; prec)
end
_js_fcall(ir, name, args, T; pure = true) =
    _js_rt(name * "(" * join((_js_runtime(ir.fn.mod, a).code for a in args), ", ") * ")", T; pure)

const _JS_MATH = Dict{Any,String}(
    exp => "Math.exp", expm1 => "Math.expm1", sinh => "Math.sinh", cosh => "Math.cosh",
    tanh => "Math.tanh", asinh => "Math.asinh", cbrt => "Math.cbrt", abs => "Math.abs",
    sign => "Math.sign", floor => "Math.floor", ceil => "Math.ceil", trunc => "Math.trunc")
# One-argument functions that need a runtime helper: Julia raises a DomainError
# where the `Math` function returns a value, or (`round`) rounds differently.
const _JS_CHECKED = Dict{Any,Symbol}(
    log => :_rk_log, log2 => :_rk_log2, log10 => :_rk_log10, log1p => :_rk_log1p,
    sqrt => :_rk_sqrt, asin => :_rk_asin, acos => :_rk_acos, acosh => :_rk_acosh,
    atanh => :_rk_atanh, sin => :_rk_sin, cos => :_rk_cos, tan => :_rk_tan,
    tanpi => :_rk_tanpi, round => :_rk_round)
const _JS_COMPARE = Dict{Any,String}(Base.:< => "<", Base.:<= => "<=", Base.:> => ">",
                                     Base.:>= => ">=", Base.:(==) => "===", Base.:!= => "!==")

# Element `i` of `(a, b, …) = value` (`_kernel_destructure_element`), with `i`
# known while translating, as a plate cell's element reads
# (`_KernelDestructureElement{I}`, `_plate_cell_plan`) and a one-name
# `(a,) = value` (`_kernel_destructure_first`) call it: a tuple's or named
# tuple's field `i`, as `getfield` reads it natively. Translated as a function
# of its own, `i` would be a runtime argument, which a field read refuses
# (todo 1vr8g34). A vector's entry, also at a runtime `i`, translates from the
# helper's body.
function _js_function_call(ir::_JsIR, ::typeof(_kernel_destructure_element), args, T)
    length(args) == 2 && args[2] isa _JsVal && args[2].static && args[2].value isa Int || return nothing
    S = _js_type(args[1])
    S <: Union{Tuple,NamedTuple} || return nothing
    i = args[2].value
    1 <= i <= fieldcount(S) || _js_error(ir.fn.mod, "destructuring element ", i, " of a `", S, "`")
    _js_function_call(ir, Core.getfield, Any[args[1], args[2]], T)
end

function _js_function_call(ir::_JsIR, ::typeof(!==), args, T)
    same = _js_function_call(ir, ===, args, T)
    same === nothing ? nothing : _js_not(ir.fn.mod, same)
end

function _js_function_call(ir::_JsIR, f::Function, args, T)
    mod = ir.fn.mod
    nums = all(a -> _js_isnumber(a) && !(_js_type(a) === Bool), args)
    if f === Base.indexed_iterate && length(args) in (2, 3) && _js_type(args[1]) <: Union{Tuple,NamedTuple} &&
       args[2] isa _JsVal && args[2].static && args[2].value isa Int
        # `a, b = t` for a tuple or named tuple: element `i`, then the next index.
        i = args[2].value
        n = fieldcount(_js_type(args[1]))
        1 <= i <= n || _js_error(mod, "destructuring element ", i, " of a `", _js_type(args[1]), "`")
        item = _js_function_call(ir, Core.getfield, Any[args[1], _js_static(i)], fieldtype(_js_type(args[1]), i))
        item === nothing && return nothing
        return _JsTuple(Any[item, _js_static(i + 1)], Tuple{_js_type(item),Int})
    elseif f === Base.indexed_iterate && length(args) in (2, 3) && _js_type(args[1]) <: Array &&
           args[2] isa _JsVal && args[2].static && args[2].value isa Int
        # `a, b = v` of an array, as Base defines it: `(v[i], i + 1)`, whose
        # `getindex` raises the `BoundsError` when `v` is shorter (todo 17pb79o).
        i = args[2].value
        item = _js_call!(ir, getindex, Any[args[1], args[2]], eltype(_js_type(args[1])))
        return _JsTuple(Any[item, _js_static(i + 1)], Tuple{_js_type(item),Int})
    elseif f === Base.indexed_iterate && length(args) in (2, 3) && args[1] isa _JsStruct &&
           args[1].T === Base.Generator && args[1].fields[2] isa _JsVal && args[1].fields[2].static &&
           all(a -> a isa _JsVal && a.static, args[2:end])
        # `a, b = (f(k) for k in 1:2)` over a range written in the source: the
        # generator's next element, a call of its function.
        g, r = args[1], args[1].fields[2].value
        y = length(args) == 2 ? iterate(r) : iterate(r, args[3].value)
        if y === nothing
            push!(mod.runtime, :JuliaError)
            return _js_rt("throw new JuliaError(\"BoundsError\", " *
                          _js_string_literal("attempt to access a generator of " * string(length(r)) *
                                             " elements at index [" * string(args[2].value) * "]") * ")",
                          Union{}; pure = false)
        end
        fn = g.fields[1]
        fn = fn isa _JsVal && fn.static ? fn.value : fn
        item = _js_call!(ir, fn, Any[_js_static(y[1])], _js_return_type(fn, Any[typeof(y[1])]))
        return _JsTuple(Any[item, _js_static(y[2])], Tuple{_js_type(item),typeof(y[2])})
    elseif f === Base.structdiff && length(args) == 2 && _js_type(args[1]) <: NamedTuple && T isa DataType &&
           T <: NamedTuple && isconcretetype(T)
        # A keyword sorter's keywords that its method does not declare.
        items = Any[_js_function_call(ir, Core.getfield, Any[args[1], _js_static(k)], fieldtype(T, k))
                    for k in fieldnames(T)]
        any(isnothing, items) && return nothing
        return _JsTuple(items, T)
    elseif f === pairs && length(args) == 1 && _js_type(args[1]) <: NamedTuple
        # The keyword sorter may check emptiness or pass these on as kwargs.
        return _JsStruct(pairs, Any[args[1]], T)
    elseif f === isempty && length(args) == 1 && args[1] isa _JsStruct && args[1].T === pairs
        return _js_static(fieldcount(_js_type(args[1].fields[1])) == 0)
    elseif f === Base.kwerr && length(args) >= 2 && _js_type(args[1]) <: NamedTuple
        return _js_kwerr(mod, args)
    elseif f === getproperty && length(args) == 2 && _js_type(args[1]) <: Union{Tuple,NamedTuple} &&
           args[2] isa _JsVal && args[2].static && args[2].value isa Union{Symbol,Int}
        # `x.name` of a named tuple, as Base reads it: `getfield(x, name)`.
        return _js_function_call(ir, Core.getfield, args, T)
    elseif f === similar && length(args) == 1 && _js_isvector(args[1]) && T === _js_type(args[1])
        # The new vector's values are unspecified, as in Julia.
        return _js_rt("new Array(" * _js_code(mod, args[1], _JS_ATOM) * ".length)" *
                      (_js_isflatvector(args[1]) ? ".fill(" * (eltype(T) === Bool ? "false" : "0") * ")" : ""),
                      T; pure = false)
    elseif f === similar && length(args) == 1 && _js_matlike(args[1]) && T === Matrix{eltype(_js_type(args[1]))}
        x = _js_simple!(ir, args[1], "m")
        return _js_call!(ir, T, Any[_js_static(undef), (_js_call!(ir, size, Any[x, _js_static(d)], Int64) for d in 1:2)...], T)
    elseif f === similar && length(args) == 2 && (_js_isflatvector(args[1]) || _js_vector_view(args[1])) &&
           T === Vector{eltype(_js_type(args[1]))} && eltype(T) <: _JsMatrixElement && _js_isint(args[2])
        return _js_call!(ir, T, Any[_js_static(undef), args[2]], T)
    elseif f === Base.literal_pow && length(args) == 3
        # Translate the selected Julia method, including negative integer
        # literals and a custom power callable supplied as the first operand.
        _js_flush!(ir)
        value, _ = _js_inline!(ir.fn, f, args, "value")
        return value
    elseif f === (^) && length(args) == 2 && nums
        if _js_isfloat(args[1]) && _js_isint(args[2])
            return _js_rt(_js_code(mod, args[1], _JS_EXP + 2) * " ** " * _js_code(mod, args[2], _JS_EXP), T; prec = _JS_EXP)
        elseif _js_isint(args[1]) && _js_isint(args[2])
            return _js_fcall(ir, _js_use!(mod, :_rk_ipow), args, T)
        end
        return _js_fcall(ir, _js_use!(mod, :_rk_pow), args, T)
    elseif f in (+, *) && nums && length(args) >= 2
        op, prec = f === (+) ? ("+", _JS_ADD) : ("*", _JS_MUL)
        code = _js_code(mod, args[1], prec)
        for a in args[2:end]
            code *= " " * op * " " * _js_code(mod, a, prec + 1)
        end
        return _js_rt(code, T; prec)
    elseif f in (+, -) && length(args) == 2 && all(_js_isvector, args)
        x, y = _js_simple!(ir, args[1], "x"), _js_simple!(ir, args[2], "y")
        _js_flush!(ir)
        _js_line!(ir.fn, _js_use!(mod, :_rk_samelen) * "(" * x.code * ", " * y.code * ");")
        return _js_materialize!(ir, _JsBroadcast(f, Any[x, y], Nothing), T)
    elseif f === (-) && length(args) == 1 && _js_isvector(args[1])
        return _js_materialize!(ir, _JsBroadcast(f, Any[args[1]], Nothing), T)
    elseif f === (*) && length(args) == 2 && count(_js_isvector, args) == 1 &&
           count(a -> _js_isnumber(a) || _js_isbool(a), args) == 1
        return _js_materialize!(ir, _JsBroadcast(f, Any[args...], Nothing), T)
    elseif f === (/) && length(args) == 2 && _js_isvector(args[1]) && (_js_isnumber(args[2]) || _js_isbool(args[2]))
        return _js_materialize!(ir, _JsBroadcast(f, Any[args...], Nothing), T)
    elseif f === (-) && nums && length(args) == 2
        return _js_infix(ir, "-", _JS_ADD, args[1], args[2], T)
    elseif f === (-) && nums && length(args) == 1
        return _js_rt("-" * _js_code(mod, args[1], _JS_UNARY + 1), T; prec = _JS_UNARY)
    elseif f in (+, *) && nums && length(args) == 1
        # Julia's `+(x::Number)` and `*(x::Number)` return their operand.
        return args[1]
    elseif f in (&, |, xor) && length(args) == 1 && _js_isint(args[1])
        # So do `&(x::Integer)`, `|(x::Integer)` and `xor(x::Integer)`; a
        # `Bool` operand takes Julia's same method through `_js_bool_call!`.
        return args[1]
    elseif f === (/) && nums && length(args) == 2
        return _js_infix(ir, "/", _JS_MUL, args[1], args[2], T)
    elseif f === inv && nums && length(args) == 1
        return _js_infix(ir, "/", _JS_MUL, _js_static(1.0), args[1], T)
    elseif haskey(_JS_COMPARE, f) && length(args) == 2 && all(a -> _js_isnumber(a), args)
        op = f in (==, !=) && (_js_isbigint(args[1]) || _js_isbigint(args[2])) ?
             (f === (==) ? "==" : "!=") : _JS_COMPARE[f]
        return _js_infix(ir, op, f in (==, !=) ? _JS_EQ : _JS_REL, args[1], args[2], T)
    elseif haskey(_JS_COMPARE, f) && length(args) == 2 && all(_js_isbool, args)
        return _js_infix(ir, _JS_COMPARE[f], f in (==, !=) ? _JS_EQ : _JS_REL, args[1], args[2], T)
    elseif f === (!) && length(args) == 1 && _js_isbool(args[1])
        return _js_not(mod, args[1])
    elseif f in (&, |) && length(args) == 2 && all(_js_isbool, args)
        args = _js_strict!(ir, args)
        return _js_infix(ir, f === (&) ? "&&" : "||", f === (&) ? _JS_AND : _JS_OR, args[1], args[2], Bool)
    elseif f === xor && length(args) == 2 && all(_js_isbool, args)
        return _js_infix(ir, "!==", _JS_EQ, args[1], args[2], Bool)
    elseif f === ifelse && length(args) == 3 && _js_isbool(args[1])
        args = _js_strict!(ir, args)
        return _js_rt(_js_code(mod, args[1], _JS_COND + 1) * " ? " * _js_code(mod, args[2], _JS_COND) *
                      " : " * _js_code(mod, args[3], _JS_COND), T; prec = _JS_COND,
                      bigint = _js_isbigint(args[2]) || _js_isbigint(args[3]))
    elseif f in (min, max) && nums && length(args) >= 2
        return _js_fcall(ir, f === min ? "Math.min" : "Math.max", args, T)
    elseif haskey(_JS_MATH, f) && nums && length(args) == 1
        return _js_fcall(ir, _JS_MATH[f], args, T)
    elseif haskey(_JS_CHECKED, f) && nums && length(args) == 1
        return _js_fcall(ir, _js_use!(mod, _JS_CHECKED[f]), args, T)
    elseif f in (floor, ceil, trunc, round) && length(args) == 2 && args[1] isa _JsVal &&
           args[1].static && args[1].value === Int64 && _js_isfloat(args[2])
        inner = _js_call!(ir, f, Any[args[2]], Float64)
        return _js_fcall(ir, _js_use!(mod, :_rk_int), Any[inner], Int64)
    elseif f === atan && nums && length(args) in (1, 2)
        return _js_fcall(ir, length(args) == 1 ? "Math.atan" : "Math.atan2", args, T)
    elseif f === hypot && nums && length(args) >= 2
        return _js_fcall(ir, "Math.hypot", args, T)
    elseif f === exp2 && nums && length(args) == 1
        return _js_rt("2 ** " * _js_code(mod, args[1], _JS_EXP), T; prec = _JS_EXP)
    elseif f === exp10 && nums && length(args) == 1
        return _js_rt("10 ** " * _js_code(mod, args[1], _JS_EXP), T; prec = _JS_EXP)
    elseif f === isnan && length(args) == 1 && _js_isnumber(args[1])
        return _js_fcall(ir, "Number.isNaN", args, Bool)
    elseif f === isfinite && length(args) == 1 && _js_isnumber(args[1])
        return _js_fcall(ir, "Number.isFinite", args, Bool)
    elseif f === isinf && length(args) == 1 && _js_isnumber(args[1])
        return _js_fcall(ir, _js_use!(mod, :_rk_isinf), args, Bool)
    elseif f in (div, ÷) && length(args) == 2 && all(_js_isint, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_div), args, T)
    elseif f in (rem, %) && length(args) == 2 && all(_js_isint, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_rem), args, T)
    elseif f === rem && length(args) == 2 && args[2] isa _JsVal && args[2].static && args[2].value === Int64 &&
           (_js_isint(args[1]) || _js_isbool(args[1]))
        # `x % Int64`, as Julia's integer arithmetic converts its operands
        return _js_convert(ir, Int64, args[1])
    elseif f === Base.not_sametype && length(args) == 2 && _js_type(args[1]) !== _js_type(args[2])
        # promotion changed an operand's type, so there is no promotion error
        return _js_static(nothing)
    elseif f in (rem, %) && length(args) == 2 && all(_js_isfloat, args)
        return _js_infix(ir, "%", _JS_MUL, args[1], args[2], T)
    elseif f === Base.mod && length(args) == 2 && all(_js_isint, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_mod), args, T)
    elseif f === Base.mod && length(args) == 2 && all(_js_isfloat, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_fmod), args, T)
    elseif f === muladd && nums && length(args) == 3
        return _js_rt(_js_code(mod, args[1], _JS_MUL) * " * " * _js_code(mod, args[2], _JS_MUL + 1) *
                      " + " * _js_code(mod, args[3], _JS_ADD + 1), T; prec = _JS_ADD)
    elseif f === clamp && nums && length(args) == 3
        x = _js_simple!(ir, args[1])
        lo, hi = _js_simple!(ir, args[2]), _js_simple!(ir, args[3])
        return _js_rt(_js_code(mod, x, _JS_REL + 1) * " > " * _js_code(mod, hi, _JS_REL + 1) * " ? " *
                      _js_code(mod, hi, _JS_COND) * " : " * _js_code(mod, x, _JS_REL + 1) * " < " *
                      _js_code(mod, lo, _JS_REL + 1) * " ? " * _js_code(mod, lo, _JS_COND) * " : " *
                      _js_code(mod, x, _JS_COND), T; prec = _JS_COND)
    elseif f === float && length(args) == 1 && (_js_isnumber(args[1]) || _js_isbool(args[1]))
        return _js_convert(ir, Float64, args[1])
    elseif f === identity && length(args) == 1
        return only(args)
    elseif f === real && length(args) == 1 && (_js_isnumber(args[1]) || _js_isbool(args[1]))
        return args[1]
    elseif f === isinteger && length(args) == 1 && _js_isnumber(args[1])
        _js_isint(args[1]) && return _js_static(true)
        return _js_fcall(ir, "Number.isInteger", args, Bool)
    elseif f === copysign && length(args) == 2 && all(_js_isfloat, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_copysign), args, T)
    elseif f === promote && !isempty(args) && all(a -> _js_isnumber(a) || _js_isbool(a) || _js_isirrational(a), args)
        # an irrational constant becomes the number it rounds to, as `convert` makes it
        PT = promote_type(map(_js_type, args)...)
        return _JsTuple(Any[_js_isirrational(a) ? _js_static(convert(PT, a.value)) : _js_convert(ir, PT, a)
                            for a in args], T)
    elseif f === Base.add_sum && length(args) == 2 && all(a -> _js_isnumber(a) || _js_isbool(a), args)
        # The step of `sum(… for i in 1:n; init)` in a kernel's body, whose
        # native source is the loop of that fold (`_kernel_native_fold_loop`).
        return _js_call!(ir, +, args, T)
    elseif f === Base.afoldl && length(args) >= 2 && args[1] isa _JsVal && args[1].static
        # `2 * π * r` is `*(2, π, r)`, whose method folds the operator from the left.
        op, y = args[1].value, args[2]
        for b in args[3:end]
            y = _js_call!(ir, op, Any[y, b], _js_return_type(op, Any[_js_argtype(y), _js_argtype(b)]))
        end
        return y
    elseif f === oftype && length(args) == 2 && _js_isnumber(args[1]) && args[2] isa _JsVal &&
           (_js_isnumber(args[2]) || (args[2].static && args[2].value isa Real))
        # `oftype(x, loghalf)`: an irrational constant becomes the number it rounds to.
        args[2].static && return _js_static(convert(_js_type(args[1]), args[2].value))
        return _js_convert(ir, _js_type(args[1]), args[2])
    elseif f === getindex && length(args) == 2 && (_js_istuple(args[1]) || _js_type(args[1]) <: NamedTuple) &&
           args[2] isa _JsVal && args[2].static && args[2].value isa Int
        # A tuple or a record read at a position known while translating, such as
        # the operation table of an RK derivative rule: a field read.
        return _js_function_call(ir, Core.getfield, args, T)
    elseif f === getindex && length(args) == 2 && _js_type(args[1]) <: NamedTuple && _js_isint(args[2])
        # At a position computed at run time a record is the tuple of its fields.
        S = _js_type(args[1])
        fields = Any[_js_function_call(ir, Core.getfield, Any[args[1], _js_static(k)], fieldtype(S, k)) for k in 1:fieldcount(S)]
        return _js_function_call(ir, getindex, Any[_JsTuple(fields, Tuple{fieldtypes(S)...}), args[2]], T)
    elseif f === getindex && length(args) == 2 && _js_istuple(args[1]) && _js_isint(args[2]) &&
           _js_uniform_tuple(_js_type(args[1]), T)
        # A tuple of values of one type read at a position computed at run time: as an array.
        return _js_fcall(ir, _js_use!(mod, :_rk_at), Any[_js_runtime(mod, args[1]), args[2]], T)
    elseif f === evalpoly && length(args) == 2 && _js_isnumber(args[1]) && _js_istuple(args[2]) &&
           _js_tuple_length(args[2]) > 0 && !(_js_type(args[2]) <: NamedTuple)
        # Horner's rule with `muladd`, as Julia evaluates a polynomial of a real argument.
        x = _js_simple!(ir, args[1], "x")
        n = _js_tuple_length(args[2])
        coefficient(k) = _js_function_call(ir, Core.getfield, Any[args[2], _js_static(k)],
                                           fieldtype(_js_type(args[2]), k))
        acc = coefficient(n)
        for k in (n - 1):-1:1
            c = coefficient(k)
            all(_js_isnumber, (acc, c)) || return nothing
            acc = _js_call!(ir, muladd, Any[x, acc, c], T)
        end
        return acc
    elseif f === map && length(args) == 2 && args[1] isa _JsVal && args[1].static && _js_istuple(args[2]) &&
           !(_js_type(args[2]) <: NamedTuple) && T <: Tuple && isconcretetype(T)
        # `map(float, (a, b, x))`: a tuple of the function's values, element by element.
        S = _js_type(args[2])
        items = Any[_js_call!(ir, args[1].value,
                              Any[_js_function_call(ir, Core.getfield, Any[args[2], _js_static(k)], fieldtype(S, k))],
                              fieldtype(T, k)) for k in 1:_js_tuple_length(args[2])]
        return _JsTuple(items, T)
    elseif f === minmax && length(args) == 2 && nums
        x, y = _js_simple!(ir, args[1], "x"), _js_simple!(ir, args[2], "y")
        lo = _js_runtime(mod, _js_call!(ir, min, Any[x, y], fieldtype(T, 1))).code
        hi = _js_runtime(mod, _js_call!(ir, max, Any[x, y], fieldtype(T, 2))).code
        return _js_rt("[" * lo * ", " * hi * "]", T; pure = false)
    elseif f in (first, last) && length(args) == 1 && _js_istuple(args[1]) && _js_tuple_length(args[1]) > 0
        k = f === first ? 1 : _js_tuple_length(args[1])
        return _js_function_call(ir, Core.getfield, Any[args[1], _js_static(k)], T)
    elseif f in (iseven, isodd) && length(args) == 1 && _js_isint(args[1])
        return _js_rt(_js_code(mod, args[1], _JS_MUL) * " % 2 " * (f === iseven ? "===" : "!==") * " 0",
                      Bool; prec = _JS_EQ)
    elseif f in (iseven, isodd) && length(args) == 1 && _js_isfloat(args[1])
        return _js_fcall(ir, _js_use!(mod, f === iseven ? :_rk_iseven : :_rk_isodd), args, Bool)
    elseif f === Base.indexed_iterate && length(args) in (2, 3) && _js_istuple(args[1]) &&
           args[2] isa _JsVal && args[2].static && args[2].value isa Int
        # Destructuring `(a, b) = t`: the element and the next position.
        item = _js_function_call(ir, Core.getfield, Any[args[1], args[2]], fieldtype(T, 1))
        return _JsTuple(Any[item, _js_static(args[2].value + 1)], T)
    elseif f in (zero, one, oneunit) && length(args) == 1 && (_js_isnumber(args[1]) || _js_isbool(args[1]))
        return _js_static(f(_js_type(args[1])))
    elseif f === convert && length(args) == 2 && args[1] isa _JsVal && args[1].static &&
           (_js_isnumber(args[2]) || _js_isbool(args[2]))
        return _js_convert(ir, args[1].value, args[2])
    elseif f === length && length(args) == 1 &&
           (_js_isanyvector(args[1]) || (_js_istuple(args[1]) && !(_js_type(args[1]) <: NamedTuple)))
        return _js_rt(_js_code(mod, args[1], _JS_ATOM) * ".length", Int64)
    elseif f === length && length(args) == 1 && _js_isrange(args[1])
        r = _js_range!(ir, args[1])
        r.static && return _js_static(length(r.value))
        return _js_rt(r.code * ".stop - " * r.code * ".start + 1", Int64; prec = _JS_ADD)
    elseif f === size && length(args) == 2 && _js_isanyvector(args[1]) && _js_isint(args[2])
        d = args[2]
        d isa _JsVal && d.static && d.value == 1 && return _js_call!(ir, length, Any[args[1]], Int64)
    elseif f === _first_places && length(args) == 1 && _js_isanyvector(args[1])
        return _js_fcall(ir, _js_use!(mod, :_rk_first_places), args, T; pure = false)
    elseif f === isassigned && length(args) == 2 && _js_isanyvector(args[1]) && _js_isint(args[2])
        x = _js_simple!(ir, args[1], "x")
        return _js_rt("(" * x.code * "[" * _js_code(mod, args[2], _JS_ADD) * " - 1] !== undefined)", Bool; prec = _JS_ATOM)
    elseif f === getindex && length(args) == 2 && _js_isanyvector(args[1]) && _js_isint(args[2])
        r = _js_entry!(ir, args[1], args[2], T)
        return _js_isbigint(args[1]) ? _js_rt(r.code, r.T; pure = r.pure, prec = r.prec, bigint = true) : r
    elseif f === getindex && length(args) == 2 && _js_isanyvector(args[1]) && _js_type(args[2]) === Vector{Int64}
        # `x[index]` for a vector of indices: a new vector, every index checked first.
        r = _js_fcall(ir, _js_use!(mod, :_rk_gather), args, T; pure = false)
        return _js_isbigint(args[1]) ? _js_rt(r.code, r.T; pure = false, prec = r.prec, bigint = true) : r
    elseif f === getindex && length(args) == 2 && _js_isanyvector(args[1]) && _js_positions_of_matrix(args[2]) &&
           (_js_ismatrix_type(T) || T === BitMatrix)
        # `x[M]` for a matrix of indices: a new matrix of the shape of `M`.
        _js_isbigint(args[1]) && _js_error(mod, "a vector of 64-bit results from `random_fold` or `random_index` ",
                                           "is read at one position or a vector of them, not at a matrix")
        M = _js_rowlike(args[2]) ? _js_row_matrix(mod, args[2]) : args[2]
        return _js_fcall(ir, _js_use!(mod, :_rk_gather_matrix), Any[args[1], M], T; pure = false)
    elseif f === getindex && length(args) == 2 && _js_number_window(args[1]) &&
           (_js_type(args[2]) === Vector{Int64} || _js_positions_of_matrix(args[2]))
        # A part of a vector or a matrix slice read at several positions: from a copy of it.
        return _js_call!(ir, f, Any[_js_window_copy(ir, args[1]), args[2]], T)
    elseif f in (Base.dotview, Base.maybeview) && length(args) == 3 && _js_ismatrix(args[1]) && any(_js_iscolon, args[2:3])
        # `m[:, j] .= x` stores into this view.
        return _js_call!(ir, view, args, T)
    elseif f === view && length(args) == 2 && _js_isanyvector(args[1]) && _js_isrange(args[2])
        # `@view x[a:b]`, read where it is used (`sum`, `length`, `getindex`).
        x, r = _js_simple!(ir, args[1], "x"), _js_range!(ir, args[2])
        _js_flush!(ir)
        _js_line!(ir.fn, _js_use!(mod, :_rk_window) * "(" * x.code * ", " * _js_range_start(r) * ", " *
                         _js_range_stop(r) * ");")
        return _JsStruct(view, Any[x, r], T)
    elseif f === sum && length(args) == 1 && args[1] isa _JsStruct && args[1].T === view &&
           eltype(_js_type(args[1].fields[1])) <: _JsNumber
        x, r = args[1].fields
        return _js_rt(_js_use!(mod, :_rk_sumrange) * "(" * x.code * ", " * _js_range_start(r) * ", " *
                      _js_range_stop(r) * ")", T)
    elseif f === length && length(args) == 1 && args[1] isa _JsStruct && args[1].T === view
        return _js_call!(ir, length, Any[args[1].fields[2]], Int64)
    elseif f === isempty && length(args) == 1 && _js_vector_view(args[1])
        return _js_call!(ir, isempty, Any[args[1].fields[2]], Bool)
    elseif f === getindex && length(args) == 2 && args[1] isa _JsStruct && args[1].T === view && _js_isint(args[2])
        x, r = args[1].fields
        i = _js_simple!(ir, args[2], "i")
        _js_flush!(ir)
        _js_line!(ir.fn, "if (!(" * i.code * " >= 1 && " * i.code * " <= " * _js_range_length(r) * ")) throw new " *
                         _js_use!(mod, :JuliaError) * "(\"BoundsError\",\"attempt to access \" + " *
                         _js_range_length(r) * " + \"-element view at index [\" + " * i.code * " + \"]\");")
        return _js_rt(x.code * "[" * _js_range_start(r) * " + " * _js_code(mod, i, _JS_ADD + 1) * " - 2]", T;
                      bigint = _js_isbigint(x))
    elseif f === setindex! && length(args) == 3 && _js_isanyvector(args[1]) && _js_isint(args[3])
        _js_isflatvector(args[1]) || _js_type(args[2]) === eltype(_js_type(args[1])) || return nothing
        return _js_fcall(ir, _js_use!(mod, :_rk_set), args, T; pure = false)
    elseif f === sum && length(args) == 1 && _js_type(args[1]) <: _JsNumber
        return only(args)
    elseif f === sum && length(args) == 1 && _js_isvector(args[1]) && eltype(_js_type(args[1])) <: _JsNumber
        return _js_fcall(ir, _js_use!(mod, :_rk_sum), args, T)
    elseif f === sum && length(args) == 1 && _js_isvector(args[1]) && eltype(_js_type(args[1])) === Bool
        # a sum of Booleans is a count
        return _js_rt(_js_use!(mod, :_rk_sum) * "(" * _js_runtime(mod, args[1]).code * ") + 0", T; prec = _JS_ADD)
    elseif f in (maximum, minimum) && length(args) == 1 && _js_isflatvector(args[1])
        # The error Julia throws for an empty collection, as this Julia throws it.
        empty = try
            f(eltype(_js_type(args[1]))[])
        catch e
            e
        end
        return _js_rt(_js_use!(mod, :_rk_extremum) * "(" * (f === maximum ? "Math.max" : "Math.min") *
                      ", " * _js_runtime(mod, args[1]).code * ", () => " *
                      _js_runtime(mod, _js_static(empty)).code * ")", T)
    elseif f === eachindex && length(args) == 1 && _js_isanyvector(args[1])
        return _js_rt(_js_use!(mod, :_rk_range) * "(1, " * _js_code(mod, args[1], _JS_ATOM) * ".length)", T)
    elseif f === axes && length(args) == 2 && _js_isanyvector(args[1]) && args[2] isa _JsVal &&
           args[2].static && args[2].value == 1
        return _js_rt(_js_use!(mod, :_rk_range) * "(1, " * _js_code(mod, args[1], _JS_ATOM) * ".length)", T)
    elseif f === lastindex && length(args) == 1 && _js_isanyvector(args[1])
        return _js_rt(_js_code(mod, args[1], _JS_ATOM) * ".length", Int64)
    elseif f === firstindex && length(args) == 1 && _js_isanyvector(args[1])
        return _js_static(1)
    elseif f in (first, last) && length(args) == 1 && _js_isanyvector(args[1])
        x = _js_simple!(ir, args[1], "x")
        i = f === first ? _js_static(1) : _js_call!(ir, length, Any[x], Int64)
        return _js_call!(ir, getindex, Any[x, i], T)
    elseif f === (:) && length(args) == 2 && all(_js_isint, args)
        return _js_fcall(ir, _js_use!(mod, :_rk_range), args, UnitRange{Int64})
    elseif f === Base._array_for && length(args) == 3 && T isa Type && T <: Vector && eltype(T) <: _JsMatrixElement &&
           (_js_isanyvector(args[2]) || _js_isrange(args[2]))
        # The array that `T[f(k) for k in x]` fills.
        return _js_call!(ir, T, Any[_js_static(undef), _js_call!(ir, length, Any[args[2]], Int64)], T)
    elseif f === (:) && length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value isa Float64 &&
           isinteger(args[1].value) && abs(args[1].value) <= 2.0^53 && args[1].value !== -0.0 && _js_isint(args[2])
        # `0.0:n`, collected below: the integers as floats. From a start that is no integer,
        # Julia's rounding of the entries differs from this.
        start = _js_static(Int64(args[1].value))
        return _JsStruct(StepRangeLen, Any[_js_simple!(ir, _js_call!(ir, f, Any[start, args[2]], UnitRange{Int64}), "r")], T)
    elseif f === collect && length(args) == 1 && args[1] isa _JsStruct && args[1].T === StepRangeLen
        return _js_vector_copy(ir, Vector{Float64}, only(args[1].fields))
    elseif f === (:) && length(args) == 3 && all(_js_isint, args)
        if all(a -> a isa _JsVal && a.static, args)
            r = try
                (:)((a.value for a in args)...)
            catch
                nothing
            end
            r === nothing || return _js_static(r)
        end
        return _js_fcall(ir, _js_use!(mod, :_rk_steprange), args, StepRange{Int64,Int64})
    elseif f === iterate && length(args) in (1, 2) && _js_isanyvector(args[1]) &&
           (length(args) == 1 || _js_isint(args[2]))
        x = _js_simple!(ir, args[1], "x")
        s = length(args) == 1 ? _js_static(1) : _js_simple!(ir, args[2], "s")
        index = _js_runtime(mod, s).code
        return _js_rt(index * " > " * x.code * ".length ? null : [" * _js_use!(mod, :_rk_at) *
                      "(" * x.code * ", " * index * "), " * index * " + 1]", T; prec = _JS_COND)
    elseif f === iterate && length(args) in (1, 2) && _js_isstep(args[1])
        r = _js_range!(ir, args[1], "r")
        if length(args) == 1
            r.static && return _js_static(iterate(r.value))
            return _js_rt("(" * r.code * ".start !== " * r.code * ".stop && (" * r.code * ".step > 0) !== (" *
                          r.code * ".stop > " * r.code * ".start)) ? null : [" * r.code * ".start, " * r.code *
                          ".start]", T; prec = _JS_COND)
        end
        s = _js_simple!(ir, args[2], "s")
        stop, stp = r.static ? (_js_number(last(r.value)), _js_number(step(r.value))) :
            (r.code * ".stop", r.code * ".step")
        return _js_rt(s.code * " === " * stop * " ? null : [" * s.code * " + " * stp * ", " * s.code * " + " * stp *
                      "]", T; prec = _JS_COND)
    elseif f in (first, last, step, length, isempty) && length(args) == 1 && _js_isstep(args[1])
        r = _js_range!(ir, args[1], "r")
        r.static && return _js_static(f(r.value))
        f === first && return _js_rt(r.code * ".start", Int64)
        f === last && return _js_rt(r.code * ".stop", Int64)
        f === step && return _js_rt(r.code * ".step", Int64)
        empty = "(" * r.code * ".start !== " * r.code * ".stop && (" * r.code * ".step > 0) !== (" * r.code *
                ".stop > " * r.code * ".start))"
        f === isempty && return _js_rt(empty, Bool; prec = _JS_ATOM)
        return _js_rt(empty * " ? 0 : (" * r.code * ".stop - " * r.code * ".start) / " * r.code * ".step + 1",
                      Int64; prec = _JS_COND)
    elseif f === iterate && length(args) in (1, 2) && _js_isrange(args[1])
        r = _js_range!(ir, args[1])
        if length(args) == 1
            r.static && return _js_static(iterate(r.value))
            return _js_rt(r.code * ".stop >= " * r.code * ".start ? [" * r.code * ".start, " * r.code *
                          ".start] : null", T; prec = _JS_COND)
        end
        s = _js_simple!(ir, args[2], "s")
        return _js_rt(s.code * " < " * _js_range_stop(r) * " ? [" * s.code * " + 1, " * s.code * " + 1] : null",
                      T; prec = _JS_COND)
    elseif f in (first, last) && length(args) == 1 && _js_isrange(args[1])
        r = args[1]
        r isa _JsVal && r.static && return _js_static(f(r.value))
        return _js_rt(_js_code(mod, r, _JS_ATOM) * (f === first ? ".start" : ".stop"), Int64)
    elseif f === getindex && length(args) == 2 && (_js_isrange(args[1]) || _js_isstep(args[1])) &&
           _js_isint(args[2])
        # `r[i]`: the element at a position, after Julia's bounds check. A
        # range and a position both known while translating give the number.
        r, i = args[1], args[2]
        if r isa _JsVal && r.static && i isa _JsVal && i.static
            element = try
                _js_static(r.value[i.value])
            catch
                nothing
            end
            element === nothing || return element
        end
        type = _js_static(string(_js_type(r)))
        _js_isstep(r) && return _js_fcall(ir, _js_use!(mod, :_rk_steprange_at), Any[r, i, type], Int64)
        r = _js_range!(ir, r)
        return _js_rt(_js_use!(mod, :_rk_range_at) * "(" * _js_range_start(r) * ", " * _js_range_stop(r) * ", " *
                      _js_runtime(mod, i).code * ", " * _js_runtime(mod, type).code * ")", Int64)
    elseif f === lastindex && length(args) == 1 && (_js_isrange(args[1]) || _js_isstep(args[1]))
        # `r[end]`: a range's last position is its length.
        return _js_call!(ir, length, Any[args[1]], Int64)
    elseif f === Base.Broadcast.broadcasted || f === _native_broadcasted
        return _js_broadcasted(ir, f, args, T)
    elseif f === Core.kwcall && length(args) >= 3 && args[2] isa _JsVal && args[2].static &&
           args[2].value === Base.broadcasted_kwsyntax && isconcretetype(_js_type(args[1]))
        return _js_broadcasted_with_keywords(ir, args, T)
    elseif (f === Base.broadcast_preserving_zero_d ||
            VERSION >= v"1.14-" && f === Base._broadcast_preserving_zero_d) && length(args) >= 2
        # Julia's method for a number and an array, `π * v`, `A * π` or `v / ℯ`,
        # is this broadcast; JavaScript has no zero-dimensional arrays to preserve.
        # From 1.14 on `_broadcast_preserving_zero_d` maps over the entries of an `Array`.
        return _js_call!(ir, Base.Broadcast.materialize, Any[_js_broadcasted(ir, f, args, Nothing)], T)
    elseif (f === Base.Broadcast.materialize || f === _native_broadcast_materialize) &&
           length(args) == 1 && args[1] isa _JsBroadcast
        return _js_materialize!(ir, args[1], T)
    elseif f === Base.Broadcast.materialize! && length(args) == 2 && args[2] isa _JsVal && args[2].static &&
           args[2].value isa Base.Broadcast.Broadcasted
        # `x .= 2`: a broadcast known while translating.
        return _js_call!(ir, f, Any[args[1], _js_bcvalues(mod, args[2])], T)
    elseif f === Base.Broadcast.materialize! && length(args) == 2 && args[2] isa _JsBroadcast &&
           (_js_isvector(args[1]) || _js_isslice(args[1]))
        _js_flush!(ir)
        return _js_materialize!(ir, args[2], T; dest = _js_simple!(ir, args[1], "dest"))
    elseif f in (zeros, ones) && length(args) in (1, 2) && _js_isint(args[end]) &&
           (length(args) == 1 || (args[1] isa _JsVal && args[1].static && args[1].value in (Float64, Int64, Bool)))
        entry = T === Vector{Bool} ? string(f === ones) : f === zeros ? "0" : "1"
        return _js_rt("new Array(" * _js_runtime(mod, args[end]).code * ").fill(" * entry * ")", T; pure = false)
    elseif f === fill && length(args) == 2 && _js_isnumber(args[1]) && _js_isint(args[2])
        return _js_rt("new Array(" * _js_runtime(mod, args[2]).code * ").fill(" *
                      _js_runtime(mod, args[1]).code * ")", T; pure = false, bigint = _js_isbigint(args[1]))
    elseif f === copy && length(args) == 1 && _js_isanyvector(args[1])
        return _js_rt(_js_code(mod, args[1], _JS_ATOM) * ".slice()", T; pure = false, bigint = _js_isbigint(args[1]))
    elseif f === collect && length(args) == 1 && args[1] isa _JsStruct && args[1].T === Base.Generator
        g = args[1]
        return _js_materialize!(ir, _JsBroadcast(g.fields[1] isa _JsVal ? g.fields[1].value : g.fields[1],
                                                 Any[g.fields[2]], Nothing), T)
    elseif f === collect && length(args) == 1 && args[1] isa _JsVal && args[1].static &&
           args[1].value isa Base.Generator && _js_isrange(_js_static(args[1].value.iter))
        # `[f(k) for k in 1:5]` with nothing captured: a generator known while translating
        g = args[1].value
        return _js_materialize!(ir, _JsBroadcast(g.f, Any[_js_static(g.iter)], Nothing), T)
    elseif f === map && length(args) == 2 && (_js_isanyvector(args[2]) || _js_isrange(args[2]))
        return _js_materialize!(ir, _JsBroadcast(args[1] isa _JsVal ? args[1].value : args[1],
                                                 Any[args[2]], Nothing), T)
    elseif f === push! && length(args) == 2 && _js_isanyvector(args[1]) &&
           (_js_isflatvector(args[1]) ? _js_isnumber(args[2]) : _js_type(args[2]) === eltype(_js_type(args[1])))
        x = _js_simple!(ir, args[1], "x")
        _js_flush!(ir)
        _js_line!(ir.fn, x.code * ".push(" * _js_runtime(mod, args[2]).code * ");")
        return x
    elseif f === split && length(args) == 2 && _js_istext(args[1]) && args[2] isa _JsVal && args[2].static &&
           args[2].value isa Union{String,Char} && args[2].value != ""
        return _js_rt(_js_code(mod, args[1], _JS_ATOM) * ".split(" * _js_string_literal(string(args[2].value)) * ")", T; pure = false)
    elseif f === strip && length(args) == 1 && _js_istext(args[1])
        return _js_rt(_js_code(mod, args[1], _JS_ATOM) * ".trim()", T)
    elseif f === isempty && length(args) == 1 && _js_istext(args[1])
        return _js_infix(ir, "===", _JS_EQ, args[1], _js_static(""), Bool)
    elseif f in (occursin, startswith) && length(args) == 2 && all(_js_istext, args)
        text, part = f === occursin ? (args[2], args[1]) : args
        return _js_rt(_js_code(mod, text, _JS_ATOM) * (f === occursin ? ".includes(" : ".startsWith(") *
                      _js_runtime(mod, part).code * ")", Bool)
    elseif f in (parse, tryparse) && length(args) == 2 && args[1] isa _JsVal && args[1].static &&
           args[1].value === Float64 && _js_istext(args[2])
        return _js_fcall(ir, _js_use!(mod, f === parse ? :_rk_parse : :_rk_tryparse), Any[args[2]], T)
    elseif f === Core.kwcall && length(args) == 3 && args[2] isa _JsVal && args[2].static && args[2].value === round &&
           _js_type(args[1]) <: Union{NamedTuple{(:digits,),Tuple{Int64}},NamedTuple{(:sigdigits,),Tuple{Int64}}} &&
           _js_isnumber(args[3])
        k = only(fieldnames(_js_type(args[1])))
        n = _js_function_call(ir, Core.getfield, Any[args[1], _js_static(k)], Int64)
        return _js_fcall(ir, _js_use!(mod, Symbol(:_rk_round_, k)), Any[args[3], n], T)
    elseif f === throw && length(args) == 1
        return _js_rt("throw " * _js_runtime(mod, args[1]).code, Union{}; pure = false)
    elseif f === error && all(a -> a isa _JsVal, args)
        push!(mod.runtime, :JuliaError)
        parts = join((_js_runtime(mod, a).code for a in args), " + ")
        return _js_rt("throw new JuliaError(\"ErrorException\", " *
                      (isempty(args) ? "\"\"" : "\"\" + " * parts) * ")", Union{}; pure = false)
    elseif f in (vcat, _native_vcat) && _js_isvector_type(T) &&
           !isempty(args) && all(a -> _js_type(a) === eltype(T) || _js_same_vector(_js_type(a), T), args)
        # a vector concatenated from vectors and numbers of its element type: a new array
        items = (_js_type(a) === eltype(T) ? _js_runtime(mod, a).code : "..." * _js_code(mod, a, _JS_UNARY) for a in args)
        return _js_rt("[" * join(items, ", ") * "]", T; pure = false, bigint = any(_js_isbigint, args))
    elseif f in (vcat, _native_vcat) && T isa Type && T <: Vector && eltype(T) <: _JsNumber &&
           !isempty(args) && all(a -> _js_isflatvector(a) || _js_isnumber(a) || _js_isbool(a), args)
        # Element types that differ (the arms of a split plate, one of them an
        # integer literal) are converted to the result's, as Julia promotes them.
        parts = Any[_js_type(a) in (T, eltype(T)) ? a :
                    _js_isflatvector(a) ? _js_vector_copy(ir, T, a) : _js_convert(ir, eltype(T), a) for a in args]
        return _js_call!(ir, f, parts, T)
    elseif f === (*) && length(args) >= 2 && all(a -> a isa _JsVal && _js_type(a) <: AbstractString, args)
        # string concatenation, as an error message builds it
        return _js_rt(join((_js_code(mod, a, _JS_ADD + 1) for a in args), " + "), String; prec = _JS_ADD)
    elseif f === findfirst && length(args) == 2 && args[1] isa _JsVal && args[1].static && _js_istuple(args[2]) &&
           !(_js_type(args[2]) <: NamedTuple) && T == Union{Nothing,Int64}
        # The first position of a tuple whose element satisfies a predicate known
        # while translating (`findfirst(<(1e-3), ts)`), or `null` for `nothing`.
        pred = args[1].value
        S = _js_type(args[2])
        _js_flush!(ir)
        args = Any[args[1], _js_settle!(ir, args[2], "e")]
        test(v) = pred isa Base.Fix2 ? _js_call!(ir, pred.f, Any[v, _js_static(pred.x)], Bool) :
                  pred isa Base.Fix1 ? _js_call!(ir, pred.f, Any[_js_static(pred.x), v], Bool) :
                  _js_call!(ir, pred, Any[v], Bool)
        code = "null"
        for k in _js_tuple_length(args[2]):-1:1
            v = _js_simple!(ir, _js_function_call(ir, Core.getfield, Any[args[2], _js_static(k)], fieldtype(S, k)), "e")
            c = test(v)
            _js_isbool(c) || return nothing
            code = _js_code(mod, c, _JS_COND + 1) * " ? " * string(k) * " : " * code
        end
        return _js_rt("(" * code * ")", T)
    elseif f === something && length(args) == 2 && Nothing <: _js_type(args[1]) && _js_isnumber(args[2]) &&
           T === _js_type(args[2])
        args = _js_strict!(ir, args)
        return _js_rt(_js_code(mod, args[1], _JS_OR + 1) * " ?? " * _js_code(mod, args[2], _JS_OR + 1), T;
                      prec = _JS_OR, bigint = _js_isbigint(args[1]) || _js_isbigint(args[2]))
    elseif f === iszero && length(args) == 1 && _js_isnumber(args[1])
        op = _js_isbigint(args[1]) ? " == 0" : " === 0"
        return _js_rt(_js_code(mod, args[1], _JS_EQ + 1) * op, Bool; prec = _JS_EQ)
    elseif f in (cumprod, cumsum) && length(args) == 1 &&
           ((T == _js_type(args[1]) &&
             ((_js_istuple(args[1]) && _js_number_tuple(T, eltype(T))) ||
              (_js_isflatvector(args[1]) && eltype(T) <: _JsNumber))) ||
            (_js_vector_view(args[1]) && T === Vector{eltype(_js_type(args[1]))} && eltype(T) <: _JsNumber))
        # Running products or sums preserve the first value, including -0.0.
        helper = _js_use!(mod, f === cumprod ? :_rk_cumprod : :_rk_cumsum)
        if _js_vector_view(args[1])
            x, r = args[1].fields
            start = "(" * _js_range_start(r) * " - 1)"
            return _js_rt(helper * "(" * _js_runtime(mod, x).code * ", " * start *
                          ", " * start * " + " * _js_range_length(r) * ")", T; pure = false)
        end
        return _js_rt(helper * "(" * _js_runtime(mod, args[1]).code * ")", T)
    elseif f === ntuple && length(args) == 2 && args[2] isa _JsVal && args[2].static && args[2].value isa Val &&
           T <: Tuple && isconcretetype(T)
        # `ntuple(k -> c[k] * x, Val(21))`: the function at each position, a
        # tuple known in length while translating.
        n = typeof(args[2].value).parameters[1]
        n isa Int && n == fieldcount(T) || return nothing
        items = String[]
        for k in 1:n
            if args[1] isa _JsStruct
                _js_flush!(ir)
                push!(items, _js_runtime(mod, first(_js_inline!(ir.fn, args[1], Any[_js_static(k)], "e"))).code)
            else
                args[1] isa _JsVal && args[1].static || return nothing
                push!(items, _js_runtime(mod, _js_call!(ir, args[1].value, Any[_js_static(k)], fieldtype(T, k))).code)
            end
        end
        # An array, computed here: its elements are locals of this block.
        return _js_rt("[" * join(items, ", ") * "]", T; pure = false)
    elseif f === string && all(a -> a isa _JsVal, args)
        # JavaScript numbers erase the distinction between Int64 and Float64.
        # Select the float formatter while the Julia argument type is known.
        pieces = ["\"\""]
        for a in args
            code = _js_isfloat(a) ? _js_use!(mod, :_rk_float_string) * "(" * _js_runtime(mod, a).code * ")" :
                   _js_code(mod, a, _JS_ADD + 1)
            push!(pieces, code)
        end
        return _js_rt(join(pieces, " + "), String;
                      prec = _JS_ADD)
    elseif (f === _native_exp || f === _native_scalar_exp) && length(args) == 1 &&
            _js_isnumber(args[1])
        return _js_call!(ir, exp, Any[args[1]], T)
    elseif f === _native_mul && all(a -> _js_isnumber(a), args)
        return _js_call!(ir, *, Any[args...], T)
    elseif haskey(_JS_WRAPPING, f) && all(_js_isint, args)
        return _js_call!(ir, _JS_WRAPPING[f], Any[args...], T)
    elseif f === _runtime_check && length(args) == 2 && _js_isbool(args[1])
        e = _js_runtime(mod, args[2]).code
        c = _js_code(mod, args[1], _JS_UNARY + 1)
        _js_flush!(ir)
        _js_line!(ir.fn, "if (!" * c * ") throw " * e * ";")
        return _js_static(nothing)
    end
    nothing
end

# Julia 1.14 names integer arithmetic that wraps around `+%`, `-%` and `*%`, and its
# `+` and `-` of `Bool`s call them. `+`, `-` and `*` of integers do the same.
const _JS_WRAPPING = IdDict{Any,Any}(getfield(Base, name) => op
    for (name, op) in ((Symbol("+%"), +), (Symbol("-%"), -), (Symbol("*%"), *)) if isdefined(Base, name))

# Core builtins and intrinsics
const _JS_INTRINSIC_INFIX = Dict{Any,Tuple{String,Int}}(
    Core.Intrinsics.add_float => ("+", _JS_ADD), Core.Intrinsics.sub_float => ("-", _JS_ADD),
    Core.Intrinsics.mul_float => ("*", _JS_MUL), Core.Intrinsics.div_float => ("/", _JS_MUL),
    Core.Intrinsics.add_int => ("+", _JS_ADD), Core.Intrinsics.sub_int => ("-", _JS_ADD),
    Core.Intrinsics.lt_float => ("<", _JS_REL), Core.Intrinsics.le_float => ("<=", _JS_REL),
    Core.Intrinsics.eq_float => ("===", _JS_EQ), Core.Intrinsics.ne_float => ("!==", _JS_EQ),
    Core.Intrinsics.slt_int => ("<", _JS_REL), Core.Intrinsics.sle_int => ("<=", _JS_REL))
function _js_function_call(ir::_JsIR, f::Core.IntrinsicFunction, args, T)
    if f === Core.Intrinsics.not_int && length(args) == 1 && _js_isbool(args[1])
        return _js_not(ir.fn.mod, args[1])
    elseif f === Core.Intrinsics.neg_float && length(args) == 1 && _js_isfloat(args[1])
        return _js_rt("-" * _js_code(ir.fn.mod, args[1], _JS_UNARY + 1), Float64; prec = _JS_UNARY)
    elseif haskey(_JS_INTRINSIC_INFIX, f) && length(args) == 2 && all(_js_isnumber, args) &&
           (endswith(string(f), "_float") ? all(_js_isfloat, args) : all(_js_isint, args))
        op, prec = _JS_INTRINSIC_INFIX[f]
        return _js_infix(ir, op, prec, args[1], args[2], T)
    end
    nothing
end
# Whether a method exists for a signature known while translating, as RK's
# guarded native calls ask (`src/core.jl`): native inference folds it to a
# constant, and here it is answered in the world that translates.
function _js_function_call(ir::_JsIR, f::typeof(Core._hasmethod), args, T)
    length(args) == 1 && args[1] isa _JsVal && args[1].static || return nothing
    _js_static(Core._hasmethod(args[1].value))
end

function _js_function_call(ir::_JsIR, f::Core.Builtin, args, T)
    mod = ir.fn.mod
    if f === Core.getfield || f === getfield
        x, k = args[1], args[2]
        k isa _JsVal && k.static || _js_error(mod, "a field read with a runtime field index")
        key = k.value
        if x isa _JsTuple
            idx = key isa Symbol ? findfirst(==(key), fieldnames(x.T)) : key
            count(a -> _js_raises(mod, a), x.items) > 1 && (_js_flush!(ir); x = _js_settle!(ir, x, "t"))
            return x.items[idx]
        elseif x isa _JsStruct && x.T isa DataType
            idx = key isa Symbol ? findfirst(==(key), fieldnames(x.T)) : key
            return x.fields[idx]
        elseif x isa _JsVal && x.T <: _JsCounter
            return _js_rt(x.code, Int64; prec = x.prec, ref = x.ref)
        elseif x isa _JsVal && x.static
            return _js_static(getfield(x.value, key))
        elseif x isa _JsVal && x.T <: Tuple
            return _js_rt(_js_code(mod, x, _JS_ATOM) * "[" * string(key - 1) * "]", T)
        elseif x isa _JsVal && x.T <: NamedTuple
            name = key isa Symbol ? key : fieldnames(x.T)[key]
            return _js_rt(_js_code(mod, x, _JS_ATOM) * "." * _js_identifier(name), T)
        elseif x isa _JsVal && _js_record_type(x.T)
            name = key isa Symbol ? key : fieldnames(x.T)[key]
            return _js_rt(_js_code(mod, x, _JS_ATOM) * "[" * _js_string_literal(name) * "]", fieldtype(x.T, name))
        elseif x isa _JsVal && x.T <: Union{Nothing,Tuple}
            return _js_rt(_js_code(mod, x, _JS_ATOM) * "[" * string(key - 1) * "]", T)
        end
        _js_error(mod, "reading the field `", key, "` of a `", _js_type(x), "` has no JavaScript translation")
    elseif f === Core.tuple || f === tuple
        return _JsTuple(Any[args...], T)
    elseif f === (===)
        a, b = args
        if a isa _JsVal && a.static && b isa _JsVal && b.static
            return _js_static(a.value === b.value)
        end
        (a isa _JsVal && a.static && a.value === nothing) && ((a, b) = (b, a))
        if b isa _JsVal && b.static && b.value === nothing
            a isa _JsVal && a.T <: _JsCounter &&
                return _js_rt(_js_code(mod, a, _JS_ADD) * " > " * string(only(a.T.parameters)), Bool; prec = _JS_EQ)
            return _js_rt(_js_code(mod, a, _JS_EQ) * " === null", Bool; prec = _JS_EQ)
        end
        all(_js_isfloat, args) && return _js_fcall(ir, _js_use!(mod, :_rk_egal), args, Bool)
        all(a -> _js_isint(a) || _js_isbool(a), args) &&
            return _js_infix(ir, (_js_isbigint(a) || _js_isbigint(b)) ? "==" : "===", _JS_EQ, a, b, Bool)
        all(a -> _js_type(a) <: Array && (_js_isvector(a) || _js_ismatrix(a)), args) &&
            return _js_infix(ir, "===", _JS_EQ, a, b, Bool)
    elseif f === Core.ifelse
        return _js_function_call(ir, ifelse, args, T)
    elseif f === Core.typeassert
        return args[1]
    elseif f === isa
        x, t = args
        t isa _JsVal && t.static || _js_error(mod, "`isa` with a runtime type")
        S = _js_type(x)
        S <: t.value && return _js_static(true)
        typeintersect(S, t.value) === Union{} && return _js_static(false)
        if S isa Union && Nothing <: S
            t.value === Nothing && return _js_rt(_js_code(mod, x, _JS_EQ) * " === null", Bool; prec = _JS_EQ)
            return _js_rt(_js_code(mod, x, _JS_EQ) * " !== null", Bool; prec = _JS_EQ)
        end
    elseif f === Core.throw
        return _js_rt("throw " * _js_runtime(mod, args[1]).code, Union{}; pure = false)
    elseif f === Core._apply_iterate && length(args) >= 2 && args[1] isa _JsVal && args[1].static &&
           args[1].value === iterate && args[2] isa _JsVal && args[2].static &&
           all(a -> a isa _JsTuple || (a isa _JsVal && a.static && a.value isa Tuple) ||
                    (a isa _JsVal && !a.static && a.T <: Tuple && !(a.T <: NamedTuple) && isconcretetype(a.T)), args[3:end])
        items = Any[]
        for a in args[3:end]
            if a isa _JsTuple
                append!(items, a.items)
            elseif a.static
                append!(items, (_js_static(x) for x in a.value))
            else
                # a tuple computed at run time: its elements, read from one name
                t = _js_simple!(ir, a, "t")
                append!(items, (_js_rt(t.code * "[" * string(k - 1) * "]", fieldtype(a.T, k); ref = true)
                                for k in 1:fieldcount(a.T)))
            end
        end
        return _js_call!(ir, args[2].value, items, T)
    elseif f === Core.apply_type && all(a -> a isa _JsVal && a.static, args)
        return _js_static(Core.apply_type((a.value for a in args)...))
    end
    nothing
end

function _js_convert(ir, T, v)
    S = _js_type(v)
    S === T && return v
    if S === Bool && T in (Float64, Int64)
        # `0` or `1`, as `Int(x)` and `Float64(x)` give it
        v isa _JsVal && v.static && return _js_static(T(v.value))
        return _js_rt(_js_code(ir.fn.mod, v, _JS_COND + 1) * " ? 1 : 0", T; prec = _JS_COND)
    end
    T === Float64 && S === Int64 && v isa _JsVal && v.static && return _js_static(Float64(v.value))
    T === Float64 && S <: _JsNumber && return _js_isbigint(v) ?
        _js_rt("Number(" * _js_runtime(ir.fn.mod, v).code * ")", Float64) :
        _js_rt(v.code, Float64; prec = v.prec, ref = v.ref, pure = v.pure)
    T === Int64 && S === Float64 && return _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_int), Any[v], Int64)
    _js_iscomplex_type(T) && (S <: Union{_JsNumber,Bool} || S <: Complex) &&
        return _js_complex_construct(ir, T, Any[v], T)
    if T === Bool && S <: _JsNumber
        # Julia accepts exactly zero and one, rather than JavaScript truthiness.
        _js_flush!(ir)
        x = _js_simple!(ir, v, "x")
        _js_use!(ir.fn.mod, :JuliaError)
        shown = S === Float64 ? _js_use!(ir.fn.mod, :_rk_float_string) * "(" * x.code * ")" : x.code
        _js_line!(ir.fn, "if (" * x.code * " !== 0 && " * x.code *
                  " !== 1) throw new JuliaError(\"InexactError\", \"Bool(\" + " * shown * " + \")\");")
        return _js_rt(x.code * " === 1", Bool; prec = _JS_EQ)
    end
    _js_error(ir.fn.mod, "converting a `", S, "` to `", T, "` has no JavaScript translation")
end

# Number constructors (`Float64(x)`, `Int(x)`) are calls of the type.
function _js_function_call(ir::_JsIR, f::Type, args, T)
    if f === LazyString && all(a -> a isa _JsVal, args)
        # An exception message built lazily: a string, as `string` builds one.
        return _js_rt("\"\" + " * join((_js_code(ir.fn.mod, a, _JS_ADD + 1) for a in args), " + "), LazyString;
                      prec = _JS_ADD)
    end
    if f in (Float64, Int64) && length(args) == 1 && (_js_isnumber(args[1]) || _js_isbool(args[1]))
        return _js_convert(ir, f, args[1])
    elseif f in (Float64, Float32) && length(args) in (1, 2) && _js_isirrational(args[1]) &&
           (length(args) == 1 || (args[2] isa _JsVal && args[2].static && args[2].value isa RoundingMode))
        # An irrational constant rounded to a float (`Float64(x, RoundUp)` in
        # Julia's comparisons with it): the same float for every input.
        return _js_static(f((a.value for a in args)...))
    elseif f === Base.OneTo && length(args) == 1 && _js_isint(args[1])
        return _js_rt(_js_use!(ir.fn.mod, :_rk_range) * "(1, " * _js_runtime(ir.fn.mod, args[1]).code * ")", T)
    elseif f === LinearIndices && length(args) == 1 && _js_isanyvector(args[1])
        return _js_call!(ir, eachindex, args, Base.OneTo{Int64})
    elseif f === Base.Generator && length(args) == 2 && (_js_isanyvector(args[2]) || _js_isrange(args[2]))
        return _JsStruct(f, Any[args...], T)
    elseif f <: Vector && eltype(f) <: _JsMatrixElement && length(args) == 1
        return _js_vector_copy(ir, f, args[1])
    elseif f <: Vector && _js_isvector_type(f) && length(args) == 2 && args[1] isa _JsVal &&
           args[1].static && args[1].value === undef && _js_isint(args[2])
        # `Vector{T}(undef, n)`: the values are unspecified, as in Julia.
        n = _js_simple!(ir, args[2], "n")
        _js_flush!(ir)
        _js_use!(ir.fn.mod, :JuliaError)
        _js_line!(ir.fn, "if (" * n.code * " < 0) throw new JuliaError(\"ArgumentError\", \"invalid Array dimensions\");")
        return _js_rt("new Array(" * n.code * ")" *
                      (eltype(f) <: _JsMatrixElement ? ".fill(" * (eltype(f) === Bool ? "false" : "0") * ")" : ""),
                      f; pure = false)
    elseif f in (Matrix{Float64}, Matrix{Int64}, Matrix{Bool}) && length(args) == 3 && args[1] isa _JsVal &&
           args[1].static && args[1].value === undef && _js_isint(args[2]) && _js_isint(args[3])
        # `Matrix{T}(undef, m, n)`: a row-array matrix whose values are unspecified, as in Julia.
        return _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_mfill),
                         Any[_js_static(f === Matrix{Bool} ? false : 0), args[2], args[3]], f; pure = false)
    elseif f === NamedTuple && length(args) == 1 && args[1] isa _JsStruct && args[1].T === pairs
        # NamedTuple(kwargs) recovers the original names and runtime values.
        return only(args[1].fields)
    elseif f <: NamedTuple && length(args) <= 1 && T isa DataType && T <: NamedTuple && isconcretetype(T)
        # `(; a, b)` and the keywords of `f(x; a, b)`: `NamedTuple{names}(tuple)`.
        items = isempty(args) ? Any[] : _js_tuple_items(ir, args[1])
        (items === nothing || length(items) != fieldcount(T)) && return nothing
        for (k, v) in pairs(items)
            S = fieldtype(T, k)
            _js_type(v) === S && continue
            v isa _JsVal || return nothing
            items[k] = v.static ? _js_static(convert(S, v.value)) : _js_convert(ir, S, v)
        end
        return _JsTuple(items, T)
    end
    nothing
end

# The elements of a tuple value, or `nothing` for a value that is not a tuple.
function _js_tuple_items(ir::_JsIR, x)
    _js_type(x) <: Tuple || return nothing
    x isa _JsTuple && return copy(x.items)
    x isa _JsVal || return nothing
    x.static && return Any[_js_static(e) for e in x.value]
    fieldcount(x.T) == 0 && return Any[]
    t = _js_simple!(ir, x, "t")
    Any[_js_rt(t.code * "[" * string(k - 1) * "]", fieldtype(x.T, k)) for k in 1:fieldcount(x.T)]
end

# --- the module -----------------------------------------------------------------------------------------

function _js_input_check(mod::_JsModule, name, T)
    if T === Float64
        "_rk_number(" * _js_string_literal(name) * ", " * name * ", false);", :_rk_number
    elseif T === Int64
        "_rk_number(" * _js_string_literal(name) * ", " * name * ", true);", :_rk_number
    elseif T === Bool
        "_rk_boolean(" * _js_string_literal(name) * ", " * name * ");", :_rk_boolean
    elseif T === String
        "_rk_text(" * _js_string_literal(name) * ", " * name * ");", :_rk_text
    elseif _js_iscomplex_type(T)
        "_rk_complex(" * _js_string_literal(name) * ", " * name * ");", :_rk_complex
    elseif T === Vector{ComplexF64}
        "_rk_vector(" * _js_string_literal(name) * ", " * name * ", \"complex\");", :_rk_vector
    elseif _js_isvector_type(T)
        E, depth = eltype(T), 1
        while _js_isvector_type(E)
            E, depth = eltype(E), depth + 1
        end
        el = E === Bool ? "boolean" : "number"
        "_rk_vector(" * _js_string_literal(name) * ", " * name * ", \"" * el * "\"" *
            (depth > 1 ? ", " * string(E === Int64) * ", " * string(depth) : E === Int64 ? ", true" : "") * ");", :_rk_vector
    else
        throw(JSEmissionError("the input `$name` has type `$T`; JavaScript inputs are Float64, Int64, Bool, String, ComplexF64, nested vectors of the first three or a Vector{ComplexF64}"))
    end
end

_js_noop() = nothing

# The returned value of a WANT: a value, an array for a tuple of names, an
# object for a named tuple (nested as given).
_js_shape(w::Symbol, out) = out[w]
_js_shape(w::Tuple, out) = "[" * join((_js_shape(x, out) for x in w), ", ") * "]"
function _js_shape(w::NamedTuple, out)
    fields = [(k === v && _js_identifier(k) == out[v] ? out[v] :
               (_js_identifier(k) == string(k) ? string(k) : _js_string_literal(k)) * ": " * _js_shape(v, out))
              for (k, v) in pairs(w)]
    "{ " * join(fields, ", ") * " }"
end

# The kernel function of a plan. An exported one checks its inputs; an inner
# one (a prepared kernel a recipe calls) is called with translated values.
function _js_plan_function!(mod::_JsModule, fname::String, p::Plan, argtypes, shape;
                            exported::Bool = true, arg_bigints = falses(length(argtypes)))
    fn = _JsFn(mod, length(argtypes))
    push!(mod.scopes, fn.taken)
    values = Dict{ValueId,Any}()
    params = String[]
    int_checks = Tuple{Int,Int,String}[]
    for (idx, (v, T)) in enumerate(zip(p.have, argtypes))
        name = _js_local!(fn, v.name)
        push!(params, name)
        if exported
            if T === Int64
                _js_line!(fn, "")
                push!(int_checks, (idx, length(fn.lines), name))
            else
                check, helper = _js_input_check(mod, name, T)
                push!(mod.runtime, helper)
                _js_line!(fn, check)
            end
        end
        values[canon_id(p.graph, v.id)] = _js_rt(name, T; ref = true,
            bigint = idx <= length(arg_bigints) && arg_bigints[idx],
            param = T === Int64 ? idx : 0)
    end
    wants = _js_plan_body!(fn, p, values)
    for (idx, line_idx, name) in int_checks
        if fn.key_params[idx] && !fn.nonkey_params[idx]
            push!(mod.runtime, :_rk_key)
            fn.lines[line_idx] = "  _rk_key(" * _js_string_literal(name) * ", " * name * ");"
        else
            push!(mod.runtime, :_rk_number)
            fn.lines[line_idx] = "  _rk_number(" * _js_string_literal(name) * ", " * name * ", true);"
        end
    end
    out_types = if wants === nothing
        fill(Union{}, length(p.want))
    else
        outputs = exported ? [_js_export_value!(fn, w) for w in wants] : wants
        out = Dict(v.name => _js_runtime(mod, w).code for (v, w) in zip(p.want, outputs))
        _js_line!(fn, "return " * _js_shape(shape, out) * ";")
        Any[_js_value_type(w) for w in wants]
    end
    ret_bigint = wants !== nothing && any(_js_isbigint, wants)
    p_key_params = BitVector(fn.key_params[idx] && !fn.nonkey_params[idx] for idx in eachindex(argtypes))
    mod.helper_meta[fname] = (ret_bigint, p_key_params)
    pop!(mod.scopes)
    _js_finish!(fn)
    code = (exported ? "export function " : "function ") * fname * "(" * join(params, ", ") * ") {\n" *
           join(fn.lines, "\n") * "\n}"
    code, out_types
end

# The WANT's shape as a JavaScript literal (`RETURNS`): a name, an array of
# shapes for a tuple, an object of shapes for a named tuple.
_js_returns(w::Symbol) = _js_string_literal(w)
_js_returns(w::Tuple) = "[" * join(map(_js_returns, w), ", ") * "]"
_js_returns(w::NamedTuple) =
    "{ " * join((_js_string_literal(k) * ": " * _js_returns(v) for (k, v) in pairs(w)), ", ") * " }"

# A plate is already an array in emitted JavaScript. Lower an admitted
# additive fold through the same whole-array sum and original element count.
function _js_plate_fold!(ir, p, r, inputs)
    length(inputs) == 1 || return nothing
    x = only(inputs)
    _js_isflatvector(x) || _js_matlike(x) || return nothing
    T = eltype(_js_type(x))
    fold = _plate_array_fold(p, r, T)
    fold === nothing && return nothing
    S = typeof(Base.reduce_empty(Base.add_sum, T))
    total = _js_call!(ir, sum, inputs, S)
    fold === :sum && return total, S
    n = _js_call!(ir, length, inputs, Int)
    _js_call!(ir, /, Any[total, n], Float64), Float64
end

# A named call (or a throw) still needs to run. An inlined call that
# returned a reference or a static value has already emitted its statements.
function _js_effect!(fn::_JsFn, v)
    v isa _JsVal && !v.static && !v.ref && _js_line!(fn, v.code * ";")
end

# The shared work a plate's cell computes in the first cell alone
# (`_source_first_cell_values`): its values, the test for that cell, and the
# locals ahead of the loop that hold them.
struct _JsFirstCell
    values::Set{ValueId}
    test::String
    held::Vector{String}
    closed::Base.RefValue{Int}
end

# Remove the guard whose `if` is line `at`: the work under it has no value that
# a local can hold (a number known while translating, a tuple, or none).
function _js_unguard!(fn::_JsFn, at::Int)
    deleteat!(fn.lines, at)
    fn.indent -= 1
    for k in at:length(fn.lines)
        fn.lines[k] = replace(fn.lines[k], r"^  "m => "")
    end
end

# A recipe's operation through the stable rewrites, read with the definitions
# of its inputs as every source target reads them (`_stable_producer`), and the
# values it takes: `log(v)` of `v = exp(u)` is `u`.
struct _JsStableScope
    values::Dict{ValueId,Any}
end
Emission.translated_value(scope::_JsStableScope, g::Graph, v::Value) = get(scope.values, canon_id(g, v.id), nothing)
Emission.enclosing_value(::_JsStableScope, ::Graph, ::Value) = nothing
Emission.translated_type(::_JsStableScope, x) = _js_argtype(x)
function _js_stable_recipe(p::Plan, recipe::Recipe, inputs, values)
    producers, operands = Pair{Int,Recipe}[], copy(inputs)
    for (i, v) in enumerate(recipe.inputs)
        found = _stable_producer(_JsStableScope(values), p, v)
        found === nothing && continue
        push!(producers, i => found[1])
        append!(operands, found[2])
    end
    stable = _stable_recipe_op(recipe, producers)
    stable === recipe.op ? (stable, inputs) : (stable, operands)
end

# The recipes of a plan, in order, in the current function. Returns its WANT
# values, or `nothing` when control cannot reach the end of this plan.
function _js_plan_body!(fn::_JsFn, p::Plan, values::Dict{ValueId,Any}; checks = p.checks,
                        first_cell::Union{Nothing,_JsFirstCell} = nothing)
    mod = fn.mod
    kir = _js_ir(fn, only(Base.code_lowered(_js_noop, Tuple{})), 0)
    # The plan's input checks, each as soon as its arguments are known.
    pending = InputCheck[checks...]
    known(a) = haskey(values, canon_id(p.graph, a.id))
    run_checks!() = _emit_ready_checks!(pending, c -> _check_arguments_known(known, c)) do c
        args = Any[a isa Value ? values[canon_id(p.graph, a.id)] :
                   _js_bound(mod, a, "check_arg_" * string(i))
                   for (i, a) in enumerate(c.args)]
        v = _js_call!(kir, c.f, args, Nothing)
        _js_flush!(kir)
        _js_effect!(fn, v)
    end
    run_checks!()
    for recipe in p.recipes
        op = recipe.op
        where = recipe.source === _NO_KERNEL_SOURCE ? "" : _display_text(recipe.source)
        outs = join((string(v.name) for v in recipe.outputs), ", ")
        push!(mod.stack, "recipe `" * outs * (isempty(where) ? "" : " = " * where) * "`")
        inputs = Any[values[canon_id(p.graph, v.id)] for v in recipe.inputs]
        hint = length(recipe.outputs) == 1 ? string(only(recipe.outputs).name) : "outputs"
        held = first_cell !== nothing && length(recipe.outputs) == 1 &&
            canon_id(p.graph, only(recipe.outputs).id) in first_cell.values
        if held
            _js_line!(fn, "if (" * first_cell.test * ") {")
            fn.indent += 1
        end
        start = length(fn.lines)
        before = copy(fn.taken)
        fold = _js_plate_fold!(kir, p, recipe, inputs)
        stable, operands = fold === nothing && _simplify() && op isa Union{_KernelSourceOp,Function} ?
            _js_stable_recipe(p, recipe, inputs, values) : (op, inputs)
        result, RT = if fold !== nothing
            _js_flush!(kir)
            fold
        elseif op isa _LSRegion
            # Emit the authored rows. The containing plan runs their input checks.
            body = op.literal
            args = Dict{ValueId,Any}(canon_id(body.graph, v.id) => a for (v, a) in zip(body.have, inputs))
            outs = _js_plan_body!(fn, body, args; checks = ())
            if outs === nothing
                nothing, Union{}
            elseif length(outs) == 1
                only(outs), _js_value_type(only(outs))
            else
                T = Tuple{map(_js_value_type, outs)...}
                _JsTuple(outs, T), T
            end
        elseif op isa _LSScaleGuard && _js_region_guard(p, only(recipe.outputs))
            _js_static(false), Bool
        elseif op isa _BoundConstant
            # Native-only metadata (a least-squares region's, a gather's index
            # runs) is not read by the code emitted here. Keep it opaque;
            # materialize runtime data.
            metadata = only(recipe.outputs)
            value = _js_region_guard(p, metadata) || _js_index_runs(p, metadata) ?
                _js_static(op.value) : _js_bound(mod, op.value, hint)
            value, typeof(op.value)
        elseif op isa _KernelSourceOp || op isa Function && stable !== op
            _js_inline!(fn, stable === op ? getfield(op, :f) : stable, operands, hint)
        elseif op isa _HoistedPlateOp
            _js_plate!(fn, op.plate, inputs, hint; split = op.split)
        elseif op isa _AuthoredPlateOp
            _js_plate!(fn, op, inputs, hint)
        elseif op isa _AuthoredScanOp
            _js_scan!(fn, op, inputs, hint)
        else
            # A recipe whose operation is a function itself (`y = f(x)`).
            RT = _js_return_type(op, map(_js_argtype, inputs))
            RT === Union{} || isconcretetype(RT) ||
                _js_error(mod, "the result type of `", op, "` is not concrete (", RT, ")")
            v = _js_call!(kir, op, inputs, RT)
            _js_flush!(kir)
            v, RT
        end
        # Union{} has no value to convert, destructure or pass to later
        # recipes. Keep the call here so earlier checks and exceptions win.
        if RT === Union{}
            held && _js_unguard!(fn, start)
            _js_effect!(fn, result)
            pop!(mod.stack)
            return nothing
        end
        if length(recipe.outputs) == 1
            v = only(recipe.outputs)
            result = _js_assigned!(kir, recipe, v, result)
            result isa _JsComposite && (result = _js_settle!(kir, result, v.name))
            if held && !(result isa _JsVal && !result.static)
                _js_unguard!(fn, start)
                start -= 1
                held = false
            end
            if held
                name = _js_local!(fn, v.name)
                push!(first_cell.held, name)
                _js_line!(fn, name * " = " * result.code * ";")
                fn.indent -= 1
                _js_line!(fn, "}")
                _join_first_cell_guards!(fn.lines, start, first_cell.closed; brace = true)
                result = _js_rt(name, result.T; ref = true, bigint = result.bigint, param = result.param)
            elseif result isa _JsVal && !result.static && !result.ref
                name = _js_local!(fn, v.name)
                _js_line!(fn, "const " * name * " = " * result.code * ";")
                result = _js_rt(name, result.T; ref = true, bigint = result.bigint, param = result.param)
            elseif result isa _JsVal && result.ref && !result.static && !(result.code in before) &&
                   result.code in fn.taken && result.code != _js_identifier(v.name)
                # a local this recipe computed: name it after its value
                name = _js_local!(fn, v.name)
                _js_rename!(fn, start, result.code, name)
                result = _js_rt(name, result.T; ref = true, bigint = result.bigint, param = result.param)
            end
            values[canon_id(p.graph, v.id)] = result
        else
            if result isa _JsVal && !result.static && !result.ref
                # Each name reads the value: compute it once.
                name = _js_local!(fn, "outputs")
                _js_line!(fn, "const " * name * " = " * result.code * ";")
                result = _js_rt(name, result.T; ref = true)
            end
            for (k, v) in enumerate(recipe.outputs)
                item = if result isa _JsTuple
                    _js_settle!(kir, result.items[k], v.name)
                elseif RT <: Union{Tuple,NamedTuple}
                    _js_function_call(kir, Core.getfield, Any[result, _js_static(k)], fieldtype(RT, k))
                else
                    # `(a, b) = v` of a vector: entry `k`, as Julia binds it
                    # through `indexed_iterate` and a plate cell reads it
                    # (`_KernelDestructureElement`), a `BoundsError` when `v`
                    # is shorter. Read as a field, it crashed (todo 17pb79o).
                    element = _KernelDestructureElement{k}()
                    entry = _js_call!(kir, element, Any[result], _js_return_type(element, Any[RT]))
                    _js_flush!(kir)
                    entry
                end
                values[canon_id(p.graph, v.id)] = _js_assigned!(kir, recipe, v, item)
            end
        end
        run_checks!()
        pop!(mod.stack)
    end
    isempty(pending) || _js_error(mod, "an input check of `", first(pending).f, "` reads a value the plan does not compute")
    Any[values[canon_id(p.graph, v.id)] for v in p.want]
end

# The type a sub-plan's value has, for a WANT value of a cell or step.
_js_value_type(v) = v isa _JsVal ? (v.static ? typeof(v.value) : v.T) : _js_type(v)

# Only a native choice between equivalent programs may be replaced with the
# authored arm. Its guard and statistics may stay opaque only when nothing
# else reads them. A requested result or input-check argument stays observable.
function _js_region_guard(p::Plan, guard)
    id = canon_id(p.graph, guard.id)
    same(v) = canon_id(p.graph, v.id) == id
    any(same, p.want) && return false
    any(c -> any(v -> v isa Value && same(v), c.args), p.checks) && return false
    all(p.recipes) do r
        all(zip(eachindex(r.inputs), r.inputs)) do (i, v)
            !same(v) || (r.op isa _LSRegion &&
                (r.op.literal.have[i] in r.op.statistics ||
                 _js_region_guard(r.op.literal, r.op.literal.have[i]))) ||
                (r.op isa _LSScaleGuard && _js_region_guard(p, only(r.outputs)))
        end
    end
end

# Whether a value is only the index runs of gathers (`index_runs.jl`), which
# the gather's translation does not read.
function _js_index_runs(p::Plan, runs)
    same(v) = canon_id(p.graph, v.id) == canon_id(p.graph, runs.id)
    readers = [r for r in p.recipes if any(same, r.inputs)]
    !isempty(readers) && !any(same, p.want) &&
        all(r -> r.op === _readonly_gather_runs && findall(same, r.inputs) == [3], readers)
end

# Module prefixes (`_rk_...`) are distinct from generated locals (`_local_...`).
_js_module_name!(mod::_JsModule, prefix, hint) = _js_unique!(mod.taken, hint, prefix)

# Whether an array known while translating can be such a constant.
_js_isconstant_array(x) = _js_isvector_type(typeof(x)) || x isa Union{Vector{ComplexF64},BitMatrix} ||
    (x isa Matrix && eltype(x) <: _JsMatrixElement)
# An array known while translating as a module-level constant `prefix * hint`,
# emitted once per array: a vector is an array, a matrix an array of row
# arrays (one without rows keeps its column count as `cols`), as values cross
# the module's boundary. Its numbers are exact (`Float64` literals round-trip,
# an `Int64` beyond 2^53 is refused). `frozen` freezes it and its rows.
function _js_constant(mod::_JsModule, x::Union{Vector,Matrix,BitVector,BitMatrix}, prefix, hint;
                      frozen::Bool)
    key = (Symbol(prefix), objectid(x))
    name, _ = get(mod.helpers, key, ("", nothing))
    if isempty(name)
        name = _js_module_name!(mod, prefix, hint)
        wrap(code) = frozen ? "Object.freeze(" * code * ")" : code
        element(e) = e isa AbstractVector ? _js_constant(mod, e, prefix, string(hint, "_item"); frozen).code :
                                            _js_runtime(mod, _js_static(e)).code
        items(xs) = "[" * join((element(e) for e in xs), ", ") * "]"
        code = x isa AbstractVector ? wrap(items(x)) :
            size(x, 1) == 0 ? wrap("Object.assign([], { cols: " * string(size(x, 2)) * " })") :
            wrap("[" * join((wrap(items(r)) for r in eachrow(x)), ", ") * "]")
        push!(mod.defs, "const " * name * " = " * code * ";")
        mod.helpers[key] = (name, x)  # the array stays alive, so its id stays unique
    end
    _js_rt(name, typeof(x); ref = true)
end

# A value bound at preparation (`prepare(...; bound)`, an RKPPL binding's
# data): numerical values stay in module storage, like the arrays. They are
# runtime operands of the executable body, not specialization parameters.
function _js_bound(mod::_JsModule, x::Union{Float64,Int64,Bool,UnitRange{Int64},Base.OneTo{Int64}}, hint)
    name = _js_module_name!(mod, "_rk_bound_", hint)
    if x isa Int64 && !(-(Int64(1) << 53) <= x <= (Int64(1) << 53))
        push!(mod.defs, "const " * name * " = " * string(x) * "n;")
        return _js_rt(name, Int64; ref = true, bigint = true)
    end
    code = _js_runtime(mod, _js_static(x)).code
    x isa AbstractRange && (code = "Object.freeze(" * code * ")")
    push!(mod.defs, "const " * name * " = " * code * ";")
    _js_rt(name, typeof(x); ref = true)
end
function _js_bound(mod::_JsModule, x::Union{Tuple,NamedTuple}, hint)
    t = _JsTuple(Any[_js_bound(mod, v, string(hint, "_", k)) for (k, v) in pairs(x)], typeof(x))
    # Store a bound tuple axis once, independently of the trip count of the loop that reads it.
    x isa Tuple && _js_uniform_tuple(typeof(x)) || return t
    name = _js_module_name!(mod, "_rk_bound_", hint)
    push!(mod.defs, "const " * name * " = Object.freeze(" * _js_runtime(mod, t).code * ");")
    _js_rt(name, typeof(x); ref = true, bigint = _js_isbigint(t))
end
function _js_bound(mod::_JsModule, x::ComplexF64, hint)
    name = _js_module_name!(mod, "_rk_bound_", hint)
    push!(mod.defs, "const " * name * " = Object.freeze(" * _js_complex_literal(x) * ");")
    _js_rt(name, ComplexF64; ref = true)
end
_js_bound(mod::_JsModule, x::Union{Vector,Matrix,BitVector,BitMatrix}, hint) =
    _js_isconstant_array(x) ? _js_constant(mod, x, "_rk_bound_", hint; frozen = true) : _js_static(x)
# A transposed vector is the vector, and a transposed matrix an array of its own rows.
function _js_bound(mod::_JsModule, x::LinearAlgebra.AdjOrTrans{<:_JsMatrixElement,<:Union{Vector,Matrix}}, hint)
    entries = parent(x) isa Vector ? parent(x) : Matrix(x)
    _js_rt(_js_constant(mod, entries, "_rk_bound_", hint; frozen = true).code, typeof(x); ref = true)
end
# Authored immutable records keep bound field values in runtime storage too.
_js_bound(mod::_JsModule, x, hint) = _js_bound_record(mod, x, hint)

# A prepared kernel called as a function (a native model's prepared query
# that a recipe calls, such as an RKPPL `prepare_query`): a module-level
# function translated from the kernel's plan, its bound data included, once
# per kernel and argument types, as `jax_source` translates one. Its result is
# the kernel's: the value of a single WANT, else a tuple of them.
function _js_function_call(ir::_JsIR, k::PreparedKernel, args, T)
    mod = ir.fn.mod
    p = k.plan
    # An execution copy (`_execution_copy_object`: a law's prepared
    # `standardized` child spliced into a composed call's branch arm) keeps
    # its compiled body, constants and callables but discards the plan this
    # function reads. Its call is then translated as any other callable
    # object's: the body Julia runs, inlined where it is called (`_js_call!`).
    p === _EXECUTION_PLAN && return nothing
    length(p.have) == length(args) ||
        _js_error(mod, "a prepared kernel of ", length(p.have), " inputs called with ", length(args))
    argtypes = Any[_js_argtype(a) for a in args]
    for (v, A) in zip(p.have, argtypes)
        A isa Type && A <: valtype(v) || _js_error(mod, "a prepared kernel's input `", v.name,
            "` (a `", valtype(v), "`) given a `", A, "`")
    end
    arg_bigints = Tuple(_js_isbigint(a) for a in args)
    key = any(arg_bigints) ? (:prepared, objectid(k), Tuple(argtypes), arg_bigints) : (:prepared, objectid(k), Tuple(argtypes))
    name, RT = get(mod.helpers, key, ("", nothing))
    if isempty(name)
        hint = length(p.want) == 1 ? only(p.want).name : :kernel
        name = _js_module_name!(mod, "_rk_prepared_", hint)
        shape = length(p.want) == 1 ? only(p.want).name : Tuple(v.name for v in p.want)
        push!(mod.stack, "prepared kernel `" * string(hint) * "`")
        code, out_types = _with_simplify(k.simplify) do
            _js_plan_function!(mod, name, p, argtypes, shape; exported = false, arg_bigints)
        end
        pop!(mod.stack)
        push!(mod.defs, code)
        RT = Union{} in out_types ? Union{} :
             length(out_types) == 1 ? only(out_types) : Tuple{out_types...}
        mod.helpers[key] = (name, RT)
        # the kernel stays alive, so its id stays unique
        mod.helpers[(:prepared_kernel, objectid(k))] = ("", k)
    end
    ret_bigint, p_key_params = get(mod.helper_meta, name, (false, falses(0)))
    for (idx, a) in enumerate(args)
        if idx <= length(p_key_params) && p_key_params[idx]
            _js_mark_key_param!(ir.fn, a)
        else
            _js_mark_nonkey_param!(ir.fn, a)
        end
    end
    rargs = String[_js_runtime(mod, a).code for a in args]
    _js_flush!(ir)
    _js_rt(name * "(" * join(rargs, ", ") * ")", RT; pure = false, bigint = ret_bigint)
end

# An authored plate: a loop over its cells, each running the cell plan. A
# mapped argument is read at the cell's position (one of length 1 at every
# position, as broadcasting reads it); a shared argument is read whole.
function _js_plate!(fn::_JsFn, op::_AuthoredPlateOp{K,A}, inputs, hint; split = nothing) where {K,A}
    mod = fn.mod
    body = op.kernel.plan
    length(body.want) == 1 || _js_error(mod, "a plate whose cell computes several values has no JavaScript translation yet")
    mapped = Bool[!(i in A) && _js_plate_axis(v) for (i, v) in enumerate(inputs)]
    for (i, v) in enumerate(inputs)
        !(i in A) && !mapped[i] && !(_js_type(v) <: Union{Number,Bool}) &&
            _js_error(mod, "a plate over a `", _js_type(v), "` has no JavaScript translation (supported axes include vectors, ranges and homogeneous tuples)")
    end
    if !any(mapped)
        cell = Dict{ValueId,Any}()
        for (port, a) in zip(body.have, inputs)
            cell[canon_id(body.graph, port.id)] =
                a isa _JsVal && a.static && a.value isa Base.RefValue ? _js_static(a.value[]) : a
        end
        if split !== nothing && !isempty(split.shared.recipes)
            shared_ok = _js_plan_body!(fn, split.shared, cell)
            shared_ok === nothing && return nothing, Union{}
        end
        wants = _js_plan_body!(fn, split === nothing ? body : split.row, cell)
        wants === nothing && return nothing, Union{}
        value = only(wants)
        return value, _js_value_type(value)
    end
    if split === nothing
        all_types = Tuple(begin
            T = _js_type(inputs[k])
            mapped[k] ? eltype(T) : (T isa Type && T <: Base.RefValue ? eltype(T) : T)
        end for k in eachindex(inputs))
        shared_types = Tuple(!mapped[k] ? all_types[k] : nothing for k in eachindex(inputs))
        split = _source_plate_split(body, shared_types; all_types)
    end
    has_setup = split !== nothing && !isempty(split.shared.recipes)
    row_plan = split === nothing ? body : split.row
    kir = _js_ir(fn, only(Base.code_lowered(_js_noop, Tuple{})), 0)
    args = map(eachindex(inputs)) do i
        v = inputs[i]
        mapped[i] || return v
        _js_isrange(v) && return _js_range!(kir, v, "x")
        # Materialize a constructed tuple once, before its length and elements are read.
        _js_simple!(kir, _js_istuple(v) ? _js_runtime(mod, v) : v, "x")
    end
    lengths = unique([_js_plate_length(mod, a) for (i, a) in enumerate(args) if mapped[i]])
    single = length(lengths) == 1
    n = _js_local!(fn, "n")
    _js_line!(fn, "const " * n * " = " * (single ? lengths[1] :
              _js_use!(mod, :_rk_bclen) * "(" * join(lengths, ", ") * ")") * ";")
    out = _js_local!(fn, hint)
    _js_line!(fn, "const " * out * " = new Array(" * n * ");")
    # The cell's value of input `k`, at the zero-based position `i`.
    function cell_value(k, i)
        a = args[k]
        T = _js_type(a)
        mapped[k] || return a isa _JsVal && T <: Base.RefValue && a.static ? _js_static(a.value[]) : a
        index = single ? i : "(" * _js_plate_length(mod, a) * " === 1 ? 0 : " * i * ")"
        _js_gather_view(a) &&
            return _js_call!(kir, getindex, Any[a, _js_rt("(" * index * " + 1)", Int64)], eltype(T))
        _js_isrange(a) &&
            return _js_rt("(" * _js_range_start(a) * " + " * index * ")", Int64; prec = _JS_ATOM)
        if _js_vector_view(a)
            # The view's creation checked its window. Read its parent at
            # the cell position, retaining aliases without copying data.
            x, r = a.fields
            return _js_rt(x.code * "[" * _js_range_start(r) * " - 1 + " * index * "]", eltype(T))
        end
        # A matrix slice's creation checked its column or row.
        _js_isslice(a) && return _js_rt(_js_slice_entry(a, index), eltype(T))
        _js_isslices(a) && return _js_slices_entry(a, _js_rt("(" * index * " + 1)", Int64), eltype(T))
        name = _js_local!(fn, body.have[k].name)
        el = single ? a.code * "[" * i * "]" : _js_use!(mod, :_rk_bcat) * "(" * a.code * ", " * i * ")"
        _js_line!(fn, "const " * name * " = " * el * ";")
        _js_rt(name, eltype(T); ref = true, bigint = _js_isbigint(a))
    end
    shared_vals = Dict{ValueId,Any}()
    if has_setup
        # Validate axes and allocate before evaluating hoisted invariants; an
        # empty plate skips shared work too. The first cell's own statements
        # among them (`_source_plate_split`) read its elements.
        _js_line!(fn, "if (" * n * " > 0) {")
        fn.indent += 1
        shared_ids = Set(canon_id(body.graph, v.id) for v in split.shared.have)
        for (k, v) in enumerate(body.have)
            cid = canon_id(body.graph, v.id)
            cid in shared_ids && (shared_vals[cid] = cell_value(k, "0"))
        end
        shared_ok = _js_plan_body!(fn, split.shared, shared_vals)
        if shared_ok === nothing
            fn.indent -= 1
            _js_line!(fn, "}")
            E = _checked_plate_element!(_UninferredValue[], op, map(_js_value_type, inputs), Symbol[])
            T = Vector{E}
            return _js_rt(out, T; ref = true), T
        end
    end
    i = _js_local!(fn, "i")
    loop = length(fn.lines) + 1
    _js_line!(fn, "for (let " * i * " = 0; " * i * " < " * n * "; " * i * "++) {")
    fn.indent += 1
    cell = Dict{ValueId,Any}()
    for (k, v) in enumerate(body.have)
        cell[canon_id(body.graph, v.id)] = cell_value(k, i)
    end
    if has_setup
        for v in split.outputs
            cid = canon_id(body.graph, v.id)
            cell[cid] = shared_vals[cid]
        end
    end
    # A nonreturning cell still leaves an empty plate on a zero-length axis.
    first_cell = _JsFirstCell(_source_first_cell_values(body, split), i * " === 0", String[], Ref(0))
    kept = Any[v for (id, v) in cell if !any(k -> mapped[k] && canon_id(body.graph, body.have[k].id) == id, eachindex(mapped))]
    wants = _js_looped!(() -> _js_plan_body!(fn, row_plan, cell; first_cell), fn, kept, first_cell.held)
    isempty(first_cell.held) ||
        insert!(fn.lines, loop, "  "^(fn.indent - 1) * "let " * join(first_cell.held, ", ") * ";")
    out_bigint = false
    E = if wants === nothing
        _checked_plate_element!(_UninferredValue[], op, map(_js_value_type, inputs), Symbol[])
    else
        w = only(wants)
        out_bigint = _js_isbigint(w)
        _js_line!(fn, out * "[" * i * "] = " * _js_runtime(mod, w).code * ";")
        _js_value_type(w)
    end
    fn.indent -= 1
    _js_line!(fn, "}")
    if has_setup
        fn.indent -= 1
        _js_line!(fn, "}")
    end
    T = Vector{E}
    _js_rt(out, T; ref = true, bigint = out_bigint), T
end

# An authored scan: a loop over its sequences carrying the step's state; the
# step plan's WANT values are the next carry and the output collected.
function _js_scan!(fn::_JsFn, op::_AuthoredScanOp{K,A,I,H}, inputs, hint) where {K,A,I,H}
    mod = fn.mod
    H && _js_error(mod, "a scan with `history` has no JavaScript translation yet")
    body = op.kernel.plan
    length(body.want) == 2 || _js_error(mod, "a scan step without a (carry, output) pair")
    iterated = [i for i in 2:length(inputs) if !(i in A)]
    shared = [i for i in 2:length(inputs) if i in A]
    for i in iterated
        _js_isvector(inputs[i]) || _js_isrange(inputs[i]) ||
            _js_error(mod, "a scan over a `", _js_type(inputs[i]), "` has no JavaScript translation (vectors and ranges are)")
    end
    kir = _js_ir(fn, only(Base.code_lowered(_js_noop, Tuple{})), 0)
    seqs = Any[_js_isrange(inputs[i]) ? _js_range!(kir, inputs[i], "x") : _js_simple!(kir, inputs[i], "x")
               for i in iterated]
    lens = [_js_isrange(a) ? _js_range_length(a) : a.code * ".length" for a in seqs]
    n = _js_local!(fn, "n")
    _js_line!(fn, "const " * n * " = " * lens[1] * ";")
    for l in lens[2:end]
        _js_line!(fn, "if (" * l * " !== " * n * ") throw new JuliaError(\"DimensionMismatch\", " *
                      "\"all inputs to eachindex must have the same indices, got \" + " * n * " + \" and \" + " * l * ");")
        push!(mod.runtime, :JuliaError)
    end
    carry = _js_local!(fn, "carry")
    init = _js_runtime(mod, inputs[1])
    _js_line!(fn, "let " * carry * " = " * init.code * ";")
    out = _js_local!(fn, hint)
    _js_line!(fn, "const " * out * " = new Array(" * n * (I ? " + 1" : "") * ");")
    I && _js_line!(fn, out * "[0] = " * carry * ";")
    carry_T = _js_value_type(inputs[1])
    carry_param = _js_param(inputs[1])
    if carry_T === Int64 && !_js_isbigint(inputs[1]) && carry_param == 0
        push!(fn.key_params, false)
        push!(fn.nonkey_params, false)
        carry_param = length(fn.nonkey_params)
    end
    # The step's inputs at the zero-based position `i`, those in `needed` alone.
    function step_values!(values, i, needed)
        wanted(v) = needed === nothing || canon_id(body.graph, v.id) in needed
        wanted(body.have[1]) && (values[canon_id(body.graph, body.have[1].id)] =
            _js_rt(carry, carry_T; ref = true, bigint = _js_isbigint(inputs[1]), param = carry_param))
        for (k, a) in enumerate(seqs)
            v = body.have[1+k]
            wanted(v) || continue
            values[canon_id(body.graph, v.id)] = if _js_isrange(a)
                _js_rt("(" * _js_range_start(a) * " + " * i * ")", Int64; prec = _JS_ATOM)
            else
                name = _js_local!(fn, v.name)
                _js_line!(fn, "const " * name * " = " * a.code * "[" * i * "];")
                _js_rt(name, eltype(_js_type(a)); ref = true, bigint = _js_isbigint(a))
            end
        end
        for (k, j) in enumerate(shared)
            a = inputs[j]
            v = body.have[1+length(seqs)+k]
            wanted(v) && (values[canon_id(body.graph, v.id)] =
                a isa _JsVal && a.static && a.value isa Base.RefValue ? _js_static(a.value[]) : a)
        end
        values
    end
    # A step can fail computing its carry and have an independently typed
    # output. Use the same type walk as the native value audit.
    function unreached_type()
        types = map(_js_value_type, inputs)
        outputs = _uninferred_values!(_UninferredValue[], body,
            _scan_step_argument_types(op, types), Symbol[], _owns_array_regions(body))
        _scan_result_type(op, types, outputs[canon_id(body.graph, body.want[2].id)])
    end
    # Work on shared values alone runs once, ahead of the first step's own.
    split = _source_scan_split(op, map(_js_type, inputs))
    has_setup = split !== nothing && !isempty(split.shared.recipes)
    shared_vals = Dict{ValueId,Any}()
    if has_setup
        _js_line!(fn, "if (" * n * " > 0) {")
        fn.indent += 1
        step_values!(shared_vals, "0", Set(canon_id(body.graph, v.id) for v in split.shared.have))
        if _js_plan_body!(fn, split.shared, shared_vals) === nothing
            fn.indent -= 1
            _js_line!(fn, "}")
            T = unreached_type()
            return _js_rt(out, T; ref = true), T
        end
    end
    i = _js_local!(fn, "i")
    loop = length(fn.lines) + 1
    _js_line!(fn, "for (let " * i * " = 0; " * i * " < " * n * "; " * i * "++) {")
    fn.indent += 1
    step = step_values!(Dict{ValueId,Any}(), i, nothing)
    if has_setup
        for v in split.outputs
            id = canon_id(body.graph, v.id)
            step[id] = shared_vals[id]
        end
    end
    first_step = _JsFirstCell(_source_first_cell_values(body, split), i * " === 0", String[], Ref(0))
    each = Set(canon_id(body.graph, v.id) for v in body.have[1:1+length(seqs)])
    kept = Any[v for (id, v) in step if !(id in each)]
    wants = _js_looped!(fn, kept, first_step.held) do
        _js_plan_body!(fn, split === nothing ? body : split.row, step; first_cell = first_step)
    end
    isempty(first_step.held) ||
        insert!(fn.lines, loop, "  "^(fn.indent - 1) * "let " * join(first_step.held, ", ") * ";")
    out_bigint = false
    T = if wants === nothing
        unreached_type()
    else
        next, output = wants
        if !_js_isbigint(inputs[1]) && _js_isbigint(next) && carry_param > 0 &&
           carry_param <= length(fn.nonkey_params) && fn.nonkey_params[carry_param]
            _js_error(mod, "a scan step carries a 64-bit key from `random_fold` (a BigInt in JavaScript) into a Number operation on the next iteration")
        end
        out_bigint = _js_isbigint(output)
        o = _js_runtime(mod, output)
        _js_line!(fn, out * "[" * i * (I ? " + 1" : "") * "] = " * o.code * ";")
        _js_line!(fn, carry * " = " * _js_runtime(mod, next).code * ";")
        Vector{_js_value_type(output)}
    end
    fn.indent -= 1
    _js_line!(fn, "}")
    if has_setup
        fn.indent -= 1
        _js_line!(fn, "}")
    end
    _js_rt(out, T; ref = true, bigint = out_bigint), T
end

_js_typename(T) = string(T)

# Rename an identifier outside the string literals of a line.
function _js_rename!(fn::_JsFn, start::Int, from, to)
    for k in start+1:length(fn.lines)
        fn.lines[k] = _js_rename(fn.lines[k], from, to)
    end
    renamed(p) = p.code == from ? _js_rt(to, p.T; ref = true, bigint = p.bigint, param = p.param) : p
    map!(((name, (helper, parts)),) -> (name == from ? to : name) => (helper, Any[renamed(p) for p in parts]),
         fn.rearranged, fn.rearranged)
    nothing
end
function _js_rename(line, from, to)
    re = Regex("\\b" * from * "\\b")
    parts = String[]
    last = 1
    for m in eachmatch(r"\"(?:[^\"\\\\]|\\\\.)*\"", line)
        push!(parts, replace(line[last:prevind(line, m.offset)], re => to), m.match)
        last = m.offset + ncodeunits(m.match)
    end
    push!(parts, replace(line[last:end], re => to))
    join(parts)
end

"""
    js_source(spec::KernelSpec; have, want, types = nothing, name = :kernel) -> String

Emit a self-contained JavaScript (ES) module computing `want` from `have`,
for a browser or Node.js. Prototype; not exported.

The module exports the function `name`, which takes the HAVE values in order
and returns the WANT value: a single value for a name, an array for a tuple
of names, an object for a named tuple (`want = (share = :share, depth = :d)`).
It also exports `INPUTS` and `OUTPUTS` (names and Julia types), `RETURNS`
(the WANT's shape: a name, an array of shapes or an object of shapes), and
`JuliaError`, the class of the errors it throws; `error.name` is the Julia
exception type (`DomainError`, `BoundsError`, `DimensionMismatch`, …).
A numerical failure (native Julia's `ReactiveKernels.NumericalFailure`) is
one named `ODESolveFailure`, `FactorizationFailure` or
`DistributionParameterFailure`, with the message
Julia's `showerror` prints: a log-density caller may answer `-Inf` for it,
as for a point outside the model's support.
`types` gives each HAVE value's type, by name, where its port has none. An input
declared `AbstractVector{Float64}` is taken as `Vector{Float64}`, and
`AbstractMatrix{Float64}` as `Matrix{Float64}`, unless `types` says otherwise.

Generated locals are numbered within each JavaScript function, so Julia's
process-wide gensym counter does not change their names on repeated exports.
A helper is named after the Julia function it translates (a keyword
function's body after that function) and numbered within the module, so the
numbers Julia's lowering gives generated functions, which count everything
lowered before them in their package, do not change the module's text either.
No local of a function shares the name of a helper it calls.

Authored immutable structs retain their fields and shared array storage.
Their constructors and methods, including extensions of Base functions,
translate from Julia. Bound fields remain runtime data. A custom numeric
or Boolean matrix WANT is materialized through its `size` and `getindex`
methods as row arrays; its `OUTPUTS` entry also declares `storage_type`,
which lets `js_run` return a dense Julia matrix. Custom record HAVEs are
not yet supported.

Values are `Float64` and `Int64` numbers (an `Int64` exact while it stays
below 2^53 in magnitude), `Bool`s, nested vectors of them (including empty
and ragged groups), and matrices of scalar numbers or Booleans as
arrays of row arrays (`m[i][j]` is Julia's `m[i+1, j+1]`; a matrix without
rows keeps its column count as `cols`, `Object.assign([], { cols: 3 })` for
`zeros(0, 3)`); sizes and numeric inputs stay runtime arguments. A `const`
global array of them that the code reads (`const LEVELS = [50.0, 100.0]`)
becomes a module-level array (`_rk_const_LEVELS`) holding its value at
emission, which the module reads and writes as the kernel does the global.
Translated:
ordinary kernel recipes, broadcasts (fused, with Julia's length rules),
`plate` and `scan` as loops, a plate that a condition on bound data splits
into one loop per arm (`prepare(...; bound)`), arithmetic and comparisons, `Base.Math`
functions with Julia's domain errors, checked 1-based indexing (of a matrix:
`m[i, j]`, `m[k]`, `m[:, j]`, `m[i, :]`, `size`, `axes`), `get(A, i, default)`
and `checkbounds(Bool, A, i...)` with integer indices, a vector read at a
vector or matrix of integers (`x[M]` has the shape of `M`), a matrix read at a
matrix of integers, vector literals and
matrix literals of numbers (`[a b; c d]`), `sum`/`prod`/`maximum`/`minimum`,
`LogExpFunctions.logsumexp(x)` for a `Vector{Float64}` or a matrix's column or row
(including an empty vector, which gives `-Inf`), as used by the `categorical_logit` and
`categorical_logit_ref` laws in ReactiveKernelsDistributionKernels, and
`logsumexp(m; dims)` of a matrix,
`Vector{T}(x)` with `T` and source elements in `Float64`/`Int64`/`Bool`
(vectors, their supported views, and `Int64` ranges): a runtime loop
converts every element into fresh storage, even for matching element types;
conversion to `Bool` accepts only zero or one and otherwise throws `InexactError`;
`first`/`last` of supported vectors, including nested vectors and records;
`sort(x)` for a `Vector{Float64}` and, with Statistics loaded, the sample
quantiles `quantile(x, p)` for a `Float64` probability or a vector of them
(one sorted copy of `x` for all requested probabilities);
ranges, comprehensions and `map` over vectors, including a vector of tuples or
named tuples that a recipe builds (`[k(d) for d in dose]` with a prepared
kernel `k` whose WANT is `(; a, b)`), read, indexed, iterated and projected
(`[r.a for r in records]`) like other vectors but never an input; `cumsum`/`cumprod` of numeric
vectors, contiguous vector views or tuples; tuples and named tuples
(objects) built, read and destructured, `all`/`any`/`count` of a tuple,
`sum` of a nonempty tuple or named tuple of `Float64` and `Int64` values
(including a child kernel's results in a branch),
keyword calls, and `rk_ode_rk45_tol`, integrated by the vendored `@reside-ic/dopri`
Dormand–Prince 5(4) method with the native bridge's arguments, step budget
and `ODESolveFailure`s (values agree with native to the solvers' accuracy).
Matrix arithmetic: `*` of matrices, vectors, scalars and the transposes
`m'`/`transpose(m)`/`v'` (a chain `A * B * v` included); `+`/`-` of
matrices; `sum`/`prod`/`maximum`/`minimum` of a matrix, whole or with
`dims = 1` or `2`; `reduce(op, m; dims, init)` along one dimension for `+`, `*`, `max` and
`min`; `vec` (in column order, sharing the matrix's entries); `permutedims`;
`repeat(x, m)` and `repeat(x, m, n)` of a vector, a range or a matrix;
`zeros`/`ones`/`fill(x, m, n)`, `Matrix{T}(undef, m, n)`, `similar(m)` and writes
`m[i, j] = x`, `m[:, j] = v`, `m[i, :] = v`, `m[:, j] .= x`; `diag`; slices `view(m, :, j)`
and `view(m, i, :)` read in place, also as a plate's inputs; `eachcol(m)` and `eachrow(m)`
as a plate's inputs; and broadcasts over matrices, columns and
rows with Julia's shape rules; `m[indices, j]` gathers a column's indexed rows.
A range (`a:b`, `a:s:b`, `eachindex(x)`) is read at a position (`r[i]`,
`r[begin]`, `r[end]`) with Julia's bounds check.
A `ComplexF64` is the object `{ re, im }`, as a value, a vector element and an
input or output (a `Vector{ComplexF64}` is an array of them); `cpp_source`'s
operations translate (`src/js_complex.jl`): `+`, `-`, `*`, division by a real
number, `==`, `!=`, integer and real powers, `inv`, `real`, `imag`, `conj`,
`abs`, `abs2`, `cis`, `complex`/`Complex`/`ComplexF64`, `zero`/`one`, the
constant `im`, vectors from `zeros`/`ones`/`fill`/`similar`/
`Vector{ComplexF64}(undef, n)`, and their reads, writes and broadcasts.
A `String` is a JavaScript string. `split` at a text or character written in
the code, `strip`, `isempty`, `occursin`, `startswith`, and `parse` and
`tryparse` of a `Float64` translate, and so do `round(x; digits)` and
`round(x; sigdigits)`.
Division by a complex number and complex elementary functions (`exp`,
`log`, `sqrt`, ...) raise `JSEmissionError`. With AbstractFFTs loaded,
`fft`, `ifft` and `bfft` of a real or complex vector, `rfft` of a real one
and `irfft`/`brfft(X, d)` use the bundled dsp-collection FFT with the
scaling and errors of `cpp_source`. With FourierTools also loaded, a vector
`plan_czt`/`czt` and the plan's product `p * x` translate
from FourierTools' Julia code.
`reshape(vector, rows, cols)`, including a vector view, shares
storage with the parent. Its dimensions must be nonnegative: Julia can
construct a `ReshapedArray` view with negative axes, which JavaScript's
array representation cannot hold and explicitly refuses.
Counter-based random draws (`random_fold`, `random_uniform`, `random_normal`,
`random_bool`, `random_index`, `random_uniforms`, `random_normals`, `random_gamma`,
`random_gammas`) emit Random123's Threefry2x32-20 block with its BSD notice
using 32-bit JavaScript operations. Keys, counters and index bounds accept
an exact `Number` integer (`|x| <= 2^53`) or a signed 64-bit `BigInt`.
`random_fold` and `random_index` return a `BigInt`. Vector reads check such
indices before conversion. Number-only arithmetic on either result raises
`JSEmissionError`.
A numerically fragile composition is computed in the stable form native
preparation gives it, read together with the statements that compute its
inputs: `log(v)` of `v = exp(a)` is `a`. A kernel prepared with
`simplify = false` keeps its compositions as written.
Plain Julia helpers are translated from their
typed code, branches, early returns and loops included, without annotation;
helpers taking views retain the view's parent and index expressions by inlining
the call, including its loops (recursive calls with views are refused).
Like `jax_source`, it reads the program in Julia's latest world, so a function
may build a program and translate it without `Base.invokelatest`.
Julia's own functions translate only through RK's table. A construct without
a translation (a C call, `fma`, `\` and factorizations, indexing a transposed
matrix, a scan with `history`, `rk_ode_bdf_tol`) raises
`ReactiveKernels.JSEmissionError` naming it and its call chain. Elementary
functions use JavaScript's `Math` and products sum in their own order, so
results may differ from Julia's in the last bits.
"""
js_source

function Emission.emission(::JSTarget, ::typeof(js_source), spec::KernelSpec; have = _KERNEL_DEFAULT_BOUNDARY,
                   want = _kernel_default_want_shape(spec), types = nothing, name = :kernel)
    p = plan(spec; have, want = _kernel_want_leaves(want))
    js_source(p; types, name, shape = want)
end

# Translated in the latest world, as `jax_source` is (`Emission.in_latest_world`).
Emission.emission(::JSTarget, ::typeof(js_source), p::Plan; types = nothing, name = :kernel,
          shape = length(p.want) == 1 ? only(p.want).name : Tuple(v.name for v in p.want)) =
    Emission.in_latest_world(() -> _js_source(p, types, name, shape), String)

function _js_source(p::Plan, types, name, shape)
    argtypes = _js_have_types(p, types)
    # A called function that writes its argument gets a copy, as in Julia.
    p = _owned_inputs(p; have_types = argtypes)
    p = _hoist_plan_plates(p, argtypes)
    mod = _JsModule()
    _js_identifier(name) == string(name) ||
        throw(ArgumentError("js_source: `$name` is not a JavaScript function name; pass another `name`"))
    fname = _js_unique!(mod.taken, name)
    main, out_types = _js_plan_function!(mod, fname, p, argtypes, shape)
    for (shared, copied) in (:_rk_vec_shared => :_rk_vec, :_rk_reshape_shared => :_rk_reshape)
        shared in mod.runtime && !mod.stores || continue
        push!(delete!(mod.runtime, shared), copied)
        copies(code) = replace(code, string(shared, "(") => string(copied, "("))
        main = copies(main)
        map!(copies, mod.defs, mod.defs)
    end
    io = IOBuffer()
    println(io, "// Generated by ReactiveKernels.js_source from the kernel `", name, "`.")
    println(io, "// Inputs: ", join((string(v.name) * "::" * _js_typename(T) for (v, T) in zip(p.have, argtypes)), ", "),
            ". Outputs: ", join((string(v.name) for v in p.want), ", "), ".")
    println(io)
    push!(mod.runtime, :JuliaError)
    for s in _js_runtime_closure(mod)
        println(io, _JS_RUNTIME[s][1])
    end
    for d in mod.defs
        println(io)
        println(io, d)
    end
    println(io)
    println(io, main)
    println(io)
    println(io, "export const INPUTS = [", join(("{ name: " * _js_string_literal(v.name) * ", type: " *
                                                   _js_string_literal(_js_typename(T)) * " }"
                                                   for (v, T) in zip(p.have, argtypes)), ", "), "];")
    println(io, "export const OUTPUTS = [", join(("{ name: " * _js_string_literal(v.name) * ", type: " *
                                                    _js_string_literal(_js_typename(T)) *
                                                    (T === _js_storage_type(T) ? "" : ", storage_type: " *
                                                     _js_string_literal(_js_typename(_js_storage_type(T)))) * " }"
                                                    for (v, T) in zip(p.want, out_types)), ", "), "];")
    println(io, "export const RETURNS = ", _js_returns(shape), ";")
    String(take!(io))
end

"""
    js_source(kernel; types = nothing, name = :kernel) -> String

The module of a prepared kernel as [`prepare`](@ref ReactiveKernels.prepare) returns it (a flat or
shaped WANT), such as a native model's prepared query: its function takes the
kernel's HAVE values in order and returns what the kernel returns. Data bound
at preparation (`prepare(spec; have, want, bound)`, the data of an RKPPL
binding) are part of the module, numbers as literals and vectors and
matrices as frozen module constants, so the module computes what the kernel
computes. `types` defaults to the exemplar types the kernel was prepared
with, if any. A recipe of another kernel may call such a kernel too; its
function is then translated from the kernel's plan the same way.
"""
js_source(k::PreparedKernel)

Emission.emission(::JSTarget, ::typeof(js_source), k::PreparedKernel; types = nothing, name = :kernel) =
    _js_prepared_source(k; types, name)

function _js_prepared_source(k::PreparedKernel; types, kwargs...)
    S = _exact_signature(k)
    types === nothing && S !== Nothing && (types = Tuple(fieldtypes(S)))
    _with_simplify(k.simplify) do
        js_source(k.plan; types, kwargs...)
    end
end

function Emission.emission(::JSTarget, ::typeof(js_source), k::_ShapedKernel{S}; types = nothing, name = :kernel) where {S}
    target = k.target
    target isa PreparedKernel || throw(ArgumentError(
        "js_source: this kernel fills keyword arguments or defaults of its signature; " *
        "prepare it with an explicit `have` to emit it"))
    _js_prepared_source(target; types, name, shape = _js_want_names(S, target.plan))
end

# A shaped kernel's shape (positions in its flat WANT) as names of that WANT.
_js_want_names(position::Int, p::Plan) = p.want[position].name
_js_want_names(shape::Tuple, p::Plan) = map(x -> _js_want_names(x, p), shape)
_js_want_names(shape::NamedTuple, p::Plan) = map(x -> _js_want_names(x, p), shape)

_js_have_types(p::Plan, types) = _translation_input_types(p, types, "js_source")
