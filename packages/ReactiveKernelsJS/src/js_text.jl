# Text, and numbers rounded to digits, in `js_source` modules.
#
# A `String`, and the `SubString{String}` that `strip` and `split` give, is a JavaScript
# string. JavaScript counts UTF-16 units and Julia bytes, so a position in a text has no
# translation; `length` counts characters, as in Julia. A character written in the source
# (`','`) is a text of one character.
#
# `_js_call!` asks `_js_text_call` before the general table (`js.jl`). A method answers the
# calls it translates and `nothing` for every other.

_js_istext_type(T) = T === String || T === SubString{String}
_js_istext(v) = _js_istext_type(_js_type(v))

_js_text_call(ir::_JsIR, f, args, T) = nothing

# A text, or a character known while translating, as a text.
function _js_text_or_character(v)
    _js_istext(v) && return v
    v isa _JsVal && v.static && v.value isa Char && isvalid(v.value) ? _js_static(string(v.value)) : nothing
end

# The test of one character that a delimiter or the characters to strip stand for: `isspace`, a
# character, or several in a tuple or a vector. The runtime reads a text by UTF-16 unit, which a
# character above U+FFFF does not fit.
function _js_character_test(ir::_JsIR, v)
    mod = ir.fn.mod
    v isa _JsVal && v.static && v.value === isspace && return _js_rt(_js_use!(mod, :_rk_isspace), Function; ref = true)
    characters = v isa _JsTuple ? v.items : v isa _JsVal && v.static ?
        map(_js_static, v.value isa Union{Tuple,Vector{Char}} ? v.value : (v.value,)) : ()
    !isempty(characters) && all(c -> c isa _JsVal && c.static && c.value isa Char && isvalid(c.value) &&
                                     c.value <= '\uffff', characters) || return nothing
    _js_fcall(ir, _js_use!(mod, :_rk_any_of), Any[_js_static(join(c.value for c in characters))], Function)
end

# The keywords of a call by name, without those that are `nothing`. `nothing` for a name that is
# not in `known`, or a value that is `nothing` only for some inputs.
function _js_keywords(ir::_JsIR, kws, known)
    K = _js_type(kws)
    K isa Type && K <: NamedTuple && isconcretetype(K) && all(in(known), fieldnames(K)) || return nothing
    values = Dict{Symbol,Any}()
    for (k, S) in zip(fieldnames(K), fieldtypes(K))
        S === Nothing && continue
        Nothing <: S && return nothing
        values[k] = _js_function_call(ir, Core.getfield, Any[kws, _js_static(k)], S)
    end
    values
end

function _js_text_call(ir::_JsIR, f::typeof(Core.kwcall), args, T)
    length(args) >= 3 && args[2] isa _JsVal && args[2].static || return nothing
    g, positional = args[2].value, args[3:end]
    if g === split
        known = _js_keywords(ir, args[1], (:limit, :keepempty))
        return known === nothing ? nothing : _js_split(ir, positional, T; known...)
    elseif g in (round, floor, ceil, trunc)
        known = _js_keywords(ir, args[1], (:digits, :sigdigits))
        return known === nothing ? nothing : _js_round_digits(ir, g, positional, T; known...)
    end
    nothing
end

# --- splitting, stripping and searching ------------------------------------------------------

_js_text_call(ir::_JsIR, ::typeof(split), args, T) = _js_split(ir, args, T)

function _js_split(ir::_JsIR, args, T; limit = _js_static(0), keepempty = _js_static(length(args) == 2))
    length(args) in (1, 2) && _js_istext(args[1]) && T === Vector{SubString{String}} &&
        _js_isint(limit) && _js_isbool(keepempty) || return nothing
    splitter = length(args) == 1 ? _js_static(isspace) : args[2]
    delimiter = _js_text_or_character(splitter)
    delimiter === nothing && (delimiter = _js_character_test(ir, splitter))
    delimiter === nothing && return nothing
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_split), Any[args[1], delimiter, limit, keepempty], T; pure = false)
end

function _js_text_call(ir::_JsIR, f::Union{typeof(strip),typeof(lstrip),typeof(rstrip)}, args, T)
    length(args) in (1, 2) && _js_istext(args[1]) && _js_istext_type(T) || return nothing
    test = _js_character_test(ir, length(args) == 1 ? _js_static(isspace) : args[2])
    test === nothing && return nothing
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_strip),
              Any[args[1], test, _js_static(f !== rstrip), _js_static(f !== lstrip)], T)
end

function _js_text_method(ir::_JsIR, text, name, part, T)
    part = _js_text_or_character(part)
    _js_istext(text) && part !== nothing || return nothing
    mod = ir.fn.mod
    _js_rt(_js_code(mod, text, _JS_ATOM) * "." * name * "(" * _js_runtime(mod, part).code * ")", T)
end
_js_text_call(ir::_JsIR, ::typeof(occursin), args, T) =
    length(args) == 2 ? _js_text_method(ir, args[2], "includes", args[1], T) : nothing
_js_text_call(ir::_JsIR, ::typeof(contains), args, T) =
    length(args) == 2 ? _js_text_method(ir, args[1], "includes", args[2], T) : nothing
_js_text_call(ir::_JsIR, ::typeof(startswith), args, T) =
    length(args) == 2 ? _js_text_method(ir, args[1], "startsWith", args[2], T) : nothing
_js_text_call(ir::_JsIR, ::typeof(endswith), args, T) =
    length(args) == 2 ? _js_text_method(ir, args[1], "endsWith", args[2], T) : nothing

# (`===` of a `SubString` also compares where it lies in its text, which a module does not know)
function _js_text_call(ir::_JsIR, f::Union{typeof(==),typeof(!=),typeof(isequal),typeof(===),typeof(!==)}, args, T)
    length(args) == 2 && all(f in (===, !==) ? a -> _js_type(a) === String : _js_istext, args) || return nothing
    _js_infix(ir, f in (!=, !==) ? "!==" : "===", _JS_EQ, args[1], args[2], Bool)
end
# `[',', ';']`, the characters to split at or to strip
_js_text_call(ir::_JsIR, ::typeof(Base.vect), args, T) =
    !isempty(args) && all(a -> a isa _JsVal && a.static && a.value isa Char, args) ? _js_static(Char[a.value for a in args]) : nothing
_js_text_call(ir::_JsIR, ::typeof(isempty), args, T) =
    length(args) == 1 && _js_istext(args[1]) ? _js_infix(ir, "===", _JS_EQ, args[1], _js_static(""), Bool) : nothing
_js_text_call(ir::_JsIR, ::typeof(length), args, T) =
    length(args) == 1 && _js_istext(args[1]) ? _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_text_length), args, Int64) : nothing
_js_text_call(ir::_JsIR, ::typeof(repr), args, T) =
    length(args) == 1 && _js_istext(args[1]) ? _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_repr), args, String) : nothing

# A part of a text as a text of its own: the same characters.
function _js_as_string(ir::_JsIR, v)
    _js_type(v) === String && return v
    r = _js_runtime(ir.fn.mod, v)
    _js_rt(r.code, String; pure = r.pure, prec = r.prec, ref = r.ref)
end
_js_text_call(ir::_JsIR, ::Type{String}, args, T) =
    length(args) == 1 && _js_istext(args[1]) ? _js_as_string(ir, args[1]) : nothing
_js_text_call(ir::_JsIR, ::typeof(convert), args, T) =
    length(args) == 2 && args[1] isa _JsVal && args[1].static && args[1].value === String && _js_istext(args[2]) ?
    _js_as_string(ir, args[2]) : nothing

# --- numbers read from text --------------------------------------------------------------------

function _js_text_call(ir::_JsIR, f::Union{typeof(parse),typeof(tryparse)}, args, T)
    length(args) == 2 && args[1] isa _JsVal && args[1].static && _js_istext(args[2]) || return nothing
    helper = args[1].value === Float64 ? (f === parse ? :_rk_parse_float : :_rk_tryparse_float) :
        args[1].value === Int64 ? (f === parse ? :_rk_parse_int : :_rk_tryparse_int) : return nothing
    _js_fcall(ir, _js_use!(ir.fn.mod, helper), Any[args[2]], T)
end

# --- rounding to digits ----------------------------------------------------------------------------

# The function of JavaScript that rounds to an integer as Julia does in a rounding mode.
_js_rounding(mod, ::RoundingMode{:Nearest}) = _js_use!(mod, :_rk_round)
_js_rounding(mod, ::RoundingMode{:Down}) = "Math.floor"
_js_rounding(mod, ::RoundingMode{:Up}) = "Math.ceil"
_js_rounding(mod, ::RoundingMode{:ToZero}) = "Math.trunc"
_js_rounding(mod, mode) = nothing

# `round(x; digits)` and `round(x; sigdigits)`, also in a rounding mode, and `floor`, `ceil` and
# `trunc`, which are `round` in theirs.
function _js_round_digits(ir::_JsIR, f, args, T; keywords...)
    mode = f === floor ? RoundDown : f === ceil ? RoundUp : f === trunc ? RoundToZero : RoundNearest
    if f === round && length(args) == 2 && args[2] isa _JsVal && args[2].static
        mode = args[2].value
    elseif length(args) != 1
        return nothing
    end
    length(keywords) == 1 && T === Float64 && _js_isnumber(args[1]) && _js_isint(only(values(keywords))) || return nothing
    rounding = _js_rounding(ir.fn.mod, mode)
    rounding === nothing && return nothing
    operands = Any[args[1], only(values(keywords)), _js_rt(rounding, Function; ref = true)]
    haskey(keywords, :digits) && return _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_round_digits), operands, T)
    push!(operands, _js_static(_js_isint(args[1])))
    _js_fcall(ir, _js_use!(ir.fn.mod, :_rk_round_sigdigits), operands, T)
end

# --- the runtime --------------------------------------------------------------------------------------

merge!(_JS_RUNTIME, Dict{Symbol,Tuple{String,Vector{Symbol}}}(
    :_rk_text => (raw"""
function _rk_text(name, x) {
  if (typeof x !== "string")
    throw new JuliaError("ArgumentError", "the input `" + name + "` must be a string; got " + x);
}""", [:JuliaError]),
    # Julia's `isspace`. JavaScript's own class differs in U+0085, U+FEFF and the line separators.
    :_rk_isspace => (raw"""
function _rk_isspace(c) { return /[\t-\r \x85\p{Zs}]/u.test(c); }""", Symbol[]),
    :_rk_any_of => (raw"""
function _rk_any_of(characters) { return (c) => characters.includes(c); }""", Symbol[]),
    # `delimiter` is a text or the test of a character. `limit` is the most parts there can be, 0 for any number.
    :_rk_split => (raw"""
function _rk_split(x, delimiter, limit, keepempty) {
  if (delimiter === "" && x !== "") {
    const parts = Array.from(x);
    return limit > 0 && parts.length > limit ? [...parts.slice(0, limit - 1), parts.slice(limit - 1).join("")] : parts;
  }
  const parts = [];
  let start = 0;
  while (delimiter !== "" && parts.length !== limit - 1) {
    let at = start, width = 1;
    if (typeof delimiter === "string") {
      at = x.indexOf(delimiter, start);
      width = delimiter.length;
    } else while (at < x.length && !delimiter(x[at])) at++;
    if (at < 0 || at === x.length) break;
    if (keepempty || at > start) parts.push(x.slice(start, at));
    start = at + width;
  }
  if (keepempty || start < x.length) parts.push(x.slice(start));
  return parts;
}""", Symbol[]),
    :_rk_strip => (raw"""
function _rk_strip(x, drop, left, right) {
  let start = 0, stop = x.length;
  while (left && start < stop && drop(x[start])) start++;
  while (right && start < stop && drop(x[stop - 1])) stop--;
  return x.slice(start, stop);
}""", Symbol[]),
    :_rk_text_length => (raw"""
function _rk_text_length(x) { let n = 0; for (const _ of x) n++; return n; }""", Symbol[]),
    # A text as Julia's `repr` writes it, in quotes and with Julia's escapes.
    :_rk_repr => (raw"""
function _rk_repr(x) {
  const names = new Map([["\0", "0"], ["\x07", "a"], ["\b", "b"], ["\t", "t"], ["\n", "n"], ["\v", "v"], ["\f", "f"],
    ["\r", "r"], ["\x1b", "e"], ['"', '"'], ["$", "$"], ['\\', '\\']]);
  const characters = Array.from(x);
  return '"' + characters.map((c, i) => {
    const next = characters[i + 1] ?? "", hex = c.codePointAt(0).toString(16);
    if (c === "\0" && /[0-7]/.test(next)) return '\\' + "x00";
    if (names.has(c)) return '\\' + names.get(c);
    if (!/[\p{C}\p{Zl}\p{Zp}]/u.test(c)) return c;
    if (c < "\x80") return '\\' + "x" + hex.padStart(2, "0");
    return '\\' + (c.length === 1 ? "u" : "U") + hex.padStart(/[0-9a-fA-F]/.test(next) ? 4 * c.length : 1, "0");
  }).join("") + '"';
}""", Symbol[]),
    # Julia reads a float as C's `strtod` does, decimal or hexadecimal, and refuses a number that
    # overflows or vanishes, for which JavaScript's `Number` gives Infinity or 0.
    :_rk_tryparse_float => (raw"""
function _rk_tryparse_float(x) {
  const text = _rk_strip(x, (c) => /[\t-\r ]/.test(c), true, true).toLowerCase();
  if (/^[+-]?inf(inity)?$/.test(text)) return text[0] === "-" ? -Infinity : Infinity;
  if (/^[+-]?nan(\(\w*\))?$/.test(text)) return NaN;
  let y, digits;
  const hex = /^([+-]?)0x([0-9a-f]*)\.?([0-9a-f]*)(?:p([+-]?\d+))?$/.exec(text);
  if (hex && hex[2] + hex[3] !== "") {
    digits = hex[2] + hex[3];
    y = Number(BigInt("0x" + digits));
    let power = Number(hex[4] ?? 0) - 4 * hex[3].length;
    for (; power > 1000 && y !== 0 && y !== Infinity; power -= 1000) y *= 2 ** 1000;
    for (; power < -1000 && y !== 0; power += 1000) y *= 2 ** -1000;
    if (y !== 0) y *= 2 ** power;
    if (hex[1] === "-") y = -y;
  } else if (/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(text)) {
    digits = text.split("e")[0];
    y = Number(text);
  } else return null;
  return Number.isFinite(y) && (y !== 0 || !/[1-9a-f]/.test(digits)) ? y : null;
}""", [:_rk_strip]),
    :_rk_parse_float => (raw"""
function _rk_parse_float(x) {
  const y = _rk_tryparse_float(x);
  if (y === null) throw new JuliaError("ArgumentError", "cannot parse " + _rk_repr(x) + " as Float64");
  return y;
}""", [:_rk_tryparse_float, :_rk_repr, :JuliaError]),
    # An integer beyond 2^53 is not exact in JavaScript, so it raises an error.
    :_rk_tryparse_int => (raw"""
function _rk_tryparse_int(x) {
  const number = /^([+-]?)(0b[01]+|0o[0-7]+|0x[0-9a-fA-F]+|\d+)$/.exec(
    _rk_strip(x, _rk_isspace, true, true).replace(/^([+-])[\t-\r \x85\p{Zs}]+/u, "$1"));
  if (number === null) return null;
  const y = BigInt(number[1] + "1") * BigInt(number[2]);
  if (BigInt.asIntN(64, y) !== y) return null;
  if (y > 9007199254740992n || y < -9007199254740992n)
    throw new JuliaError("InexactError", "Int64(" + y + ") is beyond the integers that JavaScript holds exactly", x);
  return Number(y);
}""", [:_rk_strip, :_rk_isspace, :JuliaError]),
    :_rk_parse_int => (raw"""
function _rk_parse_int(x) {
  const y = _rk_tryparse_int(x);
  if (y !== null) return y;
  const rest = _rk_strip(x, _rk_isspace, true, false).replace(/^[+-]?[\t-\r \x85\p{Zs}]*/u, "");
  if (rest === "") throw new JuliaError("ArgumentError", "input string is empty or only contains whitespace");
  const base = { "0b": 2, "0o": 8, "0x": 16 }[rest.slice(0, 2)] ?? 10;
  const wrong = Array.from(base === 10 ? rest : rest.slice(2)).find((c) => !(c < "\x80" && parseInt(c, 36) < base));
  if (wrong === undefined && rest.length > (base === 10 ? 0 : 2))
    throw new JuliaError("OverflowError", "overflow parsing " + _rk_repr(x));
  throw new JuliaError("ArgumentError", wrong === undefined ? "premature end of integer: " + _rk_repr(x) :
    _rk_isspace(wrong) ? "extra characters after whitespace in " + _rk_repr(x) :
    "invalid base " + base + " digit '" + wrong + "' in " + _rk_repr(x));
}""", [:_rk_tryparse_int, :_rk_strip, :_rk_isspace, :_rk_repr, :JuliaError]),
    # Julia's own steps (`_round_digits` in Base): scale by a power of ten, round, scale back. The
    # power is read from a decimal literal, because `10 ** 23` is not exact in every engine.
    :_rk_round_digits => (raw"""
function _rk_round_digits(x, digits, rounding) {
  if (!Number.isFinite(x)) return x;
  const scale = Number("1e" + Math.abs(digits)), root = 10 ** (digits / 2);
  const y = digits < 0 ? rounding(x / scale) * scale : Number.isFinite(scale) ? rounding(x * scale) / scale :
    rounding(x * root * root) / root / root;
  if (Number.isFinite(y) || digits >= 0 || x === 0) return Number.isFinite(y) ? y : x;
  return x > 0 ? (rounding === Math.ceil ? Infinity : 0) : rounding === Math.floor ? -Infinity : -0;
}""", Symbol[]),
    # Julia counts the digits before the point with `floor(log10(abs(x)))`. Just below a power of ten
    # the logarithm rounds to that power's, so one digit more is counted. `Math.log10` rounds
    # elsewhere, so the distance to the power, from 21 exact digits, decides. An `Int64` is counted
    # exactly.
    :_rk_round_sigdigits => (raw"""
function _rk_round_sigdigits(x, sigdigits, rounding, integer) {
  if (!Number.isFinite(x)) return x;
  let digits = 0;
  if (x !== 0) {
    const [leading, exponent] = Math.abs(x).toExponential(20).split("e");
    digits = Number(exponent) + 1;
    const below = Number(10n ** 21n - BigInt(leading.replace(".", ""))) / 1e21;
    if (!integer && digits - below / Math.LN10 === digits) digits++;
  }
  return _rk_round_digits(x, sigdigits - digits, rounding);
}""", [:_rk_round_digits])))
