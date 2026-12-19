# `findfirst(f, x)` and the position it gives, an `Int64` or `nothing`
# (`Union{Nothing,Int64}`), as Julia's `findfirst` of a vector gives it.
#
# A position of a vector is at least 1, so one `int64_t` holds it, with 0 for
# `nothing`. Only `findfirst` gives such a value: no other `Int64`, which may
# be 0, is ever held in this representation (a conditional whose arms are a
# position and another integer refuses, as arms of two types do). Each reading
# of it is decided where it is read, as Julia decides it at run time:
#
# - a test against `nothing` (`===`, `!==`, `==`, `!=`, `isnothing`, `isa`)
#   compares it with 0 (`_cpp_type_test`);
# - `==`, `!=` and `isequal` with a number, and `===` and `!==` with an
#   `Int64`, are false for `nothing`, as Julia's fallback to `===` is, and
#   otherwise compare the position;
# - a vector's index (`v[z]`, `v[z] = y`) of `nothing` is Julia's
#   `ArgumentError` ("invalid index"), raised before the entry is read or the
#   stored value converted (`_cpp_present_index`); other indices refuse;
# - arithmetic, comparisons by order and conversions of `nothing` are Julia's
#   MethodError, here an error of status 10 (`_cpp_present_number`).
#
# Julia narrows a position's type after a test, so code that runs only where
# it is not `nothing` reads an `Int64`. A conditional's arm that runs only
# there reads it as one (`_cpp_narrowed`). Elsewhere, as after
# `z === nothing && continue`, the translation keeps the representation and
# checks it again where it is used as above; the check of a position already
# tested cannot fail. Any other Base call of a position refuses rather than
# read the representation as a number.

_cpp_is_optional_index(T::Type) = T === Union{Nothing,Int64}
_cpp_is_optional_index(v::_CppValue) = _cpp_is_optional_index(v.T)
_cpp_is_optional_index(_) = false

# `findfirst(f, x)` of a vector or a range: the position of the first entry
# for which `f` is true, `f` of each entry in order until one is, as Julia's
# `findnext` loop; 0 for `nothing` when none is. `f` must return a Bool, as
# Julia requires.
@_record_source function _cpp_find_first(f, x)
    n = length(x)
    i = 1
    found = 0
    while found == 0 && i <= n
        if f(x[i])
            found = i
        end
        i += 1
    end
    return found
end

# The collection `x` that `search(f, x)`, `findfirst` or `findall`, reads
# entry by entry, or an error where this call is not translated.
function _cpp_searched(ctx, search, f, x)
    x isa _CppBroadcast && (x = _cpp_materialize(ctx, x))
    f isa _CppValue && _cpp_error(ctx, "`", search, "` of a runtime callable is not translated yet; ",
                                  "of a function known while translating (`iszero`, `==(0)`, `v -> v > 0`) it is")
    x isa _CppValue && _cpp_entry_vector(x.T) ||
        _cpp_error(ctx, "`", search, "` over a ", _cpp_operand_type(x), " is not translated yet; over a numerical ",
                   "vector or unit range, a vector of text or a categorical column it is ",
                   "(of a matrix Julia gives a `CartesianIndex`)")
    x
end

# The translation of `findfirst(f, x)`, or `nothing` for another call.
function _cpp_findfirst(ctx, args)
    length(args) == 2 || return nothing
    f, x = args
    x = _cpp_searched(ctx, findfirst, f, x)
    found = _cpp_value(ctx, _cpp_call(ctx, _cpp_find_first, Any[f, x]))
    _cpp_is_bottom(found) && return found
    _CppValue(found.code, Union{Nothing,Int64})
end

# The translation of `findall(v)` of a vector of Booleans and `findall(f, x)`
# of a vector or a range, or `nothing` for another call: a fresh vector of the
# positions, `Int64`s from 1 in order, where the entry, or `f` of it, is true.
# As Julia's `findall(f, x)` is `findall(f.(x))`, `f` is called once for each
# entry, in order, before a position is stored; `_cpp_selected` then counts the
# true entries and stores their positions, as for a mask `v[mask]`. The number
# of positions is the data's.
function _cpp_findall(ctx, args)
    length(args) in (1, 2) || return nothing
    if length(args) == 2
        f, x = args
        x = _cpp_searched(ctx, findall, f, x)
        tested = _cpp_value(ctx, _cpp_call(ctx, _cpp_mapped, Any[f, x]))
        _cpp_is_bottom(tested) && return tested
    else
        tested = only(args)
        tested isa _CppBroadcast && (tested = _cpp_materialize(ctx, tested))
    end
    tested isa _CppValue && tested.T <: AbstractVector && eltype(tested.T) === Bool ||
        _cpp_error(ctx, "`findall` needs a Boolean for each entry of a vector, got a ", _cpp_operand_type(tested),
                   length(args) == 2 ? " of the function's values" : "",
                   "; `findall(mask)` of a vector of Booleans and `findall(f, x)` of a function giving one are translated")
    _cpp_call(ctx, _cpp_selected, Any[tested])
end

# A position Julia uses as an index: `nothing` there is Julia's
# `ArgumentError` from `to_index`.
function _cpp_present_index(ctx, v::_CppValue)
    _cpp_present!(ctx, v, ArgumentError, "invalid index: nothing of type Nothing")
end
# A position Julia passes to `f`, which has no method for `nothing`: Julia's
# MethodError, an error of status 10 as the empty reductions' (`_CPP_EMPTY_REDUCTION`).
function _cpp_present_number(ctx, f, args, v::_CppValue)
    types = join(("::" * string(_cpp_is_optional_index(a) ? Nothing : _cpp_operand_type(a)) for a in args), ", ")
    _cpp_present!(ctx, v, ErrorException, "MethodError: no method matching $(f)($types)")
end
# The position `v` holds, as an `Int64`, after a check that it is not
# `nothing`, which throws `E(message)`.
function _cpp_present!(ctx, v::_CppValue, E, message)
    position = v.code
    if !_cpp_is_local_name(ctx, position)
        position = _cpp_name!(ctx, :position)
        _cpp_line!(ctx, "const int64_t $position = $(v.code);")
    end
    failure = _cpp_exception(ctx, E, Any[_cpp_literal(ctx, message)])
    _cpp_guard!(ctx, "$position == 0", failure.code, failure.code)
    _CppValue(position, Int64)
end

# Arithmetic, order and conversions read a position as a number.
const _CPP_POSITION_ARITHMETIC = (+, -, *, /, <, <=, >, >=, min, max, ^, div, rem, mod, abs, float)
# A call of `f` with a position among `args`, as the comment at the top of
# this file reads it, or `nothing` for a call that binds the position to the
# formals of a translated body (a recorded or authored source, a kernel) or
# returns it (`identity`).
function _cpp_optional_index_call(ctx, f, args)
    if f in (==, !=, isequal, ===, !==) && length(args) == 2
        i = findfirst(_cpp_is_optional_index, args)
        other = _cpp_value(ctx, args[3 - i])
        (f in (===, !==) ? other.T === Int64 : other.T <: Real && !_cpp_is_optional_index(other.T)) ||
            _cpp_error(ctx, "`", f, "` of a position `findfirst` gives and a ", other.T, " is not translated yet; ",
                       "of a position and ", f in (===, !==) ? "an Int64" : "a number", " it is")
        position = _cpp_value(ctx, args[i])
        if !_cpp_is_local_name(ctx, position.code)
            held = _cpp_name!(ctx, :position)
            _cpp_line!(ctx, "const int64_t $held = $(position.code);")
            position = _CppValue(held, position.T)
        end
        operands = Any[_CppValue(position.code, Int64), other]
        i == 2 && reverse!(operands)
        equal = _cpp_boolean(ctx, _cpp_call(ctx, f === isequal ? isequal : (==), operands))
        test = "(" * position.code * " != 0 && " * equal * ")"
        return _CppValue(f in (!=, !==) ? "(!" * test * ")" : test, Bool)
    end
    if f in _CPP_POSITION_ARITHMETIC || (f isa Type && f <: Number)
        present = Any[_cpp_is_optional_index(a) ? _cpp_present_number(ctx, f, args, a) : a for a in args]
        return _cpp_call(ctx, f, present)
    end
    # `identity` returns it; a vector's `getindex` checks it (`_cpp_present_index`).
    f in (identity, getindex) && return nothing
    if f isa Function && Base.moduleroot(parentmodule(f)) in (Base, Core)
        _cpp_error(ctx, "`", f, "` of the position `findfirst` gives, which may be `nothing`, is not ",
                   "translated yet; test it against `nothing`, index with it or compute with it")
    end
    nothing
end

# The local holding a position that `condition`, as the source writes it,
# tests against `nothing` (`z === nothing`, `isnothing(z)`, `!(z isa Nothing)`
# and the like), with whether the condition holds where it is `nothing`; or
# `nothing` for any other condition.
function _cpp_nothing_test(ctx, condition)
    condition = _cpp_condition_source(condition)
    # A kernel's body names Base's functions and `nothing` by `GlobalRef`
    # (`Base.:!==`, `Core.nothing`), a source by name or value.
    resolved(x) = x isa GlobalRef ? (isdefined(x.mod, x.name) ? getfield(x.mod, x.name) : x) : x
    is(x, f) = resolved(x) === f || x === nameof(f)
    holds = true
    while Meta.isexpr(condition, :call, 2) && is(condition.args[1], !)
        holds = !holds
        condition = condition.args[2]
    end
    Meta.isexpr(condition, :call) || return nothing
    f, operands = condition.args[1], condition.args[2:end]
    absent(x) = x === :nothing || resolved(x) === nothing
    name = if is(f, isnothing) && length(operands) == 1
        only(operands)
    elseif any(g -> is(f, g), (===, ==, !==, !=)) && length(operands) == 2 && any(absent, operands)
        any(g -> is(f, g), (!==, !=)) && (holds = !holds)
        absent(operands[2]) ? operands[1] : operands[2]
    elseif is(f, isa) && length(operands) == 2 && (operands[2] === :Nothing || resolved(operands[2]) === Nothing)
        operands[1]
    else
        return nothing
    end
    name isa Symbol && _cpp_is_optional_index(get(ctx.locals, name, nothing)) || return nothing
    name, holds
end
# `lower()` for the arm of a conditional on `condition` that runs where the
# condition is `holds`. Where that arm runs only if a local position is not
# `nothing`, and assigns no new value to it, the arm reads it as the `Int64`
# it is, as Julia's inference narrows it: `z === nothing ? 0 : z` is an
# `Int64`. An arm that assigns the local keeps it a position, so no other
# integer is stored in its representation.
function _cpp_narrowed(lower, ctx, condition, arm, holds::Bool)
    tested = _cpp_nothing_test(ctx, condition)
    tested === nothing && return lower()
    name, absent = tested
    (absent == holds || _cpp_assigns(arm, name)) && return lower()
    position = ctx.locals[name]
    ctx.locals[name] = _CppValue(position.code, Int64, position.owned)
    try
        lower()
    finally
        ctx.locals[name] = position
    end
end
