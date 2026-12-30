# Operands that a later operand of the same expression changes.
#
# Julia evaluates the operands of an expression in order. `f(a, (a = ones(n); 1.0))`
# passes the array that `a` named first, and `f(a, (a[1] = 7.0; 1.0))` passes one
# array, with the write in it. The C++ local of an array operand is a reference
# to the local it is read from (`auto&& rk_argument = rk_a;`), so it sees the
# write, but `rk_a = …;` would change which array it is. An operand whose name a
# later one assigns therefore gets a local of its own (`_cpp_keep!`). In the
# portable runtime that is a second handle to the same array. The exception
# runtime frees the first array at the assignment, so there it is a copy, and a
# write into that array by a later operand is refused, as in a loop over an
# array whose name its body assigns (`_cpp_loop_array!`).

# The operands of one expression in Julia's order of evaluation, and the
# exception runtime's copies of the earlier ones.
struct _CppOperandOrder
    operands::Vector{Any}
    copied::Vector{_CppTakenView}
end
# `nothing` where no operand assigns a name: then none needs a local of its own.
_cpp_operand_order(operands) = any(_cpp_assigns_name, operands) ?
    _CppOperandOrder(Any[operands...], _CppTakenView[]) : nothing
_cpp_is_keyword(x) = Meta.isexpr(x, (:parameters, :kw))
function _cpp_call_keywords(ctx, arguments)
    keywords = Pair{Symbol,Any}[_cpp_keyword_argument(ctx, x) for x in arguments if Meta.isexpr(x, :kw)]
    for x in arguments
        Meta.isexpr(x, :parameters) && append!(keywords, [_cpp_keyword_argument(ctx, k) for k in x.args])
    end
    keywords
end
# Whether `ex` may assign any name itself, outside a nested function.
_cpp_assigns_name(ex) = ex isa Expr && !(ex.head in (:function, :(->))) &&
    (ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && !Meta.isexpr(ex.args[1], :ref) ||
     any(_cpp_assigns_name, _assignment_children(ex)))

# Whether `ex` may assign a name or write an entry of an array, outside a nested function: by an
# assignment (`=`, `+=`, `.=`, …) or by a function whose name ends in `!`.
_cpp_assigns(ex) = ex isa Expr && !(ex.head in (:function, :(->))) &&
    (endswith(String(ex.head), '=') || Meta.isexpr(ex, :call) && _cpp_writes_by_name(ex.args[1]) ||
     any(_cpp_assigns, _assignment_children(ex)))
_cpp_writes_by_name(f) = f isa Symbol ? endswith(String(f), '!') : f isa GlobalRef && _cpp_writes_by_name(f.name)

# The values of a call's arguments, computed in `steps`, positions in `[positional; keywords]`:
# those of `positional`, and `keywords` with their values. A value that always throws ends it.
function _cpp_values_in_order!(ctx, positional, keywords, steps)
    listed = Any[positional; last.(keywords)]
    order = _cpp_operand_order(listed[steps])
    given = Vector{Vector{Any}}(undef, length(listed))
    for (place, step) in enumerate(steps)
        x = listed[step]
        if step <= length(positional) && Meta.isexpr(x, :..., 1)
            values = _cpp_splat!(ctx, x)
            values isa Vector || return values
            given[step] = Any[_cpp_keep!(ctx, value, order, place) for value in values]
        else
            value = _cpp_argument!(ctx, _cpp_keep!(ctx, _cpp_expr(ctx, x), order, place), false)
            _cpp_is_bottom(value) && return value
            given[step] = Any[value]
        end
    end
    # A later argument may write what an earlier one views.
    _cpp_check_kept(ctx, order)
    args = Any[_cpp_current(ctx, a) for i in eachindex(positional) for a in given[i]]
    args, Pair{Symbol,Any}[first(k) => _cpp_current(ctx, only(given[length(positional)+i])) for (i, k) in enumerate(keywords)]
end

# An operand that is translated already, in an expression that is not.
struct _CppEvaluated
    value::Any
end

# `value`, the `j`th operand of `order`, as Julia's expression reads it once the
# later operands have run. `read` tells that no C++ local holds it yet: its code
# would run after theirs. `written` tells that the expression writes into it.
_cpp_keep!(ctx, value, ::Nothing, j; read = false, written = false) = value
_cpp_keep!(ctx, value, order::_CppOperandOrder, j; read = false, written = false) = value
function _cpp_keep!(ctx, value::_CppValue, order::_CppOperandOrder, j; read = false, written = false)
    T, later = value.T, @view order.operands[j+1:end]
    # The exception runtime reads a record that holds an array where it lies (`_cpp_reference`).
    record = !_cpp_is_portable(ctx) && !_stored_array(T) && _cpp_holds_array(T)
    !isempty(value.code) && value.literal === nothing && !_cpp_is_bottom(value) && T !== Nothing &&
        any(_cpp_assigns_name, later) || return value
    if read
        _cpp_is_local_name(ctx, value.code) || (value = _cpp_argument!(ctx, value, false))
    else
        # Any other operand's local is a copy already (`_cpp_argument!`).
        _stored_array(T) || _cpp_is_table(T) || record || return value
    end
    name = _cpp_assigned_later(ctx, value.code, later)
    name === nothing && return value
    shown = "`" * string(_cpp_authored_name(name)) * "`"
    _cpp_is_table(T) && _cpp_error(ctx, "an expression reads the table ", shown, " and then assigns ", shown,
        " another one in a later operand; only one name may hold a table. Give the new table another name")
    record && _cpp_error(ctx, "an expression reads ", shown, ", a tuple that holds an array, and then assigns ", shown,
        " another one in a later operand. The exception runtime frees the first one there. Give the new tuple ",
        "another name, or use `runtime = :portable`, which keeps it")
    any(x -> name in _cpp_pushed_names!(Set{Symbol}(), x), later) && _cpp_error(ctx, "an expression reads ", shown,
        " and then both lengthens it with `push!` and assigns ", shown, " another array in a later operand, ",
        "which is not translated; give the new array another name")
    # Julia reads the length for `end` where `end` stands, through the name.
    read && any(_cpp_mentions_end, later) && _cpp_error(ctx, "an index assigns ", shown, ", the array it is an index ",
        "of, another array and reads `end`, which Julia takes from the new one; not translated. Give the new array ",
        "another name")
    kept = _cpp_name!(ctx, :kept)
    if _cpp_is_portable(ctx) || !_stored_array(T) || T <: AbstractRange
        _cpp_line!(ctx, "auto $kept = $(value.code);")
        # Two names hold the storage now, so no later reader takes it.
        _cpp_end_expiry!(ctx, value)
        _cpp_end_field_expiry!(ctx, value)
        return _CppValue(kept, T, value.owned)
    end
    written && _cpp_error(ctx, "an expression writes into ", shown, ", and one of its operands assigns ", shown,
        " another array. Julia writes into the first array, which the exception runtime frees there. Give the new ",
        "array another name, or use `runtime = :portable`, which keeps the array")
    text = _cpp_computes_array(value.code) && !_cpp_points(ctx, value.code) ? value.code :
        "rk_cpp::copy(" * value.code * ")"
    _cpp_took_view!(ctx, (text,), _cpp_view_roots(ctx, value.code); copied = true)
    _cpp_line!(ctx, "auto $kept = $text;")
    delete!(ctx.ownership.views.known, text)
    copied = _cpp_one_view(ctx, kept)
    if copied !== nothing
        push!(order.copied, copied)
        push!(ctx.ownership.views.kept, copied)
    end
    _CppValue(kept, T, false)
end
# A value that no C++ local holds reads the arrays it was made from later, in
# the loop or product it becomes part of: each of them is such an operand.
const _CppReadsLater = Union{_CppBroadcast,_CppBroadcastScalar,_CppLazyArray,_CppZip}
_cpp_with_arrays(f, x::_CppBroadcast) = _CppBroadcast(x.f, Any[f(a) for a in x.args])
_cpp_with_arrays(f, x::_CppBroadcastScalar) = _CppBroadcastScalar(f(x.value))
_cpp_with_arrays(f, x::_CppLazyArray) = _CppLazyArray(f(x.broadcast), x.T)
_cpp_with_arrays(f, x::_CppZip) = _CppZip([f(part) for part in x.parts])
_cpp_with_arrays(f, x::_CppTransposed) = _cpp_transposed_of(x, f(_cpp_transposed_parent(x)))
_cpp_with_arrays(f, x::_CppSlices) = _CppSlices(f(x.matrix), x.axis, x.position, x.T)
_cpp_keep!(ctx, x::Union{_CppReadsLater,_CppTransposed,_CppSlices}, order::_CppOperandOrder, j;
           read = false, written = false) = _cpp_with_arrays(a -> _cpp_keep!(ctx, a, order, j; written), x)
# A view's copy in a dotted call that a later operand's write has passed is taken again.
_cpp_current(ctx, x::_CppReadsLater, name = nothing) = isempty(ctx.ownership.views.lost) ? x :
    _cpp_with_arrays(a -> _cpp_current(ctx, a), x)

# Whether an index reads the `end` of its own array: a nested index has its own.
_cpp_mentions_end(ex) = ex === :end || ex isa Expr && ex.head !== :ref && any(_cpp_mentions_end, ex.args)

# The source's name of a local that `code` reads through and that one of the
# operands `later` may assign, or `nothing`.
function _cpp_assigned_later(ctx, code, later)
    through = _cpp_trace(ctx, code).names
    found = Symbol[name for (name, held) in ctx.locals if name isa Symbol && held isa _CppValue &&
        (held.code == code || held.code in through) && any(x -> _cpp_rebinds(x, name), later)]
    isempty(found) ? nothing : minimum(found)
end
_cpp_check_kept(ctx, ::Nothing) = nothing
_cpp_check_kept(ctx, order::_CppOperandOrder) =
    all(view -> view.current, order.copied) ? nothing : _cpp_kept_error(ctx)
_cpp_kept_error(ctx) =
    _cpp_error(ctx, "an operand of an expression names an array, and a later operand both writes entries of that ",
        "array and assigns its name another array. The exception runtime frees the first array there. Give the new ",
        "array another name, pass `copy(x)` for the entries before the later operand, or use `runtime = :portable`, ",
        "which keeps the array")

# `target = source`, whose `value` is translated. Julia evaluates `a[i] = x` as
# `x`, then `a`, then `i`. The C++ store is one call, whose arguments run in any
# order, so `x` is held first where it may change what the target reads, or the
# index what `x` reads.
function _cpp_assign_in_order!(ctx, target, source, value)
    Meta.isexpr(target, :ref) && value isa _CppValue && !isempty(value.code) && value.literal === nothing &&
        !_cpp_is_bottom(value) || return _cpp_assign!(ctx, target, value)
    indices = @view target.args[2:end]
    any(_cpp_assigns_name, indices) || _cpp_assigns_name(source) && _cpp_reads_assigned(target, source) ||
        _cpp_may_write(value.code) && any(_cpp_reads_storage, indices) || return _cpp_assign!(ctx, target, value)
    order = _cpp_operand_order(Any[source; indices])
    fresh = value.code in ctx.ownership.fresh
    held = _cpp_argument!(ctx, _cpp_keep!(ctx, value, order, 1), false)
    # Nothing but this store reads the local, so a slice store needs no copy of it.
    fresh && push!(ctx.ownership.fresh, held.code)
    result = _cpp_assign!(ctx, target, held)
    _cpp_check_kept(ctx, order)
    result
end
# Whether `ex` reads a name that `source` may assign.
_cpp_reads_assigned(ex, source) = ex isa Symbol ? _cpp_rebinds(source, ex) :
    ex isa Expr && any(x -> _cpp_reads_assigned(x, source), ex.args)
# Whether C++ code may store into an array: it runs statements, or calls a
# function that receives the context.
_cpp_may_write(code) = occursin("rk_context", code) || occursin("[&]", code)
# Whether the index `ex` reads more than names and numbers.
_cpp_reads_storage(ex) = ex isa Expr && !(ex.head === :call && ex.args[1] in (:+, :-, :*, :(:)) &&
    !any(_cpp_reads_storage, @view ex.args[2:end]))
