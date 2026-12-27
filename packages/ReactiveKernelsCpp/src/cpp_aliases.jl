# Two names of one array, and arrays in tuples, in the exception runtime.
#
# That runtime's array is a `std::vector`, held by one C++ local or by one
# tuple. Julia's `v = fill!(out, x)` gives the array `out` a second name, so
# `v` is a C++ reference to the vector that `out` holds, and a write through
# either name is read through both. A reference stays with its vector, and a
# C++ assignment replaces the vector's entries, which every reference to it
# then reads. So a name that shares its array is assigned no other one, and an
# existing local is not assigned an array that another name keeps; both refuse.
# The portable runtime's arrays are handles, which it copies as Julia does.
#
# `objects` records, for each C++ reference, the local or the field of one
# that it refers to, or `nothing` where that is chosen while the program runs.
# It also records the expressions that evaluate to such a reference: the arm of
# a conditional that returns an outer array, and a conditional of two such arms.

_cpp_field_parts(code) = match(r"^std::get<([0-9]+)>\((.*)\)$", code)
# Whether `code` names existing storage: a local, or a field of one.
function _cpp_is_lvalue(ctx, code)
    part = _cpp_field_parts(code)
    part === nothing || return _cpp_is_lvalue(ctx, part[2])
    _cpp_is_local_name(ctx, code) || haskey(ctx.ownership.views.objects, code)
end
# The local, or the field of one, that `code` refers to, or `nothing`.
function _cpp_object(ctx, code)
    part = _cpp_field_parts(code)
    part === nothing || return (whole = _cpp_object(ctx, part[2]);
        whole === nothing ? nothing : "std::get<$(part[1])>($whole)")
    get(ctx.ownership.views.objects, code, _cpp_is_local_name(ctx, code) ? code : nothing)
end
# Records that the expression `code` evaluates to a reference to `object`.
function _cpp_note_reference!(ctx, code, object)
    views = ctx.ownership.views
    held = _cpp_trace(ctx, object)
    views.objects[code] = object
    views.known[code] = _cpp_named(held, held.names)
    nothing
end
_cpp_object_root(object) = (part = _cpp_field_parts(object); part === nothing ? object : _cpp_object_root(part[2]))
_cpp_is_part(object, whole) = object == whole ||
    (part = _cpp_field_parts(object); part !== nothing && _cpp_is_part(part[2], whole))
_cpp_overlaps(a, b) = a !== nothing && b !== nothing && (_cpp_is_part(a, b) || _cpp_is_part(b, a))
_cpp_makes_array(ctx, code) = _cpp_is_new_array(ctx, code) || _cpp_computes_array(code) ||
    startswith(code, "std::make_tuple(")
# Records what the C++ local `name` refers to, once `codes` initialize it.
function _cpp_note_object!(ctx, name, reference, codes, block)
    _cpp_is_portable(ctx) && return nothing
    objects = ctx.ownership.views.objects
    if !reference || isempty(codes) || block !== nothing && _cpp_makes_array(ctx, first(codes)) &&
            !_cpp_is_lvalue(ctx, first(codes))
        delete!(objects, name)
    else
        object = objects[name] = block !== nothing && length(codes) == 1 ? _cpp_object(ctx, only(codes)) : nothing
        # A name refers to this storage from here on (`_cpp_ends_in_tuple`).
        object === nothing || delete!(ctx.ownership.temporaries, _cpp_object_root(object))
    end
    nothing
end

# Whether the array or tuple `value` holds an array that its name may write.
_cpp_owns_array(value) = value isa _CppValue && value.T isa Type && _cpp_holds_array(value.T) &&
    _cpp_owned_differs(value.T, value.owned, _cpp_borrowed(value.T))
# Whether a new name for `value` is a reference to the storage that holds it.
function _cpp_is_shared(ctx, value)
    !_cpp_is_portable(ctx) && _cpp_owns_array(value) && _cpp_is_lvalue(ctx, value.code) || return false
    _cpp_object(ctx, value.code) === nothing && _cpp_error(ctx, "a second name of an array that is chosen while the ",
        "program runs is not translated by the exception runtime; `runtime = :portable` translates it")
    true
end
# Arrays and what holds them pass by reference, so that a callee writes them.
_cpp_reference(ctx, T) = _stored_array(T) || _cpp_is_table(T) || !_cpp_is_portable(ctx) && _cpp_holds_array(T) ?
    "auto&& " : "auto "

# What else holds an array that later code reads, beside the name `name`: each
# as its description and its C++ expression. The other names of the scope, and
# what no name reaches here: a name that an inner scope declares anew, which the
# code after that scope reads, and an earlier value of a tuple being built.
const _CPP_HIDDEN_KEY = gensym(:cpp_hidden_holders)
function _cpp_holders(ctx, name)
    holders = Tuple{String,String}[("`$(_cpp_authored_name(other))`", v.code) for (other, v) in ctx.locals
                                   if other !== name && _cpp_lasting_name(other) && _cpp_is_holder(v)]
    append!(holders, get(ctx.locals, _CPP_HIDDEN_KEY, ()))
end
_cpp_is_holder(v) = v isa _CppValue && v.T isa Type && _cpp_holds_array(v.T)
# Keeps `value` among the holders of `ctx` and of the scopes in it.
function _cpp_hide!(ctx, description, value)
    _cpp_is_portable(ctx) || !_cpp_is_holder(value) ||
        (ctx.locals[_CPP_HIDDEN_KEY] = Tuple{String,String}[get(ctx.locals, _CPP_HIDDEN_KEY, ())...; (description, value.code)])
    nothing
end
# Removes the name `name`, which the scope of `ctx` declares anew.
function _cpp_shadow!(ctx, name)
    _cpp_hide!(ctx, "the outer `$(_cpp_authored_name(name))`", get(ctx.locals, name, nothing))
    delete!(ctx.locals, name)
end
# Declares the name `name` anew in the scope of `ctx`, for `value`.
_cpp_declare_local!(ctx, name, value) = (_cpp_shadow!(ctx, name); ctx.locals[name] = value)

# Checks the assignment of `value` to `name` against the other names of either
# array. Returns the local where it already holds `value`, as in
# `out = fill!(out, x)`, or `nothing` where the assignment is still to be made.
function _cpp_check_aliases(ctx, name, value)
    old = get(ctx.locals, name, nothing)
    # A new local refers to the array (`_cpp_bind!`).
    old isa _CppValue || haskey(ctx.pending, name) || return nothing
    source = _cpp_is_shared(ctx, value) ? _cpp_object(ctx, value.code) : nothing
    held = _cpp_owns_array(old) ? _cpp_object(ctx, old.code) : nothing
    if source !== nothing && source == held
        # An expression still has its effects.
        _cpp_is_local_name(ctx, value.code) || _cpp_field_parts(value.code) !== nothing || _cpp_line!(ctx, value.code * ";")
        return old
    end
    for (other, code) in _cpp_holders(ctx, name)
        object = _cpp_object(ctx, code)
        _cpp_overlaps(object, source) && _cpp_error(ctx, "owned-array alias assignment `", _cpp_authored_name(name),
            "` is not translated yet: ", other, " holds the same array, and the exception ",
            "runtime shares an array only with a name that is new there. Use a new name, or `runtime = :portable`")
        _cpp_overlaps(object, held) && _cpp_error(ctx, "assigning `", _cpp_authored_name(name),
            "` another array while ", other, " holds its first one is not translated yet by ",
            "the exception runtime. Give the new array another name, or use `runtime = :portable`")
    end
    nothing
end

# The value of a body that returns an array, or a tuple holding one, from
# outside it: the caller's own array, not a copy of it. The body runs here, as
# a statement, and its value is the storage it returned. A `lazy` body, an arm
# that runs only on its path, stays an expression, which evaluates to a reference.
# `order` is the count of locals before the body. `nothing` where the body
# returns storage of its own, whose value C++ copies or moves out. Which array
# a body returns must be known while translating.
function _cpp_returned_alias!(ctx, lines, returned, order; lazy = false, what)
    _cpp_is_portable(ctx) && return nothing
    values = [v for v in returned if v isa _CppValue && v.T !== Nothing && v.T !== Union{}]
    any(_cpp_owns_array, values) || return nothing
    outside(v) = _cpp_owns_array(v) && _cpp_is_lvalue(ctx, v.code) &&
        (object = _cpp_object(ctx, v.code); object === nothing ||
         get(ctx.ownership.views.made, _cpp_object_root(object), 0) <= order)
    any(outside, values) || return nothing
    objects = unique(Any[_cpp_owns_array(v) ? _cpp_object(ctx, v.code) : nothing for v in values])
    length(objects) == 1 && only(objects) !== nothing || _cpp_error(ctx, "returning an existing owned-array alias from ",
        what, " is not translated yet where it may return another array")
    T, object = first(values).T, only(objects)
    owned = _cpp_common_owned(T, [v.owned for v in values])
    code = _cpp_wrap(ctx, lines, T; returned = "auto&")
    lazy && return (_cpp_note_reference!(ctx, code, object); _CppValue(code, T, owned))
    _cpp_line!(ctx, code * ";")
    _CppValue(object, T, owned)
end
# The conditional `code` of two arrays: a reference where both arms are one to
# the same array. An arm that never returns takes the other's type (`_cpp_bottom_as`).
function _cpp_note_conditional_alias!(ctx, code, left, right)
    shared = [_cpp_is_shared(ctx, v) for v in (left, right)]
    any(shared) || return nothing
    object = _cpp_object(ctx, left.code)
    all(shared) && object == _cpp_object(ctx, right.code) || _cpp_error(ctx, "returning an existing owned-array alias ",
        "from one arm of a conditional is not translated yet where the other gives another array; copy it ",
        "(`copy(x)`), or use `runtime = :portable`")
    _cpp_note_reference!(ctx, code, object)
end

# A tuple holds its arrays as vectors of its own. An array that nothing else
# reads any more moves into the tuple, which may then write it. Any other is
# copied, and the copy is read-only: a read of it after a write to the array
# it was taken from, which Julia's tuple would show, is refused as that of a
# view's copy is (`cpp_views.jl`). `last` tells for each value whether the
# tuple is the last to read its name.
function _cpp_held_tuple!(ctx, values, last = _ -> false)
    (_cpp_is_portable(ctx) || !any(v -> _cpp_holds_array(v.T), values)) && return _cpp_tuple(values)
    storages = [_cpp_holds_array(v.T) ? _cpp_view_roots(ctx, v.code) : Set{String}() for v in values]
    alone(i) = all(j -> i == j || isdisjoint(storages[i], storages[j]), eachindex(values))
    fields = map(eachindex(values)) do i
        v = values[i]
        _cpp_holds_array(v.T) || return v
        last(i) && alone(i) && return _CppValue("std::move($(v.code))", v.T, v.owned)
        code = _cpp_array_copies(ctx, v)
        name = _cpp_name!(ctx, :tuple_copy)
        _cpp_line!(ctx, "auto $name = $code;")
        view = _cpp_same_view(ctx, true, storages[i], true)
        ctx.ownership.views.bindings[name].held =
            _CppHeld(; storage = Set([name]), taken = [view], names = Set([name]), view)
        _CppValue("std::move($name)", v.T, _cpp_borrowed(v.T))
    end
    tuple = _cpp_tuple(fields)
    name = _cpp_name!(ctx, :tuple)
    _cpp_line!(ctx, "auto $name = $(tuple.code);")
    # No name of the source holds this one yet, so another tuple may take it.
    push!(ctx.ownership.temporaries, name)
    _CppValue(name, tuple.T, tuple.owned)
end
# Refuses a write to `array`, which its name only reads.
function _cpp_refuse_write(ctx, array)
    # No port of the exception runtime is a tuple, so a tuple there was built here.
    object = _cpp_is_portable(ctx) ? nothing : _cpp_object(ctx, array.code)
    object === nothing || _cpp_field_parts(object) === nothing || _cpp_error(ctx, "writing an array of a tuple is not ",
        "translated yet by the exception runtime where another name may hold that array too: the tuple holds a copy, ",
        "and that name would miss the write. Write the array before the tuple is made, hold `copy(x)` in it, ",
        "or use `runtime = :portable`")
    _cpp_error(ctx, "writing a borrowed input is not permitted; allocate an owned result")
end
# The code that copies the array `value`, or a tuple field by field: a field
# may be a view, and the tuple holds vectors only.
function _cpp_array_copies(ctx, value)
    T = value.T
    if T <: Union{Tuple,NamedTuple}
        parts = [_CppValue(_cpp_field_code(value.code, i), fieldtype(T, i)) for i in 1:fieldcount(T)]
        return "std::make_tuple(" * join((_cpp_holds_array(p.T) ? _cpp_array_copies(ctx, p) : p.code for p in parts), ", ") * ")"
    end
    _stored_array(T) && ndims(T) <= 3 && !_cpp_has_array(eltype(T)) || _cpp_error(ctx, "a tuple holding a ", T,
        " requires reference-preserving storage, not translated by the exception runtime; `runtime = :portable` holds it")
    T <: AbstractMatrix && push!(ctx.features, :matrix)
    _cpp_is_cube(T) && push!(ctx.features, :matrix, :cube)
    "rk_cpp::copy($(value.code))"
end
# The place in the order of declarations where the body begins whose value ends
# the locals declared since: that of a function (`called`), and a block or an
# arm that is the value of one (`final`). Any other block or arm opens no scope
# for the names it assigns, which the statements after it may read.
const _CPP_BODY_ORDER_KEY = gensym(:cpp_body_order)
function _cpp_begin_body!(ctx, called, final)
    _cpp_is_portable(ctx) && return nothing
    called ? (ctx.locals[_CPP_BODY_ORDER_KEY] = ctx.ownership.views.count) :
        final || delete!(ctx.locals, _CPP_BODY_ORDER_KEY)
    nothing
end
# Whether a tuple that names the array `value` as `x` is the last to read it.
# `final` tells that the tuple is the value of the body around it.
function _cpp_ends_in_tuple(ctx, x, value, final)
    _cpp_is_portable(ctx) && return false
    all_owned = !_cpp_owned_differs(value.T, value.owned, _cpp_all_owned(value.T))
    # Storage that no name of the source holds: new, or a tuple built for this one.
    value.code in ctx.ownership.temporaries && return true
    _cpp_makes_array(ctx, value.code) && return all_owned || _cpp_is_record(value.T)
    object = all_owned && _cpp_is_lvalue(ctx, value.code) ? _cpp_object(ctx, value.code) : nothing
    object === nothing && return false
    made = get(ctx.ownership.views.made, _cpp_object_root(object), 0)
    final && made > get(ctx.locals, _CPP_BODY_ORDER_KEY, typemax(Int)) && return true
    x isa Symbol && object == value.code && _cpp_reads_last(_cpp_last_read_names(ctx), x, value.T) &&
        !any(holder -> _cpp_overlaps(_cpp_object(ctx, last(holder)), object), _cpp_holders(ctx, x))
end
_cpp_all_owned(T) = _cpp_common_owned(T, [true])
