# `push!(out, x)` on a vector the same body made.
#
# A C++ array handle holds the vector's length, so a second handle on the same
# storage would keep the old length, and the old storage once the vector moves,
# where Julia's second name sees the vector grow. A vector therefore lengthens
# only while one name holds it: from the body's start to the last of its
# statements that contains a `push!` on it, a local is `growing`
# (`_cpp_grown_locals`). It is then assigned new storage only
# (`_cpp_check_grown_bind`), and no value that may share its storage gets a
# name (`_cpp_check_grown_alias`). After that statement it is an ordinary array.
#
# In the portable runtime a vector whose block is full moves to one twice as
# large; the block's owner records how much it holds, so the handle needs no
# capacity. A loop that frees its temporaries keeps the block the vector moved
# to, as `push!` assigns the local (`_cpp_assigns`).

# Whether the callee `f` of a source call names Base's function `name`: the
# function itself, its name, a `GlobalRef` or a qualified name, as a kernel's
# body may spell it.
_cpp_names_call(f, name::Symbol) = f === getfield(Base, name) || f === name ||
    f isa GlobalRef && f.name === name || Meta.isexpr(f, :., 2) && f.args[2] == QuoteNode(name)
_cpp_names_push(f) = _cpp_names_call(f, :push!)
_cpp_is_push(ex) = Meta.isexpr(ex, :call) && length(ex.args) >= 2 && _cpp_names_push(ex.args[1])
_cpp_is_push(ex, name::Symbol) = _cpp_is_push(ex) && ex.args[2] === name

# The locals `ex` lengthens, at any depth but a nested function's.
function _cpp_pushed_names!(names, ex)
    ex isa Expr && !(ex.head in (:function, :(->), :quote, :generator, :comprehension)) || return names
    _cpp_is_push(ex) && ex.args[2] isa Symbol && push!(names, ex.args[2])
    _each(x -> _cpp_pushed_names!(names, x), ex.args)
    names
end
_cpp_mentions(ex, names) = ex isa Symbol ? ex in names :
    ex isa Expr && any(x -> _cpp_mentions(x, names), ex.args)

# The growing locals a body of these statements declares, each with the last
# statement that lengthens it. A name that one statement alone mentions lives in
# that statement's own body; an enclosing body's keep their own statement.
function _cpp_grown_locals(ctx, statements)
    last = Dict{Symbol,Int}()
    for (i, statement) in enumerate(statements), name in _cpp_pushed_names!(Set{Symbol}(), statement)
        last[name] = i
    end
    isempty(last) && return last
    assigned = Symbol[]
    _each(x -> _cpp_assigned_names!(assigned, x), statements)
    filter!(last) do (name, _)
        name in assigned && !haskey(ctx.locals, name) && !(name in ctx.growing) &&
            count(x -> _cpp_mentions(x, (name,)), statements) > 1
    end
end

# An array a loop of its own fills, as a new value (`ownership.built`). Unlike
# `ownership.fresh`, the mark does not pass the storage on: it only tells that
# no other name holds it.
function _cpp_built(ctx, lines, T)
    code = _cpp_wrap(ctx, lines, T)
    push!(ctx.ownership.built, code)
    _CppValue(code, T, true)
end
_cpp_new_storage(ctx, v::_CppValue) =
    v.owned === true && (v.code in ctx.ownership.built || v.code in ctx.ownership.fresh)

# The name as authored: a hygienic `#out#2` is `out` there.
_cpp_authored_name(name) = something(match(r"^#([^#]+)#[0-9]+$", string(name)), (string(name),))[1]

# Storage only `value` holds, read for the last time, is as good as new here.
function _cpp_check_grown_bind(ctx, name, value)
    name in ctx.growing || return nothing
    _cpp_new_storage(ctx, value) || value.owned === true && value.code in ctx.ownership.expiring ||
        _cpp_error(ctx, "`push!` lengthens `", _cpp_authored_name(name), "`, so it must hold a new vector ",
                   "of its own; assign it a copy (`copy(x)`)")
    nothing
end
# `source` is the expression `value` was translated from.
function _cpp_check_grown_alias(ctx, target, source, value)
    isempty(ctx.growing) && return
    target isa Expr && target.head === :ref && return
    (value isa Type || value isa _CppBroadcast) && return
    if value isa _CppValue
        _cpp_has_array(value.T) && !_cpp_lazy_range(value.T) || return
        _cpp_new_storage(ctx, value) && return
    end
    for name in ctx.growing
        _cpp_mentions(source, (name,)) || continue
        shown = target isa Symbol ? _cpp_authored_name(target) : target
        _cpp_error(ctx, "`", shown, "` may share the storage of `", _cpp_authored_name(name),
                   "`, which `push!` still lengthens; assign it a copy (`", shown, " = copy(...)`)")
    end
end
# Julia's loop over a vector also visits the entries its body appends.
function _cpp_check_grown_loop(ctx, ex, iterable)
    isempty(ctx.growing) && return
    iterable isa _CppValue && (_cpp_lazy_range(iterable.T) || _cpp_new_storage(ctx, iterable)) && return
    pushed = intersect!(_cpp_pushed_names!(Set{Symbol}(), ex.args[2]), ctx.growing)
    _cpp_mentions(ex.args[1], pushed) && _cpp_error(ctx, "a loop over a vector that its body lengthens with ",
        "`push!` is not translated; loop over `copy(x)` or over the positions")
    nothing
end

# Translates `push!(out, x...)`, and returns the vector, or `nothing` where
# another function is named `push!`.
function _cpp_push!(ctx, ex)
    _cpp_expr(ctx, ex.args[1]) === push! || return nothing
    name = ex.args[2]
    any(x -> Meta.isexpr(x, (:parameters, :kw, :...)), ex.args) &&
        _cpp_error(ctx, "`push!` takes the entries to append, each written in the call")
    name isa Symbol && name in ctx.growing || _cpp_error(ctx, _CPP_PUSH_TARGET)
    haskey(ctx.locals, name) || _cpp_error(ctx, "`push!` lengthens `", _cpp_authored_name(name), "` before it is assigned")
    any(x -> _cpp_rebinds(x, name), ex.args) && _cpp_error(ctx, "`push!` lengthens `", _cpp_authored_name(name),
        "`, and one of its entries assigns that name another array, which is not translated; ",
        "give the new array another name")
    vector = _cpp_value(ctx, ctx.locals[name])
    if _cpp_is_table(vector.T) && vector.T <: Set
        for x in ex.args[3:end]
            value = _cpp_expr(ctx, x)
            _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
            _cpp_table_push!(ctx, vector, value)
        end
        return vector
    end
    T = eltype(vector.T)
    vector.T <: Vector && (T in _CPP_SCALAR_TYPES || _cpp_zip_part(T) && T !== String) ||
        _cpp_error(ctx, "`push!` onto a ", vector.T,
        " is not translated yet; onto a vector of numbers or of tuples of numbers it is")
    vector.owned === true || _cpp_error(ctx, "`push!` onto a borrowed vector is not permitted; copy it first")
    values = Any[]
    for x in ex.args[3:end]
        value = _cpp_value(ctx, _cpp_expr(ctx, x))
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        if length(ex.args) > 3
            entry = _cpp_name!(ctx, :pushed)
            _cpp_line!(ctx, "const auto $entry = $(value.code);")
            value = _CppValue(entry, value.T, value.owned, value.literal)
        end
        push!(values, value)
    end
    for value in values
        value.T === T || (value = _cpp_converted_entry(ctx, T, value))
        if _cpp_is_portable(ctx)
            get!(() -> (push!(ctx.helpers.definitions, _cpp_push_runtime()); true), ctx.helpers.cache, :push_runtime)
            _cpp_line!(ctx, "rk_cpp::push(rk_context, $(vector.code), $(value.code));")
        else
            _cpp_line!(ctx, "$(vector.code).push_back($(value.code));")
        end
    end
    _cpp_wrote!(ctx, vector.code)
    vector
end
const _CPP_PUSH_TARGET = "`push!` is translated as a statement of its own, onto a local vector that the same " *
    "body made (`out = Float64[]`); an argument, an input or a vector a nested function captures is not lengthened"

# The value of a body's last expression or of a `return`: there, `push!` may
# give the vector it lengthened.
function _cpp_result_expr(ctx, ex)
    _cpp_is_push(ex) || return _cpp_expr(ctx, ex; final = true)
    value = _cpp_push!(ctx, ex)
    value === nothing ? _cpp_expr(ctx, ex) : value
end

# A block holds the elements its owner records, so a vector is full when its
# length reaches them. The block it leaves is freed with the call's storage, or
# at the next pass of a loop that frees its own.
_cpp_push_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_PUSH_HPP
#define REACTIVEKERNELS_CPP_PUSH_HPP
namespace rk_cpp {
template<class T, class U> RK_CPP_ALWAYS_INLINE void push(context& ctx, array<T>& a, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  int64_t capacity = a.data == nullptr ? 0 : static_cast<int64_t>(
      reinterpret_cast<const owner*>(reinterpret_cast<const unsigned char*>(a.data) - owner_header)->bytes / sizeof(T));
  if (a.n == capacity) {
    if (RK_CPP_UNLIKELY(capacity > INT64_MAX / 2)) { ctx.error = 5; return; }
    array<T> larger = filled<T>(ctx, capacity == 0 ? 4 : 2 * capacity, T{});
    if (RK_CPP_UNLIKELY(ctx.error)) return;
    for (int64_t i = 0; i < a.n; ++i) larger.data[i] = a.data[i];
    a.data = larger.data;
  }
  a.data[a.n++] = static_cast<T>(value);
}
}
#endif
"""

# An entry converted to the element type, as `push!` and a table's
# `setindex!` convert it: a tuple field by field.
function _cpp_converted_entry(ctx, T, value)
    T <: Tuple || return _cpp_value(ctx, _cpp_call(ctx, T, Any[value]))
    value.T <: Tuple && fieldcount(value.T) == fieldcount(T) || _cpp_error(ctx, "converting a ", value.T,
        " to a ", T, " is not translated")
    value = _cpp_held_record(ctx, value)
    fields = Any[]
    for i in 1:fieldcount(T)
        field = _cpp_value(ctx, _cpp_call(ctx, getindex, Any[value, _cpp_literal(ctx, i)]))
        push!(fields, field.T === fieldtype(T, i) ? field : _cpp_converted_entry(ctx, fieldtype(T, i), field))
    end
    _cpp_tuple(fields)
end
