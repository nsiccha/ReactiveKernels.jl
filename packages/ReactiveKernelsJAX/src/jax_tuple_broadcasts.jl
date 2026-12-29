# --- dotted calls over tuples ----------------------------------------------------------

# Julia broadcasts a tuple by its fields. Among tuples, numbers and `Ref`s, `f.((a, b), c)`
# is the tuple `(f(a, c), f(b, c))`. Beside an array the fields are the entries of a vector.
# How many fields there are is part of the tuple's type, so one call for each of them is
# fixed structure, as in the fold of `sum((a, b))` (`_jax_tuple_fold`).

# The number of fields of an operand that Julia broadcasts as a tuple, else `nothing`.
# The type of a tuple that holds a function or a type need not be concrete.
function _jax_broadcast_fields(ctx::_JaxContext, a::_PyVal)
    held = a.T isa _JaxAggregate
    T = held ? a.T.T : a.T
    T isa Type && T <: Union{Tuple,NamedTuple} && (held || isconcretetype(T)) || return nothing
    T <: NamedTuple &&
        _jax_error("a broadcast over a named tuple, for which Julia throws an ArgumentError. ",
                   "Broadcast over its values, `Tuple(x)`, or pass it whole to each call, `Ref(x)`", _jax_where(ctx))
    held ? length(a.T.fields) : fieldcount(T)
end

# The fields of a tuple. One binding holds an expression whose fields are read one by one;
# those of a tuple that is still written out are at hand, and stay literals.
function _jax_operand_fields(ctx::_JaxContext, a::_PyVal, n::Int)
    written = a.T isa _JaxAggregate || a.origin isa _JaxRecordLayout && a.code == _jax_tuple_code(a.origin.fields)
    _jax_splat_elements(ctx, written || n < 2 ? a : _jax_bind!(ctx, :fields, a))
end

# `f.(args...)` where `counts` are the operands' numbers of fields, at least one of them is
# a tuple and none is an array.
function _jax_tuple_broadcast(ctx::_JaxContext, f, args::Vector{_PyVal}, counts)
    lengths = _unique(n for n in counts if n !== nothing && n != 1)
    length(lengths) > 1 &&
        _jax_error("a broadcast over tuples of ", lengths[1], " and ", lengths[2],
                   " fields, for which Julia throws a DimensionMismatch", _jax_where(ctx))
    n = isempty(lengths) ? 1 : only(lengths)
    referenced = Bool[a.T isa _JaxAggregate && a.T.T <: Ref for a in args]
    operands = Vector{_PyVal}[]
    for (a, count, ref) in _zip(args, counts, referenced)
        fields = count !== nothing ? _jax_operand_fields(ctx, a, count) : _PyVal[ref ? only(a.T.fields) : a]
        # A number, a `Ref`'s value and the one field of `(v,)` go to every call.
        if length(fields) != n
            whole = only(fields)
            fields = fill(n < 2 || _jax_atom(whole) ? whole : _jax_bind!(ctx, :operand, whole), n)
        end
        push!(operands, fields)
    end
    arrays = Bool[count !== nothing && _any_of(v -> _jax_is_array(v.T), fields)
                  for (count, fields) in _zip(counts, operands)]
    _jax_check_broadcast_writes(ctx, f, args, referenced, arrays)
    values = _PyVal[_jax_call(ctx, f, _PyVal[fields[k] for fields in operands]) for k in 1:n]
    _jax_call_positional(ctx, tuple, values)
end

# The operands of a broadcast with an array: each tuple as the vector of its fields. The
# one field of `(v,)` meets every entry, as the value of a `Ref` does.
function _jax_tuple_entries(ctx::_JaxContext, f, args::Vector{_PyVal}, counts)
    entries = copy(args)
    for (k, n) in enumerate(counts)
        n === nothing && continue
        fields = _jax_operand_fields(ctx, args[k], n)
        # The vector has the promoted type of a field that a branch or a loop gives two types.
        n != 1 && _jax_keeps_types(ctx) && _any_of(_jax_several_types, fields) &&
            _jax_error("a broadcast of an array and a tuple with a field whose type depends on the data, ",
                       "in a program that compares types", _jax_where(ctx))
        entries[k] = n != 1 ? _jax_fields_vector(ctx, _jax_alike_fields(ctx, f, args, k, fields)) :
            _jax_is_scalar(only(fields).T) || _jax_translation_only(only(fields)) ? only(fields) :
            _jax_call_positional(ctx, Ref, fields)
    end
    entries
end

# Julia's `(1, 2.5) .* x` of a `Vector{Float64}` converts the integer to `Float64` in the
# product. The fields can then be one vector. With `false * x`, which is zero also for a
# `NaN`, with a function that tells the types apart and with results of several types it
# cannot.
const _JAX_PROMOTING = ((+), (-), (*), (/), min, max)
function _jax_alike_fields(ctx::_JaxContext, f, args, k, fields)
    types = _unique(_jax_authored_type(v) for v in fields)
    length(types) == 1 && !(only(types) <: Irrational) && return fields
    length(args) == 2 && _any_of(g -> g === f, _JAX_PROMOTING) &&
        _all_of(T -> T isa Type && T <: Real && T !== Bool, types) || return fields
    E = _jax_eltype(_jax_argument_type(args[3-k]))
    E isa Type && E <: Real && isconcretetype(E) || return fields
    P = _unique(promote_type(T, E) for T in types)
    length(P) == 1 && only(P) <: AbstractFloat || return fields
    _PyVal[_jax_authored_type(v) === only(P) ? v : _jax_call(ctx, only(P), _PyVal[v]) for v in fields]
end

function _jax_fields_vector(ctx::_JaxContext, fields)
    isempty(fields) && _jax_error("a broadcast of an empty tuple and an array has no JAX translation",
                                  _jax_where(ctx))
    types = _unique(_jax_authored_type(v) for v in fields)
    length(types) == 1 || _jax_error("a broadcast of an array and a tuple whose fields have several types (",
        join(types, ", "), ") has no JAX translation. Write fields of one type, or call the function for each field",
        _jax_where(ctx))
    E = only(types)
    E <: Number || _jax_is_array(E) && eltype(E) <: Number ||
        _jax_error("a broadcast of an array and a tuple of `", E, "`s has no JAX translation. ",
                   "Call the function for each field", _jax_where(ctx))
    _jax_function_call(ctx, Base.vect, fields)
end

# `y .= (a, b)`: the fields as the entries of `y`, converted to its element type `E`.
function _jax_stored_fields(ctx::_JaxContext, @nospecialize(E), v::_PyVal, n::Int)
    fields = _jax_operand_fields(ctx, v, n)
    E isa Type && E <: Real && _all_of(a -> _jax_is_scalar(a.T), fields) &&
        (fields = _PyVal[_jax_authored_type(a) === E ? a : _jax_call(ctx, E, _PyVal[a]) for a in fields])
    n == 1 ? only(fields) : _jax_fields_vector(ctx, fields)
end
