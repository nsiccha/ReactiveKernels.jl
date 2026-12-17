# Immutable structs in emitted JAX and NumPy (`_record_struct`, records.jl). A
# value is the Python tuple of its fields in declaration order, as a named
# tuple's is, and keeps its Julia type, so a later call dispatches on it as
# Julia does. JAX sees an ordinary pytree: `prepare_data` can construct the
# struct from data, and the functions apply and differentiate it.
#
# Calls keep Julia's dispatch. A method a program or package wrote for the
# struct is translated as any helper is, also for a Base function
# (`Base.:*(A::Basis, b)`). A library method of a record array reads `size`
# and `getindex` alone, so it runs on the entries those authored methods give
# (`_record_entries`).

_jax_record_operand(a::_PyVal) = _record_struct(_jax_argument_type(a))
_jax_record_array(a::_PyVal) = _record_array(_jax_argument_type(a))
_jax_dispatch_types(args) =
    Any[(T = _jax_argument_type(a); T === _JaxLambda ? Function : T) for a in args]

# A categorical label (`_label_struct`) equals another as its text or number
# does, but it orders by its array's levels, which the module does not hold:
# Python would compare the text. So a call that orders labels, or that takes
# an ordering to apply to them, is refused.
const _LABEL_ORDERINGS = Base.IdSet{Any}(map(typeof, Any[<, <=, >, >=, isless, Base.isgreater, cmp,
    min, max, minmax, clamp, minimum, maximum, extrema, argmin, argmax, findmin, findmax]))
function _jax_check_label_order(ctx::_JaxContext, f, args::Vector{_PyVal})
    typeof(f) in _LABEL_ORDERINGS || any(a -> _jax_argument_type(a) in _LABEL_ORDERINGS, args) ||
        return nothing
    k = findfirst(a -> _holds_label(_jax_argument_type(a)), args)
    k === nothing && return nothing
    _jax_error("`", f, "` of a `", _jax_argument_type(args[k]), "` orders categorical labels by ",
               "their array's levels, which the module does not hold; compare their positions ",
               "among the levels instead", _jax_where(ctx))
end

# `T(args...)` where `T` is a type a program or package defines and the call
# gives an immutable struct: its constructor, inner, outer or Julia's own,
# translated as a helper's body is. `nothing` for any other type.
function _jax_construct_record(ctx::_JaxContext, T, args::Vector{_PyVal})
    B = Base.unwrap_unionall(T)
    B isa DataType && !_record_library_module(parentmodule(B)) || return nothing
    types = _jax_dispatch_types(args)
    all(A -> A isa Type, types) && _record_struct(_jax_return_type(T, types)) || return nothing
    v = _jax_traceable_call(ctx, T, args)
    v === nothing && (v = _jax_lowered_call(ctx, T, args))
    v === nothing && _jax_error("the constructor `", T, "(", join(("::" * string(A) for A in types), ", "),
                                ")` has no JAX translation", _jax_where(ctx))
    v
end

# `new(fields...)` of a record.
function _jax_new_record(ctx::_JaxContext, T, values::Vector{_PyVal})
    length(values) == fieldcount(T) || _jax_error("a `", T, "` constructed with ", length(values),
        " of its ", fieldcount(T), " fields assigned has no JAX translation", _jax_where(ctx))
    for (k, v) in enumerate(values)
        S, F = _jax_argument_type(v), fieldtype(T, k)
        S isa Type && S <: F || _jax_error("the field `", fieldname(T, k), "` of `", T, "` holds a ", F,
            "; its JAX operand represents ", S, _jax_where(ctx))
    end
    # A prepared integer held in a record may size an array later, so it is
    # needed while tracing, as one in a tuple is.
    _jax_record_value(_jax_static_scalars!(ctx, values), T)
end

_jax_struct_field(x::_PyVal, k::Integer) = x.T isa _JaxAggregate ? x.T.fields[k] : _jax_record_field(x, k)
function _jax_struct_field(ctx::_JaxContext, x::_PyVal, name::Symbol)
    T = _jax_argument_type(x)
    k = findfirst(==(name), fieldnames(T))
    k === nothing && _jax_error("`", T, "` has no field `", name, "`", _jax_where(ctx))
    _jax_struct_field(x, k)
end
# `A.name`: the field, unless the author overloads `getproperty`, whose code
# then runs with the name known.
function _jax_struct_property(ctx::_JaxContext, x::_PyVal, name::Symbol)
    selected = _record_method(getproperty, Any[_jax_argument_type(x), Symbol])
    (selected === nothing || selected.library) && return _jax_struct_field(ctx, x, name)
    _jax_traceable_or_lowered(ctx, getproperty, _PyVal[x, _jax_literal(name)])
end

# A call of a Julia function with a record operand, or `nothing` where the
# ordinary translation serves: a package's function, or one that reads only an
# operand's type.
function _jax_record_call(ctx::_JaxContext, f, args::Vector{_PyVal}, kw)
    if f === getfield && length(args) >= 2 && _jax_record_operand(first(args))
        x, field = args
        field.T === Symbol && return _jax_struct_field(ctx, x, _jax_static_symbol(ctx, field))
        _jax_int_literal(field) && 1 <= parse(Int, field.code) <= fieldcount(_jax_argument_type(x)) ||
            _jax_error("`getfield` of a `", _jax_argument_type(x), "` with a field not known while emitting",
                       _jax_where(ctx))
        return _jax_struct_field(x, parse(Int, field.code))
    end
    f === getproperty && return nothing
    _record_library_callee(f) && !(f in _RECORD_TRANSPARENT) || return nothing
    f === ndims && return _jax_literal(ndims(_jax_argument_type(only(args))))
    types = _jax_dispatch_types(args)
    if f === convert && length(args) == 2
        T = _jax_type_of_value(first(args))
        T isa Type && last(types) <: T && return last(args)
    end
    selected = _record_method(f, types)
    if selected !== nothing && !selected.library
        isempty(kw) && return _jax_traceable_or_lowered(ctx, f, args)
        v = _jax_traceable_call(ctx, f, args, kw)
        v === nothing && _jax_error("keyword arguments to `", f, "` have no JAX translation", _jax_where(ctx))
        return v
    end
    any(_jax_record_array, args) || _jax_error("`", f, "` with operands of types (",
        join(string.(types), ", "), ") is Julia's generic method, which has no translation for an ",
        "immutable struct", _jax_where(ctx))
    f === (*) && length(args) > 2 && return _jax_record_product(ctx, args)
    if isempty(kw) && length(args) in (1, 2) && _jax_record_array(first(args))
        A = first(args)
        N = ndims(_jax_argument_type(A))
        if f in (size, lastindex) && length(args) == 2
            return _jax_record_extent(ctx, A, args[2])
        elseif f === firstindex
            return _jax_literal(1)
        elseif length(args) == 1 && f in (length, lastindex)
            return _jax_record_length(ctx, A)
        elseif length(args) == 1 && f === isempty
            return _jax_call(ctx, ==, _PyVal[_jax_record_length(ctx, A), _jax_literal(0)])
        elseif length(args) == 1 && f === eachindex
            return _jax_call(ctx, Colon(), _PyVal[_jax_literal(1), _jax_record_length(ctx, A)])
        elseif f === axes && length(args) == 2
            return _jax_call(ctx, Colon(), _PyVal[_jax_literal(1), _jax_record_extent(ctx, A, args[2])])
        elseif f === axes
            return _jax_call(ctx, tuple, _PyVal[_jax_call(ctx, Colon(),
                _PyVal[_jax_literal(1), _jax_record_extent(ctx, A, _jax_literal(d))]) for d in 1:N])
        end
    end
    f === checkbounds && _jax_record_array(first(args)) && length(args) >= 2 &&
        return _jax_record_bounds(ctx, args)
    _jax_call(ctx, f, _PyVal[_jax_stored_entries(ctx, a) for a in args], kw)
end

# `A * B * x`: a product of matrices with a vector applies from the right, as
# Julia's does, so each authored product runs; any other product from the left.
function _jax_record_product(ctx::_JaxContext, args::Vector{_PyVal})
    vector(a) = (T = _jax_argument_type(a); T isa Type && T <: AbstractVector)
    length(args) == 3 && vector(last(args)) &&
        return _jax_call(ctx, *, _PyVal[args[1], _jax_call(ctx, *, args[2:3])])
    foldl((a, b) -> _jax_call(ctx, *, _PyVal[a, b]), args)
end

# The extents the authored `size(A)` gives.
function _jax_record_extent(ctx::_JaxContext, A::_PyVal, d::_PyVal)
    N = ndims(_jax_argument_type(A))
    _jax_int_literal(d) || _jax_error("`size` of a `", _jax_argument_type(A),
                                      "` with a computed dimension", _jax_where(ctx))
    parse(Int, d.code) > N && return _jax_literal(1)
    extents = _jax_bind!(ctx, :extents, _jax_call(ctx, size, _PyVal[A]))
    S = _jax_argument_type(extents)
    S isa Type && S <: NTuple{N,Integer} || _jax_error("`size` of a `", _jax_argument_type(A), "` gives a ",
        S, "; a tuple of ", N, " integers is translated", _jax_where(ctx))
    _jax_static_scalar!(ctx, _jax_tuple_element(ctx, extents, d))
end
_jax_record_length(ctx::_JaxContext, A::_PyVal) =
    foldl((a, b) -> _jax_call(ctx, *, _PyVal[a, b]),
          [_jax_record_extent(ctx, A, _jax_literal(d)) for d in 1:ndims(_jax_argument_type(A))])

# `checkbounds(A, i, j)`, as an authored `getindex` writes it. An index whose
# range is the axis itself needs no test.
function _jax_record_bounds(ctx::_JaxContext, args::Vector{_PyVal})
    A = first(args)
    indices = args[2:end]
    N = ndims(_jax_argument_type(A))
    length(indices) in (1, N) && all(i -> i.T isa Type && i.T <: Integer, indices) ||
        _jax_error("`checkbounds` of a `", _jax_argument_type(A), "` with indices other than one integer ",
                   "or one per axis has no JAX translation yet", _jax_where(ctx))
    for (d, i) in enumerate(indices)
        n = length(indices) == N ? _jax_record_extent(ctx, A, _jax_literal(d)) : _jax_record_length(ctx, A)
        bounds = _jax_static_integer_bounds(i)
        bounds !== nothing && !i.static && bounds[1] == "1" && bounds[2] == n.code && continue
        valid = _PyVal("((" * i.code * " >= 1) & (" * i.code * " <= " * n.code * "))", Bool,
                       i.static && n.static)
        _jax_call(ctx, _runtime_check, _PyVal[valid, _PyVal(repr("BoundsError: array index out of bounds"),
                                                           BoundsError)])
    end
    _PyVal("None", Nothing, true)
end

# A record array as the dense array of its entries; any other value as it is.
function _jax_stored_entries(ctx::_JaxContext, a::_PyVal)
    _jax_record_array(a) || return a
    entries = _record_entries(_jax_argument_type(a))
    entries isa String && _jax_error("the entries of a ", entries,
        ", so a library method of it has no JAX translation", _jax_where(ctx))
    _jax_bind!(ctx, :entries, _jax_call(ctx, entries, _PyVal[a]))
end

# `A[i, j]` of a record as source spells it.
function _jax_record_index(ctx::_JaxContext, x::_PyVal, indices, target::Bool)
    target && _jax_error("writing an entry of a `", _jax_argument_type(x),
                         "`, an immutable record of its fields, has no JAX translation", _jax_where(ctx))
    values = _PyVal[]
    for (d, index) in enumerate(indices)
        if index isa _PyVal
            push!(values, index)
            continue
        end
        saved = copy(ctx.locals)
        if _jax_mentions(index, :end)
            at = length(indices) == 1 ? _PyVal[x] : _PyVal[x, _jax_literal(d)]
            ctx.locals[:end] = _jax_call(ctx, lastindex, at)
        end
        ctx.locals[:begin] = _jax_literal(1)
        value = try
            _jax_expr(ctx, index)
        finally
            empty!(ctx.locals)
            merge!(ctx.locals, saved)
        end
        push!(values, value)
    end
    _jax_call(ctx, getindex, _PyVal[x; values])
end
