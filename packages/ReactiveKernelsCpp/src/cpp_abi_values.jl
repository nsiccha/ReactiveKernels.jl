# Numerical records cross C as ordinary scalar/array records. Complex values
# use separate real and imaginary fields, avoiding a C/C++ complex layout or
# aliasing assumption. Conversion retains runtime loops and owns its temporary
# storage. The existing aggregate ABI validates and publishes every leaf as one
# transaction. Backend preparation handles are represented only by extensions
# that already define their numerical factor representation.
_cpp_abi_field_names(T) = T <: NamedTuple || _record_struct(T) ? fieldnames(T) : nothing
_cpp_abi_parts_type(T) = NamedTuple{(:re, :im),Tuple{T,T}}
# A triangular or symmetric matrix crosses, in either direction, as the dense
# matrix it represents, which is what its storage holds (cpp_linalg.jl).
_cpp_abi_is_dense(T) = T isa DataType && T <: Union{LowerTriangular,UpperTriangular,Symmetric}
# A unit range crosses by its endpoints.
_cpp_abi_is_range(T) = T <: Union{UnitRange{<:Integer},Base.OneTo{<:Integer}}
function _cpp_abi_wire_type(T)
    T === Nothing && return Tuple{}
    # A stepped range crosses as the vector of its elements, in both directions.
    T === _CppStepRange && return Vector{Int64}
    # A categorical label crosses as its number or text, a column as the
    # vector of its labels (`cpp_labels.jl`).
    (_cpp_label(T) || _cpp_label_column(T)) && return _cpp_label_storage(T)
    T in _CPP_COMPLEX_TYPES && return _cpp_abi_parts_type(real(T))
    T <: Vector && eltype(T) in _CPP_COMPLEX_TYPES &&
        return _cpp_abi_parts_type(Vector{real(eltype(T))})
    _cpp_abi_is_dense(T) && return Matrix{eltype(T)}
    _cpp_abi_is_range(T) && return NamedTuple{(:first, :last),Tuple{eltype(T),eltype(T)}}
    if _cpp_is_record(T)
        fields = Tuple{map(_cpp_abi_wire_type, _cpp_record_types(T))...}
        names = _cpp_abi_field_names(T)
        return names === nothing ? fields : NamedTuple{names,fields}
    end
    T
end

function _cpp_abi_part(ctx, value, i)
    value = _cpp_held_record(ctx, value)
    _CppValue("std::get<$(i-1)>($(value.code))", _cpp_record_type(value.T, i),
              _cpp_field_owned(value.owned, i))
end
function _cpp_abi_named(names, values)
    value = _cpp_tuple(values)
    _CppValue(value.code, NamedTuple{names,value.T}, value.owned)
end

# A type that crosses as itself needs no conversion in either direction.
function _cpp_abi_decode(ctx, T, value)
    _cpp_abi_wire_type(T) === T && return value
    T === Nothing && return _CppValue("nullptr", Nothing)
    (_cpp_abi_is_dense(T) || _cpp_label(T) || _cpp_label_column(T)) && return _CppValue(value.code, T, value.owned)
    if T in _CPP_COMPLEX_TYPES || (T <: Vector && eltype(T) in _CPP_COMPLEX_TYPES)
        parts = [_cpp_abi_part(ctx, value, i) for i in 1:2]
        if T <: Vector
            # These are two components of one array, not broadcast operands
            # whose singleton lengths may expand.
            _cpp_guard!(ctx, "rk_cpp::length($(parts[1].code)) != rk_cpp::length($(parts[2].code))", 1, "")
            decoded = _cpp_materialize(ctx, _CppBroadcast(complex, Any[parts...]))
            # An input remains borrowed even when boundary conversion needs
            # a local copy. Conversion must not grant an authored write.
            return _CppValue(decoded.code, T, false)
        end
        return _cpp_call(ctx, complex, parts)
    elseif _cpp_abi_is_range(T)
        # The range holds `int64_t` endpoints. Only a `UInt64` may not fit:
        # its conversion is checked, as `Int64(x)` is.
        E = eltype(T)
        first, last = (_cpp_abi_part(ctx, value, i) for i in 1:2)
        E === UInt64 && ((first, last) = (_cpp_call(ctx, Int64, Any[x]) for x in (first, last)))
        # A `Base.OneTo` stores only its stop: endpoints it cannot have are an
        # invalid input, not a range of another type.
        T <: Base.OneTo && _cpp_guard!(ctx,
            "$(first.code) != 1" * (E <: Signed ? " || $(last.code) < 0" : ""), 1, "")
        return _CppValue("rk_cpp::range{$(first.code), $(last.code)}", T)
    elseif _cpp_is_record(T)
        value = _cpp_held_record(ctx, value)
        parts = [_cpp_abi_decode(ctx, F, _cpp_abi_part(ctx, value, i))
                 for (i,F) in enumerate(_cpp_record_types(T))]
        decoded = _cpp_tuple(parts)
        return _CppValue(decoded.code, T, decoded.owned)
    end
    value
end

function _cpp_abi_encode(ctx, value)
    T = value.T
    _cpp_abi_wire_type(T) === T && return value
    T === Nothing && return _cpp_tuple(_CppValue[])
    T === _CppStepRange && return _cpp_call(ctx, collect, Any[value])
    _cpp_abi_is_dense(T) && return _CppValue(value.code, Matrix{eltype(T)}, value.owned)
    (_cpp_label(T) || _cpp_label_column(T)) && return _cpp_unlabelled(value)
    if T in _CPP_COMPLEX_TYPES
        return _cpp_abi_named((:re, :im), [_cpp_call(ctx, f, [value]) for f in (real, imag)])
    elseif T <: Vector && eltype(T) in _CPP_COMPLEX_TYPES
        name = _cpp_name!(ctx, :complex_result)
        _cpp_line!(ctx, "auto $name = $(value.code);")
        held = _CppValue(name, T, value.owned)
        parts = [_cpp_materialize(ctx, _CppBroadcast(f, Any[held])) for f in (real, imag)]
        return _cpp_abi_named((:re, :im), parts)
    elseif _cpp_abi_is_range(T)
        name = _cpp_name!(ctx, :range_result)
        _cpp_line!(ctx, "auto $name = $(value.code);")
        # The endpoints are values of the element type, held as `int64_t`.
        E = eltype(T)
        convert(code) = E === Int64 ? code : "static_cast<$(_cpp_type(E))>($code)"
        return _cpp_abi_named((:first, :last),
            [_CppValue(convert("$name.$field"), E) for field in (:first, :last)])
    elseif _cpp_is_record(T)
        held = _cpp_held_record(ctx, value)
        parts = [_cpp_abi_encode(ctx, _cpp_abi_part(ctx, held, i)) for i in eachindex(_cpp_record_types(T))]
        names = _cpp_abi_field_names(T)
        return names === nothing ? _cpp_tuple(parts) : _cpp_abi_named(names, parts)
    end
    value
end
