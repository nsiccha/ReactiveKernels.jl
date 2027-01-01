# Authored immutable records retain their fields, including shared arrays.
# Constructors and methods translate from Julia code; there is no matrix- or
# model-specific substitute for the user's implementation.
function _js_builtin_module(m::Module)
    while true
        m in _JS_TABLE_ONLY && return true
        p = parentmodule(m)
        p === m && return false
        m = p
    end
end

# Exceptions have their own JuliaError representation, even when the
# exception is an immutable struct with a user-defined constructor.
_js_record_type(T) = T isa DataType && isconcretetype(T) && isstructtype(T) &&
    !ismutabletype(T) && !(T <: Union{Function,Exception}) && !_js_builtin_module(parentmodule(T))

function _js_new_record(ir, T, fields)
    length(fields) == fieldcount(T) ||
        _js_error(ir.fn.mod, "partially initialized `", T, "` has no JavaScript translation")
    items = ["[" * _js_string_literal(k) * "]: " * _js_runtime(ir.fn.mod, v).code
             for (k, v) in zip(fieldnames(T), fields)]
    # Evaluate field expressions exactly once at construction. Freezing the
    # record preserves immutable fields without freezing its array contents.
    _js_rt("Object.freeze({ " * join(items, ", ") * " })", T; pure = false)
end

function _js_record_call(ir, f, args, T)
    f isa Core.Builtin && return nothing
    # Keep the existing distribution translation/refusal ahead of generic
    # records; those laws have their own supported numerical implementation.
    _js_distributions_law(f, args) && return nothing
    f === Base.oneto && return _js_call!(ir, Base.OneTo, args, T)
    # Julia 1.13 maps unchecked_oneto over size(A). Unlike OneTo, it stores
    # the runtime stop directly, without clamping it to zero.
    if isdefined(Base, :unchecked_oneto) && f === Base.unchecked_oneto &&
       length(args) == 1 && _js_isint(args[1])
        return _js_rt("({ start: 1, stop: " * _js_runtime(ir.fn.mod, args[1]).code * " })", T)
    end
    # checkbounds_indices consumes the axes tuple with get and safe_tail.
    # Only the tuple position is static. A missing axis defaults to OneTo(1).
    if f === get && length(args) == 3 && _js_type(args[1]) <: Tuple &&
       args[2] isa _JsVal && args[2].static && args[2].value isa Int
        x, i, default = args
        1 <= i.value <= _js_tuple_length(x) || return default
        return _js_call!(ir, getindex, Any[x, i], T)
    end
    if f in (Base.tail, Base.safe_tail) && length(args) == 1 && _js_type(args[1]) <: Tuple
        x = only(args)
        return _JsTuple(Any[_js_call!(ir, getfield, Any[x, _js_static(i)], fieldtype(_js_type(x), i))
                            for i in 2:fieldcount(_js_type(x))], T)
    end
    if f === checkindex && length(args) == 3 && args[1] isa _JsVal && args[1].static &&
       args[1].value === Bool && _js_isrange(args[2]) && _js_isint(args[3])
        range = _js_range!(ir, args[2], "axis")
        index = _js_simple!(ir, args[3], "index")
        return _js_rt(index.code * " >= " * _js_range_start(range) * " && " *
                      index.code * " <= " * _js_range_stop(range), Bool; prec = _JS_AND)
    end
    if f isa Type && _js_record_type(T)
        _js_flush!(ir)
        return first(_js_inline!(ir.fn, f, args, "record"))
    end
    custom = any(a -> _js_record_type(_js_type(a)), args)
    if custom && _js_table_only(f)
        types = Tuple{(_js_argtype(a) for a in args)...}
        method = which(f, types)
        if !_js_builtin_module(method.module)
            # A user may extend a Base function or overload getproperty. The
            # selected method, not the function's defining module, owns it.
            f === getproperty || return _js_helper_call!(ir, f, args, T)
            _js_flush!(ir)
            return _js_narrow(first(_js_inline!(ir.fn, f, args, "property")), T)
        end
        if f in (getproperty, size, axes, length, checkbounds)
            _js_flush!(ir)
            return first(_js_inline!(ir.fn, f, args, "value"))
        end
        # From Julia 1.14 on the indices come one by one.
        if VERSION >= v"1.14-" && f === Base._throw_boundserror_indices && length(args) >= 2
            f, indices = Base.throw_boundserror, Any[args[2:end]...]
            args = Any[args[1], _JsTuple(indices, Tuple{(_js_type(a) for a in indices)...})]
        end
        if f === Base.throw_boundserror && length(args) == 2 &&
           _js_type(args[1]) <: AbstractArray && _js_type(args[2]) <: Tuple
            dims = _js_call!(ir, size, Any[args[1]], NTuple{ndims(_js_type(args[1])),Int})
            dims = _js_runtime(ir.fn.mod, dims).code
            indices = _js_runtime(ir.fn.mod, args[2]).code
            _js_use!(ir.fn.mod, :JuliaError)
            return _js_rt("throw new JuliaError(\"BoundsError\", \"attempt to access \" + " *
                dims * ".join(\"×\") + " * _js_string_literal(" " * string(_js_type(args[1])) * " at index [") *
                " + " * indices * ".join(\", \") + \"]\")", Union{}; pure = false)
        end
    end
    if f in (Base.checkbounds_indices, Base.checkindex,
             Base.require_one_based_indexing, Base.has_offset_axes)
        _js_flush!(ir)
        return first(_js_inline!(ir.fn, f, args, "bounds"))
    end
    nothing
end

# Only exported matrix values are materialized. Within a plan, authored
# methods keep the compact record and read its shared fields directly.
function _js_collect_record_matrix(A::AbstractMatrix{T}) where T
    result = Matrix{T}(undef, size(A, 1), size(A, 2))
    for j in 1:size(A, 2), i in 1:size(A, 1)
        result[i, j] = A[i, j]
    end
    result
end

_js_record_matrix(T) = _js_record_type(T) && T <: AbstractMatrix && eltype(T) <: _JsMatrixElement
_js_storage_type(T) = _js_record_matrix(T) || _js_wrapper(T) !== nothing ? Matrix{eltype(T)} : T

function _js_export_value!(fn, value)
    T = _js_type(value)
    # A row still has two axes at the module boundary. Only its internal
    # representation (for dot products and broadcasts) is a flat vector.
    _js_rowlike(value) && return _js_row_matrix(fn.mod, value)
    _js_record_matrix(T) || return value
    ir = _js_ir(fn, only(Base.code_lowered(_js_noop, Tuple{})), 0)
    _js_helper_call!(ir, _js_collect_record_matrix, Any[value], _js_storage_type(T))
end

# A bound record's field, bound as runtime data. An extension whose record
# holds a native handle that the module never reads (a FourierTools CZT
# plan's FFTW plans) binds that field as `null` of the field's type.
_js_bound_field(mod, x, k, hint) = _js_bound(mod, getfield(x, k), string(hint, "_", k))

function _js_bound_record(mod, x, hint)
    T = typeof(x)
    _js_record_type(T) || return _js_static(x)
    fields = [_js_bound_field(mod, x, k, hint) for k in fieldnames(T)]
    items = ["[" * _js_string_literal(k) * "]: " * _js_runtime(mod, v).code
             for (k, v) in zip(fieldnames(T), fields)]
    name = _js_module_name!(mod, "_rk_bound_", hint)
    push!(mod.defs, "const " * name * " = Object.freeze({ " * join(items, ", ") * " });")
    _js_rt(name, T; ref = true)
end
