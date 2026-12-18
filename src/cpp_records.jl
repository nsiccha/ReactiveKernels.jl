# Immutable structs in emitted C++ (`_record_struct`, records.jl). A value is
# the `std::tuple` of its fields in declaration order and keeps its Julia
# type, so a later call dispatches on it as Julia does. In the portable
# runtime an array field is a handle, as in a tuple: two records may share one
# array. The C ABI takes and returns a record with its fields' names
# (`_cpp_abi_field_names`), so one entry can construct it and another apply it.
#
# Calls keep Julia's dispatch. A method a program or package wrote for the
# struct is translated from its recorded source, also for a Base function:
# `@traceable function Base.:*(A::Basis, b::AbstractVector) … end`. A library
# method of a record array reads `size` and `getindex` alone, so it runs on
# the entries those authored methods give (`_record_entries`).

# A value of struct `T` from its field values.
function _cpp_record_value(ctx, T, values)
    length(values) == fieldcount(T) || _cpp_error(ctx,
        "a `", T, "` constructed with ", length(values), " of its ", fieldcount(T),
        " fields assigned is not translated")
    fields = _CppValue[]
    alone = true
    for (i, x) in enumerate(values)
        F = fieldtype(T, i)
        value = _cpp_value(ctx, x)
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        value.T <: F || _cpp_error(ctx, "the field `", fieldname(T, i), "` of `", T, "` holds a ", F,
                                   "; its C++ operand represents ", value.T)
        if _cpp_is_nothing(value)
            push!(fields, value)
            continue
        end
        !_cpp_is_portable(ctx) && _cpp_has_array(value.T) && _cpp_error(ctx,
            "`", T, "` holds an array in its field `", fieldname(T, i), "`, which requires ",
            "reference-preserving storage; emit it with `runtime = :portable`")
        name = _cpp_name!(ctx, Symbol(:field_, fieldname(T, i)))
        kind = _stored_array(value.T) ? "auto&& " : "auto "
        _cpp_line!(ctx, kind * name * " = " * value.code * ";")
        alone &= !_cpp_has_array(value.T) || _cpp_holds_alone(ctx, value)
        _cpp_pass_storage!(ctx, value.code, name, false)
        push!(fields, _CppValue(name, value.T, value.owned))
    end
    record = _cpp_tuple(fields)
    alone && _cpp_is_portable(ctx) && _cpp_has_array(T) && push!(ctx.ownership.fresh, record.code)
    _CppValue(record.code, T, record.owned)
end

# `A.name` or `getfield(A, name)`: the field, unless the author overloads
# `getproperty` for the struct (`overloaded`), whose recorded source then runs.
function _cpp_record_property(ctx, value::_CppValue, field::Symbol)
    selected = _record_method(getproperty, Any[value.T, Symbol])
    if selected !== nothing && !selected.library
        result = _cpp_source_call(ctx, getproperty, Any[value, field], Pair{Symbol,Any}[])
        result === nothing && _cpp_unrecorded_method(ctx, getproperty, selected.method, Any[value.T, Symbol])
        return result
    end
    _cpp_record_field(ctx, value, field)
end
function _cpp_record_field(ctx, value::_CppValue, field)
    i = field isa Integer ? (1 <= field <= fieldcount(value.T) ? Int(field) : nothing) :
        findfirst(==(field), fieldnames(value.T))
    i === nothing && _cpp_error(ctx, "no field `", field, "` in ", value.T)
    value = _cpp_held_record(ctx, value)
    _CppValue(_cpp_field_code(value.code, i), _cpp_record_type(value.T, i), _cpp_field_owned(value.owned, i))
end

_cpp_unrecorded_method(ctx, f, method, types) = _cpp_error(ctx, "the method `", f, "(",
    join(("::" * string(T) for T in types), ", "), ")` of `", method.module,
    "` has no recorded source. C++ translates authored source: define the method with `@traceable` ",
    "(`@traceable function Base.:*(A::MyMatrix, b) … end` for a Base function), or supply it with ",
    "`ReactiveKernels.register_source_provider!`")

_cpp_record_operand(a) = a isa _CppValue && _record_struct(a.T)

# A call of a library function with a record operand, or `nothing` where the
# ordinary translation serves: a user's function, or one that reads only an
# operand's type.
function _cpp_record_call(ctx, f, args)
    if f === getfield
        field = length(args) >= 2 ? args[2] : nothing
        field isa _CppValue && (field = field.literal)
        field isa Union{Symbol,Integer} || _cpp_error(ctx,
            "`getfield` of a `", first(args).T, "` with a field not known while translating")
        return _cpp_record_field(ctx, first(args), field)
    end
    f === getproperty && length(args) == 2 && args[2] isa Symbol &&
        return _cpp_record_property(ctx, first(args), args[2])
    _record_library_callee(f) && !(f in _RECORD_TRANSPARENT) || return nothing
    args = Any[a isa _CppBroadcast ? _cpp_materialize(ctx, a) : a for a in args]
    f === ndims && return _cpp_literal(ctx, ndims(only(args).T))
    f === convert && first(args) isa Type && last(args).T <: first(args) && return last(args)
    types = _cpp_argtypes(args)
    selected = _record_method(f, types)
    selected === nothing && _cpp_error(ctx, "no one method of `", f, "` applies to ", types)
    if !selected.library
        # The author's method, or a package extension's translation of it.
        external = _cpp_external_call(ctx, f, args)
        external === nothing || return external
        source = _cpp_source_call(ctx, f, args, Pair{Symbol,Any}[])
        source === nothing || return source
        _cpp_unrecorded_method(ctx, f, selected.method, types)
    end
    any(a -> a isa _CppValue && _record_array(a.T), args) || _cpp_error(ctx, "`", f, "` with operands of types ",
        types, " is Julia's generic method, which has no translation for an immutable struct")
    if f === (*) && length(args) > 2
        # With a vector a product of matrices applies from the right, as
        # Julia's does, so each authored product runs.
        length(args) == 3 && last(args) isa _CppValue && last(args).T <: AbstractVector &&
            return _cpp_call(ctx, *, Any[args[1], _cpp_call(ctx, *, args[2:3])])
        return foldl((a, b) -> _cpp_call(ctx, *, Any[a, b]), args)
    end
    if length(args) in (1, 2) && _cpp_record_operand(first(args)) && _record_array(first(args).T)
        A = first(args)
        if f in (size, lastindex) && length(args) == 2
            return _cpp_record_extent(ctx, A, args[2])
        elseif f === firstindex
            return _cpp_literal(ctx, Int64(1))
        elseif length(args) == 1 && f in (length, lastindex, isempty, eachindex)
            n = _cpp_record_length(ctx, A)
            f in (length, lastindex) && return n
            f === isempty && return _CppValue("(" * n.code * " == 0)", Bool)
            return _CppValue("rk_cpp::range{1, " * n.code * "}", UnitRange{Int64})
        elseif f === axes
            length(args) == 2 && return _CppValue("rk_cpp::range{1, " *
                _cpp_record_extent(ctx, A, args[2]).code * "}", UnitRange{Int64})
            return _cpp_tuple([_CppValue("rk_cpp::range{1, " * _cpp_record_extent(ctx, A, d).code * "}",
                                         UnitRange{Int64}) for d in 1:ndims(A.T)])
        end
    end
    # A read that is total over indices calls the authored `size` and `getindex`.
    total = f in (get, checkbounds) ? _cpp_total_read(ctx, f, args) : nothing
    total === nothing || return total
    f === checkbounds && _cpp_record_operand(first(args)) && _record_array(first(args).T) &&
        length(args) >= 2 && return _cpp_record_bounds(ctx, args)
    _cpp_call(ctx, f, Any[_cpp_stored_entries(ctx, a) for a in args])
end

# The extents the authored `size(A)` gives, held once.
function _cpp_record_size(ctx, A)
    extents = _cpp_value(ctx, _cpp_call(ctx, size, Any[A]))
    extents.T <: NTuple{ndims(A.T),Integer} || _cpp_error(ctx, "`size` of a `", A.T, "` gives a ", extents.T,
        "; a tuple of ", ndims(A.T), " integers is translated")
    _cpp_held_record(ctx, extents)
end
_cpp_record_part(extents, d) =
    _CppValue("static_cast<int64_t>(" * _cpp_field_code(extents.code, d) * ")", Int64)
function _cpp_record_extent(ctx, A, d)
    k = d isa _CppValue ? d.literal : d
    if k isa Integer && k >= 1
        return k > ndims(A.T) ? _cpp_literal(ctx, Int64(1)) : _cpp_record_part(_cpp_record_size(ctx, A), k)
    end
    # A dimension known only at run time: 1 past the last, an error below 1.
    extents = _cpp_record_size(ctx, A)
    at = _cpp_name!(ctx, :size_dimension)
    _cpp_line!(ctx, "const int64_t $at = $(_cpp_index(ctx, _cpp_literal(ctx, d)));")
    _cpp_guard!(ctx, "$at < 1", 3, "std::out_of_range(\"RK array dimension\")")
    _CppValue("(" * join(("$at == $j ? $(_cpp_record_part(extents, j).code) : " for j in 1:ndims(A.T))) *
              "int64_t(1))", Int64)
end
function _cpp_record_length(ctx, A)
    extents = _cpp_record_size(ctx, A)
    foldl((a, b) -> _cpp_call(ctx, *, Any[a, b]), (_cpp_record_part(extents, d) for d in 1:ndims(A.T)))
end
# `checkbounds(A, i, j)`, as an authored `getindex` writes it.
function _cpp_record_bounds(ctx, args)
    A = first(args)
    length(args) - 1 in (1, ndims(A.T)) || _cpp_error(ctx, "`checkbounds` of a `", A.T,
        "` with ", length(args) - 1, " indices is not translated yet; one index or one per axis is")
    linear = length(args) - 1 < ndims(A.T)
    extents = linear ? nothing : _cpp_record_size(ctx, A)
    for (d, i) in enumerate(args[2:end])
        n = linear ? _cpp_record_length(ctx, A) : _cpp_record_part(extents, d)
        _cpp_value(ctx, i).T <: Integer || _cpp_error(ctx, "`checkbounds` of a `", first(args).T,
            "` with a ", _cpp_value(ctx, i).T, " index is not translated yet; an integer index is")
        at = _cpp_name!(ctx, :checked_index)
        _cpp_line!(ctx, "const int64_t $at = $(_cpp_index(ctx, i));")
        _cpp_guard!(ctx, "$at < 1 || $at > $(n.code)", 3,
                    "std::out_of_range(\"RK array index\")")
    end
    _CppValue("", Nothing)
end

# A record array as the dense array of its entries; any other operand as it is.
function _cpp_stored_entries(ctx, a)
    a isa _CppValue && _record_array(a.T) || return a
    entries = _record_entries(a.T)
    entries isa String && _cpp_error(ctx, "the entries of a ", entries, ", so a library method of it is not translated")
    value = _cpp_value(ctx, _cpp_call(ctx, entries, Any[a]))
    name = _cpp_name!(ctx, :entries)
    _cpp_line!(ctx, "auto $name = $(value.code);")
    _CppValue(name, value.T, value.owned)
end

# `A[i, j]` of a record as source spells it.
function _cpp_record_ref(ctx, A, indices)
    child = _cpp_subcontext(ctx)
    values = Any[]
    for (d, index) in enumerate(indices)
        child.locals[:begin] = _cpp_literal(ctx, Int64(1))
        if _kernel_mentions_any(index, Set([:end]))
            child.locals[:end] = _cpp_call(child, lastindex, length(indices) == 1 ? Any[A] :
                                           Any[A, _cpp_literal(child, Int64(d))])
        end
        push!(values, _cpp_expr(child, index))
    end
    append!(ctx.lines, child.lines)
    _cpp_call(ctx, getindex, Any[A; values])
end

# A struct constructed by a constructor with no recorded source, which Julia
# writes inside the type (`new`) or generates: its lowered code, statement by
# statement. A branch must be decided by types, as Julia's own constructors'
# are; a check of a value belongs in a recorded helper. A struct without
# fields (`Val{:+}()`, a dispatch tag) is its one instance, a value known while
# translating that its type alone represents, as `jax_source` holds it; its
# constructor's lowered code still runs, so an authored check in it still runs.
_cpp_singleton(@nospecialize(T)) = T isa DataType && Base.issingletontype(T) && fieldcount(T) == 0
function _cpp_construct(ctx, F, args)
    types = _cpp_argtypes(args)
    all(T -> T isa Type, types) || return nothing
    T = Core.Compiler.return_type(F, Tuple{types...})
    _record_struct(T) || _cpp_singleton(T) || return nothing
    selected = _record_method(F, types)
    selected === nothing && return nothing
    method = selected.method
    method.isva && _cpp_error(ctx, "the constructor `", method.sig, "` takes a variable number of ",
                              "arguments, which is not translated yet")
    code = Base.uncompressed_ast(method)
    statics = ccall(:jl_type_intersection_with_env, Any, (Any, Any),
                    Tuple{Type{F},types...}, method.sig)[2]
    push!(ctx.stack, string(F))
    value = _cpp_lowered_body(ctx, F, code, args, statics)
    pop!(ctx.stack)
    value
end

# The trailing arguments of a Vararg method, which its last slot holds as one
# tuple: a call that splats them (`f(args...)`) passes each on as it is, and
# any other read of the slot is the tuple of their values.
struct _CppVarargs
    values::Vector{Any}
end

# A lowered body, statement by statement. `what` names it in refusals: the
# constructor or the function `F`. A Vararg method (`nargs`, its slot count with
# `F` itself) holds its trailing arguments in its last slot (`_CppVarargs`).
function _cpp_lowered_body(ctx, F, code, args, statics; what = "constructor",
                           isva = false, nargs = length(args) + 1)
    slots = Dict{Int,Any}(1 => F)
    fixed = isva ? nargs - 2 : length(args)
    for i in 1:fixed
        slots[i + 1] = args[i]
    end
    isva && (slots[nargs] = _CppVarargs(Any[args[fixed + 1:end]...]))
    results = Dict{Int,Any}()
    read(x) = x isa Core.SSAValue ? results[x.id] :
        x isa Core.SlotNumber ? slots[x.id] :
        x isa Core.Argument ? slots[x.n] :
        x isa QuoteNode ? _cpp_literal(ctx, x.value) :
        x isa GlobalRef ? _cpp_lowered_global(ctx, what, F, x) :
        x isa Expr && x.head === :static_parameter ? _cpp_lowered_constant(ctx, statics[x.args[1]]) :
        x isa Expr && x.head === :boundscheck ? _cpp_static_bool(true) :
        x isa Expr ? run(x) : _cpp_lowered_constant(ctx, x)
    # Julia evaluates a statement once, where it stands.
    hold(v) = v isa _CppValue && v.literal === nothing && !_cpp_is_function(v) ? _cpp_argument!(ctx, v, false) : v
    function run(x)
        if x isa Expr && x.head === :new
            T = read(x.args[1])
            _cpp_singleton(T) && length(x.args) == 1 && return T.instance
            return _cpp_record_value(ctx, T, Any[read(a) for a in x.args[2:end]])
        end
        x isa Expr && x.head in (:static_parameter, :boundscheck) && return read(x)
        x isa Expr || return read(x)
        x.head === :call || _cpp_error(ctx, "the ", what, " `", F, "` holds the lowered construct `",
                                       x.head, "`, which is not translated yet")
        f = read(x.args[1])
        operands = Any[read(a) for a in x.args[2:end]]
        # `g(args...)`: each splatted tuple's values are `g`'s arguments.
        f === Core._apply_iterate && length(operands) >= 2 && operands[1] === iterate &&
            return _cpp_call(ctx, operands[2], _cpp_splatted(ctx, what, F, operands[3:end]))
        # A global of a module known while translating (`getglobal(M, name)`
        # of static parameters, as a dispatcher selects its callee) is that value.
        f === Core.getglobal && length(operands) == 2 && operands[1] isa Module &&
            operands[2] isa Symbol &&
            return _cpp_lowered_global(ctx, what, F, GlobalRef(operands[1], operands[2]))
        operands = Any[o isa _CppVarargs ? _cpp_varargs_tuple(ctx, what, F, o) : o for o in operands]
        f === Core.fieldtype && operands[1] isa Type && operands[2] isa _CppValue &&
            return fieldtype(operands[1], Int(operands[2].literal))
        f === Core.apply_type && return _cpp_lowered_type(ctx, what, F, x.args[2:end], operands)
        f === convert && length(operands) == 2 && first(operands) isa Type &&
            operands[2] isa _CppValue && operands[2].T <: first(operands) && return operands[2]
        _cpp_call(ctx, f, operands)
    end
    i = 1
    while i <= length(code.code)
        st = code.code[i]
        if st isa Core.ReturnNode
            value = read(st.val)
            return value isa _CppVarargs ? _cpp_varargs_tuple(ctx, what, F, value) : value
        elseif st isa Core.GotoNode || st isa Core.GotoIfNot
            next = i + 1
            if st isa Core.GotoNode
                next = Int(st.label)
            else
                decided = _cpp_static_condition(read(st.cond))
                decided === nothing && _cpp_error(ctx, "the ", what, " `", F, "` branches on a value ",
                    "in code Julia does not record as source. Move the branch into an `@traceable` ",
                    "helper and construct the fields there")
                decided || (next = Int(st.dest))
            end
            next > i || _cpp_error(ctx, "the ", what, " `", F, "` has a loop in code Julia does not ",
                "record as source. Move the loop into an `@traceable` helper")
            i = next
            continue
        elseif st isa Expr && st.head === :(=)
            value = hold(run(st.args[2]))
            slots[(st.args[1]::Core.SlotNumber).id] = value
            results[i] = value
        elseif st === nothing || st isa LineNumberNode || st isa Core.NewvarNode ||
               st isa Expr && st.head in (:meta, :code_coverage_effect, :inbounds)
            results[i] = nothing
        else
            value = hold(run(st))
            _cpp_is_bottom(value) && return value
            results[i] = value
        end
        i += 1
    end
    _cpp_error(ctx, "the lowered ", what, " `", F, "` does not return")
end

# A global a lowered body reads: a function, type or module known while
# translating. A number or array stays a runtime input, as in recorded source
# (`_cpp_lookup`); a constructor keeps reading a constant as its literal.
function _cpp_lowered_global(ctx, what, F, ref::GlobalRef)
    isdefined(ref.mod, ref.name) || _cpp_error(ctx, "the ", what, " `", F, "` reads `", ref.mod, ".",
                                               ref.name, "`, which is not defined")
    v = getglobal(ref.mod, ref.name)
    what == "function" && v isa Union{Number,AbstractArray} && !(v isa AbstractIrrational) &&
        _cpp_error(ctx, "global numerical value `", ref.name, "` read by the function `", F,
                   "` must remain a runtime HAVE input")
    _cpp_literal(ctx, v)
end

# A constant of a lowered body. A Boolean stays known while translating, as an
# integer literal does, so it can decide a branch or parameterize a type.
_cpp_lowered_constant(ctx, x) = x isa Bool ? _cpp_static_bool(x) : _cpp_literal(ctx, x)

# `T{P...}` in a lowered body: its parameters are values known while
# translating, such as `false` in StanBlocks' `_JuliaCallScope{M}() =
# _JuliaCallScope{M,false}()`. A literal of the lowered code stands for itself;
# a parameter computed at run time cannot name a type.
function _cpp_lowered_type(ctx, what, F, sources, operands)
    parameters = map(sources, operands) do source, operand
        source isa QuoteNode && return source.value
        source isa Union{Core.SSAValue,Core.SlotNumber,Core.Argument,GlobalRef,Expr} || return source
        operand isa _CppValue || return operand
        operand.literal === nothing && _cpp_error(ctx, "the ", what, " `", F, "` builds a type from ",
            "a value known only at run time, which is not translated")
        operand.literal
    end
    Core.apply_type(parameters...)
end

function _cpp_splatted(ctx, what, F, tuples)
    values = Any[]
    for t in tuples
        if t isa _CppVarargs
            append!(values, t.values)
        elseif t isa Tuple
            append!(values, t)
        else
            _cpp_error(ctx, "the ", what, " `", F, "` splats a ", _cpp_operand_type(t),
                       " in its lowered code, which is not translated yet")
        end
    end
    values
end

# Trailing arguments read as a tuple, other than by a splat: the tuple of their
# values, as the `(a, b)` literal builds it.
function _cpp_varargs_tuple(ctx, what, F, v::_CppVarargs)
    values = Any[x isa Symbol ? _cpp_value(ctx, x) : x for x in v.values]
    all(x -> x isa _CppValue, values) || _cpp_error(ctx, "the ", what, " `", F,
        "` reads its trailing arguments as a tuple holding a value known only while translating ",
        "(such as a function), which is not translated yet")
    _cpp_tuple(values)
end

# A package's plain function with no recorded source and no translation of its
# own: its lowered code, when that is straight-line, as `jax_source` translates
# such a helper (`_jax_lowered_call`). StanBlocks' `jcall` dispatcher, through
# which a `@deffun` body calls every function, is one. Code with a branch or a
# loop needs recorded source, whose structure the translation keeps; Julia's
# and this package's own functions keep their translations, so for both the
# refusal stands.
const _CPP_LOWERING_STACK = Any[]
function _cpp_lowered_call(ctx, f, args)
    f isa Function && !(f isa Core.Builtin) && Base.issingletontype(typeof(f)) || return nothing
    types = _cpp_argtypes(args)
    selected = _record_method(f, types)
    (selected === nothing || selected.library) && return nothing
    method = selected.method
    Base.hasgenerator(method) && return nothing
    code = Base.uncompressed_ast(method)
    any(st -> st isa Union{Core.GotoNode,Core.GotoIfNot} ||
              st isa Expr && st.head in (:enter, :leave, :pop_exception), code.code) && return nothing
    statics = ccall(:jl_type_intersection_with_env, Any, (Any, Any),
                    Tuple{typeof(f),types...}, method.sig)[2]
    key = (f, Tuple(types))
    key in _CPP_LOWERING_STACK && _cpp_error(ctx, "the function `", f, "` calls itself with argument ",
        "types (", join(string.(types), ", "), ") in its lowered code, which is not translated")
    push!(_CPP_LOWERING_STACK, key)
    push!(ctx.stack, string(f))
    try
        return _cpp_lowered_body(ctx, f, code, args, statics; what = "function",
                                 isva = method.isva, nargs = Int(method.nargs))
    finally
        pop!(ctx.stack)
        pop!(_CPP_LOWERING_STACK)
    end
end
