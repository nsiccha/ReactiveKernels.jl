# A function written in source as a value: `v -> a * v`, a call's `do` block
# or `function (v) … end`, passed to a kernel, a recorded helper or a Base
# reduction, or bound to a local (snag `cpp-source-lambd-226c7464`). It is
# known while translating, so it needs no C++ value: this record carries its
# source and what it captures, and every call of it lowers the body over the
# call's arguments. The captured numbers and arrays are the runtime values
# they were, never constants of the emitted source, and where a call becomes a
# C++ function of its own (`_cpp_function_call`) they are its parameters.
#
# A body reads what it captures. Julia shares a captured local with the scope
# around it, so a body that assigns one is refused, and captured arrays are
# borrowed, so a body that writes one's elements is refused as writing an
# input is. A C++ local is named by its storage, so a capture the enclosing
# body assigns between two calls is read as it is at each call, as in Julia.
struct _CppClosure <: Function
    # The source as written, for messages.
    source::Expr
    params::Vector{Symbol}
    # The declared type of each parameter, or `nothing`.
    param_types::Vector{Any}
    body::Any
    source_module::Module
    # The captures of the source record around it, which name embedded objects.
    source_captures::Any
    names::Vector{Symbol}
    captures::Vector{Any}
end
Base.deepcopy_internal(f::_CppClosure, stackdict::IdDict) = Emission.deepcopy_code_fields(f, stackdict)
_cpp_closure_text(f::_CppClosure) = string(Emission.without_line_numbers(f.source))
Base.show(io::IO, f::_CppClosure) = print(io, _cpp_closure_text(f))
_cpp_value(ctx, f::_CppClosure) = _cpp_error(ctx, "the function `", f,
    "` is stored, returned or used as a number here; C++ emission translates a function only where it is called")
# A function of the translated source, or one the program names (`abs`): a
# value known while translating that a plan's recipe or a call may pass on.
_cpp_is_function(x) = x isa Function || x isa Union{KernelSpec,PreparedKernel}

# The parameters and body of a function literal, or `nothing` for any other
# expression.
function _cpp_function_literal(ex)
    Meta.isexpr(ex, :(->), 2) && return ex.args[1], ex.args[2]
    Meta.isexpr(ex, :function, 2) && !Meta.isexpr(ex.args[1], (:call, :where)) &&
        return ex.args[1], ex.args[2]
    nothing
end
function _cpp_closure(ctx, ex)
    signature, body = _cpp_function_literal(ex)
    text = string(Emission.without_line_numbers(ex))
    params, param_types = Symbol[], Any[]
    for p in (Meta.isexpr(signature, :tuple) ? signature.args : Any[signature])
        name, T = Meta.isexpr(p, :(::), 2) ? (p.args[1], _cpp_type_operand(ctx, p.args[2])) : (p, nothing)
        name isa Symbol || _cpp_error(ctx, "the parameter `", Emission.without_line_numbers(p), "` of the function `", text,
            "` is not translated yet; a name, with or without a declared type, is")
        push!(params, name)
        push!(param_types, T)
    end
    # Every local of this scope the body names outside its own parameters and
    # assignments, and those it assigns, which Julia shares with this scope.
    free = Emission.symbols_read!(Symbol[], body, Set{Symbol}(params))
    for name in _cpp_closure_assigned(body, params)
        (haskey(ctx.locals, name) || haskey(ctx.pending, name) || haskey(ctx.declarations, name)) &&
            _cpp_error(ctx, "the function `", text, "` assigns `", name,
                "`, a local of the scope around it; C++ emission does not translate that yet")
    end
    names, captures = Symbol[], Any[]
    for name in free
        haskey(ctx.locals, name) || haskey(ctx.unbound, name) || haskey(ctx.pending, name) ||
            haskey(ctx.declarations, name) || continue
        value = _cpp_lookup(ctx, name)
        push!(names, name)
        push!(captures, _cpp_captured!(ctx, value))
    end
    _CppClosure(ex, params, param_types, body, ctx.source_module, ctx.captures, names, captures)
end
# A captured value is read at any later call, so no read of it is its
# storage's last, and it is held in a local where its code computes it.
_cpp_captured!(ctx, value) = value
function _cpp_captured!(ctx, value::_CppValue)
    _cpp_is_nothing(value) && return value
    _cpp_is_bottom(value) && return value
    _cpp_end_expiry!(ctx, value)
    _cpp_end_field_expiry!(ctx, value)
    _cpp_is_local_name(ctx, value.code) || _cpp_names_storage(value.code) || value.literal !== nothing ||
        (value = _cpp_argument!(ctx, value, false))
    _CppValue(value.code, value.T, _cpp_borrowed(value.T), value.literal)
end
# The names the body of a function assigns in its own scope, which is the
# enclosing scope's where that has a local of the name. A nested loop or `let`
# assigns an outer name too, unless it declares it.
function _cpp_closure_assigned(body, params)
    names = Set{Symbol}()
    function visit(ex, bound)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return
        if ex.head === :local
            for declaration in ex.args
                Meta.isexpr(declaration, :(=), 2) && visit(declaration.args[2], bound)
                union!(bound, _cpp_local_names(declaration))
            end
        elseif (literal = _cpp_function_literal(ex)) !== nothing
            visit(literal[2], Emission.binder_names!(copy(bound), literal[1]))
        elseif ex.head in (:let, :for) && length(ex.args) == 2
            inner = copy(bound)
            for binding in (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]])
                Meta.isexpr(binding, :(=), 2) && visit(binding.args[2], inner)
                union!(inner, _cpp_local_names(binding))
            end
            visit(ex.args[2], inner)
        elseif ex.head === :while
            foreach(x -> visit(x, copy(bound)), ex.args)
        elseif ex.head === :generator
            foreach(x -> visit(Meta.isexpr(x, :(=), 2) ? x.args[2] : x, copy(bound)), ex.args)
        elseif ex.head in (:tuple, :parameters)
            # A named tuple's fields are spelled as assignments.
            foreach(x -> visit(Meta.isexpr(x, (:(=), :kw), 2) ? x.args[2] : x, bound), ex.args)
        else
            if ex.head in (:(=), :(+=), :(-=), :(*=), :(/=))
                foreach(name -> name in bound || push!(names, name), _cpp_local_names(ex.args[1]))
            end
            foreach(x -> visit(x, bound), ex.args)
        end
    end
    # Declarations hold for the whole body, wherever they are written.
    bound = Set{Symbol}(params)
    visit(body, bound)
    sort!(collect(setdiff!(names, bound)))
end

# A call lowers the body as a source body of its own whose arguments are the
# captures and the parameters: one C++ function per argument signature in the
# portable runtime.
_cpp_call(ctx, f::_CppClosure, args) = _cpp_closure_call(ctx, f, args)
_cpp_takes_storage(::_CppClosure) = true
function _cpp_closure_call(ctx, f::_CppClosure, args)
    length(args) == length(f.params) || _cpp_error(ctx, "the function `", f, "` of ", length(f.params),
        " arguments is called with ", length(args))
    for (name, T, value) in zip(f.params, f.param_types, args)
        T === nothing && continue
        S = _cpp_operand_type(value)
        S <: T || _cpp_error(ctx, "argument `", name, "` of the function `", f, "` must have type ", T, "; got ", S)
    end
    locals = Dict{Symbol,Any}(zip(f.names, f.captures))
    for (name, value) in zip(f.params, args)
        locals[name] = value
    end
    push!(ctx.stack, "(" * join(f.params, ", ") * ") -> …")
    result = _cpp_lambda(ctx, f.body; locals, mod = f.source_module, captures = f.source_captures,
                         arguments = [f.names; f.params])
    pop!(ctx.stack)
    result
end

# A function passed to a call that becomes a C++ function of its own takes its
# runtime captures along as parameters. `_cpp_lift` replaces each by its
# position among them (`_CppCapture`), so calls with functions of one source
# share one C++ function; `_cpp_unlift` puts the parameters in their place.
struct _CppCapture
    index::Int
end
_cpp_is_runtime(x) = x isa _CppValue && !_cpp_is_nothing(x)
_cpp_lift(x, captured) = x
function _cpp_lift(f::_CppClosure, captured)
    captures = map(f.names, f.captures) do name, x
        _cpp_is_runtime(x) || return _cpp_lift(x, captured)
        push!(captured, name => x)
        _CppCapture(length(captured))
    end
    _cpp_with_captures(f, captures)
end
_cpp_lift(f::ComposedFunction, captured) = ComposedFunction(_cpp_lift(f.outer, captured), _cpp_lift(f.inner, captured))
_cpp_unlift(x, bound) = x
_cpp_unlift(x::_CppCapture, bound) = bound[x.index]
_cpp_unlift(f::_CppClosure, bound) = _cpp_with_captures(f, Any[_cpp_unlift(x, bound) for x in f.captures])
_cpp_unlift(f::ComposedFunction, bound) = ComposedFunction(_cpp_unlift(f.outer, bound), _cpp_unlift(f.inner, bound))
# The parameters a C++ function declares for lifted captures, as its locals.
function _cpp_captured_parameters!(ctx, params, captured)
    map(captured) do (name, value)
        binding = _cpp_name!(ctx, name)
        push!(params, _cpp_parameter_type(ctx, value) * " " * binding)
        _cpp_note_parameter!(ctx, binding, value.T)
        _CppValue(binding, value.T, value.owned)
    end
end
_cpp_with_captures(f::_CppClosure, captures) = _CppClosure(f.source, f.params, f.param_types, f.body,
    f.source_module, f.source_captures, f.names, captures)

# Two functions are the same argument of a called body when their sources,
# lexical scopes and captures are (`_CppEqual`).
_cpp_closure_key(f::_CppClosure) = (f.params, f.param_types, Emission.without_line_numbers(f.body), f.source_module,
                                    f.source_captures, f.names, f.captures)
_cpp_same_typed(a::_CppClosure, b::_CppClosure) =
    _cpp_same_value(_cpp_closure_key(a), _cpp_closure_key(b))
_cpp_hash(f::_CppClosure, h::UInt) = _cpp_hash(Emission.without_line_numbers(f.body), hash(f.params, h))

# A local that holds a function (`g = v -> a * v`) names it while translating.
# It keeps one function: which one a conditional or a loop left in it is not
# known then.
function _cpp_bind_closure!(ctx, name, f::Function)
    haskey(ctx.locals, name) && _cpp_error(ctx, "local `", name, "` is assigned the function `", f,
        "` after another value; C++ emission translates a local that keeps one function")
    T = get(ctx.declarations, name, Any)
    f isa T || _cpp_error(ctx, "local `", name, "` is declared ", T, " and assigned the function `", f, "`")
    haskey(ctx.pending, name) && _cpp_error(ctx, "local `", name, "` is assigned the function `", f,
        "` in an arm of a conditional; C++ emission translates a local that keeps one function")
    ctx.locals[name] = f
end
