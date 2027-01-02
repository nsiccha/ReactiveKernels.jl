# The device form of a method made of kernels. `ProceduresDevice` runs any array
# code; this file is the part that knows a kernel.

# A declared input takes the device's array where it takes the `Array` that this stands
# for, also inside a tuple or a named tuple.
const _HasDevice = Union{Tuple,NamedTuple,ProceduresDevice.DeviceArray,ProceduresDevice.ArrayList}
@inline (check::_AuthoredInputCheck{T})(value::_HasDevice) where {T} =
    value isa T || _takes_device(T, typeof(value)) ? nothing : throw(MethodError(check, (value,)))
# A list of an item's arrays and of others has no type that stands for Julia's.
@inline (check::_AuthoredInputCheck{T})(value::Array) where {T} = value isa T || _takes_device(T, typeof(value)) ? nothing : _refuses_list(check, value)
@noinline _refuses_list(check::_AuthoredInputCheck{T}, value) where {T} =
    any(k -> isassigned(value, k) && _in_storage(typeof(value[k])), eachindex(value)) ? ProceduresDevice._needs_julias(string("a kernel takes a `", T, "`")) : throw(MethodError(check, (value,)))
_stands_for(@nospecialize(D)) = D <: ProceduresDevice.RecordArray ? Array{_stands_for(eltype(D)),ndims(D)} :
    D <: ProceduresDevice.DeviceArray ? Array{eltype(D),ndims(D)} :
    D <: ProceduresDevice.ArrayList ? Vector{_stands_for(eltype(D))} :
    D <: Array && isconcretetype(eltype(D)) && !(eltype(D) <: Number) ? Array{_stands_for(eltype(D)),ndims(D)} :
    D <: Tuple && isconcretetype(D) ? Tuple{map(_stands_for, fieldtypes(D))...} :
    D <: NamedTuple && isconcretetype(D) ? NamedTuple{fieldnames(D),Tuple{map(_stands_for, fieldtypes(D))...}} : D
@generated _takes_device(::Type{T}, ::Type{D}) where {T,D} = _stands_for(D) <: T

# A device's array holds the numbers of the `Array` that it stands for, so the log of a
# stored logistic reads the operand of the logistic there too.
@inline _rw_log_input(::ProceduresDevice.DeviceArray{<:_NativeBroadcastReal}) = true
@inline _rw_log_input(b::ProceduresDevice.ArenaBroadcast) = _rw_log_call(b)
# Reading its entries cannot throw, so an `exp.(x)` or `logistic.(x)` that nothing reads takes
# no storage there. What is computed where it is read (`Applied`) may call any function.
@inline _rw_plain_entries(::ProceduresDevice.DeviceArray{T}) where {T} = _rw_plain_type(T)
@inline _rw_plain_entries(::ProceduresDevice.Unstored{T,N,S}) where {T,N,S} = S <: ProceduresDevice.DeviceArray && _rw_plain_type(T)
@inline _rw_plain_entries(x::ProceduresDevice.Wrapped) = _rw_plain_entries(parent(x))
@inline _rw_plain_entries(x::ProceduresDevice.Within) = _rw_plain_entries(x.array)
@inline _rw_plain_entries(x::SubArray{<:Any,<:Any,<:ProceduresDevice.DeviceArray,I}) where {I} =
    I <: Tuple{Vararg{Union{_RwPlainIndex,ProceduresDevice.DeviceArray{<:Base.BitInteger}}}} && _rw_plain_entries(parent(x))
# Lengths that do not meet fail the item. Base's `axes` puts them into a message, which a
# graphics card cannot compile.
@inline _rw_sizes_meet(b::ProceduresDevice.ArenaBroadcast) =
    (ProceduresDevice._shape(ProceduresDevice._arena_of(b), b); true)

# A prepared kernel as plain data: its generated code, and its bound data, which
# all slots read.
struct _DeviceKernel{F,C<:Tuple,O<:Tuple}
    native::F
    constants::C
    callables::O
    # Whether a result can be the entries of a list (`_joined_last`).
    lends::Bool
    # Whether it asks for the type of an array.
    asks::Bool
end

# `k` for the path without an exception handler, or `nothing` if it needs the handler.
# Inspect the program the slot runs. With ordinary floating-point arrays,
# input checks come first, and a broadcast of Base arithmetic checks its
# shape and storage in the arena. Only local names can supply its operands.
function ProceduresDevice._on_status(@nospecialize(k::_DeviceKernel))
    k.asks && return nothing
    all(isnothing, k.constants) && all(f -> f isa Union{Nothing,_TracedFunction}, k.callables) || return nothing
    _native_generated_function(k.native) isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return nothing
    program = _program_expression(k.native)
    args, body = program.args
    plain = _with_base_arithmetic(body, k.callables)
    _status_arithmetic(plain, first(args.args), Set{Symbol}(args.args[4:end])) || return nothing
    plain === body && return k
    _DeviceKernel(compile(Expr(program.head, args, plain)), k.constants, map(Returns(nothing), k.callables), k.lends, k.asks)
end
# One `@traceable` method of a Base operator, such as the product of an author's own matrix
# type, binds that operator to the arena in every kernel (`_bound_traced`). For numbers that
# no such method takes, the operator's name alone calls the same method.
function _with_base_arithmetic(ex, callables)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :call, 4) && ex.args[1] === GlobalRef(@__MODULE__, :_bound_traced)
        read, op = ex.args[3], ex.args[4]
        return Meta.isexpr(read, :ref, 2) && read.args[1] === _CALLABLES_ARG && read.args[2] isa Int &&
            _leaves_floats(callables[read.args[2]], op) ? op : ex
    end
    args = Any[_with_base_arithmetic(a, callables) for a in ex.args]
    all(i -> args[i] === ex.args[i], eachindex(args)) ? ex : Expr(ex.head, args...)
end
# Whether `t` is `op` and none of its marked methods takes two numbers of this path's arrays.
function _leaves_floats(@nospecialize(t), op)
    t isa _TracedFunction && op isa GlobalRef || return false
    f = getglobal(op.mod, op.name)
    numbers = Tuple{typeof(f),Union{Float32,Float64},Union{Float32,Float64}}
    f === t.f && all(M -> typeintersect(M.parameters[1], numbers) === Union{}, fieldtypes(typeof(t.methods)))
end
function _status_arithmetic(ex, arena, names)
    ex isa Symbol && return ex in names
    ex isa LineNumberNode && return true
    ex isa Expr || return false
    a = ex.args
    ex.head === :meta && return length(a) == 1 && a[1] === :inline
    ex.head in (:block, :return) && return all(x -> _status_arithmetic(x, arena, names), a)
    if ex.head === :let
        inner = copy(names)
        return all(x -> _status_arithmetic(x, arena, inner), a)
    end
    if Meta.isexpr(ex, :(=), 2) && a[1] isa Symbol && _status_arithmetic(a[2], arena, names)
        push!(names, a[1])
        return true
    end
    local_name(x) = x isa Symbol && x in names
    Meta.isexpr(ex, :call, 3) && a[1] === GlobalRef(@__MODULE__, :_input_check) &&
        return a[2] isa QuoteNode && a[2].value isa _AuthoredInputCheck && local_name(a[3])
    Meta.isexpr(ex, :call, 4) && a[1] === GlobalRef(ProceduresDevice, :made) && a[2] === arena &&
        a[3] === GlobalRef(@__MODULE__, :_native_broadcast_materialize) || return false
    bc = a[4]
    Meta.isexpr(bc, :call, 4) && bc.args[1] === GlobalRef(@__MODULE__, :_native_broadcasted) || return false
    op = bc.args[2]
    op isa GlobalRef && op.mod === Base && op.name in (:+, :-, :*, :/, :min, :max) &&
        local_name(bc.args[3]) && local_name(bc.args[4])
end

# A stricter case of _on_status: the only use of the arena is the
# materialization of the returned broadcast. Keep the kernel's own argument
# checks and arithmetic, giving that materialization a possible destination.
function ProceduresDevice._one_broadcast(@nospecialize(k::_DeviceKernel))
    body = _program_expression(k.native).args[2]
    while Meta.isexpr(body, :block)
        lines = filter(x -> !(x isa LineNumberNode || Meta.isexpr(x, :meta)), body.args)
        if length(lines) == 1
            body = only(lines)
            continue
        end
        length(lines) >= 2 && all(_into_type_check, @view lines[1:end-2]) || return false
        store, ret = lines[end-1:end]
        Meta.isexpr(store, :(=), 2) && Meta.isexpr(ret, :return, 1) && only(ret.args) === store.args[1] || return false
        rhs = store.args[2]
        while Meta.isexpr(rhs, :let, 2) || Meta.isexpr(rhs, :block, 1)
            if rhs.head === :let
                all(b -> Meta.isexpr(b, :(=), 2) && b.args[2] isa Symbol, _scope_let_bindings(rhs)) || return false
            end
            rhs = last(rhs.args)
        end
        return Meta.isexpr(rhs, :call, 4) && rhs.args[1] === GlobalRef(ProceduresDevice, :made)
    end
    false
end
@inline function ProceduresDevice.called(arena::ProceduresDevice.Arena, into::ProceduresDevice.IntoOperand{I},
                                         args::Vararg{Any,N}) where {I,N}
    k = into.kernel
    inputs = ProceduresDevice._broadcast_args(arena, args, I, args[I])
    @inline RuntimeGeneratedFunctions.generated_callfunc(k.native, args[I], k.constants, k.callables, inputs...)
end
@inline function ProceduresDevice.made(out::ProceduresDevice.RunningResult, ::typeof(_native_broadcast_materialize),
                                       bc::Base.Broadcast.Broadcasted)
    # The row and running vector have equal sizes. On later passes a
    # destination entry only aliases the source entry at that same index.
    ProceduresDevice._fill_result!(out.dest, bc) do b, i
        ProceduresDevice._entry(b, ProceduresDevice.Direct(i))
    end
    ProceduresDevice.RunningResult(out.dest, out.dest)
end
@inline function ProceduresDevice.made(out::ProceduresDevice.SingleArray, f::typeof(_native_broadcast_materialize),
                                       bc::Base.Broadcast.Broadcasted)
    # Direct entry-by-entry access is safe even for x .* x. A singleton
    # can grow, and different shapes can fail, so keep the ordinary path.
    ProceduresDevice._all_fit(bc, size(out)) || return ProceduresDevice.made(out.arena, f, bc)
    ProceduresDevice._evaluate!(out, bc)
end

# `known` is what was found so far for the functions and children that its code calls.
# Every kernel has a type of its own. So the functions that prepare one for a slot are compiled
# once for all kernels (`@nospecialize`, also below). Otherwise the first use of a method waits
# until Julia has compiled them again for each of its kernels.
function _DeviceKernel(@nospecialize(k::PreparedKernel), known = IdDict{Any,Any}())
    k = _device_prepared(k)
    _leave!(known, _held_question(k.constants, known))
    known[:asks] = _asks_for_types(k)
    # Whether an answer that depends on the kind of an array can come from what the kernel is bound to.
    known[:asked] = get(known, :asked, false) || _found_at((ex, value) -> _asks_left(ex, value) || _tells_kind(ex, value) ||
        _names_asking(known)(ex, value) || _names_telling_kind(known)(ex, value), k) !== nothing
    known[:asked] && _holds_special(k.constants) && _leave!(known, _OF_SPECIAL_DATA)
    # Whether an answer to a type can come from what the kernel makes: also a function that it calls,
    # or the kernel around, can ask.
    known[:told] = get(known, :told, false) || known[:asks] || _found_at(_names_asking(known, 1), k) !== nothing
    callables = map((f, recipe) -> _arena_callable(f, recipe, known), k.callables, k.lowered_recipes)
    # A step that writes into what it is given calls its operation on copies, as a constant.
    lends = _joins_a_list(k.ast) || _lends_bound_result(k.ast) || any(r -> _joins_a_list(something(_called_on_copies(r), r).source), k.lowered_recipes)
    for r in k.lowered_recipes
        op = _called_on_copies(r)
        op === nothing || (known[(op, nothing)] = _arena_callable(op.f, _before_copies(r, op), known))
    end
    stored = _without_bound_storage(k.constants)
    constants = _slot_constant(stored, known)
    code, callables = _arena_code(k, constants, callables, known, constants === stored ? Returns(false) : f -> !(f isa Function))
    _DeviceKernel(code, constants, callables, lends, known[:asked])
end
# What Julia makes of a `Symmetric`, of a sparse matrix or of `x'` can be one again and no `Array`,
# which the arrays of a slot do not show.
const _OF_SPECIAL_DATA = "a kernel asks for the type of an array and is bound to data such as a `Symmetric` or a sparse matrix"
_holds_special(x) = false
_holds_special(x::Union{Tuple,NamedTuple}) = any(_holds_special, x)
_holds_special(x::AbstractArray) = !_is_ordinary(typeof(x))
_is_ordinary(@nospecialize(T)) = T <: Union{Array,BitArray,AbstractRange,ProceduresDevice.Constant} ||
    T <: Union{SubArray,Base.ReshapedArray,PermutedDimsArray} && _is_ordinary(fieldtype(T, :parent))
# The same for what all slots share. On a graphics card its own arrays are what an `Array` is here.
_is_special_argument(@nospecialize(T)) = T <: ProceduresDevice.Unstored ? _is_special_argument(T.parameters[3]) : T <: ProceduresDevice.SharedArray && (D = T.parameters[3];
    ProceduresDevice._on_processor_only(T.parameters[4]) ? !_is_ordinary(D) : D <: AbstractArray && _module_root(parentmodule(D)) in (Base, LinearAlgebra))
_joins_a_list(ex) = _is_join(ex) || ex isa Expr && any(_joins_a_list, ex.args)
_is_join(ex) = Meta.isexpr(ex, :call, 3) && _last_name(ex.args[1]) === :reduce && _last_name(ex.args[2]) === :vcat

# Where an earlier write rules out starting again, decide before the first
# step. A dotted operation makes a fresh vector. A comprehension that names
# an existing one, a plate of vectors or a replacement in a list may need
# Julia's arrays to keep sharing. The plate can already be a loop in k.ast.
# `collects_plain()` proves that no entry of a comprehension holds an array.
function _may_keep_vectors(@nospecialize(k::PreparedKernel), collects_plain = Returns(false))
    _found_at(_collects_vectors, k) !== nothing && !collects_plain() && return true
    _found_at((ex, _) -> Meta.isexpr(ex, :vect), k) !== nothing &&
        _found_at(_replaces_vector, k) !== nothing && return true
    any(r -> r.op isa _AuthoredPlateOp && any(_may_be_list, r.outputs), k.plan.recipes)
end
_may_be_list(v::Value) = typeintersect(valtype(v), AbstractVector{<:AbstractVector}) !== Union{}
function _collects_vectors(ex, value)
    Meta.isexpr(ex, :comprehension) || Meta.isexpr(ex, :call, 2) && value(ex.args[1]) === collect || return false
    g = last(ex.args)
    Meta.isexpr(g, :generator) && !_rw_is_dotted(first(g.args))
end
_replaces_vector(ex, value) = Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :ref) ||
    Meta.isexpr(ex, :call) && value(ex.args[1]) === setindex!

# The package's functions that make a vector from an index. In a slot they take the
# arena's storage, as a callee of a method and inside a kernel (`_with_arena_locals`).
const _Fill = Union{typeof(random_uniforms),typeof(random_normals),typeof(random_gammas)}
_draw_of(::typeof(random_uniforms)) = random_uniform
_draw_of(::typeof(random_normals)) = random_normal
_draw_of(::typeof(random_gammas)) = random_gamma
@inline function ProceduresDevice.called(arena::ProceduresDevice.Arena, fill::_Fill, key, start, n, law...)
    # A method without a value of this type has no storage for one.
    ProceduresDevice._holds(arena, Float64) || return fill(key, start, n, law...)
    n < 0 && ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
    out = ProceduresDevice.allocate(arena, Float64, (max(Int(n), 0),))
    for i in 1:length(out)
        ProceduresDevice._write!(out, _draw_of(fill)(key, start + (i - 1), law...), i)
    end
    out
end
# Whether `f` in a kernel's code names one: in the printed code with its module, in
# an expression with a function of its own as that expression has it.
_names_fill(f::GlobalRef, mod) = (value = _global_value(f.mod, f.name)) !== nothing && something(value) isa _Fill
_names_fill(f::Symbol, mod) = mod !== nothing && _names_fill(GlobalRef(mod, f), mod)
_names_fill(f, mod) = f isa _Fill
# With its module written out, as `ReactiveKernels.random_normals`.
_names_fill(f::Expr, mod) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol &&
    (within = _module_named(f.args[1], mod); within !== nothing && _names_fill(GlobalRef(within, f.args[2].value), within))
_module_named(x::Module, mod) = x
_module_named(x::GlobalRef, mod) = (value = _global_value(x.mod, x.name)) === nothing ? nothing : _module_named(something(value), mod)
_module_named(x::Symbol, mod) = mod === nothing ? nothing : _module_named(GlobalRef(mod, x), mod)
_module_named(x::Expr, mod) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol ?
    (within = _module_named(x.args[1], mod); within === nothing ? nothing : _module_named(GlobalRef(within, x.args[2].value), within)) : nothing
_module_named(x, mod) = nothing
_calls_fill(ex, mod) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && _names_fill(ex.args[1], mod) || any(a -> _calls_fill(a, mod), ex.args))

# `fs[k](x)`, which may call one function of several (`ProceduresDevice.called_at`).
# Of a position that the text gives, Julia knows the function. `end` and `begin` have
# a meaning only inside the brackets: such a call stays as it is, too.
_call_at(ex) = Meta.isexpr(ex, :call) && Meta.isexpr(ex.args[1], :ref, 2) && _found_later(ex.args[1].args[2]) &&
    !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args)
_found_later(k) = !(k isa Integer || Meta.isexpr(k, :...) || _counts_from_an_end(k))
_counts_from_an_end(ex) = ex === :end || ex === :begin || ex isa Expr && ex.head !== :ref && any(_counts_from_an_end, ex.args)
_calls_one_of(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) && (_call_at(ex) || any(_calls_one_of, ex.args))

# An expression of a kernel that has a function of its own, with the arrays it
# makes in the arena. Others stay as they are.
# `derivatives` stand for the derivative kernels it names, its first arguments after the arena.
struct _InArena{F,D<:Tuple}
    f::F
    derivatives::D
end
struct _BoundToArena{F,A,D<:Tuple} <: Function
    f::F
    arena::A
    derivatives::D
end
@inline _InArena(f) = _InArena(f, ())
@inline _BoundToArena(f, arena) = _BoundToArena(f, arena, ())
@inline (b::_BoundToArena)(arguments...) = @inline b.f(b.arena, b.derivatives..., arguments...)
# A sum over a generator that makes arrays: the cell calls it whole.
@inline _plate_reduction_ready(::_BoundToArena, ::Type, ::Type) = false
# What runs in a slot has to be plain data, also where a branch is a way of another.
_without_plans(f) = f
_without_plans(b::_KernelBranch) = _PlainBranch(map(part -> _without_plans(getfield(b, part)), (:call, :condition, :then_arm, :else_arm))...)
_without_plans(b::_KernelBranchCall{CI,TI,EI,Names}) where {CI,TI,EI,Names} = _KernelBranchCall(Val(CI), Val(TI), Val(EI), Val(Names),
    map(part -> _without_plans(getfield(b, part)), (:condition, :then_arm, :else_arm))...)
function _arena_callable(f, recipe, known)
    f = _authored_entry(f, recipe)
    own = _traced_function(f, known)
    own === nothing || return _InArena(own)
    answer = _answer_to(f)
    answer === nothing || return getglobal(answer.mod, answer.name)
    get(known, :asks, false) && _is_unread(f) && return _Unread(f)
    if !(_source_record(f) isa _KernelSource)
        # The code of a step without a callable stands in the kernel's own.
        _leave!(known, f === nothing ? _found_in_step((ex, value) -> _is_for_julias(ex, value) || _takes_by_type(ex, value) ||
            _record_asks(ex, value, known), f, recipe) : _found_at(_left_in(known), f))
        f === nothing || _leave!(known, _found_at(_names_asking(known), f))
        return _without_plans(f)
    end
    _source_callable(f, recipe.source, recipe.op.mod, length(recipe.inputs), recipe.inputs, known)
end
struct _Unread{F} <: Function
    f::F
end
@inline (u::_Unread)(arguments::Vararg{Any,N}) where {N} = ProceduresDevice.unread(u.f, arguments...)
# `inputs` are the values that the `n` arguments have in the graph, where they are known.
function _source_callable(f, source, mod, n, inputs, known)
    # The source reads its inputs by the names of the kernel it stands in, which
    # need not be those of the values a calling kernel gives it.
    params = _source_params(_source_record(f), n)
    captured = _source_captures(_source_record(f))
    asks(what, own) = _leave!(known, _found_in_code(what, source, mod, own, captured))
    params === nothing && (asks(_left_in(known), Set{Symbol}()); asks(_names_asking(known), Set{Symbol}()); return _without_plans(f))
    names = _spelled_parameter_names(params, _source_symbols!(Set{Symbol}(), source), inputs)
    asks(_is_for_julias, Set{Symbol}(names))
    # What makes an array longer runs as in Julia, with the types that Julia has.
    form = if _grows(source)
        _answered(f, source, names, mod, captured, known)
    else
        # An index comprehension runs before the array read.
        code, values = _functions_in_place(_constructor_spell_ends(source), captured, known)
        _in_arena(f, code, names, mod, values, known, _holding_types(names, inputs))
    end
    form === nothing && asks(_left_in(known), Set{Symbol}(names))
    # A function has no form of its own in code that stays as it is.
    (form === nothing || _grows(source)) && asks(_names_asking(known), Set{Symbol}(names))
    something(form, Some(_without_plans(f)))
end
# Those of `names` that stand for a value of the graph that is a type, as `T` for the one of
# `T = eltype(x)`.
_holding_types(names, inputs) = Symbol[name for (name, input) in zip(names, inputs) if valtype(input) <: Type]
# What is a question in code that stays as it is.
_left_in(known) = get(known, :asks, false) ? _asks_left : _compares_types
function _answered(f, source, names, mod, captured, known)
    get(known, :asks, false) || return _without_plans(f)
    plain = _plain_macros(source)
    own = Set{Symbol}((names..., keys(captured)...))
    code = _with_answers(plain, mod, own)
    code === plain || (code = _functions_as_values(code))
    _leave!(known, _found_in_code(_is_unanswered, code, mod, own, captured))
    # A kernel that the code calls has its own questions left there.
    code === plain ? (_holds_question(plain) ? nothing : _without_plans(f)) : _lifts(names, code, keys(captured)) && _nothing_nested(source) ? _slot_record(names, code, mod, captured) : nothing
end
# Whether the code calls no kernel, which would need a form of its own.
_nothing_nested(ex) = _found_in(e -> any(a -> a isa QuoteNode && !(a.value isa Union{Symbol,Function}), e.args), ex) === false
# `source` as the code of a step: `f` itself where it needs no arena, or `nothing` where
# only Julia itself can build that. `held` are the arguments that are types.
function _in_arena(f, source, names, mod, captured, known, held)
    given = source
    source = _record_types(source, mod)
    get(known, :asks, false) && (source = _with_answers(source, mod, Set{Symbol}((names..., keys(captured)...))))
    makes = source !== given
    makes && (source = _functions_as_values(source))
    get(known, :asks, false) && _leave!(known, _found_in_code(_is_unanswered, source, mod, Set{Symbol}((names..., keys(captured)...)), captured))
    source, named, derivatives = _source_derivatives(source, names, captured, mod, known)
    captured = NamedTuple{Tuple(n for n in keys(captured) if !(n in named))}(captured)
    types = (Tuple(n for n in keys(captured) if getfield(captured, n) isa Union{Module,Type})..., Tuple(n for n in names if n in held)...)
    names = (_ARENA, named..., names...)
    function rewritten(source)
        around = _Surroundings(mod, known, source, (names..., keys(captured)...), types)
        code = _with_arena_locals(_joined_last(source), _declared_within(Dict{Symbol,Any}(), source, mod), around)
        _leave!(known, _still_asks(code, mod, Set{Symbol}((names..., keys(captured)...)), captured, known))
        code, merge(captured, _traced_bindings(around)), around
    end
    if _found_in(e -> e.head in _LOOPS, source)
        code, captures, context = rewritten(_expanded(source, mod, _WRITTEN_OUT))
        code, loops = _storage_given_back(Expr(:->, Expr(:tuple, names..., keys(captures)...), code), (), mod, f -> any(in(named), _source_symbols!(Set{Symbol}(), f)))
        code = _expanded(code.args[2], mod, (Symbol("@simd"),))
        if loops > 0 && _lifts(names, code, keys(captures))
            return _InArena(_marked_form(context, _slot_record(names, code, mod, captures)), derivatives)
        end
    end
    makes = makes || !isempty(derivatives) || _makes_arrays(source, _type_names(source, mod, types, (names..., keys(captured)...))) || _calls_fill(source, mod) || _calls_one_of(source)
    code, captures, context = rewritten(_plain_macros(source))
    makes || !isempty(context.called) || return _without_plans(f)
    _lifts(names, code, keys(captures)) || return nothing
    _InArena(_marked_form(context, _slot_record(names, code, mod, captures)), derivatives)
end
# A cell calls the condition and the arms of a branch each for itself.
function _in_arena(f::_KernelBranch{CI,TI,EI}, source, names, mod, captured, known, held) where {CI,TI,EI}
    parts = _kernel_branch_parts(source)
    parts === nothing && return nothing
    call = _in_arena(f.call, source, names, mod, captured, known, held)
    call === nothing && return nothing
    call isa _InArena || return _without_plans(f)
    part(field, ex, I) = (own = getfield(f, field); ex isa Expr ? _in_arena(own, ex, names[collect(Int, I)], mod, captured, known, held) : _without_plans(own))
    condition, then_arm, else_arm = part(:condition, parts[1], CI), part(:then_arm, parts[2], TI), part(:else_arm, parts[3], EI)
    any(isnothing, (condition, then_arm, else_arm)) ? nothing : _PlainBranch(call, condition, then_arm, else_arm)
end
_traced_function(f, known) = f isa Function && !(f isa _Fill) ? _traced(f, known) : nothing
@inline _with_arena(arena, f) = f
@inline _with_arena(arena, f::_InArena) = _BoundToArena(f.f, arena, ProceduresDevice._entries(_with_arena, arena, f.derivatives))
# Without a function for the four: Julia would give up on the type of a branch in a branch.
@inline _with_arena(arena, f::_PlainBranch) = _PlainBranch(_with_arena(arena, f.call), _with_arena(arena, f.condition), _with_arena(arena, f.then_arm), _with_arena(arena, f.else_arm))
# A branch over bound data makes one plate of each arm, and `_LaneGather` picks the
# arm's entries of a live argument. Which view it returns depends on the number of
# cells, its errors are thrown, and it asks for a `Base.RefValue`, which a GPU does
# not have. In a slot a vector's entries are one type of view for all the cases.
struct _LanePositions{L<:AbstractVector{Int}} <: AbstractVector{Int}
    lanes::L
    kind::Int
    cells::Int
end
const _OWN_ENTRY, _FIRST_ENTRY, _EACH_ENTRY = 0, 1, 2
Base.size(p::_LanePositions) = (p.cells,)
Base.IndexStyle(::Type{<:_LanePositions}) = IndexLinear()
@inline Base.getindex(p::_LanePositions, i::Int) =
    p.kind == _EACH_ENTRY ? i : p.kind == _FIRST_ENTRY ? 1 : ProceduresDevice._read(p.lanes, i)
# Positions in a view, as positions in the array it views.
struct _PositionsIn{I<:AbstractVector{Int},P<:AbstractVector{Int}} <: AbstractVector{Int}
    index::I
    positions::P
end
Base.size(p::_PositionsIn) = size(p.positions)
Base.IndexStyle(::Type{<:_PositionsIn}) = IndexLinear()
@inline Base.getindex(p::_PositionsIn, i::Int) = ProceduresDevice._read(p.index, ProceduresDevice._read(p.positions, i))
@inline _positions_in(index::Int, positions) = index
@inline _positions_in(index::AbstractVector{Int}, positions) = _PositionsIn(index, positions)
@inline _entries_at(x::AbstractVector, positions) = Base.SubArray(x, (positions,))
@inline _entries_at(x::SubArray{<:Any,1,<:Any,<:Tuple{Vararg{Union{Int,AbstractVector{Int}}}}}, positions) =
    Base.SubArray(parent(x), map(index -> _positions_in(index, positions), parentindices(x)))
@inline _entries_at(x::ProceduresDevice.Unstored{T,1}, positions) where {T} =
    ProceduresDevice.Unstored{T}(x.arena, size(positions), ProceduresDevice.Picked(x, positions))
@inline _lane_entries(arena, x, lanes, count) = _LaneGather()(x, lanes, count)
@inline _lane_entries(arena, x::Union{Number,Ref}, lanes, count) = x
@inline function _lane_entries(arena, x::AbstractVector, lanes, count)
    n, entries, cells = count[], length(x), length(lanes)
    kind = _OWN_ENTRY
    if entries != n
        # One bound row beside a live array of any length, or one live entry beside many rows.
        kind = n <= 1 ? _EACH_ENTRY : _FIRST_ENTRY
        fits = n == 1 || entries == 1
        fits || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
        cells = !fits || cells == 0 ? 0 : n == 1 ? entries : cells
    end
    _entries_at(x, _LanePositions(lanes, kind, cells))
end
_arena_callable(::_LaneGather, recipe, known) = _InArena(_lane_entries)
# The results of its arms in the order of the cells (`_LaneAssemble`). There an entry is
# looked up with a check whose message has the lengths, which a GPU cannot compile.
struct _LanesInOrder{W} end
@inline function (::_LanesInOrder{W})(arena, order, parts::Vararg{Any,N}) where {W,N}
    T, n = Base.promote_eltypeof(parts...), length(order)
    ProceduresDevice._holds(arena, T) || return _LaneAssemble{W}()(order, parts...)
    joined = ProceduresDevice._joined(arena, T, parts)
    W && (n <= 1 || _lane_whole_part(n, parts...)) && return joined
    n <= length(joined) || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
    out = ProceduresDevice.allocate(arena, T, (ProceduresDevice.status(arena) == 0 ? n : 0,))
    for i in 1:length(out)
        ProceduresDevice._write!(out, ProceduresDevice._read(joined, ProceduresDevice._read(order, i)), i)
    end
    out
end
_arena_callable(::_LaneAssemble{W}, recipe, known) where {W} = _InArena(_LanesInOrder{W}())
# A filtered comprehension or one with nested `for` clauses has no size before
# it has run. It stays Julia's, which a kernel on a GPU refuses to compile.
_sized_comprehension(ex) = ex isa Expr && ex.head in (:comprehension, :typed_comprehension) &&
    Meta.isexpr(ex.args[end], :generator) && all(s -> Meta.isexpr(s, :(=)), ex.args[end].args[2:end])
_sized_stack(ex) = Meta.isexpr(ex, :call, 2) && _last_name(ex.args[1]) === :stack && Meta.isexpr(ex.args[2], :generator) &&
    all(s -> Meta.isexpr(s, :(=)), ex.args[2].args[2:end])
_makes_arrays(ex, types = ()) = _sized_comprehension(ex) || _sized_stack(ex) || _made_call(ex, types) !== nothing ||
    ex isa Expr && !(ex.head in (:quote, :inert)) && any(a -> _makes_arrays(a, types), ex.args)

# A call that may make an array out of numbers alone, as `(function, arguments...)`
# for `ProceduresDevice.made`; `nothing` for any other expression. A name decides
# only that `made` is asked: it gets the function the name has at that place.
_may_make_array(name) = name in (:zeros, :ones, :fill, :vect, :vcat, :hcat, :hvcat, :_native_vcat, :_native_hcat, :_native_hvcat,
    :_native_broadcast_materialize, :_plate_similar_output, :_scan_similar_output)
function _made_call(ex)
    ex isa Expr && !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args) || return nothing
    ex.head === :vect && return (GlobalRef(Base, :vect), ex.args...)
    ex.head === :ref && _names_number_type(ex.args[1]) && return (GlobalRef(Base, :getindex), ex.args...)
    ex.head === :call && (_may_make_array(_last_name(ex.args[1])) || _makes_undefined(ex) || _makes_typed(ex)) ? Tuple(ex.args) : nothing
end
# `getindex(Float64, a, b)`, the call that `Float64[a, b]` is.
_makes_typed(ex) = length(ex.args) >= 2 && _last_name(ex.args[1]) === :getindex && _names_number_type(ex.args[2])
# `Vector{Float64}(undef, n)`
_makes_undefined(ex) = length(ex.args) >= 2 && Meta.isexpr(ex.args[1], :curly) &&
    _last_name(ex.args[1].args[1]) in (:Vector, :Matrix, :Array) && _last_name(ex.args[2]) === :undef
_last_name(f) = f isa Symbol ? f : f isa GlobalRef ? f.name :
    Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : nothing
# What may be a type of numbers before the brackets of `Float64[a, b]`: one by its name, also
# by a name that its module gives it; the type of something, as in `eltype(x)[a, b]`; and a
# variable of `types`, those that hold a type wherever the code has them (`_type_names`).
_names_number_type(x, types = ()) = x isa Symbol && x in types || _gives_type(x, types) || _is_number_type(_value_named(x, nothing)) ||
    (name = _last_name(x); name isa Symbol && isdefined(Base, name) && _is_number_type(getglobal(Base, name)))
_is_number_type(@nospecialize(T)) = T isa Type && T <: Number
_gives_type(x, types) = Meta.isexpr(x, :call) && length(x.args) >= 2 && (name = _last_name(x.args[1]);
    name in (:eltype, :typeof, :promote_type, :promote_typeof, :promote_eltype, :julias_eltype, :julias_type, :julias_promote_typeof) || name in (:float, :real, :widen) && _names_number_type(x.args[2], types))
_made_call(ex, types) = Meta.isexpr(ex, :ref) && _names_number_type(ex.args[1], types) ? (GlobalRef(Base, :getindex), ex.args...) : _made_call(ex)
# The names in `code` that stand for a type and nothing else: `given`, which `where` binds,
# each variable that only ever gets one, as in `T = eltype(x)`, and the types of the module.
# `arguments` are the variables that have a value before.
function _type_names(code, mod, given = (), arguments = ())
    types, others = Set{Symbol}(given), setdiff!(Set{Symbol}(arguments), given)
    function walk(ex)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return
        if ex.head === :(=) && ex.args[1] isa Symbol
            push!(_names_number_type(ex.args[2], types) ? types : others, ex.args[1])
        elseif ex.head === :ref && ex.args[1] isa Symbol
            _is_number_type(_value_named(ex.args[1], mod)) && push!(types, ex.args[1])
        else
            union!(others, ex.head in (:->, :function) || _runs_later(ex) && ex.head === :(=) ? _parameters(ex.args[1]) : _assigned_by(ex))
        end
        foreach(walk, ex.args)
    end
    walk(code)
    setdiff!(types, others)
end
# What `ProceduresDevice` does not know: how a kernel's own code joins numbers and arrays.
for f in (:vcat, :_native_vcat)
    @eval @inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::Number, others::Number...) =
        ProceduresDevice.made(arena, Base.vect, a, others...)
end
for f in (:hcat, :_native_hcat)
    @eval @inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::Number, others::Vararg{Number,N}) where {N} =
        ProceduresDevice._made_of(arena, Base.promote_typeof(a, others...), (1, N + 1), (a, others...))
end
# Base's functions come to the arena's too (joins.jl), but not for a range before the arrays,
# and for many arrays with a call whose method Julia looks up while it runs.
for (f, join) in ((:vcat, :_below), (:_native_vcat, :_below), (:hcat, :_in_a_row), (:_native_hcat, :_in_a_row))
    @eval @inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::ProceduresDevice._Part, others::Vararg{ProceduresDevice._Part,N}) where {N}
        parts = _operands_tuple(a, others)
        T = _native_cat_eltype(parts)
        ProceduresDevice._holds(arena, T) && ProceduresDevice._stand(ProceduresDevice.$join, parts) ?
            ProceduresDevice.$join(arena, T, parts) : _operands_call($f, parts)
    end
end
@inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof(_native_broadcast_materialize),
                              bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) =
    ProceduresDevice._ranges_only(bc) && ProceduresDevice._holds(arena, Core.Compiler.return_type(ProceduresDevice._entry, Tuple{typeof(bc),typeof(ProceduresDevice._shape(arena, bc))})) ?
        ProceduresDevice._stored(arena, bc) : _native_broadcast_materialize(bc)
@inline ProceduresDevice.made(::ProceduresDevice.Arena, ::typeof(_native_broadcast_materialize),
                              bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) = _native_broadcast_materialize(bc)
# What a plate or a scan fills. The array that its container and its size come from may
# be one of no arena, such as the range of `eachindex(x)`.
@inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, f::typeof(_plate_similar_output), marker, ::Type{T}, axes::Tuple) where {T}
    entry = ProceduresDevice._cell_entry(arena, T)
    entry !== nothing && length(axes) == 1 && return ProceduresDevice.cell_list(arena, entry, length(only(axes)))
    ProceduresDevice._holds(arena, T) ? ProceduresDevice.allocate(arena, T, map(length, axes)) : f(marker, T, axes)
end
# The same where the code asks for types, as in `collected_as_told`.
@inline ProceduresDevice.made_as_told(arena::ProceduresDevice.Arena, f, marker, ::Type{T}, others...) where {T} = ProceduresDevice._has_views(T) ?
    ProceduresDevice._needs_julias("the code asks for a type and makes a list of views") : ProceduresDevice.made(arena, f, marker, T, others...)
# The vectors of a plate's cells are a list once the last one is made.
@inline _narrow_plate_output(x::ProceduresDevice.ArrayList) = ProceduresDevice.packed(x)
@inline ProceduresDevice.made(arena::ProceduresDevice.Arena, f::typeof(_scan_similar_output), marker, ::Type{T}) where {T} =
    ProceduresDevice._holds(arena, T) ? ProceduresDevice.allocate(arena, T, size(marker)) : f(marker, T)
@inline ProceduresDevice.made(arena::ProceduresDevice.Arena, f::typeof(_scan_similar_output), marker, ::Type{T}, n::Int) where {T} =
    ProceduresDevice._holds(arena, T) ? ProceduresDevice.allocate(arena, T, (n,)) : f(marker, T, n)
# `[a b; c d]` lists its entries row by row.
for f in (:hvcat, :_native_hvcat)
    @eval @inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), rows::Tuple{Int,Vararg{Int}},
                                                 a::Number, others::Vararg{Number,N}) where {N}
        columns, height = rows[1], length(rows)
        all(map(==(columns), rows)) && columns * height == N + 1 || return $f(rows, a, others...)
        ProceduresDevice._made_of(arena, Base.promote_typeof(a, others...), (height, columns), (a, others...),
                                  k -> mod(k - 1, height) * columns + div(k - 1, height) + 1)
    end
    @eval @inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), rows::Tuple{Int,Vararg{Int}},
                                                 a::ProceduresDevice._MoreBlocks, others::Vararg{ProceduresDevice._MoreBlocks,N}) where {N}
        parts = _operands_tuple(a, others)
        T = _native_cat_eltype(parts)
        ProceduresDevice._holds(arena, T) ? ProceduresDevice._in_rows(arena, T, rows, parts) : _operands_call($f, _operands_tuple(rows, parts))
    end
end

# `[f(a, b) for (a, b) in xs]` with one name per clause: the code of a kernel's
# expression may not take a value apart where it names it.
function _plain_clauses(ex)
    entry, clauses... = ex.args[end].args
    for (k, clause) in enumerate(clauses)
        Meta.isexpr(clause.args[1], :tuple) || continue
        # Counted, so that a kernel's code is the same each time. A comprehension
        # inside this one may take the name again: `names` are read before it.
        whole = Symbol("#entry", k)
        names = _entry_names!(Expr[], clause.args[1], whole)
        names === nothing && continue
        entry = Expr(:let, Expr(:block, names...), Expr(:block, entry))
        clauses[k] = Expr(:(=), whole, clause.args[2])
    end
    Expr(ex.head, ex.args[1:end-1]..., Expr(:generator, entry, clauses...))
end
# `(k, (a, b))` of `value`, name by name; `nothing` for a target of another kind.
function _entry_names!(names, target, value)
    target isa Symbol && return push!(names, Expr(:(=), target, value))
    Meta.isexpr(target, :tuple) || return nothing
    for (k, part) in enumerate(target.args)
        _entry_names!(names, part, Expr(:call, GlobalRef(Base, :getindex), value, k)) === nothing && return nothing
    end
    names
end

# The ordinary plan already joins a single-use gather and its row sum.
# On device arrays, take only the final result from the slot's arena.
@inline function _gathered_sum(axis::Val, ::_GatheredRowSum{First,Flatten},
        x::ProceduresDevice._Square, table::ProceduresDevice._Square,
        index::ProceduresDevice.DeviceVector{<:Base.BitInteger}) where {First,Flatten}
    ProceduresDevice._indexed_sum(axis, Val(First), Flatten, x, table, index)
end

# Resolve only the plain argument bindings of an inlined recipe. A capture
# or an expression in a binding must be evaluated where it stands.
function _device_sum_operand(rhs)
    if _inline_statement_call(rhs) !== nothing
        bindings = rhs.args[1].args
        all(b -> b.args[1] isa Symbol && b.args[2] isa Symbol, bindings) || return rhs
        rhs = _substitute_symbols(rhs.args[2], Dict(b.args[1] => b.args[2] for b in bindings))
    end
    while Meta.isexpr(rhs, :call, 2) && _cell_array_function(first(rhs.args)) === identity
        rhs = rhs.args[2]
    end
    rhs
end

_device_row_gather(e) = Meta.isexpr(e, :ref, 3) &&
    (e.args[3] === :(:) || _cell_colon(e.args[3], nothing))

# Column sums and a gather written inside the product reach the device
# unfused. Match those in the actual prepared body, so passes the caller
# applied to it are respected. Look through consecutive statements only:
# no effects may intervene and no conversion or other use may be removed.
function _device_gathered_sums(ast)
    _found_in(_device_row_gather, ast) || return ast
    body = ast.args[2]
    statements = body.args
    assigned = _cell_array_assignments(statements)
    reads = _rw_reads!(Dict{Symbol,Int}(), body)
    typed = Set(name for (name, decl) in _rw_declared!(Pair{Symbol,Any}[], body) if decl isa Expr)
    # A checked kernel call can pass its result through several identities.
    # Require the same single use at every step, leaving the checks in place.
    function previous(operand, at)
        while operand isa Symbol
            get(assigned, operand, 0) == at - 1 > 0 && get(reads, operand, 0) == 1 &&
                !(operand in typed) || return nothing, at
            at -= 1
            operand = _device_sum_operand(statements[at].args[2])
        end
        operand, at
    end
    changed = copy(statements)
    dropped = BitSet()
    for (at, stmt) in enumerate(statements)
        lhs = _assignment_symbol(stmt)
        lhs === nothing && continue
        read = _lane_sum(_cell_array_function, _device_sum_operand(stmt.args[2]))
        read === nothing && continue
        product, k = previous(_device_sum_operand(read.operand), at)
        sides = _lane_product(_cell_array_function, product)
        sides === nothing && continue
        a, b = map(_device_sum_operand, sides)
        a === b && continue
        for (rows, x, first) in ((a, b, true), (b, a, false))
            x isa Symbol || continue
            gather, from = previous(rows, k)
            _device_row_gather(gather) || continue
            table, index, _ = gather.args
            table isa Symbol && index isa Symbol || continue
            op = _GatheredRowSum{first,read.flatten}()
            call = Expr(:call, GlobalRef(@__MODULE__, :_gathered_sum),
                        QuoteNode(Val(read.axis)), QuoteNode(op), x, table, index)
            changed[at] = Expr(:(=), lhs, call)
            union!(dropped, from:at-1)
            break
        end
    end
    deleteat!(changed, dropped)
    Expr(ast.head, ast.args[1], Expr(:block, changed...))
end

# The code of a kernel with the arena's arrays in the locals it declares as
# `Array`s. The declaration goes, and what it did to an assigned value, the
# conversion, stays (`_arena_local`). The code says that it is to be inlined: an
# `@inline` at its call does not reach it, and a call hands the arena over in
# memory, which made a trajectory on a GPU six times slower. For the same reason a
# plate's loop stands where it is called, and not in a function of its own.
_device_ast(k) = _device_bound_copies(_inline_plate_programs(k.ast; expand = (node, call, declared) -> _inline_plate_program(call, declared)), k.plan)
function _arena_code(@nospecialize(k::PreparedKernel), constants, callables, known, may_be_one)
    ast = _device_gathered_sums(_functions_in_place(_device_ast(k), constants))
    # The derivative kernels that the code names stand after the kernel's own callables.
    own = length(k.callables)
    ast, derivatives = _with_derivatives(ast, nothing, n -> Expr(:ref, _CALLABLES_ARG, own + n), known)
    callables = (callables..., derivatives...)
    ast = _statements_joined(ast)
    get(known, :asks, false) && (ast = _with_answers(_plain_answers(ast, k.lowered_recipes), nothing))
    around = _Surroundings(known, length(callables), _type_names(ast, nothing))
    code = _with_arena_locals(ast, _array_locals!(Dict{Symbol,Any}(), ast), around)
    asks(code) = _still_asks(code, nothing, Set{Symbol}(), (;), known)
    asks(code) === nothing || _leave!(known, asks(_without_plain_calls(code, k, known)))
    callables = (callables..., around.called...)
    code = _cells_give_back(code, callables, may_be_one)
    native = compile(Expr(code.head, Expr(:tuple, _ARENA, code.args[1].args...), Expr(:block, Expr(:meta, :inline), code.args[2])))
    _marked_form(around, native), callables
end
# A step that is one call of `typeof` and the like, which the code writes out. What the code
# itself asks for, as the type of a plate's cells, stays the type of the slot's arrays; a
# value that it binds has `native_type` in its name (`_bind_native_type_exprs!`).
function _plain_answers(ast, recipes)
    answers = Any[_answer_to(r.op) for r in recipes if length(r.outputs) == 1 && _answer_to(r.op) !== nothing]
    isempty(answers) && return ast
    function go(x)
        x isa Expr && !(x.head in (:quote, :inert)) || return x
        if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol && !occursin("native_type", String(x.args[1])) && Meta.isexpr(x.args[2], :call)
            answer = _answer_to(_value_named(x.args[2].args[1], nothing))
            answer in answers && return Expr(:(=), x.args[1], Expr(:call, answer, x.args[2].args[2:end]...))
        end
        Expr(x.head, map(go, x.args)...)
    end
    go(ast)
end
# `reduce(vcat, list)` as the last thing an expression of the kernel does: its value
# is one of the kernel's, which no expression writes to, so the list's own entries can
# be it. Anywhere else it may be an array that the expression changes.
_joined_last(ex) = Meta.isexpr(ex, :let, 2) ? Expr(:let, ex.args[1], _joined_last(ex.args[2])) :
    Meta.isexpr(ex, :block) && !isempty(ex.args) ? Expr(:block, ex.args[1:end-1]..., _joined_last(ex.args[end])) :
    _is_join(ex) ? Expr(:call, GlobalRef(ProceduresDevice, :joined), ex.args...) : ex
_statements_joined(code) = Expr(code.head, code.args[1], Expr(:block,
    (Meta.isexpr(s, :(=), 2) ? Expr(:(=), s.args[1], _joined_last(s.args[2])) : s for s in code.args[2].args)...))
# The arena's name in that code, its first argument.
const _ARENA = Symbol("#arena")
_declares_array(@nospecialize(T)) = T isa DataType && isconcretetype(T) &&
    (T <: Array || (T <: Union{Tuple,NamedTuple} && any(_declares_array, fieldtypes(T))))
_array_declaration(ex) = Meta.isexpr(ex, :(::), 2) && ex.args[1] isa Symbol && _names_array(ex.args[2], nothing)
function _array_locals!(found, ex)
    ex isa Expr && ex.head !== :quote || return found
    # `local y::Vector{Float64}`, and `y::Vector{Float64} = x` in a step of several lines.
    foreach(d -> _array_declaration(d) && (found[d.args[1]] = d.args[2]), ex.head === :local ? ex.args : ex.head === :(=) ? ex.args[1:1] : ())
    foreach(a -> _array_locals!(found, a), ex.args)
    found
end
function _with_arena_locals(ex, types, around)
    ex isa Expr && ex.head !== :quote || return ex
    if around.mod !== nothing && _has_scope(ex)
        types, around = _declared_within(types, ex, around.mod), _within(around, ex)
    end
    go(a) = _with_arena_locals(a, types, around)
    if ex.head === :try && ex.args[3] !== false
        # Only the try body is protected by this catch. Restore the outer
        # handlers before catch, else or finally, also on an early return.
        handlers(change) = Expr(:call, GlobalRef(ProceduresDevice, :_handlers!), _ARENA, change)
        body = Expr(:block, handlers(1), go(ex.args[1]))
        protected = Expr(:try, body, false, false, Expr(:block, handlers(-1)))
        return Expr(:try, protected, ex.args[2], map(go, ex.args[3:end])...)
    end
    declares(d) = Meta.isexpr(d, :(::), 2) && d.args[1] isa Symbol && haskey(types, d.args[1])
    # `local (y::Vector{Float64}, s) = p`
    ex.head === :local && any(d -> Meta.isexpr(d, :(=)) && Meta.isexpr(d.args[1], :tuple), ex.args) &&
        return Expr(:block, Expr(:local, reduce(vcat, map(d -> _targets(Meta.isexpr(d, :(=)) ? d.args[1] : d), ex.args))...),
            (go(d) for d in ex.args if Meta.isexpr(d, :(=)))...)
    ex.head === :local && return Expr(:local, (declares(d) ? d.args[1] : go(d) for d in ex.args)...)
    # In `(low = 1, high = 2)` the names are no variables.
    ex.head in (:tuple, :parameters) &&
        return Expr(ex.head, (Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], go(a.args[2])) : go(a) for a in ex.args)...)
    # `f(x) do … end` is a call whose first argument is the block.
    ex.head === :do && (_call_at(ex.args[1]) || _runs_at_once(ex.args[1], around) || _traced_call(ex.args[1], around) !== nothing) &&
        return go(Emission.desugar_do(ex.args...))
    if _sized_comprehension(ex) || _sized_stack(ex)
        _sized_comprehension(ex) && _note_collection!(around, ex)
        parts = map(go, _plain_clauses(ex).args)
        return Expr(:call, GlobalRef(ProceduresDevice, _sized_stack(ex) ? :stacked : get(around.known, :told, false) ? :collected_as_told : :collected), _ARENA, parts[1:end-1]..., _lifted(parts[end], around))
    end
    ex.head === :call && _names_fill(ex.args[1], around.mod) &&
        return Expr(:call, GlobalRef(ProceduresDevice, :called), _ARENA, ex.args[1], map(go, ex.args[2:end])...)
    traced = _traced_call(ex, around)
    traced === nothing ||
        return Expr(:call, GlobalRef(@__MODULE__, _gives_julias(ex.args[2:end], around) ? :_call_plainly : :_call_traced), _ARENA,
            _reads_traced(around, traced), ex.args[1], map(go, ex.args[2:end])...)
    _call_at(ex) && return Expr(:call, GlobalRef(ProceduresDevice, :called_at), _ARENA, map(go, Any[ex.args[1].args; ex.args[2:end]])...)
    made = _made_call(ex, around.named)
    if made !== nothing
        fills = get(around.known, :told, false) && _last_name(first(made)) in (:_plate_similar_output, :_scan_similar_output)
        return Expr(:call, GlobalRef(ProceduresDevice, fills ? :made_as_told : :made), _ARENA, map(a -> _lifted(go(a), around), made)...)
    end
    _runs_at_once(ex, around) && return Expr(:call, ex.args[1], map(a -> _runs(a, go, around), (Meta.isexpr(ex.args[end], :generator) ? _plain_clauses(ex) : ex).args[2:end])...)
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) && return Expr(:., _runs(ex.args[1], go, around), go(ex.args[2]))
    _unchecked_store(ex) &&
        return Expr(:block, map(a -> Meta.isexpr(a, :(=)) ? Expr(:call, GlobalRef(ProceduresDevice, :write_in!), a.args[1].args[1],
            go(a.args[2]), go(a.args[1].args[2])) : a, ex.args)...)
    ex.head === :call && ex.args[1] == GlobalRef(@__MODULE__, :_plate_broadcast_shape) &&
        return Expr(:call, GlobalRef(@__MODULE__, :_shape_in_arena), _ARENA, ex.args[2:end]...)
    # The kernel's own values have their types as such, and the lines of a step have them as they were written.
    converted(name, value) = Expr(:call, GlobalRef(@__MODULE__, around.mod === nothing && types[name] isa Type ? :_arena_local : :_declared_local), types[name], value)
    ex.head in _SCOPE_UPDATES && ex.args[1] isa Symbol && haskey(types, ex.args[1]) &&
        (ex = Expr(:(=), ex.args[1], Expr(:call, _scope_update_operator(ex.head), ex.args...)))
    ex.head in (:function, :->) && return Expr(ex.head, ex.args[1], go(ex.args[2]))
    # `zeros(3)::Vector{Float64}`
    around.mod !== nothing && Meta.isexpr(ex, :(::), 2) && _names_array(ex.args[2], around.mod) &&
        return Expr(:call, GlobalRef(@__MODULE__, :_asserted), ex.args[2], go(ex.args[1]))
    # Without storage each entry reads as zero, and the condition may stay true.
    around.mod !== nothing && ex.head === :while &&
        return Expr(:while, Expr(:&&, Expr(:call, GlobalRef(Base, :(==)), Expr(:call, GlobalRef(ProceduresDevice, :status), _ARENA), 0), go(ex.args[1])), go(ex.args[2]))
    if ex.head === :(=)
        target, value = declares(ex.args[1]) ? ex.args[1].args[1] : ex.args[1], go(ex.args[2])
        # The running total of a plate, which `_plate_total_add` gets back.
        Meta.isexpr(value, :call, 3) && value.args[1] == GlobalRef(@__MODULE__, :_plate_total_seed) &&
            (value = Expr(:call, GlobalRef(@__MODULE__, :_total_in_arena), _ARENA, value.args[2:end]...))
        target isa Symbol && haskey(types, target) && return Expr(:(=), target, converted(target, value))
        Meta.isexpr(target, :tuple) && (target = Expr(:tuple, (declares(a) ? a.args[1] : a for a in target.args)...))
        names = Meta.isexpr(target, :tuple) ? filter(n -> n isa Symbol && haskey(types, n), target.args) : ()
        if !isempty(names)
            # The value of `(y, s) = p` is `p`.
            whole = Symbol("#all of ", join(names, " "))
            return Expr(:block, Expr(:(=), whole, value), Expr(:(=), target, whole), (Expr(:(=), n, converted(n, n)) for n in names)..., whole)
        end
        return Expr(:(=), Meta.isexpr(target, (:call, :where, :(::), :tuple)) ? target : go(target), value)
    end
    Expr(ex.head, map(go, ex.args)...)
end
# The common axes of the arrays of a plate. Of two, Base's `broadcast_shape` puts the
# lengths into a message where they do not fit, which a graphics card cannot compile. Of
# more, `_plate_broadcast_shape` stays a call, which a shader cannot make. This works them
# out without a branch, so that many arrays do not make the code long, and arrays that do
# not fit fail the item.
@inline _shape_in_arena(arena, shapes::Tuple) = _plate_broadcast_shape(shapes)
@inline @generated function _shape_in_arena(arena, shapes::Tuple{S,S2,Vararg{Any}}) where {S<:Tuple,S2<:Tuple}
    axes = fieldtypes(shapes)
    all(s -> s <: Tuple{Vararg{Base.OneTo{Int}}}, axes) || return :(_plate_broadcast_shape(shapes))
    code = Any[:(fits = true)]
    lengths = map(1:maximum(fieldcount, axes)) do d
        n = Symbol(:n, d)
        push!(code, :($n = 1))
        for (k, s) in enumerate(axes)
            fieldcount(s) >= d || continue
            push!(code, :(m = length(getfield(getfield(shapes, $k), $d))), :(fits &= (m == $n) | (m == 1) | ($n == 1)), :($n = ifelse($n == 1, m, $n)))
        end
        n
    end
    Expr(:block, code..., :(fits || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)),
        Expr(:tuple, (:(Base.OneTo(ifelse(fits, $n, 0))) for n in lengths)...))
end
# The total of a plate whose cells are vectors. Julia's starts as something else than an
# array, a type of its own in the loop. This one has one type from before the first cell on.
const _ArenaTotal{A<:ProceduresDevice.ArenaArray} = @NamedTuple{total::A, begun::Bool}
@inline _total_in_arena(arena, ::Type{T}, marker) where {T} = _total_in_arena(arena, ProceduresDevice._cell_entry(arena, T), T, marker)
@inline _total_in_arena(arena, ::Nothing, ::Type{T}, marker) where {T} = _plate_total_seed(T, marker)
@inline _total_in_arena(arena, ::Type{E}, ::Type{T}, marker) where {E,T} =
    Base.promote_op(+, E, E) === E ? (; total = ProceduresDevice.no_entries(arena, E, Val(1)), begun = false) : _plate_total_seed(T, marker)
@inline _plate_total_add(sum::_ArenaTotal, cell) =
    (; total = _own_vector(sum.total, sum.begun ? sum.total + cell : cell, !sum.begun), begun = true)
# In the arena, where a cell can also be one of Julia's own. A copy, unless it is new.
@inline _own_vector(like::A, x::A, given) where {A<:ProceduresDevice.ArenaArray} = given ? copy(x) : x
@inline _own_vector(like::ProceduresDevice.ArenaArray{T}, x, given) where {T} =
    ProceduresDevice.store_all!(ProceduresDevice.allocate(like.arena, T, (length(x),)), x)
@inline _plate_run_seed(sum::_ArenaTotal) = (; sum.total, begun = false)
@inline _plate_total_add(sum::_ArenaTotal, part::_ArenaTotal) = part.begun ? _plate_total_add(sum, part.total) : sum
@inline _plate_total_value(sum::_ArenaTotal) =
    (sum.begun || ProceduresDevice.fail!(sum.total.arena, ProceduresDevice.EMPTY); sum.total)
# `@inbounds y[i] = value`, as a plate's or a scan's loop fills its array.
_unchecked_store(ex) = Meta.isexpr(ex, :block) && any(a -> Meta.isexpr(a, :inbounds) && a.args[1] === true, ex.args) &&
    any(a -> Meta.isexpr(a, :(=)) && Meta.isexpr(a.args[1], :ref), ex.args) &&
    all(a -> !(a isa Expr) || a.head === :inbounds || a.head === :(=) && Meta.isexpr(a.args[1], :ref, 2) && a.args[1].args[1] isa Symbol, ex.args)
@inline _asserted(::Type{D}, value) where {D} = _takes_device(D, typeof(value)) ? value : value::D
@inline _arena_local(::Type{D}, value) where {D} = convert(D, value)
# A name that source code declares and may write to: not an expression in place of its value.
@inline _declared_local(D, value) = _arena_local(D, value)
@inline _declared_local(D, value::ProceduresDevice.Unstored) = _arena_local(D, copy(value))
# Declared without its entries or its axes, as `Vector` and `Array{Float64}`, or as one of
# several types.
@inline _arena_local(D::Union{UnionAll,Union}, value::Union{ProceduresDevice.DeviceArray,ProceduresDevice.ArrayList}) =
    _takes_device(D, typeof(value)) ? _as_declared_for(D, value) : convert(D, value)
@inline _arena_local(::Type{Array{T,N}}, value::ProceduresDevice.DeviceArray{T,N}) where {T,N} = _as_declared_for(Array{T,N}, value)
@inline _arena_local(::Type{Array{T,N}}, value::ProceduresDevice.Within{T,N}) where {T,N} = copy(value)
@inline _arena_local(::Type{Array{T,N}}, value::Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped}) where {T,N} =
    value isa ProceduresDevice.RecordArray && _takes_device(Array{T,N}, typeof(value)) ? value : _new_local(Array{T,N}, value)
# `reshape(x, m, n)` and `vec(x)` of an array are an array at the same place in Julia: what the
# code writes into one of the two, the other has too.
@inline _arena_local(::Type{Array{T,N}}, value::Base.ReshapedArray{T,N,<:ProceduresDevice.StoredArray{T}}) where {T,N} =
    ProceduresDevice._at_same_place(parent(value), size(value))
# Julia keeps an array that is of the declared type. Of shared data that are none, as a view or a
# `BitArray`, it makes a new one.
@inline _as_declared_for(D, value) = value
@inline _as_declared_for(D, value::ProceduresDevice.SharedArray{T,N,S}) where {T,N,S} =
    S <: Union{D,DenseArray,ProceduresDevice.Constant} ? value : _new_local(Array{T,N}, value)
@inline function _new_local(::Type{Array{T,N}}, value) where {T,N}
    arena = ProceduresDevice._arena(value)
    ProceduresDevice._holds(arena, T) || return copyto!(Array{T,N}(undef, size(value)), value)
    ProceduresDevice.store_all!(ProceduresDevice.allocate(arena, T, size(value)::NTuple{N,Int}), value)
end
# `y::Vector{Float64} = 2 .* x` for values that the kernel goes on with.
@inline _cell_array_as(::Type{D}, value::Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped,ProceduresDevice.ArrayList}) where {D} = _arena_local(D, value)
@inline _arena_local(::Type{Vector{Vector{T}}}, value::ProceduresDevice.ArrayList{<:AbstractVector{T}}) where {T<:Number} = value
@inline _arena_local(::Type{Vector{Vector{T}}}, value::ProceduresDevice.ArrayList) where {T<:Number} =
    ProceduresDevice._stored_list(value.arena, T, value)
@inline _record_local(T, value) = _arena_local(T, value)
@inline function _record_local(T, value::Union{ProceduresDevice.ArenaArray{Bool},ProceduresDevice.Unstored{Bool}})
    ProceduresDevice._check_record_array(value.arena, Bool)
    _arena_local(T, value)
end
@generated function _arena_local(::Type{D}, value::Union{Tuple,NamedTuple}) where {D<:Union{Tuple,NamedTuple}}
    # Positional reads are valid only when the field names match in order.
    D <: NamedTuple && !(value <: NamedTuple{fieldnames(D)}) && return :(convert(D, value))
    parts = Expr(:tuple, (:(_record_local($(fieldtype(D, k)), getfield(value, $k))) for k in 1:fieldcount(D))...)
    Expr(:block, Expr(:meta, :inline), D <: Tuple ? parts : :(NamedTuple{$(fieldnames(D))}($parts)))
end
# `generated_callfunc` and not `k.native(…)`: the method's own code is a generated
# function too, and Julia would take the call of one by the other for a recursion
# and give up on its type (`_mark_prepared_call_recursion!`).
# As in `_prepared_call`, forward each input by position so that even a kernel
# with more than 32 inputs has no run-time splat.
@inline @generated function ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_DeviceKernel{F}, args...) where {F}
    constants = :(_of_all_slots(arena, k.constants))
    # Inside a gradient, where the argument is an array that is only read, so are the data.
    if !isempty(args) && first(args) <: ProceduresDevice.Unstored
        constants = :(ProceduresDevice.unstored($constants))
    end
    callables = :(ProceduresDevice._entries(_with_arena, arena, k.callables))
    positional = _operand_fields(Tuple{args...})
    call = _native_body_call_expr(F, :(k.native), Any[:arena, constants, callables, positional...]; boundary = false)
    any(_is_special_argument, args) ? Expr(:block, :(k.asks && ProceduresDevice._needs_julias(_OF_SPECIAL_DATA)), call) : call
end
@inline _called_in_gradient(arena, k::_DeviceKernel, arguments...) =
    @inline RuntimeGeneratedFunctions.generated_callfunc(k.native, arena, ProceduresDevice.unstored(_of_all_slots(arena, k.constants)),
        ProceduresDevice._entries(_with_arena, arena, k.callables), arguments...)
@inline _of_all_slots(arena, x) = x
@inline _of_all_slots(arena, x::AbstractArray) = ProceduresDevice.SharedArray(arena, x)
@inline _of_all_slots(arena, x::AbstractRange) = x
@inline _of_all_slots(arena, x::Union{Tuple,NamedTuple}) = ProceduresDevice._entries(_of_all_slots, arena, x)
function ProceduresDevice.moved(to, k::_DeviceKernel)
    move = k.asks ? ProceduresDevice.only_arrays(to) : to
    _DeviceKernel(k.native, ProceduresDevice.moved(move, k.constants), map(f -> _with_moved(x -> ProceduresDevice.moved(move, x), f), k.callables), k.lends, k.asks)
end

# A copy that is made for a call to write into is an array of the slot.
@inline _owned_part(x::Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped,ProceduresDevice.ArrayList}) = ProceduresDevice.own_copy(x)
# A new array of a kernel that runs in place (`_device_bound_copy`). A list can have joined
# its entries from others.
@inline _new_part(x) = x
@inline _new_part(x::ProceduresDevice.ArrayList) = ProceduresDevice.own_copy(x)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, owned::_OwnedFunction, arguments::Vararg{Any,N}) where {N} =
    ProceduresDevice.called(arena, owned.f, _own_arguments(owned, arguments...)...)
ProceduresDevice._function_in(owned::_OwnedFunction) = owned.f

# What stands for a callee inside a slot.
_device_binding(f) = f
_device_binding(f::Function, known = IdDict{Any,Any}()) = something(_traced_function(f, known), f)
function _device_binding(k::PreparedKernel, known = IdDict{Any,Any}())
    any(c -> c isa Dict, k.constants) && throw(Procedures.ProcedureError(
        "the rows of a `plate_partition` are kept in a `Dict` by this prepared kernel, which a device cannot read; " *
        "give the kernel itself, as `KernelCallee(spec; bound)`"))
    _kernel_binding(k, k, known, !_may_write_state(k))
end
function _device_binding(c::KernelCallee, known = IdDict{Any,Any}(), retry = !_may_write_state(c.prepared))
    _kernel_binding(_device_prepared(c), c.prepared, known, retry)
end
# A retry would repeat a write, even one in a helper of this kernel.
# Decide before running the first step, using the original kernel for Julia.
function _kernel_binding(@nospecialize(k), @nospecialize(original), known, retry)
    if !retry
        original.asks && return ProceduresDevice.OnJulias(original, "a kernel asks for an array type beside a step that can keep state")
        collects_plain() = _collects_plain_data(k, get(known, _collects_plain_data, ()), known)
        _may_keep_vectors(k, collects_plain) && return ProceduresDevice.OnJulias(original, "a kernel can keep the same vector under several names")
    end
    form = _in_arena_or_julia(k, found -> _DeviceKernel(k, found), original, known)
    # A translated helper may collect rows even with no captured vector
    # and only an integer between iterations. Decide before any step runs.
    parts = get(known, _keeps_parts, nothing)
    if form isa _DeviceKernel && parts !== nothing && !isempty(parts) && _keeps_parts(form, parts) &&
            !_collects_plain_data(k, get(known, _collects_plain_data, ()), known)
        return ProceduresDevice.OnJulias(original, "a comprehension can keep parts of different vectors beside a step that can keep state", true)
    end
    form
end
_device_binding(spec::KernelSpec) = _device_binding(KernelCallee(spec))
ProceduresDevice.device_callee(c::KernelCallee, externals) = _device_binding(c, _with_called!(IdDict{Any,Any}(), c))
ProceduresDevice._asks_input(c::KernelCallee) = c.prepared.asks
ProceduresDevice._observed_positions(c::KernelCallee) = _held_input_positions(c.prepared, length(c.inputs))
ProceduresDevice._positions_as_prepared(c::KernelCallee, reads) = _held_input_positions(c.prepared, length(c.inputs), reads)
ProceduresDevice._may_keep_state(c::KernelCallee) = _may_write_state(c.prepared)
function _may_write_state(k)
    known = IdDict{Any,Any}()
    function writes(ex, value)
        f = ex isa Function ? ex : value(ex)
        _user_function(f) && _in_methods(_writes_state, typeof(f), known)
    end
    _found_at(writes, k) !== nothing
end
# A function given to the procedure itself is not a named call in the kernel.
# Its declared type may identify it, as for a named function or a closed lambda.
function ProceduresDevice.device_callee(c::KernelCallee, externals, calls, retry)
    known = IdDict{Any,Any}()
    processor = calls isa Vector{ProceduresDevice._ProcessorCall}
    if processor && !retry
        known[_keeps_parts] = Base.IdSet{Any}()
        known[_collects_plain_data] = ProceduresDevice._types_of(calls)
    end
    alternatives = ProceduresDevice._types_of(calls)
    for types in alternatives, T in types
        _input_function_asks(T, known) && return ProceduresDevice.OnJulias(c.prepared, "a function given to the kernel may ask for the type of an array")
        # A mapped argument with unknown element type can hide a function.
        processor && !retry && T === Any &&
            return ProceduresDevice.OnJulias(c.prepared, "an unknown argument can hold a function beside a step that can keep state", true)
    end
    known[:calls] = alternatives
    _device_binding(c, _with_called!(known, c), retry)
end
function _input_function_asks(@nospecialize(T), known, captured = false)
    if T <: Function
        isconcretetype(T) || return true
        !_ours_or_julias(parentmodule(T)) && _in_methods(_type_question, T, known) && return true
    elseif captured
        # A reassigned variable or an Any field can hold an asking function
        # whose identity the declaration of this input does not reveal.
        T <: Union{ProceduresDevice._HoldsNone,Number,AbstractArray} && return false
        isconcretetype(T) || return true
    elseif !(T <: Union{Tuple,NamedTuple})
        return false
    end
    isconcretetype(T) && isstructtype(T) && fieldcount(T) > 0 || return false
    seen = get!(() -> Base.IdSet{Any}(), known, _input_function_asks)
    T in seen && return false
    push!(seen, T)
    any(S -> _input_function_asks(S, known, captured || T <: Function), fieldtypes(T))
end
# A kernel whose joined lists, or parts of stored arrays, are copied, for a step that writes to its results.
struct _OwnResults{K}
    kernel::K
end
ProceduresDevice._with_own_results(k::_DeviceKernel, written::Bool) = written && k.lends ? _OwnResults(k) : k
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_OwnResults, arguments...) =
    _copied_results(ProceduresDevice.called(arena, k.kernel, arguments...))
@inline _copied_results(x) = x
@inline _copied_results(x::ProceduresDevice.ArenaArray) = copy(x)
@inline _copied_results(x::ProceduresDevice.ArrayList) = ProceduresDevice.own_copy(x)
@inline _copied_results(x::Union{Tuple,NamedTuple}) = map(_copied_results, x)
ProceduresDevice.moved(to, k::_OwnResults) = _OwnResults(ProceduresDevice.moved(to, k.kernel))
ProceduresDevice.device_callee(c::Union{Procedures.External,Procedures.FunctionCallee}, externals) = _device_binding(Procedures.callable(c, externals))
ProceduresDevice.device_callee(c::Union{Procedures.External,Procedures.FunctionCallee}, externals, calls) =
    _device_binding(_with_rules_of_arrays(Procedures.callable(c, externals), calls))

ProceduresDevice.DeviceGradient(spec::KernelSpec, data...) = ProceduresDevice.DeviceGradient(KernelCallee(spec), data...)
ProceduresDevice.DeviceGradient(kernel::Union{KernelCallee,PreparedKernel}, data...) =
    _device_gradient(kernel, kernel isa KernelCallee ? kernel.prepared : kernel, data)
function _device_gradient(given, kernel, data)
    isempty(data) || throw(Procedures.ProcedureError(
        "bind the data of a kernel to it (`bound`); `DeviceGradient` takes arrays beside it only for a function"))
    have, want = length(inputs(kernel)), length(outputs(kernel))
    have >= 1 && want == 1 || throw(Procedures.ProcedureError(
        "the gradient inside a method needs a kernel with an input left and one number wanted, not ",
        have, " inputs and ", want, " outputs"))
    density = _device_binding(given, _for_a_derivative())
    # Both would keep their derivatives in the same storage.
    _calls_derivative(density isa ProceduresDevice.OnJulias ? _DeviceKernel(kernel) : density) && throw(Procedures.ProcedureError(
        "a kernel whose gradient is taken inside a method takes a derivative itself; a `DeviceGradient` takes first derivatives only"))
    ProceduresDevice.DeviceGradient(_Density(density, given), ())
end
# A kernel as the density of a gradient, prepared once for all methods that call it, and as
# it was given, for a method that needs Julia's own arrays.
struct _Density{D,K}
    in_arena::D
    given::K
end
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, d::_Density, arguments::Vararg{Any,N}) where {N} =
    ProceduresDevice.called(arena, d.in_arena, arguments...)
_native_density(d::_Density) = d.given isa KernelCallee ? d.given.prepared : d.given
_native_density(f) = f
_in_arena_density(d::_Density) = d.in_arena
_in_arena_density(f) = _device_binding(f)
# A function as the density: a rule that its code calls gives the derivative, as in a kernel.
_in_arena_density(f::Function) = _device_binding(f, _for_a_derivative())
_device_binding(c::ProceduresDevice.DeviceGradient) =
    ProceduresDevice.DeviceGradient(_on_own_arrays(_naming_a_rule(_in_arena_density(c.density), _rules_of(c)), c.data), c.data)
# One that `_with_rules_of_arrays` has decided on.
_device_binding(c::ProceduresDevice.DeviceGradient{<:ProceduresDevice.OnJulias}) = c
ProceduresDevice.on_julias(d::_Density) = ProceduresDevice.on_julias(d.given)
ProceduresDevice.on_julias(c::ProceduresDevice.DeviceGradient) = ProceduresDevice.DeviceGradient(_density_on_julias(ProceduresDevice.on_julias(c.density), _rules_of(c), c.data), c.data)
_density_on_julias(d, rules, data) = isempty(rules) ? d : _protected(d, data)

"""
    prepare_nonallocating(procedure::Procedures.Procedure; externals = (;))

A procedure that runs for one item in storage it keeps and allocates nothing
once that storage is there. It needs no extension. A call can run a step
[more than once](@ref "One run in reused storage"). See
[`ProceduresDevice.prepare_single`](@ref).
"""
prepare_nonallocating(p::Procedures.Procedure; externals::NamedTuple = NamedTuple()) =
    ProceduresDevice.prepare_single(p; externals)
