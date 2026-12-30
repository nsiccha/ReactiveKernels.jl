# A derivative kernel (`ad_value_and_gradient_kernel`) in the device form of a method.
#
# Natively its call runs the adapter that DifferentiationInterface prepared, which
# allocates and which no graphics card can compile. In a slot the call is a
# `DeviceGradient` of the same sub-kernel instead: Enzyme's derivative again, in the
# slot's storage.

"""
A call of an `ad_value_and_gradient_kernel` in a slot. `A` names the active input or
inputs, `I` has their positions among the `K` arguments. `gradient` takes the active
ones first and then the others.
"""
struct _SlotGradient{A,I,K,G<:ProceduresDevice.DeviceGradient}
    gradient::G
end
_SlotGradient{A,I,K}(gradient::G) where {A,I,K,G} = _SlotGradient{A,I,K,G}(gradient)

# The adapter gets `Array`s. From a slot's arrays the kernel would put its values in
# the slot's storage, for which the adapter has no derivatives: the derivative would
# lack those terms, and nothing would say so.
function _without_slot_arrays(@nospecialize(T), code)
    held = ProceduresDevice._of_a_slot(T, code)
    held === false && return code
    if held === true && T <: AbstractArray && (T <: Array || !ProceduresDevice._on_heap(T))
        own = T <: Union{Array,ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped,ProceduresDevice.ArrayList} ?
            GlobalRef(ProceduresDevice, :_given_to_julia) : Array
        # Its entries can hold one in a value of another type.
        return :(ProceduresDevice._without_one_of_a_slot($own($code)))
    end
    T <: Union{Tuple,NamedTuple} || return :(ProceduresDevice._without_one_of_a_slot($code))
    parts = Expr(:tuple, (_without_slot_arrays(F, :(getfield($code, $k))) for (k, F) in enumerate(fieldtypes(T)))...)
    T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($parts)) : parts
end
@generated _ad_without_slot_arrays(args::Tuple) = Expr(:block, Expr(:meta, :inline), _without_slot_arrays(args, :args))

"""
A call of any other derivative kernel in a slot: another member of the family, one with
another backend or a mode of its own, or a gradient that `DeviceGradient` cannot take.
Only ordinary Julia runs it.
"""
struct _JuliaDerivative{G<:ADDerivativeKernel}
    derivative::G
end
(g::_JuliaDerivative)(arena::ProceduresDevice.Arena, arguments::Vararg{Any,N}) where {N} =
    ProceduresDevice._stored_in(arena, g.derivative(arguments...))

# What stands for a derivative kernel in a slot.
_slot_derivative(g::ADDerivativeKernel) = _JuliaDerivative(g)
function _slot_derivative(g::ADValueAndGradientKernel)
    _plain_reverse(g.backend) || return _JuliaDerivative(g)
    active, names = _ad_kernel_active_names(g), Tuple(extract(g.spec; want = g.want).have_names)
    kernel = KernelCallee(g.spec; have = (active..., filter(!in(active), names)...), want = g.want)
    # Its key is an argument here, and the rows of each label are found once, with bound data.
    any(r -> r.op isa _PartitionTable, plan(kernel.spec).recipes) && return _JuliaDerivative(g)
    # Enzyme does not go through a comparison with the type of an array.
    _compares(kernel.prepared) === nothing || return _JuliaDerivative(g)
    density = _device_binding(kernel, _for_a_derivative())
    density isa _DeviceKernel && !_calls_derivative(density) || return _JuliaDerivative(g)
    _SlotGradient{_ad_kernel_active(g),map(n -> findfirst(==(n), names), active),g.inputs}(ProceduresDevice.DeviceGradient(density))
end
# Enzyme's reverse mode as `DeviceGradient` runs it, without settings.
_plain_reverse(backend) = false
_plain_reverse(backend::DifferentiationInterface.AutoEnzyme{M,A}) where {M,A} =
    backend.mode in (nothing, EnzymeCore.Reverse, EnzymeCore.ReverseWithPrimal) && A <: Union{Nothing,EnzymeCore.Const}
# Inside a kernel only one that calls a derivative is `OnJulias` (`_slot_form`).
_calls_derivative(x) = x isa Union{ProceduresDevice.DeviceGradient,_JuliaDerivative,ProceduresDevice.OnJulias} || _calls_derivative(ProceduresDevice.within(x))
_calls_derivative(xs::Union{Tuple,NamedTuple}) = any(_calls_derivative, xs)
_device_binding(g::ADDerivativeKernel) = _slot_derivative(g)
_arena_callable(g::ADDerivativeKernel, recipe, known) = _slot_derivative(g)
const _WholeKernel = Union{_DeviceKernel,_OwnResults,ProceduresDevice.OnJulias}
@inline _with_arena(arena, f::Union{_SlotGradient,_JuliaDerivative,_WholeKernel}) = _BoundToArena(f, arena)
@inline _with_arena(arena, x::Union{Tuple,NamedTuple}) = _of_all_slots(arena, x)
@inline _with_arena(arena, child::_KernelSignatureCallable) = _KernelSignatureCallable(_of_all_slots(arena, child.target), child.signature)
# A method of its own for each kind: Julia would take such a call inside another one for
# a recursion and give up on its type, and the call would allocate.
@inline (b::_BoundToArena{<:Union{_SlotGradient,_JuliaDerivative}})(arguments::Vararg{Any,N}) where {N} = @inline b.f(b.arena, arguments...)
@inline (b::_BoundToArena{<:_WholeKernel})(arguments::Vararg{Any,N}) where {N} = @inline ProceduresDevice.called(b.arena, b.f, arguments...)
@inline function (b::_BoundToArena{<:ProceduresDevice.OnJulias})(arguments::Vararg{Any,N}) where {N}
    # This child already needs Julia's heap. Give it one copy per array,
    # including when the same array occurs in different arguments.
    given = _for_child(IdDict{Any,Any}(), arguments)
    value = b.f.f(given...)
    _still(given, arguments) || ProceduresDevice._needs_julias("a function that a kernel calls writes into an array that the kernel was given")
    _given_back(ProceduresDevice._stored_in(b.arena, value), value, given, arguments, Set{UInt}())
end
@inline _for_child(copies, x) = _for_a_question(x)
@inline _for_child(copies, x::Union{Tuple,NamedTuple}) = map(a -> _for_child(copies, a), x)
@inline function _for_child(copies, x::AbstractArray)
    a = _for_a_question(x)
    # A shared array otherwise reaches the call itself. A write must be
    # detected on a private copy before deciding whether to start again.
    get!(copies, x, x isa ProceduresDevice.SharedArray && a isa Array ? copy(a) : a)::typeof(a)
end
# Whether the call has left the arrays that it was given as they were.
@inline _still(given, argument) = true
@inline _still(given::Array, argument::Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped}) =
    size(given) == size(argument) && all(k -> isequal(given[k], argument[k]), 1:length(given))
@inline _still(given::Union{Tuple,NamedTuple}, argument::Union{Tuple,NamedTuple}) = all(map(_still, Tuple(given), Tuple(argument)))
# A kernel can give back an array that it was given. The code around then has one array by
# two names, which a write into it shows, and not a copy.
@inline _given_back(stored, value, given, arguments, seen) = stored
@inline _given_back(stored::Union{Tuple,NamedTuple}, value::Union{Tuple,NamedTuple}, given, arguments, seen) =
    map((s, v) -> _given_back(s, v, given, arguments, seen), stored, value)
@inline function _given_back(stored::AbstractArray, value::AbstractArray, given, arguments, seen)
    original = _one_given(typeof(stored), value, given, arguments)
    original === nothing || return original
    # A row, a view or a reshape may share storage without being the very
    # argument above. A list or tuple can also repeat a newly made vector.
    _any_storage_shared(value, given) && ProceduresDevice._needs_julias("a child returns an array that shares storage with an argument")
    _separate_result!(seen, value)
    stored
end
function _separate_result!(seen, value::AbstractArray)
    ids = _storage_identities(value)
    isdisjoint(seen, ids) || ProceduresDevice._needs_julias("arrays returned by a child share storage")
    union!(seen, ids)
    if value isa AbstractVector{<:AbstractVector}
        for row in value
            _separate_result!(seen, row)
        end
    end
    nothing
end
@inline _one_given(S, value, given, argument) = nothing
@inline _one_given(::Type{S}, value, given::Array, argument) where {S} = given === value && argument isa S ? argument : nothing
@inline _one_given(::Type{S}, value, given::NamedTuple, argument::NamedTuple) where {S} = _one_given(S, value, Tuple(given), Tuple(argument))
@inline _one_given(::Type{S}, value, given::Tuple, argument::Tuple) where {S} = isempty(given) ? nothing :
    something(_one_given(S, value, first(given), first(argument)), _one_given(S, value, Base.tail(given), Base.tail(argument)), Some(nothing))
# A kernel calls a child kernel or a rule through these methods, and that one its own. It is
# no endless recursion (`_mark_source_call_recursion!`): each has code of its own. Taken for
# one, the first such kernel of a process would allocate, or fail.
_source_callable_type(::Type{<:Union{_DeviceKernel,_OwnResults}}) = true
if hasfield(Method, :recursion_relation)
    for method in (which(Tuple{_BoundToArena{<:_WholeKernel},Vararg{Any}}),
            (which(Tuple{typeof(ProceduresDevice.called),ProceduresDevice.Arena,K,Vararg{Any}}) for K in (_DeviceKernel, _OwnResults))...)
        method.recursion_relation = _source_call_recursion_well_founded
    end
end
# An argument of a kernel that asks for the type of an array, as Julia has it. A view, a
# list and an array inside another value would need Julia's own arrays there, and so does
# one of `Bool`: that of `x .> 0` is a `BitArray` in Julia, that of `fill(true, 3)` is not.
@inline _for_a_question(x) = ProceduresDevice._without_one_of_a_slot(x)
@inline _for_a_question(x::Union{Tuple,NamedTuple}) = map(_for_a_question, x)
@inline _for_a_question(x::Union{ProceduresDevice._AsArray,ProceduresDevice.RecordArray}) =
    x isa ProceduresDevice.SharedArray ? x.array : eltype(x) === Bool ?
    ProceduresDevice._needs_julias("a kernel that asks for the type of an array gets one of `Bool`, which can be a `BitArray`") : Array(x)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, g::Union{_SlotGradient,_JuliaDerivative}, arguments::Vararg{Any,N}) where {N} = g(arena, arguments...)

# What stands in a slot for a value that the code of a kernel names, or `nothing` for one
# that stays as it is.
_slot_form(x, known) = nothing
_slot_form(g::ADDerivativeKernel, known) = _slot_derivative(g)
_slot_form(x::Union{Tuple,NamedTuple}, known) = any(y -> _slot_constant(y, known) !== y, x) ? map(y -> _slot_constant(y, known), x) : nothing
# A child that a kernel calls has code for the arena, as the kernel around it has. A kernel that
# is given as a value has it only where it calls a derivative or asks for a type: it can go to a
# derivative kernel, whose density has an arena of its own.
_slot_form(child::_KernelPreparedChild, known) = _kernel_form(child.kernel, true, known)
_slot_form(k::PreparedKernel, known) = _kernel_form(k, false, known)
# What a child finds out for its own code starts with this from the kernel around it: the
# sources of the functions, also those that a provider gave, the kernels of the rules, and
# whether it stands in the density of a gradient. What it asks is its own, but it knows that
# a kernel around it asks: the answer can come from what the child is bound to.
function _known_within(around)
    known = IdDict{Any,Any}(:told => get(around, :told, false), :asked => get(around, :asked, false))
    for key in (_traceable_source, _traceable_keyword_source, _rule_kernel, _rules_by_type, _MathRule)
        haskey(around, key) && (known[key] = around[key])
    end
    known
end
# A child that runs with Julia's own arrays hands its results over as arrays of the slot, also a
# `Symmetric`. Where the kernel around asks for a type, that one runs with Julia's arrays as well.
function _with_julias!(around, form)
    get(around, :asked, false) && form isa ProceduresDevice.OnJulias && _leave!(around, form.why)
    form
end
# Only a bound constant has a slot whose uses we can check. A name or
# literal in the same code can denote the very same child as data. It must
# still go through _form_in, without reusing the decision for the binding.
_bound_in_slot(x, parent, known) = _slot_constant(x, known)
function _bound_in_slot(k::PreparedKernel, parent, known)
    k.asks || return _slot_constant(k, known)
    form = get!(() -> _kernel_form(k, false, known, parent), known, (:bound, k))
    form === nothing ? k : form
end
function _bound_in_slot(x::Union{Tuple,NamedTuple}, parent, known)
    parts = ntuple(i -> _bound_in_slot(getfield(x, i), parent, known), nfields(x))
    all(i -> getfield(parts, i) === getfield(x, i), 1:nfields(x)) && return x
    x isa Tuple ? parts : NamedTuple{fieldnames(typeof(x))}(parts)
end

# The holder has different field types after the child is bound to an
# arena. Require the Base projection for the whole family of field types.
# Never try a user's getproperty or getindex to find out what it returns.
function _plain_projection(x, f, key)
    family = x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))} : NTuple{nfields(x),Any}
    matches = Base._methods_by_ftype(Tuple{typeof(f),family,typeof(key)}, 1, _task_world())
    matches !== nothing && length(matches) == 1 && only(matches).fully_covers && only(matches).method.module === Base
end
function _held_projection(ex, name, holder)
    ex === name && return holder
    Meta.isexpr(ex, (:., :ref), 2) || return nothing
    x = _held_projection(ex.args[1], name, holder)
    key = ex.args[2]
    if ex.head === :.
        x isa NamedTuple && key isa QuoteNode && key.value isa Symbol && isdefined(x, key.value) || return nothing
        return _plain_projection(x, getproperty, key.value) ? getfield(x, key.value) : nothing
    end
    x isa Union{Tuple,NamedTuple} && key isa Int && 1 <= key <= nfields(x) || return nothing
    _plain_projection(x, getindex, key) ? getfield(x, key) : nothing
end

# Inspect the emitted body, including inlined sources. The only use of
# the holder in the let must bind the local that selects the callee.
function _held_call(accept, stmt, name, holder)
    Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol && stmt.args[1] !== name || return false
    rhs = stmt.args[2]
    Meta.isexpr(rhs, :let, 2) && _mention_count(rhs, name) == 1 || return false
    bindings = filter(b -> Meta.isexpr(b, :(=), 2) && b.args[2] === name, _scope_let_bindings(rhs))
    length(bindings) == 1 || return false
    localname, call = only(bindings).args[1], rhs.args[2]
    localname isa Symbol && Meta.isexpr(call, :call) && _mention_count(rhs, localname) == 2 || return false
    accept(_held_projection(first(call.args), localname, holder), call)
end
_holds_child(test, x) = x isa PreparedKernel && test(x)
_holds_child(test, x::Union{Tuple,NamedTuple}) = any(i -> _holds_child(test, getfield(x, i)), 1:nfields(x))
# Only literal reads of other table entries can be ignored. A splice in
# quoted code could also use the holder, hidden from _mention_count.
function _other_constants(ex, i)
    Meta.isexpr(ex, :$) && return false
    slot = _constant_slot(ex)
    slot === nothing || return slot != i
    ex !== _CONSTANTS_ARG && (!(ex isa Expr) || all(a -> _other_constants(a, i), ex.args))
end
# Check every occurrence in the current constants. Rebinding can change
# the child without changing the source or the original recipe value.
function _only_bound_calls(accept, parent, test; require_call = true)
    parent isa PreparedKernel || return false
    called = false
    for i in 1:nfields(parent.constants)
        x = getfield(parent.constants, i)
        _holds_child(test, x) || continue
        i <= nfields(parent.lowered_recipes) && getfield(parent.lowered_recipes, i).op isa _BoundConstant || return false
        length(parent.ast.args) == 2 || return false
        body = parent.ast.args[2]
        Meta.isexpr(body, :block) && _plain_projection(parent.constants, getindex, i) || return false
        at = findfirst(s -> Meta.isexpr(s, :(=), 2) && _constant_slot(s.args[2]) === i, body.args)
        at === nothing && return false
        name = body.args[at].args[1]
        name isa Symbol || return false
        for (j, stmt) in pairs(body.args)
            j == at && continue
            _other_constants(stmt, i) || return false
            _mentions_symbol(stmt, name) || continue
            j > at && _held_call(accept, stmt, name, x) || return false
            called = true
        end
    end
    called || !require_call
end
function _only_calls_child(parent, child)
    _only_bound_calls(parent, x -> x === child) do target, call
        # The slot enters the generated body directly, past the arity check
        # in PreparedKernel. Only a fixed positional call proves its arity.
        target === child && length(call.args) == nfields(inputs(child)) + 1 &&
            !any(a -> Meta.isexpr(a, (:..., :kw, :parameters)), @view call.args[2:end])
    end
end

# A child can inspect an input even when the parent never does. Its Julia
# entry also checks exemplars, after the procedure has loaded its inputs.
# Ignore a spare asking child if the only calls select other kernels.
function _bound_input_asks(parent)
    other(target, call) = target isa PreparedKernel && !target.asks
    !_only_bound_calls(other, parent, k -> k.asks; require_call = false)
end

# A traced method may itself be a guard that would ask to restart the
# procedure on the first array. Decide that here, before any kept write.
function _guarded_helper(known)
    for (f, state) in known
        f isa Function && state isa NamedTuple && haskey(state, :taken) || continue
        t = state.taken
        t isa _TracedFunction && any(m -> m.code isa _AsksFor, t.methods) && return f
    end
    nothing
end
# One that asks for the type of an array gets Julia's own. The code around may write into
# the entries of a list that another gives back.
function _kernel_form(k::PreparedKernel, called, around, parent = nothing)
    known = _known_within(around)
    form = _DeviceKernel(k, known)
    _calls_derivative(form) && return _with_julias!(around, _in_arena_or_julia(k, _ -> ProceduresDevice._with_own_results(form, true), k, known))
    if !_asks_for_types(k)
        _left(known) === nothing || return _leave!(around, _left(known))
        if !called
            k.asks || return nothing
            # The body can ignore an input whose exact type the ordinary
            # entry still checks. A slot array cannot prove that type.
            _exact_signature(k) === Nothing ||
                return _leave!(around, "a bound kernel checks the exact types of its exemplar arguments")
            _only_calls_child(parent, k) ||
                return _leave!(around, "a bound kernel needs its ordinary Julia call to preserve dispatch or argument checks")
            question = _guarded_helper(known)
            question === nothing && (question = _found_at(_calls_unread, k))
            question === nothing || return _leave!(around, question)
        end
        return ProceduresDevice._with_own_results(form, true)
    end
    # The kernel around runs with Julia's own arrays where this one has a question left.
    asks = _found_at(_calls_unread, k) === nothing ? _left(known) : something(_compares(k), Some(_left(known)))
    asks === nothing ? ProceduresDevice._with_own_results(form, true) : _leave!(around, asks)
end
# One with keywords or defaults binds them as in Julia, which a default that asks for a type leaves to it.
# One that tells a type, as `T = eltype(x)`, gives the one that Julia has.
function _slot_form(child::_KernelSignatureCallable, known)
    _leave!(known, _first_found(f -> _default_asks(f, known) ? f : nothing, child.signature.defaults))
    form, signature = _form_in(child.target, nothing, known), _signature_in_slot(child.signature, known)
    form === nothing && signature === child.signature ? nothing : _KernelSignatureCallable(something(form, child.target), signature)
end
function _signature_in_slot(signature::_KernelCallSignature{P,K,M,Types}, known) where {P,K,M,Types}
    defaults = map(f -> _default_in_slot(f, known), signature.defaults)
    defaults === signature.defaults ? signature : _kernel_call_signature(Val(P), Val(K), Val(M), defaults, Types)
end
# An operation of a kernel that stands inside an expression of another, called with `n` arguments.
function _slot_form(op::_KernelSourceOp, n, known)
    op.f isa ADDerivativeKernel && return _slot_derivative(op.f)
    if get(known, :asks, false)
        answer = _answer_to(op.f)
        answer === nothing || return getglobal(answer.mod, answer.name)
        _is_unread(op.f) && return _Unread(op.f)
    end
    op.source isa Expr && op.mod isa Module && _source_record(op.f) isa _KernelSource || return nothing
    f = _source_callable(op.f, _own_last(op.source), op.mod, n, (), known)
    _calls_derivative(f) || _is_in_arena(f) || get(known, :asks, false) && !(f === op.f) ? f : nothing
end
# With `reduce(vcat, list)` as the last thing that the code does, an array of its own is its
# value (`_joined_last`): the code around may write into it.
_own_last(ex) = Meta.isexpr(ex, :let, 2) || Meta.isexpr(ex, :block) && !isempty(ex.args) ? Expr(ex.head, ex.args[1:end-1]..., _own_last(ex.args[end])) :
    Meta.isexpr(ex, (:if, :elseif)) ? Expr(ex.head, ex.args[1], map(_own_last, ex.args[2:end])...) :
    _is_join(ex) ? Expr(:block, Expr(:(=), Symbol("#joined"), ex), Symbol("#joined")) : ex
# The values that the code of a kernel took from around it are among its constants.
_slot_constant(x, known) = (form = _form_in(x, nothing, known); form === nothing ? x : form)
# `typeof` as a value, which the code can call by another name.
_slot_constant(f::Function, known) = (answer = _answer_to(f)) === nothing ? something(_form_in(f, nothing, known), Some(f)) : getglobal(answer.mod, answer.name)
# The form in a slot of what the code names, or calls with `n` arguments. A child has it from
# its own children, so each is made once for the kernel that `known` belongs to.
_form_in(@nospecialize(x), n, known) = _slot_form(x, known)
_form_in(x::Union{ADDerivativeKernel,PreparedKernel,_KernelPreparedChild}, n, known) = get!(() -> _slot_form(x, known), known, (x,))
_form_in(op::_KernelSourceOp, n, known) = n === nothing ? get(known, (op, nothing), nothing) : get!(() -> _slot_form(op, n, known), known, (op, n))
@inline _of_all_slots(arena, f::Union{_SlotGradient,_JuliaDerivative,_WholeKernel,_InArena,_PlainBranch,_KernelSignatureCallable}) = _with_arena(arena, f)

ProceduresDevice.within(k::_DeviceKernel) = (k.constants, k.callables)
ProceduresDevice.within(f::_InArena) = (f.derivatives..., f.f)
ProceduresDevice.within(k::_OwnResults) = (k.kernel,)
ProceduresDevice.within(b::_PlainBranch) = (b.call, b.condition, b.then_arm, b.else_arm)
ProceduresDevice.within(child::_KernelSignatureCallable) = (child.target,)
ProceduresDevice.within(g::_SlotGradient) = (g.gradient,)
ProceduresDevice.only_in_julia(g::_JuliaDerivative) = string(g.derivative, " runs as ordinary Julia only. In a method for the arrays of ",
    "a device a derivative is an `ad_value_and_gradient_kernel` with the backend `AutoEnzyme()`, of a kernel that takes no derivative ",
    "itself, has no `plate_partition` and does not ask whether an array is a `Vector`")
# A callable of a kernel with `move` applied to the data of its derivatives.
_with_moved(move, f) = f
_with_moved(move, x::Union{Tuple,NamedTuple}) = map(y -> _with_moved(move, y), x)
_with_moved(move, x::AbstractArray) = move(x)
_with_moved(move, k::_WholeKernel) = move(k)
_with_moved(move, f::_InArena) = _InArena(_with_moved(move, f.f), _with_moved(move, f.derivatives))
_with_moved(move, b::_PlainBranch) = _PlainBranch(_with_moved(move, ProceduresDevice.within(b))...)
_with_moved(move, child::_KernelSignatureCallable) = _KernelSignatureCallable(_with_moved(move, child.target), child.signature)
_with_moved(move, g::_SlotGradient{A,I,K}) where {A,I,K} = _SlotGradient{A,I,K}(move(g.gradient))
ProceduresDevice.moved(to, f::Union{_SlotGradient,_InArena,_PlainBranch,_KernelSignatureCallable}) = _with_moved(x -> ProceduresDevice.moved(to, x), f)

# --- the code that names one ------------------------------------------------------------

# A derivative kernel can stand anywhere in an expression of a kernel, also in a loop.
# The code then names it or holds it, or a child kernel that calls it, and it is not one
# of the kernel's callables. `Some(value)` for what `x` names or holds:
_named_or_held(x, mod) = Some(x)
_named_or_held(x::Union{Symbol,LineNumberNode}, mod) = nothing
_named_or_held(x::QuoteNode, mod) = Some(x.value)
_named_or_held(x::GlobalRef, mod) = _global_value(x.mod, x.name)
_named_or_held(x::Expr, mod) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol &&
    (within = _module_named(x.args[1], mod); within !== nothing) ? _global_value(within, x.args[2].value) : nothing
# The code with `spelled(k)` for the `k`th of them, and what stands for each in a slot.
function _with_derivatives(ex, mod, spelled, known)
    found, forms = Any[], Any[]
    function place(value, form)
        k = findfirst(x -> x === value, found)
        k === nothing && (push!(found, value); push!(forms, form); k = length(found))
        spelled(k)
    end
    function go(x)
        if Meta.isexpr(x, :call) && x.args[1] isa QuoteNode && x.args[1].value isa _KernelSourceOp
            op, given = x.args[1].value, x.args[2:end]
            form = _form_in(op, length(given), known)
            form === nothing || return Expr(:call, place(op, form), map(go, given)...)
        end
        named = _named_or_held(x, mod)
        form = named === nothing ? nothing : _form_in(something(named), nothing, known)
        form === nothing || return place(something(named), form)
        x isa Expr && !(x.head in (:quote, :inert)) ? Expr(x.head, map(go, x.args)...) : x
    end
    code = go(ex)
    code, Tuple(forms)
end
# In an expression with a function of its own a plain name can be a local. Each one is
# therefore an argument of that function, by the name it has there.
function _source_derivatives(source, params, captures, mod, known)
    source, forms = _with_derivatives(source, mod, k -> Symbol("#derivative", k), known)
    names = Any[Symbol("#derivative", k) for k in eachindex(forms)]
    held = Any[forms...]
    for name in sort!(collect(_source_symbols!(Set{Symbol}(), source)))
        name in params && continue
        value = haskey(captures, name) ? Some(captures[name]) : _global_value(mod, name)
        form = value === nothing ? nothing : _form_in(something(value), nothing, known)
        form === nothing || (push!(names, name); push!(held, form))
    end
    source, names, Tuple(held)
end

# --- a call -----------------------------------------------------------------------------

@generated _ad_constant_arguments(args::Tuple, ::Val{I}) where {I} =
    Expr(:tuple, (:(getfield(args, $k)) for k in 1:fieldcount(args) if !(k in I))...)
@inline function (g::_SlotGradient{A,I,K})(arena::ProceduresDevice.Arena, args::Vararg{Any,N}) where {A,I,K,N}
    N == K || _slot_arguments_error(Val(K), Val(N))
    _slot_gradient(g, arena, _ad_active_arguments(args, Val(I)), _ad_constant_arguments(args, Val(I)))
end
@noinline _slot_arguments_error(::Val{K}, ::Val{N}) where {K,N} =
    throw(ArgumentError("an ad_value_and_gradient_kernel takes its kernel's $K HAVE values; got $N"))
@generated _named_active(::Val{A}, parts::Tuple) where {A} = A isa Symbol ? :(getfield(parts, 1)) : :(NamedTuple{$A}(parts))

# One array has its derivative beside it.
@inline function _slot_gradient(g::_SlotGradient{A}, arena, points::Tuple{AbstractArray}, constants) where {A}
    _point_type(points)
    value, slope = g.gradient(_of_slot(arena, first(points)), constants...)
    (value, _named_active(Val(A), (slope,)))
end
@inline _of_slot(arena, q::Union{ProceduresDevice.ArenaArray,ProceduresDevice.SharedArray}) = q
@inline _of_slot(arena, q) = ProceduresDevice._stored_in(arena, q)
# Several inputs, a number and a tuple are active as one vector of all their entries.
# Each has a derivative of its own then, also where one array is given twice.
@inline function _slot_gradient(g::_SlotGradient{A}, arena, points::Tuple, constants) where {A}
    leaves, before = _active_leaves(points), ProceduresDevice.mark(arena)
    q = ProceduresDevice._joined(arena, _point_type(points), leaves)
    dimensions = ProceduresDevice._entries((_, x) -> size(x), nothing, leaves)
    one_vector = ProceduresDevice.DeviceGradient(_OfOneVector{typeof(points)}(g.gradient.density))
    value, slope = one_vector(q, dimensions, constants...)
    # The vector is done with, and its derivative takes its place.
    slope, = ProceduresDevice.compact(arena, before, (slope,))
    (value, _named_active(Val(A), _taken_apart(_derivative_part, slope, typeof(points), dimensions)))
end

# The kernel over the vector that holds the entries of its active inputs, which have the type `P`.
struct _OfOneVector{P,F}
    density::F
end
_OfOneVector{P}(density::F) where {P,F} = _OfOneVector{P,F}(density)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, f::_OfOneVector{P}, q::ProceduresDevice.Unstored, dimensions, constants...) where {P} =
    _called_in_gradient(arena, f.density, _taken_apart(_active_part, q, P, dimensions)..., constants...)

# The numbers and arrays of a value of the type `T`, as code that reads them from `code`.
_leaf_codes(@nospecialize(T), code) = T <: Union{Tuple,NamedTuple} ?
    reduce(vcat, (_leaf_codes(F, :(getfield($code, $k))) for (k, F) in enumerate(fieldtypes(T))); init = Any[]) : Any[T => code]
@generated _active_leaves(points) = Expr(:block, Expr(:meta, :inline), Expr(:tuple, map(last, _leaf_codes(points, :points))...))
@generated function _point_type(points)
    types = unique(Any[T <: Number ? T : eltype(T) for (T, _) in _leaf_codes(points, :points)])
    length(types) == 1 && only(types) <: AbstractFloat && return only(types)
    text = string("a method for many items takes a derivative in numbers of one floating-point type; the active inputs have entries of ",
        isempty(types) ? "no type" : join(types, " and "))
    :(throw(Procedures.ProcedureError($text)))
end
# The value of the type `P` whose numbers and arrays are, in their order, the parts
# `part(vector, before, size, is_number)` of a vector.
@generated function _taken_apart(part, vector, ::Type{P}, dimensions) where {P}
    leaf = Ref(0)
    function made(T)
        if T <: Union{Tuple,NamedTuple}
            parts = Expr(:tuple, Any[made(F) for F in fieldtypes(T)]...)
            return T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($parts)) : parts
        end
        k = leaf[] += 1
        before = Expr(:call, :+, 0, Any[:(prod(getfield(dimensions, $j); init = 1)) for j in 1:k-1]...)
        :(part(vector, $before, getfield(dimensions, $k), Val($(T <: Number))))
    end
    Expr(:block, Expr(:meta, :inline), made(P))
end
@inline _active_part(q, before, dims, ::Val{true}) = ProceduresDevice._read(q, before + 1)
@inline _active_part(q::ProceduresDevice.Unstored{T}, before, dims, ::Val{false}) where {T} =
    ProceduresDevice.Unstored{T}(q.arena, dims, ProceduresDevice.Part(q, before))
# After a failure there are no entries.
@inline _derivative_part(g::ProceduresDevice.ArenaArray{T}, before, dims, ::Val{true}) where {T} =
    before < length(g) ? ProceduresDevice._read(g, before + 1) : zero(T)
@inline _derivative_part(g::ProceduresDevice.ArenaArray{T}, before, dims, ::Val{false}) where {T} =
    ProceduresDevice.ArenaArray{T}(g.arena, g.before + before, before + prod(dims; init = 1) <= length(g) ? dims : map(_ -> 0, dims))
