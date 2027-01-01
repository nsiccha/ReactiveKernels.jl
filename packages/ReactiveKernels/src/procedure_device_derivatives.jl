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
    _rule_of_arrays(_rules_in(kernel.prepared), kernel.prepared, Any[map(valtype, collect(Any, inputs(kernel.prepared)))]) === nothing || return _JuliaDerivative(g)
    _SlotGradient{_ad_kernel_active(g),map(n -> findfirst(==(n), names), active),g.inputs}(ProceduresDevice.DeviceGradient(_naming_a_rule(density, _rules_in(kernel.prepared))))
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
    for key in (_traceable_source, _traceable_keyword_source, _rule_kernel, _rules_by_type, _MathRule, _keeps_parts)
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

# Follow arguments only as far as a call through bound data. A separate
# call in the same expression can use other inputs. Rebinding may change
# the value without changing the source or the original recipe.
# One that is bound to a kernel that asks can call it.
_holds_asking_kernel(x, counts = Returns(true)) = x isa PreparedKernel && counts(x) && (x.asks || _holds_asking_child(x))
_holds_asking_kernel(x::Union{Tuple,NamedTuple}, counts = Returns(true)) = any(i -> _holds_asking_kernel(getfield(x, i), counts), 1:nfields(x))
function _holds_asking_child(k)
    any(i -> getfield(k.lowered_recipes, i).op isa _BoundConstant && _holds_asking_kernel(getfield(k.constants, i)),
        1:min(nfields(k.constants), nfields(k.lowered_recipes)))
end
# With `reads`, a call of the kernel that literal reads of the bound data select
# sees what that kernel does, and these reads are added. `calls` gets the kernels
# that are called so, and whether one that asks can be called.
_calls_of_held() = (; kernels = Base.IdSet{Any}(), asking = Ref(false))
function _held_input_positions(k, n, reads = nothing, calls = _calls_of_held())
    k.asks && return nothing
    _holds_asking_child(k) || return ()
    ast = k.ast
    Meta.isexpr(ast, :function, 2) || return nothing
    signature, body = ast.args
    Meta.isexpr(signature, :tuple) && length(signature.args) == n + 2 &&
        signature.args[1:2] == [_CONSTANTS_ARG, _CALLABLES_ARG] || return nothing
    Meta.isexpr(body, :block) || return nothing
    names = Dict{Symbol,Union{BitSet,_BoundRead}}()
    for (i, port) in enumerate(@view signature.args[3:end])
        name = _scope_name(port)
        name isa Symbol && !haskey(names, name) || return nothing
        names[name] = BitSet((i,))
    end
    seen = (; positions = BitSet(), prior_call = Ref(false), reads = reads === nothing ? nothing : Any[], calls, k.constants)
    _held_block(body, names, seen; outer = true) isa BitSet || return nothing
    reads === nothing || append!(reads, seen.reads)
    seen.positions
end

# What reads of the bound data come to, and these reads. They are `nothing` where one is
# not a literal read of a field with a concrete type, whose change would show in that type.
struct _BoundRead
    value::Any
    reads::Union{Nothing,Tuple}
end
function _read_on(from::_BoundRead, name)
    (; value, reads) = from
    T = typeof(value)
    reads !== nothing && value isa Union{Tuple,NamedTuple} && name in fieldnames(T) && isconcretetype(fieldtype(T, name)) ||
        return _BoundRead(nothing, nothing)
    _BoundRead(getfield(value, name), (reads..., ProceduresDevice._LiteralRead{T,name}()))
end
# What the selected kernel sees of `n` arguments, or `nothing` if that is not settled.
# Another one of the same type could take its place without a change of the type. That
# is ruled out for the bound data only: a later getter that gives a kernel of this type
# from elsewhere is not noticed.
function _settled_positions(x::_BoundRead, n, seen)
    seen.reads !== nothing && x.reads !== nothing && x.value isa PreparedKernel || return nothing
    _holds_asking_kernel(seen.constants, k -> k isa typeof(x.value) && k !== x.value) && return nothing
    within = Any[]
    at = _held_input_positions(x.value, n, within, seen.calls)
    at === nothing && return nothing
    append!(seen.reads, x.reads, within)
    push!(seen.calls.kernels, x.value)
    at
end
# The held kernels that `k` calls, where it holds one that asks and calls none that does,
# or `nothing`. That is so as long as the literal reads that are added give the same.
function _called_beside_asking(k, n, reads)
    !k.asks && _holds_asking_child(k) || return nothing
    calls = _calls_of_held()
    _held_input_positions(k, n, reads, calls) === nothing || calls.asking[] ? nothing : calls.kernels
end
# Such a kernel can run in the arena: the start of a method checks the reads (`_check_form`).
# So only the callee of a method gets this, and not a density or a called child.
function _with_called!(known, c)
    called = c isa KernelCallee ? _called_beside_asking(c.prepared, length(c.inputs), Any[]) : nothing
    called === nothing || (known[_called_beside_asking] = called)
    known
end
function ProceduresDevice._form_reads(c::KernelCallee)
    reads = Any[]
    _called_beside_asking(c.prepared, length(c.inputs), reads) === nothing ? nothing : Tuple(unique(reads))
end

# Accept straight-line definitions only. A reassignment could change the
# meaning of a later reference even outside a nested scope.
function _held_block(body, names, seen; outer = false)
    result = BitSet()
    for (i, stmt) in pairs(body.args)
        stmt isa LineNumberNode && continue
        if Meta.isexpr(stmt, :local, 1)
            decl = only(stmt.args)
            name = _scope_name(decl)
            name isa Symbol && !haskey(names, name) || return nothing
            decl isa Symbol || decl.args[2] isa Union{GlobalRef,Type} || return nothing
            result = BitSet()
        elseif Meta.isexpr(stmt, :(=), 2)
            name, rhs = stmt.args
            name isa Symbol && !haskey(names, name) || return nothing
            result = _held_sources(rhs, names, seen)
            result === nothing && return nothing
            names[name] = result
        else
            value = outer && i == length(body.args) && Meta.isexpr(stmt, :return, 1) ? only(stmt.args) : stmt
            result = _held_sources(value, names, seen)
            result === nothing && return nothing
        end
    end
    result
end

# A BitSet names positions in the emitted signature. A _BoundRead denotes a
# possible asking child and nothing denotes a flow we cannot rule out.
# Even literal table and field reads can dispatch differently after
# preparation. Do not select a child by running or inspecting a getter:
# one that literal reads select counts only with `seen.reads`, which the
# start of the method checks.
function _held_sources(ex, names, seen)
    ex isa Symbol && return get(names, ex, nothing)
    ex isa Expr || return BitSet()
    slot = _constant_slot(ex)
    slot === nothing || return _read_on(_BoundRead(seen.constants, ()), slot)
    _callable_slot(ex) === nothing || return BitSet()
    if Meta.isexpr(ex, :block)
        return _held_block(ex, names, seen)
    elseif Meta.isexpr(ex, :let, 2)
        inner = copy(names)
        for binding in _scope_let_bindings(ex)
            Meta.isexpr(binding, :(=), 2) || return nothing
            name, rhs = binding.args
            name isa Symbol || return nothing
            from = _held_sources(rhs, inner, seen)
            from === nothing && return nothing
            inner[name] = from
        end
        return _held_sources(ex.args[2], inner, seen)
    elseif Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode ||
           Meta.isexpr(ex, :ref, 2) && ex.args[2] isa Int
        base = _held_sources(ex.args[1], names, seen)
        base isa _BoundRead && return _read_on(base, ex.args[2] isa QuoteNode ? ex.args[2].value : ex.args[2])
        # A getter on an input is also a call on that input.
        seen.prior_call[] = true
        return base
    end
    Meta.isexpr(ex, :call) && !isempty(ex.args) || return nothing
    f = first(ex.args)
    target = _held_sources(f, names, seen)
    target isa _BoundRead || f isa Union{GlobalRef,Function,Type} || _callable_slot(f) !== nothing || return nothing
    from, given = BitSet(), BitSet[]
    for a in @view ex.args[2:end]
        arg = _held_sources(a, names, seen)
        # Bound numbers hold no kernel.
        if arg isa _BoundRead && arg.reads !== nothing && seen.reads !== nothing && arg.value isa Union{Number,AbstractArray{<:Number}}
            append!(seen.reads, arg.reads)
            arg = BitSet()
        end
        # A helper receiving the holder itself can call it on any input.
        arg isa BitSet || return nothing
        push!(given, arg)
        union!(from, arg)
    end
    at = target isa _BoundRead ? _settled_positions(target, length(given), seen) : ()
    at === nothing && (seen.calls.asking[] = true; at = eachindex(given))
    if !isempty(at)
        # A previous helper can have stored another input in a container
        # that reaches this call, even if it returned nothing.
        seen.prior_call[] && return nothing
        foreach(i -> union!(seen.positions, given[i]), at)
    end
    target isa _BoundRead && length(at) == length(given) || _into_type_check(ex) || (seen.prior_call[] = true)
    from
end

# One that asks for the type of an array gets Julia's own. The code around may write into
# the entries of a list that another gives back.
function _kernel_form(k::PreparedKernel, called, around)
    known = _known_within(around)
    beside = called ? nothing : get(around, _called_beside_asking, nothing)
    if beside !== nothing
        # One that the kernel around never calls has no say in its form.
        !(k in beside) && _holds_asking_kernel(k) && return nothing
        known[_called_beside_asking] = beside
    end
    form = _DeviceKernel(k, known)
    _calls_derivative(form) && return _with_julias!(around, _in_arena_or_julia(k, _ -> ProceduresDevice._with_own_results(form, true), k, known))
    if !_asks_for_types(k)
        _leave!(around, _left(known))
        # A helper can ask for a type even if the kernel itself never does.
        # Substituting a kernel passed as data can change dispatch on its
        # holder. Select the original caller before any kept write.
        !called && k.asks && return _leave!(around, "a held kernel can inspect the type of an array")
        return called && _left(known) === nothing ? ProceduresDevice._with_own_results(form, true) : nothing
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
