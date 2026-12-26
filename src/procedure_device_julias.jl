# A kernel whose own code asks for the type of an array, as `x isa Vector` or
# `typeof(x) == typeof(y)`, runs with Julia's own arrays (`ProceduresDevice.OnJulias`): one
# of the arena is an `AbstractVector` and no `Vector`. What only takes a copy of an array,
# such as a `Vector{Vector{Float64}}`, is found where that happens (`_needs_julias`). Of the
# functions that the kernel calls, only those with `@traceable` are read (`_Asks`).

# A type that takes an `Array` and no array of the arena, also `DenseVector`, or that holds
# one, as a tuple. What a broadcast of tests gives is a `BitArray` in Julia.
_has_julias(@nospecialize(T)) = T isa TypeVar ? _has_julias(T.ub) : Base.isvarargtype(T) ? _has_julias(Base.unwrapva(T)) :
    T isa Type && T !== Union{} && any(Base.uniontypes(Base.unwrap_unionall(T))) do U
        U = Base.unwrap_unionall(U)
        U isa DataType && (U <: Union{DenseArray,BitArray} || any(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _has_julias(P), U.parameters))
    end

# What a name in a kernel's code stands for, as its module `mod` has it, or `nothing`.
_value_named(@nospecialize(x), mod) = x isa Union{Function,Type} ? x : nothing
_value_named(x::GlobalRef, mod) = _kernel_global_binding(x.mod, x.name)
_value_named(x::Symbol, mod) = mod === nothing ? nothing : _value_named(GlobalRef(mod, x), mod)
function _value_named(x::Expr, mod)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
    within = _module_named(x.args[1], mod)
    within === nothing ? nothing : _value_named(GlobalRef(within, x.args[2].value), mod)
end

# The first question of a kernel's code for the type of an array, or `nothing`. With `known`,
# only one that the kernel's form in a slot leaves to the arrays it gets there: a child that
# has a form of its own in that slot (`_form_in`) answers for itself.
_asks_for_a_type(k::PreparedKernel, known = nothing) = _asks_for_a_type(k.callables, k.lowered_recipes, known)
function _asks_for_a_type(@nospecialize(callables::Tuple), @nospecialize(recipes::Tuple), known = nothing)
    for (f, r) in zip(callables, recipes)
        asks = _asks_in_step(f, r, known)
        asks === nothing || return asks
        known === nothing && continue
        # Where the code of a step stays as Julia has it, so do the children it calls.
        asks = _asks_in_step(f, r, nothing)
        asks === nothing || f === nothing || _calls_derivative(_arena_callable(f, r, known)) || return asks
    end
    nothing
end
function _asks_in_step(f, r, known)
    asks = _question_in(f)
    asks === nothing && hasproperty(r.op, :mod) && r.op.mod isa Module || return asks
    # A branch has no callable of its own: its operation holds what it reads.
    captures = merge(_captured(f), hasproperty(r.op, :f) ? _captured(r.op.f) : (;))
    _asks_for_a_type(r.source, r.op.mod, Set{Symbol}(v.name for v in r.inputs), captures, known)
end
# The same of a child kernel, or anything else that a kernel's code holds as a value and
# calls with `n` arguments. In a branch, a loop or a function a child is an operation, whose
# code has names of its own, or a kernel prepared for that place, where it holds a plate or
# has several results; one with keywords is inside what takes those.
_question_in(@nospecialize(x), n = nothing) = nothing
_question_in(k::PreparedKernel, n = nothing) = _asks_for_a_type(k)
_question_in(child::_KernelPreparedChild, n = nothing) = _asks_for_a_type(child.kernel)
_question_in(child::_KernelSignatureCallable, n = nothing) = _question_in(child.target, _parameter_count(child.signature))
_parameter_count(signature) = nothing
_parameter_count(::_KernelCallSignature{P,K}) where {P,K} = length(P) + length(K)
function _question_in(op::_KernelSourceOp, n = nothing, known = nothing)
    record, captures = _source_record(op.f), _captured(op.f)
    if op.source isa Expr && op.mod isa Module
        params = record === nothing || n === nothing ? nothing : _source_params(record, n)
        asks = _asks_for_a_type(op.source, op.mod, Set{Symbol}(something(params, ())), captures, known)
        asks === nothing || return asks
    end
    for value in captures
        asks = _child_asks(value, nothing, known)
        asks === nothing || return asks
    end
    nothing
end
# The same of what the code around calls, unless that has a form of its own there.
function _child_asks(@nospecialize(x), n, known)
    asks = _question_in(x, n)
    asks === nothing || known === nothing || _form_in(x, n, known) === nothing ? asks : nothing
end
# The values that a kernel's code reads from where the kernel was defined, by their names.
_captured(@nospecialize(f)) = (record = _source_record(f); record === nothing ? (;) : _source_captures(record))
const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:)
# Only one whose answer differs for an array of the arena: it names a type of Julia's
# arrays, also within another as in `Tuple{Vector{Float64},Int}`, compares the types of
# two values, as `typeof(x) == typeof(y)`, or tests against a type that a variable holds,
# which may be any. `own` are the names of variables, which name nothing in the module, and
# `captures` the values that others have in its place. A `catch` counts too: it would also
# take the errors that only an array of the arena gives, as from a function for a `Vector`.
function _asks_for_a_type(ex, mod, own, captures = (;), known = nothing)
    ex isa Expr || return _child_asks(ex isa QuoteNode ? ex.value : ex, nothing, known)
    ex.head in (:quote, :inert) && return nothing
    ex.head === :try && length(ex.args) > 2 && ex.args[3] !== false && return ex
    own = union(own, _bound_by(ex), _locals(ex, true))
    value(a) = !(a isa Symbol) ? _value_named(a, mod) : a in own ? nothing :
        haskey(captures, a) ? (c = captures[a]; c isa Union{Function,Type} ? c : nothing) : _value_named(a, mod)
    names_julias(a) = (T = value(a); T isa Type ? _has_julias(T) : a isa Expr && a.head in (:curly, :where, :<:) && any(names_julias, a.args))
    type_of_a_name(a) = Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol && value(a.args[1]) === typeof
    held(a) = a isa Symbol && a in own
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? value(ex.args[1]) : nothing
    if ex.head in (:comparison, :<:, :>:) || any(f -> f === test, _TYPE_TESTS)
        parts = dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end]
        any(names_julias, parts) && return ex
        count(type_of_a_name, parts) + (test === isa && first(parts) isa Symbol) > 1 && return ex
        (test === isa ? held(last(parts)) : any(type_of_a_name, parts) && any(held, parts)) && return ex
    end
    called = ex.head === :call && first(ex.args) isa QuoteNode
    for (k, a) in pairs(ex.args)
        asks = called && k == 1 ? _child_asks(a.value, length(ex.args) - 1, known) : _asks_for_a_type(a, mod, own, captures, known)
        asks === nothing || return asks
    end
    nothing
end

# The search reads what the code names. A kernel that it reaches through a container, a
# structure, bound data or a function is called itself. Where it gets an array of the arena
# and asks (`PreparedKernel.asks`), the callees of the method get Julia's own arrays.
# The type of such an array is among the parameters of what holds one. The fields of a type
# can come back to it, as in a linked list.
_in_storage(@nospecialize(T)) = T isa Union ? any(_in_storage, Base.uniontypes(T)) :
    T isa DataType && (T <: ProceduresDevice.Arena || any(P -> P isa Type && _in_storage(P), T.parameters))
@generated _from_storage(::Type{A}) where {A<:Tuple} = any(_in_storage, fieldtypes(A))
_asks_in_storage() = ProceduresDevice._needs_julias("a kernel that the code reaches through a value or a function asks for the type of an array, or catches errors")

# A kernel as a callee: its code in the arena, or where that asks `itself` as Julia runs it.
function _in_arena_or_julia(k::PreparedKernel, in_arena, itself = k, known = IdDict{Any,Any}())
    asks = _asks_for_a_type(k, known)
    asks === nothing ? in_arena(known) : ProceduresDevice.OnJulias(itself, string("`", _without_lines(asks), "`"))
end
_without_lines(ex) = ex isa Expr ? Expr(ex.head, Any[_without_lines(a) for a in ex.args if ex.head === :macrocall || !(a isa LineNumberNode)]...) : ex isa LineNumberNode ? nothing : ex
ProceduresDevice.on_julias(k::KernelCallee) = ProceduresDevice.on_julias(k.prepared)
ProceduresDevice.on_julias(k::KernelSpec) = ProceduresDevice.on_julias(KernelCallee(k))
