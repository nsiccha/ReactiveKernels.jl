"""
    ReactiveKernels.ProceduresDevice

A [`Procedure`](@ref ReactiveKernels.Procedures.Procedure) as a Julia function
that allocates nothing and throws nothing: [`device_function`](@ref). It is
the body of a GPU kernel, and on the CPU it runs as plain loops. It is
optional: ordinary Julia stays `julia_function`.

The steps and the callees are the ones of ordinary Julia. What differs is the
arrays they work on, an [`ArenaArray`](@ref) in storage that was there before,
and that a failure is a number.
"""
module ProceduresDevice

using ..Procedures
import ..RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, RuntimeGeneratedFunction
import .._any_of, .._canonical_locals, .._displaces, .._native_cat_block!, .._native_cat_height_sum, .._native_cat_heights, .._native_cat_heights_equal,
    .._native_cat_width_sum, .._native_cat_widths, .._native_cat_widths_equal, .._native_hcat_copy!, .._native_hvcat_copy!, .._native_vcat_copy!, .._operand_fields, .._quantile_between, .._quantile_types, .._shares_storage, .._tuple
import .._any_storage_shared, .._canonical_locals, .._displaces, .._operand_fields, .._quantile_between, .._quantile_types, .._shares_storage, .._tuple
import ..ADDerivativeKernel, ..Graph, ..KernelSpec, ..Plan, ..PreparedKernel, .._KernelSource
import ..Procedures: ProcedureError, exception, JuliaStatements, MappedFunction, block, assign!, assign_all!, call_of, copied,
    copied_array, copy_code, slice_of, store!, placeholder, enter_loop!, end_pass!, _call

export device_function, device_callees, run_slot!, prepare_device, storage_needed, storage_bound, DeviceMethod, launch!, Shared, SlotLists, DeviceGradient, DeviceCut, keep!, kept, Slot, Arena, ArenaArray, allocate, status, prepare_single, OnArrays, OneSlot

RuntimeGeneratedFunctions.init(@__MODULE__)

include("arena.jl")
include("products.jl")
include("joins.jl")
include("order.jl")

_own(name::Symbol) = GlobalRef(@__MODULE__, name)

# An expression that may take storage or fail in the arena, and the number to
# report then: the call's, or `nothing` for the arena's own status, or the
# expression that works it out.
struct Fallible
    code::Any
    number::Union{Int,Nothing,Expr}
end

"""
    DeviceTarget

The target of [`device_function`](@ref): the Julia fragments, with an arena
for every new array and a returned number for every failure.
"""
struct DeviceTarget{F,G} <: JuliaStatements
    callee::F
    reserved::Vector{Symbol}
    fail::G
    # The identifiers whose arrays are always the slot's own (`_own_names`).
    own::Set{Symbol}
    # The loops entered so far. The names made here are counted, so that a method
    # printed twice is one function to Julia and compiles once. They begin with
    # `_`, as no identifier of a method's own name does (`spelling`).
    loops::Base.RefValue{Int}
    # The calls still to come, in the order of the steps, or none where no call has
    # one array for several arguments (positions.jl).
    calls::Vector{Any}
    # For a call the pairs of arguments that are one array if the caller gave one for two
    # inputs (one_array.jl).
    given::IdDict{Call,Vector{Tuple{Int,Int}}}
end
DeviceTarget(given = IdDict{Call,Vector{Tuple{Int,Int}}}()) = DeviceTarget(k -> Expr(:ref, :callees, k), [:callees, :arena, :results, :inputs],
    (site, number) -> Expr(:return, number), Set{Symbol}(), Ref(0), Any[], given)

_holds_array(@nospecialize(T)) = !isbitstype(T)
# Inlined where it is called: a call that stays a call passes every array through
# the memory of the thread's stack, which on a GPU is device memory.
_inlined(call) = Expr(:macrocall, GlobalRef(Base, Symbol("@inline")), nothing, call)
function call_of(t::DeviceTarget, position::Int, c::Callee, arguments, number)
    target = t.callee(position)
    if !isempty(t.calls)
        call = popfirst!(t.calls)
        call.step.callee === c || error("the calls of a procedure are not in the order of its steps")
        same = _same_operands(call, t.given)
        isempty(same) || (target = Expr(:call, _own(:_with_repetitions), target, same...))
    end
    Fallible(_inlined(Expr(:call, _own(:result_of), :arena, target, arguments...)), _number_of(c, number))
end
_number_of(c::Callee, number) = isempty(sites(c)) ? nothing : number
_number_of(c::Mapped, number) = Expr(:call, _own(:mapped_number), :arena, number, isempty(sites(c.callee)))
# A callee that holds arrays of its own needs the slot's arena for what it makes of them.
@inline @generated called(arena::Arena, f::F, args...) where {F} =
    :(@inline f($(_operand_fields(Tuple{args...})...)))
# What a callee gives, as one type. One that by a branch gives either an array that
# all slots share or one of the slot's own, as `b ? x : y`, gives the slot's own:
# code for a value of two types calls and allocates at run time, which no GPU does.
# Write out both the call and its signature. With 31 inputs, the arena and
# the callee, the splat inside `promote_op` exceeds Julia 1.10's limit of 32.
# At 32 inputs even `map(typeof, args)` allocates a Vector{Any}.
@inline @generated function result_of(arena::Arena, f::F, args...) where {F}
    signature = Tuple{arena,F,args...}
    quote
        value = @inline called(arena, f, $(_operand_fields(Tuple{args...})...))
        isconcretetype(Core.Compiler.return_type(called, $signature)) ? value : _of_one_type(value)
    end
end
# `owned`, entry by entry for what the compiler knows of each: a function that is
# generated for the type of a tuple would be looked up for each of its types.
@inline _of_one_type(x) = owned(x)
@inline _of_one_type(x::Tuple) = map(_of_one_type, x)
@inline _of_one_type(x::NamedTuple{names}) where {names} = NamedTuple{names}(map(_of_one_type, Tuple(x)))
slice_of(::DeviceTarget, array, @nospecialize(T), dimension::Int, position) =
    ndims(T) == 1 ? Expr(:ref, array, position) :
    Fallible(Expr(:call, _own(:read_slice), array, position, Val(dimension)), nothing)
copied(t::DeviceTarget, x, @nospecialize(T)) =
    (code = copy_code(t, x, T); _holds_array(T) ? Fallible(code, nothing) : code)
copied_array(::DeviceTarget, x) = Expr(:call, _own(:own_copy), x)
_code(x) = x
_code(x::Fallible) = x.code
function store!(::DeviceTarget, out, array, @nospecialize(T), dimension::Int, position, value, add::Bool)
    eltype(T) <: Array && throw(ProcedureError("a step replaces one vector of a ", T, ". In the device form the vectors of ",
        "a list stand one after the other, so none can get another length: make a new list in a kernel"))
    push!(out, Expr(:call, _own(add ? :add_slice! : :write_slice!), array, position, value, Val(dimension)))
end
placeholder(::DeviceTarget, @nospecialize(T)) = _placeholder(T)
_can_reserve(@nospecialize(T)) = T <: Union{Bool,Integer,AbstractFloat,Array} ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && all(_can_reserve, fieldtypes(T))
function _placeholder(@nospecialize(T))
    T <: Union{Bool,Integer,AbstractFloat} && return zero(T)
    T <: Array && return Expr(:call, _own(:no_entries), :arena, eltype(T), Val(ndims(T)))
    T <: Tuple && return Expr(:tuple, map(_placeholder, fieldtypes(T))...)
    T <: NamedTuple && return Expr(:tuple, Expr(:parameters,
        (Expr(:kw, n, _placeholder(fieldtype(T, n))) for n in fieldnames(T))...))
    throw(ProcedureError("cannot reserve a value of type ", T))
end

_leave(number) = Expr(:||, _call(:(==), Expr(:call, _own(:status), :arena), 0),
    Expr(:return, number === nothing ? Expr(:call, _own(:status), :arena) : number))
_checked!(out, value) = out
_checked!(out, value::Fallible) = push!(out, _leave(value.number))
# Whether a name needs an array of the slot's own where the value may be shared.
_owns(t::DeviceTarget, destination, @nospecialize(T)) = destination in t.own && _holds_array(T)
function assign!(t::DeviceTarget, out, destination, value, @nospecialize(T))
    if _owns(t, destination, T) && !(value in t.own)
        value = Fallible(Expr(:call, _own(:owned), _code(value)), value isa Fallible ? value.number : nothing)
    end
    _checked!(push!(out, Expr(:(=), destination, _code(value))), value)
end
function assign_all!(t::DeviceTarget, out, destinations, call, types)
    own = Tuple(_owns(t, d, T) for (d, T) in zip(destinations, types))
    code = any(own) ? Expr(:call, _own(:owned_where), Expr(:call, Val, own), _code(call)) : _code(call)
    _checked!(push!(out, Expr(:(=), Expr(:tuple, destinations...), code)), call)
end

enter_loop!(t::DeviceTarget, out) = (name = Symbol("_mark", t.loops[] += 1);
    push!(out, Expr(:(=), name, Expr(:call, _own(:mark), :arena))); name)
function end_pass!(::DeviceTarget, out, entered, kept)
    any(_takes_storage, out) || return
    names = first.(kept)
    release = Expr(:call, _own(:compact), :arena, entered, Expr(:tuple, names...))
    push!(out, isempty(names) ? release : Expr(:(=), Expr(:tuple, names...), release))
end
# Every statement that may take storage is followed by a look at the status.
_takes_storage(x) = x isa Expr && any(_takes_storage, x.args)
_takes_storage(x::GlobalRef) = x === _own(:status)

"""
    device_function(procedure) -> Expr

The procedure as an anonymous Julia function `(callees, arena, results,
inputs) -> number`. `inputs` is a tuple with one entry per input, and `load`
takes each into the `arena`, except one that the procedure writes before it
reads it. `results` holds one destination per output (see `deliver!`), written
only when nothing failed and every result fits. The number is 0, the place of
the failure in `error_sites(procedure)`, or the arena's own negative status for
a step that has no number there, such as a copy that found no storage. Storage
that runs out in a call that has a number there gives that number.

`callees` is the tuple [`device_callees`](@ref) gives. They are ordinary Julia
functions of arrays: their array operations take storage from the arena of
their arguments.
"""
device_function(p::Procedure) = _device_function(p, ())
function _device_function(p::Procedure, sliced, compared = nothing)
    updated = _updated_inputs(p)
    p = isempty(updated) ? p : Procedures.with_body(p, p.body[_first_step(p):end])
    t, own = compared === nothing ? DeviceTarget() : DeviceTarget(compared.given), _own_names(p)
    names = Procedures._identifiers(t, p)
    union!(t.own, (names[n] for n in own))
    calls = _can_repeat(p) ? _direct_occurrences(p) : _Occurrence[]
    all(x -> isempty(_same_operands(x, t.given)), calls) || append!(t.calls, calls)
    w = statements(t, p)
    isempty(t.calls) || error("the device form of `$(p.name)` leaves out $(length(t.calls)) of its calls")
    read = Procedures._live_block(p.body, Set{Symbol}(p.outputs), nothing)
    observed, copied = _observed_inputs(p, own, updated)
    body = Any[Expr(:call, _own(:_takes), :inputs, Val(length(p.inputs)), QuoteNode(p.name)); _sharing_checks(p, updated)]
    isempty(p.variables) || push!(body, Expr(:local, (w.names[v.name] for v in p.variables)...))
    for (k, c) in enumerate(callees(p))
        reads = _form_reads(c)
        reads === nothing || push!(body, Expr(:call, _own(:_check_form), Expr(:ref, :callees, k), reads))
    end
    for (k, n) in enumerate(p.inputs)
        entry = Expr(:call, GlobalRef(Core, :getfield), :inputs, k)
        if haskey(copied, n)
            entry = Expr(:call, _own(:_check_copy), :arena, entry, QuoteNode(n), copied[n]...)
        elseif n in observed && _is_copied(compared, k)
            entry = Expr(:call, _own(:_check_copy), :arena, entry, QuoteNode(n))
        end
        given = n in updated ? Expr(:call, _own(:load_updated), :arena, entry, :results) :
            n in sliced ? Expr(:call, _own(:load_sliced), :arena, entry) :
            Expr(:call, _own(n in own || _is_copied(compared, k) ? :load_own : n in observed ? :load_as_given : :load_input), :arena, entry)
        for j in _loaded_earlier(compared, k)
            before = Expr(:call, GlobalRef(Core, :getfield), :inputs, j)
            given = Expr(:if, Expr(:call, _own(:_is_one_input), before, entry), Expr(:call, _own(:_loaded_before), :arena, w.names[p.inputs[j]], entry), given)
        end
        T = type_of(p, n)
        push!(body, Expr(:(=), w.names[n], n in read || !_can_reserve(T) ? given : _placeholder(T)))
    end
    push!(body, _leave(nothing))
    append!(body, w.body)
    # What is kept in the arena is written last: a result can still be in the
    # place of another one, and `ready_result!` has moved it out of the way.
    ready = [Symbol("_result", k) for k in eachindex(p.outputs)]
    call(f, k, x) = Expr(:call, _own(f), :arena, Expr(:ref, :results, k), x)
    append!(body, (Expr(:(=), ready[k], call(:ready_result!, k, w.names[n])) for (k, n) in enumerate(p.outputs)))
    push!(body, _leave(nothing))
    append!(body, (call(:deliver!, k, x) for (k, x) in enumerate(ready)))
    push!(body, Expr(:call, _own(:_each), _own(:settle!), :arena, :results, Expr(:tuple, ready...)))
    push!(body, Expr(:return, 0))
    pushfirst!(body, Expr(:meta, :inline))
    Expr(:function, Expr(:tuple, :callees, :arena, :results, :inputs), Expr(:block, body...))
end
# Settled when the code is compiled, so a run does not check it.
@inline _takes(::NTuple{N,Any}, ::Val{N}, name) where {N} = nothing
@noinline _takes(inputs::Tuple, ::Val{N}, name) where {N} =
    throw(ArgumentError("procedure `$name` takes $N arguments, not $(length(inputs))"))
# A method that updates an input in place copies it first. `load_updated` makes
# that copy where one is needed: most inputs are the slot's own already. This is
# the place of the first step that is not such a copy.
_first_step(p::Procedure) = something(findfirst(s -> !(s isa Copy && s.destination === s.source && s.source in p.inputs), p.body),
    length(p.body) + 1)
_updated_inputs(p::Procedure) = Set{Symbol}(s.source for s in p.body[1:_first_step(p)-1])
# The names that need an array of the slot's own even where a value is shared by
# all slots: those that a branch joins or a loop threads, since every value of
# such a name has one type, and those written in place.
function _own_names(p::Procedure)
    found = Set{Symbol}()
    walk(steps, facts) = for (s, f) in zip(steps, facts)
        s isa ReplaceSlice && s.in_place && push!(found, s.destination)
        s isa Union{If,Repeat,While,Switch} && union!(found, Procedures.joined(s, f))
        foreach(walk, Procedures.blocks(s), f.inner)
    end
    walk(p.body, Procedures.liveness(p))
    found
end

"""
    Slot(array, slot)

One slot's share of `array`, whose last axis is the slots: an entry of a
vector, a column of a matrix. `deliver!` writes a result there, and
`load` takes an input from it into an arena.
"""
struct Slot{A<:AbstractArray}
    array::A
    slot::Int
end
# A value that is a tuple has an array for each of its parts.
const Several = Union{Tuple,NamedTuple}
@inline deliver!(arena::Arena, s::Slot{<:AbstractVector}, value::Number) = _set!(s.array, value, s.slot)
@inline function deliver!(arena::Arena, s::Slot, value::AbstractArray)
    before = (s.slot - 1) * length(value)
    for i in 1:length(value)
        _set!(s.array, _read(value, i), before + i)
    end
end
@inline deliver!(arena::Arena, s::Several, value::Several) = _each(deliver!, arena, s, value)
# `f(y, entry)` for every entry of a tuple, and `f(arena, a, b)` for the entries
# of two, written out for their number. `map` goes through a `Vector{Any}` from
# 32 entries on, and a method can have more inputs. With a closure it would also
# call itself for a tuple inside, which Julia compiles to a call that allocates.
@generated function _entries(f, y, x::Several)
    made = Expr(:tuple, (:(f(y, getfield(x, $k))) for k in 1:fieldcount(x))...)
    Expr(:block, Expr(:meta, :inline), x <: NamedTuple ? :(NamedTuple{$(fieldnames(x))}($made)) : made)
end
# For each entry of `b`, the entry of `a` that belongs to it: the one of its name in
# two named tuples, and otherwise the one at its place. `nothing` without such.
function _partners(@nospecialize(a), @nospecialize(b))
    fieldcount(a) == fieldcount(b) || return nothing
    a <: NamedTuple && b <: NamedTuple || return collect(1:fieldcount(b))
    found = Any[findfirst(==(n), fieldnames(a)) for n in fieldnames(b)]
    any(isnothing, found) ? nothing : found
end
_no_partners(@nospecialize(a), @nospecialize(b)) = :(throw(DimensionMismatch($(fieldcount(a) == fieldcount(b) ?
    string("tuples with the names ", fieldnames(a), " and ", fieldnames(b), " meet") : "tuples of different lengths meet"))))
@generated function _each(f, arena, a::Several, b::Several)
    partners = _partners(a, b)
    partners === nothing && return _no_partners(a, b)
    Expr(:block, Expr(:meta, :inline), (:(f(arena, getfield(a, $j), getfield(b, $k))) for (k, j) in enumerate(partners))..., nothing)
end
# A result as it is delivered, after a look at whether it has the size of its
# destination.
@inline ready_result!(arena::Arena, destination, value) = (fits_result!(arena, destination, value); _holds_no_array(value))
@inline settle!(arena::Arena, destination, value) = nothing
# Whether a result has the size of its destination. An array that is only
# reserved has no entries yet and leaves the destination as it is.
@inline fits_result!(arena::Arena, destination, value) = nothing
@inline fits_result!(arena::Arena, s::Several, value::Several) = _each(fits_result!, arena, s, value)
@inline fits_result!(arena::Arena, s::Slot{<:AbstractArray{<:Any,M}}, value::AbstractArray{<:Any,N}) where {M,N} =
    _reserved(value) || (M == N + 1 && size(value) == ntuple(d -> size(s.array, d), Val(N))) || fail!(arena, WRONG_SHAPE)
@inline load(arena::Arena, s::Slot{<:AbstractVector}) = _get(s.array, s.slot)
@inline function load(arena::Arena, s::Slot{<:AbstractArray{T,M}}) where {T,M}
    out = allocate(arena, T, ntuple(d -> size(s.array, d), Val(M - 1)))
    before = (s.slot - 1) * length(out)
    for i in 1:length(out)
        _write!(out, _get(s.array, before + i), i)
    end
    out
end
@inline load(arena::Arena, value::Number) = value
@inline load(arena::Arena, f::F) where {F<:Function} = f
@inline load(arena::Arena, values::Several) = _entries(load, arena, values)

"""
    Shared(array)

As an input of [`launch!`](@ref): one array that all slots read.
"""
struct Shared{A<:AbstractArray}
    array::A
    Shared{A}(array::A) where {A<:AbstractArray} = new{A}(array)
end
Shared(array::AbstractArray) = Shared{typeof(array)}(array)
function Shared(lists::HeapLists{<:Number})
    # A range is a record. Expanding it into entries would change its type
    # and lose both endpoints of an empty range.
    flat = lists isa FlatLists || eltype(lists) <: AbstractRange ? lists : FlatLists(lists)
    Shared{typeof(flat)}(flat)
end
Shared(lists::NestedLists) = Shared(FlatLists(lists))
@inline load(arena::Arena, s::Shared) = SharedArray(arena, s.array)
@inline load(arena::Arena, s::Shared{<:FlatLists}) = _shared_list(arena, s.array, 0, length(s.array))
@inline _shared_list(arena::Arena, l::FlatLists, before::Int, n::Int) =
    ArrayList(load(arena, Shared{typeof(l.entries)}(l.entries)), SharedArray(arena, _numbers_alone(l.ends)), before, n)
# A slot's own list is read where it is as well.
@inline load(arena::Arena, s::Slot{<:SlotLists}) =
    _shared_list(arena, s.array.lists, _get(s.array.before, s.slot), _get(s.array.count, s.slot))
# A value with an array of the slot's own for every one that all slots share.
@inline owned(x) = x
@inline owned(x::SharedArray) = copy(x)
@inline owned(x::Several) = _entries((_, y) -> owned(y), nothing, x)
# The same for some results of a call.
@generated owned_where(::Val{which}, x::Several) where {which} = Expr(:block, Expr(:meta, :inline),
    Expr(:tuple, (own ? :(owned(getfield(x, $k))) : :(getfield(x, $k)) for (k, own) in enumerate(which))...))

@inline load_input(arena::Arena, x) = load(arena, _on_slot(x, arena.slot))
@inline load_own(arena::Arena, x) = owned(load_input(arena, x))
# An input that the method updates in place. `results` say whether what is kept
# changes with it (kept.jl).
@inline load_updated(arena::Arena, x, results) = load_own(arena, x)

@inline _on_slot(x::AbstractArray, slot) = Slot(x, slot)
@inline _on_slot(x::Several, slot) = _entries((s, y) -> _on_slot(y, s), slot, x)
@inline _on_slot(x, slot) = x

"""
    run_slot!(f, callees, buffers, shadows, slot, slots, results, inputs) -> number

Run a [`device_function`](@ref) for one slot: an array of `inputs` and
`results` has the slots as its last axis, also inside a tuple; a number and a
[`Shared`](@ref) array are the same for all. This is the body of a kernel over the slots. `buffers` is a tuple of flat
vectors, one per element type, each with room for all slots. `shadows` is a
second such tuple: all zero for a method that takes a derivative inside, and
of vectors without entries for any other. `taken` says how many entries of each
buffer hold what the slot keeps from one run to the next.
"""
@inline function run_slot!(f::F, callees, buffers::B, shadows::B, slot::Int, slots, results, inputs, taken = map(_ -> 0, buffers)) where {F,N,B<:NTuple{N,Any}}
    # Twice the counters: a derivative wants a second set beside the first.
    own = Ref(ntuple(_ -> 0, Val(2 * (N + 1))))
    GC.@preserve own begin
        counters = OwnCounters{false}(Ptr{Int}(pointer_from_objref(own)), N + 1)
        _run_slot!(f, callees, Arena(buffers, counters, slot, slots, shadows), results, inputs, taken)
    end
end
@inline function _run_slot!(f::F, callees, arena, results, inputs, taken = map(_ -> 0, arena.buffers)) where {F}
    _start!(arena, (0, taken...))
    @inline f(callees, arena, _on_slot(results, arena.slot), inputs)
end

@inline _start!(arena, ::Tuple{}, k::Int = 1) = nothing
@inline _start!(arena, counts::Tuple, k::Int = 1) = (_count!(arena, k, first(counts)); _start!(arena, Base.tail(counts), k + 1))

# Where a slot runs, for a function that catches what is thrown there. A failure is also
# written at `failed`. An arena stands for one where the caller reads the counters.
struct Room{B<:Tuple,S}
    buffers::B
    shadows::B
    slot::Int
    slots::S
    failed::Ptr{Int}
end
# As `run_slot!`, in a room: gives the number and the status. The counters are made here,
# in the function that runs the code, and no other one gets their address. So the compiler
# sees that a write into an array leaves them as they are. Elsewhere it reads them again
# after each write, and an array's place with them.
@inline function _run_in!(f::F, callees, room::Room{B}, results, inputs, taken) where {F,N,B<:NTuple{N,Any}}
    own = Ref(ntuple(_ -> 0, Val(2 * (N + 1))))
    GC.@preserve own begin
        counters = OwnCounters{false}(Ptr{Int}(pointer_from_objref(own)), N + 1, room.failed)
        arena = Arena(room.buffers, counters, room.slot, room.slots, room.shadows)
        number = _run_slot!(f, callees, arena, results, inputs, taken)
        (number, status(arena))
    end
end
@inline _run_in!(f::F, callees, arena::Arena, results, inputs, taken) where {F} =
    (number = _run_slot!(f, callees, arena, results, inputs, taken); (number, status(arena)))
# A function of its own: Julia keeps what lives across a `try` in memory, which
# would slow every step of a method inlined there.
@noinline _run_apart!(f::F, callees::C, room, results::R, inputs::I, taken) where {F,C,R,I} =
    _run_in!(f, callees, room, results, inputs, taken)
# On the CPU the code of a callee can throw, also because of an earlier failure:
# an array that found no storage has no entries, and `view(x, 1:3)` of it throws.
# The failure is then what the slot reports.
@inline function _run_caught!(f::F, callees, room, results, inputs, taken) where {F}
    try
        _run_apart!(f, callees, room, results, inputs, taken)
    catch
        _failed_before(room)
    end
end
@inline function _failed_before(room)
    failure = _failure(room)
    failure == 0 && rethrow()
    (failure, failure)
end
@inline _failure(room::Room) = unsafe_load(room.failed)
@inline _failure(arena::Arena) = status(arena)
@inline _no_failure!(room::Room) = unsafe_store!(room.failed, 0)
@inline _no_failure!(::Arena) = nothing
# `run_slot!` with that rule. Gives the status too.
@inline function _run_slot_caught!(f::F, callees, buffers::B, shadows::B, slot::Int, slots, results, inputs, taken = map(_ -> 0, buffers)) where {F,B<:Tuple}
    failed = Ref(0)
    GC.@preserve failed _run_caught!(f, callees, Room(buffers, shadows, slot, slots, Ptr{Int}(pointer_from_objref(failed))), results, inputs, taken)
end
@inline run_slot_caught!(arguments...) = first(_run_slot_caught!(arguments...))

"""
    DeviceMethod

A method ready to run for a number of slots at once, with its storage and, for
derivatives taken inside, the storage of those. [`launch!`](@ref) runs it.
`kept` has the values that stay in that storage from one launch to the next, by
name, each to be passed to `launch!` where an array of all slots could stand.
"""
struct DeviceMethod{F,C<:Tuple,B<:Tuple,K<:NamedTuple,N,L,Q<:Tuple}
    f::F
    callees::C
    buffers::B
    shadows::B
    slots::Int
    kept::K
    # The entries of each buffer that one slot keeps, before all others.
    taken::NTuple{N,Int}
    # What gives the callees Julia's own arrays, or `nothing` where there are none (`OrOnJulias`).
    later::L
    # What is asked of the inputs before a launch (one_array.jl).
    checks::Q
end

# The element types that ordinary code over a procedure's values makes arrays of.
_eltypes(@nospecialize(T)) = T <: Array ? (eltype(T) <: Array ? _eltypes(eltype(T)) : _number_types(eltype(T))) : T <: Number ? Any[T] :
    T <: Union{Tuple,NamedTuple} ? reduce(vcat, map(_eltypes, fieldtypes(T)); init = Any[]) : Any[]
storage_types(p::Procedure) = (unique(Any[reduce(vcat, (_eltypes(v.type) for v in p.variables); init = Any[]); Int; Bool])...,)

"""
    device_callees(procedure; externals = (;)) -> Tuple

What a [`device_function`](@ref) calls, in order: a kernel as its generated
code with its bound data as arrays all slots share, and a function as it is.
"""
function device_callees(p::Procedure; externals::NamedTuple = NamedTuple())
    retry = _can_retry(p)
    _on_julias_first(p, retry) && return map(_first_on_julias, callees_on_julias(p, externals))
    _device_callees((c, calls) -> device_callee(c, externals, calls, retry), p)
end
# A retry starts the item again. A Julia function or an open call may
# keep state, and a write to kept storage may already be visible.
_can_retry(p) = isempty(_updated_inputs(p)) && !any(_may_keep_state, callees(p))
# That a number which one step gives holds an array of the slot, a run finds only after that
# step. Where it cannot start again, the callees get Julia's own arrays from the start.
_on_julias_first(p, retry) = !retry && any(v -> !(v.name in p.inputs) && _may_hold_in_number(v.type), p.variables)
_may_hold_in_number(@nospecialize(T)) = T <: Number ? _of_a_slot(T, :x) !== false :
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) ? any(_may_hold_in_number, fieldtypes(T)) : T <: Array && _of_a_slot(eltype(T), :x) !== false
_may_keep_state(c) = c isa Union{External,FunctionCallee}
_may_keep_state(c::Mapped) = _may_keep_state(c.callee)
# Only a processor with a deferred Julia call can restart the item. Keep the
# individual calls until binding: joining two vector types can hide the type
# of a mapped function argument. The outer by_value still gets the original
# argument_types, which it projects for its own copy decisions.
struct _ProcessorCall
    step::Call
    types::Vector{Any}
    # For each argument the first position with the same value.
    first_use::Tuple
    # Pairs of positions that come from one value but may be two arrays. A
    # pair in neither field has no proof, which does not make it independent.
    uncertain::Vector{Tuple{Int,Int}}
end
# Every call in the order of the blocks, a step that occurs twice as two, and
# which of them call each callee. This does not depend on whether a run may
# start again.
struct _ProcessorCalls
    occurrences::Vector{_ProcessorCall}
    indices::IdDict{Callee,Vector{Int}}
end
# The types of the arguments in each call, for what needs no more of it.
_types_of(calls) = calls
_types_of(calls::Vector{_ProcessorCall}) = [call.types for call in calls]
_calls_of(calls::_ProcessorCalls, c::Callee) = calls.occurrences[calls.indices[c]]
function _processor_calls(p)
    calls = _ProcessorCalls(_ProcessorCall[], IdDict{Callee,Vector{Int}}())
    # With what the moves of the procedure prove of its names (positions.jl).
    _direct_occurrences(p) do _, x
        push!(calls.occurrences, _ProcessorCall(x.step, x.types, x.first_use, x.uncertain))
        push!(get!(() -> Int[], calls.indices, x.step.callee), length(calls.occurrences))
    end
    calls
end
function _processor_callees(p, externals, calls = _processor_calls(p))
    retry = _can_retry(p)
    _on_julias_first(p, retry) && return map(_first_on_julias, callees_on_julias(p, externals))
    _device_callees(p) do c, outer
        given = retry && !(c isa Mapped) ? outer : _calls_of(calls, c)
        device_callee(c, externals, given, retry)
    end
end

# What the callee of a `Mapped` gets in one pass.
function _project_call(call::_ProcessorCall, flags)
    types = Any[!flags[i] ? T : isconcretetype(T) ? Procedures._slice_type(T) : Any for (i, T) in enumerate(call.types)]
    first_use, uncertain = collect(1:length(types)), Tuple{Int,Int}[]
    for i in eachindex(types), j in 1:i-1
        same = call.first_use[i] == call.first_use[j]
        same || (j, i) in call.uncertain || continue
        relation = _slices_relate(call.types[j], flags[j], call.types[i], flags[i])
        if relation === :same && same
            first_use[i] = min(first_use[i], first_use[j])
        elseif relation !== :separate
            push!(uncertain, (j, i))
        end
    end
    _ProcessorCall(call.step, types, Tuple(first_use), uncertain)
end
# Two arguments that are one value outside of the `Mapped`. A slice of an
# `Array` with more dimensions is a new copy each time. An entry of a `Vector`
# is the entry itself, and only a vector that can hold itself has one that is
# the whole. Any other array may do either where it is indexed.
function _slices_relate(S, s::Bool, T, t::Bool)
    copied(A, mapped) = mapped && isconcretetype(A) && A <: Array && ndims(A) > 1
    (copied(S, s) || copied(T, t)) && return :separate
    s || t || return :same
    plain(A, mapped) = !mapped || isconcretetype(A) && A <: Vector
    plain(S, s) && plain(T, t) || return :uncertain
    s && t && return :same
    whole, vector = s ? (T, S) : (S, T)
    typeintersect(whole, eltype(vector)) === Union{} ? :separate : :uncertain
end
function device_callee(c::Mapped, externals, calls::Vector{_ProcessorCall}, retry)
    inner = _ProcessorCall[_project_call(call, c.mapped) for call in calls]
    MappedFunction(device_callee(c.callee, externals, inner, retry), c.mapped)
end

function _device_callees(bind, p::Procedure)
    written = _written_results(p)
    function bound(c)
        calls = Procedures.argument_types(p, c)
        _with_own_results(Procedures.by_value(bind(c, calls), calls), c in written)
    end
    Tuple(bound(c) for c in callees(p))
end
# The callees whose results a step written with `in_place = true` may change. A kernel's
# join of a list can be the list's own entries, so such a step gets a copy.
function _written_results(p::Procedure)
    names, calls = Set{Symbol}(), Tuple{Call,Set{Symbol}}[]
    collect_steps(steps) = for (k, s) in enumerate(steps)
        s isa ReplaceSlice && s.in_place && push!(names, s.destination)
        # `update_in_place` has put the copies that are needed right behind a call.
        s isa Call && push!(calls, (s, Set{Symbol}(c.source for c in Iterators.takewhile(c -> c isa Copy && c.destination === c.source, steps[k+1:end]))))
        foreach(collect_steps, Procedures.blocks(s))
    end
    collect_steps(p.body)
    isempty(names) && return Set{Callee}()
    grown = -1
    while grown != length(names)
        grown = length(names)
        foreach(s -> _add_sources!(names, s), p.body)
    end
    Set{Callee}(s.callee for (s, copied) in calls if any(n -> n in names && !(n in copied), s.outputs))
end
function _add_sources!(names, s)
    s isa Assign && foreach((d, n) -> d in names && push!(names, n), s.destinations, s.sources)
    foreach(b -> foreach(x -> _add_sources!(names, x), b), Procedures.blocks(s))
end
_with_own_results(f, written::Bool) = f
device_callee(c::Callee, externals) = Procedures.callable(c, externals)
# `calls` are the types that it is called with (`argument_types`), and `retry` tells whether the item
# may start again.
device_callee(c::Callee, externals, calls) = device_callee(c, externals)
device_callee(c::Callee, externals, calls, retry) = device_callee(c, externals, _types_of(calls))
device_callee(c::Mapped, externals, calls, retry) = MappedFunction(device_callee(c.callee, externals, _calls_of_a_slice(c, calls), retry), c.mapped)
_calls_of_a_slice(c::Mapped, calls) = [Any[m && isconcretetype(T) ? Procedures._slice_type(T) : T for (m, T) in zip(c.mapped, types)] for types in calls]

# What a callee calls in turn, as far as this module knows it.
within(x) = ()
within(x::MappedFunction) = (x.f,)
_first_within(f, x) = (found = f(x)) !== nothing ? found : _first_within(f, within(x))
function _first_within(f, xs::Several)
    for x in xs
        found = _first_within(f, x)
        found === nothing || return found
    end
    nothing
end
# Why only ordinary Julia runs a callee, or `nothing`; and the error of a method that calls one.
only_in_julia(x) = nothing
function check_compiles(callees::Tuple)
    reason = _first_within(only_in_julia, callees)
    reason === nothing || throw(ProcedureError(reason))
end

# The names of loops are numbered from one, so preparing a method again gives the
# function that is compiled already.
compiled(code) = RuntimeGeneratedFunctions.drop_expr(
    RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, _canonical_locals(code)))

"""
    prepare_device(procedure, slots; storage, keep = (;), externals = (;), derivatives, to = identity) -> DeviceMethod

A procedure ready to run for `slots` items at once with [`launch!`](@ref).
`storage` gives the entries of each element type one slot needs, as
[`storage_needed`](@ref) measures them. An open call takes a function, a
`KernelSpec`, an [`ad_value_and_gradient_kernel`](@ref ReactiveKernels.ad_value_and_gradient_kernel)
or a [`DeviceGradient`](@ref) from `externals`. A method that takes a derivative
gets storage for the derivatives beside that of the values; `derivatives = false`
leaves it out, and such a call is then a failure of its slot. `to` moves an array to the device, such as `CuArray`.

`keep` names values of the procedure that stay on the device from one launch to
the next, each with an example of its size for one slot: `keep = (; q = zeros(3))`.
They have the same size in every slot. Pass `method.kept.q` to `launch!` as the
input `q`, which is then read where it is, as the result `q`, which is then
written only if the method changed it, or as both. [`keep!`](@ref) sets such a
value and [`kept`](@ref) reads it. Pass the same `keep` and `to` to `storage_needed`,
which then leaves these values out of what it measures. It counts on a value that
is both an input and a result to be passed as both: an input that
[`update_in_place`](@ref) writes in place is copied first if its place is not that
of a result too.
"""
function prepare_device(p::Procedure, slots::Integer; storage, keep::NamedTuple = NamedTuple(), externals::NamedTuple = NamedTuple(),
                        derivatives::Union{Bool,Nothing} = nothing, to = identity)
    entries = Dict{Type,Int}(storage)
    types = storage_types(p)
    for T in types
        haskey(entries, T) || throw(ProcedureError("`storage` gives no number of entries for ", T,
            "; procedure `", p.name, "` needs ", join(types, ", ")))
    end
    places, taken = _places(p, types, keep)
    vectors() = map((T, n) -> to(zeros(T, (entries[T] + n) * slots)), types, taken)
    processor = _on_processor(to)
    callees = processor ? _processor_callees(p, externals) : device_callees(p; externals)
    processor || check_compiles(callees)
    buffers, called = vectors(), map(c -> moved(to, c), callees)
    compared = _compared(p, externals, called)
    DeviceMethod(compiled(_device_function(p, (), compared)), called, buffers,
        something(derivatives, any(takes_derivative, callees)) ? vectors() : map(b -> similar(b, 0), buffers), Int(slots), places, taken,
        processor ? OnJuliasLater(p, externals) : nothing, _checks(compared))
end
# Every array a callee holds, moved to the device.
moved(to, x) = x
moved(to, x::AbstractArray) = to(x)
moved(to, x::AbstractRange) = x
moved(to, x::Union{Tuple,NamedTuple}) = map(y -> moved(to, y), x)
moved(to, x::MappedFunction) = MappedFunction(moved(to, x.f), x.mapped)

"""
    storage_needed(procedure, inputs...; keep = (), externals = (;), to = identity) -> Vector{Pair}

The entries of each element type one slot needs for these inputs, by running
the method once on the CPU: `[Float64 => 40, Int => 0, Bool => 0]`. Give
inputs whose loops run at least twice: from the second pass on a loop needs no
more. A slot that takes another branch or has larger arrays can need more. One
that finds no storage reports it as a failure and leaves the other slots alone,
on a GPU as long as no callee throws over an array without entries.
Inputs for which the method fails give no measure: the failure is thrown.
A step can run [more than once](@ref "One run in reused storage"): for more than 1024
entries of a type, for a result in `keep`, and where a kernel needs Julia's own arrays.
`keep` names the inputs and results that the slot keeps, as names or as given to
[`prepare_device`](@ref); what they take is not counted.

Pass the same `to` as to `prepare_device`. Beside a function that can keep state, a
processor gives some kernels Julia's own arrays, and a graphics card runs them in the
slot's storage. The two take different storage, and without `to` it is that of a processor.
"""
storage_needed(p::Procedure, inputs...; keep = (), externals::NamedTuple = NamedTuple(), to = identity) =
    _storage_needed(p, inputs, _on_processor(to) ? _processor_callees(p, externals) : device_callees(p; externals), externals, keep)
function _storage_needed(p, inputs, bound, externals, keep = ())
    compared = _compared(p, externals, bound)
    called = OrOnJulias(bound, p, externals)
    _check_compared(_checks(compared), map(_whole, inputs), 1, called.later)
    storage_used(p, compiled(_device_function(p, (), compared)), called, inputs, _kept_names(p, keep))
end
_kept_names(p::Procedure, keep::NamedTuple) = _kept_names(p, keys(keep))
function _kept_names(p::Procedure, keep)
    foreach(n -> n in p.inputs || n in p.outputs || throw(ProcedureError(
        "procedure `", p.name, "` has no input and no result `", n, "` to keep")), keep)
    Tuple(keep)
end
function storage_used(p::Procedure, f, called, inputs::Tuple, keep::Tuple = ())
    types = storage_types(p)
    seen = Dict{Symbol,Any}(zip(p.inputs, inputs))
    # The size of a value that is only a result shows in a run that keeps nothing.
    issubset(keep, p.inputs) || _run_measured(p, f, called, types, map(_ -> 0, types), buffers -> nothing,
        Tuple(n in keep && !(n in p.inputs) ? Seen(seen, n) : Nowhere() for n in p.outputs), _whole(inputs))
    examples = NamedTuple{keep}(Tuple(seen[n] for n in keep))
    places, taken = _places(p, types, examples)
    place(names, others) = Tuple(n in keep ? places[n] : x for (n, x) in zip(names, others))
    _run_measured(p, f, called, types, taken, buffers -> foreach(k -> _keep_everywhere!(buffers, 1, places[k], examples[k]), keep),
        place(p.outputs, map(_ -> Nowhere(), p.outputs)), place(p.inputs, _whole(inputs)))
end
# One slot's run with as much storage as it asks for, and the entries it took beside
# the `taken` ones, which `fill_kept!` sets.
function _run_measured(p::Procedure, f, called, types::Tuple, taken::Tuple, fill_kept!, results::Tuple, inputs::Tuple)
    entries, n, called = 1024, length(types) + 1, _undecided(called)
    numbers = zeros(Int, _own_numbers(n))
    while true
        buffers() = map((T, k) -> zeros(T, k + entries), types, taken)
        filled = buffers()
        fill_kept!(filled)
        number = GC.@preserve numbers begin
            arena = Arena(filled, OwnCounters{true}(pointer(numbers), n), 1, 1, buffers())
            try first(_run_caught!(f, called, arena, results, inputs, taken)) catch e; e isa KeptChanged ? nothing : rethrow() end
        end
        # Once more with what the slot keeps as it was. The first launch needs room for this
        # run too, so its counts stay.
        number === nothing && continue
        # The status, not the number: a call that found no storage gives its own.
        if numbers[1] != OUT_OF_STORAGE
            number == 0 || _throw_failure(error_sites(p), p.name, number, numbers[1])
            return Pair[T => numbers[2n+k+1] - taken[k] for (k, T) in enumerate(types)]
        end
        entries > 2^30 && throw(ProcedureError("procedure `", p.name, "` finds no storage for these inputs"))
        entries *= 4
        fill!(numbers, 0)
    end
end
# One item's own array as an input, an output nobody reads, and one to look at.
struct Whole{A<:AbstractArray}
    array::A
end
struct Nowhere end
struct Seen
    values::Dict{Symbol,Any}
    name::Symbol
end
@inline _whole(x) = x
@inline _whole(x::AbstractArray) = Whole(x)
# Like a SlotLists input, a nested list is read directly from its packed buffers.
@inline _whole(x::NestedLists) = Shared(x)
@inline _whole(x::Several) = _entries((_, y) -> _whole(y), nothing, x)
@inline _on_slot(x::Union{Whole,Nowhere,Seen}, slot) = x
@inline _load_array(arena, x) = store_all!(allocate(arena, eltype(x), size(x)), x)
@inline load(arena::Arena, w::Whole) = _load_array(arena, w.array)
@inline load(arena::Arena, w::Whole{<:HeapLists{T}}) where {T<:Number} =
    eltype(w.array) <: AbstractRange ? _load_array(arena, w.array) : _stored_list(arena, T, w.array)
# A copy into the arena stands for an Array. When a kernel can tell the
# difference, keep a read-only input such as a view in its original form,
# just as for one array shared by several slots.
_asks_input(c) = false
_asks_input(c::Mapped) = _asks_input(c.callee)
# Positions in the call, or nothing when any input can be observed.
_observed_positions(c) = _asks_input(c) ? nothing : ()
_observed_positions(c::Mapped) = _observed_positions(c.callee)
# The same as long as each literal read of bound data selects what it did at
# preparation. Those that this relies on are added to `reads`.
_positions_as_prepared(c, reads) = _observed_positions(c)
_positions_as_prepared(c::Mapped, reads) = _positions_as_prepared(c.callee, reads)

# A read `x.a` or `x[1]` of bound data of type `T`. Julia infers what it gives when it
# compiles the method, and again once a later definition changes that. So the check is
# a constant in a run, and it runs no getter.
struct _LiteralRead{T,K} end
@inline _read_literally(::_LiteralRead{T,K}, x) where {T,K} = K isa Symbol ? getproperty(x, K) : getindex(x, K)
@inline _as_prepared(read::_LiteralRead{T,K}) where {T,K} =
    Core.Compiler.return_type(_read_literally, Tuple{typeof(read),T}) === fieldtype(T, K)
@inline _as_prepared(::Tuple{}) = true
@inline _as_prepared(reads::Tuple) = _as_prepared(first(reads)) && _as_prepared(Base.tail(reads))

# The literal reads that a callee's code for the arena relies on, or `nothing`. Before the first
# step, a method whose reads have changed since starts again with Julia's own arrays.
_form_reads(c) = nothing
_form_reads(c::Mapped) = _form_reads(c.callee)
@inline _check_form(f, reads) = _as_prepared(reads) ? nothing : _needs_julias("a kernel that is bound to one that asks for the type of an array can call it since a later definition")
@inline _check_form(f::MappedFunction, reads) = _check_form(f.f, reads)

# The inputs that a kernel can see, and those of them that the method copies. For a
# copied one that is seen only if a literal read has changed, those reads are given.
function _observed_inputs(p, own, updated)
    observed, copied = _observed_from(_observed_positions, p, own, updated)
    reads = Any[]
    always = isempty(copied) ? copied : last(_observed_from(c -> _positions_as_prepared(c, reads), p, own, updated))
    observed, Dict{Symbol,Tuple}(n => n in always ? () : (Tuple(unique(reads)),) for n in copied)
end
# A question in a separate call does not constrain a joined input. Follow
# names that can refer to the same array, including parallel assignments and
# loop-carried names. A call may return any one of its arguments.
function _observed_from(seen_by, p, own, updated)
    observed = Set{Symbol}()
    functions = Set(n for n in p.inputs if type_of(p, n) <: Function)
    positions = IdDict{Procedures.Callee,Any}(c => seen_by(c) for c in callees(p))
    isempty(functions) && all(x -> x !== nothing && isempty(x), values(positions)) && return observed, Set{Symbol}()
    sources = _sources(p) do s
        at = positions[s.callee]
        if at === nothing || any(in(functions), s.inputs)
            union!(observed, s.inputs)
        else
            for i in at
                push!(observed, s.inputs[i])
            end
        end
    end
    _follow_sources!(p, observed, sources)
    # Assigning a shared array to an owned name also copies it (assign!).
    # A call can return that same array only if the two names have its type.
    copied = intersect(observed, union(own, updated))
    _follow_sources!(p, copied, sources; same_type = true)
    observed, copied
end
# The names whose array each name can refer to. `at_call` sees every call.
function _sources(at_call, p)
    sources = Dict{Symbol,Vector{Symbol}}()
    function visit(steps)
        for s in steps
            if s isa Call
                at_call(s)
                for n in s.outputs
                    append!(get!(Vector{Symbol}, sources, n), s.inputs)
                end
            elseif s isa Assign
                for (n, src) in zip(s.destinations, s.sources)
                    push!(get!(Vector{Symbol}, sources, n), src)
                end
            end
            foreach(visit, Procedures.blocks(s))
        end
    end
    visit(p.body)
    sources
end
function _follow_sources!(p, names, sources; same_type = false)
    pending = collect(names)
    while !isempty(pending)
        dest = pop!(pending)
        for n in get(sources, dest, ())
            same_type && type_of(p, dest) !== type_of(p, n) && continue
            n in names || (push!(names, n); push!(pending, n))
        end
    end
end
# A loop or branch that joins this name requires a single owned representation.
# Refuse a copy that would change the answer before the first step runs.
@inline _check_copy(arena, x, name, reads) = _as_prepared(reads) ? x : _check_copy(arena, x, name)
@inline _check_copy(arena, x, name) = x
@inline _check_copy(arena, x::Several, name) = (_entries((a, y) -> _check_copy(a, y, name), arena, x); x)
@inline _check_copy(arena::_ProcessorArena, w::Shared, name) =
    w.array isa FlatLists ? w : (_check_copy(arena, Whole(w.array), name); w)
@inline _check_copy(arena, w::Whole, name) = w.array isa Array ? w : throw(ProcedureError(
    "the method needs its own copy of input `", name, "`, which would change the array type a kernel can see"))
@inline _as_given(x) = x
@inline _as_given(x::Several) = map(_as_given, x)
@inline _as_given(w::Whole) = w.array isa Array ? w : Shared{typeof(w.array)}(w.array)
@inline load_as_given(arena, x) = load_input(arena, x)
@inline load_as_given(arena, x::Several) = _entries(load_as_given, arena, x)
@inline function load_as_given(arena, w::Whole)
    # A launch with stacked inputs will need space for its copy of each item.
    !(w.array isa Array) && arena.counters isa OwnCounters{true} && allocate(arena, eltype(w.array), size(w.array))
    load(arena, _as_given(w))
end
@inline deliver!(::Arena, ::Nowhere, value) = nothing
deliver!(::Arena, s::Seen, value) = (s.values[s.name] = _ordinary(value); nothing)
_ordinary(x::Number) = x
_ordinary(x::AbstractArray) = Array(x)
_ordinary(x::ArrayList) = _as_julias(x)
_ordinary(x::Several) = map(_ordinary, x)

"""
    launch!(method::DeviceMethod, numbers, results, inputs) -> numbers

Run a method for every slot. An array of `inputs` has the slots as its last
axis; a number and a [`Shared`](@ref) array are the same for all. `results` holds one array per
output, with the slots as its last axis. A value that is a tuple is a tuple of such arrays, and one
that the method keeps is `method.kept.name`. Named tuples are matched by their
names. `numbers` gets each slot's number: 0,
or where it failed ([`device_function`](@ref)), and a slot that failed writes
no result. On a device, a slot that an error ended has the number -9, which can hide an
earlier failure, such as storage that ran out. On ordinary arrays without a backend, the
error ends the launch, unless the slot had failed before. An array with another number of slots is a `DimensionMismatch`. For arrays of another device, load KernelAbstractions; the call
returns when the device has finished.

    launch!(backend, method, numbers, results, inputs)

The same on a backend of KernelAbstractions that you name, such as `CPU()`,
which runs the slots on the threads of the CPU. The arrays have to belong to it.
Ordinary arrays without a backend run one slot after another. The backend also
comes first for a [`DeviceCut`](@ref).
"""
function launch!(m::DeviceMethod, numbers::Array{Int}, results::Tuple, inputs::Tuple)
    check_slots(m.slots, numbers, results, inputs)
    _check_compared(m.checks, inputs, m.slots, m.later)
    for slot in 1:m.slots
        numbers[slot], _ = _run_slot_caught!(m.f, _or_on_julias(m), m.buffers, m.shadows, slot, _in_turn(m.kept, m.slots), results, inputs, m.taken)
    end
    numbers
end
# What a slot keeps from launch to launch needs a place of its own.
@inline _in_turn(kept::NamedTuple, slots::Int) = slots
@inline _in_turn(::NamedTuple{()}, slots::Int) = InTurn(slots)

# Nothing checks an index inside a slot, so the arrays are checked before.
function check_slots(slots::Int, numbers, results::Tuple, inputs::Tuple)
    _check_slots(slots, (numbers, results, inputs))
    _once_each(results)
    _once_each(inputs)
end
_check_slots(slots::Int, x) = nothing
_check_slots(slots::Int, x::Several) = (_entries(_check_slots, slots, x); nothing)
_check_slots(slots::Int, x::AbstractArray) = size(x, ndims(x)) == slots || throw(DimensionMismatch(
    "a method of $slots slots got an array of the size $(size(x)), whose last axis is not the slots"))

include("positions.jl")
include("kept.jl")
include("mapped.jl")
include("gradient.jl")
include("bound.jl")
include("needs.jl")
include("cut.jl")
include("julias.jl")
include("rule_inputs.jl")
include("one_array.jl")
include("single.jl")

end
