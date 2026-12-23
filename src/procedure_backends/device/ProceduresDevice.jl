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
import ..Procedures: ProcedureError, exception, JuliaStatements, MappedFunction, block, assign!, assign_all!, call_of, copied,
    copied_array, copy_code, slice_of, store!, placeholder, enter_loop!, end_pass!, _call

export device_function, device_callees, run_slot!, prepare_device, storage_needed, storage_bound, DeviceMethod, launch!, Shared, DeviceGradient, DeviceCut, keep!, kept, Slot, Arena, ArenaArray, allocate, status, prepare_single, OnArrays, OneSlot

RuntimeGeneratedFunctions.init(@__MODULE__)

include("arena.jl")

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
end
DeviceTarget() = DeviceTarget(k -> Expr(:ref, :callees, k), [:callees, :arena, :results, :inputs],
    (site, number) -> Expr(:return, number), Set{Symbol}(), Ref(0))

_holds_array(@nospecialize(T)) = !isbitstype(T)
# Inlined where it is called: a call that stays a call passes every array through
# the memory of the thread's stack, which on a GPU is device memory.
_inlined(call) = Expr(:macrocall, GlobalRef(Base, Symbol("@inline")), nothing, call)
call_of(t::DeviceTarget, position::Int, c::Callee, arguments, number) =
    Fallible(_inlined(Expr(:call, _own(:called), :arena, t.callee(position), arguments...)), _number_of(c, number))
_number_of(c::Callee, number) = isempty(sites(c)) ? nothing : number
_number_of(c::Mapped, number) = Expr(:call, _own(:mapped_number), :arena, number, isempty(sites(c.callee)))
# A callee that holds arrays of its own needs the slot's arena for what it makes of them.
@inline called(arena::Arena, f::F, arguments...) where {F} = @inline f(arguments...)
slice_of(::DeviceTarget, array, @nospecialize(T), dimension::Int, position) =
    ndims(T) == 1 ? Expr(:ref, array, position) :
    Fallible(Expr(:call, _own(:read_slice), array, position, Val(dimension)), nothing)
copied(t::DeviceTarget, x, @nospecialize(T)) =
    (code = copy_code(t, x, T); _holds_array(T) ? Fallible(code, nothing) : code)
copied_array(::DeviceTarget, x) = Expr(:call, _own(:own_copy), x)
_code(x) = x
_code(x::Fallible) = x.code
store!(::DeviceTarget, out, array, @nospecialize(T), dimension::Int, position, value, add::Bool) =
    push!(out, Expr(:call, _own(add ? :add_slice! : :write_slice!), array, position, value, Val(dimension)))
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
a step that has no number there, such as a copy that found no storage.

`callees` is the tuple [`device_callees`](@ref) gives. They are ordinary Julia
functions of arrays: their array operations take storage from the arena of
their arguments.
"""
function device_function(p::Procedure)
    p = _first_step(p) == 1 ? p : Procedures.with_body(p, p.body[_first_step(p):end])
    t, own = DeviceTarget(), _own_names(p)
    names = Procedures._identifiers(t, p)
    union!(t.own, (names[n] for n in own))
    w = statements(t, p)
    read = Procedures._live_block(p.body, Set{Symbol}(p.outputs), nothing)
    body = Any[Expr(:call, _own(:_takes), :inputs, Val(length(p.inputs)), QuoteNode(p.name))]
    isempty(p.variables) || push!(body, Expr(:local, (w.names[v.name] for v in p.variables)...))
    for (k, n) in enumerate(p.inputs)
        given = Expr(:call, _own(n in own ? :load_own : :load_input), :arena, Expr(:call, GlobalRef(Core, :getfield), :inputs, k))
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
# Every input is the slot's own already, so a method that updates one in place
# needs no copy of it first: the place of the first step that is not such a copy.
_first_step(p::Procedure) = something(findfirst(s -> !(s isa Copy && s.destination === s.source && s.source in p.inputs), p.body),
    length(p.body) + 1)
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
@generated function _each(f, arena, a::Several, b::Several)
    fieldcount(a) == fieldcount(b) || return :(throw(DimensionMismatch("tuples of different lengths meet")))
    Expr(:block, Expr(:meta, :inline), (:(f(arena, getfield(a, $k), getfield(b, $k))) for k in 1:fieldcount(a))..., nothing)
end
# A result as it is delivered, after a look at whether it has the size of its
# destination.
@inline ready_result!(arena::Arena, destination, value) = (fits_result!(arena, destination, value); value)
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
@inline load(arena::Arena, values::Several) = _entries(load, arena, values)

"""
    Shared(array)

As an input of [`launch!`](@ref): one array that all slots read.
"""
struct Shared{A<:AbstractArray}
    array::A
end
@inline load(arena::Arena, s::Shared) = SharedArray(arena, s.array)
# A value with an array of the slot's own for every one that all slots share.
@inline owned(x) = x
@inline owned(x::SharedArray) = copy(x)
@inline owned(x::Several) = _entries((_, y) -> owned(y), nothing, x)
# The same for some results of a call.
@generated owned_where(::Val{which}, x::Several) where {which} = Expr(:block, Expr(:meta, :inline),
    Expr(:tuple, (own ? :(owned(getfield(x, $k))) : :(getfield(x, $k)) for (k, own) in enumerate(which))...))

@inline load_input(arena::Arena, x) = load(arena, _on_slot(x, arena.slot))
@inline load_own(arena::Arena, x) = owned(load_input(arena, x))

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

# On the CPU the code of a callee can throw, also because of an earlier failure:
# an array that found no storage has no entries, and `view(x, 1:3)` of it throws.
# The failure is then what the slot reports.
@inline function _run_caught!(f::F, callees, arena, results, inputs, taken = map(_ -> 0, arena.buffers)) where {F}
    try
        _run_slot!(f, callees, arena, results, inputs, taken)
    catch
        status(arena) == 0 && rethrow()
        status(arena)
    end
end
# `run_slot!` with that rule.
@inline function _run_slot_caught!(f::F, callees, buffers::B, shadows::B, slot::Int, slots, results, inputs, taken = map(_ -> 0, buffers)) where {F,N,B<:NTuple{N,Any}}
    own = Ref(ntuple(_ -> 0, Val(2 * (N + 1))))
    GC.@preserve own begin
        arena = Arena(buffers, OwnCounters{false}(Ptr{Int}(pointer_from_objref(own)), N + 1), slot, slots, shadows)
        number = _run_caught!(f, callees, arena, results, inputs, taken)
        (number, status(arena))
    end
end
@inline run_slot_caught!(arguments...) = first(_run_slot_caught!(arguments...))

"""
    DeviceMethod

A method ready to run for a number of slots at once, with its storage and, for
derivatives taken inside, the storage of those. [`launch!`](@ref) runs it.
`kept` has the values that stay in that storage from one launch to the next, by
name, each to be passed to `launch!` where an array of all slots could stand.
"""
struct DeviceMethod{F,C<:Tuple,B<:Tuple,K<:NamedTuple,N}
    f::F
    callees::C
    buffers::B
    shadows::B
    slots::Int
    kept::K
    # The entries of each buffer that one slot keeps, before all others.
    taken::NTuple{N,Int}
end

# The element types that ordinary code over a procedure's values makes arrays of.
_eltypes(@nospecialize(T)) = T <: Array ? Any[eltype(T)] : T <: Number ? Any[T] :
    T <: Union{Tuple,NamedTuple} ? reduce(vcat, map(_eltypes, fieldtypes(T)); init = Any[]) : Any[]
storage_types(p::Procedure) = (unique(Any[reduce(vcat, (_eltypes(v.type) for v in p.variables); init = Any[]); Int; Bool])...,)

"""
    device_callees(procedure; externals = (;)) -> Tuple

What a [`device_function`](@ref) calls, in order: a kernel as its generated
code with its bound data as arrays all slots share, and a function as it is.
"""
device_callees(p::Procedure; externals::NamedTuple = NamedTuple()) =
    Tuple(device_callee(c, externals) for c in callees(p))
device_callee(c::Callee, externals) = Procedures.callable(c, externals)
device_callee(c::Mapped, externals) = MappedFunction(device_callee(c.callee, externals), c.mapped)

compiled(code) = RuntimeGeneratedFunctions.drop_expr(RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, code))

"""
    prepare_device(procedure, slots; storage, keep = (;), externals = (;), derivatives = false, to = identity) -> DeviceMethod

A procedure ready to run for `slots` items at once with [`launch!`](@ref).
`storage` gives the entries of each element type one slot needs, as
[`storage_needed`](@ref) measures them. An open call takes a function, a
`KernelSpec` or a [`DeviceGradient`](@ref) from `externals`, which needs
`derivatives = true`: storage for the derivatives beside that of the values.
`to` moves an array to the device, such as `CuArray`.

`keep` names values of the procedure that stay on the device from one launch to
the next, each with an example for one slot: `keep = (; q = zeros(3))`. They
have the same size in every slot. Pass `method.kept.q` to `launch!` as the input
`q`, which is then read where it is, as the result `q`, which is then written
only if the method changed it, or as both. [`keep!`](@ref) sets such a value and
[`kept`](@ref) reads it. Pass the same names as `keep` to `storage_needed`,
which then leaves them out of what it measures.
"""
function prepare_device(p::Procedure, slots::Integer; storage, keep::NamedTuple = NamedTuple(), externals::NamedTuple = NamedTuple(),
                        derivatives::Bool = false, to = identity)
    entries = Dict{Type,Int}(storage)
    types = storage_types(p)
    for T in types
        haskey(entries, T) || throw(ProcedureError("`storage` gives no number of entries for ", T,
            "; procedure `", p.name, "` needs ", join(types, ", ")))
    end
    places, taken = _places(p, types, keep)
    vectors() = map((T, n) -> to(zeros(T, (entries[T] + n) * slots)), types, taken)
    buffers = vectors()
    DeviceMethod(compiled(device_function(p)), map(c -> moved(to, c), device_callees(p; externals)), buffers,
        derivatives ? vectors() : map(b -> similar(b, 0), buffers), Int(slots), places, taken)
end
# Every array a callee holds, moved to the device.
moved(to, x) = x
moved(to, x::AbstractArray) = to(x)
moved(to, x::AbstractRange) = x
moved(to, x::Union{Tuple,NamedTuple}) = map(y -> moved(to, y), x)
moved(to, x::MappedFunction) = MappedFunction(moved(to, x.f), x.mapped)

"""
    storage_needed(procedure, inputs...; keep = (), externals = (;)) -> Vector{Pair}

The entries of each element type one slot needs for these inputs, by running
the method once on the CPU: `[Float64 => 40, Int => 0, Bool => 0]`. Give
inputs whose loops run at least twice: from the second pass on a loop needs no
more. A slot that takes another branch or has larger arrays can need more. One
that finds no storage reports it as a failure and leaves the other slots alone,
on a GPU as long as no callee throws over an array without entries.
Inputs for which the method fails give no measure: the failure is thrown.
`keep` names inputs that the slot keeps (see [`prepare_device`](@ref)); what
they take is not counted.
"""
storage_needed(p::Procedure, inputs...; keep = (), externals::NamedTuple = NamedTuple()) =
    storage_used(p, compiled(device_function(p)), device_callees(p; externals), inputs, Tuple(keep))
function storage_used(p::Procedure, f, called::Tuple, inputs::Tuple, keep::Tuple = ())
    types, entries = storage_types(p), 1024
    examples = NamedTuple{keep}(Tuple(inputs[_input_position(p, n)] for n in keep))
    places, taken = _places(p, types, examples)
    place(names, others) = Tuple(n in keep ? places[n] : x for (n, x) in zip(names, others))
    while true
        n = length(types) + 1
        numbers = zeros(Int, _own_numbers(n))
        buffers() = map((T, k) -> zeros(T, k + entries), types, taken)
        filled = buffers()
        foreach(k -> _keep_everywhere!(filled, 1, places[k], examples[k]), keep)
        number = GC.@preserve numbers begin
            arena = Arena(filled, OwnCounters{true}(pointer(numbers), n), 1, 1, buffers())
            _run_caught!(f, called, arena, place(p.outputs, map(_ -> Nowhere(), p.outputs)), place(p.inputs, _whole(inputs)), taken)
        end
        # The status, not the number: a call that found no storage gives its own.
        if numbers[1] != OUT_OF_STORAGE
            number == 0 || _throw_failure(error_sites(p), p.name, number)
            return Pair[T => numbers[2n+k+1] - taken[k] for (k, T) in enumerate(types)]
        end
        entries > 2^30 && throw(ProcedureError("procedure `", p.name, "` finds no storage for these inputs"))
        entries *= 4
    end
end
_input_position(p::Procedure, name::Symbol) = something(findfirst(==(name), p.inputs), 0) > 0 ? findfirst(==(name), p.inputs) :
    throw(ProcedureError("procedure `", p.name, "` has no input `", name, "` to keep"))
# One item's own array as an input, and an output nobody reads.
struct Whole{A<:AbstractArray}
    array::A
end
struct Nowhere end
@inline _whole(x) = x
@inline _whole(x::AbstractArray) = Whole(x)
@inline _whole(x::Several) = _entries((_, y) -> _whole(y), nothing, x)
@inline _on_slot(x::Union{Whole,Nowhere}, slot) = x
@inline load(arena::Arena, w::Whole) = store_all!(allocate(arena, eltype(w.array), size(w.array)), w.array)
@inline deliver!(::Arena, ::Nowhere, value) = nothing

"""
    launch!(method::DeviceMethod, numbers, results, inputs) -> numbers

Run a method for every slot. An array of `inputs` has the slots as its last
axis; a number and a [`Shared`](@ref) array are the same for all. `results` holds one array per
output, with the slots as its last axis. A value that is a tuple is a tuple of such arrays, and one
that the method keeps is `method.kept.name`. `numbers` gets each slot's number: 0,
or where it failed ([`device_function`](@ref)), and a slot that failed writes
no result. An array with another number of slots is a `DimensionMismatch`. For arrays of another device, load KernelAbstractions; the call
returns when the device has finished.

    launch!(backend, method, numbers, results, inputs)

The same on a backend of KernelAbstractions that you name, such as `CPU()`,
which runs the slots on the threads of Julia. The arrays have to belong to it.
Ordinary arrays without a backend run one slot after another. The backend also
comes first for a [`DeviceCut`](@ref).
"""
function launch!(m::DeviceMethod, numbers::Array{Int}, results::Tuple, inputs::Tuple)
    check_slots(m.slots, numbers, results, inputs)
    for slot in 1:m.slots
        numbers[slot], _ = _run_slot_caught!(m.f, m.callees, m.buffers, m.shadows, slot, m.slots, results, inputs, m.taken)
    end
    numbers
end

# Nothing checks an index inside a slot, so the arrays are checked before.
function check_slots(slots::Int, numbers, results::Tuple, inputs::Tuple)
    _check_slots(slots, numbers)
    _check_slots(slots, results)
    _check_slots(slots, inputs)
    _once_each(results)
    _once_each(inputs)
end
@inline foreach_of(f, x::Tuple...) = (map(f, x...); nothing)
_check_slots(slots::Int, x) = nothing
_check_slots(slots::Int, x::Several) = (_entries((n, y) -> _check_slots(n, y), slots, x); nothing)
_check_slots(slots::Int, x::AbstractArray) = size(x, ndims(x)) == slots || throw(DimensionMismatch(
    "a method of $slots slots got an array of the size $(size(x)), whose last axis is not the slots"))

include("kept.jl")
include("mapped.jl")
include("gradient.jl")
include("bound.jl")
include("needs.jl")
include("cut.jl")
include("single.jl")

end
