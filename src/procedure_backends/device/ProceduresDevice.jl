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
import ..Procedures: ProcedureError, exception, JuliaStatements, block, assign!, assign_all!, call_of, copied, slice_of, store!,
    placeholder, enter_loop!, end_pass!, _call

export device_function, device_callees, run_slot!, prepare_device, storage_needed, DeviceMethod, launch!, Shared, DeviceGradient, DeviceCut, Slot, Arena, ArenaArray, allocate, status, prepare_single, OnArrays, OneSlot

RuntimeGeneratedFunctions.init(@__MODULE__)

include("arena.jl")

_own(name::Symbol) = GlobalRef(@__MODULE__, name)

# An expression that may take storage or fail in the arena, and the number to
# report then: the call's, or `nothing` for the arena's own status.
struct Fallible
    code::Any
    number::Union{Int,Nothing}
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
end
DeviceTarget() = DeviceTarget(k -> Expr(:ref, :callees, k), [:callees, :arena, :results],
    (site, number) -> Expr(:return, number))

_holds_array(@nospecialize(T)) = !isbitstype(T)
# Inlined where it is called: a call that stays a call passes every array through
# the memory of the thread's stack, which on a GPU is device memory.
_inlined(call) = Expr(:macrocall, GlobalRef(Base, Symbol("@inline")), nothing, call)
call_of(t::DeviceTarget, position::Int, c::Callee, arguments, number) =
    Fallible(_inlined(Expr(:call, _own(:called), :arena, t.callee(position), arguments...)), isempty(sites(c)) ? nothing : number)
# A callee that holds arrays of its own needs the slot's arena for what it makes of them.
@inline called(arena::Arena, f::F, arguments...) where {F} = @inline f(arguments...)
slice_of(::DeviceTarget, array, @nospecialize(T), dimension::Int, position) =
    ndims(T) == 1 ? Expr(:ref, array, position) :
    Fallible(Expr(:call, _own(:read_slice), array, position, Val(dimension)), nothing)
function copied(t::DeviceTarget, x, @nospecialize(T))
    code = invoke(copied, Tuple{JuliaStatements,Any,Any}, t, x, T)
    _holds_array(T) ? Fallible(code, nothing) : code
end
_code(x) = x
_code(x::Fallible) = x.code
store!(::DeviceTarget, out, array, @nospecialize(T), dimension::Int, position, value) =
    push!(out, Expr(:call, _own(:write_slice!), array, position, value, Val(dimension)))
placeholder(::DeviceTarget, @nospecialize(T)) = _placeholder(T)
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
assign!(::DeviceTarget, out, destination, value, @nospecialize(T)) =
    _checked!(push!(out, Expr(:(=), destination, _code(value))), value)
assign_all!(::DeviceTarget, out, destinations, call, types) =
    _checked!(push!(out, Expr(:(=), Expr(:tuple, destinations...), _code(call))), call)

enter_loop!(t::DeviceTarget, out) = (name = gensym(:mark);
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
inputs...) -> number`. Every array input is an [`ArenaArray`](@ref) of
`arena`, and `results` holds one destination per output (see
[`deliver!`](@ref)), written only when nothing failed. The number is 0, the
place of the failure in `error_sites(procedure)`, or the arena's own negative
status for a step that has no number there, such as a copy that found no
storage.

`callees` is the tuple [`device_callees`](@ref) gives. They are ordinary Julia
functions of arrays: their array operations take storage from the arena of
their arguments.
"""
function device_function(p::Procedure)
    w = statements(DeviceTarget(), p)
    locals = [w.names[v.name] for v in p.variables if !(v.name in p.inputs)]
    body = Any[w.body...]
    assigned = reduce(union!, (Procedures.assigned_in(s) for s in p.body); init = Set{Symbol}())
    for n in Iterators.reverse(p.inputs)
        n in assigned && pushfirst!(body, Expr(:(=), w.names[n], Expr(:call, _own(:owned), w.names[n])), _leave(nothing))
    end
    isempty(locals) || pushfirst!(body, Expr(:local, locals...))
    append!(body, (Expr(:call, _own(:deliver!), Expr(:ref, :results, k), w.names[n]) for (k, n) in enumerate(p.outputs)))
    push!(body, Expr(:return, Expr(:call, _own(:status), :arena)))
    pushfirst!(body, Expr(:meta, :inline))
    Expr(:function, Expr(:tuple, :callees, :arena, :results, (w.names[n] for n in p.inputs)...), Expr(:block, body...))
end

"""
    Slot(array, slot)

One slot's share of `array`, whose last axis is the slots: an entry of a
vector, a column of a matrix. [`deliver!`](@ref) writes a result there, and
`load` takes an input from it into an arena.
"""
struct Slot{A<:AbstractArray}
    array::A
    slot::Int
end
@inline deliver!(s::Slot{<:AbstractVector}, value::Number) = _set!(s.array, value, s.slot)
@inline function deliver!(s::Slot, value::DeviceArray{T,N}) where {T,N}
    size(value) == ntuple(d -> size(s.array, d), Val(N)) || return fail!(value.arena, WRONG_SHAPE)
    before = (s.slot - 1) * length(value)
    for i in 1:length(value)
        _set!(s.array, _read(value, i), before + i)
    end
end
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

"""
    Shared(array)

As an input of [`launch!`](@ref): one array that all slots read.
"""
struct Shared{A<:AbstractArray}
    array::A
end
@inline load(arena::Arena, s::Shared) = SharedArray(arena, s.array)
# A name the method assigns again needs an array of the slot's own.
@inline owned(x) = x
@inline owned(x::SharedArray) = copy(x)

@inline _on_slot(x::AbstractArray, slot) = Slot(x, slot)
@inline _on_slot(x, slot) = x

"""
    run_slot!(f, callees, buffers, shadows, slot, slots, results, inputs) -> number

Run a [`device_function`](@ref) for one slot: an array of `inputs` and
`results` has the slots as its last axis; a number and a [`Shared`](@ref) array
are the same for all. This is the body of a kernel over the slots. `buffers` is a tuple of flat
vectors, one per element type, each with room for all slots. `shadows` is a
second such tuple: all zero for a method that takes a derivative inside, and
of vectors without entries for any other.
"""
@inline function run_slot!(f::F, callees, buffers::B, shadows::B, slot::Int, slots, results, inputs) where {F,N,B<:NTuple{N,Any}}
    # Twice the counters: a derivative wants a second set beside the first.
    own = Ref(ntuple(_ -> 0, Val(2 * (N + 1))))
    GC.@preserve own begin
        counters = OwnCounters{false}(Ptr{Int}(pointer_from_objref(own)), N + 1)
        _run_slot!(f, callees, Arena(buffers, counters, slot, slots, shadows), results, inputs)
    end
end
@inline function _run_slot!(f::F, callees, arena, results, inputs) where {F}
    for k in 1:length(arena.buffers)+1
        _count!(arena, k, 0)
    end
    arguments = map(x -> load(arena, _on_slot(x, arena.slot)), inputs)
    status(arena) == 0 || return status(arena)
    @inline f(callees, arena, map(x -> _on_slot(x, arena.slot), results), arguments...)
end

"""
    DeviceMethod

A method ready to run for a number of slots at once, with its storage and, for
derivatives taken inside, the storage of those. [`launch!`](@ref) runs it.
"""
struct DeviceMethod{F,C<:Tuple,B<:Tuple}
    f::F
    callees::C
    buffers::B
    shadows::B
    slots::Int
end
DeviceMethod(f, callees::Tuple, buffers::Tuple, slots::Int) =
    DeviceMethod(f, callees, buffers, map(_nothing_in, buffers), slots)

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

compiled(code) = RuntimeGeneratedFunctions.drop_expr(RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, code))

"""
    prepare_device(procedure, slots; storage, externals = (;), derivatives = false, to = identity) -> DeviceMethod

A procedure ready to run for `slots` items at once with [`launch!`](@ref).
`storage` gives the entries of each element type one slot needs, as
[`storage_needed`](@ref) measures them. An open call takes a function, a
`KernelSpec` or a [`DeviceGradient`](@ref) from `externals`, which needs
`derivatives = true`: storage for the derivatives beside that of the values.
`to` moves an array to the device, such as `CuArray`.
"""
function prepare_device(p::Procedure, slots::Integer; storage, externals::NamedTuple = NamedTuple(),
                        derivatives::Bool = false, to = identity)
    entries = Dict{Type,Int}(storage)
    types = storage_types(p)
    for T in types
        haskey(entries, T) || throw(ProcedureError("`storage` gives no number of entries for ", T,
            "; procedure `", p.name, "` needs ", join(types, ", ")))
    end
    vectors() = map(T -> to(zeros(T, entries[T] * slots)), types)
    buffers = vectors()
    DeviceMethod(compiled(device_function(p)), map(c -> moved(to, c), device_callees(p; externals)), buffers,
        derivatives ? vectors() : map(b -> similar(b, 0), buffers), Int(slots))
end
# Every array a callee holds, moved to the device.
moved(to, x) = x
moved(to, x::AbstractArray) = to(x)
moved(to, x::AbstractRange) = x
moved(to, x::Union{Tuple,NamedTuple}) = map(y -> moved(to, y), x)

"""
    storage_needed(procedure, inputs...; externals = (;)) -> Vector{Pair}

The entries of each element type one slot needs for these inputs, by running
the method once on the CPU: `[Float64 => 40, Int => 0, Bool => 0]`. Give
inputs whose loops run at least twice: from the second pass on a loop needs no
more. A slot that takes another branch or has larger arrays can need more. One
that finds no storage reports it as a failure and leaves the other slots alone.
"""
storage_needed(p::Procedure, inputs...; externals::NamedTuple = NamedTuple()) =
    storage_used(p, compiled(device_function(p)), device_callees(p; externals), inputs)
function storage_used(p::Procedure, f, called::Tuple, inputs::Tuple)
    types, entries = storage_types(p), 1024
    while true
        n = length(types) + 1
        numbers = zeros(Int, _own_numbers(n))
        buffers() = map(T -> zeros(T, entries), types)
        GC.@preserve numbers begin
            arena = Arena(buffers(), OwnCounters{true}(pointer(numbers), n), 1, 1, buffers())
            _run_slot!(f, called, arena, map(_ -> Nowhere(), p.outputs), map(x -> x isa AbstractArray ? Whole(x) : x, inputs))
        end
        # The status, not the number: a call that found no storage gives its own.
        numbers[1] == OUT_OF_STORAGE || return Pair[T => numbers[2n+k+1] for (k, T) in enumerate(types)]
        entries > 2^30 && throw(ProcedureError("procedure `", p.name, "` finds no storage for these inputs"))
        entries *= 4
    end
end
# One item's own array as an input, and an output nobody reads.
struct Whole{A<:AbstractArray}
    array::A
end
struct Nowhere end
@inline _on_slot(x::Union{Whole,Nowhere}, slot) = x
@inline load(arena::Arena, w::Whole) = store_all!(allocate(arena, eltype(w.array), size(w.array)), w.array)
@inline deliver!(::Nowhere, value) = nothing

"""
    launch!(method::DeviceMethod, numbers, results, inputs) -> numbers

Run a method for every slot. An array of `inputs` has the slots as its last
axis; a number and a [`Shared`](@ref) array are the same for all. `results` holds one array per
output, with the slots as its last axis. `numbers` gets each slot's number: 0,
or where it failed ([`device_function`](@ref)), and a slot that failed writes
no result. For arrays of another device, load KernelAbstractions; the call
returns when the device has finished.
"""
function launch!(m::DeviceMethod, numbers::Array{Int}, results::Tuple, inputs::Tuple)
    for slot in 1:m.slots
        numbers[slot] = run_slot!(m.f, m.callees, m.buffers, m.shadows, slot, m.slots, results, inputs)
    end
    numbers
end

include("gradient.jl")
include("cut.jl")
include("single.jl")

end
