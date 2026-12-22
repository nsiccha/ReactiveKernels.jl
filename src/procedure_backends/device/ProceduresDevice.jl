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
import ..Procedures: JuliaStatements, block, assign!, assign_all!, call_of, copied, slice_of, store!,
    placeholder, enter_loop!, end_pass!, _call

export Arena, ArenaArray, allocate, status, device_function, run_slot!, Slot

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
    Fallible(_inlined(Expr(:call, t.callee(position), arguments...)), isempty(sites(c)) ? nothing : number)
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

`callees` is the tuple `callables(procedure)` gives. They are ordinary Julia
functions of arrays: their array operations take storage from the arena of
their arguments.
"""
function device_function(p::Procedure)
    w = statements(DeviceTarget(), p)
    locals = [w.names[v.name] for v in p.variables if !(v.name in p.inputs)]
    body = Any[w.body...]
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
@inline deliver!(s::Slot{<:AbstractVector}, value::Number) = (@inbounds s.array[s.slot] = value; nothing)
@inline function deliver!(s::Slot, value::ArenaArray{T,N}) where {T,N}
    size(value) == ntuple(d -> size(s.array, d), Val(N)) || return fail!(value.arena, WRONG_SHAPE)
    before = (s.slot - 1) * length(value)
    for i in 1:length(value)
        @inbounds s.array[before+i] = value[i]
    end
end
@inline load(arena::Arena, s::Slot{<:AbstractVector}) = @inbounds s.array[s.slot]
@inline function load(arena::Arena, s::Slot{<:AbstractArray{T,M}}) where {T,M}
    out = allocate(arena, T, ntuple(d -> size(s.array, d), Val(M - 1)))
    before = (s.slot - 1) * length(out)
    for i in 1:length(out)
        out[i] = @inbounds s.array[before+i]
    end
    out
end
@inline load(arena::Arena, value::Number) = value

@inline _on_slot(x::AbstractArray, slot) = Slot(x, slot)
@inline _on_slot(x, slot) = x

"""
    run_slot!(f, callees, buffers, counters, slot, slots, results, inputs)

Run a [`device_function`](@ref) for one slot: an array of `inputs` and
`results` has the slots as its last axis, and a number is the same for all.
This is the body of a kernel over the slots.
"""
@inline function run_slot!(f::F, callees, buffers, counters, slot::Int, slots::Int, results, inputs) where {F}
    _run_slot!(f, callees, Arena(buffers, counters, slot, slots), slot, results, inputs)
end
@inline function run_slot!(f::F, callees, buffers::NTuple{N,Any}, ::Nothing, slot::Int, slots::Int, results, inputs) where {F,N}
    own = Ref(ntuple(_ -> 0, Val(N + 1)))
    GC.@preserve own begin
        counters = OwnCounters(Ptr{Int}(pointer_from_objref(own)))
        _run_slot!(f, callees, Arena(buffers, counters, slot, slots), slot, results, inputs)
    end
end
@inline function _run_slot!(f::F, callees, arena, slot, results, inputs) where {F}
    for k in 1:length(arena.buffers)+1
        _count!(arena, k, 0)
    end
    arguments = map(x -> load(arena, _on_slot(x, slot)), inputs)
    status(arena) == 0 || return status(arena)
    @inline f(callees, arena, map(x -> _on_slot(x, slot), results), arguments...)
end

end
