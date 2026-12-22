# A cut method for many slots. Its calls are made between the kernels, for all
# slots at once, by whoever supplies them.

"""
    DeviceCut

A cut method ready to run for a number of slots at once, with an array for
every value it keeps between two entries. [`launch!`](@ref) runs it.
"""
struct DeviceCut{M<:DeviceMethod,V<:AbstractVector{Int},B<:AbstractVector{Bool}}
    cut::Cut
    method::M
    numbers::V
    waiting::B
    values::Dict{Symbol,Any}
end

"""
    prepare_device(cut::Cut, slots, supply, inputs...; storage = [], externals = (;), to = identity) -> DeviceCut

A cut method ready to run for `slots` items at once, with its calls made
between the kernels. One item runs first on the CPU, with the arguments
`inputs` and `supply(request...)` for the calls. That run measures the storage
one slot needs and the sizes of the arrays the method keeps, which are the
same for every slot. `storage` can ask for more.
"""
function prepare_device(c::Cut, slots::Integer, supply, inputs...; storage = Pair{Type,Int}[],
                        externals::NamedTuple = NamedTuple(), to = identity)
    q = c.procedure
    sizes = Dict{Symbol,Tuple}()
    values = Procedures.first_values(c, inputs)
    Procedures.drive!((arguments...) -> _record_sizes!(sizes, q, interpret(q, arguments...; externals)), c, supply, values)
    # Once more with arrays of their full size on the first entry, as a slot has them.
    entries = Dict{Type,Int}(storage)
    f, called = compiled(device_function(q)), device_callees(q; externals)
    values = Procedures.first_values(c, inputs)
    for (n, size) in sizes
        n in c.inputs || size === () || (values[n] = zeros(eltype(Procedures.type_of(q, n)), size))
    end
    # The size of a value for one slot, and none for an array nothing is written to.
    size_of(n) = get(sizes, n, ntuple(_ -> 0, ndims(Procedures.type_of(q, n))))
    blank(n, more...) = (T = Procedures.type_of(q, n); zeros(T <: AbstractArray ? eltype(T) : T, size_of(n)..., more...))
    # What is only reserved when a slot waits has an array all the same.
    held_as(n, x) = !(x isa Procedures.Reserved) ? x : ndims(Procedures.type_of(q, n)) == 0 ? blank(n)[] : blank(n)
    Procedures.drive!(c, supply, values) do arguments...
        for (T, n) in storage_used(q, f, called, arguments)
            entries[T] = max(n, get(entries, T, 0))
        end
        Tuple(map(held_as, q.outputs, collect(Any, interpret(q, arguments...; externals))))
    end
    array(n) = to(blank(n, Int(slots)))
    # The results of the call have the sizes `supply` gave them.
    foreach(n -> sizes[n] = _size(values[n]), c.supplied)
    held = Dict{Symbol,Any}(n => array(n) for n in unique([q.outputs; c.supplied]) if !(n in c.results))
    DeviceCut(c, prepare_device(q, slots; storage = entries, externals, to), to(zeros(Int, slots)), to(fill(false, slots)), held)
end
_size(x) = x isa AbstractArray ? size(x) : ()
function _record_sizes!(sizes, q, returned)
    for (n, x) in zip(q.outputs, length(q.outputs) == 1 ? (returned,) : Tuple(returned))
        Procedures.type_of(q, n) <: Union{Number,AbstractArray} || throw(ProcedureError("procedure `", q.name,
            "` keeps `", n, "` between two entries, which is neither a number nor an array"))
        # An array that is not assigned yet has no entries, and one that is only reserved no size.
        x isa Procedures.Reserved && continue
        now, before = _size(x), get(sizes, n, nothing)
        x isa AbstractArray && isempty(x) && before !== nothing && continue
        before === nothing || prod(before) == 0 || before == now || throw(ProcedureError("procedure `", q.name,
            "` keeps `", n, "` between two entries in the sizes ", before, " and ", now, "; a slot's arrays keep their size"))
        sizes[n] = now
    end
    returned
end

"""
    launch!(method::DeviceCut, supply!, numbers, results, inputs) -> numbers

Run a cut method for every slot to its end. Between two kernels
`supply!(supplied, request, waiting)` makes the call for all slots at once: it
reads the arrays of the tuple `request` and writes those of `supplied`, each
with the slots as its last axis. `waiting` says which slots wait for the call;
the others need no result. The arrays are the same ones at every call.

`numbers` gets 0 or the first failure of each slot, as an entry of
`error_sites(cut.procedure)`. A slot that failed is not run further, and its
results mean nothing.
"""
function launch!(d::DeviceCut, supply!::F, numbers::AbstractVector{Int}, results::Tuple, inputs::Tuple) where {F}
    c, q = d.cut, d.cut.procedure
    length(results) == length(c.results) && length(inputs) == length(c.inputs) || throw(ArgumentError(
        "procedure `$(q.name)` has $(length(c.inputs)) inputs and $(length(c.results)) results, not $(length(inputs)) and $(length(results))"))
    check_slots(d.method.slots, numbers, results, inputs)
    at = merge(d.values, Dict{Symbol,Any}(zip(c.results, results)))
    for (n, x) in zip(c.inputs, inputs)
        # An input the method assigns is kept in an array of its own.
        haskey(at, n) ? (at[n] .= _everywhere(x)) : (at[n] = x)
    end
    phase = at[c.phase]
    fill!(phase, 1)
    fill!(numbers, 0)
    taken, given = Tuple(at[n] for n in q.inputs), Tuple(at[n] for n in q.outputs)
    supplied, request = Tuple(at[n] for n in c.supplied), Tuple(at[n] for n in c.request)
    while true
        launch!(d.method, d.numbers, given, taken)
        # A slot that failed idles from here on, and its first number stays.
        numbers .= ifelse.(numbers .== 0, d.numbers, numbers)
        phase .= ifelse.(numbers .== 0, phase, c.finished)
        d.waiting .= phase .!= c.finished
        any(d.waiting) || return numbers
        supply!(supplied, request, d.waiting)
    end
end
_everywhere(x) = x
_everywhere(x::Shared) = x.array
