# A cut method for many slots. Its calls are made between the kernels, for all
# slots at once, by whoever supplies them.

"""
    DeviceCut

A cut method ready to run for a number of slots at once. The arrays it needs
again after a call stay in the slots' storage between two entries; `values` has
an array of all slots for every other value, the numbers among them. [`launch!`](@ref) runs it.
"""
struct DeviceCut{M<:DeviceMethod,V<:AbstractVector{Int},B<:AbstractVector{Bool},Q<:Tuple}
    cut::Cut
    method::M
    numbers::V
    waiting::B
    values::Dict{Symbol,Any}
    # What is asked of the inputs before a launch (one_array.jl).
    checks::Q
end

"""
    prepare_device(cut::Cut, slots, supply, inputs...; storage = [], externals = (;), to = identity) -> DeviceCut

A cut method ready to run for `slots` items at once, with its calls made
between the kernels. One item runs first on the CPU, with the arguments
`inputs` and `supply(request...)` for the calls; a cut at several names takes
one function for each, `(; slope = f, scale = g)`. That run measures the storage
one slot needs and the sizes of the arrays the method keeps, which are the
same for every slot. So it has to make each call and to assign each of those
arrays: a slot that assigns one that the run did not fails with the number -3.
`storage` can ask for more.
"""
function prepare_device(c::Cut, slots::Integer, supply, inputs...; storage = Pair{Type,Int}[],
                        externals::NamedTuple = NamedTuple(), to = identity)
    q = c.procedure
    sizes = Dict{Symbol,Tuple}()
    values = Procedures.first_values(c, inputs)
    Procedures.drive!((arguments...) -> _record_sizes!(sizes, q, interpret(q, arguments...; externals)), c, supply, values)
    # The results of the call have the sizes `supply` gave them. A slot has them in full on the first entry, too.
    supplied = reduce(vcat, (call.supplied for call in c.calls))
    foreach(n -> sizes[n] = _sizes(values[n], nothing), supplied)
    # Once more with arrays of their full size on the first entry, as a slot has them.
    entries = Dict{Type,Int}(storage)
    # What no entry reads is not kept.
    run, forgotten = forgetting(c)
    run = _with_kept_apart(run, forgotten, externals)
    r = run.procedure
    # Measure the forms that the method below runs. A card has no other than the arena's.
    bound = _on_processor(to) ? _processor_callees(r, externals) : device_callees(r; externals)
    compared = _compared(r, externals, bound)
    f, called, checks = compiled(_device_function(r, (), compared)), OrOnJulias(bound, r, externals), _checks_of_cut(run, compared)
    _check_compared(checks, _inputs_given(run, map(_whole, inputs)), 1, _on_processor(to) ? called.later : nothing)
    values = Procedures.first_values(c, inputs)
    for (n, size) in sizes
        n in c.inputs || n === c.phase || (values[n] = _zeros(Procedures.type_of(q, n), size))
    end
    # A value for one slot or for `more` of them, without entries where nothing is written to.
    blank(n, more...) = _zeros(Procedures.type_of(q, n), get(sizes, n, nothing), more...)
    # What is only reserved when a slot waits has an array all the same.
    held_as(n, x) = x isa Procedures.Reserved ? blank(n) : x
    # The arrays that are taken and returned stay in the arena.
    stay = Tuple(n for n in q.outputs if n in q.inputs && !(n in forgotten) && !isbitstype(Procedures.type_of(q, n)))
    Procedures.drive!(c, supply, values) do arguments...
        for (T, n) in storage_used(r, f, called, arguments, stay)
            entries[T] = max(n, get(entries, T, 0))
        end
        Tuple(map(held_as, q.outputs, collect(Any, interpret(q, arguments...; externals))))
    end
    array(n) = moved(to, blank(n, Int(slots)))
    method = prepare_device(r, slots; storage = entries, keep = NamedTuple{stay}(map(blank, stay)), externals, to)
    # Whoever makes a call reads its arguments from arrays of all slots.
    asked = reduce(vcat, (call.request for call in c.calls))
    held_in(n) = n in stay ? (n in asked ? Both(method.kept[n], array(n)) : method.kept[n]) :
        n in forgotten && !(n in asked) ? Nowhere() : array(n)
    held = Dict{Symbol,Any}(n => held_in(n) for n in unique([q.outputs; supplied]) if n in stay || !(n in c.results))
    DeviceCut(run, method, to(zeros(Int, slots)), to(fill(false, slots)), held, checks)
end
# The size of a kept value: `()` for a number, and for a tuple one size for each
# part. `before` is the size it had at an earlier entry, or `nothing`. An array
# that is not assigned yet has no entries, and does not count.
_sizes(x::Number, before) = ()
function _sizes(x::AbstractArray, before)
    before === nothing || prod(before) == 0 || before == size(x) || (isempty(x) && return before) ||
        throw(DimensionMismatch(string("in the sizes ", before, " and ", size(x))))
    size(x)
end
_sizes(x::Several, before) = map(_sizes, Tuple(x), before === nothing ? map(_ -> nothing, Tuple(x)) : before)
# Zeros for a value of a type and such a size, for one slot or for `more` of them.
_zeros(::Type{T}, size) where {T<:Number} = zero(T)
_zeros(::Type{T}, size, slots::Int) where {T<:Number} = zeros(T, slots)
_zeros(::Type{A}, size, more...) where {A<:AbstractArray} =
    zeros(eltype(A), (size === nothing ? ntuple(_ -> 0, ndims(A)) : size)..., more...)
_zeros(::Type{T}, size, more...) where {T<:Tuple} = Tuple(_zeros(F, size === nothing ? nothing : size[k], more...)
    for (k, F) in enumerate(fieldtypes(T)))
_zeros(::Type{NamedTuple{names,T}}, size, more...) where {names,T} = NamedTuple{names}(_zeros(T, size, more...))
_can_keep(@nospecialize(T)) = T <: Several ? all(_can_keep, fieldtypes(T)) : T <: Union{Number,AbstractArray}

function _record_sizes!(sizes, q, returned)
    for (n, x) in zip(q.outputs, length(q.outputs) == 1 ? (returned,) : Tuple(returned))
        T = Procedures.type_of(q, n)
        _can_keep(T) || throw(ProcedureError("procedure `", q.name, "` keeps `", n,
            "` between two entries, which is no number, no array and no tuple of them: ", T))
        # What is only reserved has no size.
        x isa Procedures.Reserved && continue
        sizes[n] = try
            _sizes(x, get(sizes, n, nothing))
        catch e
            e isa DimensionMismatch || rethrow()
            throw(ProcedureError("procedure `", q.name, "` keeps `", n, "` between two entries ", e.msg, "; a slot's arrays keep their size"))
        end
    end
    returned
end

"""
    launch!(method::DeviceCut, supply!, numbers, results, inputs) -> numbers

Run a cut method for every slot to its end. Between two kernels
`supply!(supplied, request, waiting)` makes the call for all slots at once: it
reads the arrays of the tuple `request` and writes those of `supplied`, each
with the slots as its last axis. `waiting` says which slots wait for the call;
the others need no result. The arrays are the same ones at every call. A cut
at several names takes one such function for each, `(; slope = f!, scale = g!)`;
between two kernels each is called at most once, and only when a slot waits
for it.

`numbers` gets 0 or the first failure of each slot, as an entry of
`error_sites(method.cut.procedure)`. A slot that failed is not run further, and its
results mean nothing.
"""
launch!(d::DeviceCut, supply!::F, numbers::AbstractVector{Int}, results::Tuple, inputs::Tuple) where {F} =
    _launch_cut!(launch!, d, supply!, numbers, results, inputs)
# `run!` launches a `DeviceMethod`.
function _launch_cut!(run!, d::DeviceCut, supply!::F, numbers::AbstractVector{Int}, results::Tuple, inputs::Tuple) where {F}
    c, q = d.cut, d.cut.procedure
    length(results) == length(c.results) && length(inputs) == length(c.inputs) || throw(ArgumentError(
        "procedure `$(q.name)` has $(length(c.inputs)) inputs and $(length(c.results)) results, not $(length(inputs)) and $(length(results))"))
    check_slots(d.method.slots, numbers, results, inputs)
    m, at = d.method, copy(d.values)
    _check_compared(d.checks, _inputs_given(c, inputs), m.slots, m.later)
    # A result that stays in the arena is written when all slots have finished.
    late = [(x, at[n]) for (n, x) in zip(c.results, results) if haskey(at, n)]
    foreach((x, k) -> _check_room(x, m.slots, k), first.(late), last.(late))
    foreach((n, x) -> get!(at, n, x), c.results, results)
    for (n, x) in zip(c.inputs, inputs)
        # An input the method assigns is kept in a place of its own.
        !haskey(at, n) ? (at[n] = x) : haskey(m.kept, n) ? _keep!(m.buffers, m.slots, m.kept[n], x) : _fill!(at[n], x)
    end
    phase = at[c.phase]
    fill!(phase, 1)
    fill!(numbers, 0)
    taken, given = Tuple(haskey(m.kept, n) ? m.kept[n] : at[n] for n in q.inputs), Tuple(at[n] for n in q.outputs)
    suppliers = Procedures.suppliers_of(c, supply!)
    outside(x) = x isa Both ? x.array : x
    arrays = map(call -> (Tuple(at[n] for n in call.supplied), Tuple(outside(at[n]) for n in call.request)), Tuple(c.calls))
    # The call each phase waits for: none on the first entry and when finished.
    waits_for = (0, c.waits_for..., 0)
    while true
        run!(m, d.numbers, given, taken)
        # A slot that failed idles from here on, and its first number stays.
        numbers .= ifelse.(numbers .== 0, d.numbers, numbers)
        phase .= ifelse.(numbers .== 0, phase, c.finished)
        waited = false
        for (j, (supplied, request)) in enumerate(arrays)
            d.waiting .= getindex.(Ref(waits_for), phase) .== j
            any(d.waiting) || continue
            suppliers[j](supplied, request, d.waiting)
            waited = true
        end
        waited || break
    end
    foreach((x, k) -> _read_kept!(x, m.buffers, m.slots, k), first.(late), last.(late))
    numbers
end
# For the inputs of an entry, those that the caller gives.
_inputs_given(c::Cut, inputs) = Tuple(n in c.inputs ? inputs[findfirst(==(n), c.inputs)] : nothing for n in c.procedure.inputs)
_fill!(to, x) = (to .= x; nothing)
# An input that no entry reads: the method assigns it first.
_fill!(::Nowhere, x) = nothing
_fill!(to, x::Shared) = _fill!(to, x.array)
_fill!(to::Several, x::Several) = _each((_, a, b) -> _fill!(a, b), nothing, to, x)
