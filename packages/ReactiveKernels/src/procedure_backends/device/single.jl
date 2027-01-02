# A method for one item, as ordinary code calls it: the device form with one
# slot, whose results are the method's own arrays and whose failures are thrown.

"""
    SingleMethod

A procedure that runs for one item in storage it keeps, made by
[`prepare_single`](@ref). Called with the procedure's inputs it returns the
output, or a named tuple of several.
"""
struct SingleMethod{F,C<:Tuple,B<:Tuple,R<:NamedTuple,I,P,Q<:Tuple}
    f::F
    callees::C
    buffers::B
    shadows::B
    results::R
    sites::Vector{ErrorSite}
    name::Symbol
    later::OnJuliasLater
    status_inputs::Type{I}
    by_status::P
    # What is asked of the inputs before a run (one_array.jl).
    checks::Q
end
function Base.show(io::IO, m::SingleMethod)
    print(io, "SingleMethod(", m.name, ")")
    copied = unique(reduce(vcat, map(_copied_for, m.callees); init = String[]))
    isempty(copied) || print(io, ", which copies the arrays for `", join(copied, "`, `"), "`")
    _show_whys(io, _whys(m.callees, m.later))
end

"""
    prepare_single(procedure; externals = (;)) -> SingleMethod

A procedure ready to run for one item. After the first call it allocates
nothing until a size changes: every array it makes is in storage it keeps. A
call that needs more storage gets it and runs again from its inputs, so one
preparation serves every size, and a result of another size gets a new array.
A step can then run [more than once](@ref "One run in reused storage").
What an open call takes from `externals` must depend on its arguments alone. A
function there that is only for an `Array` gets copies, as with [`OnArrays`](@ref).
That is a function of arrays, a `KernelSpec`, a [`DeviceGradient`](@ref), or
[`OnArrays`](@ref) for code that wants an `Array`.

An array in the result belongs to the method, and the next call writes over
it: copy what must survive. Give each thread a method of its own, and one of its
own to every function in `externals` that keeps storage. An array
input is copied in. For a dense numeric array used only by `ReadSlice`, the
method can copy just the slices it reads. [`Shared`](@ref) leaves a large input
where it is, which must then not be an array the method returned.

A kernel that puts its arrays into something for an `Array`, such as a
`Vector{Vector{Float64}}`, or asks whether they are one, as `x isa Vector`, gets Julia's
own arrays, and allocates them. The first such call finds a container, also in a function
that the kernel calls, and from then on all callees get them. So do those of a method for
many items on a processor. A method for one item that does this says so, and why, when it
is shown.

A failure is thrown as the procedure's ordinary Julia throws it. An index
out of range inside a callee is an `ArgumentError`, and arrays that do not fit
together a `DimensionMismatch`.
"""
function prepare_single(p::Procedure; externals::NamedTuple = NamedTuple())
    types = storage_types(p)
    # Enough for loops in loops to wait with what they give back (`_waits`).
    entries = _loops(p.body) ? 4 * WAITS_FOR : 256
    buffers = map(T -> zeros(T, entries), types)
    in_slot = _processor_callees(p, externals)
    derivatives = any(takes_derivative, in_slot)
    results = NamedTuple{Tuple(p.output_names)}(Tuple(own_result(p, type_of(p, n)) for n in p.outputs))
    shadows = map(b -> derivatives ? zero(b) : similar(b, 0), buffers)
    arena = Arena(buffers, OwnCounters{false}(Ptr{Int}(C_NULL), length(buffers) + 1), 1, OneSlot(), shadows)
    called = map((c, f) -> _with_own_arrays(_with_copies(c, f, typeof(arena))), Tuple(callees(p)), in_slot)
    sliced = _slice_sources(p)
    compared = _compared(p, externals, called; sliced)
    f = compiled(_device_function(p, sliced, compared))
    # That path asks nothing of the inputs before its run.
    on_status = isempty(_checks(compared)) ? _status_callees(p, called) : nothing
    inputs = on_status === nothing ? Union{} : Tuple{map(n -> type_of(p, n), p.inputs)...}
    direct = if on_status !== nothing
        calls = _reuse_operands(p, on_status)
        rows = calls === on_status ? nothing : _read_only_rows(p, sliced)
        empty = _empty_repeat(p)
        (; empty, calls, rows, accumulate = _row_accumulator(p, rows, empty))
    end
    SingleMethod(f, called, buffers, shadows, results, error_sites(p), p.name, OnJuliasLater(p, externals), inputs, direct, _checks(compared))
end

_loops(steps) = any(s -> s isa Union{Repeat,While} || any(_loops, blocks(s)), steps)

# Entering a catch and passing the arena across it costs as much as several
# short vector operations. The steps below check storage and indices before
# continuing. A callee must also use only operations that report failure in
# the arena, including when a temporary got no storage. A successful call
# alone says nothing about a later one. `_on_status` gives the form of a callee
# for that path, and `nothing` for one that needs the handler.
_on_status(f) = nothing
function _status_callees(p, called)
    plain(T) = isconcretetype(T) && T <: Union{Int,Bool,Float32,Float64,Array{Float32},Array{Float64}}
    eligible(s) = s isa Union{ReadSlice,Assign,Copy} ||
        s isa Repeat && all(eligible, s.body) ||
        s isa Call && all(n -> type_of(p, n) <: Array && ndims(type_of(p, n)) > 0, s.inputs)
    all(v -> plain(v.type), p.variables) && all(eligible, p.body) || return nothing
    found = map(_on_status, called)
    any(isnothing, found) ? nothing : found
end

# If the whole procedure is a counted loop, zero passes can leave its sole
# result at an input. Copy once, straight into the result. The source can
# itself be the previous result, including under another array header.
function _empty_repeat(p)
    length(p.body) == length(p.outputs) == 1 || return nothing
    loop, output = only(p.body), only(p.outputs)
    loop isa Repeat && loop.first === 1 && !loop.at_least_once && loop.next === nothing || return nothing
    output in p.inputs && type_of(p, output) <: Array || return nothing
    Val((findfirst(==(loop.count), p.inputs), findfirst(==(output), p.inputs)))
end
@inline _pass_through!(::Nothing, result, inputs) = false
@inline function _pass_through!(::Val{positions}, result, inputs) where {positions}
    iszero(inputs[positions[1]]) || return false
    source = inputs[positions[2]]
    size(result.value) == size(source) || (result.value = similar(source))
    copyto!(result.value, source)
    true
end

# The slot copies each writable input separately, even when two inputs
# overlap. ReadSlice and Copy make fresh arrays. If every call also makes
# a fresh array and no Assign shares one, the old value of a destination
# is private. All uses of a callee must agree on which argument that is.
_one_broadcast(f) = false
struct IntoOperand{I,F}
    kernel::F
end
function _reuse_operands(p, called)
    isempty(called) && return called
    all(_one_broadcast, called) || return called
    positions = IdDict{Callee,Int}()
    function eligible(s)
        s isa Repeat && return all(eligible, s.body)
        s isa Call || return s isa Union{ReadSlice,Copy}
        length(s.outputs) == 1 || return false
        out = only(s.outputs)
        i = findfirst(==(out), s.inputs)
        i === nothing && return false
        all(n -> type_of(p, n) === type_of(p, out), s.inputs) || return false
        get!(positions, s.callee, i) == i
    end
    all(eligible, p.body) || return called
    map((k, c) -> IntoOperand{positions[c],typeof(k)}(k), called, Tuple(callees(p)))
end

# ReadSlice makes its own copy. If nothing else sees the source, it can stay
# where it is even when it overlaps a previous result: delivery follows the
# last read. A write, a whole-array use or a returned input rules this out.
function _slice_sources(p::Procedure)
    sources = Set{Symbol}()
    other = Set{Symbol}(p.outputs)
    function visit(steps)
        for s in steps
            if s isa ReadSlice
                push!(sources, s.array)
                push!(other, s.index)
            else
                union!(other, reads(s))
            end
            union!(other, writes(s))
            foreach(visit, blocks(s))
        end
    end
    visit(p.body)
    setdiff!(sources, other)
end
@inline load_sliced(arena, x) = load_input(arena, x)
@inline load_sliced(arena, w::Whole{<:Array{T}}) where {T<:Number} =
    isbitstype(T) ? SharedArray(arena, w.array) : load_input(arena, w)

# With only private broadcast destinations, a row that is never itself a
# destination or result can stay in a read-only input. Keep at most one
# such input so the slot has just two possible sets of argument types.
function _read_only_rows(p, sliced)
    candidates = filter(n -> n in sliced && type_of(p, n) <: Matrix, p.inputs)
    length(candidates) == 1 || return nothing
    source = only(candidates)
    rows, other = Set{Symbol}(), Set(p.outputs)
    function visit(s)
        if s isa ReadSlice && s.array === source
            s.dimension == 1 || return false
            push!(rows, s.destination)
        else
            union!(other, writes(s))
        end
        s isa Repeat ? all(visit, s.body) : true
    end
    all(visit, p.body) && isdisjoint(rows, other) || return nothing
    Val(findfirst(==(source), p.inputs))
end
struct ReadOnlyRows{A}
    source::A
end
@inline load_sliced(arena, r::ReadOnlyRows) = ReadOnlyRows(SharedArray(arena, r.source))
Base.size(r::ReadOnlyRows, d::Int) = size(r.source, d)
@inline read_slice(r::ReadOnlyRows, k::Int, ::Val{1}) =
    SharedArray(r.source.arena, view(r.source.array, k, :))

# One checked broadcast updates the sole result after each row read. With
# a simple traversal we can check every index and shape before writing it.
# Other loops must finish in private storage: a later step can still fail.
_row_accumulator(p, rows, empty) = nothing
function _row_accumulator(p, ::Val{A}, ::Val{positions}) where {A,positions}
    loop, output = only(p.body), only(p.outputs)
    loop.until === nothing && length(loop.body) == 2 || return nothing
    row, update = loop.body
    row isa ReadSlice && row.array === p.inputs[A] && row.index === loop.index && row.origin == 1 || return nothing
    update isa Call && only(update.outputs) === output || return nothing
    Tuple(update.inputs) in ((row.destination, output), (output, row.destination)) || return nothing
    Val((A, positions...))
end

# The first pass reads the input. Each subsequent pass reads the result
# of the preceding one. Both vectors have the same type.
struct RunningResult{V}
    source::V
    dest::V
end
@inline load_own(::Arena, r::RunningResult) = r
@inline _broadcast_args(arena, args, index, out) = args
@inline _broadcast_args(arena, args, index, out::RunningResult) =
    Base.setindex(args, SharedArray(arena, out.source), index)

@inline _run_repeat(m, inputs, ::Nothing) = _run_checked(m, inputs, m.by_status.rows)
@inline function _run_repeat(m, inputs, ::Val{positions}) where {positions}
    a, n, x = inputs[positions[1]], inputs[positions[2]], inputs[positions[3]]
    r = first(m.results).value
    if 0 < n <= size(a, 1) && size(a, 2) == length(x) == length(r) &&
            !_shares_storage(r, x) && !_shares_storage(r, a)
        work = Base.setindex(inputs, RunningResult(x, r), positions[3])
        return _run_checked(m, work, m.by_status.rows, true)
    end
    _run_checked(m, inputs, m.by_status.rows)
end

@inline _run_checked(m, inputs, ::Nothing) = _run_single(m, inputs, Val(true))
@inline function _run_checked(m, inputs, ::Val{I}, in_result = false) where {I}
    a = inputs[I]
    # Packing can help vectorization when a row is hot. Estimate the
    # other entries fetched with it, at most one 64-byte line per column.
    # Direct accumulation frees one vector of scratch, so packing tends
    # to help for another row's worth of entries near the 32 KiB cutoff.
    bytes = sizeof(eltype(a))
    extra = min(size(a, 1), 64 ÷ bytes) - 1
    width, cache = size(a, 2), (32 * 1024) ÷ bytes
    if in_result ? (extra - 1) * width >= cache : extra * width > cache
        return _run_single(m, Base.setindex(inputs, ReadOnlyRows(a), I), Val(true))
    end
    _run_single(m, inputs, Val(true))
end

# An open call whose function takes the declared arrays of numbers only as `Array`s: as if
# it had been given as `OnArrays`. The other callees stay in the arena, of the type `A`.
_with_copies(c, f, A) = f
# The function in a callee that copies some of its arguments first.
_function_in(f) = f
_with_copies(c::Mapped, f::MappedFunction, A) = MappedFunction(_with_copies(c.callee, f.f, A), f.mapped)
function _with_copies(c::External, f, ::Type{A}) where {A}
    of_numbers(T) = T <: Array{<:Number} && isconcretetype(T)
    in_arena = map(T -> of_numbers(T) ? ArenaArray{eltype(T),ndims(T),A} : T, c.inputs)
    own = _function_in(f)
    hasmethod(own, Tuple{c.inputs...}) && !hasmethod(own, Tuple{in_arena...}) || return f
    OnArrays(f, (of_numbers(T) ? T(undef, ntuple(_ -> 0, ndims(T))) : nothing for T in c.inputs)...)
end

# A result the method keeps: the array it filled last, or a plain value.
mutable struct OwnResult{T}
    value::T
end
own_result(p, ::Type{Array{T,N}}) where {T,N} = OwnResult(Array{T,N}(undef, ntuple(_ -> 0, Val(N))))
own_result(p, ::Type{T}) where {T} = isbitstype(T) ? OwnResult{T}(_nothing_yet(T)) :
    T <: Tuple && isconcretetype(T) ? map(F -> own_result(p, F), fieldtypes(T)) :
    T <: NamedTuple && isconcretetype(T) ? NamedTuple{fieldnames(T)}(map(F -> own_result(p, F), fieldtypes(T))) :
    throw(ProcedureError("a result of type ", T, " of procedure `", p.name, "` is neither an `Array`, nor plain data, nor a tuple of them"))
_nothing_yet(::Type{T}) where {T} = T <: Number ? zero(T) : T <: NamedTuple ? T(map(_nothing_yet, fieldtypes(T))) :
    T <: Tuple ? map(_nothing_yet, fieldtypes(T)) : throw(ProcedureError("cannot keep a result of type ", T))
@inline _on_slot(x::OwnResult, slot) = x
@inline deliver!(::Arena, r::OwnResult, value) = _keep!(r, value)
@inline deliver!(::Arena, ::OwnResult, ::RunningResult) = nothing
@inline _keep!(r::OwnResult, value) = (r.value = _as_julias(value); nothing)
@inline function _keep!(r::OwnResult{Array{T,N}}, value::AbstractArray{T,N}) where {T,N}
    size(value) == size(r.value) || (r.value = Array{T,N}(undef, size(value)))
    _fill_result!(_read, r.value, value)
end
@inline function _fill_result!(read::F, into, value) where {F}
    @simd ivdep for i in 1:length(into)
        @inbounds into[i] = read(value, i)
    end
end
# The vectors of a list are kept as well, each until its length changes.
@inline function _keep!(r::OwnResult{Vector{Vector{T}}}, value::ArrayList) where {T<:Number}
    into, n = r.value, length(value)
    length(into) == n || resize!(into, n)
    for k in 1:n
        row = _read(value, k)
        isassigned(into, k) && length(into[k]) == length(row) || (into[k] = Vector{T}(undef, length(row)))
        kept = into[k]
        for i in 1:length(row)
            @inbounds kept[i] = _read(row, i)
        end
    end
end
@inline _result(results::NamedTuple{<:Any,<:Tuple{Any}}) = _value(first(results))
@inline _result(results::NamedTuple) = _value(results)
@inline _value(r::OwnResult) = r.value
@inline _value(r::Several) = _entries((_, y) -> _value(y), nothing, r)

# Keep a function given as an input concrete, too. Julia can specialize on
# the tuple even where it would take a vararg entry as just Function.
@inline function (m::SingleMethod)(inputs::Vararg{Any,N}) where {N}
    # A previous call with other input types can have selected Julia's arrays.
    # Decide before making the counters so they never have to cross a call
    # to the fallback on the path that uses only status.
    if inputs isa m.status_inputs && (@atomic m.later.callees) === nothing
        _pass_through!(m.by_status.empty, first(m.results), inputs) && return _result(m.results)
        return _run_repeat(m, inputs, m.by_status.accumulate)
    end
    _run_single(m, inputs, Val(false))
end
function _run_single(m::SingleMethod, inputs::I, by_status::Val) where {I<:Tuple}
    _check_compared(m.checks, _whole(inputs), 1, m.later)
    while true
        failed = Ref(0)
        number, state = GC.@preserve failed _run_whole!(m, Room(m.buffers, m.shadows, 1, OneSlot(), Ptr{Int}(pointer_from_objref(failed))), _whole(inputs), by_status)
        if state == OUT_OF_STORAGE
            _grow!(m)
        elseif number == 0
            return _result(m.results)
        else
            _throw_failure(m.sites, m.name, number, state)
        end
    end
end
@inline _run_whole!(m, room, inputs, ::Val{true}) = _run_in!(m.f, m.by_status.calls, room, values(m.results), inputs, map(_ -> 0, m.buffers))
@inline _run_whole!(m, room, inputs, ::Val{false}) = _run_or_on_julias!(m.f, m.callees, m.later, room, values(m.results), inputs, map(_ -> 0, m.buffers))
@noinline function _grow!(m::SingleMethod)
    n = 4 * length(first(m.buffers))
    n > 2^32 && throw(ProcedureError("procedure `", m.name, "` finds no storage for these inputs"))
    foreach(b -> resize!(b, n), m.buffers)
    foreach(b -> isempty(b) || fill!(resize!(b, n), zero(eltype(b))), m.shadows)
end
# `state` is the arena's own status. A call that has a number says only that it failed,
# and the arena knows what went wrong in it.
@noinline function _throw_failure(sites::Vector{ErrorSite}, name::Symbol, number::Int, state::Int)
    number > 0 && (state == 0 || sites[number].kind !== :failure) && throw(exception(sites[number]))
    why, place = number > 0 ? (state, string(" in procedure `", name, "`: ", sites[number].message)) : (number, string(" in a call of procedure `", name, "`"))
    why in (WRONG_SHAPE, RESULT_SIZES) && throw(DimensionMismatch(string("arrays of different sizes meet", place)))
    throw(ArgumentError(string(why == OUT_OF_RANGE ? "an index is out of range" :
        why == UNORDERED ? "a quantile of entries of which one is NaN is undefined" : "a reduction of no entries has no value", place)))
end

"""
    OnArrays(f, examples...)

As an open call of a [`prepare_single`](@ref) method: a function that wants its
arrays as `Array`s, such as a gradient another package prepared. Each array
argument is copied into an `Array` kept for it, and each array of the result
into the method's storage. `examples` has one value per argument, for the types
of the arrays to keep. Every method prepared with it keeps arrays of its own.
They are the same at every call: `f` has to copy what it remembers of them, and
what it writes into them reaches no other step.
"""
struct OnArrays{F,K<:Tuple}
    f::F
    kept::K
    OnArrays(f, examples...) = (kept = map(x -> x isa AbstractArray ? OwnResult(_own_arrays(x)) : nothing, examples);
        new{typeof(f),typeof(kept)}(f, kept))
end
_own_arrays(x::AbstractArray) = Array(x)
_own_arrays(x::AbstractArray{<:AbstractArray}) = map(_own_arrays, Array(x))
_with_own_arrays(c) = c
on_julias(c::OnArrays) = _with_own_arrays(c)
_with_own_arrays(c::OnArrays) = OnArrays(c.f, map(x -> x isa OwnResult ? x.value : x, c.kept)...)
_with_own_arrays(c::MappedFunction) = MappedFunction(_with_own_arrays(c.f), c.mapped)
# A shared array is given as it is, so a function that writes into it gets a copy.
function Procedures.by_value(c::OnArrays, calls)
    f = Procedures.by_value(c.f, calls)
    f === c.f ? c : OnArrays(f, map(x -> x isa OwnResult ? x.value : x, c.kept)...)
end
_copied_for(c) = String[]
_copied_for(c::OnArrays) = String[string(_name_of(_function_in(c.f)))]
_copied_for(c::MappedFunction) = _copied_for(c.f)
@inline called(arena::Arena, c::OnArrays, arguments::Vararg{Any,N}) where {N} =
    _stored_in(arena, c.f(map(_as_array, c.kept, arguments)...))
# One array for the arguments that are one: as the steps prove, or for a pair in `G` if they have one place.
struct _RepeatedArrays{I,G,C<:OnArrays}
    copies::C
end
@inline _with_repetitions(c::OnArrays, ::Val{I}, ::Val{P} = Val(()), ::Val{G} = Val(())) where {I,P,G} = _RepeatedArrays{I,(P...,G...),typeof(c)}(c)
@inline @generated function called(arena::Arena, c::_RepeatedArrays{I,G}, arguments...) where {I,G}
    names = [Symbol("_given", i) for i in eachindex(I)]
    given = (:($(names[i]) = $(_converted(names, (), i, G, :(_as_array(c.copies.kept[$i], arguments[$i]))))) for i in eachindex(I) if I[i] == i)
    :($(given...); _stored_in(arena, c.copies.f($((names[i] for i in I)...))))
end
@inline _as_array(::Nothing, x) = x
@inline _as_array(kept::OwnResult, x) = (_keep!(kept, x); kept.value)
@inline _as_array(::OwnResult, x::SharedArray{T,N,<:Array}) where {T,N} = x.array
@inline _stored_in(arena, x) = x
# An array of something else, such as matrices, stays on the heap.
@inline _stored_in(arena, x::AbstractArray{T}) where {T} = _holds(arena, T) ? store_all!(allocate(arena, T, size(x)), x) : x
@inline _stored_in(arena, x::AbstractVector{<:AbstractVector{T}}) where {T<:Number} = _holds(arena, T) ? _stored_list(arena, T, x) : x
@inline _stored_in(arena, x::Several) = _entries(_stored_in, arena, x)
