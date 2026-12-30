# Which arrays a procedure writes in place, and the copies that make that safe.
#
# A procedure replaces an array by its own updated value:
# `a = a with a[i] = v`. As a copy each write costs the size of the array, so
# a loop that fills `a` is quadratic. Writing in place gives the same values
# when no other name that is read later holds the storage written.
#
# An array written in place is copied wherever a step that may hand out
# borrowed storage assigns it, so it starts out as the only holder of its
# storage. From there only a step that reads the array can lend that storage
# on: a call's output may be the array itself, a view of it or a record holding
# it, and an assignment's destination is the array. A loan matters only when
# the array is written while the loan is out and the borrower is read
# afterwards. The pass follows the loans through the procedure and finds those
# reads. Where a copy at the borrower's assignment separates the two, the
# borrower is copied once, there. Where it cannot, because its type holds
# storage a copy does not reach, the array keeps its copy per write, and
# `slice_copies` says why. An assignment `b = a` costs nothing by itself, so its
# copy has to cost no more than those of the writes: it is made where the array
# is written about as often as the assignment runs (`_written_as_often`).

# The position of a step: its index in the body, then alternately the index of
# a nested block and of a step in it.
const Site = Vector{Int}
# `[site; k]` for a site inside `site`, without the `vcat` SparseArrays extends.
_within(site::Site, k::Int) = push!(copy(site), k)

struct _Loan
    array::Symbol
    site::Site
    output::Symbol
    # A copy of `output` after the step at `site` ends the loan; else why not.
    kept::Union{Nothing,String}
end

# Where a step is: its site, and those of the innermost loop and of the innermost
# arm of a branch around it, empty without one.
struct _Place
    site::Site
    loop::Site
    arm::Site
end
_inside(site::Site, outer::Site) = length(site) >= length(outer) && all(k -> site[k] == outer[k], eachindex(outer))
# Whether some write runs at each pass of the loops around the assignment at `place`:
# it is in those loops, and in one more or in no branch that the assignment is not in.
_written_as_often(place::_Place, writes::Vector{_Place}) = any(writes) do w
    _inside(w.site, place.loop) && (length(w.loop) > length(place.loop) || _inside(place.site, w.arm))
end
# The places of the writes `a[i] = v` of each array and of the assignments `b = a`.
struct _Places
    writes::Dict{Symbol,Vector{_Place}}
    assignments::Dict{Site,_Place}
end
function _Places(p::Procedure)
    places = _Places(Dict{Symbol,Vector{_Place}}(), Dict{Site,_Place}())
    function walk(block::Block, path::Site, loop::Site, arm::Site)
        for (i, s) in enumerate(block)
            site = _within(path, i)
            if s isa ReplaceSlice
                s.destination === s.array && push!(get!(Vector{_Place}, places.writes, s.array), _Place(site, loop, arm))
            elseif s isa Assign
                places.assignments[site] = _Place(site, loop, arm)
            end
            for (k, b) in enumerate(blocks(s))
                inner = _within(site, k)
                s isa Union{If,Switch} ? walk(b, inner, loop, inner) : walk(b, inner, site, arm)
            end
        end
    end
    walk(p.body, Int[], Int[], Int[])
    places
end
_written_as_often(places::_Places, site::Site, array::Symbol) =
    _written_as_often(places.assignments[site], get(Vector{_Place}, places.writes, array))

struct _Sharing
    procedure::Procedure
    places::_Places
    in_place::Set{Symbol}
    loans::Vector{_Loan}
    index::Dict{Site,Vector{Int}}
    copied::Dict{Site,Set{Symbol}}
    barred::Dict{Symbol,String}
end
_Sharing(p::Procedure, places, in_place) =
    _Sharing(p, places, in_place, _Loan[], Dict{Site,Vector{Int}}(), Dict{Site,Set{Symbol}}(), Dict{Symbol,String}())

# The loans each name may hold, and whether the storage lent has been written
# since, so that the holder's value is gone.
const _Held = Dict{Tuple{Symbol,Int},Bool}

_holds_storage(x::_Sharing, name) = !isbitstype(type_of(x.procedure, name))
# A slice of an array of bits values is read and replaced through new storage.
_fresh_slices(x::_Sharing, array) = isbitstype(eltype(type_of(x.procedure, array)))
_updates_in_place(x::_Sharing, s::Step) = false
_updates_in_place(x::_Sharing, s::ReplaceSlice) = s.destination === s.array && s.array in x.in_place

# For each name a step assigns, the names whose storage its value may share.
_none(name) = [name => Symbol[]]
_shared(x::_Sharing, s::Call) = [o => s.inputs for o in s.outputs]
_shared(x::_Sharing, s::Assign) = [d => Symbol[source] for (d, source) in zip(s.destinations, s.sources)]
_shared(x::_Sharing, s::Union{Copy,Literal,Reserve,Positive}) = _none(s.destination)
_shared(x::_Sharing, s::ReadSlice) =
    _fresh_slices(x, s.array) ? _none(s.destination) : [s.destination => Symbol[s.array]]
_shared(x::_Sharing, s::ReplaceSlice) =
    _fresh_slices(x, s.array) ? _none(s.destination) : [s.destination => Symbol[s.array, s.value]]
_shared(x::_Sharing, s::Step) = Pair{Symbol,Vector{Symbol}}[]
# A step whose results are new storage whatever it read.
function _fresh(x::_Sharing, s::Step)
    for (_, arrays) in _shared(x, s)
        isempty(arrays) || return false
    end
    true
end
_fresh(x::_Sharing, s::Call) = false

function _why_kept(x::_Sharing, site, s::Step, array, output)
    T = type_of(x.procedure, output)
    if _copies(T)
        s isa Assign && !_written_as_often(x.places, site, array) || return nothing
        return string("`", output, "` is another name for it (`", _step_label(s),
            "`), is read after a write, and is assigned more often than the array is written")
    end
    string("`", output, "`, which `", _step_label(s), "` assigns, may share its storage, is read after a write, ",
        "and a copy of a ", T, " does not separate them")
end

function _loan!(x::_Sharing, array, site, s::Step, output)
    known = get!(Vector{Int}, x.index, site)
    for l in known
        x.loans[l].array === array && x.loans[l].output === output && return l
    end
    push!(x.loans, _Loan(array, site, output, _why_kept(x, site, s, array, output)))
    push!(known, length(x.loans))
    last(known)
end

# The borrower's value is needed after its storage was written.
function _recall!(x::_Sharing, l)
    loan = x.loans[l]
    if loan.kept === nothing
        push!(get!(Set{Symbol}, x.copied, loan.site), loan.output)
    else
        get!(x.barred, loan.array, loan.kept)
    end
end
function _read!(x::_Sharing, held, name)
    for ((holder, l), written) in held
        holder === name && written && _recall!(x, l)
    end
end

# A loan that `output` takes over from a value it is computed from. Where that
# value cannot be copied, as a view cannot, a copy of `output` ends the loan.
function _passed_on!(x::_Sharing, l, site, s::Step, output)
    loan = x.loans[l]
    loan.kept === nothing || _why_kept(x, site, s, loan.array, output) !== nothing ? l : _loan!(x, loan.array, site, s, output)
end

# The loans `output` may hold after the step at `site` computes it from `inputs`.
function _lent(x::_Sharing, held, site, s::Step, inputs, output)
    _holds_storage(x, output) || return Int[]
    lent = [_passed_on!(x, l, site, s, output) for (holder, l) in keys(held) if holder in inputs]
    for n in inputs
        n in x.in_place && push!(lent, _loan!(x, n, site, s, output))
    end
    lent
end
function _assign!(x::_Sharing, held, outputs, lent)
    filter!(held) do ((holder, l), written)
        # An array written in place takes new storage here, so nothing writes
        # what it lent before; a value already overwritten stays lost.
        holder ∉ outputs && (written || x.loans[l].array ∉ outputs)
    end
    for (output, loans) in zip(outputs, lent), l in loans
        output in x.in_place || x.loans[l].array in outputs || (held[(output, l)] = false)
    end
end

function _sharing!(x::_Sharing, held, block::Block, path::Site)
    for (i, s) in enumerate(block)
        _sharing!(x, held, s, _within(path, i))
    end
    held
end

function _sharing!(x::_Sharing, held, s::Step, site::Site)
    foreach(n -> _read!(x, held, n), reads(s))
    if _updates_in_place(x, s)
        for (holder, l) in collect(keys(held))
            x.loans[l].array === s.array || continue
            # The replacement is read entry by entry during the write.
            holder === s.value && _recall!(x, l)
            held[(holder, l)] = true
        end
    else
        shared = _shared(x, s)
        _assign!(x, held, first.(shared), [_lent(x, held, site, s, inputs, output) for (output, inputs) in shared])
    end
    held
end

_merge_held!(a, b) = mergewith!(|, a, b)
# The state at a loop's head: before any pass, or after any number of them.
function _sharing_loop!(pass!, held)
    while true
        next = _merge_held!(pass!(copy(held)), held)
        next == held && return held
        _merge_held!(held, next)
    end
end
function _sharing!(x::_Sharing, held, s::If, site::Site)
    _read!(x, held, s.condition)
    other = _sharing!(x, copy(held), s.no, _within(site, 2))
    _merge_held!(_sharing!(x, held, s.yes, _within(site, 1)), other)
end
function _sharing!(x::_Sharing, held, s::Repeat, site::Site)
    foreach(n -> _read!(x, held, n), reads(s))
    _sharing_loop!(held) do h
        s.index === nothing || _assign!(x, h, (s.index,), (Int[],))
        _sharing!(x, h, s.body, _within(site, 1))
    end
    s.next === nothing || _assign!(x, held, (s.next,), (Int[],))
    held
end
function _sharing!(x::_Sharing, held, s::Switch, site::Site)
    _read!(x, held, s.selector)
    states = [_sharing!(x, copy(held), case, _within(site, k)) for (k, case) in enumerate(s.cases)]
    empty!(held)
    foldl(_merge_held!, states; init = held)
end
function _sharing!(x::_Sharing, held, s::While, site::Site)
    test(h) = (_sharing!(x, h, s.test, _within(site, 1)); _read!(x, h, s.condition); h)
    test(held)
    _sharing_loop!(h -> test(_sharing!(x, h, s.body, _within(site, 2))), held)
end

# The arrays a procedure updates by slices: those it can write in place as far
# as their own assignments go, and for the others the reason.
function _slice_updated(p::Procedure, places::_Places)
    updated, renamed = Symbol[], Dict{Symbol,String}()
    function walk(block::Block, path::Site)
        for (i, s) in enumerate(block)
            site = _within(path, i)
            s isa ReplaceSlice && s.destination === s.array && !(s.array in updated) && push!(updated, s.array)
            if s isa Assign
                foreach(d -> _written_as_often(places, site, d) || get!(renamed, d, _step_label(s)), s.destinations)
            end
            foreach(((k, b),) -> walk(b, _within(site, k)), enumerate(blocks(s)))
        end
    end
    walk(p.body, Int[])
    candidates, kept = Set{Symbol}(), Dict{Symbol,String}()
    for n in updated
        T = type_of(p, n)
        if haskey(renamed, n)
            # An assignment costs nothing, so the copy that would make its
            # destination the only holder could cost more than it saves here.
            kept[n] = string("`", renamed[n], "` assigns it without a copy, more often than it is written")
        elseif !(T <: Array && isbitstype(eltype(T)))
            kept[n] = string("a ", T, " is not an array of bits values")
        else
            push!(candidates, n)
        end
    end
    updated, candidates, kept
end

function _storage(p::Procedure)
    places = _Places(p)
    updated, in_place, kept = _slice_updated(p, places)
    while true
        x = _Sharing(p, places, in_place)
        held = _sharing!(x, _Held(), p.body, Int[])
        foreach(n -> _read!(x, held, n), p.outputs)
        isempty(x.barred) && return (; x, updated, kept)
        # An array that keeps its copies is assigned without one, so it may
        # hold loans of the others: follow them again.
        merge!(kept, x.barred)
        in_place = setdiff(in_place, keys(x.barred))
    end
end

function _in_place_block(x::_Sharing, block::Block, path::Site)
    out = Step[]
    for (i, s) in enumerate(block)
        site = _within(path, i)
        if s isa ReplaceSlice
            push!(out, ReplaceSlice(s.destination, s.array, s.index, s.value, s.dimension, s.origin,
                _updates_in_place(x, s), s.add))
        else
            push!(out, with_blocks(s, (_in_place_block(x, b, _within(site, k)) for (k, b) in enumerate(blocks(s)))...))
        end
        # Names are looked up as Symbols: an untyped lookup in a set of Symbols
        # is compiled again once a package compares its own type with `Symbol`.
        _updates_in_place(x, s) || _fresh(x, s) || for written in writes(s)
            n = written::Symbol
            (n in x.in_place || haskey(x.copied, site) && n in x.copied[site]) && push!(out, Copy(n, n))
        end
    end
    out
end

"""
    update_in_place(procedure) -> Procedure

The procedure with every slice update written in place where that gives the
same results, and with the copies that make it so: of an input that is
updated, of such an array where a step assigns it, and of a value that shares
its storage and is read after a write, as `previous` with `previous = x`. Results are unchanged; only what the
printed code allocates differs.

An array that cannot be written in place keeps its copy per write.
[`slice_copies`](@ref) lists those with the reason.
"""
function update_in_place(p::Procedure)
    x = _storage(p).x
    body = _in_place_block(x, p.body, Int[])
    prepend!(body, Step[Copy(n, n) for n in p.inputs if n in x.in_place])
    with_body(p, body)
end

"""
    slice_copies(procedure) -> Vector{Pair{Symbol,String}}

The arrays whose slice updates [`update_in_place`](@ref) leaves as copies, each
with the reason, in the order of their first update.
"""
function slice_copies(p::Procedure)
    s = _storage(p)
    [n => s.kept[n] for n in s.updated if haskey(s.kept, n)]
end
