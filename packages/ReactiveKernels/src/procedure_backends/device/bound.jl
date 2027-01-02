# The storage a slot can need, worked out from a method's steps. `storage_needed`
# runs the method, so it sees the branches those inputs take. Here every arm of
# every branch is walked, with arrays of the right sizes, and the entries in use
# are counted as the device function would count them. Each callee runs on what
# reaches it, and again with several other sets of values: a size that changes then
# depends on a value, and no bound follows from the form.

# What a name holds on the walk.
struct _Held
    value::Any
    # For each array in `value`, the step that made it, the latest over all arms.
    made::Vector{Int}
    # For each of them, the arrays of kept inputs in whose place it may be, each as
    # the input's name and its position there.
    places::Vector{Set{Tuple{Symbol,Int}}}
    # A value that is the same in every run with these sizes and integers.
    fixed::Bool
end
struct _Point
    held::Dict{Symbol,_Held}
    # Entries in use of each buffer, at most.
    use::Vector{Int}
end
_fork(at::_Point) = _Point(copy(at.held), copy(at.use))

mutable struct _Walk{A<:Arena}
    const procedure::Procedure
    const callees::IdDict{Callee,Any}
    const arena::A
    const numbers::Vector{Int}
    # The names whose arrays are always the slot's own.
    const own::Set{Symbol}
    # What is known of each call, by the facts of its step (positions.jl).
    const calls::IdDict{Any,_Occurrence}
    # The arguments that are one array if the caller gave one for two inputs (one_array.jl).
    const given::IdDict{Call,Vector{Tuple{Int,Int}}}
    # Steps taken, and the most entries in use so far.
    steps::Int
    most::Vector{Int}
end

_no_bound(w::_Walk, why...) = throw(ProcedureError("the storage of procedure `", w.procedure.name,
    "` does not follow from the sizes of its inputs: ", why..., ". Measure it with `storage_needed`"))
_step_name(s::Call) = string("the call of `", Procedures.callee_name(s.callee), "`")
_step_name(s::Step) = string("the ", nameof(typeof(s)), " of `", join(Procedures.writes(s), "`, `"), "`")

# The arrays of the slot in a value, in order.
_arrays_in(x) = _arrays_in!(Any[], x)
_arrays_in!(found, x::ArenaArray) = push!(found, x)
_arrays_in!(found, ::Union{Arena,SharedArray,Array,_PlainNumber,Symbol,Function,Type}) = found
_arrays_in!(found, x) = (isstructtype(typeof(x)) && foreach(k -> _arrays_in!(found, getfield(x, k)), 1:fieldcount(typeof(x))); found)

# --- running one step -----------------------------------------------------------------

_in_use(w::_Walk) = [_count(w.arena, k + 1) for k in eachindex(w.arena.buffers)]
# The value of `run()`, the entries it leaves in use and the most it had in use.
# `nothing` if that is more than there is room for, unless the storage may `grow`.
function _measured(run, w::_Walk; grow = true)
    start, n = _in_use(w), length(w.arena.buffers) + 1
    while true
        fill!(w.numbers, 0)
        foreach(k -> _count!(w.arena, k + 1, start[k]), eachindex(start))
        value = try
            run()
        catch
            status(w.arena) == 0 && rethrow()
            nothing
        end
        if status(w.arena) == OUT_OF_STORAGE
            grow || return nothing
            foreach(k -> _room!(w, k, 4 * length(w.arena.buffers[k])), eachindex(w.arena.buffers))
            continue
        end
        status(w.arena) == 0 || throw(ArgumentError("an array operation failed with the status $(status(w.arena))"))
        return value, _in_use(w) .- start, w.numbers[2n+2:3n] .- start
    end
end
function _room!(w::_Walk, k::Int, entries::Int)
    b, shadow = w.arena.buffers[k], w.arena.shadows[k]
    length(b) >= entries && return
    entries > 2^32 && throw(ProcedureError("procedure `", w.procedure.name, "` finds no storage for these inputs"))
    resize!(b, entries)
    fill!(resize!(shadow, entries), 0)
    nothing
end
function _try_step(run, w::_Walk, s; when = "on a path that the examples do not take")
    try
        _measured(run, w)
    catch e
        e isa ProcedureError && rethrow()
        why = _why_julias(e)
        why === nothing || _no_bound(w, _step_name(s), " needs Julia's own arrays (", why, ")")
        _no_bound(w, _step_name(s), " fails ", when, " (", first(sprint(showerror, e), 200), ")")
    end
end
# Take the step: count what it used, and give its result a name.
function _hold!(w::_Walk, at::_Point, name::Symbol, value, start, given; fixed = false)
    arrays = _arrays_in(value)
    fresh = [_reserved(a) || a.before >= start[_place(eltype(a), w.arena.buffers)] for a in arrays]
    earlier = maximum((maximum(g.made; init = 0) for g in given); init = 0)
    # An array that is not new is one of the given ones, of the same type.
    from(a) = reduce(union!, (q for g in given for (b, q) in zip(_arrays_in(g.value), g.places) if eltype(b) === eltype(a)); init = Set{Tuple{Symbol,Int}}())
    at.held[name] = _Held(value, [f ? w.steps : earlier for f in fresh], [f ? Set{Tuple{Symbol,Int}}() : from(a) for (a, f) in zip(arrays, fresh)], fixed)
end
function _used!(w::_Walk, at::_Point, left, most)
    w.most .= max.(w.most, at.use .+ most)
    at.use .+= left
end

# Other values of the same types and sizes, for more looks at a callee. Numbers of
# one kind change at a time, and then all: integers that no longer name an entry
# must not hide what the other numbers do. Within a look every number changes by
# another amount, so that differences and orders change as well.
mutable struct _Look
    const kinds::Any
    const way::Int
    # The numbers changed so far.
    n::Int
end
const _LOOKS = ((AbstractFloat, 4), (Integer, 7), (Bool, 3), (Number, 4))
_changes(l::_Look, @nospecialize(T)) = T <: l.kinds && !(l.kinds === Integer && T === Bool)
_other(x, l::_Look) = x
_other(x::Number, l::_Look) = _changes(l, typeof(x)) ? (l.n += 1; _changed(x, l.way, l.n)) : x
_changed(x, way, n) = x
_changed(x::Bool, way, n) = way == 1 || way == 4 || iseven(n + way) ? !x : x
function _changed(x::Integer, way, n)
    by = way == 1 ? 1 : way == 2 ? -1 : way == 3 ? n % 3 : way == 4 ? -(n % 3) : way == 5 ? (isodd(n) ? 1 : -1) : way == 6 ? Int(x) : -(Int(x) ÷ 2)
    y = Int(x) + by
    typemin(x) <= y <= typemax(x) ? oftype(x, y) : x
end
# Two ways leave a positive number positive: some callees have no answer for others.
_changed(x::AbstractFloat, way, n) = oftype(x, way == 1 ? x / 2 + 0.05 * (n % 7) : way == 2 ? 40x + n % 7 :
    way == 3 ? -x : iseven(n) ? 3x + n % 7 : -3x - n % 7)
# A number that is an argument of its own keeps its sign: a loop with a negative
# step in place of a positive one might not end.
_other_argument(x, l::_Look) = _other(x, l)
_other_argument(x::AbstractFloat, l::_Look) = _changes(l, typeof(x)) ? (l.n += 1; _changed(x, 1, l.n) * oftype(x, (1, 40, 0.05, 3)[l.way])) : x
function _other(x::ArenaArray, l::_Look)
    _reserved(x) || !_changes(l, eltype(x)) && return x
    out = allocate(x.arena, eltype(x), size(x))
    foreach(i -> out[i] = _other(x[i], l), eachindex(x))
    out
end
# The lengths of a list's vectors are sizes, and stay.
_other(x::ArrayList, l::_Look) = ArrayList(_other(x.entries, l), x.ends, x.before, length(x))
_other(x::SharedArray, l::_Look) = _changes(l, eltype(x)) ? SharedArray(x.arena, map(y -> _other(y, l), Array(x.array))) : x
_other(x::Several, l::_Look) = map(y -> _other(y, l), x)
# The same for an argument whose type the callee can see: an array of that type, or
# `nothing` where none could be made.
_other_given(x, l::_Look) = _other_argument(x, l)
_other_given(x::Several, l::_Look) = (parts = map(y -> _other_given(y, l), x); any(isnothing, Tuple(parts)) ? nothing : parts)
function _other_given(x::SharedArray, l::_Look)
    (x.array isa Union{Array,Constant} || !_changes(l, eltype(x))) && return _other(x, l)
    out = _another(x.array)
    out === nothing && return nothing
    foreach(i -> out[i] = _other(x.array[i], l), eachindex(out))
    SharedArray(x.arena, out)
end
_another(x) = nothing
_another(x::SubArray{<:Any,<:Any,<:Array}) = (y = view(copy(parent(x)), parentindices(x)...); typeof(y) === typeof(x) ? y : nothing)
# Other arguments for a call. Those that are one array stay one, as `first_use` says.
function _other_arguments(w::_Walk, s::Call, call::_Occurrence, first_use, given, look)
    others = Any[]
    for (i, g) in enumerate(given)
        k = first_use[i]
        # The callee can see the type of an array at any place that it has in the call.
        seen = any(l -> first_use[l] == i && _sees_type(call, l), eachindex(given))
        x = k < i ? others[k] : g.fixed ? g.value : seen ? _other_given(g.value, look) : _other_argument(g.value, look)
        x === nothing && _no_bound(w, _step_name(s), " can see the type of `", s.inputs[i], "`, and there are no other values of that type to try")
        push!(others, x)
    end
    Tuple(others)
end
_sizes(x) = map(a -> _reserved(a) ? nothing : size(a), _arrays_in(x))

_walk!(w::_Walk, at::_Point, steps, facts) =
    (foreach((s, f) -> (w.steps += 1; _walk!(w, at, s, f)), steps, facts); at)

function _walk!(w::_Walk, at::_Point, s::Call, facts)
    given, f, call = [at.held[n] for n in s.inputs], w.callees[s.callee], w.calls[facts]
    same = _same_operands(call, w.given)
    isempty(same) || (f = _with_repetitions(f, same...))
    owns = map(n -> n in w.own, Tuple(s.outputs))
    several = length(s.outputs) > 1
    run(arguments) = () -> (r = result_of(w.arena, f, arguments...); several ? owned_where(Val(owns), r) : only(owns) ? owned(r) : r)
    start = _in_use(w)
    value, left, most = _try_step(run(Tuple(g.value for g in given)), w, s)
    results = several ? Tuple(value) : (value,)
    first_use, pairs = _repeats(call) ? call.first_use : Tuple(eachindex(given)), _unproven_pairs(call)
    fixed = isempty(pairs) ? _look_again(w, s, call, first_use, run, given, results, left, most) :
        _each_way!(most, w, s, call, first_use, pairs, run, given, results, left)
    _used!(w, at, left, most)
    foreach((n, r, k) -> _hold!(w, at, n, r, start, given; fixed = k), s.outputs, results, fixed)
end
# Two arguments can be one array on one path to a call and two on another. The walk holds
# those of the path that the examples take. So the callee also gets every such pair as two
# arrays, and once for each pair that one as one array. What it leaves in use must be the
# same each time, and `most` becomes the largest. Three arguments that are one array only
# together are not tried.
function _each_way!(most, w::_Walk, s::Call, call, first_use, pairs, run, given, results, left)
    start, fixed = _in_use(w), fill(true, length(results))
    apart, parted = copy(given), similar(pairs, 0)
    for (j, i) in pairs
        g = apart[i]
        apart[j].value === g.value || continue
        apart[i] = _Held(first(_measured(() -> _own_value(g.value), w)), g.made, g.places, g.fixed)
        push!(parted, (j, i))
    end
    copied = _in_use(w)
    # `changed` are the pairs that are not as the examples have them.
    function try_way(first_use, changed, are)
        now = [apart[k] for k in first_use]
        names = join(("`$(s.inputs[j])` and `$(s.inputs[i])`" for (j, i) in changed), " or ")
        value, left_now, most_now = _try_step(run(Tuple(g.value for g in now)), w, s; when = "if $names are $are")
        ours = length(results) > 1 ? Tuple(value) : (value,)
        left_now == left && _sizes(ours) == _sizes(results) || _no_bound(w, "what ", _step_name(s),
            " returns or leaves in use depends on whether ", names, " are one array")
        alike = _look_again(w, s, call, first_use, run, now, ours, left_now, most_now)
        foreach(k -> fixed[k] &= alike[k] && isequal(ours[k], results[k]), eachindex(fixed))
        most .= max.(most, most_now)
        foreach(k -> _count!(w.arena, k + 1, copied[k]), eachindex(copied))
    end
    try_way(first_use, isempty(parted) ? pairs : parted, "two arrays")
    for (j, i) in pairs
        x, y = apart[j].value, apart[i].value
        # Otherwise no path gives them as one array.
        typeof(x) === typeof(y) && _sizes(x) == _sizes(y) &&
            try_way(map(k -> k == i ? j : k, first_use), [(j, i)], "one array")
    end
    foreach(k -> _count!(w.arena, k + 1, start[k]), eachindex(start))
    fixed
end
# The callee on other values, each time from what is in use now. Whether each result
# is an integer that never changed, and so may set a size further on.
function _look_again(w::_Walk, s::Call, call, first_use, run, given, results, left, most)
    all(g -> g.fixed, given) && return fill(true, length(results))
    after = _in_use(w)
    fixed = Bool[r isa Integer && !(r isa Bool) for r in results]
    for (kinds, ways) in _LOOKS
        changed = seen = 0
        for way in 1:ways
            look = _Look(kinds, way, 0)
            others = first(_measured(() -> _other_arguments(w, s, call, first_use, given, look), w))
            look.n == 0 && break
            changed += 1
            foreach(k -> _room!(w, k, _count(w.arena, k + 1) + most[k]), eachindex(after))
            again = try
                _measured(run(others), w; grow = false)
            catch e
                # Values the callee has no answer for say nothing about sizes.
                e isa InterruptException && rethrow()
                missing
            end
            if again !== missing
                again !== nothing && again[2] == left && again[3] == most && _sizes(again[1]) == _sizes(results) ||
                    _no_bound(w, "what ", _step_name(s), " takes depends on the values it gets")
                seen += 1
                foreach((k, r, o) -> fixed[k] &= r === o, eachindex(fixed), results, length(results) > 1 ? Tuple(again[1]) : (again[1],))
            end
            foreach(k -> _count!(w.arena, k + 1, after[k]), eachindex(after))
        end
        # A callee with an answer for these values alone may take more for others.
        changed > 0 && seen == 0 && kinds !== Number &&
            _no_bound(w, _step_name(s), " fails for every other ", kinds === Integer ? "integer" : kinds === Bool ? "truth value" : "number",
                " that was tried, so what it takes for them is not known")
        foreach(k -> _count!(w.arena, k + 1, after[k]), eachindex(after))
    end
    fixed
end
function _walk!(w::_Walk, at::_Point, s::Assign, facts)
    given, start = [at.held[n] for n in s.sources], _in_use(w)
    values, left, most = _try_step(w, s) do
        Tuple(d in w.own && !(n in w.own) ? owned(g.value) : g.value for (d, n, g) in zip(s.destinations, s.sources, given))
    end
    _used!(w, at, left, most)
    for (d, value, g) in zip(s.destinations, values, given)
        value === g.value ? (at.held[d] = g) : _hold!(w, at, d, value, start, [g]; fixed = g.fixed)
    end
end
# A step that makes one value from others.
function _makes!(run, w::_Walk, at::_Point, s, name, given; fixed = false)
    start = _in_use(w)
    value, left, most = _try_step(run, w, s)
    _used!(w, at, left, most)
    _hold!(w, at, name, value, start, given; fixed)
end
_own_value(x) = x
_own_value(x::AbstractArray) = own_copy(x)
_own_value(x::Several) = map(_own_value, x)
_walk!(w::_Walk, at::_Point, s::Copy, facts) = (g = at.held[s.source];
    _makes!(() -> _own_value(g.value), w, at, s, s.destination, [g]; g.fixed))
_walk!(w::_Walk, at::_Point, s::Literal, facts) = (T = type_of(w.procedure, s.destination);
    _makes!(() -> convert(T, s.value), w, at, s, s.destination, _Held[]; fixed = true))
_nothing_of(arena, @nospecialize(T)) = T <: Number ? zero(T) : T <: Array ? no_entries(arena, eltype(T), Val(ndims(T))) :
    T <: NamedTuple ? NamedTuple{fieldnames(T)}(map(F -> _nothing_of(arena, F), fieldtypes(T))) : map(F -> _nothing_of(arena, F), fieldtypes(T))
_walk!(w::_Walk, at::_Point, s::Reserve, facts) =
    _makes!(() -> _nothing_of(w.arena, type_of(w.procedure, s.destination)), w, at, s, s.destination, _Held[])
_walk!(w::_Walk, at::_Point, s::Positive, facts) = (g = at.held[s.count];
    _makes!(() -> g.value > 0, w, at, s, s.destination, [g]; g.fixed))
_walk!(w::_Walk, at::_Point, s::Check, facts) = nothing

# A position in range: on a path the examples do not take, an index is any number.
_in_range(w::_Walk, s, array, index) = (n = size(array, s.dimension);
    n > 0 ? clamp(Int(index) + 1 - s.origin, 1, n) : _no_bound(w, _step_name(s), " finds no entries on a path that the examples do not take"))
function _walk!(w::_Walk, at::_Point, s::ReadSlice, facts)
    a, k = at.held[s.array], at.held[s.index]
    a.value isa ArrayList && _no_bound(w, "the vectors of `", s.array, "` can have different lengths")
    position = _in_range(w, s, a.value, k.value)
    _makes!(() -> ndims(a.value) == 1 ? a.value[position] : read_slice(a.value, position, Val(s.dimension)), w, at, s, s.destination, [a])
end
function _walk!(w::_Walk, at::_Point, s::ReplaceSlice, facts)
    a, k, x = at.held[s.array], at.held[s.index], at.held[s.value]
    position = _in_range(w, s, a.value, k.value)
    write!(array) = ((s.add ? add_slice! : write_slice!)(array, position, x.value, Val(s.dimension)); array)
    s.in_place || return _makes!(() -> write!(own_copy(a.value)), w, at, s, s.destination, [a])
    _, left, most = _try_step(() -> write!(a.value), w, s)
    _used!(w, at, left, most)
    at.held[s.destination] = _Held(a.value, a.made, a.places, false)
end

# --- where paths meet -----------------------------------------------------------------

# One point for two paths. The numbers are those of `a`, the path that is taken.
# A name that nothing reads from here on, one not in `needed`, may differ.
function _meet(w::_Walk, a::_Point, b::_Point, s, needed)
    held = Dict{Symbol,_Held}()
    for (n, x) in a.held
        haskey(b.held, n) || continue
        y = b.held[n]
        x === y && (held[n] = x; continue)
        xs, ys = _sizes(x.value), _sizes(y.value)
        if !(length(xs) == length(ys) && all(((p, q),) -> p === nothing || q === nothing || p == q, zip(xs, ys)))
            n in needed && _no_bound(w, "`", n, "` has another size on another path through the ", nameof(typeof(s)))
            continue
        end
        value = any(isnothing, xs) ? y.value : x.value
        held[n] = _Held(value, max.(x.made, y.made), map(union, x.places, y.places), x.fixed && y.fixed && x.value === y.value)
    end
    _Point(held, max.(a.use, b.use))
end
_become!(at::_Point, other::_Point) = (merge!(empty!(at.held), other.held); at.use .= other.use; at)

function _walk!(w::_Walk, at::_Point, s::If, facts)
    yes, no = facts.inner
    a, b = _walk!(w, _fork(at), s.yes, yes), _walk!(w, _fork(at), s.no, no)
    _become!(at, at.held[s.condition].value ? _meet(w, a, b, s, facts.after) : _meet(w, b, a, s, facts.after))
end
function _walk!(w::_Walk, at::_Point, s::Switch, facts)
    ends = [_walk!(w, _fork(at), case, f) for (case, f) in zip(s.cases, facts.inner)]
    k = clamp(Int(at.held[s.selector].value), 1, length(ends))
    _become!(at, foldl((a, b) -> _meet(w, a, b, s, facts.after), [ends[k]; ends[[1:k-1; k+1:end]]]))
end

# Passes until another one changes nothing. A pass gives back what it made, but
# for the arrays that the loop threads, which are counted one by one.
function _passes!(pass, w::_Walk, at::_Point, s, facts)
    threaded = [n for n in Procedures.joined(s, facts) if !isbitstype(type_of(w.procedure, n))]
    needed = union(facts.after, s isa Repeat ? Procedures._repeat_head(s, facts.after) : facts.before)
    mark, before, head, earlier = w.steps, copy(at.use), _fork(at), nothing
    # A loop that runs at least once is left after a pass, never before the first.
    ahead = s isa Repeat && s.at_least_once
    for _ in 1:length(threaded)+8
        most, w.most = w.most, copy(head.use)
        after = pass(_fork(head))
        taken, w.most = w.most, max.(most, w.most)
        live = copy(before)
        for n in threaded
            x = after.held[n]
            for (a, made) in zip(_arrays_in(x.value), x.made)
                made > mark && (live[_place(eltype(a), w.arena.buffers)] += length(a))
            end
        end
        after.use .= min.(after.use, live)
        if ahead
            head, ahead = after, false
            continue
        end
        next = _meet(w, after, head, s, needed)
        same = next.use == head.use && all(((n, x),) -> x.fixed == head.held[n].fixed && (x.made .> mark) == (head.held[n].made .> mark) &&
            x.places == head.held[n].places, next.held)
        same && earlier == taken && return _become!(at, next)
        same && earlier !== nothing && _no_bound(w, "a pass of the loop over `", join(threaded, "`, `"), "` takes more than the one before")
        earlier, head = same ? taken : nothing, next
    end
    _no_bound(w, "the loop over `", join(threaded, "`, `"), "` takes more with every pass")
end
function _walk!(w::_Walk, at::_Point, s::Repeat, facts)
    C, count = type_of(w.procedure, s.count), at.held[s.count].value
    from = s.first isa Symbol ? at.held[s.first].value : convert(C, s.first)
    k = 0
    number(x) = _Held(convert(C, x), Int[], Set{Tuple{Symbol,Int}}[], false)
    _passes!(w, at, s, facts) do inside
        s.index === nothing || (inside.held[s.index] = number(max(from, min(from + k, count))))
        k += 1
        _walk!(w, inside, s.body, only(facts.inner))
    end
    s.next === nothing || (at.held[s.next] = number(count + 1))
end
function _walk!(w::_Walk, at::_Point, s::While, facts)
    test, body = facts.inner
    _passes!(inside -> _walk!(w, _walk!(w, inside, s.test, test), s.body, body), w, at, s, facts)
    _walk!(w, at, s.test, test)
end

# An integer among the inputs may set a size: the bound is for its value.
_sets_sizes(x) = x isa Integer && !(x isa Bool)
_sets_sizes(x::Several) = all(_sets_sizes, x)

# --- the bound ------------------------------------------------------------------------

"""
    storage_bound(procedure, inputs...; keep = (), externals = (;), to = identity) -> Vector{Pair}

The entries of each element type that one slot can need, whichever branches of
the method it takes and however often its loops run, for arrays of the sizes of
these inputs and for the integers among them as they are. It has the form of
[`storage_needed`](@ref), takes `keep` and `to` as that does, and at times gives
more entries.

The steps are walked with these inputs, every arm of a branch too, and each
callee runs on what reaches it, then with several other sets of numbers. If what
it takes changes, or if it fails for all of them, that is a `ProcedureError` that
names the step, and so is a loop whose arrays grow. A callee whose two arguments
are one array on some paths only is tried both ways. If what it returns or leaves
in use differs between them, or if it fails in one, that is an error too. Measure
the storage with `storage_needed` then.

The method's own branches and loops are followed through its steps. A branch
inside a callee, `h > 1 ? f(x) : g(x)`, is not: if none of the numbers tried
takes the arm that needs more, the bound is too small for it. A slot that finds
no storage fails and says so, whatever its storage came from. Write such a
branch as an `If` of the method to have it counted.
"""
function storage_bound(p::Procedure, inputs...; keep = (), externals::NamedTuple = NamedTuple(), to = identity)
    length(inputs) == length(p.inputs) || throw(ArgumentError("procedure `$(p.name)` takes $(length(p.inputs)) arguments, not $(length(inputs))"))
    keep, updated = _kept_names(p, keep), _updated_inputs(p)
    # Before the leading copies go: they say which inputs a run can change.
    bound = _on_processor(to) ? _processor_callees(p, externals) : device_callees(p; externals)
    p = _first_step(p) == 1 ? p : Procedures.with_body(p, p.body[_first_step(p):end])
    compared, whole = _compared(p, externals, bound; updated), map(_whole, inputs)
    held = Ref(false)
    _check_compared(_checks(compared), whole, 1, held)
    types = storage_types(p)
    n = length(types) + 1
    numbers = zeros(Int, _own_numbers(n))
    GC.@preserve numbers begin
        arena = Arena(map(T -> zeros(T, 1024), types), OwnCounters{true}(pointer(numbers), n), 1, 1, map(T -> zeros(T, 1024), types))
        facts, calls, own = Procedures.liveness(p), IdDict{Any,_Occurrence}(), _own_names(p)
        _direct_occurrences((f, call) -> calls[f] = call, p, facts)
        w = _Walk(p, IdDict{Callee,Any}(zip(callees(p), bound)), arena, numbers, own, calls, DeviceTarget(compared).given, 0, zeros(Int, n - 1))
        observed, copied = _observed_inputs(p, own, updated)
        at = _Point(Dict{Symbol,_Held}(), zeros(Int, n - 1))
        read = Procedures._live_block(p.body, Set{Symbol}(p.outputs), nothing)
        for (i, (name, x)) in enumerate(zip(p.inputs, inputs))
            T, start = type_of(p, name), _in_use(w)
            # As the device function loads it. What a slot keeps is an array of the slot.
            given = haskey(copied, name) && !(name in keep) ? _check_copy(arena, _whole(x), name, copied[name]...) :
                _is_copied(compared, i) && name in observed && !(name in keep) ? _check_copy(arena, _whole(x), name) : _whole(x)
            loaded = name in own || name in updated || _is_copied(compared, i) ? load_own : name in observed && !(name in keep) ? load_as_given : load_input
            value, left, most = _measured(w) do
                name in read || !_can_reserve(T) ? loaded(arena, given) : _nothing_of(arena, T)
            end
            # An array that is given again has the place of the first one.
            for j in _loaded_earlier(compared, i)
                name in read && _is_one_input(whole[j], whole[i]) && (value = at.held[p.inputs[j]].value)
            end
            # What is kept has its place outside of the storage counted here, but for
            # the copy of one that is updated in place and not a result.
            stays = name in keep && (!(name in updated) || name in p.outputs)
            stays || _used!(w, at, left, most)
            places = [Set{Tuple{Symbol,Int}}(stays ? ((name, k),) : ()) for k in eachindex(_arrays_in(value))]
            at.held[name] = _Held(value, map(_ -> 0, places), places, _sets_sizes(x))
        end
        _walk!(w, at, p.body, facts)
        held[] && _no_bound(w, "it needs Julia's own arrays (", _HELD_AND_GIVEN, ")")
        # A result in the place of another one that is kept is moved out of the way.
        for name in p.outputs
            name in keep || continue
            for (k, (a, places)) in enumerate(zip(_arrays_in(at.held[name].value), at.held[name].places))
                issubset(places, ((name, k),)) || (at.use[_place(eltype(a), arena.buffers)] += length(a))
            end
        end
        w.most .= max.(w.most, at.use)
        return Pair[T => w.most[k] for (k, T) in enumerate(types)]
    end
end
