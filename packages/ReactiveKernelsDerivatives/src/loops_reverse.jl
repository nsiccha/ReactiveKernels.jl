# Statements with loops run backwards. Inside a `Region` an array has one shadow, an
# array of the same size that its cotangents are added to entry by entry. Numbers
# keep the rules of `reverse.jl`; what a pass hands to a number from outside adds up
# in a number that the loop carries.

"""
The shadows of one region. `written` are the arrays the region writes into, `names`
the shadow of each array that has one. An `early` shadow is made right after its
array, so every loop can add to it; the others start as a cotangent of the whole
array. `passing` are the names that exist only inside a loop.
"""
struct Shadows
    written::Set{Symbol}
    passing::Set{Symbol}
    names::Dict{Symbol,Symbol}
    early::Vector{Symbol}
    # Those whose cotangent went on to what the array was made from.
    handed_on::Set{Symbol}
    # Steps that set an entry of a shadow to 0 that nothing reads again.
    unread::Vector{Any}
    written_once::Set{Symbol}
    # The branch that each way back through one came from.
    came_from::IdDict{Any,Any}
    # Whether the reverse is part of the region it reverses. Else a region of its own
    # makes the shadows, and the cotangents it starts from come from outside.
    one_region::Bool
end

"""
What a sweep inside a region knows: the names that the steps it runs back have made
(`own`), those steps (`forward`), where a loop is replaced by one that keeps what its
reverse reads, and in how many loops and branches it stands. `loop` is the one whose
pass it runs back, if any, and `rewritten` are the arrays that something around these
steps writes into after them. `before` are the names that have their value before these
steps run on the way forward.
"""
struct Inside
    shadows::Shadows
    own::Set{Symbol}
    forward::Vector{Any}
    depth::Int
    loop::Union{Loop,Nothing}
    rewritten::Set{Symbol}
    before::Set{Symbol}
    Inside(shadows::Shadows, own::Set{Symbol}, forward::Vector{Any}, depth::Int, loop::Union{Loop,Nothing}, rewritten::Set{Symbol}, before::Set{Symbol}) =
        new(shadows, own, forward, depth, loop, rewritten, before)
end
"The same for the arm of the branch `s` that has these `steps`."
inside_arm(w, s::Choice, steps) = w.inside === nothing ? nothing :
    Inside(w.inside.shadows, names_made(steps), steps, w.inside.depth + 1, nothing, written_after(w.inside, s),
        made_before(w.inside, s))
"""
The names that have their value once `step` begins to run on the way forward. The way
back goes from the last step to the first, and what it moves forward stands from the step
it is at on, so nothing is put in front of a step before its turn.
"""
made_before(inside::Inside, step) =
    union(inside.before, names_made(inside.forward[1:findfirst(s -> s === step, inside.forward)-1]))
"The arrays that are written into once `step` has run, also by a later pass of a loop around it."
function written_after(inside::Inside, step)
    at = findfirst(s -> s === step, inside.forward)
    union(inside.rewritten, stored_arrays(inside.loop === nothing ? inside.forward[at+1:end] : inside.forward))
end
is_shadowed(w::Sweep, x) = w.inside !== nothing && (x in w.inside.shadows.written || !(x in w.inside.own))

function shadow_name!(b::Builder, shadows::Shadows, x::Symbol)
    T = b.types[x]
    x in shadows.passing && refuse("a write into `", x, "`, or a read of its entries, where a loop makes the array anew in every pass")
    # A triangle or a symmetric matrix has a plain matrix for its cotangent, and any part of
    # an array a plain array, also one picked by a list of indices.
    T <: StridedArray || T <: SubArray{<:Number} && is_plain(T) || is_structured(T) || refuse("a loop that reads entries of a ", T)
    counted_from_1(T) || refuse("a loop that reads entries of a ", T, ", whose first entry does not have the number 1")
    name = shadows.names[x] = fresh!(b, string(x, "_bar"))
    b.types[name] = is_structured(T) ? total_type(T) : Array{eltype(T),ndims(T)}
    refuse_own_entries(b, b.types[name], FOR_SLOPES)
    shaped_like!(b, name, x)
    # Its columns too are written before they are read.
    is_columns(b, x) && (b.definitions[name] = b.definitions[x])
    name
end
shadow!(w::Sweep, x::Symbol) = get(w.inside.shadows.names, x) do
    push!(w.inside.shadows.early, x)
    shadow_name!(w.b, w.inside.shadows, x)
end
sizes_of(T::Type, x::Symbol) = !is_structured(T) && ndims(T) == 1 ? Any[Expr(:call, GlobalRef(Base, :length), x)] :
    Any[Expr(:call, GlobalRef(Base, :size), x, k) for k in 1:ndims(total_type(T))]
function new_shadow(b::Builder, shadows::Shadows, x::Symbol, sizes = sizes_of(b.types[x], x))
    T, name = b.types[x], shadows.names[x]
    refuse_an_own_method(b, zeros, Any[Type{eltype(T)}, (Int for _ in sizes)...])
    haskey(b.definitions, name) || (b.definitions[name] = AsLongAs(x))
    Written(name, Expr(:call, GlobalRef(Base, :zeros), type_name(eltype(T)), sizes...), true)
end

# A cotangent of all of an array that the region writes into. What stood in it
# before an earlier write has another one, so this is added where it arises.
function give_written!(w::Sweep, x::Symbol, c)
    b, shadows = w.b, w.inside.shadows
    if haskey(shadows.names, x) || w.inside.depth > 0
        push!(b.steps, StoreAll(shadow!(w, x), c))
    else
        C = atom_type(b, c)
        is_array(C) && !copies_plainly(b, C) && refuse_dots_of_the_authors(b, identity, Any[C])
        # `c` can be data. The copy of a range is one again, which nothing can be written into, and one that is not Julia's can have other entries.
        first_ones = !is_array(C) ? Expr(:., GlobalRef(@__MODULE__, :of_kind), Expr(:tuple, x, c)) :
            copies_plainly(b, C) ? Expr(:call, GlobalRef(Base, :copy), c) : Expr(:., GlobalRef(Base, :identity), Expr(:tuple, c))
        push!(b.steps, Written(shadow_name!(b, shadows, x), first_ones, true))
    end
    nothing
end

# --- a region ----------------------------------------------------------------------

"""
A copy of the region `r` in its place. The way back adds to a region, and through the
pass of a loop it may be written twice, each time from the same steps.
"""
function replaced!(w::Sweep, r::Region)
    new = Region(copy(r.names), copy(r.steps), copy(r.results))
    # In an arm that runs again, the steps that run are those of the builder.
    lists = filter(list -> any(s -> s === r, list), (w.inside.forward, w.b.steps))
    isempty(lists) && refuse("a statement with a loop in a place where its reverse has none")
    foreach(list -> list[findfirst(s -> s === r, list)] = new, lists)
    made_by!(w.b, new)
    new
end
function hand_back!(w::Sweep, whole::Region)
    b = w.b
    given = Any[n in b.active ? total!(w, n) : nothing for n in whole.names]
    reached = findall(!isnothing, given)
    isempty(reached) && return
    r = w.inside === nothing ? whole : replaced!(w, whole)
    passing = Set{Symbol}()
    for s in r.steps
        s isa Loop || continue
        union!(passing, s.carried, (s.position,), names_made(s.body.steps))
        each_step(a -> a isa Loop && union!(passing, a.carried, (a.position,), names_made(a.body.steps)), s.body.steps)
    end
    # The gradient of one number is taken for the cotangent 1, together with the
    # number itself, and multiplied by the cotangent it has afterwards.
    together = length(reached) == 1 && is_number(b.types[r.names[only(reached)]])
    shadows = Shadows(stored_arrays(r.steps), passing, Dict{Symbol,Symbol}(), Symbol[], Set{Symbol}(), Any[], written_once(b, r.steps),
        IdDict{Any,Any}(), together)
    forward = copy(r.steps)
    arm = Sweep(nested(b), Inside(shadows, names_made(forward), forward, 0, nothing, Set{Symbol}(), names_from_outside(r)))
    for k in reached
        give!(arm, r.results[k], together && !(given[k] isa Number) ? 1 : given[k])
    end
    backwards!(arm, r.steps)
    outside = sort!(unique(Symbol[x for d in (arm.whole, arm.entries, shadows.names) for x in keys(d) if !(x in arm.inside.own)]))
    totals = Any[total!(arm, x) for x in outside]
    # A cotangent that nothing reads would be missing from the gradient.
    for x in keys(shadows.names)
        x in shadows.handed_on || refuse("what the entries of `", x, "` hand back, which would be lost")
    end
    back = Any[]
    for x in shadows.early
        at = findfirst(s -> x in results_of(s), forward)
        if together
            insert!(forward, at === nothing ? 1 : at + 1, new_shadow(b, shadows, x))
        elseif at === nothing
            push!(back, new_shadow(b, shadows, x))
        else
            # Its sizes go to the reverse, so that the array need not.
            sizes = map(sizes_of(b.types[x], x)) do size
                name = fresh!(b, string(x, "_size"))
                b.types[name] = Int
                insert!(forward, at + 1, Written(name, size, false))
                name
            end
            push!(back, new_shadow(b, shadows, x, sizes))
        end
    end
    append!(back, arm.b.steps)
    without_unread!(back, shadows.unread)
    names = Symbol[]
    for (x, a) in zip(outside, totals)
        T = b.types[x]
        name = fresh!(b, string(x, "_bar"))
        b.types[name] = atom_type(b, a)
        is_array(T) && shaped_like!(b, name, x)
        push!(names, name)
    end
    if together
        r.steps = append!(forward, back)
        append!(r.names, names)
        append!(r.results, totals)
        c = given[only(reached)]
        foreach((x, n) -> give!(w, x, c isa Number ? n : times!(b, eltype(b.types[x]), c, n)), outside, names)
        return
    end
    # What the reverse reads of the forward steps becomes a result of theirs.
    r.steps = forward
    made = names_made(forward)
    known = Dict{Symbol,Symbol}(a => n for (n, a) in zip(r.names, r.results) if a isa Symbol)
    for a in sort!(collect(intersect(union!(names_read(back), Symbol[a for a in totals if a isa Symbol]), made)))
        name = get!(known, a) do
            n = fresh!(b, a)
            b.types[n] = b.types[a]
            push!(r.names, n)
            push!(r.results, a)
            n
        end
        pushfirst!(back, Written(a, name, false))
    end
    new = Region(names, back, totals)
    # It stands behind all steps around it, which may have written into what a called function was given.
    w.inside === nothing || check_read_again(w, r, new)
    push!(b.steps, new)
    foreach((x, n) -> give!(w, x, n), outside, names)
end

function hand_back!(w::Sweep, s::Store)
    b, shadows = w.b, w.inside.shadows
    haskey(shadows.names, s.array) || return
    shadow = shadows.names[s.array]
    is_active(b, s.value) && give!(w, s.value, write!(b, getindex, shadow, s.index...))
    # What stood there before the write has no part in the result.
    push!(b.steps, Store(shadow, zero(eltype(b.types[shadow])), s.index, false))
    # A column of `columns` is written once, so what is handed to it is read once.
    is_column(s) && return (push!(shadows.unread, last(b.steps)); nothing)
    s.array in shadows.written_once && w.inside.depth == 1 && length(s.index) == 1 && steps_ahead(w, only(s.index)) !== nothing &&
        push!(shadows.unread, last(b.steps))
    nothing
end
"""
The arrays that one step of `steps` writes into, and whose first entries do not move.
If the step writes another entry in every pass, no earlier write asks for its shadow.
"""
function written_once(b::Builder, steps)
    writes = Dict{Symbol,Int}()
    each_step(s -> s isa Union{Store,StoreAll} && (writes[s.array] = get(writes, s.array, 0) + (s isa Store && !s.adds ? 1 : 2)), steps)
    Set{Symbol}(x for (x, n) in writes if n == 1 && first_entries_rest(b, get(b.definitions, x, nothing)))
end
first_entries_rest(b::Builder, s) = s isa Statement && (any(f -> f === s.f, (zeros, ones, similar)) || s.f === fill && !is_active(b, s.args[1]))
# Without the steps `unread`, a shadow that nothing else writes into is the cotangent it starts from.
function without_unread!(back, unread)
    isempty(unread) && return
    filter!(a -> !(a in unread), back)
    each_step(s -> s isa Loop && filter!(a -> !(a in unread), s.body.steps), back)
    changed = stored_arrays(back)
    for (k, s) in enumerate(back)
        s isa Written && s.expression isa Expr && s.expression.args[1] == GlobalRef(Base, :copy) && !(s.name in changed) || continue
        c = s.expression.args[2]
        c isa Symbol && !(c in changed) && (back[k] = Written(s.name, c, false))
    end
end

# --- a loop -------------------------------------------------------------------------

"""
Whether the carried value `j` of a loop only adds up: each pass adds something to it
and nothing else reads it, also where a branch or a loop inside this one does the
adding. Its cotangent is then the same in every pass.
"""
function adds_up(b::Builder, l::Loop, j::Int)
    reads = Dict{Symbol,Int}()
    foreach(s -> count_names!(reads, s), l.body.steps)
    foreach(a -> count_names!(reads, a), l.body.results)
    made = Dict{Symbol,Any}()
    each_step(s -> foreach(n -> made[n] = s, results_of(s)), l.body.steps)
    # How often the carried value is read on the way to `a`, 0 where `a` is not a sum with it.
    function read_for(a)
        a isa Symbol || return 0
        a === l.carried[j] && return 1
        s = get(made, a, nothing)
        get(reads, a, 0) == 1 && is_number(b.types[a]) || return 0
        if s isa Choice
            k = findfirst(==(a), s.names)
            taken = Any[block.results[k] for block in (s.yes, s.no) if !never(b, block.results[k])]
            counts = Int[read_for(x) for x in taken]
            return any(iszero, counts) ? 0 : sum(counts)
        elseif s isa Loop
            k = findfirst(==(a), s.finals)
            return k !== nothing && adds_up(b, s, k) ? read_for(s.seeds[k]) : 0
        end
        s isa Statement && !s.dotted || return 0
        s.f === (+) ? maximum(read_for, s.args) : s.f === (-) && length(s.args) == 2 ? read_for(s.args[1]) : 0
    end
    get(reads, l.carried[j], 0) > 0 && read_for(l.body.results[j]) == reads[l.carried[j]]
end

function hand_back!(w::Sweep, l::Loop)
    b, inside = w.b, w.inside::Inside
    shadows = inside.shadows
    given = Any[f in b.active ? total!(w, f) : nothing for f in l.finals]
    reached = Bool[c !== nothing for c in given]
    any(reached) || any(x -> haskey(shadows.names, x), stored_arrays(l.body.steps)) || return
    for (j, a) in enumerate(l.finals)
        reached[j] && !is_number(b.types[a]) && refuse("a loop that carries a ", b.types[a])
    end
    sums = Bool[adds_up(b, l, j) for j in eachindex(l.finals)]
    stored = stored_arrays(l.body.steps)
    # The derivatives of a single sum can be added up while the sum is, before its own
    # cotangent is known, and multiplied by that afterwards.
    unit = count(reached) == 1 && all(j -> !reached[j] || sums[j] && !(given[j] isa Number), eachindex(sums))
    local arm::Sweep, own::Set{Symbol}, slopes::Dict{Int,Symbol}, there::Set{Symbol}
    while true
        own = union!(names_made(l.body.steps), l.carried, (l.position,))::Set{Symbol}
        saved, had = snapshot(b), (copy(shadows.names), copy(shadows.early))
        there = Set{Symbol}(keys(b.types))::Set{Symbol}
        arm = Sweep(nested(b), Inside(shadows, own, copy(l.body.steps), inside.depth + 1, l, written_after(inside, l),
            union!(made_before(inside, l), l.carried, (l.position,))))
        slopes = Dict{Int,Symbol}()
        for j in findall(reached)
            c = unit ? 1 : given[j]
            if !sums[j]
                c = slopes[j] = fresh!(b, string(l.carried[j], "_bar"))
                b.types[c] = b.types[l.carried[j]]
            end
            give!(arm, l.body.results[j], c)
        end
        backwards!(arm, l.body.steps)
        more = Bool[!reached[j] && haskey(arm.whole, x) for (j, x) in enumerate(l.carried)]
        late = Symbol[x for x in keys(shadows.names) if x in stored && !haskey(had[1], x)]
        # A loop inside may have joined what it adds to its own passes on the way forward.
        arrays = unit && (!isempty(stored_arrays(arm.b.steps)) ||
            !isdisjoint(stored_arrays((arm.inside::Inside).forward), values(shadows.names)) ||
            any(x -> !(x in own) && !is_number(b.types[x]), keys(arm.whole)))
        any(more) || !isempty(late) || arrays || break
        # What is added to an array, or handed to a factorization, would need another pass.
        unit = false
        # An earlier pass has a cotangent of its own through these.
        restore!(b, saved)
        merge!(empty!(shadows.names), had[1])
        copy!(shadows.early, had[2])
        reached .|= more
        foreach(x -> shadow!(w, x), late)
    end
    pass = LoopReverse(w, arm, l, Set{Symbol}(values(slopes)), there)
    for (j, c) in sort!(collect(slopes); by = first)
        T = b.types[c]
        next = total!(arm, l.carried[j])
        next = next === nothing ? zero(T) : next isa Number ? T(next) : atom_type(b, next) === T ? next :
            write!(arm.b, convert, type_name(T), next)
        carry!(pass, c, given[j] === nothing ? zero(T) : start!(b, T, given[j]), next, string(l.finals[j], "_bar"))
    end
    # What the passes hand to values from outside.
    outside = sort!(unique(Symbol[x for d in (arm.whole, arm.entries) for x in keys(d) if !(x in own)]))
    after = Any[]
    came_from = Dict{Symbol,Any}(x => moved_from(b, x) for x in outside if is_number(b.types[x]))
    for x in outside
        haskey(came_from, x) || (push!(arm.b.steps, StoreAll(shadow!(w, x), total!(arm, x))); continue)
        # `w` and `1 - w` get one sum. The slope of `w` is the difference of theirs, which is
        # far smaller than the two in a mixture of parts that are alike: of two sums, the
        # difference would have lost its digits.
        origin, _ = came_from[x]
        alike = Symbol[y for y in outside if haskey(came_from, y) && first(came_from[y]) === origin]
        if length(alike) == 1
            running_sums!(after, pass, x, total!(arm, x))
        elseif x === first(alike)
            totals = Any[total!(arm, y) for y in alike]
            S = with_bits_of(b, b.types[origin], totals...)
            parts = Any[last(came_from[y]) ? negative!(arm.b, S, c) : c for (y, c) in zip(alike, totals)]
            running_sums!(after, pass, origin, foldl((a, c) -> plus!(arm.b, S, a, c), parts); joined = true)
        end
    end
    finish!(pass, unit ? Any[] : given)
    for (j, seed) in enumerate(l.seeds)
        reached[j] && give!(w, seed, sums[j] ? given[j] : pass.ends[slopes[j]])
    end
    for (x, c, factors) in after
        unit && (factors = Any[(*, given[findfirst(reached)]), factors...])
        T = with_bits_of(b, b.types[x], c, last.(factors)...)
        for (f, a) in Iterators.reverse(factors)
            c = f === (*) ? times!(b, T, c, a) : f === (/) ? over!(b, T, c, a) : negative!(b, T, c)
        end
        # Without a pass nothing is handed back, whatever the factors are.
        isempty(factors) || c isa Number || (c = write!(b, if_any, l.passes, c))
        give!(w, x, c)
    end
end

"""
The number that `x` is but for its sign and a number added to it, as `w` for `1 - w`, and
whether its sign is turned.
"""
function moved_from(b::Builder, x::Symbol)
    s = get(b.definitions, x, nothing)
    s isa Statement && !s.dotted && is_one_of(s.f, (+, -)) || return x, false
    moving = findall(a -> is_active(b, a), s.args)
    length(moving) == 1 && length(s.args) <= 2 || return x, false
    a = s.args[only(moving)]
    a isa Symbol && b.types[a] === b.types[x] || return x, false
    origin, turned = moved_from(b, a)
    origin, turned ⊻ (s.f === (-) && only(moving) == length(s.args))
end

"""
The reverse of the loop `loop` while it is put together: what it carries, and what each
pass runs. `there` are the names there were before the reverse of a pass was written.
"""
struct LoopReverse
    w::Sweep
    arm::Sweep
    loop::Loop
    slopes::Set{Symbol}
    there::Set{Symbol}
    carried::Vector{Symbol}
    seeds::Vector{Any}
    next::Vector{Any}
    finals::Vector{Symbol}
    # What a slope is after the last pass.
    ends::Dict{Symbol,Symbol}
end
LoopReverse(w, arm, loop, slopes, there) =
    LoopReverse(w, arm, loop, slopes, there, Symbol[], Any[], Any[], Symbol[], Dict{Symbol,Symbol}())

function carry!(pass::LoopReverse, name::Symbol, seed, next, base)
    b = pass.w.b
    final = fresh!(b, base)
    b.types[final] = b.types[name]
    push!(pass.carried, name)
    push!(pass.seeds, seed)
    push!(pass.next, next)
    push!(pass.finals, final)
    pass.ends[name] = final
    final
end

"""
Write `x + a * b` as `muladd(a, b, x)` in the steps of a pass on the way back, where
nothing else reads the product. That is one instruction instead of two. The steps of the
way forward stay as their author wrote them, so the kernel's value does not change.
"""
function joined!(pass::LoopReverse)
    b, steps = pass.arm.b, pass.arm.b.steps
    uses = Dict{Symbol,Int}()
    foreach(s -> count_names!(uses, s), steps)
    foreach(a -> count_names!(uses, a), pass.next)
    computes(s, f, T) = s isa Statement && s.f === f && !s.dotted && length(s.args) == 2 && all(a -> atom_type(b, a) === T, s.args)
    negated(a, T) = (n = fresh!(b, :minus); b.types[n] = T; b.definitions[n] = Statement(n, -, GlobalRef(Base, :-), Any[a], false))
    for s in copy(steps)
        T = s isa Statement ? b.types[s.name] : Any
        T <: AbstractFloat && (computes(s, +, T) || computes(s, -, T)) || continue
        products = [findfirst(p -> computes(p, *, T) && p.name === a && uses[a] == 1, steps) for a in s.args]
        k = findlast(!isnothing, products)
        (k === nothing || runs_an_own_method(b, muladd, Any[T, T, T])) && continue
        (x, y), other = steps[products[k]].args, s.args[3-k]
        new = Any[]
        if s.f === (-)
            push!(new, negated(k == 1 ? other : x, T))
            k == 1 ? (other = new[1].name) : (x = new[1].name)
        end
        joined = b.definitions[s.name] = Statement(s.name, muladd, GlobalRef(Base, :muladd), Any[x, y, other], false)
        push!(new, joined)
        deleteat!(steps, products[k])
        at = findfirst(step -> step === s, steps)
        splice!(steps, at:at, new)
    end
end

"""
A slope that each pass multiplies at its end and adds to in the next one is carried as
its two factors: `muladd(a, b, c)` is one instruction where `x = a * b` and then `x + c`
are two that wait for each other, and the passes wait for the slope. Returns the slopes
to be multiplied after the loop, each with its factors.
"""
function in_factors!(pass::LoopReverse)
    b, steps, split = pass.arm.b, pass.arm.b.steps, Any[]
    uses = Dict{Symbol,Int}()
    foreach(s -> count_names!(uses, s), steps)
    foreach(a -> count_names!(uses, a), pass.next)
    for slope in sort!(collect(pass.slopes))
        T, k = b.types[slope], findfirst(==(slope), pass.carried)
        computes(s, f) = s isa Statement && s.f === f && !s.dotted && length(s.args) == 2 && all(a -> atom_type(b, a) === T, s.args)
        product = findfirst(s -> computes(s, *) && s.name === pass.next[k], steps)
        sum = findfirst(s -> (computes(s, +) || computes(s, -) && s.args[1] === slope) && slope in s.args, steps)
        T <: AbstractFloat && product !== nothing && sum !== nothing && uses[slope] == 1 && !runs_an_own_method(b, muladd, Any[T, T, T]) || continue
        factors, s = steps[product].args, steps[sum]
        other = s.args[s.args[1] === slope ? 2 : 1]
        names = map(side -> (n = fresh!(b, string(slope, side)); b.types[n] = T; n), ("_left", "_right"))
        added = s.f === (-) ? Statement(fresh!(b, :minus), -, GlobalRef(Base, :-), Any[other], false) : nothing
        added === nothing || (b.types[added.name] = T; b.definitions[added.name] = added; other = added.name)
        joined = b.definitions[s.name] = Statement(s.name, muladd, GlobalRef(Base, :muladd), Any[names..., other], false)
        steps[sum] = joined
        added === nothing || insert!(steps, sum, added)
        uses[pass.next[k]] == 1 && filter!(s -> !(s isa Statement && s.name === pass.next[k]), steps)
        seed, final = pass.seeds[k], pass.finals[k]
        foreach(list -> deleteat!(list, k), (pass.carried, pass.seeds, pass.next, pass.finals))
        ends = Any[carry!(pass, n, start, a, string(n)) for (n, start, a) in zip(names, (seed, one(T)), factors)]
        push!(split, (final, ends))
    end
    split
end

# Whether `a` can have another value in each pass: all but the names from outside, which
# were there before and which the pass does not make.
varies(pass::LoopReverse, a) = a isa Symbol && (a in pass.arm.inside.own || !(a in pass.there))

"What `a` is outside the loop, where its value is the same in every pass, or `nothing`."
function outside_loop!(pass::LoopReverse, a)
    varies(pass, a) || return a
    b = pass.w.b
    (a in pass.loop.carried || a === pass.loop.position || a in pass.slopes) && return nothing
    s = get(b.definitions, a, nothing)
    s isa Statement && is_one_of(s.f, NEVER_THROWS) && is_number(b.types[a]) && all(is_number, Type[atom_type(b, x) for x in s.args]) ||
        return nothing
    args = Any[outside_loop!(pass, x) for x in s.args]
    any(isnothing, args) ? nothing : call!(b, s.f, s.ref, args)
end

"What `a` is without its sign and the factors that are the same in every pass."
function varying_part(pass::LoopReverse, a)
    s = made_by(pass.w.b, a)
    s === nothing && return a
    fixed(k) = outside_loop!(pass, s.args[k]) !== nothing
    s.f === (*) && length(s.args) == 2 ? (fixed(1) ? varying_part(pass, s.args[2]) : fixed(2) ? varying_part(pass, s.args[1]) : a) :
        s.f === (/) && fixed(2) || s.f === (-) && length(s.args) == 1 ? varying_part(pass, s.args[1]) : a
end

# The type in which a slope of type `T` is computed from `parts`: with the bits of all of them,
# also where `T` has fewer. What is too small or too large for `T` on the way may not be so
# after the next factor.
with_bits_of(b::Builder, T::Type, parts...) = mapreduce(promote_type, parts; init = T) do a
    S = a === nothing ? T : eltype(atom_type(b, a))
    S <: AbstractFloat ? S : T
end

# Whether the passes of the density read `z` for its square alone. A slope with `z` in it
# comes from that square then, and not from a product that is there where the square is 0.
function only_squared(l::Loop, z)
    reads, squares = Dict{Symbol,Int}(), Dict{Symbol,Int}()
    foreach(s -> count_names!(reads, s), l.body.steps)
    foreach(a -> count_names!(reads, a), l.body.results)
    foreach(s -> is_square(s, z) && count_names!(squares, s), l.body.steps)
    0 < get(squares, z, 0) == get(reads, z, 0)
end
is_square(s, z) = s isa Statement && !s.dotted && !isempty(s.args) && s.args[1] === z &&
    (s.f === abs2 || s.f === (^) && s.args[2] === 2 || s.f === (*) && length(s.args) == 2 && s.args[2] === z)
# The density's own sum of `z^2 / 2` or `-z^2 / 2` and of nothing else, from 0 on: its name
# and what it takes to be the sum of `z^2`. Or `nothing`.
function sum_of_halves(pass::LoopReverse, z, T::Type)
    b, l = pass.w.b, pass.loop
    for (k, result) in enumerate(l.body.results)
        s = result isa Symbol ? get(b.definitions, result, nothing) : nothing
        b.types[l.finals[k]] === T && is_zero(l.seeds[k]) && s isa Statement && is_one_of(s.f, (+, -)) &&
            length(s.args) == 2 && s.args[1] === l.carried[k] || continue
        times = squares_in(b, s.args[2], z)
        times in (2, -2) && return l.finals[k], s.f === (-) ? -times : times
    end
end
# What `x` has to be multiplied with to be `z^2`, if that is a power of two.
function squares_in(b::Builder, x, z)
    s = x isa Symbol ? get(b.definitions, x, nothing) : nothing
    is_square(s, z) && return 1
    s isa Statement && !s.dotted || return nothing
    # Not `true` or `π`, which `ispow2` does not take, nor `UInt64(2)`, whose `-` wraps around.
    power(a) = a isa Union{Base.BitSigned,Base.IEEEFloat} && ispow2(abs(a))
    s.f === (-) && length(s.args) == 1 && return times_of(squares_in(b, s.args[1], z), -1)
    s.f === (/) && power(s.args[2]) && return times_of(squares_in(b, s.args[1], z), s.args[2])
    s.f === (*) && length(s.args) == 2 || return nothing
    k = findfirst(power, s.args)
    k === nothing ? nothing : times_of(squares_in(b, s.args[3-k], z), inv(s.args[k]))
end
times_of(times, a) = times === nothing ? nothing : times * a
# Whether something that the pass hands on or stores reads `a`, as far as it is written.
function stays_in(pass::LoopReverse, a)
    steps = pass.arm.b.steps
    read = union!(Set{Symbol}(x for x in pass.next if x isa Symbol), stored_arrays(steps))
    needed_steps!(read, steps)
    a in read
end

"""
The number `x` from outside gets `c` from every pass. Adds to `after` the sums of
what differs from pass to pass, each with `x` and with the factors and signs that
it is still to be given. A `joined` one is small beside its two sides, so it stays one sum
also where one side is the same in every pass.
"""
function running_sums!(after, pass::LoopReverse, x::Symbol, c, factors = Any[]; joined::Bool = false)
    b, T = pass.w.b, pass.w.b.types[x]
    # It is the same in every pass, up to how many there are.
    same = outside_loop!(pass, c)
    same === nothing ||
        return push!(after, (x, times!(b, T, same isa Number ? with_bits_of(b, T, same)(same) : same, pass.loop.passes), Any[factors..., (*, 1)]))
    s = made_by(b, c)
    fixed(a) = outside_loop!(pass, a)
    if s !== nothing && s.f === (*) && length(s.args) == 2
        # `z * (z / y)` as `z^2 / y`, unless the pass needs `z / y` for something else. Only
        # where it comes from the square in the density: any other can be 0 or infinite where
        # the value and the slope are neither. Halves are added up, as in the density: their
        # sum is not too large where its own is not.
        for (z, quotient) in (s.args, reverse(s.args))
            of = made_by(b, quotient)
            of !== nothing && of.f === (/) && of.args[1] === z && fixed(of.args[2]) !== nothing &&
                b.types[z] === T && only_squared(pass.loop, z) && !stays_in(pass, quotient) && is_a_square(b, z) || continue
            behind(times) = Any[factors..., (*, times), (/, fixed(of.args[2]))]
            own = sum_of_halves(pass, z, T)
            own === nothing || return push!(after, (x, own[1], behind(own[2])))
            return add_up!(after, pass, x, write!(pass.arm.b, /, times!(pass.arm.b, T, z, z), 2), behind(2))
        end
        k = findfirst(a -> fixed(a) !== nothing, s.args)
        k === nothing || return running_sums!(after, pass, x, s.args[3-k], Any[factors..., (*, fixed(s.args[k]))]; joined)
    elseif s !== nothing && s.f === (/)
        fixed(s.args[2]) === nothing || return running_sums!(after, pass, x, s.args[1], Any[factors..., (/, fixed(s.args[2]))]; joined)
    elseif s !== nothing && s.f === (-) && length(s.args) == 1
        return running_sums!(after, pass, x, only(s.args), Any[factors..., (-, nothing)]; joined)
    elseif s !== nothing && is_one_of(s.f, (+, -)) && length(s.args) == 2 &&
            (!joined && any(a -> fixed(a) !== nothing, s.args) || allequal(varying_part(pass, a) for a in s.args))
        running_sums!(after, pass, x, s.args[1], factors; joined)
        return running_sums!(after, pass, x, s.args[2], s.f === (-) ? Any[factors..., (-, nothing)] : factors; joined)
    end
    add_up!(after, pass, x, c, factors)
end
function add_up!(after, pass::LoopReverse, x::Symbol, c, factors)
    b = pass.w.b
    T = with_bits_of(b, b.types[x], c)
    # Two values can get the same sum, up to their factors.
    for (k, a) in enumerate(pass.next)
        s = get(b.definitions, a, nothing)
        s isa Statement && s.f === (+) && s.args[1] === pass.carried[k] && s.args[2] === c && !(pass.carried[k] in pass.slopes) &&
            b.types[pass.finals[k]] === T && return push!(after, (x, pass.finals[k], factors))
    end
    name = fresh!(b, string(x, "_sum"))
    b.types[name] = T
    next = write!(pass.arm.b, +, name, c)
    b.types[next] === T || (next = write!(pass.arm.b, convert, type_name(T), next))
    push!(after, (x, carry!(pass, name, zero(T), next, string(x, "_bar")), factors))
end

"""
Write the reverse of the loop. Where the passes do not depend on each other going
back, it becomes part of the loop itself. Else a loop from the last pass to the
first follows, and the loop keeps what that one cannot read or compute again.
"""
function finish!(pass::LoopReverse, given)
    w, arm, l = pass.w, pass.arm, pass.loop
    b, inside = w.b, w.inside::Inside
    # The steps of an arm are a copy, so a loop put into them would be lost.
    inside.loop === nothing && inside.depth > 0 && refuse("a loop inside a branch")
    split = in_factors!(pass)
    joined!(pass)
    at = findfirst(s -> s === l, inside.forward)
    if isempty(pass.slopes) && moved_forward!(w, arm, at, given)
        at = findfirst(s -> s === l, inside.forward)
        run_once!(arm.inside.forward, arm.b.steps, Set{Symbol}(a for a in pass.next if a isa Symbol), inside.shadows.came_from)
        inside.forward[at] = Loop(l.position, l.passes, [l.carried; pass.carried], Any[l.seeds; pass.seeds],
            [l.finals; pass.finals], Block(Any[arm.inside.forward; arm.b.steps], Any[l.body.results; pass.next]), l.kept, l.counter)
        union!(inside.own, pass.finals)
        return
    end
    read = union!(names_read(arm.b.steps), Symbol[a for a in pass.next if a isa Symbol])
    again, kept, rooms = brought_back!(arm, read)
    splice!(inside.forward, at:at-1, rooms)
    at += length(rooms)
    union!(inside.own, names_made(rooms))
    inside.forward[at] = Loop(l.position, l.passes, l.carried, l.seeds, l.finals,
        Block(arm.inside.forward, l.body.results), [l.kept; kept], l.counter)
    union!(inside.own, first.(kept))
    push!(b.steps, Loop(l.position, l.passes, pass.carried, pass.seeds, pass.finals,
        Block(Any[again; arm.b.steps], pass.next), Tuple{Symbol,Symbol}[], fresh!(b, :back)))
    for (final, factors) in split
        made = b.definitions[final] = Statement(final, *, GlobalRef(Base, :*), factors, false)
        push!(b.steps, made)
    end
end

"""
Put the way back through a branch behind the branch's own steps in the pass, so that
its condition and its arm run once. `back` are the steps of the way back of a pass that
follows its `forward` steps at once, `read` what else reads them, and `came_from` the
branch of each way back. Another branch with the same condition will not do: an entry
that the arm reads may be written between the two. Only for a branch whose way back reads
nothing that is made after the branch.
"""
function run_once!(forward, back, read::Set{Symbol}, came_from)
    for c in filter(s -> s isa Choice, back)
        at = findfirst(s -> s === get(came_from, c, nothing), forward)
        at === nothing && continue
        # The way back began as a copy of the branch. A branch inside it was copied too.
        begins(a, b) = length(a.steps) <= length(b.steps) && all(k -> a.steps[k] === b.steps[k], eachindex(a.steps))
        begins(forward[at].yes, c.yes) && begins(forward[at].no, c.no) || continue
        others = filter(s -> s !== c, back)
        isdisjoint(names_from_outside(c), union!(names_made(@view forward[at:end]), names_made(others))) || continue
        s, needed = forward[at], union(read, map(names_from_outside, others)...)
        k = findall(in(needed), c.names)
        joined(a, b) = Block(b.steps, Any[a.results; b.results[k]], a.sizes)
        forward[at] = Choice(Symbol[s.names; c.names[k]], s.condition, joined(s.yes, c.yes), joined(s.no, c.no))
        filter!(s -> s !== c, back)
    end
end

# The reverse of a pass can run right after the pass when it only adds to shadows
# that exist by then, of arrays that nothing writes into later: such a write takes
# what was added so far. The cotangents it starts from have to be known before the
# loop. The steps that compute those move there.
function moved_forward!(w::Sweep, arm::Sweep, at::Int, given)
    inside = w.inside::Inside
    shadows = inside.shadows
    changes = written_after(inside, inside.forward[at])
    early = Set{Symbol}(shadows.names[x] for x in shadows.early if !(x in changes))
    fits = shadows.one_region || isempty(stored_arrays(arm.b.steps)) && !any(c -> c isa Symbol, given)
    each_step(arm.b.steps) do s
        s isa Store && (fits &= s.adds)
        s isa Union{Store,StoreAll} && (fits &= s.array in early)
    end
    # Of a name that is not among these and that no step here makes, such as the slope
    # that the way back of a loop around this one carries, nothing says when it is made.
    before = setdiff!(made_before(inside, inside.forward[at]), values(shadows.names), shadows.written)
    moved = Any[]
    function known(a)
        a isa Symbol && !(a in before) || return true
        k = findfirst(s -> a in results_of(s), w.b.steps)
        k === nothing && return false
        s = w.b.steps[k]
        s in moved && return true
        s isa Statement && all(known, s.args) || return false
        push!(moved, s)
        true
    end
    fits && all(c -> c === nothing || known(c), given) || return false
    filter!(s -> !(s in moved), w.b.steps)
    splice!(inside.forward, at:at-1, moved)
    union!(inside.own, names_made(moved))
    true
end

# --- what the reverse reads of a pass ---------------------------------------------------

# What costs less to compute again than to keep.
const AGAIN = Any[+, -, *, abs, <, <=, >, >=, ==, !=, !, &, |, iszero, isnan, zero, one, ifelse, min, max, convert,
    length, size, axes, eachindex, firstindex, lastindex, first, last, (:)]
# Of whole numbers these are as cheap.
const AGAIN_WHOLE = Any[rem, mod, div, fld, cld, mod1, fld1]
# How many of these it may take to have one value again.
const MOST_AGAIN = 6

"""
The steps that give the reverse of a pass the values `read` of the pass, and the
values that have to be kept for them, each with the array it is kept in. Data is
read again, and so is an entry of an array that nobody has written since; a value
that takes few operations is computed again.
"""
function brought_back!(w::Sweep, read::Set{Symbol})
    b, inside = w.b, w.inside::Inside
    l, forward, written = inside.loop::Loop, inside.forward, inside.shadows.written
    made = Dict{Symbol,Any}(n => s for s in forward for n in results_of(s))
    known = Set{Symbol}((l.position,))
    steps, kept, rooms = Any[], Tuple{Symbol,Symbol}[], Any[]
    function runs_again(s::Statement)
        # What the pass has written into since is no longer what this step gave.
        s.name in written && return false
        (s.f === getindex || is_a_view(s.f)) && return stays_readable(w, s)
        any(f -> f === s.f, (length, size, axes, eachindex, firstindex, lastindex)) && return true
        cheap = s.f isa Type || any(f -> f === s.f, AGAIN) || s.f === (^) && s.args[2] isa Int && 0 <= s.args[2] <= 3 ||
            any(f -> f === s.f, AGAIN_WHOLE) && all(a -> atom_type(b, a) <: Integer, s.args)
        cheap && !any(in(written), s.args)
    end
    # A part of an array that the pass itself makes, `x[2:end]`: that array is brought back too.
    is_whole_again(s) = first(s.args) in w.inside.shadows.passing && !any(in(written), s.args)
    # Add to `new` the steps that compute `a`, or say that they are too many.
    function again!(new, a)
        a isa Symbol && !(a in known) && !any(s -> a in results_of(s), new) || return true
        s = get(made, a, nothing)
        s === nothing && return a in w.inside.before && !(a in l.carried)
        s isa Statement || return false
        runs_again(s) && all(x -> again!(new, x), s.args) && length(new) < MOST_AGAIN || return false
        push!(new, s)
        true
    end
    # Bring back what the step `s` of this pass reads. The rest is there from before the loop.
    function bring_args!(s, args)
        for x in args
            x isa Symbol && !(x in known) && !(x in results_of(s)) || continue
            haskey(made, x) || x in l.carried ? bring!(x) :
                x in w.inside.before || refuse("a loop that reads `", x, "` in a pass and computes it later")
        end
    end
    function bring!(a)
        new = Any[]
        s = get(made, a, nothing)
        column = is_array(b.types[a]) ? stored_column(forward, a) : nothing
        if column !== nothing
            bring_args!(column, column.args[3:3])
            push!(steps, column)
        elseif again!(new, a)
            append!(steps, new)
            union!(known, names_made(new))
        elseif !(b.types[a] <: AbstractFloat) && s isa Statement && runs_again(s)
            # A condition or an index: rather than it, the numbers it comes from are kept.
            bring_args!(s, s.args)
            push!(steps, s)
        elseif is_array(b.types[a]) && s isa Statement && makes_again(s.f) && !(a in written) &&
                (s.f === getindex ? stays_readable(w, s) || is_whole_again(s) : !any(in(written), s.args))
            column = is_costly(b, made, a) ? keep_column!(w, rooms, l, a, length_before(w, rooms, a)) : nothing
            column === nothing || return (append!(steps, column); push!(known, a))
            # An array of the pass is made again from the numbers and arrays it comes from.
            bring_args!(s, s.args)
            push!(steps, s)
        else
            keep!(b, steps, kept, l, a)
        end
        # Steps on the way to a value that takes too many (`new`) are not run, so they
        # are not known.
        push!(known, a)
    end
    order = Symbol[l.carried..., (n for s in forward for n in results_of(s))...]
    for a in order
        a in read || continue
        s = get(made, a, nothing)
        if s isa Loop && is_array(b.types[a])
            a in known && continue
            # What a loop inside this one keeps of its passes is kept for all passes of this
            # one, if the room it takes is known before.
            wanted = Symbol[n for n in results_of(s) if n in read]
            if w.inside.depth == 1 && all(n -> n in first.(s.kept), wanted) && (n = before!(w, rooms, s.passes)) !== nothing
                kept_columns = Any[keep_column!(w, rooms, l, x, n) for x in wanted]
                if !(nothing in kept_columns)
                    foreach(new -> append!(steps, new), kept_columns)
                    union!(known, wanted)
                    continue
                end
            end
            # Else it runs again, with what it reads.
            needs = needed_steps!(Set{Symbol}(n for n in results_of(s) if n in read), Any[s])
            bring_args!(s, sort!(collect(union(Set{Symbol}(), map(names_from_outside, needs)...))))
            foreach(again -> check_read_again(w, s, again), needs)
            append!(steps, needs)
            union!(known, results_of(s))
            continue
        end
        bring!(a)
    end
    steps, kept, rooms
end
function keep!(b::Builder, steps, kept, l::Loop, a::Symbol)
    T = b.types[a]
    is_number(T) && isbitstype(T) || refuse("a loop whose reverse needs a ", T, " from every pass")
    array = fresh!(b, string(a, "_kept"))
    b.types[array] = Vector{T}
    b.definitions[array] = AsLongAs(l.passes)
    push!(kept, (array, a))
    push!(steps, Written(a, Expr(:ref, array, l.position), false))
end

"Whether what the step `s` of a pass read is still in its array when the loop runs backwards."
function stays_readable(w::Sweep, s::Statement)
    x, shadows = s.args[1], w.inside.shadows
    x in shadows.passing && return false
    # A list of indices that is written into after `x[k]` says other entries by then.
    lists = Any[i for i in s.args[2:end] if i isa Symbol && i in shadows.written]
    isempty(lists) || isdisjoint(lists, written_after(w.inside, s)) || return false
    # A column of `columns` is written once, before anything reads it.
    is_columns(w.b, x) || !(x in shadows.written) || !(x in written_after(w.inside, s)) || keeps_entry(w, s, s)
end
"""
Whether no later pass changes the entry that `read` reads, in the step `step` of a
pass. An array written at `i + w` in pass `i` keeps an entry `i + c` with `c < w`
from then on, and with `c == w` once it has been written.
"""
function keeps_entry(w::Sweep, step, read::Statement)
    x, inside = read.args[1], w.inside
    inside.loop !== nothing && !(x in inside.rewritten) &&
        (length(read.args) == 2 || length(read.args) == 3 && is_columns(w.b, x)) || return false
    writes = findall(a -> x in stored_arrays((a,)), inside.forward)
    length(writes) == 1 && inside.forward[only(writes)] isa Store || return false
    to, from = steps_ahead(w, last(inside.forward[only(writes)].index)), steps_ahead(w, last(read.args))
    (to === nothing || from === nothing || first(to) !== first(from)) && return false
    last(from) < last(to) || last(from) == last(to) && findfirst(a -> a === step, inside.forward) > only(writes)
end
"""
What the index `a` counts from, and how far it is ahead of the position of the pass
from there: `(base, steps)`, where `base` is a name that has one value in all passes
or `nothing`. Or `nothing` for another kind of index.
"""
function steps_ahead(w::Sweep, a)
    b, position, ahead = w.b, w.inside.loop.position, 0
    while a !== position
        s = a isa Symbol ? get(b.definitions, a, nothing) : nothing
        s isa Statement && is_one_of(s.f, (+, -)) && length(s.args) == 2 || return nothing
        x, n = s.args
        # The variable of a loop over `a:b` is the position plus `a - 1`.
        x === position && n isa Symbol && s.f === (+) &&
            return n in w.inside.own || !(n in w.inside.before) ? nothing : (n, ahead)
        x isa Int && s.f === (+) && ((x, n) = (n, x))
        n isa Int || return nothing
        ahead += s.f === (+) ? n : -n
        a = x
    end
    (nothing, ahead)
end

"""
Refuse the kernel when `again`, a step on the way back from `step`, reads what the
statement has written over since: the gradient would be wrong.
"""
function check_read_again(w::Sweep, step, again)
    changed = intersect!(written_after(w.inside, step), w.inside.shadows.written)
    isempty(changed) && return
    for (x, read) in reads_of(again)
        x in changed || continue
        read isa Statement && read.f === getindex && all(i -> atom_type(w.b, i) <: Integer, read.args[2:end]) &&
            keeps_entry(w, step, read) && continue
        refuse("an array whose values the gradient needs again after the statement has written over them; write into a copy")
    end
end
# The steps that the way back from `step` has added after the first `before`, and
# the arrays that it hands on as they are.
function check_reads(w::Sweep, step, before::Int)
    foreach(again -> check_read_again(w, step, again), w.b.steps[before+1:end])
    step isa Union{Statement,KnownStep} || return
    for a in step.args, c in (a isa Symbol ? get(w.whole, a, ()) : ())
        c isa Symbol && check_read_again(w, step, Statement(a, identity, c, Any[c], false))
    end
end
"The names whose values a step reads, each with the step inside it that does."
function reads_of(s::Statement)
    any(f -> f === s.f, (length, size, axes, zero)) ? Any[] : Any[(a, s) for a in s.args if a isa Symbol]
end
reads_of(s::Written) = Any[(x, s) for x in values_read!(Set{Symbol}(), s.expression)]
reads_of(s::Union{Store,StoreAll}) = Any[(a, s) for a in (s.value, s.index...) if a isa Symbol]
reads_of(s::Choice) = Any[(x, s) for x in values_read!(Set{Symbol}(), s.condition)] ∪ reads_of(s.yes) ∪ reads_of(s.no)
reads_of(s::Region) = reads_of(Block(s.steps, s.results))
reads_of(s::Loop) = reads_of(Block(s.body.steps, Any[s.body.results; s.seeds; Any[a for (_, a) in s.kept]]))
function reads_of(block::Block)
    needed = union!(stored_arrays(block.steps), Symbol[a for a in block.results if a isa Symbol])
    reads = Any[(a, nothing) for a in block.results if a isa Symbol]
    foreach(s -> append!(reads, reads_of(s)), needed_steps!(needed, block.steps))
    reads
end
values_read!(names, x) = names
values_read!(names, x::Symbol) = push!(names, x)
function values_read!(names, x::Expr)
    f = x.head in (:call, :.) ? x.args[1] : nothing
    name = f isa GlobalRef ? f.name : f
    # These ask for a size or a type only, the last one for that of its first array.
    name in (:length, :size, :zero, :zeros) && return names
    parts = name === :of_kind ? x.args[2].args[2:end] : f === nothing ? x.args : x.args[2:end]
    foreach(a -> values_read!(names, a), parts)
    names
end
