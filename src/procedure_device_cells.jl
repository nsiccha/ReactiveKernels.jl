# What a cell of a plate takes of an item's storage goes back after the cell, as after an
# entry of a comprehension (`ProceduresDevice.collected`). So an item needs the storage of
# its largest cell and not of all cells. Where a cell is a vector, that stays, right after
# the one before it. Here is only which names of the generated loop a later cell or the
# code after the loop may read; what holds arrays, `ProceduresDevice.after_cell` sees from
# the types, and a cell of numbers does nothing.

# --- names in code ----------------------------------------------------------------------

# The names that some code mentions; how often it assigns each; those that it declares,
# with whether that is always as a number; and those that it sets to `nothing`.
# `own` are names that the code around has for itself (`_bound_by`): an assignment to one
# of them reaches no other code.
_names_in(ex) = _names_in!((; mentioned = Set{Symbol}(), assigned = Dict{Symbol,Int}(), declared = Dict{Symbol,Bool}(), emptied = Set{Symbol}()), ex)
_names_in!(found, ex, own = ()) = found
_names_in!(found, name::Symbol, own = ()) = (push!(found.mentioned, name); found)
function _names_in!(found, ex::Expr, own = ())
    ex.head in (:quote, :inert) && return found
    bound = _bound_by(ex)
    isempty(bound) || (own = (own..., bound...))
    for a in _evaluated(ex)
        if ex.head === :local && !Meta.isexpr(a, :(=))
            number = Meta.isexpr(a, :(::), 2) && a.args[2] isa Type && a.args[2] <: Number
            for name in _targets(a)
                found.declared[name] = get(found.declared, name, true) && number
            end
        else
            _names_in!(found, a, own)
        end
    end
    for name in _assigned_by(ex)
        name in own && continue
        found.assigned[name] = get(found.assigned, name, 0) + 1
        ex.args[2] in (nothing, :nothing) && push!(found.emptied, name)
    end
    found
end
# The parts of `ex` that are code. In `(low = 1, high = 2)` the names are no variables.
_evaluated(ex::Expr) = ex.head in (:tuple, :parameters) ? Any[Meta.isexpr(a, :(=), 2) ? a.args[2] : a for a in ex.args] :
    ex.head === :kw ? ex.args[2:2] : ex.args
# The names that `ex` itself assigns, as in `x = 1`, `x::Int = 1`, `(x, y) = p` and `x += 1`.
_assigns(ex::Expr) = (head = String(ex.head); endswith(head, "=") && !startswith(head, "."))
_assigned_by(ex::Expr) = _assigns(ex) ? _targets(ex.args[1]) : Symbol[]
_targets(target) = target isa Symbol ? Symbol[target] : Meta.isexpr(target, :(::)) || Meta.isexpr(target, :...) ? _targets(target.args[1]) :
    Meta.isexpr(target, :tuple) || Meta.isexpr(target, :parameters) ? reduce(vcat, map(_targets, target.args); init = Symbol[]) : Symbol[]
# The code that has names of its own, and those names: what it binds, as a loop its index,
# and what it declares, unless code inside it has that for itself.
const _LOOPS = (:for, :while)
const _LATER = (:->, :function, :generator, :comprehension, :typed_comprehension, :flatten, :filter, :try)
_has_scope(ex::Expr) = ex.head in _LOOPS || ex.head === :let || _runs_later(ex)
# Code that runs at another time, any number of times, or not to its end.
_runs_later(ex::Expr) = ex.head in _LATER || ex.head === :(=) && (Meta.isexpr(ex.args[1], :call) || Meta.isexpr(ex.args[1], :where))
_bindings(ex) = Meta.isexpr(ex, :block) ? ex.args : Any[ex]
function _bound_by(ex::Expr)
    _has_scope(ex) || return Symbol[]
    reduce(append!, map(_locals, ex.args); init = _binds(ex))
end
function _binds(ex::Expr)
    of(a) = Meta.isexpr(a, :(=)) ? _targets(a.args[1]) : Meta.isexpr(a, :block) || Meta.isexpr(a, :filter) ? reduce(vcat, map(of, a.args); init = Symbol[]) : _targets(a)
    ex.head in (:for, :let, :->) ? of(ex.args[1]) : ex.head === :generator ? reduce(vcat, map(of, ex.args[2:end]); init = Symbol[]) : Symbol[]
end
# The names that `ex` declares, and with `all` also those that it assigns, both without the
# code in it that has names of its own.
_locals(ex, all = false) = Symbol[]
function _locals(ex::Expr, all = false)
    (ex.head in (:quote, :inert) || _has_scope(ex)) && return Symbol[]
    mine = ex.head === :local ? reduce(vcat, (_targets(Meta.isexpr(a, :(=)) ? a.args[1] : a) for a in ex.args); init = Symbol[]) :
        all ? _assigned_by(ex) : Symbol[]
    reduce(append!, (_locals(a, all) for a in _evaluated(ex)); init = mine)
end
# The statements of a loop's body, also of blocks in it.
_statements(ex) = Meta.isexpr(ex, :block) ? reduce(vcat, map(_statements, ex.args); init = Any[]) :
    ex isa LineNumberNode ? Any[] : Any[ex]

# --- what is read later -----------------------------------------------------------------

# For each loop over cells the names that the code after it may read, and for any loop
# those that a pass may read before it gives them a value. Code can stand in a kernel more
# than once, as a scan's step does: then all the places count.
struct _ReadLater
    after::IdDict{Expr,Set{Symbol}}
    again::IdDict{Expr,Set{Symbol}}
end
_ReadLater() = _ReadLater(IdDict{Expr,Set{Symbol}}(), IdDict{Expr,Set{Symbol}}())
function _read_later(ex)
    found = _ReadLater()
    _reads!(Set{Symbol}(), ex, found, Set{Symbol}(), true)
    found
end
# `live` are the names that are read after `ex` with the value they have there. It becomes
# those that are read from before `ex` on: the code is walked backwards, an assignment
# takes a name out and a reading puts it in. `next` are those that are read after a
# `continue` or a `break`. `note` says that `live` is all that comes after.
_reads!(live, ex, found, next, note) = live
_reads!(live, name::Symbol, found, next, note) = push!(live, name)
function _reads!(live, ex::Expr, found, next, note)
    walk(names, a, then = next) = _reads!(names, a, found, then, note)
    if ex.head in (:quote, :inert)
        return live
    elseif ex.head in (:break, :continue)
        return union!(live, next)
    elseif ex.head === :local
        foreach(a -> Meta.isexpr(a, :(=)) ? walk(live, a) : setdiff!(live, _targets(a)), reverse(ex.args))
        return live
    elseif ex.head in (:if, :elseif, :&&, :||, :comparison)
        ways = [walk(copy(live), a) for a in ex.args[2:end]]
        ex.head in (:if, :elseif) && length(ways) == 2 && empty!(live)
        return walk(union!(live, ways...), ex.args[1])
    elseif _runs_later(ex)
        union!(live, _names_in(ex).mentioned)
        note && foreach(a -> walk(copy(live), a, live), ex.args)
        return live
    elseif ex.head in _LOOPS
        again = _read_again!(found, ex)
        if note
            _over_cells(ex) && union!(get!(() -> Set{Symbol}(), found.after, ex), live)
            then = union(live, again)
            walk(copy(then), ex.args[2], then)
        end
        # A loop may run no time.
        union!(live, again)
        ex.head === :while || foreach(a -> Meta.isexpr(a, :(=)) && walk(live, a.args[2]), reverse(_bindings(ex.args[1])))
        return live
    elseif ex.head === :let
        # A name outside that has the name of one inside stays as it is.
        outside = intersect(live, _bound_by(ex))
        walk(live, ex.args[2])
        for a in reverse(_bindings(ex.args[1]))
            Meta.isexpr(a, :(=)) ? walk(live, a) : setdiff!(live, _targets(a))
        end
        return union!(live, outside)
    elseif _assigns(ex)
        walk(live, ex.args[1])
        ex.head === :(=) && setdiff!(live, _targets(ex.args[1]))
        return walk(live, ex.args[2])
    end
    foreach(a -> walk(live, a), reverse(_evaluated(ex)))
    live
end
function _read_again!(found, loop)
    haskey(found.again, loop) && return found.again[loop]
    names = _reads!(Set{Symbol}(), loop.args[2], found, Set{Symbol}(), false)
    found.again[loop] = loop.head === :while ? _reads!(names, loop.args[1], found, Set{Symbol}(), false) : setdiff!(names, _bound_by(Expr(:for, loop.args[1], nothing)))
end

# --- one loop over cells ----------------------------------------------------------------

# The plain loop over a plate's cells, and one that `@simd` has expanded.
_over_cells(ex) = Meta.isexpr(ex, :for, 2) ? Meta.isexpr(ex.args[1], :(=), 2) && ex.args[1].args[1] isa Symbol &&
        Meta.isexpr(ex.args[1].args[2], :call) && ex.args[1].args[2].args[1] == GlobalRef(@__MODULE__, :_plate_cells) :
    Meta.isexpr(ex, :while, 2) && any(s -> Meta.isexpr(s, :loopinfo), _statements(ex.args[2]))

# The names that a later cell or the code after the loop may read, each with the condition
# under which no later cell does, or `false`; and all names that have a value at the end of
# every cell. `nothing` when one of the first may be without a value. `sure` are the names
# that have one at the end of the loop's body, `outside` those that the code around the
# loop has: any other is new in each cell. `declared` are the kernel's (`_names_in`).
function _left_by_cell(loop, declared, later, sure, outside)
    body, names, own = _statements(loop.args[2]), _names_in(loop.args[2]), _locals(loop.args[2])
    # The first statement with each name.
    places = Dict{Symbol,Int}()
    for (k, s) in enumerate(body), name in _names_in(s).mentioned
        get!(places, name, k)
    end
    index = loop.head === :for ? loop.args[1].args[1] : nothing
    # The name that says that this is the first cell, and is `false` after it.
    flag = Meta.isexpr(body[end], :(=), 2) && body[end].args[2] === false ? body[end].args[1] : nothing
    # A number holds no array, nor does the flag or the place of a cell.
    no_array(name) = get(declared, name, false) || names.assigned[name] == 1 &&
        (name === flag || index !== nothing && any(s -> Meta.isexpr(s, :(=), 2) && s.args[1] === name && s.args[2] === index, body))
    left, valued = Pair{Symbol,Any}[], Symbol[]
    for name in sort!(collect(keys(names.assigned)))
        no_array(name) && continue
        stays = name in outside && !(name in own)
        when = stays ? _in_first_cell(body[places[name]], name, flag) : nothing
        given = name in sure || when !== nothing
        # The place of an inner plate's cell is `nothing` at first: a type of its own.
        given && !(name in names.emptied) && push!(valued, name)
        after = name in later.after[loop]
        stays && (after || name in later.again[loop]) || continue
        given || return nothing
        push!(left, name => (after || when === nothing ? false : when))
    end
    left, valued
end
# Whether statement `s` surely gives `name` a value in the first cell (`_authored_plate_schedule`):
# the part of its condition that says it does so in every cell, `false` where it has none,
# and `nothing` for any other statement.
function _in_first_cell(s, name, flag)
    flag !== nothing && Meta.isexpr(s, :if, 2) && _surely_assigns(s.args[2], name) || return nothing
    condition = s.args[1]
    condition === flag && return false
    Meta.isexpr(condition, :||, 2) || return nothing
    always, rest = condition.args
    always === flag && return false
    Meta.isexpr(rest, :||, 2) && rest.args[1] === flag || return nothing
    _asks_unconditional(always) && !(name in _reads!(Set{Symbol}(), s.args[2], _ReadLater(), Set{Symbol}(), false)) ? always : false
end
_surely_assigns(ex, name) = ex isa Expr && (name in _assigned_by(ex) || ex.head === :block && any(a -> _surely_assigns(a, name), ex.args) ||
    ex.head in (:if, :elseif) && length(ex.args) == 3 && all(a -> _surely_assigns(a, name), ex.args[2:3]))
_asks_unconditional(c) = c isa Expr && (c.head in (:&&, :||) ? all(_asks_unconditional, c.args) :
    c.head === :call && c.args[1] == GlobalRef(@__MODULE__, :_plate_unconditional_root))

# The arrays that a cell puts its results into, each with the place. `nothing` when it
# writes to another array, which is not its own, or to one of them twice.
function _filled_by_cell(loop)
    stores(s) = Meta.isexpr(s, :call, 4) && s.args[1] == GlobalRef(ProceduresDevice, :write_in!)
    found = Any[s.args[2] => s.args[4] for s in _statements(loop.args[2]) if stores(s)]
    names, own = first.(found), _names_in(loop.args[2]).assigned
    all_stores(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) ? reduce(append!, map(all_stores, ex.args); init = stores(ex) ? Any[ex.args[2]] : Any[]) : Any[]
    others = filter(a -> !haskey(own, a), all_stores(loop.args[2]))
    allunique(names) && length(others) == length(names) ? found : nothing
end
# Calls that take storage for what has no name in the cell, as in `sum(2 .* x)`.
_takes_storage(ex, callables) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && _calls_storage(ex.args[1], callables) || any(a -> _takes_storage(a, callables), ex.args))
_calls_storage(f::GlobalRef, callables) = f.mod === ProceduresDevice && f.name in (:made, :collected, :stacked, :called, :called_at) ||
    f == GlobalRef(@__MODULE__, :_call_traced)
# Also a part of a branch, `getfield(callables[k], :then_arm)`.
_calls_storage(f, callables) = Meta.isexpr(f, :call, 3) && f.args[1] === :getfield ? _calls_storage(f.args[2], callables) :
    Meta.isexpr(f, :ref, 2) && f.args[1] === _CALLABLES_ARG && f.args[2] isa Int && _is_in_arena(callables[f.args[2]])
_is_in_arena(f) = f isa _InArena || f isa _PlainBranch && any(k -> _is_in_arena(getfield(f, k)), 1:nfields(f))

# The loop's body with `after_cell` at its end, and what stands before the loop.
function _with_after_cell(body, number, filled, left, valued, takes)
    own(name) = GlobalRef(ProceduresDevice, name)
    part(x, k) = Expr(:call, GlobalRef(Core, :getfield), x, k)
    unless(when, code) = when === false ? code : Expr(:if, when, nothing, code)
    tuple(xs) = Expr(:tuple, xs...)
    # Counted names, so that a kernel's code is the same each time.
    top, kept = Symbol("#before_cells", number), Symbol("#kept_by_cell", number)
    before = Expr(:(=), top, Expr(:call, own(:mark), _ARENA))
    before, Expr(:block, body,
        Expr(:(=), kept, Expr(:call, own(:after_cell), _ARENA, top, Expr(:call, GlobalRef(Base, :Val), takes), tuple(first.(filled)), tuple(last.(filled)),
            tuple(valued), tuple(unless(when, name) for (name, when) in left))),
        # The vectors of a list stay: the next cell begins after them.
        Expr(:if, Expr(:call, own(:fills_a_list), first.(filled)...), Expr(:(=), top, part(kept, 1))),
        (unless(when, Expr(:(=), name, part(part(kept, 2), k))) for (k, (name, when)) in enumerate(left))...)
end

# --- a kernel's code --------------------------------------------------------------------

# The code of a kernel, a function of `_ARENA` and its inputs, with that done.
function _cells_give_back(code, callables)
    arguments, body = code.args
    inputs = _targets(arguments)
    around = (; callables, declared = _names_in(body).declared, later = _read_later(body), count = Ref(0))
    Expr(code.head, arguments, _cells_give_back(body, around, Set{Symbol}(inputs), Set{Symbol}([inputs; _locals(body, true)])))
end
# `defined` are the names that surely have a value where `ex` stands. Those that it gives
# one for certain are added. `outside` are all names that the code there can assign.
_cells_give_back(ex, around, defined, outside) = ex
function _cells_give_back(ex::Expr, around, defined, outside)
    walk(a, names, all = outside) = _cells_give_back(a, around, names, all)
    if ex.head in (:quote, :inert)
        return ex
    elseif ex.head in (:if, :elseif, :&&, :||, :comparison)
        first = walk(ex.args[1], defined)
        after = [copy(defined) for _ in ex.args[2:end]]
        ways = Any[walk(a, names) for (a, names) in zip(ex.args[2:end], after)]
        both = ex.head in (:if, :elseif) && length(ways) == 2
        sure = both ? intersect(after...) : intersect(defined, after...)
        union!(empty!(defined), sure)
        return Expr(ex.head, first, ways...)
    elseif !_has_scope(ex)
        inner = Expr(ex.head, Any[ex.head in (:tuple, :parameters) && Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], walk(a.args[2], defined)) :
            walk(a, defined) for a in ex.args]...)
        ex.head === :local && foreach(a -> Meta.isexpr(a, :(=)) || setdiff!(defined, _targets(a)), ex.args)
        union!(defined, _assigned_by(ex))
        return inner
    end
    inside = union(outside, _bound_by(ex), (_locals(a, true) for a in ex.args)...)
    _runs_later(ex) && return Expr(ex.head, Any[walk(a, copy(defined), inside) for a in ex.args]...)
    within = copy(defined)
    ex.head === :let && foreach(a -> a isa Symbol && delete!(within, a), _bindings(ex.args[1]))
    head, body = walk(ex.args[1], within, inside), walk(ex.args[2], within, inside)
    _over_cells(ex) || return Expr(ex.head, head, body)
    filled, found = _filled_by_cell(ex), _left_by_cell(ex, around.declared, around.later, within, outside)
    (filled === nothing || found === nothing) && return Expr(ex.head, head, body)
    before, body = _with_after_cell(body, around.count[] += 1, filled, found..., _takes_storage(ex.args[2], around.callables))
    Expr(:block, before, Expr(ex.head, head, body))
end
