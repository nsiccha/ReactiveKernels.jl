# What a cell of a plate takes of an item's storage goes back after the cell, as after an
# entry of a comprehension (`ProceduresDevice.collected`). So an item needs the storage of
# its largest cell and not of all cells. Where a cell is a vector, that stays, right after
# the one before it. Here is only which names of the generated loop a later cell or the
# code after the loop may read; what holds arrays, `ProceduresDevice.after_cell` sees from
# the types, and a cell of numbers does nothing.
#
# The same holds for a pass of a loop that the author has written, as one over time steps.
# An item then needs the storage of one pass, however many there are.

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
    Meta.isexpr(target, :tuple) || Meta.isexpr(target, :parameters) ? _names_in_each(_targets, target.args) : Symbol[]
# The names that `f` gives for each of `parts`, after `names`. A `map` whose type Julia knows only
# as it runs calls `similar` for any type, so another package's `similar` would discard this code.
function _names_in_each(f, parts, names = Symbol[])
    for part in parts
        append!(names, f(part)::Vector{Symbol})
    end
    names
end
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
    _names_in_each(_locals, ex.args, _binds(ex))
end
function _binds(ex::Expr)
    of(a) = Meta.isexpr(a, :(=)) ? _targets(a.args[1]) : Meta.isexpr(a, :block) || Meta.isexpr(a, :filter) ? _names_in_each(of, a.args) : _targets(a)
    ex.head in (:for, :let, :->) ? of(ex.args[1]) : ex.head === :generator ? _names_in_each(of, ex.args[2:end]) :
        ex.head === :try && ex.args[2] isa Symbol ? Symbol[ex.args[2]] : Symbol[]
end
# The names that `ex` declares, and with `all` also those that it assigns, both without the
# code in it that has names of its own.
_locals(ex, all = false) = Symbol[]
function _locals(ex::Expr, all = false)
    ex.head in (:quote, :inert) && return Symbol[]
    _has_scope(ex) && return _locals(_before_scope(ex), all)
    mine = ex.head === :local ? _names_in_each(a -> _targets(Meta.isexpr(a, :(=)) ? a.args[1] : a), ex.args) :
        all ? _assigned_by(ex) : Symbol[]
    _names_in_each(a -> _locals(a, all), _evaluated(ex), mine)
end
# What code with names of its own runs before it has them: the condition of a `while`, and
# the first value of a `for` or a `let`.
function _before_scope(ex)
    ex.head === :while && return ex.args[1]
    first = ex.head in (:for, :let) ? findfirst(a -> a isa Expr, _bindings(ex.args[1])) : nothing
    first === nothing ? nothing : (a = _bindings(ex.args[1])[first]; Meta.isexpr(a, :(=)) ? a.args[2] : nothing)
end
# The statements of a loop's body, also of blocks in it.
_statements(ex) = Meta.isexpr(ex, :block) ? reduce(vcat, map(_statements, ex.args); init = Any[]) :
    ex isa LineNumberNode ? Any[] : Any[ex]

# --- what is read later -----------------------------------------------------------------

# For each loop the names that the code after it may read, and those that a pass may read
# before it gives them a value. Code can stand in a kernel more than once, as a scan's step
# does: then all the places count.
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
    elseif ex.head === :macrocall && !(_macro_called(ex) in _SAME_CODE)
        # `@. y = 2 * x` writes to the array that `y` has, so it needs `y`.
        return union!(live, _names_in(ex).mentioned)
    elseif _runs_later(ex)
        union!(live, _names_in(ex).mentioned)
        note && foreach(a -> walk(copy(live), a, live), ex.args)
        return live
    elseif ex.head in _LOOPS
        again = _read_again!(found, ex)
        if note
            union!(get!(() -> Set{Symbol}(), found.after, ex), live)
            then = union(live, again)
            walk(copy(then), ex.args[2], then)
            ex.head === :while && walk(_reads!(copy(then), ex.args[2], found, then, false), ex.args[1], then)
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
# `may_be_one(f)` says whether the code may name a derivative kernel as `f`: where a value
# that it took from around it is one, any name may stand for that.
_takes_storage(ex, callables, may_be_one) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && _calls_storage(ex.args[1], callables, may_be_one) || any(a -> _takes_storage(a, callables, may_be_one), ex.args))
_calls_storage(f::GlobalRef, callables, may_be_one) = f.mod === ProceduresDevice && f.name in (:made, :collected, :stacked, :called, :called_at) ||
    f == GlobalRef(@__MODULE__, :_call_traced)
# Also a part of a branch, `getfield(callables[k], :then_arm)`.
_calls_storage(f, callables, may_be_one) = may_be_one(f) || (Meta.isexpr(f, :call, 3) && f.args[1] === :getfield ? _calls_storage(f.args[2], callables, may_be_one) :
    Meta.isexpr(f, :ref, 2) && f.args[1] === _CALLABLES_ARG && f.args[2] isa Int && _is_in_arena(callables[f.args[2]]))
_is_in_arena(f) = f isa Union{_InArena,_SlotGradient,_JuliaDerivative,_WholeKernel} || f isa _PlainBranch && any(k -> _is_in_arena(getfield(f, k)), 1:nfields(f))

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

# --- one pass of a loop that the author wrote -------------------------------------------

# The macros whose argument is the code that runs, and those that are known to assign no
# name that they do not show. Any other, or a jump, may hide what a later pass reads.
const _SAME_CODE = map(Symbol, ("@inbounds", "@views", "@simd"))
const _KNOWN_MACROS = (_SAME_CODE..., map(Symbol, ("@__dot__", "@.", "@view", "@fastmath", "@inline", "@noinline", "@assert"))...)
_macro_called(ex) = _last_name(ex.args[1])
_found_in(test, ex) = ex isa Expr && !(ex.head in (:quote, :inert)) && (test(ex) || any(a -> _found_in(test, a), ex.args))
_jumps(ex) = _found_in(e -> e.head in (:symbolicgoto, :symboliclabel) || e.head === :macrocall && _macro_called(e) in (Symbol("@goto"), Symbol("@label")), ex)
_hides_names(ex) = _found_in(e -> e.head in (:global, :outer) || e.head === :macrocall && !(_macro_called(e) in _KNOWN_MACROS), ex)
# Whether code has a `break` or a `continue`, `head`, for the loop that it stands in.
_leaves_pass(head, ex) = ex isa Expr && (ex.head === head || !(ex.head in (:quote, :inert) || ex.head in _LOOPS) && any(a -> _leaves_pass(head, a), ex.args))
_continue_at(label, ex) = !(ex isa Expr) || ex.head in (:quote, :inert) || ex.head in _LOOPS ? ex :
    ex.head === :continue ? Expr(:symbolicgoto, label) : Expr(ex.head, map(a -> _continue_at(label, a), ex.args)...)

# The code with the macros among `names` that are Julia's own as what they stand for. The
# source of a function with a macro in it can otherwise not be written anew.
function _expanded(ex, mod, names)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    name = ex.head === :macrocall ? _macro_called(ex) : nothing
    if !(name in names)
        args = Any[_expanded(a, mod, names) for a in ex.args]
        return all(k -> args[k] === ex.args[k], eachindex(args)) ? ex : Expr(ex.head, args...)
    end
    _value_named(ex.args[1], mod) === getglobal(Base, name) || return ex
    _expanded(macroexpand(mod, ex; recursive = false), mod, names)
end
const _WRITTEN_OUT = map(Symbol, ("@inbounds", "@__dot__", "@view", "@views"))

# Read the declaration before looking for arrays in its fields. A macro left in
# the source would also prevent lifting a comprehension into the slot. Keep the
# original expression when nothing changed: _in_arena uses that identity.
_record_types(ex, mod) = _found_in(e -> e.head === :macrocall && _macro_called(e) === Symbol("@NamedTuple"), ex) ?
    _expanded(ex, mod, (Symbol("@NamedTuple"),)) : ex

# `for i in a, j in b` as a loop in a loop, each with passes of its own. A new value for `i`
# is gone in the next pass, and the loop in a loop would keep it: such a loop stays.
function _loop_in_loop(ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) && !(ex.head === :macrocall && !(_macro_called(ex) in _SAME_CODE)) || return ex
    ex = Expr(ex.head, map(_loop_in_loop, ex.args)...)
    nest = _nested_loop_iterations(ex)
    nest === ex || any(n -> haskey(_names_in(ex.args[2]).assigned, n), _bound_by(Expr(:for, ex.args[1], nothing))) ? ex : nest
end

# The names that some code gives to calls that may take storage for what they make: `whole`
# ones, those of which a call gets an entry, `parts`, and those that pick entries, `picks`.
# Whether a call does take some depends on their types (`ProceduresDevice.reaches_arena`).
const _TAKE_NONE = (length, size, axes, eachindex, firstindex, lastindex, isempty, eltype, ndims, sum, prod, maximum, minimum,
    any, all, count, ===, !==, ProceduresDevice.write_in!)
_given_to_calls(ex, value) = _given_to_calls!((; whole = Set{Symbol}(), parts = Set{Symbol}(), picks = Set{Symbol}()), ex, value)
_given_to_calls!(found, ex, value) = found
function _given_to_calls!(found, ex::Expr, value)
    ex.head in (:quote, :inert) && return found
    walk(a) = _given_to_calls!(found, a, value)
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    if ex.head === :call || dotted
        f, args = ex.args[1], dotted ? ex.args[2].args : ex.args[2:end]
        g = dotted ? nothing : value(f)
        g === getindex && return _given_entries!(found, args, value)
        # The condition of a `while` asks the arena for this.
        g === ProceduresDevice.status && return found
        plain = any(h -> h === g, _TAKE_NONE) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), args)
        plain || _given_whole!(found, f, value)
        foreach(a -> plain && a isa Symbol ? push!(found.parts, a) : plain ? walk(a) : _given_whole!(found, a, value), args)
    elseif ex.head === :ref
        _given_entries!(found, ex.args, value)
    elseif _assigns(ex) && ex.head !== :(=)
        # `x += y` is `x = x + y`.
        foreach(a -> _given_whole!(found, a, value), ex.args)
    else
        foreach(walk, ex.args)
    end
    found
end
_given_whole!(found, a, value) = found
_given_whole!(found, a::Symbol, value) = (push!(found.whole, a); found)
function _given_whole!(found, a::Expr, value)
    # What a call within a call gives has names in it that this call gets.
    a.head in (:call, :ref) || Meta.isexpr(a, :., 2) && Meta.isexpr(a.args[2], :tuple) || union!(found.whole, _names_in(a).mentioned)
    _given_to_calls!(found, a, value)
end
function _given_entries!(found, args, value)
    several(i) = i === :(:) || i isa Expr && i.head === :call && (value(i.args[1]) === Colon() || startswith(string(i.args[1]), ".")) || Meta.isexpr(i, :., 2)
    x, at = args[1], args[2:end]
    x isa Symbol ? push!(any(several, at) ? found.whole : found.parts, x) : any(several, at) ? _given_whole!(found, x, value) : _given_to_calls!(found, x, value)
    foreach(i -> i isa Symbol ? push!(found.picks, i) : _given_to_calls!(found, i, value), at)
    found
end

# The loop with what gives storage back at the end of each pass. It stays as it is where the
# code does not show which names a later pass reads, or where one of them may be without a
# value. The types say the rest: whether a pass can have taken anything, and whether every
# array is in reach. One can also be kept through an array of arrays or a `Ref`. So nothing
# goes back if a name that a pass reads from outside can hold one that its type does not
# show. `given` are the names that have a value before the loop, `sure` those that have one
# at the end of the body, and `outside` all that the code around has.
function _with_after_pass(ex, head, body, around, given, sure, outside)
    as_written, code = Expr(ex.head, head, body), Expr(:block, (ex.head === :while ? ex.args : ex.args[2:2])...)
    one_clause = ex.head === :while || Meta.isexpr(ex.args[1], :(=), 2) && !Meta.isexpr(ex.args[1].args[1], :outer)
    (around.jumps || !one_clause || _hides_names(code)) && return as_written
    goes_on = _leaves_pass(:continue, ex.args[2])
    goes_on && _found_in(e -> e.head === :try && _leaves_pass(:continue, e), ex.args[2]) && return as_written
    with_value = goes_on ? given : sure
    names, own = _names_in(code), _locals(ex.args[2])
    haskey(around.later.after, ex) || return as_written
    again, after = around.later.again[ex], around.later.after[ex]
    left = sort!(Symbol[n for n in keys(names.assigned) if n in outside && !(n in own) && (n in after || n in again)])
    reached = sort!(Symbol[n for n in again if n in outside && !(n in own) && !(n in left)])
    all(n -> n in outside || n in own || !haskey(names.assigned, n), again) && count(in(around.emptied), left) <= 2 || return as_written
    issubset(left, with_value) && issubset(reached, with_value) && all(_shows_arrays, _values_outside(code, union(outside, sure), around.mod)) || return as_written
    calls = _given_to_calls(code, f -> f isa Symbol && f in outside ? nothing : _value_of(f, around.mod))
    tests = _takes_storage(code, around.callables, around.may_be_one) ? Any[true] :
        Any[Expr(:call, GlobalRef(ProceduresDevice, f), n) for (f, those) in ((:reaches_arena, calls.whole), (:entries_reach_arena, calls.parts), (:picks_several, calls.picks))
            for n in sort!(collect(those)) if n in with_value && !(goes_on && n in own) && !get(around.declared, n, false)]
    isempty(tests) && return as_written
    own_call(name, arguments...) = Expr(:call, GlobalRef(ProceduresDevice, name), arguments...)
    # Counted names, so that a kernel's code is the same each time.
    number = around.count[] += 1
    iter, top, half, moved, at, label = (Symbol(name, number) for name in ("#iterates", "#before_pass", "#due_from", "#moved_by_pass", "#moved_at", "#end_of_pass"))
    arrays = filter(n -> !get(around.declared, n, false), left)
    kept = [Symbol("#kept_by_pass", number, "_", k) for k in eachindex(arrays)]
    unless = Any[own_call(:gives_back, _ARENA), (ex.head === :for ? (own_call(:hands_over, iter),) : ())...,
        (own_call(:can_move, n) for n in [arrays; reached] if !get(around.declared, n, false))...]
    release = Expr(:block, (Expr(:(=), k, own_call(:places, _ARENA, n)) for (k, n) in zip(kept, arrays))...,
        Expr(:if, own_call(:is_due, _ARENA, half, top, kept...), Expr(:block, Expr(:(=), moved, own_call(:compact_places, _ARENA, top, kept...)), Expr(:(=), at, 0),
            Iterators.flatten((Expr(:(=), n, own_call(:at_places, _ARENA, n, moved, at)), Expr(:(=), at, own_call(:places_after, at, k))) for (k, n) in zip(kept, arrays))...)))
    condition = foldr((a, b) -> Expr(:&&, a, b), [foldr((a, b) -> Expr(:||, a, b), tests); unless])
    body = Expr(:block, goes_on ? _continue_at(label, body) : body, (goes_on ? (Expr(:symboliclabel, label),) : ())..., Expr(:if, condition, release))
    # An array that the iterator reads stands before the mark.
    before = (Expr(:(=), top, own_call(:mark, _ARENA)), Expr(:(=), half, own_call(:due_from, _ARENA)))
    ex.head === :while ? Expr(:block, before..., Expr(:while, head, body)) :
        Expr(:block, Expr(:(=), iter, head.args[2]), before..., Expr(:for, Expr(:(=), head.args[1], iter), body))
end
# The values that code has from elsewhere than from its variables, `names`: those of its
# module and those that stand in it. One can hold an array too.
_values_outside(ex, names, mod) = _values_outside!(Any[], ex, names, mod)
_values_outside!(found, ex, names, mod) = ex isa Union{LineNumberNode,QuoteNode} ? found : push!(found, ex isa GlobalRef ? _value_of(ex, mod) : ex)
_values_outside!(found, ex::Symbol, names, mod) = ex in names ? found : push!(found, _value_of(ex, mod))
_values_outside!(found, ex::Expr, names, mod) = ex.head in (:quote, :inert) ? found :
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && _module_named(ex.args[1], mod) !== nothing ? push!(found, _value_of(ex, mod)) :
    foldl((found, a) -> _values_outside!(found, a, names, mod), ex.head === :macrocall ? ex.args[3:end] : _evaluated(ex); init = found)
_shows_arrays(@nospecialize(x)) = ProceduresDevice._moves(typeof(x))
_value_of(f::GlobalRef, mod) = isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
_value_of(f::Symbol, mod) = mod === nothing ? nothing : _value_of(GlobalRef(mod, f), mod)
_value_of(f, mod) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol && (within = _module_named(f.args[1], mod); within !== nothing) ?
    _value_of(GlobalRef(within, f.args[2].value), mod) : f isa Union{Expr,LineNumberNode} ? nothing : f

# --- a kernel's code --------------------------------------------------------------------

# The code of a kernel, a function of `_ARENA` and its inputs, with that done. `mod` is the
# module that gives a name its value where the code does not say it.
_cells_give_back(code, callables, may_be_one) = first(_storage_given_back(code, callables, nothing, may_be_one))
# Also how many loops do.
function _storage_given_back(code, callables, mod, may_be_one = Returns(false))
    arguments, body = code.args[1], _loop_in_loop(code.args[2])
    inputs = _targets(arguments)
    around = (; callables, may_be_one, mod, _names_in(body).declared, _names_in(body).emptied, later = _read_later(body), jumps = _jumps(body), count = Ref(0))
    body = _cells_give_back(body, around, Set{Symbol}(inputs), Set{Symbol}([inputs; _locals(body, true)]))
    Expr(code.head, arguments, body), around.count[]
end
# `defined` are the names that surely have a value where `ex` stands. Those that it gives
# one for certain are added. `outside` are all names that the code there can assign.
_cells_give_back(ex, around, defined, outside) = ex
function _cells_give_back(ex::Expr, around, defined, outside)
    walk(a, names, all = outside) = _cells_give_back(a, around, names, all)
    if ex.head in (:quote, :inert)
        return ex
    elseif ex.head === :macrocall
        # `@simd` takes a loop only as it is.
        return _macro_called(ex) in _SAME_CODE && _macro_called(ex) !== Symbol("@simd") ? Expr(ex.head, ex.args[1:end-1]..., walk(ex.args[end], defined)) : ex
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
    ex.head === :let && return Expr(ex.head, head, body)
    _over_cells(ex) || return _with_after_pass(ex, head, body, around, defined, within, outside)
    filled, found = _filled_by_cell(ex), _left_by_cell(ex, around.declared, around.later, within, outside)
    (filled === nothing || found === nothing) && return Expr(ex.head, head, body)
    before, body = _with_after_cell(body, around.count[] += 1, filled, found..., _takes_storage(ex.args[2], around.callables, around.may_be_one))
    Expr(:block, before, Expr(ex.head, head, body))
end
