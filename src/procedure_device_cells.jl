# What a cell of a plate takes of an item's storage goes back after the cell, as after an
# entry of a comprehension (`ProceduresDevice.collected`). So an item needs the storage of
# its largest cell and not of all cells. Only the names of the generated loop are looked
# at here; whether a cell holds arrays at all, `ProceduresDevice.after_cell` sees from the
# types, and a cell of numbers does nothing.

# How often each name stands in some code, which names are assigned there, which are
# declared there, with whether that is always as a number, and which are set to `nothing`.
# `own` are names that the code around binds for itself (`_bound_by`): an assignment to
# one of them reaches no other code.
_names_in(ex) = _names_in!((; mentioned = Dict{Symbol,Int}(), assigned = Set{Symbol}(), declared = Dict{Symbol,Bool}(), emptied = Set{Symbol}()), ex)
_names_in!(found, ex, own = ()) = found
_names_in!(found, name::Symbol, own = ()) = (found.mentioned[name] = get(found.mentioned, name, 0) + 1; found)
function _names_in!(found, ex::Expr, own = ())
    ex.head in (:quote, :inert) && return found
    bound = _bound_by(ex)
    isempty(bound) || (own = (own..., bound...))
    for a in ex.args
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
        push!(found.assigned, name)
        ex.args[2] in (nothing, :nothing) && push!(found.emptied, name)
    end
    found
end
# The names that `ex` itself assigns, as in `x = 1`, `x::Int = 1`, `(x, y) = p` and `x += 1`.
function _assigned_by(ex::Expr)
    head = String(ex.head)
    endswith(head, "=") && !startswith(head, ".") ? _targets(ex.args[1]) : Symbol[]
end
_targets(target) = target isa Symbol ? Symbol[target] : Meta.isexpr(target, :(::)) || Meta.isexpr(target, :...) ? _targets(target.args[1]) :
    Meta.isexpr(target, :tuple) || Meta.isexpr(target, :parameters) ? reduce(vcat, map(_targets, target.args); init = Symbol[]) : Symbol[]
# The code that has names of its own, and those names: what it binds, as a loop its index,
# and what it declares, unless code inside it has that for itself.
const _SCOPES = (:for, :while, :let, :->, :function, :generator, :comprehension, :typed_comprehension, :flatten, :filter, :try)
function _bound_by(ex::Expr)
    ex.head in _SCOPES || return Symbol[]
    of(a) = Meta.isexpr(a, :(=)) ? _targets(a.args[1]) : Meta.isexpr(a, :block) || Meta.isexpr(a, :filter) ? reduce(vcat, map(of, a.args); init = Symbol[]) : _targets(a)
    bound = ex.head in (:for, :let, :->) ? of(ex.args[1]) : ex.head === :generator ? reduce(vcat, map(of, ex.args[2:end]); init = Symbol[]) : Symbol[]
    reduce(append!, map(_locals, ex.args); init = bound)
end
_locals(ex) = Symbol[]
function _locals(ex::Expr)
    ex.head in (:quote, :inert) || ex.head in _SCOPES ? Symbol[] :
        reduce(append!, map(_locals, ex.args); init = ex.head === :local ? reduce(vcat, (_targets(Meta.isexpr(a, :(=)) ? a.args[1] : a) for a in ex.args); init = Symbol[]) : Symbol[])
end
# The statements of a loop's body, also of blocks in it.
_statements(ex) = Meta.isexpr(ex, :block) ? reduce(vcat, map(_statements, ex.args); init = Any[]) :
    ex isa LineNumberNode ? Any[] : Any[ex]

# The names whose values the next cell or the code after the loop may read; those that
# have a value at the end of every cell; and the condition under which no later cell reads
# the first ones, `false` where there is none. `nothing` when a name of the first kind may
# be without a value. `whole` are the names of the kernel's code, `defined` those that
# surely have a value before the loop. The code of a scan's step stands there more than
# once with the same names: a name then seems to be read elsewhere, and more is kept.
function _left_by_cell(loop, whole, defined)
    inside, body = _names_in(loop), _statements(loop.args[2])
    # The statement in which each name stands first, and the names of one cell alone.
    places = Dict{Symbol,Int}()
    for (k, s) in enumerate(body), name in keys(_names_in(s).mentioned)
        get!(places, name, k)
    end
    own = _locals(loop.args[2])
    flags = Symbol[s.args[1] for s in body if Meta.isexpr(s, :(=), 2) && s.args[2] === false && s.args[1] isa Symbol]
    index = loop.head === :for ? loop.args[1].args[1] : nothing
    left, valued, unread = Symbol[], Symbol[], Any[]
    for name in sort!(collect(_names_in(loop.args[2]).assigned))
        # A number holds no array, nor does the place of a cell.
        get(whole.declared, name, false) && continue
        any(s -> Meta.isexpr(s, :(=), 2) && s.args[1] === name && (s.args[2] === false || index !== nothing && s.args[2] === index), body) && continue
        elsewhere = get(whole.mentioned, name, 0) > get(inside.mentioned, name, 0)
        s = body[places[name]]
        first = Meta.isexpr(s, :(=), 2) && name in _assigned_by(s) && !haskey(_names_in(s.args[2]).mentioned, name)
        when = first ? false : _in_first_cell(s, name, flags)
        # The place of an inner plate's cell is `nothing` at first: a type of its own.
        when === nothing || name in inside.emptied || push!(valued, name)
        # Of a name that only the cell knows, each cell has its own.
        (name in own || !elsewhere && !haskey(whole.declared, name)) && continue
        first && !elsewhere && continue
        when === nothing && !(name in defined) && return nothing
        push!(left, name)
        push!(unread, elsewhere || when === nothing ? false : when)
    end
    isempty(left) && return left, valued, true
    left, valued, any(==(false), unread) ? false : foldl((a, b) -> a == b ? a : Expr(:&&, a, b), unread)
end
# Whether statement `s` assigns `name` in the first cell (`_authored_plate_schedule`): the
# part of its condition that says it does so in every cell, `false` where it has none, and
# `nothing` for any other statement.
function _in_first_cell(s, name, flags)
    Meta.isexpr(s, :if, 2) && any(a -> Meta.isexpr(a, :(=), 2) && name in _assigned_by(a), _statements(s.args[2])) || return nothing
    condition = s.args[1]
    condition in flags && return false
    Meta.isexpr(condition, :||, 2) || return nothing
    always, rest = condition.args
    always in flags && return false
    Meta.isexpr(rest, :||, 2) && rest.args[1] in flags ? always : nothing
end

# The loops over a plate's cells: the plain one, and one that `@simd` has expanded.
_over_cells(ex) = Meta.isexpr(ex, :for, 2) ? Meta.isexpr(ex.args[1], :(=), 2) && ex.args[1].args[1] isa Symbol &&
        Meta.isexpr(ex.args[1].args[2], :call) && ex.args[1].args[2].args[1] == GlobalRef(@__MODULE__, :_plate_cells) :
    Meta.isexpr(ex, :while, 2) && any(s -> Meta.isexpr(s, :loopinfo), _statements(ex.args[2]))
# Calls that take storage for what has no name in the cell, as in `sum(2 .* x)`.
_takes_storage(ex, callables) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && _calls_storage(ex.args[1], callables) || any(a -> _takes_storage(a, callables), ex.args))
_calls_storage(f::GlobalRef, callables) = f.mod === ProceduresDevice && f.name in (:made, :collected, :stacked, :called, :called_at)
_calls_storage(f, callables) = Meta.isexpr(f, :ref, 2) && f.args[1] === _CALLABLES_ARG && f.args[2] isa Int && callables[f.args[2]] isa _InArena

# `defined` are the names that surely have a value where `ex` stands. Those that it gives
# one for certain are added.
_cells_give_back(ex, callables) = _cells_give_back(ex, callables, _names_in(ex), Ref(0), Set{Symbol}())
_cells_give_back(ex, callables, whole, count, defined) = ex
function _cells_give_back(ex::Expr, callables, whole, count, defined)
    ex.head in (:quote, :inert) && return ex
    walk(a, names) = _cells_give_back(a, callables, whole, count, names)
    # Code that runs only in some cases, or that has names of its own.
    if ex.head in (:if, :elseif, :&&, :||, :comparison, :try)
        ex.head === :try || (first = walk(ex.args[1], defined))
        rest = ex.head === :try ? ex.args : ex.args[2:end]
        after = [copy(defined) for _ in rest]
        parts = Any[walk(a, names) for (a, names) in zip(rest, after)]
        ex.head in (:if, :elseif) && length(rest) == 2 && union!(defined, intersect(after...))
        return ex.head === :try ? Expr(:try, parts...) : Expr(ex.head, first, parts...)
    elseif !(ex.head in _SCOPES)
        inner = Expr(ex.head, Any[walk(a, defined) for a in ex.args]...)
        ex.head === :local && foreach(a -> Meta.isexpr(a, :(=)) || setdiff!(defined, _targets(a)), ex.args)
        union!(defined, _assigned_by(ex))
        return inner
    end
    within = copy(defined)
    ex.head === :let && foreach(a -> a isa Symbol && delete!(within, a), Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
    inner = Expr(ex.head, Any[walk(a, within) for a in ex.args]...)
    _over_cells(ex) || return inner
    found = _left_by_cell(ex, whole, defined)
    found === nothing && return inner
    left, valued, unread = found
    # Counted, so that a kernel's code is the same each time.
    top = Symbol("#before_cells", count[] += 1)
    # An array on Julia's heap may have got arrays of the cell.
    filled = unique(Any[s.args[2] for s in _statements(ex.args[2]) if Meta.isexpr(s, :call, 4) && s.args[1] == GlobalRef(ProceduresDevice, :write_in!)])
    after(names) = Expr(:call, GlobalRef(ProceduresDevice, :after_cell), _ARENA, top, Expr(:call, GlobalRef(Base, :Val), _takes_storage(ex.args[2], callables)),
        Expr(:tuple, filled...), Expr(:tuple, valued...), Expr(:tuple, names...))
    keep = Expr(:(=), Expr(:tuple, left...), after(left))
    give_back = isempty(left) ? after(left) : unread === false ? keep : Expr(:if, unread, after(Symbol[]), keep)
    # The mark stands before the first cell, so what one cell keeps, or leaves by a
    # `continue`, goes back at the end of a later one.
    Expr(:block, Expr(:(=), top, Expr(:call, GlobalRef(ProceduresDevice, :mark), _ARENA)),
         Expr(inner.head, inner.args[1], Expr(:block, inner.args[2], give_back)))
end
