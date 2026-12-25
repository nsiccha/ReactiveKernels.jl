# One array under several names.
#
# A store in Julia writes into the array, so every name of that array sees it.
# A JAX array is immutable: a store rebinds the one name it is written through
# (`_jax_destructure!`). `_jax_complete_writes` completes a source for that.
# Where another name of the array is read after a store, it adds the store that
# gives this name the new contents:
#
#     b = a;                b .+= 1    # then  a = b
#     v = view(a, :, 1);    v .= x     # then  a[:, 1] = v
#     v = view(a, :, 1);    a .= y     # then  v = view(a, :, 1)
#
# In Julia each of these stores an array into itself. A source without such a
# read is returned as it is, the same object, so its module text is unchanged.
#
# The pass reads no types. An added statement carries the links between names
# it rests on, and the translation, which has the types, leaves it out where a
# link joins no memory: `b = a[i]` is an entry of `a` that `b` shares when `a`
# holds arrays, and a number when it does not (`_jax_link_shares`). Where a
# link is not certain (`b = flag ? a : c`), the added statement is an error.

# `part` names the array at `place` of `whole`:
# - `:same`, all of it; `:shape`, all of it in another shape; `:flip`, transposed;
# - `:view`, the entries `args`; `:entry`, the element at `args`;
# - `:field`, the field (a `QuoteNode`) or tuple position `args[1]`;
# - `:rest`, a record with the same fields except for `args`;
# - `:rows`, a new vector that holds the same rows; `:other`, not known.
# `read` spells `part` in terms of `whole`; `container` is what `args` index.
# `put`: a store or a literal put `part` there, which may convert it.
struct _JaxLink
    part::Symbol
    whole::Symbol
    kind::Symbol
    args::Vector{Any}
    read::Any
    container::Any
    sure::Bool
    put::Bool
end
_JaxLink(part, whole, kind, args, read, container, sure) =
    _JaxLink(part, whole, kind, args, read, container, sure, false)
_jax_link_key(l::_JaxLink) = (l.part, l.whole, l.kind, l.args)
_jax_unsure(l::_JaxLink) =
    l.sure ? _JaxLink(l.part, l.whole, l.kind, l.args, l.read, l.container, false, l.put) : l

# A name that lacks the store of the statement `site` through the name
# `written`. The steps lead from `written` to it: a link and whether it is
# taken from the part to the whole. `through` says that the store reached into
# an entry (`c[1] .= x`), `field` which field of a record lacks it, `start`
# which field of `written` was written.
struct _JaxMissed
    site::Any
    written::Symbol
    steps::Vector{Tuple{_JaxLink,Bool}}
    through::Bool
    field::Any
    start::Any
end
_JaxMissed(site, written, steps, through, field) = _JaxMissed(site, written, steps, through, field, nothing)

struct _JaxNamesState
    links::Vector{_JaxLink}
    missed::Dict{Symbol,Vector{_JaxMissed}}
    # Names that hold a view whichever way led here.
    views::Set{Symbol}
end
_JaxNamesState() = _JaxNamesState(_JaxLink[], Dict{Symbol,Vector{_JaxMissed}}(), Set{Symbol}())
Base.copy(s::_JaxNamesState) =
    _JaxNamesState(copy(s.links), Dict(k => copy(v) for (k, v) in s.missed), copy(s.views))

# What one added statement does: gives `name` the store that `site` made
# through `written`. `source` is the name it reads, `partial` whether it leaves
# other entries of `name` as they were, `statement` is `nothing` for an error.
# `certain`: `name` holds the array whatever the types are.
struct _JaxAddedStore
    name::Symbol
    source::Symbol
    partial::Bool
    statement::Any
    missed::_JaxMissed
    certain::Bool
end

mutable struct _JaxNamesPass
    callee::Any
    memo::Dict{Tuple{Any,Int},Bool}
    # Names whose arrays are read after the source ends: a function's arguments.
    live::Set{Symbol}
    known::Set{Symbol}
    symbols::Set{Symbol}
    state::_JaxNamesState
    site::Any
    views::Bool
    added::IdDict{Any,Vector{_JaxAddedStore}}
    used::IdDict{Any,Bool}
    # A loop's counter, for a store into the element its variable names.
    counters::IdDict{Any,Symbol}
    counted::Set{Symbol}
    # Variables of loops over positions: an index that names one entry.
    positions::Set{Symbol}
    sites::IdDict{Any,Int}
    # Arrays that no name in reach names: `true` for one that a later read may
    # still reach (an outer name that a `let` hides, a caller's argument).
    unnamed::Dict{Symbol,Bool}
    # The arrays that the name of each store is a part of (`_jax_followed_store`).
    followed::IdDict{Any,Set{Symbol}}
    # The names and statements this walk added a store for.
    given::Set{Tuple{Symbol,Any}}
    # The arguments a function may return, and in which field of its result, and
    # under `(f, :view)` whether each of its results is a view.
    returned::Dict{Any,Any}
    # What holds where a `continue` or a `break` leaves the innermost loop.
    left::Union{Nothing,_JaxNamesState}
    # The local functions that write into arguments, and the positions of those.
    writers::Dict{Symbol,Vector{Int}}
    # The stores that names of `live` lacked, for their first arrays, once given.
    handed::Vector{Tuple{Symbol,_JaxMissed}}
    # Where in the value of a statement the part is that is being named.
    place::Tuple
end
_JaxNamesPass(callee, memo, live, names, symbols, source; added = IdDict{Any,Vector{_JaxAddedStore}}(),
              used = IdDict{Any,Bool}(), counters = IdDict{Any,Symbol}(), counted = Set{Symbol}(),
              sites = IdDict{Any,Int}(), followed = IdDict{Any,Set{Symbol}}(),
              returned = Dict{Any,Any}(),
              writers = _jax_local_writers(source, callee, memo)) =
    _JaxNamesPass(callee, memo, Set{Symbol}(live), Set{Symbol}(names), symbols,
                  _JaxNamesState(), source, false, added,
                  used, counters, counted, Set{Symbol}(), sites, Dict{Symbol,Bool}(),
                  _field(IdDict{Any,Set{Symbol}}, followed),
                  Set{Tuple{Symbol,Any}}(), returned, nothing, writers, Tuple{Symbol,_JaxMissed}[], ())

# `source` with the stores its other names of an array need. `callee` gives the
# function a call's head names, or `nothing`; `live` are the names whose arrays
# are read after `source`.
function _jax_complete_writes(source, names, callee; live = (),
                              memo = Dict{Tuple{Any,Int},Bool}(),
                              followed = IdDict{Any,Set{Symbol}}(),
                              writers = _jax_local_writers(source, callee, memo))
    source isa Expr || return source
    symbols = _jax_all_symbols!(Set{Symbol}(names), source)
    source = _jax_own_loop_names(source, symbols, callee)
    _jax_stores_or_calls(source) || return source
    w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed, writers)
    while true
        _jax_names_statement!(w, source, true)
        _jax_names_end!(w)
        isempty(w.given) && break
        # The added stores are walked too: they may need others.
        w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed, w.added, w.used,
                          w.counters, w.counted, w.sites, w.returned, w.writers)
    end
    isempty(w.added) && isempty(w.counted) && return source
    closures = _jax_closure_names!(Set{Symbol}(), source)
    _jax_stores_after_loops(_jax_with_added(source, w), closures)
end

# Julia's loop goes on over the array it began with, and a translated one reads
# the name at each step. One whose body gives the name another array has a name of
# its own for the first:
# `for v in r; r = r .- v; end` is `r_looped = r; for v in r_looped; ...`.
function _jax_own_loop_names(ex, symbols, callee)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    args = Any[_jax_own_loop_names(a, symbols, callee) for a in ex.args]
    ex = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    ex.head === :for || return ex
    list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
    rebound = Set{Symbol}()
    _jax_write_targets!(rebound, Set{Symbol}(), ex.args[2])
    k = findfirst(i -> Meta.isexpr(i, :(=), 2) && _jax_looped_name(i.args[2], callee) in rebound, list)
    # `for i in 1:2, v in r`: each `i` takes the `r` of that time. A `break`
    # leaves both loops, so they stay one.
    k === nothing || k > 1 && _jax_mentions_head(ex.args[2], :break) && return ex
    k === nothing && return ex
    name = _jax_looped_name(list[k].args[2], callee)
    own = _jax_unused_name(symbols, string(name, "_looped"))
    first = Expr(:(=), list[k].args[1], _jax_respelled(list[k].args[2], own, name))
    head(iterations) = length(iterations) == 1 ? only(iterations) : Expr(:block, iterations...)
    inner = _jax_own_loop_names(Expr(:for, head(Any[first; list[k+1:end]]), ex.args[2]), symbols, callee)
    named = Expr(:block, Expr(:(=), own, name), inner)
    k == 1 ? named : Expr(:for, head(list[1:k-1]), named)
end
# The name that a loop's array is read from: `a` in `a`, `a.f`, `eachcol(a)` and `enumerate(a)`.
function _jax_looped_name(over, callee)
    over isa Symbol && return over
    Meta.isexpr(over, :., 2) && over.args[2] isa QuoteNode && return _jax_looped_name(over.args[1], callee)
    Meta.isexpr(over, :call, 2) && any(g -> g === callee(over.args[1]), (eachcol, eachrow, enumerate)) ?
        _jax_looped_name(over.args[2], callee) : nothing
end

# The local functions of `source`, `f = w -> ...` or `f(w) = ...`, that store into
# arguments, with the positions of those. Their translation hands no array back.
# One that calls another is found once that one is.
function _jax_local_writers(source, callee, memo)
    writers = Dict{Symbol,Vector{Int}}()
    while _jax_local_writers!(writers, source, callee, memo) end
    writers
end
function _jax_local_writers!(writers, ex, callee, memo)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    found = false
    if ex.head in (:(=), :function) && length(ex.args) == 2
        f, body = ex.args
        # `f(w) = ...`, or `f = w -> ...` and `f = function (w) ... end`.
        name, signature = Meta.isexpr(f, :call) ? (f.args[1], f.args[2:end]) :
            !Meta.isexpr(body, (:->, :function), 2) ? (nothing, Any[]) :
            (f, Meta.isexpr(body.args[1], :tuple) ? body.args[1].args : body.args[1:1])
        Meta.isexpr(f, :call) || name === nothing || (body = body.args[2])
        own = map(filter(a -> !Meta.isexpr(a, :parameters), signature)) do a
            _jax_binder_names!(Set{Symbol}(), Meta.isexpr(a, :kw) ? a.args[1] : a)
        end
        if name isa Symbol && !isempty(own)
            written = _jax_written_names(body, reduce(union, own), callee, memo, writers)
            at = union(get(writers, name, Int[]), findall(names -> !isdisjoint(names, written), own))
            found = length(at) > length(get(writers, name, Int[]))
            found && (writers[name] = at)
        end
    end
    for a in ex.args
        found |= _jax_local_writers!(writers, a, callee, memo)
    end
    found
end
# The names among `names` whose arrays the function body `body` may store into,
# also through a second name, a view or another local function.
function _jax_written_names(body, names, callee, memo, writers)
    completed = _jax_complete_writes(body, names, callee; live = names, memo, writers = copy(writers))
    rebound, inplace = Set{Symbol}(), Set{Symbol}()
    _jax_write_targets!(rebound, inplace, completed)
    _jax_argument_writes!(inplace, completed, in(names), callee, memo)
    _jax_stored_records!(inplace, completed)
    _jax_each_added(completed) do a
        _each(n -> a.name in (n, _jax_caller_name(n)) && push!(inplace, n), names)
    end
    intersect(inplace, names)
end
# The names of records that `ex` stores into a field of: `st` of `st.q[1] = 0.0`.
function _jax_stored_records!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :function)) || return
    if length(ex.args) == 2 && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex))
        root, path = _jax_store_path(ex.args[1])
        root isa Symbol && any(step -> step isa QuoteNode, path) && push!(names, root)
    end
    _each(a -> _jax_stored_records!(names, a), ex.args)
end
function _jax_each_added(f, ex)
    ex isa Expr || return
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_ADDED_STORE ? f(ex.args[2].value) :
        _each(a -> _jax_each_added(f, a), ex.args)
end

# Whether `ex` has a store into an array or a call, which may make one.
_jax_stores_or_calls(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_jax_dotted_store(ex) || ex.head === :call && _jax_names_writer(ex.args[1]) ||
     (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && Meta.isexpr(ex.args[1], :ref) ||
     any(_jax_stores_or_calls, ex.args))
_jax_names_writer(f) = !(f isa Symbol && Base.isoperator(f))
function _jax_all_symbols!(names, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && _each(a -> _jax_all_symbols!(names, a), ex.args)
    names
end
function _jax_unused_name(symbols, hint)
    name, k = Symbol(hint), 1
    while name in symbols
        name = Symbol(hint, "_", k += 1)
    end
    push!(symbols, name)
    name
end

# Statements, in the order Julia runs them. `used` says that the value of `ex`
# is read. Both arms of a branch start alike, and a loop's body is walked until
# another pass over it finds nothing new.
function _jax_names_statement!(w::_JaxNamesPass, ex, used::Bool)
    ex isa LineNumberNode && return
    head = ex isa Expr ? ex.head : :none
    if head === :block
        last = findlast(s -> !(s isa LineNumberNode), ex.args)
        for (k, s) in enumerate(ex.args)
            _jax_names_statement!(w, s, used && k == last)
        end
    elseif head in (:if, :elseif, :&&, :||)
        _jax_names_statement!(w, ex.args[1], true)
        before = copy(w.state)
        _jax_names_statement!(w, ex.args[2], used)
        after = w.state
        w.state = before
        length(ex.args) == 3 && _jax_names_statement!(w, ex.args[3], used)
        w.state = _jax_names_join(after, w.state)
    elseif head === :for
        _jax_names_for!(w, ex, Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
    elseif head === :while
        _jax_names_repeat!(w) do
            _jax_names_statement!(w, ex.args[1], true)
            _jax_names_statement!(w, ex.args[2], false)
        end
    elseif head === :let
        _jax_names_let!(w, ex, used)
    elseif head === :macrocall && _jax_macro_name(ex) in _JAX_TRANSPARENT_MACROS &&
            _jax_macro_name(ex) !== Symbol("@view")
        views = w.views
        w.views = views || _jax_macro_name(ex) === Symbol("@views")
        _jax_names_statement!(w, ex.args[end], used)
        w.views = views
    elseif head === :return
        _jax_names_statement!(w, ex.args[1], true)
        _jax_names_end!(w)
    elseif head === :continue || head === :break
        w.left = w.left === nothing ? copy(w.state) : _jax_names_join(w.left, w.state)
    else
        ex isa Expr || return _jax_names_read!(w, ex)
        site = w.site
        w.site = ex
        w.used[ex] = used || get(w.used, ex, false)
        _jax_names_read!(w, ex)
        _each(a -> _jax_names_added!(w, a), get(w.added, ex, ()))
        w.site = site
    end
    nothing
end
function _jax_macro_name(ex)
    name = ex.args[1]
    name isa GlobalRef ? name.name : name
end

# The arrays the caller reads after the source ends.
function _jax_names_end!(w)
    for n in sort!(collect(w.live))
        # A field of an argument is often scratch memory its caller never
        # reads; whether it does is not known here. `a[1]` may be a row.
        _jax_names_value!(w, n, _JAX_NO_FIELD)
        _jax_names_value!(w, _jax_caller_name(n), _JAX_NO_FIELD)
    end
end
const _JAX_NO_FIELD = Symbol("no field")
_jax_caller_name(n) = Symbol(n, " as the caller gave it")

function _jax_names_repeat!(body, w::_JaxNamesPass)
    while true
        before, outer = copy(w.state), w.left
        w.left = nothing
        body()
        w.left === nothing || (w.state = _jax_names_join(w.state, w.left))
        w.left = outer
        w.state = _jax_names_join(before, w.state)
        _jax_same_names(before, w.state) && return
    end
end
function _jax_names_for!(w, ex, iterations)
    isempty(iterations) && return _jax_names_statement!(w, ex.args[2], false)
    iteration = first(iterations)
    variable, over = iteration.args
    _jax_names_statement!(w, over, true)
    bound = _jax_binder_names!(Set{Symbol}(), variable)
    links = _jax_names_element(w, iteration, variable, over)
    # A pass takes its element as the passes before it left the array.
    looped, counter = _jax_looped_name(over, w.callee), get(w.counters, iteration, nothing)
    looped in bound && (looped = nothing)
    if looped !== nothing && _jax_rebinds(ex.args[2], looped)
        # `_jax_own_loop_names` left this loop as it was, and it has no translation.
        w.used[ex] = get(w.used, ex, false)
        itself = _JaxLink(looped, looped, :same, Any[], looped, looped, false)
        _jax_give_stores!(w, looped, [_JaxMissed(ex, looped, [(itself, false)], true, nothing)])
        looped = nothing
    end
    if looped !== nothing && counter !== nothing && !(counter in w.counted) &&
            looped in _jax_written_names(ex.args[2], Set((looped,)), w.callee, w.memo, w.writers)
        push!(w.counted, counter)
    end
    again = false
    _jax_names_scope!(w, bound, iteration) do outer
        _jax_names_repeat!(w) do
            if again && looped !== nothing && counter !== nothing
                # Stores through another name than the loop's own element.
                field = _jax_looped_field(over)
                others = filter(get(w.state.missed, looped, _JaxMissed[])) do m
                    (field === nothing || m.field === nothing || m.field == field) &&
                        !any(((l, _),) -> any(a -> _jax_reads_name(a, counter), l.args), m.steps)
                end
                isempty(others) || push!(w.counted, counter)
                _jax_give_stores!(w, looped, others)
            end
            again = true
            _jax_names_bind!(w, sort!(collect(bound)),
                             [get(links, n, _JaxLink[]) for n in sort!(collect(bound))], outer)
            element = _jax_loop_view(w, variable, over)
            element === nothing || push!(w.state.views, element)
            _jax_names_for!(w, ex, iterations[2:end])
        end
    end
end
_jax_rebinds(ex, name) = (rebound = Set{Symbol}(); _jax_write_targets!(rebound, Set{Symbol}(), ex); name in rebound)
# The field `f` of the record `a` that a loop over `a.f` or `eachcol(a.f)` runs over.
_jax_looped_field(over) = Meta.isexpr(over, :call) ? _jax_looped_field(over.args[2]) :
    !Meta.isexpr(over, :., 2) ? nothing :
    over.args[1] isa Symbol ? over.args[2].value : _jax_looped_field(over.args[1])
# A loop's variable names an element of what the loop runs over: the links of the
# names it binds.
function _jax_names_element(w, iteration, variable, over)
    f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
    none = Dict{Symbol,Vector{_JaxLink}}()
    if f === enumerate && length(over.args) == 2 && Meta.isexpr(variable, :tuple, 2) &&
            variable.args[1] isa Symbol
        (k, element), over = variable.args, over.args[2]
        push!(w.positions, k)
        f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
        element isa Symbol && (w.counters[iteration] = k)
        return element isa Symbol ?
            Dict(element => _jax_names_links(w, _JAX_NEW_NAME, _jax_loop_step(f, over, k)[1])) :
            _jax_names_element(w, iteration, element, over)
    elseif f === zip && Meta.isexpr(variable, :tuple, length(over.args) - 1)
        # No position spells such an element: a store into it cannot be handed on.
        for (v, a) in _zip(variable.args, over.args[2:end])
            merge!(none, _jax_names_element(w, iteration, v, a))
        end
        return Dict(n => map(_jax_unsure, links) for (n, links) in none)
    end
    if Meta.isexpr(variable, :tuple)
        # `for (r, y) in ((a, 2.0), (b, 3.0))`: no position spells `r`.
        items = Meta.isexpr(over, (:tuple, :vect)) ? map(_labeled_value, over.args) :
            Any[_jax_loop_step(f, over, _JAX_SOME_ENTRY)[1]]
        for item in items, (n, links) in _zip(_jax_names_target_links(w, variable, item)...)
            append!(get!(() -> _JaxLink[], none, n), map(_jax_unsure, links))
        end
        return none
    end
    variable isa Symbol || return none
    if Meta.isexpr(over, (:tuple, :vect))
        return Dict(variable => _JaxLink[_jax_unsure(l) for a in over.args
                                         for l in _jax_names_links(w, _JAX_NEW_NAME, _labeled_value(a))])
    end
    any(g -> g === f, (:, eachindex, axes, Base.OneTo)) && push!(w.positions, variable)
    k = get!(() -> _jax_unused_name(w.symbols, string(variable, "_index")), w.counters, iteration)
    Dict(variable => _jax_names_links(w, _JAX_NEW_NAME, _jax_loop_step(f, over, k)[1]))
end
# The variable of a loop that is a view in each step: `v` of `for v in eachcol(a)`.
function _jax_loop_view(w, variable, over)
    Meta.isexpr(over, :call, 2) || return nothing
    f = w.callee(over.args[1])
    f === enumerate && Meta.isexpr(variable, :tuple, 2) &&
        return _jax_loop_view(w, variable.args[2], over.args[2])
    variable isa Symbol && (f === eachcol || f === eachrow) ? variable : nothing
end
# The element of `over` at the step `k` of a loop, and the steps.
function _jax_loop_step(f, over, k)
    f === eachcol && return Expr(:call, QuoteNode(view), over.args[2], :(:), k),
        Expr(:call, QuoteNode(axes), over.args[2], 2)
    f === eachrow && return Expr(:call, QuoteNode(view), over.args[2], k, :(:)),
        Expr(:call, QuoteNode(axes), over.args[2], 1)
    Expr(:ref, over, k), Expr(:call, QuoteNode(eachindex), over)
end

function _jax_names_let!(w, ex, used)
    bindings, body = ex.args
    list = Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings]
    bound = Set{Symbol}()
    _each(b -> b isa LineNumberNode ||
                _jax_binder_names!(bound, Meta.isexpr(b, :(=)) ? b.args[1] : b), list)
    inner = Set{Symbol}()
    outer = Pair{Symbol,Symbol}[]
    for b in list
        Meta.isexpr(b, :(=)) || continue
        site = w.site
        w.site = b
        _jax_names_read!(w, b.args[2])
        # The value reads the outer names (`let a = view(a, :, 1)`).
        targets, links = _jax_names_target_links(w, b.args[1], b.args[2])
        new = setdiff(_jax_binder_names!(Set{Symbol}(), b.args[1]), inner)
        view = b.args[1] isa Symbol && _jax_names_view(w, b.args[2])
        hidden = _jax_names_hide!(w, new, ex)
        append!(outer, hidden)
        union!(inner, new)
        _jax_names_bind!(w, targets, links, hidden)
        view && push!(w.state.views, b.args[1])
        w.site = site
    end
    append!(outer, _jax_names_hide!(w, setdiff(union!(bound,
        _jax_declared_locals!(Set{Symbol}(), body)), inner), ex))
    for b in list, a in get(w.added, b, ())
        _jax_names_added!(w, a)
    end
    _jax_names_statement!(w, body, used)
    used && _jax_keep_value!(w, ex, Any[body])
    _jax_names_show!(w, outer)
end
# The value of a scope shares arrays with names that are out of reach once it ends.
# `values`, what it may be, are linked under a name of their own before that.
function _jax_keep_value!(w, scope, values)
    name = _jax_value_name(w, scope)
    links = reduce(vcat, [_jax_names_links(w, _JAX_NEW_NAME, v) for v in values]; init = _JaxLink[])
    _jax_names_bind!(w, [name], [unique(_jax_link_key, links)])
    w.unnamed[name] = true
end
_jax_value_name(w, scope) = Symbol("value of scope ", _jax_site_number(w, scope))
# The links of `name` when it takes the value of `scope`; `nothing` for a scope
# that no statement read.
function _jax_value_links(w, name, scope)
    value = _jax_value_name(w, scope)
    value in w.known || return nothing
    _JaxLink[_jax_unsure(_jax_renamed(l, value, name)) for l in w.state.links if value in (l.part, l.whole)]
end

# `body` with the names `bound` its own: an outer one of the same name is out
# of reach until it ends. `scope` is the expression that opens the scope.
function _jax_names_scope!(body, w, bound, scope)
    outer = _jax_names_hide!(w, bound, scope)
    body(outer)
    _jax_names_show!(w, outer)
end
function _jax_names_hide!(w, bound, scope)
    map(sort!(collect(bound))) do n
        hidden = Symbol(n, " outside of scope ", _jax_site_number(w, scope))
        w.unnamed[hidden] = true
        _jax_names_rename!(w, n, hidden)
        push!(w.known, n)
        n => hidden
    end
end
function _jax_names_show!(w, outer)
    for (n, hidden) in reverse(outer)
        _jax_names_rebind!(w, n)
        _jax_names_rename!(w, hidden, n)
    end
    _jax_names_prune!(w)
end
_jax_site_number(w, site = w.site) = get!(() -> length(w.sites) + 1, w.sites, site)
function _jax_renamed(l::_JaxLink, from, to)
    part, whole = l.part === from ? to : l.part, l.whole === from ? to : l.whole
    part === l.part && whole === l.whole && return l
    spelled(ex) = whole === l.whole ? ex : _jax_respelled(ex, to, from)
    _JaxLink(part, whole, l.kind, l.args, spelled(l.read), spelled(l.container), l.sure, l.put)
end
function _jax_names_rename!(w, from, to)
    links = w.state.links
    for (k, l) in enumerate(links)
        links[k] = _jax_renamed(l, from, to)
        any(a -> _jax_reads_name(a, from), l.args) && (links[k] = _jax_unsure(links[k]))
    end
    haskey(w.state.missed, from) && (w.state.missed[to] = pop!(w.state.missed, from))
    from in w.state.views && push!(delete!(w.state.views, from), to)
    nothing
end
_jax_reads_name(ex, s::Symbol) = ex === s || ex isa Expr && any(a -> _jax_reads_name(a, s), ex.args)

# `s` takes a new value. Its old array stays among the links without a name of
# its own, as two other names may share it, and the caller may read it later.
# Returns what the links call it.
function _jax_names_rebind!(w, s::Symbol)
    push!(w.known, s)
    caller = s in w.live && !haskey(w.unnamed, _jax_caller_name(s))
    old = caller ? _jax_caller_name(s) : _jax_unnamed!(w, string(s, " before statement ", _jax_site_number(w)))
    caller || delete!(w.state.missed, s)
    w.unnamed[old] = caller
    _jax_names_rename!(w, s, old)
    old
end
# A name for an array without one. A loop's body comes here again with another
# array: what the links call the one of the pass before, and of all passes
# before that together.
function _jax_unnamed!(w, text)
    name, earlier = Symbol(text), Symbol(text, " in an earlier pass")
    linked(n) = any(l -> n in (l.part, l.whole), w.state.links)
    if linked(name)
        w.unnamed[earlier] = false
        several = linked(earlier)
        _jax_names_rename!(w, name, earlier)
        several && map!(l -> earlier in (l.part, l.whole) ? _jax_unsure(l) : l, w.state.links, w.state.links)
    end
    w.unnamed[name] = false
    name
end
# An array without a name that has one after all takes it (`a, b = b, a`), and one
# with a single link joins no two names.
function _jax_names_prune!(w)
    links = w.state.links
    nameless(n) = get(w.unnamed, n, true) === false
    while true
        k = findfirst(l -> l.kind === :same && (nameless(l.part) || nameless(l.whole)), links)
        k === nothing && break
        l = links[k]
        from, to = nameless(l.part) ? (l.part, l.whole) : (l.whole, l.part)
        deleteat!(links, k)
        if !l.sure
            map!(o -> from in (o.part, o.whole) ? _jax_unsure(o) : o, links, links)
            delete!(w.state.views, from)
        end
        _jax_names_rename!(w, from, to)
    end
    while true
        count = Dict{Symbol,Int}()
        for l in links, n in (l.part, l.whole)
            count[n] = get(count, n, 0) + 1
        end
        single(n) = nameless(n) && count[n] == 1
        any(l -> single(l.part) || single(l.whole), links) || break
        filter!(l -> !(single(l.part) || single(l.whole)), links)
    end
    filter!(l -> l.part !== l.whole, links)
    unique!(_jax_link_key, links)
    nothing
end

# Both paths' links and missed stores. A link only one of them has is not sure.
function _jax_names_join(a::_JaxNamesState, b::_JaxNamesState)
    links = _JaxLink[]
    for (these, others) in ((a.links, b.links), (b.links, a.links)), l in these
        any(o -> _jax_link_key(o) == _jax_link_key(l), links) && continue
        k = findfirst(o -> _jax_link_key(o) == _jax_link_key(l), others)
        push!(links, k !== nothing && others[k].sure ? l : _jax_unsure(l))
    end
    missed = Dict(k => copy(v) for (k, v) in a.missed)
    for (name, list) in b.missed, m in list
        _jax_miss!(get!(() -> _JaxMissed[], missed, name), m)
    end
    _JaxNamesState(links, missed, intersect(a.views, b.views))
end
_jax_same_names(a::_JaxNamesState, b::_JaxNamesState) = a.views == b.views &&
    Set((_jax_link_key(l), l.sure) for l in a.links) ==
        Set((_jax_link_key(l), l.sure) for l in b.links) &&
    Dict(k => Set(map(_jax_missed_key, v)) for (k, v) in a.missed) ==
        Dict(k => Set(map(_jax_missed_key, v)) for (k, v) in b.missed)
_jax_missed_key(m::_JaxMissed) = (objectid(m.site), m.written, m.through, m.field,
                                  [(_jax_link_key(l), l.sure, up) for (l, up) in m.steps])
_jax_miss!(list, m::_JaxMissed) =
    any(o -> _jax_missed_key(o) == _jax_missed_key(m), list) || push!(list, m)

# The value of the name `s`, or of the field `field` of it, is read.
function _jax_names_value!(w, s::Symbol, field = nothing)
    list = get(w.state.missed, s, nothing)
    list === nothing && return
    missed = filter(list) do m
        (field === nothing || m.field === nothing || m.field == field ||
             field === _JAX_NO_FIELD && _jax_entry_lacks(m))
    end
    _jax_give_stores!(w, s, missed)
end
# Adds the stores `missed` to the name `s`, once per walk. One that is an error
# already stays that, so the walks come to an end.
function _jax_give_stores!(w, s, missed)
    s in w.live && !haskey(w.unnamed, _jax_caller_name(s)) && append!(w.handed, [(s, m) for m in missed])
    for m in missed
        any(a -> a.name === s && a.statement === nothing && _jax_missed_key(a.missed) == _jax_missed_key(m),
            get(w.added, m.site, ())) && continue
        key = (s, _jax_missed_key(m))
        key in w.given && continue
        push!(w.given, key)
        _jax_add_store!(w, s, m)
    end
    isempty(missed) || filter!(m -> !(m in missed), get(w.state.missed, s, _JaxMissed[]))
    nothing
end

# Functions that read no entry of their argument.
const _JAX_SHAPE_READERS = (length, size, axes, eachindex, ndims, eltype, similar, isempty,
                            firstindex, lastindex, typeof, zero, LinearIndices, CartesianIndices)

# The reads and stores of an expression, from left to right.
function _jax_names_read!(w::_JaxNamesPass, ex)
    ex isa Symbol && return _jax_names_value!(w, ex)
    ex isa Expr || return
    head = ex.head
    if head in (:quote, :inert, :function, :local, :global)
        head === :local && _each(a -> Meta.isexpr(a, :(=)) && _jax_names_read!(w, a), ex.args)
    elseif head === :(=) || haskey(_JAX_UPDATING, head) || _jax_dotted_store(ex)
        _jax_names_assignment!(w, ex)
    elseif head in (:block, :if, :elseif, :&&, :||, :let, :for, :while, :return)
        site = w.site
        _jax_names_statement!(w, ex, true)
        w.site = site
    elseif head === :macrocall
        name, views = _jax_macro_name(ex), w.views
        w.views = views || name === Symbol("@views")
        for a in ex.args[2:end]
            a isa LineNumberNode || _jax_names_read!(w, a)
        end
        w.views = views
    elseif head === :->
        _jax_names_closure!(w, _jax_binder_names!(Set{Symbol}(), ex.args[1]), ex.args[2])
    elseif head === :generator
        bound, elements = Set{Symbol}(), Dict{Symbol,Vector{_JaxLink}}()
        for iteration in ex.args[2:end]
            Meta.isexpr(iteration, :filter) && (iteration = iteration.args[end])
            Meta.isexpr(iteration, :(=)) || continue
            _jax_names_read!(w, iteration.args[2])
            _jax_binder_names!(bound, iteration.args[1])
            merge!(elements, _jax_names_element(w, iteration, iteration.args...))
        end
        _jax_names_closure!(w, bound, ex.args[1], elements)
    elseif head in (:tuple, :parameters)
        _each(a -> _jax_names_read!(w, _labeled_value(a)), ex.args)
    elseif head === :kw
        _jax_names_read!(w, ex.args[2])
    elseif head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        ex.args[1] isa Symbol ? _jax_names_value!(w, ex.args[1], ex.args[2].value) :
            _jax_names_read!(w, ex.args[1])
    elseif head === :ref && length(ex.args) == 2 && ex.args[1] isa Symbol && ex.args[2] isa Int
        _jax_names_value!(w, ex.args[1], ex.args[2])
    elseif head === :call
        _jax_names_call!(w, ex)
    elseif head === :do && Meta.isexpr(ex.args[1], :call)
        call = ex.args[1].args
        _jax_names_call!(w, Expr(:call, call[1], ex.args[2], call[2:end]...))
    else
        _each(a -> _jax_names_read!(w, a), ex.args)
    end
    nothing
end
# A function written in place may run at any later point, or never; its body is
# read here as a loop's is. `elements` are the links of names it binds.
# `held` is the one that takes what the call before returned.
function _jax_names_closure!(w, bound, body, elements = Dict{Symbol,Vector{_JaxLink}}(), held = nothing)
    names = sort!(collect(bound))
    links(n) = map(_jax_unsure, _JaxLink[get(elements, n, _JaxLink[]);
        n === held ? something(_jax_value_links(w, _JAX_NEW_NAME, body), _JaxLink[]) : _JaxLink[]])
    _jax_names_scope!(w, bound, body) do outer
        _jax_names_repeat!(w) do
            _jax_names_bind!(w, names, map(links, names), outer)
            _jax_names_read!(w, body)
            held === nothing || _jax_keep_value!(w, body, _jax_returned_values!(Any[], body))
        end
    end
end
# The fields of its argument `k` that `f` may read as they were at the call,
# `nothing` for any. `d = cache.work` whose next use is `d .= x` reads none.
function _jax_read_fields(returned, f, k)
    get!(returned, (f, :reads, k)) do
        sources = f isa Function ? _jax_recorded_sources(f) : ()
        isempty(sources) && return nothing
        fields = Set{Any}()
        for (names, body, mod, vararg, captures) in sources
            k > length(names) - vararg && return nothing
            _jax_read_fields!(fields, body, names[k], nothing, _jax_source_callee(mod, captures)) || return nothing
        end
        fields
    end
end
_jax_source_callee(mod, captures) = head -> head isa Symbol && haskey(captures, head) ?
    getfield(captures, head) : _jax_static_callee(mod, head, ())
# `block` is the block that `ex` is a statement of.
function _jax_read_fields!(fields, ex, n, block, callee)
    ex === n && return false
    ex isa Expr && !(ex.head in (:quote, :inert)) || return true
    if Meta.isexpr(ex, :., 2) && ex.args[1] === n && ex.args[2] isa QuoteNode
        push!(fields, ex.args[2].value)
        return true
    elseif Meta.isexpr(ex, :(=), 2) && block !== nothing
        target, value = ex.args
        # `v = view(cache.work, :, 1); v .= x` reads none of the field either.
        while Meta.isexpr(value, :call) && any(g -> g === callee(value.args[1]), (view, vec, reshape)) &&
                !any(a -> _jax_reads_name(a, n), value.args[3:end])
            value = value.args[2]
        end
        if target isa Symbol && Meta.isexpr(value, :., 2) && value.args[1] === n && value.args[2] isa QuoteNode
            _jax_overwritten_next(block, ex, target, callee) || push!(fields, value.args[2].value)
            return true
        elseif value === n && _jax_property_destructuring(target)
            for name in _jax_target_parts(target)
                name isa Symbol || return false
                _jax_overwritten_next(block, ex, name, callee) || push!(fields, name)
            end
            return true
        end
    end
    all(a -> _jax_read_fields!(fields, a, n, ex.head === :block ? ex : nothing, callee), ex.args)
end
# Whether the first statement of `block` after `statement` that has the name `d`
# gives every entry of it a new value: `d .= x`, `fill!(d, x)`, or
# `for i in eachindex(d); d[i] = x[i]; end`.
function _jax_overwritten_next(block, statement, d, callee)
    at = findfirst(s -> s === statement, block.args)
    k = findnext(s -> _jax_reads_name(s, d), block.args, at + 1)
    # Another arm, or what comes after a `let`, may read it.
    k === nothing && return false
    s = block.args[k]
    Meta.isexpr(s, (Symbol(".="), :call)) && s.args[end] isa Union{Symbol,Expr} && _jax_reads_name(s.args[end], d) && return false
    Meta.isexpr(s, Symbol(".="), 2) && return s.args[1] === d
    Meta.isexpr(s, :call, 3) && return callee(s.args[1]) === fill! && s.args[2] === d
    Meta.isexpr(s, :for) && Meta.isexpr(s.args[1], :(=), 2) && s.args[1].args[1] isa Symbol || return false
    i, over = s.args[1].args
    Meta.isexpr(over, :call, 2) && callee(over.args[1]) === eachindex && over.args[2] === d || return false
    entry = Expr(:ref, d, i)
    first = findfirst(a -> _jax_reads_name(a, d), s.args[2].args)
    store = s.args[2].args[first]
    # Any other use of `d` in the loop is of the entry it just wrote.
    Meta.isexpr(store, :(=), 2) && store.args[1] == entry && !_jax_reads_name(store.args[2], d) &&
        !_jax_rebinds(s.args[2], i) && !_jax_reads_name(_jax_without(s.args[2], entry), d)
end
_jax_without(ex, part) = ex == part ? nothing :
    ex isa Expr ? Expr(ex.head, Any[_jax_without(a, part) for a in ex.args]...) : ex
# The `init` of `foldl((held, x) -> ..., xs; init)`.
function _jax_fold_start(f, arguments)
    any(g -> g === f, (foldl, foldr, reduce)) || return nothing
    for a in arguments, item in (Meta.isexpr(a, :parameters) ? a.args : Any[a])
        item === :init && return item
        Meta.isexpr(item, (:kw, :(=)), 2) && item.args[1] === :init && return item.args[2]
    end
    nothing
end
function _jax_names_call!(w, ex)
    head, arguments = ex.args[1], ex.args[2:end]
    f = w.callee(head)
    shape = any(g -> g === f, _JAX_SHAPE_READERS)
    head isa Expr && _jax_names_read!(w, head)
    at = findfirst(a -> Meta.isexpr(a, :->), arguments)
    closure = at === nothing ? nothing : arguments[at]
    plain = f !== nothing && !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), arguments)
    for (k, a) in enumerate(arguments)
        a === closure || shape && a isa Symbol && continue
        # Of a record that lacks a store, only what `f` may read matters.
        fields = plain && a isa Symbol && any(m -> m.field !== nothing, get(w.state.missed, a, ())) ?
            _jax_read_fields(w.returned, f, k) : nothing
        fields === nothing ? _jax_names_read!(w, a) :
            _each(m -> m.field === nothing && _jax_give_stores!(w, a, [m]), copy(w.state.missed[a]))
        fields === nothing || _each(field -> _jax_names_value!(w, a, field), sort!(collect(fields); by = string))
    end
    if closure !== nothing
        # `map(q -> ..., rows)`: the function takes elements of the arrays, in
        # `sum(q -> ..., rows)` and `mapreduce(q -> ..., +, rows)` too.
        signature, body = closure.args
        own = Meta.isexpr(signature, :tuple) ? signature.args : Any[signature]
        over = Any[a for a in arguments if a !== closure && !Meta.isexpr(a, (:parameters, :kw, :...))]
        elements = Dict{Symbol,Vector{_JaxLink}}()
        start = _jax_fold_start(f, arguments)
        held = start === nothing ? 0 : f === foldr ? 2 : 1
        carried = held in eachindex(own) && own[held] isa Symbol ? own[held] : nothing
        carried === nothing || (elements[carried] = _jax_names_links(w, _JAX_NEW_NAME, start))
        for (i, v) in enumerate(own), (j, a) in enumerate(over)
            (i == held || length(own) == length(over) && i != j) && continue
            for (n, links) in _jax_names_element(w, closure, v, a)
                append!(get!(() -> _JaxLink[], elements, n), links)
            end
        end
        _jax_names_closure!(w, _jax_binder_names!(Set{Symbol}(), signature), body, elements, carried)
    end
    if any(a -> a isa Symbol && haskey(w.writers, a), ex.args)
        # Another function that is given one may call it with any argument.
        written = get(w.writers, head, eachindex(arguments))
        for (k, a) in enumerate(filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments))
            a, path = _jax_store_path(a)
            k in written && a isa Symbol && a in w.known && !haskey(w.writers, a) || continue
            field = !isempty(path) && first(path) isa QuoteNode ? first(path).value : nothing
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, a),
                       _JaxMissed(w.site, a, Tuple{_JaxLink,Bool}[], true, field))
            _jax_names_store!(w, a, isempty(path) ? nothing : path, true)
        end
    end
    (f === nothing || any(a -> Meta.isexpr(a, :...), arguments)) && return
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
    grows = f === push! || f === append!
    for (k, a) in enumerate(positional)
        grows && k == 1 && continue
        a isa Symbol && a in w.known && _jax_may_write(f, k, w.memo; perhaps = true) &&
            _jax_names_store!(w, a, nothing, true)
    end
    # `push!(rows, r)` leaves the entries of `rows` as they are, and it holds `r` now.
    if grows && !isempty(positional) && positional[1] isa Symbol && positional[1] in w.known
        rows = positional[1]
        for (k, a) in enumerate(positional[2:end])
            part = _jax_names_part!(w, a, (:grown, k))
            part === nothing || part === rows || _jax_push_link!(w, f === push! ?
                _JaxLink(part, rows, :entry, Any[_JAX_SOME_ENTRY], nothing, rows, false, true) :
                _JaxLink(rows, part, :rows, Any[], nothing, part, false))
        end
    end
    # A field that `f` writes through a view: its translation hands none back.
    _jax_returned_arguments!(w.returned, f, w.memo)
    for (k, field, container) in get(w.returned, (f, :fields), ())
        k <= length(positional) || continue
        a, path = _jax_store_path(positional[k])
        if !(a isa Symbol)
            a, path = _jax_names_part!(w, positional[k]), Any[]
            a === nothing && continue
        end
        a in w.known || haskey(w.unnamed, a) || continue
        push!(path, field isa Int ? Any[field] : QuoteNode(field))
        # Where it wrote an entry of the field, one that is a number is a copy.
        inside = Tuple{_JaxLink,Bool}[]
        container === nothing || push!(inside, (_JaxLink(_JAX_NEW_NAME, a, :entry, Any[_JAX_SOME_ENTRY], nothing,
            _jax_respelled(container, positional[k]), false), false))
        a in w.known && _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, a), _JaxMissed(w.site, a,
            inside, true, first(path) isa QuoteNode ? first(path).value : field))
        _jax_names_store!(w, a, path, true, inside)
    end
end

# The records that `merge(r, (; a))` or `(; r..., a)` takes fields from, without the
# stores that a function made into those: the new record lacks them until one reads
# the field.
function _jax_put_off!(w, ex)
    records = Meta.isexpr(ex, :call) && w.callee(ex.args[1]) === merge ? ex.args[2:end] :
        Meta.isexpr(ex, :tuple) ? [a.args[1] for a in _jax_record_items(ex) if Meta.isexpr(a, :...)] : Any[]
    by_function(m) = m.field !== nothing && (isempty(m.steps) || m.steps[1][1].part === _JAX_NEW_NAME)
    put_off = Pair{Symbol,Vector{_JaxMissed}}[]
    for r in unique(records)
        list = r isa Symbol ? filter(by_function, get(w.state.missed, r, _JaxMissed[])) : _JaxMissed[]
        isempty(list) && continue
        filter!(!by_function, w.state.missed[r])
        push!(put_off, r => list)
    end
    put_off
end
function _jax_names_assignment!(w, ex)
    lhs, rhs = ex.args
    while Meta.isexpr(lhs, :(::))
        lhs = lhs.args[1]
    end
    Meta.isexpr(lhs, :call) && return
    dotted = _jax_dotted_store(ex)
    lacks = lhs isa Symbol && ex.head === :(=) ? _jax_put_off!(w, rhs) : Pair{Symbol,Vector{_JaxMissed}}[]
    _jax_names_read!(w, rhs)
    if lhs isa Symbol && !dotted
        ex.head === :(=) || _jax_names_value!(w, lhs)
        links = ex.head === :(=) ? _jax_names_links(w, _JAX_NEW_NAME, rhs) : _JaxLink[]
        view = ex.head === :(=) && _jax_names_view(w, rhs)
        taken = _JaxMissed[]
        for (r, list) in lacks
            append!(get!(() -> _JaxMissed[], w.state.missed, r), list)
            k = findfirst(l -> l.kind === :rest && l.whole === r, links)
            k === nothing ? _jax_give_stores!(w, r, list) :
                append!(taken, filter(m -> !((m.field isa Int ? m.field : QuoteNode(m.field)) in links[k].args), list))
        end
        _jax_names_bind!(w, [lhs], [links])
        isempty(taken) || _each(m -> _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, lhs), m), taken)
        view && push!(w.state.views, lhs)
        return
    elseif Meta.isexpr(lhs, :tuple)
        _jax_names_bind!(w, _jax_names_target_links(w, lhs, rhs)...)
        return _each(t -> Meta.isexpr(t, :ref) && _jax_names_assignment!(w, Expr(:(=), t, nothing)),
                       lhs.args)
    end
    root, path = _jax_store_path(lhs)
    _each(step -> step isa Vector && _each(i -> _jax_names_read!(w, i), step), path)
    root isa Symbol || return _jax_names_read!(w, root)
    store = lhs isa Symbol ? ex : lhs
    haskey(w.followed, store) || (w.followed[store] = Set{Symbol}())
    union!(w.followed[store], _jax_names_wholes(w, root))
    whole = dotted && isempty(path) && ex.head === Symbol(".=")
    whole ? delete!(w.state.missed, root) :
        _jax_names_value!(w, root, !isempty(path) && first(path) isa QuoteNode ?
                                       first(path).value : nothing)
    # `rows[i] = r`: the vector holds the array `r`, not a copy of it. A view is
    # copied: the entries of `rows` are arrays, unless they are views themselves.
    views = any(l -> l.whole === root && l.kind === :entry && l.part in w.state.views, w.state.links)
    _jax_names_store!(w, root, path, dotted)
    if ex.head === :(=) && length(path) == 1 && only(path) isa Vector && (views || !_jax_names_view(w, rhs))
        perhaps = views || _jax_perhaps_view(w, rhs isa Symbol ? filter(l -> l.part === rhs, w.state.links) :
                                                    _jax_names_links(w, _JAX_NEW_NAME, rhs))
        part = _jax_names_part!(w, rhs)
        part === nothing ||
            _jax_push_link!(w, _JaxLink(part, root, :entry, only(path), lhs, root, !perhaps, true))
        _jax_names_prune!(w)
    end
    nothing
end
# Whether the value of `ex` is a view, or a wrapper of one, in every case.
function _jax_names_view(w, ex)
    ex isa Symbol && return ex in w.state.views
    ex isa Expr || return false
    head = ex.head
    if head in (:(::), Symbol("'")) || head === :(=) && ex.args[1] isa Symbol
        return head === Symbol("'") || _jax_names_view(w, ex.args[1])
    elseif head === :block
        k = findlast(s -> !(s isa LineNumberNode), ex.args)
        return k !== nothing && _jax_names_view(w, ex.args[k])
    elseif head in (:if, :elseif)
        return length(ex.args) == 3 && _jax_names_view(w, ex.args[2]) && _jax_names_view(w, ex.args[3])
    elseif head === :macrocall
        name, views = _jax_macro_name(ex), w.views
        name === Symbol("@view") && return true
        name in _JAX_TRANSPARENT_MACROS || return false
        w.views = views || name === Symbol("@views")
        found = _jax_names_view(w, ex.args[end])
        w.views = views
        return found
    elseif head === :ref
        return w.views && any(_jax_written_slice, ex.args[2:end])
    elseif head === :call && length(ex.args) >= 2
        f = w.callee(ex.args[1])
        any(g -> g === f, (view, transpose, adjoint)) && return true
        any(g -> g === f, (vec, reshape, identity)) && return _jax_names_view(w, ex.args[2])
        f === nothing || _jax_returned_arguments!(w.returned, f, w.memo)
        return get(w.returned, (f, :view), false)
    end
    false
end
# Whether one of `links` leads to an array that may be a view.
_jax_perhaps_view(w, links, seen = Set{Symbol}()) = any(links) do l
    l.kind in (:view, :flip, :other) && return true
    l.kind in (:same, :shape) && !(l.whole in seen) || return false
    push!(seen, l.whole)
    _jax_perhaps_view(w, filter(o -> o.part === l.whole, w.state.links), seen)
end
# What the links call `ex`, which this statement puts into something it makes: its
# name, or one made up for an array it shares (`r.a`, `view(a, :, 1)`). `place`
# is where in it: two copies, `[copy(a), copy(a)]`, are two arrays.
function _jax_names_part!(w, ex, place = "")
    ex isa Symbol && return ex in w.known ? ex : nothing
    outer = w.place
    w.place = (outer..., place)
    links = _jax_names_links(w, _JAX_NEW_NAME, ex)
    # A record of copies is as new as a copy.
    new(l) = l.kind === :rows || l.whole === _JAX_NEW_NAME
    copied = all(new, links) ? string(" at ", join(w.place, ", ")) : ""
    w.place = outer
    isempty(links) && return nothing
    name = _jax_unnamed!(w, string("`", ex, "`", copied, " of statement ", _jax_site_number(w)))
    end_name(n) = n === _JAX_NEW_NAME ? name : n
    for l in links
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            _jax_respelled(l.read, name), _jax_respelled(l.container, name), l.sure, l.put))
    end
    _jax_names_view(w, ex) && push!(w.state.views, name)
    name
end
# The arrays that `s` is a part of and that are part of no other.
function _jax_names_wholes(w, s, seen = Set{Symbol}())
    found = Set{Symbol}()
    push!(seen, s)
    for l in w.state.links
        l.part === s && !(l.whole in seen) || continue
        above = _jax_names_wholes(w, l.whole, copy(seen))
        union!(found, isempty(above) ? (l.whole,) : above)
    end
    found
end
# Whether this pass hands a store into a view on to the array it is a view of.
# The view of an array that is itself a view from elsewhere, one that a
# function without a recorded source returned, is not followed that far.
function _jax_followed_store(ctx::_JaxContext, key, target::_PyVal)
    target.origin isa _JaxRowView || return false
    wholes = get(get(ctx.mod.helper_names, :followed_stores, IdDict()), key, ())
    !isempty(wholes) && all(wholes) do s
        haskey(ctx.locals, s) || return false
        a = ctx.locals[s]
        !(a.origin isa _JaxRowView || a.origin isa _JaxRowShape && a.origin.stored) &&
            !_jax_borrowed_buffer(ctx, a)
    end
end

# `a.f[i][j]` as the name `a` and the steps from it, a field's name or indices.
function _jax_store_path(target)
    path = Any[]
    while true
        if Meta.isexpr(target, :ref)
            pushfirst!(path, target.args[2:end])
        elseif Meta.isexpr(target, :., 2) && target.args[2] isa QuoteNode
            pushfirst!(path, target.args[2])
        else
            return target, path
        end
        target = target.args[1]
    end
end

# The names an assignment binds and the links of each, read before it binds any.
const _JAX_NEW_NAME = Symbol("the new name")
const _JAX_SOME_ENTRY = Symbol("some entry")
function _jax_names_target_links(w, target, value)
    targets, links = Symbol[], Vector{_JaxLink}[]
    _jax_names_targets!(targets, links, w, target, value)
    targets, links
end
# The parts of a tuple target may be tuples themselves, or have a type.
function _jax_names_targets!(targets, links, w, target, value)
    while Meta.isexpr(target, :(::))
        target = target.args[1]
    end
    if target isa Symbol
        push!(targets, target)
        push!(links, _jax_names_links(w, _JAX_NEW_NAME, value))
    end
    Meta.isexpr(target, :tuple) || return
    parts = _jax_target_parts(target)
    properties = _jax_property_destructuring(target)
    plain = Meta.isexpr(value, :tuple) &&
        !any(a -> Meta.isexpr(a, (:parameters, :(=), :kw, :...)), value.args)
    for (k, part) in enumerate(parts)
        if Meta.isexpr(part, :...)
            rest = plain ? Expr(:tuple, value.args[k:end]...) : value
            _jax_names_targets!(targets, links, w, part.args[1], rest)
            plain || isempty(links) || (links[end] = map(links[end]) do l
                _JaxLink(l.part, l.whole, :other, Any[], nothing, l.whole, false)
            end)
            continue
        end
        _jax_names_targets!(targets, links, w, part,
            plain ? get(value.args, k, nothing) : value isa Union{Symbol,Expr} && !Meta.isexpr(value, :tuple) ?
                Expr(:., value, QuoteNode(properties ? part : k)) : nothing)
    end
end
# Binds `targets` together: a link to a name that is bound here means the array
# this name had before (`a, b = b, a`). `outer` gives the names a scope hides.
function _jax_names_bind!(w, targets, links, outer = nothing)
    before = Dict{Symbol,Symbol}(outer === nothing ? [] : outer)
    for t in targets
        old = _jax_names_rebind!(w, t)
        outer === nothing && (before[t] = old)
    end
    for (t, list) in _zip(targets, links), l in list
        end_name(n) = n === _JAX_NEW_NAME ? t : get(before, n, n)
        # The position of `enumerate` is the new one that is bound here too.
        fits = !any(n -> !(n in values(w.counters)) && any(a -> _jax_reads_name(a, n), l.args), keys(before))
        # `(b, a) = (a, a)`: both share the array `a` named before.
        spelled(ex) = l.whole === _JAX_NEW_NAME ? _jax_respelled(ex, t) :
            _jax_respelled(_jax_respelled(ex, end_name(l.whole), l.whole), t)
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            spelled(l.read), spelled(l.container), l.sure && fits, l.put))
    end
    _jax_names_prune!(w)
end
_jax_respelled(ex, t, from = _JAX_NEW_NAME) = ex === from ? t :
    ex isa Expr ? Expr(ex.head, Any[ex.head === :parameters && a === from ? Expr(:kw, a, t) :
                                    _jax_respelled(a, t, from) for a in ex.args]...) : ex
function _jax_push_link!(w, l::_JaxLink)
    filter!(o -> _jax_link_key(o) != _jax_link_key(l), w.state.links)
    push!(w.state.links, l)
    nothing
end

# The values that assignments in `ex` give the name `n`.
function _jax_values_of!(values, ex, n)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :function)) || return values
    ex.head === :(=) && ex.args[1] === n && push!(values, ex.args[2])
    _each(a -> _jax_values_of!(values, a, n), ex.args)
    values
end

# The links that `name = ex` makes.
function _jax_names_links(w, name::Symbol, ex)
    link(kind, whole, args, read = ex; sure = true) =
        whole isa Symbol ? (whole in w.known ?
            _JaxLink[_JaxLink(name, whole, kind, args, read, whole, sure)] : _JaxLink[]) :
        # An entry of a field, a view of a view: the name it starts from.
        _jax_link_root(w, name, kind, whole, args, read)
    ex isa Symbol && return link(:same, ex, Any[])
    # `Vector{Float64}[]` and `()` hold no array.
    ex isa Expr && !isempty(ex.args) || return _JaxLink[]
    head = ex.head
    if head === :(::) || ex.args[1] isa Symbol &&
            (head === :(=) || haskey(_JAX_UPDATING, head) || _jax_dotted_store(ex))
        return _jax_names_links(w, name, ex.args[1])
    elseif head === :block
        k = findlast(s -> !(s isa LineNumberNode), ex.args)
        return k === nothing ? _JaxLink[] : _jax_names_links(w, name, ex.args[k])
    elseif head in (:if, :elseif) && length(ex.args) == 3
        return map(_jax_unsure, [_jax_names_links(w, name, ex.args[2]);
                                 _jax_names_links(w, name, ex.args[3])])
    elseif head === :let
        kept = _jax_value_links(w, name, ex)
        kept === nothing || return kept
        # A copy, of the body of a comprehension: what its names were bound to.
        bound = _jax_declared_locals!(Set{Symbol}(), ex.args[2])
        value = ex.args[2]
        while Meta.isexpr(value, :block)
            k = findlast(s -> !(s isa LineNumberNode), value.args)
            value = k === nothing ? nothing : value.args[k]
        end
        values = Any[value]
        for b in reverse(Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
            b isa LineNumberNode && continue
            _jax_binder_names!(bound, Meta.isexpr(b, :(=)) ? b.args[1] : b)
            Meta.isexpr(b, :(=)) && b.args[1] isa Symbol && !_jax_reads_name(b.args[2], b.args[1]) || continue
            n, given = b.args
            # What its body binds `n` to later, and the given one unless that comes first.
            later = _jax_values_of!(Any[], ex.args[2], n)
            spelled = Any[_jax_respelled(v, given, n) for v in later]
            (isempty(later) || last(_jax_writes_given(ex.args[2], n))) && push!(spelled, given)
            values = unique(Any[_jax_respelled(v, s, n) for v in values for s in spelled])
            # Too many ways to spell it: any array it names may be part of it.
            length(values) > 64 && return _JaxLink[_JaxLink(name, s, :other, Any[], nothing, s, false)
                for s in sort!(collect(w.known)) if !haskey(w.unnamed, s) && !(s in bound) && _jax_reads_name(ex, s)]
        end
        return unique(_jax_link_key, _JaxLink[_jax_unsure(l) for v in values for l in _jax_names_links(w, name, v)
                                              if !(l.whole in bound)])
    elseif head === :macrocall
        macro_name = _jax_macro_name(ex)
        macro_name === Symbol("@view") && Meta.isexpr(ex.args[end], :ref) &&
            return link(:view, ex.args[end].args[1], ex.args[end].args[2:end])
        macro_name in _JAX_TRANSPARENT_MACROS || return _JaxLink[]
        views = w.views
        w.views = views || macro_name === Symbol("@views")
        links = _jax_names_links(w, name, ex.args[end])
        w.views = views
        return links
    elseif head === :ref && (Meta.isexpr(ex.args[1], :curly) ||
                             ex.args[1] isa Symbol && !(ex.args[1] in w.known) && w.callee(ex.args[1]) isa Type)
        # `Vector{Float64}[a, b]` holds the arrays, as `[a, b]` does.
        return _jax_names_links(w, name, Expr(:vect, ex.args[2:end]...))
    elseif head === :ref
        # Within `@views`, `a[i]` is a view where `i` is a range or a vector.
        slice = any(_jax_written_slice, ex.args[2:end])
        views = w.views && (slice || !all(i -> i isa Int, ex.args[2:end]))
        return link(views ? :view : :entry, ex.args[1], ex.args[2:end],
                    views ? Expr(:call, QuoteNode(slice ? view : Base.maybeview), ex.args...) : ex)
    elseif head === :. && ex.args[2] isa QuoteNode
        key = ex.args[2].value
        return link(:field, ex.args[1], Any[key isa Symbol ? ex.args[2] : key],
                    ex.args[2].value isa Int ? Expr(:ref, ex.args[1], ex.args[2].value) : ex)
    elseif head === Symbol("'")
        return link(:flip, ex.args[1], Any[])
    elseif head === :tuple
        return _jax_record_links(w, name, ex)
    elseif head === :vect
        parts = [k => _jax_names_part!(w, a, k) for (k, a) in enumerate(ex.args)]
        return _JaxLink[_JaxLink(a, name, :entry, Any[k], Expr(:ref, name, k), name, true, true)
                        for (k, a) in parts if a !== nothing]
    elseif head === :vcat
        return _jax_vector_links(w, name, ex.args)
    elseif head in (:comprehension, :typed_comprehension) && Meta.isexpr(ex.args[end], :generator)
        # `[view(a, :, k) for k in 1:2]`, `[r for r in rows]`: some entry shares it.
        value, iterations... = ex.args[end].args
        for iteration in reverse(iterations)
            Meta.isexpr(iteration, :(=), 2) || return _JaxLink[]
            variable, over = iteration.args
            variable isa Symbol && !_jax_reads_name(over, variable) || continue
            f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
            value = _jax_respelled(value, any(g -> g === f, (:, eachindex, axes, Base.OneTo)) ?
                _JAX_SOME_ENTRY : _jax_loop_step(f, over, _JAX_SOME_ENTRY)[1], variable)
        end
        return _jax_vector_links(w, name, Any[Expr(:vect, value)])
    elseif head === :call && length(ex.args) >= 2
        f, a, rest = w.callee(ex.args[1]), ex.args[2], ex.args[3:end]
        f === view || f === Base.maybeview ? (return link(:view, a, rest)) :
            f === vec || f === reshape ? (return link(:shape, a, rest)) :
            f === transpose || f === adjoint ? (return link(:flip, a, Any[])) :
            f === identity || f === push! || f === append! ? (return _jax_names_links(w, name, a)) :
            f === float ? (return link(:same, a, Any[])) :
            (f === first || f === last) && !isempty(rest) ? (return _jax_vector_links(w, name, Any[a])) :
            f === first ? (return link(:entry, a, Any[1], Expr(:ref, a, 1))) :
            f === last ? (return link(:entry, a, Any[:end], Expr(:ref, a, :end); sure = false)) :
            f === convert && length(rest) == 1 ? (return _jax_names_links(w, name, only(rest))) :
            f === vcat ? (return _jax_vector_links(w, name, Any[a; rest])) :
            f === copy || f === collect ? (return link(:rows, a, Any[]; sure = false)) :
            f === only ? (return link(:entry, a, Any[1], Expr(:ref, a, 1))) :
            f === getindex ? (return _jax_names_links(w, name, Expr(:ref, a, rest...))) :
            f === tuple ? (return _jax_names_links(w, name, Expr(:tuple, a, rest...))) :
            (f === getfield || f === getproperty) && length(rest) == 1 && (only(rest) isa Union{QuoteNode,Int}) ?
                (return _jax_names_links(w, name, Expr(:., a, only(rest) isa Int ? QuoteNode(only(rest)) : only(rest)))) : nothing
        if f === ifelse && length(rest) == 2
            return map(_jax_unsure, [_jax_names_links(w, name, rest[1]);
                                     _jax_names_links(w, name, rest[2])])
        elseif f === merge
            return _jax_merged_links(w, name, ex.args[2:end])
        end
        start = _jax_fold_start(f, ex.args[2:end])
        at = start === nothing ? nothing : findfirst(a -> Meta.isexpr(a, :->), ex.args)
        # `foldl((held, x) -> ..., xs; init)` is `init` or what the function returned.
        at === nothing || return map(_jax_unsure, _JaxLink[_jax_names_links(w, name, start);
            something(_jax_value_links(w, name, ex.args[at].args[2]), _JaxLink[])])
        f === nothing && return _JaxLink[]
        return _jax_returned_links(w, name, f, ex)
    end
    _JaxLink[]
end
# A vector made of the entries of `parts`: the arrays among them are shared.
function _jax_vector_links(w, name, parts)
    links = _JaxLink[]
    for (i, part) in enumerate(parts), (j, entry) in enumerate(Meta.isexpr(part, :vect) ? part.args : Any[part])
        whole = _jax_names_part!(w, entry, (i, j))
        whole === nothing && continue
        # An array among the entries, or the vector the entries are from.
        push!(links, part === entry ? _JaxLink(name, whole, :rows, Any[], nothing, whole, false) :
            _JaxLink(whole, name, :entry, Any[_JAX_SOME_ENTRY], nothing, name, false, true))
    end
    links
end
# A function with a recorded source may return its argument, a view of it or a
# record that holds it. `field`: only this one of the result is meant.
function _jax_returned_links(w, name, f, ex, field = nothing)
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
    any(a -> Meta.isexpr(a, :...), positional) && return _JaxLink[]
    links = _JaxLink[]
    for (k, key, held, sliced) in _jax_returned_arguments!(w.returned, f, w.memo)
        k <= length(positional) && (key === nothing || key isa Pair || field === nothing || key == field) || continue
        given = positional[k]
        part = _jax_names_part!(w, held === nothing || key isa Pair ? given :
                                   held isa Int ? Expr(:ref, given, held) : Expr(:., given, QuoteNode(held)))
        part === nothing && continue
        if key isa Pair
            # `merge(st, (; q))`: every field of the argument but those.
            field in key.second && continue
            field === nothing && (push!(links, _JaxLink(name, part, :rest, copy(key.second), nothing, part, false)); continue)
        end
        push!(links, key === nothing || field !== nothing ?
            _JaxLink(name, part, sliced ? :entry : :other, sliced ? Any[:(:)] : Any[], nothing, part, false) :
            _JaxLink(part, name, :field, Any[key], key isa Int ? Expr(:ref, name, key) : Expr(:., name, key), name, false))
    end
    links
end
function _jax_link_root(w, name, kind, container, args, read)
    if kind in (:shape, :flip, :view) && !w.views && Meta.isexpr(container, :ref) &&
            any(_jax_written_slice, container.args[2:end])
        # `vec(a[1:2, :])` is one of a new array.
        slice = _jax_names_part!(w, container)
        return slice === nothing ? _JaxLink[] : _JaxLink[_JaxLink(name, slice, kind, args, nothing, slice, false)]
    end
    root, path = _jax_store_path(container)
    # `[a, b][k]` is one of the arrays the literal is made of.
    Meta.isexpr(root, (:vect, :tuple)) && return _JaxLink[
        _jax_unsure(l) for a in _jax_record_items(root) for l in _jax_names_links(w, name, _labeled_value(a))]
    if root isa Expr
        kind === :rows && return _JaxLink[]
        f = Meta.isexpr(root, :call) ? w.callee(root.args[1]) : nothing
        isempty(path) && kind === :field && f !== nothing && !isempty(_jax_returned_arguments!(w.returned, f, w.memo)) &&
            return _jax_returned_links(w, name, f, root, only(args))
        inner = _jax_names_part!(w, root)
        inner === nothing && return _JaxLink[]
        entry = kind === :entry && isempty(path) && !any(_jax_written_slice, args)
        return _JaxLink[_JaxLink(name, inner, entry ? :other : kind, args, nothing,
                                 _jax_with_root(container, inner), false)]
    end
    root isa Symbol && root in w.known || return _JaxLink[]
    # `view(r.a, :, 1)`: a new `r` takes the array with the entries stored back.
    sure = kind === :view && _jax_field_of(container, root)
    _JaxLink[_JaxLink(name, root, kind === :entry && isempty(path) ? :other : kind, args, read,
                      container, sure)]
end
_jax_with_root(ex, name) = Meta.isexpr(ex, (:ref, :.)) ?
    Expr(ex.head, _jax_with_root(ex.args[1], name), ex.args[2:end]...) : name
_jax_field_of(ex, name) = Meta.isexpr(ex, :., 2) && ex.args[1] === name &&
    ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
# A tuple or named tuple holds the arrays it is made of. A field of a merged
# record, `merge(r, (; a))` or `(; r..., a)`, is that of the last one that has it.
_jax_record_links(w, name, ex) = _jax_merged_links(w, name, Any[ex])
function _jax_merged_links(w, name, records)
    links, taken = _JaxLink[], Any[]
    rest(r) = r isa Symbol && r in w.known &&
        push!(links, _JaxLink(name, r, :rest, copy(taken), nothing, r, false))
    for r in reverse(records)
        Meta.isexpr(r, :tuple) || (rest(r); continue)
        for (key, item) in reverse(collect(_zip(_jax_record_keys(r), _jax_record_items(r))))
            Meta.isexpr(item, :...) && rest(item.args[1])
            key in taken && continue
            key === nothing || push!(taken, key)
            value = key === nothing ? nothing : _jax_names_part!(w, _labeled_value(item), key)
            value === nothing && continue
            read = key isa Int ? Expr(:ref, name, key) : Expr(:., name, key)
            push!(links, _JaxLink(value, name, :field, Any[key], read, name, true, true))
        end
    end
    links
end
_jax_record_items(ex) =
    length(ex.args) >= 1 && Meta.isexpr(ex.args[1], :parameters) ? ex.args[1].args : ex.args
# A position, a field's name, or `nothing` where neither is written (`r...`).
function _jax_record_keys(ex)
    items = _jax_record_items(ex)
    splat = findfirst(i -> Meta.isexpr(i, :...), items)
    map(enumerate(items)) do (k, item)
        Meta.isexpr(item, :...) ? nothing :
            Meta.isexpr(item, (:(=), :kw)) ? QuoteNode(item.args[1]) :
            items === ex.args ? (splat === nothing || k < splat ? k : nothing) :
            item isa Symbol ? QuoteNode(item) :
            Meta.isexpr(item, :., 2) && item.args[2] isa QuoteNode ? item.args[2] : nothing
    end
end

# The arguments that a function's recorded sources may return: the position,
# the field of the result that holds it, `nothing` for the whole or a view of
# it, and which field of the argument it is. `memo` is that of `_jax_may_write`,
# which asks for these in turn: with one of its own, a function that calls itself
# would be followed without end.
function _jax_returned_arguments!(returned, f, memo)
    haskey(returned, f) && return returned[f]
    # A call of itself adds none.
    found = returned[f] = Tuple{Int,Any,Any,Bool}[]
    f isa Function || return found
    views, fields = Bool[], Tuple{Int,Any,Any}[]
    for (names, body, mod, vararg, captures) in _jax_recorded_sources(f)
        vararg && continue
        w = _JaxNamesPass(_jax_source_callee(mod, captures), memo, names, names,
                          _jax_all_symbols!(Set{Symbol}(names), body), body; returned)
        _jax_names_statement!(w, body, true)
        for (k, n) in enumerate(names), name in (n, _jax_caller_name(n))
            name === n && haskey(w.unnamed, _jax_caller_name(n)) && continue
            given = _JaxMissed[m for (s, m) in w.handed if s === n]
            for m in [get(w.state.missed, name, _JaxMissed[]); given]
                m.field === nothing || _jax_entry_lacks(m) ||
                    push!(fields, (k, m.field, _jax_missed_container(m)))
            end
        end
        for value in _jax_returned_values!(Any[], body)
            push!(views, _jax_names_view(w, value))
            links = _jax_names_links(w, _JAX_NEW_NAME, value)
            for (name, key, field, sliced) in _jax_names_reached(w, links)
                # An argument that takes another array is what the caller gave
                # it under that name.
                k = findfirst(n -> name === (haskey(w.unnamed, _jax_caller_name(n)) ? _jax_caller_name(n) : n), names)
                k === nothing || (k, key, field, sliced) in found || push!(found, (k, key, field, sliced))
            end
        end
    end
    returned[(f, :view)] = !isempty(views) && all(views)
    returned[(f, :fields)] = unique(fields)
    found
end
# What the store of `m` wrote an entry of, spelled from the name that lacks it;
# `nothing` where it wrote no entry or names of the function are part of it.
function _jax_missed_container(m::_JaxMissed)
    container, name = nothing, m.written
    for (l, up) in m.steps
        # `_jax_names_call!`: a function that this one calls wrote it.
        l.part === _JAX_NEW_NAME && (container = l.container; continue)
        up || return nothing
        if container !== nothing
            l.read === nothing && return nothing
            container = _jax_respelled(container, l.read, l.part)
        elseif l.kind in (:entry, :rows)
            container = l.container
        end
        name = l.whole
    end
    container === nothing && return nothing
    spelled = _jax_respelled(container, _JAX_NEW_NAME, name)
    issubset(_jax_all_symbols!(Set{Symbol}(), spelled), (_JAX_NEW_NAME, _JAX_SOME_ENTRY, :(:), :end)) ? spelled : nothing
end
function _jax_returned_values!(values, ex, tail = true)
    if Meta.isexpr(ex, :return)
        push!(values, ex.args[1])
    elseif Meta.isexpr(ex, :block)
        last = findlast(s -> !(s isa LineNumberNode), ex.args)
        for (k, s) in enumerate(ex.args)
            _jax_returned_values!(values, s, tail && k == last)
        end
    elseif Meta.isexpr(ex, (:if, :elseif, :for, :while, :let)) && any(a -> _jax_mentions_head(a, :return), ex.args)
        _each(a -> _jax_returned_values!(values, a, tail && ex.head in (:if, :elseif, :let) && a !== ex.args[1]), ex.args)
    elseif tail
        push!(values, ex)
    end
    values
end
# The names of the arrays that `links` of a new name lead to, each with the field
# of that name it is in and the field of the array's name it is, `nothing` for
# any, and whether it is known to be a new array of entries of that one, as
# `B[:, 1]` is. Two arrays in one container share nothing by that.
function _jax_names_reached(w, links)
    seen = Set{Any}()
    inside(l) = l.kind in (:field, :entry)
    held(l) = _jax_missing_field(l, true, nothing)
    # Of an array on the way: `:all` where the value, or its field, is that array,
    # `:entries` where it is a new array of some of its entries, else `:part`.
    taken(l, before) = before !== :part && l.kind === :same ? before :
        before === :all && l.kind === :entry && any(_jax_written_slice, l.args) ? :entries :
        before === :entries && l.kind === :field ? :entries : :part
    queue = Any[]
    for l in links
        l.kind === :rows && continue
        l.part === _JAX_NEW_NAME ?
            push!(queue, (l.whole, l.kind === :rest ? :rest => l.args : nothing, l.kind === :same, inside(l), held(l), taken(l, :all))) :
            push!(queue, (l.part, l.kind === :field ? l.args[1] : nothing, false, false, nothing, l.kind === :field ? :all : :part))
        # `c[k]` of `c = (a, b)` is one of the two.
        l.part === _JAX_NEW_NAME && inside(l) || continue
        whole = _jax_same_array(w, l.whole)
        for o in w.state.links
            o.whole in whole && o.part !== _JAX_NEW_NAME && inside(o) && length(o.args) == length(l.args) &&
                !any(((i, j),) -> _jax_other_place(i, j), _zip(o.args, l.args)) &&
                push!(queue, (o.part, nothing, false, false, nothing, :part))
        end
    end
    while !isempty(queue)
        name, key, whole, outward, field, as = step = popfirst!(queue)
        step in seen && continue
        push!(seen, step)
        for l in w.state.links
            l.kind === :rows && continue
            if l.part === name
                there = key isa Pair ? (l.kind === :rest ? :rest => union(key.second, l.args) :
                                        l.kind === :same ? key : nothing) :
                    key === nothing && whole && l.kind === :rest ? :rest => l.args : key
                push!(queue, (l.whole, there, whole && l.kind === :same, outward || inside(l),
                              l.kind === :same ? field : held(l), taken(l, as)))
            elseif l.whole === name && !outward
                key isa Pair && l.kind === :field && l.args[1] in key.second && continue
                there = l.kind === :field && (key isa Pair || whole && key === nothing) ? l.args[1] :
                    key isa Pair && l.kind !== :same ? nothing : key
                push!(queue, (l.part, there, whole && l.kind === :same, false, l.kind === :same ? field : nothing,
                              l.kind === :same ? as : :part))
            end
        end
    end
    _unique((name, key, field, as === :entries) for (name, key, _, _, field, as) in seen)
end
# The names of the array that `name` names, all of it.
function _jax_same_array(w, name)
    names = Set{Symbol}((name,))
    while true
        found = length(names)
        for l in w.state.links
            l.kind === :same && (l.part in names || l.whole in names) && push!(names, l.part, l.whole)
        end
        length(names) == found && return names
    end
end

_jax_other_place(i, j) = i isa Union{Int,QuoteNode} && j isa Union{Int,QuoteNode} && i != j

# A store through the name `s`, at `path` from it (`nothing`: anywhere), into
# the entries there (`dotted`). Every other name of the array lacks it.
function _jax_names_store!(w, s::Symbol, path, dotted::Bool, inside = Tuple{_JaxLink,Bool}[])
    # `c[1:2] .= x` stores entries; `c[k] .= x` may store into the entry `c[k]`.
    through = path === nothing || length(path) > 1 || dotted && !isempty(path) &&
        !(only(path) isa Vector && any(_jax_written_slice, only(path)))
    seen = Set{Symbol}((s,))
    start = path !== nothing && !isempty(path) && first(path) isa QuoteNode ? first(path).value : nothing
    queue = Any[(s, path, inside, start, false)]
    cut, perhaps = Any[], Any[]
    # The link each name was reached by, and the names that hold the array in
    # two places (`rows = [a, a]`), where one added store is not enough. Each
    # way there lacks the store on its own: the types may rule out one of them.
    ways, several, visits = Dict{Symbol,Any}(), Set{Symbol}(), Dict{Symbol,Int}()
    while !isempty(queue)
        name, at, steps, field, another = popfirst!(queue)
        for l in sort(w.state.links; by = l -> !l.sure)
            up = l.part === name
            up || l.whole === name || continue
            other = up ? l.whole : l.part
            if other in seen
                any(((o, _),) -> _jax_link_key(o) == _jax_link_key(l), steps) && continue
                inside = up ? l.kind in (:entry, :field) : l.kind in (:rest, :rows) && through
                (inside || another) && !isequal(get(ways, other, nothing), _jax_link_key(l)) || continue
                inside && push!(several, other)
                passed = other === s || any(((o, u),) -> (u ? o.whole : o.part) === other, steps)
                # `r = (; p = a, q = a); b = r.p`: from `b` through `r` to `a`, and
                # back to `r` at its other field.
                back = up && _jax_one_field(l)
                passed && other !== s && !back && continue
                _jax_store_reaches(l, at, through, up) && get(visits, other, 0) < 3 || continue
                visits[other] = get(visits, other, 0) + 1
                way = [steps; (_jax_unsure(l), up)]
                there = _jax_missing_field(l, up, field)
                passed && !back || push!(queue, (other, _jax_path_there(l, at, up), way, there, true))
                get(w.unnamed, other, true) &&
                    _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                               _JaxMissed(w.site, s, way, through, other === s && !back ? nothing : there, start))
                continue
            end
            if !_jax_store_reaches(l, at, through, up)
                # `rows[1] = x` puts another array there: a name of the old one is
                # on its own. `rows[k] = x` may.
                known = at !== nothing && !isempty(at)
                l.kind === :entry && !up && !through && !(known && _jax_disjoint(first(at), l.args)) &&
                    push!(known && first(at) == l.args ? cut : perhaps, _jax_link_key(l))
                continue
            end
            l.kind === :rows && !through && continue
            push!(seen, other)
            ways[other] = _jax_link_key(l)
            path_there = [steps; (l, up)]
            there = _jax_missing_field(l, up, field)
            push!(queue, (other, _jax_path_there(l, at, up), path_there, there, another))
            get(w.unnamed, other, true) || continue
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                       _JaxMissed(w.site, s, path_there, through, there, start))
        end
    end
    unsure(m) = m.site === w.site && m.written === s &&
        any(((l, up),) -> (up ? l.whole : l.part) in several, m.steps) ?
            _JaxMissed(m.site, s, [(_jax_unsure(l), up) for (l, up) in m.steps], m.through, m.field, m.start) : m
    # The declared type keeps `map!` from reaching `zip`, which DataStructures
    # extends, on arrays of unknown type.
    isempty(several) || _each(values(w.state.missed)) do missed
        list = missed::Vector{_JaxMissed}
        _unique!(_jax_missed_key, map!(unsure, list, list))
    end
    isempty(cut) || filter!(l -> !(_jax_link_key(l) in cut), w.state.links)
    for (k, l) in enumerate(w.state.links)
        # `view(a, :, p[1])` stays where it was when `p[1]` changes.
        moved = any(a -> any(n -> _jax_reads_entries(w, a, n), seen), l.args)
        (moved || _jax_link_key(l) in perhaps) && (w.state.links[k] = _jax_unsure(l))
    end
    nothing
end
_jax_reads_entries(w, ex, s) = ex === s || ex isa Expr && !(ex.head in (:quote, :inert)) &&
    any(ex.args) do a
        !(a === s && ex.head === :call && any(g -> g === w.callee(ex.args[1]), _JAX_SHAPE_READERS)) &&
            _jax_reads_entries(w, a, s)
    end
_jax_one_field(l::_JaxLink) = l.whole === l.container &&
    (l.kind === :field || l.kind === :entry && length(l.args) == 1 && only(l.args) isa Int)
_jax_field_key(l::_JaxLink) = l.args[1] isa QuoteNode ? l.args[1].value : l.args[1]
# The field of the name at the other end of `l` that lacks a store, `nothing` for
# any: `before` is that of the name at this end.
function _jax_missing_field(l::_JaxLink, up, before)
    l.kind in (:same, :rest) && return before
    up || return nothing
    _jax_one_field(l) && return _jax_field_key(l)
    # `view(st.m, :, 1)` is in the field `m` of `st`.
    root, path = _jax_store_path(l.container)
    root === l.whole && !isempty(path) || return nothing
    step = first(path)
    # `records[1].q` is in the entry 1 of `records`.
    step isa QuoteNode ? step.value : length(step) == 1 && only(step) isa Int ? only(step) : nothing
end
# Whether `m` is lacking from an entry of an array, and not from a record's field.
_jax_entry_lacks(m::_JaxMissed) = m.field isa Int && !isempty(m.steps) &&
    (last(m.steps)[1].kind === :entry || last(m.steps)[1].container !== last(m.steps)[1].whole)
# Whether a store at `at` of the whole reaches the part, or the other way (`up`).
function _jax_store_reaches(l::_JaxLink, at, through, up)
    l.kind === :rest && return (at === nothing || isempty(at) || !(first(at) in l.args))
    # `a[1:2]` is a new vector, of the same rows where `a` holds arrays.
    l.kind === :entry && !through && any(_jax_written_slice, l.args) && return false
    (up || at === nothing) && return true
    isempty(at) && return !(l.kind in (:entry, :rows, :field))
    step = first(at)
    l.kind === :field && return step isa QuoteNode ? step == l.args[1] :
        step isa Vector && length(step) == 1 && only(step) isa Int ? only(step) == l.args[1] : true
    l.kind in (:entry, :view) && (_jax_disjoint(step, l.args) || l.sure && _jax_shifted(step, l.args)) && return false
    l.kind in (:entry, :rows) && return through
    true
end
_jax_disjoint(a, b) = a isa Vector && length(a) == length(b) &&
    any(((i, j),) -> i isa Int && j isa Int && i != j, _zip(a, b))
# `rows[k + 1]` is not `rows[k]`, as long as `k` is the same (a sure link).
_jax_shifted(a, b) = a isa Vector && length(a) == length(b) && any(_zip(a, b)) do (i, j)
    from(i, j) = Meta.isexpr(i, :call, 3) && i.args[1] in (:+, :-) && i.args[2] == j && i.args[3] isa Int && i.args[3] != 0
    from(i, j) || from(j, i)
end
# The store's path from the other end of the link, `nothing` where it is not known.
function _jax_path_there(l::_JaxLink, at, up)
    at === nothing && return nothing
    l.kind in (:same, :rest) && return at
    l.kind === :field && l.whole === l.container || return nothing
    up ? Any[l.args[1] isa Int ? Any[l.args[1]] : l.args[1]; at] : at[2:end]
end

# An added statement in its place among the others.
function _jax_names_added!(w, a::_JaxAddedStore)
    list = get(w.state.missed, a.name, nothing)
    if a.statement !== nothing
        _jax_names_value!(w, a.source)
        list === nothing && return
        # What was certain in a loop's first pass may not be in a later one.
        _jax_give_stores!(w, a.name, filter(m -> m.site === a.missed.site &&
                                                 !all(((l, _),) -> l.sure, m.steps), list))
        if a.partial
            _jax_give_stores!(w, a.name, filter(m -> m.site !== a.missed.site, list))
        end
    end
    if a.statement === nothing
        # The types may say that this one is none: others stay missed.
        list === nothing || filter!(m -> _jax_missed_key(m) != _jax_missed_key(a.missed), list)
    else
        delete!(w.state.missed, a.name)
    end
    nothing
end

# Adds the statements that give `name` the store it lacks: one for each step
# from the written name, or an error where a step has no spelling. A read in
# the statement of the store itself comes before any of them.
function _jax_add_store!(w, name, m::_JaxMissed)
    list = get!(() -> _JaxAddedStore[], w.added, m.site)
    stores = _JaxAddedStore[]
    from, field = m.written, m.start
    for (k, (l, up)) in enumerate(m.steps)
        to = up ? l.whole : l.part
        field = _jax_missing_field(l, up, field)
        spelled = _jax_step_store(w, l, up, from, to)
        if spelled === nothing
            empty!(stores)
            break
        end
        statement, partial = spelled
        push!(stores, _JaxAddedStore(to, from, partial, statement,
            _JaxMissed(m.site, m.written, m.steps[1:k], m.through, field, m.start),
            all(((l, _),) -> !(l.kind in (:entry, :rows)) || !isempty(l.args) &&
                    all(i -> i isa Int || i in w.positions || i in values(w.counters), l.args),
                m.steps[1:k])))
        from = to
    end
    known = any(a -> a.name === name, list)
    if isempty(stores) || known
        # One statement cannot give a name the store in two ways.
        failed(m) = _JaxAddedStore(name, m.written, false, nothing, m, false)
        map!(a -> a.name === name && a.statement !== nothing ? failed(a.missed) : a, list, list)
        any(a -> a.name === name && _jax_missed_key(a.missed) == _jax_missed_key(m), list) || push!(list, failed(m))
        return
    end
    for s in stores
        any(a -> a.name === s.name, list) && continue
        push!(list, s)
        push!(w.given, (s.name, _jax_missed_key(s.missed)))
    end
    for (l, _) in m.steps, a in l.args
        a isa Symbol && a in values(w.counters) && !(a in w.positions) && push!(w.counted, a)
    end
    nothing
end
# The statement that hands the array `from` on to `to`, and whether it leaves
# entries of `to` as they were.
function _jax_step_store(w, l::_JaxLink, up, from, to)
    l.sure && !haskey(w.unnamed, to) && !haskey(w.unnamed, from) || return nothing
    # A caller reads the array of an argument, so that array is written.
    whole(value) = to in w.live ? Expr(Symbol(".="), to, value) : Expr(:(=), to, value)
    up || return whole(l.read), false
    l.kind === :same && return whole(from), false
    l.kind === :shape && return whole(Expr(:call, QuoteNode(reshape), from,
        Expr(:call, QuoteNode(size), to))), false
    l.kind === :field && l.args[1] isa Int && return Expr(:(=), Expr(:ref, to, l.args[1]), from), true
    l.kind === :field && return Expr(:(=), to, _jax_with_field(to, _jax_field_key(l), from)), true
    l.kind in (:view, :entry) && !all(i -> l.kind === :view && i isa Int, l.args) || return nothing
    l.container === to && return Expr(:(=), Expr(:ref, to, l.args...), from), true
    # The record takes its field with the entries stored back.
    field = _jax_unused_name(w.symbols, "stored_field")
    stored = Expr(:let, Expr(:(=), field, l.container),
                  Expr(:block, Expr(:(=), Expr(:ref, field, l.args...), from), field))
    Expr(:(=), to, _jax_with_field(to, l.container.args[2].value, stored)), true
end

_jax_with_field(record, key, value) = Expr(:call, QuoteNode(merge), record,
    Expr(:tuple, Expr(:parameters, Expr(:kw, key, value))))

# `source` with the added statements after theirs. A loop whose element is
# stored back runs over the positions.
function _jax_with_added(ex, w::_JaxNamesPass)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    added, used, symbols = w.added, w.used, w.symbols
    args = Any[_jax_with_added(a, w) for a in ex.args]
    if ex.head === :let
        list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        stores = Any[_jax_added_statement(a) for b in list for a in get(added, b, ())]
        isempty(stores) || (args[2] = Expr(:block, stores..., args[2]))
    end
    if ex.head === :for
        list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        elements = Any[]
        steps = map(list) do iteration
            k = get(w.counters, iteration, nothing)
            # `for r in rows, k in eachindex(r)`: a later range may read `r`.
            variable, over = iteration.args
            for e in reverse(elements)
                over = _jax_respelled(over, e.args[2], e.args[1])
            end
            k !== nothing && k in w.counted || return over === iteration.args[2] ? iteration : Expr(:(=), variable, over)
            f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
            if f === enumerate
                variable, over = variable.args[2], over.args[2]
                f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
            end
            element, positions = _jax_loop_step(f, over, k)
            push!(elements, Expr(:(=), variable, element))
            Expr(:(=), k, positions)
        end
        isempty(elements) || (args = Any[length(steps) == 1 ? only(steps) : Expr(:block, steps...),
            Expr(:let, length(elements) == 1 ? only(elements) : Expr(:block, elements...), args[2])])
    end
    result = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    haskey(added, ex) && !_jax_let_binding(ex, used) || return result
    stores = Any[_jax_added_statement(a) for a in added[ex]]
    get(used, ex, false) || return Expr(:block, result, stores...)
    (ex.head === :(=) || _jax_dotted_store(ex)) && ex.args[1] isa Symbol &&
        return Expr(:block, result, stores..., ex.args[1])
    value = _jax_unused_name(symbols, "written_value")
    Expr(:block, Expr(:(=), value, result), stores..., value)
end
# A `let` binding is no statement of its own.
_jax_let_binding(ex, used) = !haskey(used, ex)

# A loop that fills a view entry by entry gives the whole array the view back once,
# after its last step, and not after every entry:
#
#     v = view(a, :, j)
#     for i in eachindex(v)
#         v[i] = x[i]
#     end                        # then  a[:, j] = v
#
# This holds where nothing in the loop can tell: it does not mention `a`, gives `v`
# and `j` no other value, and has no other added store of the two. A loop without a
# step stores into `a` what `a` holds, as `v` is up to date where one entry of it
# is written. That is not so for `v .= x`, whose added store stays.
function _jax_stores_after_loops(ex, closures)
    ex isa Expr && !(ex.head in (:quote, :inert, :macrocall)) || return ex
    args = Any[_jax_stores_after_loops(a, closures) for a in ex.args]
    ex = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    ex.head === :for || return ex
    added = _JaxAddedStore[]
    _jax_each_added(a -> push!(added, a), ex)
    moved = Dict{Any,Any}()
    for a in added
        _jax_store_outlives(ex, a, added, closures) && (moved[a.statement] = _jax_added_statement(a))
    end
    isempty(moved) && return ex
    Expr(:block, _jax_kept_stores(a -> !haskey(moved, a.statement), ex),
         (moved[k] for k in sort!(collect(keys(moved)); by = string))...)
end
function _jax_store_outlives(loop, a::_JaxAddedStore, added, closures)
    st = a.statement
    Meta.isexpr(st, :(=), 2) && Meta.isexpr(st.args[1], :ref) && st.args[1].args[1] === a.name &&
        st.args[2] === a.source || return false
    indices = st.args[1].args[2:end]
    all(i -> i isa Union{Int,Symbol} || _jax_written_colon(i), indices) || return false
    # Every store that led to this one writes entries of the view itself.
    entries(site) = (Meta.isexpr(site, :(=), 2) || site isa Expr && haskey(_JAX_UPDATING, site.head)) &&
        Meta.isexpr(site.args[1], :ref) && site.args[1].args[1] === a.source
    of_two = filter(b -> !isdisjoint((b.name, b.source), (a.name, a.source)), added)
    all(b -> b.statement == st && entries(b.missed.site), of_two) || return false
    bare = _jax_kept_stores(b -> false, loop)
    _jax_leaves_early(bare) && return false
    mentioned = _jax_all_symbols!(Set{Symbol}(), bare)
    a.name in mentioned && return false
    isdisjoint(mentioned, closures) || return false
    bound = _jax_bound_names!(Set{Symbol}(), bare)
    isdisjoint(bound, (a.source, filter(i -> i isa Symbol, indices)...))
end
# Whether `ex` may end the function, or holds a function that may read what it captured.
_jax_leaves_early(ex) = ex isa Expr && (ex.head in (:return, :->, :function, :try, :symbolicgoto) ||
    any(_jax_leaves_early, ex.args))
# Every name that `ex` gives a value: assigned, a loop's variable or a `let`'s.
function _jax_bound_names!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    if ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)
        Meta.isexpr(ex.args[1], :ref) || _jax_all_symbols!(names, ex.args[1])
    end
    _each(a -> _jax_bound_names!(names, a), ex.args)
    names
end
# The names of the local functions of `ex`.
function _jax_closure_names!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    if ex.head === :(=) && length(ex.args) == 2
        f, body = ex.args
        (Meta.isexpr(f, :call) || Meta.isexpr(body, (:->, :function))) && _jax_all_symbols!(names, f)
    elseif ex.head === :function && !isempty(ex.args)
        _jax_all_symbols!(names, ex.args[1])
    end
    _each(a -> _jax_closure_names!(names, a), ex.args)
    names
end

const _JAX_ADDED_STORE = Symbol("@second_name")
_jax_added_statement(a::_JaxAddedStore) =
    Expr(:macrocall, _JAX_ADDED_STORE, QuoteNode(a), a.statement)

# The translation of an added statement: nothing where the names share no
# memory by their types.
function _jax_added_store(ctx::_JaxContext, ex)
    a = ex.args[2].value::_JaxAddedStore
    any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) &&
        return _PyVal("None", Nothing)
    name = first(split(String(a.name), ' '))
    if isempty(a.missed.steps)
        T = _jax_source_type(ctx, a.name)
        T isa Type && T <: Union{Number,Nothing,Function} && return _PyVal("None", Nothing)
    end
    isempty(a.missed.steps) && _jax_error("`", a.missed.site,
        "` passes `", name, "` to a local function that writes into it, and `", name, "` is read ",
        "afterwards. JAX emission has no translation of that: define the function with ",
        "`@traceable`, or write into `", name, "` itself", _jax_where(ctx))
    any(((l, _),) -> l.part === l.whole, a.missed.steps) && _jax_error("the loops of `", a.missed.site,
        "` run over `", name, "`, their body gives `", name, "` another array, and a `break` leaves ",
        "them all. JAX emission has no translation of that: loop over another name of the array",
        _jax_where(ctx))
    a.statement === nothing && _jax_error("`", a.missed.site, "` writes into an array that `", name,
        "` shares, and `", name, "` is read afterwards. JAX emission cannot give `", name,
        "` the new values here: write into `", name, "` itself, or into a copy of the array",
        _jax_where(ctx))
    l, up = last(a.missed.steps)
    T = _jax_source_type(ctx, a.name)
    if up && _jax_one_field(l) && T isa Type && T <: Union{Tuple,NamedTuple}
        _jax_replace_field!(ctx, a.name, _jax_field_key(l), a.source)
    else
        _jax_effect(ctx, a.statement)
    end
    # The caller reads an argument's array (`_jax_written_parameters`).
    frame = _jax_frame()
    frame === nothing || a.name in frame.names && push!(frame.written, a.name)
    _PyVal("None", Nothing)
end
# A record is immutable, as in Julia: the name takes one that holds the new array.
function _jax_replace_field!(ctx::_JaxContext, name, key, source)
    record = ctx.locals[name]
    fields = Any[_jax_record_field(record, k) for k in 1:fieldcount(record.T)]
    k = key isa Int ? key : findfirst(==(key), fieldnames(record.T))
    fields[k] = ctx.locals[source]
    ctx.locals[name] = _jax_bind!(ctx, name, _jax_record_value(fields, record.T))
end
# `ex` without the added stores that `keep` refuses.
_jax_kept_stores(keep, ex) = !(ex isa Expr) ? ex :
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_ADDED_STORE ?
        (keep(ex.args[2].value) ? ex : nothing) :
        Expr(ex.head, Any[_jax_kept_stores(keep, a) for a in ex.args]...)
# What a function does to its arguments is asked before their types are known.
_jax_certain_stores(ex) = _jax_kept_stores(a -> a.certain, ex)
# Whether the types say that the two names of a link share no memory. `type`
# gives the type of a source name, `nothing` where it is not known.
_jax_link_apart(ctx::_JaxContext, l::_JaxLink, through) =
    _jax_link_apart(ex -> _jax_source_type(ctx, ex), l, through)
# The type of an entry or of some entries, `a[1]` or `a[1:2]`.
function _jax_read_type(type, ex)
    Meta.isexpr(ex, :ref) || return type(ex)
    T = type(ex.args[1])
    T isa Type && _jax_is_array(T) || return nothing
    indices = map(ex.args[2:end]) do i
        i isa Integer ? Int : _jax_written_slice(i) ? UnitRange{Int} : type(i)
    end
    all(I -> I isa Type && I <: Integer, indices) ? _jax_eltype(T) :
        any(I -> I isa Type && I <: AbstractVector, indices) ? Vector{_jax_eltype(T)} : nothing
end
function _jax_link_apart(type, l::_JaxLink, through)
    number(T) = T isa Type && T <: Union{Number,Nothing,Function}
    entries(T) = T isa Type && _jax_is_array(T) ? _jax_eltype(T) : nothing
    concrete(T) = T isa Type && isconcretetype(T)
    P, W = type(l.part), type(l.whole)
    # An array without a name: the type of what it is read as.
    P === nothing && l.read !== nothing && (P = _jax_read_type(type, l.read))
    number(P) || number(W) ? (return true) : nothing
    if l.kind in (:same, :shape, :flip, :view)
        # `float(a)` and `b::Vector{Float64} = a` convert other numbers.
        p, w = entries(P), entries(W)
        return concrete(p) && concrete(w) && p !== w && p <: Number && w <: Number
    end
    if l.kind === :other
        # An array of `Int`s is no part of one of `Float64`s, whichever way it was made.
        p, w = entries(P), entries(W)
        return concrete(p) && concrete(w) && p !== w && p <: Number && w <: Number
    end
    l.kind in (:entry, :rows) || return false
    # `p[1:2]` has the entries of `p`.
    l.put || !any(_jax_written_slice, l.args) || !number(entries(P)) || return true
    E = entries(_jax_read_type(ex -> ex === _JAX_SOME_ENTRY ? Int : type(ex), l.container))
    E === nothing && return false
    number(E) && return true
    l.kind === :rows && return !through
    P isa Type || return false
    # The element itself, or a vector that holds some of them. One that is put
    # there is converted, and so copied, unless it has the element's type.
    P <: E ? false : l.put || !through || entries(P) === nothing || !(entries(P) <: E)
end

# A call within `@views` takes each slice it is given as a view. One that it
# writes is spelled as the view it is.
function _jax_views_arguments(ctx::_JaxContext, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :->)) || return ex
    args = Any[_jax_views_arguments(ctx, a) for a in ex.args]
    if ex.head === :call && !any(a -> Meta.isexpr(a, :...), args)
        f, k = _jax_call_callee(ctx, ex.args[1]), 0
        for j in 2:length(args)
            Meta.isexpr(args[j], (:parameters, :kw)) && continue
            k += 1
            Meta.isexpr(args[j], :ref) && any(_jax_written_slice, args[j].args[2:end]) &&
                f !== nothing && _jax_may_write(f, k, Dict{Tuple{Any,Int},Bool}()) &&
                (args[j] = Expr(:call, QuoteNode(view), args[j].args...))
        end
    end
    all(args .=== ex.args) ? ex : Expr(ex.head, args...)
end

# Whether `ex` may store into the array that `n` names before it, and whether `n`
# may still name that array after it. `given`: whether it does before.
function _jax_writes_given(ex, n, given = true)
    ex isa Expr && !(ex.head in (:quote, :inert, :function)) || return false, given
    stores = false
    function step(a)
        found, given = _jax_writes_given(a, n, given)
        stores |= found
    end
    binds(target) = n in _jax_binder_names!(Set{Symbol}(), target)
    # What may not happen: `n` may name the same array after it.
    perhaps(a) = (before = given; step(a); given |= before)
    list(a) = Meta.isexpr(a, :block) ? a.args : Any[a]
    if length(ex.args) == 2 && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex))
        step(ex.args[2])
        rebound, inplace = Set{Symbol}(), Set{Symbol}()
        _jax_write_targets!(rebound, inplace, Expr(ex.head, ex.args[1], nothing))
        stores |= given && n in inplace
        given &= !(n in rebound)
    elseif ex.head in (:if, :elseif)
        step(ex.args[1])
        before = given
        step(ex.args[2])
        after, given = given, before
        length(ex.args) == 3 && step(ex.args[3])
        given |= after
    elseif ex.head in (:&&, :||, :while)
        step(ex.args[1])
        perhaps(ex.args[2])
    elseif ex.head in (:for, :generator)
        iterations = ex.head === :for ? list(ex.args[1]) :
            [Meta.isexpr(a, :filter) ? a.args[end] : a for a in ex.args[2:end]]
        iterations = filter(a -> Meta.isexpr(a, :(=), 2), iterations)
        _each(a -> perhaps(a.args[2]), iterations)
        any(a -> binds(a.args[1]), iterations) || perhaps(ex.args[ex.head === :for ? 2 : 1])
    elseif ex.head === :let
        for b in list(ex.args[1])
            Meta.isexpr(b, :(=), 2) && step(b.args[2])
            binds(Meta.isexpr(b, :(=), 2) ? b.args[1] : b) && return stores, given
        end
        n in _jax_declared_locals!(Set{Symbol}(), ex.args[2]) || step(ex.args[2])
    elseif ex.head === :->
        binds(ex.args[1]) || perhaps(ex.args[2])
    else
        _each(step, ex.args)
    end
    stores, given
end

# A kernel statement that writes an array it is given writes the kernel's own
# value: Julia's later statements read the new entries. Each statement is
# translated on its own, so such a store is refused where one reads them.
function _jax_check_statement_stores(ctx::_JaxContext, p::Plan, recipe::Recipe, inputs)
    source = recipe.source
    source isa Expr && _jax_stores_or_calls(source) || return
    # A statement that makes a function writes nothing. The call that runs the
    # function refuses what it writes (`_jax_lambda_check_writes!`).
    source.head === :-> && return
    at = findfirst(r -> r === recipe, p.recipes)
    at === nothing && return
    later = Set{ValueId}(canon_id(p.graph, v.id) for v in p.want)
    for r in p.recipes[at+1:end], v in r.inputs
        push!(later, canon_id(p.graph, v.id))
    end
    names = _recipe_source_names(recipe)
    length(names) == length(recipe.inputs) == length(inputs) || return
    live = Set{Symbol}(n for (n, v) in _zip(names, recipe.inputs) if canon_id(p.graph, v.id) in later)
    isempty(live) && return
    mod = _jax_source_module(recipe.op)
    completed = _jax_complete_writes(source, names, head -> _jax_static_callee(mod, head, ()); live,
                                     memo = _jax_written_arguments(ctx))
    types = Dict{Symbol,Any}(n => v.T for (n, v) in _zip(names, inputs))
    type(ex) = ex isa Symbol ? get(types, ex, nothing) : nothing
    completed = _jax_kept_stores(completed) do a
        !any(((l, _),) -> _jax_link_apart(type, l, a.missed.through), a.missed.steps)
    end
    # A store that has no spelling, `z = c ? y : w; z .+= 1`, may be one into `y`.
    lost = Set{Symbol}()
    _jax_each_added(completed) do a
        a.statement === nothing && _each(n -> a.name in (n, _jax_caller_name(n)) && push!(lost, n), live)
    end
    for n in sort!(collect(live))
        n in lost || first(_jax_writes_given(completed, n)) || continue
        _jax_error("the statement `", _recipe_line(recipe), "` writes into `", n, "`, which the ",
                   "kernel reads afterwards. JAX emission translates each statement on its own, so ",
                   "the later one would read the old values: write into a copy, `copy(", n, ")`",
                   _jax_where(ctx))
    end
    nothing
end
