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
# an entry (`c[1] .= x`), `field` which field of a record lacks it.
struct _JaxMissed
    site::Any
    written::Symbol
    steps::Vector{Tuple{_JaxLink,Bool}}
    through::Bool
    field::Any
end

struct _JaxNamesState
    links::Vector{_JaxLink}
    missed::Dict{Symbol,Vector{_JaxMissed}}
end
Base.copy(s::_JaxNamesState) =
    _JaxNamesState(copy(s.links), Dict(k => copy(v) for (k, v) in s.missed))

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
    given::Set{Tuple{Symbol,UInt}}
    returned::IdDict{Any,Vector{Int}}
    # What holds where a `continue` or a `break` leaves the innermost loop.
    left::Union{Nothing,_JaxNamesState}
    # The local functions that write into arguments, and the positions of those.
    writers::Dict{Symbol,Vector{Int}}
end
_JaxNamesPass(callee, memo, live, names, symbols, source; added = IdDict{Any,Vector{_JaxAddedStore}}(),
              used = IdDict{Any,Bool}(), counters = IdDict{Any,Symbol}(), counted = Set{Symbol}(),
              sites = IdDict{Any,Int}(), followed = IdDict{Any,Set{Symbol}}(),
              returned = IdDict{Any,Vector{Int}}(),
              writers = _jax_local_writers!(Dict{Symbol,Vector{Int}}(), source, callee, memo)) =
    _JaxNamesPass(callee, memo, Set{Symbol}(live), Set{Symbol}(names), symbols,
                  _JaxNamesState(_JaxLink[], Dict{Symbol,Vector{_JaxMissed}}()), source, false, added,
                  used, counters, counted, Set{Symbol}(), sites, Dict{Symbol,Bool}(), followed,
                  Set{Tuple{Symbol,UInt}}(), returned, nothing, writers)

# `source` with the stores its other names of an array need. `callee` gives the
# function a call's head names, or `nothing`; `live` are the names whose arrays
# are read after `source`.
function _jax_complete_writes(source, names, callee; live = (),
                              memo = Dict{Tuple{Any,Int},Bool}(),
                              followed = IdDict{Any,Set{Symbol}}())
    source isa Expr && _jax_stores_or_calls(source) || return source
    symbols = _jax_all_symbols!(Set{Symbol}(names), source)
    w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed)
    while true
        _jax_names_statement!(w, source, true)
        _jax_names_end!(w)
        isempty(w.given) && break
        # The added stores are walked too: they may need others.
        w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed, w.added, w.used,
                          w.counters, w.counted, w.sites, w.returned, w.writers)
    end
    isempty(w.added) ? source : _jax_with_added(source, w)
end

# The local functions of `ex`, `f = w -> ...` or `f(w) = ...`, that store into
# arguments, with the positions of those. Their translation hands no array back.
function _jax_local_writers!(writers, ex, callee, memo)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return writers
    if ex.head in (:(=), :function) && length(ex.args) == 2
        f, body = ex.args
        lambda = Meta.isexpr(body, :->)
        signature = Meta.isexpr(f, :call) ? f.args[2:end] : !lambda ? Any[] :
            Meta.isexpr(body.args[1], :tuple) ? body.args[1].args : body.args[1:1]
        name = Meta.isexpr(f, :call) ? f.args[1] : f
        lambda && (body = body.args[2])
        own = map(filter(a -> !Meta.isexpr(a, :parameters), signature)) do a
            _jax_binder_names!(Set{Symbol}(), Meta.isexpr(a, :kw) ? a.args[1] : a)
        end
        if name isa Symbol && !isempty(own)
            rebound, inplace = Set{Symbol}(), Set{Symbol}()
            _jax_write_targets!(rebound, inplace, body)
            _jax_argument_writes!(inplace, body, s -> any(names -> s in names, own), callee, memo)
            written = findall(names -> !isdisjoint(names, inplace), own)
            isempty(written) || (writers[name] = union(get(writers, name, Int[]), written))
        end
    end
    foreach(a -> _jax_local_writers!(writers, a, callee, memo), ex.args)
    writers
end

# Whether `ex` has a store into an array or a call, which may make one.
_jax_stores_or_calls(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_jax_dotted_store(ex) || ex.head === :call && _jax_names_writer(ex.args[1]) ||
     (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && Meta.isexpr(ex.args[1], :ref) ||
     any(_jax_stores_or_calls, ex.args))
_jax_names_writer(f) = !(f isa Symbol && Base.isoperator(f))
function _jax_all_symbols!(names, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && foreach(a -> _jax_all_symbols!(names, a), ex.args)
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
        foreach(a -> _jax_names_added!(w, a), get(w.added, ex, ()))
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
    _jax_names_scope!(w, bound, iteration) do outer
        _jax_names_repeat!(w) do
            _jax_names_bind!(w, sort!(collect(bound)),
                             [get(links, n, _JaxLink[]) for n in sort!(collect(bound))], outer)
            _jax_names_for!(w, ex, iterations[2:end])
        end
    end
end
# A loop's variable names an element of what the loop runs over: the links of the
# names it binds.
function _jax_names_element(w, iteration, variable, over)
    f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
    none = Dict{Symbol,Vector{_JaxLink}}()
    if f === enumerate && length(over.args) == 2 && Meta.isexpr(variable, :tuple, 2) &&
            variable.args[1] isa Symbol
        k, element = variable.args
        push!(w.positions, k)
        return element isa Symbol ?
            Dict(element => _jax_names_links(w, _JAX_NEW_NAME, Expr(:ref, over.args[2], k))) :
            _jax_names_element(w, iteration, element, over.args[2])
    elseif f === zip && Meta.isexpr(variable, :tuple, length(over.args) - 1)
        # No position spells such an element: a store into it cannot be handed on.
        for (v, a) in zip(variable.args, over.args[2:end])
            merge!(none, _jax_names_element(w, iteration, v, a))
        end
        return Dict(n => map(_jax_unsure, links) for (n, links) in none)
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
    foreach(b -> b isa LineNumberNode ||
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
        hidden = _jax_names_hide!(w, new, ex)
        append!(outer, hidden)
        union!(inner, new)
        _jax_names_bind!(w, targets, links, hidden)
        w.site = site
    end
    append!(outer, _jax_names_hide!(w, setdiff(union!(bound,
        _jax_declared_locals!(Set{Symbol}(), body)), inner), ex))
    for b in list, a in get(w.added, b, ())
        _jax_names_added!(w, a)
    end
    _jax_names_statement!(w, body, used)
    _jax_names_show!(w, outer)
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
        l.sure || map!(o -> from in (o.part, o.whole) ? _jax_unsure(o) : o, links, links)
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
    _JaxNamesState(links, missed)
end
_jax_same_names(a::_JaxNamesState, b::_JaxNamesState) =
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
             field === _JAX_NO_FIELD && m.field isa Int && last(m.steps)[1].kind === :entry) &&
            !any(a -> a.name === s && a.statement === nothing, get(w.added, m.site, ()))
    end
    _jax_give_stores!(w, s, missed)
end
# Adds the stores `missed` to the name `s`, once per walk.
function _jax_give_stores!(w, s, missed)
    for m in missed
        key = (s, objectid(m.site))
        key in w.given && continue
        push!(w.given, key)
        _jax_add_store!(w, s, m)
    end
    isempty(missed) || filter!(m -> !(m in missed), w.state.missed[s])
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
        head === :local && foreach(a -> Meta.isexpr(a, :(=)) && _jax_names_read!(w, a), ex.args)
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
        foreach(a -> _jax_names_read!(w, _labeled_value(a)), ex.args)
    elseif head === :kw
        _jax_names_read!(w, ex.args[2])
    elseif head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        ex.args[1] isa Symbol ? _jax_names_value!(w, ex.args[1], ex.args[2].value) :
            _jax_names_read!(w, ex.args[1])
    elseif head === :ref && length(ex.args) == 2 && ex.args[1] isa Symbol && ex.args[2] isa Int
        _jax_names_value!(w, ex.args[1], ex.args[2])
    elseif head === :call
        _jax_names_call!(w, ex)
    else
        foreach(a -> _jax_names_read!(w, a), ex.args)
    end
    nothing
end
# A function written in place may run at any later point, or never; its body is
# read here as a loop's is. `elements` are the links of names it binds.
function _jax_names_closure!(w, bound, body, elements = Dict{Symbol,Vector{_JaxLink}}())
    names = sort!(collect(bound))
    _jax_names_scope!(w, bound, body) do outer
        _jax_names_repeat!(w) do
            _jax_names_bind!(w, names, [map(_jax_unsure, get(elements, n, _JaxLink[])) for n in names], outer)
            _jax_names_read!(w, body)
        end
    end
end
function _jax_names_call!(w, ex)
    head, arguments = ex.args[1], ex.args[2:end]
    f = w.callee(head)
    shape = any(g -> g === f, _JAX_SHAPE_READERS)
    head isa Expr && _jax_names_read!(w, head)
    closure = !isempty(arguments) && Meta.isexpr(first(arguments), :->) ? first(arguments) : nothing
    for a in arguments
        a === closure || shape && a isa Symbol || _jax_names_read!(w, a)
    end
    if closure !== nothing
        # `map(q -> ..., rows)`: the function takes elements of the arrays.
        signature, body = closure.args
        elements = Dict{Symbol,Vector{_JaxLink}}(
            v => _jax_names_links(w, _JAX_NEW_NAME, Expr(:ref, over, _JAX_SOME_ENTRY))
            for (v, over) in zip(Meta.isexpr(signature, :tuple) ? signature.args : Any[signature],
                                 arguments[2:end]) if v isa Symbol && over isa Symbol)
        _jax_names_closure!(w, _jax_binder_names!(Set{Symbol}(), signature), body, elements)
    end
    if any(a -> a isa Symbol && haskey(w.writers, a), ex.args)
        # Another function that is given one may call it with any argument.
        written = get(w.writers, head, eachindex(arguments))
        for (k, a) in enumerate(filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments))
            k in written && a isa Symbol && a in w.known && !haskey(w.writers, a) || continue
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, a),
                       _JaxMissed(w.site, a, Tuple{_JaxLink,Bool}[], true, nothing))
            _jax_names_store!(w, a, nothing, true)
        end
    end
    (f === nothing || any(a -> Meta.isexpr(a, :...), arguments)) && return
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
    for (k, a) in enumerate(positional)
        a isa Symbol && a in w.known && _jax_may_write(f, k, w.memo) &&
            _jax_names_store!(w, a, nothing, true)
    end
end

function _jax_names_assignment!(w, ex)
    lhs, rhs = ex.args
    while Meta.isexpr(lhs, :(::))
        lhs = lhs.args[1]
    end
    Meta.isexpr(lhs, :call) && return
    dotted = _jax_dotted_store(ex)
    _jax_names_read!(w, rhs)
    if lhs isa Symbol && !dotted
        ex.head === :(=) || _jax_names_value!(w, lhs)
        links = ex.head === :(=) ? _jax_names_links(w, _JAX_NEW_NAME, rhs) : _JaxLink[]
        return _jax_names_bind!(w, [lhs], [links])
    elseif Meta.isexpr(lhs, :tuple)
        _jax_names_bind!(w, _jax_names_target_links(w, lhs, rhs)...)
        return foreach(t -> Meta.isexpr(t, :ref) && _jax_names_assignment!(w, Expr(:(=), t, nothing)),
                       lhs.args)
    end
    root, path = _jax_store_path(lhs)
    foreach(step -> step isa Vector && foreach(i -> _jax_names_read!(w, i), step), path)
    root isa Symbol || return _jax_names_read!(w, root)
    union!(get!(() -> Set{Symbol}(), w.followed, lhs isa Symbol ? ex : lhs), _jax_names_wholes(w, root))
    whole = dotted && isempty(path) && ex.head === Symbol(".=")
    whole ? delete!(w.state.missed, root) :
        _jax_names_value!(w, root, !isempty(path) && first(path) isa QuoteNode ?
                                       first(path).value : nothing)
    _jax_names_store!(w, root, path, dotted)
    # `rows[i] = r`: the vector holds the array `r`, not a copy of it. A view is
    # copied: the entries of `rows` are arrays.
    copied(l) = l.kind in (:view, :flip) && l.sure
    if ex.head === :(=) && length(path) == 1 && only(path) isa Vector &&
            !(rhs isa Symbol ? any(l -> l.part === rhs && copied(l), w.state.links) :
              any(copied, _jax_names_links(w, _JAX_NEW_NAME, rhs)))
        part = _jax_names_part!(w, rhs)
        part === nothing ||
            _jax_push_link!(w, _JaxLink(part, root, :entry, only(path), lhs, root, true, true))
        _jax_names_prune!(w)
    end
    nothing
end
# What the links call `ex`, which this statement puts into something it makes: its
# name, or one made up for an array it shares (`r.a`, `view(a, :, 1)`).
function _jax_names_part!(w, ex)
    ex isa Symbol && return ex in w.known ? ex : nothing
    links = _jax_names_links(w, _JAX_NEW_NAME, ex)
    isempty(links) && return nothing
    name = _jax_unnamed!(w, string("`", ex, "` of statement ", _jax_site_number(w)))
    end_name(n) = n === _JAX_NEW_NAME ? name : n
    for l in links
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            _jax_respelled(l.read, name), _jax_respelled(l.container, name), l.sure, l.put))
    end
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
    while Meta.isexpr(target, :(::))
        target = target.args[1]
    end
    target isa Symbol && return [target], [_jax_names_links(w, _JAX_NEW_NAME, value)]
    Meta.isexpr(target, :tuple) || return Symbol[], Vector{_JaxLink}[]
    parts = _jax_target_parts(target)
    properties = _jax_property_destructuring(target)
    literal = Meta.isexpr(value, :tuple, length(parts)) &&
        !any(a -> Meta.isexpr(a, (:parameters, :(=), :kw, :...)), value.args)
    chosen = findall(p -> p isa Symbol, parts)
    Symbol[parts[k] for k in chosen], Vector{_JaxLink}[
        _jax_names_links(w, _JAX_NEW_NAME, literal ? value.args[k] : !(value isa Symbol) ? nothing :
            Expr(:., value, QuoteNode(properties ? parts[k] : k))) for k in chosen]
end
# Binds `targets` together: a link to a name that is bound here means the array
# this name had before (`a, b = b, a`). `outer` gives the names a scope hides.
function _jax_names_bind!(w, targets, links, outer = nothing)
    before = Dict{Symbol,Symbol}(outer === nothing ? [] : outer)
    for t in targets
        old = _jax_names_rebind!(w, t)
        outer === nothing && (before[t] = old)
    end
    for (t, list) in zip(targets, links), l in list
        end_name(n) = n === _JAX_NEW_NAME ? t : get(before, n, n)
        fits = !any(n -> any(a -> _jax_reads_name(a, n), l.args), keys(before))
        # `(b, a) = (a, a)`: both share the array `a` named before.
        spelled(ex) = l.whole === _JAX_NEW_NAME ? _jax_respelled(ex, t) :
            _jax_respelled(_jax_respelled(ex, end_name(l.whole), l.whole), t)
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            spelled(l.read), spelled(l.container), l.sure && fits, l.put))
    end
    _jax_names_prune!(w)
end
_jax_respelled(ex, t, from = _JAX_NEW_NAME) = ex === from ? t :
    ex isa Expr ? Expr(ex.head, Any[_jax_respelled(a, t, from) for a in ex.args]...) : ex
function _jax_push_link!(w, l::_JaxLink)
    filter!(o -> _jax_link_key(o) != _jax_link_key(l), w.state.links)
    push!(w.state.links, l)
    nothing
end

# The links that `name = ex` makes.
function _jax_names_links(w, name::Symbol, ex)
    link(kind, whole, args, read = ex; sure = true) =
        whole isa Symbol ? (whole in w.known ?
            _JaxLink[_JaxLink(name, whole, kind, args, read, whole, sure)] : _JaxLink[]) :
        # An entry of a field, a view of a view: the name it starts from.
        _jax_link_root(w, name, kind, whole, args, read)
    ex isa Symbol && return link(:same, ex, Any[])
    ex isa Expr || return _JaxLink[]
    head = ex.head
    if head === :(::) || head === :(=) && ex.args[1] isa Symbol
        return _jax_names_links(w, name, ex.args[1])
    elseif head === :block
        k = findlast(s -> !(s isa LineNumberNode), ex.args)
        return k === nothing ? _JaxLink[] : _jax_names_links(w, name, ex.args[k])
    elseif head in (:if, :elseif) && length(ex.args) == 3
        return map(_jax_unsure, [_jax_names_links(w, name, ex.args[2]);
                                 _jax_names_links(w, name, ex.args[3])])
    elseif head === :let
        # The names of the `let` are out of reach here.
        bound = _jax_declared_locals!(Set{Symbol}(), ex.args[2])
        for b in (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
            b isa LineNumberNode || _jax_binder_names!(bound, Meta.isexpr(b, :(=)) ? b.args[1] : b)
        end
        return map(_jax_unsure, filter(l -> !(l.whole in bound), _jax_names_links(w, name, ex.args[2])))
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
        parts = [k => _jax_names_part!(w, a) for (k, a) in enumerate(ex.args)]
        return _JaxLink[_JaxLink(a, name, :entry, Any[k], Expr(:ref, name, k), name, true, true)
                        for (k, a) in parts if a !== nothing]
    elseif head === :call && length(ex.args) >= 2
        f, a, rest = w.callee(ex.args[1]), ex.args[2], ex.args[3:end]
        f === view || f === Base.maybeview ? (return link(:view, a, rest)) :
            f === vec || f === reshape ? (return link(:shape, a, rest)) :
            f === transpose || f === adjoint ? (return link(:flip, a, Any[])) :
            f === identity ? (return _jax_names_links(w, name, a)) :
            f === float ? (return link(:same, a, Any[])) :
            f === first ? (return link(:entry, a, Any[1], Expr(:ref, a, 1))) :
            f === last ? (return link(:entry, a, Any[:end], Expr(:ref, a, :end); sure = false)) :
            f === copy || f === collect ? (return link(:rows, a, Any[]; sure = false)) : nothing
        if f === ifelse && length(rest) == 2
            return map(_jax_unsure, [_jax_names_links(w, name, rest[1]);
                                     _jax_names_links(w, name, rest[2])])
        elseif f === merge
            return _jax_merged_links(w, name, ex.args[2:end])
        end
        f === nothing && return _JaxLink[]
        # A function with a recorded source may return its argument or a view of it.
        return _JaxLink[_JaxLink(name, ex.args[k + 1], :other, Any[], nothing, ex.args[k + 1], false)
                        for k in get!(() -> _jax_returned_arguments(f), w.returned, f)
                        if k < length(ex.args) && ex.args[k + 1] isa Symbol &&
                            ex.args[k + 1] in w.known]
    end
    _JaxLink[]
end
function _jax_link_root(w, name, kind, container, args, read)
    root, path = _jax_store_path(container)
    # `[a, b][k]` is one of the arrays the literal is made of.
    Meta.isexpr(root, (:vect, :tuple)) && return _JaxLink[
        _jax_unsure(l) for a in _jax_record_items(root) for l in _jax_names_links(w, name, _labeled_value(a))]
    root isa Symbol && root in w.known || return _JaxLink[]
    _JaxLink[_JaxLink(name, root, kind === :entry && isempty(path) ? :other : kind, args, read,
                      container, false)]
end
# A tuple or named tuple holds the arrays it is made of. A field of a merged
# record, `merge(r, (; a))` or `(; r..., a)`, is that of the last one that has it.
_jax_record_links(w, name, ex) = _jax_merged_links(w, name, Any[ex])
function _jax_merged_links(w, name, records)
    links, taken = _JaxLink[], Any[]
    rest(r) = r isa Symbol && r in w.known &&
        push!(links, _JaxLink(name, r, :rest, copy(taken), nothing, r, false))
    for r in reverse(records)
        Meta.isexpr(r, :tuple) || (rest(r); continue)
        for (key, item) in reverse(collect(zip(_jax_record_keys(r), _jax_record_items(r))))
            Meta.isexpr(item, :...) && rest(item.args[1])
            key in taken && continue
            key === nothing || push!(taken, key)
            value = key === nothing ? nothing : _jax_names_part!(w, _labeled_value(item))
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

# The positions of the arguments that a function's recorded source may return,
# whole or as a view.
function _jax_returned_arguments(f)
    f isa Function || return Int[]
    returned = Int[]
    for (names, body, mod, vararg, captures) in _jax_recorded_sources(f)
        vararg && continue
        rebound = Set{Symbol}()
        _jax_write_targets!(rebound, Set{Symbol}(), body)
        w = _JaxNamesPass(head -> _jax_static_callee(mod, head, ()), Dict{Tuple{Any,Int},Bool}(),
                          (), names, Set{Symbol}(), body)
        value = Meta.isexpr(body, :return) ? body.args[1] : body
        while Meta.isexpr(value, :block)
            last = findlast(s -> !(s isa LineNumberNode), value.args)
            value = last === nothing ? nothing : value.args[last]
            Meta.isexpr(value, :return) && (value = value.args[1])
        end
        # A call returns a view only through a function read here in its turn.
        Meta.isexpr(value, :call) && !(w.callee(value.args[1]) in
            (view, Base.maybeview, vec, reshape, transpose, adjoint, identity)) && continue
        for l in _jax_names_links(w, _JAX_NEW_NAME, value)
            l.part === _JAX_NEW_NAME && !(l.whole in rebound) && l.kind !== :rows || continue
            k = findfirst(==(l.whole), names)
            k === nothing || k in returned || push!(returned, k)
        end
    end
    returned
end

# A store through the name `s`, at `path` from it (`nothing`: anywhere), into
# the entries there (`dotted`). Every other name of the array lacks it.
function _jax_names_store!(w, s::Symbol, path, dotted::Bool)
    # `c[1:2] .= x` stores entries; `c[k] .= x` may store into the entry `c[k]`.
    through = path === nothing || length(path) > 1 || dotted && !isempty(path) &&
        !(only(path) isa Vector && any(_jax_written_slice, only(path)))
    seen = Set{Symbol}((s,))
    queue = Any[(s, path, Tuple{_JaxLink,Bool}[])]
    cut, perhaps = Any[], Any[]
    # The link each name was reached by, and the names that hold the array in
    # two places (`rows = [a, a]`), where one added store is not enough.
    ways, several = Dict{Symbol,Any}(), Set{Symbol}()
    while !isempty(queue)
        name, at, steps = popfirst!(queue)
        for l in sort(w.state.links; by = l -> !l.sure)
            up = l.part === name
            up || l.whole === name || continue
            other = up ? l.whole : l.part
            if other in seen
                !(up ? l.kind in (:entry, :field) : l.kind in (:rest, :rows) && through) ||
                    any(((o, _),) -> _jax_link_key(o) == _jax_link_key(l), steps) ||
                    isequal(get(ways, other, nothing), _jax_link_key(l)) || push!(several, other)
                other === s && other in several && _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, s),
                    _JaxMissed(w.site, s, [steps; (_jax_unsure(l), up)], through, nothing))
                continue
            end
            if !_jax_store_reaches(l, at, through, up)
                # `rows[1] = x` puts another array there: a name of the old one is
                # on its own. `rows[k] = x` may.
                l.kind === :entry && !up && !through && (isempty(at) || !_jax_disjoint(first(at), l.args)) &&
                    push!(!isempty(at) && first(at) == l.args ? cut : perhaps, _jax_link_key(l))
                continue
            end
            l.kind === :rows && !through && continue
            push!(seen, other)
            ways[other] = _jax_link_key(l)
            path_there = [steps; (l, up)]
            push!(queue, (other, _jax_path_there(l, at, up), path_there))
            get(w.unnamed, other, true) || continue
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                       _JaxMissed(w.site, s, path_there, through,
                                  up && _jax_one_field(l) ? _jax_field_key(l) : nothing))
        end
    end
    unsure(m) = m.site === w.site && m.written === s &&
        any(((l, up),) -> (up ? l.whole : l.part) in several, m.steps) ?
            _JaxMissed(m.site, s, [(_jax_unsure(l), up) for (l, up) in m.steps], m.through, nothing) : m
    isempty(several) || foreach(list -> unique!(_jax_missed_key, map!(unsure, list, list)),
                                values(w.state.missed))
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
# Whether a store at `at` of the whole reaches the part, or the other way (`up`).
function _jax_store_reaches(l::_JaxLink, at, through, up)
    l.kind === :rest && return (at === nothing || isempty(at) || !(first(at) in l.args))
    (up || at === nothing) && return true
    isempty(at) && return !(l.kind in (:entry, :rows, :field))
    step = first(at)
    l.kind === :field && return step isa QuoteNode ? step == l.args[1] :
        step isa Vector && length(step) == 1 && only(step) isa Int ? only(step) == l.args[1] : true
    l.kind in (:entry, :view) && _jax_disjoint(step, l.args) && return false
    l.kind in (:entry, :rows) && return through
    true
end
_jax_disjoint(a, b) = a isa Vector && length(a) == length(b) &&
    any(((i, j),) -> i isa Int && j isa Int && i != j, zip(a, b))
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
    delete!(w.state.missed, a.name)
    nothing
end

# Adds the statements that give `name` the store it lacks: one for each step
# from the written name, or an error where a step has no spelling. A read in
# the statement of the store itself comes before any of them.
function _jax_add_store!(w, name, m::_JaxMissed)
    list = get!(() -> _JaxAddedStore[], w.added, m.site)
    stores = _JaxAddedStore[]
    from = m.written
    for (k, (l, up)) in enumerate(m.steps)
        to = up ? l.whole : l.part
        spelled = _jax_step_store(w, l, up, from, to)
        if spelled === nothing
            empty!(stores)
            break
        end
        statement, partial = spelled
        push!(stores, _JaxAddedStore(to, from, partial, statement,
            _JaxMissed(m.site, m.written, m.steps[1:k], m.through, m.field),
            all(((l, _),) -> !(l.kind in (:entry, :rows)) || !isempty(l.args) &&
                    all(i -> i isa Int || i in w.positions || i in values(w.counters), l.args),
                m.steps[1:k])))
        from = to
    end
    known = any(a -> a.name === name, list)
    if isempty(stores) || known
        filter!(a -> a.name !== name, list)
        push!(list, _JaxAddedStore(name, m.written, false, nothing, m, false))
        return
    end
    for s in stores
        any(a -> a.name === s.name, list) && continue
        push!(list, s)
        push!(w.given, (s.name, objectid(m.site)))
    end
    for (l, _) in m.steps, a in l.args
        a isa Symbol && a in values(w.counters) && push!(w.counted, a)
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
    l.kind === :field && return Expr(:(=), to, Expr(:call, QuoteNode(merge), to,
        Expr(:tuple, Expr(:parameters, Expr(:kw, _jax_field_key(l), from))))), true
    l.kind in (:view, :entry) && !all(i -> l.kind === :view && i isa Int, l.args) &&
        return Expr(:(=), Expr(:ref, to, l.args...), from), true
    nothing
end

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
            k !== nothing && k in w.counted || return iteration
            variable, over = iteration.args
            f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
            element, positions = _jax_loop_step(f, over, k)
            push!(elements, Expr(:(=), variable, element))
            Expr(:(=), k, positions)
        end
        isempty(elements) || return Expr(:for, length(steps) == 1 ? only(steps) : Expr(:block, steps...),
            Expr(:let, length(elements) == 1 ? only(elements) : Expr(:block, elements...), args[2]))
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
    l.kind in (:entry, :rows) || return false
    # `p[1:2]` has the entries of `p`.
    l.put || !any(_jax_written_slice, l.args) || !number(entries(P)) || return true
    E = entries(type(l.container))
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

# A kernel statement that writes an array it is given writes the kernel's own
# value: Julia's later statements read the new entries. Each statement is
# translated on its own, so such a store is refused where one reads them.
function _jax_check_statement_stores(ctx::_JaxContext, p::Plan, recipe::Recipe, inputs)
    source = recipe.source
    source isa Expr && _jax_stores_or_calls(source) || return
    at = findfirst(r -> r === recipe, p.recipes)
    at === nothing && return
    later = Set{ValueId}(canon_id(p.graph, v.id) for v in p.want)
    for r in p.recipes[at+1:end], v in r.inputs
        push!(later, canon_id(p.graph, v.id))
    end
    names = _recipe_source_names(recipe)
    length(names) == length(recipe.inputs) == length(inputs) || return
    live = Set{Symbol}(n for (n, v) in zip(names, recipe.inputs) if canon_id(p.graph, v.id) in later)
    isempty(live) && return
    mod = _jax_source_module(recipe.op)
    completed = _jax_complete_writes(source, names, head -> _jax_static_callee(mod, head, ()); live,
                                     memo = _jax_written_arguments(ctx))
    types = Dict{Symbol,Any}(n => v.T for (n, v) in zip(names, inputs))
    type(ex) = ex isa Symbol ? get(types, ex, nothing) : nothing
    rebound, inplace = Set{Symbol}(), Set{Symbol}()
    _jax_write_targets!(rebound, inplace, _jax_kept_stores(completed) do a
        !any(((l, _),) -> _jax_link_apart(type, l, a.missed.through), a.missed.steps)
    end)
    for n in sort!(collect(intersect(live, inplace)))
        n in rebound && continue
        _jax_error("the statement `", _recipe_line(recipe), "` writes into `", n, "`, which the ",
                   "kernel reads afterwards. JAX emission translates each statement on its own, so ",
                   "the later one would read the old values: write into a copy, `copy(", n, ")`",
                   _jax_where(ctx))
    end
    nothing
end
