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
# - `:field`, the field or tuple position `args[1]`;
# - `:rows`, a new vector that holds the same rows; `:other`, not known.
# `read` spells `part` in terms of `whole`; `container` is what `args` index.
struct _JaxLink
    part::Symbol
    whole::Symbol
    kind::Symbol
    args::Vector{Any}
    read::Any
    container::Any
    sure::Bool
end
_jax_link_key(l::_JaxLink) = (l.part, l.whole, l.kind, l.args)
_jax_unsure(l::_JaxLink) =
    l.sure ? _JaxLink(l.part, l.whole, l.kind, l.args, l.read, l.container, false) : l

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
end

struct _JaxMissedRead <: Exception
    name::Symbol
    missed::Vector{_JaxMissed}
end

# `source` with the stores its other names of an array need. `callee` gives the
# function a call's head names, or `nothing`; `live` are the names whose arrays
# are read after `source`.
function _jax_complete_writes(source, names, callee; live = (),
                              memo = Dict{Tuple{Any,Int},Bool}(),
                              followed = IdDict{Any,Set{Symbol}}())
    source isa Expr && _jax_stores_or_calls(source) || return source
    symbols = _jax_all_symbols!(Set{Symbol}(names), source)
    added = IdDict{Any,Vector{_JaxAddedStore}}()
    used, counters = IdDict{Any,Bool}(), IdDict{Any,Symbol}()
    counted, sites = Set{Symbol}(), IdDict{Any,Int}()
    local w
    while true
        w = _JaxNamesPass(callee, memo, Set{Symbol}(live), Set{Symbol}(names), symbols,
                          _JaxNamesState(_JaxLink[], Dict{Symbol,Vector{_JaxMissed}}()),
                          source, false, added, used, counters, counted, Set{Symbol}(),
                          sites, Dict{Symbol,Bool}(), followed)
        found = try
            _jax_names_statement!(w, source, true)
            _jax_names_end!(w)
            nothing
        catch e
            e isa _JaxMissedRead || rethrow()
            e
        end
        found === nothing && break
        foreach(m -> _jax_add_store!(w, found.name, m), found.missed)
    end
    isempty(added) ? source : _jax_with_added(source, w)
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
        # reads; whether it does is not known here.
        _jax_names_value!(w, n, _JAX_NO_FIELD)
        _jax_names_value!(w, _jax_caller_name(n), _JAX_NO_FIELD)
    end
end
const _JAX_NO_FIELD = Symbol("no field")
_jax_caller_name(n) = Symbol(n, " as the caller gave it")

function _jax_names_repeat!(body, w::_JaxNamesPass)
    while true
        before = copy(w.state)
        body()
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
    target, links = _jax_names_element(w, iteration, variable, over)
    _jax_names_scope!(w, bound) do outer
        _jax_names_repeat!(w) do
            foreach(n -> _jax_names_rebind!(w, n), bound)
            target === nothing || _jax_names_bind!(w, [target], [links], outer)
            _jax_names_for!(w, ex, iterations[2:end])
        end
    end
end
# A loop's variable names an element of what the loop runs over: the name, and
# its links.
function _jax_names_element(w, iteration, variable, over)
    f = Meta.isexpr(over, :call) ? w.callee(over.args[1]) : nothing
    if f === enumerate && length(over.args) == 2 && Meta.isexpr(variable, :tuple, 2) && variable.args[1] isa Symbol &&
            variable.args[2] isa Symbol
        k, element = variable.args
        push!(w.positions, k)
        return element, _jax_names_links(w, _JAX_NEW_NAME, Expr(:ref, over.args[2], k))
    end
    variable isa Symbol || return nothing, _JaxLink[]
    any(g -> g === f, (:, eachindex, axes, Base.OneTo)) && push!(w.positions, variable)
    k = get!(() -> _jax_unused_name(w.symbols, string(variable, "_index")), w.counters, iteration)
    variable, _jax_names_links(w, _JAX_NEW_NAME, _jax_loop_step(f, over, k)[1])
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
        hidden = _jax_names_hide!(w, new)
        append!(outer, hidden)
        union!(inner, new)
        _jax_names_bind!(w, targets, links, hidden)
        w.site = site
    end
    append!(outer, _jax_names_hide!(w, setdiff(union!(bound,
        _jax_declared_locals!(Set{Symbol}(), body)), inner)))
    for b in list, a in get(w.added, b, ())
        _jax_names_added!(w, a)
    end
    _jax_names_statement!(w, body, used)
    _jax_names_show!(w, outer)
end

# `body` with the names `bound` its own: an outer one of the same name is out
# of reach until it ends.
function _jax_names_scope!(body, w, bound)
    outer = _jax_names_hide!(w, bound)
    body(outer)
    _jax_names_show!(w, outer)
end
function _jax_names_hide!(w, bound)
    map(sort!(collect(bound))) do n
        hidden = Symbol(n, " outside of scope ", length(w.unnamed))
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
end
_jax_site_number(w) = get!(() -> length(w.sites) + 1, w.sites, w.site)
function _jax_renamed(l::_JaxLink, names)
    part, whole = get(names, l.part, l.part), get(names, l.whole, l.whole)
    part === l.part && whole === l.whole ? l :
        _JaxLink(part, whole, l.kind, l.args, l.read, l.container, l.sure)
end
function _jax_names_rename!(w, from, to)
    links = w.state.links
    names = Dict(from => to)
    for (k, l) in enumerate(links)
        links[k] = _jax_renamed(l, names)
        any(a -> _jax_mentions(a, from), l.args) && (links[k] = _jax_unsure(links[k]))
    end
    haskey(w.state.missed, from) && (w.state.missed[to] = pop!(w.state.missed, from))
    nothing
end
_jax_mentions(ex, s::Symbol) = ex === s || ex isa Expr && any(a -> _jax_mentions(a, s), ex.args)

# `s` takes a new value. Its old array stays among the links without a name of
# its own, as two other names may share it, and the caller may read it later.
# Returns what the links call it.
function _jax_names_rebind!(w, s::Symbol)
    push!(w.known, s)
    caller = s in w.live && !haskey(w.unnamed, _jax_caller_name(s))
    old = caller ? _jax_caller_name(s) : Symbol(s, " before statement ", _jax_site_number(w))
    caller || delete!(w.state.missed, s)
    w.unnamed[old] = caller
    _jax_names_rename!(w, s, old)
    unique!(_jax_link_key, w.state.links)
    # An old array with one link joins no two names.
    caller || count(l -> old in (l.part, l.whole), w.state.links) > 1 ||
        filter!(l -> !(old in (l.part, l.whole)), w.state.links)
    old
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
        (field === nothing || m.field === nothing || m.field == field) &&
            !any(a -> a.name === s && a.statement === nothing, get(w.added, m.site, ()))
    end
    isempty(missed) || throw(_JaxMissedRead(s, missed))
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
        bound = Set{Symbol}()
        for iteration in ex.args[2:end]
            Meta.isexpr(iteration, :filter) && (iteration = iteration.args[end])
            Meta.isexpr(iteration, :(=)) || continue
            _jax_names_read!(w, iteration.args[2])
            _jax_binder_names!(bound, iteration.args[1])
        end
        _jax_names_closure!(w, bound, ex.args[1])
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
# read here as a loop's is.
function _jax_names_closure!(w, bound, body)
    _jax_names_scope!(w, bound) do _
        _jax_names_repeat!(() -> _jax_names_read!(w, body), w)
    end
end
function _jax_names_call!(w, ex)
    head, arguments = ex.args[1], ex.args[2:end]
    f = w.callee(head)
    shape = any(g -> g === f, _JAX_SHAPE_READERS)
    head isa Expr && _jax_names_read!(w, head)
    for a in arguments
        shape && a isa Symbol || _jax_names_read!(w, a)
    end
    f === nothing || any(a -> Meta.isexpr(a, :...), arguments) && return
    f === nothing && return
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
    # `rows[i] = r`: the vector holds the array `r`, not a copy of it.
    ex.head === :(=) && rhs isa Symbol && rhs in w.known && length(path) == 1 &&
        only(path) isa Vector && _jax_push_link!(w, _JaxLink(rhs, root, :entry, only(path), lhs,
                                                           root, true))
    nothing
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
        fits = !any(n -> any(a -> _jax_mentions(a, n), l.args), keys(before))
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            _jax_respelled(l.read, t), _jax_respelled(l.container, t), l.sure && fits))
    end
    nothing
end
_jax_respelled(ex, t) = ex === _JAX_NEW_NAME ? t :
    ex isa Expr ? Expr(ex.head, Any[_jax_respelled(a, t) for a in ex.args]...) :
    ex isa QuoteNode && ex.value === _JAX_NEW_NAME ? QuoteNode(t) : ex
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
    if head === :(::)
        return _jax_names_links(w, name, ex.args[1])
    elseif head === :block
        last = findlast(s -> !(s isa LineNumberNode), ex.args)
        return last === nothing ? _JaxLink[] : _jax_names_links(w, name, ex.args[last])
    elseif head in (:if, :elseif) && length(ex.args) == 3
        return map(_jax_unsure, [_jax_names_links(w, name, ex.args[2]);
                                 _jax_names_links(w, name, ex.args[3])])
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
        slice = w.views && any(_jax_written_slice, ex.args[2:end])
        return link(slice ? :view : :entry, ex.args[1], ex.args[2:end],
                    slice ? Expr(:call, QuoteNode(view), ex.args...) : ex)
    elseif head === :. && ex.args[2] isa QuoteNode
        return link(:field, ex.args[1], Any[ex.args[2].value],
                    ex.args[2].value isa Int ? Expr(:ref, ex.args[1], ex.args[2].value) : ex)
    elseif head === Symbol("'")
        return link(:flip, ex.args[1], Any[])
    elseif head === :tuple
        return _jax_record_links(w, name, ex)
    elseif head === :vect
        return _JaxLink[_JaxLink(a, name, :entry, Any[k], Expr(:ref, name, k), name, true)
                        for (k, a) in enumerate(ex.args) if a isa Symbol && a in w.known]
    elseif head === :call && length(ex.args) >= 2
        f, a, rest = w.callee(ex.args[1]), ex.args[2], ex.args[3:end]
        f === view || f === Base.maybeview ? (return link(:view, a, rest)) :
            f === vec || f === reshape ? (return link(:shape, a, Any[])) :
            f === transpose || f === adjoint ? (return link(:flip, a, Any[])) :
            f === identity ? (return _jax_names_links(w, name, a)) :
            f === copy || f === collect ? (return link(:rows, a, Any[]; sure = false)) : nothing
        if f === merge
            links = _JaxLink[]
            for r in ex.args[2:end]
                Meta.isexpr(r, :tuple) && append!(links, _jax_record_links(w, name, r))
            end
            return links
        end
        f === nothing && return _JaxLink[]
        # A function with a recorded source may return its argument or a view of it.
        return _JaxLink[_JaxLink(name, ex.args[k + 1], :other, Any[], nothing, ex.args[k + 1], false)
                        for k in _jax_returned_arguments(f)
                        if k < length(ex.args) && ex.args[k + 1] isa Symbol &&
                            ex.args[k + 1] in w.known]
    end
    _JaxLink[]
end
function _jax_link_root(w, name, kind, container, args, read)
    root, path = _jax_store_path(container)
    root isa Symbol && root in w.known || return _JaxLink[]
    _JaxLink[_JaxLink(name, root, kind === :entry && isempty(path) ? :other : kind, args, read,
                      container, false)]
end
# A tuple or named tuple holds the arrays it is made of.
function _jax_record_links(w, name, ex)
    items = length(ex.args) >= 1 && Meta.isexpr(ex.args[1], :parameters) ? ex.args[1].args : ex.args
    links = _JaxLink[]
    for (k, item) in enumerate(items)
        key = item isa Symbol ? (items === ex.args ? k : item) :
            Meta.isexpr(item, (:(=), :kw)) ? item.args[1] : k
        value = _labeled_value(item)
        value isa Symbol && value in w.known && key isa Union{Symbol,Int} || continue
        read = key isa Int ? Expr(:ref, name, key) : Expr(:., name, QuoteNode(key))
        push!(links, _JaxLink(value, name, :field, Any[key], read, name, true))
    end
    links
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
                          Set{Symbol}(), Set{Symbol}(names), Set{Symbol}(),
                          _JaxNamesState(_JaxLink[], Dict{Symbol,Vector{_JaxMissed}}()), body, false,
                          IdDict{Any,Vector{_JaxAddedStore}}(), IdDict{Any,Bool}(),
                          IdDict{Any,Symbol}(), Set{Symbol}(), Set{Symbol}(),
                          IdDict{Any,Int}(), Dict{Symbol,Bool}(),
                          IdDict{Any,Set{Symbol}}())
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
    cut = Any[]
    while !isempty(queue)
        name, at, steps = popfirst!(queue)
        for l in w.state.links
            up = l.part === name
            up || l.whole === name || continue
            other = up ? l.whole : l.part
            other in seen && continue
            if !up && at !== nothing && !_jax_store_reaches(l, at, through)
                l.kind === :entry && !through && push!(cut, _jax_link_key(l))
                continue
            end
            l.kind === :rows && !through && continue
            push!(seen, other)
            path_there = [steps; (l, up)]
            push!(queue, (other, l.kind === :same ? at : nothing, path_there))
            get(w.unnamed, other, true) || continue
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                       _JaxMissed(w.site, s, path_there, through,
                                  up && _jax_one_field(l) ? l.args[1] : nothing))
        end
    end
    # `rows[1] = x` puts another array there: a name of the old one is on its own.
    isempty(cut) || filter!(l -> !(_jax_link_key(l) in cut), w.state.links)
    nothing
end
_jax_one_field(l::_JaxLink) =
    l.kind === :field || l.kind === :entry && length(l.args) == 1 && only(l.args) isa Int
# Whether a store at `at` of the whole reaches the part.
function _jax_store_reaches(l::_JaxLink, at, through)
    isempty(at) && return !(l.kind in (:entry, :rows, :field))
    step = first(at)
    l.kind === :field && return step isa QuoteNode ? step.value == l.args[1] :
        step isa Vector && length(step) == 1 && only(step) isa Int ? only(step) == l.args[1] : true
    l.kind in (:entry, :view) && step isa Vector && _jax_disjoint(step, l.args) && return false
    l.kind in (:entry, :rows) && return through
    true
end
_jax_disjoint(a, b) = length(a) == length(b) &&
    any(((i, j),) -> i isa Int && j isa Int && i != j, zip(a, b))

# An added statement in its place among the others.
function _jax_names_added!(w, a::_JaxAddedStore)
    list = get(w.state.missed, a.name, nothing)
    if a.statement !== nothing
        _jax_names_value!(w, a.source)
        list === nothing && return
        if a.partial
            other = filter(m -> m.site !== a.missed.site, list)
            isempty(other) || throw(_JaxMissedRead(a.name, other))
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
        any(a -> a.name === s.name, list) || push!(list, s)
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
    l.kind === :field && l.args[1] isa Symbol &&
        return Expr(:(=), to, Expr(:call, QuoteNode(merge), to,
            Expr(:tuple, Expr(:parameters, Expr(:kw, l.args[1], from))))), true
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
    all(((l, _),) -> _jax_link_shares(ctx, l, a.missed.through), a.missed.steps) ||
        return _PyVal("None", Nothing)
    name = first(split(String(a.name), ' '))
    a.statement === nothing && _jax_error("`", a.missed.site, "` writes into an array that `", name,
        "` shares, and `", name, "` is read afterwards. JAX emission cannot give `", name,
        "` the new values here: write into `", name, "` itself, or into a copy of the array",
        _jax_where(ctx))
    l, up = last(a.missed.steps)
    T = _jax_source_type(ctx, a.name)
    if up && _jax_one_field(l) && T isa Type && T <: Union{Tuple,NamedTuple}
        _jax_replace_field!(ctx, a.name, l.args[1], a.source)
    else
        _jax_effect(ctx, a.statement)
    end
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
# `ex` without the added stores that rest on types: what a function does to its
# arguments is asked before their types are known.
_jax_certain_stores(ex) = !(ex isa Expr) ? ex :
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_ADDED_STORE ?
        (ex.args[2].value.certain ? ex : nothing) :
        Expr(ex.head, Any[_jax_certain_stores(a) for a in ex.args]...)
function _jax_link_shares(ctx, l::_JaxLink, through)
    number(T) = T isa Type && T <: Union{Number,Nothing,Function}
    P, W = _jax_source_type(ctx, l.part), _jax_source_type(ctx, l.whole)
    number(P) || number(W) ? (return false) : nothing
    l.kind in (:entry, :rows) || return true
    C = _jax_source_type(ctx, l.container)
    C isa Type && C <: Union{Tuple,NamedTuple} && return true
    C isa Type && _jax_is_array(C) || return C === nothing
    E = _jax_eltype(C)
    E isa Type && E <: Number && return false
    # A row, or a vector that holds some of the rows.
    l.kind === :entry && P isa Type && P <: E || through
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
function _jax_check_statement_stores(ctx::_JaxContext, p::Plan, recipe::Recipe)
    source = recipe.source
    source isa Expr && _jax_stores_or_calls(source) || return
    at = findfirst(r -> r === recipe, p.recipes)
    at === nothing && return
    later = Set{ValueId}(canon_id(p.graph, v.id) for v in p.want)
    for r in p.recipes[at+1:end], v in r.inputs
        push!(later, canon_id(p.graph, v.id))
    end
    names = _recipe_source_names(recipe)
    length(names) == length(recipe.inputs) || return
    live = Set{Symbol}(n for (n, v) in zip(names, recipe.inputs) if canon_id(p.graph, v.id) in later)
    isempty(live) && return
    mod = _jax_source_module(recipe.op)
    completed = _jax_complete_writes(source, names, head -> _jax_static_callee(mod, head, ()); live,
                                     memo = _jax_written_arguments(ctx))
    rebound, inplace = Set{Symbol}(), Set{Symbol}()
    _jax_write_targets!(rebound, inplace, completed)
    for n in sort!(collect(intersect(live, inplace)))
        n in rebound && continue
        _jax_error("the statement `", _recipe_line(recipe), "` writes into `", n, "`, which the ",
                   "kernel reads afterwards. JAX emission translates each statement on its own, so ",
                   "the later one would read the old values: write into a copy, `copy(", n, ")`",
                   _jax_where(ctx))
    end
    nothing
end
