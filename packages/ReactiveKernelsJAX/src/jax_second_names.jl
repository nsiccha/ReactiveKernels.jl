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

# What stands for a name or a place that the source does not have.
const _JAX_NEW_NAME = Symbol("the new name")
const _JAX_SOME_ENTRY = Symbol("some entry")
const _JAX_ANYWHERE = Symbol("anywhere")
const _JAX_ANOTHER_ENTRY = Symbol("another entry")
# An entry that a store writes, at a position that has no name here.
const _JAX_STORED_ENTRY = Symbol("stored entry")

# `part` names the array at `place` of `whole`:
# - `:same`, all of it; `:shape`, all of it in another shape; `:flip`, transposed;
# - `:view`, the entries `args`; `:entry`, the element at `args`;
# - `:field`, the field (a `QuoteNode`) or tuple position `args[1]`;
# - `:rest`, a record with the same fields except for `args`;
# - `:rows`, a new vector that holds the same rows; `:other`, not known;
# - `:returned`, the whole array if a helper kept its argument. `args` holds
#   the flag, the call's identity and the position of that argument.
# `read` spells `part` in terms of `whole`; `container` is what `args` index.
# `put`: a store or a literal put `part` there, which may convert it.
# `given`: a call gives the function both, as `f(a, a)` does.
struct _JaxLink
    part::Symbol
    whole::Symbol
    kind::Symbol
    args::Vector{Any}
    read::Any
    container::Any
    sure::Bool
    put::Bool
    given::Bool
    # The calls that may have written into an array that `args` was read from, `k` of
    # `view(a, :, k[1])`: the statement, that array, and the name that `args` has.
    moved::Vector{Tuple{Any,Symbol,Symbol}}
    _JaxLink(part, whole, kind, args, @nospecialize(read), @nospecialize(container), sure, put, given, moved) =
        new(_field(Symbol, part), _field(Symbol, whole), _field(Symbol, kind),
            _field(Vector{Any}, args), read, container, _field(Bool, sure), _field(Bool, put),
            _field(Bool, given), _field(Vector{Tuple{Any,Symbol,Symbol}}, moved))
end
const _JAX_NOT_MOVED = Tuple{Any,Symbol,Symbol}[]
_JaxLink(part, whole, kind, args, read, container, sure, put = false, given = false) =
    _JaxLink(part, whole, kind, args, read, container, sure, put, given, _JAX_NOT_MOVED)
function _jax_moved_key(l::_JaxLink)
    moved = Set{_AnyKey}()
    _each(((site, s, n),) -> push!(moved, _AnyKey((objectid(site), s, n))), l.moved)
    moved
end
function _jax_with_moved(l::_JaxLink, moved)
    moved = unique(((site, s, n),) -> (objectid(site), s, n), Tuple{Any,Symbol,Symbol}[l.moved; moved])
    _JaxLink(l.part, l.whole, l.kind, l.args, l.read, l.container, l.sure, l.put, l.given, moved)
end
# `view(r.p, :, 1)` and `view(r.q, :, 1)` differ in the container alone. An `_AnyKey`,
# compared at run time: the types of its parts are not known.
_jax_link_key(l::_JaxLink) = _AnyKey((l.part, l.whole, l.kind, l.args, l.container))
function _jax_link_keys(links)
    keys = Set{_AnyKey}()
    _each(l -> push!(keys, _jax_link_key(l)), links)
    keys
end
_jax_unsure(l::_JaxLink) =
    l.sure ? _JaxLink(l.part, l.whole, l.kind, l.args, l.read, l.container, false, l.put, l.given, l.moved) : l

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
    # A store that an earlier pass of a loop made at the position `(k, 2, 2)`: into the
    # entries `[:, k]`, 2nd of 2 indices, where `k` had another value. Last, how deep in
    # the array its numbers are where this one does not miss it: 1 where it has numbers
    # and not arrays as in `[b, b][k]`, and 0 where it misses it in any case.
    apart::Union{Nothing,Tuple{Symbol,Int,Int,Int}}
    _JaxMissed(@nospecialize(site), written, steps, through, @nospecialize(field), @nospecialize(start), apart) =
        new(site, _field(Symbol, written), _field(Vector{Tuple{_JaxLink,Bool}}, steps),
            _field(Bool, through), field, start, _field(Union{Nothing,Tuple{Symbol,Int,Int,Int}}, apart))
end
_JaxMissed(site, written, steps, through, field, start = nothing) =
    _JaxMissed(site, written, steps, through, field, start, nothing)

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
    # The call of a local function that gives it one array under two names.
    call::Any
    # Where only the translation knows whether there is a store: the calls, each a
    # `_JaxUnseen`.
    unseen::Any
    # For an error in a name that only other added stores read: what those give.
    needed::Vector{_JaxMissed}
    # Whether it only refuses a store that is handed back: a view has an index that
    # was read from the array, `view(a, :, k[1])`.
    index::Bool
end
_JaxAddedStore(name, source, partial, statement, missed, certain, call, unseen, needed) =
    _JaxAddedStore(name, source, partial, statement, missed, certain, call, unseen, needed, false)
_JaxAddedStore(name, source, partial, statement, missed, certain, call = nothing) =
    _JaxAddedStore(name, source, partial, statement, missed, certain, call, nothing)
_JaxAddedStore(name, source, partial, statement, missed, certain, call, unseen) =
    _JaxAddedStore(name, source, partial, statement, missed, certain, call, unseen, _JaxMissed[])

# A call that runs functions whose definitions the source does not show, as
# `g = mk(2.0)`, `o.f` of a record or an argument: `head` is the one it calls,
# `nothing` for a function that is known, and `given` are those it is given, each a
# name or a path from one. `named`: a function with a source of its own is called,
# whose translation hands back what a named function wrote. The values tell what
# they write (`_jax_unseen_stores`).
struct _JaxUnseen
    head::Any
    given::Vector{Any}
    named::Bool
    # The path `o.p` that the call may write, whose type tells whether it is an array;
    # `nothing` for one that is.
    into::Any
end
_JaxUnseen(head, given, named) = _JaxUnseen(head, given, named, nothing)

# What the arguments of one call share: `links` between names that stand for the
# arguments (`_jax_argument_name`) and `hidden`, names of the caller that they are
# spelled with. `paths` are the caller's links each rests on, whose types may
# rule it out. The function may write the arguments `written`, and it is given
# the keywords `keywords`, which are arguments under their own names. It writes
# those of `stored` itself.
struct _JaxShared
    links::Vector{Vector{_JaxLink}}
    paths::Vector{Vector{_JaxLink}}
    hidden::Vector{Symbol}
    written::Vector{Int}
    keywords::Vector{Symbol}
    stored::Vector{Symbol}
end
_jax_argument_name(k) = Symbol("argument ", k)
_jax_hidden_name(n) = Symbol("shared ", n)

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
    # Lists of `_JaxAddedStore`, by the statement they follow. An `IdDict`
    # converts what it stores, with a method that other packages extend, so
    # these and the sets of `followed` are typed where they are read.
    added::IdDict{Any,Any}
    used::IdDict{Any,Bool}
    # A loop's counters, for a store into the element its variable names, under
    # the iteration and the place of the array in it.
    counters::IdDict{Any,Symbol}
    counted::Set{Symbol}
    # Variables of loops over positions: an index that names one entry.
    positions::Set{Symbol}
    sites::IdDict{Any,Int}
    # Arrays that no name in reach names: `true` for one that a later read may
    # still reach (an outer name that a `let` hides, a caller's argument).
    unnamed::Dict{Symbol,Bool}
    # The arrays that the name of each store is a part of (`_jax_followed_store`).
    followed::IdDict{Any,Any}
    # The names and statements this walk added a store for (`_jax_lacks_key`).
    given::Set{_AnyKey}
    # The arguments a function may return, and in which field of its result, and
    # under `(f, :view)` whether each of its results is a view.
    returned::_AnyTable
    # What holds where a `continue` or a `break` leaves the innermost loop.
    left::Union{Nothing,_JaxNamesState}
    # The local functions that write into arguments, and the positions of those.
    writers::Dict{Symbol,Vector{Int}}
    # The stores that names of `live` lacked, for their first arrays, once given.
    handed::Vector{Tuple{Symbol,_JaxMissed}}
    # Where in the value of a statement the part is that is being named.
    place::Tuple
    # What the links call a loop's collection that has no name, as `counters`.
    collections::IdDict{Any,Symbol}
    # What the arguments of a call share, for the function it calls.
    shared::IdDict{Any,_JaxShared}
    # The arguments that the caller takes back, and the links it gives.
    back::Set{Symbol}
    # The statements that write a name by giving it to a call, with that name:
    # each such name then has its whole array as the call leaves it.
    called::Set{Tuple{Any,Symbol}}
    # The local functions met so far, `f = w -> ...`: the parameters and the
    # body of each, in which a name that a scope hides has the name it has there.
    functions::Dict{Symbol,Vector{Any}}
    # The statements that give a name to a function which this one was given and
    # which writes into it, with that name. The caller knows both, so what the
    # name lacks where this function ends is for the caller to see.
    lent::Set{Tuple{Any,Symbol}}
    # The names that may hold a function whose definition the source does not
    # show (`_jax_hidden_functions`), and those of them that are arguments.
    hidden::Set{Symbol}
    holders::Set{Symbol}
    # The statements that may write a name through such a function, with that
    # name, and those that write it anyway: `true` where no name takes the array.
    unseen::Dict{Tuple{Any,Symbol},Vector{_JaxUnseen}}
    surely::Set{Tuple{Any,Symbol,Bool}}
    # The names `h` of `h = bump!`, for which `callee` gives the function.
    renamed::Set{Symbol}
    arguments::Set{Symbol}
    # Whether the caller sees the stores of `lent`.
    lend::Bool
    # The names of `live` that are records whose arrays the caller reads, too.
    records::Set{Symbol}
    # The names stored through so far, and the expressions that read an argument
    # before a later one writes into it.
    stored::Vector{Symbol}
    # The arguments among those that have no name and are still to be compared.
    kept::Vector{Symbol}
    # The added store whose source is being read, the stores that names lack which
    # the source itself reads, and those that only added stores do, with these.
    adding::Union{Nothing,_JaxAddedStore}
    read::Set{_AnyKey}
    needed::Dict{_AnyKey,Vector{_JaxMissed}}
    unordered::IdDict{Any,Bool}
    # Assignments of a name whose call may write, by a type that only the old value has.
    rebinding::IdDict{Any,Bool}
    # What the values of the source may share (`_jax_values`).
    parameters::Vector{Symbol}
    source::Any
    values::Base.RefValue{Any}
    # The links that the caller gives.
    links::Vector{_JaxLink}
    # The functions that the walk is in, each with its body and its parameters.
    inside::Vector{Tuple{Any,Vector{Symbol}}}
    # The variables of loops over ranges that `apart` of a missed store names.
    counting::Set{Symbol}
    # The names that the source steps one way alone, `k += 1`: a store that an earlier value
    # placed is at another position. Each with the stores missed before it had another value.
    stepped::Dict{Symbol,Set{_AnyKey}}
    # The stores through a view whose index may have one position twice: the arrays that
    # are viewed, each with the indices (`_jax_check_positions!`).
    indexed::IdDict{Any,Any}
    # Each store's path and whether it went through an entry (`_jax_stored_at`),
    # `nothing` where nobody asks for them.
    reached::Union{Nothing,Dict{Symbol,Set{Any}}}
end
# `added` and `followed` are shared with the walk before and with other sources: a table
# of another type is an error, since its conversion would be a copy.
_JaxNamesPass(callee, memo, live, names, symbols, source; added = IdDict{Any,Any}(),
              used = IdDict{Any,Bool}(), counters = IdDict{Any,Symbol}(), counted = Set{Symbol}(),
              sites = IdDict{Any,Int}(), followed = IdDict{Any,Any}(),
              returned = _AnyTable(),
              writers = _jax_local_writers(source, callee, memo),
              links = _JaxLink[], back = live, shared = IdDict{Any,_JaxShared}(),
              functions = Dict{Symbol,Vector{Any}}(),
              hidden = Set{Symbol}(), holders = Set{Symbol}(), renamed = Set{Symbol}(), lend = true, records = (),
              values = Ref{Any}(nothing), indexed = IdDict{Any,Any}(), reached = nothing) =
    _JaxNamesPass(callee, _field(Dict{Tuple{Any,Int},Bool}, memo), _symbol_set(live), _symbol_set(names),
                  _field(Set{Symbol}, symbols),
                  _JaxNamesState(copy(_field(Vector{_JaxLink}, links)), Dict{Symbol,Vector{_JaxMissed}}(), Set{Symbol}()),
                  source, false, added::IdDict{Any,Any},
                  _field(IdDict{Any,Bool}, used), _field(IdDict{Any,Symbol}, counters), _field(Set{Symbol}, counted),
                  Set{Symbol}(), _field(IdDict{Any,Int}, sites), Dict{Symbol,Bool}(),
                  followed::IdDict{Any,Any}, Set{_AnyKey}(), _field(_AnyTable, returned), nothing,
                  _field(Dict{Symbol,Vector{Int}}, writers), Tuple{Symbol,_JaxMissed}[], (),
                  IdDict{Any,Symbol}(), _field(IdDict{Any,_JaxShared}, shared), _symbol_set(back), Set{Tuple{Any,Symbol}}(),
                  _field(Dict{Symbol,Vector{Any}}, functions),
                  Set{Tuple{Any,Symbol}}(), _field(Set{Symbol}, hidden), _field(Set{Symbol}, holders),
                  Dict{Tuple{Any,Symbol},Vector{_JaxUnseen}}(),
                  Set{Tuple{Any,Symbol,Bool}}(), _field(Set{Symbol}, renamed), _symbol_set(names), _field(Bool, lend), _symbol_set(records),
                  Symbol[], Symbol[], nothing, Set{_AnyKey}(), Dict{_AnyKey,Vector{_JaxMissed}}(), IdDict{Any,Bool}(), IdDict{Any,Bool}(),
                  Symbol[names...], source, _field(Base.RefValue{Any}, values), _field(Vector{_JaxLink}, links),
                  Tuple{Any,Vector{Symbol}}[], Set{Symbol}(),
                  _jax_stepped_names(source), indexed::IdDict{Any,Any},
                  reached::Union{Nothing,Dict{Symbol,Set{Any}}})

# The stores that this pass added after the statement `site`, and the list to add one to.
_jax_added_stores(w, site) = get(w.added, site, _JaxAddedStore[])::Vector{_JaxAddedStore}
_jax_added_stores!(w, site) = get!(() -> _JaxAddedStore[], w.added, site)::Vector{_JaxAddedStore}
# The stores of the statement `site` through a view at an index that may name a position twice.
_jax_indexed_stores(w, site) = get(w.indexed, site, Tuple{Any,Vector{Any}}[])::Vector{Tuple{Any,Vector{Any}}}
# Which arrays the name of each store is a part of, for all sources of one module
# (`_jax_followed_store`).
_jax_followed_stores!(mod) = get!(() -> IdDict{Any,Any}(), mod.helper_names, :followed_stores)::IdDict{Any,Any}

# `source` with the stores its other names of an array need. `callee` gives the
# function a call's head names, or `nothing`; `live` are the names whose arrays
# are read after `source`. `links` are what `names` share where `source` starts;
# of the stores that a name of `live` lacks through those, only the names `back`
# take them at its end. `holders` are the names whose values hold functions, and
# `lend` says that the caller sees what a function that it gave wrote, and `records` which names
# of `live` are records whose arrays the caller may read: the host copies those (`_host_note_names!`).
# `reached` takes the steps to the entries of `names` that `source` stores.
# `h(a)` of `h(a; b = a)` gives `h` one array under two names, as `h(a; b = a)` does. The
# calls with the defaults that share an argument, or another keyword, where `h` may write.
function _jax_with_defaults(ex, callee, returned, memo, symbols)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    args = Any[_jax_with_defaults(a, callee, returned, memo, symbols) for a in ex.args]
    ex = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    several(a) = Meta.isexpr(a, :...) || Meta.isexpr(a, :parameters) && _any_of(several, a.args)
    if Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call)
        call = Expr(:call, ex.args[1].args[1], ex.args[2], ex.args[1].args[2:end]...)
        completed = _jax_with_defaults(call, callee, returned, memo, symbols)
        return completed === call ? ex : completed
    end
    Meta.isexpr(ex, :call) && !_any_of(several, ex.args) || return ex
    f = callee(ex.args[1])
    _jax_has_source(returned, f) && _any_of(source -> !isempty(source[7]), _jax_recorded_sources(f)) || return ex
    writes = _jax_writes_arguments(f, memo, returned) || _jax_calls_given(returned, f)
    # `q = h(a)` of `h(u; b = u) = b` is `a`.
    writes || _any_of(r -> first(r) isa Symbol && last(r) === :shared, _jax_returned_arguments!(returned, f, memo)) || return ex
    positional = Any[a for a in ex.args[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
    keywords = _jax_given_keywords(ex.args[2:end])
    for (names, body, mod, vararg, captures, _, defaults) in _jax_recorded_sources(f)
        (vararg || length(names) != length(positional) || isempty(defaults)) && continue
        own = _jax_source_callee(mod, captures)
        left = _jax_sharing_defaults(names, first.(keywords), defaults, own, returned, memo)
        isempty(left) || return _jax_with_defaults_given(ex, names, positional, keywords, left, own, mod, callee, symbols, writes)
    end
    ex
end
# Those of `defaults` that a call with the keywords `given` leaves out, and that share an
# argument or a keyword, with those that they are made from.
function _jax_sharing_defaults(names, given, defaults, callee, returned, memo)
    left, needed = Pair{Symbol,Any}[], Set{Symbol}()
    earlier = Symbol[names...]
    for (n::Symbol, value) in defaults
        push!(left, n => value)
        if !(n in given) && value isa Union{Symbol,Expr}
            s = _jax_source_values(callee, earlier, value, returned, memo; unknown = setdiff(first.(defaults), earlier))
            found = Set{Tuple{Symbol,_JaxPart}}()
            _jax_reached!(found, s, s.source) && !isempty(found) && push!(needed, n)
        end
        push!(earlier, n)
    end
    filter!(((n, _),) -> !(n in given), left)
    for (n::Symbol, value) in reverse(left)
        n in needed && _each(((m, _),) -> _jax_reads_name(value, m) && push!(needed, m), left)
    end
    filter!(((n, _),) -> n in needed, left)
end
# `o.f(a)` of `f(u; b = u)`: the call does not show that `b` is `u`, so `b` lacks what `f`
# writes into `u`. `given` are the keywords that the call has.
Base.@nospecializeinfer function _jax_check_left_out(ctx, @nospecialize(f), given)
    left = _jax_fact!(ctx.mod.helper_names, f, :defaults_left_out, sort!(collect(Symbol, given))) do @nospecialize(f)
        memo, returned = _jax_written_arguments(ctx), _AnyTable()
        for (names, body, mod, vararg, captures, _, defaults) in _jax_recorded_sources(f)
            !vararg && !isempty(defaults) && _jax_writes_arguments(f, memo) || continue
            callee, own = _jax_source_callee(mod, captures), Symbol[names..., first.(defaults)...]
            for (n, value) in _jax_sharing_defaults(names, given, defaults, callee, returned, memo)
                links = _JaxLink[_JaxLink(n, m, value === m ? :same : :other, Any[], value === m ? m : nothing, m, value === m, false, true)
                                 for m in own if m !== n && _jax_reads_name(value, m)]
                _jax_misses_given(body, own, links, Symbol[], callee, memo; returned, back = Symbol[]) && return n => value
            end
        end
        nothing
    end
    left === nothing || _jax_error("a call of `", f, "` leaves out the keyword `", first(left), "`, whose default `", last(left),
                                   "` shares an array with another argument that the function writes into. Give the keyword in the ",
                                   "call, or call the function by its own name", _jax_where(ctx))
end
# The call `ex` with the defaults `left` written out.
function _jax_with_defaults_given(ex, names, positional, keywords, left, own, mod, callee, symbols, writes)
    bindings = Any[]
    # What is made once has a name.
    named(a) = (push!(bindings, Expr(:(=), _jax_unused_name(symbols, _JAX_ARGUMENT_VALUE), a)); last(bindings).args[1])
    # What may be written twice: a name, a field of one, or a view of one.
    number(a) = !(a isa Expr) || Meta.isexpr(a, :call) && a.args[1] isa Symbol && Base.isoperator(a.args[1]) && _all_of(number, a.args[2:end])
    simple(a) = !(a isa Expr) || a.head === :-> || Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode && simple(a.args[1]) ||
        Meta.isexpr(a, :call) && callee(a.args[1]) === view && simple(a.args[2]) && _all_of(number, a.args[3:end])
    given = Any[positional; last.(keywords)]
    if !_all_of(simple, given)
        # Julia takes the arguments in this order, and one may change what an earlier one reads.
        # In a call with keywords, it reads a name that is no keyword's value after all of them.
        changed(k, a) = a isa Symbol && (isempty(keywords) || k > length(positional)) && _any_of(b -> _symbol_haskey(_jax_named_values!(Dict{Symbol,Vector{Any}}(), b), a), given[k+1:end])
        given = Any[a isa Expr && a.head !== :-> || changed(k, a) ? named(a) : a for (k, a) in enumerate(given)]
        positional = given[1:length(positional)]
        keywords = Tuple{Symbol,Any}[(n, a) for ((n, _), a) in _zip(keywords, given[length(positional)+1:end])]
    end
    spelled = _symbol_dict(Any, _zip(names, positional))
    _each(((n, a),) -> spelled[n] = a, keywords)
    for (n, value) in left
        given = _jax_default_value(value, spelled, own, mod)
        given === nothing && !writes && return ex
        given === nothing && _jax_error("`", ex, "` leaves out the keyword `", n, "`, whose default `", value, "` shares an array with ",
                                        "another argument, and the function may write into it. Give the keyword in the call")
        read_again = _any_of(((_, v),) -> v !== value && _jax_reads_name(v, n), left)
        spelled[n] = read_again && !simple(something(given)) ? named(something(given)) : something(given)
        push!(keywords, (n, spelled[n]))
    end
    call = Expr(:call, ex.args[1], positional..., Any[Expr(:kw, n, value) for (n, value) in keywords]...)
    isempty(bindings) ? call : Expr(:block, bindings..., call)
end
# The default `ex` in terms of what a call gives, `spelled`; `nothing` where it has other
# names. `bound` are those that it gives values itself.
function _jax_default_value(ex, spelled, callee, mod, bound = Set{Symbol}())
    if ex isa Symbol
        _symbol_in(ex, bound) && return Some(ex)
        haskey(spelled, ex) && return Some(spelled[ex])
        _symbol_in(ex, _JAX_KNOWN_NAMES) && return Some(ex)
        f = callee(ex)
        return f isa Union{Function,Type} ? Some(QuoteNode(f)) : isdefined(mod, ex) && isconst(mod, ex) ? Some(GlobalRef(mod, ex)) : nothing
    end
    ex isa Expr || return Some(ex)
    ex.head in (:quote, :inert) && return Some(ex)
    if ex.head in (:->, :function, :let, :generator, :for)
        inside = Set{Symbol}(keys(_jax_named_values!(Dict{Symbol,Vector{Any}}(), ex)))
        _each(i -> Meta.isexpr(i, :(=), 2) && _jax_binder_names!(inside, i.args[1]), ex.head === :generator ? ex.args[2:end] : Any[])
        # A name that means two things here.
        _any_of(n -> haskey(spelled, n) || _any_of(v -> _jax_reads_name(v, n), collect(values(spelled))), inside) && return nothing
        bound = union(bound, inside)
    end
    args = Any[]
    for (k, a) in enumerate(ex.args)
        # `(; a)` and `(; a = a)` keep the name of the field.
        ex.head === :parameters && a isa Symbol && (a = Expr(:kw, a, a))
        value = k == 1 && ex.head === :kw || ex.head === :macrocall && k <= 2 ? Some(a) : _jax_default_value(a, spelled, callee, mod, bound)
        value === nothing && return nothing
        push!(args, something(value))
    end
    Some(Expr(ex.head, args...))
end
function _jax_complete_writes(source, names, callee; live = (),
                              memo = Dict{Tuple{Any,Int},Bool}(),
                              followed = IdDict{Any,Any}(),
                              writers = nothing, holders = (), lend = true, records = (),
                              returned = _AnyTable(), links = _JaxLink[], back = live, reached = nothing)
    source isa Expr || return source
    symbols = _jax_all_symbols!(_symbol_set(names), source)
    source = _jax_with_defaults(source, first(_jax_renamed_callee(source, names, callee)), returned, memo, symbols)
    source = _jax_own_loop_names(source, symbols, callee)
    _jax_stores_or_calls(source) || return source
    inner, given_writers = callee, writers
    values = _jax_named_values!(Dict{Symbol,Vector{Any}}(), source)
    callee, renamed = _jax_renamed_callee(source, names, callee, values)
    # What such a name holds of the arguments `holders` is known to the caller.
    own = _jax_hidden_functions(source, head -> _symbol_in(head, holders) ? nothing : callee(head), returned, ())
    hidden = setdiff!(_jax_hidden_functions(source, callee, returned, holders), renamed)
    holders = setdiff(hidden, own)
    # `callee` gives what a name is where `source` starts.
    replaced = Set{Symbol}(n for n in hidden if _symbol_haskey(values, n))
    known = callee
    setdiff!(hidden, Symbol[n for n in hidden if !(n in replaced) && known(n) isa Function])
    callee = isempty(replaced) ? known : (head -> _symbol_in(head, replaced) ? nothing : known(head))
    writers = writers === nothing ? _jax_local_writers(source, callee, memo) : copy(writers)
    shared = IdDict{Any,_JaxShared}()
    noted() = reached === nothing ? nothing : Dict{Symbol,Set{Any}}()
    w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed, returned, writers, links, back, shared,
                      hidden, holders, renamed, lend, records, reached = noted())
    while true
        _jax_names_statement!(w, source, true)
        _jax_names_end!(w)
        if !isempty(w.unordered)
            ordered = _jax_with_order(source, w)
            ordered === source && _jax_error("`", first(keys(w.unordered)), "` writes into an array that another argument of it ",
                                             "reads: give the arguments names first")
            return _jax_complete_writes(ordered, names, inner; live, memo, followed,
                                        writers = given_writers, holders, lend, records, returned, links, back, reached)
        end
        isempty(w.given) && break
        # The added stores are walked too: they may need others.
        w = _JaxNamesPass(callee, memo, live, names, symbols, source; followed, w.added, w.used, w.values,
                          w.counters, w.counted, w.sites, w.returned, w.writers, links, back, shared,
                          hidden, holders, renamed, lend, records, w.indexed, reached = noted())
    end
    _jax_rebinding_sites!(w)
    if !isempty(w.rebinding)
        apart = _jax_with_value_first(source, w.rebinding, symbols)
        apart === source || return _jax_complete_writes(apart, names, inner; live, memo, followed,
                                                        writers = given_writers, holders, lend, records, returned, links, back, reached)
    end
    reached === nothing || _each(names) do n
        # Where a branch gives an argument another array, a store may be into either.
        reached[n] = union(get(w.reached, n, Set{Any}()), get(w.reached, _jax_caller_name(n), Set{Any}()))
    end
    isempty(w.added) && isempty(w.counted) && isempty(shared) && isempty(w.indexed) && return source
    # What such a function reads is not in the loop that calls it.
    closures = union!(_jax_closure_names!(Set{Symbol}(), source), hidden, holders, renamed, keys(writers))
    _jax_stores_after_loops(_jax_with_added(source, w), closures)
end

# The assignments `b = f!(b)` whose stores the other names take from `b`, as it was.
function _jax_rebinding_sites!(w)
    # `b = a` writes nothing: splitting it would never end.
    calls(value) = Meta.isexpr(value, :tuple) ? _any_of(calls, value.args) : value isa Expr
    for (site, stores) in w.added
        list = stores::Vector{_JaxAddedStore}
        Meta.isexpr(site, :(=), 2) && !Meta.isexpr(site.args[1], :call) && !_jax_names_argument(site) && calls(site.args[2]) || continue
        names = _jax_binder_names!(Set{Symbol}(), site.args[1])
        old(ex) = _any_of(n -> _jax_reads_name(ex, n), names)
        _any_of(a -> a.missed.written in names || a.statement !== nothing && old(a.statement.args[2]) ||
                     _any_of(((l, _),) -> l.part in names || l.whole in names || _any_of(old, l.args), a.missed.steps), list) &&
            (w.rebinding[site] = true)
    end
end
# `source` where the assignments `sites` take a value that has a name:
# `b = f!(b)` is `value = f!(b); b = value`, and the stores come between the two.
function _jax_with_value_first(ex, sites, symbols)
    ex isa Expr && !(ex.head in (:quote, :inert, :local, :global, :const)) || return ex
    with(a) = _jax_with_value_first(a, sites, symbols)
    if ex.head === :let
        list, body = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]], with(ex.args[2])
        # A `let` for the bindings from there on.
        for k in length(list):-1:1
            haskey(sites, list[k]) || continue
            first, last = _jax_value_first(list[k], symbols)
            body = Expr(:let, Expr(:block, last, list[k+1:end]...), body)
            list = Any[list[1:k-1]; first]
        end
        list = Any[Meta.isexpr(b, :(=), 2) ? Expr(:(=), b.args[1], with(b.args[2])) : b for b in list]
        return Expr(:let, Expr(:block, list...), body)
    end
    args = Any[with(a) for a in ex.args]
    result = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    haskey(sites, ex) || return result
    first, last = _jax_value_first(result, symbols)
    Expr(:block, first..., last)
end
# Whether the statement `ex` gives a value a name that the pass made for it.
_jax_names_argument(ex) = Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol && startswith(string(ex.args[1]), _JAX_ARGUMENT_VALUE)
function _jax_value_first(ex, symbols)
    bindings = Any[]
    named(a) = (push!(bindings, Expr(:(=), _jax_unused_name(symbols, _JAX_ARGUMENT_VALUE), a)); last(bindings).args[1])
    target, value = ex.args
    several = Meta.isexpr(target, :tuple) && Meta.isexpr(value, :tuple) && !_any_of(a -> Meta.isexpr(a, (:..., :parameters, :(=))), value.args)
    value = several ? Expr(:tuple, Any[a isa Union{Symbol,Expr} ? named(a) : a for a in value.args]...) : named(value)
    bindings, Expr(:(=), target, value)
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
    own(i) = Meta.isexpr(i, :(=), 2) ? filter(in(rebound), _jax_looped_names(callee, i.args...)) : Symbol[]
    k = findfirst(i -> !isempty(own(i)), list)
    # `for i in 1:2, v in r`: each `i` takes the `r` of that time. A `break`
    # leaves both loops, so they stay one.
    k === nothing || k > 1 && _jax_mentions_head(ex.args[2], :break) && return ex
    k === nothing && return ex
    name = first(own(list[k]))
    kept = _jax_unused_name(symbols, string(name, "_looped"))
    iteration = Expr(:(=), list[k].args[1], _jax_respelled(list[k].args[2], kept, name))
    head(iterations) = length(iterations) == 1 ? only(iterations) : Expr(:block, iterations...)
    inner = _jax_own_loop_names(Expr(:for, head(Any[iteration; list[k+1:end]]), ex.args[2]), symbols, callee)
    named = Expr(:block, Expr(:(=), kept, name), inner)
    k == 1 ? named : Expr(:for, head(list[1:k-1]), named)
end
# The name that a loop's array is read from: `a` in `a`, `a.f` and `eachcol(a)`.
function _jax_looped_name(over, callee)
    over isa Symbol && return over
    Meta.isexpr(over, :., 2) && over.args[2] isa QuoteNode && return _jax_looped_name(over.args[1], callee)
    Meta.isexpr(over, :call, 2) && any(g -> g === callee(over.args[1]), (eachcol, eachrow)) ?
        _jax_looped_name(over.args[2], callee) : nothing
end
# One array that a loop takes elements from; `zip` has several. `place` is where
# it stands in the iteration, `variable` takes its element (`nothing` where a
# name takes more than that, as `t` of `for t in zip(a, b)`), and `position` is
# the name that `enumerate` or `pairs` gives its position.
struct _JaxLooped
    place::Tuple
    variable::Any
    over::Any
    position::Union{Nothing,Symbol}
end
_jax_called(callee, ex) = Meta.isexpr(ex, :call) ? callee(ex.args[1]) : nothing
Base.@nospecializeinfer _jax_numbers(@nospecialize(f)) = f === enumerate || f === pairs
function _jax_looped_arrays!(arrays, callee, variable, over, place = ())
    f = _jax_called(callee, over)
    splat = Meta.isexpr(over, :call) && _any_of(a -> Meta.isexpr(a, :...), over.args)
    # `values(d)` has the arrays that `d` has.
    f === Base.values && length(over.args) == 2 && !splat && return _jax_looped_arrays!(arrays, callee, variable, over.args[2], place)
    if _jax_numbers(f) && length(over.args) == 2 && !splat
        inner = over.args[2]
        k, element = Meta.isexpr(variable, :tuple, 2) ? variable.args : (nothing, nothing)
        g = _jax_called(callee, inner)
        if _jax_numbers(g) || g === zip
            k === nothing || push!(arrays, _JaxLooped((place..., 1), k, Expr(:call, QuoteNode(eachindex), inner), nothing))
            _jax_looped_arrays!(arrays, callee, element, inner, (place..., 2))
        else
            push!(arrays, _JaxLooped(place, element, inner, k isa Symbol ? k : nothing))
        end
    elseif f === zip && length(over.args) > 1 && !splat
        parts = Meta.isexpr(variable, :tuple, length(over.args) - 1) ? variable.args : nothing
        for (j, a) in enumerate(over.args[2:end])
            _jax_looped_arrays!(arrays, callee, parts === nothing ? nothing : parts[j], a, (place..., j))
        end
    else
        push!(arrays, _JaxLooped(place, variable, over, nothing))
    end
    arrays
end
_jax_looped_arrays(callee, variable, over) = _jax_looped_arrays!(_JaxLooped[], callee, variable, over)
function _jax_looped_names(callee, variable, over)
    names = Symbol[]
    for a in _jax_looped_arrays(callee, variable, over)
        name = _jax_looped_name(a.over, callee)
        name === nothing || name in names || push!(names, name)
    end
    names
end

# The local functions of `source`, `f = w -> ...` or `f(w) = ...`, that store into
# arguments, with the positions of those. Their translation hands no array back.
# One that calls another is found once that one is.
function _jax_local_writers(source, callee, memo)
    writers = Dict{Symbol,Vector{Int}}()
    while _jax_local_writers!(writers, source, callee, memo) end
    writers
end
function _jax_local_writers!(writers::Dict{Symbol,Vector{Int}}, ex, callee, memo)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    found = false
    if ex.head in (:(=), :function) && length(ex.args) == 2
        f, body = ex.args
        # `f(w) = ...`, or `f = w -> ...` and `f = function (w) ... end`.
        name, signature = Meta.isexpr(f, :call) ? (f.args[1], f.args[2:end]) :
            !Meta.isexpr(body, (:->, :function), 2) ? (nothing, Any[]) :
            (f, Meta.isexpr(body.args[1], :tuple) ? body.args[1].args : body.args[1:1])
        Meta.isexpr(f, :call) || name === nothing || (body = body.args[2])
        own = _vector(Set{Symbol}, filter(a -> !Meta.isexpr(a, :parameters), signature)) do a
            _jax_binder_names!(Set{Symbol}(), Meta.isexpr(a, :kw) ? a.args[1] : a)
        end
        if f isa Symbol && body isa Symbol && f !== body && haskey(writers, body)
            at = union(get(writers, f, Int[]), writers[body])
            found = length(at) > length(get(writers, f, Int[]))
            found && (writers[f] = at)
        elseif name isa Symbol && !isempty(own)
            written = _jax_written_names(body, reduce(union, own)::Set{Symbol}, callee, memo, writers)
            positions = Int[k for (k, names) in enumerate(own) if !isdisjoint(names::Set{Symbol}, written)]
            at = union(get(writers, name, Int[]), positions)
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
# also through a second name, a view or another local function. `stores` says of a
# call with functions that are not shown whether they write (`_JaxUnseen`).
# `fields` takes the fields of the names that only stores through a second name write,
# `nothing` for any.
function _jax_written_names(body, names::Set{Symbol}, callee, memo, writers; holders = (), stores = _ -> false,
                            fields = nothing, returned = _AnyTable())
    body = _jax_parted_parameters(body, sort!(collect(Symbol, names)), callee, memo)
    completed = _jax_complete_writes(body, names, callee; live = names, memo, writers = copy(writers), holders,
                                     lend = false, returned)
    rebound, inplace = Set{Symbol}(), Set{Symbol}()
    _jax_write_targets!(rebound, inplace, _jax_kept_stores(a -> a.unseen === nothing, completed))
    _jax_argument_writes!(inplace, completed, in(names), first(_jax_renamed_callee(body, names, callee)), memo)
    _jax_stored_records!(inplace, completed)
    fields === nothing || isdisjoint(inplace, names) || push!(fields, nothing)
    _jax_each_added(completed) do a
        fields === nothing || a.unseen === nothing || push!(fields, nothing)
        a.unseen === nothing || stores(a.unseen) || return
        _each(names) do n
            _symbol_in(a.name, (n, _jax_caller_name(n))) || return
            push!(inplace, n)
            fields === nothing || push!(fields, a.missed.field)
        end
    end
    intersect(inplace, names)
end

# A loop asks what its body writes, and so does a callback enclosing
# that loop. Both questions walk the inner loops and callbacks again.
# Reuse the answer for the same body in the same scope. The walk itself
# needs fresh local names and store sites, so share only these answers.
function _jax_body_writes(w, body, names)
    queries = get!(() -> _AnyTable(), w.returned, :body_writes)
    local_writers = _tuple((n, Tuple(w.writers[n])) for n in sort!(collect(keys(w.writers))))
    key = (objectid(body), body, w.callee, names, local_writers)
    get!(queries, key) do
        returned = _AnyTable()
        returned[:body_writes] = queries
        _jax_written_names(body, names, w.callee, w.memo, w.writers; returned)
    end
end

# `callee` for the names that `source` gives to one named function and to nothing
# else, `h = bump!`, and those names. A name that is a function outside `source` too
# may be either: `let bump! = same; ... end; bump!(a)`.
function _jax_renamed_callee(source, names, callee, values = _jax_named_values!(Dict{Symbol,Vector{Any}}(), source))
    renamed = Dict{Symbol,Any}()
    assigned(ex, n) = Meta.isexpr(ex, :(=), 2) && ex.args[1] === n
    for (n, list) in values
        length(list) == 1 && only(list) isa Union{Symbol,GlobalRef} && !_symbol_in(n, names) || continue
        # A local such as `copy = same` takes precedence over Base.copy
        # in this block. A binding inside a nested let does not.
        callee(n) === nothing || assigned(source, n) ||
            Meta.isexpr(source, :block) && any(a -> assigned(a, n), source.args) || continue
        (_symbol_haskey(values, only(list)) || _symbol_in(only(list), names)) && continue
        f = callee(only(list))
        f isa Function && !(f isa _JaxLambda) && (renamed[n] = f)
    end
    known = Set{Symbol}(keys(renamed))
    isempty(renamed) ? callee : (head -> head isa Symbol && haskey(renamed, head) ? renamed[head] : callee(head)), known
end
# What `ex` gives each name, `nothing` where that is not one expression.
function _jax_named_values!(values, ex)
    ex isa Expr || return values
    ex.head in (:quote, :inert) && return values
    if ex.head in (:->, :function)
        _each(n -> push!(get!(() -> Any[], values, n), nothing), _jax_binder_names!(Set{Symbol}(), ex.args[1]))
    elseif (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 && !Meta.isexpr(ex.args[1], :ref)
        value = ex.head === :(=) && ex.args[1] isa Symbol ? ex.args[2] : nothing
        _each(n -> push!(get!(() -> Any[], values, n), value), _jax_binder_names!(Set{Symbol}(), ex.args[1]))
    end
    _each(a -> _jax_named_values!(values, a), _jax_tuple_items(ex))
    values
end

# The parts of `ex`. The items `f = g` of a named tuple are no assignments.
_jax_tuple_items(ex) = ex.head === :tuple ? Any[Meta.isexpr(a, :(=), 2) ? a.args[2] : a for a in ex.args] : ex.args

# The names of `source` that may hold a function whose definition the source does
# not show: `g = mk(2.0)`, `o = (; f = w -> ...)`, `f` of `for f in (g, h)`, and a
# function `w -> g(w)` that reads one of those. The names `holders` do.
function _jax_hidden_functions(source, callee, returned, holders)
    hidden, shown = _symbol_set(holders), Set{Symbol}()
    while _jax_hidden_functions!(hidden, shown, source, callee, returned) end
    hidden
end
function _jax_hidden_functions!(hidden::Set{Symbol}, shown::Set{Symbol}, ex, callee, returned)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    found = false
    add!(set, names) = _each(n -> _symbol_in(n, set) || (push!(set, n::Symbol); found = true), names)
    reads_hidden(body) = _any_of(n -> _jax_reads_name(body, n), hidden)
    holds(a) = _jax_holds_function(a, hidden, shown, callee, returned)
    if ex.head in (:(=), :function) && length(ex.args) == 2
        target, value = ex.args
        if Meta.isexpr(target, :call) && target.args[1] isa Symbol
            add!(shown, target.args[1:1])
            reads_hidden(value) && add!(hidden, target.args[1:1])
        elseif ex.head === :(=)
            names = _jax_binder_names!(Set{Symbol}(), Meta.isexpr(target, :ref) ? nothing : target)
            if target isa Symbol && (Meta.isexpr(value, (:->, :function), 2) || _symbol_in(value, shown))
                add!(shown, names)
                (value isa Symbol ? _symbol_in(value, hidden) : reads_hidden(value.args[2])) && add!(hidden, names)
            elseif holds(value)
                add!(hidden, names)
            end
        end
    elseif ex.head === :call
        # `foreach(f -> f(a), (g, h))`
        for a in ex.args
            Meta.isexpr(a, :->, 2) && _any_of(b -> b !== a && holds(b), ex.args[2:end]) &&
                add!(hidden, _jax_binder_names!(Set{Symbol}(), a.args[1]))
        end
    end
    for a in _jax_tuple_items(ex)
        found |= _jax_hidden_functions!(hidden, shown, a, callee, returned)
    end
    found
end
# Functions whose result holds what they are given.
const _JAX_HOLDING_CALLS = (identity, tuple, NamedTuple, merge, getindex, getfield, getproperty, first, last, only,
                            ifelse, something, reverse, Pair, ∘, Base.Fix1, Base.Fix2)
# Functions that call none of their arguments.
const _JAX_CALLING_NONE = (identity, tuple, NamedTuple, merge, getfield, getproperty, ifelse, something, coalesce, Pair, copy, vec,
                           reshape, vcat, hcat, view, length, size, axes, eachindex, similar, zero, +, -, *, /,
                           isa, ===, !==, ==, !=, isequal, <, <=, >, >=)
# Whether the call of `f` hands no array to a function that it is given. One of Base with
# one argument, `sum(c)`, has no array to give to it.
Base.@nospecializeinfer _jax_calls_none(@nospecialize(f), arguments) = _any_of(g -> g === f, _JAX_CALLING_NONE) ||
    f isa Function && length(arguments) == 1 && !Meta.isexpr(arguments[1], (:parameters, :kw, :...)) &&
    _parentmodule(f) in (Base, Core) && f !== map && f !== foreach
# Whether the value of `ex` may be a function or hold one, by its spelling.
function _jax_holds_function(ex, hidden::Set{Symbol}, shown::Set{Symbol}, callee, returned)
    holds(a) = _jax_holds_function(a, hidden, shown, callee, returned)
    (_symbol_in(ex, hidden) || _symbol_in(ex, shown)) && return true
    ex isa Union{Symbol,GlobalRef,QuoteNode} && return _jax_has_source(returned, callee(ex))
    ex isa Expr || return false
    ex.head in (:->, :function) && return true
    ex.head === :block && return !isempty(ex.args) && holds(ex.args[end])
    ex.head === :let && return holds(ex.args[2])
    ex.head in (:if, :elseif) && return _any_of(holds, ex.args[2:end])
    # A field can hold a function from its record. In f.(x) it is the
    # result of calling f that may hold a function.
    ex.head === :. && _jax_dotted_call(ex) && return holds(_jax_dotted_as_call(ex))
    ex.head in (:., :ref) && return holds(ex.args[1])
    ex.head in (:kw, :(=)) && return length(ex.args) == 2 && holds(ex.args[2])
    ex.head in (:tuple, :parameters, :vect, :..., :(::), :&&, :||) && return _any_of(holds, ex.args)
    ex.head === :call || return false
    # What a local function returns, or one that is not shown.
    _symbol_in(ex.args[1], shown) && return true
    # One that is written in place, `(w -> ...)(a)`, or an entry of a record, `o.f(a)`. A
    # named function is asked below what it returns: `Base.size`, as the body of a
    # `compile_helper` function spells it, as well as `size`.
    holds(ex.args[1]) && !(ex.args[1] isa Union{Symbol,GlobalRef,QuoteNode}) && return true
    _symbol_in(ex.args[1], hidden) && return true
    f = callee(ex.args[1])
    _any_of(g -> g === f, _JAX_HOLDING_CALLS) && return _any_of(holds, ex.args[2:end])
    _jax_has_source(returned, f) || return false
    given = Int[k for (k, a) in enumerate(filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])) if holds(a)]
    _jax_returns_function(returned, f, given)
end
# A fact about the function `f`, as a key of `returned`. The type of a tuple `(f, :source)`
# has that of `f` in it, and so has a closure that captures `f`: looking either up would be
# compiled again for every function that a kernel calls. This key is of one type, and
# `_jax_fact!` gives `f` to `make`, which takes it `@nospecialize`.
struct _JaxFact
    f::Any
    what::_AnyKey
end
Base.@nospecializeinfer _jax_fact(@nospecialize(f), what...) = _JaxFact(f, _AnyKey(what))
Base.hash(k::_JaxFact, h::UInt) = hash(k.what, hash(objectid(k.f), h))
Base.:(==)(a::_JaxFact, b::_JaxFact) = a.f === b.f && a.what == b.what
Base.isequal(a::_JaxFact, b::_JaxFact) = a == b
Base.@nospecializeinfer function _jax_fact!(make, returned::_AnyTable, @nospecialize(f), what...)
    key = _JaxFact(f, _AnyKey(what))
    haskey(returned, key) || (returned[key] = make(f))
    returned[key]
end
Base.@nospecializeinfer _jax_has_source(returned, @nospecialize(f)) = f isa Function && !(f isa _JaxLambda) &&
    _jax_fact!((@nospecialize(f)) -> !isempty(_jax_recorded_sources(f)), returned, f, :source)::Bool
# Whether `f`, given functions at the positions `given`, may return a function.
Base.@nospecializeinfer function _jax_returns_function(returned, @nospecialize(f), given)
    key = _jax_fact(f, :returns_function, given)
    haskey(returned, key) && return returned[key]
    returned[key] = false
    returned[key] = _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        callee, holders = _jax_source_callee(mod, captures), names[filter(<=(length(names)), given)]
        hidden = _jax_hidden_functions(body, callee, returned, holders)
        shown = Set{Symbol}()
        _jax_shown_functions!(shown, body)
        _any_of(v -> _jax_holds_function(v, hidden, shown, callee, returned), _jax_returned_values!(Any[], body))
    end
end
function _jax_shown_functions!(shown, ex)
    ex isa Expr || return shown
    ex.head in (:quote, :inert) && return shown
    if ex.head in (:(=), :function) && length(ex.args) == 2
        Meta.isexpr(ex.args[1], :call) && ex.args[1].args[1] isa Symbol && push!(shown, ex.args[1].args[1]::Symbol)
        ex.args[1] isa Symbol && Meta.isexpr(ex.args[2], (:->, :function)) && push!(shown, ex.args[1]::Symbol)
    end
    _each(a -> _jax_shown_functions!(shown, a), ex.args)
    shown
end
# The names of records that `ex` stores into a field of: `st` of `st.q[1] = 0.0`.
function _jax_stored_records!(names, ex)
    ex isa Expr || return
    ex.head in (:quote, :inert, :->, :function) && return
    if length(ex.args) == 2 && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex))
        root, path = _jax_store_path(ex.args[1])
        root isa Symbol && any(step -> step isa QuoteNode, path) && push!(names, root)
    end
    _each(a -> _jax_stored_records!(names, a), ex.args)
end
function _jax_each_added(f, ex)
    ex isa Expr || return
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_ADDED_STORE ? f(ex.args[2].value::_JaxAddedStore) :
        _each(a -> _jax_each_added(f, a), ex.args)
end

# `push!(v, x)` for the analysis: a store into `v` alone, `v .= _JaxGrowth(:v)`. A name that
# lacks it is one of the grown vector. `target` is `v` as the source spells it.
struct _JaxGrowth
    target::Any
end
# The calls that change the length of the vector they are given, and which argument it is.
const _JAX_RESIZING = (push! = 1, append! = 1, filter! = 2, unique! = 1)
# `source` with a store after each such call; the same object where there is none.
function _jax_with_growth(ex, callee, symbols)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    # `filter!(v) do x ... end` is `filter!(x -> ..., v)`.
    Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call) && callee(ex.args[1].args[1]) === filter! &&
        (ex = _jax_desugar_do(ex.args[1], ex.args[2]))
    args = Any[_jax_with_growth(a, callee, symbols) for a in ex.args]
    made = all(args .=== ex.args) ? ex : Expr(ex.head, args...)
    ex.head === :call && !_any_of(a -> Meta.isexpr(a, :...), ex.args) || return made
    f = callee(ex.args[1])
    at = findfirst(name -> f === getfield(Base, name), keys(_JAX_RESIZING))
    at === nothing && return made
    # The place of the vector among the arguments, `; keywords` aside.
    places = findall(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args)[2:end]
    length(places) >= _JAX_RESIZING[at] || return made
    k = places[_JAX_RESIZING[at]]
    target, growth = args[k], _JaxGrowth(ex.args[k])
    # `push!(push!(v, a), b)` grows `v`.
    root = ex.args[k]
    while Meta.isexpr(root, :call) && length(root.args) >= 2 && _any_of(f -> f === callee(root.args[1]), (push!, append!, sizehint!))
        root = root.args[2]
    end
    root isa Symbol && return Expr(:block, made, Expr(:.=, root, growth), root)
    name = _jax_unused_name(symbols, "grown vector")
    Expr(:block, Expr(:(=), name, target), Expr(:call, args[1:k-1]..., name, args[k+1:end]...), Expr(:.=, name, growth), name)
end
_jax_is_growth(site) = Meta.isexpr(site, :.=, 2) && site.args[2] isa _JaxGrowth
# What the source calls the vector that grows. A local function grows one by its name.
_jax_grown_target(a::_JaxAddedStore) = _jax_is_growth(a.missed.site) ? a.missed.site.args[2].target : a.missed.written
# The value of a block is that of its last statement.
function _jax_last_value(ex)
    while Meta.isexpr(ex, :block) && !isempty(ex.args)
        ex = ex.args[end]
    end
    ex
end
# Whether the name of `a` has the vector that grows, or has it as an entry or a field. A view
# of it keeps its length.
function _jax_growth_reaches(a::_JaxAddedStore)
    for (l, up) in a.missed.steps
        l.kind in (:same, :shape, :captured, :other) || return up && l.kind in (:entry, :field)
    end
    !isempty(a.missed.steps)
end
# Names that keep a vector of another length than Julia's: those that `source` reads after
# the vector grew under another name. `completed` is `source` with the stores that its names
# lack otherwise: what a call lacks only here is what a local function grows.
function _jax_grown_names(source, names, callee, completed; options...)
    grown = _jax_with_growth(source, callee, _jax_all_symbols!(Set{Symbol}(names), source))
    found = _JaxAddedStore[]
    grown === source && return found
    key(a) = _AnyKey((a.name, objectid(a.missed.site), _jax_missed_key(a.missed)))
    known = Set{_AnyKey}()
    _jax_each_added(a -> (push!(known, key(a)); nothing), completed)
    _jax_each_added(_jax_complete_writes(grown, names, callee; options...)) do a
        a.name !== a.missed.written && _jax_growth_reaches(a) && !(key(a) in known) && push!(found, a)
        nothing
    end
    found
end

# Whether `ex` has a store into an array or a call, which may make one.
_jax_stores_or_calls(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_jax_dotted_store(ex) || (ex.head === :call || Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)) && _jax_names_writer(ex.args[1]) ||
     (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && Meta.isexpr(ex.args[1], :ref) ||
     any(_jax_stores_or_calls, ex.args))
Base.@nospecializeinfer _jax_names_writer(@nospecialize(f)) = !(f isa Symbol && Base.isoperator(f))
function _jax_all_symbols!(names, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && _each(a -> _jax_all_symbols!(names, a), ex.args)
    names
end
# `body` with a name of its own for the array that a statement `a = 2 .* a` of it makes for one of
# the parameters `names`: what the statements after it store into `a` does not reach the caller's.
# `body` itself where `a` may get an array that is not new, or stands for more than the variable.
function _jax_parted_parameters(body, names, callee, memo)
    Meta.isexpr(body, :block) || return body
    for a in names
        at = findfirst(s -> Meta.isexpr(s, :(=), 2) && s.args[1] === a, body.args)
        at === nothing && continue
        value, rest = body.args[at].args[2], body.args[at+1:end]
        # The entries of `copy(a)` are those of `a`: only stores into the vector itself are its own.
        only(entries) = _jax_new_array(value, callee, entries) && _all_of(s -> _jax_only_new(s, a, callee, entries), rest)
        !_jax_rebinds(value, a) && _all_of(s -> !_jax_names_more(s, a), rest) &&
            (only(true) || only(false) && _all_of(s -> !_jax_stores_beyond(s, a, callee, memo), rest)) || continue
        own = _jax_unused_name(_jax_all_symbols!(Set{Symbol}(names), body), Symbol(a, " of its own"))
        renamed(ex) = ex === a ? own : ex isa Expr ? Expr(ex.head, _vector(renamed, Any, ex.args)...) : ex
        body = Expr(:block, body.args[1:at-1]..., Expr(:(=), own, value), _vector(renamed, Any, rest)...)
    end
    body
end
# Functions of Julia whose result is an array that nothing else has, and so are `a + b`, `f.(a)`,
# `a[1:3]` and `[2q for q in a]`. `+a`, `float(a)` and `vec(a)` may be `a`.
const _JAX_NEW_ARRAYS = (copy, deepcopy, collect, similar, sort, reverse, map, filter, unique, cumsum, cumprod, accumulate,
                         diff, permutedims, repeat, vcat, hcat, cat, zeros, ones, fill, -, /)
# With `entries` its entries are new too, as those of `2 .* a` are for a vector of arrays.
# `known(a)`: whether the name `a` is known to have an array of numbers, so that `a[r]` is none of
# its entries, or the call `a` to give a new one.
function _jax_new_array(ex, callee, entries, known = Returns(false))
    ex isa Expr || return false
    ex.head in (:if, :elseif) && length(ex.args) == 3 && return _all_of(v -> _jax_new_array(v, callee, entries, known), ex.args[2:3])
    (ex.head === :(::) && length(ex.args) == 2 || ex.head === :macrocall && _jax_macro_name(ex) === Symbol("@inbounds")) &&
        return _jax_new_array(ex.args[ex.head === :(::) ? 1 : end], callee, entries, known)
    ex.head === :block && return !isempty(ex.args) && _jax_new_array(last(ex.args), callee, entries, known)
    ex.head === :call && _symbol_in(ex.args[1], (:.+, :.-, :.*, :./, :.^)) && length(ex.args) > 2 && return true
    f = ex.head === :call ? callee(ex.args[1]) : nothing
    f === (-) || _any_of(g -> g === f, (+, *, /)) && length(ex.args) > 2 ? (return true) : entries && return false
    ex.head in (:comprehension, :typed_comprehension, :vect, :vcat, :hcat, :typed_vcat, :typed_hcat) && return true
    ex.head === :. && return Meta.isexpr(ex.args[2], :tuple)
    ex.head === :ref && return ex.args[1] isa Symbol && known(ex.args[1]) || _any_of(i -> i === :(:) || Meta.isexpr(i, :call) && _jax_colon_name(i.args[1]), ex.args[2:end])
    ex.head === :call || return false
    (ex.args[1] isa Symbol && _jax_dotted_operator(ex.args[1]) || _any_of(g -> g === f, _JAX_NEW_ARRAYS) || f isa Type && f <: Array) && return true
    # `x |> f` is `f(x)`, and `getindex(x, r)` is `x[r]`.
    f === (|>) && length(ex.args) == 3 && return _jax_new_array(Expr(:call, ex.args[3], ex.args[2]), callee, entries, known)
    f === getindex && length(ex.args) > 2 && return _jax_new_array(Expr(:ref, ex.args[2:end]...), callee, entries, known)
    (length(ex.args) == 2 && _any_of(g -> g === f, (+, identity, float, vec)) || f === reshape && length(ex.args) > 2) &&
        return _jax_new_array(ex.args[2], callee, entries, known)
    known(ex)
end
# Whether every value that `ex` gives the variable `a` is a new array.
function _jax_only_new(ex, a, callee, entries)
    ex isa Expr || return true
    ex.head in (:quote, :inert) && return true
    if ex.head === :(=) && ex.args[1] === a
        _jax_new_array(ex.args[2], callee, entries) || return false
    elseif ex.head in (:(=), :->, :function) && !Meta.isexpr(ex.args[1], (:ref, :.))
        _symbol_in(a, _jax_all_symbols!(Set{Symbol}(), ex.args[1])) && return false
    end
    _all_of(v -> _jax_only_new(v, a, callee, entries), ex.args)
end
# Whether `ex` may store into an array other than the one that `a` names: also into an entry of it.
function _jax_stores_beyond(ex, a, callee, memo)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    ranges(ref) = _any_of(i -> i === :(:) || Meta.isexpr(i, :call) && _jax_colon_name(i.args[1]), ref.args[2:end])
    if _jax_dotted_store(ex)
        ex.args[1] === a || Meta.isexpr(ex.args[1], :ref) && ex.args[1].args[1] === a && ranges(ex.args[1]) || return true
    elseif ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)
        targets = Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : ex.args[1:1]
        _all_of(t -> !Meta.isexpr(t, (:ref, :., :tuple, :parameters)) || t.head === :ref && t.args[1] === a, targets) || return true
    elseif ex.head === :call || ex.head === :. && Meta.isexpr(ex.args[2], :tuple)
        f, given = callee(ex.args[1]), ex.head === :call ? ex.args[2:end] : ex.args[2].args
        k = f === nothing ? 0 : _jax_written_position(f)
        k == 0 || ex.head === :call && k <= length(given) && given[k] === a || return true
        f isa Function && _jax_writes_arguments(f, memo) && return true
        # `map(f!, a)`
        _any_of(g -> (g = g isa Union{Symbol,GlobalRef,Expr} && !Meta.isexpr(g, (:parameters, :kw)) ? callee(g) : nothing;
                      g isa Function && (_jax_written_position(g) != 0 || _jax_writes_arguments(g, memo))), given) && return true
    end
    _any_of(v -> _jax_stores_beyond(v, a, callee, memo), ex.args)
end
# Whether `a` is a keyword, a field, a function that is called or a part of quoted code in `ex`.
function _jax_names_more(ex, a)
    ex isa Expr || return false
    ex.head in (:quote, :inert, :local, :global) && return _symbol_in(a, _jax_all_symbols!(Set{Symbol}(), ex))
    ex.head in (:kw, :call) && ex.args[1] === a && return true
    ex.head === :parameters && _any_of(v -> v === a, ex.args) && return true
    ex.head in (:tuple, :parameters) && _any_of(v -> Meta.isexpr(v, :(=)) && v.args[1] === a, ex.args) && return true
    _any_of(v -> _jax_names_more(v, a), ex.args)
end
function _jax_unused_name(symbols::Set{Symbol}, hint)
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
        own = _jax_declared_locals!(Set{Symbol}(), ex.args[2])
        _jax_names_repeat!(w) do
            _jax_names_statement!(w, ex.args[1], true)
            isempty(own) && return _jax_names_statement!(w, ex.args[2], false)
            _jax_names_scope!(w, own, ex) do _
                _jax_names_statement!(w, ex.args[2], false)
                # What a `continue` or a `break` leaves has the names of the body.
                w.left === nothing || (w.state = _jax_names_join(w.state, w.left))
                w.left = nothing
            end
        end
    elseif head === :let
        _jax_names_let!(w, ex, used)
    elseif head === :macrocall && _symbol_in(_jax_macro_name(ex), _JAX_TRANSPARENT_MACROS) &&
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
        if !(ex isa Expr)
            _jax_names_read!(w, ex)
            return
        end
        site = w.site
        w.site = ex
        w.used[ex] = used || get(w.used, ex, false)
        _jax_names_read!(w, ex)
        _each(a -> _jax_names_added!(w, a), _jax_added_stores(w, ex))
        w.site = site
    end
    nothing
end
function _jax_macro_name(ex)
    isempty(ex.args) && return nothing    # `break`
    name = ex.args[1]
    name isa GlobalRef ? name.name : name
end

# The arrays the caller reads after the source ends.
function _jax_names_end!(w)
    for n in sort!(collect(w.live))
        # A field of an argument is often scratch memory its caller never
        # reads; whether it does is not known here. `a[1]` may be a row.
        for name in (n, _jax_caller_name(n))
            lend = w.lend && !(n in w.records)
            lend && filter!(m -> !((m.site, m.written) in w.lent), get(w.state.missed, name, _JaxMissed[]))
            # What a local function writes counts all the same (`_jax_written_names`).
            _jax_names_value!(w, name, lend ? _JAX_NO_FIELD : nothing, n in w.back)
        end
    end
end
const _JAX_NO_FIELD = Symbol("no field")
_jax_caller_name(n) = Symbol(n, " as the caller gave it")

function _jax_names_repeat!(body, w::_JaxNamesPass)
    while true
        before, outer = copy(w.state), w.left
        steps = _jax_steps_known(w)
        w.left = nothing
        body()
        w.left === nothing || (w.state = _jax_names_join(w.state, w.left))
        w.left = outer
        w.state = _jax_names_join(before, w.state)
        _jax_same_names(before, w.state) && _jax_steps_known(w) == steps && return
    end
end
_jax_steps_known(w::_JaxNamesPass) = _sum_of(length, values(w.stepped))
function _jax_names_for!(w::_JaxNamesPass, ex, iterations)
    isempty(iterations) && return _jax_names_statement!(w, ex.args[2], false)
    iteration = first(iterations)
    variable, over = iteration.args
    _jax_names_statement!(w, over, true)
    bound = _jax_binder_names!(Set{Symbol}(), variable)
    links = _jax_names_element(w, iteration, variable, over)
    arrays = _jax_looped_arrays(w.callee, variable, over)
    looped = _JaxElements[]
    for e in _jax_looped_elements(w, iteration, variable, over)
        e.name in bound && continue
        if _jax_rebinds(ex.args[2], e.name)
            # `_jax_own_loop_names` left this loop as it was, and it has no translation.
            w.used[ex] = get(w.used, ex, false)
            itself = _JaxLink(e.name, e.name, :same, Any[], e.name, e.name, false)
            _jax_give_stores!(w, e.name, [_JaxMissed(ex, e.name, [(itself, false)], true, nothing)])
            continue
        end
        e.counter === nothing || e.counter in w.counted ||
            e.name in _jax_body_writes(w, ex.args[2], Set{Symbol}((e.name,))) &&
            !haskey(w.unnamed, e.name) && push!(w.counted, e.counter)
        push!(looped, e)
    end
    again = false
    counts = _jax_counting!(Symbol[], w.callee, variable, over)
    filter!(k -> !_jax_rebinds(ex.args[2], k), counts)
    before = isempty(counts) ? Set{_AnyKey}() : _jax_missed_keys(w)
    plain = length(iterations) == 1 && variable isa Symbol
    filled = plain ? _jax_filled_anew(w, ex.args[2], variable, over) : ()
    # A list of arrays holds a copy of a view, as for `r[k] = v` after `v = view(a, :, 1)`.
    holds(r, a) = !_jax_names_view(w, a) || any(l -> l.whole === r && l.kind === :entry && l.part in w.state.views, w.state.links)
    named_puts = plain ? filter!(((r, a),) -> r in w.known && a in w.known && holds(r, a), _jax_looped_puts(ex.args[2], variable)) :
        Tuple{Symbol,Symbol}[]
    # The lists of which the source shows what the loop leaves at each place.
    exact = Symbol[]
    for (r, _) in named_puts
        _jax_only_at(ex.args[2], r, variable) && !_jax_skips_steps(ex.args[2]) && push!(exact, r)
    end
    had = isempty(exact) ? Set{_AnyKey}() : _jax_link_keys(w.state.links)
    # `r[k] = vec(a)` puts one array at each place, too.
    shares = Tuple{Symbol,Symbol}[]
    plain && _each(_jax_looped_shares(ex.args[2], variable)) do (r, value)
        r in w.known && holds(r, value) || return
        # A copy is another array in each pass.
        _all_of(l -> l.kind === :rows || l.whole === _JAX_NEW_NAME, _jax_names_links(w, _JAX_NEW_NAME, value)) && return
        a = _jax_names_part!(w, value, "each pass")
        a === nothing || push!(shares, (r, a))
    end
    puts = append!(named_puts, shares)
    # A name that the body declares `local` is its own, as the loop's variables are.
    own = length(iterations) == 1 ? _jax_declared_locals!(copy(bound), ex.args[2]) : bound
    _jax_names_scope!(w, own, iteration) do outer
        _jax_names_repeat!(w) do
            # A pass takes its elements as the passes before it left the arrays.
            # `zip(a, a)`: both elements before the array takes its stores.
            again && _each(((e, lacks),) -> _jax_next_element!(w, e, lacks), Any[(e, _jax_element_lacks(w, e)) for e in looped])
            _jax_names_bind!(w, sort!(collect(bound)),
                             _vector(n -> get(links, n, _JaxLink[]), Vector{_JaxLink}, sort!(collect(bound))), outer)
            again && _jax_next_pass!(w, counts, before)
            again && _jax_put_before!(w, puts)
            again = true
            for a in arrays
                f = _jax_called(w.callee, a.over)
                a.variable isa Symbol && (f === eachcol || f === eachrow) && push!(w.state.views, a.variable)
            end
            _jax_names_for!(w, ex, iterations[2:end])
        end
        # The places that the loop puts them at follow below.
        isempty(exact) || filter!(l -> _jax_link_key(l) in had || !(l.put && l.kind === :entry && l.whole in exact && (l.whole, l.part) in puts &&
                                                                  (l.args == Any[variable] || l.args == Any[_JAX_ANOTHER_ENTRY])), w.state.links)
    end
    _jax_end_collections!(w, looped)
    _jax_cut_links!(w, filled)
    # `for k in 1:2; r[k] = a; end` puts `a` at two places of `r`.
    for (r, a) in puts
        places = (r in exact ? _jax_looped_places(over) : Any[_JAX_SOME_ENTRY, _JAX_ANOTHER_ENTRY])::Vector{Any}
        r in exact && _jax_cut_links!(w, _jax_link_keys(filter(l -> l.whole === r && l.kind === :entry && length(l.args) == 1 &&
                                                                    l.args[1] isa Int && _any_of(p -> p === l.args[1], places), w.state.links)))
        _each(place -> _jax_push_link!(w, _JaxLink(a, r, :entry, Any[place], nothing, r, false, true)), places)
    end
end
# The places that a loop over `over` puts something at: those of a short written range, or any two.
function _jax_looped_places(over)
    Meta.isexpr(over, :call, 3) && over.args[1] === :(:) && over.args[2] isa Int && over.args[3] isa Int && over.args[3] - over.args[2] < 8 ?
        Any[over.args[2]:over.args[3]...] : Any[_JAX_SOME_ENTRY, _JAX_ANOTHER_ENTRY]
end
# The values that `ex` puts into the list `r`, as assignments in the order of the source.
function _jax_puts_into!(found, ex, r)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return found
    _each(a -> _jax_puts_into!(found, a, r), ex.args)
    ex.head === :(=) && Meta.isexpr(ex.args[1], :ref) && ex.args[1].args[1] === r && push!(found, ex)
    found
end
# `(r, a)` for each list `r` that has the one array `a` at every place `k` that the loop
# with this body reached: nothing after `r[k] = a` puts another one there.
function _jax_looped_puts(body, k)
    found = Tuple{Symbol,Symbol}[]
    for s in (Meta.isexpr(body, :block) ? body.args : ())
        Meta.isexpr(s, :(=), 2) && Meta.isexpr(s.args[1], :ref, 2) && s.args[1].args[2] === k || continue
        r, a = s.args[1].args[1], s.args[2]
        r isa Symbol && a isa Symbol && a !== k && last(_jax_puts_into!(Any[], body, r)) === s &&
            !_jax_rebinds(body, a) && !_jax_rebinds(body, r) && push!(found, (r, a))
    end
    found
end
# The same for what is no name: `(r, value)`, where `value` reads nothing that the loop gives a value.
function _jax_looped_shares(body, k)
    found = Tuple{Symbol,Any}[]
    bound = push!(_jax_bound_names!(Set{Symbol}(), body), k::Symbol)
    for s in (Meta.isexpr(body, :block) ? body.args : ())
        Meta.isexpr(s, :(=), 2) && Meta.isexpr(s.args[1], :ref, 2) && s.args[1].args[2] === k || continue
        r, value = s.args[1].args[1], s.args[2]
        r isa Symbol && value isa Expr && !(r in bound) && last(_jax_puts_into!(Any[], body, r)) === s &&
            isdisjoint(_jax_all_symbols!(Set{Symbol}(), value), bound) && !_jax_reads_name(value, r) && push!(found, (r, value))
    end
    found
end
# `r[k] = a` of the pass before is at another place than this pass's `k`.
_jax_put_before!(w, puts) =
    _each(((r, a),) -> _jax_push_link!(w, _JaxLink(a, r, :entry, Any[_JAX_ANOTHER_ENTRY], nothing, r, false, true)), puts)
# The links to entries that a list has before a loop which gives every entry a new value,
# as `for k in eachindex(r); r[k] = k .* x; end` does. The loop has no other use of `r`,
# and no array may be another one only by its place in `r`.
function _jax_filled_anew(w, body, k, over)
    found = Set{_AnyKey}()
    Meta.isexpr(body, :block) && !_jax_skips_steps(body) && !_any_of(h -> _jax_mentions_head(body, h), (:->, :function)) || return found
    for s in body.args
        Meta.isexpr(s, :(=), 2) && Meta.isexpr(s.args[1], :ref, 2) && s.args[1].args[2] === k || continue
        r, value = s.args[1].args[1], s.args[2]
        _symbol_in(r, w.known) && _jax_only_at(body, r, k) && _jax_loop_covers(_jax_values(w), over, r) || continue
        own = _JaxLink[l for l in w.state.links if r === l.part || r === l.whole]
        alone(l, o) = l === o || l.part === o.part || l.args == o.args || _jax_disjoint(l.args, o.args)
        _all_of(l -> l.whole === r && l.kind === :entry && _all_of(o -> alone(l, o), own), own) || continue
        fresh = Meta.isexpr(value, :call) && _symbol_in(value.args[1], (:.+, :.-, :.*, :./, :.^))
        near = _jax_names_near(w, r)
        fresh || !_any_of(n -> _jax_reads_name(value, n), near) || continue
        _each(l -> push!(found, _jax_link_key(l)), own)
    end
    found
end
# Whether `ex` uses the list `r` only as `r[k]`.
_jax_only_at(ex, r, k) = ex !== r && (!(ex isa Expr) || ex == Expr(:ref, r, k) || _all_of(a -> _jax_only_at(a, r, k), ex.args))
_jax_skips_steps(body) = _any_of(h -> _jax_mentions_head(body, h), (:break, :continue, :return))
# All names that links join to `name`, itself too.
function _jax_names_near(w, name)
    near, count = Symbol[name], 0
    while count < length(near)
        n = near[count += 1]
        for l in w.state.links, (a, b) in ((l.part, l.whole), (l.whole, l.part))
            a === n && !(b in near) && push!(near, b)
        end
    end
    near
end
# Whether a loop over `over` reaches every place of the list `r`.
function _jax_loop_covers(s, over, r)
    Meta.isexpr(over, :call) || return false
    over in (:(eachindex($r)), :(1:length($r)), :(axes($r, 1)), :(keys($r))) && return true
    Meta.isexpr(over, :call, 3) && over.args[1] === :(:) && over.args[2] === 1 || return false
    values, count = get(s.values, r, Any[]), over.args[3]
    length(values) == 1 && !(r in s.parameters) && !(r in s.bound) || return false
    _symbol_in(s.source, (:push!, :pushfirst!, :append!, :prepend!, :insert!, :resize!, :splice!)) && return false
    # `n` is the same number in `r = fill(a, n)` and in `1:n`.
    count isa Int || count isa Symbol && length(get(s.values, count, Any[])) == (count in s.parameters ? 0 : 1) || return false
    list = only(values)
    Meta.isexpr(list, :vect) ? !_any_of(a -> Meta.isexpr(a, (:..., :parameters)), list.args) && length(list.args) === count :
        Meta.isexpr(list, :call, 3) && list.args[1] === :fill ? list.args[3] == count :
        Meta.isexpr(list, :comprehension, 1) && Meta.isexpr(list.args[1], :generator, 2) &&
            Meta.isexpr(list.args[1].args[2], :(=), 2) && list.args[1].args[2].args[2] == over
end
# What the elements of a loop, a comprehension or a `map` come from: the name of
# the array or of the collection, the field of it that holds them, the variable
# of the position, and the variables of the positions in the same array.
struct _JaxElements
    name::Symbol
    field::Any
    counter::Union{Nothing,Symbol}
    positions::Vector{Symbol}
end
function _jax_looped_elements(w, iteration, variable, over, place = ())
    arrays = _jax_looped_arrays!(_JaxLooped[], w.callee, variable, over, place)
    counter(a) = get(w.counters, (iteration, a.place), nothing)
    found = _JaxElements[]
    for a in arrays
        name = _jax_looped_name(a.over, w.callee)
        field = name === nothing ? nothing : _jax_looped_field(a.over)
        name === nothing && (name = get(w.collections, (iteration, a.place), nothing))
        name === nothing && continue
        positions = Symbol[something(counter(b), _JAX_SOME_ENTRY) for b in arrays if b.over == a.over]
        push!(found, _JaxElements(name, field, counter(a), positions))
    end
    found
end
# The next element is read: the array takes the stores it lacks, but for those
# into the element of a pass, which no other pass reads.
_jax_element_lacks(w, e::_JaxElements) = filter(get(w.state.missed, e.name, _JaxMissed[])) do m
    (e.field === nothing || m.field === nothing || m.field == e.field) &&
        !(!isempty(m.steps) && _any_of(last(m.steps)[1].args) do a
            _any_of(k -> _jax_reads_name(a, k), e.positions)
        end)
end
function _jax_next_element!(w, e::_JaxElements, others = _jax_element_lacks(w, e))
    isempty(others) && return
    e.counter === nothing || haskey(w.unnamed, e.name) || push!(w.counted, e.counter)
    _jax_give_stores!(w, e.name, others)
end
# What the links call the collection of `a` where it has no name but holds arrays
# that have one, as `[b, c]` of `for v in [b, c]` does.
function _jax_names_collection!(w, iteration, a::_JaxLooped)
    a.over isa Expr && _jax_looped_name(a.over, w.callee) === nothing &&
        !_jax_loop_range_call(_jax_called(w.callee, a.over)) || return nothing
    name = _jax_names_part!(w, a.over, a.place)
    name === nothing || !haskey(w.unnamed, name) && return nothing
    name === nothing || (w.unnamed[name] = true; w.collections[(iteration, a.place)] = name)
    name
end
function _jax_end_collections!(w, looped)
    for e in looped
        haskey(w.unnamed, e.name) && (w.unnamed[e.name] = false)
    end
    _jax_names_prune!(w)
end
Base.@nospecializeinfer _jax_loop_range_call(@nospecialize(f)) = _any_of(g -> g === f, (:, eachindex, axes, Base.OneTo))
# The variables of a loop that have another value in each pass.
function _jax_counting!(found, callee, variable, over)
    Meta.isexpr(over, :call) || return found
    f, arguments = callee(over.args[1]), over.args[2:end]
    if variable isa Symbol
        _jax_loop_range_call(f) && !(f === axes && length(arguments) != 2) && push!(found, variable)
    elseif Meta.isexpr(variable, :tuple)
        f === zip && length(arguments) == length(variable.args) &&
            _each(((v, a),) -> _jax_counting!(found, callee, v, a), _zip(variable.args, arguments))
        if f === enumerate && length(arguments) == 1 && length(variable.args) == 2
            variable.args[1] isa Symbol && push!(found, variable.args[1])
            _jax_counting!(found, callee, variable.args[2], only(arguments))
        end
    end
    found
end
# The next pass begins: of the stores that were missed since `before`, those at
# the position `k`, one of `counts`, are at another one than this pass's `k`.
function _jax_next_pass!(w, counts, before)
    isempty(counts) && return
    for (name, list) in w.state.missed
        map!(list, list) do m
            m.apart === nothing && !isempty(m.steps) && !(_jax_lacks_key(name, m) in before) || return m
            # `z = a`: what lacks in `z[:, k]` lacks in `a[:, k]`.
            j = findlast(((l, _),) -> !(l.kind === :same && l.sure), m.steps)
            j === nothing && return m
            l, up = m.steps[j]
            up && l.sure && l.whole === l.container && l.kind in (:view, :entry) || return m
            p = findfirst(a -> _symbol_in(a, counts), l.args)
            p === nothing && return m
            push!(w.counting, l.args[p])
            _JaxMissed(m.site, m.written, m.steps, m.through, m.field, m.start, (l.args[p], p, length(l.args), false))
        end
        _unique!(_jax_missed_key, list)
    end
end
function _jax_missed_keys(w)
    keys = Set{_AnyKey}()
    for (name, list) in w.state.missed, m in list
        push!(keys, _jax_lacks_key(name, m))
    end
    keys
end
# `k => 1` for `k += 1` or `k = k + 1`, and `k => -1` for `k -= 2`; `nothing` for all else.
function _jax_step(ex)
    ex isa Expr || return nothing
    length(ex.args) == 2 || return nothing
    k, by = ex.args
    Meta.isexpr(k, :(::), 2) && (k = k.args[1])
    k isa Symbol || return nothing
    head = ex.head === :(+=) ? :+ : ex.head === :(-=) ? :- : nothing
    if ex.head === :(=) && Meta.isexpr(by, :call, 3) && _symbol_in(by.args[1], (:+, :-)) && by.args[2] === k
        head, by = by.args[1], by.args[3]
    end
    head === nothing || !(by isa Int) || by == 0 ? nothing : k => (head === :+ ? 1 : -1) * sign(by)
end
# The names that every step in `ex` moves one way, and that no function in it steps or sets.
function _jax_stepped_names(ex)
    ways, inner = Dict{Symbol,Int}(), Set{Symbol}()
    _jax_steps!(ways, inner, ex, false)
    _symbol_dict(Set{_AnyKey}, (k => Set{_AnyKey}() for (k, way) in ways if way != 0 && !(k in inner)))
end
function _jax_steps!(ways::Dict{Symbol,Int}, inner::Set{Symbol}, ex, within::Bool)
    ex isa Expr || return
    ex.head in (:quote, :inert) && return
    step = _jax_step(ex)
    if step !== nothing
        k, way = step
        ways[k] = get(ways, k, way) == way ? way : 0
    end
    within && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && _jax_write_target!(inner, Set{Symbol}(), ex.args[1])
    deeper = within || ex.head in (:->, :function, :do, :generator) || ex.head === :(=) && Meta.isexpr(ex.args[1], :call)
    _each(a -> _jax_steps!(ways, inner, a, deeper), ex.args)
end
# `k` is another variable, or has a value that a loop did not give it.
function _jax_end_count!(w, k)
    haskey(w.stepped, k) && union!(w.stepped[k], _jax_missed_keys(w))
    k in w.counting || return
    for (_, list) in w.state.missed
        map!(m -> m.apart === nothing || m.apart[1] !== k ? m :
                  _JaxMissed(m.site, m.written, m.steps, m.through, m.field, m.start), list, list)
        _unique!(_jax_missed_key, list)
    end
    haskey(w.stepped, k) && union!(w.stepped[k], _jax_missed_keys(w))
end
_jax_rebinds(ex, name) = (rebound = Set{Symbol}(); _jax_write_targets!(rebound, Set{Symbol}(), ex); _symbol_in(name, rebound))
# The field `f` of the record `a` that a loop over `a.f` or `eachcol(a.f)` runs over.
_jax_looped_field(over) = Meta.isexpr(over, :call) ? _jax_looped_field(over.args[2]) :
    !Meta.isexpr(over, :., 2) ? nothing :
    over.args[1] isa Symbol ? over.args[2].value : _jax_looped_field(over.args[1])
# A loop's variables name elements of what the loop runs over: the links of the
# names it binds. `place` tells the several collections of one `map` apart.
function _jax_names_element(w, iteration, variable, over, place = ())
    found = Dict{Symbol,Vector{_JaxLink}}()
    take!(n, links) = append!(get!(() -> _JaxLink[], found, n::Symbol), links::Vector{_JaxLink})
    arrays = _jax_looped_arrays!(_JaxLooped[], w.callee, variable, over, place)
    if _any_of(a -> a.variable === nothing, arrays)
        # `for t in zip(a, b)`: no position spells a part of `t`.
        for (n, links) in _zip(_jax_names_target_links(w, variable, _jax_some_element(w.callee, over))...)
            take!(n, _vector(_jax_unsure, _JaxLink, links))
        end
        return found
    end
    for a in arrays
        f = _jax_called(w.callee, a.over)
        a.position === nothing || push!(w.positions, a.position)
        key = (iteration, a.place)
        a.position === nothing || (w.counters[key] = a.position)
        counter() = get!(w.counters, key) do
            _jax_unused_name(w.symbols, string(a.variable isa Symbol ? a.variable : "element", "_index"))
        end
        collection = _jax_names_collection!(w, iteration, a)
        if collection !== nothing
            kind = a.variable isa Symbol ? :entry : :other
            for n in sort!(collect(_jax_binder_names!(Set{Symbol}(), a.variable)))
                take!(n, _JaxLink[_JaxLink(_JAX_NEW_NAME, collection, kind, Any[counter()], nothing, collection, false)])
            end
        elseif Meta.isexpr(a.variable, :tuple)
            # `for (r, y) in ((a, 2.0), (b, 3.0))`: no position spells `r`.
            items = Meta.isexpr(a.over, (:tuple, :vect)) ? Any[_labeled_value(v) for v in a.over.args] :
                Any[_jax_loop_step(f, a.over, _JAX_SOME_ENTRY)[1]]
            for item in items, (n, links) in _zip(_jax_names_target_links(w, a.variable, item)...)
                take!(n, _vector(_jax_unsure, _JaxLink, links))
            end
        elseif a.variable isa Symbol
            _jax_loop_range_call(f) && push!(w.positions, a.variable)
            take!(a.variable, _jax_names_links(w, _JAX_NEW_NAME, _jax_loop_step(f, a.over, counter())[1]))
        end
    end
    found
end
# An element of `over`, of an iteration that is not known.
function _jax_some_element(callee, over)
    f = _jax_called(callee, over)
    _jax_loop_range_call(f) && return _JAX_SOME_ENTRY
    _jax_numbers(f) && length(over.args) == 2 &&
        return Expr(:tuple, _JAX_SOME_ENTRY, _jax_some_element(callee, over.args[2]))
    f === zip && return Expr(:tuple, Any[_jax_some_element(callee, a) for a in over.args[2:end]]...)
    f === Base.values && length(over.args) == 2 && return _jax_some_element(callee, over.args[2])
    _jax_loop_step(f, over, _JAX_SOME_ENTRY)[1]
end
# The names that `target = value` binds, with what each names, spelled from `value`.
function _jax_target_values!(found, target, value)
    while Meta.isexpr(target, :(::))
        target = target.args[1]
    end
    target isa Symbol && push!(found, target => value)
    Meta.isexpr(target, :tuple) || return found
    plain = Meta.isexpr(value, :tuple, length(target.args))
    properties = _jax_property_destructuring(target)
    for (k, part) in enumerate(_jax_target_parts(target))
        _jax_target_values!(found, part, plain && !properties ? value.args[k] :
                                             Expr(:., value, QuoteNode(properties ? part : k)))
    end
    found
end
# The element of `over` at the step `k` of a loop, and the steps.
Base.@nospecializeinfer function _jax_loop_step(@nospecialize(f), over, k)
    f === eachcol && return Expr(:call, QuoteNode(view), over.args[2], :(:), k),
        Expr(:call, QuoteNode(axes), over.args[2], 2)
    f === eachrow && return Expr(:call, QuoteNode(view), over.args[2], k, :(:)),
        Expr(:call, QuoteNode(axes), over.args[2], 1)
    Expr(:ref, over, k), Expr(:call, QuoteNode(eachindex), over)
end
# `variable = over` with the positions of the arrays in place of their elements,
# where a store into the element, or into the array, needs them. `elements` are
# the assignments that take the elements.
function _jax_counted_iteration!(elements, w, iteration, variable, over, place = ())
    f = _jax_called(w.callee, over)
    if f === zip && Meta.isexpr(variable, :tuple, length(over.args) - 1)
        parts = [_jax_counted_iteration!(elements, w, iteration, v, a, (place..., j))
                 for (j, (v, a)) in enumerate(_zip(variable.args, over.args[2:end]))]
        return Expr(:tuple, first.(parts)...), Expr(:call, over.args[1], last.(parts)...)
    elseif _jax_numbers(f) && length(over.args) == 2 && Meta.isexpr(variable, :tuple, 2)
        g = _jax_called(w.callee, over.args[2])
        if _jax_numbers(g) || g === zip
            element, inner = _jax_counted_iteration!(elements, w, iteration, variable.args[2], over.args[2], (place..., 2))
            return Expr(:tuple, variable.args[1], element), Expr(:call, over.args[1], inner)
        end
        k = get(w.counters, (iteration, place), nothing)
        k !== nothing && k in w.counted || return variable, over
        variable, over = variable.args[2], over.args[2]
    end
    k = get(w.counters, (iteration, place), nothing)
    k !== nothing && k in w.counted || return variable, over
    element, positions = _jax_loop_step(_jax_called(w.callee, over), over, k)
    push!(elements, Expr(:(=), variable, element))
    k, positions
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
        b.args[1] isa Symbol && _jax_names_twice!(w, b.args[1], b.args[2])
        _jax_names_function!(w, b)
        view && push!(w.state.views, b.args[1])
        w.site = site
    end
    append!(outer, _jax_names_hide!(w, setdiff(union!(bound,
        _jax_declared_locals!(Set{Symbol}(), body)), inner), ex))
    for b in list, a in _jax_added_stores(w, b)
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
    links = _JaxLink[]
    _each(v -> append!(links, _jax_names_links(w, _JAX_NEW_NAME, v)::Vector{_JaxLink}), values)
    _jax_names_bind!(w, [name], [_unique!(_jax_link_key, links)])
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
    _vector(Pair{Symbol,Symbol}, sort!(collect(_symbol_set(bound)))) do n
        hidden = Symbol(n, " outside of scope ", _jax_site_number(w, scope))
        w.unnamed[hidden] = true
        _jax_end_count!(w, n)
        _jax_names_rename!(w, n, hidden)
        _jax_rename_functions!(w, n, hidden)
        push!(w.known, n)
        n => hidden
    end
end
function _jax_names_show!(w, outer)
    for (n, hidden) in reverse(outer)
        _jax_names_rebind!(w, n)
        _jax_names_rename!(w, hidden, n)
        delete!(w.functions, n)
        _jax_rename_functions!(w, hidden, n)
    end
    _jax_names_prune!(w)
end
_jax_site_number(w, site = w.site) = get!(() -> length(w.sites) + 1, w.sites, site)
function _jax_renamed(l::_JaxLink, from, to)
    part, whole = l.part === from ? to : l.part, l.whole === from ? to : l.whole
    part === l.part && whole === l.whole && return l
    spelled(ex) = whole === l.whole ? ex : _jax_respelled(ex, to, from)
    _JaxLink(part, whole, l.kind, l.args, spelled(l.read), spelled(l.container), l.sure, l.put, l.given, l.moved)
end
function _jax_names_rename!(w::_JaxNamesPass, from::Symbol, to::Symbol)
    links = w.state.links
    for (k, l) in enumerate(links)
        links[k] = _jax_renamed(l, from, to)
        _any_of(a -> _jax_reads_name(a, from), l.args) && (links[k] = _jax_unsure(links[k]))
    end
    haskey(w.state.missed, from) && (w.state.missed[to] = pop!(w.state.missed, from))
    w.reached !== nothing && haskey(w.reached, from) && union!(get!(() -> Set{Any}(), w.reached, to), pop!(w.reached, from))
    from in w.state.views && push!(delete!(w.state.views, from), to)
    nothing
end
_jax_reads_name(ex, s::Symbol) = ex === s || ex isa Expr && any(a -> _jax_reads_name(a, s), ex.args)

# `s` takes a new value. Its old array stays among the links without a name of
# its own, as two other names may share it, and the caller may read it later.
# Returns what the links call it.
function _jax_names_rebind!(w, s::Symbol, stepped = false)
    push!(w.known, s)
    stepped ? _jax_next_pass!(w, Symbol[s], w.stepped[s]) : _jax_end_count!(w, s)
    caller = s in w.live && !haskey(w.unnamed, _jax_caller_name(s))
    old = caller ? _jax_caller_name(s) : _jax_unnamed!(w, string(s, " before statement ", _jax_site_number(w)))
    caller || delete!(w.state.missed, s)
    # A branch may have left the argument its array.
    !caller && s in w.live && w.reached !== nothing && haskey(w.reached, s) &&
        union!(get!(() -> Set{Any}(), w.reached, _jax_caller_name(s)), w.reached[s])
    w.unnamed[old] = caller
    _jax_names_rename!(w, s, old)
    _jax_other_keys!(w, a -> _jax_reads_name(a, s))
    old
end
# `d[k]` is another place once `k` has another value: `d[k] = v` does not put the vector
# back that `v = d[k]; push!(v, x)` took from there.
function _jax_other_keys!(w, changed)
    moved(m) = _jax_is_growth(m.site) && _any_of(((l, _),) -> _any_of(changed, l.args), m.steps)
    for list::Vector{_JaxMissed} in values(w.state.missed), (j, m) in enumerate(list)
        moved(m) || continue
        steps = Tuple{_JaxLink,Bool}[(_JaxLink(l.part, l.whole, l.kind, Any[changed(a) ? _JAX_ANYWHERE : a for a in l.args], nothing,
                                               l.container, false, l.put, l.given, l.moved), up) for (l, up) in m.steps]
        list[j] = _JaxMissed(m.site, m.written, steps, m.through, m.field, m.start, m.apart)
    end
end
# A name for an array without one. A loop's body comes here again with another
# array: what the links call the one of the pass before, and of all passes
# before that together.
function _jax_unnamed!(w::_JaxNamesPass, text)
    name, earlier = Symbol(text), Symbol(text, " in an earlier pass")
    linked(n) = _any_of(l -> n === l.part || n === l.whole, w.state.links)
    if linked(name)
        w.unnamed[earlier] = false
        several = linked(earlier)
        _jax_names_rename!(w, name, earlier)
        several && map!(l -> earlier === l.part || earlier === l.whole ? _jax_unsure(l) : l, w.state.links, w.state.links)
    end
    w.unnamed[name] = false
    name
end
# An array without a name that has one after all takes it (`a, b = b, a`), and one
# with a single link joins no two names.
function _jax_names_prune!(w::_JaxNamesPass)
    links = w.state.links
    nameless(n) = get(w.unnamed, n, true) === false && !(n in w.kept)
    while true
        k = findfirst(l -> l.kind === :same && (nameless(l.part) || nameless(l.whole)), links)
        k === nothing && break
        l = links[k]
        from, to = nameless(l.part) ? (l.part, l.whole) : (l.whole, l.part)
        deleteat!(links, k)
        if !l.sure
            map!(o -> from === o.part || from === o.whole ? _jax_unsure(o) : o, links, links)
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
        _any_of(l -> single(l.part) || single(l.whole), links) || break
        filter!(l -> !(single(l.part) || single(l.whole)), links)
    end
    filter!(l -> l.part !== l.whole, links)
    _unique!(_jax_link_key, links)
    nothing
end

# Both paths' links and missed stores. A link only one of them has is not sure.
function _jax_names_join(a::_JaxNamesState, b::_JaxNamesState)
    links = _JaxLink[]
    for (these, others) in ((a.links, b.links), (b.links, a.links)), l in these
        any(o -> _jax_link_key(o) == _jax_link_key(l), links) && continue
        k = findfirst(o -> _jax_link_key(o) == _jax_link_key(l), others)
        k !== nothing && !isempty(others[k].moved) && (l = _jax_with_moved(l, others[k].moved))
        push!(links, k !== nothing && others[k].sure ? l : _jax_unsure(l))
    end
    missed = Dict(k => copy(v) for (k, v) in a.missed)
    for (name, list) in b.missed, m in list
        _jax_miss!(get!(() -> _JaxMissed[], missed, name), m)
    end
    _JaxNamesState(links, missed, intersect(a.views, b.views))
end
_jax_same_names(a::_JaxNamesState, b::_JaxNamesState) = a.views == b.views &&
    _jax_link_states(a.links) == _jax_link_states(b.links) && length(a.missed) == length(b.missed) &&
    _all_of(((k, v),) -> haskey(b.missed, k) && _jax_missed_key_set(v) == _jax_missed_key_set(b.missed[k]), a.missed)
function _jax_link_states(links)
    states = Set{_AnyKey}()
    _each(l -> push!(states, _AnyKey((_jax_link_key(l), l.sure, _jax_moved_key(l)))), links)
    states
end
function _jax_missed_key_set(list)
    keys = Set{_AnyKey}()
    _each(m -> push!(keys, _jax_missed_key(m)), list)
    keys
end
# An `_AnyKey`, as `_jax_link_key`.
_jax_missed_key(m::_JaxMissed) = _AnyKey((objectid(m.site), m.written, m.field, m.apart,
                                          Any[(_jax_link_key(l), l.sure, _jax_moved_key(l), up) for (l, up) in m.steps]))
function _jax_miss!(list, m::_JaxMissed)
    # Two ways that meet mostly lack the same stores, and a key takes longer to make.
    _any_of(o -> o === m, list) && return list
    key = _jax_missed_key(m)
    _any_of(o -> _jax_missed_key(o) == key, list) || push!(list, m)
end
# The name `s` and a store that it lacks, as a key of `given`, `read` and `needed`.
_jax_lacks_key(s, m::_JaxMissed) = _AnyKey((s, _jax_missed_key(m)))

# Other arrays are at the places of these links to entries now. `u = r[2]` and the `a`
# that was put there stay one array when `r[2]` gets another.
# Takes the links `cut` out: a store put another array where their parts were read. Two
# names that were read there still share the old one, and so may those of the links
# `perhaps`, which the store may have left as they were.
function _jax_cut_links!(w::_JaxNamesPass, cut, perhaps = ())
    isempty(cut) && return
    gone = filter(l -> _jax_link_key(l) in cut, w.state.links)
    left = filter(l -> _jax_link_key(l) in perhaps, w.state.links)
    filter!(l -> !(_jax_link_key(l) in cut), w.state.links)
    for (k, l) in enumerate(gone), o in [gone[1:k-1]; left]
        l.part !== o.part && l.whole === o.whole && _jax_names_path(w, o.part, l.part) === nothing || continue
        link = _jax_link_between(l, o)
        link === nothing || _jax_push_link!(w, link)
    end
end
# The link of the parts of two links to one array, without that array: `m = c[1]` and
# `e = c[1][2]` make `e` the entry 2 of `m`. `nothing` where they are apart.
function _jax_link_between(l::_JaxLink, o::_JaxLink)
    a, b = _jax_link_steps(l), _jax_link_steps(o)
    same(sure) = _JaxLink(l.part, o.part, :same, Any[], o.part, o.part, sure)
    (a === nothing || b === nothing) && return same(false)
    _any_of(((s, t),) -> _jax_steps_apart(s, t), _zip(a, b)) && return nothing
    entry(x) = x.kind in (:field, :entry) && !_jax_new_vector(x)
    a == b && entry(l) && entry(o) && return same(l.sure && o.sure)
    for (part, whole) in ((l, o), (o, l))
        entry(whole) || continue
        step = whole.args[1]
        read = whole.kind === :field && step isa QuoteNode ? Expr(:., whole.container, step) : Expr(:ref, whole.container, whole.args...)
        container = _jax_read_from(part.container, read, whole.part)
        container == part.container || return _JaxLink(part.part, whole.part, part.kind, part.args,
            _jax_read_from(part.read, read, whole.part), container, l.sure && o.sure)
    end
    # Two copies hold the same arrays.
    a == b && _jax_new_vector(l) && _jax_new_vector(o) ?
        _JaxLink(l.part, o.part, :rows, Any[], nothing, o.part, l.sure && o.sure) : same(false)
end
_jax_read_from(ex, read, name) = _same_source(ex, read) ? name : ex isa Expr ? Expr(ex.head, Any[_jax_read_from(a, read, name) for a in ex.args]...) : ex
# The value of the name `s`, or of the field `field` of it, is read. The caller
# itself hands on what an argument lacks through a link it gave (`given`). `at` are
# the indices that it is read at, and `into` those that it is only written at.
function _jax_names_value!(w::_JaxNamesPass, s::Symbol, field = nothing, given = true; at = (), into = at)
    list = get(w.state.missed, s, nothing)
    list === nothing && return
    missed = _JaxMissed[]
    for m in list
        (field === nothing || m.field === nothing || _same_source(m.field, field) ||
             field === _JAX_NO_FIELD && _jax_entry_lacks(m)) &&
            (given || !_jax_missed_by_call(m)) || continue
        _jax_lost_elsewhere(w, m, s, into) && continue
        if m.apart === nothing && _jax_between_entries(m, s)
            # A store into one entry of `s`, for another.
            level = _jax_own_level(w, s)
            level == 3 && continue
            level > 0 && (m = _JaxMissed(m.site, m.written, m.steps, m.through, m.field, m.start, (s, 0, 0, level)))
        elseif m.apart !== nothing && length(at) == m.apart[3] && at[m.apart[2]] === m.apart[1]
            level = _jax_own_level(w, s)
            level >= 2 && continue
            level == 1 && (m = _JaxMissed(m.site, m.written, m.steps, m.through, m.field, m.start, (m.apart[1:3]..., 1)))
        end
        push!(missed, m)
    end
    _jax_give_stores!(w, s, missed)
end
# Whether a local function made the store `m` in another column of `s` than the one read
# at `at`, as in `f(view(s, :, 1)) + sum(s[:, 2])`.
function _jax_lost_elsewhere(w, m::_JaxMissed, s, at)
    (isempty(at) || isempty(m.steps)) && return false
    l, up = last(m.steps)
    up && l.kind === :view && l.whole === s && l.container === s && _jax_disjoint(l.args, at) &&
        ((m.site, m.written, true) in w.surely || haskey(w.unseen, (m.site, m.written)))
end
# Whether `m` is a store into an entry of the list `s` that another entry lacks.
_jax_between_entries(m::_JaxMissed, s) = length(m.steps) > 1 && last(m.steps)[2] && _any_of(((l, _),) -> l.kind === :rows, m.steps) &&
    _all_of(((l, _),) -> l.kind === :entry && l.whole === s, (first(m.steps), last(m.steps)))
# Adds the stores `missed` to the name `s`, once per walk. One that is an error
# already stays that, so the walks come to an end.
_jax_without_apart(m::_JaxMissed) = m.apart === nothing ? m :
    _JaxMissed(m.site, m.written, m.steps, m.through, m.field, m.start)
# The store that `m` asks for: that it was in another pass of the loop does not matter to it.
_jax_given_missed(m::_JaxMissed) = m.apart === nothing || m.apart[4] > 0 ? m : _jax_without_apart(m)
# The stores that `m` asks for and that so far depend on the type are added for any.
function _jax_for_any!(w, s, m)
    key = _jax_missed_key(m)
    list = _jax_added_stores(w, m.site)
    for (k, a) in enumerate(list)
        a.name === s && a.call === nothing && !a.index && a.missed.apart !== nothing &&
            _jax_missed_key(_jax_without_apart(a.missed)) == key || continue
        list[k] = _JaxAddedStore(a.name, a.source, a.partial, a.statement, _jax_without_apart(a.missed), a.certain, a.call, a.unseen, a.needed, a.index)
        push!(w.given, _jax_lacks_key(s, m))
    end
end
function _jax_give_stores!(w::_JaxNamesPass, s::Symbol, missed)
    s in w.live && !haskey(w.unnamed, _jax_caller_name(s)) && _each(m -> push!(w.handed, (s, m::_JaxMissed)), missed)
    adding = w.adding
    for m in _unique!(_jax_missed_key, _vector(_jax_given_missed, _JaxMissed, missed))
        # What is only for entries that may be arrays is part of what is for any.
        if m.apart === nothing
            _jax_for_any!(w, s, m)
        elseif _jax_lacks_key(s, _jax_without_apart(m)) in w.given
            continue
        end
        key = _jax_lacks_key(s, m)
        adding === nothing ? push!(w.read, key) : push!(get!(() -> _JaxMissed[], w.needed, key), adding.missed)
        _any_of(a -> a.name === s && a.statement === nothing && !a.index && _jax_missed_key(a.missed) == _jax_missed_key(m),
                _jax_added_stores(w, m.site)) && continue
        key in w.given && continue
        push!(w.given, key)
        _jax_add_store!(w, s, m)
    end
    # A later read of the name needs what it has lost for its own sake.
    adding === nothing || (missed = filter(m -> !isempty(m.steps), missed))
    isempty(missed) || filter!(m -> !(m in missed), get(w.state.missed, s, _JaxMissed[]))
    nothing
end

_jax_missed_by_call(m::_JaxMissed) = _any_of(((l, _),) -> l.given, m.steps)

# Julia gives a function the array that `a` names, and a later argument may write
# into it: `f(a, bump!(a))`. A translated call takes the array as it was. Such a call
# becomes `v = bump!(a); f(a, v)` (`_jax_with_order`).
# `nothing` where no later argument may write; otherwise the name of each argument's
# array, with the count of stores when it was read.
# `first`: the first argument that may write into what was read before it.
_jax_before_stores(w, arguments, first = 2) =
    _any_of(k -> _jax_may_store(w, arguments[k]), first:length(arguments)) ? Tuple{Symbol,Int}[] : nothing
# The arguments of a call as Julia evaluates them: the keywords after `;` are last.
function _jax_evaluated_arguments(ex)
    keywords = Any[a for a in ex.args[2:end] if Meta.isexpr(a, :parameters)]
    Any[filter(a -> !Meta.isexpr(a, :parameters), ex.args[2:end]); keywords]
end
function _jax_note_argument!(w, before, k, a, fused = false)
    before === nothing && return
    # `a .* 2 .+ bump!(a)` is one loop, which reads `a` after the call.
    fused && _jax_dotted_call(a) &&
        return _each(((j, b),) -> _jax_note_argument!(w, before, (k, j), b, true), enumerate(_jax_dotted_arguments(a)))
    Meta.isexpr(a, :kw, 2) && return _jax_note_argument!(w, before, k, a.args[2])
    a = Meta.isexpr(a, :...) ? a.args[1] : a
    name = a isa Symbol ? (_jax_names_has(w, a) ? a : nothing) : a isa Expr && !Meta.isexpr(a, (:->, :parameters, :kw)) ?
        _jax_names_part!(w, a, k) : nothing
    name === nothing || (push!(before, (name, length(w.stored))); push!(w.kept, name))
    nothing
end
function _jax_check_order!(w, ex, before)
    before === nothing && return
    for (name, stores) in before
        _any_of(n -> _jax_names_path(w, n, name) !== nothing, w.stored[stores+1:end]) && (w.unordered[ex] = true)
    end
    resize!(w.kept, length(w.kept) - length(before))
    _jax_names_prune!(w)
end
_jax_dotted_call(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ||
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && _jax_dotted_operator(ex.args[1])
# `f.(rows, Ref(a), 2)` as `f(q, a, 2) for q in rows`, where `q` is `element 1`.
function _jax_dotted_elements(ex, callee)
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) || return nothing
    _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), ex.args[2].args) && return nothing
    iterations = Any[]
    given = map(ex.args[2].args) do a
        a isa Union{Symbol,Expr} || return a
        Meta.isexpr(a, :call, 2) && callee(a.args[1]) === Ref && return a.args[2]
        push!(iterations, Expr(:(=), Symbol("element ", length(iterations) + 1), a))
        last(iterations).args[1]
    end
    isempty(iterations) ? nothing : Expr(:generator, Expr(:call, ex.args[1], given...), iterations...)
end
_jax_dotted_as_call(ex) = ex.head === :call ? ex : Expr(:call, ex.args[1], ex.args[2].args...)
_jax_dotted_arguments(ex) = _jax_evaluated_arguments(_jax_dotted_as_call(ex))
# Whether `ex` may store into an array: an assignment, or a call that writes one.
function _jax_may_store(w, ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert, :->, :function) && return false
    (_jax_dotted_store(ex) || (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && Meta.isexpr(ex.args[1], :ref)) && return true
    if ex.head === :call || ex.head === :do
        call = ex.head === :do ? ex.args[1] : ex
        head = call.args[1]
        isempty(_jax_head_writes(w, head)) && !_jax_hidden_path(w, head) || return true
        f = isempty(_jax_local_definitions(w, head)) ? w.callee(head) : nothing
        f isa _JaxLambda && !isempty(_jax_lambda_writes(w, f)) && return true
        _jax_has_source(w.returned, f) && _jax_writes_arguments(f, w.memo, w.returned) && return true
        found, unseen = Set{Symbol}(), Any[]
        _each(a -> _jax_given_functions!(found, unseen, w, a), Any[ex.head === :do ? ex.args[2:2] : Any[]; call.args[2:end]])
        isempty(found) && isempty(unseen) || return true
    end
    _any_of(a -> _jax_may_store(w, a), ex.args)
end
# No name that a source can have.
const _JAX_ARGUMENT_VALUE = "value for argument"
const _JAX_WRITTEN_VALUE = "written value"
_jax_same_arguments(args::Vector{Any}, ex::Expr) = length(args) == length(ex.args) && _all_of(k -> args[k] === ex.args[k], eachindex(args))
# `source` with the arguments of the calls `w.unordered` evaluated before the call.
# A name stays in place: it names the array that the later ones wrote.
function _jax_with_order(ex, w)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    # The parts of a fused loop stay one, so their arguments come first.
    fused = haskey(w.unordered, ex) && _jax_dotted_call(ex)
    parts = fused ? _jax_dotted_as_call(ex).args : ex.args
    args = Any[fused && _jax_dotted_call(a) ? a : _jax_with_order(a, w) for a in parts]
    # Compare before rebuilding a dotted call's tuple. An unchanged call
    # must keep its identity so _jax_complete_writes can detect no progress.
    result = if _all_of(k -> args[k] === parts[k], eachindex(args))
        ex
    elseif fused && ex.head === :.
        Expr(:., args[1], Expr(:tuple, args[2:end]...))
    else
        Expr(ex.head, args...)
    end
    # The host translates the call `ex` itself (`_host_own_shared!`). Both are kept, as the
    # `objectid` of one that is gone may be given again.
    written_as(new) = (new === ex || (w.returned[(:written_as, objectid(new))] = (ex, new)); new)
    written_as(result)
    # The fields of `(; p = a, q = bump!(a))` are arguments of the tuple.
    haskey(w.unordered, ex) && ex.head !== :parameters ||
        ex.head in (:call, :tuple) && _any_of(a -> Meta.isexpr(a, :parameters) && haskey(w.unordered, a), ex.args) ||
        return result
    rebound = Set{Symbol}()
    _jax_write_targets!(rebound, Set{Symbol}(), Meta.isexpr(ex, (:(=), :.)) || haskey(_JAX_UPDATING, ex.head) ||
                                                _jax_dotted_store(ex) ? ex.args[2] : ex)
    bindings = Any[]
    function bound(a)
        Meta.isexpr(a, :kw, 2) && return Expr(:kw, a.args[1], bound(a.args[2]))
        Meta.isexpr(a, :(=), 2) && ex.head === :tuple && return Expr(:(=), a.args[1], bound(a.args[2]))
        Meta.isexpr(a, :parameters) && return Expr(:parameters, Any[p isa Symbol ? Expr(:kw, p, bound(p)) : bound(p) for p in a.args]...)
        Meta.isexpr(a, :...) && return Expr(:..., bound(a.args[1]))
        (a isa Symbol && !(a in rebound) || !(a isa Union{Symbol,Expr}) || Meta.isexpr(a, (:->, :function))) && return a
        # A generator computes its elements in the call that takes it, from arrays that it is given before.
        (Meta.isexpr(a, (:generator, :flatten)) || Meta.isexpr(a, :call) && !_jax_dotted_call(a) &&
                                                   any(g -> g === w.callee(a.args[1]), (zip, enumerate, pairs))) &&
            return _jax_generator_sources(b -> _jax_through_views(bound, b, w.callee), a)
        Meta.isexpr(a, :call) && _jax_colon_name(a.args[1]) && return Expr(:call, a.args[1], map(bound, a.args[2:end])...)
        if fused && _jax_dotted_call(a)
            parts = called(a.args[1], Any[_jax_dotted_call(b) ? b : _jax_with_order(b, w) for b in _jax_dotted_arguments(a)])
            return a.head === :call ? Expr(:call, parts...) : Expr(:., parts[1], Expr(:tuple, parts[2:end]...))
        end
        push!(bindings, Expr(:(=), _jax_unused_name(w.symbols, _JAX_ARGUMENT_VALUE), a))
        last(bindings).args[1]
    end
    function called(f, arguments)
        list = Any[bound(a) for a in arguments]
        # The keywords after `;` come first in an expression.
        !isempty(list) && Meta.isexpr(last(list), :parameters) && pushfirst!(list, pop!(list))
        Any[f; list]
    end
    evaluated(ex) = called(ex.args[1], _jax_evaluated_arguments(ex))
    call = if ex.head === :call
        Expr(:call, evaluated(result)...)
    elseif ex.head === :do
        Expr(:do, Expr(:call, evaluated(result.args[1])...), result.args[2])
    elseif ex.head === :.
        f = result.args[1]
        Expr(:., f, Expr(:tuple, called(f, _jax_dotted_arguments(result))[2:end]...))
    elseif ex.head === :ref
        whole = bound(result.args[1])
        n = length(result.args) - 1
        Expr(:ref, whole, Any[bound(_jax_without_end(i, whole, k, n)) for (k, i) in enumerate(result.args[2:end])]...)
    elseif _jax_dotted_store(ex) || haskey(_JAX_UPDATING, ex.head)
        target, value = result.args
        if Meta.isexpr(target, :ref)
            # `a[1] += bump!(a)` adds to the entry as it was before the call.
            head = String(ex.head)
            operator = Symbol(head[1:prevind(head, end)])
            whole, n, dotted = target.args[1], length(target.args) - 1, startswith(head, '.')
            # `v[i:3] .= (i = 2; 9.0)` has the index as it was, and `v[i] += (i = 2; 9.0)` reads `i` again.
            old_name(a) = _any_of(m -> _jax_reads_name(a, m), rebound) ? bound(a) : a
            function index(i, k)
                _jax_written_slice(i) || return i isa Symbol && !dotted ? i : bound(_jax_without_end(i, whole, k, n))
                Meta.isexpr(i, :call) ? Expr(:call, i.args[1], Any[old_name(_jax_without_end(a, whole, k, n)) for a in i.args[2:end]]...) : i
            end
            target = Expr(:ref, whole, Any[index(i, k) for (k, i) in enumerate(target.args[2:end])]...)
            if ex.head === Symbol(".=")
                Expr(ex.head, target, value)
            else
                old = bound(target)
                Expr(dotted ? Symbol(".=") : :(=), target, Expr(:call, operator, old, bound(value)))
            end
        else
            Expr(ex.head, target, bound(value))
        end
    else
        Expr(ex.head, _vector(bound, Any, result.args)...)
    end
    isempty(bindings) ? result : Expr(:block, bindings..., written_as(call))
end
# The generator `ex`, or a call of `zip`, with `f(xs)` for each `xs` that it goes over. In
# `(f(a, b) for a in xs for b in ys)` that is `xs`: `ys` is read for each `a`.
function _jax_generator_sources(f, ex)
    over(a) = Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], f(a.args[2])) : Meta.isexpr(a, :filter) ? sources(a) : a
    sources(a) = Expr(a.head, a.args[1], map(over, a.args[2:end])...)
    ex.head === :flatten ? Expr(:flatten, sources(ex.args[1])) : ex.head === :generator ? sources(ex) :
        Expr(:call, ex.args[1], map(f, ex.args[2:end])...)
end
# `a` with `f(b)` for each array `b` in it that is no view of another: `eachrow(f(b))`. A view, and
# a tuple or a list of arrays, has what a call writes into them, as in Julia.
function _jax_through_views(f, a, callee)
    through(b) = _jax_through_views(f, b, callee)
    Meta.isexpr(a, Symbol("'"), 1) && return Expr(a.head, through(a.args[1]))
    Meta.isexpr(a, (:tuple, :vect)) && !_any_of(b -> Meta.isexpr(b, (:..., :parameters, :(=), :kw)), a.args) &&
        return Expr(a.head, map(through, a.args)...)
    Meta.isexpr(a, :call) && length(a.args) > 1 && !_any_of(b -> Meta.isexpr(b, (:..., :parameters, :kw)), a.args) &&
        _any_of(g -> g === callee(a.args[1]), (eachrow, eachcol, vec, reshape, view, transpose, adjoint, identity)) &&
        return Expr(:call, a.args[1], through(a.args[2]), map(b -> b isa Symbol || b isa Expr ? f(b) : b, a.args[3:end])...)
    f(a)
end
# The index `i`, at place `k` of `n`, of the array `whole`, as it is outside `whole[i]`.
_jax_without_end(i, whole, k, n) =
    i === :end ? Expr(:call, GlobalRef(Base, :lastindex), (n == 1 ? (whole,) : (whole, k))...) :
    i === :begin ? Expr(:call, GlobalRef(Base, :firstindex), (n == 1 ? (whole,) : (whole, k))...) :
    !(i isa Expr) || i.head in (:quote, :inert) ? i :
    i.head === :ref ? Expr(:ref, _jax_without_end(i.args[1], whole, k, n), i.args[2:end]...) :
    Expr(i.head, Any[_jax_without_end(a, whole, k, n) for a in i.args]...)

# Functions that read no entry of their argument.
const _JAX_SHAPE_READERS = (length, size, axes, eachindex, ndims, eltype, similar, isempty,
                            firstindex, lastindex, typeof, zero, LinearIndices, CartesianIndices)

# The reads and stores of an expression, from left to right.
function _jax_names_read!(w::_JaxNamesPass, ex)
    ex isa Symbol && return _jax_names_value!(w, ex)
    ex isa Expr || return
    head = ex.head
    if head in (:quote, :inert, :function, :local, :global)
        _jax_names_function!(w, ex)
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
        bound, elements, looped = Set{Symbol}(), Dict{Symbol,Vector{_JaxLink}}(), _JaxElements[]
        for iteration in ex.args[2:end]
            Meta.isexpr(iteration, :filter) && (iteration = iteration.args[end])
            Meta.isexpr(iteration, :(=)) || continue
            _jax_names_read!(w, iteration.args[2])
            _jax_binder_names!(bound, iteration.args[1])
            merge!(elements, _jax_names_element(w, iteration, iteration.args...))
            append!(looped, _jax_looped_elements(w, iteration, iteration.args...))
        end
        # With several iterations each value of one comes again.
        counts = length(ex.args) == 2 && Meta.isexpr(ex.args[2], :(=)) ?
            _jax_counting!(Symbol[], w.callee, ex.args[2].args...) : Symbol[]
        _jax_names_closure!(w, bound, ex.args[1], elements, nothing, looped, counts)
    elseif head in (:tuple, :parameters, :vect)
        before = _jax_before_stores(w, ex.args)
        for (k, a) in enumerate(ex.args)
            _jax_names_read!(w, _labeled_value(a))
            _jax_note_argument!(w, before, k, _labeled_value(a))
        end
        _jax_check_order!(w, ex, before)
    elseif head === :kw
        _jax_names_read!(w, ex.args[2])
    elseif head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        ex.args[1] isa Symbol ? _jax_names_value!(w, ex.args[1], ex.args[2].value) :
            _jax_names_read!(w, ex.args[1])
    elseif head === :ref && length(ex.args) == 2 && ex.args[1] isa Symbol && ex.args[2] isa Int
        _jax_names_value!(w, ex.args[1], ex.args[2]; into = ex.args[2:2])
    elseif head === :ref || head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        # `max.(a, b)` is a call, and an index may write: `a[bump!(k)]`.
        arguments = head === :ref ? ex.args : _jax_dotted_arguments(ex)
        head === :ref || _jax_names_read!(w, ex.args[1])
        before = _jax_before_stores(w, arguments)
        for (k, a) in enumerate(arguments)
            head === :ref && k == 1 && a isa Symbol ? _jax_names_value!(w, a; at = arguments[2:end]) : _jax_names_read!(w, a)
            _jax_note_argument!(w, before, k, a, head === :.)
        end
        _jax_check_order!(w, ex, before)
        # A function that writes into the arrays of a vector does so in `[f!(q) for q in rows]` too.
        # One object for each: what the walk finds in it has it as the place.
        elements = head === :. ? last(get!(() -> (ex, _jax_dotted_elements(ex, w.callee)), w.returned, (objectid(ex), :dotted_elements))) : nothing
        elements === nothing || !_jax_may_store(w, elements.args[1]) || _jax_names_read!(w, elements)
    elseif head === :call
        _jax_names_call!(w, ex)
    elseif head === :do && Meta.isexpr(ex.args[1], :call)
        call = ex.args[1].args
        _jax_names_call!(w, Expr(:call, call[1], ex.args[2], call[2:end]...), ex)
    elseif VERSION < v"1.14-" && head === :comparison && length(ex.args) > 3
        # Before 1.14 Julia takes `b` first in `a < b < c`, unless it is a name.
        _each(k -> _jax_names_read!(w, ex.args[k]), ((ex.args[3] isa Expr ? (3, 1) : (1, 3))..., 5:2:length(ex.args)...))
    else
        _each(a -> _jax_names_read!(w, a), ex.args)
    end
    nothing
end
# A function written in place may run at any later point, or never; its body is
# read here as a loop's is. `elements` are the links of names it binds, `looped`
# what those are elements of. `held` is the name that takes what the call before
# returned.
function _jax_names_closure!(w, bound, body, elements = Dict{Symbol,Vector{_JaxLink}}(), held = nothing,
                             looped = _JaxElements[], counts = Symbol[])
    again = false
    filter!(k -> !_jax_rebinds(body, k), counts)
    before = isempty(counts) ? Set{_AnyKey}() : _jax_missed_keys(w)
    names = sort!(collect(bound))
    push!(w.inside, (body, names))
    links(n) = _vector(_jax_unsure, _JaxLink, _JaxLink[get(elements, n, _JaxLink[]);
        n === held ? something(_jax_value_links(w, _JAX_NEW_NAME, body), _JaxLink[]) : _JaxLink[]])
    _jax_names_scope!(w, bound, body) do outer
        _jax_names_repeat!(w) do
            # `rows = [a, a]`: a call reads the array that the one before it wrote.
            again && _each(e -> e.name in bound || _jax_next_element!(w, e), looped)
            _jax_names_bind!(w, names, _vector(links, Vector{_JaxLink}, names), outer)
            again && _jax_next_pass!(w, counts, before)
            again = true
            _jax_names_read!(w, body)
            held === nothing || _jax_keep_value!(w, body, _jax_returned_values!(Any[], body))
        end
    end
    pop!(w.inside)
    _jax_end_collections!(w, looped)
end
# The fields of its argument `k` that `f` may read as they were at the call,
# `nothing` for any. `d = cache.work` whose next use is `d .= x` reads none.
Base.@nospecializeinfer function _jax_read_fields(returned, @nospecialize(f), k)
    _jax_fact!(returned, f, :reads, k) do @nospecialize(f)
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
# The same of a local function, `nothing` too where the source does not show it whole.
function _jax_local_read_fields(w, definitions, k)
    fields = Set{Any}()
    isempty(definitions) && return nothing
    shown = _all_of(definitions) do (parameters, body)
        k <= length(parameters) && parameters[k] isa Symbol && _all_of(p -> !Meta.isexpr(p, (:..., :kw)), parameters) &&
            _jax_read_fields!(fields, body, parameters[k], nothing, w.callee)
    end
    shown ? fields : nothing
end
# The fields of its argument `k` that a local function writes, `nothing` for any.
function _jax_local_written_fields(w, definitions, k)
    _jax_local_read_fields(w, definitions, k) === nothing && return nothing
    fields = Set{Any}()
    for (parameters, body) in definitions
        union!(fields, get!(w.returned, (:local_fields, w.callee, objectid(body), body, parameters[k])) do
            own = Set{Any}()
            _jax_written_names(body, Set{Symbol}((parameters[k],)), w.callee, w.memo, w.writers; fields = own)
            own
        end)
    end
    !isempty(fields) && _all_of(f -> f isa Symbol, collect(fields)) ? sort!(Symbol[f for f in fields]) : nothing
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
Base.@nospecializeinfer function _jax_fold_start(@nospecialize(f), arguments)
    any(g -> g === f, (foldl, foldr, reduce)) || return nothing
    for a in arguments, item in (Meta.isexpr(a, :parameters) ? a.args : Any[a])
        item === :init && return item
        Meta.isexpr(item, (:kw, :(=)), 2) && item.args[1] === :init && return item.args[2]
    end
    nothing
end
# `call` is `ex` as the source has it.
function _jax_names_call!(w::_JaxNamesPass, ex, call = ex)
    head, arguments = ex.args[1], _jax_evaluated_arguments(ex)
    definitions = _jax_local_definitions(w, head)
    f = isempty(definitions) ? w.callee(head) : nothing
    shape = any(g -> g === f, _JAX_SHAPE_READERS)
    head isa Expr && _jax_names_read!(w, head)
    head isa Symbol && head in w.known && _jax_names_value!(w, head)
    at = findfirst(a -> Meta.isexpr(a, :->), arguments)
    closure = at === nothing ? nothing : arguments[at]
    positions = !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), arguments)
    plain = f !== nothing && positions
    if plain && !isempty(arguments) && !_jax_dotted_call(ex) && _jax_has_source(w.returned, f)
        for k in _jax_plus_arguments(w, f)
            k <= length(arguments) && _jax_plus_view(w, arguments[k]) &&
                _jax_error("`", call, "` takes unary `+` of an argument that may be a view. ",
                           "A write through the result would change the caller's array. Pass a copy or use the argument directly")
        end
    end
    # The arrays that a local function reads are read when it is called.
    around = _jax_all_symbols!(Set{Symbol}(), closure)
    called = Meta.isexpr(head, (:->, :function)) ? head : _jax_path_root(head)
    around = filter!(n -> _jax_names_has(w, n), sort!(collect(_jax_all_symbols!(around, called))))
    before = shape ? nothing : _jax_before_stores(w, arguments, isempty(around) ? 2 : 1)
    before === nothing || _each(n -> (push!(before, (n, length(w.stored))); push!(w.kept, n)), around)
    for (k, a) in enumerate(arguments)
        a === closure && continue
        if shape && a isa Symbol
            # A store changes no dimensions. The artificial store for
            # push! and its relatives does, so length(r) needs it too.
            if !(f in (ndims, eltype, typeof, firstindex)) && haskey(w.state.missed, a)
                _jax_give_stores!(w, a, filter(m -> _jax_is_growth(m.site), w.state.missed[a]))
            end
            continue
        end
        # Of a record that lacks a store, only what `f` may read matters.
        fields = positions && a isa Symbol && any(m -> m.field !== nothing, get(w.state.missed, a::Symbol, ())) ?
            (plain ? _jax_read_fields(w.returned, f, k) : _jax_local_read_fields(w, definitions, k)) : nothing
        f === view && k == 1 && a isa Symbol ? _jax_names_value!(w, a; at = arguments[2:end]) :
        fields === nothing ? _jax_names_read!(w, a) :
            _each(m -> m.field === nothing && _jax_give_stores!(w, a, [m]), copy(w.state.missed[a::Symbol]))
        fields === nothing || _each(field -> _jax_names_value!(w, a, field), sort!(collect(fields); by = string))
        _jax_note_argument!(w, before, k, a, _jax_dotted_call(ex))
    end
    _jax_check_order!(w, call, before)
    for (k, a) in enumerate(arguments)
        a isa Symbol && k < length(arguments) && _jax_may_store(w, Expr(:call, head, arguments[1:k]...)) &&
            a in _jax_rebound_names(Expr(:block, arguments[k+1:end]...)) &&
            _jax_error("`", call, "` may write into `", a, "`, which a later argument gives another value: compute that argument first")
    end
    # `sum(q for q in v; init = f!(v))` takes the elements after the call of `f!`.
    generator = findfirst(a -> Meta.isexpr(a, (:generator, :flatten)), arguments)
    if generator !== nothing
        later = arguments[generator+1:end]
        # `sum(n * q for q in v; init = (n = 3.0; 1.0))` has the new `n`.
        renamed = collect(_jax_rebound_names(Expr(:block, later...)))
        (_any_of(a -> _jax_may_store(w, a), later) || _any_of(n -> _jax_reads_name(arguments[generator], n), renamed)) && (w.unordered[call] = true)
    end
    if closure !== nothing
        # `map(q -> ..., rows)`: the function takes elements of the arrays, in
        # `sum(q -> ..., rows)` and `mapreduce(q -> ..., +, rows)` too.
        signature, body = closure.args
        own = Meta.isexpr(signature, :tuple) ? signature.args : Any[signature]
        over = Any[a for a in arguments if a !== closure && !Meta.isexpr(a, (:parameters, :kw, :...))]
        elements, looped = Dict{Symbol,Vector{_JaxLink}}(), _JaxElements[]
        start = _jax_fold_start(f, arguments)
        held = start === nothing ? 0 : f === foldr ? 2 : 1
        carried = held in eachindex(own) && own[held] isa Symbol ? own[held] : nothing
        carried === nothing || (elements[carried::Symbol] = _jax_names_links(w, _JAX_NEW_NAME, start))
        # `map((p, q) -> ..., rows, others)` takes the elements that `zip` gives.
        together = held == 0 && length(own) == length(over) > 1
        # Any other function than those of Julia may give it the arrays themselves.
        passed, on = f === nothing || f isa _JaxLambda || _jax_has_source(w.returned, f), nothing
        if passed
            on = plain && _all_of(v -> v isa Symbol || Meta.isexpr(v, (:tuple, :(::))), own) && _jax_has_source(w.returned, f) ?
                _jax_given_here(w, f, at, arguments, false) : nothing
            # Each argument with the names that may take it.
            taking = on === nothing ? Any[(j, a, signature) for (j, a) in enumerate(Any[arguments; _jax_keyword_values(arguments)])
                                          if a !== closure && !Meta.isexpr(a, (:parameters, :kw, :...))] :
                Any[(j, a, own[i]) for call in on for (i, given) in enumerate(call) if i <= length(own) for (j, a) in given]
            for (j, a, names) in taking
                whole = _jax_names_part!(w, a, j)
                whole === nothing && continue
                # A function may return what it reads around it.
                arrays = Symbol[whole; [l.part for l in w.state.links if l.whole === whole && l.kind === :captured]]
                for n in sort!(collect(_jax_binder_names!(Set{Symbol}(), names))), whole in arrays
                    list = get!(() -> _JaxLink[], elements, n)
                    _any_of(l -> l.whole === whole, list) ||
                        push!(list, _JaxLink(_JAX_NEW_NAME, whole, :other, Any[], nothing, whole, false))
                end
            end
            over = Any[]
        end
        parts = together && !isempty(over) ? Any[((), Expr(:tuple, own...), Expr(:call, QuoteNode(zip), over...))] :
            Any[((i, j), v, a) for (i, v) in enumerate(own) for (j, a) in enumerate(over) if i != held]
        for (place, v, a) in parts
            for (n, links) in _jax_names_element(w, closure, v, a, place)
                append!(get!(() -> _JaxLink[], elements, n), links)
            end
            append!(looped, _jax_looped_elements(w, closure, v, a, place))
        end
        counts = Symbol[]
        # `map(k -> ..., 1:n)` calls it once for each.
        passed || length(own) != length(over) + (held > 0) ||
            _each(((v, a),) -> _jax_counting!(counts, w.callee, v, a), _zip(own[[i for i in eachindex(own) if i != held]], over))
        _jax_names_closure!(w, _jax_binder_names!(Set{Symbol}(), signature), body, elements, carried, looped, counts)
        # `each(q -> ..., [a, a])`: a call reads what the one before it wrote.
        if passed && !isempty(_jax_literal_writes(w, closure))
            _each(given -> _jax_names_share_unseen!(w, call, given, nothing), on === nothing ?
                Any[Any[a for a in Any[arguments; _jax_keyword_values(arguments)] if a !== closure && !Meta.isexpr(a, (:parameters, :kw, :...))]] :
                Any[Any[a for given in given_all for (_, a) in given] for given_all in on])
            _jax_has_source(w.returned, f) && _jax_check_entries!(w, call, f, arguments, nothing)
        end
        # A parameter that may be the one array or the other makes no two arrays one.
        passed && filter!(l -> !(l.kind === :other && isempty(l.args) && get(w.unnamed, l.part, true) === false), w.state.links)
    end
    isempty(definitions) || _jax_names_share_local!(w, call, head, definitions,
                                                    filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments))
    _jax_names_function_stores!(w, call, head, f, arguments, closure)
    isempty(definitions) || _jax_names_local_body!(w, call, definitions, arguments)
    (f === nothing || any(a -> Meta.isexpr(a, :...), arguments)) && return
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
    f isa _JaxLambda && return _jax_names_given_function!(w, f, positional)
    grows = f === push! || f === append!
    together = _jax_names_share!(w, call, f, positional, _jax_given_keywords(arguments))
    for (k, a) in enumerate(positional)
        grows && k == 1 && continue
        # A returned update to an anonymous list has nowhere to go.
        # Name the list first, so that a store into a row of [y, z]
        # reaches y or z exactly as it does in rows = [y, z]; f!(rows).
        # So does one to a view: `f!(view(a, :, k))` is `v = view(a, :, k); f!(v)`.
        if (Meta.isexpr(a, :vect) && any(s -> s isa Symbol && s in w.known, a.args) ||
            a isa Expr && _jax_names_view(w, a)) && _jax_may_write(f, k, w.memo; perhaps = true, w.returned)
            w.unordered[call] = true
            continue
        end
        a isa Symbol && a in w.known && _jax_may_write(f, k, w.memo; perhaps = true, w.returned) || continue
        push!(w.called, (w.site, a))
        # Where no two names share an array, it does not matter what the call writes.
        if isempty(w.state.links) && w.reached === nothing
            _jax_names_store!(w, a, nothing; certain = false)
        else
            _jax_call_stores!(w, a, _jax_stored_at(w.returned, f, k, w.memo))
        end
    end
    for (k, a) in _jax_given_keywords(arguments)
        a isa Symbol && a in w.known && _jax_may_write_keyword(f, k, w.memo) || continue
        push!(w.called, (w.site, a))
        _jax_names_store!(w, a, nothing; certain = false)
    end
    _each(((a, b),) -> _jax_one_store!(w, a, b), together)
    # `push!(rows, r)` leaves the entries of `rows` as they are, and it holds `r` now.
    if grows && !isempty(positional) && _symbol_in(positional[1], w.known)
        rows = positional[1]
        for (k, a) in enumerate(positional[2:end])
            part = _jax_names_part!(w, a, (:grown, k))
            part === nothing || part === rows || _jax_push_link!(w, f === push! ?
                _JaxLink(part, rows, :entry, Any[_JAX_SOME_ENTRY], nothing, rows, false, true) :
                _JaxLink(rows, part, :rows, Any[], nothing, part, false))
        end
    end
    if f === get! && length(positional) == 3
        # `get!(d, k, v)` and `get!(() -> v, d, k)` put `v` into `d`, where it has no `k`.
        called = Meta.isexpr(positional[1], (:->, :function), 2) || !_symbol_in(positional[1], w.known)
        d, k, v = called ? (positional[2], positional[3], Expr(:call, positional[1])) : positional
        part = d isa Symbol && d in w.known ? _jax_names_part!(w, v, :given) : nothing
        part === nothing || part === d ||
            _jax_push_link!(w, _JaxLink(part, d, :entry, Any[k], nothing, d, false, true))
    end
    !grows && _jax_has_source(w.returned, f) && _jax_may_put(w.returned, f) &&
        _jax_names_put!(w, call, f, positional, _jax_given_keywords(arguments))
    # A field that `f` writes through a view: its translation hands none back.
    _jax_returned_arguments!(w.returned, f, w.memo)
    for (k, field, container) in get(_jax_function_facts(w.returned), _jax_fact(f, :fields), ())
        arg = k isa Int ? get(positional, k, nothing) : get(Dict(_jax_given_keywords(arguments)), k, nothing)
        arg === nothing && continue
        a, path = _jax_store_path(arg)
        if !(a isa Symbol)
            a, path = _jax_names_part!(w, arg), Any[]
            a === nothing && continue
        end
        a in w.known || haskey(w.unnamed, a) || continue
        push!(path, field isa Int ? Any[field] : QuoteNode(field))
        # Where it wrote an entry of the field, one that is a number is a copy.
        inside = Tuple{_JaxLink,Bool}[]
        container === nothing || push!(inside, (_JaxLink(_JAX_NEW_NAME, a, :entry, Any[_JAX_SOME_ENTRY], nothing,
            _jax_respelled(container, arg), false), false))
        a in w.known && _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, a), _JaxMissed(w.site, a,
            inside, true, first(path) isa QuoteNode ? first(path).value : field))
        _jax_names_store!(w, a, push!(path, _JAX_ANYWHERE), inside)
    end
end

# `add!(t) = push!(v, t)` writes into `v`, which it has from around it. What the body does
# with `v` is done where it is called: `add!(a)` is `let t = a; push!(v, t); end`.
function _jax_names_local_body!(w, call, definitions, arguments)
    _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), arguments) && return
    for (signature, body) in definitions
        names = Any[Meta.isexpr(a, :(::), 2) ? a.args[1] : a for a in signature]
        length(names) == length(arguments) && _all_of(n -> n isa Symbol, names) || continue
        hidden(n) = get(w.unnamed, n, false) === true
        around = Set{Symbol}(n for n in _jax_symbols_read!(Symbol[], body, Set{Symbol}(names)) if n in w.known || hidden(n))
        # `around` changes with what is known, and the source does not.
        writes = get!(w.returned, (objectid(body), around, :writes_around)) do
            (body, !isempty(around) && !isempty(_jax_written_names(body, around, w.callee, w.memo, w.writers)))
        end
        walking = (objectid(body), :walked)
        last(writes) && !get(w.returned, walking, false) || continue
        # Another variable has the name here: the body has it respelled, and no statement of the source.
        for n in sort!(collect(around))
            hidden(n) && _jax_error("the local function `", call.args[1], "` writes into an array around it, and its `",
                                    first(split(string(n), " outside of scope ")), "` is another variable where it is called: ",
                                    "give one of them another name")
        end
        # One object for each call: its statements are the sites of the stores.
        _, block = get!(w.returned, (objectid(call), objectid(body), :body_of_call)) do
            (call, Expr(:let, Expr(:block, Any[Expr(:(=), n, a) for (n, a) in _zip(names, arguments)]...), body))
        end
        w.returned[walking] = true
        site = w.site
        try
            _jax_names_statement!(w, block, false)
        finally
            w.site = site
            w.returned[walking] = false
        end
    end
end

# The steps to the entries of argument `k` that `f` may give other values (`nothing`
# for any), and whether every such store needs an entry that can share memory.
Base.@nospecializeinfer _jax_stored_at(returned, @nospecialize(f), k, memo) = _jax_fact!(returned, f, :stored_at, k) do @nospecialize(f)
    found = Set{Any}()
    for (names, stored, vararg) in _jax_stores_made(returned, f, memo)
        k <= length(names) - vararg ? union!(found, stored[names[k]]) : vararg && push!(found, (nothing, false))
    end
    steps = _unique(Any[at === nothing ? nothing : Any[_jax_step_outside(step) for step in at] for (at, _) in found])
    # `w[1] = a; w[2] = b; ...`: many places are any.
    length(steps) > 8 && (steps = _unique(Any[at === nothing ? nothing :
        Any[step isa Vector ? Any[_JAX_STORED_ENTRY for _ in step] : step for step in at] for at in steps]))
    # Read here and not by `_all_of`: this function reaches itself through `_jax_stores_made`,
    # and inference then knows a set it passes on as a `Set` alone, whose `iterate`
    # DataStructures extends.
    shares = !isempty(found)
    for (_, entry) in found
        shares &= entry::Bool
    end
    _jax_replacing_first(steps), shares
end
# `z = x[at]; z[1] = v` writes into `x` only if `z` shares an entry of `x`.
# Keep that link for the caller's type check, as for a store into a field.
function _jax_call_stores!(w, a, (steps, entry))
    inside = Tuple{_JaxLink,Bool}[]
    entry && push!(inside, (_JaxLink(_JAX_NEW_NAME, a, :entry, Any[_JAX_SOME_ENTRY], nothing, a, true), true))
    _each(at -> _jax_names_store!(w, a, at, inside; certain = false), steps)
end
# Where a function replaces an array and also stores into the one there, a name read from it
# before may lack the one store or the other. What replaces comes first, so that the name's
# link is not certain when the other store is followed.
function _jax_replacing_first(steps)
    unknown(at) = at === nothing || last(at) === _JAX_ANYWHERE
    isempty(steps) ? Any[nothing] : sort!(_unique(steps); by = at -> (unknown(at), at === nothing ? 0 : length(at), string(at)))
end
# For each recorded source of `f` its arguments, and what it stores into each.
Base.@nospecializeinfer function _jax_stores_made(returned, @nospecialize(f), memo)
    returned = _jax_function_facts(returned)
    haskey(returned, _jax_fact(f, :stores_made)) && return returned[_jax_fact(f, :stores_made)]
    sources = _jax_recorded_sources(f)
    # A call of itself may store anywhere.
    returned[_jax_fact(f, :stores_made)] = Any[(names, Dict{Symbol,Set{Any}}(n => Set{Any}(((nothing, false),)) for n in names), vararg)
                                      for (names, _, _, vararg, _) in sources]
    returned[_jax_fact(f, :stores_made)] = _vector(Any, sources) do (names, body, mod, vararg, captures)
        reached = Dict{Symbol,Set{Any}}(n => Set{Any}() for n in names)
        _jax_complete_writes(body, names, _jax_source_callee(mod, captures); live = names, memo, returned, reached)
        # After `if c; b = copy(b); end` a store into `b` is one into the caller's array, or not.
        statements = Meta.isexpr(body, :block) ? body.args : Any[body]
        _each(n -> _any_of(s -> !Meta.isexpr(s, :(=), 2) && _jax_rebinds(s, n), statements) && push!(reached[n::Symbol], (nothing, false)), names)
        (names, reached, vararg)
    end
end
# A step of a store in a function as its caller may read it: the names in it are the function's.
_jax_step_outside(step) = step isa Vector ? Any[i === :(:) || first(_jax_written_range(i)) !== nothing ? i : _JAX_STORED_ENTRY for i in step] : step
# The same for the argument `a`, the `k`th, that a call gives a named function on to:
# `apply!(g!, a)` with `apply!(g!, u) = g!(u)`. `on` is what that function takes (`_jax_given_here`).
function _jax_stored_given(w, on, arguments, by, k, a)
    g = on === nothing ? nothing : w.callee(arguments[only(by)])
    g isa Function && _jax_has_source(w.returned, g) || return Any[nothing], false
    found, entry = Any[], true
    for all in on, (i, places) in enumerate(all), (j, part) in places
        j == k || continue
        # It takes an entry of `a`, or a view.
        part === a || return Any[nothing], false
        _jax_may_write(g, i, w.memo; perhaps = true, w.returned) || continue
        steps, inside = _jax_stored_at(w.returned, g, i, w.memo)
        union!(found, steps)
        entry &= inside
    end
    _jax_replacing_first(found), !isempty(found) && entry
end

# The stores that a call makes through function values: the local function that it
# calls, and those that it is given, which may be called with any of its other
# arguments. The translation of a function that has no name hands no array back.
Base.@nospecializeinfer function _jax_names_function_stores!(w, call, head, @nospecialize(f), arguments, closure)
    closure === nothing && _jax_calls_none(f, arguments) && return
    unseen, found, by = Any[], Set{Symbol}(), Int[]
    for (k, a) in enumerate(arguments)
        a === closure && continue
        before, shown = length(unseen), Set{Symbol}()
        # Of a record, a named function may call what it reads: `o.f` of `run(o, u)`.
        fields = a isa Symbol && a in w.hidden && !haskey(w.writers, a) && _jax_has_source(w.returned, f) &&
            !_any_of(b -> Meta.isexpr(b, (:kw, :parameters, :...)), arguments) ? _jax_named_fields(w.returned, f, k) : nothing
        fields === nothing ? _jax_given_functions!(shown, unseen, w, a) :
            append!(unseen, Any[Expr(:., a, QuoteNode(field)) for field in fields])
        length(unseen) > before || !isempty(shown) ? push!(by, k) : nothing
        union!(found, shown)
    end
    path = _jax_hidden_path(w, head) ? head : nothing
    named = f !== nothing && !(f isa _JaxLambda) && _jax_has_source(w.returned, f)
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
    own = _jax_head_writes(w, head)
    if isempty(found) && isempty(unseen) && path === nothing
        for k in own
            k <= length(positional) || continue
            # `w = o.q; w .+= 1` leaves the other fields of `o` as they are.
            fields = positional[k] isa Symbol && length(positional) == length(arguments) ?
                _jax_local_written_fields(w, _jax_local_definitions(w, head), k) : nothing
            fields === nothing ? _jax_names_lost_store!(w, positional[k], k, false) :
                _each(field -> _jax_names_lost_store!(w, Expr(:., positional[k], QuoteNode(field)), k, false), fields)
        end
        named && _jax_makes_writers(w.returned, f, w.memo) && _jax_check_entries!(w, call, f, arguments, nothing)
        return
    end
    # What a named function that `f` is given wrote, the translation of `f` hands back.
    kept = !isempty(own) || :shown in found || :lent in found || :named in found && !named && path === nothing
    arrays = Any[positional; _vector(last, Any, _jax_given_keywords(arguments))]
    given = Tuple{Int,Any}[(k, a) for (k, a) in enumerate(arrays) if !_jax_function_name(w, a) || _jax_hidden_path(w, a) && !(a isa Symbol)]
    # `h(f, g) = f(g(1))`: another function may return what it reads around it.
    around(a) = Symbol[l.part for l in w.state.links if l.whole === a && l.kind === :captured]
    # Where `f` gives them on to one function, those that this one takes, and writes.
    functions_given = Int[k for (k, a) in enumerate(arrays) if _jax_function_name(w, a)]
    # What it puts into a list is seen for one that the source shows (`_jax_given_on`).
    on = length(by) == 1 && named && path === nothing && isempty(own) && closure === nothing ?
        _jax_given_here(w, f, only(by), arguments, !(:shown in found)) : nothing
    taken = Any[_vector(last, Any, given)]
    if on === nothing && length(functions_given) > 1
        for k in functions_given
            arrays[k] isa Symbol || continue
            for n in around(arrays[k])
                push!(given, (k, n))
            end
        end
        given = _unique(given)
    elseif on !== nothing
        g = arguments[only(by)]
        writes = g isa Symbol && haskey(w.writers, g) ? w.writers[g] :
            Meta.isexpr(g, (:->, :function), 2) ? _jax_literal_writes(w, g) : nothing
        taken = Any[_jax_second_parts(all) for all in on]
        parts = Tuple{Int,Any}[]
        for all in on, (i, places) in enumerate(all)
            (writes === nothing || i in writes) && append!(parts, places)
        end
        given = _unique(parts)
    end
    may = kept || isempty(unseen) && path === nothing ? nothing :
        _JaxUnseen(path, :named in found ? Any[unseen; _JAX_NAMED_WRITER] : unseen, named)
    if kept || may !== nothing
        roots = Any[_jax_path_root(a) for a in (path === nothing ? unseen : Any[path; unseen])]
        lent = isempty(own) && !(:shown in found) && _all_of(r -> _symbol_in(r, w.holders), roots)
        # `o.f(o.p)`: the types tell which field is a function, and which is an array.
        into(a) = a isa Symbol || !_jax_hidden_path(w, a) ? may :
            may === nothing ? _JaxUnseen(nothing, Any[a, _JAX_SHOWN_WRITER], named, a) : _JaxUnseen(may.head, may.given, may.named, a)
        _each(((k, a),) -> _jax_names_lost_store!(w, a, k, lent, into(a)), given)
    else
        for k in _unique(_vector(first, Int, given))
            a = arrays[k]
            a isa Symbol && a in w.known || continue
            push!(w.called, (w.site, a))
            _jax_call_stores!(w, a, _jax_stored_given(w, on, arguments, by, k, a))
        end
    end
    functions = Any[a for a in Any[head; arguments] if a !== closure && (_jax_function_name(w, a) || _jax_hidden_path(w, a))]
    _each(arrays -> _jax_names_share_unseen!(w, call, arrays, may, isempty(given) ? Any[] : functions), taken)
    named && _jax_check_entries!(w, call, f, arguments, may)
end
# What a value may share memory with, from the source alone. The links say where the
# pass knows that two names share an array. Leaving a store out takes the opposite, that
# two values share nothing, and a value shares memory only with what it is made from.
struct _JaxSourceValues
    callee::Any
    parameters::Vector{Symbol}
    # The source, where the parameters of each function written in place have names of
    # their own, and what those are for the function's body as it was.
    source::Any
    renamed::IdDict{Any,Vector{Pair{Symbol,Symbol}}}
    # What the source gives each name, and what it puts into the array or list of it.
    values::Dict{Symbol,Vector{Any}}
    stored::Dict{Symbol,Vector{Any}}
    # What it puts into an entry, `r[1][2] = a`, which stays the entry it is.
    inner::Dict{Symbol,Vector{Any}}
    # The parameters of the functions that it writes in place.
    bound::Set{Symbol}
    # Names of which nothing is known here: keywords, and arguments left out.
    unknown::Vector{Symbol}
    # The names that may hold functions.
    functions::Set{Symbol}
    # The function whose calls are asked for (`_jax_given_on`): what it writes is not here.
    passing::Union{Nothing,Symbol}
    returned::_AnyTable
    memo::Dict{Tuple{Any,Int},Bool}
    own::Dict{Symbol,Int}
    # The names whose levels are being found.
    open::Vector{Symbol}
    applied::_AnyTable
    # How far the entries of each parameter are arrays of their own (`_jax_own_entries`).
    level::Int
end
# What a value is of the array or list that a name names: itself, or what `steps` lead
# to in it, each a position, a field, or `nothing` where that is not known. `deeper`: or
# anything inside that. `kind` 0 is that part, 1 a copy, whose entries are the same, and
# 2 another array or function that holds it.
struct _JaxPart
    steps::Tuple
    deeper::Bool
    kind::Int
end
const _JAX_WHOLE = _JaxPart((), false, 0)
const _JAX_ANY_PART = _JaxPart((), true, 0)
const _JAX_HELD = _JaxPart((), false, 2)
_jax_copied(p::_JaxPart) = _JaxPart(p.steps, p.deeper, max(p.kind, 1))
# What a list has in it, where `p` is asked of the list, and the other way.
_jax_item_part(p::_JaxPart) = isempty(p.steps) ? _JaxPart((), p.deeper, p.deeper && p.kind == 0 ? 0 : 2) :
    _JaxPart(Base.tail(p.steps), p.deeper, p.kind)
_jax_entry_part(p::_JaxPart, step = nothing) = length(p.steps) < 3 ? _JaxPart((step, p.steps...), p.deeper, p.kind) :
    _JaxPart((step, _slice(p.steps, 1:2)...), true, p.kind)
# Where the positions in the value are others than those in what it is made from.
_jax_moved_part(p::_JaxPart) = isempty(p.steps) ? p : _JaxPart((nothing, Base.tail(p.steps)...), p.deeper, p.kind)

function _jax_source_values(callee, parameters, body, returned, memo; unknown = (), functions = (), passing = nothing)
    renamed = IdDict{Any,Vector{Pair{Symbol,Symbol}}}()
    source = _jax_own_parameters!(renamed, body)
    puts() = Dict{Symbol,Vector{Any}}()
    s = _JaxSourceValues(callee, Symbol[parameters...], source, renamed, puts(), puts(), puts(), Set{Symbol}(), Symbol[unknown...],
                         Set{Symbol}(functions), passing, returned, memo, Dict{Symbol,Int}(), Symbol[], _AnyTable(), 3)
    _jax_note_values!(s, source)
    # `q = r; q[1] = a` puts `a` into `r` too.
    alone = _JaxSourceValues(callee, s.parameters, source, renamed, s.values, puts(), puts(), s.bound, s.unknown, s.functions,
                             passing, returned, memo, Dict{Symbol,Int}(), Symbol[], _AnyTable(), 3)
    others = Any[]
    for into in (s.stored, s.inner), (n, list) in into
        found = Set{Tuple{Symbol,_JaxPart}}()
        if _jax_reached!(found, alone, n) && !_any_of(((m, _),) -> m in s.bound && m !== n, found) && !(n in s.bound)
            for (m, part) in found
                m === n && continue
                # A copy, or a list that holds the array, takes no store into the array itself. What `n` is an entry of, or
                # what it has in it, takes this one further inside or further out.
                part.kind != 0 && into === s.stored || push!(others, (into === s.stored && part == _JAX_WHOLE ? into : s.inner, m, list))
                into === s.inner && part != _JAX_WHOLE && part.kind != 1 && push!(others, (s.stored, m, list))
            end
        else
            _each(m -> m === n || push!(others, (into, m, list)), _unique(Symbol[collect(keys(s.values)); s.parameters]))
        end
    end
    _each(((into, m, list),) -> append!(get!(() -> Any[], into, m), list), Any[(into, m, copy(list)) for (into, m, list) in others])
    s
end
# `ex` with a name of its own for each parameter of a function in it: `a` of `a -> 2a`
# is no name of an array `a` around it.
function _jax_own_parameters!(renamed, ex, count = Ref(0))
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    args = Any[_jax_own_parameters!(renamed, a, count) for a in ex.args]
    signature = _jax_written_signature(ex)
    signature === nothing && return _all_of(((a, b),) -> a === b, _zip(args, ex.args)) ? ex : Expr(ex.head, args...)
    count[] += 1
    own = Pair{Symbol,Symbol}[n => Symbol(n, " of function ", count[]) for n in sort!(collect(_jax_binder_names!(Set{Symbol}(), signature)))]
    last(ex.args) isa Expr && (renamed[last(ex.args)] = own)
    respelled(a) = foldl((b, (n, m)) -> _jax_respelled(b, m, n), own; init = a)
    head = args[1]
    named = Meta.isexpr(head, (:call, :where, :(::))) && _jax_function_head(head) isa Symbol
    Expr(ex.head, named ? _jax_with_head(respelled(head), _jax_function_head(head)) : respelled(head), respelled(args[2]))
end
# The parameters of a function that `ex` defines, as a tuple; `nothing` for anything else.
function _jax_written_signature(ex)
    ex isa Expr && length(ex.args) == 2 || return nothing
    _symbol_in(ex.head, (:->, :function)) || ex.head === :(=) && Meta.isexpr(ex.args[1], (:call, :where)) || return nothing
    signature = _jax_signature_call(ex.args[1])
    Meta.isexpr(signature, :call) ? Expr(:tuple, signature.args[2:end]...) : signature
end
function _jax_signature_call(signature)
    while Meta.isexpr(signature, (:where, :(::))) && !isempty(signature.args) && Meta.isexpr(signature.args[1], (:call, :tuple, :where, :(::)))
        signature = signature.args[1]
    end
    signature
end
_jax_function_head(signature) = (call = _jax_signature_call(signature); Meta.isexpr(call, :call) ? call.args[1] : nothing)
_jax_with_head(signature, name) = Meta.isexpr(signature, :call) ? Expr(:call, name, signature.args[2:end]...) :
    Expr(signature.head, _jax_with_head(signature.args[1], name), signature.args[2:end]...)
_jax_known_value(s, n) = n in s.parameters || n in s.bound || haskey(s.values, n) || haskey(s.stored, n) || haskey(s.inner, n)
# The dictionary for what a store into `target` puts there.
function _jax_put_where(s, target, dotted = false)
    target isa Symbol && return s.stored
    # `fill!(st.p, a)` puts `a` into the list that `st` has.
    dotted && Meta.isexpr(target, (:., :call)) && return s.inner
    Meta.isexpr(target, :ref) && target.args[1] isa Symbol || return Meta.isexpr(target, :ref) && !Meta.isexpr(target.args[1], :call) ? s.inner : s.stored
    dotted && !_any_of(_jax_written_slice, target.args[2:end]) ? s.inner : s.stored
end
# The function that a call's head names, `nothing` for one that the source makes or is given.
_jax_known_head(s, head) = head isa Symbol && (_jax_known_value(s, head) || head in s.unknown) ? nothing : s.callee(head)
_jax_entry_of(ex) = Expr(:ref, ex, _JAX_SOME_ENTRY)
_jax_put_value!(values, n, v) = (push!(get!(() -> Any[], values, n::Symbol), v); nothing)
# `ex` of `@views ex`, with each view written out.
function _jax_viewed(s, ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    if ex.head === :macrocall
        _jax_macro_name(ex) === Symbol("@view") && return ex
        return Expr(:macrocall, ex.args[1:2]..., Any[_jax_viewed(s, a) for a in ex.args[3:end]]...)
    end
    stores = length(ex.args) == 2 && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex))
    args = Any[stores && k == 1 ? a : _jax_viewed(s, a) for (k, a) in enumerate(ex.args)]
    ex.head === :ref && !_all_of(i -> i isa Int, args[2:end]) && !_jax_listed_type(s, args[1]) &&
        return Expr(:macrocall, Symbol("@view"), nothing, Expr(:ref, args...))
    Expr(ex.head, args...)
end
# Whether `T[a, b]` is a list with entries of the type `T`.
_jax_listed_type(s, T) = Meta.isexpr(T, :curly) || (T isa Symbol || T isa GlobalRef) && _jax_known_head(s, T) isa Type
_jax_views_macro(ex) = _jax_macro_name(ex) === Symbol("@views")
function _jax_note_values!(s, ex)
    ex isa Expr || return
    ex.head in (:quote, :inert) && return
    head = ex.head
    signature = _jax_written_signature(ex)
    if head === :macrocall && _jax_views_macro(ex)
        return _jax_note_values!(s, _jax_viewed(s, ex.args[end]))
    elseif head === :for || head === :generator
        list, body = head === :for ? (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1], ex.args[2]) :
            (ex.args[2:end], ex.args[1])
        _each(i -> _jax_note_iteration!(s, i), list)
        return _jax_note_values!(s, body)
    elseif signature !== nothing
        name = _jax_function_head(ex.args[1])
        name isa Symbol && _jax_put_value!(s.values, name, Expr(:->, signature, ex.args[end]))
        _jax_binder_names!(s.bound, signature)
        _jax_note_defaults!(s, signature)
        return _jax_note_values!(s, ex.args[end])
    elseif head === :block
        return _jax_note_block!(s, ex.args)
    elseif (head === :(=) || haskey(_JAX_UPDATING, head)) && length(ex.args) == 2
        # `a += b` makes a new array.
        _jax_note_target!(s, ex.args[1], head === :(=) ? ex.args[2] : 0)
    elseif _jax_dotted_store(ex)
        root = _jax_stored_root(s, ex.args[1])
        if root !== nothing && head === Symbol(".=")
            into = _jax_put_where(s, ex.args[1], true)
            _jax_put_value!(into, root, _jax_entry_of(ex.args[2]))
            # `r .= (a,)` puts one array at every place.
            _jax_dotted_call(ex.args[2]) || into !== s.stored || _jax_put_value!(into, root, _jax_entry_of(root))
        end
    elseif head === :call || head === :do && Meta.isexpr(ex.args[1], :call)
        call = head === :do ? Expr(:call, ex.args[1].args[1], ex.args[2], ex.args[1].args[2:end]...) : ex
        _jax_note_call!(s, call)
        made = _jax_elements_taken(s, call)
        if made !== nothing
            # The function takes the entries of the others.
            f, lists = made
            _each(((n, a),) -> _jax_note_target!(s, n, _jax_some_element(s.callee, a)), _zip(_jax_parameters(f.args[1]), lists))
            _jax_note_values!(s, f.args[2])
            return _each(a -> _jax_note_values!(s, a), lists)
        end
    end
    _each(a -> _jax_note_values!(s, a), _jax_tuple_items(ex))
end
# `f` and `lists` of `map(f, lists...)`, where `f` is written there.
function _jax_elements_taken(s, call)
    g, given = _jax_known_head(s, call.args[1]), call.args[2:end]
    _any_of(h -> h === g, (map, foreach, any, all, count)) && length(given) >= 2 && Meta.isexpr(given[1], (:->, :function), 2) || return nothing
    names, lists = _jax_parameters(given[1].args[1]), given[2:end]
    length(names) == length(lists) && _all_of(n -> n isa Symbol || Meta.isexpr(n, :tuple), names) &&
        !_any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), lists) || return nothing
    given[1], lists
end
# `b = 2 .* x; r[k] = b` is `r[k] = 2 .* x` where `b` is read nowhere else.
function _jax_note_block!(s, statements)
    made = Dict{Symbol,Any}()
    for ex in statements
        if Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :ref) && _symbol_haskey(made, ex.args[2]) &&
                _jax_read_count(s.source, ex.args[2]) == 1 && length(_jax_values_given(s, ex.args[2])) == 1
            _each(a -> _jax_note_values!(s, a), ex.args[1].args)
            _jax_note_target!(s, ex.args[1], made[ex.args[2]::Symbol])
            continue
        end
        Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol && ex.args[2] isa Expr && (made[ex.args[1]::Symbol] = ex.args[2])
        _jax_note_values!(s, ex)
    end
end
_jax_values_given(s, n) = get(() -> Any[], get!(() -> _jax_named_values!(Dict{Symbol,Vector{Any}}(), s.source), s.applied, :given), n)
# How often `ex` reads `n`, other than to add to its entries.
function _jax_read_count(ex, n)
    ex === n && return 1
    ex isa Expr || return 0
    ex.head in (:quote, :inert) && return 0
    skipped = length(ex.args) == 2 && ex.args[1] === n &&
        (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex) && ex.head !== Symbol(".="))
    sum(a -> _jax_read_count(a, n), skipped ? ex.args[2:2] : ex.args; init = 0)
end
function _jax_note_iteration!(s, i)
    if Meta.isexpr(i, :filter)
        _jax_note_values!(s, i.args[1])
        return _each(j -> _jax_note_iteration!(s, j), i.args[2:end])
    end
    Meta.isexpr(i, :(=), 2) || return
    _jax_note_target!(s, i.args[1], _jax_some_element(s.callee, i.args[2]))
    _jax_note_values!(s, i.args[2])
end
function _jax_note_defaults!(s, signature)
    signature isa Expr || return
    Meta.isexpr(signature, (:kw, :(=)), 2) && return _jax_note_target!(s, signature.args[1], signature.args[2])
    signature.head in (:tuple, :parameters) && _each(a -> _jax_note_defaults!(s, a), signature.args)
    nothing
end
function _jax_note_target!(s, target, value)
    while Meta.isexpr(target, (:(::), :...))
        target = target.args[1]
    end
    if target isa Symbol || Meta.isexpr(target, :tuple)
        _each(((n, v),) -> _jax_put_value!(s.values, n, v), _jax_target_values!(Pair{Symbol,Any}[], target, value))
        target isa Symbol || _each(_jax_target_parts(target)) do t
            Meta.isexpr(t, :...) ? _jax_note_target!(s, t.args[1], value) :
            Meta.isexpr(t, (:ref, :.)) ? _jax_note_target!(s, t, value) : nothing
        end
    else
        root = _jax_stored_root(s, target)
        # `r[1:2] = p` puts the entries of `p` there.
        several = Meta.isexpr(target, :ref) && !_all_of(i -> _jax_one_position(s, i), target.args[2:end])
        whole = Meta.isexpr(target, :ref) && _any_of(_jax_written_slice, target.args[2:end])
        root === nothing || value isa Number || whole || _jax_put_value!(_jax_put_where(s, target), root, value)
        root === nothing || value isa Number || !several || _jax_put_value!(_jax_put_where(s, target), root, Expr(:..., value))
    end
    nothing
end
# Whether the index `i` is that of one entry: a number, or one that is made from those.
function _jax_one_position(s, i, depth = 0)
    (i isa Integer || _symbol_in(i, (_JAX_SOME_ENTRY, :end, :begin))) && return true
    depth > 4 && return false
    i isa Symbol && return !(i in s.parameters) && !(i in s.bound) && !haskey(s.stored, i) && !haskey(s.inner, i) && haskey(s.values, i) &&
        _all_of(v -> _jax_one_position(s, v, depth + 1), s.values[i])
    Meta.isexpr(i, :call) || return false
    f = _jax_known_head(s, i.args[1])
    _any_of(g -> g === f, (length, firstindex, lastindex)) ||
        _any_of(g -> g === f, (+, -, *, div, rem, mod, min, max)) && _all_of(a -> _jax_one_position(s, a, depth + 1), i.args[2:end])
end
# The name whose array or list a store into `target` changes.
function _jax_stored_root(s, target)
    while target isa Expr
        k = target.head in (:ref, :., Symbol("'"), :(::)) ? 1 : target.head === :macrocall ? length(target.args) :
            target.head === :call && length(target.args) >= 2 ? 2 : return nothing
        target = target.args[k]
    end
    target isa Symbol && _jax_known_value(s, target) || target isa Symbol && !(s.callee(target) isa Union{Function,Type}) ? target : nothing
end
# What a call may put into the lists that it is given.
function _jax_note_call!(s, ex)
    head = ex.args[1]
    head isa Symbol && (head === s.passing || _jax_dotted_operator(head)) && return
    arguments = Any[Meta.isexpr(a, :...) ? a.args[1] : a for a in _jax_flat_arguments(ex)]
    s.passing === nothing || !_any_of(a -> a === s.passing, arguments) || return
    f = _jax_known_head(s, head)
    f isa Type && return
    functions = Any[a for a in arguments if _jax_may_be_function(s, a)]
    given = f === nothing || _jax_has_source(s.returned, f) && _jax_calls_given(s.returned, f)
    through = given && _any_of(a -> _jax_puts_entries(s, a), functions)
    f === nothing || _jax_may_put(s.returned, f) || through ||
        !_jax_has_source(s.returned, f) && _any_of(a -> _jax_puts_entries(s, a), functions) || return
    if f === nothing && head isa Symbol && haskey(s.values, head) && isempty(functions)
        _any_of(v -> _jax_puts_entries(s, v), s.values[head]) || return
    end
    copies = _any_of(g -> g === f, (copyto!, copy!, map!, append!, prepend!))
    # What it puts there itself, where its source shows new arrays only.
    new = f === nothing || through || _any_of(a -> Meta.isexpr(a, (:kw, :parameters, :...)), ex.args) ? Int[] : _jax_puts_new(s.returned, f, length(arguments), s.memo)
    for (k, a) in enumerate(arguments)
        k in new && continue
        root = _jax_may_be_function(s, a) && !(a isa Symbol) ? nothing : _jax_stored_root(s, a)
        root === nothing && continue
        for (j, b) in enumerate(arguments)
            j == k && !copies || b isa Number || _jax_put_value!(_jax_put_where(s, a, true), root, copies ? _jax_entry_of(b) : b)
        end
        # `fill!(r, b)` puts one array at every place, and so may a function with a source.
        (f === fill! && !(last(arguments) isa Number) || f !== nothing && _jax_has_source(s.returned, f)) &&
            _jax_put_value!(_jax_put_where(s, a, true), root, _jax_entry_of(root))
    end
end
# The positions of the arguments into which `f` puts nothing but numbers and new arrays,
# each once.
Base.@nospecializeinfer _jax_puts_new(returned, @nospecialize(f), count, memo) = _jax_fact!(returned, f, :puts_new, count) do @nospecialize(f)
    returned[_jax_fact(f, :puts_new, count)] = Int[]
    _jax_has_source(returned, f) || return Int[]
    new = collect(1:count)
    for (names, s) in _jax_sources_of(returned, f, memo)
        s === nothing && return Int[]
        length(names) == count || continue
        filter!(new) do k
            _any_of(values -> haskey(values, names[k]), (s.values, s.inner)) && return false
            _all_of(v -> _jax_new_put(s, v), get(s.stored, names[k], Any[]))
        end
    end
    new
end
# Whether what a store puts into a list is a new array, or the entries of a list with
# entries of their own, `r[1:2] = [copy(a), 2 .* a]`.
_jax_new_put(s, v) = Meta.isexpr(v, :...) ? _jax_own_entries(s, v.args[1]) >= 2 && _jax_fresh_value(s, _jax_entry_of(v.args[1])) :
    _jax_fresh_value(s, v)
# The sources of `f` with what each says of its values: `(names, values)`, where
# `values` is `nothing` while those are being made.
Base.@nospecializeinfer function _jax_sources_of(returned, @nospecialize(f), memo)
    returned = _jax_function_facts(returned)
    key = _jax_fact(f, :source_values)
    haskey(returned, key) && return returned[key]
    records = _jax_recorded_sources(f)
    returned[key] = Any[(first(r), nothing) for r in records]
    returned[key] = Any[(names, vararg ? nothing : _jax_source_values(_jax_source_callee(mod, captures), names, body, returned, memo; unknown, functions = names))
                        for (names, body, mod, vararg, captures, unknown) in records]
end
_jax_flat_arguments(ex) = Any[v for a in ex.args[2:end] for v in
    (Meta.isexpr(a, :parameters) ? Any[Meta.isexpr(p, :kw, 2) ? p.args[2] : p for p in a.args] :
     Meta.isexpr(a, :kw, 2) ? a.args[2:2] : Any[a])]
_jax_dotted_operator(head::Symbol) = (name = String(head); length(name) > 1 && first(name) == '.' && name != "..")
_jax_undotted(head::Symbol) = Symbol(String(head)[nextind(String(head), 1):end])
_jax_may_be_function(s, a) = Meta.isexpr(a, (:->, :function)) || a isa Symbol &&
    (a in s.functions || _any_of(v -> Meta.isexpr(v, (:->, :function)), get(s.values, a, ())) ||
     !_jax_known_value(s, a) && s.callee(a) isa Function) || a isa Union{GlobalRef,QuoteNode} && s.callee(a) isa Function ||
    a isa Expr && _any_of(n -> _jax_reads_name(a, n), s.functions)
_jax_is_function(s, a) = Meta.isexpr(a, (:->, :function)) || a isa Union{GlobalRef,QuoteNode} && s.callee(a) isa Function ||
    a isa Symbol && !_jax_known_value(s, a) && !(a in s.unknown) && s.callee(a) isa Function
# Whether the function `a` may put arrays into a list that it is given: `w[1] = v`, `push!(w, v)`.
function _jax_puts_entries(s, a)
    Meta.isexpr(a, (:->, :function), 2) && return _jax_put_entries(s.returned, a.args[2], head -> _jax_known_head(s, head))
    values = a isa Symbol && !(a in s.parameters) && !(a in s.bound) ? get(s.values, a, nothing) : nothing
    values === nothing || return _any_of(v -> v === a || _jax_puts_entries(s, v), values)
    f = a isa Union{Symbol,GlobalRef,QuoteNode} ? _jax_known_head(s, a) : nothing
    f isa Function ? _jax_may_put(s.returned, f) : true
end
Base.@nospecializeinfer _jax_may_put(returned, @nospecialize(f)) = _jax_fact!(returned, f, :may_put) do @nospecialize(f)
    returned[_jax_fact(f, :may_put)] = false
    # A kernel's operation is a callable without a name, and writes into no argument.
    _jax_has_source(returned, f) || return f isa Function && endswith(String(_nameof(f)), "!")
    # What the functions that it is given put there is for its callers to see.
    _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        _jax_put_entries(returned, body, _jax_source_callee(mod, captures), _jax_shown_functions!(Set{Symbol}(names), body))
    end
end
function _jax_put_entries(returned, ex, callee, own = ())
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    ex.head === :(=) && Meta.isexpr(ex.args[1], (:ref, :.)) && !(ex.args[2] isa Number) && return true
    ex.head === Symbol(".=") && !(ex.args[2] isa Number) && return true
    if ex.head === :call && !(ex.args[1] isa Symbol && _jax_dotted_operator(ex.args[1]))
        f = _symbol_in(ex.args[1], own) ? identity : callee(ex.args[1])
        (f === nothing || f isa Function && _jax_may_put(returned, f)) && return true
    end
    _any_of(a -> _jax_put_entries(returned, a, callee, own), _jax_tuple_items(ex))
end
# Whether `f` calls a function that its own source does not name.
Base.@nospecializeinfer _jax_calls_given(returned, @nospecialize(f)) = _jax_fact!(returned, f, :calls_given) do @nospecialize(f)
    _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        _jax_calls_unnamed(body, _jax_source_callee(mod, captures))
    end
end
# The positions of the arguments that `f` calls, or gives to a function that calls them.
Base.@nospecializeinfer function _jax_called_positions(returned, @nospecialize(f))
    _any_of(g -> g === f, _JAX_CALLING_FIRST) && return [1]
    _jax_has_source(returned, f) || return Int[]
    haskey(returned, _jax_fact(f, :called)) && return returned[_jax_fact(f, :called)]
    returned[_jax_fact(f, :called)] = Int[]
    found = Int[]
    for (names, body, mod, _, captures) in _jax_recorded_sources(f)
        callee = _jax_source_callee(mod, captures)
        append!(found, findall(n -> _jax_calls_name(returned, body, n, callee), names))
    end
    returned[_jax_fact(f, :called)] = _unique(found)
end
function _jax_calls_name(returned, ex, n, callee)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    if ex.head === :call
        _jax_path_root(ex.args[1]) === n && return true
        positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
        _any_of(a -> a === n, positional) && _any_of(k -> k <= length(positional) && positional[k] === n,
                                                     _jax_called_positions(returned, callee(ex.args[1]))) && return true
    end
    _any_of(a -> _jax_calls_name(returned, a, n, callee), _jax_tuple_items(ex))
end
# Functions of Julia that call their first argument, where it is a function.
const _JAX_CALLING_FIRST = (map, foreach, sum, prod, maximum, minimum, extrema, any, all, count, filter, filter!, mapreduce,
                            mapfoldl, mapfoldr, reduce, foldl, foldr, findall, findfirst, findlast, findmax, findmin,
                            argmax, argmin, accumulate, broadcast, ntuple)
function _jax_calls_unnamed(ex, callee)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    ex.head === :call && !(ex.args[1] isa Symbol && _jax_dotted_operator(ex.args[1])) && callee(ex.args[1]) === nothing && return true
    ex.head === :call && _any_of(a -> Meta.isexpr(a, (:->, :function)), ex.args) && return true
    _any_of(a -> _jax_calls_unnamed(a, callee), _jax_tuple_items(ex))
end

# Functions whose result is a number, or an array that shares memory with nothing.
# `+(a)` of a view and `*(a)` are `a` itself, and `argmax(f, r)` is an entry of `r`.
const _JAX_NEW_VALUES = (_JAX_SHAPE_READERS..., +, -, *, /, \, ^, %, ÷, div, rem, mod, zeros, ones, trues, falses, :,
    range, LinRange, ==, !=, <, <=, >, >=, !, ===, !==, isless, isequal, exp, exp2, exp10, expm1, log, log2, log10, log1p, sqrt,
    cbrt, abs, abs2, sign, floor, ceil, round, trunc, inv, hypot, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
    any, all, count, argmax, argmin, findfirst, isnan, isfinite, isinf, iseven, isodd)
Base.@nospecializeinfer _jax_new_value(@nospecialize(f), count) = f isa Type ? f <: Number : _any_of(g -> g === f, _JAX_NEW_VALUES) &&
    !(count == 1 && _any_of(g -> g === f, (+, *)) || count > 1 && _any_of(g -> g === f, (argmax, argmin)))
# Functions whose result is a new array or list with entries of the arguments.
const _JAX_COPIES = (copy, deepcopy, collect, vcat, hcat, reverse, repeat, filter, sort, unique, cumsum, cumprod, permutedims,
    circshift, merge)
Base.@nospecializeinfer _jax_copies(@nospecialize(f)) = f isa Type ? f <: Union{Array,Tuple} : _any_of(g -> g === f, _JAX_COPIES)
# Functions whose result has the entries of the first argument at other places.
Base.@nospecializeinfer _jax_reshapes(@nospecialize(f)) = _any_of(g -> g === f, (vec, reshape, transpose, adjoint))
const _JAX_KNOWN_NAMES = (:end, :begin, :nothing, :undef, :missing, :pi, :π, :NaN, :Inf, :(:), _JAX_SOME_ENTRY)
# Adds the names that the value of `ex` may share memory with to `found`, each with what
# the value is of it, where `part` is asked of the value. `false` where the source does
# not tell.
function _jax_reached!(found, s, ex, part::_JaxPart = _JAX_WHOLE)
    again(a, to = part) = _jax_reached!(found, s, a, to)
    if ex isa Symbol
        ex in s.unknown && return false
        if !_jax_known_value(s, ex)
            ex in _JAX_KNOWN_NAMES && return true
            return s.callee(ex) isa Union{Function,Type,Number,Module}
        end
        (ex, part) in found && return true
        push!(found, (ex, part))
        item = _jax_item_part(part)
        return _all_of(again, get(s.values, ex, Any[])) && _all_of(a -> again(a, item), get(s.stored, ex, Any[])) &&
            _all_of(a -> again(a, part == _JAX_WHOLE ? _JAX_HELD : _JAX_ANY_PART), get(s.inner, ex, Any[]))
    end
    ex isa Union{Number,AbstractString,Char,Nothing,Function,Type,LineNumberNode} && return true
    ex isa QuoteNode && return ex.value isa Union{Symbol,Number,Function,Type}
    ex isa GlobalRef && return s.callee(ex) isa Union{Function,Type,Number,Module}
    ex isa Expr || return false
    head, args = ex.head, ex.args
    # What a list or a record holds, and what the value has the entries of.
    held(a) = again(a, _jax_item_part(part))
    entries(a) = !isempty(part.steps) ? again(a, _jax_moved_part(part)) :
        again(a, part.kind == 2 ? _JaxPart((nothing,), true, 2) : _JaxPart((), false, 1)) &&
        (!part.deeper || part.kind == 2 || again(a, _JaxPart((nothing,), true, part.kind)))
    # One of them, or anything inside: a function that is not known here.
    something_of(a) = again(a, _JaxPart((), true, part.kind == 0 ? 0 : 2))
    if head in (:quote, :inert, :for, :while, :return, :break, :continue, :string, :comparison) || isempty(args)
        return true
    elseif head in (:->, :function)
        # What it reads around it. Its own arguments are those of its calls.
        own = _jax_binder_names!(Set{Symbol}(), args[1])
        return _all_of(n -> n in own || held(n), sort!(collect(_jax_read_symbols!(Set{Symbol}(), args[end]))))
    elseif head === :(::) || _jax_dotted_store(ex)
        return again(args[1])
    elseif head === Symbol("'")
        return again(args[1], _jax_moved_part(part))
    elseif head === :(=)
        return again(args[2])
    elseif haskey(_JAX_UPDATING, head)
        return true
    elseif head === :block
        k = findlast(a -> !(a isa LineNumberNode), args)
        return k === nothing || again(args[k])
    elseif head === :let
        return again(args[2])
    elseif head in (:if, :elseif, :&&, :||)
        return _all_of(again, args[2:end])
    elseif head === :macrocall
        _jax_views_macro(ex) && return again(_jax_viewed(s, args[end]))
        _jax_macro_name(ex) === Symbol("@view") && Meta.isexpr(args[end], :ref) &&
            return again(Expr(:call, QuoteNode(view), args[end].args...))
        return _symbol_in(_jax_macro_name(ex), _JAX_TRANSPARENT_MACROS) && again(args[end])
    elseif head === :ref
        _jax_listed_type(s, args[1]) && return _all_of(held, args[2:end])
        _any_of(_jax_written_slice, args[2:end]) && return entries(args[1])
        one = _all_of(i -> _jax_one_position(s, i), args[2:end])
        step = length(args) == 2 && args[2] isa Int ? args[2] : nothing
        # `r[ix]` of an index vector has entries of `r`.
        return again(args[1], _jax_entry_part(part, step)) && (one || isempty(part.steps) || entries(args[1]))
    elseif head === :. && args[2] isa QuoteNode
        key = args[2].value
        return again(args[1], _jax_entry_part(part, key isa Union{Int,Symbol} ? key : nothing))
    elseif _jax_dotted_call(ex)
        # The function of each entry.
        f = head === :. ? args[1] : _jax_undotted(args[1])
        given = _jax_flat_arguments(Expr(:call, f, (head === :. ? args[2].args : args[2:end])...))
        _jax_new_value(_jax_known_head(s, f), length(given)) && return true
        isempty(part.steps) && _jax_known_head(s, f) !== nothing && _jax_copies(_jax_known_head(s, f)) &&
            return _all_of(entries, given)
        return held(Expr(:call, f, Any[a isa Union{Number,QuoteNode} ? a : _jax_entry_of(a) for a in given]...))
    elseif head in (:vcat, :hcat)
        return _all_of(entries, args)
    elseif head === :...
        return again(args[1], _jax_entry_part(part))
    elseif head === :tuple
        # The field that is asked for, where the record is written out.
        item = isempty(part.steps) ? nothing : _jax_written_item(ex, first(part.steps))
        return item === nothing ? _all_of(held, _jax_tuple_items(ex)) : held(something(item))
    elseif head in (:vect, :comprehension, :typed_comprehension)
        return _all_of(held, head === :typed_comprehension ? args[2:2] : args)
    elseif head === :parameters
        return _all_of(again, args)
    elseif head in (:kw, :generator)
        return again(head === :kw ? args[2] : args[1])
    elseif head === :do && Meta.isexpr(args[1], :call)
        return again(Expr(:call, args[1].args[1], args[2], args[1].args[2:end]...))
    end
    head === :call || return false
    given = _jax_flat_arguments(ex)
    f = _jax_known_head(s, args[1])
    count = _any_of(a -> Meta.isexpr(a, :...), given) ? 1 : length(given)
    f !== nothing && (_jax_new_value(f, count) || :undef in given) && return true
    if f === nothing
        applied = _jax_applied(s, args[1], given, part)
        applied === nothing || return _all_of(((a, p),) -> again(a, p), applied)
        return _jax_reached_function!(found, s, args[1]) && _all_of(something_of, given)
    elseif _jax_has_source(s.returned, f)
        results = _jax_result_parts(s.returned, f, length(args) - 1, part, s.memo)
        results === nothing || _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args) ||
            return _all_of(((j, p),) -> again(given[j], p), results)
        return _all_of(something_of, given)
    end
    is(functions...) = _any_of(g -> g === f, functions)
    isempty(given) && return true
    _jax_copies(f) && return _all_of(entries, filter(a -> !_jax_is_function(s, a), given))
    _jax_reshapes(f) && return again(given[1], _jax_moved_part(part))
    is(identity, float) && return again(given[1])
    is(something, coalesce) && return _all_of(again, given)
    is(ifelse) && return _all_of(again, given[2:end])
    is(tuple, fill) && return _all_of(held, is(fill) ? given[1:1] : given)
    is(first, last, only) && return length(given) == 1 ? again(given[1], _jax_entry_part(part)) : entries(given[1])
    if is(view, Base.maybeview)
        slices = _any_of(_jax_written_slice, given[2:end])
        return again(given[1], _jax_moved_part(part)) && (slices || again(given[1], _jax_entry_part(part)))
    end
    is(getindex) && length(given) > 1 && return again(Expr(:ref, given...))
    if is(map, ntuple) && length(given) > 1
        made = is(map) ? _jax_elements_taken(s, ex) : nothing
        made === nothing || return _all_of(held, _jax_returned_values!(Any[], made[1].args[2]))
        Meta.isexpr(given[1], (:->, :function), 2) && is(ntuple) &&
            return _all_of(held, _jax_returned_values!(Any[], given[1].args[2]))
        is(map) && return held(Expr(:call, given[1], map(_jax_entry_of, given[2:end])...))
    end
    _all_of(something_of, given)
end
# The item `step` of a tuple or a record that is written out, `nothing` where that is
# not told.
function _jax_written_item(ex, step)
    items = Any[p for a in ex.args for p in (Meta.isexpr(a, :parameters) ? a.args : (a,))]
    step === nothing || _any_of(a -> Meta.isexpr(a, :...), items) ? (return nothing) : nothing
    step isa Int && return step in eachindex(items) ? Some(Meta.isexpr(items[step], (:kw, :(=)), 2) ? items[step].args[2] : items[step]) : nothing
    k = findfirst(a -> a === step || Meta.isexpr(a, (:kw, :(=)), 2) && a.args[1] === step || Meta.isexpr(a, :.) && a.args[2] == QuoteNode(step), items)
    k === nothing ? nothing : Some(Meta.isexpr(items[k], (:kw, :(=)), 2) ? items[k].args[2] : items[k])
end
function _jax_read_symbols!(names, ex)
    ex isa Symbol && !_jax_dotted_operator(ex) && push!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) &&
        _each(a -> _jax_read_symbols!(names, a), ex.head === :kw ? ex.args[2:2] : ex.head === :macrocall ? ex.args[3:end] : _jax_tuple_items(ex))
    names
end
# Those that `ex` reads entries of: `length(v)` reads none of `v`.
function _jax_read_entries!(names, ex, callee)
    Meta.isexpr(ex, :call) && _any_of(g -> g === callee(ex.args[1]), _JAX_SHAPE_READERS) &&
        return (_each(a -> a isa Symbol || _jax_read_entries!(names, a, callee), ex.args[2:end]); names)
    Meta.isexpr(ex, (:call, :ref)) || return _jax_read_symbols!(names, ex)
    _each(a -> _jax_read_entries!(names, a, callee), ex.args)
    names
end
# What the function that a call names in the source itself holds. A function that the
# source is given may return anything.
function _jax_reached_function!(found, s, head)
    Meta.isexpr(head, (:->, :function)) && return _jax_reached!(found, s, head, _JAX_ANY_PART)
    head isa Symbol && !_symbol_in(head, s.parameters) && !_symbol_in(head, s.bound) || return false
    values = _symbol_get(s.values, head, Any[])
    !isempty(values) && _all_of(v -> Meta.isexpr(v, (:->, :function)), values) && _jax_reached!(found, s, head, _JAX_ANY_PART)
end
# What `part` of the value of a call of a function that the source writes out is made
# from: `(expression, part)`, with the arguments `given` for its parameters. `nothing`
# where that is not told.
function _jax_applied(s, head, given, part)
    functions = Meta.isexpr(head, (:->, :function), 2) ? Any[head] :
        head isa Symbol && !(head in s.parameters) && !(head in s.bound) ? get(s.values, head, Any[]) : Any[]
    isempty(functions) && return nothing
    all_found = Tuple{Any,_JaxPart}[]
    for f in functions
        Meta.isexpr(f, (:->, :function), 2) || return nothing
        names = _jax_parameters(f.args[1])
        length(names) == length(given) && _all_of(n -> n isa Symbol, names) && !_any_of(a -> Meta.isexpr(a, :...), given) || return nothing
        found = get(s.applied, (objectid(f), part), missing)
        if found === missing
            # A function that calls itself is not followed.
            s.applied[(objectid(f), part)] = nothing
            inner = Set{Tuple{Symbol,_JaxPart}}()
            found = _all_of(v -> _jax_reached!(inner, s, v, part), _jax_returned_values!(Any[], f.args[2])) ? inner : nothing
            s.applied[(objectid(f), part)] = found
        end
        found === nothing && return nothing
        for (n, p) in found
            k = findfirst(==(n), names)
            push!(all_found, (k === nothing ? n : given[k], p))
        end
    end
    all_found
end
# The same for a function with a recorded source: `(position of the argument, part)`.
Base.@nospecializeinfer function _jax_result_parts(returned, @nospecialize(f), count, part, memo)
    key = _jax_fact(f, :result_parts, count, part)
    haskey(returned, key) && return returned[key]
    returned[key] = nothing
    results, known = Set{Tuple{Int,_JaxPart}}(), false
    for ((names, s), (_, body)) in _zip(_jax_sources_of(returned, f, memo), _jax_recorded_sources(f))
        s === nothing && return nothing
        length(names) == count || continue
        known = true
        found = Set{Tuple{Symbol,_JaxPart}}()
        _all_of(v -> _jax_reached!(found, s, v, part), _jax_returned_values!(Any[], s.source)) || return nothing
        for (n, p) in found
            k = findfirst(==(n), names)
            k === nothing || push!(results, (k, p))
        end
    end
    returned[key] = known ? results : nothing
end

# How far the entries of the list or the columns of the matrix `ex` are arrays of their
# own: 3, they are, and so is all that is in them; 2, they are, and what is in them is
# where it is numbers; 1, only where they are numbers, which have their own places in an
# array; 0, where one may come twice even so, as in `view(m, :, [1, 1])`.
_jax_entry_level(level) = level == 3 ? 3 : level == 2 ? 1 : 0
# That of a list whose entries have the levels `level`, and are arrays of their own.
_jax_list_level(level) = level == 3 ? 3 : level == 1 ? 2 : 1
function _jax_own_entries(s, ex)
    own(a) = _jax_own_entries(s, a)
    least(list) = minimum(own, list; init = 3)
    if ex isa Symbol
        ex in s.unknown && return 0
        haskey(s.own, ex) && return s.own[ex]
        _jax_known_value(s, ex) || return 1
        ex in s.bound && return 0
        # Names may have values that are made from each other: each starts with the highest
        # level, and the first one asked for lowers them all until none changes.
        s.own[ex] = ex in s.parameters ? s.level : 3
        push!(s.open, ex)
        length(s.open) > 1 && return s.own[ex]
        changed = true
        while changed
            changed, k = false, 0
            # More names join on the way.
            while k < length(s.open)
                n = s.open[k += 1]
                now = min(s.own[n], least(get(s.values, n, Any[])), minimum(v -> _jax_own_put(s, v), get(s.stored, n, Any[]); init = 3))
                isempty(get(s.inner, n, Any[])) || (now = min(now, 2))
                now == s.own[n] || (s.own[n] = now; changed = true)
            end
        end
        empty!(s.open)
        return s.own[ex]
    end
    # `:` of `a[1, :]` is the function `Base.:(:)`, which holds no array.
    ex isa Expr || return ex isa Union{Number,QuoteNode,Nothing} || _jax_is_function(s, ex) ? 3 : 0
    head, args = ex.head, ex.args
    if head === :(::) || _jax_dotted_store(ex)
        return own(args[1])
    elseif head === Symbol("'")
        return min(1, own(args[1]))
    elseif head === :(=)
        return own(args[2])
    elseif head === :block
        k = findlast(a -> !(a isa LineNumberNode), args)
        return k === nothing ? 3 : own(args[k])
    elseif head === :let
        return own(args[2])
    elseif head in (:if, :elseif)
        return least(args[2:end])
    elseif head === :macrocall
        _jax_views_macro(ex) && return own(_jax_viewed(s, args[end]))
        _jax_macro_name(ex) === Symbol("@view") && Meta.isexpr(args[end], :ref) &&
            return own(Expr(:call, QuoteNode(view), args[end].args...))
        return _symbol_in(_jax_macro_name(ex), _JAX_TRANSPARENT_MACROS) ? own(args[end]) : 0
    elseif head in (:vect, :tuple)
        return _jax_own_items(s, Any[Meta.isexpr(p, (:kw, :(=)), 2) ? p.args[2] : p
                                     for a in args for p in (Meta.isexpr(a, :parameters) ? a.args : (a,))])
    elseif head === :vcat
        return _jax_own_items(s, Any[Expr(:..., a) for a in args])
    elseif head === :hcat
        return 1
    elseif head in (:comprehension, :typed_comprehension)
        return Meta.isexpr(args[end], :generator) ? _jax_own_made(s, args[end].args[1], args[end].args[2:end]) : 0
    elseif head === :ref
        _jax_listed_type(s, args[1]) && return _jax_own_items(s, args[2:end])
        level = own(args[1])
        _any_of(_jax_written_slice, args[2:end]) || return _jax_entry_level(level)
        return _all_of(i -> _jax_plain_index(s, i), args[2:end]) ? max(1, level) : 1
    elseif head === :. && args[2] isa QuoteNode
        return _jax_entry_level(own(args[1]))
    elseif _jax_dotted_call(ex)
        f = head === :. ? args[1] : _jax_undotted(args[1])
        given = head === :. ? args[2].args : args[2:end]
        _jax_new_value(_jax_known_head(s, f), length(given)) && return 3
        (_jax_known_head(s, f) === nothing || _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), given)) && return 1
        return _jax_own_made(s, Expr(:call, f, Any[a isa Union{Number,QuoteNode} ? a : _jax_entry_of(a) for a in given]...))
    elseif head === :do && Meta.isexpr(args[1], :call)
        return own(Expr(:call, args[1].args[1], args[2], args[1].args[2:end]...))
    end
    head === :call || return 0
    f, given = _jax_known_head(s, args[1]), _jax_flat_arguments(ex)
    if f === nothing
        # A local function: the value of its body.
        values = args[1] isa Symbol && !_symbol_in(args[1], s.parameters) && !_symbol_in(args[1], s.bound) ? _symbol_get(s.values, args[1], Any[]) : Any[args[1]]
        !isempty(values) && _all_of(v -> Meta.isexpr(v, (:->, :function), 2), values) || return 0
        _jax_applied(s, args[1], given, _JAX_WHOLE) == [] && return least(Any[r for v in values for r in _jax_returned_values!(Any[], v.args[2])])
        return min(1, least(given), least(Any[v.args[2] for v in values]))
    end
    (_jax_new_value(f, length(given)) || _any_of(a -> a === :undef, given)) && return 3
    is(functions...) = _any_of(g -> g === f, functions)
    isempty(given) && return 1
    is(copy, collect, deepcopy, reverse, sort, filter) && return max(1, least(filter(a -> !_jax_is_function(s, a), given)))
    is(vcat) && return _jax_own_items(s, Any[Expr(:..., a) for a in given])
    is(tuple) && return _jax_own_items(s, given)
    is(vec, reshape, identity, float) && return own(given[1])
    is(transpose, adjoint) && return min(1, own(given[1]))
    is(something, coalesce) && return least(given)
    is(view, Base.maybeview) && return _all_of(i -> _jax_plain_index(s, i), given[2:end]) ? own(given[1]) : 0
    if is(map) && length(given) > 1
        made = _jax_elements_taken(s, ex)
        made === nothing || return _jax_own_made(s, made[1].args[2], Any[Expr(:(=), n, a) for (n, a) in _zip(_jax_parameters(made[1].args[1]), made[2])])
        return _jax_own_made(s, Expr(:call, given[1], map(_jax_entry_of, given[2:end])...))
    end
    is(ntuple) && Meta.isexpr(given[1], (:->, :function), 2) && return _jax_own_made(s, given[1].args[2])
    arrays = filter(a -> !_jax_is_function(s, a), given)
    _jax_has_source(s.returned, f) || return min(1, least(arrays))
    # Arguments that are no part of the result do not matter.
    parts = _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args) ? nothing :
        _jax_result_parts(s.returned, f, length(args) - 1, _JAX_WHOLE, s.memo)
    level = least(parts === nothing ? arrays : Any[given[j] for j in _unique(first.(collect(parts)))])
    min(level, _jax_own_returned(s.returned, f, s.memo, level))
end
# The same of a list into which a store puts `v`.
_jax_own_put(s, v) = Meta.isexpr(v, :...) ? min(_jax_own_entries(s, v.args[1]), _jax_put_level(s, _jax_entry_of(v.args[1]))) :
    min(_jax_put_level(s, v), _jax_list_level(_jax_own_entries(s, v)))
_jax_put_level(s, v) = (shared = _jax_shared_names(s, v); shared === nothing || !isempty(shared[1]) ? 1 : isempty(shared[2]) ? 3 : 2)
# The same of what `f` returns, where that of its arguments is `level`.
Base.@nospecializeinfer _jax_own_returned(returned, @nospecialize(f), memo, level) = _jax_fact!(returned, f, :own_entries, level) do @nospecialize(f)
    returned[_jax_fact(f, :own_entries, level)] = min(1, level)
    minimum(_jax_sources_of(returned, f, memo); init = 3) do (names, s)
        s === nothing && return min(1, level)
        s = _JaxSourceValues(s.callee, s.parameters, s.source, s.renamed, s.values, s.stored, s.inner, s.bound, s.unknown,
                             s.functions, s.passing, returned, memo, Dict{Symbol,Int}(), Symbol[], _AnyTable(), level)
        minimum(v -> _jax_own_entries(s, v), _jax_returned_values!(Any[], s.source); init = 3)
    end
end
# The places, two and two, at which the list `ex` certainly has one array, as `[u, u]` has:
# a low level may only mean that the source does not tell. `(0, 0)` stands for any two.
function _jax_same_places(s, ex, depth = 0)
    none = Tuple{Int,Int}[]
    depth < 6 && ex isa Union{Symbol,Expr} || return none
    again(a) = _jax_same_places(s, a, depth + 1)
    named(a) = _jax_one_spelling(s, a) !== nothing
    if ex isa Symbol
        values = _symbol_get(s.values, ex, Any[])
        own = _symbol_in(ex, s.parameters) || _symbol_in(ex, s.bound) || _symbol_haskey(s.inner, ex)
        own || length(values) != 1 ||
            return _symbol_haskey(s.stored, ex) ? _jax_places_after_puts(s, ex, only(values)) : again(only(values))
        return none
    elseif ex.head === :block
        k = findlast(a -> !(a isa LineNumberNode), ex.args)
        return k === nothing ? none : again(ex.args[k])
    elseif ex.head in (:vect, :tuple)
        _any_of(a -> Meta.isexpr(a, (:..., :parameters, :(=))), ex.args) && return none
        spelled = Any[_jax_one_spelling(s, a) for a in ex.args]
        return Tuple{Int,Int}[(i, j) for (i, a) in enumerate(spelled) for (j, b) in enumerate(spelled) if i != j && a !== nothing && a == b]
    elseif ex.head in (:if, :elseif)
        # Either of them may be the list.
        return _jax_places_of(again, ex.args[2:end])
    elseif ex.head === :comprehension && Meta.isexpr(ex.args[1], :generator)
        value, iterations... = ex.args[1].args
        own = Set{Symbol}()
        _each(i -> Meta.isexpr(i, :(=), 2) && _jax_binder_names!(own, i.args[1]), iterations)
        return value isa Symbol && !_symbol_in(value, own) ? Tuple{Int,Int}[(0, 0)] : none
    end
    ex.head === :call && !_any_of(a -> Meta.isexpr(a, :...), ex.args) || return none
    f, given = _jax_known_head(s, ex.args[1]), Any[a for a in ex.args[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
    _any_of(g -> g === f, (copy, collect, identity)) && length(given) == 1 && return again(only(given))
    f === reverse && length(given) == 1 && return isempty(again(only(given))) ? none : Tuple{Int,Int}[(0, 0)]
    f === vcat && _all_of(a -> Meta.isexpr(a, :vect), given) && return again(Expr(:vect, _jax_flattened(given)...))
    f === fill && return length(given) > 1 && named(given[1]) ? Tuple{Int,Int}[(0, 0)] : none
    if f === ntuple || f === map
        # `ntuple(k -> u, 2)`
        !isempty(given) && Meta.isexpr(given[1], :->, 2) || return none
        value = _jax_returned_values!(Any[], given[1].args[2])
        return length(value) == 1 && named(only(value)) &&
            !_any_of(n -> _jax_reads_name(only(value), n), _jax_binder_names!(Set{Symbol}(), given[1].args[1])) ? Tuple{Int,Int}[(0, 0)] : none
    end
    if f === nothing
        values = ex.args[1] isa Symbol && !_symbol_in(ex.args[1], s.parameters) && !_symbol_in(ex.args[1], s.bound) ? _symbol_get(s.values, ex.args[1], Any[]) : Any[]
        length(values) == 1 && Meta.isexpr(only(values), :->, 2) || return none
        returned = _jax_returned_values!(Any[], only(values).args[2])
        return _jax_places_of(again, returned)
    end
    sources = _jax_has_source(s.returned, f) ? _jax_sources_of(s.returned, f, s.memo) : ()
    length(sources) == 1 && last(only(sources)) !== nothing || return none
    names, inside = only(sources)
    returned = _jax_returned_values!(Any[], inside.source)
    _jax_places_of(returned) do a
        k = findfirst(n -> n === a, names)
        k !== nothing && k <= length(given) ? again(given[k]) : _jax_same_places(inside, a, depth + 1)
    end
end
# The places that `f` gives for each of `list`, each once.
function _jax_places_of(f, list)
    found = Tuple{Int,Int}[]
    for a in list, p in f(a)::Vector{Tuple{Int,Int}}
        p in found || push!(found, p)
    end
    found
end
# The same of the list `r`, which was `made` and into which stores put arrays.
function _jax_places_after_puts(s, r, made)
    Meta.isexpr(made, :vect) && !_any_of(a -> Meta.isexpr(a, :...), made.args) && Meta.isexpr(s.source, :block) || return Tuple{Int,Int}[]
    entries = Any[_jax_one_spelling(s, a) for a in made.args]
    # What a loop or a branch puts there, each with its place, 0 where that is not written.
    perhaps = Tuple{Any,Int}[]
    for statement in s.source.args
        looped = _any_of(h -> _jax_mentions_head(statement, h), (:for, :while))
        for put in _jax_puts_into!(Any[], statement, r)
            v = _jax_one_spelling(s, put.args[2])
            i = Meta.isexpr(put.args[1], :ref, 2) && put.args[1].args[2] isa Int ? put.args[1].args[2]::Int : 0
            if put === statement && i in eachindex(entries)
                entries[i] = v
                filter!(((_, j),) -> j != i, perhaps)
            elseif v !== nothing
                push!(perhaps, (v, i))
                # A loop puts it at several places, unless each pass has one of its own.
                looped && i == 0 && isdisjoint(_jax_all_symbols!(Set{Symbol}(), Expr(:tuple, v)), _jax_bound_names!(Set{Symbol}(), statement)) &&
                    push!(perhaps, (v, i))
            end
        end
    end
    found = Tuple{Int,Int}[(i, j) for (i, a) in enumerate(entries) for (j, b) in enumerate(entries) if i != j && a !== nothing && a == b]
    apart(i, j) = i == 0 || j == 0 || i != j
    for (k, (v, i)) in enumerate(perhaps)
        (_any_of(((j, a),) -> a == v && apart(i, j), collect(enumerate(entries))) ||
         _any_of(((u, j),) -> u == v && apart(i, j), perhaps[1:k-1])) && return push!(found, (0, 0))
    end
    found
end
_jax_flattened(lists) = Any[a for list in lists for a in list.args]
# `a` with one spelling for all names of an array that the source gives it: `u` for
# `identity(w)` after `w = u`. `nothing` for a new array.
function _jax_one_spelling(s, a, depth = 0)
    if a isa Symbol
        values(n) = get(s.values, n, Any[])
        own(n) = n in s.parameters || n in s.bound
        depth < 6 && !own(a) && length(values(a)) == 1 || return a
        named = only(values(a))
        while Meta.isexpr(named, :call, 2) && _jax_known_head(s, named.args[1]) === identity
            named = named.args[2]
        end
        named isa Symbol && length(values(named)) == (own(named) ? 0 : 1) || return a
        return _jax_one_spelling(s, named, depth + 1)
    elseif Meta.isexpr(a, :ref) || Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode
        return a
    end
    Meta.isexpr(a, :call) && length(a.args) > 1 && depth < 6 || return nothing
    f = _jax_known_head(s, a.args[1])
    f === identity && length(a.args) == 2 && return _jax_one_spelling(s, a.args[2], depth + 1)
    _any_of(g -> g === f, (vec, view, reshape, transpose, adjoint)) || return nothing
    of = _jax_one_spelling(s, a.args[2], depth + 1)
    of === nothing ? nothing : Expr(:call, a.args[1], of, a.args[3:end]...)
end
# The same where the walk is.
function _jax_same_places_here(w, ex)
    s = _jax_values(w)
    get!(() -> _jax_same_places(s, ex), s.applied, (:same_places, ex))
end
# The names whose arrays `ex` may be a part of, and all whose memory it may share.
function _jax_shared_names(s, ex)
    found = Set{Tuple{Symbol,_JaxPart}}()
    _jax_reached!(found, s, ex) || return nothing
    Set{Tuple{Symbol,_JaxPart}}((n, p) for (n, p) in found if p.kind == 0), Set{Symbol}(first.(collect(found)))
end
# The same of a list of `items`: `a...` stands for the entries of `a`.
function _jax_own_items(s, items)
    level, seen = 3, Any[]
    # Two arguments of a function may be one array.
    argument(n) = _symbol_in(n, s.parameters) || _symbol_in(n, s.bound)
    apart((n, p), (m, q)) = n !== m ? !(argument(n) && argument(m)) :
        !p.deeper && !q.deeper && !isempty(p.steps) && !isempty(q.steps) && first(p.steps) !== nothing && first(q.steps) !== nothing &&
        first(p.steps) != first(q.steps) && _jax_own_entries(s, n) >= (length(p.steps) == length(q.steps) == 1 ? 2 : 3)
    for item in items
        several = Meta.isexpr(item, :...)
        own = _jax_own_entries(s, several ? item.args[1] : item)
        level = min(level, several ? own : _jax_list_level(own))
        shared = _jax_shared_names(s, several ? _jax_entry_of(item.args[1]) : item)
        shared === nothing && return min(1, level)
        for other in seen
            _all_of(a -> _all_of(b -> apart(a, b), other[1]), shared[1]) || return min(1, level)
            isdisjoint(shared[2], other[2]) && !(_any_of(argument, shared[2]) && _any_of(argument, other[2])) || (level = min(2, level))
        end
        push!(seen, shared)
    end
    level
end
# Whether `within` has the name of each of the `parts`. `_all_of` runs further out in the same
# calls, and Julia then takes its argument for a set of unknown type (`_symbol_set`).
function _jax_parts_within(parts::Set{Tuple{Symbol,_JaxPart}}, within)
    for (n, _) in parts
        n in within || return false
    end
    return true
end
# Whether `ex` makes a new array: of `within`, the names that it gives values itself.
function _jax_fresh_value(s, ex, within = ())
    shared = _jax_shared_names(s, ex)
    shared !== nothing && _jax_parts_within(shared[1], within)
end
# The same of the list of what `ex` makes one by one, for each of `iterations`.
function _jax_own_made(s, ex, iterations = Any[])
    level = _jax_list_level(_jax_own_entries(s, ex))
    inside = _jax_named_values!(Dict{Symbol,Vector{Any}}(), ex)
    within = Symbol[n for (n, list) in inside if length(list) == length(_jax_values_given(s, n)) && !(n in s.parameters) && !(n in s.bound)]
    shared = _jax_shared_names(s, ex)
    shared === nothing && return 1
    _jax_parts_within(shared[1], within) ||
        return length(iterations) == 1 && Meta.isexpr(only(iterations), :(=), 2) ? min(level, _jax_own_step(s, ex, only(iterations).args...)) : 1
    issubset(shared[2], within) ? level : min(level, 2)
end
# The same where `ex` is an entry or a view for each step `n` of a loop over `over`:
# `r[k]`, `view(m, :, k + 1)`, or `vec(q)` for each `q` of `r`.
function _jax_own_step(s, ex, n, over)
    while Meta.isexpr(ex, :block) && count(a -> !(a isa LineNumberNode), ex.args) == 1
        ex = ex.args[findfirst(a -> !(a isa LineNumberNode), ex.args)]
    end
    n isa Symbol && length(_jax_values_given(s, n)) <= 1 || return 1
    given = _symbol_get(s.values, n, nothing)
    if given != Any[_JAX_SOME_ENTRY]
        # The entry itself, or a part of it.
        while !(ex isa Symbol)
            Meta.isexpr(ex, :call) && length(ex.args) > 1 && _any_of(g -> g === _jax_known_head(s, ex.args[1]), (view, vec, reshape, identity)) || return 1
            ex = ex.args[2]
        end
        return ex === n && given == Any[_jax_entry_of(over)] ? _jax_own_entries(s, over) : 1
    end
    Meta.isexpr(ex, :macrocall) && _jax_macro_name(ex) === Symbol("@view") && (ex = Expr(:call, QuoteNode(view), ex.args[end].args...))
    viewed = Meta.isexpr(ex, :call) && length(ex.args) > 2 && _any_of(g -> g === _jax_known_head(s, ex.args[1]), (view, Base.maybeview))
    whole, indices = viewed ? (ex.args[2], ex.args[3:end]) : Meta.isexpr(ex, :ref) ? (ex.args[1], ex.args[2:end]) : return 1
    own(i) = i === n || Meta.isexpr(i, :call, 3) && _symbol_in(i.args[1], (:+, :-)) && (own(i.args[2]) && i.args[3] isa Int || i.args[1] === :+ && i.args[2] isa Int && own(i.args[3]))
    _any_of(own, indices) || return 1
    level = _jax_own_entries(s, whole)
    viewed ? (level == 0 ? 1 : max(level, 2)) : level
end
# An index that takes no position twice: a number, `:` or a range.
function _jax_plain_index(s, i, depth = 0)
    depth > 4 && return false
    i isa Integer || _symbol_in(i, (:(:), :end, :begin, _JAX_SOME_ENTRY)) || _jax_written_slice(i) || _jax_one_position(s, i) ||
        i isa Symbol && !(i in s.parameters) && !(i in s.bound) && !haskey(s.stored, i) && !haskey(s.inner, i) && haskey(s.values, i) &&
            _all_of(v -> _jax_plain_index(s, v, depth + 1), s.values[i]) ||
        Meta.isexpr(i, :call) && _jax_known_head(s, i.args[1]) in (+, -) && _all_of(a -> _jax_plain_index(s, a, depth + 1), i.args[2:end])
end

# What `f` gives the function that is its argument `k`: for each call of that one, and
# each argument there, the positions of the arguments of `f` whose memory it may share,
# with what it is of each (`_JaxPart`). `f` of `buffered(f, a) = (b = zero(a); f(b, a))`
# gives it a new array and `a`. `nothing` where the sources do not tell, as `f` does more
# than call it. `once`: nor where it is called twice, as what it puts into a list is not
# followed. `count` is that of the arguments: a method may fill in others.
Base.@nospecializeinfer function _jax_given_on(returned, @nospecialize(f), k, count, memo, once = false)
    key = _jax_fact(f, :given_on, k, count, once)
    haskey(returned, key) && return returned[key]
    returned[key] = nothing
    calls, found = Vector{Set{Tuple{Int,_JaxPart}}}[], false
    for (names, body, mod, vararg, captures, unknown) in _jax_recorded_sources(f)
        vararg && return nothing
        length(names) == count || continue
        n = names[k]::Symbol
        s = _jax_source_values(_jax_source_callee(mod, captures), names, body, returned, memo; unknown, functions = names, passing = n)
        (haskey(s.values, n) || haskey(s.stored, n)) && return nothing
        _jax_only_called(s.source, n, head -> _jax_has_source(returned, _jax_known_head(s, head))) || return nothing
        own = Vector{Set{Tuple{Int,_JaxPart}}}[]
        _jax_note_given!(own, s, s.source, once) && !(once && length(own) > 1) || return nothing
        append!(calls, own)
        found = true
    end
    returned[key] = found ? calls : nothing
end
function _jax_note_given!(calls, s, ex, once)
    n = s.passing
    ex isa Expr || return true
    _jax_reads_name(ex, n) || return true
    once && ex.head in (:for, :while) && return false
    ex.head === :macrocall && _jax_views_macro(ex) && return _jax_note_given!(calls, s, _jax_viewed(s, ex.args[end]), once)
    if ex.head === :call && _any_of(a -> a === n, ex.args)
        arguments = ex.args[2:end]
        on = ex.args[1] === n ? [[Set{Tuple{Int,_JaxPart}}(((j, _JAX_WHOLE),)) for j in eachindex(arguments)]] : count(a -> a === n, arguments) == 1 ?
            _jax_given_on(s.returned, _jax_known_head(s, ex.args[1]), findfirst(a -> a === n, arguments), length(arguments), s.memo, once) : nothing
        on === nothing && return false
        for call in on
            own = Set{Symbol}()
            push!(calls, Set{Tuple{Int,_JaxPart}}[])
            for places in call
                found = Set{Tuple{Symbol,_JaxPart}}()
                _all_of(((j, part),) -> _jax_reached!(found, s, arguments[j], part), places) || return false
                # `b = zero(a); f(b, b)`: one array twice, which is not an argument.
                here = Set{Symbol}(m for (m, part) in found if part.kind != 1 && !(m in s.parameters))
                isdisjoint(here, own) && !_any_of(((m, _),) -> m === n, found) || return false
                union!(own, here)
                push!(last(calls), Set{Tuple{Int,_JaxPart}}((findfirst(==(m), s.parameters), part) for (m, part) in found if m in s.parameters))
            end
        end
    end
    _all_of(a -> _jax_note_given!(calls, s, a, once), ex.args)
end
# The same for one call of `f` with `arguments`: these, or their entries, with their
# positions.
Base.@nospecializeinfer function _jax_given_here(w, @nospecialize(f), k, arguments, once)
    _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), arguments) && return nothing
    on = _jax_given_on(w.returned, f, k, length(arguments), w.memo, once)
    on === nothing && return nothing
    here = Vector{Vector{Tuple{Int,Any}}}[]
    for call in on
        push!(here, Vector{Tuple{Int,Any}}[])
        for places in call
            push!(last(here), Tuple{Int,Any}[])
            for j in sort!(_unique(Int[j for (j, _) in places]))
                # A function may return what it reads around it.
                a = arguments[j]
                !_jax_function_name(w, a) && !_jax_hidden_path(w, a) || return nothing
                parts = _JaxPart[part for (i, part) in places if i == j]
                append!(last(last(here)), Tuple{Int,Any}[(j, _jax_part_spelled(a, part)) for part in
                    (_any_of(p -> isempty(p.steps) && p.kind != 1, parts) ? (_JAX_WHOLE,) : sort!(parts; by = string))])
            end
        end
    end
    here
end
# An entry of `a`, or a copy with the same ones.
function _jax_part_spelled(a, part)
    for step in part.steps
        a = step isa Symbol ? Expr(:., a, QuoteNode(step)) : Expr(:ref, a, step === nothing ? _JAX_SOME_ENTRY : step)
    end
    part.kind == 1 ? Expr(:call, QuoteNode(copy), a) : a
end
# Whether it may matter to `f` that the entries of its argument `k` are different arrays:
# it has more than one of them.
Base.@nospecializeinfer _jax_takes_entries(returned, @nospecialize(f), k) = _jax_fact!(returned, f, :takes_entries, k) do @nospecialize(f)
    _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        callee = _jax_source_callee(mod, captures)
        k isa Symbol && return _jax_entry_reads(body, k, callee, names) > 1
        k > length(names) - vararg ? vararg : _jax_entry_reads(body, names[k], callee, names) > 1
    end
end
# `f(r)` of a function `f` that the helper is given, one of `given`, hands all of `r` on:
# what `f` does with its entries is seen where `f` is defined.
function _jax_entry_reads(ex, n, callee, given)
    ex === n && return 2
    ex isa Expr || return 0
    !(ex.head in (:quote, :inert)) && _jax_reads_name(ex, n) || return 0
    ex.head in (:for, :while, :generator, :->, :function) && return 2
    ex.head === :ref && ex.args[1] === n && return (_jax_several(ex.args[2:end]) ? 2 : 1) +
        sum(a -> _jax_entry_reads(a, n, callee, given), ex.args[2:end]; init = 0)
    if ex.head === :call
        head = ex.args[1]
        head isa Symbol && _jax_dotted_operator(head) && (head = _jax_undotted(head))
        f = callee(head)
        f === view && ex.args[2] === n && return _jax_several(ex.args[3:end]) ? 2 : 1
        (_jax_new_value(f, 2) || f === nothing && _symbol_in(head, given)) && return sum(a -> a === n ? 0 : _jax_entry_reads(a, n, callee, given), ex.args[2:end]; init = 0)
    end
    sum(a -> _jax_entry_reads(a, n, callee, given), ex.args; init = 0)
end
# Whether the indices are those of several entries, `r[1:2]`, or of several columns.
_jax_several(indices) = _all_of(i -> _jax_written_slice(i) || Meta.isexpr(i, :vect), indices)
# Whether `f` makes functions itself that write.
Base.@nospecializeinfer _jax_makes_writers(returned, @nospecialize(f), memo) = _jax_fact!(returned, f, :makes_writers) do @nospecialize(f)
    _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        callee = _jax_source_callee(mod, captures)
        !isempty(_jax_local_writers(body, callee, memo)) || !isempty(_jax_hidden_functions(body, callee, returned, ()))
    end
end
# `f` takes several entries of a list or of a matrix, and gives them to functions that
# write. The entries must be arrays of their own.
Base.@nospecializeinfer function _jax_check_entries!(w, call, @nospecialize(f), arguments, unseen)
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
    for (k, a) in Tuple{Any,Any}[collect(enumerate(positional)); _jax_given_keywords(arguments)]
        a isa Union{Symbol,Expr} && !Meta.isexpr(a, :...) && !_jax_function_name(w, a) && _jax_takes_entries(w.returned, f, k) || continue
        # What a local function made may be a function, too, or a list: its type tells.
        a isa Symbol || !_jax_hidden_path(w, a) || continue
        level = _jax_own_level(w, a)
        level == 3 && continue
        # Its type tells, once it has a name.
        a isa Symbol || (w.unordered[call] = true; continue)
        m = _JaxMissed(w.site, a, Tuple{_JaxLink,Bool}[], true, nothing, nothing, (a, 0, 0, level))
        list = _jax_added_stores!(w, w.site)
        _any_of(o -> o.call == call && _jax_missed_key(o.missed) == _jax_missed_key(m), list) ||
            push!(list, _JaxAddedStore(a, a, false, nothing, m, false, call, unseen === nothing ? nothing : _JaxUnseen[unseen]))
    end
end
# `_jax_own_entries` of `ex` where the walk is: within a function, the parameters have
# the names that `_jax_own_parameters!` gives them.
function _jax_own_level(w, ex)
    s = _jax_values(w)
    twice = _jax_given_twice(w)
    for (body, bound) in reverse(w.inside)
        own = get(s.renamed, body, nothing)
        own === nothing && _any_of(n -> _jax_reads_name(ex, n) && !haskey(s.values, n), bound) && return 0
        own === nothing || (ex = foldl((b, (n, m)) -> _jax_respelled(b, m, n), own; init = ex))
    end
    ex = w.views ? _jax_viewed(s, ex) : ex
    isempty(twice) || (shared = _jax_shared_names(s, ex); (shared === nothing || !isdisjoint(shared[2], twice)) && return 0)
    _jax_own_entries(s, ex)
end
function _jax_values(w)
    w.values[] === nothing &&
        (w.values[] = _jax_source_values(w.callee, w.parameters, w.source, w.returned, w.memo; functions = w.hidden))
    w.values[]::_JaxSourceValues
end
# Whether `ex` only calls the function `n`, or gives it to a function that is `known`.
function _jax_only_called(ex, n, known)
    ex === n && return false
    ex isa Expr || return true
    ex.head in (:quote, :inert) && return true
    (ex.head in (:->, :function, :generator, :do) || ex.head === :(=) && Meta.isexpr(ex.args[1], :call)) &&
        return !_jax_reads_name(ex, n)
    ex.head === :call && _jax_reads_name(ex, n) || return _all_of(a -> _jax_only_called(a, n, known), ex.args)
    head, arguments = ex.args[1], ex.args[2:end]
    direct = head === n || _any_of(a -> a === n, arguments)
    direct && _any_of(a -> Meta.isexpr(a, (:kw, :parameters, :...)), arguments) && return false
    (head === n || _jax_only_called(head, n, known)) &&
        _all_of(a -> a === n ? head !== n && known(head) : _jax_only_called(a, n, known), arguments)
end
# The fields of its argument `k` that `f` names, `nothing` where it names the whole.
Base.@nospecializeinfer _jax_named_fields(returned, @nospecialize(f), k) = _jax_fact!(returned, f, :named_fields, k) do @nospecialize(f)
    fields = Set{Symbol}()
    for (names, body, _, vararg, _) in _jax_recorded_sources(f)
        k > length(names) - vararg && return nothing
        _jax_collect_fields!(fields, body, names[k]) || return nothing
    end
    sort!(collect(fields))
end
function _jax_collect_fields!(fields, ex, n)
    ex === n && return false
    ex isa Expr && !(ex.head in (:quote, :inert)) || return true
    if Meta.isexpr(ex, :., 2) && ex.args[1] === n
        ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol || return false
        push!(fields, ex.args[2].value)
        return true
    end
    _all_of(a -> _jax_collect_fields!(fields, a, n), ex.args)
end
# The positions of the arguments that the local function `head` writes, which a
# call names or has as its head, `(w -> ...)(a)`.
_jax_head_writes(w, head) = head isa Symbol ? get(w.writers, head, Int[]) :
    Meta.isexpr(head, (:->, :function), 2) ? _jax_literal_writes(w, head) : Int[]
Base.@nospecializeinfer _jax_literal_writes(w, @nospecialize(f)) = get!(w.returned, (:literal_writes, objectid(f), f)) do
    _jax_parameters_written(_jax_parameters(f.args[1]), f.args[2], w.callee, w.memo, w.writers, w)
end
function _jax_parameters_written(parameters, body, callee, memo, writers, w = nothing)
    own = _vector(Set{Symbol}, filter(a -> !Meta.isexpr(a, :parameters), parameters)) do a
        _jax_binder_names!(Set{Symbol}(), Meta.isexpr(a, :kw) ? a.args[1] : a)
    end
    isempty(own) && return Int[]
    bound = Set{Symbol}()
    _each(names -> union!(bound, names), own)
    written = w === nothing ? _jax_written_names(body, bound, callee, memo, writers) : _jax_body_writes(w, body, bound)
    findall(names -> !isdisjoint(names, written), own)
end
# The function that a name in the place of a value is, `nothing` for an array that
# is called as a function of the module is.
_jax_value_callee(w, a) = a isa Symbol && a in w.known && !(a in w.arguments) && !(a in w.renamed) ? nothing : w.callee(a)
# `g`, `o.f` or `t[1]` of a name that may hold a function the source does not show.
_jax_hidden_path(w, a) = (r = _jax_path_root(a); r !== nothing && r in w.hidden && !haskey(w.writers, r))
_jax_path_root(a) = a isa Symbol ? a :
    Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode || Meta.isexpr(a, :ref, 2) && a.args[2] isa Int ?
        _jax_path_root(a.args[1]) : nothing
# An argument that is a function is no array that another one writes. A record is both.
_jax_function_name(w, a) = a isa Symbol ? haskey(w.functions, a) || haskey(w.writers, a) || w.callee(a) isa Function && !(a in w.known) :
    Meta.isexpr(a, (:->, :function)) || a isa Union{GlobalRef,QuoteNode} || Meta.isexpr(a, :.) && _jax_hidden_path(w, a)
# Whether `f` may store into an argument.
Base.@nospecializeinfer function _jax_writes_arguments(@nospecialize(f), memo, returned = nothing)
    held = Ref{Any}(f)      # a closure over `f` would be of a type of its own for each
    _any_of(((names, _),) -> _any_of(k -> _jax_may_write(held[], k, memo; perhaps = true, returned), eachindex(names)), _jax_recorded_sources(f))
end
# The functions in the argument `a` that write what they are given. `found` takes
# `:shown` for a local one, `:lent` for one that this function was given and
# `:named` for a named one; `unseen` takes the paths of those that are not shown.
function _jax_given_functions!(found, unseen, w, a)
    if a isa Union{Symbol,GlobalRef,QuoteNode}
        a isa Symbol && haskey(w.writers, a) && return push!(found, :shown)
        a isa Symbol && a in w.hidden && return push!(unseen, a)
        f = _jax_value_callee(w, a)
        f isa _JaxLambda ? isempty(_jax_lambda_writes(w, f)) || push!(found, :lent) :
            _jax_has_source(w.returned, f) && _jax_writes_arguments(f, w.memo, w.returned) && push!(found, :named)
    elseif Meta.isexpr(a, (:->, :function), 2)
        isempty(_jax_literal_writes(w, a)) || push!(found, :shown)
    elseif _jax_hidden_path(w, a)
        push!(unseen, a)
    elseif Meta.isexpr(a, :call)
        f = w.callee(a.args[1])
        if _any_of(g -> g === f, _JAX_HOLDING_CALLS)
            _each(b -> _jax_given_functions!(found, unseen, w, b), a.args[2:end])
        elseif _jax_makes_writer(w, a, f)
            push!(found, :shown)
        end
    elseif Meta.isexpr(a, (:let, :block))
        _jax_given_functions!(found, unseen, w, a.args[end])
    elseif Meta.isexpr(a, (:tuple, :parameters, :vect, :..., :kw, :(=), :if, :elseif))
        items = Meta.isexpr(a, (:kw, :(=), :if, :elseif)) ? a.args[2:end] : a.args
        _each(b -> _jax_given_functions!(found, unseen, w, b), items)
    end
end
# Whether the call `ex` of `f`, or of a local function, returns a function that
# writes what it is given: `mk(2.0)`, given to another call without a name.
Base.@nospecializeinfer function _jax_makes_writer(w, ex, @nospecialize(f))
    writes(v, callee, writers, hidden) = v isa Symbol ? haskey(writers, v) || v in hidden :
        Meta.isexpr(v, (:->, :function), 2) ? !isempty(_jax_parameters_written(_jax_parameters(v.args[1]), v.args[2], callee,
                                                                               w.memo, writers)) :
        Meta.isexpr(v, (:tuple, :parameters, :kw, :(=))) && _any_of(b -> writes(b, callee, writers, hidden), v.args)
    for (_, body) in _jax_local_definitions(w, ex.args[1])
        _any_of(v -> writes(v, w.callee, w.writers, w.hidden), _jax_returned_values!(Any[], body)) && return true
    end
    _jax_has_source(w.returned, f) && _jax_returns_function(w.returned, f, Int[]) || return false
    _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        callee = _jax_source_callee(mod, captures)
        writers = _jax_local_writers(body, callee, w.memo)
        hidden = _jax_hidden_functions(body, callee, w.returned, ())
        _any_of(v -> writes(v, callee, writers, hidden), _jax_returned_values!(Any[], body))
    end
end
# A call of functions that get no store back, and that are given one array twice:
# what one of them reads under the other name is old.
function _jax_names_share_unseen!(w, call, arrays, unseen, functions = Any[])
    # What a function reads around it is one more name of the array: `f(a)` of
    # `f = u -> (u .+= 1; sum(a))`.
    readers = Symbol[r for r in _unique(map(_jax_path_root, functions)) if r !== nothing && _jax_names_has(w, r)]
    names = Any[a isa Expr ? _jax_names_part!(w, a, k) : a isa Symbol && a in w.known ? a : nothing
                for (k, a) in enumerate(arrays)]
    list = _jax_added_stores!(w, w.site)
    function refuse!(name, links)
        m = _JaxMissed(w.site, name, [(_jax_unsure(l), true) for l in links], true, nothing)
        key = _jax_missed_key(m)
        _any_of(a -> a.name === name && a.call == call && _jax_missed_key(a.missed) == key, list) ||
            push!(list, _JaxAddedStore(name, name, false, nothing, m, false, call,
                                       unseen === nothing ? nothing : _JaxUnseen[unseen]))
    end
    for k in eachindex(names), j in 1:k-1
        (names[j] === nothing || names[k] === nothing || _jax_function_name(w, names[j])) && continue
        path = _jax_names_path(w, names[j], names[k])
        path === nothing || refuse!(names[j], first.(path))
    end
    for n in names
        (n === nothing || _jax_function_name(w, n)) && continue
        _each(links -> refuse!(n, links), _jax_held_twice(w, n))
    end
    for r in readers, n in names
        n === nothing && continue
        path = _jax_names_path(w, n, r)
        path !== nothing && _any_of(((l, _),) -> l.kind === :captured || l.args == _JAX_FUNCTION_READS, path) &&
            refuse!(n, first.(path))
    end
    isempty(list) && delete!(w.added, w.site)
    _jax_names_prune!(w)
end

# The links by which the list or the record `n` holds one array at two places: from one of
# them to the array and on to the other.
function _jax_held_twice(w, n)
    held = _JaxLink[l for l in w.state.links if l.kind in (:entry, :field) && l.put && _jax_names_path(w, l.whole, n) !== nothing]
    found = Vector{_JaxLink}[]
    for (k, l) in enumerate(held), o in held[1:k-1]
        o.whole === l.whole && _jax_link_key(o) != _jax_link_key(l) || continue
        between = _jax_path_between(w, l, o)
        between === nothing || push!(found, _JaxLink[l; first.(between); o])
    end
    found
end

# A call of a local function that this function was given. Its translation hands
# back no array that it writes.
Base.@nospecializeinfer function _jax_names_given_function!(w, @nospecialize(f), positional)
    written = _jax_lambda_writes(w, f)
    for (n, a) in _zip(f.params, positional)
        n in written && _jax_names_lost_store!(w, a, n, true)
    end
end
# A local function writes into `a`, and no name gets the array back. `lent`:
# this function was given the one that writes. `unseen`: whether one does is seen
# where the call is translated.
function _jax_names_lost_store!(w, a, place, lent, unseen = nothing)
    name, path = _jax_store_path(a)
    if !(name isa Symbol) || _any_of(step -> step isa Vector, path)
        # `f(view(a, :, 1))`: the arrays that the value is a part of lack it.
        name, path = _jax_names_part!(w, a, place), Any[]
        name === nothing && return
    end
    name = name::Symbol
    name in w.known || haskey(w.unnamed, name) || return
    lent && push!(w.lent, (w.site, name))
    # `g = g(a)`: the function has no name where the store is missed.
    rebound = unseen !== nothing && Meta.isexpr(w.site, :(=), 2) ? _jax_binder_names!(Set{Symbol}(), w.site.args[1]) : Set{Symbol}()
    if unseen === nothing || _any_of(p -> _symbol_in(_jax_path_root(p), rebound), Any[unseen.head; unseen.given])
        unseen === nothing || (w.rebinding[w.site] = true)
        push!(w.surely, (w.site, name, true))
        unseen = nothing
    else
        # `o.f(a) + o.g(a)`: either may write.
        calls = get!(() -> _JaxUnseen[], w.unseen, (w.site, name))
        same(o) = o.head == unseen.head && o.given == unseen.given && o.named == unseen.named && o.into == unseen.into
        _any_of(same, calls) || push!(calls, unseen)
    end
    field = !isempty(path) && first(path) isa QuoteNode ? first(path).value : nothing
    haskey(w.unnamed, name) || _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, name),
                                          _JaxMissed(w.site, name, Tuple{_JaxLink,Bool}[], true, field))
    _jax_names_store!(w, name, isempty(path) ? nothing : push!(path, _JAX_ANYWHERE); unseen = unseen !== nothing)
end
# The parameters that a function which was given writes.
_jax_lambda_writes(w, f::_JaxLambda) = get!(() -> _jax_lambda_writes(f, w.memo), w.returned,
                                            (:given_writes, f.params, f.body, f.capture_names, _vector(c -> c.T, Any, f.captures)))
function _jax_lambda_writes(f::_JaxLambda, memo)
    held = Dict{Symbol,Any}(n => c.T for (n, c) in _zip(f.capture_names, f.captures))
    holders = Symbol[n for (n, T) in held if _jax_has_functions(T)]
    _jax_written_names(f.body, Set{Symbol}(f.params), _jax_lambda_callee(f), memo, Dict{Symbol,Vector{Int}}();
                       holders, stores = u -> _jax_unseen_stores(p -> _jax_path_type(n -> get(held, n, nothing), p), u, memo) !== :none)
end
# The function that a call's head names in the body of `f`, a captured one too.
Base.@nospecializeinfer function _jax_lambda_callee(@nospecialize(f))
    around = _jax_source_callee(f.source_module, something(f.source_captures, (;)))
    function (head)
        k = head isa Symbol ? findfirst(==(head), f.capture_names) : nothing
        k === nothing ? around(head) : _jax_type_callee(f.captures[k].T)
    end
end

# What the types of translated values say about the functions in them. The
# function that a value of the type `T` is, `nothing` for none.
Base.@nospecializeinfer _jax_type_callee(@nospecialize(T)) = T isa _JaxCallable ? T.f :
    T isa DataType && T <: Function && Base.issingletontype(T) ? T.instance : nothing
Base.@nospecializeinfer _jax_held_types(@nospecialize(T)) = T isa _JaxAggregate ? Any[v.T for v in T.fields] :
    T isa DataType && T <: Union{Tuple,NamedTuple} && isconcretetype(T) ? Any[fieldtypes(T)...] : Any[]
Base.@nospecializeinfer _jax_holds_functions(@nospecialize(T)) = _any_of(_jax_has_functions, _jax_held_types(T))
Base.@nospecializeinfer _jax_has_functions(@nospecialize(T)) = _jax_type_callee(T) !== nothing || _jax_holds_functions(T)
# The type at `path` from a name whose type `type` gives.
function _jax_path_type(type, path)
    path isa Symbol && return type(path)
    T = _jax_path_type(type, path.args[1])
    key = path.head === :. ? path.args[2].value : path.args[2]
    held = _jax_held_types(T)
    # An entry of a list of arrays is no function.
    isempty(held) && path.head === :ref && _jax_is_array(T) && (_jax_is_array(eltype(T)) || _jax_is_scalar(eltype(T))) && return eltype(T)
    owner = T isa _JaxAggregate ? T.T : T
    T isa _JaxAggregate && owner <: KernelObjectValue && return _jax_law_field_type(T, key)
    k = key isa Int ? key : isempty(held) || !(owner <: NamedTuple) ? nothing : findfirst(==(key), fieldnames(owner))
    k === nothing || !(k in eachindex(held)) ? nothing : held[k]
end
# The type of `d.key` for a kernel object `d` called with values: a parameter's,
# which follow the object itself, or that of an endpoint, a kernel, which writes
# into nothing.
function _jax_law_field_type(T::_JaxAggregate, key)
    P = T.T.parameters[2]
    key === :parameters && return _JaxAggregate(P, T.fields[2:end])
    k = findfirst(==(key), fieldnames(P))
    k === nothing ? KernelSpec : T.fields[k+1].T
end
const _JAX_NAMED_WRITER = QuoteNode(:named)
const _JAX_SHOWN_WRITER = QuoteNode(:shown)
function _jax_unseen_stores(type, calls::Vector{_JaxUnseen}, memo)
    found = Symbol[_jax_unseen_stores(type, unseen, memo) for unseen in calls]
    :kept in found ? :kept : :handed in found ? :handed : :none
end
# What the functions of an `unseen` call store into the arrays they are given:
# `:none`, `:handed` where the translation hands the arrays back, `:kept` where it
# does not. `type` gives the type at a path, `nothing` where it is not known.
function _jax_unseen_stores(type, unseen::_JaxUnseen, memo)
    T = unseen.into === nothing ? nothing : type(unseen.into)
    (_jax_type_callee(T) !== nothing || T isa Type && T <: Union{Number,Nothing,Function}) && return :none
    unknown(p) = p === _JAX_SHOWN_WRITER || p !== _JAX_NAMED_WRITER && type(p) === nothing
    own = unseen.head === nothing ? :none : unknown(unseen.head) ? :kept : _jax_type_stores(type(unseen.head), memo)
    given = Any[p === _JAX_NAMED_WRITER ? :handed : unknown(p) ? :kept : _jax_type_stores(type(p), memo) for p in unseen.given]
    (own === :kept || _any_of(g -> g === :kept, given)) && return :kept
    _any_of(g -> g === :handed, given) || return own
    unseen.named || unseen.head !== nothing && !(_jax_type_callee(type(unseen.head)) isa _JaxLambda) ? :handed : :kept
end
Base.@nospecializeinfer function _jax_type_stores(@nospecialize(T), memo)
    f = _jax_type_callee(T)
    f isa _JaxLambda && return isempty(_jax_lambda_writes(f, memo)) ? :none : :kept
    f === nothing || return _jax_writes_arguments(f, memo) ? :handed : :none
    found = Symbol[_jax_type_stores(t, memo) for t in _jax_held_types(T)]
    :kept in found ? :kept : :handed in found ? :handed : :none
end

# This statement's stores through `a` and through `b` were made by one call, which
# gives both the array as it leaves it. Neither lacks the other's, and a name
# that takes the whole array of `a` needs nothing from `b`.
function _jax_one_store!(w, a, b)
    from(m, s) = m.site === w.site && m.written === s
    whole(m) = from(m, a) && all(((l, up),) -> l.sure && (!up || l.kind in (:same, :shape, :flip)), m.steps)
    for (name, list) in w.state.missed
        alone = name === a || name === b || any(whole, list)
        filter!(m -> !(name === a && from(m, b) || name !== a && alone && from(m, name === b ? a : b)), list)
    end
end

# The links that lead from the array of the name `from` to that of `to`, each
# with whether it is taken from the part to the whole; `nothing` where they share
# no array. Two entries of a list, or two columns, are apart where that is certain.
# `without` is a link, and `around` are names, that the way does not take.
function _jax_names_path(w, from::Symbol, to::Symbol, without = nothing, around = ())
    from === to && return Tuple{_JaxLink,Bool}[]
    seen, queue = Set{Symbol}((from,)), Any[(from, Tuple{_JaxLink,Bool}[])]
    while !isempty(queue)
        name, steps = popfirst!(queue)
        for l in sort(w.state.links; by = l -> !l.sure)
            up = l.part === name
            up || l.whole === name && l.kind !== :captured || continue
            other = up ? l.whole : l.part
            (other in seen || other in around) && continue
            without === nothing || _jax_link_key(l) != without || continue
            !up && _any_of(((o, u),) -> u && o.whole === name && _jax_links_apart(o, l), steps) && continue
            path = Tuple{_JaxLink,Bool}[steps; (l, up)]
            other === to && return path
            push!(seen, other)
            push!(queue, (other, path))
        end
    end
    nothing
end
# How the parts of a list or a record that it has at the places `l` and `o` share an array.
# `r[1]` and `r[k]` may be one place, which is no array at two: `around` are names of `r`.
function _jax_path_between(w, l::_JaxLink, o::_JaxLink, around = ())
    path = _jax_names_path(w, l.part, o.part, _jax_link_key(o), around)
    path === nothing ? _jax_names_path(w, l.part, o.part, _jax_link_key(l), around) : path
end
# `path`, and what it is through another link of two names on it, or of another name
# of the array: `v` is in two fields of `st = (; p = v, q = v)`.
function _jax_parallel_paths(w, path)
    path === nothing && return ()
    paths = Any[path]
    for (k, (l, up)) in enumerate(path), o in w.state.links
        l.kind !== :same && o.whole === l.whole && o.kind !== :captured && _jax_link_key(o) != _jax_link_key(l) || continue
        others = up ? _jax_names_path(w, l.part, o.part) : _jax_names_path(w, o.part, l.part)
        others !== nothing && _all_of(((s, _),) -> s.kind === :same, others) || continue
        push!(paths, up ? Tuple{_JaxLink,Bool}[path[1:k-1]; others; (o, up); path[k+1:end]] :
                          Tuple{_JaxLink,Bool}[path[1:k-1]; (o, up); others; path[k+1:end]])
    end
    paths
end
# Whether two parts of one array have no entry in common.
_jax_links_apart(a::_JaxLink, b::_JaxLink) = a.container == b.container &&
    (_jax_disjoint(a.args, b.args) || a.sure && b.sure && _jax_shifted(a.args, b.args) ||
     a.kind === :field && b.kind === :field && a.args != b.args)

# The ways in which the list, the record or the view `n`, written as `ex`, has one array
# at two places: `[a, a]`, `(; u = a, v = view(a, 1:2))` or `view(m, :, [1, 1])`. Each
# leads from it to the array and back.
function _jax_twice_paths(w, n, ex)
    paths = Vector{Tuple{_JaxLink,Bool}}[]
    down, queue = Dict{Symbol,Vector{Tuple{_JaxLink,Bool}}}(), Symbol[n]
    down[n] = Tuple{_JaxLink,Bool}[]
    while !isempty(queue)
        name = popfirst!(queue)
        for l in w.state.links
            up = l.part === name && l.kind === :same
            (up || l.whole === name && l.kind in (:same, :entry, :field)) && !haskey(down, up ? l.whole : l.part) || continue
            down[up ? l.whole : l.part] = _jax_further(down[name], l, up)
            push!(queue, up ? l.whole : l.part)
        end
    end
    back(path) = Tuple{_JaxLink,Bool}[(l, !up) for (l, up) in reverse(path)]
    for l in w.state.links
        l.kind === :view && haskey(down, l.part) && _jax_repeats(w, l.args) || continue
        # The function does not see what `ix` is.
        l = _JaxLink(l.part, l.whole, :view, Any[_jax_repeats(w, Any[i]) ? Expr(:vect, 1, 1) : i for i in l.args], nothing, l.container, false, l.put, l.given)
        push!(paths, append!(_jax_further(_jax_further(down[l.part], l, true), l, false), back(down[l.part])))
    end
    # `r[2] = r[1]`: what is put at one place may have been read at another.
    put = Set{Symbol}(l.part for l in w.state.links if l.kind in (:entry, :field) && l.put && haskey(down, l.whole))
    held = _JaxLink[l for l in w.state.links if l.kind in (:entry, :field) && (l.put || l.part in put) && haskey(down, l.whole)]
    for (i, j) in (isempty(held) ? _jax_same_places_here(w, ex) : ())
        # The array at the two places has no name.
        place(k, some) = _JaxLink(Symbol(n, " has twice"), n, :entry, Any[k == 0 ? some : k], nothing, n, false, true)
        i <= j && push!(paths, Tuple{_JaxLink,Bool}[(place(i, _JAX_SOME_ENTRY), false), (place(j, _JAX_ANOTHER_ENTRY), true)])
    end
    level = isempty(held) ? 3 : _any_of(l -> l.given, held) ? 0 : _jax_own_level(w, ex)
    level == 3 && return paths
    # Another name of `n` has the same entries.
    same(name) = _all_of(((l, _),) -> l.kind === :same, down[name])
    lists = Symbol[name for name in keys(down) if same(name)]
    own(l) = same(l.whole) && l.container === l.whole ? _JaxLink(l.part, n, l.kind, l.args, nothing, n, l.sure, l.put, l.given) : l
    before(l) = own(l).whole === n ? Tuple{_JaxLink,Bool}[] : down[l.whole]
    # A way through another entry of the list, as for `r[2] = vec(r[1])`, only where there is no other.
    for around in (lists, ())
        found = length(paths)
        for (k, l) in enumerate(held), o in held[1:k-1]
            _jax_link_key(o) != _jax_link_key(l) && !(level == 2 && same(l.whole) && same(o.whole)) || continue
            # A store goes on to `_JAX_ANOTHER_ENTRY` from the entry that it is in, and not back.
            between = _jax_path_between(w, o, l, around)
            between === nothing || push!(paths, append!(_jax_further(append!(_jax_further(before(o), own(o), false), between), own(l), true), back(before(l))))
        end
        length(paths) > found && break
    end
    paths
end
# The arguments that have one array at two places by what the caller says.
function _jax_given_twice(w)
    twice = Set{Symbol}(l.part for l in w.links if l.kind === :view && _jax_repeats(w, l.args))
    held = _JaxLink[l for l in w.links if l.kind in (:entry, :field)]
    for (k, l) in enumerate(held), o in held[1:k-1]
        l.whole === o.whole && _jax_link_key(l) != _jax_link_key(o) || continue
        # Whether the two are one array, or parts of one.
        one = Set{Symbol}((l.part,))
        for _ in w.links, c in w.links
            c in held || c.part in one || c.whole in one || continue
            c in held || push!(one, c.part, c.whole)
        end
        o.part in one && push!(twice, l.whole)
    end
    for _ in w.links, l in w.links
        l.part in twice && l.kind in (:entry, :field, :same) && push!(twice, l.whole)
    end
    filter!(in(w.parameters), twice)
end
# What the arguments `names` of a call share, `nothing` where that is nothing:
# `written` are the positions the function may write, and the first `count` of
# the names are arguments. The others are the function's own names, unchanged.
# `spelled_as` are the arguments as they are written: one of them may have one array twice.
function _jax_names_shared(w, names, written, count = length(names), keywords = Symbol[], spelled_as = ())
    links, paths, hidden = Vector{_JaxLink}[], Vector{_JaxLink}[], Symbol[]
    visible(n) = _symbol_in(n, w.known) && !_symbol_haskey(w.unnamed, n) || _any_of(c -> c === n, values(w.counters))
    argument(k) = k <= count ? _jax_argument_name(k) :
        k <= count + length(keywords) ? _jax_argument_name(keywords[k-count]) : names[k]
    # The name of the caller's `n` in the function.
    function inside(n)
        k = findfirst(m -> m === n, names)
        k === nothing || return argument(k)
        _symbol_in(n, hidden) || push!(hidden, n)
        _jax_hidden_name(n)
    end
    spelled(l) = l.sure && l.kind !== :captured && _all_of(n -> _any_of(m -> m === n, names) || visible(n), (l.part, l.whole)) &&
        _all_of(a -> _jax_all_visible(a, visible), l.args) && _jax_store_path(l.container)[1] === l.whole
    # The links of `path`, as the function names what they are between.
    function given(path, name, sure)
        respelled(ex) = _jax_renamed_all(ex, name)
        _JaxLink[_JaxLink(name(l.part), name(l.whole), l.kind, _vector(respelled, Any, l.args), respelled(l.read),
                          respelled(l.container), sure, l.put, true) for (l, _) in path]
    end
    # A name that the function has nothing for. A function that calls itself asks for the same
    # again, which the same names tell.
    arrays = Symbol[]
    function unspelled(n)
        k = findfirst(m -> m === n, names)
        k === nothing || return argument(k)
        _symbol_in(n, arrays) || push!(arrays, n)
        _jax_hidden_name(Symbol("array ", findfirst(a -> a === n, arrays)))
    end
    for j in written, k in eachindex(names)
        (names[j] === nothing || names[k] === nothing) && continue
        if j == k
            for path in (j in eachindex(spelled_as) ? _jax_twice_paths(w, names[j], spelled_as[j]) : ())
                sure = _all_of(((l, _),) -> spelled(l), path)
                push!(links, given(path, sure ? inside : unspelled, sure))
                push!(paths, first.(path))
            end
            continue
        end
        for path in _jax_parallel_paths(w, _jax_names_path(w, names[j], names[k]))
            own = if isempty(path)
                [_JaxLink(argument(k), argument(j), :same, Any[], argument(j), argument(j), true, false, true)]
            elseif _all_of(((l, _),) -> spelled(l), path)
                given(path, inside, true)
            else
                [_JaxLink(argument(k), argument(j), :other, Any[], nothing, argument(j), false, false, true)]
            end
            push!(links, own)
            push!(paths, first.(path))
        end
    end
    isempty(links) ? nothing : _JaxShared(links, paths, hidden, copy(written), keywords, Symbol[])
end
_jax_all_visible(ex, visible) = ex isa Symbol ? visible(ex) || ex in (:(:), :end) :
    ex isa Expr ? ex.head === :call && ex.args[1] isa Symbol && Base.isoperator(ex.args[1]) &&
                  _all_of(a -> _jax_all_visible(a, visible), ex.args[2:end]) : true
# `ex` of a link with each name of the caller as `inside` calls it.
_jax_renamed_all(ex, inside) = ex isa Symbol ? (ex in (:(:), :end, _JAX_SOME_ENTRY, _JAX_ANOTHER_ENTRY) ? ex : inside(ex)) :
    !(ex isa Expr) || ex.head in (:quote, :inert) ? ex :
    ex.head === :call ? Expr(:call, ex.args[1], Any[_jax_renamed_all(a, inside) for a in ex.args[2:end]]...) :
    Expr(ex.head, Any[_jax_renamed_all(a, inside) for a in ex.args]...)

# The links of `shared` between the names of a function's own source, without
# those that `apart` rules out, and the names in it that stand for the caller's.
# `trailing` is the position of the name that takes the trailing arguments as a tuple.
function _jax_given_links(shared::_JaxShared, names, trailing = 0; apart = _ -> false)
    links, hidden = _JaxLink[], Symbol[]
    for (own, path) in _zip(shared.links, shared.paths)
        apart(path) && continue
        for l in own
            for (k, n) in enumerate(names)
                k == trailing || (l = _jax_renamed_given(l, _jax_argument_name(k), n))
                _symbol_in(n, shared.keywords) && (l = _jax_renamed_given(l, _jax_argument_name(n), n))
            end
            l = _jax_trailing_given(l, names, trailing)
            l.part === l.whole && continue
            _any_of(o -> _jax_link_key(o) == _jax_link_key(l), links) || push!(links, l)
        end
    end
    for h in shared.hidden
        n = _jax_hidden_name(h)
        _any_of(l -> n in (l.part, l.whole) || _any_of(a -> _jax_reads_name(a, n), l.args), links) && push!(hidden, h)
    end
    links, hidden
end
function _jax_trailing_given(l::_JaxLink, names, trailing)
    trailing == 0 && return l
    known(n) = n in names || startswith(String(n), "shared ")
    known(l.part) && known(l.whole) && return l
    part, whole = (known(n) ? n : names[trailing] for n in (l.part, l.whole))
    _JaxLink(part, whole, :other, Any[], nothing, whole, false, false, true)
end
function _jax_renamed_given(l::_JaxLink, from, to)
    args = Any[_jax_respelled(a, to, from) for a in l.args]
    _JaxLink(l.part === from ? to : l.part, l.whole === from ? to : l.whole, l.kind, args,
             _jax_respelled(l.read, to, from), _jax_respelled(l.container, to, from), l.sure, l.put, l.given, l.moved)
end

# `f(a, a)`: the function reads one array under two names. Where a store of `f`
# through one of them would be missed under the other, the call says what they
# share (`_JAX_SHARED_CALL`), and the function's own source is completed for it.
Base.@nospecializeinfer function _jax_names_share!(w, call, @nospecialize(f), positional, keywords)
    delete!(w.shared, call)
    together = Tuple{Symbol,Symbol}[]
    isempty(_jax_recorded_sources(f)) && return together
    _jax_returned_arguments!(w.returned, f, w.memo)
    fields = get(_jax_function_facts(w.returned), _jax_fact(f, :fields), ())
    # A loop: the comprehension's condition would be a closure over `f`.
    written = Int[]
    for k in eachindex(positional)
        (_jax_may_write(f, k, w.memo; perhaps = true, w.returned) || _any_of(x -> first(x) == k, fields)) && push!(written, k)
    end
    isempty(written) && return together
    names = Any[a isa Expr ? _jax_names_part!(w, a, k) : a isa Symbol && a in w.known ? a : nothing
                for (k, a) in enumerate(Any[positional; _vector(last, Any, keywords)])]
    shared = _jax_names_shared(w, names, written, length(positional), Symbol[first(k) for k in keywords], positional)
    for j in written, k in written
        j < k && positional[j] isa Symbol && positional[k] isa Symbol && names[j] !== names[k] || continue
        names[j] === nothing || names[k] === nothing || _jax_names_path(w, names[j], names[k]) === nothing ||
            push!(together, (names[j], names[k]))
    end
    if shared !== nothing && _jax_misses_shared(w, f, shared)
        append!(shared.stored, filter(n -> _jax_writes_keyword(w.returned, f, n, w.memo), shared.keywords))
        w.shared[call] = shared
        for n in shared.hidden
            _jax_names_value!(w, n)
            n in values(w.counters) && !(n in w.positions) && push!(w.counted, n)
        end
    end
    _jax_names_prune!(w)
    together
end
Base.@nospecializeinfer _jax_writes_keyword(returned, @nospecialize(f), n, memo) = _jax_fact!(returned, f, :writes_keyword, n) do @nospecialize(f)
    _any_of(_jax_recorded_sources(f)) do (_, body, mod, _, captures)
        callee = _jax_source_callee(mod, captures)
        !isempty(_jax_written_names(body, Set{Symbol}((n,)), callee, memo, _jax_local_writers(body, callee, memo)))
    end
end
# The keywords of a call, `(name, value)`.
function _jax_given_keywords(arguments)
    keywords = Tuple{Symbol,Any}[]
    for a in arguments, k in (Meta.isexpr(a, :parameters) ? a.args : (a,))
        Meta.isexpr(k, :kw, 2) ? push!(keywords, (k.args[1], k.args[2])) :
            Meta.isexpr(a, :parameters) && k isa Symbol && push!(keywords, (k, k))
    end
    keywords
end
# Several calls can each leave the same list with a possible repeated
# entry. In the callee all these paths say just that, with no particular
# index or caller's name. Keep the original paths for checking the call.
function _jax_shared_query(shared)
    paths = shared.links
    if length(paths) > 1 && isempty(shared.hidden)
        name = first(first(paths)).whole
        # A part named by another argument, a known index or a view
        # carries additional information and still needs its own query.
        repeated(path) = length(path) == 2 && path[1].part === path[2].part &&
            startswith(String(path[1].part), "shared array ") &&
            all(l -> l.whole === name && l.container === name && l.kind === :entry &&
                     !l.sure && l.put && l.given && l.read === nothing, path) &&
            path[1].args == Any[_JAX_SOME_ENTRY] && path[2].args == Any[_JAX_ANOTHER_ENTRY]
        all(repeated, paths) && return (shared.written, :repeated, name)
    end
    _jax_shared_key(shared)
end
Base.@nospecializeinfer function _jax_misses_shared(w, @nospecialize(f), shared)
    returned = _jax_function_facts(w.returned)
    key = _jax_fact(f, :shared, Tuple(shared.keywords), string(_jax_shared_query(shared)))
    # A recursive edge adds no store yet. Only callers that saw such an
    # unfinished answer need to reconsider a negative result. Independent
    # calls of the same helper can reuse both answers.
    cycles = get(returned, :shared_cycles, 0)
    if haskey(returned, key)
        answer = returned[key]
        answer === nothing || return answer
        returned[:shared_cycles] = cycles + 1
        return false
    end
    open = get!(() -> Any[], returned, :open_shared)
    # One that gives itself more every time may miss a store.
    count(k -> k.f === key.f, open) > 5 && return true
    returned[key] = nothing
    push!(open, key)
    missed = _any_of(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        trailing = vararg ? length(names) : 0
        own = Symbol[names...]
        _each(n -> _symbol_in(n, own) || push!(own, n::Symbol), shared.keywords)
        links, hidden = _jax_given_links(shared, own, trailing)
        _jax_misses_given(body, own, links, hidden, _jax_source_callee(mod, captures), w.memo; returned,
                          back = Symbol[n for (k, n) in enumerate(names) if k in shared.written])
    end
    pop!(open)
    if missed || isempty(open) || cycles == get(returned, :shared_cycles, 0)
        returned[key] = missed
    else
        delete!(returned, key)
    end
    missed
end
_jax_shared_key(shared) = (shared.written, Any[Any[(_jax_link_key(l), l.sure) for l in own] for own in shared.links])
# Whether a store in `body` is missed under a name because of `links`.
function _jax_misses_given(body, names, links, hidden, callee, memo; options...)
    isempty(links) && return false
    completed = _jax_complete_writes(body, Symbol[names..., map(_jax_hidden_name, hidden)...], callee;
                                     live = names, memo, links, options...)
    missed = Ref(false)
    _jax_each_added(completed) do a
        missed[] |= _jax_missed_by_call(a.missed)
    end
    _jax_each_shared(completed) do shared, _
        missed[] |= _any_of(path -> _any_of(l -> l.given, path), shared.paths)
    end
    missed[]
end
function _jax_each_shared(f, ex)
    ex isa Expr || return
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_SHARED_CALL && f(ex.args[2].value, ex.args[end])
    _each(a -> _jax_each_shared(f, a), ex.args)
end

# `f = w -> ...`, `f(w) = ...` and `function f(w) ... end` define a local function.
function _jax_names_function!(w, ex)
    Meta.isexpr(ex, (:(=), :function), 2) || return
    f, body = ex.args
    if f isa Symbol && body isa Symbol && haskey(w.functions, body)
        union!(get!(() -> Any[], w.functions, f), w.functions[body])
        return
    end
    name, signature = Meta.isexpr(f, :call) ? (f.args[1], f.args[2:end]) :
        Meta.isexpr(body, (:->, :function), 2) ? (f, _jax_parameters(body.args[1])) : return
    Meta.isexpr(f, :call) || (body = body.args[2])
    definition = (filter(a -> !Meta.isexpr(a, :parameters), signature), body)
    name isa Symbol || return
    known = get!(() -> Any[], w.functions, name)
    definition in known || push!(known, definition)
    nothing
end
# A scope hides the name `from`, or shows it again: what the functions call it.
function _jax_rename_functions!(w, from, to)
    haskey(w.functions, from) && (w.functions[to] = pop!(w.functions, from))
    for (name, known) in w.functions
        _any_of(((_, body),) -> _jax_reads_around(body, from), known) || continue
        w.functions[name] = _vector(Any, known) do (parameters, body)
            own = Set{Symbol}()
            _each(p -> _jax_binder_names!(own, Meta.isexpr(p, :kw) ? p.args[1] : p), parameters)
            _symbol_in(from, own) || !_jax_reads_around(body, from) ? (parameters, body) : (parameters, _jax_body_with(w, body, to, from))
        end
    end
end
# `body` with the name `to` for `from`. Its statements are the sites of stores, so the way back
# gives the object that the source has.
function _jax_body_with(w, body, to, from)
    _, made = get!(w.returned, (objectid(body), from, to, :respelled)) do
        (body, _jax_respelled(body, to, from))
    end
    w.returned[(objectid(made), to, from, :respelled)] = (made, body)
    made
end
# Whether `ex` reads an `s` that it does not bind itself, as `for s in v` does.
_jax_reads_around(ex, s::Symbol) = s in _jax_symbols_read!(Symbol[], ex)
_jax_parameters(signature) = Meta.isexpr(signature, :tuple) ? signature.args : Any[signature]
# What the head of a call may be: the local functions of that name, or the
# anonymous one that is written there.
_jax_local_definitions(w, known::Vector{Any}) = known
_jax_local_definitions(w, head) = head isa Symbol ? get(w.functions, head, Any[]) :
    Meta.isexpr(head, :->, 2) ? Any[(_jax_parameters(head.args[1]), head.args[2])] : Any[]
# The names of the parameters, each with its position, then the names around the
# function that its body reads.
function _jax_local_names(w, parameters, body, reaches = (w, n) -> n in w.known && !haskey(w.unnamed, n), functions = false)
    names, positions = Symbol[], Int[]
    for (k, a) in enumerate(parameters)
        for n in sort!(collect(_jax_binder_names!(Set{Symbol}(), Meta.isexpr(a, :kw) ? a.args[1] : a)))
            push!(names, n); push!(positions, k)
        end
    end
    around = Symbol[n for n in _jax_symbols_read!(Symbol[], body, Set{Symbol}(names))
                    if reaches(w, n) && (functions || !haskey(w.functions, n))]
    names, positions, around
end
# A local function is translated once, for every call. One that would miss a
# store for what this call gives it has no translation.
function _jax_names_share_local!(w, call, head, definitions, positional)
    for (parameters, body) in definitions
        length(parameters) == length(positional) && _all_of(p -> p isa Symbol, parameters) || continue
        written = _jax_head_writes(w, head)
        isempty(written) && continue
        names, _, around = _jax_local_names(w, parameters, body)
        arguments = Any[a isa Expr ? _jax_names_part!(w, a, k) : a isa Symbol && a in w.known ? a : nothing
                        for (k, a) in enumerate(positional)]
        given = Any[arguments; around]
        shared = _jax_names_shared(w, given, written, length(names), Symbol[], positional)
        shared === nothing && continue
        links, hidden = _jax_given_links(shared, names)
        _jax_misses_given(body, Symbol[names..., around...], links, hidden, w.callee, w.memo; back = Symbol[],
                          w.returned, writers = copy(w.writers)) || continue
        list = _jax_added_stores!(w, w.site)
        for path in shared.paths
            j = isempty(path) ? given[first(written)] : nothing
            name = j isa Symbol ? j : isempty(path) ? call : last(path).part
            m = _JaxMissed(w.site, name isa Symbol ? name : :array, [(_jax_unsure(l), true) for l in path], true, nothing)
            _any_of(a -> a.call == call && _jax_missed_key(a.missed) == _jax_missed_key(m), list) ||
                push!(list, _JaxAddedStore(m.written, m.written, false, nothing, m, false, call))
        end
    end
    _jax_names_prune!(w)
end

# The records that `merge(r, (; a))` or `(; r..., a)` takes fields from, without the
# stores that a function made into those: the new record lacks them until one reads
# the field.
function _jax_put_off!(w::_JaxNamesPass, ex)
    records = Meta.isexpr(ex, :call) && w.callee(ex.args[1]) === merge ? ex.args[2:end] :
        Meta.isexpr(ex, :tuple) ? [a.args[1] for a in _jax_record_items(ex) if Meta.isexpr(a, :...)] : Any[]
    by_function(m) = m.field !== nothing && (isempty(m.steps) || m.steps[1][1].part === _JAX_NEW_NAME)
    put_off = Pair{Symbol,Vector{_JaxMissed}}[]
    for r in unique(records)
        list = r isa Symbol ? filter(by_function, get(w.state.missed, r, _JaxMissed[])) : _JaxMissed[]
        isempty(list) && continue
        filter!(!by_function, w.state.missed[r::Symbol])
        push!(put_off, r => list)
    end
    put_off
end
# The names around `ex` that it gives another value. The names of a loop, a generator and a `let`
# are their own, and a function gives a value where it is called.
_jax_rebound_names(ex) = _jax_rebound_names!(Set{Symbol}(), ex)::Set{Symbol}
function _jax_rebound_names!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert, :->, :function) && return names
    if ex.head in (:generator, :filter, :for, :let)
        looped = ex.head in (:generator, :filter)
        own, inner = Set{Symbol}(), _jax_rebound_names(ex.args[looped ? 1 : 2])::Set{Symbol}
        _each(a -> _jax_own_names!(names, own, inner, a), looped ? ex.args[2:end] : ex.args[1:1])
        union!(names, setdiff!(inner, own))
        return names
    end
    (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && (ex.args[1] isa Symbol || Meta.isexpr(ex.args[1], (:tuple, :(::)))) &&
        _jax_binder_names!(names, ex.args[1])
    _each(a -> _jax_rebound_names!(names, a), _jax_tuple_items(ex))
    names
end
# `own`: the names that `a`, one of the `i = xs` of a loop or a `let`, makes. `inner`: those that its body gives a value.
function _jax_own_names!(names::Set{Symbol}, own::Set{Symbol}, inner::Set{Symbol}, a)
    a isa Symbol && return push!(own, a)
    a isa Expr || return
    a.head === :filter && _jax_rebound_names!(inner, a.args[1])
    a.head in (:block, :filter) && return _each(b -> _jax_own_names!(names, own, inner, b), a.head === :filter ? a.args[2:end] : a.args)
    Meta.isexpr(a, :(=), 2) || return
    _jax_rebound_names!(names, a.args[2])
    Meta.isexpr(a.args[1], (:call, :where)) || _jax_binder_names!(own, a.args[1])
end
# The places that an assignment to `t` writes: `rows[1]` and `k` of `(rows[1]::V, k)`.
_jax_targets(t) = Meta.isexpr(t, (:tuple, :parameters)) ? Any[b for a in t.args for b in _jax_targets(a)] :
    Meta.isexpr(t, (:(::), :..., :kw)) ? _jax_targets(t.args[1]) : Any[t]
# Whether `ex` may put another array in place of the one that `target` is, `rows[i]`.
function _jax_replaces_entry(w, ex, target)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :function)) || return false
    root, depth = _host_ref_depth(target)
    same(b) = b === root || b isa Symbol && _any_of(l -> l.part === b && l.whole === root || l.part === root && l.whole === b, w.state.links)
    apart(t) = t.args[1] == target.args[1] && length(t.args) == length(target.args) == 2 && t.args[2] isa Int && target.args[2] isa Int && t.args[2] != target.args[2]
    replaces(t) = Meta.isexpr(t, :ref) && ((b, n) = _host_ref_depth(t); n <= depth && same(b)) && !apart(t)
    Meta.isexpr(ex, :(=), 2) && _any_of(replaces, _jax_targets(ex.args[1])) || _any_of(a -> _jax_replaces_entry(w, a, target), ex.args)
end
# `v[2:3] .= (v = a; 1.0)` stores into the array that `v` was before.
_jax_check_target!(ex, target, dotted, renamed) = dotted && target isa Symbol && _any_of(n -> n === target, renamed) &&
    _jax_error("`", ex, "` stores into `", target, "`, which its right side gives another value: compute the right side first")
function _jax_names_assignment!(w::_JaxNamesPass, ex)
    lhs, rhs = ex.args
    while Meta.isexpr(lhs, :(::))
        lhs = lhs.args[1]
    end
    ex.head === :(=) && _jax_names_function!(w, Expr(:(=), lhs, rhs))
    Meta.isexpr(lhs, :call) && return
    # Nothing reads the value that such a name had in the pass before.
    _jax_names_argument(ex) && !_jax_reads_name(rhs, lhs) && _jax_names_has(w, lhs) && _jax_names_bind!(w, [lhs], [_JaxLink[]])
    dotted = _jax_dotted_store(ex)
    lacks = lhs isa Symbol && ex.head === :(=) ? _jax_put_off!(w, rhs) : Pair{Symbol,Vector{_JaxMissed}}[]
    # `a .+= bump!(a)` is `a .= a .+ bump!(a)`: the call writes what is added to.
    # `v[k[1]:3] .= bump!(k)` has the index as it was before the call. An index that has a name
    # from an earlier pass, `v[value:3]`, has it already.
    before = ex.head === :(=) ? nothing : _jax_before_stores(w, Any[rhs], 1)
    plain = ex.head === Symbol(".=")
    plain || _jax_note_argument!(w, before, 1, lhs)
    before === nothing || !Meta.isexpr(lhs, :ref) || _each(lhs.args[2:end]) do i
        i isa Expr && _each(n -> n === lhs.args[1] && !plain || startswith(String(n), _JAX_ARGUMENT_VALUE) || _jax_note_argument!(w, before, 1, n), sort!(collect(_jax_read_entries!(Set{Symbol}(), i, w.callee))))
    end
    _jax_names_read!(w, rhs)
    _jax_check_order!(w, ex, before)
    if ex.head !== :(=) && Meta.isexpr(lhs, :ref) && rhs isa Expr
        # `v[i:3] .= (i = 2; 9.0)`
        renamed = collect(_jax_rebound_names(rhs))
        root = first(_host_ref_depth(lhs))
        _jax_check_target!(ex, root, dotted, renamed)
        # `rows[1] .= (rows[1] = a; 1.0)` fills the row that was there.
        dotted && !_any_of(i -> i === :(:) || Meta.isexpr(i, :call) && _jax_colon_name(i.args[1]), lhs.args[2:end]) &&
            _jax_replaces_entry(w, rhs, lhs) && _jax_check_target!(ex, root, dotted, (root,))
        _any_of(i -> i isa Symbol ? dotted && i in renamed : _any_of(n -> _jax_reads_name(i, n), renamed), lhs.args[2:end]) &&
            (w.unordered[ex] = true)
    end
    dotted && lhs isa Symbol && _jax_check_target!(ex, lhs, dotted, collect(_jax_rebound_names(rhs)))
    if lhs isa Symbol && !dotted
        ex.head === :(=) || _jax_names_value!(w, lhs)
        if _symbol_in(lhs, w.live) && Meta.isexpr(rhs, :call) && Meta.isexpr(rhs.args[1], :.) &&
                any(a -> a === lhs, rhs.args[2:end])
            written = Set{Symbol}()
            _jax_write_targets!(Set{Symbol}(), written, w.source)
            _symbol_in(lhs, written) && _jax_error("`", ex, "` may return the caller's array through a function field. ",
                "A later write may change that array. Pass the function as a separate argument")
        end
        if Meta.isexpr(rhs, :call, 2) && w.callee(rhs.args[1]) === (+) && _jax_plus_view(w, rhs.args[2])
            written = Set{Symbol}()
            _jax_write_targets!(Set{Symbol}(), written, w.source)
            _each(t -> _jax_write_targets!(Set{Symbol}(), written, first(t)), w.inside)
            _symbol_in(lhs, written) && _jax_error("`", ex, "` may give `", lhs, "` a view. Unary `+` keeps a view ",
                "but copies an array, so a write through this name has no single translation. Use the view directly or take a copy")
        end
        links = ex.head === :(=) ? _jax_names_links(w, _JAX_NEW_NAME, rhs) : _JaxLink[]
        view = ex.head === :(=) && _jax_names_view(w, rhs)
        taken = _JaxMissed[]
        for (r, list) in lacks
            append!(get!(() -> _JaxMissed[], w.state.missed, r), list)
            k = findfirst(l -> l.kind === :rest && l.whole === r, links)
            k === nothing ? _jax_give_stores!(w, r, list) :
                append!(taken, filter(m -> !((m.field isa Int ? m.field : QuoteNode(m.field)) in links[k].args), list))
        end
        _jax_names_bind!(w, [lhs], [links]; stepped = haskey(w.stepped, lhs::Symbol) && _jax_step(ex) !== nothing)
        ex.head === :(=) && _jax_names_twice!(w, lhs, rhs)
        isempty(taken) || _each(m -> _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, lhs::Symbol), m), taken)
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
    union!(w.followed[store]::Set{Symbol}, _jax_names_wholes(w, root))
    whole = dotted && isempty(path) && ex.head === Symbol(".=")
    # `d[k] = v` after `v = d[k]; push!(v, x)`: `d` has the grown vector again.
    if ex.head === :(=) && length(path) == 1 && rhs isa Union{Symbol,Expr} && _symbol_haskey(w.state.missed, root)
        value = _jax_last_value(rhs)
        filter!(w.state.missed[root::Symbol]) do m
            length(m.steps) == 1 && _jax_is_growth(m.site) && m.written === value || return true
            l, up = only(m.steps)
            !(up && l.kind === :entry && l.part === value && l.whole === root && l.container === root && l.args == only(path))
        end
    end
    # `m[:, 1] .= x` leaves nothing of what that column lacks.
    if ex.head === Symbol(".=") && length(path) == 1 && only(path) isa Vector && _all_of(i -> i isa Int || i === :(:), only(path)) && _symbol_haskey(w.state.missed, root)
        filter!(w.state.missed[root::Symbol]) do m
            isempty(m.steps) && return true
            l, up = last(m.steps)
            !(up && l.kind === :view && l.whole === root && l.container === root && l.args == only(path))
        end
    end
    whole ? delete!(w.state.missed, root) :
        _jax_names_value!(w, root, !isempty(path) && first(path) isa QuoteNode ?
                                       first(path).value : nothing;
                          into = length(path) == 1 && only(path) isa Vector ? only(path) : ())
    # `rows[i] = r`: the vector holds the array `r`, not a copy of it. A view is
    # copied: the entries of `rows` are arrays, unless they are views themselves.
    views = _any_of(l -> l.whole === root && l.kind === :entry && l.part in w.state.views, w.state.links)
    _jax_names_store!(w, root, _jax_stored_steps(path, dotted))
    # `@views a[ix] .+= 1` reads the view that it writes, entry by entry; `a[ix] .+= 1` reads a copy.
    dotted && w.views && Meta.isexpr(lhs, :ref) && length(path) == 1 && (ex.head !== Symbol(".=") || _jax_contains(rhs, lhs)) &&
        _jax_check_positions!(w, root, Any[lhs.args[2:end]...])
    if ex.head === :(=) && length(path) == 1 && only(path) isa Vector && (views || !_jax_names_view(w, rhs))
        perhaps = views || _jax_perhaps_view(w, rhs isa Symbol ? filter(l -> l.part === rhs, w.state.links) :
                                                    _jax_names_links(w, _JAX_NEW_NAME, rhs))
        part = _jax_names_part!(w, rhs)
        part === nothing ||
            _jax_push_link!(w, _JaxLink(part, root, :entry, only(path), lhs, root, !perhaps, true))
        # `r[2:3] = r[1:2]` puts arrays of `r` at other places.
        if length(only(path)) == 1 && _jax_written_slice(only(only(path)))
            _jax_reads_name(rhs, root) ? _jax_put_twice!(w, root, rhs) : _jax_put_entries!(w, root, rhs)
        end
        _jax_names_prune!(w)
    elseif ex.head === :(=) && length(path) > 1 && last(path) isa Vector && !_jax_names_view(w, rhs)
        # `g[1][1] = r`: the vector `g[1]` holds `r`.
        part = _jax_names_part!(w, rhs)
        into = part === nothing ? nothing : _jax_names_part!(w, lhs.args[1], :into)
        into === nothing || into === part ||
            _jax_push_link!(w, _JaxLink(part, into, :entry, last(path), nothing, into, false, true))
        _jax_names_prune!(w)
    end
    nothing
end
# The list `r` may now have one of its arrays at two places, by what `ex` puts there.
function _jax_put_twice!(w, r, ex, places = (_JAX_SOME_ENTRY, _JAX_ANOTHER_ENTRY))
    at = first(places) isa Int ? string(" at ", first(places)) : ""
    entry = _jax_unnamed!(w, string("`", ex, "`", at, " of statement ", _jax_site_number(w)))
    _each(place -> _jax_push_link!(w, _JaxLink(entry, r, :entry, Any[place], nothing, r, false, true)), places)
end
# `r = pair(a)` of `pair(u) = [u, u]`: the list has one array twice, and no link says that.
function _jax_names_twice!(w, r, ex)
    Meta.isexpr(ex, :if) || Meta.isexpr(ex, :call) && !_any_of(l -> l.whole === r && l.kind === :entry, w.state.links) || return
    for (i, j) in _jax_same_places_here(w, ex)
        i <= j && _jax_put_twice!(w, r, ex, (i == 0 ? _JAX_SOME_ENTRY : i, j == 0 ? _JAX_ANOTHER_ENTRY : j))
    end
end
# `r[1:2] = p`: the arrays of the list `p` are in `r` now, too.
function _jax_put_entries!(w, r, ex)
    s = _jax_values(w)
    shared = _jax_shared_names(s, _jax_entry_of(w.views ? _jax_viewed(s, ex) : ex))
    shared === nothing && return
    for (j, (n, part)) in enumerate(sort!(collect(shared[1]); by = string))
        n === r && continue
        a = _jax_names_part!(w, _jax_part_spelled(n, part), ("put", j))
        a === nothing || _jax_push_link!(w, _JaxLink(a, r, :entry, Any[_JAX_SOME_ENTRY], nothing, r, false, true))
    end
end
# What the function `f` puts into the lists that it is given: `r[2] = r[1]`.
Base.@nospecializeinfer function _jax_names_put!(w, call, @nospecialize(f), positional, keywords)
    for (k, r) in enumerate(positional)
        r isa Symbol && r in w.known || continue
        for (j, part, places) in _jax_puts_shared(w.returned, f, k, length(positional), w.memo)
            if j == 0 || j == k
                _jax_put_twice!(w, r, call)
            else
                at = j isa Int ? 0 : findfirst(((n, _),) -> n === j, keywords)
                at === nothing && continue
                a = _jax_names_part!(w, _jax_part_spelled(j isa Int ? positional[j] : last(keywords[at]), part), ("put", j, k))
                a === nothing || _each(place -> _jax_push_link!(w, _JaxLink(a, r, :entry, Any[place], nothing, r, false, true)), places)
            end
        end
    end
    _jax_names_prune!(w)
end
# The places at which `ex` certainly puts the one array `v` into the list `r`, in
# `r[1] = v; r[2] = v` or `for k in 1:2; r[k] = v; end`, and leaves it there. One place
# says no more than any.
function _jax_put_places(ex, r, v)
    places = Any[]
    v isa Symbol && Meta.isexpr(ex, :block) && !_jax_rebinds(ex, v) && !_jax_rebinds(ex, r) || return Any[_JAX_SOME_ENTRY]
    for s in ex.args
        puts = _jax_puts_into!(Any[], s, r)
        isempty(puts) && continue
        if s === last(puts) && Meta.isexpr(s.args[1], :ref, 2) && s.args[1].args[2] isa Int
            i = s.args[1].args[2]
            s.args[2] === v ? push!(places, i) : filter!(p -> p !== i, places)
        elseif Meta.isexpr(s, :for, 2) && Meta.isexpr(s.args[1], :(=), 2) && s.args[1].args[1] isa Symbol
            there = _jax_looped_places(s.args[1].args[2])
            _any_of(((list, a),) -> list === r && a === v, _jax_looped_puts(s.args[2], s.args[1].args[1])) ? append!(places, there) :
                filter!(p -> !_any_of(q -> q === p, there), places)
        end
    end
    _unique!(identity, places)
    length(places) > 1 ? places : Any[_JAX_SOME_ENTRY]
end
# What `f` puts into its argument `k` that is no new array: `(position, part)` of an
# argument, 0 for one that it makes and puts there twice, or `(name, part)` of a keyword.
# Last, the places (`_jax_put_places`).
Base.@nospecializeinfer _jax_puts_shared(returned, @nospecialize(f), k, count, memo) = _jax_fact!(returned, f, :puts_shared, k, count) do @nospecialize(f)
    found = Set{Tuple{Union{Int,Symbol},_JaxPart,Vector{Any}}}()
    for (names, s) in _jax_sources_of(returned, f, memo)
        s !== nothing && length(names) == count || continue
        for v in get(s.stored, names[k], Any[])
            places, given = _jax_put_places(s.source, names[k], v), v
            # `b = v; r[1] = b` puts the keyword `v` there.
            for _ in 1:4
                given isa Symbol && !(given in s.unknown) && !(given in names) && length(get(s.values, given, ())) == 1 || break
                given = only(s.values[given])
            end
            given isa Symbol && given in s.unknown && push!(found, (given, _JAX_WHOLE, places))
            _jax_new_put(s, v) && continue
            shared = _jax_shared_names(s, Meta.isexpr(v, :...) ? _jax_entry_of(v.args[1]) : v)
            shared === nothing && continue
            given = [(findfirst(==(n), names), part, places) for (n, part) in shared[1] if n in names]
            isempty(given) ? push!(found, (0, _JAX_WHOLE, places)) : union!(found, given)
        end
    end
    sort!(collect(found); by = string)
end
# Whether the value of `ex` is a view, or a wrapper of one, in every case.
function _jax_names_view(w::_JaxNamesPass, ex)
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
        _symbol_in(name, _JAX_TRANSPARENT_MACROS) || return false
        w.views = views || name === Symbol("@views")
        found = _jax_names_view(w, ex.args[end])
        w.views = views
        return found
    elseif head === :ref
        return w.views && any(_jax_written_slice, ex.args[2:end])
    elseif head === :call && !isempty(_jax_local_definitions(w, ex.args[1]))
        own = ex.args[1] isa Symbol ? pop!(w.functions, ex.args[1]::Symbol) : nothing
        found = all(_jax_local_definitions(w, own === nothing ? ex.args[1] : own)) do definition
            value = _jax_local_value(ex.args[2:end], definition...)
            value !== nothing && _jax_names_view(w, value)
        end
        own === nothing || (w.functions[ex.args[1]] = own)
        return found
    elseif head === :call && length(ex.args) >= 2
        f = w.callee(ex.args[1])
        f === (|>) && length(ex.args) == 3 && return _jax_names_view(w, Expr(:call, ex.args[3], ex.args[2]))
        any(g -> g === f, (view, transpose, adjoint)) && return true
        (any(g -> g === f, (vec, reshape, identity, float)) || f === (+) && length(ex.args) == 2) && return _jax_names_view(w, ex.args[2])
        f === nothing || _jax_returned_arguments!(w.returned, f, w.memo)
        return get(_jax_function_facts(w.returned), _jax_fact(f, :view), false)
    end
    false
end
# Whether one of `links` leads to an array that may be a view.
_jax_perhaps_view(w::_JaxNamesPass, links, seen = Set{Symbol}()) = _any_of(links) do l::_JaxLink
    l.kind in (:view, :flip, :other) && return true
    l.kind in (:same, :shape) && !(l.whole in seen) || return false
    push!(seen, l.whole)
    _jax_perhaps_view(w, filter(o -> o.part === l.whole, w.state.links), seen)
end
# The operand of unary `+` can be a view held in a field, or taken from
# a collection in a loop. A helper sees the same array type for both
# copies and views, so check its actual arguments in the calling scope.
function _jax_plus_view(w, a)
    _jax_names_view(w, a) && return true
    links = a isa Symbol ? filter(l -> l.part === a, w.state.links) : _jax_names_links(w, _JAX_NEW_NAME, a)
    _jax_perhaps_view(w, links) && return true
    _any_of(t -> _symbol_in(first(t), w.state.views), _jax_names_reached(w, _jax_names_links(w, _JAX_NEW_NAME, a))) && return true
    _any_of(links) do l::_JaxLink
        l.kind in (:entry, :field) && any(o -> o.whole === l.whole && o.part in w.state.views, w.state.links)
    end
end
Base.@nospecializeinfer function _jax_plus_arguments(w, @nospecialize(f))
    _jax_fact!(_jax_function_facts(w.returned), f, :unary_plus) do @nospecialize(f)
        indices = Int[]
        function visit(ex, names, callee)
            ex isa Expr && !(ex.head in (:inert, :quote)) || return
            if Meta.isexpr(ex, :call, 2) && callee(ex.args[1]) === (+)
                k = findfirst(==(ex.args[2]), names)
                k === nothing || push!(indices, k)
            end
            # A reduction consumes +q here. Its caller cannot write
            # through the view afterwards.
            if Meta.isexpr(ex, :call, 2) && Meta.isexpr(ex.args[2], :call, 2) &&
                    callee(ex.args[2].args[1]) === (+) && ex.args[2].args[2] in names &&
                    !(ex.args[1] in names) && callee(ex.args[1]) in (sum, prod, length, maximum, minimum)
                return
            end
            _each(a -> visit(a, names, callee), ex.args)
        end
        for (names, body, mod, _, captures) in _jax_recorded_sources(f)
            visit(body, names, _jax_source_callee(mod, captures))
        end
        unique!(indices)
    end
end
# What the links call `ex`, which this statement puts into something it makes: its
# name, or one made up for an array it shares (`r.a`, `view(a, :, 1)`). `place`
# is where in it: two copies, `[copy(a), copy(a)]`, are two arrays.
# With `read`, an iterator is read where it is made, as in `collect(zip(a, b))`.
function _jax_names_part!(w, ex, place = ""; read = false)
    ex isa Symbol && return _jax_names_has(w, ex) ? ex : nothing
    outer = w.place
    w.place = (outer..., place)
    links = read && _jax_iterator(w, ex) ? _jax_held_links(w, _JAX_NEW_NAME, ex, true) : _jax_names_links(w, _JAX_NEW_NAME, ex)
    # Give separate evaluations of a slice separate names, even when they
    # read the same positions. Keep the links to the entries: a slice of a
    # list can still share its arrays. Views keep their original name.
    new(l) = l.kind === :rows || l.whole === _JAX_NEW_NAME ||
             l.kind === :entry && any(_jax_written_slice, l.args)
    copied = _all_of(new, links) ? string(" at ", join(w.place, ", ")) : ""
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
_jax_iterator(w, ex) = Meta.isexpr(ex, :call) && _any_of(f -> f === w.callee(ex.args[1]), (zip, enumerate, pairs))
# The links to what the arguments of `ex` hold: `Dict(zip(names, [a, b]))` has `a` and `b`. A saved
# iterator reads the arrays themselves when it is consumed, including numbers written after it was
# made. One that is `read` at once has given a new collection its elements.
function _jax_held_links(w, name, ex, read)
    links = _JaxLink[]
    for (k, b) in enumerate(ex.args[2:end])
        Meta.isexpr(b, (:parameters, :kw, :...)) && continue
        part = _jax_names_part!(w, Meta.isexpr(b, :generator) ? Expr(:comprehension, b) : b, (:held, k); read)
        part === nothing || push!(links, _JaxLink(name, part, read ? :rows : :other, Any[], nothing, part, false))
    end
    links
end
# The arrays that `s` is a part of and that are part of no other.
function _jax_names_wholes(w::_JaxNamesPass, s::Symbol, seen = Set{Symbol}())
    found = Set{Symbol}()
    push!(seen, s)
    for l in w.state.links
        l.part === s && l.kind !== :captured && !(l.whole in seen) || continue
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
    !isempty(wholes) && _all_of(wholes) do s
        _symbol_haskey(ctx.locals, s) || return false
        a = ctx.locals[s::Symbol]
        !(a.origin isa _JaxRowView || _jax_stored_row(a)) &&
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
function _jax_names_bind!(w, targets, links, outer = nothing; stepped = false)
    before = Dict{Symbol,Symbol}(outer === nothing ? [] : outer)
    # `k = 2` after `f = i -> a[i + k]`: `f` reads the new `k`.
    held = outer === nothing ? filter(l -> l.kind === :captured && !_any_of(t -> t === l.whole, targets) &&
                                           _any_of(a -> _any_of(t -> t === a, targets), l.args), w.state.links) : _JaxLink[]
    for t in targets
        old = _jax_names_rebind!(w, t, stepped)
        outer === nothing && (before[t::Symbol] = old)
    end
    for (t, list) in _zip(targets, links), l in list
        end_name(n) = n === _JAX_NEW_NAME ? t : get(before, n, n)
        # The position of `enumerate` is the new one that is bound here too.
        fits = !_any_of(n -> !(n in values(w.counters)) && _any_of(a -> _jax_reads_name(a, n), l.args), keys(before))
        # `(b, a) = (a, a)`: both share the array `a` named before.
        spelled(ex) = l.whole === _JAX_NEW_NAME ? _jax_respelled(ex, t) :
            _jax_respelled(_jax_respelled(ex, end_name(l.whole), l.whole), t)
        _jax_push_link!(w, _JaxLink(end_name(l.part), end_name(l.whole), l.kind, l.args,
            spelled(l.read), spelled(l.container), l.sure && fits, l.put))
    end
    for l in held
        filter!(o -> !(o.kind === :captured && o.whole === l.whole && o.args == l.args &&
                       (o.part === l.part || !_any_of(a -> a === o.part, l.args))), w.state.links)
    end
    for l in held
        push!(w.state.links, l)
        _any_of(t -> t === l.part, targets) &&
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, l.whole), _JaxMissed(w.site, l.part, [(l, true)], true, nothing))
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

# A name in reach, or one that a scope hides, which a local function may read.
_jax_names_has(w, n::Symbol) = n in w.known || haskey(w.unnamed, n)

# `view(m, :, [1, 1])` has one column at two places: a store into one of them is one into
# the other, and no statement gives them that. Where the source gives the index: that of
# `ix = [1, 1]`, `vcat(1, 1)` and `[1, k]` of `k = 1` too. An index that a kernel is given,
# or computes, is taken to have no position twice.
_jax_repeats(w, args) = _any_of(i -> i isa Union{Symbol,Expr} && !_jax_written_slice(i) && _jax_repeating(_jax_values(w), i), args)
function _jax_repeating(s::_JaxSourceValues, ex, depth = 0)
    depth > 4 && return false
    again(a) = _jax_repeating(s, a, depth + 1)
    ex isa Symbol && return !(ex in s.parameters) && !(ex in s.bound) && _any_of(again, get(s.values, ex, Any[]))
    items = Meta.isexpr(ex, (:vect, :vcat)) ? ex.args : Meta.isexpr(ex, :call) && _jax_known_head(s, ex.args[1]) === vcat ? ex.args[2:end] : Any[]
    _any_of(again, items) || !allunique(filter(!isnothing, Any[_jax_fixed_number(s, i) for i in items])) ||
        !allunique(filter(i -> i isa Symbol, items))
end
# A store through `view(a, ix)` is right only where `ix` has no position twice, and the
# source of an index that a kernel is given or computes does not show that. The statement
# in hand then checks it when it runs (`_jax_positions_apart`).
function _jax_check_positions!(w, whole, args::Vector{Any})
    s = _jax_values(w)
    apart(i) = _symbol_in(i, w.positions) || _jax_plain_index(s, i) || _jax_known_apart(s, i)
    (_all_of(apart, args) || _jax_repeats(w, args)) && return nothing
    list = get!(() -> Tuple{Any,Vector{Any}}[], w.indexed, w.site)::Vector{Tuple{Any,Vector{Any}}}
    _any_of(((a, given),) -> _same_source(a, whole) && given == args, list) || push!(list, (whole, args))
    nothing
end
_jax_contains(ex, part) = ex == part || ex isa Expr && _any_of(a -> _jax_contains(a, part), ex.args)
# An index that a function makes which gives no position twice.
function _jax_known_apart(s, i, depth = 0)
    depth > 4 && return false
    i isa Symbol && return !(i in s.parameters) && !(i in s.bound) && !haskey(s.stored, i) && !haskey(s.inner, i) &&
        haskey(s.values, i) && _all_of(v -> _jax_known_apart(s, v, depth + 1), s.values[i])
    Meta.isexpr(i, :call) && _any_of(f -> f === _jax_known_head(s, i.args[1]), (sortperm, findall, unique, eachindex, axes))
end
# The number that `i` is, `nothing` where the source has none.
function _jax_fixed_number(s, i, depth = 0)
    i isa Int && return i
    i isa Symbol && depth < 4 && !_symbol_in(i, s.parameters) && !_symbol_in(i, s.bound) || return nothing
    values = _symbol_get(s.values, i, Any[])
    length(values) == 1 ? _jax_fixed_number(s, only(values), depth + 1) : nothing
end
function _jax_names_links(w::_JaxNamesPass, name::Symbol, ex)
    link(kind, whole, args, read = ex; sure = !(kind === :view && _jax_repeats(w, args))) =
        whole isa Symbol ? (_jax_names_has(w, whole) ?
            _JaxLink[_JaxLink(name, whole, kind, args, read, whole, sure)] : _JaxLink[]) :
        # An entry of a field, a view of a view: the name it starts from.
        _jax_link_root(w, name, kind, whole, args, read)
    # Another name of a local function holds what that function does.
    ex isa Symbol && haskey(w.functions, ex) && return _JaxLink[
        _JaxLink(l.part, name, :captured, l.args, l.read, name, l.sure, true)
        for l in w.state.links if l.whole === ex && l.kind === :captured]
    ex isa Symbol && return link(:same, ex, Any[])
    # `Vector{Float64}[]` and `()` hold no array.
    ex isa Expr || return _JaxLink[]
    isempty(ex.args) && return _JaxLink[]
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
            values = _unique(Any[_jax_respelled(v, s, n) for v in values for s in spelled])
            # Too many ways to spell it: any array it names may be part of it.
            length(values) > 64 && return _JaxLink[_JaxLink(name, s, :other, Any[], nothing, s, false)
                for s in sort!(collect(w.known)) if !haskey(w.unnamed, s) && !(s in bound) && _jax_reads_name(ex, s)]
        end
        return _unique!(_jax_link_key, _JaxLink[_jax_unsure(l) for v in values for l in _jax_names_links(w, name, v)
                                                if !_symbol_in(l.whole, bound)])
    elseif head === :macrocall
        macro_name = _jax_macro_name(ex)
        macro_name === Symbol("@view") && Meta.isexpr(ex.args[end], :ref) &&
            return link(:view, ex.args[end].args[1], ex.args[end].args[2:end])
        _symbol_in(macro_name, _JAX_TRANSPARENT_MACROS) || return _JaxLink[]
        views = w.views
        w.views = views || macro_name === Symbol("@views")
        links = _jax_names_links(w, name, ex.args[end])
        w.views = views
        return links
    elseif head === :ref && (Meta.isexpr(ex.args[1], :curly) ||
                             ex.args[1] isa Symbol && !_symbol_in(ex.args[1], w.known) && w.callee(ex.args[1]) isa Type)
        # `Vector{Float64}[a, b]` holds the arrays, as `[a, b]` does.
        return _jax_names_links(w, name, Expr(:vect, ex.args[2:end]...))
    elseif head === :ref && length(ex.args) == 1
        # What a `Ref` holds.
        held = only(ex.args)
        return Meta.isexpr(held, :call, 2) && _jax_makes_ref(w.callee(held.args[1])) ? _jax_names_links(w, name, held.args[2]) :
            link(:other, held, Any[], nothing; sure = false)
    elseif head === :ref
        # `rows[[1, 1]]` holds one row twice.
        w.views || length(ex.args) != 2 || !Meta.isexpr(ex.args[2], :vect) || !_all_of(i -> i isa Int, ex.args[2].args) ||
            return _jax_names_links(w, name, Expr(:vect, Any[Expr(:ref, ex.args[1], i) for i in ex.args[2].args]...))
        # Within `@views`, `a[i]` is a view where `i` is a range or a vector.
        slice = _any_of(_jax_written_slice, ex.args[2:end])
        views = w.views && (slice || !_all_of(i -> i isa Int, ex.args[2:end]))
        return link(views ? :view : :entry, ex.args[1], ex.args[2:end],
                    views ? Expr(:call, QuoteNode(slice ? view : Base.maybeview), ex.args...) : ex)
    elseif head === :. && ex.args[2] isa QuoteNode
        key = ex.args[2].value
        links = link(:field, ex.args[1], Any[key isa Symbol ? ex.args[2] : key],
                     ex.args[2].value isa Int ? Expr(:ref, ex.args[1], ex.args[2].value) : ex)
        # A `Pair` holds its two as a tuple does.
        key === :first || key === :second || return links
        return append!(links, map(_jax_unsure, _jax_names_links(w, name, Expr(:., ex.args[1], QuoteNode(key === :first ? 1 : 2)))))
    elseif head === :. && Meta.isexpr(ex.args[2], :tuple) && !_any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), ex.args[2].args)
        elements = _jax_dotted_elements(ex, w.callee)
        return elements === nothing ? _JaxLink[] : _jax_names_links(w, name, Expr(:comprehension, elements))
    elseif head === Symbol("'")
        return link(:flip, ex.args[1], Any[])
    elseif head === :tuple
        return _jax_record_links(w, name, Expr(:tuple, _jax_spread(w, ex.args)...))
    elseif head === :vect && _any_of(a -> Meta.isexpr(a, :...), ex.args)
        # `[a, rest...]` holds `a` and the entries of `rest`.
        return _jax_vector_links(w, name, Any[Meta.isexpr(a, :...) ? a.args[1] : Expr(:vect, a) for a in ex.args])
    elseif head === :vect
        links = _JaxLink[]
        for (k, a) in enumerate(ex.args)
            part = _jax_names_part!(w, a, k)
            part === nothing ||
                push!(links, _JaxLink(part, name, :entry, Any[k], Expr(:ref, name, k), name, true, true))
        end
        return links
    elseif head === :vcat
        return _jax_vector_links(w, name, ex.args)
    elseif head in (:comprehension, :typed_comprehension) && Meta.isexpr(ex.args[end], :generator)
        # `[view(a, :, k) for k in 1:2]`, `[r for r in rows]`: some entry shares it.
        value, iterations... = ex.args[end].args
        if length(iterations) == 1 && Meta.isexpr(only(iterations), :(=), 2) && only(iterations).args[1] isa Symbol &&
                Meta.isexpr(only(iterations).args[2], :vect)
            # `[f(q) for q in [a, b]]` is `[f(a), f(b)]`.
            n, over = only(iterations).args
            _any_of(a -> Meta.isexpr(a, :...), over.args) ||
                return _jax_names_links(w, name, Expr(:vect, Any[_jax_respelled(value, a, n) for a in over.args]...))
        end
        # `[a for k in 1:2]` holds one array twice, and `[rows[order[k]] for k in 1:2]` may.
        apart = true
        for iteration in reverse(iterations)
            Meta.isexpr(iteration, :filter) && (iteration = iteration.args[end])
            Meta.isexpr(iteration, :(=), 2) || return _JaxLink[]
            variable, over = iteration.args
            values = _jax_target_values!(Pair{Symbol,Any}[], variable, _jax_some_element(w.callee, over))
            apart &= any(((n, _),) -> _jax_reads_name(value, n), values)
            for (n, element) in values
                _jax_reads_name(over, n) || (value = _jax_respelled(value, element, n))
            end
        end
        return _jax_vector_links(w, name, Any[Expr(:vect, value)], !(apart && _jax_own_entry(w, value)))
    elseif head === :call && any(a -> Meta.isexpr(a, :...), ex.args[2:end])
        called, args = w.callee(ex.args[1]), _jax_spread(w, ex.args[2:end])
        called === tuple && return _jax_names_links(w, name, Expr(:tuple, args...))
        called === Base.vect && return _jax_names_links(w, name, Expr(:vect, args...))
        _any_of(a -> Meta.isexpr(a, :...), args) && return _jax_splat_links(w, name, ex)
        return _jax_names_links(w, name, Expr(:call, ex.args[1], args...))
    elseif head === :call && !isempty(_jax_local_definitions(w, ex.args[1]))
        return _jax_local_links(w, name, ex)
    elseif head === :-> || head === :function && Meta.isexpr(ex.args[1], (:tuple, :...))
        # A function holds what it reads from around it.
        own = Expr(:->, ex.args...)
        around = last(_jax_local_names(w, _jax_parameters(own.args[1]), own.args[2], (w, n) -> n in w.known, true))
        return _JaxLink[_JaxLink(n, name, :captured, Any[around...], own, name, !haskey(w.unnamed, n), true) for n in around]
    elseif head === :do
        return _jax_names_links(w, name, Expr(:call, ex.args[1].args[1], ex.args[2], ex.args[1].args[2:end]...))
    elseif head === :call && length(ex.args) == 1
        f = w.callee(ex.args[1])
        return f isa _JaxLambda ? _jax_given_function_links(w, name, f, ex) :
            f === nothing ? _jax_hidden_links(w, name, ex) : _JaxLink[]
    elseif head === :call && length(ex.args) >= 2
        f, a, rest = w.callee(ex.args[1]), ex.args[2], ex.args[3:end]
        if f === (|>) && length(rest) == 1
            return _jax_names_links(w, name, Expr(:call, only(rest), a))
        elseif (f === Base.tail || f === Base.front) && isempty(rest)
            fields = _jax_tuple_fields(w, a)
            fields === nothing || isempty(fields) ||
                return _jax_names_links(w, name, Expr(:tuple, (f === Base.tail ? fields[2:end] : fields[1:end-1])...))
            return link(:other, a, Any[], nothing; sure = false)
        elseif f === reverse && isempty(rest) && (fields = _jax_tuple_fields(w, a)) !== nothing
            return _jax_names_links(w, name, Expr(:tuple, reverse(fields)...))
        elseif f === dropdims
            given = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
            return length(given) == 1 ? link(:shape, only(given), Any[]) : _JaxLink[]
        elseif f === map && !isempty(rest)
            # `map(q -> view(q, 1:2), rows)` is `[view(q, 1:2) for q in rows]`.
            names = [Symbol("element ", k) for k in eachindex(rest)]
            return _jax_names_links(w, name, Expr(:comprehension, Expr(:generator, Expr(:call, a, names...),
                [Expr(:(=), n, over) for (n, over) in _zip(names, rest)]...)))
        elseif f === ntuple && length(rest) == 1
            # `ntuple(k -> a, Val(2))` is `(a, a)`.
            count = _jax_written_count(only(rest))
            return _jax_names_links(w, name, count isa Int && 0 <= count <= 16 ? Expr(:tuple, _vector(k -> Expr(:call, a, k), Any, 1:count)...) :
                Expr(:comprehension, Expr(:generator, Expr(:call, a, Symbol("element 1")), Expr(:(=), Symbol("element 1"), Expr(:call, :(:), 1, count)))))
        elseif f === fill || f === filter || f === reverse || f === repeat
            return f === fill || f === repeat ? _jax_vector_links(w, name, Any[f === fill || !Meta.isexpr(a, :vect) ? Expr(:vect, a) : a], true, true) :
                _jax_vector_links(w, name, Any[last(ex.args)])
        end
        f === view || f === Base.maybeview ? (return link(:view, a, rest)) :
            f === vec || f === reshape ? (return link(:shape, a, rest)) :
            f === transpose || f === adjoint ? (return link(:flip, a, Any[])) :
            isempty(rest) && _jax_gives_itself(f) || f === push! || f === append! || f === sizehint! ?
                (return _jax_names_links(w, name, a)) :
            (f === oftype || f === Base.cconvert || f === Base.to_index) && length(rest) == 1 ?
                (return map(_jax_unsure, _jax_names_links(w, name, only(rest)))) :
            # Each is converted to the type they share, which copies one of another type.
            f === promote ? (return map(_jax_unsure, _jax_names_links(w, name, Expr(:tuple, a, rest...)))) :
            f === reim ? (return map(_jax_unsure, _jax_names_links(w, name, Expr(:tuple, Expr(:call, QuoteNode(real), a))))) :
            f === iterate || f === Base.rest ? (return link(:other, a, Any[], nothing; sure = false)) :
            # That of a vector is the vector as a row, and that of a matrix a new one (`_jax_link_apart`).
            f === permutedims && isempty(rest) ? (return link(:shape, a, Any[], Expr(:call, QuoteNode(permutedims), a))) :
            f === Base.vect ? (return _jax_names_links(w, name, Expr(:vect, a, rest...))) :
            f === broadcast ? (return _jax_names_links(w, name, Expr(:., a, Expr(:tuple, rest...)))) :
            f === Base.afoldl && !isempty(rest) ? (return _jax_names_links(w, name, foldl((x, y) -> Expr(:call, a, x, y), rest))) :
            f === float || f === real ? (return link(:same, a, Any[])) :
            # `+a` is a new array of an `Array`, and any other array itself.
            f === (+) && isempty(rest) && _jax_names_view(w, a) ? (return _jax_names_links(w, name, a)) :
            f === conj ? (return link(:same, a, Any[], Expr(:call, QuoteNode(conj), a))) :
            (f === first || f === last) && !isempty(rest) ? (return _jax_vector_links(w, name, Any[a])) :
            f === first ? (return link(:entry, a, Any[1], Expr(:ref, a, 1))) :
            f === last ? (return link(:entry, a, Any[:end], Expr(:ref, a, :end); sure = false)) :
            f === convert && length(rest) == 1 ? (return _jax_names_links(w, name, only(rest))) :
            f === vcat ? (return _jax_vector_links(w, name, Any[a; rest])) :
            f === copy || f === collect && !Meta.isexpr(a, :call) ? (return link(:rows, a, Any[]; sure = false)) :
            f === only ? (return link(:entry, a, Any[1], Expr(:ref, a, 1))) :
            f === getindex ? (return _jax_names_links(w, name, Expr(:ref, a, rest...))) :
            f === tuple ? (return _jax_names_links(w, name, Expr(:tuple, a, rest...))) :
            f === eachrow || f === eachcol ? (return link(:other, a, Any[], nothing; sure = false)) :
            (f === getfield || f === getproperty) && length(rest) == 1 && (only(rest) isa Union{QuoteNode,Int}) ?
                (return _jax_names_links(w, name, Expr(:., a, only(rest) isa Int ? QuoteNode(only(rest)) : only(rest)))) : nothing
        if f === zip || f === enumerate || f === pairs || f === collect && Meta.isexpr(a, :call) || f isa Type && f <: Union{AbstractDict,AbstractSet} && !(Meta.isexpr(a, :call) && a.args[1] === :(=>))
            return _jax_held_links(w, name, ex, !_jax_iterator(w, ex))
        elseif f isa Type && f <: AbstractDict
            return _jax_vector_links(w, name, Any[Expr(:vect, ex.args[2:end]...)])
        elseif f === Pair
            return _jax_names_links(w, name, Expr(:tuple, a, rest...))
        elseif (f === get || f === get!) && length(rest) == 2
            # An entry of a list or a field of a record, or what stands in for it: `get(list, i, b)`
            # or `get(() -> b, list, i)`.
            called = Meta.isexpr(a, (:->, :function), 2) ||
                a isa Symbol && (_symbol_haskey(w.functions, a) || !_symbol_in(a, w.known) && w.callee(a) isa Function)
            list, i = called ? rest : (a, first(rest))
            instead = called ? Expr(:call, a) : last(rest)
            entries = Meta.isexpr(list, :vect) ? (list::Expr).args : nothing
            if entries !== nothing && !_any_of(b -> Meta.isexpr(b, :...), entries)
                i isa Int && return _jax_names_links(w, name, i in eachindex(entries) ? entries[i] : instead)
                return map(_jax_unsure, _JaxLink[l for b in push!(copy(entries), instead) for l in _jax_names_links(w, name, b)])
            end
            entry = i isa QuoteNode ? Expr(:., list, i) : Expr(:ref, list, (Meta.isexpr(i, :tuple) ? i.args : Any[i])...)
            return map(_jax_unsure, _JaxLink[_jax_names_links(w, name, entry); _jax_names_links(w, name, instead)])
        elseif f === parent || f === _readonly_gather || f === LinearAlgebra.symmetric || f === LinearAlgebra.hermitian || _jax_makes_ref(f)
            return link(:other, a, Any[], nothing; sure = false)
        elseif _jax_wraps_arrays(f)
            args = _jax_wraps_arrays(f, AbstractVector) ? _JAX_OF_VECTORS : Any[]
            return _JaxLink[l for b in ex.args[2:end] if b isa Symbol || b isa Expr && !(b.head in (:parameters, :kw))
                            for l in link(:other, b, copy(args), nothing; sure = false)]
        elseif f isa Type && f <: Array && isempty(rest)
            # A copy, which holds the same arrays where its entries are arrays.
            return link(:rows, a, Any[]; sure = false)
        elseif f isa Type && f <: Tuple && isempty(rest)
            return a isa Symbol ? link(:other, a, Any[], nothing; sure = false) : map(_jax_unsure, _jax_names_links(w, name, a))
        elseif f === something || f === coalesce
            # The first that is there.
            there = filter(b -> b !== :nothing && b !== nothing && b !== :missing, Any[a; rest])
            length(there) == 1 && return _jax_names_links(w, name, only(there))
            return map(_jax_unsure, _JaxLink[l for b in there for l in _jax_names_links(w, name, b)])
        elseif f === ifelse && length(rest) == 2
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
        f === nothing && return _jax_hidden_links(w, name, ex)
        f isa _JaxLambda && return _jax_given_function_links(w, name, f, ex)
        _jax_builds_record(f) && return _jax_constructed_links(w, name, f, ex)
        return _jax_returned_links(w, name, f, ex)
    end
    _JaxLink[]
end
# The fields of the tuple `t`: those that it is written with, or for a name that holds one such tuple the
# reads of it, which can outlive the names of its entries. `nothing` where they are not known.
function _jax_tuple_fields(w, t)
    items = t
    if t isa Symbol
        known = _jax_values(w)
        values = get(known.values, t, ())
        length(values) == 1 && !(t in known.parameters) || return nothing
        items = only(values)
    end
    Meta.isexpr(items, :tuple) && !_any_of(p -> Meta.isexpr(p, (:..., :parameters, :(=))), items.args) || return nothing
    t isa Symbol ? Any[Expr(:ref, t, i) for i in eachindex(items.args)] : items.args
end
# The items of a call, a tuple or a list. A splatted tuple gives its fields, not one array called `t...`,
# where they are known. No data-dependent iterable is expanded.
_jax_spread(w, items) = _any_of(a -> Meta.isexpr(a, :...), items) ?
    Any[b for a in items for b in (Meta.isexpr(a, :...) ? something(_jax_tuple_fields(w, only(a.args)), Any[a]) : Any[a])] : items
# The functions of Julia that return their only argument, an array, as it is. `test_jax_library_second_names.jl`
# measures which do.
const _JAX_GIVES_ITSELF = (identity, Base.materialize, Base.values, *, _native_mul, ∘, fetch, Base.notnothing, Base.to_index,
                           Base.rest, typejoin, conj!, htol, ltoh, promote_type, Base.Broadcast.broadcast_shape)
Base.@nospecializeinfer _jax_gives_itself(@nospecialize(f)) = _any_of(g -> g === f, _JAX_GIVES_ITSELF)
# The `n` of `ntuple(f, n)` or `ntuple(f, Val(n))`.
function _jax_written_count(n)
    Meta.isexpr(n, :call, 2) || return n
    f = n.args[1]
    f === :Val || f isa QuoteNode && f.value === Val ? n.args[2] : n
end
# Whether `f` makes an array out of others and reads their memory, as `Diagonal(a)` does: an array type with
# one in a field, and with none but those `of` a kind. No statement hands a store on to one.
Base.@nospecializeinfer function _jax_wraps_arrays(@nospecialize(f), @nospecialize(of = AbstractArray))
    f isa Type && f <: AbstractArray && !(f <: Union{Array,BitArray}) || return false
    T = Base.unwrap_unionall(f)
    (!(T isa DataType) || isabstracttype(T)) && return of === AbstractArray
    bounds = Any[F isa TypeVar ? F.ub : F for F in fieldtypes(T)]
    held = Any[F for F in bounds if F isa Type && (F <: AbstractArray || AbstractArray <: F)]
    !isempty(held) && (of === AbstractArray || _all_of(F -> F <: of, held))
end
# The links of an array made of vectors, such as `Diagonal(v)`: that of a matrix has new ones.
const _JAX_OF_VECTORS = Any[QuoteNode(:vectors)]
Base.@nospecializeinfer _jax_makes_ref(@nospecialize(f)) = f isa Type && f <: Ref
# Whether each step of a comprehension, whose variable is `_JAX_SOME_ENTRY`, has
# an array of its own: `view(a, :, k)`, `rows[k + 1]` or `vec(rows[k])`.
function _jax_own_entry(w, ex)
    ex isa Expr || return false
    head = ex.head
    head === :macrocall && return _jax_own_entry(w, ex.args[end])
    head === :ref && return any(_jax_own_position, ex.args[2:end]) || _jax_own_entry(w, ex.args[1])
    head in (:., Symbol("'"), :(::)) && return _jax_own_entry(w, ex.args[1])
    head === :call && length(ex.args) >= 2 || return false
    f = isempty(_jax_local_definitions(w, ex.args[1])) ? w.callee(ex.args[1]) : nothing
    any(g -> g === f, (view, Base.maybeview, getindex)) &&
        return any(_jax_own_position, ex.args[3:end]) || _jax_own_entry(w, ex.args[2])
    value = _jax_called_value(w, ex, f)
    value === nothing ? _jax_own_entry(w, ex.args[2]) : _jax_own_entry(w, value)
end
_jax_own_position(i) = i === _JAX_SOME_ENTRY || Meta.isexpr(i, :call, 3) && _symbol_in(i.args[1], (:+, :-, :*)) &&
    _any_of(((a, b),) -> _jax_own_position(a) && !_jax_reads_name(b, _JAX_SOME_ENTRY), ((i.args[2], i.args[3]), (i.args[3], i.args[2])))
# What a call of a function of one expression returns, spelled with its arguments.
Base.@nospecializeinfer function _jax_called_value(w, ex, @nospecialize(f))
    definitions = _jax_local_definitions(w, ex.args[1])
    isempty(definitions) && f isa Function &&
        (definitions = Any[(names, body) for (names, body, _, vararg, _) in _jax_recorded_sources(f) if !vararg])
    length(definitions) == 1 || return nothing
    value = _jax_local_value(ex.args[2:end], only(definitions)...)
    # A function that calls itself has no such value.
    value === nothing || ex.args[1] isa Symbol && _jax_reads_name(value, ex.args[1]) ? nothing : value
end
# A vector made of the entries of `parts`: the arrays among them are shared.
# `twice`: more than one entry may be the same array.
function _jax_vector_links(w, name, parts, twice = false, once = false)
    links = _JaxLink[]
    for (i, part) in enumerate(parts), (j, entry) in enumerate(Meta.isexpr(part, :vect) ? part.args : Any[part])
        whole = _jax_names_part!(w, entry, (i, j))
        # `fill(zeros(3), 2)` makes one array, and has it at two places.
        whole === nothing && once && part !== entry && entry isa Expr && (whole = _jax_unnamed!(w, string("`", entry, "` of statement ", _jax_site_number(w))))
        whole === nothing && continue
        # An array among the entries, or the vector the entries are from.
        # `vcat([a], [a])` holds it at two places.
        place = _any_of(l -> l.part === whole && l.kind === :entry, links) ? _JAX_ANOTHER_ENTRY : _JAX_SOME_ENTRY
        push!(links, part === entry ? _JaxLink(name, whole, :rows, Any[], nothing, whole, false) :
            _JaxLink(whole, name, :entry, Any[place], nothing, name, false, true))
        twice && part !== entry || continue
        # Two copies are two arrays, which may hold the same ones. `fill(copy(a), 2)` makes one.
        again = once ? whole : something(_jax_names_part!(w, entry, (i, j, "again")), whole)
        push!(links, _JaxLink(again, name, :entry, Any[_JAX_ANOTHER_ENTRY], nothing, name, false, true))
    end
    links
end
# In `call(f, a) = f(a)` the result can be an array that f captures or
# one of its arguments. Read the actual call for this question only.
# Likewise preserve the distinction between the entries of a fresh array
# (`fill`) and a change of shape that shares storage only for a vector.
Base.@nospecializeinfer function _jax_forwarded_call(w, @nospecialize(f), args)
    _jax_has_source(w.returned, f) || return nothing
    forwarded = _jax_fact!(w.returned, f, :forwarded_call, length(args)) do @nospecialize(f)
        sources = _jax_recorded_sources(f)
        length(sources) == 1 || return nothing
        names, body, mod, vararg, captures = only(sources)
        !vararg && length(names) == length(args) && _jax_default_translation(f) || return nothing
        call = _jax_only_statement(body)
        Meta.isexpr(call, :call) || return nothing
        op = first(call.args)
        callee = op in names ? nothing : _jax_source_callee(mod, captures)(op)
        start = callee === fill || callee === permutedims ? 2 : 1
        which = Int[]
        for a in @view call.args[start:end]
            k = findfirst(n -> n === a, names)
            k === nothing && return nothing
            push!(which, k)
        end
        (start == 2 ? callee : nothing, which)
    end
    forwarded === nothing && return nothing
    direct, positions = forwarded
    direct === nothing || return Expr(:call, QuoteNode(direct), args[positions]...)
    head = args[first(positions)]
    # Only follow a directly supplied definition, never expand recursive
    # chains of higher-order calls.
    callback = w.callee(head)
    isempty(_jax_local_definitions(w, head)) && !(callback isa _JaxLambda) && callback !== identity &&
        !(callback isa Function && _jax_gives_back(w.returned, callback, w.memo, length(positions) - 1) > 0) &&
        !_jax_hidden_function(w, head) && return nothing
    Expr(:call, args[positions]...)
end
# A call whose splatted arguments are not known one by one, `f(a, rest...)`: what it
# returns may share each that `f` may give back.
function _jax_splat_links(w, name, ex)
    f = w.callee(ex.args[1])
    links = _JaxLink[]
    _jax_has_source(w.returned, f) || return links
    found = _jax_returned_arguments!(w.returned, f, w.memo)
    share!(a, given) = isempty(given) ? links :
        append!(links, _jax_shared_links(w, name, a, _all_of(r -> last(r) in (:entries, :copied), given) ? :copied : :shared))
    # The first position that the argument can have: a splatted one may be empty.
    least, splatted = 1, false
    for a in filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
        splat = Meta.isexpr(a, :...)
        splatted |= splat
        share!(splat ? a.args[1] : a, Any[r for r in found if (p = first(r); p isa Int &&
            (p < 0 ? splatted || least >= -p : splatted ? p >= least : p == least))])
        splat || (least += 1)
    end
    _each(((n, a),) -> share!(a, Any[r for r in found if first(r) === n]), _jax_given_keywords(ex.args[2:end]))
    links
end
# A function with a recorded source may return its argument, a view of it or a
# record that holds it. `field`: only this one of the result is meant.
Base.@nospecializeinfer function _jax_returned_links(w, name, @nospecialize(f), ex, field = nothing)
    positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
    _any_of(a -> Meta.isexpr(a, :...), positional) && return _jax_splat_links(w, name, ex)
    # `same(a)` of `same(u) = u` is `a`.
    k = field === nothing ? _jax_gives_back(w.returned, f, w.memo, length(positional))::Int : 0
    k == 0 || return _jax_names_links(w, name, positional[k])
    if length(positional) == length(ex.args) - 1
        call = _jax_forwarded_call(w, f, positional)
        call === nothing || return _jax_names_links(w, name, field === nothing ? call : Expr(:., call, field))
    end
    found = _jax_returned_arguments!(w.returned, f, w.memo)
    itself = filter(r -> last(r) === :shared, found)
    if field === nothing && length(itself) == 1 && !haskey(w.shared, ex)
        k, key, held = only(itself)
        if k isa Int && 0 < k <= length(positional) && key === held === nothing &&
                positional[k] isa Symbol && _jax_names_has(w, positional[k]) &&
                _jax_keeps_argument(w, f, k, length(positional))
            # The same site is walked again for a loop and for each added store.
            flag = get!(() -> _jax_unused_name(w.symbols, "same_array"), w.returned, (:flag, objectid(ex)))
            site = objectid(ex)
            return push!(_jax_result_links(w, name, filter(r -> last(r) !== :shared, found), positional, field, _jax_given_keywords(ex.args[2:end])),
                         _JaxLink(name, positional[k], :returned,
                                  Any[flag, site, k, objectid(first(get(w.returned, (:written_as, site), (ex,))))],
                                  positional[k], positional[k], true))
        end
    end
    _jax_result_links(w, name, found, positional, field, _jax_given_keywords(ex.args[2:end]))
end

# A helper ends with its parameter, which it sometimes replaces by a fresh
# array. Track that choice in the helper itself. Repeating the test in the
# caller would read its operands a second time, possibly after a store.
Base.@nospecializeinfer function _jax_keeps_argument(w, @nospecialize(f), k, count)
    _jax_fact!(w.returned, f, :keeps, k, count) do @nospecialize(f)
        sources = _jax_sources_of(w.returned, f, w.memo)
        length(sources) == 1 || return false
        names, s = only(sources)
        s !== nothing && length(names) == count && !(f isa _CompiledHelper) || return false
        n = names[k]::Symbol
        haskey(s.values, n) && last(_jax_writes_given(s.source, n)) || return false
        _jax_can_track(s, s.source, n, true) && _jax_default_translation(f)
    end
end

# Only plain assignments to this variable can detach it. A binding of
# the same spelling in a nested scope is not such an assignment.
function _jax_can_track(s, ex, n::Symbol, tail = false)
    if Meta.isexpr(ex, :block)
        last = findlast(a -> !(a isa LineNumberNode), ex.args)
        return _all_of(i -> _jax_can_track(s, ex.args[i], n, tail && i == last), eachindex(ex.args))
    end
    tail && return ex === n || Meta.isexpr(ex, :return, 1) && ex.args[1] === n
    ex isa Expr || return true
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] === n
        return !_jax_mentions_head(ex.args[2], :(=)) && _jax_fresh_value(s, ex.args[2])
    elseif ex.head in (:if, :elseif, :while, :&&, :||)
        return _all_of(a -> _jax_can_track(s, a, n), ex.args)
    elseif ex.head === :for
        return !(n in _jax_assigned_names!(Set{Symbol}(), ex.args[1])) &&
            _jax_can_track(s, ex.args[2], n)
    end
    !_jax_mentions_head(ex, :return) && !(n in _jax_assigned_names!(Set{Symbol}(), ex))
end

function _jax_tracking_body(body, n, flag)
    function track(ex)
        ex isa Expr || return ex
        Meta.isexpr(ex, :(=), 2) && ex.args[1] === n &&
            return Expr(:block, ex, Expr(:(=), flag, false), n)
        ex.head === :return && return n
        ex.head in (:block, :if, :elseif, :while, :for, :&&, :||) || return ex
        Expr(ex.head, _vector(track, Any, ex.args)...)
    end
    Expr(:block, track(body), Expr(:tuple, n, flag))
end
# The position of the argument, of `count`, that every call of `f` returns, 0 for none:
# `f` ends with that parameter, or with a call that gives it back, wherever it returns, and
# never gives its name another value. What `f` stores into the array before that stays in it:
# the caller has the array as the call left it under both names (`_jax_writeback!`).
Base.@nospecializeinfer function _jax_gives_back(returned, @nospecialize(f), memo, count)
    key = _jax_fact(f, :gives_back, count)
    haskey(returned, key) && return returned[key]::Int
    # A call of itself says nothing about what it returns.
    returned[key] = 0
    returned[key] = _jax_given_back(returned, f, memo, count)
end
Base.@nospecializeinfer function _jax_given_back(returned, @nospecialize(f), memo, count)
    sources = _jax_has_source(returned, f) ? _jax_sources_of(returned, f, memo) : ()
    # A default argument adds a forwarding method with fewer arguments.
    # Follow the unique method of this arity, including its call to the full one.
    # A Vararg method or a source still being read has no such proof.
    candidate = nothing
    for pair in sources
        last(pair) === nothing && return 0
        length(first(pair)) == count || continue
        candidate === nothing || return 0
        candidate = pair
    end
    candidate === nothing && return 0
    names, s = candidate
    value = _jax_only_statement(s.source)
    value isa Symbol && return something(findfirst(n -> n === value, names), 0)
    # Its own translation may return another array than the one it writes.
    _jax_default_translation(f) || return 0
    agreed(values) = (positions = _unique(Int[position(a) for a in values]); length(positions) == 1 ? only(positions) : 0)
    function position(a)
        a isa Symbol && return haskey(s.values, a) ? 0 : something(findfirst(n -> n === a, names), 0)
        # An entry of a literal tuple is its argument, even after tail.
        if Meta.isexpr(a, :ref, 2) && a.args[2] isa Int
            items, k = a.args
            if Meta.isexpr(items, :call, 2) && _jax_known_head(s, items.args[1]) === Base.tail
                items = items.args[2]
                k += 1
            end
            Meta.isexpr(items, :tuple) && k in eachindex(items.args) &&
                !any(p -> Meta.isexpr(p, (:..., :parameters, :(=))), items.args) && return position(items.args[k])
        end
        # Each arm of an `if` that the function ends with. Without an `else` it may end with `nothing`.
        Meta.isexpr(a, (:if, :elseif)) && return length(a.args) == 3 ? agreed(@view a.args[2:3]) : 0
        Meta.isexpr(a, :block) && return agreed(_jax_returned_values!(Any[], a))
        Meta.isexpr(a, :call) && !_any_of(b -> Meta.isexpr(b, (:parameters, :kw, :...)), a.args) ? through(a) : 0
    end
    function through(call)
        g = _jax_known_head(s, call.args[1])
        g isa Function && !(g isa _JaxLambda) || return 0
        k = _jax_gives_back(returned, g, memo, length(call.args) - 1)
        k == 0 ? 0 : position(call.args[k+1])
    end
    agreed(_jax_returned_values!(Any[], s.source))
end
# The value of a source that has one statement, `nothing` for another one.
function _jax_only_statement(value)
    while Meta.isexpr(value, :block)
        items = filter(a -> !(a isa LineNumberNode), (value::Expr).args)
        length(items) == 1 || return nothing
        value = only(items)
    end
    Meta.isexpr(value, :return, 1) ? value.args[1] : value
end
# `found` are the arguments a result may share, as `_jax_returned_arguments!` has them: the
# position of each, or the name of a keyword.
function _jax_result_links(w, name, found, positional, field = nothing, keywords = ())
    links = _JaxLink[]
    for (k, key, held, how) in found
        if k isa Int && k < 0
            key === nothing || key isa Pair || field === nothing || key == field || continue
            for a in positional[-k:end]
                append!(links, _jax_shared_links(w, name, a, key === nothing && field !== nothing ? :shared : how, field === nothing ? key : nothing))
            end
            continue
        end
        at = k isa Int ? (k <= length(positional) ? k : nothing) : findfirst(((n, _),) -> n === k, keywords)
        at !== nothing && (key === nothing || key isa Pair || field === nothing || key == field) || continue
        given = k isa Int ? positional[at] : last(keywords[at])
        source = held === nothing || key isa Pair ? given : held isa Int ? Expr(:ref, given, held) : Expr(:., given, QuoteNode(held))
        if how !== :shared && !(how === :entries && source isa Symbol && key == field) && (key == field || field === nothing)
            append!(links, _jax_shared_links(w, name, source, how === :inside ? how : :copied, field === nothing ? key : nothing))
            continue
        end
        part = _jax_names_part!(w, source)
        part === nothing && continue
        if key isa Pair
            # `merge(st, (; q))`: every field of the argument but those.
            field in key.second && continue
            field === nothing && (push!(links, _JaxLink(name, part, :rest, copy(key.second), nothing, part, false)); continue)
        end
        # Of a new array of entries, a field is one of those entries (`t, u = rows[1:2]`).
        sliced = how === :entries && key == field
        push!(links, key === nothing || field !== nothing ?
            _JaxLink(name, part, sliced ? :entry : :other, sliced ? Any[:(:)] : Any[], nothing, part, false) :
            _JaxLink(part, name, :field, Any[key], key isa Int ? Expr(:ref, name, key) : Expr(:., name, key), name, false, true))
    end
    links
end
# The links of a value that shares memory with `ex` in a way that no statement follows: with that array, or
# as a new array, the value or its field `key`, with entries from somewhere in it (`:copied`), or as what is
# in such an array (`:inside`). A copy is linked to each array that `ex` may be, and to those that it holds:
# one name for them all would make them one array. An array of numbers shares nothing with what its numbers
# are from (`_jax_link_apart`).
function _jax_shared_links(w, name, ex, how, key = nothing)
    link(part, marks) = _JaxLink(name, part, :other, marks, nothing, part, false)
    if how === :shared
        part = _jax_names_part!(w, ex)
        return part === nothing ? _JaxLink[] : _JaxLink[link(part, Any[])]
    end
    from, held = how === :inside ? (_JAX_IN_COPY, nothing) : (_JAX_COPIED, _JAX_COPY_HOLDS)
    found = ex isa Symbol ? (_jax_names_has(w, ex) ? Any[ex => from] : Any[]) :
        Any[l.part === _JAX_NEW_NAME ? l.whole => from : l.part => held
            for l in _jax_names_links(w, _JAX_NEW_NAME, ex) if l.kind !== :captured]
    _JaxLink[link(part, mark === nothing ? Any[] : key === nothing ? Any[mark] : Any[mark, key]) for (part, mark) in _unique(found)]
end
# A new array of entries of that one, one that may hold that one, and what is in a new array of its entries.
const _JAX_COPIED, _JAX_COPY_HOLDS, _JAX_IN_COPY = QuoteNode(:copied), QuoteNode(:copy_holds), QuoteNode(:in_copy)
# A local function may return an argument or an array around it as well. One of a
# single expression returns that, with the arguments in place of the parameters.
function _jax_local_links(w, name, ex, field = nothing)
    head, arguments = ex.args[1], ex.args[2:end]
    definitions = _jax_local_definitions(w, head)
    # One that calls itself returns what its other calls do.
    own = head isa Symbol ? pop!(w.functions, head::Symbol) : nothing
    links = _JaxLink[]
    for definition in definitions
        value = _jax_local_value(arguments, definition...)
        if value !== nothing
            append!(links, _jax_names_links(w, name, field === nothing ? value : Expr(:., value, field)))
            continue
        end
        parameters, body = definition
        names, positions, around = _jax_local_names(w, parameters, body, _jax_names_has)
        found = get!(w.returned, (:local, w.callee, Tuple(names), Tuple(around), body)) do
            inner = Symbol[names..., around...]
            pass = _JaxNamesPass(w.callee, w.memo, inner, inner, _jax_all_symbols!(Set{Symbol}(inner), body), body;
                                 w.returned, writers = copy(w.writers), functions = copy(w.functions))
            _jax_names_statement!(pass, body, true)
            _jax_returned_through!(Tuple{Int,Any,Any,Symbol}[], pass, inner, body)
        end
        positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), arguments)
        given = Any[around...]
        for (k, key, held, how) in found
            if k > length(names)
                append!(links, _jax_result_links(w, name, [(k - length(names), key, held, how)], given, field))
                continue
            end
            at = positions[k]
            # The array of a parameter `w`, or one within what `(p, q)` or `w...` take.
            whole = at <= length(parameters) && parameters[at] isa Symbol
            for j in (whole ? (at:at) : Meta.isexpr(parameters[at], :...) ? (at:length(positional)) : (at:at))
                append!(links, _jax_result_links(w, name, [whole ? (j, key, held, how) : how in (:entries, :copied) ? (j, key, nothing, :copied) : (j, nothing, nothing, :shared)], positional,
                                                 whole ? field : nothing))
            end
        end
    end
    own === nothing || (w.functions[head] = own)
    length(definitions) == 1 ? links : map(_jax_unsure, links)
end
# The same of a function that this one was given: what it reads around it has no
# name here, so that it is the function itself that shares it.
Base.@nospecializeinfer function _jax_given_function_links(w, name, @nospecialize(f), ex)
    inner = Symbol[f.params..., f.capture_names...]
    pass = _JaxNamesPass(_jax_lambda_callee(f), w.memo, inner, inner, _jax_all_symbols!(Set{Symbol}(inner), f.body), f.body; w.returned)
    _jax_names_statement!(pass, f.body, true)
    given = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
    length(given) == length(f.params) || return _JaxLink[]
    found = _jax_returned_through!(Tuple{Int,Any,Any,Symbol}[], pass, inner, f.body)
    links = _jax_result_links(w, name, filter(r -> r[1] <= length(given), found), given)
    ex.args[1] isa Symbol && any(r -> r[1] > length(given), found) &&
        push!(links, _JaxLink(name, ex.args[1], :other, copy(_JAX_FUNCTION_READS), nothing, ex.args[1], false))
    links
end
# What a function returns that the source does not show, `f(a)` of `f = mk(2.0)` or `mk(2.0)(a)`, may
# share the arguments that it may give back: all, where `mk` does not tell.
function _jax_hidden_links(w, name, ex)
    links, f = _JaxLink[], ex.args[1]
    _jax_hidden_function(w, f) || return links
    values = f isa Symbol && !(f in w.parameters) ? get(_jax_values(w).values, f, Any[]) : Any[f]
    back = isempty(values) ? nothing : _jax_united(v -> _jax_gives_from(v, w.callee, w.returned, w.memo), values)
    for (k, a) in enumerate(filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end]))
        back === nothing || k in back || Meta.isexpr(a, :...) || continue
        part = _jax_names_part!(w, Meta.isexpr(a, :...) ? a.args[1] : a)
        part === nothing || push!(links, _JaxLink(name, part, :other, Any[], nothing, part, false))
    end
    # What it reads around it, which is an array that `mk` was given.
    f isa Symbol && (back === nothing || 0 in back) &&
        push!(links, _JaxLink(name, f, :other, copy(_JAX_FUNCTION_READS), nothing, f, false))
    links
end
_jax_hidden_function(w, f) = _jax_hidden_path(w, f) ||
    Meta.isexpr(f, :call) && _jax_holds_function(f, w.hidden, Set{Symbol}(), w.callee, w.returned)
# The positions of the arguments that the function which is the value of `ex` may give back, with 0 for
# what it reads around it. `nothing` where its source is not seen.
function _jax_gives_from(ex, callee, returned, memo, around = Symbol[])
    if Meta.isexpr(ex, (:->, :function), 2)
        names = Any[Meta.isexpr(p, :(::), 2) ? p.args[1] : p for p in _jax_parameters(ex.args[1])]
        _all_of(n -> n isa Symbol, names) || return nothing
        own = Symbol[names...; setdiff(around, names)]
        body = ex.args[2]
        pass = _JaxNamesPass(callee, memo, own, own, _jax_all_symbols!(Set{Symbol}(own), body), body; returned)
        _jax_names_statement!(pass, body, true)
        found = _jax_returned_through!(Tuple{Int,Any,Any,Symbol}[], pass, own, body)
        return _unique(Int[first(r) <= length(names) ? first(r) : 0 for r in found if last(r) === :shared])
    elseif Meta.isexpr(ex, (:if, :elseif), 3)
        return _jax_united(v -> _jax_gives_from(v, callee, returned, memo, around), ex.args[2:3])
    elseif Meta.isexpr(ex, :block) && !isempty(ex.args)
        return _jax_gives_from(ex.args[end], callee, returned, memo, around)
    elseif Meta.isexpr(ex, :call)
        f = ex.args[1] in around ? nothing : callee(ex.args[1])
        return _jax_has_source(returned, f) ? _jax_made_gives(returned, f, memo) : nothing
    end
    f = ex in around ? nothing : callee(ex)
    _jax_has_source(returned, f) || return nothing
    found = Any[first(r) for r in _jax_returned_arguments!(returned, f, memo) if last(r) === :shared]
    _all_of(k -> k isa Int && k > 0, found) ? _unique(Int[found...]) : nothing
end
# The same of the function that a call of `f` returns.
Base.@nospecializeinfer function _jax_made_gives(returned, @nospecialize(f), memo)
    key = _jax_fact(f, :made_gives)
    haskey(returned, key) && return returned[key]
    # One that calls itself is not seen.
    returned[key] = nothing
    returned[key] = _jax_united(_jax_recorded_sources(f)) do (names, body, mod, _, captures, others)
        callee = _jax_source_callee(mod, captures)
        own = sort!(collect(_jax_rebound_names!(union!(_symbol_set(names), _symbol_set(others)), body)))
        _jax_united(_jax_returned_values!(Any[], body)) do value
            given = value isa Symbol ? _jax_values_of!(Any[], body, value) : Any[]
            isempty(given) ? _jax_gives_from(value, callee, returned, memo, own) :
                _jax_united(v -> _jax_gives_from(v, callee, returned, memo, own), given)
        end
    end
end
# All that `f` gives for the items, `nothing` where it gives `nothing` for one.
function _jax_united(f, items)
    all = Int[]
    for item in items
        part = f(item)
        part === nothing && return nothing
        union!(all, part)
    end
    all
end
# The `args` of a link to a function that reads the array: it has no type to compare.
const _JAX_FUNCTION_READS = Any[QuoteNode(:function)]
# `nothing` where the body is more than assignments and an expression.
function _jax_local_value(arguments, parameters, body)
    names = Any[Meta.isexpr(p, :(::), 2) ? p.args[1] : p for p in parameters]
    length(names) == length(arguments) && all(n -> n isa Symbol, names) &&
        !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), arguments) || return nothing
    # Names that stand for the arguments, which may have a parameter's name.
    given = [Symbol("parameter ", k) for k in eachindex(names)]
    values = Dict{Symbol,Any}(_zip(names, given))
    spelled(ex) = foldl((ex, n) -> _jax_respelled(ex, Symbol("value of ", n), n), sort!(collect(keys(values))); init = ex)
    settled(ex) = foldl((ex, n) -> _jax_respelled(ex, values[n], Symbol("value of ", n)), sort!(collect(keys(values))); init = ex)
    while Meta.isexpr(body, :block)
        statements = filter(s -> !(s isa LineNumberNode), body.args)
        isempty(statements) && return nothing
        for s in statements[1:end-1]
            if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && !_jax_mentions_head(s.args[2], :(=))
                values[s.args[1]] = settled(spelled(s.args[2]))
            else
                bound = _jax_assigned_names!(Set{Symbol}(), s)
                isempty(bound) || return nothing
            end
        end
        body = last(statements)
    end
    any(h -> _jax_mentions_head(body, h), (:->, :function, :let, :generator, :(=), :return, :do)) && return nothing
    body = settled(spelled(body))
    for (k, a) in enumerate(arguments)
        body = _jax_respelled(body, a, given[k])
    end
    body
end
function _jax_link_root(w, name, kind, container, args, read)
    if kind in (:shape, :flip, :view) && !w.views && Meta.isexpr(container, :ref) &&
            _any_of(_jax_written_slice, container.args[2:end])
        # `vec(a[1:2, :])` is one of a new array.
        slice = _jax_names_part!(w, container)
        return slice === nothing ? _JaxLink[] : _JaxLink[_JaxLink(name, slice, kind, args, nothing, slice, false)]
    end
    root, path = _jax_store_path(container)
    Meta.isexpr(root, (:vect, :tuple)) && (root = Expr(root.head, _jax_spread(w, root.args)...))
    if isempty(path) && kind === :field && Meta.isexpr(root, :tuple)
        k = findfirst(isequal(only(args)), _jax_record_keys(root))
        k === nothing || return _jax_names_links(w, name, _labeled_value(_jax_record_items(root)[k]))
    end
    # In `x, y = [a, b]`, y can only come from b. Conversion to the
    # common element type can still copy it. A splat shifts positions. So for `[a, b][2]`.
    if isempty(path) && (kind === :field && Meta.isexpr(root, :vect) || kind === :entry && length(args) == 1 && Meta.isexpr(root, (:vect, :tuple))) &&
            only(args) isa Int && only(args) in eachindex(root.args) &&
            !_any_of(a -> Meta.isexpr(a, (:..., :parameters, :(=), :kw)), root.args)
        return map(_jax_unsure, _jax_names_links(w, name, root.args[only(args)]))
    end
    # `[a, b][k]` is one of the arrays the literal is made of.
    if Meta.isexpr(root, (:vect, :tuple))
        links = _JaxLink[]
        for a in _jax_record_items(root)
            part = Meta.isexpr(a, :...) ? _jax_names_part!(w, only(a.args)) : nothing
            part === nothing || push!(links, _JaxLink(name, part, :other, Any[], nothing, part, false))
            Meta.isexpr(a, :...) || append!(links, map(_jax_unsure, _jax_names_links(w, name, _labeled_value(a))))
        end
        return links
    end
    if root isa Expr
        if kind === :rows
            # A shallow copy keeps the rows of an array that a local
            # function hands back, just as in copy(rows).
            Meta.isexpr(root, :call) && isempty(path) &&
                !isempty(_jax_local_definitions(w, root.args[1])) || return _JaxLink[]
            return _JaxLink[_JaxLink(name, l.whole, :rows, args, nothing, l.whole, false)
                            for l in _jax_local_links(w, name, root) if l.kind === :same]
        end
        isempty(path) && kind === :field && Meta.isexpr(root, :call) &&
            !isempty(_jax_local_definitions(w, root.args[1])) &&
            return _jax_local_links(w, name, root, only(args) isa QuoteNode ? only(args) : QuoteNode(only(args)))
        f = Meta.isexpr(root, :call) ? w.callee(root.args[1]) : nothing
        isempty(path) && kind === :field && f !== nothing && !isempty(_jax_returned_arguments!(w.returned, f, w.memo)) &&
            return _jax_returned_links(w, name, f, root, only(args))
        inner = _jax_names_part!(w, root)
        inner === nothing && return _JaxLink[]
        entry = kind === :entry && isempty(path) && !_any_of(_jax_written_slice, args)
        links = _JaxLink[_JaxLink(name, inner, entry ? :other : kind, args, nothing,
                                  _jax_with_root(container, inner), false)]
        # `f(rows)[1]` of `f(rows) = rows[1:2]` is an entry of `rows`.
        entry && for l in w.state.links
            l.part === inner && l.kind === :entry && _any_of(_jax_written_slice, l.args) &&
                push!(links, _JaxLink(name, l.whole, :other, Any[], nothing, l.whole, false))
        end
        return links
    end
    root isa Symbol && _jax_names_has(w, root) || return _JaxLink[]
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
# `R(a, b)` of a struct holds its arguments, as `(; v = a, s = b)` does. A constructor may copy
# or convert one, so no statement hands a store on.
Base.@nospecializeinfer _jax_builds_record(@nospecialize(f)) = f isa Type && isstructtype(f) &&
    !(f <: Union{AbstractArray,AbstractDict,AbstractSet,Number,AbstractString,Tuple,NamedTuple,Function,Type})
# Whether `R(a, b)` puts its arguments into the fields in their order, as the constructors that
# Julia makes do. One that is written, `R(a, b) = new(b, a)`, may put them anywhere.
Base.@nospecializeinfer function _jax_constructs_in_order(@nospecialize(f))
    n = fieldcount(Base.unwrap_unionall(f))
    found = Method[m for m in methods(f) if m.nargs == n + 1 && !m.isva]
    news(m) = Any[x for ex in Base.uncompressed_ast(m).code if ex isa Expr for x in Any[ex; ex.args] if Meta.isexpr(x, :new)]
    in_order(ex) = length(ex.args) == n + 1 && _all_of(k -> (a = ex.args[k+1]; a isa Core.SlotNumber && a.id == k + 1), 1:n)
    !isempty(found) && _all_of(m -> m.line == found[1].line && m.file === found[1].file, found) &&
        _any_of(m -> !Base.hasgenerator(m) && (made = news(m); length(made) == 1 && in_order(made[1])), found)
end
Base.@nospecializeinfer function _jax_constructed_links(w, name, @nospecialize(f), ex)
    links, T = _JaxLink[], Base.unwrap_unionall(f)
    # Those that may have an array.
    fields = Symbol[fieldname(T, k) for k in 1:fieldcount(T) if !(fieldtype(T, k) isa Type && fieldtype(T, k) <: Union{Number,AbstractString,Symbol})]
    # `into`: the fields that the constructor may put `a` into.
    function hold!(into, a, k)
        part = _jax_names_part!(w, Meta.isexpr(a, :...) ? a.args[1] : a, (:held, k))
        part === nothing || _each(into) do field
            push!(links, Meta.isexpr(a, :...) ? _JaxLink(name, part, :rows, Any[], nothing, part, false) :
                _JaxLink(part, name, :field, Any[QuoteNode(field)], Expr(:., name, QuoteNode(field)), name, false, true))
        end
        nothing
    end
    given, keywords, ordered = Any[], Any[], _jax_constructs_in_order(f)
    _each(a -> Meta.isexpr(a, :parameters) ? append!(keywords, a.args) : push!(Meta.isexpr(a, :kw) ? keywords : given, a), ex.args[2:end])
    each = ordered && length(given) == fieldcount(T) && !_any_of(a -> Meta.isexpr(a, :...), given)
    for (k, a) in enumerate(given)
        hold!(each ? Symbol[fieldname(T, k)] : fields, a, k)
    end
    for (k, a) in enumerate(keywords)
        field, value = Meta.isexpr(a, :kw, 2) ? a.args : (a, a)
        hold!(ordered && field isa Symbol && _symbol_in(field, fields) ? Symbol[field] : fields, value, (:keyword, k))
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
# it, which field of the argument it is, and how they share memory (`_jax_names_reached`). The position `-k` stands for any argument from the
# `k`th on, of a Vararg method. `memo` is that of `_jax_may_write`,
# which asks for these in turn: with one of its own, a function that calls itself
# would be followed without end.
Base.@nospecializeinfer function _jax_returned_arguments!(returned, @nospecialize(f), memo)
    returned = _jax_function_facts(returned)
    haskey(returned, f) && return returned[f]
    # A call of itself adds none.
    found = returned[f] = Tuple{Union{Int,Symbol},Any,Any,Symbol}[]
    f isa Function || return found
    views, fields = Bool[], Tuple{Union{Int,Symbol},Any,Any}[]
    for (names, body, mod, vararg, captures, others) in _jax_recorded_sources(f)
        # The position of the tuple of the trailing arguments.
        trailing = vararg ? length(names) : 0
        own = Symbol[names..., setdiff(others, names)...]
        w = _JaxNamesPass(_jax_source_callee(mod, captures), memo, own, own,
                          _jax_all_symbols!(Set{Symbol}(own), body), body; returned)
        _jax_names_statement!(w, body, true)
        for (k, n) in enumerate(own), name in (n, _jax_caller_name(n))
            k == trailing && continue
            name === n && haskey(w.unnamed, _jax_caller_name(n)) && continue
            given = _JaxMissed[m for (s, m) in w.handed if s === n]
            for m in [_symbol_get(w.state.missed, name, _JaxMissed[]); given]
                m.field === nothing || _jax_entry_lacks(m) ||
                    push!(fields, (k <= length(names) ? k : n, m.field, _jax_missed_container(m)))
            end
        end
        for (k, key, held, how) in _jax_returned_through!(Tuple{Int,Any,Any,Symbol}[], w, own, body, views)
            result = k > length(names) ? (own[k], key, held, how) : k != trailing ? (k, key, held, how) :
                held isa Int && held > 0 ? (k - 1 + held, key, nothing, how) : (-k, key, nothing, how === :copied ? how : :shared)
            result in found || push!(found, result)
        end
    end
    returned[_jax_fact(f, :view)] = !isempty(views) && all(views)
    returned[_jax_fact(f, :fields)] = unique(fields)
    found
end
# Adds what the values of `body`, which `w` has walked, share with `names`.
function _jax_returned_through!(found, w, names, body, views = Bool[])
    for value in _jax_returned_values!(Any[], body)
        push!(views, _jax_names_view(w, value))
        links = _jax_names_links(w, _JAX_NEW_NAME, value)
        for (name, key, field, how) in _jax_names_reached(w, links)
            # `unnamed` spans both arms. One may have put the original array
            # under its caller name while the other still calls it `n`.
            k = findfirst(n -> name === _jax_caller_name(n) || name === n &&
                (!haskey(w.unnamed, _jax_caller_name(n)) || last(_jax_writes_given(body, n))), names)
            k === nothing || (k, key, field, how) in found || push!(found, (k, key, field, how))
        end
    end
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
    elseif Meta.isexpr(ex, (:&&, :||), 2) && _jax_mentions_head(ex, :return)
        # `k == 1 && return a`
        _each(a -> _jax_returned_values!(values, a, false), ex.args)
    elseif Meta.isexpr(ex, (:if, :elseif, :for, :while, :let)) && any(a -> _jax_mentions_head(a, :return), ex.args)
        _each(a -> _jax_returned_values!(values, a, tail && ex.head in (:if, :elseif, :let) && a !== ex.args[1]), ex.args)
    elseif tail
        push!(values, ex)
    end
    values
end
# `x .> 0` is an index that takes several entries.
_jax_written_mask(i) = Meta.isexpr(i, :call) && _symbol_in(i.args[1], (:.>, :.<, :.>=, :.<=, :.==, :.!=, :.≥, :.≤, :.≠, :.!))
# The names of the arrays that `links` of a new name lead to, each with the field
# of that name it is in and the field of the array's name it is, `nothing` for
# any, and how the two share memory: `:entries` where it is known to be a new array of
# entries of that one, as `B[:, 1]` is, `:copied` where it is a new array of entries from
# somewhere in it, as `copy(rows[1])` is, `:inside` where it is in such an array, as
# `copy(rows)[1]` is, else `:shared`. Two arrays in one container share nothing by that.
function _jax_names_reached(w::_JaxNamesPass, links)
    seen = Set{Any}()
    inside(l::_JaxLink) = l.kind in (:field, :entry)
    held(l) = _jax_missing_field(l, true, nothing)
    # Of an array on the way: `:all` where the value, or its field, is that array, `:cast` where it is a
    # view or a reshape of it, `:within` where it is in it, `:entries` where it is a new array of some of its
    # entries, `:copied` and `:inside` as above, else `:part`.
    function taken(l, before)
        l.kind === :same && return before
        if l.kind === :rows
            return before === :all ? :entries : before === :within ? :inside : before === :inside ? before : :copied
        elseif before === :all
            l.kind in (:shape, :flip, :view) && return :cast
            return l.kind === :entry && any(i -> _jax_written_slice(i) || _jax_written_mask(i), l.args) ? :entries : :within
        elseif before === :cast
            return l.kind in (:shape, :flip, :view) ? before : :within
        end
        before === :entries && l.kind !== :field ? :copied : before
    end
    queue = Any[]
    for l in links
        l.kind === :rows && l.part !== _JAX_NEW_NAME && continue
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
            # Not for `[copy(a)]`, which holds the copy.
            l.kind === :rows && (l.part !== name || as === :part) && continue
            if l.part === name
                there = key isa Pair ? (l.kind === :rest ? :rest => union(key.second, l.args) :
                                        l.kind === :same ? key : nothing) :
                    key === nothing && whole && l.kind === :rest ? :rest => l.args : key
                push!(queue, (l.whole, there, whole && l.kind === :same, outward || inside(l),
                              l.kind in (:same, :rows) ? field : held(l), taken(l, as)))
            elseif l.whole === name && !outward
                key isa Pair && l.kind === :field && l.args[1] in key.second && continue
                there = l.kind === :field && (key isa Pair || whole && key === nothing) ? l.args[1] :
                    key isa Pair && l.kind !== :same ? nothing : key
                # An array of numbers and a view of it share nothing with a copy, and one in a list is in its copy.
                push!(queue, (l.part, there, whole && l.kind === :same, false, l.kind === :same ? field : nothing,
                              l.kind === :same || as === :copied ? as : as === :entries && !inside(l) ? :copied : :part))
            end
        end
    end
    _unique((name, key, field, as in (:entries, :copied, :inside) ? as : :shared) for (name, key, _, _, field, as) in seen)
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

_jax_keyword_values(arguments) = _vector(last, Any, _jax_given_keywords(arguments))
_jax_second_parts(lists) = Any[a for places in lists for (_, a) in places]
# The steps to a name and one more, over the link `l`.
_jax_further(steps, l::_JaxLink, up::Bool) = push!(copy(steps::Vector{Tuple{_JaxLink,Bool}}), (l, up))
_jax_other_place(i, j) = i isa Union{Int,QuoteNode} && j isa Union{Int,QuoteNode} && i != j

# A store through the name `s` that gives the entries at `stored` other values
# (`_jax_stored_steps`; `nothing`: any). Every other name of the array lacks it.
# `certain`: it is made whenever the statement runs, as one that a function makes
# in a branch or a loop may not be.
function _jax_names_store!(w::_JaxNamesPass, s::Symbol, stored, inside = Tuple{_JaxLink,Bool}[]; unseen = false, certain = true)
    unseen || push!(w.surely, (w.site, s, false))
    push!(w.stored, s)
    seen = Set{Symbol}((s,))
    start = stored !== nothing && first(stored) isa QuoteNode ? first(stored).value : nothing
    queue = Any[(s, stored, inside, start, false, _jax_goes_inside(stored))]
    _jax_note_stored!(w, s, stored, inside)
    cut, perhaps = _AnyKey[], _AnyKey[]
    # The link each name was reached by, and the names that hold the array in
    # two places (`rows = [a, a]`), where one added store is not enough. Each
    # way there lacks the store on its own: the types may rule out one of them.
    ways, several, visits = Dict{Symbol,_JaxLink}(), Set{Symbol}(), Dict{Symbol,Int}()
    any_entry = stored !== nothing && length(stored) > 1 && first(stored) isa Vector && !_all_of(i -> i isa Int, first(stored))
    while !isempty(queue)
        name, at, steps, field, another, through = popfirst!(queue)
        for l in sort(w.state.links; by = l -> !l.sure)
            up = l.part === name
            up || l.whole === name || continue
            other = up ? l.whole : l.part
            if other in seen
                # From another place of the list, its second name is reached the way back.
                again = another && l.kind === :same
                !again && _any_of(((o, _),) -> _jax_link_key(o) == _jax_link_key(l), steps) && continue
                inside = up ? l.kind in (:entry, :field) : l.kind in (:rest, :rows) && through
                # `r[k] .+= 1` of `r = [a, vec(a)]` is a store into `a` or into `vec(a)`.
                inside |= any_entry && l.kind in (:same, :shape, :flip, :view) && haskey(ways, other) && _symbol_haskey(ways, name) &&
                    ways[other].kind === :entry && ways[name::Symbol].kind === :entry
                (inside || another) && !(haskey(ways, other) && _jax_link_key(ways[other]) == _jax_link_key(l)) || continue
                # Through a copy only where the entries are arrays: the types tell.
                inside && !_any_of(((o, _),) -> o.kind === :rows, steps) && push!(several, other)
                passed = other === s || _any_of(((o, u),) -> (u ? o.whole : o.part) === other, steps)
                # `r = (; p = a, q = a); b = r.p`: from `b` through `r` to `a`, and
                # back to `r` at its other field. So for `v = [a, a]; r = v` and `r[1]`.
                # After `r[k] = r[k-1]` the array read at `k - 1` is at `k` too.
                moved_on = !isempty(steps) && !last(last(steps)) && first(last(steps)).kind === :entry &&
                    first(last(steps)).whole === other && first(last(steps)).args != l.args
                back = again || up && (_jax_one_field(l) || l.args == Any[_JAX_ANOTHER_ENTRY] ||
                                       l.kind === :entry && l.put && (moved_on || _all_of(i -> i isa Int, l.args)))
                passed && other !== s && !back && continue
                _jax_store_reaches(l, at, up) && get(visits, other, 0) < 3 || continue
                visits[other] = get(visits, other, 0) + 1
                way = _jax_further(steps, _jax_unsure(l), up)
                there, at_there = _jax_missing_field(l, up, field), _jax_path_there(l, at, up)
                # A store into the row `q` is one into an entry of the list it is from.
                passed && !back || push!(queue, (other, at_there, way, there, true, through || _jax_goes_inside(at_there)))
                _jax_note_stored!(w, other, at_there, way)
                get(w.unnamed, other, true) &&
                    _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                               _JaxMissed(w.site, s, way, through, other === s && !back ? nothing : there, start))
                # `r[k] .+= 1` of `r = [a, a]`: the store may be at either place, and the other lacks it.
                down = first(first(way))
                other === s && back && any_entry && !last(first(way)) && down.whole === s && down.kind === :entry &&
                    _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, s),
                               _JaxMissed(w.site, s, Tuple{_JaxLink,Bool}[(_jax_unsure(o), !u) for (o, u) in reverse(way)], through,
                                          _jax_missing_field(down, true, nothing), start))
                continue
            end
            reached = _jax_store_reaches(l, at, up)
            # `u` and `v` of `q = [w, w]; u = q[1]; v = q[2]` are one array.
            twin = !up && !reached && l.kind === :entry && !l.put && _jax_other_entry(w, l, at)
            up && l.kind === :view && l.sure && _all_of(((o, u),) -> u && o.sure, steps) && _jax_check_positions!(w, l.container, l.args)
            if !twin && !reached
                # `rows[1] = x` puts another array there: a name of the old one is
                # on its own. `rows[k] = x` may.
                up || _jax_store_on(l, at) !== :replaced ||
                    push!(certain && _jax_same_place(l, at) ? cut : perhaps, _jax_link_key(l))
                continue
            end
            push!(seen, other)
            ways[other] = l
            path_there = _jax_further(steps, twin ? _jax_unsure(l) : l, up)
            there, at_there = _jax_missing_field(l, up, field), _jax_path_there(l, at, up)
            push!(queue, (other, at_there, path_there, there, another, through || _jax_goes_inside(at_there)))
            _jax_note_stored!(w, other, at_there, path_there)
            get(w.unnamed, other, true) || continue
            _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, other),
                       _JaxMissed(w.site, s, path_there, through, there, start))
        end
    end
    # `v = view(a, a[1]:3)` is another part of `a` once `a[1]` changes, and `d[length(a)]`
    # another entry of `d` once `a` grows.
    grows(n) = _jax_is_growth(w.site) && (n === s || haskey(ways, n) && ways[n].kind === :same)
    reads_changed(a) = _any_of(n -> _jax_reads_entries(w, a, n, grows(n)), seen)
    moved(l) = l.kind !== :captured && _any_of(reads_changed, l.args)
    unsure(m) = m.site === w.site && m.written === s &&
        _any_of(((l, up),) -> (up ? l.whole : l.part) in several || !up && moved(l), m.steps) ?
            _JaxMissed(m.site, s, [(_jax_unsure(l), up) for (l, up) in m.steps], m.through, m.field, m.start, m.apart) : m
    if !isempty(several) || _any_of(moved, w.state.links)
        # With its type: `map!` of an unknown list calls `zip` on unknown values.
        for list::Vector{_JaxMissed} in values(w.state.missed)
            _unique!(_jax_missed_key, map!(unsure, list, list))
        end
    end
    _jax_cut_links!(w, cut, perhaps)
    _jax_other_keys!(w, reads_changed)
    for l in w.state.links
        # The other place of the same column in that view.
        l.kind === :view && l.part in seen && _jax_repeats(w, l.args) || continue
        _jax_miss!(get!(() -> _JaxMissed[], w.state.missed, l.part),
                   _JaxMissed(w.site, s, [(_jax_unsure(l), true), (_jax_unsure(l), false)], true, nothing, start))
    end
    for (k, l) in enumerate(w.state.links)
        # `view(a, :, p[1])` stays where it was when `p[1]` changes.
        reads = l.kind === :captured ? Symbol[] : sort!(Symbol[n for n in seen if _any_of(a -> _jax_reads_entries(w, a, n), l.args)])
        if !isempty(reads) && unseen
            # The call may write nothing. What it writes without handing it back
            # leaves the translated index as it was too.
            l = w.state.links[k] = _jax_with_moved(l, Tuple{Any,Symbol,Symbol}[(w.site, s, n) for n in reads])
        end
        (!isempty(reads) && !unseen || _jax_link_key(l) in perhaps) && (w.state.links[k] = _jax_unsure(l))
    end
    nothing
end
# Whether `ex` reads the entries of `s`; with `lengths`, or its length.
_jax_reads_entries(w, ex, s, lengths = false) = ex === s || ex isa Expr && !(ex.head in (:quote, :inert)) &&
    any(ex.args) do a
        !(!lengths && a === s && ex.head === :call && any(g -> g === w.callee(ex.args[1]), _JAX_SHAPE_READERS)) &&
            _jax_reads_entries(w, a, s, lengths)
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
# The steps to the entries that a store gives other values: `b[1] = y` puts another
# array at `b[1]`, one step, and `b[1] .= y` writes every entry of the array there, two.
# `path` is that of the target. `c[1:2] .= x` stores entries of `c`; `c[k] .= x` may
# store into the entry `c[k]`.
function _jax_stored_steps(path, dotted)
    slice = !isempty(path) && last(path) isa Vector && _any_of(_jax_written_slice, last(path))
    dotted && !slice ? push!(Any[path...], Any[:(:)]) : path
end
# Whether such a store goes into an entry of the array that the steps are from.
_jax_goes_inside(at) = at === nothing || length(at) > 1
# The steps from the whole of a link to its part, or to what a view or a copy is of:
# `r.a[1]` is at `a` and then at `1`. `nothing` where the source does not show them.
function _jax_link_steps(l::_JaxLink)
    root, path = _jax_store_path(l.container)
    root === l.whole || return nothing
    # `(p, (q, r)) = t` reads `q` at the places 2 and 1.
    steps = Any[step isa QuoteNode && step.value isa Int ? Any[step.value] : step for step in path]
    l.kind === :field && push!(steps, l.args[1] isa Int ? Any[l.args[1]] : l.args[1])
    l.kind in (:entry, :view) && push!(steps, l.args)
    steps
end
_jax_new_vector(l::_JaxLink) = l.kind === :rows || l.kind === :entry && _any_of(_jax_written_slice, l.args)
# What a store at `at` of the whole does to the part: it may write into the part's
# array (`:inside`), puts another array where the part was read (`:replaced`), so that the
# part keeps what it has, or is elsewhere (`:apart`).
function _jax_store_on(l::_JaxLink, at)
    steps = _jax_link_steps(l)
    (at === nothing || steps === nothing) && return :inside
    for (k, step) in enumerate(steps)
        s, own = at[k], k == length(steps) && l.kind in (:entry, :view)
        s === _JAX_ANYWHERE && return :inside
        (_jax_steps_apart(s, step) || own && l.sure && _jax_shifted(s, step)) && return :apart
        k == length(at) && return own && l.kind === :view ? :inside : :replaced
    end
    # `copy(b)` holds the arrays of `b`, at places of its own.
    l.kind === :rows && length(at) == length(steps) + 1 && last(at) !== _JAX_ANYWHERE ? :apart : :inside
end
# A field's name says nothing about its place: `(p, q) = r` of `r = (; a, b)`.
_jax_steps_apart(s, t) = s isa Vector ? t isa Vector && _jax_disjoint(s, t) : s isa QuoteNode && t isa QuoteNode && s != t
# Whether the part was read at `at`, or within it. The names in the steps of a link that is
# not sure may have other values by now.
function _jax_same_place(l::_JaxLink, at)
    steps = _jax_link_steps(l)[eachindex(at)]
    steps == at && (l.sure || _all_of(step -> step isa QuoteNode || _all_of(i -> i isa Int, step), steps))
end
# Whether a store at `at` of the whole reaches the part, or the other way (`up`).
function _jax_store_reaches(l::_JaxLink, at, up)
    l.kind === :captured && return up
    l.kind === :rest && return at === nothing || !(first(at) in l.args)
    up || return _jax_store_on(l, at) === :inside
    # `a[1:2]` is a new vector, of the same rows where `a` holds arrays.
    !_jax_new_vector(l) || _jax_goes_inside(at)
end
# Whether a store into one entry of a list is into the entry of `l` too: one array is at both.
function _jax_other_entry(w, l::_JaxLink, at)
    steps = _jax_link_steps(l)
    at !== nothing && steps !== nothing && length(at) > length(steps) || return false
    s = at[length(steps)]
    _any_of(((i, j),) -> i == 0 || s == Any[i] && l.args == Any[j], _jax_same_places_here(w, l.container))
end
_jax_disjoint(a, b) = a isa AbstractVector && length(a) == length(b) &&
    any(((i, j),) -> _jax_apart(i, j), _zip(a, b))
# Whether two written positions, or ranges of them, have none in common.
function _jax_apart(i, j)
    (a, b), (c, d) = _jax_written_range(i), _jax_written_range(j)
    a !== nothing && c !== nothing && (b < c || d < a)
end
_jax_written_range(i) = i isa Int ? (i, i) :
    Meta.isexpr(i, :call, 3) && i.args[1] === :(:) && i.args[2] isa Int && i.args[3] isa Int && i.args[2] <= i.args[3] ? (i.args[2], i.args[3]) : (nothing, nothing)
# `rows[k + 1]` is not `rows[k]`, as long as `k` is the same (a sure link).
_jax_shifted(a, b) = a isa Vector && length(a) == length(b) && any(_zip(a, b)) do (i, j)
    from(i, j) = Meta.isexpr(i, :call, 3) && _symbol_in(i.args[1], (:+, :-)) && _same_source(i.args[2], j) && i.args[3] isa Int && i.args[3] != 0
    from(i, j) || from(j, i)
end
# The steps of the store from the other end of the link, `nothing` where they are not known.
function _jax_path_there(l::_JaxLink, at, up)
    l.kind === :rest && return at
    steps = _jax_link_steps(l)
    (steps === nothing || l.kind in (:captured, :other)) && return nothing
    # The entries of a view, and of `vec(a)`, have other places than in the whole.
    moved = l.kind in (:view, :shape, :flip) || _jax_new_vector(l)
    if up
        # In one column of a matrix or one entry of a list, wherever in that it is.
        l.sure || !(l.kind in (:entry, :view)) || _all_of(i -> i isa Int, l.args) || (steps[end] = Any[_JAX_STORED_ENTRY])
        at === nothing && return isempty(steps) ? nothing : push!(steps, _JAX_ANYWHERE)
        moved || return _push_each!(steps, at)
        l.kind === :view || l.kind === :entry || push!(steps, Any[_JAX_STORED_ENTRY])
        return _push_each!(steps, (at::Vector{Any})[2:end])
    end
    (at === nothing || _any_of(k -> at[k] === _JAX_ANYWHERE, 1:min(length(steps) + 1, length(at)))) && return nothing
    rest = (at::Vector{Any})[length(steps)+1:end]
    moved || return rest
    l.kind === :view || l.kind === :entry || popfirst!(rest)
    pushfirst!(rest, Any[_JAX_STORED_ENTRY])
end
# A nested path alone does not establish sharing. `x[at] .= v` may have
# two steps too, but writes into `x` itself even for a vector of numbers.
function _jax_note_stored!(w::_JaxNamesPass, n::Symbol, at, steps)
    w.reached === nothing && return
    entry = false
    if !isempty(steps)
        l, up = last(steps)
        entry = up && l.kind === :entry && l.container === n
    end
    push!(get!(() -> Set{Any}(), w.reached, n), (at, entry))
    nothing
end

# An added statement in its place among the others.
function _jax_names_added!(w, a::_JaxAddedStore)
    a.index && return
    list = get(w.state.missed, a.name, nothing)
    if a.statement !== nothing
        outer, w.adding = w.adding, a
        _jax_names_value!(w, a.source)
        w.adding = outer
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
        list === nothing || isempty(a.missed.steps) && !(_jax_lacks_key(a.name, a.missed) in w.read) || filter!(m -> _jax_missed_key(m) != _jax_missed_key(a.missed), list)
    else
        delete!(w.state.missed, a.name)
    end
    nothing
end

# Adds the statements that give `name` the store it lacks: one for each step
# from the written name, or an error where a step has no spelling. A read in
# the statement of the store itself comes before any of them.
function _jax_add_store!(w::_JaxNamesPass, name, m::_JaxMissed)
    # Through a view whose index may be another one since: refused where it is.
    for (l, _) in m.steps, (site, s, n) in l.moved
        calls = _jax_added_stores!(w, site)
        _any_of(o -> o.index && o.name === s && o.source === n, calls) ||
            push!(calls, _JaxAddedStore(s, n, false, nothing, _JaxMissed(site, s, Tuple{_JaxLink,Bool}[], true, nothing),
                                        false, nothing, nothing, _JaxMissed[], true))
    end
    list = _jax_added_stores!(w, m.site)
    stores = _JaxAddedStore[]
    from, field = m.written, m.start
    for (k, (l, up)) in enumerate(m.steps)
        # The call already hands back this argument. Its entry link only tests the type.
        up && l.part === _JAX_NEW_NAME && continue
        to = up ? l.whole : l.part
        field = _jax_missing_field(l, up, field)
        spelled = _jax_step_store(w, l, up, from, to)
        if spelled === nothing
            empty!(stores)
            break
        end
        statement, partial = spelled
        push!(stores, _JaxAddedStore(to, from, partial, statement,
            _JaxMissed(m.site, m.written, m.steps[1:k], m.through, field, m.start, m.apart),
            all(((l, _),) -> !(l.kind in (:entry, :rows)) || !isempty(l.args) &&
                    all(i -> i isa Int || _symbol_in(i, w.positions) ||
                             _any_of(counter -> counter === i, values(w.counters)), l.args),
                m.steps[1:k])))
        from = to
    end
    # `f(p, q)` that writes both of two columns gives the matrix each.
    called(m) = (m.site, m.written) in w.called
    copied(m) = any(((l, _),) -> l.kind === :rows, m.steps)
    known = !copied(m) && any(a -> a.name === name && !a.index && !copied(a.missed) && !(a.statement !== nothing && a.partial && called(a.missed) &&
                                          called(m) && a.missed.written !== m.written), list)
    if isempty(stores) || known
        # One statement cannot give a name the store in two ways.
        failed(m) = _JaxAddedStore(name, m.written, false, nothing, m, false)
        copied(m) || map!(a -> a.name === name && a.statement !== nothing ? failed(a.missed) : a, list, list)
        any(a -> a.name === name && !a.index && _jax_missed_key(a.missed) == _jax_missed_key(m), list) || push!(list, failed(m))
        return
    end
    for s in stores
        any(a -> a.name === s.name && !a.index && !copied(a.missed) && (s.name !== name || a.missed.written === m.written), list) &&
            continue
        push!(list, s)
        push!(w.given, _jax_lacks_key(s.name, s.missed))
    end
    for (l, _) in m.steps, a in l.args
        a isa Symbol && a in values(w.counters) && !(a in w.positions) && push!(w.counted, a)
    end
    nothing
end
# The statement that hands the array `from` on to `to`, and whether it leaves
# entries of `to` as they were.
function _jax_step_store(w, l::_JaxLink, up, from, to)
    l.sure && l.kind !== :captured && !haskey(w.unnamed, to) && !haskey(w.unnamed, from) || return nothing
    # A caller reads the array of an argument, so that array is written.
    whole(value) = to in w.live && to in w.back ? Expr(Symbol(".="), to, value) : Expr(:(=), to, value)
    if l.kind === :returned
        flag, site, k = l.args
        w.returned[(:track, site)] = (flag, k)
        return whole(Expr(:if, flag, from, to)), true
    end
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
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    added, used, symbols = w.added, w.used, w.symbols
    args = Any[_jax_with_added(a, w) for a in ex.args]
    if ex.head === :let
        list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        stores = Any[]
        for b in list, a in _jax_added_stores(w, b)
            push!(stores, _jax_added_statement(w, a))
        end
        isempty(stores) || (args[2] = Expr(:block, stores..., args[2]))
    end
    if ex.head === :for
        list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        elements = Any[]
        steps = _vector(Any, list) do iteration
            # `for r in rows, k in eachindex(r)`: a later range may read `r`.
            variable, over = iteration.args
            for e in reverse(elements)
                over = _jax_respelled(over, e.args[2], e.args[1])
            end
            counted = length(elements)
            variable, positions = _jax_counted_iteration!(elements, w, iteration, variable, over)
            length(elements) == counted && positions === iteration.args[2] ? iteration : Expr(:(=), variable, positions)
        end
        isempty(elements) || (args = Any[length(steps) == 1 ? only(steps) : Expr(:block, steps...),
            Expr(:let, length(elements) == 1 ? only(elements) : Expr(:block, elements...), args[2])])
    end
    result = _jax_same_arguments(args, ex) ? ex : Expr(ex.head, args...)
    if ex.head === :call && haskey(w.returned, (:track, objectid(ex)))
        flag, k = w.returned[(:track, objectid(ex))]
        value = _jax_unused_name(symbols, "returned_array")
        call = Expr(:macrocall, _JAX_TRACK_RETURN, QuoteNode(k), result)
        result = Expr(:block, Expr(:(=), Expr(:tuple, value, flag), call), value)
    end
    haskey(w.shared, ex) && (result = Expr(:macrocall, _JAX_SHARED_CALL, QuoteNode(w.shared[ex]),
                                           Expr(:tuple, w.shared[ex].hidden...), result))
    checks = Any[_jax_positions_statement(whole, given) for (whole, given) in _jax_indexed_stores(w, ex)]
    if _jax_let_binding(ex, used)
        # The binding stays one: its value comes after the check.
        return isempty(checks) || !Meta.isexpr(result, :(=), 2) ? result :
            Expr(:(=), result.args[1], Expr(:block, checks..., result.args[2]))
    end
    haskey(added, ex) && (result = _jax_with_stores(ex, result, Any[_jax_added_statement(w, a) for a in _jax_added_stores(w, ex)], used, symbols))
    isempty(checks) ? result : Expr(:block, checks..., result)
end
# The statement `ex`, translated as `result`, with the stores that come after it.
function _jax_with_stores(ex, result, stores, used, symbols)
    get(used, ex, false) || return Expr(:block, result, stores...)
    (ex.head === :(=) || _jax_dotted_store(ex)) && ex.args[1] isa Symbol &&
        return Expr(:block, result, stores..., ex.args[1])
    value = _jax_unused_name(symbols, _JAX_WRITTEN_VALUE)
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
    checked = _jax_checks_before_loop(ex)
    checked === ex || return Expr(:block, checked.args[1:end-1]..., _jax_stores_after_loop(checked.args[end], closures))
    _jax_stores_after_loop(ex, closures)
end
function _jax_stores_after_loop(ex, closures)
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
    # One that the types or the pass of the loop decide stays where it is.
    a.unseen === nothing && a.missed.apart === nothing && isempty(a.needed) || return false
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
    _any_of(n -> _symbol_in(n, mentioned), closures) && return false
    bound = _jax_bound_names!(Set{Symbol}(), bare)
    !_symbol_in(a.source, bound) && !_any_of(i -> _symbol_in(i, bound), indices)
end
# Whether `ex` may end the function, or holds a function that may read what it captured.
_jax_leaves_early(ex) = ex isa Expr && (ex.head in (:return, :->, :function, :try, :symbolicgoto) ||
    any(_jax_leaves_early, ex.args))
# Every name that `ex` gives a value: assigned, a loop's variable or a `let`'s.
function _jax_bound_names!(names, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert) && return names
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
const _JAX_TRACK_RETURN = Symbol("@track_return")
const _JAX_SHARED_CALL = Symbol("@shared_arguments")
const _JAX_POSITIONS_APART = Symbol("@positions_apart")
_jax_positions_statement(whole, indices) = Expr(:macrocall, _JAX_POSITIONS_APART, nothing, whole, indices...)
_jax_is_positions_check(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_POSITIONS_APART
# Each position is marked with its place in the index: one that comes twice keeps one mark.
const _JAX_POSITIONS_APART_HELPER = """
def _rk_positions_apart(at: ArrayLike, n: int) -> jax.Array:
    # Whether the index `at` (from 0) names none of `n` positions twice.
    place = jnp.arange(at.shape[0])
    return jnp.all(jnp.zeros(n, place.dtype).at[at].set(place)[at] == place)
"""
# The check that a store through `view(a, ix)` needs. In Julia the two places of a position
# that `ix` names twice are one entry, and the translated view has two.
function _jax_positions_apart(ctx::_JaxContext, ex::Expr)
    whole, indices = ex.args[3], ex.args[4:end]
    for (k, i) in enumerate(indices)
        (i isa Symbol || i isa Expr) && !_symbol_in(i, (:(:), :end, :begin)) && !_jax_written_slice(i) || continue
        extent = length(indices) == 1 ? Expr(:call, QuoteNode(length), whole) : Expr(:call, QuoteNode(size), whole, k)
        at = _jax_expr(ctx, _jax_respelled(i, extent, :end))
        T = at.T
        T isa Type && T <: AbstractVector && !(T <: AbstractRange) && eltype(T) <: Integer && eltype(T) !== Bool || continue
        valid = _jax_helper!(ctx, "_rk_positions_apart", _JAX_POSITIONS_APART_HELPER) * "(" *
            join((_jax_minus_one(at), _jax_expr(ctx, extent).code), ", ") * ")"
        message = string("the index `", _jax_as_written(i), "` has a position twice, and the kernel writes through a view of `",
                         whole, "` at that index. The translation would lose a store: use an index without repeats, or write into `",
                         whole, "` itself")
        _jax_check_once!(ctx, valid, message) do
            _jax_call(ctx, _runtime_check, [_PyVal(valid, Bool), _PyVal(repr(message), ArgumentError)])
        end
    end
    _PyVal("None", Nothing)
end
# A check in a loop that changes neither the index nor the array is made once, before it.
function _jax_checks_before_loop(ex)
    checks = Any[]
    bound = _jax_bound_names!(_jax_loop_names(ex), ex.args[2])
    function without(a)
        a isa Expr || return a
        a.head in (:quote, :inert, :->, :function) && return a
        kept = Any[]
        for x in a.args
            if _jax_is_positions_check(x) && isdisjoint(_jax_all_symbols!(Set{Symbol}(), Expr(:tuple, x.args[4:end]...)), bound) &&
                    !_symbol_in(_jax_path_root(x.args[3]), bound)
                _any_of(==(x), checks) || push!(checks, x)
            else
                push!(kept, without(x))
            end
        end
        _jax_same_arguments(kept, a) ? a : Expr(a.head, kept...)
    end
    body = without(ex.args[2])
    isempty(checks) ? ex : Expr(:block, checks..., Expr(:for, ex.args[1], body))
end
function _jax_loop_names(ex)
    names = Set{Symbol}()
    _each(i -> Meta.isexpr(i, :(=), 2) && _jax_binder_names!(names, i.args[1]), Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
    names
end
_jax_added_statement(a::_JaxAddedStore) =
    Expr(:macrocall, _JAX_ADDED_STORE, QuoteNode(a), a.statement)
function _jax_added_statement(w, a::_JaxAddedStore)
    m = a.missed
    unseen = get(w.unseen, (m.site, m.written), nothing)
    a.index && return unseen === nothing ? nothing : Expr(:macrocall, _JAX_ADDED_STORE, QuoteNode(_JaxAddedStore(a.name, a.source, false, nothing, m, false,
                                                                                 nothing, unseen, _JaxMissed[], true)), nothing)
    if a.call === nothing && unseen !== nothing && !((m.site, m.written, true) in w.surely) &&
            (isempty(m.steps) || !((m.site, m.written, false) in w.surely))
        a = _JaxAddedStore(a.name, a.source, a.partial, a.statement, m, false, nothing, unseen)
    end
    key = _jax_lacks_key(a.name, m)
    if a.call === nothing && a.statement === nothing && isempty(m.steps) && !(key in w.read)
        a = _JaxAddedStore(a.name, a.source, a.partial, nothing, m, false, nothing, a.unseen, get(w.needed, key, _JaxMissed[]))
    end
    _jax_added_statement(a)
end

# What a call gives the function it calls, for that function's own source:
# `hidden` are the values of `shared.hidden`, `trailing` as in `_jax_given_links`.
struct _JaxGiven
    shared::_JaxShared
    hidden::Vector{_PyVal}
    trailing::Int
end
# A call whose arguments share an array (`_jax_names_share!`), until the
# function's own source takes that (`_jax_take_given!`).
mutable struct _JaxGivenCall
    call::Any
    shared::_JaxShared
    taken::Bool
end
const _JAX_GIVEN_KEY = :reactivekernels_jax_given
function _jax_shared_call(ctx::_JaxContext, ex)
    shared, call = ex.args[2].value::_JaxShared, ex.args[end]
    kept = [!_any_of(l -> _jax_link_apart(ctx, l, true), path) for path in shared.paths]
    any(kept) || return _jax_expr(ctx, call)
    given = _JaxGivenCall(call, _JaxShared(shared.links[kept], shared.paths[kept], shared.hidden, shared.written,
                                           shared.keywords, shared.stored), false)
    before = copy(ctx.locals)
    outer = get(task_local_storage(), _JAX_GIVEN_KEY, nothing)
    task_local_storage(_JAX_GIVEN_KEY, given)
    result = try
        _jax_expr(ctx, call)
    finally
        task_local_storage(_JAX_GIVEN_KEY, outer)
    end
    # Translated from something else than its source: right where it wrote nothing.
    given.taken || all(((n, v),) -> haskey(before, n) && before[n].code == v.code, ctx.locals) ||
        _jax_error("`", call, "` gives the function one array under two names, and the function writes ",
                   "into it. JAX emission has no translation of that: give it a copy of the array",
                   _jax_where(ctx))
    result
end
# Whether the call of `f` that is being translated says what its arguments share.
Base.@nospecializeinfer function _jax_is_given(ctx::_JaxContext, @nospecialize(f))
    given = get(task_local_storage(), _JAX_GIVEN_KEY, nothing)
    given !== nothing && given.call === _jax_authored_call(ctx, f)
end
# What the call of `f` that is being translated gives it, `inputs` for `args`.
function _jax_take_given!(ctx::_JaxContext, call, args, inputs)
    given = get(task_local_storage(), _JAX_GIVEN_KEY, nothing)
    (given === nothing || given.call !== call) && return nothing
    given.taken = true
    trailing = findfirst(k -> k > length(inputs) || inputs[k] !== args[k], eachindex(args))
    _JaxGiven(given.shared, _PyVal[ctx.locals[n::Symbol] for n in given.shared.hidden], something(trailing, 0))
end

# The translation of an added statement: nothing where the names share no
# memory by their types.
# The statement of a store for a message, without the name that `_jax_with_order`
# gave the value.
function _jax_shown_site(a)
    site = _jax_as_written(a.missed.site)
    _jax_names_argument(site) ? site.args[2] : site
end
function _jax_added_store(ctx::_JaxContext, ex)
    a = ex.args[2].value::_JaxAddedStore
    any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) &&
        return _PyVal("None", Nothing)
    isempty(a.needed) || _any_of(m -> !_any_of(((l, _),) -> _jax_link_apart(ctx, l, m.through), m.steps), a.needed) ||
        return _PyVal("None", Nothing)
    _jax_numbers_apart(ex -> _jax_source_type(ctx, ex), a) && return _PyVal("None", Nothing)
    stores = a.unseen === nothing ? :kept : _jax_unseen_stores(ctx, a.unseen)
    stores === :none && return _PyVal("None", Nothing)
    a.index && (stores === :handed && !_jax_is_scalar(_jax_source_type(ctx, a.source)) ? _jax_error("`", _jax_shown_site(a), "` writes into `", a.name, "`, from which the index ",
        "of a view was read. JAX emission cannot follow the view afterwards: give the index a name first, as in `i = ",
        a.name, "[1]`", _jax_where(ctx)) : return _PyVal("None", Nothing))
    # "`(a, b)` of statement 3" and "a before statement 2" are names of the pass.
    # A local function that reads the array is no name to write into.
    captured = !isempty(a.missed.steps) && first(last(a.missed.steps)).kind === :captured
    name = String(captured ? first(last(a.missed.steps)).part : a.name)
    name = startswith(name, '`') ? String(split(name, '`')[2]) : String(first(split(name, ' ')))
    if isempty(a.missed.steps)
        T = _jax_source_type(ctx, a.name)
        (T isa Type && T <: Union{Number,Nothing,Function} || _jax_type_callee(T) !== nothing) &&
            return _PyVal("None", Nothing)
        # The name has the array as the call left it.
        a.call === nothing && stores === :handed && return _PyVal("None", Nothing)
    end
    a.call === nothing || _jax_error("`", a.call, "` gives a local function one array under two names, ",
        "and the function writes into it. JAX emission has no translation of that: define the function ",
        "with `@traceable`, or give it a copy of the array", _jax_where(ctx))
    (isempty(a.missed.steps) || a.unseen !== nothing && stores === :kept) && _jax_error("`", _jax_shown_site(a),
        "` passes `", name, "` to a local function that writes into it, and `", name, "` is read ",
        "afterwards. JAX emission has no translation of that: define the function with ",
        "`@traceable` and call it directly, or write into `", name, "` itself", _jax_where(ctx))
    any(((l, _),) -> l.part === l.whole, a.missed.steps) && _jax_error("the loops of `", _jax_shown_site(a),
        "` run over `", name, "`, their body gives `", name, "` another array, and a `break` leaves ",
        "them all. JAX emission has no translation of that: loop over another name of the array",
        _jax_where(ctx))
    a.statement === nothing && !isempty(a.missed.steps) && last(a.missed.steps)[1].kind === :captured &&
        _jax_error("the local function `", name, "` reads what `", _jax_shown_site(a), "` changes, and it is ",
            "called afterwards. JAX emission cannot give it the new values here: define `", name,
            "` after that statement", _jax_where(ctx))
    a.statement === nothing && _jax_refuse_store(ctx, a, name)
    l, up = last(a.missed.steps)
    T = _jax_source_type(ctx, a.name)
    if up && _jax_one_field(l) && T isa Type && T <: Union{Tuple,NamedTuple}
        _jax_replace_field!(ctx, a.name, _jax_field_key(l), a.source)
    else
        try
            _jax_effect(ctx, a.statement)
        catch err
            # The source does not have the statement that failed.
            err isa JAXEmissionError ? _jax_refuse_store(ctx, a, name) : rethrow()
        end
    end
    # The caller reads an argument's array (`_jax_written_parameters`).
    frame = _jax_frame()
    frame === nothing || a.name in frame.names && push!(frame.written, a.name)
    _PyVal("None", Nothing)
end
function _jax_refuse_store(ctx, a, name)
    _jax_missed_by_call(a.missed) && _jax_error("`", _jax_shown_site(a),
        "` writes into an array that this call gives the function as `", name, "` too, and `", name,
        "` is read afterwards. JAX emission cannot give `", name, "` the new values here: ",
        "give the function a copy of the array", _jax_where(ctx))
    _jax_error("`", _jax_shown_site(a), "` writes into an array that `", name,
        "` shares, and `", name, "` is read afterwards. JAX emission cannot give `", name,
        "` the new values here: write into `", name, "` itself, or into a copy of the array",
        _jax_where(ctx))
end
_jax_unseen_stores(ctx::_JaxContext, unseen::Vector{_JaxUnseen}) =
    _jax_unseen_stores(p -> _jax_path_type(n -> haskey(ctx.locals, n) ? ctx.locals[n].T : _jax_captured_type(ctx, n), p), unseen,
                       _jax_written_arguments(ctx))
function _jax_captured_type(ctx, n)
    f = _jax_call_callee(ctx, n)
    f === nothing ? nothing : f isa Function ? _JaxCallable(f) : typeof(f)
end
# A record is immutable, as in Julia: the name takes one that holds the new array.
function _jax_replace_field!(ctx::_JaxContext, name, key, source)
    record = ctx.locals[name]
    fields = Any[_jax_record_field(record, k) for k in 1:fieldcount(record.T)]
    k = key isa Int ? key : findfirst(==(key), fieldnames(record.T))
    fields[k] = ctx.locals[source]
    ctx.locals[name] = _jax_bind!(ctx, name, _jax_record_value(fields, record.T))
end
# `ex` as it was written, for a message.
_jax_as_written(ex) = !(ex isa Expr) ? ex :
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_SHARED_CALL ? _jax_as_written(ex.args[end]) :
    begin
        args = Any[_jax_as_written(a) for a in ex.args
                   if !(Meta.isexpr(a, :macrocall) && a.args[1] === _JAX_ADDED_STORE || _jax_is_positions_check(a))]
        # The block that an added store came with is no part of it.
        ex.head === :block && length(args) == 1 && length(ex.args) > 1 ? only(args) : Expr(ex.head, args...)
    end
# `f(g(x))` for what this pass made of that call: `begin value = g(x); f(value) end`, with added stores or
# what its arguments share. Any other block stays: a later statement may read a name of the source.
function _jax_as_one_call(ex)
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_SHARED_CALL && return _jax_as_one_call(ex.args[end])
    Meta.isexpr(ex, :block) && !isempty(ex.args) || return ex
    value = ex.args[end]
    for s in reverse(ex.args[1:end-1])
        Meta.isexpr(s, :macrocall) && s.args[1] === _JAX_ADDED_STORE && continue
        Meta.isexpr(s, :(=), 2) && _any_of(own -> startswith(string(s.args[1]), own), (_JAX_ARGUMENT_VALUE, _JAX_WRITTEN_VALUE)) || return ex
        value = _jax_respelled(value, s.args[2], s.args[1])
    end
    _jax_as_one_call(value)
end
# `ex` without the added stores that `keep` refuses.
_jax_kept_stores(keep, ex) = !(ex isa Expr) ? ex :
    Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_ADDED_STORE ?
        (keep(ex.args[2].value) ? ex : nothing) :
        Expr(ex.head, Any[_jax_kept_stores(keep, a) for a in ex.args]...)
# What a function does to its arguments is asked before their types are known.
# Whether the entries that `a` is about have places of their own, as numbers do.
# A store that has a statement is given in any case: later reads count on it.
_jax_numbers_apart(type, a::_JaxAddedStore) = a.statement === nothing && a.missed.apart !== nothing && a.missed.apart[4] > 0 &&
    _jax_numbers_within(type(a.name), a.missed.apart[4])
_jax_numbers_within(T, depth) = T isa Type && (T <: Union{Number,Nothing,Function} ||
    depth > 0 && (_jax_is_array(T) ? _jax_numbers_within(_jax_eltype(T), depth - 1) :
                  T <: Union{Tuple,NamedTuple} && isconcretetype(T) && _all_of(F -> _jax_numbers_within(F, depth - 1), fieldtypes(T))))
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
    indices = _vector(Any, ex.args[2:end]) do i
        i isa Integer ? Int : _jax_written_slice(i) ? UnitRange{Int} : type(i)
    end
    all(I -> I isa Type && I <: Integer, indices) ? _jax_eltype(T) :
        any(I -> I isa Type && I <: AbstractVector, indices) ? Vector{_jax_eltype(T)} : nothing
end
function _jax_link_apart(type, l::_JaxLink, through)
    l.kind === :captured && return false
    # A callback may hand back an array it captures. A scalar result such as
    # `step(v) = v[2]` cannot share those entries with a later call of step.
    if l.args == _JAX_FUNCTION_READS
        T = type(l.part)
        return T isa Type && T <: Union{Number,Nothing}
    end
    number(T) = T isa Type && T <: Union{Number,Nothing,Function}
    entries(T) = T isa Type && _jax_is_array(T) ? _jax_eltype(T) : nothing
    concrete(T) = T isa Type && isconcretetype(T)
    P, W = type(l.part), type(l.whole)
    # An array without a name: the type of what it is read as.
    P === nothing && l.read !== nothing && (P = _jax_read_type(type, l.read))
    # `view(a, 2)` is a number here, and Julia's follows `a`. `@views a[2]` is one there too.
    followed = l.kind === :view && P isa Type && P <: Number && !(Meta.isexpr(l.read, :call) && l.read.args[1] == QuoteNode(Base.maybeview))
    number(P) && !followed || number(W) ? (return true) : nothing
    if l.kind in (:same, :shape, :flip, :view)
        # `float(a)` and `b::Vector{Float64} = a` convert other numbers.
        p, w = entries(P), entries(W)
        # `permutedims` of a matrix makes a new array, and that of a vector does not.
        Meta.isexpr(l.read, :call, 2) && l.read.args[1] == QuoteNode(permutedims) && W isa Type && W <: AbstractMatrix && return true
        # `conj` of complex numbers makes a new array.
        Meta.isexpr(l.read, :call, 2) && l.read.args[1] == QuoteNode(conj) && concrete(p) && !(p <: Real) && return true
        return concrete(p) && concrete(w) && p !== w && p <: Number && w <: Number
    end
    if l.kind === :other
        l.args == _JAX_OF_VECTORS && W isa Type && W <: Matrix && return true
        mark = isempty(l.args) ? nothing : first(l.args)
        mark == _JAX_IN_COPY && number(entries(W)) && return true
        if mark == _JAX_COPIED || mark == _JAX_COPY_HOLDS
            key = length(l.args) == 1 ? nothing : last(l.args) isa QuoteNode ? last(l.args).value : last(l.args)
            C = key === nothing ? P : concrete(P) && P <: Union{Tuple,NamedTuple} && (key isa Int ? key <= fieldcount(P) : hasfield(P, key)) ? fieldtype(P, key) : nothing
            number(entries(C)) || C === nothing && mark == _JAX_COPIED && number(entries(W)) ? (return true) : nothing
        end
        # An array of `Int`s is no part of one of `Float64`s, whichever way it was made.
        p, w = entries(P), entries(W)
        return concrete(p) && concrete(w) && p !== w && p <: Number && w <: Number
    end
    l.kind in (:entry, :rows) || return false
    # A copy has the entries of what it is a copy of, which may have no name now.
    l.kind === :rows && number(entries(P)) && return true
    # `p[1:2]` has the entries of `p`.
    l.put || !any(_jax_written_slice, l.args) || !number(entries(P)) || return true
    E = entries(_jax_read_type(ex -> ex === _JAX_SOME_ENTRY ? Int : type(ex), l.container))
    E === nothing && return false
    # Copying a row of numbers into another vector cannot connect the two
    # vectors through that row. A record with an array field still can.
    (number(E) || _jax_number_record(E)) && return true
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
function _jax_writes_given(ex, n::Symbol, given = true)
    ex isa Expr || return false, given
    ex.head in (:quote, :inert, :function) && return false, given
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
            Any[Meta.isexpr(a, :filter) ? a.args[end] : a for a in ex.args[2:end]]
        iterations = filter(a -> Meta.isexpr(a, :(=), 2), iterations)
        _each(a -> perhaps(a.args[2]), iterations)
        _any_of(a -> binds(a.args[1]), iterations) || perhaps(ex.args[ex.head === :for ? 2 : 1])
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
# translated on its own, so such a store is refused where one reads them. The
# names it returns are those that a function of unknown stores is given: the
# translation of the statement refuses one that is written.
function _jax_check_statement_stores(ctx::_JaxContext, p::Plan, recipe::Recipe, inputs)
    source = recipe.source
    unsettled = Symbol[]
    source isa Expr && _jax_stores_or_calls(source) || return unsettled
    # A statement that makes a function writes nothing. The call that runs the
    # function refuses what it writes (`_jax_lambda_check_writes!`).
    source.head === :-> && return unsettled
    at = findfirst(r -> r === recipe, p.recipes)
    at === nothing && return unsettled
    later = Set{ValueId}(canon_id(p.graph, v.id) for v in p.want)
    for r in p.recipes[at+1:end], v in r.inputs
        push!(later, canon_id(p.graph, v.id))
    end
    names = _recipe_source_names(recipe)
    length(names) == length(recipe.inputs) == length(inputs) || return unsettled
    live = Set{Symbol}(n for (n, v) in _zip(names, recipe.inputs) if canon_id(p.graph, v.id) in later)
    isempty(live) && return unsettled
    mod = _jax_source_module(recipe.op)
    completed = _jax_complete_writes(source, names, head -> _jax_static_callee(mod, head, ()); live,
                                     memo = _jax_written_arguments(ctx))
    types = Dict{Symbol,Any}(n => v.T for (n, v) in _zip(names, inputs))
    type(ex) = ex isa Symbol ? get(types, ex, nothing) : nothing
    completed = _jax_kept_stores(completed) do a
        !_any_of(((l, _),) -> _jax_link_apart(type, l, a.missed.through), a.missed.steps) && !_jax_numbers_apart(type, a)
    end
    # A store that has no spelling, `z = c ? y : w; z .+= 1`, may be one into `y`.
    lost = Set{Symbol}()
    _jax_each_added(completed) do a
        if a.unseen !== nothing && !(getfield(recipe.op, :f) isa _KernelBranch)
            _each(n -> a.name in (n, _jax_caller_name(n)) && !(n in unsettled) && push!(unsettled, n), live)
            return
        end
        a.statement === nothing && _each(n -> a.name in (n, _jax_caller_name(n)) && push!(lost, n), live)
    end
    for n in sort!(collect(live))
        n in lost || first(_jax_writes_given(_jax_kept_stores(a -> a.unseen === nothing, completed), n)) || continue
        _jax_error("the statement `", _authored_recipe_line(recipe), "` writes into `", n, "`, which the ",
                   "kernel reads afterwards. JAX emission translates each statement on its own, so ",
                   "the later one would read the old values: write into a copy, `copy(", n, ")`",
                   _jax_where(ctx))
    end
    unsettled
end
