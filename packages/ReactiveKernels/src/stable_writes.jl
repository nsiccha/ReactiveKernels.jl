# --- writes that a second name can see ------------------------------------------

# The stable rewrites (`stable_rewrites.jl`) read a name's definition at a later
# statement: `log.(e)` with `e = exp.(x)` is `x`. That holds only while no
# statement between the two has written `x`, and a body can write `x` without
# naming it:
#
#     x = 2 .* q
#     e = exp.(x)
#     y = x              # also view(x, 1:1), (x, q)[1], a function that returns x
#     y[1] = 3
#     sum(log.(e))       # of `x` as it was, which nothing holds any more
#
# Which arrays share memory is not decided here. A write is harmless if its
# array is alone: made new on every way to the write, and handed to nothing that
# can give it a second name before the write. Any other write drops every
# definition made before it (`_rw_drop_stale!`): each value is then computed as
# written, and definitions made after the write are read as before.
#
# A function of the body (`() -> (x[1] = 3)`) runs where it is called. If it
# writes an array of the body, every statement from there on may be the call. A
# name it assigns (`() -> (s = 3)`) can change at any time, so no definition
# reads through it.

struct _RwShared
    at::Int
    path::Vector{Int}
end
struct _RwMade
    at::Int
    path::Vector{Int}
    fresh::Bool
end
struct _RwWrite
    name::Union{Nothing,Symbol}  # `nothing` where the write is through an expression
    ex::Expr
    at::Int
    path::Vector{Int}
end

# What a walk over a body in the order of its statements finds. `path` holds the
# branches, loops, `let`s and functions around the current place, each with its
# number.
mutable struct _RwNotes
    at::Int
    ids::Int
    path::Vector{Int}
    starts::Dict{Int,Int}        # the loops and functions, which can run again: where each starts
    closures::Set{Int}           # the functions among them
    bound::Set{Symbol}           # the names the body binds
    made::Dict{Symbol,Vector{_RwMade}}
    shared::Dict{Symbol,Vector{_RwShared}}
    writes::Vector{_RwWrite}
    functions::Vector{Expr}
    statements::Vector{Tuple{Int,Expr}}   # with the place where each ends
    # Where a function that writes is passed on as a value.
    unknown::Vector{Tuple{Int,Vector{Int}}}
    patterns::Vector{Tuple{Expr,Symbol}}  # `(a, b) = t` and `a::T = t`
    held::Vector{Expr}           # dotted calls that are not computed where they stand
end
_RwNotes() = _RwNotes(0, 0, Int[], Dict{Int,Int}(), Set{Int}(), Set{Symbol}(), Dict{Symbol,Vector{_RwMade}}(),
    Dict{Symbol,Vector{_RwShared}}(), _RwWrite[], Expr[], Tuple{Int,Expr}[], Tuple{Int,Vector{Int}}[],
    Tuple{Expr,Symbol}[], Expr[])

const _RW_UPDATES = Tuple(Symbol(op, "=") for op in
    ("+", "-", "*", "/", "//", "\\", "^", "÷", "%", "&", "|", "⊻", "<<", ">>", ">>>"))
const _RW_DOTTED_UPDATES = (:(.=), (Symbol(".", op) for op in _RW_UPDATES)...)

# `f(x) = …` and `f(x)::T where S = …`, a function in the short form.
function _rw_short_function(ex)
    Meta.isexpr(ex, :(=), 2) || return false
    Meta.isexpr(_rw_signature(ex.args[1]), :call)
end
# `f(x)` of `f(x)::T where S`.
function _rw_signature(ex)
    while Meta.isexpr(ex, (:where, :(::))) && Meta.isexpr(ex.args[1], (:call, :where, :(::), :tuple))
        ex = ex.args[1]
    end
    ex
end
_rw_is_function(ex) = ex isa Expr && (_symbol_in(ex.head, _RW_CLOSURES) || _rw_short_function(ex))

# Whether `ex` writes in place anywhere or holds a function: most bodies do neither.
function _rw_may_write(ex)
    ex isa Expr || return false
    ex.head in _RW_OPAQUE && return false
    _symbol_in(ex.head, _RW_CLOSURES) && return true
    if ex.head === :(=)
        left = ex.args[1]
        left isa Symbol || return true
    elseif _symbol_in(ex.head, _RW_DOTTED_UPDATES) || _symbol_in(ex.head, _RW_UPDATES) && !(ex.args[1] isa Symbol)
        return true
    end
    _any_of(a -> _rw_may_write(a) || (a isa Symbol || a isa GlobalRef || Meta.isexpr(a, :.)) && _rw_foreign_writer(a),
            ex.args)
end

# A function `f!` that is not one of the lowering's own (`_lane_release!`). Those
# write only buffers that the lowering made.
function _rw_foreign_writer(f)
    _is_writing_name(f) || return false
    startswith(String(_called_name(f)::Symbol), "_") || return true
    f isa GlobalRef && f.mod === @__MODULE__() && return false
    resolved = _rw_resolve(f, @__MODULE__)
    !(resolved isa Function) || _parentmodule(resolved) !== @__MODULE__()
end
# The functions that write two arrays when they are given two.
_rw_writes_two(f) = _any_of(g -> g === f, (LinearAlgebra.rotate!, LinearAlgebra.reflect!, LinearAlgebra.eigen!,
    LinearAlgebra.eigvals!, LinearAlgebra.schur!, LinearAlgebra.svd!, LinearAlgebra.svdvals!))

# The functions whose result is a new array each time they are called.
_rw_makes_array(f) = _any_of(g -> g === f, (similar, zeros, ones, fill, trues, falses, copy, deepcopy, collect,
    map, vcat, hcat, cat, cumsum, cumprod, accumulate, reverse, sort,
    _plate_similar_output, _plate_similar, _scan_similar_output, _lane_acquire))
# `materialize` makes the array of a dotted call, and gives anything else back as it is.
_rw_materializes(f) = f === _native_broadcast_materialize || f === Base.Broadcast.materialize
_rw_dotted_node(n, x) = Meta.isexpr(x, :call) && _rw_is_broadcasted(_rw_known(n, x.args[1]))
# The functions that read their arrays and hand none of them on: a number, a
# size, or a new array. An entry of an array is not the array.
# `fill(x, 2)` holds `x`.
_rw_reads_only(f) = f !== fill && _rw_makes_array(f) || _any_of(g -> g === f, (sum, prod, maximum, minimum, length, size, axes,
    eachindex, isempty, first, last, getindex, LinearAlgebra.dot, LinearAlgebra.norm, CartesianIndices, eltype,
    typeof, isfinite, any, all, count, Base.Broadcast._broadcast_getindex, _plate_read, _lane_gathered,
    _cell_array_gather))

_rw_is_dotted(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ||
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && ex.args[1] !== :. && Base.isoperator(ex.args[1]) &&
    startswith(String(ex.args[1]), ".") && !(ex.args[1] in (:.., :...))

# What a callee names, unless the body binds that name itself.
_rw_known(n::_RwNotes, f) = f isa Symbol && f in n.bound ? nothing : _rw_resolve(f, @__MODULE__)

# Whether the value of `ex` is an array that no name reaches yet.
function _rw_new_array(n::_RwNotes, ex)
    ex isa Number && return true
    ex isa Expr || return false
    _rw_is_dotted(ex) && return true
    if ex.head === :call
        f = _rw_known(n, ex.args[1])
        f isa Type && f <: Array && return length(ex.args) >= 2 && ex.args[2] === :undef
        Meta.isexpr(ex.args[1], :curly) && return length(ex.args) >= 2 && ex.args[2] === :undef
        return f !== nothing && (_rw_makes_array(f) ||
            _rw_materializes(f) && length(ex.args) == 2 && _rw_dotted_node(n, ex.args[2]))
    elseif _symbol_in(ex.head, (:vect, :hcat, :vcat, :typed_hcat, :typed_vcat, :comprehension, :typed_comprehension))
        return true
    elseif ex.head === :ref
        return _rw_is_type(n, ex.args[1])
    elseif ex.head === :do
        return _rw_new_array(n, ex.args[1])
    elseif _symbol_in(ex.head, (:if, :elseif)) && length(ex.args) == 3
        return _rw_new_array(n, ex.args[2]) && _rw_new_array(n, ex.args[3])
    elseif ex.head === :block && !isempty(ex.args)
        return _rw_new_array(n, last(ex.args))
    end
    false
end
# `Float64[a, b]` is written as an index is.
_rw_is_type(n::_RwNotes, x) = Meta.isexpr(x, :curly) || (x isa Symbol || x isa GlobalRef || Meta.isexpr(x, :.)) &&
    _rw_known(n, x) isa Type

_rw_made!(n::_RwNotes, name::Symbol, fresh::Bool) =
    (push!(n.bound, name); push!(get!(Vector{_RwMade}, n.made, name), _RwMade(n.at += 1, copy(n.path), fresh)); nothing)
_rw_share!(n::_RwNotes, name::Symbol) =
    (push!(get!(Vector{_RwShared}, n.shared, name), _RwShared(n.at += 1, copy(n.path))); nothing)
_rw_write!(n::_RwNotes, name, ex::Expr) = (push!(n.writes, _RwWrite(name, ex, n.at += 1, copy(n.path))); nothing)

# Runs `f` inside a branch, a loop, a `let` or a function of its own.
function _rw_inside(f, n::_RwNotes, again::Bool, closure::Bool = false)
    id = n.ids += 1
    again && (n.starts[id] = n.at + 1)
    closure && push!(n.closures, id)
    push!(n.path, id)
    f()
    pop!(n.path)
    nothing
end

# The names that an assignment's left side or a parameter binds.
function _rw_binds!(names::Vector{Symbol}, left)
    if left isa Symbol
        push!(names, left)
    elseif left isa Expr && _symbol_in(left.head, (:tuple, :parameters))
        foreach(a -> _rw_binds!(names, a), left.args)
    elseif left isa Expr && _symbol_in(left.head, (:(::), :kw, :..., :(=), :where)) && !isempty(left.args)
        _rw_binds!(names, left.args[1])
    end
    names
end

# Notes what `ex` does. `kept` says whether something holds its value: then a
# name that gives this value has a second name from here on.
function _rw_note!(n::_RwNotes, ex, kept::Bool)
    if ex isa Symbol || ex isa GlobalRef
        ex isa Symbol && ex in n.bound || !_rw_foreign_writer(ex) || push!(n.unknown, (n.at += 1, copy(n.path)))
        kept && ex isa Symbol && _rw_share!(n, ex)
        return
    end
    ex isa Expr || return
    head = ex.head
    head in _RW_OPAQUE && return
    if head === :do
        # `map!(y, x) do a … end` is `map!(a -> …, y, x)`.
        call = ex.args[1]
        _rw_note_call!(n, Expr(:call, call.args[1], ex.args[2], @view(call.args[2:end])...), kept, call)
    elseif _rw_is_function(ex)
        _rw_note_function!(n, ex)
    elseif head === :block
        for i in eachindex(ex.args)
            st = ex.args[i]
            _rw_note!(n, st, kept && i == lastindex(ex.args))
            st isa Expr && push!(n.statements, (n.at, st))
        end
    elseif head === :(=) && length(ex.args) == 2
        _rw_note!(n, ex.args[2], true)
        _rw_note_left!(n, ex, ex.args[1], _rw_new_array(n, ex.args[2]))
        kept && foreach(name -> _rw_share!(n, name), _rw_binds!(Symbol[], ex.args[1]))
    elseif _symbol_in(head, _RW_DOTTED_UPDATES)
        _rw_note!(n, ex.args[2], !(ex.args[2] isa Symbol))
        left = ex.args[1]
        # `x[2:3] .= v` writes `x`; `xs[1] .= v` can write the array that `xs` holds there.
        slice = Meta.isexpr(left, :ref) && left.args[1] isa Symbol &&
            _any_of(i -> i === :(:) || Meta.isexpr(i, :call) && i.args[1] === :(:), @view left.args[2:end])
        _rw_note!(n, left, kept)
        _rw_write!(n, left isa Symbol ? left : slice ? left.args[1] : nothing, ex)
    elseif _symbol_in(head, _RW_UPDATES)
        _rw_note!(n, ex.args[2], true)
        _rw_note_left!(n, ex, ex.args[1], false)
    elseif head === :local || head === :global
        foreach(a -> a isa Expr && a.head !== :(::) && _rw_note!(n, a, false), ex.args)
    elseif head === :let && length(ex.args) == 2
        bindings = ex.args[1]
        _rw_inside(n, false) do
            for b in (Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings])
                b isa Expr && _rw_note!(n, b, false)
            end
            _rw_note!(n, ex.args[2], kept)
        end
    elseif _symbol_in(head, (:if, :elseif, :&&, :||))
        _rw_note!(n, ex.args[1], head !== :if && head !== :elseif && kept)
        foreach(a -> _rw_inside(() -> _rw_note!(n, a, kept), n, false), @view ex.args[2:end])
    elseif head === :for && length(ex.args) == 2
        spec = ex.args[1]
        _rw_inside(n, true) do
            for s in (Meta.isexpr(spec, :block) ? spec.args : Any[spec])
                Meta.isexpr(s, :(=), 2) || continue
                _rw_note!(n, s.args[2], !(s.args[2] isa Symbol))
                _rw_note_left!(n, ex, s.args[1], false)
            end
            _rw_note!(n, ex.args[2], false)
        end
    elseif head === :while || head === :try
        _rw_inside(() -> foreach(a -> _rw_note!(n, a, head === :try && kept), ex.args), n, true)
    elseif head === :ref
        _rw_note!(n, ex.args[1], false)
        holds = _rw_is_type(n, ex.args[1])
        foreach(a -> _rw_note!(n, a, holds), @view ex.args[2:end])
    elseif head === :call && !isempty(ex.args)
        _rw_note_call!(n, ex, kept)
    elseif _rw_is_dotted(ex)
        _is_writing_name(ex.args[1]) && _rw_write!(n, nothing, ex)
        _rw_note!(n, ex.args[1], false)
        # A dotted call reads the entries of an array that has a name.
        foreach(a -> _rw_note!(n, a, !(a isa Symbol)), ex.args[2].args)
    elseif head === :. || head === :(::)
        _rw_note!(n, ex.args[1], kept)
    elseif head === :kw && length(ex.args) == 2
        _rw_note!(n, ex.args[2], true)
    elseif head === :tuple
        # `(a = x,)` names a field.
        foreach(a -> _rw_note!(n, Meta.isexpr(a, :(=), 2) ? a.args[2] : a, true), ex.args)
    elseif head === :curly
        return
    else
        # What a macro makes of its arguments is not known.
        head === :macrocall && !_symbol_in(_called_name(ex.args[1]), _RW_PLAIN_MACROS) && _rw_write!(n, nothing, ex)
        foreach(a -> _rw_note!(n, a, true), head === :macrocall ? @view(ex.args[2:end]) : ex.args)
    end
    nothing
end
const _RW_PLAIN_MACROS = (Symbol("@inbounds"), Symbol("@simd"), Symbol("@inline"), Symbol("@noinline"))

# The left side of an assignment: names get a value, `x[i]` and `s.f` are written.
function _rw_note_left!(n::_RwNotes, ex::Expr, left, fresh::Bool)
    if left isa Symbol
        _rw_made!(n, left, fresh)
    elseif Meta.isexpr(left, :ref)
        foreach(a -> _rw_note!(n, a, false), @view left.args[2:end])
        left.args[1] isa Symbol || _rw_note!(n, left.args[1], false)
        _rw_write!(n, left.args[1] isa Symbol ? left.args[1] : nothing, ex)
    elseif Meta.isexpr(left, :(::)) && left.args[1] isa Symbol
        _rw_made!(n, left.args[1], fresh)
    elseif Meta.isexpr(left, (:tuple, :parameters))
        # `(a, b) = t`: what each name gets is not read.
        foreach(a -> _rw_note_left!(n, ex, a, false), left.args)
    elseif Meta.isexpr(left, :...)
        _rw_note_left!(n, ex, left.args[1], false)
    else
        _rw_write!(n, nothing, ex)
    end
    # The count of a body's assignments (`_rw_count!`) reads plain names only.
    left isa Expr && foreach(name -> push!(n.patterns, (ex, name)), _rw_binds!(Symbol[], left))
    nothing
end

# `written` is the expression that the count of the writes finds the call by.
function _rw_note_call!(n::_RwNotes, ex::Expr, kept::Bool, written::Expr = ex)
    callee, arguments = ex.args[1], @view ex.args[2:end]
    if Meta.isexpr(callee, (:->, :function)) && _rw_note_inline!(n, callee, arguments, kept)
        return
    end
    f = _rw_known(n, callee)
    positional = Any[a for a in arguments if !Meta.isexpr(a, (:kw, :parameters))]
    if _is_writing_name(callee) && !(callee isa Symbol && callee in n.bound)
        if _rw_foreign_writer(callee)
            known = f isa Function && _any_of(m -> _parentmodule(f) === m, (Base, LinearAlgebra, Random))
            after = !isempty(positional) && (_is_function_expression(first(positional)) ||
                                             _rw_known(n, first(positional)) isa Function)
            k = known && !(length(positional) > 1 && _rw_writes_two(f)) ?
                _written_argument(f, ex, length(positional), after) : 0
            target = 1 <= k <= length(positional) ? positional[k] : nothing
            foreach(a -> _rw_note!(n, a, true), arguments)
            # A result is the array written, which has its second name after the write.
            target isa Symbol && pop!(n.shared[target])
            _rw_write!(n, target isa Symbol ? target : nothing, written)
            target isa Symbol && kept && _rw_share!(n, target)
            return
        end
    elseif callee isa Expr
        _rw_note!(n, callee, false)
    end
    if f !== nothing && _rw_is_broadcasted(f)
        # A dotted call that is not computed yet holds its arrays.
        kept && push!(n.held, ex)
        foreach(a -> _rw_note!(n, a, kept || !(a isa Symbol || _rw_dotted_node(n, a))), arguments)
    elseif f !== nothing && _rw_materializes(f)
        foreach(a -> _rw_note!(n, a, !_rw_dotted_node(n, a)), arguments)
    else
        reads = f !== nothing && _rw_reads_only(f) || _rw_is_dotted(ex)
        # The package's own functions and steps compute a dotted call where it stands.
        computes = reads || callee === _CACHE_APPLY_ARG || f isa Function && _parentmodule(f) === @__MODULE__()
        foreach(a -> _rw_note!(n, a, !(reads && a isa Symbol || computes && _rw_dotted_node(n, a))), arguments)
    end
    nothing
end

# `(function (a, b) … end)(x, b)`, which runs where it stands. A parameter given
# its own name is the same array.
function _rw_note_inline!(n::_RwNotes, f::Expr, arguments, kept::Bool)
    parameters = f.args[1]
    parameters = Meta.isexpr(parameters, :tuple) ? parameters.args : Any[parameters]
    length(parameters) == length(arguments) && _all_of(p -> p isa Symbol, parameters) || return false
    _rw_inside(n, false) do
        for (parameter, argument) in zip(parameters, arguments)
            parameter === argument && continue
            _rw_note!(n, argument, true)
            _rw_made!(n, parameter, false)
        end
        _rw_note!(n, f.args[2], kept)
    end
    true
end

function _rw_note_function!(n::_RwNotes, ex::Expr)
    names = Symbol[]
    body = Any[]
    if _symbol_in(ex.head, (:generator, :comprehension, :typed_comprehension))
        append!(body, ex.args)
    else
        signature = _rw_signature(ex.args[1])
        if Meta.isexpr(signature, :call)
            signature.args[1] isa Symbol && push!(n.bound, signature.args[1])
            foreach(a -> _rw_binds!(names, a), @view signature.args[2:end])
        else
            _rw_binds!(names, signature)
        end
        append!(body, @view ex.args[2:end])
    end
    _rw_inside(n, true, true) do
        foreach(name -> _rw_made!(n, name, false), names)
        # What a function returns may be an array of the body.
        foreach(a -> _rw_note!(n, a, true), body)
    end
    push!(n.functions, ex)
    nothing
end

# --- reading the notes ----------------------------------------------------------

# The last place before the write where its name got a new array on every way there.
function _rw_origin(n::_RwNotes, w::_RwWrite)
    origin = nothing
    for m in get(n.made, w.name::Symbol, _RwMade[])
        m.fresh && m.at < w.at && _all_of(id -> id in w.path, m.path) && (origin = m)
    end
    origin
end

# Whether what stands at `at` in `path` can run between `origin` and the write:
# it stands between them, a loop around both runs again without passing `origin`,
# or it stands in a function, which can be called there.
_rw_between(n::_RwNotes, origin::_RwMade, w::_RwWrite, at::Int, path::Vector{Int}) = origin.at < at < w.at ||
    _any_of(id -> haskey(n.starts, id) && (id in w.path ? !(id in origin.path) : id in n.closures), path)

function _rw_alone(n::_RwNotes, w::_RwWrite)
    w.name === nothing && return false
    origin = _rw_origin(n, w)
    origin === nothing && return false
    !_any_of(s -> _rw_between(n, origin, w, s.at, s.path), get(n.shared, w.name, _RwShared[])) &&
        !_any_of(m -> !m.fresh && _rw_between(n, origin, w, m.at, m.path), get(n.made, w.name, _RwMade[])) &&
        # The array of a function's own call; one made outside is written whenever it is called.
        _all_of(id -> !(id in n.closures) || id in origin.path, w.path)
end

# Where the outermost loop or function around `path` starts, or `at` outside any.
_rw_start(n::_RwNotes, at::Int, path) = minimum(id -> get(n.starts, id, at), path; init = at)

function _rw_occurrences!(found::Dict{Symbol,Int}, ex)
    ex isa Symbol && (found[ex] = get(found, ex, 0) + 1)
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) && foreach(a -> _rw_occurrences!(found, a), ex.args)
    found
end

# The names that a function of the body assigns and does not bind itself.
function _rw_assigned_outside!(names::Set{Symbol}, n::_RwNotes, body)
    everywhere = nothing
    for f in n.functions
        inside = _rw_closure_assigned!(Dict{Symbol,Int}(), f, nothing)
        isempty(inside) && continue
        everywhere === nothing && (everywhere = _rw_occurrences!(Dict{Symbol,Int}(), body))
        own = _rw_occurrences!(Dict{Symbol,Int}(), f)
        for name in keys(inside)
            get(everywhere, name, 0) > get(own, name, 0) && push!(names, name)
        end
    end
    names
end

# Stands for every array of the body among the names that a statement writes.
const _RW_EVERY_ARRAY = Symbol("#every array#")

"""
    _rw_find_writes!(writes, body, params)

Puts into `writes.found`, for each expression of `body` that writes in place,
the names it writes: the name of an array that is alone, and `_RW_EVERY_ARRAY`
as well where another name may see the write. Puts into `writes.unsteady` the
names that a function of the body may assign at any time, and into
`writes.held` the dotted calls that may read their arrays after such a write.
`params` are the body's parameters.
"""
function _rw_find_writes!(writes, body, params::Vector{Symbol})
    _rw_may_write(body) || return
    n = _RwNotes()
    union!(n.bound, params, keys(_rw_count!(Dict{Symbol,Int}(), body)))
    _rw_note!(n, body, true)
    put(ex, name) = (push!(get!(() -> Symbol[], writes.found, ex)::Vector{Symbol}, name); nothing)
    from = typemax(Int)
    for w in n.writes
        w.name === nothing || put(w.ex, w.name)
        _rw_alone(n, w) && continue
        put(w.ex, _RW_EVERY_ARRAY)
        _any_of(id -> id in n.closures, w.path) && (from = min(from, _rw_start(n, w.at, w.path)))
    end
    for (at, path) in n.unknown
        from = min(from, _rw_start(n, at, path))
    end
    # The statement that ends after that place holds it, and all others follow.
    for (stop, st) in n.statements
        stop >= from && put(st, _RW_EVERY_ARRAY)
    end
    # A name that only one pattern binds is no definition and is read by none.
    for (ex, name) in n.patterns
        (name in params || length(get(n.made, name, _RwMade[])) > 1) && put(ex, name)
    end
    isempty(n.writes) && isempty(n.unknown) || foreach(ex -> writes.held[ex] = nothing, n.held)
    _rw_assigned_outside!(writes.unsteady, n, body)
    nothing
end

# The names that `ex` itself writes in place, beside what stands inside it. A
# write that the notes do not know stands in an expression made since then.
function _rw_written_names(found::IdDict{Expr,Any}, ex::Expr)
    names = get(found, ex, nothing)
    names === nothing || return names::Vector{Symbol}
    place(left) = Meta.isexpr(left, (:ref, :.)) ||
        Meta.isexpr(left, (:tuple, :parameters, :(::), :...)) && _any_of(place, left.args)
    (ex.head === :(=) || _symbol_in(ex.head, _RW_UPDATES)) && place(ex.args[1]) ||
        _symbol_in(ex.head, _RW_DOTTED_UPDATES) || ex.head === :call && _rw_foreign_writer(ex.args[1]) ?
        _RW_EVERY : _RW_NONE
end
const _RW_EVERY, _RW_NONE = [_RW_EVERY_ARRAY], Symbol[]

# Whether `ex` holds a write that another name may see.
_rw_writes_every(found::IdDict{Expr,Any}, ex) = ex isa Expr && !(ex.head in _RW_OPAQUE) &&
    (_symbol_in(_RW_EVERY_ARRAY, _rw_written_names(found, ex)) || _any_of(a -> _rw_writes_every(found, a), ex.args))

# Whether `ex` gives the name that a `let` around it binds another value, or
# writes its array. A `let` inside that binds the name has one of its own.
function _rw_rebinds(found::IdDict{Expr,Any}, name::Symbol, ex)
    ex isa Expr && !(ex.head in _RW_OPAQUE) || return false
    ex.head === :do && name in _rw_written_names(found, ex.args[1]) && return true
    _symbol_in(ex.head, _RW_CLOSURES) && return haskey(_rw_closure_assigned!(Dict{Symbol,Int}(), ex, nothing), name)
    if ex.head === :let && length(ex.args) == 2
        bindings = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        _any_of(b -> _rw_rebinds(found, name, Meta.isexpr(b, :(=), 2) ? b.args[2] : b), bindings) && return true
        own = _any_of(b -> Meta.isexpr(b, :(=), 2) && name in _rw_binds!(Symbol[], b.args[1]), bindings)
        return !own && _rw_rebinds(found, name, ex.args[2])
    end
    (ex.head === :(=) || _symbol_in(ex.head, _RW_UPDATES)) && name in _rw_binds!(Symbol[], ex.args[1]) && return true
    name in _rw_written_names(found, ex) || haskey(_rw_mutated!(Dict{Symbol,Int}(), ex, nothing), name) ||
        _any_of(a -> _rw_rebinds(found, name, a), ex.args)
end
