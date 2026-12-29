# Equal plate cells share one data-only value.
#
# A plate's cells often derive the same structure from equal data: every
# subject of a simulation scenario shares one regimen and one observation
# grid, so each subject's design (index tables, time grids) is the same value.
# RK evaluates cell values per cell, so a position-batched read computed that
# design once per subject and call and kept one copy per subject, which the
# per-draw work then read (snag data-only-node-r-85fe8c3f: 256 copies of one
# 53 KB index table per read of a 256-subject population).
#
# Where RK evaluates a plate's data-only cell values over the whole domain at
# once, an authored call (or a call of a function of a package or of the
# authoring module) whose arguments compared by value include an array or a
# record runs once per distinct argument tuple, and every cell with that tuple
# receives the same result object. Those evaluations are the data-only part of a
# plate that also reads a position (the per-call prefix plate of a
# position-batched reader, `_replicated_split_plate`, position_cells.jl; bind-time
# partial evaluation, `_partial_plate_recipe`, partial_evaluation.jl) and a plate
# that reads data alone, in either prefix (`_shared_data_plate`). The last keeps
# its own loop unless a cell calls a package's function or reads a value equal
# cells already share: a cell of Base arithmetic costs about what its key costs,
# and its loop may have a vectorized form.
#
# Every key compares identities first, which costs the same whatever an argument's
# size: arguments that are the same objects have equal values, so the second cell
# holding them hashes nothing. An argument that varies across cells is compared by
# value when its object is new, at most once per distinct object: `isequal` alone
# while the table holds one value, otherwise `hash` then `isequal`. The same
# object says the values are equal, but different objects do not
# say they differ. Each subject's rows of a data column are different indices, so
# the column's values gathered for equal subjects are equal values in fresh objects,
# and a call reading them shares only by value. A borrowed reader gathers them
# into one lane buffer instead, which the call compares by value alone and never
# keeps (`_shared_borrowed_step`, below).
#
# Which arguments can skip the comparison by value: a closure or `Ref` operand and
# a value of the closures alone are one object in every cell. A value equal cells
# usually hold as one object (the result of an earlier shared call, a field read of
# such a value, or the cell of an earlier data-only plate whose cells are such
# values: `one_object`) skips it in an expression of Base's functions alone, whose
# cost is about its key's, and not in a package's call, which is what sharing pays
# for. A call of numbers alone (an index, a gathered scalar) costs less than its key
# and runs in every cell, as before; so does a field read `x.name`, whose key would
# hash the whole record to save a load.
#
# Values are unchanged: a pure call of equal arguments returns an equal value,
# and graph values are read-only, so sharing the object is visible only to
# `===`. The table of one shared call is a local of the native plate loop
# (`_lower_authored_plate_loop_native!`): `nothing` before the first cell, a
# `_SharedTable` typed by that call's keys and result from then on, gone when the
# plate returns. A scheduled prefix's chunks share a synchronized table. It is
# never kept on a kernel, shared between reader copies, or reused by a later call,
# so a caller may change its data between
# calls. Anywhere else (a cell kernel called on its own, the plate operation's
# per-cell fallback) the call runs in every cell.
#
# Under automatic differentiation each cell evaluates its call, as before
# (`EnzymeCore.within_autodiff`): sharing saves primal work, and a table of
# results that may be active would need runtime activity.

# An argument compared by identity. `objectid` agrees with `===` for mutable
# and immutable values alike.
struct _SameObject{T}
    x::T
end
Base.hash(s::_SameObject, h::UInt) = hash(objectid(s.x), h)
Base.isequal(a::_SameObject, b::_SameObject) = a.x === b.x

# The calls equal cells share: an authored expression, or a call of a function
# of a package or of the authoring module. Base's and Core's generic functions
# (indexing, arithmetic, concatenation) cost about what their key costs, and
# ReactiveKernels' own operations (plates, scans, derivative rules) are
# structure the lowering reads, so neither is shared. The transforms that stand
# for AbstractFFTs' functions are calls of that package (`_native_transform`).
# One method for every operation type: this runs for every recipe of every
# rebinding.
Base.@nospecializeinfer function _shared_call_op(@nospecialize(op))
    op isa _KernelSourceOp && return true
    # The `on_error = :ignore` twin of a call (error_policy.jl).
    op isa _IgnoredThrowFunction && return _shared_call_op(getfield(op, :f))
    op isa Function || return false
    root = Base.moduleroot(parentmodule(typeof(op)))
    root === Base.moduleroot(@__MODULE__) && return _native_transform(op)
    !(root === Base || root === Core)
end

# A value that is a few numbers: cheaper to compute than to key.
_shared_scalar(::Type) = false
_shared_scalar(::Type{<:Union{Number,Symbol,Char,Nothing,Missing}}) = true

# Worth a key when an argument compared by value is more than a number, or when
# no argument is compared by value: the key is then a few identities.
@generated function _shared_worthwhile(::Val{V}, args::Tuple) where {V}
    !any(V) || any(i -> V[i] && !_shared_scalar(fieldtype(args, i)), 1:fieldcount(args))
end

@generated function _shared_key(::Val{V}, args::Tuple) where {V}
    Expr(:tuple, (V[i] ? :(getfield(args, $i)) :
                  :(_SameObject(getfield(args, $i))) for i in 1:fieldcount(args))...)
end

# The key of the arguments' identities alone.
@generated function _shared_objects(args::Tuple)
    Expr(:tuple, (:(_SameObject(getfield(args, $i))) for i in 1:fieldcount(args))...)
end

# One shared call's results: by the identities of the arguments (`objects`), and by
# the key that compares them by value (`values`), reached only for new objects.
struct _SharedTable{O,K,T}
    objects::Dict{O,T}
    values::Dict{K,T}
end

# The result for `args` (`objects` and `key` being their two keys), computed by the
# first cell with equal arguments.
@inline function _shared_result(f::F, table::_SharedTable, objects, key, args::Tuple) where {F}
    get!(table.objects, objects) do
        # A common plate has only one distinct argument tuple, but gathers
        # produce a fresh copy in every cell. Compare that sole entry directly:
        # hashing its arrays first costs more than the equality check itself.
        # Once a second distinct tuple appears, keep the dictionary lookup so
        # diverse cells never search a growing list of earlier arguments.
        if length(table.values) == 1
            entry = first(table.values)
            isequal(first(entry), key) && return last(entry)
        end
        get!(() -> f(args...), table.values, key)
    end
end

"""
    _SharedCall{Value}(f)

A plate cell's call of `f` that cells with equal arguments share. Cells compare
their arguments by identity, then, when those objects are new, compare each
argument `i` with `Value[i]` by value. Called on its own it calls `f`; the native
plate loop shares it through `_shared_step` and a table of its own.
"""
struct _SharedCall{Value,F}
    f::F
end
_SharedCall{Value}(f::F) where {Value,F} = _SharedCall{Value,F}(f)
@inline (c::_SharedCall)(args::Vararg{Any,N}) where {N} = c.f(args...)
_opname(c::_SharedCall) = "shared(" * _opname(c.f) * ")"
# The `on_error = :ignore` body (error_policy.jl) shares the throw-stripped call.
_kernel_ignore_throw_op(c::_SharedCall{V}) where {V} = _SharedCall{V}(_kernel_ignore_throw_op(c.f))

# One cell's evaluation of shared call `c`, with the plate loop's table for
# it: `nothing` before the first cell that keys it. Returns the table (created
# at that first cell, typed by the call's keys and result) and the cell's
# value, which is the first equal cell's result object.
@inline function _shared_step(table, c::_SharedCall{V}, args::Vararg{Any,N}) where {V,N}
    (EnzymeCore.within_autodiff() || !_shared_worthwhile(Val(V), args)) &&
        return (table, c.f(args...))
    objects = _shared_objects(args)
    key = _shared_key(Val(V), args)
    R = _promote_op(c.f, map(typeof, args)...)
    T = isconcretetype(R) ? R : Any
    shared = _shared_table(table, typeof(objects), typeof(key), T)
    shared === nothing && return (table, c.f(args...))
    (shared, _shared_result(c.f, shared, objects, key, args)::T)
end
# Any other operation in a shared call's slot is called in every cell.
@inline _shared_step(table, f, args::Vararg{Any,N}) where {N} = (table, f(args...))
@inline _shared_table(::Nothing, ::Type{O}, ::Type{K}, ::Type{T}) where {O,K,T} =
    _SharedTable(Dict{O,T}(), Dict{K,T}())
@inline _shared_table(table::_SharedTable{O,K,T}, ::Type{O}, ::Type{K}, ::Type{T}) where {O,K,T} = table
# A cell whose arguments have other types than the first keyed cell's keeps
# its own evaluation.
@inline _shared_table(table, ::Type, ::Type, ::Type) = nothing

"""
    BindingCache()

Share results of pure, data-only helpers and indexing across bound
[`prepare`](@ref) calls. For example, create `cache = BindingCache()` and
validate each row of a plate with
`prepare(child; bound = (; row), binding_cache = cache)(stand_in)`.
Then call `prepare(parent; bound = (; rows), binding_cache = cache)`.

Only selected data-only operations with concrete results participate.
Reuse requires matching operations, captures, settings and typed arguments.
Dense arrays of primitive numbers can match by value. Other objects must be
identical. A miss runs the operation normally. Keep stand-ins positional
so they stay live. Calling a prepared kernel never consults this cache.

The cache retains operands and results for its lifetime. Keep bound data,
captures and shared values read-only and use a fresh cache for each binding.
[`PreparationCache`](@ref) separately reuses programs across bindings.
"""
struct BindingCache
    lock::ReentrantLock
    tables::Dict{Any,Any}
end
BindingCache() = BindingCache(ReentrantLock(), Dict{Any,Any}())

# A runtime input of a data-prefix program only. The graph's program cache
# never owns this object. A splice copies the operation, including its
# captures, even when it renames every input and output and adds a CSE key.
struct _BindingContext
    cache::BindingCache
    settings::Tuple{Bool,Bool,Bool,Symbol,Bool,Bool,Bool,Bool}
end

struct _BindingCall{F}
    f::F
end

# Compare dense arrays of plain numbers by value after the identity lookup.
# Other objects can carry semantics that isequal ignores (e.g. the fields of
# an AbstractArray wrapper). The concrete argument tuple type separates
# Julia dispatch even when isequal(1, 1.0).
_binding_operand(x) = _SameObject(x)
_binding_operand(x::Array{T}) where {T} =
    isconcretetype(T) && T <: _PartialPlateScalar ? x : _SameObject(x)

@inline function (call::_BindingCall)(ctx::_BindingContext, args::Vararg{Any,N}) where {N}
    f = call.f
    R = _promote_op(f, map(typeof, args)...)
    isconcretetype(R) || return f(args...)
    objects = _shared_objects(args)
    key = map(_binding_operand, args)
    cache = ctx.cache
    slot = (ctx.settings, _SameObject(f), typeof(args))
    @lock cache.lock begin
        table = get!(cache.tables, slot) do
            _shared_table(nothing, typeof(objects), typeof(key), R)
        end
        typed = table::_SharedTable{typeof(objects),typeof(key),R}
        _shared_result(f, typed, objects, key, args)::R
    end
end

# Leave structural operations, field reads, arithmetic rewrites and nodes
# lifted speculatively from behind live guards to their usual lowering.
function _binding_candidate(r::Recipe, speculative)
    (r.effectful || isempty(r.inputs) || length(r.outputs) != 1 ||
        haskey(speculative, r.id)) && return false
    r.op === getindex && return true
    _shared_call_op(r.op) || return false
    r.op isa _KernelSourceOp || return true
    source = r.source
    source isa Expr || return false
    source.head === :ref && return true
    source.head === :call || return false
    # The native cell analysis requires capture-free source because it
    # rewrites the expression. Here the original operation runs intact.
    captures = _source_capture_names(getfield(r.op, :f))
    isempty(captures) && return _shared_package_call(r)
    callee = first(source.args)
    callee in captures || _shared_call_op(_cell_binding(callee, r.op.mod))
end

# Borrowed arguments. In a position residual a cell's dotted call or slice fills
# a lane slot (`_lower_authored_plate_loop_native!`, `_plate_nested_native!`):
# one buffer, rewritten by every cell. A shared call that reads such a value
# directly (`Borrowed[i]`, `_shared_borrowed_inputs`) cannot key it by identity,
# which is the same in every cell, nor keep it, which the next cell rewrites
# (snag position-shared-4771ab38). It compares it by value alone and, for a new
# design, keys and calls an owned copy, so the buffer stays in its slot while
# equal cells still share one evaluation.

# A key with its content hash: a lookup hashes the arguments once, and the
# owned copy it stores reuses that hash.
struct _HashedKey{K}
    key::K
    hash::UInt
end
Base.hash(k::_HashedKey, h::UInt) = hash(k.hash, h)
Base.isequal(a::_HashedKey, b::_HashedKey) = a.hash === b.hash && isequal(a.key, b.key)

# One shared call's results by its arguments' values alone (`_shared_borrowed_step`).
struct _SharedValueTable{K,T}
    values::Dict{_HashedKey{K},T}
end
struct _SharedMiss end

# An owned copy of a borrowed argument, of the same type: a dense array of plain
# values copies its elements; anything else may hold rewritten storage deeper
# down (a slice of a plate whose cells are arrays), so it is copied whole.
@inline _shared_own(x::Array{T}) where {T} = isbitstype(T) ? copy(x) : deepcopy(x)
@inline _shared_own(x) = isbits(x) ? x : deepcopy(x)
@generated function _shared_owned(::Val{B}, args::Tuple) where {B}
    Expr(:tuple, (B[i] ? :(_shared_own(getfield(args, $i))) : :(getfield(args, $i))
                  for i in 1:fieldcount(args))...)
end
@generated _shared_by_value_or(::Val{V}, ::Val{B}) where {V,B} = :(Val($(map(|, V, B))))

@inline _shared_value_table(::Nothing, ::Type{K}, ::Type{T}) where {K,T} =
    _SharedValueTable{K,T}(Dict{_HashedKey{K},T}())
@inline _shared_value_table(table::_SharedValueTable{K,T}, ::Type{K}, ::Type{T}) where {K,T} = table
@inline _shared_value_table(table, ::Type, ::Type) = nothing

# The result for `args` (`key` their key by value), computed from an owned copy
# of the borrowed ones by the first cell with equal arguments. While the table
# holds one value its key is compared directly, unhashed (`_shared_result`).
@inline function _shared_value_result(f::F, table::_SharedValueTable{K,T}, key::K,
                                      ::Val{W}, ::Val{B}, args::Tuple) where {F,K,T,W,B}
    values = table.values
    if length(values) == 1
        entry = first(values)
        isequal(first(entry).key, key) && return last(entry)
    end
    hashed = _HashedKey{K}(key, hash(key))
    found = get(values, hashed, _SharedMiss())
    found isa _SharedMiss || return found
    owned = _shared_owned(Val(B), args)
    value = f(owned...)
    values[_HashedKey{K}(_shared_key(Val(W), owned)::K, hashed.hash)] = value
    value
end

# One cell's evaluation of shared call `c` whose arguments `Borrowed[i]` are
# borrowed, with the plate loop's table for it, as `_shared_step`. Lane slots
# exist only in a position residual, which is never differentiated, so under
# automatic differentiation the call runs as `_shared_step` runs it.
@inline function _shared_borrowed_step(table, c::_SharedCall{V}, ::Val{B},
                                       args::Vararg{Any,N}) where {V,B,N}
    EnzymeCore.within_autodiff() && return (table, c.f(args...))
    by_value = _shared_by_value_or(Val(V), Val(B))
    # Only borrowed numbers: nothing to own, and cheaper to compute than to key.
    _shared_worthwhile(by_value, args) || return (table, c.f(args...))
    key = _shared_key(by_value, args)
    R = _promote_op(c.f, map(typeof, args)...)
    T = isconcretetype(R) ? R : Any
    shared = _shared_value_table(table, typeof(key), T)
    shared === nothing && return (table, c.f(_shared_owned(Val(B), args)...))
    (shared, _shared_value_result(c.f, shared, key, by_value, Val(B), args)::T)
end
@inline _shared_borrowed_step(table, f, ::Val, args::Vararg{Any,N}) where {N} =
    (table, f(args...))

# A scheduled prefix shares one table across its chunks, for this call only.
# Reserve a key under the lock, then evaluate outside it: distinct expensive
# calls run concurrently, while equal cells wait for the same result. Failed
# evaluations also wake every waiter before the scheduler joins the tasks.
mutable struct _ConcurrentSharedTable
    lock::ReentrantLock
    table::Any
end
_ConcurrentSharedTable() = _ConcurrentSharedTable(ReentrantLock(), nothing)

mutable struct _SharedPending{T}
    ready::Base.Event
    value::Union{Nothing,Some{T}}
    error::Union{Nothing,Some{Any}}
end
_SharedPending{T}() where {T} = _SharedPending{T}(Base.Event(), nothing, nothing)

@inline function _shared_step(slot::_ConcurrentSharedTable, c::_SharedCall{V},
                              args::Vararg{Any,N}) where {V,N}
    (EnzymeCore.within_autodiff() || !_shared_worthwhile(Val(V), args)) &&
        return (slot, c.f(args...))
    objects, key = _shared_objects(args), _shared_key(Val(V), args)
    R = _promote_op(c.f, map(typeof, args)...)
    T = isconcretetype(R) ? R : Any
    pending, owner = _shared_reserve!(slot, objects, key, T)
    pending === nothing && return (slot, c.f(args...))
    if owner
        try
            pending.value = Some{T}(c.f(args...))
        catch error
            pending.error = Some{Any}(error)
        finally
            notify(pending.ready)
        end
    else
        wait(pending.ready)
    end
    pending.error === nothing || throw(something(pending.error))
    (slot, something(pending.value)::T)
end
# A scheduled prefix has no lane slots; owned copies keep it correct regardless.
@inline _shared_borrowed_step(slot::_ConcurrentSharedTable, c::_SharedCall, ::Val{B},
                              args::Vararg{Any,N}) where {B,N} =
    _shared_step(slot, c, _shared_owned(Val(B), args)...)

function _shared_reserve!(slot::_ConcurrentSharedTable, objects::O, key::K,
                          ::Type{T}) where {O,K,T}
    lock(slot.lock)
    try
        table = _concurrent_shared_table(slot, O, K, _SharedPending{T})
        table === nothing && return (nothing, false)
        # A `Ref`, not a reassigned local: a closure would box that local.
        owner = Ref(false)
        pending = _shared_result(table, objects, key, ()) do
            owner[] = true
            _SharedPending{T}()
        end
        (pending, owner[])
    finally
        unlock(slot.lock)
    end
end

# The slot's table for keys `O` and `K` and pending results `P`: created by the
# first cell that keys the call, `nothing` for a cell whose arguments have other
# types than that cell's. The generated body creates the slot before any cell
# has run, so it cannot type the table, and the slot holds it untyped. This
# read is the one untyped value of a scheduled prefix's cells
# (`_CODE_FINDINGS_JUSTIFIED`); it is made under the lock that every shared
# cell takes anyway, and what it returns is typed.
function _concurrent_shared_table(slot::_ConcurrentSharedTable, ::Type{O}, ::Type{K},
                                  ::Type{P}) where {O,K,P}
    current = slot.table
    if current === nothing
        table = _SharedTable(Dict{O,P}(), Dict{K,P}())
        slot.table = table
        return table
    end
    current isa _SharedTable{O,K,P} ? current : nothing
end

# The step of a shared call `operation` of `args` with table `table`, in a
# plate loop's body: it returns the table and the cell's value. `borrowed`
# marks the arguments it borrows, or is `nothing` when none is.
function _shared_step_expr(table::Symbol, operation, args, borrowed::Union{Nothing,Vector{Bool}})
    borrowed === nothing &&
        return Expr(:call, GlobalRef(@__MODULE__, :_shared_step), table, operation, args...)
    length(borrowed) == length(args) || throw(ArgumentError(
        "a shared call borrows $(length(borrowed)) arguments of $(length(args))"))
    Expr(:call, GlobalRef(@__MODULE__, :_shared_borrowed_step), table, operation,
         Expr(:call, GlobalRef(Base, :Val), Expr(:tuple, borrowed...)), args...)
end

# The parameter of a cell lowering that holds recipe `id`'s table, or `nothing`
# when the lowering is not embedded in a plate loop that carries one.
function _shared_table_param(shares::Vector{Pair{Int,Symbol}}, id::Int)
    index = findfirst(pair -> first(pair) == id, shares)
    index === nothing ? nothing : last(shares[index])
end

# The values of cell plan `p` that one of its shared calls keeps, directly or
# through other values the cell computes. A shared call's table keeps its
# arguments, and its results, until the plate returns, and a later cell is
# compared with them, by identity first. So none of these values may live in
# storage a later cell rewrites: a lane slot's buffer is one object in every
# cell, which made every cell after the first read the first cell's result,
# whatever it had gathered (snag position-shared-4771ab38). The lowering gives
# these values no lane slot (`_lower_authored_plate_loop_native!`,
# `_plate_nested_native!`), so each cell allocates its own. A value reaches a
# rewritten buffer only through the values it was computed from, hence the
# closure over the cell's other recipes; they need not be listed in dependency
# order. A shared call's result holds only what its table keeps, so the
# closure stops there.
#
# An argument the call borrows (`_shared_borrowed_input`) is not kept: it may
# stay in its slot, and so may what it is computed from. `fixed` holds values
# that get no slot whatever the call does (the cell's inputs, and its result
# where the plate stores it by reference), which therefore cannot be borrowed.
function _shared_keyed_values(p::Plan; borrow::Bool = false, fixed = ())
    g = p.graph
    keyed = Set{ValueId}()
    any(r -> r.op isa _SharedCall, p.recipes) || return keyed
    for r in p.recipes
        r.op isa _SharedCall || continue
        for i in eachindex(r.inputs)
            borrow && _shared_borrowed_input(p, r, i, fixed) && continue
            push!(keyed, canon_id(g, r.inputs[i].id))
        end
    end
    grew = true
    while grew
        grew = false
        for r in p.recipes
            r.op isa _SharedCall && continue
            any(v -> canon_id(g, v.id) in keyed, r.outputs) || continue
            for v in r.inputs
                cid = canon_id(g, v.id)
                cid in keyed && continue
                push!(keyed, cid)
                grew = true
            end
        end
    end
    keyed
end

# Whether shared call `r` of cell plan `p` may borrow its argument `i`: one it
# compares by value, varying across cells, that a dotted call or a slice of the
# cell produces (`_lane_source_eligible`), the values whose lane slot holds one
# dense array. A plate's or scan's value keeps the rule above: its cells may
# live in per-cell tables (`_lane_cell_take!`) that the next outer cell refills,
# which an owned copy would have to copy whole.
function _shared_borrowed_input(p::Plan, r::Recipe, i::Int, fixed = ())
    _shared_call_by_value(r.op)[i] || return false
    cid = canon_id(p.graph, r.inputs[i].id)
    cid in fixed && return false
    producer = get(p.producer, cid, nothing)
    producer isa Recipe && length(producer.outputs) == 1 && _lane_source_eligible(producer)
end
_shared_call_by_value(::_SharedCall{V}) where {V} = V

# Which arguments of shared call `r` of cell plan `p` are borrowed, given the
# values the cell's shared calls keep (`keyed`): `nothing` when none is.
function _shared_borrowed_inputs(p::Plan, r::Recipe, keyed::Set{ValueId}, fixed = ())
    borrowed = Bool[_shared_borrowed_input(p, r, i, fixed) &&
                    !(canon_id(p.graph, r.inputs[i].id) in keyed) for i in eachindex(r.inputs)]
    any(borrowed) ? borrowed : nothing
end

# Whether recipe `q` is the property read `x.name` of one value.
function _shared_field_read(q::Recipe)
    q.op isa _KernelSourceOp && length(q.inputs) == 1 || return false
    analyzed = _cell_native(q; outlined = true)
    analyzed === nothing ? false : _native_field_read(analyzed...)
end

# Whether expression `ex`, over `params`, names a function of a package or of the
# authoring module.
function _names_package_function(ex, params, mod)
    if ex isa Symbol || ex isa GlobalRef
        ex in params && return false
        f = _cell_binding(ex, mod)
        return f isa Function && _shared_call_op(f)
    end
    ex isa Expr || return false
    any(arg -> _names_package_function(arg, params, mod), ex.args)
end

# Whether recipe `q` calls a function of a package or of the authoring module,
# as far as its source shows: an expression of Base's functions does not.
function _shared_package_call(q::Recipe)
    q.op isa _KernelSourceOp || return true
    analyzed = _cell_native(q; outlined = true, branches = true)
    analyzed === nothing ? false : _names_package_function(analyzed...)
end

# The shared calls of a cell's recipes `recipes` (in order), in graph `g`: each
# call (`_shared_call_op`) that reads a cell-varying value (`varying`) becomes a
# `_SharedCall`, except a field read, which stays as it is. `one_object` holds the
# values equal cells usually hold as one object: it starts with the cell's arguments
# of that kind and gains each shared call's result and each field read of a value
# already in it. A varying argument is compared by value when its object is new,
# unless it is in `one_object` and the call is an expression of Base's functions
# alone (`_shared_package_call`). With `package_calls_only`, such an expression is
# shared only if all its varying arguments are in `one_object`. `readable` maps each
# rewritten recipe's id to the rewritten recipe.
function _shared_cell_calls(g::Graph, recipes::Vector{Recipe}, varying::Set{ValueId},
                            readable, one_object::Set{ValueId};
                            package_calls_only::Bool = false)
    rewritten = Recipe[]
    compared = Set{ValueId}()
    for q in recipes
        if _shared_call_op(q.op) && !q.effectful && length(q.outputs) == 1
            ids = ValueId[canon_id(g, v.id) for v in q.inputs]
            output = canon_id(g, only(q.outputs).id)
            if any(id -> id in varying, ids)
                if _shared_field_read(q)
                    only(ids) in one_object && push!(one_object, output)
                else
                    package = _shared_package_call(q)
                    held = all(id -> !(id in varying) || id in one_object, ids)
                    if !package_calls_only || held || package
                        by_value = Tuple(id in varying && (package || !(id in one_object)) for id in ids)
                        shared = Recipe(q.id, q.inputs, q.outputs, _SharedCall{by_value}(_kept_call(q)),
                                        q.cost, nothing, false)
                        readable[q.id] = shared
                        push!(one_object, output)
                        push!(rewritten, shared)
                        union!(compared, (id for id in ids if id in varying))
                        continue
                    end
                end
            end
        end
        push!(rewritten, q)
    end
    # One object is taken for one value, also in a later cell, and a table keeps it.
    owned, asked = _kept_behind(g, rewritten, compared)
    for (i, q) in enumerate(rewritten)
        kept = _kept_recipe(q, owned, asked)
        kept === q || (rewritten[i] = readable[q.id] = kept)
    end
    rewritten
end

# Whether the cell of plate `recipe` has one output per recipe and one
# distinguished result, as the native plate lowering and these rewrites expect.
Base.@nospecializeinfer function _plate_cell_rewritable(
        recipe::Recipe, @nospecialize(op::_AuthoredPlateOp))
    kernel = op.kernel
    inner = kernel.plan
    length(recipe.outputs) == 1 || return false
    length(inner.have) == length(recipe.inputs) || return false
    length(inner.want) == 1 || return false
    length(kernel.lowered_recipes) == length(inner.recipes) || return false
    assigned = Set(canon_id(inner.graph, v.id) for v in inner.have)
    for q in inner.recipes
        q.effectful && return false
        length(q.outputs) == 1 || return false
        cid = canon_id(inner.graph, only(q.outputs).id)
        cid in assigned && return false
        push!(assigned, cid)
    end
    true
end

# A plate that reads data alone, with its cells' calls shared. `one_object` holds
# the outer values whose cells equal cells usually hold as one object: the plate
# reads those as such and joins them when its own result is such a value. A plate
# whose output is in `kept` stays as it is, as does one with nothing to share.
_shared_data_plate(g, recipe, op, kept, one_object) = recipe
Base.@nospecializeinfer function _shared_data_plate(
        g, recipe::Recipe, @nospecialize(op::_AuthoredPlateOp), kept::Set{ValueId},
        one_object::Set{ValueId})
    _plate_cell_rewritable(recipe, op) || return recipe
    any(v -> canon_id(g, v.id) in kept, recipe.outputs) && return recipe
    atomic = _plate_atomic(op)
    kernel = op.kernel
    inner = kernel.plan::Plan
    ig = inner.graph
    varying = Set{ValueId}()
    same = Set{ValueId}()
    for j in eachindex(inner.have)
        j in atomic && continue
        cid = canon_id(ig, inner.have[j].id)
        push!(varying, cid)
        canon_id(g, recipe.inputs[j].id) in one_object && push!(same, cid)
    end
    isempty(varying) && return recipe
    for q in inner.recipes
        any(v -> canon_id(ig, v.id) in varying, q.inputs) &&
            push!(varying, canon_id(ig, only(q.outputs).id))
    end
    readable = _dict_from(Dict{Int,Any}, (q.id => source for (q, source) in
                                          zip(inner.recipes, kernel.lowered_recipes)))
    rewritten = _shared_cell_calls(ig, inner.recipes, varying, readable, same;
                                   package_calls_only = true)
    canon_id(ig, only(inner.want).id) in same &&
        push!(one_object, canon_id(g, only(recipe.outputs).id))
    any(q -> q.op isa _SharedCall, rewritten) || return recipe
    template = Plan(ig, inner.have, inner.want, inner.recipes, inner.producer,
                    inner.cost, inner.candidates)
    shared = _position_cell_kernel(_partial_subplan(template, inner.have, inner.want, rewritten),
                                   readable)
    Recipe(recipe.id, recipe.inputs, recipe.outputs,
           _authored_plate_op(shared, atomic, op.axis_checks),
           recipe.cost, nothing, recipe.effectful, recipe.source)
end

# The values of plan `p` a data-only plate must not share cells for: what the
# caller receives, whose cells it may write, and what a plate-cell reader selects
# from, whose lowering reads the plate itself.
Base.@nospecializeinfer function _shared_kept_values(p::Plan)
    kept = Set{ValueId}(canon_id(p.graph, v.id) for v in p.want)
    for r in p.recipes
        r.op isa _AuthoredPlateCellLike || continue
        foreach(v -> push!(kept, canon_id(p.graph, v.id)), r.inputs)
    end
    kept
end

# Bind time (`_partial_plate_recipe`): which of recipe `r`'s broadcast arguments
# `args` are compared by value when their objects are new, or `nothing` when no
# shared evaluation is worth a key and every cell keeps its own. A `Ref` operand (an
# atomic argument or a value of the closures alone) is not compared by value, nor
# are the cell values of a value equal cells usually hold as one object (`shared`)
# unless the recipe calls a package's function (`package`); a per-cell array of
# numbers is not worth a key. A recipe with no argument compared by value keys
# identities alone.
Base.@nospecializeinfer function _partial_shared_by_value(
        r::Recipe, @nospecialize(args::Tuple), g::Graph, shared::Set{ValueId}, package::Bool)
    _shared_call_op(r.op) && !r.effectful || return nothing
    by_value = Vector{Bool}(undef, length(args))
    worthwhile = false
    per_cell = false
    for i in eachindex(by_value)
        arg = args[i]
        by_value[i] = !(arg isa Ref) && (package || !(canon_id(g, r.inputs[i].id) in shared))
        per_cell |= arg isa AbstractArray
        worthwhile |= by_value[i] && arg isa AbstractArray && !_shared_scalar(_runtime_call(eltype, arg))
    end
    worthwhile || (per_cell && !any(by_value)) ? Tuple(by_value) : nothing
end

# Every cell's value of one data-only recipe, broadcast over the plate's bound
# domain in `batch`, into `result`, cells with equal arguments (`Value`, as
# `_partial_shared_by_value` gives it) receiving the first such cell's result
# object.
function _shared_cell_values!(result, batch::Base.Broadcast.Broadcasted, ::Val{V}) where {V}
    isempty(CartesianIndices(axes(batch))) && return result
    args = Base.Broadcast._getindex(batch.args, first(CartesianIndices(axes(batch))))
    table = _shared_table(nothing, typeof(_shared_objects(args)),
                          typeof(_shared_key(Val(V), args)), eltype(result))
    _shared_cell_values!(result, batch, Val(V), table)
end
function _shared_cell_values!(result, batch::Base.Broadcast.Broadcasted, ::Val{V},
                              table::_SharedTable{O,K}) where {V,O,K}
    f = batch.f
    for index in CartesianIndices(axes(batch))
        args = Base.Broadcast._getindex(batch.args, index)
        objects = _shared_objects(args)
        key = _shared_key(Val(V), args)
        result[index] = objects isa O && key isa K ?
            _shared_result(f, table, objects, key, args) : f(args...)
    end
    result
end
