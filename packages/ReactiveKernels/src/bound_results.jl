# An ordinary call can return a stored array, or an alias of it through a
# live operation such as a column selection. Compare the storage in the
# constants with that of the caller once, while both are available. The
# table also distinguishes rows of a list like [exp.(s), s]. Its entries
# are binding data, independent of the compiled program.
struct _BoundStorage
    groups::Dict{UInt,UInt}
    arrays::Vector{AbstractArray}
end

# Per-chain copies of a prepared kernel have new storage. Julia can even
# give a matrix and its vec separate memory in the copy. Remember which
# arrays belonged together when the kernel was bound.
function Base.deepcopy_internal(storage::_BoundStorage, memo::IdDict)
    haskey(memo, storage) && return memo[storage]::_BoundStorage
    result = _BoundStorage(Dict{UInt,UInt}(), AbstractArray[])
    memo[storage] = result
    for x in storage.arrays
        y = Base.deepcopy_internal(x, memo)
        push!(result.arrays, y)
        result.groups[first(_storage_identities(y))] = storage.groups[first(_storage_identities(x))]
    end
    result
end

function _bound_result_plan(p::Plan, @nospecialize(data::Tuple))
    _all_of(v -> _holds_no_array(valtype(v)), p.want) && return p
    ids = Set{UInt}()
    seen = Base.IdSet{Any}()
    for r in p.recipes
        r.op isa _BoundConstant && _storage_ids!(ids, r.op.value, seen)
    end
    isempty(ids) && return p
    setdiff!(ids, _storage_ids!(Set{UInt}(), data, Base.IdSet{Any}()))
    isempty(ids) && return p
    storage = _BoundStorage(Dict{UInt,UInt}(), AbstractArray[])
    for x in seen
        x isa AbstractArray || continue
        id = first(_storage_identities(x))
        id in ids || continue
        push!(storage.arrays, x)
        get!(storage.groups, id, UInt(length(storage.arrays)))
    end
    isempty(storage.arrays) && return p

    # An ordinary constant slot so rebinding replaces the table as well as
    # the arrays. Only the private copy of the value registry grows.
    g = p.graph
    copied = Graph(copy(g.values), copy(g.recipes), copy(g.producers),
                   copy(g.aliases), g.version, nothing, copy(g.checks))
    v = value!(copied, :bound_storage, _BoundStorage)
    id = minimum((r.id for r in p.recipes); init = 0) - 1
    extra = Recipe(id, (), (v,), _BoundConstant(storage), 0.0, nothing, false)
    _partial_subplan(copied, p.have, p.want, vcat(p.recipes, extra))
end

# Only at the ordinary native return. Other consumers of a stored value,
# including the borrowed program, keep reading it in place.
function _own_bound_return!(ast::Expr, @nospecialize(recipes::Tuple))
    for i in nfields(recipes):-1:1
        op = getfield(recipes, i).op
        op isa _BoundConstant && op.value isa _BoundStorage || continue
        ret = last(ast.args[2].args)
        ret.args[1] = Expr(:call, GlobalRef(@__MODULE__, :_own_bound_result),
                           only(ret.args), Expr(:ref, _CONSTANTS_ARG, i))
        return
    end
end

# For a device, the program without that copy and the constants without the
# table, which is no plain data. Its slots only read the stored arrays, and a
# launch copies the results out.
function _lent_bound_return(ast::Expr)
    body = ast.args[2]
    ret = last(body.args)
    Meta.isexpr(ret, :return, 1) && Meta.isexpr(ret.args[1], :call, 3) &&
        ret.args[1].args[1] == GlobalRef(@__MODULE__, :_own_bound_result) || return ast
    Expr(ast.head, ast.args[1],
         Expr(:block, body.args[1:end-1]..., Expr(:return, ret.args[1].args[2])))
end
_without_bound_storage(constants::Tuple) =
    _any_of(c -> c isa _BoundStorage, constants) ?
        _tuple(Any[c isa _BoundStorage ? nothing : c for c in constants]) : constants

# Most results have at most one array field and need no table. If there can
# be several arrays, remember copies by storage so two views, or a matrix
# and its vec, see the same writes. Keep the original rank for identity
# and a flat view of the same copy for reshapes.
_array_family(::Type{T}) where {T} =
    T <: Array ? Vector{eltype(T)} : T <: BitArray ? BitVector : T
function _result_arrays!(types, T, visiting = Base.IdSet{Any}())
    (_holds_no_array(T) || T <: _NoStorage) && return
    # An abstract entry or recursive row type needs the run-time walk.
    (!isconcretetype(T) || T in visiting) && return push!(types, Any)
    push!(visiting, T)
    if ismutabletype(T)
        T <: Union{AbstractArray,Base.RefValue} && push!(types, T)
        T <: Union{Array,Base.RefValue} && _result_arrays!(types, eltype(T), visiting)
    else
        foreach(F -> _result_arrays!(types, F, visiting), fieldtypes(T))
    end
    delete!(visiting, T)
end

# A list of Any can hold itself. Trace back from stored arrays to just
# those containers that need a copy. Mark each edge once, including back
# edges. A graph entirely owned by the caller comes back untouched.
struct _OpaqueCopies
    needed::Base.IdSet{Any}
    tables::IdDict{Any,Any}
end
function _result_parents!(parents, pending, groups, outer, x)
    T = typeof(x)
    (_holds_no_array(T) || x isa _NoStorage) && return
    if ismutabletype(T)
        x isa Union{AbstractArray,Base.RefValue} || return
        if haskey(parents, x)
            push!(parents[x], outer)
            return
        end
        parents[x] = Any[outer]
        x isa AbstractArray && haskey(groups, first(_storage_identities(x))) && push!(pending, x)
        if x isa Array && !_holds_no_array(eltype(T))
            for i in eachindex(x)
                isassigned(x, i) && _result_parents!(parents, pending, groups, x, x[i])
            end
        elseif x isa Base.RefValue && isassigned(x)
            _result_parents!(parents, pending, groups, x, x[])
        end
    else
        for i in 1:nfields(x)
            isdefined(x, i) && _result_parents!(parents, pending, groups, outer, getfield(x, i))
        end
    end
end
function _opaque_copies(x, groups)
    parents, pending = IdDict{Any,Vector{Any}}(), Any[]
    _result_parents!(parents, pending, groups, nothing, x)
    needed = Base.IdSet{Any}()
    while !isempty(pending)
        v = pop!(pending)
        (v === nothing || v in needed) && continue
        push!(needed, v)
        append!(pending, parents[v])
    end
    _OpaqueCopies(needed, IdDict{Any,Any}())
end

@generated function _own_bound_result(x::T, stored) where {T}
    types = Any[]
    _result_arrays!(types, T)
    Any in types && return :(_bound_result(x, stored.groups, _opaque_copies(x, stored.groups)))
    tables = unique(vcat(types, Any[_array_family(U) for U in types]))
    copies = length(types) <= 1 ? nothing :
        Expr(:tuple, (:(Dict{UInt,$U}()) for U in tables)...)
    :(_bound_result(x, stored.groups, $copies))
end

# Rebuild a record or array wrapper with the same fields, including a
# view's original indices and strides. Its parent can be another result.
@generated function _bound_result(x::T, groups, copies) where {T}
    result = if _holds_no_array(T) || T <: _NoStorage
        :x
    elseif T <: AbstractArray && ismutabletype(T)
        :(_bound_array(x, groups, copies))
    elseif T <: Base.RefValue
        :(_bound_ref(x, groups, copies))
    elseif ismutabletype(T) || !isstructtype(T) || fieldcount(T) == 0
        :x
    else
        _with_fields(T, Any[:(_bound_result(getfield(x, $i), groups, copies))
                            for i in 1:fieldcount(T)])
    end
    Expr(:block, Expr(:meta, :inline), result)
end

@generated function _copy_table(::Type{T}, copies::C) where {T,C}
    C === Nothing && return :(nothing)
    i = findfirst(==(Dict{UInt,T}), fieldtypes(C))
    i === nothing ? :(nothing) : :(getfield(copies, $i))
end

_copy_table(::Type{T}, copies::_OpaqueCopies) where {T} =
    get!(Dict{UInt,T}, copies.tables, T)::Dict{UInt,T}

@inline function _bound_ref(x::T, groups, copies) where {T<:Base.RefValue}
    isassigned(x) || return x
    table = _copy_table(T, copies)
    key = objectid(x)
    table !== nothing && haskey(table, key) && return table[key]
    if copies isa _OpaqueCopies
        x in copies.needed || return x
        y = table[key] = T()
        y[] = _bound_result(x[], groups, copies)
        return y
    end
    item = _bound_result(x[], groups, copies)
    item === x[] && return x
    y = T(item)
    table !== nothing && (table[key] = y)
    y
end

@inline function _bound_array(x::T, groups, copies) where {T}
    storage = first(_storage_identities(x))
    own = haskey(groups, storage)
    if copies isa _OpaqueCopies
        x in copies.needed || return x
    elseif !(T <: Array && !_holds_no_array(eltype(T)))
        own || return x
    end
    id = own ? groups[storage] : storage
    table = _copy_table(T, copies)
    flat = _copy_table(_array_family(T), copies)
    key = T <: Union{Array,BitArray} && ndims(T) != 1 ? objectid(x) : id
    if table !== nothing
        haskey(table, key) && return table[key]
        if T <: Union{Array,BitArray} && haskey(flat, id)
            return table[key] = reshape(flat[id], size(x))
        end
    end
    if T <: Array && !_holds_no_array(eltype(T))
        # A fresh list can reference stored rows too. Replace a row only
        # in a private outer array and leave the caller's rows alone.
        y = own || copies isa _OpaqueCopies ? copy(x) : x
        # A back edge can reach the same array through a different shape.
        # Register both forms before descending, keeping the very same vec.
        if copies isa _OpaqueCopies
            table[key] = y
            flat[id] = vec(y)
        end
        for i in eachindex(x)
            isassigned(x, i) || continue
            item = _bound_result(x[i], groups, copies)
            if item !== x[i]
                y === x && (y = copy(x))
                y[i] = item
            end
        end
        copies isa _OpaqueCopies && return y
    else
        y = _owned_part(x)
    end
    if y !== x && table !== nothing
        table[key] = y
        T <: Union{Array,BitArray} && (flat[id] = vec(y))
    end
    y
end
