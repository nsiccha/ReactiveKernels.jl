# An ordinary call can return a stored array, or an alias of it through a
# live operation such as a column selection. Compare the storage in the
# constants with that of the caller once, while both are available. The
# table also distinguishes rows of a list like [exp.(s), s]. Its entries
# are binding data, independent of the compiled program. `made` is not: it has
# the positions of the results that the plan shows to be new arrays (`_makes_new`).
struct _BoundStorage
    groups::Dict{UInt,UInt}
    arrays::Vector{AbstractArray}
    made::Vector{Int}
end

# Per-chain copies of a prepared kernel have new storage. Julia can even
# give a matrix and its vec separate memory in the copy. Remember which
# arrays belonged together when the kernel was bound.
function Base.deepcopy_internal(storage::_BoundStorage, memo::IdDict)
    haskey(memo, storage) && return memo[storage]::_BoundStorage
    result = _BoundStorage(Dict{UInt,UInt}(), AbstractArray[], copy(storage.made))
    memo[storage] = result
    for x in storage.arrays
        y = Base.deepcopy_internal(x, memo)
        push!(result.arrays, y)
        result.groups[first(_storage_identities(y))] = storage.groups[first(_storage_identities(x))]
    end
    result
end

# Whether each run of the step makes a new array: what follows from the plan and its
# declared types alone. A name does not say it. A package can give `*` or a dotted call a
# method for a type of its own that returns the other operand. So the step calls only
# functions listed here, on values that are known to be plain. All else is unknown, and
# looked up. Whether the array can hold other arrays, its type says where the call is
# compiled, since `w = exp.(y0)` declares none.
_makes_new(p::Plan, v::Value, seen = Dict{ValueId,Bool}()) = _makes_new(p, _producer(p, v), seen)
_makes_new(::Plan, r, seen) = false
function _makes_new(p::Plan, r::Recipe, seen)
    length(r.outputs) == 1 && !_calls_repeat(r) &&
        _fills_array(r, v -> _spreads(valtype(v)) || _spreads_as_made(p, v, seen)) || return false
    r.op isa _AuthoredPlateLike || return _is_plain_step(p, r, seen)
    _all_of(v -> _is_plain(p, v, seen), _shape_arguments(r))
end
# What the form of the step says, where `spreads` tells which inputs are arrays with a
# dimension. A dotted call and a plate over one fill an array of their own. Without a
# dimension both give what their only cell gives, which can be a stored array. Indexing an
# array of numbers with an array copies them.
function _fills_array(r::Recipe, @nospecialize(spreads))
    r.op isa _LaneAssemble && return true
    r.op isa _AuthoredPlateLike && return _any_of(spreads, _shape_arguments(r))
    _makes_new_container(r, spreads) ||
        r.op isa _KernelSourceOp && (_dotted_operands(r.source) !== nothing || _indexes_numbers(r)) && _has_dimension(r, spreads)
end
# Whether the step is `x[i...]` of an input declared as Julia's own array of numbers. Entries
# of a tuple or of a list of arrays can be stored arrays, and another array type can have an
# indexing of its own.
function _indexes_numbers(r::Recipe)
    Meta.isexpr(r.source, :ref) || return false
    _any_of(_zip(_recipe_source_names(r), r.inputs)) do (name, v)
        name === r.source.args[1] && valtype(v) <: Union{Array,BitArray} && _numeric_array(valtype(v))
    end
end
# The arguments of a plate that each cell gets whole say nothing about its shape.
_shape_arguments(r::Recipe) = (whole = _plate_atomic(r.op); Value[v for (i, v) in enumerate(r.inputs) if !(i in whole)])
# Whether the value is such an array with a dimension. `[w for _ in 1.0]` has none, and a
# dotted call over it gives `w` itself.
function _spreads_as_made(p::Plan, v::Value, seen)
    r = _producer(p, v)
    r isa Recipe && r.op isa _KernelSourceOp && _makes_new(p, r, seen) &&
        _has_dimension(r, v -> _spreads(valtype(v)) || _spreads_as_made(p, v, seen))
end
# A dotted call has the dimensions of its operands, a comprehension those of its loops, and
# `x[i]` those of its indices: one where `i` is an array, none where it is a number.
_has_dimension(r::Recipe, @nospecialize(spreads)) =
    _has_dimension(r.source, _kernel_endpoint_source_module(r.op), Symbol[n for (n, v) in _zip(_recipe_source_names(r), r.inputs) if spreads(v)::Bool])
function _has_dimension(ex, mod::Module, arrays::Vector{Symbol})
    ex isa Symbol && return ex in arrays
    operands = _dotted_operands(ex)
    operands === nothing || return _any_of(a -> _has_dimension(a, mod, arrays), operands)
    Meta.isexpr(ex, :ref) && return _any_of(i -> _has_dimension(i, mod, arrays), ex.args[2:end])
    Meta.isexpr(ex, :comprehension) && Meta.isexpr(ex.args[1], :generator) || return false
    _any_of(ex.args[1].args[2:end]) do loop
        x = last(loop.args)
        _has_dimension(x, mod, arrays) || Meta.isexpr(x, :call, 3) && _constant_named(mod, x.args[1]) === (:)
    end
end
# The same with the elements known to be no arrays, by the declared types.
_makes_new_numbers(p::Plan, v::Value) = _holds_no_array(valtype(v)) ||
    _holds_no_array(eltype(valtype(v))) && _makes_new(p, v)

# Numbers of Julia, and arrays, tuples and ranges of them. No package can add a method for
# these alone without changing Julia itself. `DataType`, `Val{x}` or `Vector{Any}` are
# Julia's too, but stand for or hold anything.
const _PlainReal = Union{Bool,Base.BitInteger,Base.IEEEFloat}
_is_plain(@nospecialize(T)) = T isa DataType && isconcretetype(T) &&
    (T <: Union{_PlainReal,Complex{<:_PlainReal},typeof(pi),typeof(ℯ),BitArray} ||
     T <: Union{Array,UnitRange,Base.OneTo} && _is_plain(eltype(T)) ||
     T <: Union{Tuple,StepRange} && _all_of(_is_plain, T.parameters))
# Julia's functions that give plain values for plain values and call nothing else.
function _is_plain_function(@nospecialize(f))
    f isa Function && _julia_function(f) || return false
    name = _nameof(f)
    name !== :eltype && (f === repeat || _symbol_in(name, _CALL_NOTHING_ALONE) || _symbol_in(name, _NEW) || _symbol_in(name, _COPYING) ||
                         _symbol_in(name, (:sum, :prod, :maximum, :minimum)))
end
# Whether the value is plain: by its declared type, or as what such a step gives.
function _is_plain(p::Plan, v::Value, seen)
    valtype(v) === Any || return _is_plain(valtype(v))
    id = canon_id(p.graph, v.id)
    haskey(seen, id) && return seen[id]
    seen[id] = false
    r = _producer(p, v)
    seen[id] = r isa Recipe && length(r.outputs) == 1 && _is_plain_step(p, r, seen)
end
function _is_plain_step(p::Plan, r::Recipe, seen)
    f = _direct_function(r)
    f === nothing || return _is_plain_function(f) && _all_of(v -> _is_plain(p, v, seen), r.inputs)
    r.op isa _KernelSourceOp || return false
    given = Dict{Symbol,Any}(n => _is_plain(p, v, seen) ? valtype(v) : nothing for (n, v) in _zip(_recipe_source_names(r), r.inputs))
    _is_plain_source(r.source, _kernel_endpoint_source_module(r.op), given)
end
# The same of an expression, where `given` has the declared types of the plain values that it
# names, and `nothing` for others. A splat hides how many arguments a call has, and is unknown
# as every form not listed. So is the empty list of keywords in `*(m;)`, which is `m`.
function _is_plain_source(ex, mod::Module, given::Dict{Symbol,Any})
    go(x) = _is_plain_source(x, mod, given)
    ex isa Symbol && haskey(given, ex) && return given[ex] !== nothing
    ex isa Symbol && _symbol_in(ex, (:end, :begin, :(:))) && return true
    ex isa Union{Symbol,GlobalRef,QuoteNode} && return _is_plain(typeof(_constant_named(mod, ex)))
    ex isa Expr || return _is_plain(typeof(ex))
    ex.head === :kw && return go(ex.args[2])
    if ex.head === :comprehension
        Meta.isexpr(ex.args[1], :generator) || return false
        body, loops = ex.args[1].args[1], ex.args[1].args[2:end]
        _all_of(i -> Meta.isexpr(i, :(=), 2) && i.args[1] isa Symbol && go(i.args[2]), loops) || return false
        return _is_plain_source(body, mod, merge(given, Dict{Symbol,Any}(i.args[1]::Symbol => Any for i in loops)))
    end
    Meta.isexpr(ex, :call) || _dotted_operands(ex) !== nothing ||
        return _symbol_in(ex.head, (:ref, :tuple, :vect, :parameters, Symbol("'"))) && !Meta.isexpr(ex, :parameters, 0) && _all_of(go, ex.args)
    head = ex.args[1]
    name = head isa Symbol ? String(head) : ""
    length(name) > 1 && startswith(name, ".") && (head = Symbol(chop(name; head = 1, tail = 0)))
    head isa Symbol && haskey(given, head) && return false
    f = _constant_named(mod, head)
    f === (:) && return Meta.isexpr(ex, :call, 3) && _all_of(x -> _is_plain_integer(x, mod, given), ex.args[2:3])
    _is_plain_function(f) && _all_of(go, ex.head === :call ? ex.args[2:end] : ex.args[2].args)
end
# The ends of a range as `1:n` or `1:length(x)`: an integer as written, by its declared type,
# or as a length.
function _is_plain_integer(x, mod::Module, given::Dict{Symbol,Any})
    Meta.isexpr(x, :call, 2) && return !_symbol_haskey(given, x.args[1]) &&
        _constant_named(mod, x.args[1]) === length && _is_plain_source(x, mod, given)
    T = x isa Symbol ? get(() -> typeof(_constant_named(mod, x)), given, x) : typeof(x)
    T isa Type && T <: Base.BitInteger
end
# What a name means in `mod`, `nothing` where a later assignment can change it.
function _constant_named(mod::Module, head)
    head isa QuoteNode && return head.value
    head isa GlobalRef && return _constant_named(head.mod, head.name)
    if Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode
        owner, name = _constant_named(mod, head.args[1]), head.args[2].value
        return owner isa Module && name isa Symbol ? _constant_named(owner, name) : nothing
    end
    head isa Symbol && _in_latest_world(_is_constant_global, mod, head) ? _named_callee(mod, head) : nothing
end
function _is_constant_global(mod::Module, name::Symbol)
    holder = _binding_holder(mod, name)
    holder !== nothing && isconst(holder, name)
end
function _calls_repeat(r::Recipe)
    f = _direct_function(r)
    f === nothing || return f === repeat
    Meta.isexpr(r.source, :call) || return false
    _named_callee(_kernel_endpoint_source_module(r.op), r.source.args[1]) === repeat
end
function _producer(p::Plan, v::Value)
    id = canon_id(p.graph, v.id)
    for r in p.recipes, o in r.outputs
        canon_id(p.graph, o.id) == id && return r
    end
    nothing
end
_is_bound(r) = r isa Recipe && r.op isa _BoundConstant

# `whole` is the plan before its bound part ran: only there does a stored result
# still have the step that computes it. A result of any other step can be the
# caller's own array for one binding and a new one for the next.
function _bound_result_plan(p::Plan, @nospecialize(data::Tuple), whole::Plan)
    _all_of(v -> _holds_no_array(valtype(v)), p.want) && return p
    ids = Set{UInt}()
    seen = Base.IdSet{Any}()
    for r in p.recipes
        r.op isa _BoundConstant && _storage_ids!(ids, r.op.value, seen)
    end
    isempty(ids) && return p
    setdiff!(ids, _storage_ids!(Set{UInt}(), data, Base.IdSet{Any}()))
    isempty(ids) && return p
    made = Int[i for (i, v) in enumerate(p.want) if _makes_new(whole, v)]
    storage = _BoundStorage(Dict{UInt,UInt}(), AbstractArray[], made)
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
    copied = _graph_copy(p.graph)
    v = value!(copied, :bound_storage, _BoundStorage)
    extra = Recipe(_first_fresh_id(p.recipes), (), (v,), _BoundConstant(storage), 0.0,
                   nothing, false)
    _partial_subplan(copied, p.have, p.want, vcat(p.recipes, extra))
end

# Only at the ordinary native return. Other consumers of a stored value,
# including the borrowed program, keep reading it in place. Each result is left
# as it is where the plan shows that a call makes it (0), copied where the binding
# computed it (its position, or that of the same result before), and otherwise
# looked up among the stored arrays (-1). The plan of a partition is no result, and is lent.
function _own_bound_return!(ast::Expr, @nospecialize(recipes::Tuple), p::Plan)
    # The table of this plan. A kernel run in place brings its own, with its own copies.
    own = nothing
    for r in p.recipes
        r.op isa _BoundConstant && r.op.value isa _BoundStorage && (own = r.op)
    end
    own === nothing && return
    made = own.value.made
    ids = [canon_id(p.graph, v.id) for v in p.want]
    # The step still stands there: what is left of it after the binding can be a stored array.
    live(v) = (r = _producer(p, v); r isa Recipe && length(r.outputs) == 1 && _fills_array(r, _ -> true))
    forms = Int[_holds_no_array(valtype(v)) ? 0 : !(i in made) ? -1 :
                _is_bound(_producer(p, v)) ? findfirst(==(ids[i]), ids) : live(v) ? 0 : -1 for (i, v) in enumerate(p.want)]
    _all_of(i -> forms[i] == 0 && (_holds_no_array(valtype(p.want[i])) || _holds_no_array(eltype(valtype(p.want[i])))), eachindex(forms)) && return
    ret = last(ast.args[2].args)
    # A plan goes back into the kernel, which knows its own rows in it by identity.
    _returns_partition_plan(ret) && return
    table = findfirst(i -> getfield(recipes, i).op === own, 1:nfields(recipes))
    ret.args[1] = Expr(:call, GlobalRef(@__MODULE__, :_own_bound_result), only(ret.args),
                       Expr(:ref, _CONSTANTS_ARG, table), Val(_tuple(forms)))
    return
end

# The program for a device, which has no table: the constants come without it, as it is
# no plain data. A result that the binding computed is copied as in an ordinary call,
# since `===` tells the arrays of two calls apart, also from another step. Only one that
# nothing else can be, and that stays in the kernel, is read in place.
_is_bound_copy(ex) = Meta.isexpr(ex, :call, 4) && ex.args[1] == GlobalRef(@__MODULE__, :_own_bound_result)
_bound_copy_forms(ex) = typeof(ex.args[4]).parameters[1]
function _device_bound_copies(ast::Expr, p::Plan)
    runs = _bound_copy_runs(ast.args[2])
    runs == 0 && return ast
    _lends_bound_result(ast) &&
        return Expr(ast.head, ast.args[1], Expr(:block, _runtime_map(a -> _map_bound_copies(_device_bound_copy, a), ast.args[2].args[1:end-1])...,
                                                Expr(:return, only(last(ast.args[2].args).args).args[2])))
    stays = runs == 1 && _all_of(v -> _makes_new_numbers(p, v), p.want)
    _map_bound_copies(stays ? ex -> ex.args[2] : _device_bound_copy, ast)
end
# Whether the kernel returns what only the table could tell from its stored arrays, such as
# a view of one. The launch copies its outputs, and a step that writes to it gets a copy
# (`_with_own_results`).
function _lends_bound_result(ast::Expr)
    ret = last(ast.args[2].args)
    Meta.isexpr(ret, :return, 1) && _is_bound_copy(only(ret.args)) && !_copies_whole(_bound_copy_forms(only(ret.args)))
end
_copies_whole(forms) = _all_of(i -> forms[i] == 0 || forms[i] == i, 1:length(forms))
# The copies in the program, one in a loop as several.
_bound_copy_runs(ex) = 0
function _bound_copy_runs(ex::Expr)
    ex.head in (:quote, :inert) && return 0
    runs = Int(_is_bound_copy(ex))
    for a in ex.args
        runs += _bound_copy_runs(a)
    end
    ex.head in (:for, :while, :->, :function, :generator) ? 2runs : runs
end
_map_bound_copies(change, ex) = ex
function _map_bound_copies(change, ex::Expr)
    ex.head in (:quote, :inert) && return ex
    _is_bound_copy(ex) && return change(ex)
    Expr(ex.head, _runtime_map(a -> _map_bound_copies(change, a), ex.args)...)
end
function _device_bound_copy(ex)
    value, forms = _map_bound_copies(_device_bound_copy, ex.args[2]), _bound_copy_forms(ex)
    parts = length(forms) == 1 ? Any[value] : Meta.isexpr(value, :tuple, length(forms)) ? value.args : nothing
    parts !== nothing && _copies_whole(forms) || throw(ArgumentError(
        "a device method calls a kernel with bound data inside another kernel and passes on its result, which can be " *
        "an array stored at binding, a part of one, or another array. Only an ordinary call can look that up. Keep the " *
        "result inside the kernel that calls it. Or return each array once and by itself, and `copy(x)` of an `x` with " *
        "a declared type where a function outside Julia made it"))
    copied = Any[Expr(:call, GlobalRef(@__MODULE__, forms[i] == 0 ? :_new_part : :_owned_part), parts[i]) for i in eachindex(forms)]
    length(forms) == 1 ? only(copied) : Expr(:tuple, copied...)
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

# A new array that can hold arrays holds stored ones perhaps, so it is looked up.
_form_of(::Type{T}, form) where {T} = _holds_no_array(T) ? 0 :
    T <: AbstractArray && _holds_no_array(eltype(T)) ? form : -1
@generated function _own_bound_result(x::T, stored, ::Val{Planned}) where {T,Planned}
    # One result comes by itself.
    if length(Planned) == 1
        form = _form_of(T, only(Planned))
        return form == 0 ? :x : form == 1 ? :(_owned_part(x)) : :(_look_up_result(x, stored))
    end
    Forms = Int[_form_of(fieldtype(T, i), form) for (i, form) in enumerate(Planned)]
    parts = Any[:(getfield(x, $i)) for i in eachindex(Forms)]
    unknown = Int[i for i in eachindex(Forms) if Forms[i] == -1]
    # A stored array can be a part of another result as well.
    isempty(unknown) || append!(unknown, i for i in eachindex(Forms) if Forms[i] > 0)
    if isempty(unknown)
        copies = [:($(Symbol(:copy_, i)) = _owned_part($(parts[i]))) for i in eachindex(Forms) if Forms[i] == i]
        return Expr(:block, copies..., Expr(:tuple, (f == 0 ? parts[i] : Symbol(:copy_, f) for (i, f) in enumerate(Forms))...))
    end
    length(unknown) == 1 && return Expr(:tuple, (i in unknown ? :(_look_up_result($p, stored)) : p for (i, p) in enumerate(parts))...)
    sort!(unknown)
    quote
        found = _look_up_result(($(parts[unknown]...),), stored)
        ($((i in unknown ? :(getfield(found, $(findfirst(==(i), unknown)))) : p for (i, p) in enumerate(parts))...),)
    end
end
@generated function _look_up_result(x::T, stored) where {T}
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
