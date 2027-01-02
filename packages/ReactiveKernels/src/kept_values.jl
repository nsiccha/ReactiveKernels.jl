# Values with arrays inside that a non-allocating program keeps storage for
# =========================================================================
#
# A step fills one array. Two things a loop makes are more than one: the record
# a kernel called there returns, and the list a comprehension collects such
# records in, `[term(points[:, j], s) for j in axes(points, 2)]`. A step that
# keeps such a value (`_kept_type`) owns every array in it and copies the new
# entries over the old (`_kept_store`). It never keeps an array it was given, so
# what it holds shares no memory with an operand, with a buffer of the kernel
# that computed the value, or with another entry of the list.

# Numbers, dense arrays of numbers, and tuples and named tuples of both.
_kept_type(T) = T isa DataType && isconcretetype(T) &&
    (isbitstype(T) || T <: Array && isbitstype(eltype(T)) ||
     T <: Union{Tuple,NamedTuple} && all(_kept_type, fieldtypes(T)))
# And lists of those, which a comprehension may read.
_kept_list(T) = T isa DataType && isconcretetype(T) && T <: Array && _kept_type(eltype(T))

# `map` over tuples of any length, by position: Base's gives up on types past 32.
@inline @generated _kept_map(f, xs::Vararg{Tuple,N}) where {N} = Expr(:tuple,
    (Expr(:call, :f, (:(getfield(getfield(xs, $j), $i)) for j in 1:N)...) for i in 1:fieldcount(xs[1]))...)
@inline _kept_copy(x) = x
@inline _kept_copy(x::Array) = copy(x)
@inline _kept_copy(x::Tuple) = _kept_map(_kept_copy, x)
@inline _kept_copy(x::NamedTuple{N}) where {N} = NamedTuple{N}(_kept_map(_kept_copy, values(x)))

# `x`, with its arrays in the storage of `old` where the sizes agree. If `x`
# already uses memory of `old`, copying one array could overwrite another, so it
# gets storage of its own.
@inline _kept_store(old, x) = _replicated_aliases(old, x) ? _kept_copy(x) : _kept_fill(old, x)
@inline _kept_fill(old, x) = x
@inline _kept_fill(old::Array, x::Array) = size(old) == size(x) ? copyto!(old, x) : copy(x)
@inline _kept_fill(old::Tuple, x::Tuple) = _kept_map(_kept_fill, old, x)
@inline _kept_fill(old::NamedTuple{N}, x::NamedTuple{N}) where {N} =
    NamedTuple{N}(_kept_map(_kept_fill, values(old), values(x)))

# --- one entry for each set of sizes ---------------------------------------------

# What a call keeps fits arguments of one set of array sizes (`_ad_shape`). A loop
# over rows of different lengths meets several in every call of its program, and
# would make everything anew each time they change. So a slot has an entry for each
# set of sizes. An entry is `nothing` until its sizes have had enough calls to pay
# for one.
mutable struct _KeptSizes{S,E}
    const shapes::Vector{S}
    const entries::Vector{Union{Nothing,E}}
    const calls::Vector{Int}
    # Whether a call has had the sizes since the table last gave some up, and how
    # many calls it had no room for since.
    const used::Vector{Bool}
    refused::Int
    at::Int
    _KeptSizes{S,E}() where {S,E} = new{S,E}(S[], Union{Nothing,E}[], Int[], Bool[], 0, 0)
end

# A program that meets new sizes in every call must not grow without end. A full
# table gives up sizes only after this many calls it had no room for: a loop over
# more sizes than it holds would otherwise make every entry anew in every call.
const _KEPT_SIZES = 64
const _KEPT_REFUSALS = 1024

# The entry for `shape`, or `nothing`: the call is then made as it stands. The
# first sizes have an entry at once, others from their call number `calls` on, by
# `new()`.
@inline function _kept_entry!(new::F, sizes::_KeptSizes{S,E}, shape::S, calls::Int) where {F,S,E}
    at = _kept_position(sizes, shape)
    if at != 0
        entry = @inbounds sizes.entries[at]
        entry === nothing || return entry
    end
    _kept_new_entry!(new, sizes, shape, at, calls)
end

# Where `shape` stands, or 0. Calls often have the sizes of the last one, or the
# same sizes in the same order again, so the search starts there.
@inline function _kept_position(sizes::_KeptSizes{S}, shape::S) where {S}
    shapes, at = sizes.shapes, sizes.at
    for _ in eachindex(shapes)
        if _ad_same_shape(@inbounds(shapes[at]), shape)
            sizes.at = at
            @inbounds sizes.used[at] = true
            return at
        end
        at = at == length(shapes) ? 1 : at + 1
    end
    0
end
@noinline function _kept_new_entry!(new::F, sizes::_KeptSizes{S,E}, shape::S, at::Int,
                                    calls::Int)::Union{Nothing,E} where {F,S,E}
    if at == 0
        _kept_room!(sizes) || return nothing
        push!(sizes.shapes, shape)
        push!(sizes.entries, nothing)
        push!(sizes.calls, sizes.at == 0 ? calls : 0)
        push!(sizes.used, true)
        at = sizes.at = length(sizes.shapes)
    end
    (sizes.calls[at] += 1) < calls && return nothing
    sizes.entries[at] = new()
end
# Whether the table has room for new sizes. A full one gives up those no call has
# had for `_KEPT_REFUSALS` calls it had no room for, and keeps the others. Until
# then new sizes stay without an entry.
function _kept_room!(sizes::_KeptSizes)
    length(sizes.shapes) < _KEPT_SIZES && return true
    (sizes.refused += 1) < _KEPT_REFUSALS && return false
    sizes.refused = 0
    idle = findall(!, sizes.used)
    fill!(sizes.used, false)
    isempty(idle) && return false
    foreach(list -> deleteat!(list, idle), (sizes.shapes, sizes.entries, sizes.calls, sizes.used))
    sizes.at = 1
    true
end

# --- a kernel called in a loop ---------------------------------------------------

# A kernel that a loop or a comprehension calls is applied as a kernel prepared
# on its own (`_KernelPreparedChild`), and this step applies its non-allocating
# program instead. `kernel` is that program as it was prepared: each slot runs
# copies with slots of their own, one for each set of argument sizes, of type `S`.
struct _KeptKernelStep{R,S,K<:NonAllocatingKernel,C}
    kernel::K
    child::C
end
@inline (step::_KeptKernelStep)(args::Vararg{Any,N}) where {N} = step.child(args...)
mutable struct _KeptKernel{K,R}
    const kernel::K
    result::R
    _KeptKernel{K,R}(kernel) where {K,R} = new{K,R}(kernel)
end
const _KeptKernels{S,K,R} = _KeptSizes{S,_KeptKernel{K,R}}
_nonalloc_slot(::_KeptKernelStep{R,S,K}, ::Type) where {R,S,K} =
    Ref{Union{Nothing,_KeptKernels{S,K,R}}}(nothing)
_nonalloc_slot_value(::Type{Union{Nothing,_KeptKernels{S,K,R}}}) where {S,K,R} = R
_nonalloc_fresh_step(::_KeptKernelStep) = true

# Sizes that come once are not worth a copy of the program.
const _KEPT_KERNEL_CALLS = 2
struct _NewKeptKernel{K,R}
    kernel::K
end
(new::_NewKeptKernel{K,R})() where {K,R} = _KeptKernel{K,R}(_ad_na_private_primal(new.kernel))
@inline function _kept_kernel!(sizes::_KeptKernels{S,K,R}, step::_KeptKernelStep,
                               args::Tuple) where {S,K,R}
    kept = _kept_entry!(_NewKeptKernel{K,R}(step.kernel), sizes, _ad_shape(args), _KEPT_KERNEL_CALLS)
    kept === nothing && return _operands_call(step, args)
    result = _operands_call(kept.kernel, args)::R
    isbitstype(R) && return result
    kept.result = isdefined(kept, :result) ? _kept_store(kept.result, result) : _kept_copy(result)
end

# A call of `child` in the enclosing program, with a step if it needs storage.
function _decompose_child(ctx::_FusedDecomposition, child::_KernelPreparedChild, rawargs)
    decomposed = _decompose_arguments(ctx, rawargs)
    decomposed === nothing && return nothing
    args, types = decomposed
    all(T -> T isa DataType && isconcretetype(T), types) || return nothing
    R = _static_type(child, types...)
    _kept_type(R) || return nothing
    ctx.active === nothing && return (nothing, R)
    plan = child.kernel.plan
    length(plan.have) == length(types) && _nonallocating_plan_supported(plan) || return nothing
    kernel = _as_inner_program(_prepare_nonallocating, plan, ctx.cache_apply)
    # Its results are the child's own. A program whose types differ there has no use.
    _static_type(kernel, types...) === R || return nothing
    # Even when the child keeps nothing, the loop collecting its results
    # can keep its array. Leave the original call in that loop.
    all(isnothing, getfield(kernel, :caches)) && isbitstype(R) &&
        return (Expr(:call, QuoteNode(child), args...), R)
    # A result that is an argument is that same array for the caller.
    _nonalloc_results_owned(kernel, types, R) || return nothing
    S = _static_type(_ad_shape, Tuple{types...})
    S isa DataType && isconcretetype(S) || return nothing
    step = _KeptKernelStep{R,S,typeof(kernel),typeof(child)}(kernel, child)
    (_emit_step!(ctx, step, R, args...), R)
end

# Whether a call of `kernel` for arguments of `types` returns only arrays it made:
# each result is a step's own array, by the statements before the one `return`.
# Everything else counts as an argument, or as a part of one.
function _nonalloc_results_owned(kernel::NonAllocatingKernel, types, @nospecialize(R))
    signature, body = kernel.ast.args
    formals = signature.args[end-length(types)+1:end]
    ops = Any[getfield(kernel, :callables)...]
    holders = _nonalloc_holder_steps(kernel.caches, eachindex(ops))
    foreign() = Set{Any}(Any[:argument])
    origins = Dict{Symbol,Set{Any}}(_CONSTANTS_ARG => foreign())
    known = Dict{Symbol,Any}()
    for (formal, T) in zip(formals, types)
        name = Meta.isexpr(formal, :(::)) ? formal.args[1] : formal
        name isa Symbol || return false
        origins[name], known[name] = foreign(), T
    end
    statements = filter(st -> !(st isa LineNumberNode), body.args)
    isempty(statements) && return false
    for st in statements[1:end-1]
        plain = Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
        plain && (known[st.args[1]] = _nonalloc_expr_type(known, st.args[2], ops))
        _nonalloc_loop_origins!(origins, Set{Any}(), known, ops, holders, st)
        # What a loop or a branch assigns may be anything it read.
        plain || foreach(name -> union!(get!(foreign, origins, name), foreign()),
                         _body_assigned_anywhere!(Set{Symbol}(), st))
    end
    value = last(statements)
    Meta.isexpr(value, :return) && (value = only(value.args))
    several = Meta.isexpr(value, :tuple) && R <: Union{Tuple,NamedTuple} && fieldcount(R) == length(value.args)
    all(several ? collect(zip(value.args, fieldtypes(R))) : [(value, R)]) do (ex, T)
        isbitstype(T) && return true
        reached = _nonalloc_reached(origins, length(ops), holders, ex)
        !isempty(reached) && all(j -> j isa Int && kernel.caches[j] !== nothing, reached) &&
            _nonalloc_holds_no_references(T)
    end
end

# --- a list ----------------------------------------------------------------------

# The array a comprehension of kept values fills: the entries of an earlier call
# are the storage of the next (`_store_entry`). The operands after the sizes are
# the program's inputs that may hold one of those entries.
struct _CollectEntriesStep{E,N} end
@inline (::_CollectEntriesStep{E,N})(args::Vararg{Any,M}) where {E,N,M} =
    Array{E,N}(undef, _fill_update_dims(Val(N), args)...)
_nonalloc_fresh_step(::_CollectEntriesStep) = true
_body_step_operands(::_CollectEntriesStep{E,N}, operands) where {E,N} = N

_collect_entries(::Type{E}, ::Val{N}, sizes::Vararg{Integer,N}) where {E,N} =
    _CollectEntriesStep{E,N}()(sizes...)
@inline function _store_entry(list::Array, entry, position::Vararg{Int,N}) where {N}
    @inbounds list[position...] = isbitstype(eltype(list)) || !isassigned(list, position...) ?
        _kept_copy(entry) : _kept_store(list[position...], entry)
    nothing
end
# The same for a list that only `stack` reads (`_body_entries_kept`).
@inline _store_stacked_entry(list::Array, entry, position::Vararg{Int,N}) where {N} =
    _store_entry(list, entry, position...)
_body_stores_entry(ex) = ex isa Expr && (ex.head === :call &&
    ex.args[1] in (GlobalRef(@__MODULE__, :_store_entry), GlobalRef(@__MODULE__, :_store_stacked_entry)) ||
    any(_body_stores_entry, ex.args))
# Only its operand's type is read (`_decompose_collection`).
_entry_type(entry) = nothing

@inline _kept_entries_alias(list::Array, operands::Tuple) =
    !isempty(operands) && _kept_entries_alias_any(list, operands)
function _kept_entries_alias_any(list::Array, operands::Tuple)
    _replicated_aliases(list, operands) && return true
    isbitstype(eltype(list)) && return false
    for i in eachindex(list)
        isassigned(list, i) && _replicated_aliases(list[i], operands) && return true
    end
    false
end

# What a list may be collected over.
_collection_iterator(T) = T isa DataType && isconcretetype(T) &&
    (T <: AbstractRange{<:Real} && isbitstype(T) || T <: StridedArray && isbitstype(eltype(T)) || _kept_list(T)) &&
    ndims(T) > 0 && _static_type(axes, T) <: Tuple{Vararg{Base.OneTo{Int}}}

# A comprehension whose entries are numbers or hold arrays, by the grammar of a
# helper's body (`_decompose_body!`): its iterators, the list, and one retained
# loop per iterator, the first innermost, whose body stores its entry. The entry
# of a first translation gives the list its type. `nothing`, with no step left
# behind, for a filter, nested `for`s, a destructured loop variable other than
# `(i, x)` of an `enumerate`, a body that assigns a name of the program that has a value,
# an iterator that assigns one, or a value outside the grammar. `stacked` states that only
# `stack` reads the list.
function _decompose_collection(ctx::_FusedDecomposition, node; stacked::Bool = false)
    node = _comprehension_syntax(ctx, node)
    node === nothing && return nothing
    generator = last(node.args)
    generator isa Expr || return nothing
    generator.head === :generator && length(generator.args) >= 2 || return nothing
    specs = generator.args[2:end]
    parts = Any[_collection_spec(ctx, s) for s in specs]
    any(isnothing, parts) && return nothing
    variables = Symbol[name for part in parts for name in part[1:2] if name !== nothing]
    allunique(variables) || return nothing
    lines = _nonalloc_straight_line(first(generator.args))
    lines === nothing && return nothing
    statements, value = lines
    isempty(_body_assigned!(Symbol[], node)) || return nothing
    # A name of the program that the entry assigns. One that has no value there can be a
    # name of the entry, if this reads only what it has set itself (`_unset_names!`).
    entries = Expr(:block, statements..., value)
    set = filter!(name -> haskey(ctx.argmap, name) && !_symbol_in(name, variables),
                  _body_set_names!(Set{Symbol}(), entries))
    isempty(set) || all(name -> _name_unset(ctx, name) && (_body_sets_first(entries.args, name) ||
                                name in _body_arm_names(entries)), set) || return nothing
    element = nothing
    if node.head === :typed_comprehension
        element = _update_callee(ctx.mod, first(node.args), ctx.argmap)
        element !== nothing && first(element) isa DataType || return nothing
    end
    iterators, positions = [gensym(:iterator) for _ in specs], [gensym(:position) for _ in specs]
    list, entry = gensym(:list), gensym(:entry)
    own(name) = GlobalRef(@__MODULE__, name)
    base(name, args...) = Expr(:call, GlobalRef(Base, name), args...)
    before = Any[Expr(:(=), iterator, part[3]) for (iterator, part) in _zip(iterators, parts)]
    function loops(statement)
        ex = Expr(:block, statements..., Expr(:(=), entry, value), statement)
        for ((name, count, _), iterator, position) in _zip(parts, iterators, positions)
            counted = count === nothing ? () : (Expr(:(=), count, position),)
            ex = Expr(:for, Expr(:(=), position, base(:OneTo, base(:length, iterator))),
                      Expr(:block, counted..., Expr(:(=), name, Expr(:ref, iterator, position)), ex))
        end
        ex
    end
    outer = _FusedDecomposition(ctx.mod, _collection_operands(ctx, node, set)..., ctx.stmts, ctx.ops,
                                ctx.caches, ctx.offset, ctx.cache_apply, ctx.guards, ctx.active)
    probe = Expr(:call, own(:_entry_type), entry)
    typed = _body_code(outer, Any[before..., loops(probe)], nothing, Dict{Symbol,Any}())
    typed === nothing && return nothing
    types = Any[_body_name_type(typed, name) for name in iterators]
    all(_collection_iterator, types) || return nothing
    length(specs) == 1 || all(T -> ndims(T) == 1, types) || return nothing
    E = _body_name_type(typed, entry)
    _kept_type(E) && (element === nothing || first(element) === E) || return nothing
    N = sum(ndims, types)
    ctx.active === nothing && return (nothing, Array{E,N})
    sizes = length(specs) == 1 ? Any[base(:size, only(iterators), d) for d in 1:N] :
        Any[base(:length, iterator) for iterator in iterators]
    made = Expr(:(=), list, Expr(:call, own(:_collect_entries), E, Val(N), sizes...))
    store = Expr(:call, own(stacked ? :_store_stacked_entry : :_store_entry), list, entry, positions...)
    _decompose_body!(outer, Any[before..., made, loops(store)], list, nothing, nothing, Dict{Symbol,Any}())
end

# A comprehension's `x in xs` as its variable, that of its count and what it runs
# over: `(:x, nothing, :xs)`, and `(:x, :i, :xs)` for `(i, x) in enumerate(xs)`.
function _collection_spec(ctx::_FusedDecomposition, spec)
    Meta.isexpr(spec, :(=), 2) || return nothing
    variable, source = spec.args
    variable isa Symbol && return (variable, nothing, source)
    Meta.isexpr(variable, :tuple, 2) && all(v -> v isa Symbol, variable.args) &&
        Meta.isexpr(source, :call, 2) || return nothing
    callee = _update_callee(ctx.mod, first(source.args), ctx.argmap)
    callee !== nothing && first(callee) === enumerate || return nothing
    (variable.args[2], variable.args[1], source.args[2])
end

# The names of the program a comprehension reads, with their types, but for its `own`.
function _collection_operands(ctx::_FusedDecomposition, node, own)
    names = filter(name -> haskey(ctx.argmap, name) && !(name in own), _body_free_names!(Set{Symbol}(), node))
    Dict{Symbol,Any}(name => ctx.argmap[name] for name in names),
    Dict{Symbol,Any}(name => get(ctx.argtypes, name, Any) for name in names)
end

# The type a translated body gives the source's name `name`, wherever it stands.
function _body_name_type((code, env, _), name::Symbol)
    found = Ref{Any}(Any)
    function visit(ex)
        ex isa Expr || return
        if ex.head === :body_value && haskey(ex.args[2].scope, name)
            found[] = _update_expr_type(ex.args[2].scope[name], env)
            return
        end
        foreach(visit, ex.args)
    end
    foreach(visit, code)
    found[]
end

# The step of `_collect_entries`, checked against the inputs that may hold an
# earlier list or one of its entries.
function _decompose_collect_entries(ctx::_FusedDecomposition, args, types)
    ctx.guards === nothing && return nothing
    E, N = first(types).parameters[1], length(types) - 2
    op, A = _CollectEntriesStep{E,N}(), Array{E,N}
    held = isbitstype(E) ? filter(g -> _body_may_share(g[2], A), ctx.guards) : ctx.guards
    (_emit_step!(ctx, op, A, args[3:end]..., (g[1] for g in held)...), A)
end

# Whether the lists of the body may hold copies of their entries. An entry that
# the pass storing it has made is safe, because a later pass makes another one.
# Any other entry is an array that somebody else has too, such as `rows[k]` of an
# input, and Julia's list holds that same array. So does this one's reader see it,
# unless the reader is `stack`: then only a store that changes the array after the
# list has taken it would show. No store may reach the list by another name.
#
# A call named with `!`, such as `fill!`, may store into each array it is passed, and
# so may a function of the program that is not known to write nothing. An entry must be
# none of these arrays, also if it is an input.
function _body_entries_kept(code, origins, env, ctx)
    _body_stores_entry(code) || return true
    passed!(steps, args) = (foreach(a -> _body_reached!(steps, a, origins, env), args); steps)
    stored = Set{Int}()
    function stores!(ex)
        ex isa Expr || return
        ex.head in _BODY_STORES && Meta.isexpr(ex.args[1], :ref) &&
            union!(stored, _body_reached(ex.args[1].args[1], origins, env))
        if ex.head === :call && length(ex.args) > 1
            callee = _body_callee(ex.args[1], env, ctx)
            callee !== nothing && _body_mutating(something(callee)) &&
                passed!(stored, @view ex.args[2:end])
        end
        foreach(stores!, ex.args)
    end
    function touches!(touched, ex)
        ex isa Expr || return touched
        if ex.head === :call && length(ex.args) > 1
            callee, args = _body_callee(ex.args[1], env, ctx), @view ex.args[2:end]
            if callee === nothing || !_body_known_module(something(callee))
                effects = callee === nothing ? nothing :
                    _body_effects(something(callee), Any[_update_expr_type(a, env) for a in args])
                effects !== nothing && Core.Compiler.is_effect_free(effects) || passed!(touched, args)
            end
        end
        foreach(a -> touches!(touched, a), ex.args)
        touched
    end
    stores!(code)
    made!(steps, ex) = ex isa Expr && (ex.head === :body_step && push!(steps, ex.args[1]::Int);
                                       foreach(a -> made!(steps, a), ex.args); nothing)
    # `inside` holds the steps of the loops around a store of an entry, from the
    # outermost one that does not make the list.
    function visit(ex, inside)
        ex isa Expr || return true
        stacked = ex.head === :call && ex.args[1] == GlobalRef(@__MODULE__, :_store_stacked_entry)
        if stacked || ex.head === :call && ex.args[1] == GlobalRef(@__MODULE__, :_store_entry)
            # The operands of the list's step are only compared with its storage.
            list = delete!(_body_reached(ex.args[2], origins, env), _BODY_INPUT)
            isdisjoint(list, stored) || return false
            taken = _body_reached(ex.args[3], origins, env)
            for steps in inside
                isdisjoint(steps, list) && (setdiff!(taken, steps); break)
            end
            return isempty(taken) || stacked && isdisjoint(taken, stored) &&
                isdisjoint(taken, touches!(Set{Int}(), code))
        elseif ex.head === :for || ex.head === :while
            steps = Set{Int}()
            made!(steps, ex)
            inside = Any[inside..., steps]
        end
        all(a -> visit(a, inside), ex.args)
    end
    visit(code, Any[])
end

# --- a stack ---------------------------------------------------------------------

# `stack` of a list of equally sized arrays, into one array.
struct _StackStep end
@inline (::_StackStep)(list) = stack(list)
_nonalloc_fresh_step(::_StackStep) = true
_stack_operand(T) = T isa DataType && isconcretetype(T) && T <: Array && eltype(T) <: Array &&
    isconcretetype(eltype(T)) && isbitstype(eltype(eltype(T)))
function _decompose_stack(ctx::_FusedDecomposition, operand)
    Meta.isexpr(operand, :generator) && (operand = Expr(:comprehension, operand))
    d = operand isa Expr ? _decompose_collection(ctx, operand; stacked = true) : nothing
    d === nothing && (d = _decompose(ctx, operand, false))
    d !== nothing && _stack_operand(d[2]) || return nothing
    T = _static_type(stack, d[2])
    T isa DataType && isconcretetype(T) && T <: Array || return nothing
    ctx.active === nothing && return (nothing, T)
    (_emit_step!(ctx, _StackStep(), T, d[1]), T)
end
function _stack_into!(cache::Array{T}, list::Array{<:Array{T}}) where {T}
    isempty(list) && return stack(list)
    entry = size(first(list))
    size(cache) == (entry..., size(list)...) && !_replicated_aliases(cache, list) || return stack(list)
    n = prod(entry)
    for (i, x) in enumerate(list)
        size(x) == entry || return stack(list)
        copyto!(cache, (i - 1) * n + 1, x, 1, n)
    end
    cache
end
