# Structural reads through views. These programs manipulate integer index
# maps, never proxy numerical values or infer dependencies from their values.
# An opaque consumer reads its entire input view; an ordinary gather reads
# the mapped indices. Shape-only checked aliases may preserve that view.

# The argument a call returns unchanged after validating it (a shape check),
# or 0: reads of its result are reads of that argument. A package extends it
# for its own checking helpers (ReactiveKernelsPPL's joint cell latents).
_footprint_checked_alias(f) = 0

# The validator of a checked alias's row form, or `nothing` (no row form).
# Called as `validator(T, axes, others...)` with the type and full axes of the
# alias's argument and `f`'s other arguments in order, it makes the checks
# `f` makes and throws as `f` would. A cell then reads the argument at its rows
# (`_cell_checked_form`), and the check still covers the whole argument.
_checked_alias_validator(f) = nothing

# A recipe that indexes one of its inputs without reading other entries:
# `kind` is `:view` (`view(a, I...)`), `:read` (`a[I...]`) or `:alias` (a call
# that returns its argument, `_footprint_checked_alias`), `slot` the indexed
# input. `typed`: whether the lowering may hold the output in a typed local
# (`_declare_typed_output!`). Its conversion copies a view whose type is not
# the declared one (`x::Vector{Float64} = view(...)`), so a typed view or
# alias keeps its parent's identity only when inference proves the operation
# returns the declared type. A read's conversion reads only the read entries.
# `checked`: the caller can decide at run time a typed view that inference
# neither proves nor rules out, as a view of an abstractly typed port
# (`view(::AbstractVector{Float64}, 2:4)` infers `Any`) assigned to an
# abstract declared type. Its `declared_check` is then that declared type
# (`_footprint_typed_view_positions`); it is `nothing` when no check is due.
function _footprint_access(r::Recipe; typed::Bool = true, checked::Bool = false)
    length(r.outputs) == 1 && !r.effectful || return nothing
    analyzed = _cell_native(r)
    if analyzed === nothing
        _identical_in(r.op, (Base.view, Base.getindex)) || return nothing
        params = [gensym(:index_arg) for _ in r.inputs]
        native = Expr(:call, QuoteNode(r.op), params...)
        f = r.op
    else
        native, params, mod = analyzed
        if Meta.isexpr(native, :ref)
            native = _footprint_spell_ends(native)
            _any_of(_footprint_free_end, _slice(native.args, 2:length(native.args))) && return nothing
            f = Base.getindex
            native = Expr(:call, GlobalRef(Base, :getindex), native.args...)
        elseif Meta.isexpr(native, :call) &&
                !_native_callee_shadowed(native.args[1], params)
            f = _cell_binding(native.args[1], mod)
        else
            return nothing
        end
    end
    alias = _runtime_call(_footprint_checked_alias, f)::Int
    kind = f === Base.view ? :view : f === Base.getindex ? :read :
           alias > 0 ? :alias : nothing
    kind === nothing && return nothing
    declared = valtype(only(r.outputs))
    declared_check = nothing
    if typed && kind !== :read && declared !== Any
        inferred = only(_recipe_inferred_output_types(r, Any[valtype(v) for v in r.inputs]))
        if !(inferred <: declared)
            checked && kind === :view && typeintersect(inferred, declared) !== Union{} ||
                return nothing
            declared_check = declared
        end
    end
    arg = kind === :alias ? alias + 1 : 2
    length(native.args) >= arg || return nothing
    slot = findfirst(==(native.args[arg]), params)
    slot === nothing && return nothing
    (; kind, slot, native, params, mod = analyzed === nothing ? nothing : last(analyzed),
       declared_check)
end

# The expression of an access for code that runs outside the recipe's module: the
# names it reads there, such as the function `f` of `v[f(r)]`, name that module.
# `nothing` where one of them has no constant value there. A chain of dotted
# comparisons (`1 .<= b .<= 2`) has no such spelling, so an expression with one
# stays as written if all its names are Base's.
function _footprint_qualified(access)
    (; native, params, mod) = access
    mod === nothing && return native
    qualified = _inline_qualify(native, mod, Dict{Symbol,Symbol}(q => q for q in params))
    qualified === nothing || return qualified
    _all_of(_source_symbols!(Set{Symbol}(), native)) do name
        _any_of(q -> q === name, params) && return true
        base = Symbol(lstrip(String(name), '.'))
        value = _global_value(mod, base)
        value !== nothing && value === _global_value(Base, base)
    end ? native : nothing
end

# Calls that read only an array's shape. An index map (`LinearIndices`, or a
# view of one) has its array's axes, so an index expression may read the
# viewed array through them: `view(u, 1:length(u))`.
const _FOOTPRINT_SHAPE_CALLS = (Base.length, Base.size, Base.axes, Base.firstindex,
    Base.lastindex, Base.ndims)

# Whether the index arguments of an access read its source only through shape
# calls, so evaluating them with the source's index map gives the same indices.
function _footprint_indices_free(access)
    source = Set{Symbol}((access.params[access.slot],))
    _all_of(ex -> _footprint_index_free(ex, source, access.params, access.mod),
        access.native.args[3:end])
end
function _footprint_index_free(ex, source, params, mod)
    ex isa Symbol && return !_symbol_in(ex, source)
    ex isa Expr || return true
    ex.head in _CELL_PLAIN_HEADS || return false
    if ex.head === :call && !_native_callee_shadowed(ex.args[1], params) &&
            _any_of(f -> f === _cell_binding(ex.args[1], mod), _FOOTPRINT_SHAPE_CALLS)
        return _all_of(a -> a isa Symbol || _footprint_index_free(a, source, params, mod),
                   ex.args[2:end])
    end
    _all_of(a -> _footprint_index_free(a, source, params, mod), ex.args)
end

# `ex` with each `end` and `begin` in the brackets of a named array spelled as
# the call it stands for: `v[end - r]` as `v[lastindex(v) - r]`. An index can
# then be read outside its brackets. Those of an unnamed array (`f(x)[end]`),
# and those beside a splatted index, stay as they are (`_footprint_free_end`).
# `first` and `last` are what `begin` and `end` mean where `ex` stands.
function _footprint_spell_ends(ex, first = :begin, last = :end)
    ex === :begin && return first
    ex === :end && return last
    ex isa Expr || return ex
    ex.head === :quote && return ex
    ex.head === :ref && !isempty(ex.args) ||
        return Expr(ex.head, Any[_footprint_spell_ends(a, first, last) for a in ex.args]...)
    source, indices = ex.args[1], _slice(ex.args, 2:length(ex.args))
    named = source isa Symbol && !(source in (:begin, :end)) &&
        !_any_of(i -> Meta.isexpr(i, :...), indices)
    bound(name, k) = !named ? (name === :firstindex ? :begin : :end) :
        Expr(:call, GlobalRef(Base, name), source, (length(indices) == 1 ? () : (k,))...)
    Expr(:ref, _footprint_spell_ends(source, first, last),
        Any[_footprint_spell_ends(i, bound(:firstindex, k), bound(:lastindex, k))
            for (k, i) in enumerate(indices)]...)
end
# Whether `ex` holds an `end` or a `begin` of brackets around it.
_footprint_free_end(ex) = ex === :end || ex === :begin ||
    ex isa Expr && ex.head !== :quote &&
    _any_of(_footprint_free_end, ex.head === :ref ? _slice(ex.args, 1:1) : ex.args)

# The names a generated body binds at its top level, and its HAVE arguments.
# An exclusive partition region's bindings are visible under the same guard
# in the recorded reads; other branch-local bindings remain excluded.
function _footprint_bound_names(body::Expr, p::Plan, names; guards = ())
    out = Set{Symbol}(names[canon_id(p.graph, v.id)] for v in p.have)
    function visit(st)
        Meta.isexpr(st, :(=)) && st.args[1] isa Symbol && push!(out, st.args[1])
        Meta.isexpr(st, :block) && foreach(visit, st.args)
        Meta.isexpr(st, :if) && first(st.args) in guards && foreach(visit, st.args[2:end])
    end
    foreach(visit, body.args)
    out
end

_footprint_replace(ex::Symbol, mapping) = get(mapping, ex, ex)
_footprint_replace(ex::Expr, mapping) =
    Expr(ex.head, (_footprint_replace(a, mapping) for a in ex.args)...)
_footprint_replace(ex, mapping) = ex

# Reads of several kinds, as `v[f(r)]` and `v[g(r)]` of a number and of a vector:
# each is joined by its own type, without a call dispatched at run time.
@generated function _footprint_join(reads::Vararg{Any,N}) where {N}
    joins = [:(_footprint_append!(out, reads[$k])) for k in 1:N]
    :(out = Int[]; $(joins...); unique!(sort!(out)))
end
_footprint_append!(out, read) =
    read isa Integer ? push!(out, read) : append!(out, vec(read))

# Keep generator binders and guards in runtime loops over integer maps. No
# closure or data-length argument tuple is introduced in the footprint kernel.
function _footprint_loop(gather, clauses)
    isempty(clauses) && return gather
    out = gensym(:positions)
    body = Expr(:call, GlobalRef(@__MODULE__, :_footprint_append!), out, gather)
    for clause in Iterators.reverse(clauses)
        if Meta.isexpr(clause, :filter)
            body = Expr(:if, clause.args[1], body)
            clause = clause.args[2]
        end
        body = Expr(:for, clause, body)
    end
    Expr(:let, Expr(:(=), out, Expr(:call, QuoteNode(Vector{Int}))), Expr(:block, body, out))
end

# A Julia vararg wrapper packs its leading arguments into a tuple just
# before splatting the rest. Follow that tuple only if the splat is its
# sole use: returning or storing the tuple could expose the view too.
function _footprint_splat(code, i)
    i < length(code.code) || return nothing
    prefix = Core.SSAValue(i)
    stmt = code.code[i + 1]
    call = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
    Meta.isexpr(call, :call, 5) && call.args[4] === prefix &&
        _pr_ir_callee(code, call.args[1]) === Core._apply_iterate &&
        _pr_ir_callee(code, call.args[2]) === Base.iterate || return nothing
    _count_of(a -> a === prefix, call.args) == 1 || return nothing
    for (j, st) in pairs(code.code)
        j == i + 1 && continue
        rhs = Meta.isexpr(st, :(=)) ? st.args[2] : st
        rhs === prefix && return nothing
        Core.Compiler.any(ref -> Core.Compiler.getindex(ref) === prefix,
                          Core.Compiler.userefs(rhs)) && return nothing
    end
    rest = Core.Compiler.widenconst(_pr_ir_value(code, call.args[5]))
    rest isa DataType && rest <: Tuple && !Base.isvatuple(rest) || return nothing
    (_pr_ir_callee(code, call.args[3]), fieldtypes(rest))
end

# Use the argument slot in unoptimized code, never the inferred result.
# Even a function returning a constant can read its argument eagerly. One
# direct forwarding use may lead to another uniquely dispatched method.
Base.@nospecializeinfer function _footprint_unused(@nospecialize(f), types, position,
                                                  seen = Set{Method}())
    f isa Function && !(f isa Core.Builtin) || return false
    _any_of(T -> !(T isa Type) || T === Union{}, types) && return false
    signature = Tuple{typeof(f), types...}
    world = Base.get_world_counter()
    matches = Base._methods_by_ftype(signature, 1, world)
    matches !== nothing && length(matches) == 1 && only(matches).fully_covers || return false
    method = only(matches).method
    (method.module === Base || method.module === Core || method in seen ||
        Base.hasgenerator(method) || !isdefined(method, :source) || method.source === nothing) &&
        return false
    push!(seen, method)
    entries = _code_typed_by_type(signature; optimize = false, world)
    length(entries) == 1 && last(only(entries)) !== Union{} || return false
    code = first(only(entries))
    code isa Core.CodeInfo || return false
    nargs = Int(method.nargs)
    slot = min(position + 1, nargs)
    uses = Core.Compiler.scan_slot_def_use(nargs, code, code.code)[slot].uses
    isempty(uses) && return true
    length(uses) == 1 && !(method.isva && slot == nargs) || return false
    i = only(uses)
    stmt = code.code[i]
    call = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
    Meta.isexpr(call, :call) || return false
    at = findfirst(==(Core.SlotNumber(slot)), call.args)
    at !== nothing && at > 1 || return false
    target = _pr_ir_callee(code, first(call.args))
    ts = Any[Core.Compiler.widenconst(_pr_ir_value(code, x)) for x in call.args[2:end]]
    if target === Core.tuple
        stmt === call || return false
        splat = _footprint_splat(code, i)
        splat === nothing && return false
        target, rest = splat
        append!(ts, rest)
    end
    _footprint_unused(target, ts, at - 1, seen)
end

function _footprint_unused_view(r, j, input_types)
    call = _cell_helper_call(r, input_types; stable = true, is_bound = Returns(true))
    call === nothing && return false
    positions = _positions_of(a -> a.expr === call.params[j], call.args)
    length(positions) == 1 || return false
    _footprint_unused(call.f, Any[a.type for a in call.args], only(positions))
end

# Only use types guaranteed by the binding. In particular a row lowering's
# rank estimates need not describe the actual argument's dispatch type.
# Whether a bound array's read can be dropped is not asked: that depends on
# `--check-bounds`, and the same footprint must come out either way.
Base.@nospecializeinfer function _footprint_cell_types(@nospecialize(plate),
                                                       @nospecialize(values), emitter)
    _footprint_cell_types(plate, values, emitter.pushdowns.graph, emitter.runtime_recipes)
end

Base.@nospecializeinfer function _footprint_cell_types(@nospecialize(plate),
                                                       @nospecialize(values), g, recipes)
    bound = Dict(canon_id(g, only(r.outputs).id) => typeof(r.op.value)
                 for r in recipes if r.op isa _BoundConstant)
    inputs = Any[get(bound, canon_id(g, v.id), Any) for v in values]
    _plate_lane_cell_types(plate.kernel.plan, typeof(plate).parameters[2], inputs;
                           elide_read = false)
end

# A direct reshape or a helper whose only operation is returning that
# reshape. Dispatch must be fixed by the binding: the same helper may read
# a scalar for an empty shape tuple. Never call it on the integer map,
# which could select an unrelated method.
function _footprint_reshape_op(r, slot, types, cid)
    length(r.outputs) == 1 && valtype(only(r.outputs)) === Any && !r.effectful ||
        return nothing
    form = _cell_form(r)
    if form !== nothing && form.kind === :reshape && form.roles[slot] === :reshape_source
        return r.op
    end
    slot == 1 && length(r.inputs) >= 2 || return nothing
    call = _cell_helper_call(r, Any[get(types, cid(v), Any) for v in r.inputs]; stable = true)
    call === nothing && return nothing
    params, args = call.params::Vector{Symbol}, call.args::Vector{_CellHelperArg}
    length(args) == length(params) &&
        _all_of(k -> args[k].expr === params[k], eachindex(params)) || return nothing
    call.f === Base.reshape && return Base.reshape
    call.f isa Function && Base.issingletontype(typeof(call.f)) &&
        !(_parentmodule(call.f) in (Core, Base)) || return nothing
    code = _cell_helper_code(typeof(call.f), _tuple(a.type for a in args))
    code === nothing && return nothing
    # Julia 1.12 and later look the callee up in a statement of its own.
    at = length(code.code) - 1
    at in (1, 2) || return nothing
    stmt, ret = code.code[at], code.code[at + 1]
    ret isa Core.ReturnNode && isdefined(ret, :val) && ret.val === Core.SSAValue(at) &&
        Meta.isexpr(stmt, :call, length(call.args) + 1) || return nothing
    callee = first(stmt.args)
    at == 2 && (callee = callee === Core.SSAValue(1) ? first(code.code) : nothing)
    _pr_source_literal(callee) === Some(Base.reshape) &&
        _all_of(i -> stmt.args[i + 1] === Core.SlotNumber(i + 1), eachindex(call.args)) ||
        return nothing
    Base.reshape
end

# A plate's footprint for one shared array. Independent recipes
# supply the indices; dependent numerical computations are absent. Keeping
# these as ordinary graph recipes retains data-size-independent loop code.
# With `captured`, a recipe that calls functions its source closed over has one
# too (`_footprint_captured_fits` says where that can serve an input).
Base.@nospecializeinfer function _footprint_capture_program(inner::Plan, root::Int,
        @nospecialize(context = nothing); reshapes = nothing, captured::Bool = false)
    old = inner.graph
    cid(v) = canon_id(old, v.id)
    g = Graph()
    mapped = Dict{ValueId,Value}()
    fresh() = value!(g, gensym(:read), Any)
    have = Value[]
    for v in inner.have
        w = fresh()
        mapped[cid(v)] = w
        push!(have, w)
    end
    dependent = Set([cid(inner.have[root])])
    views = Dict{ValueId,Value}()
    indices = fresh()
    add!(g; inputs=(have[root],), outputs=(indices,), op=LinearIndices)
    views[cid(inner.have[root])] = indices
    reads = Value[]
    seen_access = false
    types = nothing
    for r in inner.recipes
        slots = findall(v -> cid(v) in dependent, r.inputs)
        if isempty(slots)
            outs = Tuple(_input_list(v -> value!(g, gensym(:data), valtype(v)), r.outputs))
            add!(g; inputs=Tuple(_input_list(v -> mapped[cid(v)], r.inputs)), outputs=outs,
                 op=r.op, cost=r.cost, effectful=r.effectful, source=r.source)
            for (v, w) in zip(r.outputs, outs)
                mapped[cid(v)] = w
            end
            continue
        end
        union!(dependent, (cid(v) for v in r.outputs))
        if reshapes !== nothing && haskey(reshapes, r.id)
            j, op = reshapes[r.id]
            # Neither the dimensions nor an index may depend on the block.
            slots == [j] && haskey(views, cid(r.inputs[j])) || return nothing
            args = _tuple(k == j ? views[cid(v)] : mapped[cid(v)]
                          for (k, v) in enumerate(r.inputs))
            w = fresh()
            add!(g; inputs=args, outputs=(w,), op)
            views[cid(only(r.outputs))] = w
            continue
        end
        access = _footprint_access(r)
        if access !== nothing && slots == [access.slot] &&
                haskey(views, cid(r.inputs[access.slot]))
            source = views[cid(r.inputs[access.slot])]
            if access.kind === :alias
                views[cid(only(r.outputs))] = source
                continue
            end
            # No dependent value may also occur as an index (a[a[1]], etc.).
            if _footprint_indices_free(access)
                args = _tuple(j == access.slot ? source : mapped[cid(v)]
                             for (j, v) in enumerate(r.inputs))
                w = fresh()
                native = _footprint_qualified(access)
                native === nothing && return nothing
                f = compile(Expr(:->, Expr(:tuple, access.params...), native))
                add!(g; inputs=args, outputs=(w,), op=f)
                if access.kind === :view
                    views[cid(only(r.outputs))] = w
                else
                    push!(reads, w)
                end
                seen_access = true
                continue
            end
        elseif _cell_identity_form(r) !== nothing && length(slots) == 1 &&
                haskey(views, cid(only(r.inputs)))
            views[cid(only(r.outputs))] = views[cid(only(r.inputs))]
            continue
        end
        # A compound recipe that reads index-mapped values only through
        # gathers (`w .* v[I]`) reads the gathered positions.
        mapped_slots = Int[j for j in slots if haskey(views, cid(r.inputs[j]))]
        gathers = isempty(mapped_slots) ? nothing :
            _footprint_inner_gathers(r, mapped_slots, slots; captured)
        if gathers !== nothing && all(gathers) do (slot, refs, _)
                    all(j -> j == slot || haskey(mapped, cid(r.inputs[j])), refs)
                end
            for (slot, refs, ex) in gathers
                w = fresh()
                add!(g; inputs=_tuple(j == slot ? views[cid(r.inputs[j])] : mapped[cid(r.inputs[j])]
                                     for j in refs), outputs=(w,), op=_footprint_gather_op(r, refs, ex))
                push!(reads, w)
            end
            seen_access = true
            continue
        end
        for j in slots
            v = r.inputs[j]
            haskey(views, cid(v)) || continue
            cid(v) == cid(inner.have[root]) && return nothing
            if context !== nothing && types === nothing
                types = _footprint_cell_types(context...)
            end
            if types !== nothing
                inputs = Any[get(types, cid(x), Any) for x in r.inputs]
                _footprint_unused_view(r, j, inputs) && continue
            end
            push!(reads, views[cid(v)])
        end
    end
    seen_access || return nothing
    for v in inner.want
        haskey(views, cid(v)) || continue
        cid(v) == cid(inner.have[root]) && return nothing
        push!(reads, views[cid(v)])
    end
    result = fresh()
    add!(g; inputs=_tuple(reads), outputs=(result,), op=_footprint_join)
    p = plan(g; have, want=result)
    _prepare(p, _lower_with_ops(p; inline_embedded=false)...)
end

# A whole plate normally counts its captures in full. Follow a capture
# only if every use goes through a view and a reshape to fixed slices.
# A copy, a bare use, or a read in an untaken arm keeps the default.
function _footprint_packed_reshapes(inner, root, types)
    cid(v) = canon_id(inner.graph, v.id)
    blocks = Set{ValueId}()
    matrices = Set{ValueId}()
    reshapes = Dict{Int,Tuple{Int,Any}}()
    for r in inner.recipes, (j, v) in enumerate(r.inputs)
        id = cid(v)
        if id == root
            access = _footprint_access(r)
            access !== nothing && access.kind === :view && access.slot == j &&
                _footprint_indices_free(access) || return nothing
            push!(blocks, cid(only(r.outputs)))
        elseif id in blocks
            op = _footprint_reshape_op(r, j, types, cid)
            op === nothing && return nothing
            reshapes[r.id] = (j, op)
            push!(matrices, cid(only(r.outputs)))
        elseif id in matrices
            _footprint_inline_reads(r, j) === nothing && return nothing
        end
    end
    isempty(reshapes) && return nothing
    _any_of(v -> cid(v) in blocks || cid(v) in matrices, inner.want) && return nothing
    reshapes
end

# A producer of packed views can fuse with its pointwise reader. Recover
# the fixed slices inside the fused loop with the same integer index program
# used for selected cells. Only bound data can fix a helper's dispatch.
function _footprint_packed_reads!(body, ops, recipes, r, g, names)
    plate = r.op
    atomic = _plate_atomic(plate)
    inner = plate.kernel.plan
    isempty(atomic) && return nothing
    sources = Set{ValueId}()
    for t in inner.recipes
        t.effectful && return nothing
        access = _footprint_access(t; typed = false)
        access !== nothing && access.kind === :view || continue
        push!(sources, canon_id(inner.graph, t.inputs[access.slot].id))
    end
    isempty(sources) && return nothing
    reads = Dict{Int,Symbol}()
    types = nothing
    for s in atomic
        root = canon_id(inner.graph, inner.have[s].id)
        root in sources || continue
        types === nothing && (types = _footprint_cell_types(plate, r.inputs, g, recipes))
        types === nothing && return nothing
        reshapes = _footprint_packed_reshapes(inner, root, types)
        reshapes === nothing && continue
        program = _footprint_capture_program(inner, s; reshapes)
        program === nothing && continue
        args = Any[names[canon_id(g, v.id)] for v in r.inputs]
        reads[s] = _footprint_plate_reads!(body, ops, recipes, program, atomic, args, r.inputs)
    end
    reads
end

# The values the source of recipe `r` closed over, such as the functions passed
# as `kernel_from_expr(...; bindings)`. Their names hide the module's own.
Base.@nospecializeinfer function _footprint_captures(r::Recipe)
    r.op isa _KernelSourceOp || return NamedTuple()
    record = _source_record(getfield(r.op, :f))
    record === nothing ? NamedTuple() : _source_captures(record)
end

# One gather of `_footprint_inner_gathers` as an operation over the inputs
# `refs`. It calls the functions that the recipe captured, as the recipe does:
# they stay values of the operation, never part of its code. A `_KernelSource`
# marks the program of a recipe with captured functions, also of one that needs
# none of them to find its positions (`_cell_runs_captured`).
function _footprint_gather_op(r::Recipe, refs, gather)
    _, params, mod = _cell_source(r; inspect_captures = true)
    source = Expr(:->, Expr(:tuple, params[refs]...), gather)
    captures = _footprint_captures(r)
    used = _tuple(name for name in keys(captures) if _footprint_mentions(gather, name))
    isempty(captures) ? compile(source) :
        _kernel_compiled_source(NamedTuple{used}(captures), source, mod)
end

# Whether every cell of plate `op` runs one recipe that calls captured functions.
_footprint_calls_captured(op) = op isa _AuthoredPlateOp &&
    length(op.kernel.plan.recipes) == 1 &&
    !isempty(_footprint_captures(only(op.kernel.plan.recipes)))

# Whether an index program of a body that calls captured functions can serve
# input `k` of plate `op`: an array, read by a plate over vectors. An index
# program lists the positions of an array (a `Dict` has none) and joins those of
# one row of cells. `type_of` gives the type an input is known to have.
function _footprint_captured_fits(op, inputs, k, type_of)
    atomic = typeof(op).parameters[2]
    of(T, S) = T isa Type && T !== Union{} && T <: S
    of(type_of(inputs[k]), AbstractArray) &&
        _all_of(j -> j in atomic || of(type_of(inputs[j]), AbstractVector), eachindex(inputs))
end

# A direct scalar expression's index program can also request a producer's
# numerical rows. Unlike footprint-only view traversal, this needs the body
# to accept a sparse window: constructing an inner view may read more of that
# window than the final consumer does. Keep such bodies on the ordinary path.
function _cell_capture_index_program(inner::Plan, root::Int; captured::Bool = false)
    _cell_index_programs() === :none && return nothing
    length(inner.recipes) == 1 || return nothing
    r = only(inner.recipes)
    cid(v) = canon_id(inner.graph, v.id)
    slot = findfirst(v -> cid(v) == cid(inner.have[root]), r.inputs)
    slot === nothing && return nothing
    _footprint_inner_gathers(r, [slot], [slot]; captured) === nothing && return nothing
    _footprint_capture_program(inner, root; captured)
end

function _cell_index_dependencies(program)
    p = program.plan
    cid(v) = canon_id(p.graph, v.id)
    used = Set(cid(v) for r in p.recipes for v in r.inputs)
    Set(k for (k, v) in enumerate(p.have) if cid(v) in used)
end

# Evaluate the index program over exactly the plate lanes the value reads,
# both for selected top-level cells and for a producer plate's row window.
function _footprint_plate_reads!(body, runtime_ops, runtime_recipes,
                                 program, atomic, args, values)
    readplate = _authored_plate_op(program, atomic)
    reads = gensym(:cell_reads)
    _lower_authored_plate_native!(body, runtime_ops, runtime_recipes,
        readplate, args, values, reads, nothing; element_type = Vector{Int})
    reads
end

# The gathers `v[I...]` of index-mapped inputs (`mapped_slots`) inside a
# compound recipe, as `(slot, referenced input slots, expression)`, when the
# recipe reads those inputs in no other way and no index reads a dependent
# value (`dependent_slots`) except a mapped source's shape. `nothing`
# otherwise, or when the recipe cannot be analysed. One that calls functions its
# source closed over is analysed only with `captured`.
function _footprint_inner_gathers(r::Recipe, mapped_slots, dependent_slots;
                                  captured::Bool = false)
    length(r.outputs) == 1 && !r.effectful || return nothing
    # Read the authored generator before native fold lowering introduces its
    # accumulator and loop. The numerical recipe itself is left unchanged.
    analyzed = _cell_source(r; inspect_captures = captured)
    analyzed === nothing && return nothing
    native, params, mod = analyzed
    mod isa Module || return nothing
    # `end` has no meaning outside its brackets, where a gather is evaluated.
    native = _footprint_spell_ends(native)
    # A captured value was fixed when the kernel was built, so it depends on no
    # input. Its name hides the module's, as a parameter does: a captured `sum`,
    # `getindex` or `length` is not taken for Base's.
    locals = union!(Set{Symbol}(params), keys(_footprint_captures(r)))
    sources = Dict{Symbol,Int}(params[j] => j for j in mapped_slots)
    dependent = Set{Symbol}(params[j] for j in dependent_slots)
    found = Tuple{Int,Vector{Int},Any}[]
    function walk(ex, clauses = Any[], bound = locals)
        ex isa Symbol && return !haskey(sources, ex)
        ex isa Expr || return true
        if Meta.isexpr(ex, :call) && !isempty(ex.args) &&
                !_native_callee_shadowed(ex.args[1], bound) &&
                _cell_binding(ex.args[1], mod) === Base.sum
            parts = _kernel_generator_sum_parts(
                Expr(:call, GlobalRef(Base, :sum), ex.args[2:end]...))
            if parts !== nothing
                # Only eager sums with data-only domains and guards. An
                # arbitrary generator consumer may stop before a later read.
                parts.variable in bound && return false
                _cell_free_of(parts.iterator, dependent) || return false
                _cell_free_of(parts.condition, dependent) || return false
                walk(parts.init, clauses, bound) || return false
                clause = Expr(:(=), parts.variable, parts.iterator)
                parts.condition === nothing ||
                    (clause = Expr(:filter, parts.condition, clause))
                return walk(parts.term, [clauses; clause], union(bound, [parts.variable]))
            end
        end
        ex.head in _CELL_PLAIN_HEADS || return false
        # Do not hoist a possibly invalid read out of a lazy term branch.
        ex.head in (:if, :&&, :||) &&
            !_cell_free_of(ex, Set(keys(sources))) && return false
        source, indices = if Meta.isexpr(ex, :ref) && length(ex.args) >= 2
            ex.args[1], ex.args[2:end]
        elseif Meta.isexpr(ex, :call) && length(ex.args) >= 3 &&
                !_native_callee_shadowed(ex.args[1], bound) &&
                _cell_binding(ex.args[1], mod) === Base.getindex
            ex.args[2], ex.args[3:end]
        else
            nothing, nothing
        end
        if source isa Symbol && haskey(sources, source)
            others = setdiff(dependent, (source,))
            all(i -> _footprint_index_free(i, Set([source]), bound, mod) &&
                     _cell_free_of(i, others), indices) || return false
            _any_of(_footprint_free_end, indices) && return false
            _any_of(_footprint_free_end, clauses) && return false
            gather = Expr(:call, GlobalRef(Base, :getindex), source, indices...)
            names = Dict(q => q for q in bound)
            gather = _inline_qualify(gather, mod, names)
            qualified_clauses = Any[_inline_qualify(c, mod, names) for c in clauses]
            (gather === nothing || any(isnothing, qualified_clauses)) && return false
            gather = _footprint_loop(gather, qualified_clauses)
            refs = Int[j for (j, q) in enumerate(params) if _footprint_mentions(gather, q)]
            push!(found, (sources[source], refs, gather))
            return true
        end
        all(a -> walk(a, clauses, bound), ex.args)
    end
    walk(native) && !isempty(found) ? found : nothing
end
_footprint_mentions(ex::Symbol, q) = ex === q
_footprint_mentions(ex::Expr, q) = _any_of(a -> _footprint_mentions(a, q), ex.args)
_footprint_mentions(ex, q) = false

# Transfer reads of a view to its parent without materializing the parent.
# LinearIndices supplies storage positions while retaining the view's axes,
# including multidimensional and logical indexing semantics.
function _footprint_view_positions(indexmap, view, records)
    positions = _footprint_positions(view, records)
    positions === :whole ? collect(vec(indexmap)) : vec(indexmap)[positions]
end

# The same through a typed local of declared type `D` that inference could not
# type: assigning `raw`, the view itself, converts it to `D`. That conversion is
# the identity when the view already is a `D` (Base's `convert(::Type{T},
# x::T) = x`), so its readers' positions map to the parent; otherwise it is a
# copy, which reads every viewed position. Decided here, from the arguments
# the footprint is evaluated with, as the value kernel decides it from its own.
_footprint_typed_view_positions(raw, ::Type{D}, indexmap, view, records) where {D} =
    raw isa D ? _footprint_view_positions(indexmap, view, records) : collect(vec(indexmap))
