# Bound-data contiguous-index runs for native scalar reductions.
# The derived metadata is an ordinary data-only graph dependency. It therefore
# occupies the existing leading constant slots and is recomputed on rebinding;
# no bound arrays or extents enter a cached template's operation tail or syntax.
# Only the finite flat/grouped schedule class distinguishes compiled templates.

const _IndexRunData = Tuple{Vector{Int},Vector{Int},Int,Bool}
# A run reads its gathered value once: one read saved per extra row and per
# gather sharing the run, against a setup per run. With 2,000 sorted rows and
# a squared residual around a gathered intercept, value and gradient under
# ordinary Reverse crossed over between 286 and 250 groups (seven and eight
# rows): at 250 groups 1.93 against 2.15 µs flat, the same with a live or a
# bound covariate. Density alone favored the flat loop there. Through an
# RKPPL sampler a cell with further live operands crosses over later (a
# Laplace cell with a shared slope and scale between 12 and 16 rows), and a
# Student-t cell stays 5 to 15% slower with runs at 8 to 400 rows per group.
_index_run_gain(n, ng, reads) = (n - ng) * reads - 7 * ng
_index_run_data(starts, stops, n) = (starts, stops, n, true)
_flat_index_runs(n) = (Int[], Int[], n, false)

_index_run_metadata(indices) = _flat_index_runs(0)
function _index_run_metadata(indices::AbstractVector{<:Integer})
    n = length(indices)
    (n == 0 || eltype(indices) <: Bool || Base.has_offset_axes(indices) ||
        indices isa AbstractUnitRange) && return _flat_index_runs(n)
    # The metadata describes one gather. A summed cell can score all its gathers.
    groups = _bound_row_groups((indices,))
    _index_run_gain(n, length(groups.lanes), 1) >= 0 || return _flat_index_runs(n)
    if isempty(groups.order)
        return _index_run_data(groups.starts, groups.starts .+ groups.counts .- 1, n)
    end
    # A caller with live per-row operands can still use long consecutive
    # runs in the original layout, even if a key reappears later.
    starts = [1]
    @inbounds for i in 2:n
        indices[i] == indices[i-1] && continue
        push!(starts, i)
        _index_run_gain(n, length(starts), 1) >= 0 || return _flat_index_runs(n)
    end
    stops = [(@view starts[2:end]) .- 1; n]
    _index_run_data(starts, stops, n)
end

# The extra dependency is compiler metadata only. The semantic fallback returns
# exactly the original borrowed gather representation.
@inline _readonly_gather_runs(parent,indices,runs) = _readonly_gather(parent,indices)

# Record these constant slots once per bound plan. Rebinding keys the compiled
# template only by each schedule's Boolean, never by an extent or index pattern.
function _partial_index_run_slots(g::Graph, b::_PartialBoundary)
    ids=Set{ValueId}()
    for r in b.residual
        r.op===_readonly_gather_runs || continue
        push!(ids,canon_id(g,r.inputs[3].id))
    end
    [i for (i,v) in enumerate(b.constants) if canon_id(g,v.id) in ids]
end

function _bound_index_run_classes(slots::Vector{Int}, constants, specialized, @nospecialize(hoisted))
    isempty(slots) && return ()
    # A plate that arranged its bound rows has new run metadata, and its
    # rewrite already keys that schedule. Its *original* row order no longer
    # distinguishes executable templates. Keep the classes of other readers.
    specialized === nothing && return _tuple(hoisted[slot][4] for slot in slots)
    retained = Set(canon_id(specialized.graph, r.inputs[3].id) for r in specialized.recipes
                   if r.op === _readonly_gather_runs)
    enabled = Dict{ValueId,Bool}()
    for r in specialized.recipes
        r.op isa _BoundConstant && length(r.outputs) == 1 || continue
        id = canon_id(specialized.graph, only(r.outputs).id)
        id in retained && (enabled[id] = r.op.value[4])
    end
    classes = Bool[]
    for slot in slots
        id = canon_id(specialized.graph, constants[slot].id)
        id in retained && push!(classes, get(enabled, id, hoisted[slot][4]))
    end
    Tuple(classes)
end

Base.@nospecializeinfer _index_run_gather(@nospecialize(op)) = op === _readonly_gather ||
    (op isa _KernelSourceOp && getfield(op, :call_identity) !== nothing &&
     first(getfield(op, :call_identity)) === _readonly_gather)

function _partial_index_runs(p::Plan,bound_values::Vector{Value})
    isempty(bound_values) && return p
    g=p.graph
    # Each run accumulates a partial by addition. A retained output needs
    # the individual gather reads, and a log total cannot add these partials.
    wanted=Set(canon_id(g,w.id) for w in p.want)
    needed=Set{ValueId}()
    for r in p.recipes
        r.op isa _AuthoredPlateOp || continue
        total=_authored_plate_sum_recipe(p,r)
        total===nothing && continue
        id=canon_id(g,only(r.outputs).id)
        id in wanted && continue
        _any_of(q -> q!==total && id in _operand_ids(g,q.inputs),p.recipes) && continue
        union!(needed,_operand_ids(g,r.inputs))
    end
    isempty(needed) && return p
    for r in Iterators.reverse(p.recipes)
        # A plate cell or partition runs its plate at its own rows, never over
        # a whole index, so no run schedule can serve what it reads. Its
        # arguments stay ordinary gathers, which keep their row forms there
        # (snag cell-factor-ad-r-b4e2a0f4). A gather that also reaches the
        # plate another way is read whole on that path, and keeps its runs.
        r.op isa _AuthoredPlateCellOp && continue
        _any_of(in(needed),_operand_ids(g,r.outputs)) || continue
        union!(needed,_operand_ids(g,r.inputs))
    end
    bound=Set(canon_id(g,v.id) for v in bound_values)
    _,_,dataonly=_partial_split(p,bound)
    eligible=Set(r.id for r in p.recipes if !r.effectful &&
        length(r.inputs)==2 && length(r.outputs)==1 && _index_run_gather(r.op) &&
        canon_id(g,only(r.outputs).id) in needed &&
        !(canon_id(g,r.inputs[1].id) in dataonly) &&
        canon_id(g,r.inputs[2].id) in dataonly)
    isempty(eligible) && return p
    copied=Graph(copy(g.values),copy(g.recipes),copy(g.producers),copy(g.aliases),g.version, nothing, copy(g.checks))
    recipes=Recipe[]
    metadata=Dict{ValueId,Value}()
    fresh=minimum((r.id for r in p.recipes);init=0)-1
    for r in p.recipes
        if !(r.id in eligible)
            push!(recipes,r);continue
        end
        index=r.inputs[2];cid=canon_id(g,index.id)
        if !haskey(metadata,cid)
            # Derived from the index value's name, never a fresh gensym: a
            # name that changes between preparations changes the prepared
            # program's identity and recompiles the AD operator every time.
            value=value!(copied,Symbol(index.name,:_index_runs),_IndexRunData)
            metadata[cid]=value
            push!(recipes,Recipe(fresh,(index,),(value,),_index_run_metadata,
                0.0,nothing,false))
            fresh-=1
        end
        push!(recipes,Recipe(r.id,(r.inputs...,metadata[cid]),r.outputs,
            _readonly_gather_runs,r.cost,r.cse_key,false))
    end
    template=Plan(copied,p.have,p.want,p.recipes,p.producer,p.cost,p.candidates)
    _partial_subplan(template,p.have,p.want,recipes)
end

_index_run_call(x,f,n=nothing)=x isa Expr && x.head===:call &&
    x.args[1]==f && (n===nothing || length(x.args)==n+1)
# A plate cell's read of a batched argument at its coordinate: through Base's
# broadcast projection, or directly where the argument spans the plate
# (`_plate_read`, `_plate_direct_read_loop`).
_index_run_read(x)=_index_run_call(x,GlobalRef(Base.Broadcast,:_broadcast_getindex),2) ||
    _index_run_call(x,GlobalRef(@__MODULE__,:_plate_read),2)
function _index_run_visit(f,x)
    x isa Expr || return
    x.head in (:quote,:inert) && return
    f(x)
    foreach(a->_index_run_visit(f,a),x.args)
end
function _index_run_replace(f,x,opaque_heads=(:quote,:inert))
    x isa Expr || return x
    x.head in opaque_heads && return x
    y=f(x)
    y===x || return y
    # An untouched subtree is returned as is, so a flat schedule's body is not
    # copied node by node on every fresh preparation.
    args=x.args
    replaced=Vector{Any}(undef,length(args))
    changed=false
    for (i,a) in enumerate(args)
        b=_index_run_replace(f,a,opaque_heads)
        b===a || (changed=true)
        replaced[i]=b
    end
    changed ? Expr(x.head,replaced...) : x
end

# The macro-expanded `@simd` loop of a pure total-only plate
# (`_lower_authored_plate_cells_native!`): `let r = _plate_simd_cells(axes)`
# around Base's SIMD loop, whose body block begins with
# `index = CartesianIndex(linear)`. Returns `(axes, index, cellbody)`, the
# cell body being the statements after that index, or `nothing`.
function _index_run_simd_plate(ex)
    ex isa Expr && ex.head===:let && length(ex.args)==2 || return nothing
    binding=ex.args[1]
    # Macro hygiene on newer Julia versions wraps even one let binding in a
    # block. Only unwrap a single binding: replacing a multi-binding let
    # would discard the evaluation and scope of its other bindings.
    if binding isa Expr && binding.head===:block
        bindings=Any[a for a in binding.args if !(a isa LineNumberNode)]
        length(bindings)==1 || return nothing
        binding=only(bindings)
    end
    binding isa Expr && binding.head===:(=) && length(binding.args)==2 || return nothing
    domain=binding.args[2]
    _index_run_call(domain,GlobalRef(@__MODULE__,:_plate_simd_cells),1) || return nothing
    cell=Ref{Any}(nothing)
    _index_run_visit(ex.args[2]) do b
        cell[]===nothing && b.head===:block || return
        statements=Any[a for a in b.args if !(a isa LineNumberNode)]
        isempty(statements) && return
        first_statement=first(statements)
        first_statement isa Expr && first_statement.head===:(=) &&
            length(first_statement.args)==2 && first_statement.args[1] isa Symbol &&
            _index_run_call(first_statement.args[2],GlobalRef(Base,:CartesianIndex),1) ||
            return
        cell[]=(first_statement.args[1],Expr(:block,statements[2:end]...))
    end
    cell[]===nothing && return nothing
    index,cellbody=cell[]
    (domain.args[2],index,cellbody)
end

# The run loop `_lower_index_runs_native` emits, `for run =
# eachindex(getfield(metadata, 1))`: the name of its metadata, or `nothing`.
function _index_run_loop_metadata(ex)
    Meta.isexpr(ex,:for,2) || return nothing
    binding=ex.args[1]
    Meta.isexpr(binding,:(=),2) || return nothing
    range=binding.args[2]
    Meta.isexpr(range,:call,2) && _pr_index_run_names(range.args[1])===:eachindex ||
        return nothing
    field=range.args[2]
    Meta.isexpr(field,:call,3) && _pr_index_run_names(field.args[1])===:getfield &&
        field.args[3]===1 || return nothing
    metadata=field.args[2]
    metadata isa Symbol ? metadata : nothing
end

# A grouped reduction beside the flat loop it keeps (`_lower_index_runs_native`):
# `if guard; <run loop>; else <flat @simd loop>; end`, the run loop reading each
# run's cells in an inner `@simd` loop whose body begins with the flat loop's
# `index = CartesianIndex(linear)`. Returns `(axes, index, grouped, flat)`, the
# cell statements after that index in each arm, or `nothing`.
function _index_run_arms(ex)
    Meta.isexpr(ex,:if,3) && _index_run_loop_metadata(ex.args[2])!==nothing ||
        return nothing
    flat=_index_run_simd_plate(ex.args[3])
    flat===nothing && return nothing
    axes,index,flatcell=flat
    grouped=Ref{Any}(nothing)
    _index_run_visit(ex.args[2]) do b
        grouped[]===nothing && b.head===:block || return
        statements=Any[a for a in b.args if !(a isa LineNumberNode)]
        isempty(statements) && return
        first_statement=first(statements)
        Meta.isexpr(first_statement,:(=),2) && first_statement.args[1]===index &&
            Meta.isexpr(first_statement.args[2],:call,2) &&
            _pr_is_ref(first_statement.args[2].args[1],Base,:CartesianIndex) || return
        grouped[]=Expr(:block,statements[2:end]...)
    end
    grouped[]===nothing && return nothing
    (axes,index,grouped[],flatcell)
end

# This local emitter transformation reads only compiler-owned operation identity
# and generated data flow. It adds no operation slots. `keyed` names the metadata
# whose schedule is in the key of a bound template (`_bound_index_run_classes`):
# that of the gathers among the plan's own recipes. A gather inside a region's arm,
# such as a least-squares region's rows, is not in the key, so a kept program can
# meet either schedule there and asks at run time. Without `keyed` every known
# schedule is taken as it is, as for a body that is lowered a second time.
function _lower_index_runs_native(body::Expr,ops,keyed::Union{Nothing,Set{Symbol}}=nothing)
    any(op->op===_readonly_gather_runs,ops) || return body
    gathers=Dict{Symbol,Symbol}();raw=Dict{Symbol,Symbol}();projections=Dict{Symbol,Symbol}()
    policies=Dict{Symbol,Bool}()
    _index_run_visit(body) do ex
        ex.head===:(=) && length(ex.args)==2 && ex.args[1] isa Symbol || return
        lhs,rhs=ex.args
        rhs isa Expr || return
        constant=_constant_slot(rhs)
        if constant!==nothing
            # A bound constant's value, read from the constants table.
            op=ops[constant]
            op isa _BoundConstant && op.value isa _IndexRunData &&
                (keyed===nothing || _symbol_in(lhs,keyed)) &&
                (policies[lhs]=op.value[4])
            return
        end
        rhs.head===:call || return
        slot=_callable_slot(rhs.args[1])
        # The gather is called through the table or by name (`_const_call_ref`).
        if slot!==nothing || rhs.args[1]==GlobalRef(@__MODULE__,:_readonly_gather_runs)
            op=slot===nothing ? _readonly_gather_runs : ops[slot]
            op===_readonly_gather_runs && length(rhs.args)==4 &&
                rhs.args[4] isa Symbol && (gathers[lhs]=rhs.args[4])
        elseif _index_run_call(rhs,GlobalRef(Base,:broadcastable),1)
            # A cell loop reading the gather in place reads this value itself
            # (`_plate_direct_read_loop`), so it is a projection too.
            m=_symbol_get(gathers, rhs.args[2], nothing);m===nothing || (raw[lhs]=m; projections[lhs]=m)
        elseif _index_run_call(rhs,GlobalRef(Base.Broadcast,:preprocess),2)
            m=_symbol_get(raw, rhs.args[3], nothing);m===nothing || (projections[lhs]=m)
        end
    end
    isempty(projections) && return body
    rewritten=Ref(0)
    _index_run_replace(body) do ex
        # A previously grouped reduction keeps its flat loop in the `else` arm
        # of its run conditional. Return that conditional as a fresh node,
        # which stops the descent, so the pass is idempotent when an already
        # lowered body is embedded again.
        ex.head===:if && length(ex.args)==3 && ex.args[2] isa Expr &&
            ex.args[2].head===:for && _index_run_simd_plate(ex.args[3])!==nothing &&
            return Expr(:if,ex.args...)
        plate=_index_run_simd_plate(ex)
        plate===nothing && return ex
        axes,index,cellbody=plate
        selected=Symbol[];additions=Expr[]
        _index_run_visit(cellbody) do cell
            if _index_run_read(cell) && cell.args[3] === index && _symbol_haskey(projections, cell.args[2])
                _symbol_in(cell.args[2], selected) || push!(selected,cell.args[2])
            end
            cell.head===:(=) && length(cell.args)==2 &&
                _index_run_call(cell.args[2],GlobalRef(@__MODULE__,:_plate_total_add),2) &&
                cell.args[2].args[2]==cell.args[1] && push!(additions,cell)
        end
        isempty(selected) && return ex
        length(additions)==1 || return ex
        accumulator=only(additions).args[1]
        accumulator isa Symbol || return ex
        metadata=projections[first(selected)]
        policy=get(policies,metadata,nothing)
        # A known flat schedule retains the original body verbatim. The bound
        # template cache includes this finite policy, so later grouped bindings
        # cannot accidentally reuse a flat template (or vice versa).
        policy===false && return ex
        # Distinct index maps keep their original scalar projection. Only inputs
        # sharing this exact data-only metadata are invariant over its runs.
        filter!(s->projections[s]===metadata,selected)
        # Deterministic locals (see the metadata name above): derived from
        # the metadata name and the reduction's position in this body.
        k=(rewritten[]+=1)
        shared=Dict(s=>Symbol(s,:_index_run_value_,k) for s in selected)
        part,run,lo,hi,linear=(Symbol(metadata,:_,s,:_,k) for s in (:run_partial,:run,:run_lo,:run_hi,:run_linear))
        grouped_body=_index_run_replace(cellbody) do cell
            if _index_run_read(cell) && cell.args[3]===index && _symbol_haskey(shared, cell.args[2])
                return shared[cell.args[2]::Symbol]
            end
            cell
        end
        grouped_body=_index_run_replace(grouped_body) do cell
            cell.head===:(=) && cell.args[1] === accumulator &&
                _index_run_call(cell.args[2],GlobalRef(@__MODULE__,:_plate_total_add),2) ?
                :($part=$(GlobalRef(@__MODULE__,:_plate_total_add))($part,$(cell.args[2].args[3]))) : cell
        end
        simd(block)=macroexpand(@__MODULE__,Expr(:macrocall,GlobalRef(Base,Symbol("@simd")),
            LineNumberNode(0),Expr(:for,Expr(:(=),linear,:($lo:$hi)),
                Expr(:block,:($index=Base.CartesianIndex($linear)),block))))
        grouped=Expr(:block)
        for s in selected
            push!(grouped.args,:($(shared[s])=$(GlobalRef(Base.Broadcast,:_broadcast_getindex))($s,Base.CartesianIndex($lo))))
        end
        push!(grouped.args,:($part=$(GlobalRef(@__MODULE__,:_plate_run_seed))($accumulator)),simd(grouped_body),
            :($accumulator=$(GlobalRef(@__MODULE__,:_plate_total_add))($accumulator,$part)))
        reads=_inbounds_expr(Expr(:block,
            :($lo=getfield($metadata,1)[$run]),:($hi=getfield($metadata,2)[$run])))
        # Both vectors are created together, indexed by eachindex(starts).
        # Authored array accesses remain under their original checks.
        runbody=Expr(:block,reads,grouped)
        runs=Expr(:for,Expr(:(=),run,:(eachindex(getfield($metadata,1)))),runbody)
        # Runs are vector positions, so only a one-axis plate is eligible;
        # the axis count is a type property, so this test folds away.
        guard=:(length($axes)==1 && Base.only($axes)==Base.OneTo(getfield($metadata,3)) &&
            $accumulator isa Number)
        policy===nothing && (guard=:(getfield($metadata,4) && $guard))
        Expr(:if,guard,runs,ex)
    end
end
