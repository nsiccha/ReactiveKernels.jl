# Destination forms of authored source recipes for the native position driver
# (`_lower_replicated_with_ops`).
#
# A position residual allocates every array intermediate afresh at each
# position. Authored plates and scans already fill a recycled buffer
# (`_lane_allocation`); this file gives the same destination protocol to the
# source shapes that produce a dense array of known shape: a top-level dotted
# call (including `@.`), a top-level array slice `x[i, j...]`, a top-level
# `reduce(vcat, cells)` of dense vectors, a top-level `vcat` of numbers and
# dense vectors (`_lane_vcat`), and a top-level lazy branch
# (`c ? a : b`, `if`/`elseif`/`else`) whose arms produce arrays. Each arm of
# such a branch that is one of these shapes, or `zeros`/`ones`/`fill` of
# integer dimensions, fills the recipe's buffer; the branch stays lazy, so
# only the taken arm runs. A slice arm counts only beside an arm that is an
# array by its syntax (a dotted call, `zeros`/`ones`/`fill`, a slice by a
# range or `:`): `i > 0 ? x[i] : 0.0` reads a scalar and keeps its call.
#
# A slice, dotted call, `reduce(vcat, cells)` or `vcat` nested inside such a
# source, as the argument of another call (`minimum(x .- y)`) or inside a
# branch arm, fills a lane slot of its own. The recipe's value releases every
# such slot it may hold (`_lane_release!`), so a value that keeps the buffer
# (an opaque function returned it, a tuple holds it) is never overwritten.
# Nested slots are free names the position driver binds (`_CELL_SLOTS`);
# outside a position residual a nested call keeps its own allocation. A slice
# that is directly an operand of a dotted call (`a .* x[k]`, `f.(x[k])`) needs
# no slot: the fused broadcast reads it in place (`_lane_gathered`), so the
# gathered values are not copied before the elementwise call reads them.
#
# The recipe's native closure computes `_native_broadcast_materialize(bc)`,
# `x[...]` or `reduce(vcat, cells)` from its captured source. The destination
# form evaluates the same lazy broadcast, indices or cells from that source and
# writes the result into a matching recycled buffer (`_lane_broadcast`,
# `_lane_getindex`, `_lane_reduce_vcat`, `_lane_vcat`, `_lane_zeros`,
# `_lane_ones`, `_lane_fill`), returning exactly the value the closure would. The source is
# reinterpreted only when that is unambiguous:
#
# - the operation is an ordinary-mode `:fused` or `:portcall` source without
#   captures (an `on_error = :ignore` twin keeps its own stripped body), or
#   the all-in-one closure of such a lazy branch (`_KernelBranch`);
# - the closure's parameters name the recipe inputs positionally, so a
#   composed (renamed) recipe maps by position, exactly as its call does;
# - the source, after the native rewrite the closure itself received
#   (`_kernel_native_body`), is a plain expression of calls, indexing, tuples,
#   literals, subtype tests (`a <: b`, `a >: b`), type applications (`A{B}`),
#   lazy branches and short-circuit operators; every free name is a recipe
#   input or a module binding defined at lowering, resolved as the closure
#   resolves it (`GlobalRef`), and a subtype test calls the `<:` or `>:` its
#   module resolves, as Julia's lowering does.
#
# Anything else keeps the ordinary call, so this never changes which value is
# computed; it changes only where a dense result is stored.
#
# An RK-owned callee whose mathematics is a graph has a destination form too:
# a derivative rule's primal cut, called as a recipe's operation or in a lazy
# arm by its bare or module-qualified name (`_lane_binding`), and a child
# kernel prepared for a lazy arm (`_KernelPreparedChild`).
# Its lane kernel (`_lane_kernel`) is its plan lowered as a position residual
# part: its WANT fills the call's recycled buffer, and its own lane values and
# cell values fill slots kept per call site (`_LaneCalleeState`, in a nested
# slot of the caller). So the callee's plates, scans, dotted calls and slices
# reuse their buffers as the same mathematics spliced into the caller would.
# Only position residuals reach these forms; every other call, AD included,
# runs the callee's ordinary body.

_lane_source_ref(name) = GlobalRef(@__MODULE__, name)

"""
    _LaneKernel{N}

A callee's plan lowered as a position residual part (`_lane_kernel`): the
compiled body `f(ops, recycled, slots, inputs...)` and the table it reads,
with `N` slots for the callee's own lane and cell values.
"""
struct _LaneKernel{N,F,C,O}
    f::F
    constants::C
    callables::O
end
_LaneKernel{N}(f::F, constants::C, callables::O) where {N,F,C,O} =
    _LaneKernel{N,F,C,O}(f, constants, callables)

# The callables table of a native body, with every entry the body does not
# read set to `nothing`. A plate or scan keeps its operation in an entry the
# native body does not read, and that operation holds its prepared body; the
# rest of the table is singleton source operations, so the callable holding
# it stays isbits. A body that reads the table other than by literal index
# keeps the whole table.
#
# One method instance for every table: the table's type is the type of a
# model's whole operation tuple (about 980 source records for a composed
# simulation graph, 338,752 characters), and a method or closure specialized
# on it compiled again for every new model (0.97 s of LLVM optimization in a
# web-simulator first view, todo 181xtys). The tuple built from the entries
# has the entries' concrete types, so the prepared program still reads a
# concretely typed table.
Base.@nospecializeinfer function _native_table(ast::Expr, @nospecialize(ops::Tuple))
    reads = _callable_reads(ast.args[2])
    reads === nothing && return _shared_operands(ast, ops)
    entries = Vector{Any}(undef, length(ops))
    for i in eachindex(entries)
        entries[i] = i in reads ? getfield(ops, i) : nothing
    end
    _shared_operands(ast, (entries...,))
end

# The lane kernel of a plan with one WANT that a destination form produces,
# or `nothing` (no buffer to reuse). The plan is lowered as
# `_lower_replicated_with_ops` lowers its residual, without per-cell tables:
# a callee may run several times per position, so a stored cell result of its
# own plates is not dead at its next call.
function _lane_kernel(p::Plan)
    length(p.want) == 1 || return nothing
    p = _lane_fuse_gathered_sums(p)
    g = p.graph
    cid = _lane_filled_value(p, canon_id(g, only(p.want).id))
    cid === nothing && return nothing
    output = gensym(:lane_output)
    recycle = Pair{ValueId,Symbol}[cid => output]
    excluded = Set(canon_id(g, v.id) for v in vcat(p.want, p.have))
    push!(excluded, cid)
    scratch = Symbol[]
    for v in _lane_slot_values(p, excluded)
        slot = gensym(Symbol(v.name, :_lane_slot))
        push!(recycle, canon_id(g, v.id) => slot)
        push!(scratch, slot)
    end
    cell_slots = Symbol[]
    ast, constants, callables, _ = _replicated_part_ast(p; recycle, cell_slots)
    slots = gensym(:lane_slots)
    inputs = Any[gensym(Symbol(v.name, :_lane_input)) for v in p.have]
    body = Expr(:block)
    for (index, slot) in enumerate([scratch; cell_slots])
        push!(body.args, :($slot = $(GlobalRef(Base, :getindex))($slots, $index)))
    end
    result = gensym(:lane_result)
    append!(body.args, _embedded_statements(ast, Any[inputs..., output, scratch...],
                                            result, 0))
    push!(body.args, Expr(:return, result))
    wrapper = Expr(:function,
        Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG, output, slots, inputs...), body)
    _LaneKernel{length(scratch) + length(cell_slots)}(
        compile(wrapper), Tuple(constants), _native_table(wrapper, Tuple(callables)))
end

# The id of the value whose destination form fills a lane kernel's output:
# the WANT `cid`, or the value the WANT is assigned from, or `nothing`. An
# assignment between values of different type annotations keeps an identity
# recipe (`_kernel_alias!`): a rule graph's `y::Vector{Float64} = child(ts, q)`
# over the child's untyped result, where the native body declares `y` and so
# converts (RK 0.1.442), or an untyped `y = child(ts, q)` over a child whose
# own result is annotated. The destination form fills the assigned value; the
# identity, kept in the body, returns that buffer itself, or converts it into
# a fresh value where the declared type differs, as the ordinary call does.
function _lane_filled_value(p::Plan, cid::ValueId)
    g = p.graph
    while true
        any(v -> canon_id(g, v.id) == cid, p.have) && return nothing
        producer = get(p.producer, cid, nothing)
        producer isa Recipe || return nothing
        _replicated_lane_producer(producer) && return cid
        producer.op === identity && length(producer.inputs) == 1 &&
            length(producer.outputs) == 1 || return nothing
        cid = canon_id(g, only(producer.inputs).id)
    end
end

# The lane kernel of an RK-owned callee, or `nothing`: a rule's
# (derivative_rules.jl) or a lazy-arm child's, built with the callee.
_lane_callee(f) = nothing
_lane_callee(child::_KernelPreparedChild) = getfield(child, :lane)

# The destination form of a callee call: the lane kernel with the call site's
# slots, or the ordinary call for a callee without one. The lane kernel is its
# own call, as the ordinary callee is (`_KernelPreparedChild`): inlined into a
# large residual, the result-type queries of its scans widened to `Any` once
# the session had inferred the same scan step elsewhere, and every step then
# dispatched at run time.
@inline _lane_call(recycled, slot, f, args::Vararg{Any,N}) where {N} =
    _lane_call_with(recycled, slot, _lane_callee(f), f, args...)
@inline _lane_call_with(recycled, slot, ::Nothing, f, args::Vararg{Any,N}) where {N} =
    f(args...)
@inline _lane_call_with(recycled, slot, lane::_LaneKernel, f, args::Vararg{Any,N}) where {N} =
    _lane_call_kernel(recycled, slot, lane, args...)
@noinline _lane_call_kernel(recycled, slot::Base.RefValue{Any}, lane::_LaneKernel{M},
                            args::Vararg{Any,N}) where {M,N} =
    _lane_kernel_body(lane, recycled, getfield(_lane_callee_state!(slot, M), :slots),
                      args...)
@generated function _lane_kernel_body(lane::_LaneKernel{M,F}, recycled, slots,
                                      args::Vararg{Any,N}) where {M,F,N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N]
    quote
        $(Expr(:meta, :inline))
        $(_native_body_call_expr(F, :(getfield(lane, :f)),
            Any[:(getfield(lane, :constants)), :(getfield(lane, :callables)),
                :recycled, :slots, forwarded...]))
    end
end

# `(source record or raw closure, parameter names, module)` of an eligible source operation,
# or `nothing`. `branches`: whether a lazy branch's all-in-one closure counts
# (`_lane_source_expr` only; the slice and window analyses read other shapes).
# `outlined`: `r` is a part a cell lowering outlined from an authored
# operation (`_cell_outline`), which carries no twin of its own.
# `inspect_captures` is for reading argument uses without rebuilding the call.
function _lane_source_closure(r::Recipe; branches::Bool = false, outlined::Bool = false,
                              inspect_captures::Bool = false)
    op = r.op
    op isa _KernelSourceOp || return nothing
    _kernel_expression_form(kernel_sourceop_form(op)) || return nothing
    # Ordinary authored operations carry their ignore-mode twin; the twin
    # itself (selected by `on_error = :ignore`) does not, and its body differs.
    outlined || getfield(op, :ignored_throws) !== nothing || return nothing
    r.source isa Union{Expr,Symbol} || return nothing
    branches || !(getfield(op, :f) isa _KernelBranch) || return nothing
    callable = _lane_source_callable(getfield(op, :f))
    params = _lane_source_params(callable, r, inspect_captures)
    params === nothing && return nothing
    (callable, params, _kernel_endpoint_source_module(op))
end

# The parameter names of a source over the recipe `r`'s inputs,
# as `r.source` spells them, when it takes as many distinct named parameters,
# or `nothing`: a record's (`_KernelSource`), or a raw closure's through its
# one method (an outlined cell part, `_cell_outline`, or a hand-built
# operation). The source reads its inputs by these names, which need not be
# the input values' names: a composed child's recipe reads its formals
# (`A * w`) over the caller's values (`X`, `b`), or over values scoped under
# the caller's name (`pointwise.X`). Rewrites need capture-free source. Read
# analysis can also inspect a companion with a separate captures argument.
Base.@nospecializeinfer function _lane_source_params(@nospecialize(f), r::Recipe,
                                                    inspect_captures::Bool = false)
    n = length(r.inputs)
    record = _source_record(f)
    if record === nothing
        f isa Function && fieldcount(typeof(f)) == 0 || return nothing
        params = _closure_parameter_names(f, n)
    else
        isempty(_source_captures(record)) ||
            (inspect_captures && _source_native(record) === nothing) || return nothing
        params = _source_params(record, n)
    end
    params === nothing && return nothing
    spelled = _source_symbols!(Set{Symbol}(), r.source)
    params = _spelled_parameter_names(params, spelled, r.inputs)
    allunique(params) || return nothing
    params
end

# The source's names of the closure's parameters. A method stores a gensym
# parameter without its `##` prefix (`var"##cell_invariant#7"`, the name a
# lifted cell invariant reads by, is the parameter `cell_invariant#7`), so the
# source may read a parameter by either spelling.
function _lane_source_arguments(params, callargs)
    arguments = _named_values(params, callargs)
    for (param, callarg) in zip(params, callargs)
        name = string(param)
        occursin('#', name) && !startswith(name, "##") || continue
        get!(arguments, Symbol("##", name), callarg)
    end
    arguments
end

# A lazy branch runs its authored all-in-one closure (`_KernelBranch`); a branch
# that preparation rebuilt from its parts (`_KernelBranchCall`) is no closure.
Base.@nospecializeinfer _lane_source_callable(@nospecialize(f)) = f
Base.@nospecializeinfer _lane_source_callable(@nospecialize(branch::_KernelBranch)) =
    getfield(branch, :call)

function _lane_strip_lines(ex)
    ex isa Expr || return ex
    args = Any[_lane_strip_lines(arg) for arg in ex.args if !(arg isa LineNumberNode)]
    ex.head === :block && length(args) == 1 && return only(args)
    Expr(ex.head, args...)
end

# `@.`/`@__dot__` is Base's pure syntactic rewrite; expand it exactly as the
# closure's definition did. Any other macro keeps the ordinary call.
function _lane_expand_dot(ex, mod::Module)
    ex isa Expr && ex.head === :macrocall || return ex
    length(ex.args) == 2 || return nothing
    name = ex.args[1]
    name === Symbol("@__dot__") && isdefined(mod, name) &&
        getglobal(mod, name) === getglobal(Base.Broadcast, Symbol("@__dot__")) ||
        return nothing
    Base.Broadcast.__dot__(ex.args[2])
end

_lane_has_macro(ex) = ex isa Expr &&
    (ex.head === :macrocall || _any_of(_lane_has_macro, ex.args))

struct _LaneSourceContext
    mod::Module
    arguments::Dict{Symbol,Any}
    # The lane slots of nested dotted calls (`_lane_broadcast`), or `nothing`
    # where they cannot be bound: a nested call then keeps its allocation.
    nested::Union{Nothing,Vector{Symbol}}
    # Whether lazy branches and short-circuit operators are in the grammar
    # (`_lane_source_expr`); other rewrites keep the plain grammar.
    lazy::Bool
end
_LaneSourceContext(mod, arguments) = _LaneSourceContext(mod, arguments, nothing, false)

# The callee a call node names, when it has a lane kernel: a quoted object
# (`_KernelPreparedChild`) or a module binding, read as the closure reads it.
function _lane_node_callee(ctx::_LaneSourceContext, node)
    value = node isa QuoteNode ? node.value : _lane_binding(ctx, node)
    value === nothing || _lane_callee(value) === nothing ? nothing : value
end

# `_lane_call(recycled, state, callee, args...)` for a call whose callee has a
# lane kernel, with a fresh nested slot for the call site's state, or
# `nothing` where nested slots cannot be bound.
function _lane_callee_destination(ctx::_LaneSourceContext, callee, args, recycled)
    ctx.nested === nothing && return nothing
    state = gensym(:lane_callee)
    push!(ctx.nested, state)
    Expr(:call, _lane_source_ref(:_lane_call), recycled, state, callee, args...)
end

_lane_materialize_call(node) = node isa Expr && node.head === :call &&
    length(node.args) == 2 &&
    node.args[1] == _lane_source_ref(:_native_broadcast_materialize)

_lane_mul_call(node) = Meta.isexpr(node, :call, 3) &&
    node.args[1] == _lane_source_ref(:_native_mul)

# A lazy dotted call of the native body, `_native_broadcasted(f, operands...)`
# (`_kernel_native_broadcasts`): only ever materialized whole.
_lane_broadcasted_call(node) = node isa Expr && node.head === :call &&
    length(node.args) >= 2 &&
    node.args[1] == _lane_source_ref(:_native_broadcasted)

# Rewrite one node of the native source: inputs become their call arguments,
# other names `GlobalRef`s. `ends` holds the expressions that `end`/`begin`
# mean at this position (inside an index of the enclosing slice), or `nothing`
# where they are not ours to resolve (inside a nested indexing expression,
# which Julia lowers itself). Returns `nothing` outside the grammar.
function _lane_source_node(ctx::_LaneSourceContext, node, ends)
    if node isa Symbol
        if node === :end || node === :begin
            ends === nothing && return node
            return node === :end ? ends[1] : ends[2]
        end
        haskey(ctx.arguments, node) && return ctx.arguments[node]
        isdefined(ctx.mod, node) || return nothing
        return GlobalRef(ctx.mod, node)
    end
    node isa Union{Number,String,Char,QuoteNode,GlobalRef} && return node
    node isa Expr || return nothing
    head = node.head
    if head === :kw
        length(node.args) == 2 && node.args[1] isa Symbol || return nothing
        value = _lane_source_node(ctx, node.args[2], ends)
        value === nothing && return nothing
        return Expr(:kw, node.args[1], value)
    elseif head === :.
        # Module/property access `a.b`; dotted calls were rewritten already.
        length(node.args) == 2 && node.args[2] isa QuoteNode || return nothing
        owner = _lane_source_node(ctx, node.args[1], ends)
        owner === nothing && return nothing
        return Expr(:., owner, node.args[2])
    elseif head === :ref
        # A nested slice keeps its own slot, just like a nested dotted call.
        # Unsupported index syntax retains Julia's ordinary lowering.
        if ctx.nested !== nothing && length(node.args) >= 2 &&
           !any(index -> Meta.isexpr(index, :...), node.args[2:end])
            slot = gensym(:lane_nested)
            expr = _lane_index_destination(ctx, node, slot, ends)
            expr === nothing && return nothing
            push!(ctx.nested, slot)
            return expr
        end
        length(node.args) >= 1 || return nothing
        array = _lane_source_node(ctx, node.args[1], ends)
        array === nothing && return nothing
        indices = Any[]
        for index in node.args[2:end]
            rewritten = _lane_source_node(ctx, index, nothing)
            rewritten === nothing && return nothing
            push!(indices, rewritten)
        end
        return Expr(:ref, array, indices...)
    elseif head === :call && _lane_broadcasted_call(node) &&
           any(_lane_slice_node, @view node.args[3:end])
        # A slice operand of a dotted call is read in place by the fused
        # broadcast (`_lane_gather_operand`); the callee and every other
        # operand are rewritten as usual.
        args = Any[]
        for (k, arg) in enumerate(node.args)
            rewritten = k >= 3 && _lane_slice_node(arg) ?
                _lane_gather_operand(ctx, arg, ends) : _lane_source_node(ctx, arg, ends)
            rewritten === nothing && return nothing
            push!(args, rewritten)
        end
        return Expr(:call, args...)
    elseif head === :call && ctx.nested !== nothing && _lane_materialize_call(node)
        # A nested dotted call fills its own lane slot.
        lazy = _lane_source_node(ctx, node.args[2], ends)
        lazy === nothing && return nothing
        slot = gensym(:lane_nested)
        push!(ctx.nested, slot)
        return Expr(:call, _lane_source_ref(:_lane_broadcast), slot, lazy)
    elseif head === :call && ctx.nested !== nothing && _lane_reduce_vcat_call(ctx, node)
        # So does a nested `reduce(vcat, cells)`.
        cells = _lane_source_node(ctx, node.args[3], ends)
        cells === nothing && return nothing
        slot = gensym(:lane_nested)
        push!(ctx.nested, slot)
        return Expr(:call, _lane_source_ref(:_lane_reduce_vcat), slot, cells)
    elseif head === :call && ctx.nested !== nothing && (_lane_vcat_call(node) || _lane_mul_call(node))
        operands = _lane_source_operands(ctx, node, ends)
        operands === nothing && return nothing
        slot = gensym(:lane_nested)
        push!(ctx.nested, slot)
        destination = _lane_mul_call(node) ? :_lane_mul : :_lane_vcat
        return Expr(:call, _lane_source_ref(destination), slot, operands...)
    elseif head in (:<:, :>:) && length(node.args) == 2
        # Julia lowers `a <: b` to a call of the `<:` its module resolves. The
        # one-operand form is a bound in a type application, outside the grammar.
        args = Any[_lane_source_node(ctx, arg, ends) for arg in (head, node.args...)]
        any(isnothing, args) && return nothing
        return Expr(:call, args...)
    elseif head === :curly
        # Julia lowers `A{B}` to `Core.apply_type` and `A{<:B}` to a `where`
        # type, in any module: keep the syntax over the rewritten operands.
        args = Any[]
        for arg in node.args
            bound = arg isa Expr && arg.head in (:<:, :>:)
            bound && length(arg.args) != 1 && return nothing
            rewritten = _lane_source_node(ctx, bound ? only(arg.args) : arg, ends)
            rewritten === nothing && return nothing
            push!(args, bound ? Expr(arg.head, rewritten) : rewritten)
        end
        return Expr(:curly, args...)
    elseif head in (:call, :tuple, :parameters, :...) ||
           ctx.lazy && head in (:if, :elseif, :&&, :||)
        # Lazy branches and short-circuit operators keep their heads, so only
        # the arm or operand Julia would evaluate runs.
        args = Any[]
        for arg in node.args
            rewritten = _lane_source_node(ctx, arg, ends)
            rewritten === nothing && return nothing
            # In `(; x)` and `f(; x)`, `x` is also the field/keyword label.
            # Keep that label when its value becomes a scoped graph name.
            push!(args, head === :parameters && arg isa Symbol ?
                        Expr(:kw, arg, rewritten) : rewritten)
        end
        return Expr(head, args...)
    end
    nothing
end

# Bind the array once, then resolve each index's `end`/`begin` against that
# array. Its array expression can itself be an index of an enclosing slice;
# only that expression sees the enclosing bounds.
function _lane_index_destination(ctx::_LaneSourceContext, node, recycled, outer_ends)
    _lane_index_call(ctx, node, outer_ends, _lane_source_ref(:_lane_getindex), recycled)
end

# A slice that is directly an operand of a dotted call: the fused broadcast
# reads it in place (`_lane_gathered`) instead of a copy in a lane slot of its
# own.
_lane_gather_operand(ctx::_LaneSourceContext, node, outer_ends) =
    _lane_index_call(ctx, node, outer_ends, _lane_source_ref(:_lane_gathered))

_lane_slice_node(node) = node isa Expr && node.head === :ref && length(node.args) >= 2

# `callee(leading..., array, indices...)` for the slice `node`, the array bound
# once so that each index's `end`/`begin` resolves against it.
function _lane_index_call(ctx::_LaneSourceContext, node, outer_ends, callee, leading...)
    any(index -> Meta.isexpr(index, :...), node.args[2:end]) && return nothing
    array = _lane_source_node(ctx, node.args[1], outer_ends)
    array === nothing && return nothing
    held = array isa Symbol ? array : gensym(:lane_array)
    count = length(node.args) - 1
    indices = Any[]
    for (k, index) in enumerate(node.args[2:end])
        position = count == 1 ? () : (k,)
        ends = (Expr(:call, GlobalRef(Base, :lastindex), held, position...),
                Expr(:call, GlobalRef(Base, :firstindex), held, position...))
        rewritten = _lane_source_node(ctx, index, ends)
        rewritten === nothing && return nothing
        push!(indices, rewritten)
    end
    call = Expr(:call, callee, leading..., held, indices...)
    held === array ? call : Expr(:let, Expr(:(=), held, array), call)
end

# The destination form of recipe `r`, whose arguments are `callargs`, filling
# `recycled` (`_lower_with_ops`), or `nothing` for the ordinary call. `nested`
# collects the lane slots of nested array operations; it defaults to the cell slots
# of the position residual being lowered (`_CELL_SLOTS`), and is `nothing`
# outside one. The slots are added only when the form is returned.
function _lane_source_expr(r::Recipe, callargs, recycled;
        nested::Union{Nothing,Vector{Symbol}} =
            get(task_local_storage(), _CELL_SLOTS, nothing))
    length(r.outputs) == 1 || return nothing
    r.op isa _GatheredRowSum && return Expr(:call,
        _lane_source_ref(:_lane_gathered_sum), recycled, QuoteNode(r.op), callargs...)
    if _lane_callee(r.op) !== nothing
        # The recipe's operation is the callee. It is quoted, as a lazy arm's
        # child is: read from the operation table, a rule that is not isbits
        # was boxed at every call.
        ctx = _LaneSourceContext(@__MODULE__, Dict{Symbol,Any}(), nested, false)
        call = _lane_callee_destination(ctx, QuoteNode(r.op), callargs, recycled)
        call === nothing && return nothing
        value = gensym(:lane_value)
        return Expr(:block, Expr(:(=), value, call),
                    Expr(:call, _lane_source_ref(:_lane_release!), value, last(nested)))
    end
    closure = _lane_source_closure(r; branches = true)
    closure === nothing && return nothing
    _, params, mod = closure
    source = _lane_expand_dot(_lane_strip_lines(r.source), mod)
    source isa Expr && !_lane_has_macro(source) || return nothing
    arguments = _lane_source_arguments(params, callargs)
    native = _lane_strip_lines(_kernel_native_body(source, mod, Set{Symbol}(keys(arguments))))
    slots = nested === nothing ? nothing : Symbol[]
    ctx = _LaneSourceContext(mod, arguments, slots, true)
    form = _lane_destination(ctx, native, recycled, nothing)
    form === nothing && return nothing
    expr, filled = form
    held = slots === nothing ? Symbol[] : slots
    filled || !isempty(held) || return nothing
    nested === nothing || append!(nested, held)
    isempty(held) && return expr
    # The value releases every nested slot it may hold.
    value = gensym(:lane_value)
    Expr(:block, Expr(:(=), value, expr),
         Expr(:call, _lane_source_ref(:_lane_release!), value, held...))
end

# `(expression, filled)`: `node` rewritten as `_lane_source_node` rewrites it,
# where the shapes with a destination form fill `recycled` (`filled`), or
# `nothing` outside the grammar. `slices`: whether a slice fills `recycled`,
# `nothing` at the source's top level, where a slice always does. A branch
# admits its slice arms only beside an arm that is an array by its syntax
# (`_lane_array_syntax`), decided once for the whole branch.
function _lane_destination(ctx::_LaneSourceContext, node, recycled,
                           slices::Union{Nothing,Bool})
    plain() = (rewritten = _lane_source_node(ctx, node, nothing);
               rewritten === nothing ? nothing : (rewritten, false))
    node isa Expr || return plain()
    if _lane_materialize_call(node)
        lazy = _lane_source_node(ctx, node.args[2], nothing)
        lazy === nothing && return nothing
        return (Expr(:call, _lane_source_ref(:_lane_broadcast), recycled, lazy), true)
    elseif _lane_mul_call(node)
        operands = _lane_source_operands(ctx, node, nothing)
        operands === nothing && return nothing
        return (Expr(:call, _lane_source_ref(:_lane_mul), recycled, operands...), true)
    elseif (dims = _lane_stack_dim(ctx, node)) !== nothing
        cells = _lane_source_node(ctx, node.args[3], nothing)
        cells === nothing && return nothing
        return (Expr(:call, _lane_source_ref(:_lane_stack), recycled, cells, dims), true)
    elseif node.head === :ref && length(node.args) >= 2
        slices === false && return plain()
        expr = _lane_index_destination(ctx, node, recycled, nothing)
        return expr === nothing ? nothing : (expr, true)
    elseif _lane_reduce_vcat_call(ctx, node)
        cells = _lane_source_node(ctx, node.args[3], nothing)
        cells === nothing && return nothing
        return (Expr(:call, _lane_source_ref(:_lane_reduce_vcat), recycled, cells), true)
    elseif _lane_vcat_call(node)
        operands = _lane_source_operands(ctx, node, nothing)
        operands === nothing && return nothing
        return (Expr(:call, _lane_source_ref(:_lane_vcat), recycled, operands...), true)
    elseif (fill = _lane_fill_call(ctx, node)) !== nothing
        args = Any[]
        for arg in node.args[2:end]
            rewritten = _lane_source_node(ctx, arg, nothing)
            rewritten === nothing && return nothing
            push!(args, rewritten)
        end
        return (Expr(:call, _lane_source_ref(fill), recycled, args...), true)
    elseif node.head in (:if, :elseif) && length(node.args) == 3
        condition = _lane_source_node(ctx, node.args[1], nothing)
        condition === nothing && return nothing
        # The arms decide the slices of the whole branch, at its root.
        arm_slices = slices === nothing ? _lane_array_syntax(ctx, node) : slices
        arms = Any[]
        filled = false
        for arm in node.args[2:3]
            form = _lane_destination(ctx, arm, recycled, arm_slices)
            form === nothing && return nothing
            push!(arms, first(form))
            filled |= last(form)
        end
        return (Expr(node.head, condition, arms...), filled)
    elseif node.head === :call && !isempty(node.args) &&
           _lane_node_callee(ctx, node.args[1]) !== nothing
        # A call of an RK-owned callee with a lane kernel (`_lane_call`).
        callee = node.args[1] isa QuoteNode ? node.args[1] :
            _lane_source_node(ctx, node.args[1], nothing)
        args = Any[]
        for arg in node.args[2:end]
            arg isa Expr && arg.head in (:parameters, :kw, :...) && return plain()
            rewritten = _lane_source_node(ctx, arg, nothing)
            rewritten === nothing && return nothing
            push!(args, rewritten)
        end
        call = _lane_callee_destination(ctx, callee, args, recycled)
        call === nothing && return plain()
        return (call, true)
    end
    plain()
end

# Whether `node` is a call with arguments, without keywords or splats.
_lane_plain_call(node) = node isa Expr && node.head === :call &&
    length(node.args) >= 2 &&
    !any(arg -> arg isa Expr && arg.head in (:parameters, :kw, :...), node.args)

# The module binding a name of the source resolves to, as the closure resolves
# it, or `nothing` for a recipe input, an unbound name or another node. A
# qualified name (`Mod.Sub.f`) resolves through its owners
# (`_kernel_resolve_binding`), unless a recipe input is its root.
function _lane_binding(ctx::_LaneSourceContext, name)
    root = name
    while root isa Expr && root.head === :. && length(root.args) == 2
        root = root.args[1]
    end
    root isa Symbol && haskey(ctx.arguments, root) && return nothing
    _kernel_resolve_binding(ctx.mod, name)
end

# The destination name of `zeros`, `ones` or `fill` of Base, called without
# keywords or splats, or `nothing`.
function _lane_fill_call(ctx::_LaneSourceContext, node)
    _lane_plain_call(node) || return nothing
    f = _lane_binding(ctx, node.args[1])
    f === Base.zeros ? :_lane_zeros : f === Base.ones ? :_lane_ones :
        f === Base.fill ? :_lane_fill : nothing
end

# Whether `node` is the native body's `vcat` (`_native_vcat`, from any
# spelling of Base's `vcat` or `[a; b]`), without keywords or splats.
_lane_vcat_call(node) = _lane_plain_call(node) &&
    node.args[1] == _lane_source_ref(:_native_vcat)

function _lane_stack_dim(ctx, node)
    Meta.isexpr(node, :call, 3) && _lane_binding(ctx, first(node.args)) === Base.stack ||
        return nothing
    params = node.args[2]
    Meta.isexpr(params, :parameters, 1) || return nothing
    kw = only(params.args)
    Meta.isexpr(kw, :kw, 2) && first(kw.args) === :dims || return nothing
    dims = last(kw.args)
    dims isa Int && dims in (1, 2) ? dims : nothing
end

# The rewritten operands of a call node, or `nothing` outside the grammar.
function _lane_source_operands(ctx::_LaneSourceContext, node, ends)
    operands = Any[]
    for arg in node.args[2:end]
        rewritten = _lane_source_node(ctx, arg, ends)
        rewritten === nothing && return nothing
        push!(operands, rewritten)
    end
    operands
end

# Whether `node` is Base's `reduce(vcat, x)`, without keywords (an `init`
# folds pairwise, a different method) or splats.
_lane_reduce_vcat_call(ctx::_LaneSourceContext, node) =
    _lane_plain_call(node) && length(node.args) == 3 &&
    _lane_binding(ctx, node.args[1]) === Base.reduce &&
    _lane_binding(ctx, node.args[2]) === Base.vcat

# Whether a branch has a leaf arm that is an array by its syntax: a dotted call,
# `zeros`/`ones`/`fill`, or a slice by a range or `:`.
function _lane_array_syntax(ctx::_LaneSourceContext, node)
    node isa Expr || return false
    node.head in (:if, :elseif) && length(node.args) == 3 &&
        return _any_of(arm -> _lane_array_syntax(ctx, arm), node.args[2:3])
    _lane_materialize_call(node) && return true
    _lane_fill_call(ctx, node) === nothing || return true
    node.head === :ref || return false
    colon(f) = f === :(:) || f isa GlobalRef && f.name === :(:)
    _any_of(node.args[2:end]) do index
        colon(index) || index isa Expr && index.head === :call &&
            !isempty(index.args) && colon(index.args[1])
    end
end

# Whether a recipe has a destination form, independently of its call site.
_lane_source_eligible(r::Recipe) = _lane_source_expr(
    r, Any[gensym(:argument) for _ in r.inputs], :recycled; nested = Symbol[]) !== nothing

# A single-use rows = W[index, :], multiplied elementwise by one other array
# and summed over the second dimension. One plan rewrite recognizes it
# (`_lane_fuse_gathered_sums`), in a position residual and in the plan every
# target lowers (`_gathered_sum_plan`): a native program reads `W` in place
# (`_lane_gathered_sum`), `jax_source` reads each group's row once when the
# index is prepared data (`_jax_recipe`, jax_grouped_rowdot.jl), and
# `cpp_source` runs one loop over the rows (its `_cpp_call`,
# cpp_arrays.jl). `Flatten` is what the source applies to the n-by-1 sum:
# `identity`, `vec` or `dropdims(…; dims=2)`. Keep the operand order for
# types with their own multiplication or broadcasting methods.
struct _GatheredRowSum{GatherFirst,Flatten} end

_drop_first_dim(result) = dropdims(result; dims=1)
_drop_second_dim(result) = dropdims(result; dims=2)

# Keep the literal operations for other kinds of array or index (a mask,
# for example). The device form also reads along the first axis.
function _gathered_sum(::Val{D}, ::_GatheredRowSum{First,Flatten}, X, W, index) where {D,First,Flatten}
    rows = W[index, :]
    product = First ? _native_broadcasted(*, rows, X) : _native_broadcasted(*, X, rows)
    Flatten(sum(_native_broadcast_materialize(product); dims=D))
end

_lane_gathered_sum(recycled, op, X, W, index) = _gathered_sum(Val(2), op, X, W, index)
(op::_GatheredRowSum)(X, W, index) = _lane_gathered_sum(nothing, op, X, W, index)

const _LaneRowMatrix{T} = Union{Matrix{T},SubArray{T,2,<:Array{T},<:Any,true}}

# The fused loop reads row `index[i]` of `W` for row `i` of `X`. That is what
# `W[index, :]` gathers for any vector of machine integers with one-based
# axes: a `Vector` of any such element type, a range, a view. A `Bool` vector
# is a mask and other integer types convert element by element; both keep the
# literal operations. `vec` and `dropdims(…; dims=2)` of the n-by-1 sum are
# the same vector, which the loop fills directly.
#
# Each row is one pass over the columns, its index read once and its sum held
# in a register, then stored: the terms `zero(R) + x₁w₁ + x₂w₂ + …` in column
# order, as Base's `sum(P; dims=2)` adds a row's entries of `P`, so the values
# are the literal operations' bit for bit. Ordinary reverse mode adds each
# row's cotangent into the row of `W` it read. A column-outer loop, storing
# into the result once per column, made Enzyme cache index and operand loads
# against those stores: for 5,000 rows of 40 columns over a 40-row `W`, the
# loop alone took 536 µs to differentiate against 92 µs to run (Reverse,
# gordito, one thread), and row by row 140 against 74 µs (snag
# `native-gradient-d1cad062`). The buffer comes from `_lane_acquire`, which
# reads a differentiated non-allocating program's lane slot without storing
# into it, so that gradient allocates neither the result nor its shadow.
function _lane_gathered_sum(recycled, op::_GatheredRowSum{First,Flatten},
        X::_LaneRowMatrix{T}, W::_LaneRowMatrix{S}, index::AbstractVector{<:Base.BitInteger}) where
        {First,Flatten,T<:Union{Float32,Float64},S<:Union{Float32,Float64}}
    # Offset axes, singleton expansion, a one-row sum (Base can sum it
    # pairwise), and dimension errors retain the literal operations.
    n, k = size(X)
    isconcretetype(T) && isconcretetype(S) && !Base.has_offset_axes(X, W, index) &&
        n != 1 && n == length(index) && k == size(W, 2) ||
        return _gathered_sum(Val(2), op, X, W, index)
    checkbounds(W, index, :)
    R = promote_type(T, S)
    out = Flatten === identity ?
        _lane_acquire(recycled, R, (Base.OneTo(n), Base.OneTo(1)), Array{R}, undef, n, 1) :
        _lane_acquire(recycled, R, (Base.OneTo(n),), Array{R}, undef, n)
    @inbounds for i in eachindex(index)
        row = index[i]
        total = zero(R)
        for j in axes(X, 2)
            a, b = X[i, j], W[row, j]
            total += First ? b * a : a * b
        end
        out[i] = total
    end
    out
end

# Shared with the device form, where an operand may be the gather itself.
function _lane_product(resolve, node)
    _lane_materialize_call(node) || return nothing
    product = node.args[2]
    _lane_broadcasted_call(product) && length(product.args) == 4 &&
        resolve(product.args[2]) === (*) || return nothing
    product.args[3], product.args[4]
end

# The two input positions of an elementwise product `a .* b`, or `nothing`.
function _lane_product_operands(ctx::_LaneSourceContext, position, node)
    pair = _lane_product(name -> _lane_binding(ctx, name), node)
    pair === nothing && return nothing
    a = get(position, pair[1], nothing)
    b = get(position, pair[2], nothing)
    a !== nothing && b !== nothing && a != b || return nothing
    (; a, b)
end

# A recipe that is the elementwise product of its two inputs.
function _lane_product_reader(r::Recipe)
    length(r.inputs) == 2 && length(r.outputs) == 1 || return nothing
    native = _cell_native(r)
    native === nothing && return nothing
    ex, params, mod = native
    position = _lane_source_arguments(params, eachindex(params))
    _lane_product_operands(_LaneSourceContext(mod, position), position, ex)
end

# A sum over one literal axis, optionally flattened along that same axis.
function _lane_sum(resolve, ex)
    Meta.isexpr(ex, :call) || return nothing
    flatten = identity
    drop = nothing
    callee = resolve(ex.args[1])
    if callee === Base.vec
        length(ex.args) == 2 || return nothing
        flatten, ex = vec, ex.args[2]
    elseif callee === Base.dropdims
        parts = _cell_call_parts(ex)
        parts === nothing && return nothing
        args, kwargs = parts
        length(args) == 1 && length(kwargs) == 1 || return nothing
        drop = get(kwargs, :dims, nothing)
        drop === 1 || drop === 2 || return nothing
        ex = only(args)
    end
    Meta.isexpr(ex, :call) && resolve(ex.args[1]) === Base.sum || return nothing
    parts = _cell_call_parts(ex)
    parts === nothing && return nothing
    args, kwargs = parts
    length(args) == 1 && length(kwargs) == 1 || return nothing
    axis = get(kwargs, :dims, nothing)
    axis === 1 || axis === 2 || return nothing
    if drop !== nothing
        drop === axis || return nothing
        flatten = axis == 1 ? _drop_first_dim : _drop_second_dim
    end
    (; operand = only(args), axis, flatten)
end

# A recipe that sums an elementwise product over its second dimension:
# `sum(P; dims=2)` as written, or under `vec` or `dropdims(…; dims=2)`. `P` is
# the product itself (`a` and `b` are its input positions, `value` is 0) or one
# input that holds it (`value`). Callees are matched as resolved, including
# renamed ports of composed kernels. No method, size or level is sampled.
function _lane_row_sum_reader(r::Recipe)
    length(r.inputs) in (1, 2) && length(r.outputs) == 1 || return nothing
    native = _cell_native(r)
    native === nothing && return nothing
    ex, params, mod = native
    position = _lane_source_arguments(params, eachindex(params))
    ctx = _LaneSourceContext(mod, position)
    read = _lane_sum(name -> _lane_binding(ctx, name), ex)
    read !== nothing && read.axis == 2 || return nothing
    summed, flatten = read.operand, read.flatten
    value = summed isa Symbol ? get(position, summed, nothing) : nothing
    value === nothing || return length(r.inputs) == 1 ? (; a = 0, b = 0, value, flatten) : nothing
    sides = _lane_product_operands(ctx, position, summed)
    sides === nothing && return nothing
    (; sides.a, sides.b, value = 0, flatten)
end

# `rows = W[index, :]` whose only use is an elementwise product with one other
# array, whose only use is a sum over the second dimension, becomes one recipe
# that reads `W` row by row. The product may stand inside the sum or on a line
# of its own: what is asked is that each intermediate has this one reader and
# can go with its producer.
#
# With `cells`, a sum that a plate cell reads, directly or through other
# values, keeps its statements (`_cell_read_values`): a cell computes such a
# value at its own rows from the authored statements' row forms
# (`_cell_pushdowns`, cell_windows.jl), which the fused recipe does not have,
# so it would compute the whole sum instead, and a strict cell would refuse
# it. A native program's plan (`_native_lowering_plan`) fuses with `cells`.
#
# With `shared`, gathered rows that something else also reads, a requested
# value or an input check included, still let the sum read `W` row by row:
# the gather stays for those readers. Rows with a declared type do not, since
# their conversion may change what the sum reads. A source emitter's plan
# (`_gathered_sum_plan`) fuses with `shared`.
function _lane_fuse_gathered_sums(p::Plan; cells::Bool = false, shared::Bool = false)
    recipes = p.recipes
    # Most plans gather no rows: they are returned before any recipe's source
    # is read.
    any(r -> Meta.isexpr(r.source, :ref, 3), recipes) || return p
    cid(v) = canon_id(p.graph, v.id)
    held = cells ? _cell_read_values(p) : Set{ValueId}()
    readers = nothing
    # The index of the recipe that produces `v`, if `v` can go with it:
    # removing it must not remove a declared conversion, a requested value,
    # an input check or a use outside its one reader.
    function removable(v)
        valtype(v) === Any || return nothing
        id = cid(v)
        producer = get(p.producer, id, nothing)
        producer === nothing && return nothing
        any(w -> cid(w) == id, p.want) && return nothing
        any(c -> any(a -> a isa Value && cid(a) == id, c.args), p.checks) && return nothing
        readers === nothing && (readers = _recipe_readers(p.graph, recipes))
        length(readers[id]) == 1 || return nothing
        findfirst(r -> r === producer, recipes)
    end
    # The index of the recipe that produces `v`, which stays for its other
    # readers, if `shared` lets the sum read past it.
    function kept(v)
        shared && valtype(v) === Any || return nothing
        producer = get(p.producer, cid(v), nothing)
        producer === nothing ? nothing : findfirst(r -> r === producer, recipes)
    end
    replacements = Dict{Int,Recipe}()
    # The gathers that stay, by recipe index, and the values they produce.
    stays = Dict{Int,ValueId}()
    dropped = Set{Int}()
    for (at, reader) in enumerate(recipes)
        reader.effectful && continue
        read = _lane_row_sum_reader(reader)
        read === nothing && continue
        cid(only(reader.outputs)) in held && continue
        between = Int[]
        operands = if read.value == 0
            (reader.inputs[read.a], reader.inputs[read.b])
        else
            j = removable(reader.inputs[read.value])
            j === nothing && continue
            sides = _lane_product_reader(recipes[j])
            sides === nothing && continue
            push!(between, j)
            (recipes[j].inputs[sides.a], recipes[j].inputs[sides.b])
        end
        # Of two gathered operands one that can go is read row by row, else
        # the later one.
        found = nothing
        for (rows, other, first) in ((operands[1], operands[2], true), (operands[2], operands[1], false))
            g = removable(rows)
            goes = g !== nothing
            goes || (g = kept(rows))
            g === nothing && continue
            gather = recipes[g]
            Meta.isexpr(gather.source, :ref, 3) || continue
            form = _readonly_slice_form(gather)
            form === nothing && continue
            rowindex, tail = form.parts
            rowindex isa Int && tail isa Colon || continue
            # The gather moves to the reader's place: nothing from there to
            # here may have an effect (a stateless plan holds no such recipe).
            g < at && !any(k -> recipes[k].effectful, g:at) || continue
            (found === nothing || (goes, g) > (found.goes, found.g)) &&
                (found = (; g, goes, rows, other, first, form, rowindex))
        end
        found === nothing && continue
        gather = recipes[found.g]
        inputs = (found.other, gather.inputs[found.form.array], gather.inputs[found.rowindex])
        op = _GatheredRowSum{found.first,read.flatten}()
        cost = reader.cost
        for j in between
            cost += recipes[j].cost
        end
        if found.goes
            cost += gather.cost
            push!(dropped, found.g)
        else
            stays[found.g] = cid(found.rows)
        end
        replacements[at] = Recipe(reader.id, inputs, reader.outputs, op, cost, nothing, false)
        union!(dropped, between)
    end
    isempty(replacements) && return p
    fused = Recipe[get(replacements, i, r) for (i, r) in enumerate(recipes) if !(i in dropped)]
    # A gather that stayed for readers the rewrite has since replaced (two
    # sums of the same rows) goes too, unless it is requested or checked.
    for (g, id) in stays
        any(w -> cid(w) == id, p.want) && continue
        any(c -> any(a -> a isa Value && cid(a) == id, c.args), p.checks) && continue
        any(r -> any(v -> cid(v) == id, r.inputs), fused) && continue
        filter!(r -> r !== recipes[g], fused)
    end
    _with_checks(_partial_subplan(p, p.have, p.want, fused), p.checks)
end

# The plan a target lowers its gathered row sums from: every plan of a native
# program (`_native_lowering_plan`), and every plan `jax_source` translates
# into device code (`_jax_plan!`) and `cpp_source` into C++
# (`_cpp_plan_body!`). The plans that partition analyses read, and a
# bound-statistics region's arms (`_LSRegion`), which `js_source` emits, keep
# the authored statements.
#
# A source emitter's sum reads the table past gathered rows another reader
# keeps (`shared`): `jax_source`'s grouped translation then still replaces
# the sum's share of the gather's reverse scatter, as it did when it matched
# the source itself (a source region that also returns the rows). A native
# program fuses only rows the sum alone reads, which it then never copies
# (`_native_lowering_plan`).
_gathered_sum_plan(p::Plan; shared::Bool = true) =
    _lane_fuse_gathered_sums(p; cells = true, shared)

# The values a plate cell of `p` reads, and every value they are computed
# from; empty for a plan without a cell.
function _cell_read_values(p::Plan)
    held = Set{ValueId}()
    stack = ValueId[canon_id(p.graph, v.id) for r in p.recipes
                    if r.op isa _AuthoredPlateCellLike for v in r.inputs]
    while !isempty(stack)
        id = pop!(stack)
        id in held && continue
        push!(held, id)
        producer = get(p.producer, id, nothing)
        producer === nothing && continue
        for v in producer.inputs
            push!(stack, canon_id(p.graph, v.id))
        end
    end
    held
end
