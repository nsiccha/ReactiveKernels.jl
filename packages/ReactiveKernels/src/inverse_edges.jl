# Automatic inverse edges for `@kernel`-authored graphs.
#
# A hand-written bidirectional pair (`log_scale = log(scale)` next to
# `scale = exp(log_scale)`) is boilerplate: the reverse direction is already
# determined by the forward call. After `_kernel_expand` emits the authored
# recipes, `_kernel_synthesize_inverse_edges!` provisions the missing reverse
# edges so the planner can traverse them in either direction:
#
# * a single-input, single-output recipe whose operation has an
#   `InverseFunctions.inverse` gains the reversed recipe (`x = exp(y)` for
#   `y = log(x)`). Operations without an inverse (anything whose `inverse`
#   is `NoInverse`, or whose `inverse` throws) gain nothing; and
# * a tuple/`NamedTuple` pack recipe (`params = (; x, y)`) gains one unpack
#   recipe per field that is a bare port (`x = params.x`), so a packed value
#   supplied as HAVE unpacks to its fields on demand.
#
# The two identities around a guarded call's boundary gain nothing (see
# `_kernel_synthesize_recipe_edges!`).
#
# Synthesis is authoring-time only: graphs built by hand through `Graph()` /
# `add!` keep exactly the recipes they are given. A reverse edge is added only
# when no equivalent recipe (same canonical input, same canonical output,
# identical authored function) already exists, so hand-written pairs are unchanged.
# The pass runs once over a snapshot — a synthesized edge's own reverse is the
# original recipe, so no fixpoint iteration is needed.

"""
    _kernel_synthesize_inverse_edges!(graph) -> Graph

Provision automatic reverse edges for every eligible authored recipe in
`graph` (see the file header). Runs once per `@kernel` construction, after
all authored recipes (including nested-spec splices) are in place.
"""
function _kernel_synthesize_inverse_edges!(graph::Graph)
    snapshot = copy(graph.recipes)
    for recipe in snapshot
        _kernel_synthesize_recipe_edges!(graph, recipe)
    end
    graph
end

function _kernel_synthesize_recipe_edges!(graph::Graph, recipe::Recipe)
    recipe.effectful && return nothing
    # A guarded call's two boundary identities (`_call_boundary_key`) keep the
    # call's result apart from the caller's value so that its argument check
    # stays live. Their reverses would make the child's result from the
    # boundary and the boundary from the caller's value. No plan needs them:
    # the check reads the call's arguments, so the call's value cannot produce
    # them (such a plan was refused as cyclic), and otherwise each reverse only
    # closes a cycle of cost 0 through the boundary. The planner's cost bound
    # cannot cut a cycle that costs nothing before the selection is complete,
    # and its first, greedy incumbent fails on one, so each such call on the
    # way to one want multiplied the search about five times: 220 s for a
    # gradient kernel over nine scalar priors, against 1 s without these edges
    # and with the same plan (snag cpp-entry-emit-t-818b3d71).
    _kernel_call_boundary(recipe) && return nothing
    _kernel_synthesize_pack_edges!(graph, recipe) && return nothing
    length(recipe.inputs) == 1 || return nothing
    length(recipe.outputs) == 1 || return nothing
    forward_input = only(recipe.inputs)
    forward_output = only(recipe.outputs)
    canon_id(graph, forward_input.id) == canon_id(graph, forward_output.id) &&
        return nothing
    identity = _kernel_operation_identity(recipe)
    # Compiler-owned operations have no `inverse` method, so asking would only
    # compile InverseFunctions' fallback for each new operation type.
    identity isa Union{_KernelSourceOp,_AuthoredPlateOp,_AuthoredScanOp} &&
        return nothing
    reversed_op = try
        inverse(identity)
    catch
        return nothing
    end
    reversed_op isa NoInverse && return nothing
    in_id = canon_id(graph, forward_output.id)
    out_id = canon_id(graph, forward_input.id)
    _kernel_has_equivalent_recipe(graph, in_id, out_id, reversed_op) &&
        return nothing
    _add_recipe!(graph, (forward_output,), (forward_input,), reversed_op,
         recipe.cost, nothing, false,
         _kernel_inverse_source(reversed_op, forward_output.name))
    nothing
end

Base.@nospecializeinfer function _kernel_has_equivalent_recipe(
        graph::Graph, input_id::ValueId, output_id::ValueId, @nospecialize(op))
    for candidate in graph.recipes
        length(candidate.inputs) == 1 || continue
        canon_id(graph, only(candidate.inputs).id) == input_id || continue
        any(o -> canon_id(graph, o.id) == output_id, candidate.outputs) ||
            continue
        _kernel_operation_identity(candidate) === op && return true
    end
    false
end

function _kernel_inverse_source(op, input_name::Symbol)
    op isa Function || return _NO_KERNEL_SOURCE
    name = try
        _nameof(op)
    catch
        return _NO_KERNEL_SOURCE
    end
    (name isa Symbol && !startswith(string(name), "#")) ||
        return _NO_KERNEL_SOURCE
    mod = try
        _parentmodule(op)
    catch
        return _NO_KERNEL_SOURCE
    end
    mod isa Module || return _NO_KERNEL_SOURCE
    # Fabricate a readable source only when the name resolves back to the
    # identical object; anything else renders through the generic op path.
    resolved = try
        isdefined(mod, name) && getfield(mod, name) === op
    catch
        false
    end
    resolved || return _NO_KERNEL_SOURCE
    Expr(:call, GlobalRef(mod, name), input_name)
end

# --- tuple pack/unpack -------------------------------------------------------
#
# A pack recipe lowers to an opaque fused closure, so unpack edges come from
# the authored pack shape in `recipe.source`, not from the operation. Each
# field whose entry is exactly a bare port gains one accessor recipe;
# computed entries occupy their position but unpack to no port, and a splat
# makes every later positional index unknowable so positional unpack stops
# there. Named fields are unaffected by splats.
#
# The accessors carry their field/index as a TYPE parameter, not a value.
# A value-held selector such as `Base.Fix2(getproperty, :x)` widens
# `getproperty(::NamedTuple, ::Symbol)` to the union of all field types
# under inference, which breaks `@inferred` callers of from-parameters
# queries; the parametric form infers exactly like the `params.x` syntax.

"""
    _PackField{Field}

Unpack accessor for one `NamedTuple` field: `_PackField{:x}()(params)`
is `getproperty(params, :x)`, inferring exactly like the literal syntax.
"""
struct _PackField{Field} end

(accessor::_PackField{Field})(packed) where {Field} = getproperty(packed, Field)

"""
    _PackIndex{Index}

Unpack accessor for one positional tuple element: `_PackIndex{1}()(t)`
is `getindex(t, 1)`, inferring exactly like the literal syntax.
"""
struct _PackIndex{Index} end

(accessor::_PackIndex{Index})(packed) where {Index} = getindex(packed, Index)

function _kernel_named_pack_entry(arg)
    arg isa Symbol && return (arg, arg)
    arg isa Expr && (arg.head === :(=) || arg.head === :kw) &&
        length(arg.args) == 2 && arg.args[1] isa Symbol &&
        arg.args[2] isa Symbol || return nothing
    (arg.args[1], arg.args[2])
end

function _kernel_pack_fields(source)
    source isa Expr && source.head === :tuple || return nothing
    positioned = Any[]
    parameters = Any[]
    for arg in source.args
        if arg isa Expr && arg.head === :parameters
            append!(parameters, arg.args)
        else
            push!(positioned, arg)
        end
    end
    fields = Tuple{Symbol,Any,Symbol}[]
    for arg in parameters
        entry = _kernel_named_pack_entry(arg)
        entry === nothing || push!(fields, (:named, entry...))
    end
    mixed = !isempty(parameters)
    for (index, arg) in enumerate(positioned)
        if arg isa Symbol
            # A mixed positional/named shape is conservatively named-only:
            # the named part is sound regardless of the positional layout.
            mixed && continue
            push!(fields, (:positional, index, arg))
        elseif arg isa Expr && (arg.head === :(=) || arg.head === :kw) &&
               length(arg.args) == 2 && arg.args[1] isa Symbol
            entry = _kernel_named_pack_entry(arg)
            entry === nothing || push!(fields, (:named, entry...))
        elseif arg isa Expr && arg.head === :(...)
            break
        end
    end
    fields
end

function _kernel_synthesize_pack_edges!(graph::Graph, recipe::Recipe)
    length(recipe.outputs) == 1 || return false
    fields = _kernel_pack_fields(recipe.source)
    fields === nothing && return false
    packed = only(recipe.outputs)
    packed_id = canon_id(graph, packed.id)
    # The source reads its inputs by their authored names, which a composed
    # child's scoped values no longer carry (`_recipe_source_names`).
    by_name = Dict{Symbol,Value}(zip(_recipe_source_names(recipe), recipe.inputs))
    for (kind, key, port) in fields
        target = get(by_name, port, nothing)
        target === nothing && continue
        canon_id(graph, target.id) == packed_id && continue
        op = kind === :named ? _PackField{key}() : _PackIndex{key}()
        _kernel_has_equivalent_recipe(
            graph, packed_id, canon_id(graph, target.id), op) && continue
        source = kind === :named ? Expr(:., packed.name, QuoteNode(key)) :
                 Expr(:ref, packed.name, key)
        _add_recipe!(graph, (packed,), (target,), op, recipe.cost,
             nothing, false, source)
    end
    true
end

# --- display -----------------------------------------------------------------

_opname(f::Base.Fix1) = "Fix1($(_opname(f.f)), $(repr(f.x)))"
_opname(f::Base.Fix2) = "Fix2($(_opname(f.f)), $(repr(f.x)))"
_opname(::_PackField{Field}) where {Field} = "field(:$Field)"
_opname(::_PackIndex{Index}) where {Index} = "index($Index)"

_unpack_access_suffix(::_PackField{Field}) where {Field} = ".$Field"
_unpack_access_suffix(::_PackIndex{Index}) where {Index} = "[$Index]"
_unpack_access_suffix(::Any) = nothing

function _readable_callee(f::Union{Base.Fix1,Base.Fix2})
    tag = f isa Base.Fix1 ? :Fix1 : :Fix2
    Expr(:call, GlobalRef(Base, tag), _readable_callee(f.f), f.x)
end
