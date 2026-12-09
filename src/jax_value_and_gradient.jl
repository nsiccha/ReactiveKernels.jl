# A call of an `ad_value_and_gradient_kernel` callable in a body that
# `jax_source` translates: `jax.value_and_grad` of a nested function of the
# active value, whose body is the sub-kernel's translated plan. The other
# arguments are the caller's values, which the nested function reads from its
# enclosing scope, so JAX holds them constant, as `enzyme_const` does in C++.
# RK writes no derivative: JAX's own reverse mode differentiates the
# sub-kernel's translation. The native backend is not translated.
#
# A call in authored source reaches it with the argument expressions; a
# recipe whose operation is the callable (`vg = g(q, data)` in a body) with
# the translated inputs.
function _jax_value_and_gradient(ctx::_JaxContext, g::ADValueAndGradientKernel, positional, kwargs)
    isempty(kwargs) || _jax_error("an ad_value_and_gradient_kernel takes its kernel's inputs ",
                                  "positionally", _jax_where(ctx))
    _jax_value_and_gradient(ctx, g, _jax_positional_values(ctx, positional))
end
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::ADValueAndGradientKernel, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_value_and_gradient(ctx, op, collect(_PyVal, inputs)))

# The sub-kernel `g` differentiates, prepared once per module.
_jax_ad_kernel(helper_names, g::ADValueAndGradientKernel) =
    get!(() -> prepare(extract(g.spec; want = g.want)), helper_names,
         (:value_and_gradient_kernel, objectid(g.spec), g.want))

function _jax_value_and_gradient(ctx::_JaxContext, g::ADValueAndGradientKernel, args::Vector{_PyVal})
    kernel = _jax_ad_kernel(ctx.mod.helper_names, g)
    _jax_value_and_gradient(ctx, g, kernel, kernel.plan, args)
end
# `jax.value_and_grad` of `plan` (the sub-kernel's, or the rest of it after
# `prepare_data` computed its data-only recipes, `_JaxADCall`) over `args`,
# its HAVE values; `owner` names the function its translation defines.
function _jax_value_and_gradient(ctx::_JaxContext, g::ADValueAndGradientKernel, owner, plan::Plan,
                                 args::Vector{_PyVal})
    ctx.host === nothing || _jax_error("an ad_value_and_gradient_kernel has no host ",
                                       "(prepare_data) translation", _jax_where(ctx))
    active, want = g.active, g.want
    names = [v.name for v in plan.have]
    length(args) == length(names) || _jax_error("ad_value_and_gradient_kernel(…; want = :", want,
        ") takes the kernel's ", length(names), " inputs (", join(names, ", "), "); got ",
        length(args), _jax_where(ctx))
    index = findfirst(==(active), names)
    point = args[index]
    T = point.T
    float = S -> S === Float64 || S === Float32
    !point.static && T isa Type && (float(T) || T <: AbstractVector && float(eltype(T))) ||
        _jax_error("the active argument `", active, "` is a `", T, "`; ad_value_and_gradient_kernel ",
                   "differentiates a Float64 or Float32 scalar or vector", _jax_where(ctx))
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    name = _jax_fresh(ctx, :value_and_gradient)
    param = _jax_identifier(inner.used, active)
    inputs = copy(args)
    inputs[index] = _PyVal(param, T, false, point.extent, point.limit, point.padded,
                           point.origin, point.field_extents)
    saved = copy(ctx.locals)
    ctx.scope = inner
    v = try
        _jax_plan_call(ctx, owner, plan, inputs,
                       length(plan.want) == 1 ? only(plan.want).name : :kernel)
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    v.T isa Type && float(v.T) || _jax_error("ad_value_and_gradient_kernel needs a Float64 or Float32 ",
                                             "scalar WANT; `", want, "` is a `", v.T, "`", _jax_where(ctx))
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * param * "):")
    append!(outer.lines, inner.lines)
    push!(outer.lines, "    "^inner.indent * "return " * v.code)
    union!(outer.used, inner.used)
    gradient_T = T <: AbstractVector ? Vector{eltype(T)} : T
    _jax_bind!(ctx, :value_and_gradient, _PyVal("jax.value_and_grad(" * name * ")(" * point.code * ")",
        Tuple{v.T,gradient_T}, false, "", "", 0, nothing, ("", point.extent)))
end

# --- a call's data-only sub-kernel recipes -----------------------------------
#
# A call `g(x, data)` whose constant arguments read data: `prepare_data`
# computes the sub-kernel's recipes that read those arguments alone (a range
# a data record sizes, `1:prod(d.modes)`), once per dataset, as it computes the
# program's own data-only recipes, and the call differentiates the rest of the
# sub-kernel, which reads their values as constant arguments. The active
# argument reaches none of them, so they take no tangent: inside or outside
# `jax.value_and_grad`, JAX holds them constant. A recipe that reads no
# argument (a literal) stays in the sub-kernel, where JAX folds it.
#
# Only a call of the module's own plans is split, as only a top-level plate's
# cell recipes are (`_jax_cell_split`), not one in a plate's cell, a scan step
# or a branch arm, nor a call in authored source (`g(x, data)` inside a
# `@traceable` helper).

# The sub-kernel recipes `prepare_data` computes: `plan` (HAVE the call's data
# arguments they read, WANT the values the rest of the sub-kernel reads).
struct _JaxADPrefix
    plan::Plan
end
# The call of the rest of the sub-kernel: `plan` (HAVE the active input and
# the other sub-kernel inputs the rest reads, then the values `prepare_data`
# computed for it), differentiated with respect to `g`'s active input.
struct _JaxADCall
    g::ADValueAndGradientKernel
    plan::Plan
end

# The id of the `prepare_data` recipe of call `call`'s data-only values: apart
# from every graph recipe's id, a plate cell prefix's and a lane partition's.
const _JAX_AD_PREFIX_BASE = -(Int(1) << 42)
_jax_ad_prefix_id(call::Int) = _JAX_AD_PREFIX_BASE - call

# Call recipe `r` split so that `prepare_data` computes the sub-kernel's
# recipes that read the call's data arguments (those whose canonical id in `g`
# is in `dependent`): `(; prefix, call)`, the `prepare_data` recipe of their
# values and the call reading them as inputs, or `nothing` when no recipe of
# the sub-kernel reads a data argument.
function _jax_ad_split(g::Graph, r::Recipe, dependent::Set{ValueId}, helper_names)
    op = r.op
    body = _jax_ad_kernel(helper_names, op).plan
    length(body.have) == length(r.inputs) || return nothing
    cg = body.graph
    active = findfirst(v -> v.name === op.active, body.have)
    active === nothing && return nothing
    data = Bool[i != active && canon_id(g, r.inputs[i].id) in dependent for i in eachindex(r.inputs)]
    any(data) || return nothing
    bound = Set{ValueId}(canon_id(cg, body.have[i].id) for i in eachindex(data) if data[i])
    pre, _, _ = _partial_split(body, bound)
    # The recipes that read a data argument, directly or through each other.
    reach = copy(bound)
    targets = Recipe[]
    for x in pre
        any(v -> canon_id(cg, v.id) in reach, x.inputs) || continue
        push!(targets, x)
        foreach(o -> push!(reach, canon_id(cg, o.id)), x.outputs)
    end
    isempty(targets) && return nothing
    target_ids = Set{Int}(x.id for x in targets)
    # The targets and the literals they read.
    selected = copy(target_ids)
    needed = Set{ValueId}(canon_id(cg, v.id) for x in targets for v in x.inputs)
    for x in Iterators.reverse(pre)
        x.id in selected && continue
        any(o -> canon_id(cg, o.id) in needed, x.outputs) || continue
        push!(selected, x.id)
        foreach(v -> push!(needed, canon_id(cg, v.id)), x.inputs)
    end
    computed = Recipe[x for x in pre if x.id in selected]
    # The rest of the sub-kernel, without the recipes only the targets read.
    need = Set{ValueId}(canon_id(cg, v.id) for v in body.want)
    rest = Recipe[]
    for x in Iterators.reverse(body.recipes)
        x.id in target_ids && continue
        any(o -> canon_id(cg, o.id) in need, x.outputs) || continue
        push!(rest, x)
        foreach(v -> push!(need, canon_id(cg, v.id)), x.inputs)
    end
    reverse!(rest)
    # The targets' values the rest reads, in order of first use.
    produced = Set{ValueId}(canon_id(cg, o.id) for x in targets for o in x.outputs)
    frontier = Value[]
    seen = Set{ValueId}()
    for v in Iterators.flatten(((v for x in rest for v in x.inputs), body.want))
        cid = canon_id(cg, v.id)
        cid in produced && !(cid in seen) || continue
        push!(seen, cid)
        push!(frontier, get(cg.values, cid, v))
    end
    isempty(frontier) && return nothing
    read = Set{ValueId}(canon_id(cg, v.id) for x in computed for v in x.inputs)
    inputs = Int[i for i in eachindex(data) if data[i] && canon_id(cg, body.have[i].id) in read]
    values = Value[Value(v.name, Any) for v in frontier]
    prefix = Recipe(_jax_ad_prefix_id(r.id), Tuple(r.inputs[i] for i in inputs), Tuple(values),
                    _JaxADPrefix(_partial_subplan(body, Value[body.have[i] for i in inputs],
                                                  frontier, computed)),
                    0.0, nothing, false)
    # The rest takes the active input and the other inputs it still reads, so
    # a data record whose every read `prepare_data` computed stays there.
    kept = Int[i for i in eachindex(body.have) if i == active || canon_id(cg, body.have[i].id) in need]
    call = Recipe(r.id, (Tuple(r.inputs[i] for i in kept)..., values...), r.outputs,
                  _JaxADCall(op, _partial_subplan(body, Value[body.have[kept]; frontier], body.want, rest)),
                  r.cost, r.cse_key, r.effectful, r.source)
    (; prefix, call)
end

# `prepare_data`: the call's data-only values, from a host function of the
# sub-kernel's recipes that compute them.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_JaxADPrefix, inputs)
    ctx.host === nothing && _jax_error("a value-and-gradient call's data-only recipes outside ",
                                       "`prepare_data`", _jax_where(ctx))
    _jax_split_outputs(ctx, recipe, _jax_plan_call(ctx, op, op.plan, collect(_PyVal, inputs),
                                                   :value_and_gradient_data))
end
# The functions: `jax.value_and_grad` of the rest of the sub-kernel.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_JaxADCall, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_value_and_gradient(ctx, op.g, op, op.plan,
                                                            collect(_PyVal, inputs)))
