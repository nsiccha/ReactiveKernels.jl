# A call of a derivative kernel (`ad_derivative_kernels.jl`) in a body that
# `jax_source` translates: a JAX transformation of a nested function of the
# active values, whose body is the sub-kernel's translated plan. The other
# arguments are the caller's values, which the nested function reads from its
# enclosing scope, so JAX holds them constant, as `enzyme_const` does in C++.
# RK writes no derivative: JAX differentiates the sub-kernel's translation,
#
#   gradient      jax.value_and_grad(f, argnums=…)(x, …)
#   pushforward   jax.jvp(f, (x, …), (dx, …))
#   jacobian      jax.jacfwd(f, has_aux=True)(x)
#   pullback      jax.vjp(f, x, …), then its function of the cotangent
#
# and the native backend is not translated. A record of the active inputs is
# the Python tuple of its fields, which is what these transformations take and
# return for several arguments. They nest under `jax.vmap` as any JAX function.
#
# A call in authored source reaches it with the argument expressions; a
# recipe whose operation is the callable (`vg = g(q, data)` in a body) with
# the translated inputs.
function _jax_derivative(ctx::_JaxContext, g::ADDerivativeKernel, positional, kwargs)
    isempty(kwargs) || _jax_error("an ", _ad_kernel_constructor(g), " takes its kernel's inputs ",
                                  "positionally", _jax_where(ctx))
    _jax_derivative(ctx, g, _jax_positional_values(ctx, positional))
end
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::ADDerivativeKernel, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_derivative(ctx, op, collect(_PyVal, inputs)))

# The sub-kernel `g` differentiates, prepared once per module.
_jax_ad_kernel(helper_names, g::ADDerivativeKernel) =
    get!(() -> prepare(extract(g.spec; want = g.want)), helper_names,
         (:value_and_gradient_kernel, objectid(g.spec), g.want))

function _jax_derivative(ctx::_JaxContext, g::ADDerivativeKernel, args::Vector{_PyVal})
    kernel = _jax_ad_kernel(ctx.mod.helper_names, g)
    _jax_derivative(ctx, g, kernel, kernel.plan, args)
end
# The derivative of `plan` (the sub-kernel's, or the rest of it after
# `prepare_data` computed its data-only recipes, `_JaxADCall`) over `args`,
# its HAVE values and then the direction or cotangent of a member that takes
# one; `owner` names the function its translation defines.
function _jax_derivative(ctx::_JaxContext, g::ADDerivativeKernel, owner, plan::Plan,
                         args::Vector{_PyVal})
    ctx.host === nothing || _jax_error("an ", _ad_kernel_constructor(g), " has no host ",
                                       "(prepare_data) translation", _jax_where(ctx))
    names = [v.name for v in plan.have]
    operand = _ad_kernel_operand(g)
    length(args) == length(names) + (operand !== nothing) || _jax_error(_ad_kernel_constructor(g),
        "(…; want = :", g.want, ") takes the kernel's ", length(names), " inputs (",
        join(names, ", "), ")", operand === nothing ? "" : " and then " * operand, "; got ",
        length(args), _jax_where(ctx))
    active = _ad_kernel_active_names(g)
    indices = Int[findfirst(n -> n === name, names) for name in active]
    points = args[indices]
    for (name, point) in _zip(active, points)
        !point.static && _jax_float_tree(point.T) || _jax_error("the active argument `", name,
            "` is a `", point.T, "`; ", _ad_kernel_constructor(g), " differentiates a Float64 or ",
            "Float32 scalar or array, or a tuple of them", _jax_where(ctx))
    end
    _jax_derivative_call(ctx, g, owner, plan, args[eachindex(names)], indices, points,
                         operand === nothing ? nothing : last(args))
end

_jax_float(@nospecialize(T)) = T === Float64 || T === Float32
# A value JAX differentiates: floating-point leaves in arrays, tuples and records.
_jax_float_tree(@nospecialize(T)) = T isa Type && T !== Union{} && (_jax_float(T) ||
    _jax_is_array(T) && _jax_float(eltype(T)) ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && fieldcount(T) > 0 &&
        all(_jax_float_tree, fieldtypes(T)))
# The type of a derivative shaped like a value of type `T`: dense arrays.
_jax_dense_type(@nospecialize(T)) = _jax_float(T) ? T :
    T <: AbstractArray ? Array{eltype(T),ndims(T)} :
    T <: NamedTuple ? NamedTuple{fieldnames(T),Tuple{map(_jax_dense_type, fieldtypes(T))...}} :
    Tuple{map(_jax_dense_type, fieldtypes(T))...}

# Defines the nested function of the active values and returns its name and
# the value its body computes. `result(v)` is the expression it returns.
function _jax_active_function!(result, ctx::_JaxContext, g::ADDerivativeKernel, owner, plan::Plan,
                               args::Vector{_PyVal}, indices::Vector{Int})
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    name = _jax_fresh(ctx, _jax_derivative_name(g))
    params = String[]
    inputs = copy(args)
    for index in indices
        point = args[index]
        param = _jax_identifier(inner.used, plan.have[index].name)
        push!(params, param)
        inputs[index] = _PyVal(param, point.T, false, point.extent, point.limit, point.padded,
                               point.origin, point.field_extents)
    end
    saved = copy(ctx.locals)
    ctx.scope = inner
    v = try
        _jax_plan_call(ctx, owner, plan, inputs,
                       length(plan.want) == 1 ? only(plan.want).name : :kernel)
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    code = result(v)
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * join(params, ", ") * "):")
    append!(outer.lines, inner.lines)
    push!(outer.lines, "    "^inner.indent * "return " * code)
    union!(outer.used, inner.used)
    name, v
end
_jax_derivative_name(::ADDerivativeKernel{M}) where {M} = Symbol(:value_and_, M)

# A value shaped like `v`, such as its tangent.
_jax_shaped_like(v::_PyVal) =
    _PyVal("", _jax_dense_type(v.T), false, v.extent, v.limit, v.padded, nothing, v.field_extents)
# What a transformation returns for the active inputs: bare for one, for a
# tuple of them the record that the Python tuple of its fields is.
function _jax_active_shape(g::ADDerivativeKernel, points)
    fields = map(_jax_shaped_like, points)
    A = _ad_kernel_active(g)
    A isa Symbol ? only(fields) :
        _jax_record_value(fields, NamedTuple{A,Tuple{(v.T for v in fields)...}})
end
# The Python tuple `code` a transformation returned, whose fields are shaped
# like `fields`, bound to a name.
function _jax_bind_derivative!(ctx::_JaxContext, g::ADDerivativeKernel, code::String, fields...)
    r = _jax_record_value(fields, Tuple{(v.T for v in fields)...})
    _jax_bind!(ctx, _jax_derivative_name(g),
               _PyVal(code, r.T, false, r.extent, r.limit, r.padded, r.origin, r.field_extents))
end
_jax_check_want(ctx, g::ADDerivativeKernel, v::_PyVal, accepted::Bool, needed) =
    accepted || _jax_error(_ad_kernel_constructor(g), " needs ", needed, "; `", g.want, "` is a `",
                           v.T, "`", _jax_where(ctx))
_jax_codes(values) = join((v.code for v in values), ", ")

function _jax_derivative_call(ctx, g::ADDerivativeKernel{:gradient}, owner, plan, args, indices,
                              points, ::Nothing)
    name, v = _jax_active_function!(ctx, g, owner, plan, args, indices) do v
        _jax_check_want(ctx, g, v, v.T isa Type && _jax_float(v.T), "a Float64 or Float32 scalar WANT")
        v.code
    end
    positions = _ad_kernel_active(g) isa Symbol ? "" :
        ", argnums=" * _jax_tuple_code([_PyVal(string(k - 1), Int) for k in eachindex(points)])
    _jax_bind_derivative!(ctx, g,
        "jax.value_and_grad(" * name * positions * ")(" * _jax_codes(points) * ")",
        _jax_shaped_like(v), _jax_active_shape(g, points))
end

const _JAX_LIKE_VALUE = """
def _rk_like_value(value, tangent):
    # A tangent of `value`: its structure and shapes, in its dtypes.
    def leaf(v, t):
        t = jnp.asarray(t, dtype=jnp.result_type(v))
        if jnp.shape(t) != jnp.shape(v):
            raise ValueError(f"a tangent of shape {jnp.shape(t)} for a value of shape {jnp.shape(v)}")
        return t
    return jax.tree_util.tree_map(leaf, value, tangent)
"""
# `tangent` as a tangent of the value whose code is `code`. The structure is
# checked while translating (`_jax_same_structure`), the shapes while tracing.
_jax_like_value(ctx::_JaxContext, code::String, tangent::_PyVal) =
    _jax_helper!(ctx, "_rk_like_value", _JAX_LIKE_VALUE) * "(" * code * ", " * tangent.code * ")"
_jax_same_structure(@nospecialize(T), @nospecialize(S)) = S isa Type && S !== Union{} && (
    T <: Number ? S <: Real :
    T <: AbstractArray ? _jax_is_array(S) && ndims(S) == ndims(T) && eltype(S) <: Real :
    T <: NamedTuple ? S <: NamedTuple && fieldnames(S) == fieldnames(T) && _jax_same_fields(T, S) :
    S <: Tuple && isconcretetype(S) && _jax_same_fields(T, S))
_jax_same_fields(@nospecialize(T), @nospecialize(S)) = fieldcount(T) == fieldcount(S) &&
    all(k -> _jax_same_structure(fieldtype(T, k), fieldtype(S, k)), 1:fieldcount(T))
_jax_check_tangent(ctx, g::ADDerivativeKernel, value::_PyVal, tangent::_PyVal, what) =
    _jax_same_structure(value.T, _jax_argument_type(tangent)) || _jax_error("the ", what, " of an ",
        _ad_kernel_constructor(g), " has the structure of its value (`", value.T, "`); got a `",
        _jax_argument_type(tangent), "`", _jax_where(ctx))

# The direction of each active input, from a bare direction or from a record
# that names every input, in any order.
function _jax_directions(ctx, g::ADDerivativeKernel, points, direction::_PyVal)
    A = _ad_kernel_active(g)
    A isa Symbol && (_jax_check_tangent(ctx, g, only(points), direction, "direction");
                     return [direction])
    S = _jax_argument_type(direction)
    S isa Type && S <: NamedTuple && isconcretetype(S) && _symbol_set(fieldnames(S)) == _symbol_set(A) ||
        _jax_error("the direction of an ad_value_and_pushforward_kernel with active = ", A,
                   " is a record with the fields ", join(A, ", "), "; got a `", S, "`", _jax_where(ctx))
    direction = _jax_bind!(ctx, :direction, direction)
    map(_zip(A, points)) do (name, point)
        field = _jax_property(ctx, direction, name)
        _jax_check_tangent(ctx, g, point, field, "direction")
        field
    end
end

function _jax_derivative_call(ctx, g::ADDerivativeKernel{:pushforward}, owner, plan, args, indices,
                              points, direction::_PyVal)
    directions = _jax_directions(ctx, g, points, direction)
    name, v = _jax_active_function!(ctx, g, owner, plan, args, indices) do v
        _jax_check_want(ctx, g, v, _jax_float_tree(v.T), "a floating-point WANT")
        v.code
    end
    tangents = [_PyVal(_jax_like_value(ctx, x.code, d), x.T) for (x, d) in _zip(points, directions)]
    _jax_bind_derivative!(ctx, g, "jax.jvp(" * name * ", " * _jax_tuple_code(points) * ", " *
                          _jax_tuple_code(tangents) * ")", _jax_shaped_like(v), _jax_shaped_like(v))
end

const _JAX_VALUE_AND_JACOBIAN = """
def _rk_value_and_jacobian(function, x):
    # One row per entry of the value, in Julia's `vec` order.
    jacobian, value = jax.jacfwd(function, has_aux=True)(x)
    return value, jnp.reshape(jacobian, (value.size, x.size), order="F")
"""
function _jax_derivative_call(ctx, g::ADDerivativeKernel{:jacobian}, owner, plan, args, indices,
                              points, ::Nothing)
    point = only(points)
    point.T <: AbstractVector && isempty(point.extent) || _jax_error("ad_value_and_jacobian_kernel ",
        "differentiates in one vector with no padding; the active argument `", _ad_kernel_active(g),
        "` is a `", point.T, "`", isempty(point.extent) ? "" : " of a ragged row", _jax_where(ctx))
    name, v = _jax_active_function!(ctx, g, owner, plan, args, indices) do v
        _jax_check_want(ctx, g, v, v.T isa Type && _jax_is_array(v.T) && _jax_float(eltype(v.T)) &&
                        isempty(v.extent), "a floating-point array WANT with no padding")
        "(" * v.code * ", " * v.code * ")"
    end
    helper = _jax_helper!(ctx, "_rk_value_and_jacobian", _JAX_VALUE_AND_JACOBIAN)
    _jax_bind_derivative!(ctx, g, helper * "(" * name * ", " * point.code * ")",
                          _jax_shaped_like(v), _PyVal("", Matrix{eltype(v.T)}))
end

function _jax_derivative_call(ctx, g::ADDerivativeKernel{:pullback}, owner, plan, args, indices,
                              points, cotangent::_PyVal)
    name, v = _jax_active_function!(ctx, g, owner, plan, args, indices) do v
        _jax_check_want(ctx, g, v, _jax_float_tree(v.T), "a floating-point WANT")
        v.code
    end
    _jax_check_tangent(ctx, g, v, cotangent, "cotangent")
    value, pull = _jax_fresh(ctx, g.want), _jax_fresh(ctx, :pullback)
    _jax_emit!(ctx, value * ", " * pull * " = jax.vjp(" * name * ", " * _jax_codes(points) * ")")
    pulled = pull * "(" * _jax_like_value(ctx, value, cotangent) * ")"
    _ad_kernel_active(g) isa Symbol && (pulled *= "[0]")
    _jax_bind_derivative!(ctx, g, "(" * value * ", " * pulled * ")",
                          _jax_shaped_like(v), _jax_active_shape(g, points))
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
# computed for it), differentiated as `g` differentiates it. A direction or
# cotangent stays the call's last argument.
struct _JaxADCall
    g::ADDerivativeKernel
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
    count = length(body.have)
    trailing = r.inputs[count+1:end]
    length(trailing) == (_ad_kernel_operand(op) !== nothing) || return nothing
    cg = body.graph
    active = _ad_kernel_active_names(op)
    data = Bool[!(body.have[i].name in active) && canon_id(g, r.inputs[i].id) in dependent
                for i in 1:count]
    _any_of(identity, data) || return nothing
    bound = Set{ValueId}(canon_id(cg, body.have[i].id) for i in eachindex(data) if data[i])
    pre, _, _ = _partial_split(body, bound)
    # The recipes that read a data argument, directly or through each other.
    reach = copy(bound)
    targets = Recipe[]
    for x in pre
        _any_of(v -> canon_id(cg, v.id) in reach, x.inputs) || continue
        push!(targets, x)
        _each(o -> push!(reach, canon_id(cg, o.id)), x.outputs)
    end
    isempty(targets) && return nothing
    target_ids = Set{Int}(x.id for x in targets)
    # The targets and the literals they read.
    selected = copy(target_ids)
    needed = Set{ValueId}(canon_id(cg, v.id) for x in targets for v in x.inputs)
    for x in Iterators.reverse(pre)
        x.id in selected && continue
        _any_of(o -> canon_id(cg, o.id) in needed, x.outputs) || continue
        push!(selected, x.id)
        _each(v -> push!(needed, canon_id(cg, v.id)), x.inputs)
    end
    computed = Recipe[x for x in pre if x.id in selected]
    # The rest of the sub-kernel, without the recipes only the targets read.
    need = Set{ValueId}(canon_id(cg, v.id) for v in body.want)
    rest = Recipe[]
    for x in Iterators.reverse(body.recipes)
        x.id in target_ids && continue
        _any_of(o -> canon_id(cg, o.id) in need, x.outputs) || continue
        push!(rest, x)
        _each(v -> push!(need, canon_id(cg, v.id)), x.inputs)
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
    prefix = Recipe(_jax_ad_prefix_id(r.id), _tuple(r.inputs[i] for i in inputs), Tuple(values),
                    _JaxADPrefix(_partial_subplan(body, Value[body.have[i] for i in inputs],
                                                  frontier, computed)),
                    0.0, nothing, false)
    # The rest takes the active input and the other inputs it still reads, so
    # a data record whose every read `prepare_data` computed stays there.
    kept = Int[i for i in eachindex(body.have) if body.have[i].name in active ||
               canon_id(cg, body.have[i].id) in need]
    call = Recipe(r.id, (_tuple(r.inputs[i] for i in kept)..., values..., trailing...), r.outputs,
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
# The functions: the derivative of the rest of the sub-kernel.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_JaxADCall, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_derivative(ctx, op.g, op, op.plan, collect(_PyVal, inputs)))
