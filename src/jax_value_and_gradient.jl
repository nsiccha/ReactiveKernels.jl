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

function _jax_value_and_gradient(ctx::_JaxContext, g::ADValueAndGradientKernel, args::Vector{_PyVal})
    ctx.host === nothing || _jax_error("an ad_value_and_gradient_kernel has no host ",
                                       "(prepare_data) translation", _jax_where(ctx))
    spec, active, want = g.spec, g.active, g.want
    kernel = get!(() -> prepare(extract(spec; want)), ctx.mod.helper_names,
                  (:value_and_gradient_kernel, objectid(spec), want))
    names = [v.name for v in kernel.plan.have]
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
        _jax_call_positional(ctx, kernel, inputs)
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
