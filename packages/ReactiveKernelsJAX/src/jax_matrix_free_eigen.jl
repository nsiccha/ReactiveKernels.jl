# LOBPCG calls its operator on a block of columns. Keep the extra operands
# in the surrounding scope so they remain ordinary traced values.
function _jax_function_call(ctx::_JaxContext, ::typeof(ReactiveKernels.rk_try_largest_eigenvalue),
                            args::Vector{_PyVal})
    ctx.host === nothing ||
        _jax_error("rk_try_largest_eigenvalue needs device execution", _jax_where(ctx))
    length(args) >= 3 || _jax_error("rk_try_largest_eigenvalue needs apply, start and rtol", _jax_where(ctx))
    op, start, rtol = args[1:3]
    rtol.T isa Type && rtol.T <: Real ||
        _jax_error("rk_try_largest_eigenvalue needs a real tolerance", _jax_where(ctx))
    start.T isa Type && start.T <: AbstractVector{<:Union{Float32,Float64}} && isempty(start.extent) ||
        _jax_error("rk_try_largest_eigenvalue needs a floating-point vector of one length", _jax_where(ctx))
    T = eltype(start.T)
    inner = _JaxScope(ctx.scope)
    inner.indent = ctx.scope.indent + 1
    x = _jax_identifier(inner.used, :x)
    y = _jax_in_callback(ctx, inner) do
        _jax_call(ctx, _jax_function_of(op), [_PyVal(x, Vector{T}); args[4:end]])
    end
    y.T isa Type && y.T <: AbstractVector{T} && isempty(y.extent) ||
        _jax_error("rk_try_largest_eigenvalue expected a vector product with element type ", T,
                   ", got ", y.T, _jax_where(ctx))
    action = _jax_element_callable!(ctx, inner, :product, [x], y.code)
    magnitude = _jax_helper!(ctx, "_rk_vector_norm", _JAX_VECTOR_NORM)
    helper = _jax_helper!(ctx, "_rk_largest_eigenpair", _JAX_LARGEST_EIGENPAIR)
    value, u, Au = (_jax_fresh(ctx, name) for name in (:eigenvalue, :direction, :image))
    _jax_emit!(ctx, "$value, $u, $Au = $helper($action, $(start.code), $(rtol.code), $magnitude)")
    _jax_call(ctx, ReactiveKernels._checked_eigenvalue,
              [_PyVal(value, T), _PyVal(u, Vector{T}), _PyVal(Au, Vector{T}), rtol])
end

const _JAX_LARGEST_EIGENPAIR = """
def _rk_largest_eigenpair(apply, start, rtol, norm):
    from jax.experimental.sparse.linalg import lobpcg_standard
    n = start.shape[0]
    if n == 0:
        return jnp.asarray(jnp.nan, start.dtype), start, start
    peak = jnp.max(jnp.abs(start))
    valid = jnp.isfinite(peak) & (peak > 0) & jnp.isfinite(rtol) & (rtol >= 0)
    x = jnp.where(valid, start / peak, jnp.ones_like(start))
    x = x / norm(x)
    scale = norm(apply(x))
    valid = valid & jnp.isfinite(scale) & (scale > 0)

    # One requested vector needs at least six rows. Extend by the zero
    # operator and keep those rows out of both the callback and the check.
    padding = max(0, 6 - n)
    def product(v):
        y = apply(v[:n])
        if y.shape != (n,):
            raise ValueError("rk_try_largest_eigenvalue product has the wrong length")
        return jnp.pad(jnp.where(valid, y / scale, v[:n]), (0, padding))

    initial = jnp.pad(x, (0, padding))[:, None]
    # JAX tests against tol * 10 * rows * (norm(Au) + eigenvalue).
    tol = jnp.asarray(rtol / (40 * initial.shape[0]), dtype=start.dtype)
    values, vectors, _ = lobpcg_standard(jax.vmap(product, 1, 1), initial, m=100, tol=tol)
    u = vectors[:n, 0]
    u = u / norm(u)
    return jnp.where(valid, values[0] * scale, jnp.nan), u, apply(u)
"""
