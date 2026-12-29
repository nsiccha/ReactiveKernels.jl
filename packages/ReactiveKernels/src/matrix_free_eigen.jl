# Check the actual product in the original coordinates on both targets.
# Neither the solver's iteration count nor its internal residual suffices.
@traceable function _checked_eigenvalue(value, u, Au, rtol)
    scale = norm(Au)
    residual = norm(Au - value .* u)
    ok = isfinite(value) & (value > 0) & isfinite(rtol) & (rtol >= 0) &
         isfinite(scale) & (scale > 0) & (residual / scale <= rtol)
    (ifelse(ok, value, convert(typeof(value), NaN)), ok)
end

struct _NonfiniteEigenProduct <: Exception end

# Passing a Function through eigsolve's keyword wrapper loses specialization
# on Julia 1.10. Give Lanczos a concrete operator with its own scale.
struct _ScaledEigenProduct{F,T}
    product::F
    scale::T
end

function (op::_ScaledEigenProduct{F,T})(x) where {F,T}
    # KrylovKit can overwrite the result even if the product returned x
    # itself or a view of another input. Scale into fresh storage.
    y = Vector{T}(undef, length(x))
    y .= op.product(x) ./ op.scale
    all(isfinite, y) || throw(_NonfiniteEigenProduct())
    y
end

"""
    rk_try_largest_eigenvalue(apply, start, rtol, args...) -> (estimate, ok)

Estimate the largest eigenvalue of a symmetric positive operator. Write
`apply(x, args...)` as a pure matrix-vector product returning a vector of
the same length and element type as `start` (Float32 or Float64). Supply a
nonzero starting vector with a component in the leading eigenspace.

For a candidate `(λ, u)`, require `norm(apply(u, args...) - λ*u) / norm(apply(u, args...)) ≤ rtol`.
A zero or nonfinite start or product, an invalid tolerance, a nonpositive or
nonfinite estimate, or a failed check gives `(NaN, false)`. A small residual
can also belong to a smaller eigenvalue if the start misses a direction.

Julia uses KrylovKit's Lanczos solver. For `jax_source`, give a translatable
product (for example an `@traceable` function). JAX uses its LOBPCG solver.
Both have bounded workspaces and iteration budgets. No derivative is provided.
"""
function rk_try_largest_eigenvalue(apply::F, start::AbstractVector{T}, rtol::Real,
                                   args::Vararg{Any,N}) where {F,T<:Union{Float32,Float64},N}
    failure = (T(NaN), false)
    peak = maximum(abs, start; init = zero(T))
    isfinite(peak) && peak > 0 && isfinite(rtol) && rtol >= 0 || return failure
    x = normalize(start ./ peak)
    function product(v)
        y = apply(v, args...)
        y isa AbstractVector{T} || throw(ArgumentError("expected a vector product with element type $T"))
        length(y) == length(v) ||
            throw(DimensionMismatch("expected a vector product of length $(length(v))"))
        y
    end
    scale = norm(product(x))
    isfinite(scale) && scale > 0 || return failure

    # The initial product norm is a lower bound on the top value,
    # so half the requested tolerance is a conservative absolute target here.
    scaled = _ScaledEigenProduct(product, scale)
    largest = KrylovKit.EigSorter(real; rev = true)
    alg = KrylovKit.Lanczos(krylovdim = 16, maxiter = 10, tol = T(rtol / 2), verbosity = 0)
    values, vectors, _ = try
        KrylovKit.eigsolve(scaled, x, 1, largest, alg)
    catch err
        err isa _NonfiniteEigenProduct || rethrow()
        return failure
    end
    u = first(vectors)
    _checked_eigenvalue(first(values) * scale, u, product(u), rtol)
end
