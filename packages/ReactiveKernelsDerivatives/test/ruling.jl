# Calls of the rules that ReactiveKernels owns, over the number type `T`.

using ReactiveKernels
using ReactiveKernels: rk_log1pexp, rk_log1pexp_nonpositive, _rk_logrising as logrising, _vector_log
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, logbeta

const V = Vector{T}

@kernel softplus(q::V, y::V) = begin
    lp = rk_log1pexp(q[1] * y[1]) * q[2]
end
@kernel softplus_nonpositive(q::V, y::V) = begin
    lp = rk_log1pexp_nonpositive(-abs(q[1] * y[1])) * q[2]
end
@kernel rising(q::V, k::Int) = begin
    lp = logrising(q[1], k) * q[2]
end
# The author's `exp(x)` and `inv(q[1])` are steps of the rules in front of them too.
# A rule's steps carry no gradient, and these two have to.
@kernel rules_and_their_steps(q::V, y::V) = begin
    lp = begin
        x = -q[1] * q[2]
        a = rk_log1pexp_nonpositive(x) * y[1]
        a + y[2] * exp(x) + q[2] * inv(q[1])
    end
end
@kernel in_a_branch(q::V, k::Int) = begin
    lp = k > 0 ? rk_log1pexp(q[1]) * q[2] : 2 * rk_log1pexp(q[2])
end

# --- over all entries ----------------------------------------------------------------

@kernel softplus_of_all(q::V, y::V) = begin
    lp = sum(rk_log1pexp.(q .* y))
end
@kernel softplus_nonpositive_of_all(q::V, y::V) = begin
    eta = -abs.(q .* y)
    cells = rk_log1pexp_nonpositive.(eta)
    lp = sum(cells .* q)
end
@kernel by_function(q::V, y::V) = begin
    lp = sum(rk_log1pexp, q) + sum(y)
end
@kernel rising_of_all(q::V, k::AbstractVector{<:Integer}) = begin
    lp = sum(logrising.(q, k))
end
# One shape for all counts, and one count for all shapes.
@kernel one_shape(q::V, k::AbstractVector{<:Integer}) = begin
    lp = sum(logrising.(q[1], k)) + sum(logrising.(q, k[1]))
end
@kernel by_index(q::V, at::AbstractVector{<:Integer}) = begin
    lp = sum(rk_log1pexp.(q[at]))
end
