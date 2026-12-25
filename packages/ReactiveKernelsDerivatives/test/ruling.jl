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
# The value of the rule is a step of the author's, read before and after it.
@kernel value_of_the_author(q::V, y::V) = begin
    lp = begin
        x = -abs(q[1] * q[2])
        mine = log1p(exp(x)) * y[1]
        mine + rk_log1pexp_nonpositive(x) * y[2] + log1p(exp(x))
    end
end
@kernel twice_the_same(q::V, y::V) = begin
    lp = begin
        a = rk_log1pexp(q[1]) * y[1]
        a * rk_log1pexp(q[1]) + rk_log1pexp(q[1])
    end
end
# A loop reads the value of a rule, and so does what stands behind the loop.
@kernel around_a_loop(q::V, y::V) = begin
    lp = begin
        x = -abs(q[1] * q[2])
        mine = log1p(exp(x))
        s = rk_log1pexp_nonpositive(x)
        total = zero(s)
        for i in eachindex(y)
            total += s * y[i] + rk_log1pexp(q[i] * total)
        end
        total + mine * q[1] + s
    end
end
@kernel entries_in_a_loop(q::V, y::V) = begin
    lp = begin
        s = rk_log1pexp.(q .* y)
        total = 0.0
        for i in eachindex(y)
            total += s[i] * y[i]
        end
        total + sum(s)
    end
end
@kernel logs_in_a_loop(q::V, y::V) = begin
    lp = begin
        s = _vector_log.(q)
        total = zero(q[1])
        for i in eachindex(y)
            total += s[i] * y[i]
        end
        total + sum(s)
    end
end
# The rule's argument is written over after it has been read.
@kernel written_over(q::V, y::V) = begin
    lp = begin
        x = q .* y
        total = 0.0
        for i in eachindex(x)
            total += rk_log1pexp(x[i]) * q[1]
            x[i] = total
        end
        total + sum(x)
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
@kernel rules_and_their_steps_of_all(q::V, y::V) = begin
    lp = begin
        x = -abs.(q)
        a = sum(rk_log1pexp_nonpositive.(x) .* y)
        a + sum(exp.(x)) + sum(log1p.(exp.(x))) + sum(inv.(q))
    end
end
@kernel by_function(q::V, y::V) = begin
    lp = sum(rk_log1pexp, q) + sum(y)
end
@kernel rising_of_all(q::V, k::AbstractVector{<:Integer}) = begin
    lp = sum(logrising.(q, k))
end
# Of 79 parts: the call that gives value and derivative together is longer than what
# a statement may hold.
@eval @kernel long_argument(q::V, k::AbstractVector{<:Integer}) = begin
    lp = sum(logrising.($(foldl((x, _) -> :(abs.($x)), 1:26; init = :q)), k))
end
# One shape for all counts, and one count for all shapes.
@kernel one_shape(q::V, k::AbstractVector{<:Integer}) = begin
    lp = sum(logrising.(q[1], k)) + sum(logrising.(q, k[1]))
end
@kernel by_index(q::V, at::AbstractVector{<:Integer}) = begin
    lp = sum(rk_log1pexp.(q[at]))
end
