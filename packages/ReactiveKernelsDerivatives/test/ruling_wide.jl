# Rules that are declared for 64 bits alone.

@kernel gammas(q::V, y::V) = begin
    lp = loggamma(q[1]) * logbeta(q[1], q[2]) + y[1]
end
@kernel gammas_of_all(q::V, y::V) = begin
    lp = sum(loggamma.(q)) + sum(logbeta.(q, y)) + sum(logbeta.(q[1], q))
end
@kernel log_and_its_derivative(q::V, y::V) = begin
    lp = _vector_log(q[1]) * y[1] + q[2] * inv(q[1])
end
# The value of this rule is a branch, and one arm gives the operand as it is.
@kernel bent_graph(x::Float64) = begin
    value::Float64 = x > 0 ? x : expm1(x)
    slope::Float64 = x > 0 ? 1.0 : exp(x)
    return value, slope
end
const bent = ReactiveKernels.scalar_derivative_rule(bent_graph; primal = :value, partials = (x = :slope,), name = :bent)
@kernel bent_once(q::V, y::V) = begin
    lp = bent(q[1]) * q[2] + bent(-q[2]) * y[1]
end
@kernel bent_of_all(q::V, y::V) = begin
    lp = sum(bent.(q) .* y) + sum(bent.(.-q)) * q[1]
end
@kernel bent_in_a_loop(q::V, y::V) = begin
    lp = begin
        total = 0.0
        for i in eachindex(y)
            total += bent(q[i]) * y[i] + bent(-total)
        end
        total
    end
end
