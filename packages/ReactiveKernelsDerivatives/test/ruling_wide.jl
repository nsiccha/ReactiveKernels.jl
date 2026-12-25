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
