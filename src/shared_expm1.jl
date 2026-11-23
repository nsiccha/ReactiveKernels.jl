# A small residual needs expm1 for accuracy. Below exp(x) = 1/2,
# subtracting one is well conditioned, whereas recovering the derivative
# by adding one back can lose it entirely (for example at x = -40).
@kernel _expm1_graph(x::Float64) = begin
    (value::Float64, partial::Float64) = if x < -log(2.0)
        e = exp(x)
        (e - 1, e)
    else
        d = expm1(x)
        (d, 1 + d)
    end
    return value, partial
end

"""
    rk_expm1(x)

Compute `exp(x) - 1`. Its scalar derivative rule obtains both the value and
`exp(x)` from a single exponential evaluation, retaining the small difference
near zero and the small derivative in the negative tail.
"""
const rk_expm1 = scalar_derivative_rule(_expm1_graph;
    primal = :value, partials = (x = :partial,), name = :rk_expm1)
