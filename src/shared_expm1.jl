# A small residual needs expm1 for accuracy. Below exp(x) = 1/2,
# subtracting one is well conditioned, whereas recovering the derivative
# by adding one back can lose it entirely (for example at x = -40).
# The two regimes are one recorded function, so the rule's graph is a straight
# line: a cut with a lazy branch of its own is compiled as one region with
# its argument check inside (`_derivative_plan_lowering`), which a source
# backend cannot run at the call site of a rule called under a condition that
# depends on data.
@_record_source @inline function _rk_expm1_joint(x)
    if x < -log(2.0)
        e = exp(x)
        return (e - 1, e)
    end
    d = expm1(x)
    return (d, 1 + d)
end

@kernel _expm1_graph(x::Float64) = begin
    (value::Float64, partial::Float64) = _rk_expm1_joint(x)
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
