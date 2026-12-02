# Native Julia's gradients of the `fixed` cases of ode_reverse.cpp, for
# comparison with the emitted code's: the same transit chain solved by
# OrdinaryDiffEq's DP5() through `rk_ode_rk45_tol` and differentiated by
# Enzyme with the bridge's SciMLSensitivity adjoint. Run in an environment
# that resolves this checkout and the four packages below.
using ReactiveKernels, OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity, Enzyme, Printf

# ode_reverse_chain of ode_reverse.jl with storage of the promoted element
# type: the native adjoint also evaluates the right-hand side on dual numbers.
@traceable function ode_native_chain(t, y, rates)
    dy = zeros(promote_type(eltype(y), eltype(rates)), length(y))
    dy[1] = -rates[1] * y[1]
    for i in 2:length(y)
        dy[i] = rates[i - 1] * y[i - 1] - rates[i] * y[i]
    end
    dy
end
ode_native_last(rates, initial, t1) =
    rk_ode_rk45_tol(ode_native_chain, initial, 0.0, [t1], 1e-8, 1e-8, 100000, rates)[1, length(initial)]
function ode_native_gradient(rates, initial, t1)
    gradient = zero(rates)
    Enzyme.autodiff(Enzyme.Reverse, ode_native_last, Enzyme.Active,
        Enzyme.Duplicated(copy(rates), gradient), Enzyme.Const(initial), Enzyme.Const(t1))
    gradient
end

for T in (0.5, 5.0, 9.0)
    gradient = ode_native_gradient([1.3, 0.4], [2.0, 0.0], T)
    for i in 1:2
        @printf("T=%g rate %d native_gradient=%+.12g\n", T, i, gradient[i])
    end
end
let gradient = ode_native_gradient([0.9, 0.7, 0.5, 0.6, 0.8], [1.0, 0.5, 0.0, 0.0, 0.0], 4.0)
    for i in 1:5
        @printf("five states rate %d native_gradient=%+.12g\n", i, gradient[i])
    end
end
