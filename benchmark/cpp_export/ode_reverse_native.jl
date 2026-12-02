# Native Julia's gradients of the `fixed` cases of ode_reverse.cpp, for
# comparison with the emitted code's: the kernel of ode_reverse.jl itself,
# solved by OrdinaryDiffEq's DP5() through `rk_ode_rk45_tol` and differentiated
# by Enzyme through the bridge's forward sensitivities (SciMLSensitivity's
# ForwardDiffSensitivity). Run in an environment that resolves this checkout
# and the packages below.
using ReactiveKernels, OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity, Enzyme, Printf
include(joinpath(@__DIR__, "ode_reverse.jl"))

const ode_native_kernel = prepare(ode_reverse; want = :result)
function ode_native_gradient(rates, initial, t1)
    gradient = zero(rates)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(ode_native_kernel), Enzyme.Active,
        Enzyme.Const(initial), Enzyme.Duplicated(copy(rates), gradient), Enzyme.Const(t1))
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
