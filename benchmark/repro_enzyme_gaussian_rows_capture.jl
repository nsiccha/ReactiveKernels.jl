# Plain-Enzyme reproducer for the reference density in
# test/test_guarded_bound_statistics.jl. No ReactiveKernels code is loaded.
# Observed with Julia 1.13.1 and Enzyme 0.13.221: EnzymeRuntimeActivityError
# while differentiating the closure that reads the constant response and
# the active matrix-vector product. Run in an environment containing Enzyme:
#   julia +1.13.1 --project=<env> benchmark/repro_enzyme_gaussian_rows_capture.jl
import Enzyme

function native_rows(X, y, beta, sigma)
    mu = X * beta
    sum(i -> -0.5 * log(2pi) - 0.5 * ((y[i] - mu[i]) / sigma)^2 - log(sigma),
        eachindex(y); init = 0.0)
end

n = 40
x = collect(range(-1.0, 1.0; length = n))
X = [ones(n) x]
y = 0.2 .+ 0.5 .* x .+ 0.1 .* sin.(1:n)
beta, gradient = [0.3, 0.4], zeros(2)
println("Enzyme ", pkgversion(Enzyme), " on Julia ", VERSION)
result = Enzyme.autodiff(Enzyme.Reverse, native_rows, Enzyme.Active,
    Enzyme.Const(X), Enzyme.Const(y), Enzyme.Duplicated(beta, gradient),
    Enzyme.Active(0.8))
println("gradient = ", gradient, "; scalar derivatives = ", result)
