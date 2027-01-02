module JAXSqrtZeroTests
using ReactiveKernels, Test
import Enzyme
include("jax_python.jl")

# The slope of `sqrt` at 0 is 0, as in native Julia (Enzyme), where JAX's own is infinite
# (todo rkppl-jax-a-marg-0saf350): a scale that reaches 0 made the whole gradient NaN.
@kernel sqrt_scales(p::Vector{Float64}, gap::Vector{Float64}, y::Vector{Float64}) = begin
    lp = plate(gap, y, Ref(p)) do g, v, q
        rho = exp(-g / exp(q[1]))
        s = exp(q[2]) * sqrt(1 - rho * rho)
        -(v - rho * q[3])^2 / (0.25 + s^2) - s
    end
    total = sum(lp)
end
@kernel sqrt_dotted(p::Vector{Float64}, gap::Vector{Float64}) = begin
    total = sum(sqrt.(p[1] .* gap) .* gap .+ p[2])
end
@kernel sqrt_alone(x::Vector{Float64}) = y = sqrt.(x)
@kernel sqrt_reciprocal(x::Vector{Float64}) = y = 1 ./ sqrt.(x)

@testset "jax_source: the square root at zero" begin
    if !rk_jax_available()
        @test_skip false
    else
        for (kernel, args) in ((sqrt_scales, ([0.2, -0.3, 0.4], [0.0, 1.0, 0.0, 2.5], [0.3, -0.2, 0.1, 1.0])),
                               (sqrt_dotted, ([0.7, 0.2], [0.0, 1.0, 4.0]))), prepared in (false, true)
            have = kernel === sqrt_scales ? (:p, :gap, :y) : (:p, :gap)
            native = prepare(kernel; have, want = :total)
            src = prepared ? jax_source(kernel; have, want = :total, data = Base.tail(have)) :
                jax_source(kernel; have, want = :total)
            r = rk_jax_evaluate(src, "kernel", args; grad = true, prepare = prepared)
            @test r.value ≈ native(args...) rtol = 1e-14
            @test r.grad ≈ rk_fd_gradient(p -> native(p, Base.tail(args)...), args[1]) rtol = 1e-7
        end
        # The value keeps the sign of zero, and every order of the derivative is Julia's.
        x = [0.0, -0.0, 4.0, Inf]
        @test isequal(rk_jax_evaluate(jax_source(sqrt_alone; want = :y), "kernel", (x,)).value, sqrt.(x))
        @test rk_jax_evaluate(jax_source(sqrt_reciprocal; want = :y), "kernel", (x,)).value == [Inf, -Inf, 0.5, 0.0]
        slope(f, v) = only(only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(v))))
        @test slope.(sqrt, x[1:3]) == [0.0, 0.0, 0.25]
        # Also where the slope that comes from outside is infinite.
        @test slope.(v -> 1 / sqrt(v), x[1:3]) == [0.0, 0.0, -1 / 16]
        mktempdir() do dir
            write(joinpath(dir, "rk_module.py"), jax_source(sqrt_alone; want = :y))
            write(joinpath(dir, "rk_reciprocal.py"), jax_source(sqrt_reciprocal; want = :y))
            program = """
                import sys
                sys.path.insert(0, $(_rk_py(dir)))
                import jax, numpy as np, rk_module as m, rk_reciprocal as r
                f = lambda x: m.kernel(x[None])[0]
                x = np.array([0.0, -0.0, 4.0])
                np.testing.assert_array_equal(jax.jit(jax.vmap(jax.grad(lambda x: r.kernel(x[None])[0])))(x), [0.0, 0.0, -1 / 16])
                for outer in (jax.grad, jax.jacfwd):
                    np.testing.assert_array_equal(jax.jit(jax.vmap(outer(f)))(x), [0.0, 0.0, 0.25])
                    for inner in (jax.grad, jax.jacfwd):
                        np.testing.assert_array_equal(jax.jit(jax.vmap(outer(inner(f))))(x), [0.0, 0.0, -1 / 32])
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
