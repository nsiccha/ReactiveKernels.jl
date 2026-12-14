# A law's normalizer that reads only a parameter every cell shares runs once per
# evaluation, so once per chain under `vmap`, whatever the cells' own scales do
# to the branch around it. Values cannot show the difference: a normalizer that
# runs per cell is right and, over a long response, most of the gradient's time
# (snag `jax-student-t-nu-d2c544ea`).
module JAXSharedNormalizerTests
using Test, ReactiveKernels, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: student_t, gamma, inverse_gamma
include("jax_python.jl")

@kernel student_direct(nu::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(nu)) do x, c, v
        student_t(v, 0.5, c).logpdf(x)
    end
    total = sum(terms)
end
# The form a model's likelihood plate takes: a support test of its own, and
# each argument through the law's `Float64` port.
@kernel student_ported(nu::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(nu)) do x, c, v
        (c > 0) & (v > 0) ? student_t(1.0 * v, 0.5, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# A scale each cell computes.
@kernel student_computed(nu::Float64, k::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(nu), Ref(k)) do x, c, v, w
        scale = w * exp(0.25 * c)
        (scale > 0) & (v > 0) ? student_t(v, 0.5, 1.0 * scale).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# The log scale's route, whose tails call the density a second time.
@kernel student_logscale(nu::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(nu)) do x, c, v
        (c > -Inf) & (v > 0) ?
            student_t(nu = v, location = 0.5, log_scale = 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
@kernel gamma_ported(a::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(a)) do x, c, v
        (c > 0) & (v > 0) ? gamma(v, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
@kernel inverse_gamma_ported(a::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(a)) do x, c, v
        (c > 0) & (v > 0) ? inverse_gamma(v, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end

@testset "a shared parameter's normalizer runs once per chain" begin
    for (k, parameters) in ((student_direct, (4.0,)), (student_ported, (4.0,)),
                            (student_computed, (4.0, 0.7)), (student_logscale, (4.0,)),
                            (gamma_ported, (2.5,)), (inverse_gamma_ported, (2.5,)))
        src = jax_source(k; want = :total)
        if !rk_jax_available()
            @test_skip false
            continue
        end
        shapes = mktempdir() do dir
            path = joinpath(dir, "module.py")
            write(path, string(src))
            driver = joinpath(@__DIR__, "jax_shared_normalizers.py")
            readlines(`$RK_JAX_PYTHON $driver $path $(length(parameters))`)
        end
        @test any(startswith("lgamma"), shapes) && any(startswith("digamma"), shapes)
        @test all(line -> split(line)[2:end] == ["4"], shapes)
        native = prepare(k; want = :total)
        # The second scale lies outside the support of the plain-scale laws.
        for s in ([0.5, 1.5, 0.8], [0.5, -1.0, 0.8])
            y = [0.2, 1.0, 2.0]
            got = rk_jax_evaluate(src, "kernel", (parameters..., s, y); grad = true)
            @test got.value ≈ native(parameters..., s, y)
            isfinite(got.value) || continue
            h = 1e-6
            numeric = (native(first(parameters) + h, Base.tail(parameters)..., s, y) -
                       native(first(parameters) - h, Base.tail(parameters)..., s, y)) / 2h
            @test got.grad ≈ numeric rtol = 1e-6
        end
    end
end
end
