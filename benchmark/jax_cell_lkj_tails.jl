# Acceptance of the character-emission repair composed with the LKJ numerical
# tail repair. Run with the PPL consumer environment and RK_JAX_PYTHON set.
# This deliberately fails without the numerical repair: agreement at -Inf or
# NaN would not verify the tail density or its ordinary reverse derivative.
module JAXCellLKJTailAcceptance
using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "packages", "ReactiveKernelsJAX", "test", "jax_python.jl"))
const PPL_TEST = joinpath(pkgdir(ReactiveKernelsPPL), "test")
include(joinpath(PPL_TEST, "jax_ppl_data.jl"))
include(joinpath(PPL_TEST, "jax_cell_lkj_fixture.jl"))

@testset "Per-cell LKJ JAX tail composition" begin
    @test rk_jax_available()
    for model in (LOWER, UPPER)
        fx = fixture(model, [2, 2])
        source = jax_source(fx.built, fx.bound)
        raw = jax_raw_data(fx.bound, source)
        sampler = prepare_sampler(fx.built, fx.bound, zeros(2);
            backend=AutoEnzyme(; mode=Enzyme.Reverse), nonallocating=false)
        for point in ([20.0, -34.4], [1000.0, -1000.0])
            value, grad = sampler_value_and_gradient!(sampler, similar(point), point)
            @test isfinite(value)
            @test all(isfinite, grad)
            args = (point, raw...)
            got = rk_jax_evaluate(source, :log_density, args; grad=:joint, prepare=:arguments)
            @test got.value ≈ value atol=1e-10
            @test got.joint_value ≈ value atol=1e-10
            @test got.grad ≈ grad atol=1e-12
            constrained = rk_jax_evaluate(source, :constrain, args; prepare=:arguments).value
            native = constrain(fx.built.layout, point).C
            for i in eachindex(point)
                matrix = reduce(hcat, constrained["C"][i])'
                @test all(isapprox.(matrix, native[i]; atol=0, rtol=1e-12))
                diagonal = Float64(inv(cosh(BigFloat(point[i]))))
                @test matrix[2, 2] ≈ diagonal atol=0 rtol=1e-12
            end
        end
    end
end
end
