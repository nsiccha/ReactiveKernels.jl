module JAXCellLKJTests
using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

include("jax_cell_lkj_fixture.jl")

function ragged_agrees(source, fx)
    point = [0.2sin(i) for i in 1:fx.built.layout.total]
    args = (point, jax_raw_data(fx.bound, source)...)
    got = rk_jax_evaluate(source, :log_density, args; grad=:joint, prepare=:arguments)
    sampler = prepare_sampler(fx.built, fx.bound, point;
        backend=AutoEnzyme(; mode=Enzyme.Reverse), nonallocating=false)
    value, grad = sampler_value_and_gradient!(sampler, similar(point), point)
    constrained = rk_jax_evaluate(source, :constrain, args; prepare=:arguments).value
    native = constrain(fx.built.layout, point).C
    return isapprox(got.value, value; atol=1e-10) &&
        isapprox(got.joint_value, value; atol=1e-10) &&
        isapprox(got.grad, grad; atol=1e-10) &&
        length(constrained["C"]) == length(native) &&
        all(enumerate(native)) do (i, matrix)
            K = size(matrix, 1)
            isapprox(reduce(hcat, constrained["C"][i])'[1:K, 1:K], matrix; atol=1e-12)
        end
end

@testset "Per-cell LKJ JAX orientation" begin
    for (model, upper) in ((LOWER, false), (UPPER, true))
        first = fixture(model, [2, 2])
        source = jax_source(first.built, first.bound)
        for widths in ([2, 2], [3], fill(2, 5), Int[])
            fx = fixture(model, widths)
            @test jax_source(fx.built, fx.bound).text == source.text
            u = [0.2sin(i) for i in 1:fx.built.layout.total]
            if !rk_jax_available()
                @test_skip false
                continue
            end
            raw = jax_raw_data(fx.bound, source)
            sampler = isempty(u) ? nothing : prepare_sampler(fx.built, fx.bound, u;
                backend=AutoEnzyme(; mode=Enzyme.Reverse), nonallocating=false)
            for point in (u, -u)
                args = (point, raw...)
                got = rk_jax_evaluate(source, :log_density, args; grad=:joint, prepare=:arguments)
                if isempty(u)
                    @test iszero(got.value)
                    @test isempty(got.grad)
                else
                    value, grad = sampler_value_and_gradient!(sampler, similar(point), point)
                    @test got.value ≈ value atol=1e-10
                    @test got.joint_value ≈ value atol=1e-10
                    @test got.grad ≈ grad atol=1e-10
                end
                constrained = rk_jax_evaluate(source, :constrain, args; prepare=:arguments).value
                native = constrain(fx.built.layout, point).C
                @test length(native) == length(widths)
                @test length(constrained["C"]) == length(native)
                for (i, K) in enumerate(widths)
                    matrix = reduce(hcat, constrained["C"][i])' # Python nested rows
                    @test matrix[1:K, 1:K] ≈ native[i] atol=1e-12
                    @test upper ? istriu(matrix[1:K, 1:K]) : istril(matrix[1:K, 1:K])
                end
            end
        end
        ragged = fixture(model, [2, 3])
        @test jax_source(ragged.built, ragged.bound).text == source.text
        if rk_jax_available()
            # Capability gap 0bd16bm: matrix padding retains only the first
            # logical axis. Keep the requested parity check until both survive.
            @test_broken ragged_agrees(source, ragged)
        else
            @test_skip false
        end
    end
end
end
