# Native CPU comparison at identical model-space values. Each timing has
# independent density/gradient controls; broader acceptance is a separate run.
include("wren_announcement_models.jl")

module WrenAnnouncementTiming
using Test, Statistics, LinearAlgebra, ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren
using WrenCore: WrenCore
using Enzyme, DifferentiationInterface
using ..WrenAnnouncementModels: MODELS, fixture, reference_gradient

BLAS.set_num_threads(1)
WrenCore.AUTO_RUNTIME_ACTIVITY[] = true # Wren's documented default; report the resulting mode.

function timed_pair(calls::NamedTuple; rounds=16, repetitions=100)
    foreach(call -> call(), calls)
    elapsed = [Float64[] for _ in calls]
    allocated = [Float64[] for _ in calls]
    for round in 1:rounds
        GC.gc()
        # Pair the engines in each round and rotate their order. This limits
        # order bias on a shared host; retain the spread rather than claiming
        # that a difference between two separate medians is a stable gap.
        for k in 1:length(calls)
            index = mod1(k + round - 1, length(calls))
            call = calls[index]
            trial = @timed for _ in 1:repetitions
                call()
            end
            push!(elapsed[index], trial.time / repetitions)
            push!(allocated[index], trial.bytes / repetitions)
        end
    end
    measurements = map(eachindex(calls)) do i
        (; seconds=median(elapsed[i]), bytes=median(allocated[i]),
            minimum_seconds=minimum(elapsed[i]), maximum_seconds=maximum(elapsed[i]))
    end
    ratios = elapsed[1] ./ elapsed[2]
    return (; measurements=NamedTuple{keys(calls)}(Tuple(measurements)),
        ratio=median(ratios), ratio_q25=quantile(ratios, 0.25),
        ratio_q75=quantile(ratios, 0.75))
end

function compare(constructor, n, d, c)
    f = fixture(n, d, c)
    saved = deepcopy(f)
    model = constructor(f.X, f.y, c) | (; f.y)
    point = WrenCore.VarNamedTuple(; f.W, f.b)
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    println("TIMING_PREP model=", nameof(constructor), " n=", n, " d=", d, " c=", c)
    flush(stdout)

    rk_setup = @elapsed begin
        bound = from_wren(model)
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; f.W, f.b))
        q = prepare_query(built, bound, :sampler)
        sampler = prepare_sampler(built, bound, u; backend)
    end
    source_type = isdefined(WrenCore, :FromValues) ? WrenCore.FromValues : WrenCore.FromParams
    wren_setup = @elapsed vm = WrenCore.VecModel(model, backend; latent_source=source_type(point))
    println("AD_MODE model=", nameof(constructor), " n=", n,
        " rkppl=", backend, " wren=", vm.adtype)
    v = WrenCore.vector_parameters(vm, source_type(point))
    expected = reference_gradient(f)
    expected_rk = unconstrain(built.layout, expected)
    expected_wren = WrenCore.vector_parameters(vm,
        source_type(WrenCore.VarNamedTuple(; expected...)))
    grk, gwren = similar(u), similar(v)
    rk_lp = () -> Base.invokelatest(q, u)
    wren_lp = () -> Base.invokelatest(WrenCore.lp, vm, v)
    rk_ad = () -> Base.invokelatest(sampler_value_and_gradient!, sampler, grk, u)
    wren_ad = () -> Base.invokelatest(WrenCore.lp_and_grad!, gwren, vm, v)
    @test rk_lp() ≈ wren_lp() rtol=1e-10
    @test first(rk_ad()) ≈ first(wren_ad()) rtol=1e-10
    @test grk ≈ expected_rk rtol=1e-8 atol=1e-9
    @test gwren ≈ expected_wren rtol=1e-8 atol=1e-9

    density = timed_pair((rkppl=rk_lp, wren=wren_lp))
    gradient = timed_pair((rkppl=rk_ad, wren=wren_ad))
    rk_density, wren_density = density.measurements
    rk_gradient, wren_gradient = gradient.measurements
    @test f == saved
    println(join((nameof(constructor), n, d, c, length(u), rk_setup, wren_setup,
        rk_density.seconds, wren_density.seconds, rk_density.bytes, wren_density.bytes,
        rk_gradient.seconds, wren_gradient.seconds, rk_gradient.bytes, wren_gradient.bytes,
        density.ratio, density.ratio_q25, density.ratio_q75,
        gradient.ratio, gradient.ratio_q25, gradient.ratio_q75,
        rk_density.minimum_seconds, rk_density.maximum_seconds,
        wren_density.minimum_seconds, wren_density.maximum_seconds,
        rk_gradient.minimum_seconds, rk_gradient.maximum_seconds,
        wren_gradient.minimum_seconds, wren_gradient.maximum_seconds), '\t'))
    flush(stdout)
end

println("CONFIG julia=", VERSION, " rkppl=", pkgversion(ReactiveKernelsPPL),
    " wren_core=", pkgversion(WrenCore), " enzyme=", pkgversion(Enzyme),
    " blas_threads=", BLAS.get_num_threads(), " rkppl_static_activity=true wren_auto_runtime_activity=true reduce_copies=true rounds=16 repetitions=100 rotating_engine_order=true")
println("model\tn\td\tc\tcoordinates\trk_setup_s\twren_setup_s\trk_lp_s\twren_lp_s\trk_lp_bytes\twren_lp_bytes\trk_grad_s\twren_grad_s\trk_grad_bytes\twren_grad_bytes\tlp_paired_ratio\tlp_ratio_q25\tlp_ratio_q75\tgrad_paired_ratio\tgrad_ratio_q25\tgrad_ratio_q75\trk_lp_min_s\trk_lp_max_s\twren_lp_min_s\twren_lp_max_s\trk_grad_min_s\trk_grad_max_s\twren_grad_min_s\twren_grad_max_s")
@testset "native announcement timing controls" begin
    for (n, d, c) in ((128, 8, 4), (2048, 40, 10)), constructor in MODELS
        compare(constructor, n, d, c)
    end
end
end
