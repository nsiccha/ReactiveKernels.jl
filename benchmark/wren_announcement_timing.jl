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

function timed_calls(f; rounds=9, repetitions=20)
    f()
    elapsed = Float64[]
    allocated = Float64[]
    for _ in 1:rounds
        GC.gc()
        trial = @timed for _ in 1:repetitions
            f()
        end
        push!(elapsed, trial.time / repetitions)
        push!(allocated, trial.bytes / repetitions)
    end
    return (; seconds=median(elapsed), bytes=median(allocated),
        minimum_seconds=minimum(elapsed))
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

    # Alternate the engine order between density and gradient measurements.
    rk_density = timed_calls(rk_lp)
    wren_density = timed_calls(wren_lp)
    wren_gradient = timed_calls(wren_ad)
    rk_gradient = timed_calls(rk_ad)
    @test f == saved
    println(join((nameof(constructor), n, d, c, length(u), rk_setup, wren_setup,
        rk_density.seconds, wren_density.seconds, rk_density.bytes, wren_density.bytes,
        rk_gradient.seconds, wren_gradient.seconds, rk_gradient.bytes, wren_gradient.bytes), '\t'))
    flush(stdout)
end

println("CONFIG julia=", VERSION, " rkppl=", pkgversion(ReactiveKernelsPPL),
    " wren_core=", pkgversion(WrenCore), " enzyme=", pkgversion(Enzyme),
    " blas_threads=", BLAS.get_num_threads(), " rkppl_static_activity=true wren_auto_runtime_activity=true reduce_copies=true")
println("model\tn\td\tc\tcoordinates\trk_setup_s\twren_setup_s\trk_lp_s\twren_lp_s\trk_lp_bytes\twren_lp_bytes\trk_grad_s\twren_grad_s\trk_grad_bytes\twren_grad_bytes")
@testset "native announcement timing controls" begin
    for (n, d, c) in ((128, 8, 4), (2048, 40, 10)), constructor in MODELS
        compare(constructor, n, d, c)
    end
end
end
