using ReactiveKernels
using Test
import Enzyme
using ReactiveKernels.DifferentiationInterface: AutoEnzyme, AutoForwardDiff, MixedMode, SecondOrder

# A native Enzyme reverse gradient beside another allocating thread can use
# memory the collector freed (benchmark/repro_concurrent_native_reverse_gc.jl,
# `reactivekernels-use` §7ao). Enzyme's dogfood repair `concurrent_gc_safepoints`
# fixes it, so preparing such a gradient in a process with more than one thread
# asks for that repair: a reporting dogfood without it throws, and an Enzyme
# that cannot report its repairs gets one warning naming it.
@testset "native reverse gradients ask for concurrent_gc_safepoints beside other threads" begin
    RK = ReactiveKernels
    enzyme = Base.get_extension(RK, :ReactiveKernelsEnzymeExt)
    reports = isdefined(Enzyme, :require_dogfood_repairs)
    asks(log) = occursin("concurrent_gc_safepoints", string(log.message))

    # Which operators run a reverse pass.
    @test enzyme._enzyme_reverse_operator(Val(:gradient), AutoEnzyme())
    @test enzyme._enzyme_reverse_operator(Val(:gradient), AutoEnzyme(; mode = Enzyme.Reverse))
    @test enzyme._enzyme_reverse_operator(Val(:pullback), AutoEnzyme(; mode = Enzyme.Reverse))
    @test !enzyme._enzyme_reverse_operator(Val(:gradient), AutoEnzyme(; mode = Enzyme.Forward))
    @test !enzyme._enzyme_reverse_operator(Val(:pushforward), AutoEnzyme())
    @test !enzyme._enzyme_reverse_operator(Val(:pushforward), AutoEnzyme(; mode = Enzyme.Forward))
    @test enzyme._enzyme_reverse_operator(Val(:pushforward), AutoEnzyme(; mode = Enzyme.Reverse))
    @test enzyme._enzyme_reverse_operator(Val(:hvp),
        SecondOrder(AutoEnzyme(; mode = Enzyme.Forward), AutoEnzyme(; mode = Enzyme.Reverse)))
    @test !enzyme._enzyme_reverse_operator(Val(:hvp),
        SecondOrder(AutoEnzyme(; mode = Enzyme.Forward), AutoEnzyme(; mode = Enzyme.Forward)))
    @test !enzyme._enzyme_reverse_operator(Val(:gradient), AutoForwardDiff())
    @test enzyme._enzyme_reverse_operator(Val(:jacobian),
        MixedMode(AutoForwardDiff(), AutoEnzyme(; mode = Enzyme.Reverse)))

    # One thread, or no reverse pass: nothing is asked.
    empty!(enzyme._UNREPORTED_REPAIRS_WARNED)
    logs, _ = Test.collect_test_logs() do
        RK._require_threaded_reverse_repairs(Val(:gradient), AutoEnzyme(); threads = 1)
        RK._require_threaded_reverse_repairs(Val(:pushforward), AutoEnzyme(); threads = 4)
        RK._require_threaded_reverse_repairs(Val(:gradient), AutoForwardDiff(); threads = 4)
    end
    @test !any(asks, logs)

    # Several threads and a reverse pass: the repair is asked for.
    empty!(enzyme._UNREPORTED_REPAIRS_WARNED)
    logs, _ = Test.collect_test_logs() do
        RK._require_threaded_reverse_repairs(Val(:gradient), AutoEnzyme(); threads = 2)
        RK._require_threaded_reverse_repairs(Val(:pullback),
            AutoEnzyme(; mode = Enzyme.Reverse); threads = 2)
    end
    if reports
        @test !any(asks, logs)  # this dogfood reports the repair: silent
    else
        @test count(asks, logs) == 1  # once per process
        message = string(only(filter(asks, logs)).message)
        @test occursin("can need Enzyme dogfood 72d5d25 or later while another thread allocates", message)
        @test occursin("Move Enzyme to the dogfood tip, which carries the repair", message)
        @test !occursin("one-thread process", message)
    end

    # Preparing a gradient asks according to this process's threads.
    graph = Graph()
    observed = value!(graph, :observed, Bool)
    logit = value!(graph, :logit, Float64)
    density = value!(graph, :density, Float64)
    add!(graph, (observed, logit) => density,
         (y, z) -> (y ? z : zero(z)) - log1p(exp(z)))
    kernel = prepare(graph; have = (observed, logit), want = density)
    empty!(enzyme._UNREPORTED_REPAIRS_WARNED)
    logs, prepared = Test.collect_test_logs() do
        prepare_ad(kernel, AutoEnzyme(; mode = Enzyme.Reverse), true, 0.4; active = :logit)
    end
    @test ad_gradient(prepared, true, 0.4) ≈ 1 - inv(1 + exp(-0.4))
    several = Threads.nthreads(:default) + Threads.nthreads(:interactive) > 1
    @test count(asks, logs) == (several && !reports ? 1 : 0)

    if reports
        # Positive control: a reporting dogfood refuses a repair it lacks.
        @test_throws Enzyme.DogfoodRepairMissing RK._require_loaded_enzyme_repairs(
            (:no_such_repair_rk_control,), "an RK control", "dogfood 0000000"; applies = true)
    end
end
