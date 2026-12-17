module ADAtomicShadowTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# A prepared operator serves one caller at a time, so the shadows its reverse
# mode accumulates into are private to the running call (snag
# prepared-rk-grad-788e46db). Where the loaded Enzyme has `set_atomic_add`, a
# reverse mode that leaves atomic updates to Enzyme is prepared with plain
# updates, and a mode whose caller chose either way is kept. Elsewhere every
# backend is stored as given.

const SWITCH = isdefined(Enzyme, :set_atomic_add)

@kernel shadow_objective(q::Vector{Float64}, scale::Float64) = begin
    total = scale * sum(abs2, q) / 2
end

stored(prepared) = prepared.backend
atomic_setting(backend::AutoEnzyme) = Enzyme.atomic_add(backend.mode)

@testset "prepared reverse modes and atomic shadow updates" begin
    q, scale = [0.3, -1.2, 2.0], 1.7
    gradient_of(backend) =
        prepare_ad(shadow_objective, backend, q, scale; want = :total, active = :q)
    automatic = AutoEnzyme()
    reverse = AutoEnzyme(; mode = Enzyme.Reverse)
    annotated = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
    backends = SWITCH ? (automatic, reverse, annotated,
        AutoEnzyme(; mode = Enzyme.set_atomic_add(Enzyme.Reverse, true)),
        AutoEnzyme(; mode = Enzyme.set_atomic_add(Enzyme.Reverse, false))) :
        (automatic, reverse, annotated)
    for backend in backends
        prepared = gradient_of(backend)
        @test ad_value_and_gradient!(prepared, zeros(3), q, scale)[2] ≈ scale .* q
        @test ad_gradient(prepared, [1.0, 0.5, -0.25], scale) ≈
            scale .* [1.0, 0.5, -0.25]
    end

    if SWITCH
        # Left to Enzyme: plain updates, every other mode setting unchanged.
        for backend in (automatic, reverse)
            mode = stored(gradient_of(backend)).mode
            @test Enzyme.atomic_add(mode) === false
            @test Enzyme.set_atomic_add(mode, nothing) === Enzyme.Reverse
        end
        @test stored(gradient_of(annotated)) === AutoEnzyme(;
            mode = Enzyme.set_atomic_add(Enzyme.Reverse, false),
            function_annotation = Enzyme.Const)
        # The caller's choice is kept, atomic updates included.
        for setting in (true, false)
            mode = Enzyme.set_atomic_add(Enzyme.Reverse, setting)
            @test stored(gradient_of(AutoEnzyme(; mode))) === AutoEnzyme(; mode)
        end
        pullback = prepare_ad_pullback(shadow_objective, automatic, 1.0, q, scale;
            want = :total, active = :q)
        @test atomic_setting(stored(pullback)) === false
        # Without a mode, a pushforward stays in forward mode.
        pushforward = prepare_ad_pushforward(shadow_objective, automatic,
            (ones(3),), q, scale; want = :total, active = :q)
        @test stored(pushforward) === automatic
        # A second-order backend: its reverse part, not its forward part.
        second_order = SecondOrder(reverse, AutoEnzyme(; mode = Enzyme.Forward))
        hvp = prepare_ad_hvp(shadow_objective, second_order, (ones(3),), q, scale;
            want = :total, active = :q)
        @test atomic_setting(DifferentiationInterface.outer(stored(hvp))) === false
        @test DifferentiationInterface.inner(stored(hvp)) ===
            DifferentiationInterface.inner(second_order)
        @test only(ad_hvp(hvp, (ones(3),), q, scale)) ≈ scale .* ones(3)
    else
        for backend in backends
            @test stored(gradient_of(backend)) === backend
        end
    end
end

# Plain updates cannot hold for a function that starts and waits for a task,
# because the reverse pass of the task runs beside its caller's. Where Enzyme
# refuses them for it (`EnzymeAtomicAddError`), a mode left to Enzyme is
# prepared again with the caller's own setting, whether the preparation checks
# the derivative or warms it, while a caller's own `false` still meets the
# refusal (snag default-enzyme-r-d1359c2b). The task is started with
# one thread too, and Enzyme refuses it at every thread count. One program's
# task writes its result into memory, as NNlib's convolution does; the other
# hands it back through `fetch`, which an Enzyme without the repair
# `fetched_task_results` gives no derivative, with or without ReactiveKernels.
const REFUSES = SWITCH && isdefined(Enzyme.Compiler, :EnzymeAtomicAddError)
const FETCHES = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:fetched_task_results)

function squares!(out, q, range)
    for i in range
        out[i] = q[i]^2
    end
    nothing
end

function spawning_sum_of_squares(q)
    out = similar(q)
    task = Threads.@spawn squares!(out, q, 1:2)
    squares!(out, q, 3:length(q))
    wait(task)
    sum(out)
end

@kernel spawning_objective(q::Vector{Float64}) = begin
    total = spawning_sum_of_squares(q) / 2
end

function fetching_sum_of_squares(q)
    task = Threads.@spawn q[1]^2 + q[2]^2
    q[3]^2 + q[4]^2 + fetch(task)::Float64
end

@kernel fetching_objective(q::Vector{Float64}) = begin
    total = fetching_sum_of_squares(q) / 2
end

@testset "a program that starts a task keeps Enzyme's default" begin
    q = [0.3, -1.2, 2.0, 0.5]
    prepare(backend; kwargs...) = prepare_ad(spawning_objective, backend, q;
        want = :total, active = :q, kwargs...)
    for backend in (AutoEnzyme(), AutoEnzyme(; mode = Enzyme.Reverse)),
            settings in ((;), (; warm = true),
                         (; warm = true, type_stability_level = :rk))
        prepared = prepare(backend; settings...)
        @test ad_gradient(prepared, q) ≈ q
        REFUSES && @test stored(prepared) === backend
    end
    # A pullback chooses plain updates as a gradient does, and meets the same
    # refusal.
    pullback = prepare_ad_pullback(spawning_objective, AutoEnzyme(), 2.0, q;
        want = :total, active = :q)
    @test ad_pullback(pullback, 2.0, q) ≈ 2 .* q
    REFUSES && @test stored(pullback) === AutoEnzyme()
    if FETCHES
        for settings in ((;), (; warm = true))
            prepared = prepare_ad(fetching_objective, AutoEnzyme(), q;
                want = :total, active = :q, settings...)
            @test ad_gradient(prepared, q) ≈ q
            REFUSES && @test stored(prepared) === AutoEnzyme()
        end
    end
    if SWITCH
        atomic = AutoEnzyme(; mode = Enzyme.set_atomic_add(Enzyme.Reverse, true))
        prepared = prepare(atomic)
        @test ad_gradient(prepared, q) ≈ q
        @test stored(prepared) === atomic
    end
    if REFUSES
        plain = AutoEnzyme(; mode = Enzyme.set_atomic_add(Enzyme.Reverse, false))
        prepared = prepare(plain; type_stability_level = :values)
        @test stored(prepared) === plain
        @test_throws Enzyme.Compiler.EnzymeAtomicAddError ad_gradient(prepared, q)
    end
end

end
