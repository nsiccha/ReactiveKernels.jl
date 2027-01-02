# Gradient setup decides which plates take a generated reverse rule from the
# operands of the plate calls its exemplar run makes (`_PRPlateRecord`). The
# decision must be the one a second run, over the finished program, makes: the
# probe that ordinary kernels still use, and non-allocating ones where the
# exemplar run does not tell. Runs through
# `test/run_nonallocating_integration.jl`.
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

const PRC_RK = ReactiveKernels
const PRC_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# A gathered operand, and a dense one whose cells share work.
@kernel prc_two(x::Vector{Float64}, A::Matrix{Float64}, idx::Vector{Int}, y::Vector{Float64}) = begin
    u = A * x
    v = 0.3 .* u .+ tanh.(u)
    e = v[idx]
    q = plate(e, y) do t, r
        cell::Float64 = -0.5 * abs2(t - 0.7 * r) - exp(0.3 * t)
        cell
    end
    s::Float64 = sum(q)
    p = plate(u) do t
        cell::Float64 = t * exp(0.2 + t) - exp(0.2 - t)
        cell
    end
    w::Float64 = sum(p)
    total::Float64 = s + w
    return total
end

# One plate, inline in the kernel's own body.
@kernel prc_one(x::Vector{Float64}, y::Vector{Float64}) = begin
    q = plate(x, y) do t, r
        cell::Float64 = r * exp(t) - exp(0.5 * t)
        cell
    end
    total::Float64 = sum(q)
    return total
end

# Operands folded into constants when the data are bound, one of them a view.
@kernel prc_bound(x::Vector{Float64}, a::Float64, y::AbstractVector{Float64}) = begin
    z = log.(y)
    q = plate(y, z) do r, l
        cell::Float64 = r * exp(a + l) - exp(a - l)
        cell
    end
    s::Float64 = sum(q)
    p = plate(x) do t
        cell::Float64 = exp(a + t) * t
        cell
    end
    total::Float64 = s + sum(p)
    return total
end

# A plate whose cells call a function no rule is generated for.
prc_opaque(t) = Base.inferencebarrier(t)::Float64 * 2.0
@kernel prc_none(x::Vector{Float64}) = begin
    q = plate(x) do t
        cell::Float64 = prc_opaque(t)
        cell
    end
    total::Float64 = sum(q)
    return total
end

# One plate call site that a loop reaches with few cells first, then with many.
@kernel prc_lengths(a::Float64, lengths::Vector{Int}) = begin
    q = plate(lengths) do n
        inner = plate(1:n) do i
            t = a + 0.01 * i
            c::Float64 = t * exp(t) - exp(0.5 * t)
            c
        end
        cell::Float64 = sum(inner)
        cell
    end
    total::Float64 = sum(q)
    return total
end

prc_x(n) = 0.1 .* sin.(1:n)
const PRC_A = [cos(i * j) for i in 1:200, j in 1:5]
const PRC_IDX = [mod1(7i, 200) for i in 1:900]
const PRC_CASES = (
    ("two plates", () -> prepare_nonallocating(prepare(prc_two), prc_x(5), PRC_A, PRC_IDX, prc_x(900)),
     (prc_x(5), PRC_A, PRC_IDX, prc_x(900)), :x),
    ("one plate", () -> prepare_nonallocating(prepare(prc_one), prc_x(300), prc_x(300)),
     (prc_x(300), prc_x(300)), :x),
    ("few cells", () -> prepare_nonallocating(prepare(prc_one), prc_x(3), prc_x(3)),
     (prc_x(3), prc_x(3)), :x),
    ("bound data", () -> prepare_nonallocating(
         prepare(prc_bound; bound = (; y = 1.0 .+ abs.(prc_x(200)))), prc_x(200), 0.3),
     (prc_x(200), 0.3), (:x, :a)),
    ("few cells, then many", () -> prepare_nonallocating(prepare(prc_lengths), 0.3, [2, 300]),
     (0.3, [2, 300]), :a),
    ("a bound view", () -> prepare_nonallocating(
         prepare(prc_bound; bound = (; y = view(1.0 .+ abs.(prc_x(400)), 1:2:399))), prc_x(200), 0.3),
     (prc_x(200), 0.3), (:x, :a)),
)

prc_sites(k, args, active, recorded) = PRC_RK._pr_prepared_call(nothing, true, k.ast, recorded) do
    PRC_RK._ad_call(k, args, active)
end
prc_decided(::Nothing) = Dict{Int,Type}()
prc_decided(sites) = sites.allowed

@testset "the exemplar run decides as a second run, $mode: $name" for
        mode in (true, :vector), (name, build, args, active) in PRC_CASES
    with_plate_reverse(mode) do
        k = build()
        program, recorded = prc_sites(k, args, active, true)
        again, probed = prc_sites(k, args, active, false)
        @test prc_decided(recorded) == prc_decided(probed)
        # The same types, so the same compiled gradient.
        @test typeof(program) === typeof(again)
        # The exemplar run told: the build did not fall back to a second run.
        recorded === nothing || @test recorded.recording !== nothing && recorded.recording.complete
    end
end

@testset "a rule is found where one applies" begin
    with_plate_reverse(true) do
        _, build, args, active = first(PRC_CASES)
        _, sites = prc_sites(build(), args, active, true)
        @test !isempty(sites.marks)
        @test Set(m.ordinal for m in sites.marks) == Set(keys(sites.allowed))
    end
end

@testset "gradients with and without the rules agree: $name" for
        (name, build, args, active) in PRC_CASES
    k = build()
    ruled = with_plate_reverse(() -> prepare_ad(k, PRC_BACKEND, args...; active), true)
    plain = with_plate_reverse(() -> prepare_ad(k, PRC_BACKEND, args...; active), false)
    (value, g), (expected, h) = ad_value_and_gradient(ruled, args...), ad_value_and_gradient(plain, args...)
    @test value ≈ expected ≈ k(args...)
    @test all(isapprox.(g, h; rtol = 1e-10))
end

@testset "no plate a rule is generated for" begin
    k = prepare_nonallocating(prepare(prc_none), prc_x(300))
    _, sites = with_plate_reverse(() -> prc_sites(k, (prc_x(300),), :x, true), true)
    @test sites === nothing
end

@testset "a bound view is the copy the finished program reads" begin
    data = collect(1.0:10.0)
    bound = view(data, 1:2:9)
    views = PRC_RK._pr_bound_views((1.0, (; y = bound), data))
    @test length(views) == 1
    finished(x) = PRC_RK._pr_finished_operand(x, views)
    @test something(finished(bound)) isa Vector{Float64}
    @test something(finished((bound, 2))) isa Tuple{Vector{Float64},Int}
    @test something(finished(data)) === data
    # What the body makes of one has a type only the finished program shows.
    @test finished(view(bound, 1:2)) === nothing
    @test finished(bound') === nothing
    other = view(collect(1.0:4.0), 1:2)
    @test something(finished(other)) === other
end

@testset "a call is noted once for its operand types and sizes" begin
    visits = [Dict{UInt,Tuple}(), Dict{UInt,Tuple}()]
    note(args...) = PRC_RK._pr_note_plate!(visits, 2, args...)
    note([1.0, 2.0], 1); note([3.0, 4.0], 2)
    @test length(visits[2]) == 1
    note([1.0], 1); note([1.0, 2.0], 1.0)
    @test length(visits[2]) == 3
    # The length a view reads from counts too.
    note(view(zeros(10), 1:2), 1); note(view(zeros(20), 1:2), 1)
    @test length(visits[2]) == 5
    # So does the length of a plate's axes.
    note((Base.OneTo(3),), 1.0); note((Base.OneTo(200),), 1.0); note((Base.OneTo(3),), 2.0)
    @test length(visits[2]) == 7
    @test isempty(visits[1])
end

# A package image keeps its compiled bodies in a wrapper, which hides neither the
# body nor its plates.
@testset "the body of a package image notes its plate calls" begin
    _, build, _, _ = first(PRC_CASES)
    k = PRC_RK._ad_na_ordered(build())
    image = PRC_RK._nonallocating_kernel(last(typeof(k).parameters),
        PRC_RK._PrecompileWarmFunction(k.f), k.constants, k.callables, k.caches,
        k.cache_apply, k.inputs, k.outputs, k.plan, copy(k.ast))
    body = PRC_RK._ad_exemplar_body(image)
    @test body.compiled
    @test body.calls == PRC_RK._ad_exemplar_body(k).calls
    @test length(body.calls) == 2
end

# A renewal evaluates the body preparation made, and notes nothing.
@testset "one body for every exemplar run" begin
    _, build, args, active = first(PRC_CASES)
    k = build()
    ad = with_plate_reverse(() -> prepare_ad(k, PRC_BACKEND, args...; active), true)
    ordered = PRC_RK._ad_na_ordered(k)
    body = PRC_RK._ad_exemplar_body(ordered)
    @test length(body.calls) == 2
    @test PRC_RK._ad_exemplar_body(PRC_RK._ad_na_ordered(PRC_RK._ad_na_private_primal(k))) === body
    x, A, idx, y = args
    other = (x, A, idx[1:500], y[1:500])
    plain = with_plate_reverse(() -> prepare_ad(k, PRC_BACKEND, other...; active), false)
    value, g = ad_value_and_gradient(plain, other...)
    for _ in 1:3
        v, h = ad_value_and_gradient(ad, other...)
        @test v ≈ value
        @test h ≈ g rtol = 1e-10
    end
end

# A step with a buffer that throws at the exemplar warns once for each build, and
# once that the plates stay inline. A throw in what only the value needs is no
# part of the sizing run: every step has its buffer, and the plates their rules.
prc_limited(x, limit) = sum(x) > limit ? throw(DomainError(limit, "over the limit")) : x .+ 0.1
@kernel prc_throwing(x::Vector{Float64}, limit::Float64) = begin
    y = prc_limited(x, limit)
    q = plate(y) do t
        cell::Float64 = t * exp(0.2 + t) - exp(0.2 - t)
        cell
    end
    total::Float64 = sum(q) + sum(y)
    return total
end
@kernel prc_throwing_value(x::Vector{Float64}, limit::Float64) = begin
    q = plate(x) do t
        cell::Float64 = t * exp(0.2 + t) - exp(0.2 - t)
        cell
    end
    s::Float64 = sum(q)
    total::Float64 = s > limit ? throw(DomainError(s, "over the limit")) : s
    return total
end
@testset "an exemplar that throws, $name" for (name, kernel, warnings) in
        (("in a step", prc_throwing, (2, 1)), ("in the value", prc_throwing_value, (0, 0)))
    x = prc_x(300)
    k = prepare_nonallocating(prepare(kernel), x, 1e6)
    @test_throws DomainError k(x, -1e6)
    logger = Test.TestLogger()
    _, sites = Base.CoreLogging.with_logger(logger) do
        with_plate_reverse(() -> prc_sites(k, (x, -1e6), :x, true), true)
    end
    @test (sites === nothing) == (kernel === prc_throwing)
    counted(text) = count(r -> occursin(text, string(r.message)), logger.logs)
    @test (counted("Non-allocating AD preparation evaluates the program once"),
           counted("native plate-rule check threw")) == warnings
    ad, plain = map((-1e6, 1e6)) do limit
        Base.CoreLogging.with_logger(Test.TestLogger()) do
            with_plate_reverse(() -> prepare_ad(k, PRC_BACKEND, x, limit; active = :x), limit < 0)
        end
    end
    (value, g), (expected, h) = ad_value_and_gradient(ad, x, 1e6), ad_value_and_gradient(plain, x, 1e6)
    @test value ≈ expected ≈ k(x, 1e6)
    @test g ≈ h rtol = 1e-10
    @test_throws DomainError ad_value_and_gradient(ad, x, -1e6)
end
