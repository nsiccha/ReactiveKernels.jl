module ADWarmTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# `prepare_ad(...; warm = true)` compiles the prepared gradient during
# preparation by evaluating it once at a copy of the exemplar (snag
# nested-enzyme-co-3b60d53e). Later evaluations return exactly what an
# unwarmed preparation returns, and the exemplar stays untouched.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const EVALUATIONS = Ref(0)

counted_half_norm(q) = (EVALUATIONS[] += 1; sum(abs2, q) / 2)

@kernel warm_objective(q::Vector{Float64}, scale::Float64) = begin
    total = scale * counted_half_norm(q) + scale^2
end

function evaluations(f)
    before = EVALUATIONS[]
    result = f()
    result, EVALUATIONS[] - before
end

# Observe inference at the boundary before the reporter calls the operator.
# Only inference of that operator can specialize probe_term at this point.
mutable struct CheckProbe
    calls::Int
end
probe_term(x::Real) = x
function ReactiveKernels._ad_prepared_value_and_gradient(p::CheckProbe, x, contexts)
    p.calls += 1
    probe_term(x)
end

specialized(m) = any(!isnothing, Base.specializations(m))
function checked_probe(x, dependency)
    p = CheckProbe(0)
    report = ReactiveKernels._ad_evaluation_report(Val(:gradient), p, x, (), ()) do evaluate
        @test specialized(dependency)
        @test p.calls == 0
        (; value = evaluate())
    end
    @test p.calls == 1
    report.value
end

const ORIGINAL_TERM = only(methods(probe_term))
const BEFORE_CHANGE = Base.get_world_counter()
@testset "infer before checking, evaluate every binding" begin
    @test !specialized(ORIGINAL_TERM)
    @test checked_probe(2, ORIGINAL_TERM) === 2
    @test checked_probe(3, ORIGINAL_TERM) === 3
end

# The argument types stay the same. Even a caller in the earlier world must
# infer the new dependency before invokelatest reaches it.
probe_term(x::Int) = -Float64(x)
@testset "infer invalidated code in the evaluation's world" begin
    changed = only(m for m in methods(probe_term) if m !== ORIGINAL_TERM)
    @test !specialized(changed)
    @test Base.invoke_in_world(BEFORE_CHANGE, checked_probe, 4, changed) === -4.0
end

function request_bytes(request)
    f = ReactiveKernels._ad_prepared_value_and_gradient
    types = Tuple{CheckProbe,Int,Tuple{}}
    request(f, types)
    @allocated request(f, types)
end
@testset "warm inference allocates less than rebuilding typed code" begin
    @test request_bytes(ReactiveKernels._ad_infer_evaluation) < request_bytes(Base.code_typed)
end

@testset "prepare_ad warm compiles during preparation" begin
    q, scale = [0.3, -1.2, 2.0], 1.7
    exemplar = copy(q)
    # At `type_stability_level = :all`, the default, a native-Enzyme
    # preparation with Enzyme's derivative report evaluates the gradient once
    # to check its derivative (`test_derivative_stability.jl`), so these
    # preparations are compared at `:rk`.
    cold, cold_runs = evaluations(() -> prepare_ad(warm_objective, BACKEND, q, scale;
        want = :total, active = :q, type_stability_level = :rk))
    warm, warm_runs = evaluations(() -> prepare_ad(warm_objective, BACKEND,
        q, scale; want = :total, active = :q, warm = true, type_stability_level = :rk))
    # `total` is untyped. Inference proves it a Number for the exemplar's
    # types, so a cold preparation evaluates nothing: a gradient-only caller
    # never compiles the primal (snag frozen-atlas-fir-2d4269a6).
    @test cold_runs == 0
    @test warm_runs > cold_runs
    @test q == exemplar
    for point in (q, [1.0, 0.5, -0.25])
        expected = ad_value_and_gradient!(cold, zeros(3), point, scale)
        @test ad_value_and_gradient!(warm, zeros(3), point, scale) == expected
        @test expected[2] ≈ scale .* point
    end

    # A tuple selector warms the out-of-place call.
    selector = (:q, :scale)
    cold = prepare_ad(warm_objective, BACKEND, q, scale; want = :total,
        active = selector)
    warm, warm_runs = evaluations(() -> prepare_ad(warm_objective, BACKEND,
        q, scale; want = :total, active = selector, warm = true))
    @test warm_runs > 0
    @test q == exemplar
    @test ad_value_and_gradient(warm, q, scale) == ad_value_and_gradient(cold, q, scale)

    # The low-level positional boundary accepts the same option.
    kernel = prepare(warm_objective; want = :total)
    warm, warm_runs = evaluations(() ->
        prepare_ad(kernel, BACKEND, q, scale; active = :q, warm = true))
    @test warm_runs > 0
    @test ad_value_and_gradient!(warm, zeros(3), q, scale)[2] ≈ scale .* q
end

end
