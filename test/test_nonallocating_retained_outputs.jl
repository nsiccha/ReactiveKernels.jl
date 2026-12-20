module NonallocatingRetainedOutputsTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const SWEEPS = Ref(0)
penalty_at(q) = (SWEEPS[] += 1; q[1]^2 / 2)
details(x) = (; terms = x)

@kernel score(q::Vector{Float64}, data::Vector{Float64}) = begin
    terms = plate(data) do datum
        term::Float64 = -(datum - q[1])^2 / 2
        return term
    end
    report = details(terms)
    penalty = penalty_at(q)
    total = sum(terms) - penalty
end

function check_reuse(ad, g, q, data)
    before = SWEEPS[]
    value, returned = ad_value_and_gradient!(ad, g, q, data)
    @test SWEEPS[] == before + 1
    @test returned === g
    @test value ≈ -sum(abs2, data .- q[1]) / 2 - q[1]^2 / 2
    @test only(g) ≈ sum(data .- q[1]) - q[1]
    @test (@allocated ad_value_and_gradient!(ad, g, q, data)) == 0
    @test (@allocations ad_value_and_gradient!(ad, g, q, data)) == 0
end

@testset "one sweep with reusable buffers and owned retained outputs" begin
    q, other, data = [0.25], [-0.5], [1.0, -2.0, 3.0]
    plain = prepare(score; have = (:q, :data), want = (:report, :total, :penalty))
    buffered = prepare_nonallocating(plain, q, data)
    retain = (:penalty, :report)
    ad = prepare_ad(buffered, BACKEND, q, data; active = :q, retain)
    twin = deepcopy(ad)
    g = similar(q)
    _, _, saved = ad_value_gradient_and_retained!(ad, g, q, data)
    initial = copy(saved.report.terms)
    primal = buffered(other, data)[1]
    for prepared in (ad, twin), x in (q, other, q, other)
        check_reuse(prepared, g, x, data)
        before = SWEEPS[]
        value, returned, result = ad_value_gradient_and_retained!(prepared, g, x, data)
        @test SWEEPS[] == before + 1
        @test returned === g
        @test keys(result) == retain
        @test result.penalty ≈ x[1]^2 / 2
        @test result.report.terms ≈ -(data .- x[1]).^2 ./ 2
        @test value ≈ sum(result.report.terms) - result.penalty
        @test only(g) ≈ sum(data .- x[1]) - x[1]
        @test !Base.mightalias(result.report.terms, saved.report.terms)
        @test saved.report.terms == initial
        @test primal.terms ≈ -(data .- other[1]).^2 ./ 2
    end

    # Materialized plates use a fixed buffer. Prepare each shape separately.
    for d in (Float64[], repeat(data, 3))
        k = prepare_nonallocating(plain, q, d)
        sized = prepare_ad(k, BACKEND, q, d; active = :q, retain)
        before = SWEEPS[]
        value, grad, kept = ad_value_gradient_and_retained(sized, other, d)
        @test SWEEPS[] == before + 1
        @test kept.report.terms ≈ -(d .- other[1]).^2 ./ 2
        @test value ≈ sum(kept.report.terms) - other[1]^2 / 2
        @test only(grad) ≈ sum(d .- other[1]) - other[1]
    end
    @test saved.report.terms == initial
end

# Broadcasts also accept lengths different from the prepared length. The
# second call there would normally renew the cache with another primal pass.
@kernel varying(q::Vector{Float64}, data::Vector{Float64}) = begin
    terms = -0.5 .* (data .- q[1]).^2
    total = sum(terms) - penalty_at(q)
end

@testset "one sweep at consecutive new lengths" begin
    q, other, data = [0.25], [-0.5], [1.0, -2.0, 3.0]
    k = prepare_nonallocating(varying, q, data; have = (:q, :data),
                              want = (:total, :terms))
    ad = prepare_ad(k, BACKEND, q, data; active = :q, retain = (:terms,))
    g = similar(q)
    _, _, saved = ad_value_gradient_and_retained!(ad, g, q, data)
    previous = saved.terms
    expected = copy(previous)
    for d in (Float64[], Float64[], repeat(data, 3), repeat(-data, 3), data)
        before = SWEEPS[]
        value, grad, kept = ad_value_gradient_and_retained(ad, other, d)
        @test SWEEPS[] == before + 1
        @test previous ≈ expected
        previous = kept.terms
        expected = -(d .- other[1]).^2 ./ 2
        @test previous ≈ expected
        @test value ≈ sum(kept.terms) - other[1]^2 / 2
        @test only(grad) ≈ sum(d .- other[1]) - other[1]
    end
    check_reuse(ad, g, q, data)
    @test previous ≈ expected
    @test saved.terms ≈ -(data .- q[1]).^2 ./ 2
end

# No active cache slot. The retained scalar and an inactive port come
# from different boxes and must both describe this call.
@kernel simple(q::Vector{Float64}, data::Vector{Float64}) = begin
    scale = q[1]^2
    total = scale * sum(data)
end

@testset "retained scalar and inactive input" begin
    q, data = [0.5], [3.0, 4.0]
    k = prepare_nonallocating(simple, q, data; have = (:q, :data),
                              want = (:total, :data, :scale))
    ad = prepare_ad(k, BACKEND, q, data; active = :q, retain = (:scale, :data))
    for (x, d) in ((q, data), ([-1.0], [1.0, 2.0]))
        value, gradient, result = ad_value_gradient_and_retained(ad, x, d)
        @test value ≈ x[1]^2 * sum(d)
        @test only(gradient) ≈ 2 * x[1] * sum(d)
        @test result == (; scale = x[1]^2, data = d)
        @test !Base.mightalias(result.data, d)
    end
end
end
