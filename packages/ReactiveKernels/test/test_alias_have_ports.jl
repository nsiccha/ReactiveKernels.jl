using ReactiveKernels
using DifferentiationInterface: AutoEnzyme
using Enzyme
using Test

# `effect = scaled` collapses the two names into one value whose class root is
# `scaled` (`_kernel_alias!`). Selected as a HAVE by either name, the planned
# boundary holds that root, so it reports `:scaled`; a later call on the
# prepared kernel must accept every name `prepare` accepted for it (snag
# `vectorize-refuse-48a679df`).
@kernel alias_have_source(z::Vector{Float64}, tau::Float64) = begin
    scaled::Vector{Float64} = z .* tau
    effect = scaled
    total::Float64 = tau * sum(abs2, effect)
    pointwise::Vector{Float64} = 2 .* effect
    return (total, pointwise)
end

@kernel alias_plate_source(x::Float64, scale::Float64) = begin
    shifted::Float64 = x + 1.0
    y = shifted
    term::Float64 = scale * y^2
    return term
end

@testset "a HAVE port named by its alias" begin
    effects = reshape(collect(1.0:6.0), 3, 2)
    expected_totals = [2.0 * sum(abs2, effects[:, i]) for i in 1:2]
    check(kernel) = begin
        totals, pointwise = kernel(effects, 2.0)
        totals == expected_totals && pointwise == 2 .* effects
    end

    scalar = prepare(alias_have_source; have = (:effect, :tau),
                     want = (:total, :pointwise))
    @test first(inputs(scalar)).name === :scaled
    for name in (:effect, :scaled)
        @test check(vectorize(scalar; batched = name))
        @test check(vectorize(scalar; batched = name, reuse = true))
        @test check(vectorize(scalar; batched = name,
                              schedule = NativeScheduling(chunk_size = 1, workers = 2)))
        @test check(replica(scalar; batched = name))
        @test check(prepare_batched(alias_have_source; batched = name,
                                    have = (:effect, :tau), want = (:total, :pointwise)))
        @test batched_ports(vectorize(scalar; batched = name)) == (:scaled,)
    end
    # Both names are one port.
    @test_throws ArgumentError vectorize(scalar; batched = (:effect, :scaled))
    @test_throws ArgumentError replica(scalar; batched = (:effect, :scaled))
    @test_throws ArgumentError vectorize(scalar; batched = :missing)

    # A bound preparation keeps its position drivers for later bindings
    # (`bound_vectorize.jl`); both names select the same kept driver.
    for name in (:effect, :scaled), tau in (2.0, 3.0)
        bound = prepare(alias_have_source; have = (:effect, :tau),
                        want = (:total, :pointwise), bound = (; tau))
        totals, pointwise = vectorize(bound; batched = name)(effects)
        @test totals == [tau * sum(abs2, effects[:, i]) for i in 1:2]
        @test pointwise == 2 .* effects
    end

    # `plate` reads its batched ports through the same resolution.
    for name in (:y, :shifted)
        summed = plate(alias_plate_source; have = (:y, :scale), want = :term,
                       batched = name)
        @test summed([1.0, 2.0], 3.0) == 3.0 * (1.0 + 4.0)
    end

    # `prepare_ad`'s active port, and its replica's batched port, resolve
    # the alias the same way.
    total = prepare(alias_have_source; have = (:effect, :tau), want = :total)
    effect = [1.0, -2.0, 0.5]
    for name in (:effect, :scaled)
        prepared = prepare_ad(total, AutoEnzyme(mode = Enzyme.Reverse), effect, 2.0;
                              active = name)
        value, gradient = ad_value_and_gradient(prepared, effect, 2.0)
        @test value == 2.0 * sum(abs2, effect)
        @test gradient ≈ 4.0 .* effect
        values, gradients = replica(prepared; batched = name)(effects, 2.0)
        @test values ≈ expected_totals
        @test gradients ≈ 4.0 .* effects
        @test ad_gradient(replica(prepared; batched = name), effects, 2.0) == gradients
    end
end
