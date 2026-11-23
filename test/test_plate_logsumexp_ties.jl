module PlateLogSumExpTieTests
using Test, ReactiveKernels, Enzyme
using LogExpFunctions: logsumexp

@kernel shifted_scores(offsets::Vector{Float64}, slopes::Vector{Float64}, a::Float64) = begin
    scores = plate(offsets, slopes, Ref(a)) do offset, slope, a
        offset + slope * a
    end
    return logsumexp(scores)
end

@kernel shifted_scores32(offsets::Vector{Float32}, slopes::Vector{Float32}, a::Float32) = begin
    scores = plate(offsets, slopes, Ref(a)) do offset, slope, a
        offset + slope * a
    end
    return logsumexp(scores)
end

function counted_scores(offsets, slopes, counts, a)
    T = eltype(offsets)
    state = ReactiveKernels._plate_total_seed(logsumexp, T, offsets)
    for i in eachindex(offsets, slopes, counts)
        state = ReactiveKernels._plate_logsum_step(state, offsets[i] + slopes[i]*a, counts[i])
    end
    ReactiveKernels._plate_total_value(state)
end

@testset "streamed log-sum-exp retains the mass of large finite ties" begin
    k = prepare(shifted_scores)
    offsets, slopes = fill(1e20, 3), [1.0, -1.0, -1.0]
    # The binary fold rounded log(2) away at the second cell, so the third
    # cell received half the derivative and the result was -0.5.
    @test k(offsets, slopes, 0.0) == logsumexp(offsets)
    d(o, s) = last(Enzyme.gradient(Enzyme.Reverse, k, Enzyme.Const(o), Enzyme.Const(s), 0.0))
    @test d(offsets, slopes) ≈ sum(slopes) / 3
    for (o, s, want) in ((Float64[], Float64[], 0.0), ([2.0], [-1.0], -1.0),
            ([-Inf, -Inf], [2.0, -1.0], 0.0), ([Inf, Inf], [2.0, -1.0], 2.0),
            ([-Inf, 1.0, 1.0], [7.0, 2.0, -1.0], 0.5),
            ([NaN, 1.0], [2.0, -1.0], 0.0), ([0.0, -40.0], [1.0, -1.0], 1.0))
        @test isequal(k(o, s, 0.0), logsumexp(o))
        @test d(o, s) ≈ want
    end
end

@testset "finite scores and retained mass in both machine float types" begin
    for (T, spec) in ((Float32, shifted_scores32), (Float64, shifted_scores))
        k = prepare(spec)
        for o in (T[8], T[-60, -14, -2, 8], T[8, -2, -14, -60], fill(T(1e20), 3))
            s = T[isodd(i) ? -1 : 2 for i in eachindex(o)]
            expected = logsumexp(o)
            # Different orders of summation round the positive exponential
            # mass differently. Allow two ulps in the rounded log total.
            @test k(o, s, zero(T)) ≈ expected atol=2eps(expected) rtol=0
            weights = exp.(o .- maximum(o))
            g = last(Enzyme.gradient(Enzyme.Reverse, k, Enzyme.Const(o), Enzyme.Const(s), zero(T)))
            @test g ≈ sum(weights .* s) / sum(weights) atol=4eps(T) rtol=4eps(T)
        end
        # The maximum first arrives after another group and is tied across
        # two groups with distinct slopes. Each representative carries copies.
        offsets = T[0, 0, 8, 8, 8, 8, 8]
        slopes = T[1, 1, 2, 2, 2, -1, -1]
        grouped = prepare(spec; bound=(; offsets, slopes), exemplars=(zero(T),))
        weights = exp.(offsets .- maximum(offsets))
        expected = logsumexp(offsets)
        derivative = sum(weights .* slopes) / sum(weights)
        @test grouped(zero(T)) ≈ expected atol=2eps(expected) rtol=0
        @test only(Enzyme.gradient(Enzyme.Reverse, grouped, zero(T))) ≈
            derivative atol=4eps(T) rtol=4eps(T)
        o, s, counts = T[0,8,8], T[1,2,-1], [2,3,2]
        @test counted_scores(o, s, counts, zero(T)) ≈ expected atol=2eps(expected) rtol=0
        @test last(Enzyme.gradient(Enzyme.Reverse, counted_scores, Enzyme.Const(o),
            Enzyme.Const(s), Enzyme.Const(counts), zero(T))) ≈ derivative atol=4eps(T) rtol=4eps(T)
    end
end

materialized_scores(o, s, a) = logsumexp(o .+ s .* a)

@testset "log-sum-exp error across score magnitudes and cell counts" begin
    for (T, spec) in ((Float32, shifted_scores32), (Float64, shifted_scores))
        streamed = prepare(spec)
        for n in (2, 3, 5, 318), exponent in (0, 20, 40, 50), sign in (-1, 1)
            shift = ldexp(T(sign), exponent)
            a = zero(T)
            # The first stream has distinct slopes even where the type rounds
            # the offsets onto a tie. The bound stream has at least two copies
            # per group on average, so it exercises the counted reducer.
            for grouped in (false, true)
                classes = grouped ? min(3, n ÷ 2) : 3
                ids = mod1.(1:n, classes)
                offsets = shift .+ getindex.(Ref(T[-2, 0, 0]), ids)
                slopes = getindex.(Ref(T[1, -1, 2]), ids)
                reference = materialized_scores(offsets, slopes, a)
                dref = last(Enzyme.gradient(Enzyme.Reverse, materialized_scores,
                    Enzyme.Const(offsets), Enzyme.Const(slopes), a))
                if grouped
                    k = prepare(spec; bound=(; offsets, slopes), exemplars=(a,))
                    reducer = ReactiveKernels._plate_repeated_logsumexp
                    @test any(r -> r.op === reducer, k.plan.recipes) ||
                          any(==(reducer), ReactiveKernels._kernel_ops(k))
                    value = k(a)
                    gradient = only(Enzyme.gradient(Enzyme.Reverse, k, a))
                else
                    value = streamed(offsets, slopes, a)
                    gradient = last(Enzyme.gradient(Enzyme.Reverse, streamed,
                        Enzyme.Const(offsets), Enzyme.Const(slopes), a))
                end
                # Absolute bounds depend on precision and addition count, never
                # on the common shift. At large shifts the values must coincide.
                tol = max(8, n) * eps(T)
                @test abs(value - reference) <= tol
                @test abs(gradient - dref) <= tol * maximum(abs, slopes)
            end
        end
    end
end
end
