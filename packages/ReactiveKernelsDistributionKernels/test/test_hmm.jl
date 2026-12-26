using Test, ReactiveKernels, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    hmm_logdensity, normal_hmm_logdensity, exponential_hmm_logdensity,
    hmm_log_weights_logdensity, normal_hmm_log_weights_logdensity,
    exponential_hmm_log_weights_logdensity
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    hmm_state_posterior, normal_hmm_state_posterior, exponential_hmm_state_posterior,
    hmm_log_weights_state_posterior, normal_hmm_log_weights_state_posterior,
    exponential_hmm_log_weights_state_posterior, hmm_state_posterior_name,
    draw_hmm_states, draw_hmm_states!
using Random: Xoshiro
using Distributions: Exponential, Normal, logpdf
import DifferentiationInterface as DI
import Enzyme
import MutatingFunctions

@testset "Normal emission shared scale guard" begin
    DK = ReactiveKernelsDistributionKernels.DistributionKernelSources
    emissions = prepare(DK._normal_hmm_log_emissions)
    scalar = prepare(DK.normal.logpdf)
    at(x, k, s, t) = x[min(k, size(x, 1)), min(s, size(x, 2)), min(t, size(x, 3))]
    function reference(y, locations, scales, K)
        result = zeros(promote_type(eltype(y), eltype(locations), eltype(scales)),
                       size(y, 1), K)
        for k in 1:K, t in axes(y, 1)
            value = zero(eltype(result))
            for s in axes(y, 2)
                value += scalar(at(locations, k, s, t), at(scales, k, s, t), y[t, s])
            end
            result[t, k] = value
        end
        result
    end
    for T in (0, 1, 5, 37), K in (1, 3), S in (1, 2)
        y = [sin(t + s) for t in 1:T, s in 1:S]
        locations = [0.2k - s for k in 1:K, s in 1:S]
        for scales in (0.7, 0.0, -0.0, Inf, NaN, fill(0.7, K),
                       fill(0.7, 1, S), fill(0.7, K, S, max(T, 1)))
            @test isequal(emissions(y, locations, scales, K),
                          reference(y, locations, scales, K))
        end
    end
    y = [0.0 1.0; 0.25 -1.0; 0.0 1.0]
    locations = [0.0 1.0; 0.5 -0.5]
    for scales in ([0.7 1.3], [0.0 1.3], [-0.0 1.3])
        @test isequal(emissions(y, locations, scales, 2),
                      reference(y, locations, scales, 2))
    end
    @test_throws DomainError emissions(y, locations, [-1.0 1.0], 2)
    @test_throws DimensionMismatch emissions(y, locations, zeros(2, 3), 2)
    @test emissions(zeros(0, 2), locations, [-1.0 1.0], 2) == zeros(0, 2)

    # The same program keeps both lazy arms, independent of bound values and
    # lengths; the loop bodies are fixed by the authored branch, not the data.
    bound = [prepare(DK._normal_hmm_log_emissions;
                 bound=(observed=zeros(T, 2), scales, K=2))
             for T in (0, 3, 37), scales in ([0.7 1.3], [0.0 1.3])]
    @test allequal(typeof.(bound))
    @test allequal(code_expr.(bound))

    scales = [0.7 1.3]
    for target in (:locations, :scales)
        losses = let observed=y, kernel=emissions, oracle=reference
            ((loc, scl) -> sum(kernel(observed, loc, scl, 2)),
             (loc, scl) -> sum(oracle(observed, loc, scl, 2)))
        end
        gradients = map(losses) do loss
            g = zero(target === :locations ? locations : scales)
            args = target === :locations ?
                (Enzyme.Duplicated(locations, g), Enzyme.Const(scales)) :
                (Enzyme.Const(locations), Enzyme.Duplicated(scales, g))
            Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(loss), Enzyme.Active, args...)
            g
        end
        @test gradients[1] ≈ gradients[2] rtol=1e-12
    end
end

# Independent oracle: sum the joint density over every state path, in
# 512-bit arithmetic. `step_weight(i, j, t)` weighs the move into step t.
hmm_path_reference(log_emissions, step_weight, initial) =
    setprecision(BigFloat, 512) do
        hmm_log_path_reference(log_emissions,
            (i, j, t) -> log(big(step_weight(i, j, t))), log.(big.(initial)))
    end

# The same sum from log weights, exponentiated only in 512-bit arithmetic, so
# a weight below Float64's smallest positive number still counts.
function hmm_log_path_reference(log_emissions, log_step_weight, log_initial)
    setprecision(BigFloat, 512) do
        T, K = size(log_emissions)
        T == 0 && return big(0.0)
        total = big(0.0)
        for path in Iterators.product(ntuple(_ -> 1:K, T)...)
            p = exp(big(log_initial[path[1]]) + big(log_emissions[1, path[1]]))
            for t in 2:T
                p *= exp(big(log_step_weight(path[t - 1], path[t], t)) +
                    big(log_emissions[t, path[t]]))
            end
            total += p
        end
        log(total)
    end
end

function rand_stochastic(K, seed)
    raw = [abs(sin(seed * 7 + 3i + j)) + 0.05 for i in 1:K, j in 1:K]
    raw ./ sum(raw; dims = 2)
end

@testset "forward algorithm against state-path enumeration" begin
    law = prepare(hmm_logdensity)
    log_emissions = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1;
        -0.9 -0.9 -0.2; -1.5 -0.1 -3.0]
    transition = [0.7 0.2 0.1; 0.1 0.8 0.1; 0.3 0.3 0.4]
    initial = [0.5, 0.3, 0.2]
    reference = hmm_path_reference(log_emissions, (i, j, t) -> transition[i, j],
        initial)
    @test law(log_emissions, transition, initial) ≈ reference rtol=1e-13

    # Unnormalized initial weights and structural zeros are used as given.
    zeroed = [0.6 0.4 0.0; 0.0 0.5 0.5; 0.2 0.0 0.8]
    @test law(log_emissions, zeroed, ones(3)) ≈
        hmm_path_reference(log_emissions, (i, j, t) -> zeroed[i, j], ones(3)) rtol=1e-13

    # A third axis indexes the move into step t at t - 1; singleton axes
    # broadcast, so a states × 1 × (steps - 1) array weighs the move by the
    # previous state only.
    varying = cat((rand_stochastic(3, seed) for seed in 1:4)...; dims = 3)
    @test law(log_emissions, varying, initial) ≈
        hmm_path_reference(log_emissions, (i, j, t) -> varying[i, j, t - 1],
            initial) rtol=1e-13
    previous_only = reshape([0.2 0.5 0.3 0.9; 0.7 0.1 0.6 0.05; 0.1 0.4 0.1 0.05],
        3, 1, 4)
    @test law(log_emissions, previous_only, initial) ≈
        hmm_path_reference(log_emissions, (i, j, t) -> previous_only[i, 1, t - 1],
            initial) rtol=1e-13

    # One step is the initial-weighted mixture; an empty sequence has density 1.
    @test law(log_emissions[1:1, :], transition, initial) ≈
        log(sum(initial .* exp.(log_emissions[1, :]))) rtol=1e-14
    @test law(zeros(0, 3), transition, initial) == 0.0
    # An observation impossible under every state has log density -Inf.
    impossible = copy(log_emissions)
    impossible[3, :] .= -Inf
    @test law(impossible, transition, initial) == -Inf

    @test_throws DimensionMismatch law(log_emissions, transition, [0.5, 0.5])
    @test_throws DimensionMismatch law(log_emissions, transition[1:2, :], initial)
    @test_throws DimensionMismatch law(log_emissions, varying[:, :, 1:3], initial)
end

@testset "one scan step per step of the series" begin
    DK = ReactiveKernelsDistributionKernels.DistributionKernelSources
    steps = (prepare(DK._hmm_by_step), prepare(DK._hmm_log_weights_by_step))
    laws = (prepare(hmm_logdensity), prepare(hmm_log_weights_logdensity))
    for K in 1:3, T in (0, 1, 2, 6)
        log_emissions = [-3abs(sin(1.7t + 2.3k)) for t in 1:T, k in 1:K]
        initial = [0.2 + abs(cos(k)) for k in 1:K]
        moves = max(T - 1, 1)
        zeroed = rand_stochastic(K, 2)
        zeroed[:, 1] .= 0
        ruled_out = copy(log_emissions)
        ruled_out[1:min(T, 1), 1] .= -Inf
        for transition in (rand_stochastic(K, 1), zeroed, fill(0.3, K, 1), fill(0.2, 1, K),
                cat((rand_stochastic(K, seed) for seed in 1:moves)...; dims = 3),
                reshape([abs(sin(i + 2t)) + 0.01 for i in 1:K, t in 1:moves], K, 1, :),
                1e-300 .* rand_stochastic(K, 1), 1e250 .* rand_stochastic(K, 1)),
                emissions in (log_emissions, ruled_out)
            @test steps[1](emissions, transition, initial) ≈
                laws[1](emissions, transition, initial) rtol=1e-13
            args = (emissions, log.(transition), log.(initial))
            @test steps[2](args...) ≈ laws[2](args...) rtol=1e-13
        end
    end
    # Weights that lie more than exp(745) apart.
    apart = [0.0 -800.0 -5.0; -900.0 0.0 -3.0; 0.0 -1.0 -760.0; -2.0 -2.0 -2.0]
    moves = [0.0 0.5 0.5; 0.3 0.0 0.7; 1.0 0.0 0.0]
    for initial in ([1.0, 0.0, 0.0], [1.0, 1e-300, 1.0])
        @test steps[1](apart, moves, initial) ≈ laws[1](apart, moves, initial) rtol=1e-13
    end
    for by_step in steps
        @test_throws DimensionMismatch by_step(zeros(3, 2), zeros(3, 3), zeros(2))
    end
    # Prepared laws keep the passes that store their steps in a history.
    for kernel in (hmm_logdensity, hmm_log_weights_logdensity)
        @test all(r -> r.cost < 100, ReactiveKernels.plan(kernel).recipes)
    end
end

@testset "forward derivatives: finite ties and a shared incoming term" begin
    law = prepare(hmm_logdensity)
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    # Identical states tie every pair of predecessor terms. The derivative of
    # the log density in a log emission is that state's posterior probability,
    # exactly 1/2 here.
    tied, uniform = zeros(5, 2), fill(0.5, 2, 2)
    op = prepare_ad(law, backend, tied, uniform, ones(2); active = :log_emissions)
    @test ad_gradient(op, tied, uniform, ones(2)) ≈ fill(0.5, 5, 2) rtol=1e-14

    # A singleton destination axis: every state of a step receives one shared
    # incoming term. Reverse gradients against central differences.
    log_emissions = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1;
        -0.9 -0.9 -0.2; -1.5 -0.1 -3.0]
    previous_only = reshape([0.2 0.5 0.3 0.9; 0.7 0.1 0.6 0.05; 0.1 0.4 0.1 0.05],
        3, 1, 4)
    initial = [0.5, 0.3, 0.2]
    step = 1e-6
    for (active, position) in ((:log_emissions, 1), (:transition, 2), (:initial, 3))
        args = (log_emissions, previous_only, initial)
        op = prepare_ad(law, backend, args...; active)
        gradient = ad_gradient(op, args...)
        for i in eachindex(args[position])
            plus, minus = map(copy, args), map(copy, args)
            plus[position][i] += step
            minus[position][i] -= step
            @test gradient[i] ≈ (law(plus...) - law(minus...)) / (2step) rtol=1e-6 atol=1e-8
        end
    end
end


# With two or more states the probability laws weigh each step in
# probability space and fall back to the log-space fold where a weight may have
# underflowed. Against the log-weights law at the logarithms of the
# weights (the same paths, summed in log space): values to 1e-12 relative and
# Enzyme Reverse gradients to 1e-10, where that law's gradient is finite (at a
# zero weight its log is -Inf, and the derivative of its logarithm is not).
@testset "probability steps against the log-space fold" begin
    law = prepare(hmm_logdensity)
    twin = prepare(hmm_log_weights_logdensity)
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    # One gradient for all cases of the same sizes.
    prepared = Dict{Any,Any}()
    gradients(f, args) = map(((:log_emissions, 1), (:transition, 2), (:initial, 3))) do (active, position)
        f === law || (active = (:log_emissions, :log_transition, :log_initial)[position])
        gradient = get!(prepared, (f === law, active, size.(args), typeof.(args))) do
            prepare_ad(f, backend, args...; active)
        end
        copy(ad_gradient(gradient, args...))
    end
    function agrees(log_emissions, transition, initial)
        expected = twin(log_emissions, log.(transition), log.(initial))
        value = law(log_emissions, transition, initial)
        isfinite(expected) || return isequal(value, expected)
        isapprox(value, expected; rtol = 1e-12) || return false
        ours = gradients(law, (log_emissions, transition, initial))
        theirs = gradients(twin, (log_emissions, log.(transition), log.(initial)))
        # d/dw of f(log w) is f'(log w) / w.
        theirs = (theirs[1], theirs[2] ./ transition, theirs[3] ./ initial)
        all(zip(ours, theirs)) do (a, b)
            all(i -> !isfinite(b[i]) || isapprox(a[i], b[i]; rtol = 1e-10, atol = 1e-12),
                eachindex(a, b))
        end
    end
    for K in (1, 2, 3), T in (0, 1, 2, 7), seed in 1:2
        log_emissions = [-3abs(sin(seed + 1.7t + 2.3k)) for t in 1:T, k in 1:K]
        initial = [0.2 + abs(cos(seed + k)) for k in 1:K]
        @test agrees(log_emissions, rand_stochastic(K, seed), initial)
        @test agrees(log_emissions, fill(1 / K, K, K), ones(K))
        T >= 2 || continue
        @test agrees(log_emissions,
            cat((rand_stochastic(K, seed + s) for s in 1:(T - 1))...; dims = 3), initial)
        @test agrees(log_emissions,
            reshape([abs(sin(seed + i + 2s)) + 0.01 for i in 1:K, s in 1:(T - 1)],
                K, 1, T - 1), initial)
        K >= 2 || continue
        # Structural zeros, a state the second step rules out, and a zero
        # initial weight.
        zeroed = rand_stochastic(K, seed)
        zeroed[1, 2] = zeroed[2, 1] = 0.0
        @test agrees(log_emissions, zeroed, initial)
        ruled_out = copy(log_emissions)
        ruled_out[2, 1] = -Inf
        @test agrees(ruled_out, zeroed, initial)
        @test agrees(log_emissions, rand_stochastic(K, seed), [0.0; initial[2:end]])
    end
    # Finite ties keep the softmax derivative.
    @test agrees(zeros(5, 3), fill(1 / 3, 3, 3), ones(3))

    # Log weights more than 745 apart: exp of their difference underflows, and
    # the leading state cannot move into the first destination, so that
    # destination's shifted sum is zero and takes the log-space fold.
    log_emissions = [0.0 -800.0 -5.0; -900.0 0.0 -3.0; 0.0 -1.0 -760.0; -2.0 -2.0 -2.0]
    moves = [0.0 0.5 0.5; 0.3 0.0 0.7; 1.0 0.0 0.0]
    for initial in ([1.0, 0.0, 0.0], [1.0, 1e-300, 1.0])
        @test isfinite(law(log_emissions, moves, initial))
        @test agrees(log_emissions, moves, initial)
        @test law(log_emissions, moves, initial) ≈ hmm_path_reference(log_emissions,
            (i, j, t) -> moves[i, j], initial) rtol=1e-13
    end

    # Two states. The first loses its weight to underflow and leads again
    # later: nothing moves into it, so no later step restores what a dropped
    # weight would have lost, and the whole pass takes the log-space fold.
    underflowing = [0.0 0.0; -900.0 0.0; 0.0 -700.0; 0.0 -700.0; 0.0 -1.0]
    one_way = [1.0 0.0; 0.0 1.0]
    for moves in (one_way, [1.0 0.0; 1e-3 0.999], [0.9 0.1; 0.0 1.0])
        @test law(underflowing, moves, [0.5, 0.5]) ≈ hmm_path_reference(underflowing,
            (i, j, t) -> moves[i, j], [0.5, 0.5]) rtol=1e-13
        @test agrees(underflowing, moves, [0.5, 0.5])
    end
    # The same emissions with moves both ways, where dropping it is harmless.
    @test agrees(underflowing, [0.7 0.3; 0.2 0.8], [0.6, 0.4])
    # A zero of the model is no lost weight: a chain that only moves forward,
    # started in its first state.
    @test agrees([-1.0 -2.0; -3.0 -0.5; -2.0 -0.1], [0.8 0.2; 0.0 1.0], [1.0, 0.0])
    @test agrees([-1.0 -2.0; -3.0 -0.5; -2.0 -0.1], one_way, [0.0, 1.0])
    # Weights are used as given, so their products can leave Float64's range
    # in either direction.
    for scale in (1e-320, 1e-300, 1e-40, 1e40, 1e250)
        moves = scale .* [0.7 0.3; 0.2 0.8]
        @test law(underflowing, moves, [0.6, 0.4]) ≈
            law(underflowing, [0.7 0.3; 0.2 0.8], [0.6, 0.4]) + 4log(scale) rtol=1e-4
        scale >= 1e-300 && @test agrees(underflowing, moves, [0.6, 0.4])
    end
    # Long enough to rescale many times, with either state ahead.
    long = [-0.5(3sin(t) - (-1)^k)^2 for t in 1:3000, k in 1:2]
    @test agrees(long, [0.7 0.3; 0.2 0.8], [0.6, 0.4])
    @test agrees(long, 0.01 .* [0.7 0.3; 0.2 0.8], [0.6, 0.4])
    # Impossible under one state, then under both.
    @test agrees([0.0 -Inf; -Inf 0.0; -1.0 -2.0], [0.7 0.3; 0.2 0.8], [0.6, 0.4])
    @test law([0.0 -1.0; -Inf -Inf; -1.0 -2.0], [0.7 0.3; 0.2 0.8], [0.6, 0.4]) == -Inf
    @test isnan(law([0.0 -1.0; NaN -1.0], [0.7 0.3; 0.2 0.8], [0.6, 0.4]))

    # Once prepared, the two-state pass allocates nothing.
    # Typed arguments: without them Julia 1.10 boxes the result and counts the box.
    allocated(f::F, args::Vararg{Any,N}) where {F,N} = @allocated f(args...)
    args = (long, [0.7 0.3; 0.2 0.8], [0.6, 0.4])
    kernel = prepare_nonallocating(hmm_logdensity, args...;
        have = (:log_emissions, :transition, :initial))
    gradient_operator = prepare_ad(kernel, backend, args...; active = :log_emissions)
    destination = zero(long)
    for _ in 1:2
        kernel(args...)
        ad_value_and_gradient!(gradient_operator, destination, args...)
    end
    @test allocated(kernel, args...) == 0
    @test allocated(ad_value_and_gradient!, gradient_operator, destination, args...) == 0

    # A weight whose logarithm would throw still throws.
    @test_throws DomainError law(zeros(3, 2), [1.2 -0.2; 0.5 0.5], [0.5, 0.5])
    @test_throws DomainError law(zeros(3, 2), [0.8 0.2; 0.5 0.5], [-0.5, 0.5])

    # State and step counts select a pass at runtime; neither scan's body
    # grows with the data, including across the small-state boundary.
    bound = [prepare(hmm_logdensity; bound = (log_emissions = zeros(T, K),))
             for T in (0, 3, 37), K in (1, 2, 3, 7)]
    @test allequal(code_expr.(bound))
end

@testset "family emission laws" begin
    transition = [0.8 0.2; 0.3 0.7]
    initial = [0.4, 0.6]
    y = [0.3, 2.9, 3.1, 0.2, -0.1]
    normal_law = prepare(normal_hmm_logdensity)
    mu, sigma = [0.0, 3.0], [1.0, 0.5]
    emissions = [logpdf(Normal(mu[k], sigma[k]), y[t]) for t in eachindex(y), k in 1:2]
    reference = hmm_path_reference(emissions, (i, j, t) -> transition[i, j], initial)
    @test normal_law(y, mu, sigma, transition, initial) ≈ reference rtol=1e-13
    @test normal_law(y, mu, 1.0, transition, initial) ≈ hmm_path_reference(
        [logpdf(Normal(mu[k], 1), y[t]) for t in eachindex(y), k in 1:2],
        (i, j, t) -> transition[i, j], initial) rtol=1e-13

    # Two streams, independent given the state: states × streams locations
    # and one shared scale per stream.
    streams = hcat(y, [1.0, 0.3, 0.7, 0.2, 1.4])
    locations = [0.0 1.2; 3.0 0.1]
    scales = [0.7 1.3]
    two_stream = [sum(logpdf(Normal(locations[k, s], scales[s]), streams[t, s])
        for s in 1:2) for t in 1:5, k in 1:2]
    @test normal_law(streams, locations, scales, transition, ones(2)) ≈
        hmm_path_reference(two_stream, (i, j, t) -> transition[i, j], ones(2)) rtol=1e-13

    # Locations that change with the step use the third axis.
    by_step = reshape([0.1t + 3.0 * (k - 1) for k in 1:2, t in 1:5], 2, 1, 5)
    varying = [logpdf(Normal(by_step[k, 1, t], sigma[k]), y[t]) for t in 1:5, k in 1:2]
    @test normal_law(y, by_step, sigma, transition, initial) ≈
        hmm_path_reference(varying, (i, j, t) -> transition[i, j], initial) rtol=1e-13

    exponential_law = prepare(exponential_hmm_logdensity)
    positive = abs.(streams)
    rate_scales = [2.0 0.5; 0.7 1.4]
    exponential_emissions = [sum(logpdf(Exponential(rate_scales[k, s]), positive[t, s])
        for s in 1:2) for t in 1:5, k in 1:2]
    @test exponential_law(positive, rate_scales, transition, ones(2)) ≈
        hmm_path_reference(exponential_emissions, (i, j, t) -> transition[i, j],
            ones(2)) rtol=1e-13

    @test_throws DimensionMismatch normal_law(y, [0.0, 1.0, 2.0], sigma,
        transition, initial)
    @test_throws DimensionMismatch normal_law(streams, locations, [0.7 1.3 2.0],
        transition, initial)

    # Native Enzyme Reverse through the emission plate and the forward scan.
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    op = prepare_ad(normal_law, backend, y, mu, sigma, transition, initial;
        active = :locations)
    gradient = ad_gradient(op, y, mu, sigma, transition, initial)
    step = 1e-6
    for k in 1:2
        plus, minus = copy(mu), copy(mu)
        plus[k] += step
        minus[k] -= step
        expected = (normal_law(y, plus, sigma, transition, initial) -
            normal_law(y, minus, sigma, transition, initial)) / (2step)
        @test gradient[k] ≈ expected rtol=1e-6
    end
    op = prepare_ad(normal_law, backend, y, mu, sigma, transition, initial;
        active = :transition)
    gradient = ad_gradient(op, y, mu, sigma, transition, initial)
    plus, minus = copy(transition), copy(transition)
    plus[1, 2] += step
    minus[1, 2] -= step
    expected = (normal_law(y, mu, sigma, plus, initial) -
        normal_law(y, mu, sigma, minus, initial)) / (2step)
    @test gradient[1, 2] ≈ expected rtol=1e-6

    # Each scale's log is taken once, before the emission plate, and reaches
    # the cells through the family objects' `log_scale` port: no cell takes it.
    for law in (normal_law, exponential_law)
        emission = only(filter(r -> r.op isa ReactiveKernels._AuthoredPlateOp,
                               law.plan.recipes))
        @test !any(r -> occursin("log(scale)", string(r.source)),
                   plate_body(emission).recipes)
    end
    for (law, args) in ((normal_law, (streams, locations, scales, transition, ones(2))),
                        (exponential_law, (positive, rate_scales, transition, ones(2))))
        op = prepare_ad(law, backend, args...; active = :scales)
        gradient = ad_gradient(op, args...)
        scale_values = args[end - 2]
        for index in eachindex(scale_values)
            plus, minus = copy(scale_values), copy(scale_values)
            plus[index] += step
            minus[index] -= step
            expected = (law(args[1:end - 3]..., plus, args[end - 1:end]...) -
                law(args[1:end - 3]..., minus, args[end - 1:end]...)) / (2step)
            @test gradient[index] ≈ expected rtol=1e-6
        end
    end
    # An empty sequence still takes no log: an invalid scale is never read.
    @test normal_law(Float64[], mu, [-1.0, 0.5], transition, initial) == 0.0
    @test exponential_law(Float64[], [-1.0, 0.5], transition, initial) == 0.0
end

# The log-weights laws take the transition and initial weights on the log
# scale: no probability is formed, so a weight below Float64's smallest
# positive number keeps its value. Each probability law sums the same paths as
# its log-weights law at the logarithms of its weights, in probability space,
# so the two agree to rounding.
@testset "log-weight laws" begin
    law = prepare(hmm_log_weights_logdensity)
    log_emissions = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1;
        -0.9 -0.9 -0.2; -1.5 -0.1 -3.0]
    transition = [0.7 0.2 0.1; 0.1 0.8 0.1; 0.3 0.3 0.4]
    initial = [0.5, 0.3, 0.2]
    @test law(log_emissions, log.(transition), log.(initial)) ≈
        hmm_path_reference(log_emissions, (i, j, t) -> transition[i, j], initial) rtol=1e-13
    @test law(log_emissions, log.(transition), log.(initial)) ≈
        prepare(hmm_logdensity)(log_emissions, transition, initial) rtol=1e-14

    # A per-step log-softmax over the previous state (states × 1 × (steps - 1)),
    # with unnormalized initial log weights, as an input-output model states it.
    scores = [0.4 -1.3 2.2 0.1; 1.7 0.3 -0.6 -2.4; -0.8 0.9 0.5 1.1]
    log_softmax = reshape(scores .- log.(sum(exp.(scores); dims = 1)), 3, 1, 4)
    log_initial = [0.3, -1.1, 0.0]
    @test law(log_emissions, log_softmax, log_initial) ≈ hmm_log_path_reference(
        log_emissions, (i, j, t) -> log_softmax[i, 1, t - 1], log_initial) rtol=1e-13
    step_dependent = cat((log.(rand_stochastic(3, seed)) for seed in 1:4)...; dims = 3)
    @test law(log_emissions, step_dependent, log_initial) ≈ hmm_log_path_reference(
        log_emissions, (i, j, t) -> step_dependent[i, j, t - 1], log_initial) rtol=1e-13

    # Weights whose probabilities underflow Float64: every path starts with
    # exp(-800), which is 0.0 as a probability weight.
    tiny_initial = [-800.0, -790.0, -805.0]
    tiny_transition = [0.0 -760.0 -1.0; -2.0 -0.5 -745.0; -0.1 -1.0 -3.0]
    tiny = law(log_emissions, tiny_transition, tiny_initial)
    @test isfinite(tiny)
    @test tiny ≈ hmm_log_path_reference(log_emissions,
        (i, j, t) -> tiny_transition[i, j], tiny_initial) rtol=1e-13
    @test prepare(hmm_logdensity)(log_emissions, exp.(tiny_transition),
        exp.(tiny_initial)) == -Inf

    # -Inf is a structural zero; one step is the initial-weighted mixture and
    # an empty sequence has density 1.
    zeroed = log.([0.6 0.4 0.0; 0.0 0.5 0.5; 0.2 0.0 0.8])
    @test law(log_emissions, zeroed, zeros(3)) ≈ hmm_log_path_reference(
        log_emissions, (i, j, t) -> zeroed[i, j], zeros(3)) rtol=1e-13
    @test law(log_emissions[1:1, :], log.(transition), log_initial) ≈
        log(sum(exp.(log_initial .+ log_emissions[1, :]))) rtol=1e-14
    @test law(zeros(0, 3), log.(transition), log_initial) == 0.0

    # refused: weights whose state count or step count disagrees with the
    # emissions describe a different chain, as for the probability laws above.
    @test_throws DimensionMismatch law(log_emissions, log.(transition), log.([0.5, 0.5]))
    @test_throws DimensionMismatch law(log_emissions, log.(transition[1:2, :]), log_initial)
    @test_throws DimensionMismatch law(log_emissions, log_softmax[:, :, 1:3], log_initial)

    # Family laws: emissions from the RK Normal and Exponential families.
    y = [0.3, 2.9, 3.1, 0.2, -0.1]
    streams = hcat(y, [1.0, 0.3, 0.7, 0.2, 1.4])
    locations, scales = [0.0 1.2; 3.0 0.1], [0.7 1.3]
    log_moves = reshape([0.2 -1.0 -0.3 -2.1; -1.6 -0.4 -1.2 -0.1], 2, 1, 4)
    log_start = [-0.2, -1.7]
    normal_log_law = prepare(normal_hmm_log_weights_logdensity)
    two_stream = [sum(logpdf(Normal(locations[k, s], scales[s]), streams[t, s])
        for s in 1:2) for t in 1:5, k in 1:2]
    @test normal_log_law(streams, locations, scales, log_moves, log_start) ≈
        hmm_log_path_reference(two_stream, (i, j, t) -> log_moves[i, 1, t - 1],
            log_start) rtol=1e-13
    @test normal_log_law(streams, locations, scales, log_moves, log_start) ≈
        prepare(normal_hmm_logdensity)(streams, locations, scales, exp.(log_moves),
            exp.(log_start)) rtol=1e-14
    exponential_log_law = prepare(exponential_hmm_log_weights_logdensity)
    positive, rate_scales = abs.(streams), [2.0 0.5; 0.7 1.4]
    exponential_emissions = [sum(logpdf(Exponential(rate_scales[k, s]), positive[t, s])
        for s in 1:2) for t in 1:5, k in 1:2]
    @test exponential_log_law(positive, rate_scales, log_moves, log_start) ≈
        hmm_log_path_reference(exponential_emissions,
            (i, j, t) -> log_moves[i, 1, t - 1], log_start) rtol=1e-13

    # Native Enzyme Reverse in each log weight, against central differences.
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    step = 1e-6
    for (active, position) in ((:log_transition, 2), (:log_initial, 3))
        args = (log_emissions, log_softmax, log_initial)
        op = prepare_ad(law, backend, args...; active)
        gradient = ad_gradient(op, args...)
        for i in eachindex(args[position])
            plus, minus = map(copy, args), map(copy, args)
            plus[position][i] += step
            minus[position][i] -= step
            @test gradient[i] ≈ (law(plus...) - law(minus...)) / (2step) rtol=1e-6 atol=1e-8
        end
    end
    args = (streams, locations, scales, log_moves, log_start)
    op = prepare_ad(normal_log_law, backend, args...; active = :log_transition)
    gradient = ad_gradient(op, args...)
    for i in eachindex(log_moves)
        plus, minus = copy(log_moves), copy(log_moves)
        plus[i] += step
        minus[i] -= step
        expected = (normal_log_law(streams, locations, scales, plus, log_start) -
            normal_log_law(streams, locations, scales, minus, log_start)) / (2step)
        @test gradient[i] ≈ expected rtol=1e-6 atol=1e-8
    end
end

# The posterior of the state path, enumerated in 512-bit arithmetic: each
# path's weight is the summand of the forward sum. Returns the per-step
# marginals, the filtered marginals (each step given the steps up to it) and
# every path's probability.
function hmm_path_posterior(log_emissions, log_step_weight, log_initial)
    setprecision(BigFloat, 512) do
        T, K = size(log_emissions)
        marginals = zeros(BigFloat, T, K)
        paths = Dict{Vector{Int},BigFloat}()
        total = big(0.0)
        for path in Iterators.product(ntuple(_ -> 1:K, T)...)
            w = exp(big(log_initial[path[1]]) + big(log_emissions[1, path[1]]))
            for t in 2:T
                w *= exp(big(log_step_weight(path[t - 1], path[t], t)) +
                    big(log_emissions[t, path[t]]))
            end
            total += w
            paths[collect(path)] = w
            for t in 1:T
                marginals[t, path[t]] += w
            end
        end
        filtered = zeros(BigFloat, T, K)
        for t in 1:T
            prefix = hmm_log_path_reference(log_emissions[1:t, :], log_step_weight,
                log_initial)
            for k in 1:K
                ends_in_k = big(0.0)
                for path in Iterators.product(ntuple(_ -> 1:K, t)...)
                    path[t] == k || continue
                    w = exp(big(log_initial[path[1]]) + big(log_emissions[1, path[1]]))
                    for s in 2:t
                        w *= exp(big(log_step_weight(path[s - 1], path[s], s)) +
                            big(log_emissions[s, path[s]]))
                    end
                    ends_in_k += w
                end
                filtered[t, k] = ends_in_k / exp(prefix)
            end
        end
        (; marginals = Float64.(marginals ./ total), filtered = Float64.(filtered),
            paths = Dict(p => Float64(w / total) for (p, w) in paths))
    end
end

@testset "state posterior against state-path enumeration" begin
    posterior = prepare(hmm_log_weights_state_posterior)
    log_emissions = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1;
        -0.9 -0.9 -0.2; -1.5 -0.1 -3.0]
    transition = [0.7 0.2 0.1; 0.1 0.8 0.1; 0.3 0.3 0.4]
    zeroed = [0.6 0.4 0.0; 0.0 0.5 0.5; 0.2 0.0 0.8]
    varying = cat((rand_stochastic(3, seed) for seed in 1:4)...; dims = 3)
    previous_only = reshape([0.2 0.5 0.3 0.9; 0.7 0.1 0.6 0.05; 0.1 0.4 0.1 0.05],
        3, 1, 4)
    initial = [0.5, 0.3, 0.2]
    # Full, structurally zero, step-dependent and destination-independent moves,
    # with normalized and all-ones initial weights.
    cases = (
        (transition, (i, j, t) -> transition[i, j], initial),
        (zeroed, (i, j, t) -> zeroed[i, j], ones(3)),
        (varying, (i, j, t) -> varying[i, j, t - 1], initial),
        (previous_only, (i, j, t) -> previous_only[i, 1, t - 1], initial),
    )
    for (weights, move, start) in cases
        reference = hmm_path_posterior(log_emissions, (i, j, t) -> log(move(i, j, t)),
            log.(start))
        value = posterior(log_emissions, log.(weights), log.(start))
        @test value.probabilities ≈ reference.marginals rtol=1e-12
        @test exp.(value.log_filtered) ≈ reference.filtered rtol=1e-12
        @test value.log_transition == log.(weights)
        # The probability twin is the log-weights twin at the logarithms.
        twin = prepare(hmm_state_posterior)(log_emissions, weights, start)
        @test twin.probabilities == value.probabilities
        @test twin.log_filtered == value.log_filtered
    end

    # One step is the initial-weighted posterior; an empty sequence has no
    # states. An impossible observation leaves no posterior.
    one = posterior(log_emissions[1:1, :], log.(transition), log.(initial))
    @test vec(one.probabilities) ≈ initial .* exp.(log_emissions[1, :]) ./
        sum(initial .* exp.(log_emissions[1, :])) rtol=1e-14
    empty = posterior(zeros(0, 3), log.(transition), log.(initial))
    @test size(empty.probabilities) == (0, 3) && size(empty.log_filtered) == (0, 3)
    @test draw_hmm_states(Xoshiro(1), empty) == Int[]
    impossible = copy(log_emissions)
    impossible[3, :] .= -Inf
    @test all(isnan, posterior(impossible, log.(transition), log.(initial)).probabilities)
    @test_throws ArgumentError draw_hmm_states(Xoshiro(1),
        posterior(impossible, log.(transition), log.(initial)))

    @test_throws DimensionMismatch posterior(log_emissions, log.(transition), log.([0.5, 0.5]))
    @test_throws DimensionMismatch posterior(log_emissions, log.(transition[1:2, :]),
        log.(initial))
end

@testset "smoothed probabilities normalize at each step" begin
    smooth = prepare(normal_hmm_state_posterior)
    initial = [0.5, 0.5]
    # Swapping the states leaves the law unchanged. At 5000 steps the
    # sequence likelihood underflows, but each marginal is still one half.
    for n in (1, 500, 5000)
        p = smooth(zeros(n), [-1.0, 1.0], 1.0, [0.9 0.1; 0.1 0.9], initial).probabilities
        @test maximum(abs.(p .- 0.5)) <= 4eps()
    end

    # Each -1500 rounds away separately after -2^64, but their sum does
    # not. Subtracting the final log evidence would underflow both states
    # at the first step, so rescaling those probabilities cannot recover them.
    emissions = repeat([-2.0^64, -1500.0, -1500.0], 1, 2)
    tied = prepare(hmm_state_posterior)(emissions, fill(0.5, 2, 2), initial)
    @test tied.probabilities == fill(0.5, 3, 2)

    # Independent states with equal prior weights make each posterior
    # depend only on its observation. The log odds of state 2 are 2y.
    y = repeat([-1.0, 0.0, 0.5, 2.0], 125)
    p = smooth(y, [-1.0, 1.0], 1.0, fill(0.5, 2, 2), initial).probabilities
    @test maximum(abs.(sum(p; dims = 2) .- 1)) <= 4eps()
    @test p[:, 2] ≈ 1 ./ (1 .+ exp.(-2 .* y)) rtol=1e-12
end

@testset "family state posteriors read the law's arguments" begin
    transition = [0.8 0.2; 0.3 0.7]
    initial = [0.4, 0.6]
    y = [0.3, 2.9, 3.1, 0.2, -0.1]
    mu, sigma = [0.0, 3.0], [1.0, 0.5]
    emissions = [logpdf(Normal(mu[k], sigma[k]), y[t]) for t in eachindex(y), k in 1:2]
    reference = hmm_path_posterior(emissions, (i, j, t) -> log(transition[i, j]),
        log.(initial)).marginals
    @test prepare(normal_hmm_state_posterior)(y, mu, sigma, transition,
        initial).probabilities ≈ reference rtol=1e-12
    @test prepare(normal_hmm_log_weights_state_posterior)(y, mu, sigma,
        log.(transition), log.(initial)).probabilities ≈ reference rtol=1e-12

    positive = [0.4, 2.5, 3.1, 0.2, 0.9]
    scales = [0.5, 2.0]
    exponential_emissions = [logpdf(Exponential(scales[k]), positive[t])
        for t in eachindex(positive), k in 1:2]
    reference = hmm_path_posterior(exponential_emissions,
        (i, j, t) -> log(transition[i, j]), log.(initial)).marginals
    @test prepare(exponential_hmm_state_posterior)(positive, scales, transition,
        initial).probabilities ≈ reference rtol=1e-12
    @test prepare(exponential_hmm_log_weights_state_posterior)(positive, scales,
        log.(transition), log.(initial)).probabilities ≈ reference rtol=1e-12

    # Each law names its twin; nothing else has one.
    laws = (hmm_logdensity, hmm_log_weights_logdensity, normal_hmm_logdensity,
        normal_hmm_log_weights_logdensity, exponential_hmm_logdensity,
        exponential_hmm_log_weights_logdensity)
    twins = (:hmm_state_posterior, :hmm_log_weights_state_posterior,
        :normal_hmm_state_posterior, :normal_hmm_log_weights_state_posterior,
        :exponential_hmm_state_posterior, :exponential_hmm_log_weights_state_posterior)
    @test map(hmm_state_posterior_name, laws) == twins
    @test hmm_state_posterior_name(normal_hmm_state_posterior) === nothing
    @test hmm_state_posterior_name(sum) === nothing
end

@testset "state paths drawn from the exact path posterior" begin
    # Two states over four steps: sixteen paths, each drawn with its
    # enumerated probability.
    log_emissions = [-0.2 -1.0; -1.3 -0.1; -0.7 -0.6; -0.1 -2.0]
    transition = [0.75 0.25; 0.4 0.6]
    initial = [0.3, 0.7]
    reference = hmm_path_posterior(log_emissions, (i, j, t) -> log(transition[i, j]),
        log.(initial)).paths
    value = prepare(hmm_state_posterior)(log_emissions, transition, initial)
    rng = Xoshiro(20261105)
    draws = 200_000
    counts = Dict{Vector{Int},Int}()
    path = zeros(Int, 4)
    for _ in 1:draws
        draw_hmm_states!(rng, path, value)
        counts[copy(path)] = get(counts, path, 0) + 1
    end
    for (p, probability) in reference
        # Four binomial standard deviations around each path's probability.
        @test abs(get(counts, p, 0) / draws - probability) <=
            4 * sqrt(probability * (1 - probability) / draws)
    end
    # The RNG is the only source of randomness.
    @test draw_hmm_states(Xoshiro(5), value) == draw_hmm_states(Xoshiro(5), value)
    # A structural zero is never crossed.
    stay = [1.0 0.0; 0.5 0.5]
    held = prepare(hmm_state_posterior)(log_emissions, stay, [1.0, 0.0])
    @test all(draw_hmm_states(Xoshiro(seed), held) == ones(Int, 4) for seed in 1:50)
    @test_throws DimensionMismatch draw_hmm_states!(Xoshiro(1), zeros(Int, 3), value)
end

@testset "filtered probabilities are normalized beside the law's density" begin
    # The law and its state posterior share one forward kernel: each step's
    # filtered probabilities sum to one, and the law still sums every path.
    log_emissions = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1;
        -0.9 -0.9 -0.2; -1.5 -0.1 -3.0]
    transition = [0.7 0.2 0.1; 0.1 0.8 0.1; 0.3 0.3 0.4]
    initial = [0.5, 0.3, 0.2]
    value = prepare(hmm_state_posterior)(log_emissions, transition, initial)
    density = prepare(hmm_logdensity)(log_emissions, transition, initial)
    last = vec(value.log_filtered[end, :])
    @test sum(exp.(last)) ≈ 1 rtol=1e-14
    @test density ≈ hmm_path_reference(log_emissions, (i, j, t) -> transition[i, j],
        initial) rtol=1e-13
end
