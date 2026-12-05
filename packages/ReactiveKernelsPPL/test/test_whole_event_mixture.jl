module WholeEventMixtureTests
using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    bernoulli_product_mixture_logdensity, binomial_product_mixture_logdensity,
    bernoulli_logit_product_mixture_logdensity
using Distributions: Beta, Bernoulli, Binomial, MixtureModel, Normal, logpdf,
    product_distribution
import DifferentiationInterface as DI
import Enzyme

function independent_logdensity(unconstrained, events, offsets)
    a, raw_weight = unconstrained
    weight = 1 / (1 + exp(-raw_weight))
    likelihood = sum(eachindex(events); init=0.0) do i
        observed = events[i]
        probability = 1 / (1 + exp(-(a + offsets[i])))
        law = MixtureModel([
            product_distribution(Bernoulli.(fill(probability, length(observed)))),
            product_distribution(Bernoulli.(fill(0.35, length(observed))))
        ], [weight, 1 - weight])
        logpdf(law, Int.(observed))
    end
    posterior = logpdf(Normal(), a) + logpdf(Beta(2, 2), weight) +
        log(weight) + log1p(-weight) + likelihood
    (; posterior, likelihood)
end

@testset "whole-event graph mixture inside retained observation cells" begin
    events = [Bool[true, false], Bool[false, false, true]]
    offsets = [0.1, -0.3]
    data = (; events, offsets)
    bound = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        w ~ Beta(2, 2)
        @plate for i in eachindex(events)
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                hcat(fill(1 / (1 + exp(-(a + offsets[i]))), length(events[i])),
                    fill(0.35, length(events[i]))),
                [w, 1 - w])
        end
    end, data; mod=@__MODULE__, conditioned=(:events,)), data)
    built = build_kernel(bound)
    @test !occursin("sampling_logdensity", string(kernel_expr(bound, built.layout)))
    likelihood = prepare_query(built, bound, :likelihood)
    sampler = prepare_sampler(built, bound, [0.2, -0.4];
        backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
    for unconstrained in ([0.2, -0.4], [-0.3, 0.5])
        actual, gradient = sampler_value_and_gradient!(sampler,
            similar(unconstrained), unconstrained)
        expected = independent_logdensity(unconstrained, events, offsets)
        @test actual ≈ expected.posterior rtol=1e-11
        @test likelihood(unconstrained) ≈ expected.likelihood rtol=1e-11
        step = 1e-5
        for i in eachindex(unconstrained)
            plus, minus = copy(unconstrained), copy(unconstrained)
            plus[i] += step
            minus[i] -= step
            target = (independent_logdensity(plus, events, offsets).posterior -
                independent_logdensity(minus, events, offsets).posterior) / (2step)
            @test gradient[i] ≈ target atol=2e-7 rtol=2e-6
        end
    end
end

@testset "whole-event Binomial graph mixture with bound component data" begin
    counts = [0, 1, 2]
    trial_options = [2, 4]
    weights = [0.4, 0.6]
    nobs = length(counts)
    data = (; counts, trial_options, weights, nobs)
    bound = bind_data(lower_rkppl(quote
        rate ~ Beta(2, 2)
        counts ~ LogDensity(binomial_product_mixture_logdensity,
            repeat(reshape(trial_options, 1, length(trial_options)), nobs, 1),
            fill(rate, nobs, length(trial_options)), weights)
    end, data; mod=@__MODULE__, conditioned=(:counts,)), data)
    built = build_kernel(bound)
    @test !occursin("sampling_logdensity", string(kernel_expr(bound, built.layout)))
    likelihood = prepare_query(built, bound, :likelihood)
    sampler = prepare_sampler(built, bound, [0.2];
        backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
    function oracle(raw)
        rate = 1 / (1 + exp(-raw))
        laws = [product_distribution(Binomial.(fill(n, nobs), fill(rate, nobs)))
            for n in trial_options]
        ll = logpdf(MixtureModel(laws, weights), counts)
        posterior = logpdf(Beta(2, 2), rate) + log(rate) + log1p(-rate) + ll
        (; ll, posterior)
    end
    for raw in (0.2, -0.5)
        actual, gradient = sampler_value_and_gradient!(sampler, zeros(1), [raw])
        expected = oracle(raw)
        @test likelihood([raw]) ≈ expected.ll rtol=1e-11
        @test actual ≈ expected.posterior rtol=1e-11
        step = 1e-5
        target = (oracle(raw + step).posterior - oracle(raw - step).posterior) /
            (2step)
        @test only(gradient) ≈ target atol=2e-7 rtol=2e-6
    end
end

# Membership mixture whose present component is defined on the logit scale,
# with a lag effect that can saturate it. The absent component is a structural
# zero: logit -Inf at every position.
function logit_membership_reference(unconstrained, events, previous)
    setprecision(BigFloat, 512) do
        a, g, raw_weight = big.(unconstrained)
        weight = 1 / (1 + exp(-raw_weight))
        cell(y, l) = y ? -log1p(exp(-l)) : -log1p(exp(l))
        likelihood = sum(eachindex(events); init=big(0.0)) do i
            present = log(weight) + sum(cell(events[i][t], a + g * previous[i][t])
                for t in eachindex(events[i]); init=big(0.0))
            any(events[i]) ? present :
                log(exp(present) + exp(log1p(-weight)))
        end
        prior = -log(2 * big(pi)) - a^2 / 2 - log(big(10)) - g^2 / 200 +
            log(big(6)) + log(weight) + log1p(-weight)
        (; likelihood, posterior = prior + log(weight) + log1p(-weight) + likelihood)
    end
end

@testset "logit-scale whole-event mixture with a structural-zero component" begin
    events = [Bool[true, false, true, false], Bool[false, false, false, false],
        Bool[false, true, true, false], Bool[false, false, false]]
    previous = [vcat(0.0, Float64.(e[1:end-1])) for e in events]
    absent = [fill(-Inf, length(e)) for e in events]
    data = (; events, previous, absent)
    bound = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        g ~ Normal(0, 10)
        w ~ Beta(2, 2)
        @plate for i in eachindex(events)
            eta = a .+ g .* previous[i]
            events[i] ~ LogDensity(bernoulli_logit_product_mixture_logdensity,
                hcat(eta, absent[i]), [w, 1 - w])
        end
    end, data; mod=@__MODULE__, conditioned=(:events,)), data)
    built = build_kernel(bound)
    @test !occursin("sampling_logdensity", string(kernel_expr(bound, built.layout)))
    likelihood = prepare_query(built, bound, :likelihood)
    sampler = prepare_sampler(built, bound, [0.3, 1.5, 0.2];
        backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
    # g = 40 puts the logit after each capture at 40.3; the probability law
    # rounds logistic(40.3) to 1 there and its absent outcome to -Inf.
    for unconstrained in ([0.3, 1.5, 0.2], [0.3, 40.0, 0.2], [-0.4, -45.0, -0.6])
        actual, gradient = sampler_value_and_gradient!(sampler,
            similar(unconstrained), unconstrained)
        expected = logit_membership_reference(unconstrained, events, previous)
        @test actual ≈ Float64(expected.posterior) rtol=1e-13
        @test likelihood(unconstrained) ≈ Float64(expected.likelihood) rtol=1e-13
        step = big"1e-40"
        for i in eachindex(unconstrained)
            plus, minus = big.(unconstrained), big.(unconstrained)
            plus[i] += step
            minus[i] -= step
            target = (logit_membership_reference(plus, events, previous).posterior -
                logit_membership_reference(minus, events, previous).posterior) /
                (2step)
            @test gradient[i] ≈ Float64(target) atol=1e-12 rtol=1e-12
        end
    end
    # The structural zero written as a literal (`fill(-Inf, length(eta))`,
    # rkppl-use §1/§2) is the same law as the column bound as data.
    literal = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        g ~ Normal(0, 10)
        w ~ Beta(2, 2)
        @plate for i in eachindex(events)
            eta = a .+ g .* previous[i]
            events[i] ~ LogDensity(bernoulli_logit_product_mixture_logdensity,
                hcat(eta, fill(-Inf, length(eta))), [w, 1 - w])
        end
    end, (; events, previous); mod=@__MODULE__, conditioned=(:events,)),
        (; events, previous))
    literal_sampler = prepare_sampler(build_kernel(literal), literal, [0.3, 1.5, 0.2];
        backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
    for unconstrained in ([0.3, 1.5, 0.2], [0.3, 40.0, 0.2], [-0.4, -45.0, -0.6])
        @test sampler_value_and_gradient!(literal_sampler, similar(unconstrained),
                unconstrained) ==
            sampler_value_and_gradient!(sampler, similar(unconstrained), unconstrained)
    end
end

# The event-invariant component matrix and weights are computed once, and the
# law streams its components, so a gradient's allocations do not grow with the
# number of events.
# Registered Enzyme rejects indexed tables over hcat(active, bound); dogfood
# repairs this backend limitation. Keep the gradient assertions strict; see
# benchmark/repro_enzyme_lazy_hcat_table_const_column.jl and issue #59.
@testset "whole-event observations allocate nothing per event" begin
    model = quote
        w ~ Uniform(0, 1)
        p[1:T] .~ Uniform.(0, 1)
        @plate for i in eachindex(events)
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                hcat(p, absent), [w, 1 - w])
        end
    end
    function oracle(events, unconstrained)
        w, p = 1 ./ (1 .+ exp.(-unconstrained[1])), 1 ./ (1 .+ exp.(-unconstrained[2:end]))
        law = MixtureModel([product_distribution(Bernoulli.(p)),
            product_distribution(Bernoulli.(zero(p)))], [w, 1 - w])
        sum(logpdf(law, Int.(e)) for e in events; init=0.0)
    end
    counts = map((3, 60)) do n
        events = [Bool[isodd(i + j) && j != 2 || i % 7 == 0 for j in 1:3] for i in 1:n]
        data = (; events, T=3, absent=zeros(3))
        bound = bind_data(lower_rkppl(model, data; mod=@__MODULE__,
            conditioned=(:events,)), data)
        built = build_kernel(bound)
        u = [0.3, -0.2, 0.4, 0.1]
        likelihood = prepare_query(built, bound, :likelihood)
        @test likelihood(u) ≈ oracle(events, u) rtol=1e-12
        sampler = prepare_sampler(built, bound, u;
            backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
        g = similar(u)
        sampler_value_and_gradient!(sampler, g, u)
        step = 1e-6
        for j in eachindex(u)
            plus, minus = copy(u), copy(u)
            plus[j] += step
            minus[j] -= step
            @test g[j] ≈ (sampler(plus) - sampler(minus)) / (2step) rtol=1e-6 atol=1e-7
        end
        (@allocations sampler(u)), (@allocations sampler_value_and_gradient!(sampler, g, u))
    end
    @test counts[1] == counts[2]
end

# Event-dependent broadcasts cannot be hoisted. Their scalar reads compose
# through the law's component and observation plates instead.
@testset "event-dependent component arrays have constant allocation counts" begin
    model = quote
        w ~ Uniform(0, 1)
        p[1:T] .~ Uniform.(0, 1)
        @plate for i in eachindex(events)
            present = p .* offsets[i]
            components = hcat(present, absent)
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                components, [w, 1 - w])
        end
    end
    function oracle(events, offsets, absent, u)
        probability = 1 ./ (1 .+ exp.(-u))
        w, p = probability[1], probability[2:end]
        likelihood = sum(eachindex(events); init=0.0) do i
            law = MixtureModel([product_distribution(Bernoulli.(p .* offsets[i])),
                product_distribution(Bernoulli.(absent))], [w, 1 - w])
            logpdf(law, Int.(events[i]))
        end
        likelihood + sum(log.(probability) .+ log1p.(-probability))
    end
    for T in (2, 5)
        counts = map((3, 60)) do n
            events = [Bool[isodd(i + j) for j in 1:T] for i in 1:n]
            offsets = [0.5 + 0.1sin(i) for i in 1:n]
            absent = fill(0.2, T)
            data = (; events, offsets, absent, T)
            bound = bind_data(lower_rkppl(model, data; mod=@__MODULE__,
                conditioned=(:events,)), data)
            built = build_kernel(bound)
            u = [0.2; range(-0.3, 0.4; length=T)]
            sampler = prepare_sampler(built, bound, u;
                backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
            g = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, g, u)
            @test value ≈ oracle(events, offsets, absent, u) rtol=1e-12
            step = 1e-6
            for j in eachindex(u)
                plus, minus = copy(u), copy(u)
                plus[j] += step
                minus[j] -= step
                target = (oracle(events, offsets, absent, plus) -
                    oracle(events, offsets, absent, minus)) / (2step)
                @test g[j] ≈ target rtol=2e-6 atol=2e-7
            end
            sampler(u)
            allocation_counts = ((@allocations sampler(u)),
                (@allocations sampler_value_and_gradient!(sampler, g, u)))
            allocation_bytes = ((@allocated sampler(u)),
                (@allocated sampler_value_and_gradient!(sampler, g, u)))
            @info "event-dependent component arrays" T n allocation_counts allocation_bytes
            allocation_counts
        end
        @test counts[1] == counts[2]
    end
end

@testset "whole-event arrays compose after lifting scalar operands" begin
    model = quote
        w ~ Uniform(0, 1)
        p ~ Uniform(0, 1)
        c ~ Uniform(0, 1)
        @plate for i in eachindex(events)
            present = p .+ (c - p) .* offsets[i]
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                hcat(present, absent), [w, 1 - w])
        end
    end
    function oracle(events, offsets, absent, u)
        probabilities = 1 ./ (1 .+ exp.(-u))
        w, p, c = probabilities
        likelihood = sum(eachindex(events); init=0.0) do i
            law = MixtureModel([
                product_distribution(Bernoulli.(p .+ (c - p) .* offsets[i])),
                product_distribution(Bernoulli.(absent))], [w, 1 - w])
            logpdf(law, Int.(events[i]))
        end
        likelihood + sum(log.(probabilities) .+ log1p.(-probabilities))
    end
    for width in (2, 5)
        counts = map((3, 60)) do n
            events = [Bool[isodd(i + j) && i % 3 != 0 for j in 1:width] for i in 1:n]
            offsets = [Float64[isodd(i * j) for j in 1:width] for i in 1:n]
            absent = zeros(width)
            data = (; events, offsets, absent)
            bound = bind_data(lower_rkppl(model, data; mod=@__MODULE__,
                conditioned=(:events,)), data)
            built = build_kernel(bound)
            u = [0.2, -0.3, 0.4]
            sampler = prepare_sampler(built, bound, u;
                backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
            g = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, g, u)
            @test value ≈ oracle(events, offsets, absent, u) rtol=1e-12
            step = 1e-6
            for j in eachindex(u)
                plus, minus = copy(u), copy(u)
                plus[j] += step
                minus[j] -= step
                target = (oracle(events, offsets, absent, plus) -
                    oracle(events, offsets, absent, minus)) / (2step)
                @test g[j] ≈ target rtol=2e-6 atol=2e-7
            end
            sampler(u)
            ((@allocations sampler(u)),
                (@allocations sampler_value_and_gradient!(sampler, g, u)))
        end
        @test counts[1] == counts[2]
    end
end

# A constrained weight read only by the observation cells is computed in their
# partition's guarded region. The check on its bijector's argument (`w.u`)
# runs there too: emitted before the region, it read a name the body had not
# bound, and preparing the partition threw `UndefVarError: w.u` (snag
# partition-footpr-0dfffb55, RKPPLBench's butterfly occupancy port).
@testset "a partition reads a constrained weight its cells read as a vector" begin
    events = [Bool[true, false], Bool[false, false, true], Bool[true]]
    offsets = [0.1, -0.3, 0.2]
    data = (; events, offsets)
    bound = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        w ~ Beta(2, 2)
        @plate for i in eachindex(events)
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                hcat(fill(1 / (1 + exp(-(a + offsets[i]))), length(events[i])),
                    fill(0.35, length(events[i]))),
                [w, 1 - w])
        end
    end, data; mod=@__MODULE__, conditioned=(:events,)), data)
    built = build_kernel(bound)
    q = prepare_partition(built, bound, :events; by = (; events = [1, 2, 3]))
    footprint = partition_footprint_kernel(q.kernel)
    u = [0.2, -0.4]
    for label in 1:3
        @test collect(Base.invokelatest(footprint, u, label, nothing).unconstrained) == [1, 2]
        @test q(u, label) ≈
            independent_logdensity(u, events[label:label], offsets[label:label]).likelihood rtol=1e-12
    end
end

# The cells fill a component buffer. Its finish step
# (`_plate_finish_output(marker, buffer)`) used to read as aliasing the marker,
# which kept every statement of the body there, the label's own lookup too, so
# the body had nothing to plan: plan mode returned the body's density as the
# plan, and each value call refused that `Float64` at the port its exemplar
# typed `Nothing` (todo 0fadwhc, RK 0.1.477's `nothing` plan). The finish step
# aliases only the buffer, so the label's rows and lookup are planned (todo
# 07xrwia).
@testset "a whole-event mixture partition plans its rows and evaluates each label" begin
    events = [Bool[true, false], Bool[false, false, true], Bool[true]]
    offsets = [0.1, -0.3, 0.2]
    data = (; events, offsets)
    bound = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(events)
            events[i] ~ LogDensity(bernoulli_product_mixture_logdensity,
                hcat(fill(1 / (1 + exp(-(a + offsets[i]))), length(events[i])),
                    fill(0.35, length(events[i]))),
                [1 / (1 + exp(-b)), 1 - 1 / (1 + exp(-b))])
        end
    end, data; mod=@__MODULE__, conditioned=(:events,)), data)
    built = build_kernel(bound)
    by = (; events = [1, 2, 3])
    q = prepare_partition(built, bound, :events; by)
    @test ReactiveKernels.partition_plan(q.kernel, [0.2, -0.4], 2, nothing) isa NamedTuple
    sampler = prepare_partition_sampler(built, bound, :events, [0.2, -0.4]; by,
        backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
    # `b` is the weight's logit, as `independent_logdensity`'s second coordinate.
    event(u, i) = independent_logdensity(u, events[i:i], offsets[i:i]).likelihood
    for u in ([0.2, -0.4], [-0.3, 0.5]), label in 1:3
        @test q(u, label) ≈ event(u, label) rtol=1e-12
        @test partition_footprint(sampler, label) == [1, 2]
        value, gradient = partition_value_and_gradient!(sampler, zeros(2), u, label)
        @test value ≈ event(u, label) rtol=1e-12
        step = 1e-5
        for k in 1:2
            plus, minus = copy(u), copy(u)
            plus[k] += step
            minus[k] -= step
            @test gradient[k] ≈ (event(plus, label) - event(minus, label)) / (2step) atol=2e-7 rtol=2e-6
        end
    end
    @test_throws ArgumentError q([0.2, -0.4], 4)
    # Computing the plan refuses a label no event has, and preparation a key of
    # the wrong length.
    @test_throws ArgumentError ReactiveKernels.partition_plan(q.kernel, [0.2, -0.4], 4, nothing)
    @test_throws "has 2 entries, but its plate has 3 cells" prepare_partition(
        built, bound, :events; by = (; events = [1, 2]))
end
end
