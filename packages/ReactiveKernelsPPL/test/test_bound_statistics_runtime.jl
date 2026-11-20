module BoundStatisticsQueryTests
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, DifferentiationInterface, MutatingFunctions, Test
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

@testset "bound-statistics query types" begin
    @testset "PPL threshold and ownership" begin
        source = @rkppl begin
            z[1:z_length] .~ LogNormal.(mu, sd)
            y .~ Normal.(z[idx], noise)
        end
        for schedule in (:flat, :runs), reuse in (false, true)
            data(n, shift) = begin
                idx = schedule === :flat ? repeat(1:3, n) : repeat(1:3, inner = 8n)
                (; y = fill(0.4 + shift, length(idx)), idx, z_length = 3,
                   mu = 0.1 + shift, sd = 0.5 + shift, noise = 0.2 + shift)
            end
            A = data(1, 0.0)
            fit = source(; A.idx, A.z_length, A.mu, A.sd, A.noise) | (; A.y)
            built = build_kernel(fit)
            u = [0.1, -0.2, 0.3]
            bindings = (A, data(1, 0.2), data(2, 0.1), data(20, 0.1), A)
            queries = map(b -> prepare_sampler(built, bind_data(fit, b), u;
                backend, nonallocating = reuse), bindings)
            @test allequal(typeof.(queries))
            for _ in 1:2, (i, (b, q)) in enumerate(zip(bindings, queries))
                gradient = zeros(3)
                value, _ = sampler_value_and_gradient!(q, gradient, u)
                residual = b.y - exp.(u[b.idx])
                reference = sum(-((u .- b.mu) ./ b.sd).^2 ./ 2 .- log(b.sd) .- log(2pi)/2) +
                    sum(-residual.^2 ./ (2b.noise^2) .- log(b.noise) .- log(2pi)/2)
                refgradient = -(u .- b.mu) ./ b.sd^2
                for (j, idx) in enumerate(b.idx)
                    refgradient[idx] += residual[j] * exp(u[idx]) / b.noise^2
                end
                @test value ≈ reference
                @test q(u) ≈ reference
                @test gradient ≈ refgradient
            end

        end
    end
end
function gradient_bytes(q, u)
    g = similar(u)
    for _ in 1:4
        sampler_value_and_gradient!(q, g, u)
    end
    @allocated sampler_value_and_gradient!(q, g, u)
end

@testset "reused storage survives the runtime branch" begin
    source = @rkppl begin
        z[1:z_length] .~ LogNormal.(mu, sd)
        y .~ Normal.(z[idx], noise)
    end
    u = [0.1, -0.2, 0.3]
    for n in (1, 2, 20)
        idx = repeat(1:3, n)
        data = (; y = fill(0.4, length(idx)), idx, z_length = 3, mu = 0.1, sd = 0.5, noise = 0.2)
        fit = source(; data.idx, data.z_length, data.mu, data.sd, data.noise) | (; data.y)
        queries = map((false, true)) do statistics
            with_bound_statistics(statistics) do
                built = build_kernel(fit)
                prepare_sampler(built, bind_data(fit, data), u; backend, nonallocating = true)
            end
        end
        allocations = map(q -> gradient_bytes(q, u), queries)

        @test allocations[2] <= allocations[1]
    end
end


@testset "row scales in a bound Normal regression" begin
    scaled = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma .* w)
    end
    by_precision = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma ./ sqrt.(w))
    end
    by_product = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x .* z, sigma .* w)
    end
    u = [0.25, -0.45, -0.2]
    a, b, logscale = u
    sigma = exp(logscale)
    for model in (scaled, by_precision, by_product), n in (0, 48)
        x = [cos(i) for i in 1:n]
        y = [sin(i) for i in 1:n]
        w = [isodd(i) ? 2.0 : 0.5 for i in 1:n]
        z = [cos(2i) for i in 1:n]
        inputs = model === by_product ? (; x, z, w) : (; x, w)
        fit = model(; inputs...) | (; y)
        built = build_kernel(fit)
        k = prepare_query(built, fit, :sampler; exemplars = (u,))
        stats = only(filter(s -> s isa ReactiveKernels._LSWeightedStatistics, k.constants))
        @test stats.fit.usable == (n > 0)
        if model === by_product && stats.fit.usable
            # The product location and row scales both belong to the fallback.
            @test !any(r -> r.op isa ReactiveKernels._AuthoredPlateOp &&
                any(v -> v.name in (:x, :z, :w), r.inputs), k.plan.recipes)
        end
        ref = -(a^2 + b^2)/2 - log(2pi) - sigma + logscale
        grad = [-a, -b, 1 - sigma]
        for i in eachindex(y)
            sd = model === by_precision ? sigma / sqrt(w[i]) : sigma * w[i]
            feature = model === by_product ? x[i]*z[i] : x[i]
            residual = y[i] - a - b*feature
            ref += -0.5*log(2pi) - log(sd) - 0.5*(residual/sd)^2
            grad[1] += residual/sd^2
            grad[2] += feature*residual/sd^2
            grad[3] += (residual/sd)^2 - 1
        end
        q = prepare_sampler(built, fit, u; backend)
        actual = similar(u)
        value, _ = sampler_value_and_gradient!(q, actual, u)
        @test value ≈ ref
        @test actual ≈ grad
    end
    # A common location and scale give a design and a weight of one.
    iid = @rkppl begin
        m ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(m, sigma)
    end
    y = [sin(i) for i in 1:48]
    fit = iid() | (; y)
    built = build_kernel(fit)
    point = [a, logscale]
    k = prepare_query(built, fit, :sampler; exemplars = (point,))
    @test only(s.fit.usable for s in k.constants if s isa ReactiveKernels._LSWeightedStatistics)
    q = prepare_sampler(built, fit, point; backend)
    r = y .- a
    gradient = similar(point)
    sampler_value_and_gradient!(q, gradient, point)
    @test gradient ≈ [sum(r)/sigma^2 - a, sum(abs2, r)/sigma^2 - length(r) + 1 - sigma]
end

@testset "a declared intercept beside a bound matrix" begin
    common = @rkppl begin
        a ~ Normal(0, 1); beta[axes(X, 2)] .~ Normal.(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ X * beta, sigma)
    end
    scaled = @rkppl begin
        a ~ Normal(0, 1); beta[axes(X, 2)] .~ Normal.(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ X * beta, sigma .* w)
    end
    for model in (common, scaled), (n, width, deficient) in
            ((48, 1, false), (48, 5, false), (48, 5, true), (0, 5, false))
        X = Float64[deficient ? 1.0 : cos(i*j/9) for i in 1:n, j in 1:width]
        y = sin.(1:n)
        w = [isodd(i) ? 0.5 : 2.0 for i in 1:n]
        inputs = model === common ? (; X) : (; X, w)
        fit = model(; inputs...) | (; y)
        built = build_kernel(fit)
        a, logsigma = 0.25, -0.15
        beta = [0.1*j for j in 1:width]
        u = [a; logsigma; beta]
        kernel = prepare_query(built, fit, :sampler; exemplars = (u,))
        stats = only(c for c in kernel.constants if
            c isa Union{ReactiveKernels._LSStatistics,ReactiveKernels._LSWeightedStatistics})
        design = stats isa ReactiveKernels._LSWeightedStatistics ? stats.fit : stats
        @test design.usable == (n > 0 && !deficient)
        if design.usable
            @test !any(r -> !(r.op isa ReactiveKernels._LSRegion) &&
                any(v -> v.name === :X, r.inputs), kernel.plan.recipes)
        end

        sigma = exp(logsigma)
        value = -(a^2 + sum(abs2, beta))/2 - (1 + width)*log(2pi)/2 + logsigma - sigma
        gradient = [-a; 1 - sigma; -beta]
        for i in eachindex(y)
            sd = model === scaled ? sigma*w[i] : sigma
            residual = y[i] - a - sum(X[i,j]*beta[j] for j in eachindex(beta))
            value -= log(2pi)/2 + log(sd) + (residual/sd)^2/2
            gradient[1] += residual/sd^2
            gradient[2] += (residual/sd)^2 - 1
            for j in eachindex(beta)
                gradient[j+2] += X[i,j]*residual/sd^2
            end
        end
        q = prepare_sampler(built, fit, u; backend)
        actual = similar(u)
        got, _ = sampler_value_and_gradient!(q, actual, u)
        @test got ≈ value
        @test actual ≈ gradient
    end
end

end # module
