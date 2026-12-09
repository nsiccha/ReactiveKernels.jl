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
        # A binding without rows has no usable fit and binds none.
        stats = filter(s -> s isa ReactiveKernels._LSWeightedStatistics, k.constants)
        @test length(stats) == (n > 0)
        @test all(s -> s.fit.usable, stats)
        if model === by_product && !isempty(stats)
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
    # Enough rows that the statistics cost less than the vectorized loop.
    y = [sin(i) for i in 1:480]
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
        # The lazy location binds its fit with a `usable` flag. The
        # scale-guarded one binds a fit only where the binding runs it.
        stats = [c for c in kernel.constants if
            c isa Union{ReactiveKernels._LSStatistics,ReactiveKernels._LSWeightedStatistics}]
        usable = any(c -> (c isa ReactiveKernels._LSWeightedStatistics ? c.fit : c).usable, stats)
        @test length(stats) == (model === common || usable)
        @test usable == (n > 0 && !deficient)
        if usable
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

@testset "a binding runs its statistics only where they cost less" begin
    # The bound fits among a program's constants, whichever form holds them.
    fits(k) = filter(!isnothing, map(ReactiveKernels._ls_fit, collect(k.constants)))
    shape(k) = replace(string(code_expr(k)), r"#\d+" => "#")
    # Coefficients declared as numbers, and read from a declared vector.
    numbers = @rkppl begin
        a ~ Flat(); b ~ Flat(); sigma ~ restricted(Flat(), 0, Inf)
        y .~ Normal.(a .+ b .* x, sigma)
    end
    vector = @rkppl begin
        beta[1:2] .~ Flat()
        sigma ~ restricted(Flat(), 0, Inf)
        mu = beta[1] .+ beta[2] .* x
        y .~ Normal.(mu, sigma)
    end
    # A scale that is no parameter: the fit is the lazy location's.
    fixed = @rkppl begin
        a ~ Flat(); b ~ Flat()
        y .~ Normal.(a .+ b .* x, 1.2)
    end
    a, b, sigma = 0.3, -0.6, 1.2
    # (rows, distinct rows, statistics). 240 rows of two binary columns are
    # four distinct rows: the grouped loop costs less than any statistics.
    cases = ((240, 4, false), (60, 60, false), (2000, 2000, true), (2000, 500, true))
    for model in (numbers, vector, fixed), (n, distinct, statistics) in cases
        base = distinct == 4 ? [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] :
            [(cos(i), sin(3i)) for i in 1:distinct]
        rows = [base[mod1(7i, distinct)] for i in 1:n]
        x, y = first.(rows), last.(rows)
        fit = model(; x) | (; y)
        built = build_kernel(fit)
        named(a, b, sigma) = model === numbers ? (; a, b, sigma) :
            model === vector ? (; beta = [a, b], sigma) : (; a, b)
        u = collect(Float64, unconstrain(built.layout, named(a, b, sigma)))
        # Where each coordinate sits in the packed point.
        at(moved) = findfirst(!iszero, collect(Float64, unconstrain(built.layout, moved)) .- u)
        ia, ib = at(named(a + 1, b, sigma)), at(named(a, b + 1, sigma))
        is = model === fixed ? nothing : at(named(a, b, 2sigma))
        k = prepare_query(built, fit, :sampler; exemplars = (u,))
        literal = with_bound_statistics(false) do
            prepare_query(build_kernel(fit), fit, :sampler; exemplars = (u,))
        end
        @test length(fits(k)) == statistics
        @test all(fit -> fit.usable, fits(k))
        if model === fixed
            # The selected density arm must expose the squared residual so the
            # prepared program actually reads the fit when QR wins.
            @test occursin("ReactiveKernels._ls_rss(", string(code_expr(k))) == statistics
        end
        # Rows that repeat are grouped in the plan without the rewrite, and in
        # a program that keeps its rows. Where the statistics replace the rows
        # at the binding, the rows run only where the fit is refused and stay
        # as written: no row counts are bound for them.
        grouped(q) = [length(c) for c in q.constants if c isa Vector{Int}]
        @test grouped(literal) == (distinct < n ? [distinct] : Int[])
        @test grouped(k) == (statistics ? Int[] : grouped(literal))
        # Where the rows cost less, the program is the one without the rewrite.
        statistics || @test shape(k) == shape(literal)
        residual = y .- a .- b .* x
        # A scale parameter adds its transform's log-Jacobian and a coordinate.
        reference = sum(-log(2pi) / 2 .- log(sigma) .- (residual ./ sigma) .^ 2 ./ 2) +
            (is === nothing ? 0.0 : log(sigma))
        expected = zeros(length(u))
        expected[ia] = sum(residual) / sigma^2
        expected[ib] = sum(residual .* x) / sigma^2
        is === nothing || (expected[is] = sum((residual ./ sigma) .^ 2 .- 1) + 1)
        q = prepare_sampler(built, fit, u; backend)
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(q, gradient, u)
        @test value ≈ reference rtol = 1e-12
        @test q(u) ≈ reference rtol = 1e-12
        @test gradient ≈ expected rtol = 1e-10
        @test gradient_bytes(q, u) == 0
    end
end

@testset "coefficients gathered per group differentiate at every count" begin
    fits(k) = filter(!isnothing, map(ReactiveKernels._ls_fit, collect(k.constants)))
    # One to six coefficient vectors gathered through one bound index, as an
    # RKPPL model spells them: each source is a view of the packed point.
    models = (
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10)
            y .~ Normal.(c1[g], sigma)
        end),
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10)
            mu = c1[g] .+ c2[g] .* x1
            y .~ Normal.(mu, sigma)
        end),
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10); c3[1:N] .~ Normal(0, 10)
            mu = c1[g] .+ c2[g] .* x1 .+ c3[g] .* x2
            y .~ Normal.(mu, sigma)
        end),
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10); c3[1:N] .~ Normal(0, 10)
            c4[1:N] .~ Normal(0, 10)
            mu = c1[g] .+ c2[g] .* x1 .+ c3[g] .* x2 .+ c4[g] .* x3
            y .~ Normal.(mu, sigma)
        end),
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10); c3[1:N] .~ Normal(0, 10)
            c4[1:N] .~ Normal(0, 10); c5[1:N] .~ Normal(0, 10)
            mu = c1[g] .+ c2[g] .* x1 .+ c3[g] .* x2 .+ c4[g] .* x3 .+ c5[g] .* x4
            y .~ Normal.(mu, sigma)
        end),
        (@rkppl begin
            sigma ~ restricted(Flat(), 0, Inf)
            c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10); c3[1:N] .~ Normal(0, 10)
            c4[1:N] .~ Normal(0, 10); c5[1:N] .~ Normal(0, 10); c6[1:N] .~ Normal(0, 10)
            mu = c1[g] .+ c2[g] .* x1 .+ c3[g] .* x2 .+ c4[g] .* x3 .+ c5[g] .* x4 .+ c6[g] .* x5
            y .~ Normal.(mu, sigma)
        end),
    )
    groups = 6
    columns = (:x1, :x2, :x3, :x4, :x5)
    for (k, model) in enumerate(models)
        used = Bool[]
        # Too few rows per group for a fit, where the rows run, and many,
        # where the blocks do.
        for per in (k, 240)
            n = groups * per
            g = repeat(1:groups; inner = per)
            xs = NamedTuple{columns[1:k-1]}(Tuple([sin(0.7i * j + j) for i in 1:n] for j in 1:k-1))
            y = [cos(1.3i) + 0.1 * g[i] for i in 1:n]
            fit = model(; N = groups, g, xs...) | (; y)
            built = build_kernel(fit)
            u = [0.05 * sin(2.1i) for i in 1:built.layout.total]
            q = prepare_sampler(built, fit, u; backend)
            literal = with_bound_statistics(false) do
                prepare_sampler(build_kernel(fit), fit, u; backend)
            end
            @test isempty(fits(literal.kernel))
            fit_used = only(fits(q.kernel)).usable
            push!(used, fit_used)
            gradient, expected = similar(u), similar(u)
            value, _ = sampler_value_and_gradient!(q, gradient, u)
            reference, _ = sampler_value_and_gradient!(literal, expected, u)
            @test value ≈ reference rtol = 1e-11
            @test q(u) ≈ literal(u) rtol = 1e-11
            @test gradient ≈ expected rtol = 1e-9
            @test gradient_bytes(q, u) == 0
        end
        @test used == [false, true]
    end
end

@testset "a derived coefficient per group runs blocks only where they cost less" begin
    fits(k) = filter(!isnothing, map(ReactiveKernels._ls_fit, collect(k.constants)))
    # `x1 .- xbar` is computed from bound data. Before such coefficients were
    # read these plates ran their rows, so their blocks also need the rows
    # per group of `_ls_blocks_pay`: five at one and two coefficients, 64 at
    # four.
    one = @rkppl begin
        sigma ~ restricted(Flat(), 0, Inf)
        c1[1:N] .~ Normal(0, 10)
        y .~ Normal.(c1[g] .* (x1 .- xbar), sigma)
    end
    two = @rkppl begin
        sigma ~ restricted(Flat(), 0, Inf)
        c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10)
        mu = c1[g] .+ c2[g] .* (x1 .- xbar)
        y .~ Normal.(mu, sigma)
    end
    four = @rkppl begin
        sigma ~ restricted(Flat(), 0, Inf)
        c1[1:N] .~ Normal(0, 10); c2[1:N] .~ Normal(0, 10); c3[1:N] .~ Normal(0, 10)
        c4[1:N] .~ Normal(0, 10)
        mu = c1[g] .+ c2[g] .* (x1 .- xbar) .+ c3[g] .* x2 .+ c4[g] .* x3
        y .~ Normal.(mu, sigma)
    end
    groups = 6
    shapes = ((one, (), ((4, false), (5, true))), (two, (), ((4, false), (5, true))),
              (four, (:x2, :x3), ((32, false), (64, true))))
    for (model, extra, cases) in shapes, (per, usable) in cases
        n = groups * per
        g = repeat(1:groups; inner = per)
        x1 = [sin(0.7i) + 2 for i in 1:n]
        more = NamedTuple{extra}(Tuple([cos(0.9i * j + j) for i in 1:n] for j in eachindex(extra)))
        y = [cos(1.3i) + 0.1 * g[i] for i in 1:n]
        fit = model(; N = groups, g, x1, xbar = 2.0, more...) | (; y)
        built = build_kernel(fit)
        u = [0.05 * sin(2.1i) for i in 1:built.layout.total]
        q = prepare_sampler(built, fit, u; backend)
        literal = with_bound_statistics(false) do
            prepare_sampler(build_kernel(fit), fit, u; backend)
        end
        @test only(fits(q.kernel)).usable == usable
        gradient, expected = similar(u), similar(u)
        value, _ = sampler_value_and_gradient!(q, gradient, u)
        reference, _ = sampler_value_and_gradient!(literal, expected, u)
        @test value ≈ reference rtol = 1e-11
        @test gradient ≈ expected rtol = 1e-9
        @test gradient_bytes(q, u) == 0
    end
end

@testset "an intercept beside a design product reads the statistics" begin
    # `Intercept .+ X * b` is linear in the intercept and the coefficients, as
    # `X * b` alone is: the design's statistics replace the rows. A constant
    # column repeats the intercept's, so the rank guard refuses that design
    # and its binding keeps the rows.
    fits(k) = filter(!isnothing, map(ReactiveKernels._ls_fit, collect(k.constants)))
    model = @rkppl begin
        b[axes(X, 2)] .~ Flat()
        Intercept ~ Flat()
        sigma ~ restricted(Flat(), 0, Inf)
        mu = Intercept .+ X * b
        y .~ Normal.(mu, sigma)
    end
    n = 2000
    full = hcat(cos.(1:n), sin.(3 .* (1:n)), cos.(7 .* (1:n)) .^ 2)
    deficient = hcat(full[:, 1:2], ones(n))
    a, b, sigma = 7.9, [0.4, -0.1, 0.2], 0.8
    for (X, usable) in ((full, true), (deficient, false))
        y = 8 .+ X * [0.5, -0.2, 0.1] .+ 0.7 .* sin.(11 .* (1:n))
        fit = model(; X) | (; y)
        built = build_kernel(fit)
        named(a, b, sigma) = (; b, Intercept = a, sigma)
        u = collect(Float64, unconstrain(built.layout, named(a, b, sigma)))
        at(moved) = findfirst(!iszero, collect(Float64, unconstrain(built.layout, moved)) .- u)
        ia, is = at(named(a + 1, b, sigma)), at(named(a, b, 2sigma))
        ib = [at(named(a, b .+ (1:3 .== j), sigma)) for j in 1:3]
        k = prepare_query(built, fit, :sampler; exemplars = (u,))
        @test occursin("ReactiveKernels._ls_rss(", string(code_expr(k)))
        @test only(fits(k)).usable == usable
        residual = y .- a .- X * b
        reference = sum(-log(2pi) / 2 .- log(sigma) .- (residual ./ sigma) .^ 2 ./ 2) +
            log(sigma)
        expected = zeros(length(u))
        expected[ia] = sum(residual) / sigma^2
        expected[ib] = X' * residual ./ sigma^2
        expected[is] = sum((residual ./ sigma) .^ 2 .- 1) + 1
        q = prepare_sampler(built, fit, u; backend)
        literal = with_bound_statistics(false) do
            prepare_sampler(build_kernel(fit), fit, u; backend)
        end
        gradient, rows = similar(u), similar(u)
        value, _ = sampler_value_and_gradient!(q, gradient, u)
        row_value, _ = sampler_value_and_gradient!(literal, rows, u)
        @test value ≈ reference rtol = 1e-12
        @test q(u) ≈ reference rtol = 1e-12
        @test value ≈ row_value rtol = 1e-12
        @test gradient ≈ expected rtol = 1e-10
        @test gradient ≈ rows rtol = 1e-10
        @test gradient_bytes(q, u) == 0
    end
end

end # module
