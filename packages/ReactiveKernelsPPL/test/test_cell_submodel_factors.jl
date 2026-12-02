module CellSubmodelFactors
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme,
    DifferentiationInterface

@rkppl return_scale(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return s
end

@rkppl return_total(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return t
end

function reference(n, width, y, s, x, returns_total)
    prior, likelihood, jacobian = 0.0, 0.0, 0.0
    gradient = Dict{Symbol,Float64}()
    for i in eachindex(n)
        total = sum(x[i])
        location = returns_total ? total : s[i]
        residual = y[i] - location
        prior += logpdf(Exponential(), s[i]) +
            sum(v -> logpdf(Normal(0, s[i]), v), x[i]; init = 0.0) +
            logpdf(Normal(0, width[i]), total)
        likelihood += logpdf(Normal(location, 1), y[i])
        jacobian += log(s[i])
        gradient[Symbol("v.s.", i)] = 1 - s[i] - n[i] +
            sum(abs2, x[i]; init = 0.0) / s[i]^2 +
            (returns_total ? 0.0 : s[i] * residual)
        for j in eachindex(x[i])
            gradient[Symbol("v.x.", i, ".", j)] = -x[i][j] / s[i]^2 -
                total / width[i]^2 + (returns_total ? residual : 0.0)
        end
    end
    return (; prior, likelihood, jacobian, gradient)
end

@testset "a cell submodel definition and its density factor share one value" begin
    for law in (:return_scale, :return_total)
        ast = quote
            @plate for i in eachindex(y)
                v[i] ~ $law(n[i], width[i])
                y[i] ~ Normal(v[i], 1)
            end
        end
        plan = lower_rkppl(ast, (:n, :width, :y); conditioned = (:y,), mod = @__MODULE__)
        programs = Expr[]
        for n in ([2, 3], [0, 4, 1, 8], Int[])
            width = [0.4 + 0.1i for i in eachindex(n)]
            y = [0.2cos(i) for i in eachindex(n)]
            data = (; n, width, y)
            saved = deepcopy(data)
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test built.layout.total == length(n) + sum(n)
            @test length(bound.plate_parameters) == 1
            @test length(bound.factors) == 1
            @test length(bound.responses) == 1
            names = coordinate_names(built.layout)
            @test Set(names) == Set(vcat([Symbol("v.s.", i) for i in eachindex(n)],
                [Symbol("v.x.", i, ".", j) for i in eachindex(n) for j in 1:n[i]]))
            push!(programs, built.program)
            queries = map(role -> prepare_query(built, bound, role),
                (:prior, :likelihood, :log_jacobian, :sampler))
            for shift in (0.0, 0.3)
                s = [exp(0.1i + shift) for i in eachindex(n)]
                x = [[0.1sin(i + j) - shift for j in 1:n[i]] for i in eachindex(n)]
                u = unconstrain(built.layout, (; v = (; s, x)))
                expected = reference(n, width, y, s, x, law === :return_total)
                terms = (expected.prior, expected.likelihood, expected.jacobian,
                    expected.prior + expected.likelihood + expected.jacobian)
                for (query, term) in zip(queries, terms)
                    @test query(u) ≈ term atol = 1e-12 rtol = 1e-12
                end
                isempty(u) && continue
                sampler = prepare_sampler(built, bound, u;
                    backend = AutoEnzyme(; mode = Enzyme.Reverse))
                value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
                @test value ≈ last(terms) atol = 1e-12 rtol = 1e-12
                @test gradient ≈ [expected.gradient[name] for name in names] atol = 1e-10 rtol = 1e-10
            end
            @test data == saved
        end
        @test ReactiveKernelsPPL._same_program(programs[1], programs[2])
    end
end

@testset "an indexed cell definition has the same factor without a submodel" begin
    model = @rkppl begin
        @plate for i in eachindex(y)
            z[i] ~ Normal(0, 1)
            t[i] = 2z[i]
            t[i] ~ Normal(0, width)
            y[i] ~ Normal(t[i], 1)
        end
    end
    for width in (0.4, 1.2)
        y = [0.3, -0.5]
        bound = model(; width) | (; y)
        built = build_kernel(bound)
        @test built.layout.total == 2
        u = [0.1, -0.2]
        expected = sum(logpdf.(Normal(), u)) +
            sum(logpdf.(Normal(0, width), 2u)) + sum(logpdf.(Normal.(2u, 1), y))
        @test prepare_query(built, bound, :sampler)(u) ≈ expected
    end
end

@testset "a cell definition of data keeps its observation role" begin
    model = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            t[i] = 2x[i]
            t[i] ~ Normal(0, s)
        end
    end
    x = [0.2, -0.3, 0.1]
    bound = bind_data(model(; x))
    built = build_kernel(bound)
    @test built.layout.total == 1
    @test isempty(bound.factors)
    @test length(bound.responses) == 1
    for s in (0.7, 1.3)
        u = [log(s)]
        @test prepare_query(built, bound, :prior)(u) ≈ logpdf(Exponential(), s)
        @test prepare_query(built, bound, :likelihood)(u) ≈ sum(logpdf.(Normal(0, s), 2x))
    end

    # Reading an observed value, unlike eachindex(y), keeps the existing
    # refusal for a response transformed by a sampled parameter.
    mixed = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            t[i] = a * y[i]
            t[i] ~ Normal(0, 1)
        end
    end
    @test_throws SurfaceLoweringError mixed() | (; y = x)
end

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

# JAX already refuses a dotted latent's sampled per-cell scale. Exercise
# the factor with a data-only scale, retaining ragged cells and the return
# of a definition that also carries a density statement.
@rkppl return_fixed_scale_total(n, width) = begin
    x[1:n] .~ Normal.(0, 1)
    t = sum(x)
    t ~ Normal(0, width)
    return t
end

@testset "cell submodel factors in a reusable JAX module" begin
    model = @rkppl begin
        @plate for i in eachindex(y)
            v[i] ~ return_fixed_scale_total(n[i], width[i])
            y[i] ~ Normal(v[i], 1)
        end
    end
    sources = String[]
    for n in ([2, 3], [0, 4, 1, 8], Int[])
        width = [0.4 + 0.1i for i in eachindex(n)]
        y = [0.2cos(i) for i in eachindex(n)]
        bound = model(; n, width) | (; y)
        built = build_kernel(bound)
        src = jax_source(built, bound)
        @test occursin("UNTRANSLATED = {}", src.text)
        push!(sources, src.text)
        if !rk_jax_available()
            @test_skip false
            continue
        end
        x = [[0.1sin(i + j) for j in 1:n[i]] for i in eachindex(n)]
        u = unconstrain(built.layout, (; v = (; x)))
        expected = sum(eachindex(n); init = 0.0) do i
            sum(v -> logpdf(Normal(), v), x[i]; init = 0.0) +
                logpdf(Normal(0, width[i]), sum(x[i])) +
                logpdf(Normal(sum(x[i]), 1), y[i])
        end
        gradient = [-x[i][j] - sum(x[i]) / width[i]^2 + y[i] - sum(x[i])
            for i in eachindex(n) for j in 1:n[i]]
        @test prepare_query(built, bound, :sampler)(u) ≈ expected atol = 1e-10
        got = rk_jax_evaluate(src, :log_density, (u, jax_raw_data(bound, src)...);
            grad = :joint, prepare = :arguments)
        @test got.joint_value ≈ expected atol = 1e-10
        @test got.grad ≈ gradient atol = 1e-10
    end
    @test all(==(first(sources)), sources)
end
end
