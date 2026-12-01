using DifferentiationInterface, Distributions, Enzyme, LinearAlgebra, ReactiveKernelsPPL, Test

function _missing_fixture(y; x=collect(range(-0.4, 0.6; length=size(y, 1))), plate=false, computed=false)
    data = (; y, x)
    ast = computed ? quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ b .* x
        @plate for i in eachindex(y)
            y[i] ~ Normal(mu[i] + x[i], 0.7)
        end
    end : plate ? quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a + b * x[i], 0.7)
        end
    end : quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ b .* x
        y .~ Normal.(mu, 0.7)
    end
    plan = lower_rkppl(ast, data; conditioned=keys(data))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a=0.2, b=-0.3))
    sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    function oracle(v)
        p = constrain(built.layout, v)
        pw = broadcast(y, x) do yy, xx
            ismissing(yy) ? 0.0 : logpdf(Normal(p.a + p.b * xx + (computed ? xx : 0.0), 0.7), yy)
        end
        logpdf(Normal(), p.a) + logpdf(Normal(), p.b) + sum(pw; init=0.0)
    end
    return (; data, plan, bound, built, u, sampler, oracle)
end

function _missing_family_fixture(kind; n=4)
    response = kind in (:binomial, :bernoulli, :stopping) ?
        Union{Missing,Int}[1, missing, kind === :stopping ? 3 : 0, 1] :
        Union{Missing,Float64}[0.2, missing, 0.4, 0.7]
    indices = mod1.(1:n, 4)
    y = response[indices]
    data = (; y, x=[0.1, 0.2, -0.3, 0.4][indices], sigma=[0.7, -1.0, 0.7, 0.7][indices])
    ast = quote
        a ~ Normal(0, 1)
        eta = a .+ 0.2 .* x
    end
    response = if kind === :binomial
        :(y .~ Binomial.(2, logistic.(eta)))
    elseif kind === :bernoulli
        :(y .~ Bernoulli.(logistic.(eta)))
    elseif kind === :beta
        :(y .~ Beta.(exp.(eta), 2.0))
    elseif kind === :stopping
        push!(ast.args, :(c[1:2] .~ Normal.(0, 1)))
        :(y .~ Ordinal.(StoppingRatio(), LogitLink(), eta, Ref(c), 1.0))
    else
        :(y .~ Normal.(eta, sigma))
    end
    push!(ast.args, response)
    bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
    built = build_kernel(bound)
    u = kind === :stopping ? unconstrain(built.layout, (; a=0.2, c=[-0.4, 0.5])) : [0.2]
    sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    function oracle(v)
        p = constrain(built.layout, v)
        eta = p.a .+ 0.2 .* data.x
        out = 0.0
        for i in eachindex(y)
            ismissing(y[i]) && continue
            out += if kind === :binomial
                logpdf(Binomial(2, 1/(1 + exp(-eta[i]))), y[i])
            elseif kind === :bernoulli
                logpdf(Bernoulli(1/(1 + exp(-eta[i]))), y[i])
            elseif kind === :beta
                logpdf(Beta(exp(eta[i]), 2.0), y[i])
            elseif kind === :stopping
                sum((logccdf(Logistic(), p.c[j] - eta[i]) for j in 1:y[i]-1); init=0.0) +
                    (y[i] == 3 ? 0.0 : logcdf(Logistic(), p.c[y[i]] - eta[i]))
            else
                logpdf(Normal(eta[i], data.sigma[i]), y[i])
            end
        end
        out + logpdf(Normal(), p.a) + (kind === :stopping ? sum(logpdf.(Normal(), p.c)) : 0.0)
    end
    return (; kind, data, bound, built, u, sampler, oracle)
end

function _missing_fd(f, u)
    h = cbrt(eps(Float64))
    [(f(u + h*e) - f(u - h*e))/(2h) for e in eachcol(Matrix{Float64}(I, length(u), length(u)))]
end

@testset "missing response binding retains concrete numeric storage" begin
    for T in (Float32, Float64, BigFloat)
        data = (; y=Union{Missing,T}[T(0.2), missing, T(0.4)], x=T[T(0.1), -1, T(0.3)])
        ast = quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                y[i] ~ Normal(a, sqrt(x[i]))
            end
        end
        bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
        @test eltype(bound.columns[:y]) === T
        @test size(bound.columns[:y]) == size(data.y)
        @test bound.columns[:y][1] == data.y[1]
        @test bound.columns[:y][3] == data.y[3]
        @test all(v -> !(v isa AbstractArray{<:Real}) || isconcretetype(eltype(v)), values(bound.columns))
    end
end

@testset "missing design-product rows guard density values and ordinary reverse" begin
    for head in (:normal, :bernoulli, :poisson)
        y = head === :normal ? Union{Missing,Float64}[0.2, missing, 0.5, missing] :
            Union{Missing,Int}[1, missing, 0, missing]
        # Poisson's inactive rates overflow. A zero selected output must also
        # have zero derivative, rather than multiplying an infinite tape by 0.
        data = (; y, x1=[0.1, 10000.0, -0.3, 10000.0], x2=[0.2, 0.2, 0.4, -0.2])
        saved = deepcopy(data)
        rhs = head === :normal ? :(Normal.(alpha .+ X * beta, 0.7)) :
            head === :bernoulli ? :(BernoulliLogit.(alpha .+ X * beta)) :
            :(Poisson.(exp.(alpha .+ X * beta)))
        ast = quote
            X = hcat(x1, x2)
            alpha ~ Normal(0, 1)
            beta[axes(X, 2)] .~ Normal.(0, 1)
            y .~ $rhs
        end
        bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; alpha=0.2, beta=[0.3, -0.1]))
        sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
        function oracle(v)
            p = constrain(built.layout, v)
            eta = p.alpha .+ hcat(data.x1, data.x2) * p.beta
            out = logpdf(Normal(), p.alpha) + sum(logpdf.(Normal(), p.beta))
            for i in eachindex(y)
                ismissing(y[i]) && continue
                family = head === :normal ? Normal(eta[i], 0.7) :
                    head === :bernoulli ? Bernoulli(1/(1 + exp(-eta[i]))) : Poisson(exp(eta[i]))
                out += logpdf(family, y[i])
            end
            out
        end
        for v in (u, u .+ [0.1, -0.05, 0.03])
            value, gradient = sampler_value_and_gradient!(sampler, similar(v), v)
            @test value ≈ oracle(v)
            @test gradient ≈ _missing_fd(oracle, v) rtol=1e-5 atol=1e-8
            pw = Base.invokelatest(prepare_query(built, bound, :pointwise), v).y
            @test length(pw) == 4
            @test all(iszero, pw[[2, 4]])
        end
        @test bound.n_obs == 4
        @test isequal(data, saved)
    end
end

@testset "condition refreshes observation presence without changing caller data" begin
    fx = _missing_fixture(Union{Missing,Float64}[0.1, missing, 0.4])
    saved = deepcopy(fx.data)
    original_pw = Base.invokelatest(prepare_query(fx.built, fx.bound, :pointwise), fx.u).y
    for replacement in ((; y=[0.2, 0.3, 0.5]),
            (; y=Union{Missing,Float64}[missing, 0.3, 0.5]),
            (; y=fill(missing, 3)), (; x=[-0.2, 0.5, 0.8]))
        data = merge(fx.data, replacement)
        bound = condition(fx.bound; replacement...)
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, fx.u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
        pointwise(v) = let p=constrain(built.layout, v)
            [ismissing(y) ? 0.0 : logpdf(Normal(p.a + p.b*x, 0.7), y)
                for (y, x) in zip(data.y, data.x)]
        end
        oracle(v) = let p=constrain(built.layout, v)
            logpdf(Normal(), p.a) + logpdf(Normal(), p.b) + sum(pointwise(v))
        end
        value, gradient = sampler_value_and_gradient!(sampler, similar(fx.u), fx.u)
        @test value ≈ oracle(fx.u)
        @test gradient ≈ _missing_fd(oracle, fx.u) rtol=1e-5 atol=1e-8
        @test Base.invokelatest(prepare_query(built, bound, :pointwise), fx.u).y ≈ pointwise(fx.u)
        @test bound.n_obs == 3
        @test isequal(fx.data, saved)
    end
    @test Base.invokelatest(prepare_query(fx.built, fx.bound, :pointwise), fx.u).y == original_pw
end

@testset "a missing plate cell skips its invalid local arithmetic" begin
    for scale in (false, true)
    data = (; y=Union{Missing,Float64}[0.1, missing, 0.4], x=[0.2, -1.0, 0.5])
    ast = scale ? quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a + b*x[i], sqrt(x[i]))
        end
    end : quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            mu = a + b * sqrt(x[i])
            y[i] ~ Normal(mu, 0.7)
        end
    end
    saved = deepcopy(data)
    bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a=0.2, b=-0.3))
    oracle(v) = logpdf(Normal(), v[1]) + logpdf(Normal(), v[2]) +
        sum(logpdf(Normal(v[1] + v[2]*(scale ? data.x[i] : sqrt(data.x[i])),
            scale ? sqrt(data.x[i]) : 0.7), data.y[i]) for i in (1, 3))
    sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ oracle(u)
    @test gradient ≈ _missing_fd(oracle, u) rtol=1e-5 atol=1e-8
    @test Base.invokelatest(prepare_query(built, bound, :pointwise), u).y[2] == 0.0
    @test isequal(data, saved)
    end
end

# A response whose type admits `missing` has its presence mask however many
# entries are missing, none included, and a guarded plate argument reads that
# mask as data, never as a constant spliced into the program (todo 1lg85rv;
# constraints: keep numeric values out of generated programs). One program
# then serves every absence pattern.
@testset "presence is a data column whatever the absence pattern" begin
    for y in (Union{Missing,Float64}[0.1, 0.2, 0.4], Union{Missing,Float64}[0.1, missing, 0.4])
        fx = _missing_fixture(y; plate=true)
        @test fx.bound.columns[:_rkppl_present_y] == .!ismissing.(y)
        exprs, derived = ReactiveKernelsPPL._definition_exprs(fx.bound)
        guarded = [ReactiveKernelsPPL._guard_missing_observation_argument(k, ex, fx.bound,
                       fx.bound.columns) for (k, ex) in exprs if k in derived]
        @test any(g -> occursin("_rkppl_present_y", string(g)), guarded)
        @test !any(g -> occursin("QuoteNode", string(g)), guarded)
        value, gradient = sampler_value_and_gradient!(fx.sampler, similar(fx.u), fx.u)
        @test value ≈ fx.oracle(fx.u)
        @test gradient ≈ _missing_fd(fx.oracle, fx.u) rtol=1e-5 atol=1e-8
    end
    # A response with no `missing` in its type has no mask.
    @test !haskey(_missing_fixture([0.1, 0.2, 0.4]; plate=true).bound.columns, :_rkppl_present_y)
end

@testset "presence guards use ordinary response family code" begin
    for kind in (:binomial, :bernoulli, :beta, :stopping, :invalid_missing_scale)
        fx = _missing_family_fixture(kind)
        saved = deepcopy(fx.data)
        value, gradient = sampler_value_and_gradient!(fx.sampler, similar(fx.u), fx.u)
        @test value ≈ fx.oracle(fx.u)
        @test gradient ≈ _missing_fd(fx.oracle, fx.u) rtol=1e-5 atol=1e-8
        pw = Base.invokelatest(prepare_query(fx.built, fx.bound, :pointwise), fx.u).y
        @test length(pw) == 4
        @test pw[2] == 0.0
        @test isequal(fx.data, saved)
    end
end

@testset "whole responses skip missing observations automatically" begin
    for y in (Union{Missing,Float64}[0.1, missing, 0.4],
            Union{Missing,Float64}[missing, missing, missing],
            fill(missing, 3), Union{Missing,Float64}[0.1, 0.2, 0.4],
            Union{Missing,Float64}[],
            Union{Missing,Float64}[0.1 missing; missing 0.2; 0.4 missing]),
            plate in (false, true)
        plate && ndims(y) != 1 && continue
        before = copy(y)
        fx = _missing_fixture(y; plate)
        @test all(v -> v isa Number || isconcretetype(eltype(v)), values(fx.bound.columns))
        @test all(v -> v isa Number || !any(ismissing, v), values(fx.bound.columns))
        @test fx.bound.n_obs == length(y)
        @test length(fx.u) == 2
        for u in (fx.u, fx.u .+ [0.15, -0.2])
            value, gradient = sampler_value_and_gradient!(fx.sampler, similar(u), u)
            @test value ≈ fx.oracle(u)
            @test gradient ≈ _missing_fd(fx.oracle, u) rtol=5e-6 atol=1e-8
            pw = Base.invokelatest(prepare_query(fx.built, fx.bound, :pointwise), u).y
            @test size(pw) == size(y)
            @test all(iszero, pw[ismissing.(y)])
        end
        @test isequal(y, before)
    end
end

@testset "missing response skipping retains full computed values and latent declarations" begin
    data = (; y=Union{Missing,Float64}[0.1, missing, 0.4, missing],
        x=[0.1, -0.2, 0.3, 0.4], g=[1, 2, 1, 2], rows=[4, 2, 3, 1])
    ast = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        r[levels(g)] .~ Normal.(0, 1)
        mu = a .+ r[g]
        @plate for i in 1:4
            y[i] ~ Normal(mu[i] + b * x[i], 0.7)
        end
    end
    bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a=0.2, b=-0.1, r=[0.1, -0.2]))
    oracle(v) = let p=constrain(built.layout, v)
        logpdf(Normal(), p.a) + logpdf(Normal(), p.b) + sum(logpdf.(Normal(), p.r)) +
            sum(logpdf(Normal(p.a + p.r[data.g[i]] + p.b*data.x[i], 0.7), data.y[i])
                for i in (1, 3))
    end
    sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ oracle(u)
    @test gradient ≈ _missing_fd(oracle, u) rtol=1e-5
    @test length(constrain(built.layout, u).r) == 2
    @test bound.n_obs == 4
    # The authored gather keeps its order; missing selected entries are
    # masked automatically within that selection.
    gathered = quote
        a ~ Normal(0, 1)
        y[rows] .~ Normal.(a, 0.7)
    end
    gb = bind_data(lower_rkppl(gathered, data; conditioned=keys(data)), data)
    gk = build_kernel(gb)
    pw = Base.invokelatest(prepare_query(gk, gb, :pointwise), [0.2])
    @test only(values(pw)) ≈ [0.0, 0.0, logpdf(Normal(0.2, 0.7), 0.4), logpdf(Normal(0.2, 0.7), 0.1)]
    @test all(v -> v isa Number || isconcretetype(eltype(v)), values(gb.columns))
end

@testset "authored selections mask only their selected missing entries" begin
    # USER 1stmpbw: subset and empty selections score exactly their entries.
    function check_selection(ast, data, rows)
        original = deepcopy(data)
        bound = bind_data(lower_rkppl(ast, data; conditioned=keys(data)), data)
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; a = 0.2))
        points(a) = [ismissing(data.y[i]) ? 0.0 : logpdf(Normal(a, 0.7), data.y[i])
            for i in rows]
        oracle(v) = let a = constrain(built.layout, v).a
            logpdf(Normal(), a) + sum(points(a); init = 0.0)
        end
        sampler = prepare_sampler(built, bound, u;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ oracle(u)
        @test gradient ≈ _missing_fd(oracle, u) rtol=1e-5 atol=1e-7
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        @test only(values(pointwise)) ≈ points(0.2)
        @test isequal(data, original)
    end
    for y in ([0.1, 0.2, 0.3], Union{Missing,Float64}[missing, missing, 0.3], fill(missing, 3))
        for range in (:(2:3), :(1:0))
            ast = quote
                a ~ Normal(0, 1)
                @plate for i in $range
                    y[i] ~ Normal(a, 0.7)
                end
            end
            data = (; y)
            rows = range == :(2:3) ? (2:3) : (1:0)
            check_selection(ast, data, rows)
        end
        data = (; y, rows=[2, 3])
        ast = quote
            a ~ Normal(0, 1)
            y[rows] .~ Normal.(a, 0.7)
        end
        check_selection(ast, data, data.rows)
    end
end
