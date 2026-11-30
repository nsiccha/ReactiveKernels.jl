using ReactiveKernels, ReactiveKernelsPPL, Distributions, Test,
    DifferentiationInterface, Enzyme

function _cjb_density(expr, data, u; conditioned=())
    bound = bind_data(lower_rkppl(expr, data; conditioned), data)
    built = build_kernel(bound)
    q = prepare_query(built, bound, :sampler)
    return Base.invokelatest(q, u), built, bound
end

function _cjb_error(expr, data, u; conditioned=())
    try
        _cjb_density(expr, data, u; conditioned)
        return ""
    catch err
        return sprint(showerror, err)
    end
end

@testset "cell constructor arguments keep their whole Julia values" begin
    data = (; mm=[[0.1, 0.3], [-0.2]], yy=[[0.4, 0.2], [0.5]], s=0.7)
    for st in (:(v[i] .~ Normal(mm[i], s)), :(v[i] ~ Normal(mm[i], s)),
            :(v[i] ~ Normal.(mm[i], s)), :(v[i] ~ Normal(zeros(4), 1)))
        expr = quote
            @plate for i in eachindex(mm)
                $st
            end
        end
        @test occursin("must be numbers", _cjb_error(expr, data, zeros(3)))
    end
    for rhs in (:(Normal(mm[i] .+ t, s)), :(Normal.(mm[i] .+ t, s)))
        expr = quote
            t ~ Normal(0, 1)
            @plate for i in eachindex(yy)
                yy[i] .~ $rhs
            end
        end
        if rhs.head === :call
            @test occursin("must be numbers", _cjb_error(expr, data, [0.2]; conditioned=(:yy,)))
        else
            value, _, _ = _cjb_density(expr, data, [0.2]; conditioned=(:yy,))
            expected = logpdf(Normal(), 0.2) + sum(sum(logpdf.(Normal.(data.mm[i] .+ 0.2, data.s), data.yy[i])) for i in eachindex(data.yy))
            @test value ≈ expected
        end
    end
    for source in (:data, :definition, :parameter)
        setup = source === :data ? Expr(:block) : source === :definition ?
            :(v = m .* 1) : :(v[1:K] .~ Normal.(0, 1))
        expr = quote
            @plate for i in eachindex(y)
                y[i] ~ Normal(v, 1)
            end
        end
        source === :data || pushfirst!(expr.args, setup)
        d = source === :data ? (; y=[0.1,0.4], v=[0.2,0.3]) :
            (; y=[0.1,0.4], m=[0.2,0.3], K=2)
        u = source === :parameter ? [0.2,0.3] : Float64[]
        @test occursin("must be numbers", _cjb_error(expr, d, u; conditioned=(:y,)))
    end
    for mean in (:v2, :(v2[k]))
        expr = quote
            @plate for k in levels(g)
                c[k] ~ Normal($mean, s)
            end
            y .~ Normal.(c[g], s)
        end
        d = (; g=[1,2,1], y=[0.1,0.3,0.5], v2=[0.2,-0.4], s=0.7)
        if mean isa Symbol
            @test occursin("must be numbers", _cjb_error(expr, d, [0.3,-0.2]; conditioned=(:y,)))
        else
            value, _, _ = _cjb_density(expr, d, [0.3,-0.2]; conditioned=(:y,))
            expected = sum(logpdf.(Normal.(d.v2,d.s), [0.3,-0.2])) +
                sum(logpdf.(Normal.([0.3,-0.2][d.g],d.s),d.y))
            @test value ≈ expected
        end
    end
end

@testset "names-only plate arguments validate their bound result" begin
    for domain in (:(1:2), :(eachindex(y)))
        expr = quote
            a ~ Normal(0,1)
            @plate for i in $domain
                y[i] ~ Normal(a + x[i],s)
            end
        end
        d = (; y=[0.2,0.5],x=[-0.1,0.3],s=0.7)
        expected = logpdf(Normal(),0.1) + sum(logpdf.(Normal.(0.1 .+ d.x,d.s),d.y))
        for input in (keys(d),d)
            plan = lower_rkppl(expr,input;conditioned=(:y,))
            bound = bind_data(plan,d)
            built = build_kernel(bound)
            q = prepare_query(built,bound,:sampler)
            @test Base.invokelatest(q,[0.1]) ≈ expected
            err = try
                bind_data(plan,merge(d,(; s=[0.7,0.8])))
                ""
            catch e
                sprint(showerror,e)
            end
            @test occursin("must be numbers",err)
        end
    end
end

@testset "one-draw cells preserve the dot that gives Ref its meaning" begin
    for rhs in (:(Normal.(Ref(m),s)), :(Normal(Ref(m),s)))
        expr = quote
            @plate for i in eachindex(y)
                y[i] ~ $rhs
            end
        end
        d = (; y=[0.1,0.3],m=0.2,s=0.7)
        if rhs.head === :.
            value, _, _ = _cjb_density(expr,d,Float64[];conditioned=(:y,))
            @test value ≈ sum(logpdf.(Normal(d.m,d.s),d.y))
            @test occursin("must be numbers", _cjb_error(expr,
                (; y=d.y,m=[0.2,0.4],s=d.s),Float64[];conditioned=(:y,)))
        else
            @test occursin("must be numbers", _cjb_error(expr,d,Float64[];conditioned=(:y,)))
        end
    end
    scan = quote
        @scan begin
            u[1] .~ Normal.(Ref(m),1)
            for t in 2:T
                u[t] .~ Normal.(Ref(u[t-1]),s)
            end
        end
        y .~ Normal.(u,1)
    end
    d = (; y=[0.1,0.3],T=2,m=0.2,s=0.7)
    value, _, _ = _cjb_density(scan,d,[0.2,0.4];conditioned=(:y,))
    @test value ≈ logpdf(Normal(d.m,1),0.2) + logpdf(Normal(0.2,d.s),0.4) +
        sum(logpdf.(Normal.([0.2,0.4],1),d.y))
end

@testset "whole vector laws retain Ref semantics inside cells" begin
    for st in (:(y[i] ~ Categorical(p)), :(y[i] ~ Categorical.(Ref(p))),
            :(y[i] .~ Categorical.(Ref(p))), :(y[i] .~ Ref(Categorical(p))))
        expr = quote
            @plate for i in eachindex(y)
                $st
            end
        end
        for n in (1,3)
            d = (; y=fill(2,n), p=[0.2,0.5,0.3])
            value, _, _ = _cjb_density(expr,d,Float64[];conditioned=(:y,))
            @test value ≈ n * logpdf(Categorical(d.p),2)
        end
    end
end

@testset "declared array locals in plate cells" begin
    expr = quote
        @plate for i in eachindex(y)
            z[1:K] .~ Normal.(0, 1)
            y[i] ~ Normal(sum(z), 1)
        end
    end
    for n in (0, 2, 5), k in (0, 3)
        data = (; y = collect(range(0.1; step=0.2, length=n)), K=k)
        u = collect(range(-0.3; step=0.1, length=n*k))
        value, built, bound = _cjb_density(expr, data, u; conditioned=(:y,))
        expected = sum(logpdf.(Normal(), u)) +
            sum(logpdf(Normal(sum(u[(i-1)*k+1:i*k]), 1), data.y[i]) for i in 1:n; init=0.0)
        @test value ≈ expected
        @test length(coordinate_names(built.layout)) == n*k
    end
end

@testset "declared matrix rows in plate cells" begin
    expr = quote
        @plate for i in eachindex(y)
            z[i, 1:K] .~ Normal.(0, 1)
            y[i] ~ Normal(sum(z[i, :]), 1)
        end
    end
    for n in (0, 2, 5), k in (0, 3)
        data = (; y = collect(range(0.1; step=0.2, length=n)), K=k)
        u = collect(range(-0.3; step=0.1, length=n*k))
        value, built, bound = _cjb_density(expr, data, u; conditioned=(:y,))
        z = reshape(u, n, k)
        expected = sum(logpdf.(Normal(), u)) +
            sum(logpdf(Normal(sum(z[i, :]), 1), data.y[i]) for i in 1:n; init=0.0)
        @test value ≈ expected
        @test constrain(built.layout, u).z == z
    end
end

@testset "a scalar response broadcasts against a whole shared vector in its cell" begin
    expr = quote
        t ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(m .+ t, s)
        end
    end
    for n in (0, 2, 5)
        data = (; y = collect(range(0.1; step=0.2, length=n)), m=[-0.3, 0.8, 1.2], s=0.7)
        for t in (-0.2, 0.4)
            value, _, _ = _cjb_density(expr, data, [t]; conditioned=(:y,))
            expected = logpdf(Normal(), t) +
                sum(logpdf(Normal(m+t, data.s), y) for m in data.m, y in data.y; init=0.0)
            @test value ≈ expected
        end
    end
    data_only = quote
        @plate for i in eachindex(y)
            y[i] .~ Normal.(m, s)
        end
    end
    for n in (0,2,5)
        d = (; y=fill(0.2,n), m=[-0.3,0.8,1.2], s=0.7)
        value, built, bound = _cjb_density(data_only,d,Float64[]; conditioned=(:y,))
        @test value ≈ sum(logpdf(Normal(m,d.s),y) for m in d.m,y in d.y; init=0.0)
        pw = Base.invokelatest(prepare_query(built,bound,:pointwise),Float64[]).y
        @test bound.n_obs == n
        @test length(pw) == n
        @test all(pw .≈ [logpdf.(Normal.(d.m,d.s),y) for y in d.y])
    end
end

@testset "scan seed and step preserve scalar Julia broadcasting" begin
    for seed in (:(u[1] ~ Normal(0, 1)), :(u[1] ~ Normal.(0, 1)),
            :(u[1] .~ Normal(0, 1)), :(u[1] .~ Normal.(0, 1))),
        draw in (:(eps ~ Normal(0, 1)), :(eps ~ Normal.(0, 1)),
            :(eps .~ Normal(0, 1)), :(eps .~ Normal.(0, 1)))
        expr = quote
            @scan begin
                $seed
                for t in 2:T
                    $draw
                    u[t] = u[t-1] + eps
                end
            end
            y .~ Normal.(u, 0.7)
        end
        for n in (1, 3)
            data = (; T=n, y=fill(0.3, n))
            u = collect(range(-0.1; step=0.2, length=n))
            value, _, _ = _cjb_density(expr, data, u; conditioned=(:y,))
            expected = sum(logpdf.(Normal(), u)) +
                sum(logpdf.(Normal.(cumsum(u), 0.7), data.y))
            @test value ≈ expected
        end
    end
end

function _cjb_reverse(expr, data, u, oracle; conditioned=(:y,))
    saved = deepcopy(data)
    _, built, bound = _cjb_density(expr, data, u; conditioned)
    sampler = prepare_sampler(built, bound, u;
        backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for shift in (0.0, 0.13)
        v = u .+ shift
        before = copy(v)
        value, gradient = sampler_value_and_gradient!(sampler, similar(v), v)
        h = cbrt(eps(Float64))
        fd = map(eachindex(v)) do j
            up, dn = copy(v), copy(v)
            up[j] += h
            dn[j] -= h
            (oracle(up) - oracle(dn))/(2h)
        end
        @test value ≈ oracle(v) rtol=1e-11
        @test gradient ≈ fd rtol=2e-6 atol=2e-7
        @test v == before
    end
    @test data == saved
    return built
end

_cjb_structure(built) = [(e.kind, e.depth) for e in recipe_inventory(built.spec)
    if e.kind !== :ordinary]

@testset "inactive plate and scan cells do not evaluate constructor arguments" begin
    for declaration in (:(z[i] ~ Normal(m,1)), :(z[1:K] .~ Normal(m,1)))
        expr = quote
            @plate for i in eachindex(x)
                $declaration
            end
        end
        d = (; x=Float64[], m=[0.2,0.3], K=2)
        value, _, _ = _cjb_density(expr,d,Float64[])
        @test value == 0.0
    end
    scan = quote
        @scan begin
            u[1] .~ Normal.(0,1)
            for t in 2:T
                eps .~ Normal.(m,1)
                u[t] = u[t-1] + eps
            end
        end
        y .~ Normal.(u,1)
    end
    d = (; T=1, m=[0.2,0.3], y=[0.4])
    value, _, _ = _cjb_density(scan,d,[0.2]; conditioned=(:y,))
    @test value ≈ logpdf(Normal(),0.2) + logpdf(Normal(0.2,1),0.4)
    @test occursin("must be numbers", _cjb_error(scan,
        (; T=2,m=d.m,y=[0.4,0.1]),[0.2,0.3]; conditioned=(:y,)))
end

@testset "sized cell arrays retain Julia layout and ordinary reverse" begin
    # Like the existing unsized cell-array AD cases, sampled array arguments
    # need Enzyme's make_zero_atomic_fields repair for nested plate caches.
    # Keep ordinary Reverse here so the prerequisite remains observable.
    for row in (false, true)
        lhs = row ? :(z[i, 1:K]) : :(z[1:K])
        read = row ? :(z[i, :]) : :z
        expr = quote
            t ~ Normal(0, 1)
            @plate for i in eachindex(y)
                $lhs .~ Normal.(m[i] .+ t, s)
                y[i] ~ Normal(sum($read), 1)
            end
        end
        structures = Any[]
        for (n,k) in ((2,2), (5,3))
            d = (; y=[0.2i for i in 1:n],
                m=[[0.1i - 0.05j for j in 1:k] for i in 1:n], K=k, s=0.7)
            u = [0.1sin(j) for j in 1:1+n*k]
            function oracle(v)
                z = row ? reshape(v[2:end], n,k) : permutedims(reshape(v[2:end],k,n))
                logpdf(Normal(),v[1]) + sum(sum(logpdf.(Normal.(d.m[i] .+ v[1],d.s),z[i,:])) +
                    logpdf(Normal(sum(z[i,:]),1),d.y[i]) for i in 1:n)
            end
            built = _cjb_reverse(expr,d,u,oracle)
            push!(structures, _cjb_structure(built))
            if row
                entry = only(e for e in built.layout.entries if e.name === :z)
                @test entry.axes !== nothing
                @test all(a -> a isa Symbol || a isa Expr, entry.axes)
            end
        end
        @test structures[1] == structures[2]
        @test any(x -> x[1] === :plate, first(structures))
    end
end

@testset "shared vector cells and dotted scans retain ordinary reverse" begin
    shared = quote
        t ~ Normal(0,1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(m .+ t, s)
        end
    end
    scan = quote
        a ~ Normal(0,1)
        @scan begin
            u[1] .~ Normal.(a,1)
            for t in 2:T
                eps .~ Normal.(0,s)
                u[t] = u[t-1] + eps
            end
        end
        y .~ Normal.(u,0.7)
    end
    structures = Dict(:shared=>Any[], :scan=>Any[])
    for n in (2,5)
        d = (; y=[0.2i for i in 1:n], m=[-0.3,0.2,0.8], s=0.6, T=n)
        shared_oracle(v) = logpdf(Normal(),v[1]) +
            sum(logpdf(Normal(m+v[1],d.s),y) for m in d.m, y in d.y)
        b = _cjb_reverse(shared,d,[0.2],shared_oracle)
        push!(structures[:shared],_cjb_structure(b))
        scan_oracle(v) = logpdf(Normal(),v[1]) + logpdf(Normal(v[1],1),v[2]) +
            sum(logpdf.(Normal(0,d.s),v[3:end])) +
            sum(logpdf.(Normal.(cumsum(v[2:end]),0.7),d.y))
        b = _cjb_reverse(scan,d,[0.1cos(j) for j in 1:n+1],scan_oracle)
        push!(structures[:scan],_cjb_structure(b))
    end
    @test structures[:shared][1] == structures[:shared][2]
    @test structures[:scan][1] == structures[:scan][2]
end

@testset "dotted observed scan cells keep their conditional density" begin
    top = quote
        phi ~ Normal(0,1)
        @scan begin
            y[1] .~ Normal.(phi,1)
            for t in 2:T
                y[t] .~ Normal.(phi * y[t-1],1)
            end
        end
    end
    nested = quote
        phi ~ Normal(0,1)
        @plate for g in eachindex(y)
            T = length(y[g])
            @scan begin
                y[g][1] .~ Normal.(phi,1)
                for t in 2:T
                    y[g][t] .~ Normal.(phi * y[g][t-1],1)
                end
            end
        end
    end
    series_score(y,p) = logpdf(Normal(p,1),y[1]) +
        sum(logpdf(Normal(p*y[t-1],1),y[t]) for t in 2:length(y); init=0.0)
    for n in (1,3)
        y = [0.2sin(t) for t in 1:n]
        _cjb_reverse(top,(; y,T=n),[0.2],
            v -> logpdf(Normal(),v[1]) + series_score(y,v[1]))
        ys = [y, [0.3cos(t) for t in 1:n+1]]
        _cjb_reverse(nested,(; y=ys),[0.2],
            v -> logpdf(Normal(),v[1]) + sum(series_score(s,v[1]) for s in ys))
    end
end
