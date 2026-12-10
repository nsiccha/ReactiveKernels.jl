module VectorBroadcastChecks
using Test, ReactiveKernels, ReactiveKernelsPPL, LinearAlgebra
import Distributions as D

function vector_broadcast_value(ast, inputs, observations)
    model = Core.eval(@__MODULE__, :(@rkppl $ast))
    plan = Base.invokelatest(|, Base.invokelatest(model; inputs...), observations)
    built = build_kernel(plan)
    query = prepare_query(built, plan, :likelihood)
    return Base.invokelatest(query, zeros(built.layout.total)), built
end

struct BroadcastNormal{M,S}
    mean::M
    scale::S
end
ReactiveKernelsPPL.sampling_logdensity(d::BroadcastNormal, y::Number) =
    -log(d.scale) - 0.5log(2pi) - 0.5abs2((y - d.mean) / d.scale)

@testset "shared vector constructors preserve statement roles" begin
    normalize = ReactiveKernelsPPL._shared_vector_constructor
    @test normalize(:(Categorical.(Ref(p)))) == :(Categorical(p))
    @test normalize(:(MvNormal.(Ref(mu), Ref(S)))) == :(MvNormal(mu, S))
    @test normalize(:(Categorical.(p))) == :(Categorical.(p))
    @test normalize(:(Ref(Categorical(p)))) == :(Ref(Categorical(p)))
    @test normalize(:(Ref(Categorical(p))); broadcast=true) == :(Categorical(p))
end

@testset "whole-vector laws retain constructor broadcasting" begin
    p = [0.2, 0.3, 0.5]
    y = [1, 3, 2, 3]
    for rhs in (:(Categorical(p)), :(Categorical.(Ref(p))), :(Ref(Categorical(p))))
        value, _ = vector_broadcast_value(quote
            y .~ $rhs
        end, (;p), (;y))
        @test value ≈ sum(D.logpdf.(D.Categorical(p), y))
    end
    value, _ = vector_broadcast_value(quote
        q = p ./ sum(p)
        y .~ Categorical(q)
    end, (;p), (;y))
    @test value ≈ sum(log.(p[y]))
    @test_throws DomainError ReactiveKernelsPPL._ppl_categorical_broadcast_probabilities(p)
    @test ReactiveKernelsPPL._ppl_categorical_broadcast_probabilities([1.0]) == [[1.0]]
    value, _ = vector_broadcast_value(quote
        y .~ Categorical.(0.2, 0.8)
    end, (;), (;y=[1, 2, 2]))
    @test value ≈ log(0.2) + 2log(0.8)
    for rhs in (:(Categorical.(p1, p2)), :(Categorical(p1, p2)), :(Categorical.(n)))
        value, _ = vector_broadcast_value(quote
            y[axes(x, 1)] .~ $rhs
        end, (;p1=0.2, p2=0.8, n=2, x=zeros(3)), (;y=[1, 2, 2]))
        expected = rhs == :(Categorical.(n)) ? 3log(0.5) : log(0.2) + 2log(0.8)
        @test value ≈ expected
    end
    @test_throws DomainError vector_broadcast_value(quote
        y .~ Categorical.(p)
    end, (;p), (;y=y[1:length(p)]))
    @test_throws DomainError vector_broadcast_value(quote
        w ~ Dirichlet([1.0, 1.0, 1.0])
        y .~ Categorical.(w)
    end, (;), (;y=[1, 2, 3]))
    for rhs in (:(Categorical(p)), :(Categorical.(Ref(p))), :(Ref(Categorical(p))))
        value, _ = vector_broadcast_value(quote
            y[axes(x, 1)] .~ $rhs
        end, (;p, x=zeros(length(y))), (;y))
        @test value ≈ sum(log.(p[y]))
    end
    ps = [p, reverse(p), p, reverse(p)]
    for lhs in (:y, :(y[axes(x, 1)]))
        value, _ = vector_broadcast_value(quote
            $lhs .~ Categorical.(ps)
        end, (;ps, x=zeros(length(y))), (;y))
        @test value ≈ sum(log(ps[i][y[i]]) for i in eachindex(y))
    end
    counts = [2, 3, 4, 4]
    for lhs in (:y, :(y[axes(x, 1)]))
        value, _ = vector_broadcast_value(quote
            $lhs .~ Categorical.(counts)
        end, (;counts, x=zeros(length(y))), (;y))
        @test value ≈ sum(D.logpdf(D.Categorical(counts[i]), y[i]) for i in eachindex(y))
    end
end

@testset "latent categorical arrays retain constructor broadcasting" begin
    p, z = [0.2, 0.3, 0.5], [1, 2, 2]
    ps, counts = [p, reverse(p), p], [2, 3, 4]
    for (rhs, inputs, expected) in (
            (:(Categorical(p)), (;p), sum(log.(p[z]))),
            (:(Categorical.(Ref(p))), (;p), sum(log.(p[z]))),
            (:(Ref(Categorical(p))), (;p), sum(log.(p[z]))),
            (:(Categorical.(ps)), (;ps), sum(log(ps[i][z[i]]) for i in eachindex(z))),
            (:(Categorical.(counts)), (;counts), -sum(log, counts)),
            (:(Categorical.(p1, p2)), (;p1=0.2, p2=0.8), log(0.2) + 2log(0.8)))
        model = Core.eval(@__MODULE__, :(@rkppl begin
            z[axes(x, 1)] .~ $rhs
        end))
        plan = Base.invokelatest(model; inputs..., x=zeros(length(z)))
        built = build_kernel(plan)
        prior = prepare_query(built, plan, :prior)
        @test Base.invokelatest(prior, Float64[], (;z)) ≈ expected
    end
end

@testset "shared vector constructors validate before empty observations" begin
    Y, M = zeros(0, 2), zeros(0, 2)
    mu, badS = zeros(2), [1.0 0.0; 0.0 -1.0]
    for rhs in (:(MvNormal(mu, badS)), :(Ref(MvNormal(mu, badS))),
            :(MvNormalCholesky(mu, badS)), :(Ref(MvNormalCholesky(mu, badS))),
            :(MvNormal.(Ref(mu), Ref(badS))),
            :(MvNormalCholesky.(Ref(mu), Ref(badS))))
        @test_throws ArgumentError vector_broadcast_value(quote
            eachrow(Y) .~ $rhs
        end, (;mu, badS), (;Y))
    end
    for rhs in (:(MvNormal.(eachrow(M), Ref(badS))),
            :(MvNormalCholesky.(eachrow(M), Ref(badS))))
        value, _ = vector_broadcast_value(quote
            eachrow(Y) .~ $rhs
        end, (;M, badS), (;Y))
        @test value == 0.0
    end
    for head in (:MvNormal, :MvNormalCholesky)
        rhs = Expr(:call, head, :mu, :S)
        @test_throws ArgumentError vector_broadcast_value(quote
            eachrow(Y) .~ $rhs
        end, (;mu=0.0, S=Matrix{Float64}(I, 2, 2)), (;Y))
        @test_throws DimensionMismatch vector_broadcast_value(quote
            eachrow(Y) .~ $rhs
        end, (;mu, S=ones(1, 1)), (;Y))
    end
    for rhs in (:(Categorical(p1, p2)), :(Categorical.(p1, p2)),
            :(Categorical.(0.2, 0.2)), :(Categorical.(Ref(p))))
        @test_throws DomainError vector_broadcast_value(quote
            y .~ $rhs
        end, (;p1=0.2, p2=0.2, p=[0.2, 0.2]), (;y=Int[]))
    end
    for (rhs, inputs) in ((:(Categorical.(p1, p2)), (;p1=0.2, p2=0.8)),
            (:(Categorical.(p)), (;p=Float64[])))
        value, _ = vector_broadcast_value(quote
            y .~ $rhs
        end, inputs, (;y=Int[]))
        @test value == 0.0
    end
end

@testset "whole and sliced multivariate observations" begin
    mu = [0.1, -0.2]
    S = [1.4 0.2; 0.2 0.8]
    y = [0.4, 0.7]
    value, _ = vector_broadcast_value(quote
        y ~ MvNormal(mu, S)
    end, (;mu, S), (;y))
    @test value ≈ D.logpdf(D.MvNormal(mu, S), y)

    bodies = Dict{String,Any}()
    for n in (0, 1, 3)
        Y = repeat(reshape(y, 1, :), n, 1)
        M = repeat(reshape(mu, 1, :), n, 1)
        for rhs in (:(MvNormal(mu, S)), :(Ref(MvNormal(mu, S))),
                :(MvNormal.(eachrow(M), Ref(S))))
            value, built = vector_broadcast_value(quote
                eachrow(Y) .~ $rhs
            end, (;mu, S, M), (;Y))
            @test value ≈ n * D.logpdf(D.MvNormal(mu, S), y)
            body = Base.remove_linenums!(deepcopy(built.program))
            key = string(rhs)
            if haskey(bodies, key)
                @test body == bodies[key]
            else
                bodies[key] = body
            end
        end
    end
    L = Matrix(cholesky(S).L)
    y1, y2 = [0.4, 0.7, -0.2], [0.7, -0.1, 0.2]
    mu1, mu2 = fill(mu[1], 3), fill(mu[2], 3)
    value, _ = vector_broadcast_value(quote
        eachrow(hcat(y1, y2)) .~
            MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
    end, (;mu1, mu2, L), (;y1, y2))
    @test value ≈ sum(D.logpdf(D.MvNormal(mu, S), [a, b]) for (a, b) in zip(y1, y2))
    value, _ = vector_broadcast_value(quote
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(
            eachrow(hcat(mu1 .+ zeros(length(y1)), mu2)), Ref(L))
    end, (;mu1=mu[1], mu2, L), (;y1, y2))
    @test value ≈ sum(D.logpdf(D.MvNormal(mu, S), [a, b]) for (a, b) in zip(y1, y2))

    Y = hcat(y1, y2)
    value, _ = vector_broadcast_value(quote
        eachrow(Y[axes(x, 1), 1:2]) .~ Ref(MvNormal(mu, S))
    end, (;mu, S, x=zeros(length(y1))), (;Y))
    @test value ≈ sum(D.logpdf(D.MvNormal(mu, S), row) for row in eachrow(Y))
    M = reshape(mu, 1, :)
    for lhs in (:(eachrow(Y)), :(eachrow(Y[axes(x, 1), 1:2])))
        value, _ = vector_broadcast_value(quote
            $lhs .~ MvNormal.(eachrow(M), Ref(S))
        end, (;M, S, x=zeros(length(y1))), (;Y))
        @test value ≈ sum(D.logpdf(D.MvNormal(mu, S), row) for row in eachrow(Y))
    end
end

@testset "joint row observations track every absent outcome" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        mu1 = a .+ x
        mu2 = zero.(x)
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(
            eachrow(hcat(mu1, mu2)), Ref(L))
    end
    x, y1, y2 = [-0.2, 0.4, 0.8], [0.1, -0.3, 0.5], [0.3, 0.2, -0.1]
    L = Matrix{Float64}(I, 2, 2)
    plan = model(;x, L) | (;y1, y2)
    built, u = build_kernel(plan), [0.1]
    pointwise = Base.invokelatest(prepare_query(built, plan, :pointwise), u)
    @test sum(sum, values(pointwise)) ≈
        Base.invokelatest(prepare_query(built, plan, :likelihood), u)
    for (design, absent) in (
            ((;x=x[1:2], L), [:y1, :y2]),
            ((;x=Float64[], L), [:y1, :y2]),
            ((;x, L, y1), [:y2]), ((;x, L, y2), [:y1]))
        rebound = bind_data(plan, design)
        @test ReactiveKernelsPPL._absent_observations(rebound) == absent
        @test Base.invokelatest(prepare_query(built, rebound, :prior), u) ≈
            D.logpdf(D.Normal(), only(u))
        @test Base.invokelatest(prepare_query(built, rebound, (:mu1,)), u) ≈
            only(u) .+ design.x
        caught = try
            prepare_query(built, rebound, :likelihood)
            nothing
        catch err
            err
        end
        @test caught isa ContractValidationError &&
            occursin("`$(first(absent))`", sprint(showerror, caught)) &&
            occursin("absent", sprint(showerror, caught))
    end
    design = model(;x=x[1:2], L)
    rebuilt = build_kernel(design)
    @test ReactiveKernelsPPL._absent_observations(
        ReactiveKernelsPPL._bound_plan(design)) == [:y1, :y2]
    @test rebuilt.program == built.program
    @test Base.invokelatest(prepare_query(rebuilt, design, :prior), u) ≈
        D.logpdf(D.Normal(), only(u))
    named = bind_data(lower_rkppl(model.ast, (:x, :L);
        conditioned=(:y1, :y2), mod=@__MODULE__), (;x=x[1:2], L))
    @test ReactiveKernelsPPL._absent_observations(named) == [:y1, :y2]
    @test Base.invokelatest(prepare_query(built, named, (:mu1,)), u) ≈
        only(u) .+ x[1:2]
end

struct _CountedCovMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    reads::Base.RefValue{Int}
end
Base.size(A::_CountedCovMatrix) = size(A.data)
function Base.getindex(A::_CountedCovMatrix, i::Int, j::Int)
    A.reads[] += 1
    return A.data[i, j]
end

@testset "shared covariance factors once; row-varying factors per row" begin
    S1 = [1.4 0.2; 0.2 0.8]
    S2 = [2.1 -0.3; -0.3 1.2]
    S3 = [0.9 0.1; 0.1 1.7]
    L1, L2, L3 = Matrix(cholesky(S1).L), Matrix(cholesky(S2).L), Matrix(cholesky(S3).L)
    badS = [1.0 0.0; 0.0 -1.0]
    badL = [1.0 0.0; 0.0 -1.0]
    n = 10
    x = collect(range(-0.5, 0.5, length=n))
    mu2 = fill(-0.2, n)
    y1 = 0.4 .* x .+ 0.2
    y2 = -0.3 .* x .- 0.1
    Y = hcat(y1, y2)
    M = hcat(0.3 .+ x, mu2)

    # Exact count of matrix reads proves one factorization for shared Ref(S),
    # count-1 [S], and 0-D fill(S), and per-row factorization for Ss.
    C = _CountedCovMatrix(S1, Ref(0))
    for (rhs, inputs, expected_reads) in (
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Ref(C))), (; x, mu2, C), 5),
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Cs)), (; x, mu2, Cs=[C]), 5),
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Cs)), (; x, mu2, Cs=fill(C)), 5),
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Cs)), (; x, mu2, Cs=fill(C, n)), 5n))
        model = Core.eval(@__MODULE__, :(@rkppl begin
            a ~ Normal(0, 1)
            mu1 = a .+ x
            eachrow(hcat(y1, y2)) .~ $rhs
        end))
        plan = Base.invokelatest(|, Base.invokelatest(model; inputs...), (; y1, y2))
        built = build_kernel(plan)
        q = prepare_query(built, plan, :likelihood)
        C.reads[] = 0
        got = Base.invokelatest(q, [0.3])
        @test C.reads[] == expected_reads
        @test got ≈ sum(D.logpdf(D.MvNormal([0.3 + x[i], mu2[i]], S1), [y1[i], y2[i]])
            for i in 1:n)
    end

    # Cholesky factor validation runs once for Ref(L) and count-1 [L], per row for Ls.
    # For 2x2: _cholesky_factor_logdet reads 5 entries; _lower_triangular_inverse
    # reads 4 entries (9 total once), while row-varying _lower_solve_vector_quad
    # reads 3 entries per row (8n total).
    CL = _CountedCovMatrix(L1, Ref(0))
    for (rhs, inputs, expected_reads) in (
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(CL))), (; x, mu2, CL), 9),
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), CLs)), (; x, mu2, CLs=[CL]), 9),
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), CLs)), (; x, mu2, CLs=fill(CL, n)), 8n))
        model = Core.eval(@__MODULE__, :(@rkppl begin
            a ~ Normal(0, 1)
            mu1 = a .+ x
            eachrow(hcat(y1, y2)) .~ $rhs
        end))
        plan = Base.invokelatest(|, Base.invokelatest(model; inputs...), (; y1, y2))
        built = build_kernel(plan)
        q = prepare_query(built, plan, :likelihood)
        CL.reads[] = 0
        got = Base.invokelatest(q, [0.3])
        @test CL.reads[] == expected_reads
        @test got ≈ sum(D.logpdf(D.MvNormal([0.3 + x[i], mu2[i]], S1), [y1[i], y2[i]])
            for i in 1:n)
    end

    # Distinct row-varying covariances and Cholesky factors match per-row laws,
    # and an invalid covariance in a later row is still refused.
    Y3, M3 = Y[1:3, :], M[1:3, :]
    Ss = [S1, S2, S3]
    Ls = [L1, L2, L3]
    val_s, _ = vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ss)
    end, (; M=M3, Ss), (; Y=Y3))
    @test val_s ≈ sum(D.logpdf(D.MvNormal(M3[i, :], Ss[i]), Y3[i, :]) for i in 1:3)
    val_l, _ = vector_broadcast_value(quote
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ls)
    end, (; M=M3, Ls), (; Y=Y3))
    @test val_l ≈ sum(D.logpdf(D.MvNormal(M3[i, :], Ss[i]), Y3[i, :]) for i in 1:3)
    @test_throws ArgumentError vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ss)
    end, (; M=M3, Ss=[S1, badS, S3]), (; Y=Y3))
    @test_throws ArgumentError vector_broadcast_value(quote
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ls)
    end, (; M=M3, Ls=[L1, badL, L3]), (; Y=Y3))

    # Non-PD shared covariance refused once with ArgumentError on non-empty rows,
    # and skipped on empty rows.
    badC = _CountedCovMatrix(badS, Ref(0))
    @test_throws ArgumentError vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(badC))
    end, (; M=M3, badC), (; Y=Y3))
    @test badC.reads[] <= 5
    @test_throws ArgumentError vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Cs)
    end, (; M=M3, Cs=[badS]), (; Y=Y3))
    badC.reads[] = 0
    empty_val, _ = vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(badC))
    end, (; M=zeros(0, 2), badC), (; Y=zeros(0, 2)))
    @test empty_val == 0.0 && badC.reads[] == 0

    # DimensionMismatch precedes non-PD ArgumentError.
    @test_throws DimensionMismatch vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(badS))
    end, (; M=zeros(3, 3), badS), (; Y=Y3))
    @test_throws DimensionMismatch vector_broadcast_value(quote
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(ones(1, 1)))
    end, (; M=M3), (; Y=Y3))

    # JAX source translates shared (Ref / count-1) and row-varying dotted
    # MvNormal and MvNormalCholesky.
    for (rhs, extra) in (
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Ref(S))), (; S=S1)),
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Cs)), (; Cs=[S1])),
            (:(MvNormal.(eachrow(hcat(mu1, mu2)), Cs)), (; Cs=Ss)),
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))), (; L=L1)),
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ls)), (; Ls=[L1])),
            (:(MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ls)), (; Ls=Ls)))
        model = Core.eval(@__MODULE__, :(@rkppl begin
            a ~ Normal(0, 1)
            mu1 = a .+ x
            eachrow(hcat(y1, y2)) .~ $rhs
        end))
        plan = Base.invokelatest(|, Base.invokelatest(model; x=x[1:3], mu2=mu2[1:3], extra...),
            (; y1=y1[1:3], y2=y2[1:3]))
        built = build_kernel(plan)
        src = jax_source(built, plan)
        @test occursin("_rkppl_mvnormal_logpdf", src.text)
        @test !any(k -> occursin("_shape", string(k)) || occursin("_cov", string(k)),
            keys(src.prepared))
    end
end

@testset "constructor broadcasting does not change the sampling operator" begin
    mu, s, y = [0.1, -0.2, 0.3], 0.8, [0.5, 0.2, -0.1]
    @test_throws ArgumentError vector_broadcast_value(quote
        y ~ BroadcastNormal.(mu, s)
    end, (;mu, s), (;y))
    value, _ = vector_broadcast_value(quote
        y .~ BroadcastNormal.(mu, s)
    end, (;mu, s), (;y))
    @test value ≈ sum(D.logpdf.(D.Normal.(mu, s), y))
    value, _ = vector_broadcast_value(quote
        y ~ BroadcastNormal.(mu, s)
    end, (;mu=first(mu), s), (;y=first(y)))
    @test value ≈ D.logpdf(D.Normal(first(mu), s), first(y))
end
end
