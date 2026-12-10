module StratifiedLawTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, LinearAlgebra
using Enzyme, DifferentiationInterface
using CategoricalArrays: levels
include("fixtures/stratified_laws.jl")
const F = StratifiedLawFixture
const REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1

@testset "whole declarations inside plates can be replaced" begin
    saved = deepcopy(F.LAW.ast)
    @test Base.merge(F.LAW, :(c = replacement)).ast != F.LAW.ast
    @test F.LAW.ast == saved
    pinned = Base.merge(F.LAW, (; c=zeros(4, 2)))
    @test pinned.fixed[:c] == zeros(4, 2)
    @test_throws SurfaceLoweringError Base.merge(F.LAW, :(c[1, 1] = 0.0))
    @test_throws SurfaceLoweringError Base.merge(F.LAW, quote
        @plate for j in levels(other)
            c[j, 1:K] = zeros(K)
        end
    end)
    # A renamed loop binder has the same declaration axes. The unrelated
    # response plate survives the replacement.
    renamed = Base.merge(F.LAW, quote
        @plate for group in levels(g)
            c[group, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[group], :] .* L[sg[group]])
        end
    end)
    fx = F.build(renamed, 2, 4)
    @test prepare_query(fx.built, fx.plan, :sampler)(fx.u) ≈ F.oracle(fx, fx.u).total
    p = F.SCOPED(; g=["a", "b"], K=2)
    b = build_kernel(p)
    @test b.layout.total == 5
    @test all(n -> !startswith(string(n), "block.c"), coordinate_names(b.layout))
    @test prepare_query(b, p, :sampler)(zeros(5)) ≈ 5logpdf(Normal(), 0.0)
    # A response in the same original plate survives removal of its row law
    # and reads the replacement declaration.
    joint = @rkppl begin
        @plate for j in 1:G
            c[j, 1:K] ~ MvNormalCholesky(zeros(K), Matrix{Float64}(I, K, K))
            y[j] ~ Normal(sum(c[j, :]), 1)
        end
    end
    replaced = Base.merge(joint, quote
        z[1:G, 1:K] .~ Normal.(0, 1)
        @plate for j in 1:G
            c[j, 1:K] = 2 .* z[j, :]
        end
    end)
    p = replaced(; G=2, K=2) | (; y=[0.1, -0.3])
    b = build_kernel(p)
    u = [0.2, -0.1, 0.4, 0.3]
    @test b.layout.total == 4
    @test prepare_query(b, p, :sampler)(u) ≈ sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(2vec(sum(reshape(u, 2, 2); dims=2)), 1), [0.1, -0.3]))
end

@testset "plate definitions keep their attached density factors" begin
    model = @rkppl begin
        x[1:n] .~ Normal.(0, 1)
        @plate for i in 1:n
            t[i] = 2 * x[i]
        end
        t .~ Normal.(0, width)
    end
    saved = deepcopy(model.ast)
    plate_edit = quote
        @plate for j in 1:n
            t[j] = 4 * x[j]
        end
    end
    for (edit, multiplier, width) in ((nothing, 2, 0.7), (:(t = 3 .* x), 3, 0.7),
            (plate_edit, 4, 0.7), (:(t .~ Normal.(0, 2 * width)), 2, 1.4),
            (:(@remove_factor t), 2, 0.0), ((; t=fill(0.25, 3)), 0, 0.0))
        candidate = edit === nothing ? model : Base.merge(model, edit)
        bound = candidate(; n=3, width=0.7)
        built = build_kernel(bound)
        u = [0.2, -0.3, 0.4]
        oracle(v) = sum(logpdf.(Normal(), v)) +
            (width == 0 ? 0.0 : sum(logpdf.(Normal(0, width), multiplier .* v)))
        @test built.layout.total == 3
        @test prepare_query(built, bound, :sampler)(u) ≈ oracle(u)
        sampler = prepare_sampler(built, bound, u; backend=REVERSE)
        gradient = zeros(3)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        @test value ≈ oracle(u)
        @test gradient ≈ F.finite_gradient(oracle, u) rtol=2e-6 atol=2e-7
    end
    @test model.ast == saved
    prior = @rkppl begin
        x[1:n] .~ Normal.(0, 1)
        t[1:n] .~ Normal.(0, width)
    end
    replaced = Base.merge(prior, plate_edit)(; n=3, width=0.7)
    built = build_kernel(replaced)
    @test built.layout.total == 3
    @test prepare_query(built, replaced, :sampler)([0.2, -0.3, 0.4]) ≈
        sum(logpdf.(Normal(), [0.2, -0.3, 0.4]))
    # Forward references retain the same factor role, including names-only
    # lowering. A data-only plate output remains a derived observation.
    forward = @rkppl begin
        t .~ Normal.(0, width)
        x[1:n] .~ Normal.(0, 1)
        @plate for i in 1:n
            t[i] = 2 * x[i]
        end
    end
    @test lower_rkppl(forward.ast, (:n, :width); mod=@__MODULE__) isa StructuralPlan
    bound = forward(; n=3, width=0.7)
    u = [0.2, -0.3, 0.4]
    @test prepare_query(build_kernel(bound), bound, :sampler)(u) ≈
        sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal(0, 0.7), 2 .* u))
    observed = @rkppl begin
        @plate for i in eachindex(raw)
            t[i] = 2 * raw[i]
        end
        t .~ Normal.(0, width)
    end
    bound = observed(; raw=u, width=0.7)
    built = build_kernel(bound)
    @test built.layout.total == 0
    @test prepare_query(built, bound, :likelihood)(Float64[]) ≈
        sum(logpdf.(Normal(0, 0.7), 2 .* u))
end

@testset "stratified centered laws and noncentred overlays" begin
    for (model, noncentred, K, G, S) in ((F.LAW, false, 2, 4, 2),
            (F.SLICE, false, 2, 4, 2),
            (F.OVERLAY, true, 2, 4, 2), (F.OVERLAY, true, 3, 5, 3),
            (F.OVERLAY, true, 1, 3, 2))
        fx = F.build(model, K, G; S)
        u, b, p = fx.u, fx.built, fx.plan
        expected = F.oracle(fx, u; noncentred)
        @test prepare_query(b, p, :sampler)(u) ≈ expected.total
        @test prepare_query(b, p, :pointwise)(u).y ≈ expected.likelihood
        @test unconstrain(b.layout, constrain(b.layout, u)) ≈ u
        sampler = prepare_sampler(b, p, u; backend=REVERSE)
        grad = zeros(length(u))
        value, _ = sampler_value_and_gradient!(sampler, grad, u)
        @test value ≈ expected.total
        @test grad ≈ F.finite_gradient(v -> F.oracle(fx, v; noncentred).total, u) rtol=2e-6 atol=2e-7
        partition = prepare_partition(b, p, :y; by=(; y=fx.data.g), locality=:error)
        label = first(fx.data.g)
        @test partition(u, label) ≈ sum(expected.likelihood[fx.data.g .== label])
        footprint = ReactiveKernels.partition_footprint(partition.kernel, u, label, nothing).unconstrained
        @test length(footprint) == (noncentred ? 2 + 2K + K*(K-1)÷2 : 2 + K)
    end
end

@testset "varying normal and t slice arguments retain Julia broadcast pairing" begin
    factors = [[1.1 0.0; 0.2 0.7], [0.8 0.0; -0.3 1.2], [1.4 0.0; 0.1 0.9]]
    means = [[0.1, -0.2], [-0.3, 0.4], [0.2, 0.3]]
    for (head, student, covariance) in ((:MvNormalCholesky, false, false),
            (:MvNormal, false, true), (:MvTDistCholesky, true, false), (:MvTDist, true, true))
        values = covariance ? [f*f' for f in factors] : factors
        args = student ? Any[:nu, :means, :values] : Any[:means, :values]
        model = RKPPLModel(quote
            eachrow(c[1:G, 1:K]) .~ $(Expr(:., head, Expr(:tuple, args...)))
        end, @__MODULE__)
        p = model(; G=3, K=2, means, values, nu=[4.0, 5.0, 7.0])
        b = build_kernel(p)
        u = 0.2 .* sin.(collect(1:6))
        oracle(v) = begin
            c = reshape(v, 3, 2)
            sum(logpdf(student ? MvTDist([4.0,5.0,7.0][j], means[j], factors[j]*factors[j]') :
                MvNormal(means[j], factors[j]*factors[j]'), c[j,:]) for j in 1:3)
        end
        @test prepare_query(b, p, :sampler)(u) ≈ oracle(u)
        sampler = prepare_sampler(b, p, u; backend=REVERSE)
        grad = zeros(6)
        sampler_value_and_gradient!(sampler, grad, u)
        @test grad ≈ F.finite_gradient(oracle, u) rtol=2e-6 atol=2e-7
        catalogue = density_factors(b, bind_data(p))
        selected = select_factors(catalogue; kind=:prior, site=:c, entries=2)
        law = student ? MvTDist(5.0, means[2], factors[2]*factors[2]') :
            MvNormal(means[2], factors[2]*factors[2]')
        @test prepare_query(b, p, selected)(u) ≈ logpdf(law, reshape(u,3,2)[2,:])
        conditioned = p | (; c=reshape(u,3,2))
        observed = prepare_query(build_kernel(conditioned), conditioned, :pointwise)(Float64[])
        @test sum(observed.c) ≈ oracle(u)
    end
end

struct _CountedSliceCov <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    reads::Base.RefValue{Int}
end
Base.size(A::_CountedSliceCov) = size(A.data)
function Base.getindex(A::_CountedSliceCov, i::Int, j::Int)
    A.reads[] += 1
    return A.data[i, j]
end

@testset "latent varying-mean slices share covariance factorization with zero per-row gradient allocs" begin
    S0 = [1.4 0.2; 0.2 0.8]
    L0 = Matrix(cholesky(S0).L)
    badS = [1.0 0.0; 0.0 -1.0]
    G_small = 10
    mus10 = [[0.1 * sin(g), -0.2 * cos(g)] for g in 1:G_small]

    # Direct read count confirms one factorization for shared Ref(S) / [S]
    # and per-row factorization for row-varying Ss.
    C = _CountedSliceCov(S0, Ref(0))
    B10 = [0.2 * sin(g + 2j) for g in 1:G_small, j in 1:2]
    C.reads[] = 0
    v_shared = ReactiveKernelsPPL._mvnormal_varying_slices_logpdf(
        ReactiveKernelsPPL._SliceRows(), B10, ReactiveKernelsPPL._SliceElements(mus10), C)
    @test C.reads[] == 5
    @test v_shared ≈ sum(logpdf(MvNormal(mus10[g], S0), B10[g, :]) for g in 1:G_small)
    C.reads[] = 0
    v_c1 = ReactiveKernelsPPL._mvnormal_varying_slices_logpdf(
        ReactiveKernelsPPL._SliceRows(), B10, ReactiveKernelsPPL._SliceElements(mus10),
        ReactiveKernelsPPL._SliceElements([C]))
    @test C.reads[] == 5 && v_c1 ≈ v_shared
    C.reads[] = 0
    v_vary = ReactiveKernelsPPL._mvnormal_varying_slices_logpdf(
        ReactiveKernelsPPL._SliceRows(), B10, ReactiveKernelsPPL._SliceElements(mus10),
        ReactiveKernelsPPL._SliceElements(fill(C, G_small)))
    @test C.reads[] == 5 * G_small && v_vary ≈ v_shared

    # Non-PD covariance refused once (shared) and per-row (varying).
    @test_throws ArgumentError ReactiveKernelsPPL._mvnormal_varying_slices_logpdf(
        ReactiveKernelsPPL._SliceRows(), B10, ReactiveKernelsPPL._SliceElements(mus10), badS)
    @test_throws ArgumentError ReactiveKernelsPPL._mvnormal_varying_slices_logpdf(
        ReactiveKernelsPPL._SliceRows(), B10, ReactiveKernelsPPL._SliceElements(mus10),
        ReactiveKernelsPPL._SliceElements([S0, badS, fill(S0, G_small - 2)...]))

    # Full @rkppl latent model with sampled S = L * L' and mus::Vector{Vector{Float64}}:
    # exact gradient + strictly zero bytes per row (allocs(G=400) == allocs(G=40)).
    m_shared_cov = @rkppl begin
        L_scales[1:2] .~ Exponential.(1)
        L_L_corr ~ LKJCholesky(2, 2)
        L = L_scales .* L_L_corr
        S = L * L'
        eachrow(B[1:G, 1:2]) .~ MvNormal.(mus, Ref(S))
    end
    m_shared_chol = @rkppl begin
        L_scales[1:2] .~ Exponential.(1)
        L_L_corr ~ LKJCholesky(2, 2)
        L = L_scales .* L_L_corr
        eachrow(B[1:G, 1:2]) .~ MvNormalCholesky.(mus, Ref(L))
    end
    m_shared_t = @rkppl begin
        L_scales[1:2] .~ Exponential.(1)
        L_L_corr ~ LKJCholesky(2, 2)
        L = L_scales .* L_L_corr
        S = L * L'
        eachrow(B[1:G, 1:2]) .~ MvTDist.(Ref(nu), mus, Ref(S))
    end
    for (m, is_t) in ((m_shared_cov, false), (m_shared_chol, false), (m_shared_t, true))
        allocs = Int[]
        for G in (40, 400)
            mus = [[0.2 * sin(g), -0.3 * cos(g)] for g in 1:G]
            p = is_t ? m(; G, mus, nu=5.0) : m(; G, mus)
            b = build_kernel(p)
            u = [0.1 * sin(i) for i in 1:b.layout.total]
            q = prepare_sampler(b, p, u; backend=REVERSE)
            grad = zeros(length(u))
            val, _ = sampler_value_and_gradient!(q, grad, u)
            sampler_value_and_gradient!(q, grad, u)
            push!(allocs, @allocated sampler_value_and_gradient!(q, grad, u))
            if G == 40
                primal = prepare_query(b, p, :sampler)
                @test val ≈ primal(u)
                # Spot-check gradient on covariance parameters (1:3) and slices (4:9).
                h = cbrt(eps(Float64))
                for idx in (1, 2, 3, 4, 5, 8, 9)
                    up, um = copy(u), copy(u)
                    up[idx] += h; um[idx] -= h
                    @test grad[idx] ≈ (primal(up) - primal(um)) / (2h) rtol=2e-6 atol=2e-6
                end
                # Pointwise factor selection matches individual slice law.
                nt = constrain(b.layout, u)
                Lg = nt.L_scales .* nt.L_L_corr
                Sg = Lg * Lg'
                law = is_t ? MvTDist(5.0, mus[2], Sg) : MvNormal(mus[2], Sg)
                catalogue = density_factors(b, bind_data(p))
                selected = select_factors(catalogue; kind=:prior, site=:B, entries=2)
                @test prepare_query(b, p, selected)(u) ≈ logpdf(law, nt.B[2, :])
            end
        end
        @test allocs[2] == allocs[1]
    end
end

@testset "row assembly retains width and empty shape" begin
    @test ReactiveKernels._stack_rows([[1, 2], [3, 4]], 2, 2) == [1 2; 3 4]
    @test size(ReactiveKernels._stack_rows(Vector{Float64}[], 3, 0)) == (0, 3)
    @test_throws DimensionMismatch ReactiveKernels._stack_rows([[1.0], [2.0, 3.0]], 2, 2)
end

@testset "runtime LKJ stacks retain orientation and individual densities" begin
    model = @rkppl begin
        eta ~ Exponential(1)
        @plate for s in levels(g)
            L[s] ~ LKJCholesky(K, eta, 'U')
        end
    end
    p = bind_data(model(; K=3, g=["a", "b", "a"]))
    b = build_kernel(p)
    u = 0.1 .* sin.(collect(1:b.layout.total))
    function oracle(v)
        nt = constrain(b.layout, v)
        logpdf(Exponential(), nt.eta) + sum(logpdf(LKJCholesky(3, nt.eta),
            Cholesky(UpperTriangular(nt.L[:, :, s]))) for s in 1:2) + logjac(b.layout,v)
    end
    @test prepare_query(b, p, :sampler)(u) ≈ oracle(u)
    q = prepare_sampler(b, p, u; backend=REVERSE)
    grad = zeros(length(u))
    sampler_value_and_gradient!(q, grad, u)
    @test grad ≈ F.finite_gradient(oracle,u) rtol=2e-6 atol=2e-7
    catalogue = density_factors(b,p)
    nt = constrain(b.layout,u)
    chosen = select_factors(catalogue;kind=:prior,site=:L,entries=2)
    @test prepare_query(b,p,chosen)(u) ≈ logpdf(LKJCholesky(3,nt.eta),Cholesky(UpperTriangular(nt.L[:,:,2])))
    jacobians = select_factors(catalogue;kind=:log_jacobian,site=:L)
    @test prepare_query(b,p,jacobians)(u) ≈ logjac(b.layout,u)-log(nt.eta)
end
end
