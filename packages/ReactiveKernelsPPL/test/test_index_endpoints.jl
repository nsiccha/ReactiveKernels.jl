module IndexEndpointTests
using ReactiveKernels, ReactiveKernelsPPL, Distributions, DifferentiationInterface, Enzyme, LinearAlgebra, Test

# `end` and `begin` inside an index keep Julia's meaning: `s[end]` reads
# `s[lastindex(s)]` and `L[end, 1]` reads `L[lastindex(L, 1), 1]`, in
# definitions, location summands and plate cells, for every declared array
# kind (rkppl-use §2 and §9, "Indexing keeps Base's meaning").

const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)

const x = [0.3, -0.5, 1.2, 0.8, -0.1]
const y = [0.1, -0.2, 0.9, 0.4, 0.0]
const X = [0.3 1.0; -0.5 0.2; 1.2 -0.4; 0.8 0.6; -0.1 0.3]

function differences(f, u)
    h = cbrt(eps(Float64))
    [begin
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up)-f(down))/(2h)
    end for i in eachindex(u)]
end

lowered(ast, data) = lower_rkppl(ast, Tuple(keys(data)); mod=@__MODULE__,
    conditioned=(:y,))

# Posterior value, ordinary Enzyme reverse and the printed-source replay
# against `oracle(p, data)`, an independent Distributions density of the
# constrained values `p`.
function check(plan, data, oracle)
    original = deepcopy(data)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(built.layout.total); backend=BACKEND)
    replayed = ReactiveKernelsPPL._eval_kernel_def(kernel_expr(bound, built.layout))
    replay = prepare_query((; spec=replayed, layout=built.layout), bound, :sampler)
    target(u) = oracle(constrain(built.layout, u), data) + logjac(built.layout, u)
    for shift in (0.0, -0.4)
        u = [0.3sin(i) + shift for i in 1:built.layout.total]
        saved = copy(u)
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ target(u)
        @test Base.invokelatest(replay, u) ≈ target(u)
        @test grad ≈ differences(target, u) rtol=1e-5 atol=1e-7
        @test u == saved
    end
    @test data == original
    return built
end

lkj_logpdf(L, K, eta) = logpdf(LKJCholesky(K, eta), Cholesky(LowerTriangular(L)))

@testset "end and begin index a simplex in definitions and locations" begin
    ast = quote
        s ~ Dirichlet([1.0, 2.0, 1.5])
        w[axes(X, 2)] .~ Normal.(0, 1)
        t = s[end]
        loc = X * w .+ 0.8 .* s[begin] .- s[end - 1]
        y .~ Normal.(loc, 0.5 + t)
    end
    data = (; X, y)
    built = check(lowered(ast, data), data, (p, d) ->
        logpdf(Dirichlet([1.0, 2.0, 1.5]), p.s) + sum(logpdf.(Normal(0, 1), p.w)) +
        sum(logpdf.(Normal.(d.X * p.w .+ 0.8 * p.s[1] .- p.s[2], 0.5 + p.s[3]), d.y)))
    @test coordinate_names(built.layout) == [Symbol("s.1"), Symbol("s.2"),
        Symbol("w.1"), Symbol("w.2")]
end

@testset "end indexes ordered, sized and LKJ arrays" begin
    ast = quote
        c ~ Ordered(Normal(0, 1), 3)
        z[1:4] .~ Normal.(0, 1)
        L ~ LKJCholesky(3, 2.0)
        b ~ Normal(0, 1)
        sc = exp(c[end] - c[begin]) + L[end, end] + z[end - 1]^2
        loc = b .* x .+ z[end] .+ L[end, 1]
        y .~ Normal.(loc, sc)
    end
    data = (; x, y)
    check(lowered(ast, data), data, (p, d) ->
        sum(logpdf.(Normal(0, 1), p.c)) + sum(logpdf.(Normal(0, 1), p.z)) +
        lkj_logpdf(p.L, 3, 2.0) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ p.z[4] .+ p.L[3, 1],
            exp(p.c[3] - p.c[1]) + p.L[3, 3] + p.z[3]^2), d.y)))
end

@testset "end follows data-sized axes on every binding" begin
    ast = quote
        z[levels(g)] .~ Normal.(0, 1)
        c ~ Ordered(Normal(0, 1), length(levels(g)) - 1)
        b ~ Normal(0, 1)
        sc = exp(c[begin])
        loc = b .* x .+ z[end] .+ c[end]
        y .~ Normal.(loc, sc)
    end
    oracle(p, d) = sum(logpdf.(Normal(0, 1), p.z)) + sum(logpdf.(Normal(0, 1), p.c)) +
        logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ p.z[end] .+ p.c[end], exp(p.c[1])), d.y))
    plan = lowered(ast, (; g=nothing, x, y))
    for g in ([1, 2, 2, 3, 1], [1, 2, 2, 3, 4])
        K = length(unique(g))
        built = check(plan, (; g, x, y), oracle)
        @test length(constrain(built.layout, zeros(built.layout.total)).z) == K
        @test length(constrain(built.layout, zeros(built.layout.total)).c) == K - 1
    end
end

@testset "end on scalars, data, array definitions and cells" begin
    # A scalar has one position (`a[end]` is `a`); data and array-valued
    # definitions keep their own extents.
    ast = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        z[1:3] .~ Normal.(0, 1)
        v = 2 .* z
        sc = exp(a[begin]) + x[end]^2
        loc = b .* x .+ a[end] .+ v[end]
        y .~ Normal.(loc, sc)
    end
    data = (; x, y)
    check(lowered(ast, data), data, (p, d) ->
        logpdf(Normal(0, 1), p.a) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal(0, 1), p.z)) +
        sum(logpdf.(Normal.(p.b .* d.x .+ p.a .+ 2 * p.z[3],
            exp(p.a) + d.x[end]^2), d.y)))
    cells = quote
        z[1:3] .~ Normal.(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(b * x[i] + z[end], 1)
        end
    end
    check(lowered(cells, data), data, (p, d) ->
        sum(logpdf.(Normal(0, 1), p.z)) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ p.z[3], 1), d.y)))
end

@testset "end in gathers, slices and array definitions" begin
    ast = quote
        Z[levels(g), 1:2] .~ Normal.(0, 1)
        sd[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        b ~ Normal(0, 1)
        M = (sd .* L)'
        sc = exp(sum(L[end, :]) + M[end, end] - Z[end])
        loc = b .* x .+ Z[g, end]
        y .~ Normal.(loc, sc)
    end
    g = [1, 2, 2, 3, 1]
    data = (; g, x, y)
    check(lowered(ast, data), data, (p, d) ->
        sum(logpdf.(Normal(0, 1), p.Z)) + sum(logpdf.(Exponential(1), p.sd)) +
        lkj_logpdf(p.L, 2, 2.0) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ p.Z[d.g, 2],
            exp(sum(p.L[2, :]) + (p.sd .* p.L)'[2, 2] - p.Z[3, 2])), d.y)))
end

@testset "one index into a two-axis array reads one element" begin
    # Julia's linear index: `Z[end]` of a matrix is its last element and `Z[2]`
    # the second of its first column, one number wherever it is read. Under an
    # inverse link written in the slot the argument reaches the law in link
    # space as a predictor with one offset, and binding has to know that the
    # read is a scalar: it refused such a model with "term references missing
    # column". A named definition is read by its name and binds either way.
    g = [1, 2, 2, 3, 1]
    positive = abs.(y) .+ 0.2
    prior(p) = sum(logpdf.(Normal(0, 1), p.Z)) + logpdf(Normal(0, 1), p.b)
    for (index, element) in ((:(Z[end]), p -> p.Z[3, 2]), (:(Z[2]), p -> p.Z[2, 1]),
            (:(Z[end - 1]), p -> p.Z[2, 2]), (:(2 * Z[end] - b), p -> 2 * p.Z[3, 2] - p.b))
        named = quote
            Z[levels(g), 1:2] .~ Normal.(0, 1)
            b ~ Normal(0, 1)
            sc = exp($index)
            y .~ Normal.(b .* x, sc)
        end
        inline = quote
            Z[levels(g), 1:2] .~ Normal.(0, 1)
            b ~ Normal(0, 1)
            y .~ Normal.(b .* x, exp($index))
        end
        data = (; g, x, y)
        for ast in (named, inline)
            plan = lowered(ast, data)
            # The inline scale is linked, which is the route that was refused.
            @test only(plan.responses).scale isa
                (ast === inline ? ReactiveKernelsPPL.ScalePredictorRef : Symbol)
            check(plan, data, (p, d) -> prior(p) +
                sum(logpdf.(Normal.(p.b .* d.x, exp(element(p))), d.y)))
        end
        # The same argument in the generic law plate.
        gamma = quote
            Z[levels(g), 1:2] .~ Normal.(0, 1)
            b ~ Normal(0, 1)
            y .~ Gamma.(2.0, exp($index))
        end
        data = (; g, y = positive)
        check(lowered(gamma, data), data, (p, d) -> prior(p) +
            sum(logpdf.(Gamma(2.0, exp(element(p))), d.y)))
    end
end

@testset "end in ranges over data, gather indices and computed arrays" begin
    # A range reading `end` holds positions of the array it indexes, read
    # from that array when the model runs: `w[1:(end - 1)]` of data, `v[2:end]`
    # of a computed array. It is never a value of its own, which left `end`
    # unbound in the generated program (snag rkppl-hmm-input-2fa3636f). A
    # data gather index reading `end` (`g[2:end]`) binds as one integer
    # column, inline or named, and one program serves every data length.
    inline = quote
        z[1:3] .~ Normal.(0, 1)
        b ~ Normal(0, 1)
        v = exp.(b .* w)
        loc = b .* w[1:(end - 1)] .+ z[g[2:end]] .+ v[2:end] ./ sum(v)
        y .~ Normal.(loc, 0.5)
    end
    named = quote
        z[1:3] .~ Normal.(0, 1)
        b ~ Normal(0, 1)
        v = exp.(b .* w)
        idx = g[2:end]
        loc = b .* w[1:(end - 1)] .+ z[idx] .+ v[2:end] ./ sum(v)
        y .~ Normal.(loc, 0.5)
    end
    oracle(p, d) = sum(logpdf.(Normal(0, 1), p.z)) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.w[1:(end - 1)] .+ p.z[d.g[2:end]] .+
            exp.(p.b .* d.w)[2:end] ./ sum(exp.(p.b .* d.w)), 0.5), d.y))
    detached(ex) = ex isa Expr && ((ex.head === :(=) &&
        ReactiveKernels._kernel_ref_has_endpoint(ex.args[2])) || any(detached, ex.args))
    for ast in (inline, named)
        plan = lowered(ast, (; w=nothing, g=nothing, y=nothing))
        programs = map((4, 9)) do n
            data = (; w=collect(range(-1.0, 1.0; length=n)), g=[mod1(i, 3) for i in 1:n],
                y=sin.(1:(n - 1)))
            built = check(plan, data, oracle)
            program = kernel_expr(bind_data(plan, data), built.layout)
            @test !detached(program)
            ReactiveKernelsPPL._program_identity(program)
        end
        @test ReactiveKernelsPPL._same_program(programs...)
    end
end

@testset "levels selections keep their declaration meaning" begin
    ast = quote
        z[levels(g)[2:end]] .~ Normal.(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(b .* x .+ z[g], 1)
    end
    g = [1, 2, 2, 3, 1]
    data = (; g, x, y)
    built = check(lowered(ast, data), data, (p, d) ->
        sum(logpdf.(Normal(0, 1), p.z)) + logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ [0.0; p.z][d.g], 1), d.y)))
    @test coordinate_names(built.layout) == [:b, Symbol("z.1"), Symbol("z.2")]
end

# A submodel whose position is its argument: `cs[S + 1]` with a literal `S`.
@rkppl _span_total(phi, S) = begin
    cs = cumsum(vcat(0.0, phi))
    return cs[S + 1] - cs[1]
end

@testset "an index of literal integer arithmetic is the position it evaluates to" begin
    ast = quote
        phi[1:4] .~ Normal.(0, 1)
        Z[1:3, 1:2] .~ Normal.(0, 1)
        b ~ Normal(0, 1)
        cs = cumsum(vcat(0.0, phi))
        t = cs[4 + 1] - cs[1]
        loc = b .* x .+ t .+ phi[1 + 1] .+ Z[2 * 1, 1] .- Z[end - (1 + 1), end]
        y .~ Normal.(loc, 0.7)
    end
    data = (; x, y)
    check(lowered(ast, data), data, (p, d) ->
        sum(logpdf.(Normal(0, 1), p.phi)) + sum(logpdf.(Normal(0, 1), p.Z)) +
        logpdf(Normal(0, 1), p.b) +
        sum(logpdf.(Normal.(p.b .* d.x .+ sum(p.phi) .+ p.phi[2] .+ p.Z[2, 1] .-
            p.Z[1, 2], 0.7), d.y)))
    sub = quote
        phi[1:4] .~ Normal.(0, 1)
        t ~ _span_total(phi, 4)
        y .~ Normal.(t .+ x, 0.7)
    end
    check(lowered(sub, data), data, (p, d) -> sum(logpdf.(Normal(0, 1), p.phi)) +
        sum(logpdf.(Normal.(sum(p.phi) .+ d.x, 0.7), d.y)))
end

@testset "an endpoint past the array fails binding" begin
    for read in (:(t = exp(z[end + 1])), :(t = exp(z[begin - 1])), :(t = exp(z[2 + 2])))
        ast = quote
            z[1:3] .~ Normal.(0, 1)
            $read
            y .~ Normal.(x, t)
        end
        # refused: Julia raises BoundsError for z[4] and z[0] of a
        # 3-vector (rkppl-use §2, "Indexing keeps Base's meaning").
        @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(
            lowered(ast, (; x, y)), (; x, y))
    end
end
end
