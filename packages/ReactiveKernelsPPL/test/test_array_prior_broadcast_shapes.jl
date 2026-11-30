using DifferentiationInterface: AutoEnzyme
using Distributions: Normal, logpdf, truncated
using Enzyme
using ReactiveKernels: code_expr
using ReactiveKernelsPPL
using Test

function _apbs_difference(f, u; h = cbrt(eps(Float64)))
    map(eachindex(u)) do i
        hi, lo = copy(u), copy(u)
        hi[i] += h
        lo[i] -= h
        (f(hi) - f(lo)) / (2h)
    end
end

# The reference broadcasts Distributions.jl laws against constrained values;
# it never reads the generated density or its broadcast implementation.
function _apbs_check(plan, data, prior; gradient = true, reuse = nothing)
    original = deepcopy(data)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    execution = reuse === nothing ? built : reuse
    u = [0.17cos(i) for i in 1:built.layout.total]
    initial = copy(u)
    theta = constrain(built.layout, u)
    expected(v) = begin
        t = constrain(built.layout, v)
        prior(t) + sum(logpdf.(Normal(t.a, 1), data[:y]); init = 0.0) +
            logjac(built.layout, v)
    end
    q = prepare_query(execution, bound, :prior)
    @test Base.invokelatest(q, u) ≈ prior(theta)
    q = prepare_query(execution, bound, :sampler)
    @test Base.invokelatest(q, u) ≈ expected(u)
    if gradient
        sampler = prepare_sampler(execution, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ expected(u)
        @test grad ≈ _apbs_difference(expected, u) rtol = 1e-5 atol = 1e-7
    end
    @test unconstrain(built.layout, theta) ≈ u
    @test u == initial
    @test data == original
    return (; bound, built, theta)
end

@testset "declared matrix priors preserve Julia broadcast axes" begin
    ast = quote
        a ~ Normal(0, 1)
        B[1:2, 1:3] .~ Normal.(location, scale)
        y .~ Normal.(a, 1)
    end
    # Census A27/A27d: a vector varies along the first axis; a row varies
    # along the second. These unequal means expose accidental flattening.
    cases = (
        ([0.2, -0.4], 0.8),
        ([0.2 -0.4 0.7], 0.8),
        ([0.2, -0.4], [0.8 1.1 0.6]),
        ([0.2], [0.8]),
        (fill(0.2, 1, 1), [0.8, 1.1]),
        (0.2, 0.8),
    )
    for (i, (location, scale)) in enumerate(cases)
        data = Dict{Symbol,Any}(:location => location, :scale => scale,
            :y => [0.1, -0.2])
        # Exercise both names-only lowering and lowering with bound values.
        plan = lower_rkppl(ast, isodd(i) ? keys(data) : data; conditioned = (:y,))
        prior(t) = logpdf(Normal(), t.a) +
            sum(logpdf.(Normal.(location, scale), t.B))
        fx = _apbs_check(plan, data, prior; gradient = i in (3, 4))
        @test size(fx.theta.B) == (2, 3)
    end
end

@testset "declared vector priors expand singleton arguments" begin
    ast = quote
        a ~ Normal(0, 1)
        x[1:3] .~ Normal.(location, scale)
        y .~ Normal.(a, 1)
    end
    data = Dict{Symbol,Any}(:location => [0.3], :scale => [0.8], :y => [0.1])
    plan = lower_rkppl(ast, keys(data); conditioned = (:y,))
    prior(t) = logpdf(Normal(), t.a) +
        sum(logpdf.(Normal.(data[:location], data[:scale]), t.x))
    fx = _apbs_check(plan, data, prior)
    @test size(fx.theta.x) == (3,)
end

@testset "computed array prior arguments broadcast with live values" begin
    ast = quote
        a ~ Normal(0, 1)
        M = location .+ a
        B[1:2, 1:3] .~ Normal.(M, 0.8)
        y .~ Normal.(a, 1)
    end
    for location in ([0.2, -0.4], [0.2 -0.4 0.7])
        data = Dict{Symbol,Any}(:location => location, :y => [0.1])
        plan = lower_rkppl(ast, keys(data); conditioned = (:y,))
        prior(t) = logpdf(Normal(), t.a) +
            sum(logpdf.(Normal.(location .+ t.a, 0.8), t.B))
        _apbs_check(plan, data, prior)
    end
end

@testset "broadcast array prior arguments retain scalar truncation bounds" begin
    ast = quote
        a ~ Normal(0, 1)
        B[1:2, 1:3] .~ truncated.(Normal.(location, scale), 0, Inf)
        y .~ Normal.(a, 1)
    end
    data = Dict{Symbol,Any}(:location => [0.2, -0.4],
        :scale => [0.8 1.1 0.6], :y => [0.1])
    plan = lower_rkppl(ast, keys(data); conditioned = (:y,))
    prior(t) = logpdf(Normal(), t.a) +
        sum(logpdf.(truncated.(Normal.(data[:location], data[:scale]), 0, Inf), t.B))
    _apbs_check(plan, data, prior)
end

@testset "array prior broadcast shape mismatches follow Julia" begin
    matrix = lower_rkppl(quote
        a ~ Normal(0, 1)
        B[1:2, 1:3] .~ Normal.(location, 1)
        y .~ Normal.(a, 1)
    end, (:location, :y); conditioned = (:y,))
    # Census A27b/A27c: matching a trailing axis or total linear length
    # cannot turn a 3- or 6-vector into a valid 2×3 argument.
    for location in ([0.1, 0.2, 0.3], collect(0.1:0.1:0.6), zeros(2, 2))
        @test_throws DimensionMismatch logpdf.(Normal.(location, 1), zeros(2, 3))
        @test_throws ContractValidationError bind_data(matrix,
            Dict{Symbol,Any}(:location => location, :y => [0.1]))
    end
    vector = lower_rkppl(quote
        a ~ Normal(0, 1)
        x[1:3] .~ Normal.(location, 1)
        y .~ Normal.(a, 1)
    end, (:location, :y); conditioned = (:y,))
    for location in ([0.1, 0.2], collect(0.1:0.1:0.6))
        @test_throws DimensionMismatch logpdf.(Normal.(location, 1), zeros(3))
        @test_throws ContractValidationError bind_data(vector,
            Dict{Symbol,Any}(:location => location, :y => [0.1]))
    end
end

_apbs_nodes(ex) = ex isa Expr ? 1 + sum(_apbs_nodes, ex.args; init = 0) : 0

@testset "broadcast array priors keep runtime extents and bounded source" begin
    ast = quote
        a ~ Normal(0, 1)
        B[1:R, 1:C] .~ Normal.(location, scale)
        y .~ Normal.(a, 1)
    end
    plan = lower_rkppl(ast, (:R, :C, :location, :scale, :y); conditioned = (:y,))
    programs = Expr[]
    sizes = Int[]
    first_build = nothing
    for (R, C) in ((0, 3), (2, 3), (7, 5))
        location = [0.1sin(i) for i in 1:R]
        scale = reshape([0.7 + 0.1j for j in 1:C], 1, C)
        data = Dict{Symbol,Any}(:R => R, :C => C, :location => location,
            :scale => scale, :y => [0.1, -0.2])
        prior(t) = logpdf(Normal(), t.a) +
            sum(logpdf.(Normal.(location, scale), t.B); init = 0.0)
        fx = _apbs_check(plan, data, prior; reuse = first_build)
        @test size(fx.theta.B) == (R, C)
        first_build === nothing && (first_build = fx.built)
        push!(programs, Base.remove_linenums!(kernel_expr(fx.bound, fx.built.layout)))
        push!(sizes, _apbs_nodes(code_expr(fx.built.spec)))
    end
    @test all(==(first(programs)), programs)
    @test allequal(sizes)
end
