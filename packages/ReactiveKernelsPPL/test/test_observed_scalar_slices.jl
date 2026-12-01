using DifferentiationInterface: AutoEnzyme
using Distributions: Normal, logpdf
using Enzyme
using ReactiveKernels: code_expr
using ReactiveKernelsPPL
using Test

function _oss_model(index; dotted = true, broadcast = true)
    law = dotted ? :(Normal.(m + t, s)) : :(Normal(m + t, s))
    statement = Expr(:call, broadcast ? :.~ : :~, Expr(:ref, :y, index), law)
    return quote
        t ~ Normal(0, 1)
        $statement
    end
end

function _oss_direct_plan(seed, response, route)
    responses = [response]
    if route === :seven
        return StructuralPlan(responses, seed.predictors, seed.population_priors,
            seed.parameters, seed.assignments, seed.columns, seed.n_obs;
            roles = seed.roles, derived = seed.derived)
    elseif route === :nine
        return StructuralPlan(responses, seed.predictors, seed.population_priors,
            seed.parameters, seed.assignments, seed.derived, seed.columns,
            seed.n_obs, seed.roles)
    end
    return ReactiveKernelsPPL._with(seed; responses)
end

@testset "direct IR response ranges select authored entries" begin
    seed = lower_rkppl(quote
        t ~ Normal(0, 1)
        y .~ Normal.(t, 1)
    end, (:y,); conditioned = (:y,))
    data = (; y = [8.0, -0.3, 0.6, 9.0])
    for route in (:seven, :nine, :copy), rows in (2:3, 1:0)
        raw = ReactiveKernelsPPL._with(only(seed.responses); range = rows)
        plan = _oss_direct_plan(seed, raw, route)
        @test raw.range == rows
        @test repr(only(plan.responses).range) == repr(:(y[$(first(rows)):$(last(rows))]))
        @test validate_structure(plan) === nothing
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        u = [0.25]
        expected = logpdf.(Normal(only(u), 1), data.y[rows])
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ sum(expected; init = 0.0)
        @test Base.invokelatest(prepare_query(built, bound, :pointwise), u).y ≈ expected
        @test bound.n_obs == length(rows)
        # The direct plan and the same build retain their selection after
        # unselected values change and the unselected tail grows.
        changed = (; y = [81.0, -0.3, 0.6, collect(10.0:18.0)...])
        rebound = bind_data(plan, changed)
        @test Base.invokelatest(prepare_query(built, rebound, :likelihood), u) ≈ sum(expected; init = 0.0)
        @test Base.remove_linenums!(kernel_expr(bound, built.layout)) ==
            Base.remove_linenums!(kernel_expr(rebound, built.layout))
        if route === :copy
            sampler = prepare_sampler(built, bound, u;
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ logpdf(Normal(), only(u)) + sum(expected; init = 0.0)
            @test only(gradient) ≈ -only(u) + sum(data.y[i] - only(u) for i in rows; init = 0.0)
        end
        # Automatic skipping still belongs to the selected entries only.
        missing_data = (; y = Union{Missing,Float64}[missing, missing, 0.6, 9.0])
        saved = deepcopy(missing_data)
        missing_bound = bind_data(plan, missing_data)
        missing_built = build_kernel(missing_bound)
        expected_missing = [ismissing(missing_data.y[i]) ? 0.0 :
            logpdf(Normal(only(u), 1), missing_data.y[i]) for i in rows]
        @test Base.invokelatest(prepare_query(missing_built, missing_bound, :pointwise), u).y ≈ expected_missing
        @test isequal(missing_data, saved)
    end
    for rows in (0:2, 2:5)
        raw = ReactiveKernelsPPL._with(only(seed.responses); range = rows)
        @test_throws BoundsError data.y[rows]
        for route in (:seven, :nine, :copy)
            @test_throws ContractValidationError bind_data(_oss_direct_plan(seed, raw, route), data)
        end
    end
end

@testset "direct mi ranges retain packed Jobs filtering" begin
    seed = lower_rkppl(quote
        t ~ Normal(0, 1)
        y .~ Normal.(x .+ t, 1)
    end, (:x, :y); conditioned = (:y,))
    data = (; x = [-0.4, 0.2, 0.8, 1.1], y = [0.1, 0.6], Jobs = [1, 3])
    # Assign mi metadata after the range, before entering the plan boundary.
    ranged = ReactiveKernelsPPL._with(only(seed.responses); range = 2:4)
    raw = ReactiveKernelsPPL._with(ranged; mi_jobs = :Jobs)
    for route in (:seven, :nine, :copy)
        plan = _oss_direct_plan(seed, raw, route)
        @test only(plan.responses).range == 2:4
        @test only(plan.responses).mi_jobs === :Jobs
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        u = [0.25]
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
            logpdf(Normal(data.x[3] + only(u), 1), data.y[2])
        @test_throws ContractValidationError bind_data(plan, merge(data, (; Jobs = [3, 1])))
    end
end

function _oss_check(plan, data, rows; reuse = nothing)
    saved = deepcopy(data)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    execution = reuse === nothing ? built : reuse
    u = [0.25]
    initial = copy(u)
    pointwise(v) = logpdf.(Normal(data[:m] + only(v), data[:s]), data[:y][rows])
    likelihood(v) = sum(pointwise(v); init = 0.0)
    oracle(v) = logpdf(Normal(), only(v)) + likelihood(v)
    q = prepare_query(execution, bound, :likelihood)
    @test Base.invokelatest(q, u) ≈ likelihood(u)
    points = Base.invokelatest(prepare_query(execution, bound, :pointwise), u)
    @test points.y ≈ pointwise(u)
    @test length(points.y) == length(rows)
    @test bound.n_obs == length(rows)
    sampler = prepare_sampler(execution, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    h = cbrt(eps(Float64))
    expected_gradient = [(oracle(u .+ h) - oracle(u .- h)) / (2h)]
    @test value ≈ oracle(u)
    @test gradient ≈ expected_gradient atol = 1e-7 rtol = 1e-5
    @test u == initial
    @test isequal(data, saved)
    return (; bound, built, value, gradient)
end

@testset "observed scalar laws retain their literal slice" begin
    # Census B10/B10b: the third observation does not belong to this density.
    for dotted in (false, true)
        ast = _oss_model(:(1:2); dotted)
        plan = lower_rkppl(ast, (:m, :s, :y); conditioned = (:y,))
        @test repr(only(plan.responses).range) == repr(:(y[1:2]))
        first_data = Dict{Symbol,Any}(:m => 0.4, :s => 0.8, :y => [0.2, -0.3, 8.0])
        first = _oss_check(plan, first_data, 1:2)
        # Reuse the build after changing and growing only the unselected tail.
        for tail in ([-21.0], collect(20.0:30.0))
            data = merge(first_data, Dict(:y => [0.2, -0.3, tail...]))
            next = _oss_check(plan, data, 1:2; reuse = first.built)
            @test next.value == first.value
            @test next.gradient == first.gradient
            @test Base.remove_linenums!(kernel_expr(next.bound, next.built.layout)) ==
                Base.remove_linenums!(kernel_expr(first.bound, first.built.layout))
        end
    end
end

@testset "observed scalar laws retain offset and empty slices" begin
    for dotted in (false, true), (index, rows) in ((:(2:3), 2:3), (:(1:0), 1:0))
        ast = _oss_model(index; dotted)
        data = Dict{Symbol,Any}(:m => 0.4, :s => 0.8, :y => [9.0, -0.3, 0.6])
        plan = lower_rkppl(ast, keys(data); conditioned = (:y,))
        _oss_check(plan, data, rows)
    end
end

_oss_nodes(ex) = ex isa Expr ? 1 + sum(_oss_nodes, ex.args; init = 0) : 0

@testset "observed scalar slices retain runtime index extents" begin
    for dotted in (false, true)
        ast = _oss_model(:(eachindex(prefix)); dotted)
        plan = lower_rkppl(ast, (:m, :s, :y, :prefix); conditioned = (:y,))
        programs = Expr[]
        sizes = Int[]
        first_build = nothing
        for n in (0, 2, 8)
            data = Dict{Symbol,Any}(:m => 0.4, :s => 0.8,
                :prefix => zeros(n), :y => [0.2sin(i) for i in 1:(n + 3)])
            fx = _oss_check(plan, data, 1:n; reuse = first_build)
            first_build === nothing && (first_build = fx.built)
            push!(programs, Base.remove_linenums!(kernel_expr(fx.bound, fx.built.layout)))
            push!(sizes, _oss_nodes(code_expr(fx.built.spec)))
        end
        @test all(==(first(programs)), programs)
        @test allequal(sizes)
    end
end

@testset "observed slice bounds and tilde spelling follow Julia" begin
    data = Dict{Symbol,Any}(:m => 0.4, :s => 0.8, :y => [0.2, -0.3, 0.6])
    for dotted in (false, true)
        for (index, rows) in ((:(0:2), 0:2), (:(2:4), 2:4))
            @test_throws BoundsError data[:y][rows]
            plan = lower_rkppl(_oss_model(index; dotted), keys(data); conditioned = (:y,))
            @test_throws ContractValidationError bind_data(plan, data)
        end
        dynamic = merge(data, Dict(:prefix => zeros(4)))
        plan = lower_rkppl(_oss_model(:(eachindex(prefix)); dotted), keys(dynamic);
            conditioned = (:y,))
        @test_throws ContractValidationError bind_data(plan, dynamic)
        # Plain ~ still states one scalar draw, while the LHS is a vector.
        @test_throws SurfaceLoweringError lower_rkppl(
            _oss_model(:(1:2); dotted, broadcast = false), keys(data); conditioned = (:y,))
    end
end

@testset "dotted constructor arguments retain whole Julia arithmetic" begin
    ast = quote
        y .~ Normal.(m + s, 1)
    end
    plan = lower_rkppl(ast, (:m, :s, :y); conditioned = (:y,))
    function likelihood(data)
        saved = deepcopy(data)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        value = Base.invokelatest(prepare_query(built, bound, :likelihood), Float64[])
        @test isequal(data, saved)
        return value
    end
    for data in ((; m = [0.2, -0.4], s = [0.7, 0.9], y = [0.1, 0.6]),
            (; m = 0.2, s = 0.7, y = [0.1, 0.6]),
            (; m = Float64[], s = Float64[], y = Float64[]))
        expected = sum(logpdf.(Normal.(data.m + data.s, 1), data.y); init = 0.0)
        @test likelihood(data) ≈ expected
    end
    mismatched = (; m = [0.2, -0.4], s = [0.7], y = [0.1, 0.6])
    @test_throws DimensionMismatch mismatched.m + mismatched.s
    error = try
        likelihood(mismatched)
        nothing
    catch e
        e
    end
    @test error isa Union{DimensionMismatch,ContractValidationError}
end
