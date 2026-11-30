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
