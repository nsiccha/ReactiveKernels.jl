module TestNestedObservationSelections

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Random
using DifferentiationInterface: AutoEnzyme

# USER1stmpbw: score exactly the entries selected by each authored iterator.
# The response and every argument follow the same indices, including repeated
# indices and empty inner domains. The surrounding response storage stays owned
# by the caller and may contain values that are never observed.
function model(; outer = :(eachindex(y)), inner = :(picks[e]), dotted = false)
    sample = dotted ? :(y[e][j] .~ Normal.(a .+ x[e][j], 1)) :
        :(y[e][j] ~ Normal(a + x[e][j], 1))
    return quote
        a ~ Normal(0, 1)
        @plate for e in $outer
            @plate for j in $inner
                $sample
            end
        end
    end
end

function finite_difference(f, u)
    h = cbrt(eps(Float64))
    return map(eachindex(u)) do i
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2h)
    end
end

nodes(p::ReactiveKernels._PlateProgram) = nodes(p.ast)
nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init = 0) : 1
loops(p::ReactiveKernels._PlateProgram) = loops(p.ast)
loops(ex) = ex isa Expr ? (ex.head in (:for, :while)) +
    sum(loops, ex.args; init = 0) : 0
tree_sum(x::Number) = x
tree_sum(x) = sum(tree_sum, x; init = 0.0)
tree_approx(a::Number, b::Number) = isapprox(a, b; rtol = 1e-10, atol = 1e-12)
tree_approx(a, b) = size(a) == size(b) && all(tree_approx(x, y) for (x, y) in zip(a, b))

function check_binding(built, plan, data, expected)
    saved = deepcopy(data)
    bound = bind_data(plan, data)
    u = [0.23]
    reference(point) = logpdf(Normal(), only(point)) + tree_sum(expected(data, only(point)))
    sampler = prepare_sampler(built, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = Base.invokelatest(sampler_value_and_gradient!, sampler, similar(u), u)
    @test value ≈ reference(u) rtol = 1e-10
    @test gradient ≈ finite_difference(reference, u) rtol = 1e-5 atol = 1e-7
    @test all(isfinite, gradient)
    points = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    @test keys(points) == (:y,)
    pointwise = points.y
    @test tree_approx(pointwise, expected(data, only(u)))
    arguments = Base.invokelatest(prepare_query(built, bound, :observations), u)
    @test keys(arguments) == (:y,)
    @test keys(predictive_targets(built, bound)) == (:y,)
    cells = prepare_cell_query(built, bound, :y)
    @test all(Base.invokelatest(cells, u, i) ≈ tree_sum(pointwise[i])
        for i in eachindex(pointwise))
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        tree_sum(expected(data, only(u))) rtol = 1e-10 atol = 1e-12
    @test isequal(data, saved)
    source = Base.remove_linenums!(deepcopy(code_expr(sampler.kernel)))
    program = Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout)))
    return (; value, gradient, pointwise, program, emitted = (nodes(source), loops(source)))
end

@testset "nested scalar observations retain selected inner indices" begin
    small = (; y = [[0.2, -0.3, 0.5, NaN], [0.4, NaN]],
        x = [[0.1, 0.3, -0.2, Inf], [0.8, Inf]], picks = [[3, 1, 3], Int[]])
    large = (; y = [[0.1, 0.8, -0.4, 0.2, NaN], [0.7, -0.3], Float64[]],
        x = [[-0.2, 0.4, 0.6, 0.1, Inf], [0.3, -0.1], Float64[]],
        picks = [[4, 2, 1, 4, 3], [2], Int[]])
    empty = (; y = [Float64[], [NaN]], x = [Float64[], [Inf]], picks = [Int[], Int[]])
    ast = model()
    plan = lower_rkppl(ast, small; mod = @__MODULE__, conditioned = (:y,))
    built = build_kernel(bind_data(plan, small))
    expected(d, a) = [[logpdf(Normal(a + d.x[e][j], 1), d.y[e][j])
        for j in d.picks[e]] for e in eachindex(d.y)]
    results = [check_binding(built, plan, d, expected) for d in (small, large, empty)]
    @test all(r.program == first(results).program for r in results)
    @test all(r.emitted == first(results).emitted for r in results)
    @test last(first(results).emitted) > 0

    # Public names do not change the selected column supplying prediction
    # shapes. Original y has lengths 4 and 2; its observations have 3 and 0.
    bound = bind_data(plan, small)
    targets = predictive_targets(built, bound)
    @test targets.y.dims == [(3,), (0,)]
    prediction = prepare_predictive(built, bound)
    laws = predictive_laws(prediction, [0.23])
    @test keys(laws) == (:y,)
    @test length.(laws.y) == [3, 0]
    @test all(mean(laws.y[e][k]) ≈ 0.23 + small.x[e][j]
        for e in eachindex(small.y) for (k, j) in enumerate(small.picks[e]))
    actual_draw = Base.invokelatest(prediction, [0.23], MersenneTwister(17))
    rng = MersenneTwister(17)
    expected_draw = [[rand(rng, Normal(0.23 + small.x[e][j], 1))
        for j in small.picks[e]] for e in eachindex(small.y)]
    @test keys(actual_draw) == (:y,)
    @test actual_draw.y == expected_draw

    # Reuse the same graph after changing only unselected response/argument
    # tails, including their lengths and nonfinite values.
    tail = merge(small, (; y = [[0.2, -0.3, 0.5, Inf, -Inf], [NaN, Inf, 10.0]],
        x = [[0.1, 0.3, -0.2, NaN, Inf], [-Inf, NaN, 99.0]]))
    changed = check_binding(built, plan, tail, expected)
    @test changed.value ≈ first(results).value
    @test changed.gradient ≈ first(results).gradient
    @test tree_approx(changed.pointwise, first(results).pointwise)
    @test changed.program == first(results).program
    @test_throws Union{BoundsError,ContractValidationError} bind_data(plan,
        merge(small, (; picks = [[5], Int[]])))
end

@testset "nested range observations distinguish indices from positions" begin
    data = (; y = [[NaN], [0.2, -0.3, 0.5, NaN], [0.7, -0.2]],
        x = [[Inf], [0.1, 0.3, -0.2, Inf], [0.4, 0.8]],
        lo = 2, hi = 3, first_subject = [9, 2, 2], last_subject = [10, 3, 1])
    ast = model(; outer = :(lo:hi), inner = :(first_subject[e]:last_subject[e]))
    plan = lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,))
    built = build_kernel(bind_data(plan, data))
    expected(d, a) = [[logpdf(Normal(a + d.x[e][j], 1), d.y[e][j])
        for j in d.first_subject[e]:d.last_subject[e]] for e in d.lo:d.hi]
    result = check_binding(built, plan, data, expected)
    @test length.(result.pointwise) == [2, 0]
    empty = merge(data, (; lo = 2, hi = 1))
    none = check_binding(built, plan, empty, expected)
    @test isempty(none.pointwise)
    @test none.program == result.program
    # Empty-domain preparation can remove pure work. The authored program
    # stays identical and the emitted runtime loops remain without growth.
    @test none.emitted[1] <= result.emitted[1]
    @test none.emitted[2] == result.emitted[2]
end

@testset "nested dotted observations retain selected subject arrays" begin
    data = (; y = [[[0.2, 0.3], Float64[], [0.7], [NaN]], [[NaN]]],
        x = [[[0.1, -0.2], Float64[], [-0.4], [Inf]], [[Inf]]],
        picks = [[3, 1, 3, 2], Int[]])
    ast = model(; dotted = true)
    plan = lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,))
    built = build_kernel(bind_data(plan, data))
    expected(d, a) = [[logpdf.(Normal.(a .+ d.x[e][j], 1), d.y[e][j])
        for j in d.picks[e]] for e in eachindex(d.y)]
    result = check_binding(built, plan, data, expected)
    @test length.(result.pointwise) == [4, 0]
    @test length.(first(result.pointwise)) == [1, 2, 1, 0]
    tail = merge(data, (; y = [[[0.2, 0.3], Float64[], [0.7], [Inf, NaN]], [[Inf, NaN], [99.0]]],
        x = [[[0.1, -0.2], Float64[], [-0.4], [NaN, Inf]], [[NaN, Inf], [-99.0]]]))
    changed = check_binding(built, plan, tail, expected)
    @test changed.value ≈ result.value
    @test changed.gradient ≈ result.gradient
    @test tree_approx(changed.pointwise, result.pointwise)
    @test changed.program == result.program
    @test changed.emitted == result.emitted
end

@testset "nested observation names do not retain frozen raw inputs" begin
    ast = quote
        a ~ Normal(0, 1)
        @plate for e in eachindex(picks)
            @plate for j in picks[e]
                y[e][j] ~ Normal(a, 1)
            end
        end
    end
    data = (; y=[[0.2, -0.3, 0.5, NaN], [0.4, NaN]], picks=[[3, 1, 3], Int[]])
    plan = lower_rkppl(ast, data; mod=@__MODULE__, conditioned=(:y,))
    fit = bind_data(plan, data)
    built = build_kernel(fit)
    selected = only(fit.responses).response
    state = frozen_values(fit, selected)
    replay = bind_data(fit, (; picks=data.picks); frozen=state)
    @test !ReactiveKernelsPPL._supplied(replay.columns[:y])
    @test isequal(replay.columns[selected], fit.columns[selected])
    expected(d, a) = [[logpdf(Normal(a, 1), data.y[e][j])
        for j in data.picks[e]] for e in eachindex(data.picks)]
    baseline = check_binding(built, plan, data, expected)
    result = check_binding(built, replay, (; picks=data.picks), expected)
    @test result.value ≈ baseline.value
    @test result.gradient ≈ baseline.gradient
    @test tree_approx(result.pointwise, baseline.pointwise)
    @test result.program == baseline.program
end

end
