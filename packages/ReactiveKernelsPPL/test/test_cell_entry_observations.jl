module TestCellEntryObservations

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Random
using DifferentiationInterface: AutoEnzyme

# A `@plate` cell statement on one entry of its index's bound array,
# `y[i][k] ~ D(…)` or `y[i][k] .~ D(…)` outside a `@scan`, observes that
# entry as the Julia loop body does: it is the one-iteration loop
# `for t in k:k; y[i][t] ~ D(…); end`, and lowers as that inner plate
# (`test_nested_observation_selections.jl`). Each cell's other entries stay
# unread: they hold values no law accepts (`NaN`, `Inf`) and change between
# bindings. Snag rkppl-plate-cell-d2ab1e85 (BRM todo 08cwgdh).

tree_sum(x::Number) = x
tree_sum(x) = sum(tree_sum, x; init = 0.0)
tree_approx(a::Number, b::Number) = isapprox(a, b; rtol = 1e-12, atol = 1e-14)
tree_approx(a, b) = size(a) == size(b) && all(tree_approx(x, y) for (x, y) in zip(a, b))

value_and_gradient(built, bound, u) = Base.invokelatest(sampler_value_and_gradient!,
    prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse)),
    similar(u), u)

# `mu ~ Normal(0, 1)` is the only coordinate; `expected(data, mu)` holds the
# observations' densities, one array per cell as `:pointwise.y` nests them,
# and `dexpected` their derivatives in `mu` (the analytic Normal oracle).
function check(ast, data, expected, dexpected; points = (0.35, -0.25))
    plan = lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    @test coordinate_names(built.layout) == [:mu]
    results = map(points) do q
        u = [q]
        value, gradient = value_and_gradient(built, bound, u)
        @test value ≈ logpdf(Normal(), q) + tree_sum(expected(data, q)) rtol = 1e-12
        @test only(gradient) ≈ -q + tree_sum(dexpected(data, q)) rtol = 1e-10 atol = 1e-12
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        @test keys(pointwise) == (:y,)
        @test tree_approx(pointwise.y, expected(data, q))
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
            tree_sum(expected(data, q)) rtol = 1e-12
        (; value, gradient, pointwise = pointwise.y)
    end
    return (; plan, bound, built, results)
end

const scalars = (; y = [[0.1, NaN, Inf], [0.4, 1.2, -0.5], [-0.7]])
const margins = (; y = [[[0.1, 0.8], [NaN, NaN], [Inf, -Inf]], [[0.4, -0.5], [1.2, 0.1]]],
    cell_shift = [[0.2, -0.1], [0.3, 0.6]], m = [[0.1, 0.2], [0.3, 0.4]])

@testset "a cell observes one number of its index's array" begin
    ast = quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            (y[i])[1] ~ Normal(mu, 1)
        end
    end
    expected(d, mu) = [[logpdf(Normal(mu, 1), v[1])] for v in d.y]
    dexpected(d, mu) = [[v[1] - mu] for v in d.y]
    entry = check(ast, scalars, expected, dexpected)
    # The same statement as the one-iteration loop, spelled out.
    loop = check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            @plate for t in 1:1
                y[i][t] ~ Normal(mu, 1)
            end
        end
    end, scalars, expected, dexpected)
    for (a, b) in zip(entry.results, loop.results)
        @test a.value == b.value
        @test a.gradient == b.gradient
        @test isequal(a.pointwise, b.pointwise)
    end
    # Other values in the unread entries, and other lengths, bind to the
    # same build.
    changed = (; y = [[0.1, -Inf], [0.4], [-0.7, NaN, NaN, 3.0]])
    value, gradient = value_and_gradient(entry.built, bind_data(entry.plan, changed), [0.35])
    @test value ≈ logpdf(Normal(), 0.35) + tree_sum(expected(changed, 0.35)) rtol = 1e-12
    @test only(gradient) ≈ -0.35 + tree_sum(dexpected(changed, 0.35)) rtol = 1e-10
    # Julia's loop reads an entry the array does not have as a BoundsError.
    @test_throws "BoundsError" bind_data(entry.plan, (; y = [[0.1], Float64[]]))
end

@testset "a vector entry is observed per margin" begin
    dotted = quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            (y[i])[1] .~ Normal.(mu .+ cell_shift[i], 1)
        end
    end
    check(dotted, margins,
        (d, mu) -> [[logpdf.(Normal.(mu .+ d.cell_shift[i], 1), v[1])] for (i, v) in pairs(d.y)],
        (d, mu) -> [[v[1] .- mu .- d.cell_shift[i]] for (i, v) in pairs(d.y)])
    # An undotted constructor is one law every margin shares (decision
    # 07s60xs), in the entry statement and in an inner loop alike.
    shared(d, mu) = [[logpdf.(Normal(mu, 1), v[1])] for v in d.y]
    dshared(d, mu) = [[v[1] .- mu] for v in d.y]
    entry = check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            y[i][1] .~ Normal(mu, 1)
        end
    end, margins, shared, dshared)
    loop = check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            @plate for t in 1:1
                y[i][t] .~ Normal(mu, 1)
            end
        end
    end, margins, shared, dshared)
    @test isequal(entry.results[1].pointwise, loop.results[1].pointwise)
    check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            y[i][1] .~ truncated(Normal(mu, 1), -2, 2)
        end
    end, margins, (d, mu) -> [[logpdf.(truncated(Normal(mu, 1), -2, 2), v[1])] for v in d.y],
        (d, mu) -> [[v[1] .- mu .- (pdf(Normal(), -2 - mu) - pdf(Normal(), 2 - mu)) /
            (cdf(Normal(), 2 - mu) - cdf(Normal(), -2 - mu))] for v in d.y]; points = (0.35,))
    # refused (decision 07s60xs: an undotted constructor is one law, so its
    # arguments are numbers, as Julia's `Normal(::Vector, 1)` refuses).
    # The message names the authored statement and the dotted spelling.
    plan = lower_rkppl(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i = eachindex(y)
            y[i][1] .~ Normal(mu .+ m[i], 1)
        end
    end, margins; mod = @__MODULE__, conditioned = (:y,))
    bound = bind_data(plan, margins)
    @test_throws "cell (y[i])[1]: the constructor `Normal(mu .+ m[i], 1)`" Base.invokelatest(
        prepare_query(build_kernel(bound), bound, :likelihood), [0.35])
end

@testset "the entry is any one index of the cell's array" begin
    check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i][end] ~ Normal(mu, 1)
        end
    end, (; y = [[NaN, 0.3, -0.2], [NaN, 0.9], [0.5]]),
        (d, mu) -> [[logpdf(Normal(mu, 1), v[end])] for v in d.y],
        (d, mu) -> [[v[end] - mu] for v in d.y])
    data = (; y = [[NaN, 0.3, -0.2], [0.9, NaN], [Inf, Inf, Inf, 0.5]],
        k = [3, 1, 4], x = [0.1, -0.4, 0.7])
    picked(d, mu) = [[logpdf(Normal(mu + d.x[i], 1), v[d.k[i]])] for (i, v) in pairs(d.y)]
    dpicked(d, mu) = [[v[d.k[i]] - mu - d.x[i]] for (i, v) in pairs(d.y)]
    check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i][k[i]] ~ Normal(mu + x[i], 1)
        end
    end, data, picked, dpicked)
    check(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            j = k[i]
            y[i][j] ~ Normal(mu + x[i], 1)
        end
    end, data, picked, dpicked)
end

@testset "predictions draw the observed entry" begin
    ast = quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(x)
            y[i][1] ~ Normal(mu + x[i], 1)
        end
    end
    data = (; y = [[0.1, NaN], [0.4], [1.2, Inf, -Inf]], x = [0.3, -0.1, 0.5])
    plan = lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,))
    built = build_kernel(bind_data(plan, data))
    # Bound, each cell's target is its one observed entry; absent (a
    # prediction design), its shape is read from the law at draw time.
    for (bound, dims) in ((bind_data(plan, data), [(1,), (1,), (1,)]),
            (bind_data(plan, (; x = data.x)), nothing))
        target = predictive_targets(built, bound).y
        @test target.kind === :cells
        @test target.dims == dims
        draw = Base.invokelatest(prepare_predictive(built, bound), [0.35], MersenneTwister(5))
        rng = MersenneTwister(5)
        @test draw.y == [[rand(rng, Normal(0.35 + x, 1))] for x in data.x]
    end
end

@testset "entry statements that do not lower name the statement" begin
    data = (; y = [[0.1, 0.2], [0.4, 1.2]])
    lower(ast) = lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,))
    # Not built: a latent array per index is declared whole and read by
    # entry (rkppl-use §13, "One latent array per index").
    @test_throws "cell statement `(z[i])[1] ~ Normal(mu, 1)` does not lower: `z` is not bound data" lower_rkppl(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            z[i][1] ~ Normal(mu, 1)
            y[i] ~ Normal(z[i][1], 1)
        end
    end, (; y = [0.1, 0.2]); mod = @__MODULE__, conditioned = (:y,))
    # Not built: several entries in one statement; the message names the
    # inner loop that observes them.
    @test_throws "cell statement `(y[i])[1:2] .~ Normal.(mu, 1)` does not lower: a cell observes one entry" lower(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i][1:2] .~ Normal.(mu, 1)
        end
    end)
    # refused: single assignment, a response is observed by one statement
    # (as at model level, test_surface.jl); before, this failed building
    # the pointwise query on the repeated name `y`.
    @test_throws "single assignment: `y` is observed by `(y[i])[1] ~ Normal(mu, 1)` and again by `(y[i])[2] ~ Normal(2mu, 1)`" lower(quote
        mu ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            y[i][1] ~ Normal(mu, 1)
            y[i][2] ~ Normal(2mu, 1)
        end
    end)
end

end
