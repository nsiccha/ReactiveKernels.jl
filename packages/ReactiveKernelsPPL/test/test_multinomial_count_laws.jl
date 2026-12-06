module MultinomialCountLawTests
# Observed Multinomial counts with any probability vector compose RK's owned
# `multinomial` law (snag rkppl-multinomia-5acf1bd8): rows of a count matrix,
# count columns and a whole count vector, with computed, data, definition or
# sampled-simplex probabilities. Count columns over a declared Dirichlet
# simplex keep the structural shared-simplex response.
using Test, ReactiveKernels, ReactiveKernelsPPL, LinearAlgebra, Enzyme
using DifferentiationInterface: AutoEnzyme
import Distributions as D

invlogit(x) = inv(1 + exp(-x))
rating_probs(cuts, location) =
    vcat(invlogit.(cuts .- location), 1.0) .- vcat(0.0, invlogit.(cuts .- location))
softmax3(a) = [exp(a), 1.0, exp(-a)] ./ (exp(a) + 1.0 + exp(-a))

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

query(built, plan, cut, u) = Base.invokelatest(prepare_query(built, plan, cut), u)
source(plan, built) = string(kernel_expr(plan, built.layout))

function value_and_gradient(built, plan, u)
    sampler = prepare_sampler(built, plan, u; backend = BACKEND, nonallocating = false)
    value, gradient = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
    h = 1e-6
    fd = map(eachindex(u)) do i
        e = h .* (eachindex(u) .== i)
        (query(built, plan, :sampler, u .+ e) - query(built, plan, :sampler, u .- e)) / 2h
    end
    return value, gradient, fd
end

@testset "rows of observed count matrices with computed probabilities" begin
    # FlatPPL's ordinal-cheese-tasting example (flatppl/flatppl-examples, MIT):
    # each cheese's rating counts are one Multinomial event.
    counts = hcat([0, 0, 1, 7, 8, 8, 19, 8, 1], [6, 9, 12, 11, 7, 6, 1, 0, 0],
        [1, 1, 6, 8, 23, 7, 5, 1, 0], [0, 0, 0, 1, 3, 7, 14, 16, 11])
    model = @rkppl begin
        cuts ~ Ordered(Normal(effect_location, effect_scale), nratings - 1)
        effect[1:ncheeses-1] .~ Normal.(effect_location, effect_scale)
        eta = vcat(effect, reference_effect)
        eachrow(counts_A) .~ Multinomial.(trials[1], Ref(rating_probs(cuts, eta[1])))
        eachrow(counts_B) .~ Multinomial.(trials[2], Ref(rating_probs(cuts, eta[2])))
        eachrow(counts_C) .~ Multinomial.(trials[3], Ref(rating_probs(cuts, eta[3])))
        eachrow(counts_D) .~ Multinomial.(trials[4], Ref(rating_probs(cuts, eta[4])))
    end
    data = (trials = vec(sum(counts; dims = 1)), nratings = 9, ncheeses = 4,
        effect_location = 0.0, effect_scale = 5.0, reference_effect = 0.0)
    observed = (counts_A = reshape(counts[:, 1], 1, :), counts_B = reshape(counts[:, 2], 1, :),
        counts_C = reshape(counts[:, 3], 1, :), counts_D = reshape(counts[:, 4], 1, :))
    saved = deepcopy((data, observed))
    plan = model(; data...) | observed
    built = build_kernel(plan)
    text = source(plan, built)
    @test occursin("multinomial", text)
    @test !occursin("sampling_logdensity", text)
    u = [0.3 * sin(i) for i in 1:built.layout.total]
    q = constrain(built.layout, u)
    eta = vcat(q.effect, 0.0)
    expected = sum(D.logpdf(D.Multinomial(52, rating_probs(q.cuts, eta[k])), counts[:, k])
        for k in 1:4)
    @test query(built, plan, :likelihood, u) ≈ expected rtol = 1e-12
    value, gradient, fd = value_and_gradient(built, plan, u)
    @test value ≈ query(built, plan, :sampler, u) rtol = 1e-12
    @test gradient ≈ fd rtol = 1e-6 atol = 1e-6
    @test (data, observed) == saved
end

@testset "count spellings share one law" begin
    rows = [2 3 1; 0 6 0; 1 1 4; 3 0 3]
    N = vec(sum(rows; dims = 2))
    oracle(a) = sum(D.logpdf(D.Multinomial(6, softmax3(a)), r) for r in eachrow(rows))
    spellings = (
        (:(eachrow(C) .~ Multinomial.(N, Ref(p))), (; N), (; C = rows)),
        (:(eachrow(C) .~ Multinomial.(6, Ref(p))), (;), (; C = rows)),
        (:(eachrow(C) .~ Multinomial(6, p)), (;), (; C = rows)),
        (:(eachrow(C) .~ Ref(Multinomial(6, p))), (;), (; C = rows)),
        (:(eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(p))), (; N),
            (; c1 = rows[:, 1], c2 = rows[:, 2], c3 = rows[:, 3])),
        (:(eachrow(C) .~ Multinomial.(N, eachrow(P))), (; N), (; C = rows)),
    )
    for (statement, inputs, observed) in spellings
        ast = quote
            a ~ Normal(0, 1)
            p = softmax3(a)
            P = permutedims(hcat(p, p, p, p))
            $statement
        end
        model = Core.eval(@__MODULE__, :(@rkppl $ast))
        plan = Base.invokelatest(|, Base.invokelatest(model; inputs...), observed)
        built = build_kernel(plan)
        @test !occursin("sampling_logdensity", source(plan, built))
        for a in (0.3, -0.7)
            u = [a]
            @test query(built, plan, :likelihood, u) ≈ oracle(a) rtol = 1e-12
            value, gradient, fd = value_and_gradient(built, plan, u)
            @test value ≈ oracle(a) + D.logpdf(D.Normal(), a) rtol = 1e-12
            @test gradient ≈ fd rtol = 1e-6 atol = 1e-6
        end
    end

    # One count vector is one event.
    model = @rkppl begin
        a ~ Normal(0, 1)
        c ~ Multinomial(6, softmax3(a))
    end
    plan = model() | (; c = [2, 3, 1])
    built = build_kernel(plan)
    for a in (0.3, -0.7)
        @test query(built, plan, :likelihood, [a]) ≈
            D.logpdf(D.Multinomial(6, softmax3(a)), [2, 3, 1]) rtol = 1e-12
        value, gradient, fd = value_and_gradient(built, plan, [a])
        @test gradient ≈ fd rtol = 1e-6 atol = 1e-6
    end
end

@testset "a declared simplex observes count rows or count columns" begin
    rows = [2 3 1; 0 6 0; 1 1 4]
    N = vec(sum(rows; dims = 2))
    matrix_rows = @rkppl begin
        s ~ Dirichlet([2.0, 2.0, 2.0])
        eachrow(C) .~ Multinomial.(N, Ref(s))
    end
    columns = @rkppl begin
        s ~ Dirichlet([2.0, 2.0, 2.0])
        eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(s))
    end
    by_rows = model -> model(; N) | (; C = rows)
    by_columns = model -> model(; N) | (; c1 = rows[:, 1], c2 = rows[:, 2], c3 = rows[:, 3])
    rows_plan, columns_plan = by_rows(matrix_rows), by_columns(columns)
    rows_built, columns_built = build_kernel(rows_plan), build_kernel(columns_plan)
    # Count columns over a declared simplex keep the structural response.
    @test occursin("_ppl_multinomial_term_", source(columns_plan, columns_built))
    @test !occursin("_ppl_multinomial_term_", source(rows_plan, rows_built))
    for u in ([0.1, -0.2], [-0.4, 0.3])
        s = constrain(rows_built.layout, u).s
        expected = sum(D.logpdf(D.Multinomial(n, s), r) for (n, r) in zip(N, eachrow(rows)))
        @test query(rows_built, rows_plan, :likelihood, u) ≈ expected rtol = 1e-12
        @test query(columns_built, columns_plan, :likelihood, u) ≈ expected rtol = 1e-12
        @test query(rows_built, rows_plan, :sampler, u) ≈
            query(columns_built, columns_plan, :sampler, u) rtol = 1e-12
        _, gradient, fd = value_and_gradient(rows_built, rows_plan, u)
        @test gradient ≈ fd rtol = 1e-6 atol = 1e-6
    end
end

@testset "count support, zero probabilities and invalid laws" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        p = [0.0, invlogit(a), 1 - invlogit(a)]
        eachrow(C) .~ Multinomial.(6, Ref(p))
    end
    # A zero count at a zero probability contributes 0 log(0) = 0, with a
    # finite derivative.
    rows = [0 2 4; 0 6 0]
    plan = model() | (; C = rows)
    built = build_kernel(plan)
    oracle(a) = sum(D.logpdf(D.Multinomial(6, [0.0, invlogit(a), 1 - invlogit(a)]), r)
        for r in eachrow(rows))
    value, gradient, fd = value_and_gradient(built, plan, [0.2])
    @test value ≈ oracle(0.2) + D.logpdf(D.Normal(), 0.2) rtol = 1e-12
    @test all(isfinite, gradient)
    @test gradient ≈ fd rtol = 1e-6 atol = 1e-6
    # Counts outside the support: a positive count at probability zero, or a
    # row whose total is not the trials.
    for bad in ([1 1 4], [2 3 2])
        plan = model() | (; C = bad)
        @test query(build_kernel(plan), plan, :likelihood, [0.2]) == -Inf
    end

    # Probabilities that are not a probability vector raise, as Categorical's do.
    given = @rkppl begin
        eachrow(C) .~ Multinomial.(6, Ref(p))
    end
    for p in ([0.5, 0.6, -0.1], [0.2, 0.2, 0.2])
        plan = given(; p) | (; C = [2 3 1])
        @test_throws DomainError query(build_kernel(plan), plan, :likelihood, Float64[])
    end
    plan = given(; p = [0.5, 0.5]) | (; C = [2 3 1])
    @test_throws DimensionMismatch query(build_kernel(plan), plan, :likelihood, Float64[])
end

@testset "rows of data refuse a law that is not one vector's" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        eachrow(C) .~ Normal.(a, 1)
    end
    err = try
        model() | (; C = [1.0 2.0; 3.0 4.0])
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernelsPPL.SurfaceLoweringError
    @test occursin("observes the rows of data C", sprint(showerror, err))
    @test !occursin("slice declaration", sprint(showerror, err))
    # Rows of a name that is not data are not observed: the refusal says how
    # to observe them instead of describing a slice declaration's shape.
    err = try
        lower_rkppl(Expr(:block, :(eachrow(C) .~ Multinomial.(6, Ref(p)))), (:p,))
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernelsPPL.SurfaceLoweringError
    @test occursin("C is not data", sprint(showerror, err))
    @test occursin("| (; C = ...)", sprint(showerror, err))
    # Under `@rkppl`, counts that are not supplied are absent, as another
    # observation is: a query that reads them names them.
    counts = @rkppl begin
        eachrow(C) .~ Multinomial.(6, Ref(p))
    end
    plan = counts(; p = [0.2, 0.5, 0.3])
    built = build_kernel(plan)
    err = try
        query(built, plan, :likelihood, Float64[])
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernelsPPL.ContractValidationError
    @test occursin("leaves `C` absent", sprint(showerror, err))
end
end
