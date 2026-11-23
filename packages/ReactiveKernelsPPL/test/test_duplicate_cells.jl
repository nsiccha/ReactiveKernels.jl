# A summed observation plate whose bound rows repeat runs once per distinct
# row, weighted by its row count (RK `src/duplicate_cells.jl`, snag
# `summed-plates-ov-67f319ae`): the PosteriorDB shapes it was reported on, as
# `@rkppl` writes them, against the same samplers with the plate's own loop.
using DifferentiationInterface: AutoEnzyme
using Enzyme: Enzyme
using ReactiveKernels: ReactiveKernels
using ReactiveKernelsPPL
using Test

# Dogs: three coefficients over two repeated covariates.
const _DUP_DOGS = @rkppl begin
    beta[1:3] .~ Normal.(0, 100)
    eta = beta[1] .+ beta[2] .* avoids .+ beta[3] .* shocks
    y .~ BernoulliLogit.(eta)
end
# NESLogit: flat coefficients over one discrete covariate.
const _DUP_NES = @rkppl begin
    alpha ~ Flat()
    beta[1:1] .~ Flat.()
    eta = alpha .+ beta[1] .* income
    vote .~ BernoulliLogit.(eta)
end
# Election88-like: intercepts gathered through a bound group index.
const _DUP_GROUPS = @rkppl begin
    b ~ Normal(0, 1)
    a[1:ngroup] .~ Normal.(0, 1)
    eta = a[group] .+ b .* x
    y .~ BernoulliLogit.(eta)
end

_dup_grouped(q) = occursin("_multiplicity", string(ReactiveKernels.code_expr(q.kernel)))

function _dup_samplers(plan, u)
    built = build_kernel(plan)
    sampler() = prepare_sampler(built, plan, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse), native_forward_batch = false)
    sampler(), ReactiveKernels._with_simplify(sampler, false)
end

function _dup_agree(grouped, flat, points)
    for u in points
        @test grouped(u) ≈ flat(u) rtol = 1e-12
        gg = similar(u); gf = similar(u)
        vg = sampler_value_and_gradient!(grouped, gg, u)
        vf = sampler_value_and_gradient!(flat, gf, u)
        @test first(vg) ≈ first(vf) rtol = 1e-12
        @test gg ≈ gf rtol = 1e-10 atol = 1e-10
    end
end

@testset "duplicate cells: summed Bernoulli-logit plates over repeated rows" begin
    # 300 rows, 30 distinct (avoids, shocks, y).
    avoids = repeat([0, 1, 2, 3, 4], 60); shocks = repeat([0, 1], 150)
    y = repeat([0, 1, 1], 100)
    dogs = _DUP_DOGS(; avoids, shocks) | (; y)
    grouped, flat = _dup_samplers(dogs, [0.1, -0.2, 0.05])
    @test _dup_grouped(grouped)
    @test !_dup_grouped(flat)
    _dup_agree(grouped, flat, ([0.1, -0.2, 0.05], [-1.0, 0.3, -0.4]))

    income = Float64.(repeat(1:5, 40)); vote = repeat([0, 1, 1, 0], 50)
    nes = _DUP_NES(; income) | (; vote)
    grouped, flat = _dup_samplers(nes, [0.2, -0.1])
    @test _dup_grouped(grouped)
    _dup_agree(grouped, flat, ([0.2, -0.1], [-2.0, 0.6]))

    group = repeat([1, 2, 3, 4], 60); x = repeat([-1.0, 0.5, 2.0], 80)
    y = repeat([1, 0, 0, 1, 0], 48)
    groups = _DUP_GROUPS(; ngroup = 4, group, x) | (; y)
    u = [0.3, -0.2, 0.1, 0.4, -0.5]
    grouped, flat = _dup_samplers(groups, u)
    @test _dup_grouped(grouped)
    _dup_agree(grouped, flat, (u, -u))

    # Rows that barely repeat keep the plate's own loop.
    nes = _DUP_NES(; income = collect(range(-1, 1; length = 40))) |
          (; vote = repeat([0, 1], 20))
    grouped, _ = _dup_samplers(nes, [0.2, -0.1])
    @test !_dup_grouped(grouped)
end

isdefined(@__MODULE__, :GuardedNormalizers) || include("fixtures/guarded_normalizers.jl")

@testset "the count plate groups a live predictor by its bound source rows" begin
    f = GuardedNormalizers.fixture(:NB2, 50)
    data = Dict{Symbol,Any}(pairs(f.data))
    plan = bind_data(lower_rkppl(f.ast, data; conditioned = (:y,)), data)
    u = [0.3, -0.2, 0.7]
    sampler = prepare_sampler(build_kernel(plan), plan, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse), native_forward_batch = false)
    multiplicities = [r.op.value for r in sampler.kernel.plan.recipes
        if r.op isa ReactiveKernels._BoundConstant &&
           endswith(String(only(r.outputs).name), "_multiplicity")]
    @test fill(10, 5) in multiplicities
    for position in (u, [-5.0, 1.0, -1.5])
        value, gradient = sampler_value_and_gradient!(sampler, similar(position), position)
        @test value ≈ f.oracle(position) rtol = 2e-12
        @test gradient ≈ GuardedNormalizers.findiff(f.oracle, position) rtol = 2e-5 atol = 2e-7
    end
end

@testset "requested pointwise densities retain their bound row order" begin
    income = Float64.(mod.(17 .* (1:90), 5))
    vote = mod.(7 .* (1:90), 3) .== 0
    nes(x, y) = _DUP_NES(; income = x) | (; vote = y)
    built = build_kernel(nes(income, vote))
    u = [0.2, -0.1]
    for rows in (eachindex(vote), vcat(2:2:90, 1:2:90), 90:-1:1)
        x, y = income[rows], vote[rows]
        p = nes(x, y)
        query() = prepare_query(built, p, :pointwise)
        ordered = query()(u).vote
        flat = ReactiveKernels._with_simplify(query, false)(u).vote
        eta = u[1] .+ u[2] .* x
        @test ordered ≈ flat
        @test ordered ≈ -log1p.(exp.(ifelse.(y, -eta, eta)))
    end
end

const _DUP_BINOMIAL = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 2)
    y .~ Binomial.(n, logistic.(a .+ b .* x))
end

@testset "Binomial-logit selects its sum or direct formula on rebinding" begin
    x = Float64.(mod.(1:210, 5))
    y = mod.(1:210, 7)
    n = 7 .+ mod.(1:210, 3)
    model(x, n, y) = _DUP_BINOMIAL(; x, n) | (; y)
    built = build_kernel(model(x, n, y))
    u = [0.2, -0.3]
    previous = nothing
    for (rows, successes, trials, grouped) in ((x, y, n, true),
            (collect(range(-1., 1.; length = length(x))), y, n, false),
            (reverse(x), reverse(y), reverse(n), true))
        p = model(rows, trials, successes)
        sampler() = prepare_sampler(built, p, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse), native_forward_batch = false)
        selected = sampler()
        @test _dup_grouped(selected) == grouped
        direct = ReactiveKernels._with_simplify(sampler, false)
        @test !_dup_grouped(direct)
        _dup_agree(selected, direct, (u, -u))
        if grouped
            previous === nothing || @test previous.kernel.f === selected.kernel.f
            previous = selected
        end
    end
end

# Capture histories, one array per individual, scored by a function of the
# model's own module.
_dup_history_score(history, p) = sum(h ? log(p) : log1p(-p) for h in history; init = 0.0)
const _DUP_HISTORIES = @rkppl begin
    p ~ Beta(2, 2)
    @plate for i in eachindex(histories)
        histories[i] ~ LogDensity(_dup_history_score, p)
    end
end
_dup_nodes(x) = x isa Expr ? 1 + sum(_dup_nodes, x.args; init = 0) : 0

@testset "equal capture histories in separate arrays are one weighted row" begin
    sizes = Int[]
    for n in (40, 400)
        # Every individual has its own array; eight distinct histories.
        histories = [Bool[isodd(i >> j) for j in 0:2] for i in 1:n]
        saved = deepcopy(histories)
        grouped, flat = _dup_samplers(_DUP_HISTORIES() | (; histories), [0.3])
        @test _dup_grouped(grouped)
        @test !_dup_grouped(flat)
        _dup_agree(grouped, flat, ([0.3], [-1.2]))
        @test histories == saved
        push!(sizes, _dup_nodes(ReactiveKernels.code_expr(grouped.kernel)))
    end
    # The program does not grow with the number of individuals.
    @test sizes[1] == sizes[2]
    # Histories that all differ keep the plate's own loop.
    histories = [Bool[isodd((i * 2654435761) >> j) for j in 0:11] for i in 1:40]
    grouped, flat = _dup_samplers(_DUP_HISTORIES() | (; histories), [0.3])
    @test !_dup_grouped(grouped)
    _dup_agree(grouped, flat, ([0.3], [-1.2]))
end
