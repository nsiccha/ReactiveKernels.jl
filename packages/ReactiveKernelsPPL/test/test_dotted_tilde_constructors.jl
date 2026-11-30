# Under `.~` an undotted constructor is one distribution, as in Julia: every
# element is drawn from or observed under it, and its arguments are numbers.
# A dotted constructor broadcasts over its arguments. Both hold on a declared
# array and on an observed one alike (guiding principle
# `julian-model-syntax`).
using DifferentiationInterface
using Distributions
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

_dtc_three(t) = [t, t + 1, t + 2]
_dtc_double(t) = 2t

_dtc_data(; extra...) = Dict{Symbol,Any}(:y => [0.5, 0.1, -0.4, 0.9], extra...)
_dtc_groups() = [1, 2, 3, 1]

_dtc_plan(ast, data; names::Bool = false) =
    lower_rkppl(ast, names ? keys(data) : data; conditioned = (:y,))
_dtc_bound(ast, data; names::Bool = false) =
    bind_data(_dtc_plan(ast, data; names), data)

# The program RK plans for a bound model, as source.
function _dtc_source(ast, data; names::Bool = false)
    bound = _dtc_bound(ast, data; names)
    return string(kernel_expr(bound, assign_layout(bound)))
end

function _dtc_evaluate(ast, data; names::Bool = false)
    bound = _dtc_bound(ast, data; names)
    built = build_kernel(bound)
    u = [0.25 * cos(i) for i in 1:built.layout.total]
    q = prepare_sampler(built, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, grad = sampler_value_and_gradient!(q, similar(u), u)
    return (; bound, built, u, value, grad)
end

function _dtc_difference(f, u; h = cbrt(eps(Float64)))
    map(eachindex(u)) do i
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        (f(up) - f(dn)) / (2h)
    end
end

_dtc_error(f) = try
    f()
    nothing
catch e
    e
end
_dtc_message(f) = (e = _dtc_error(f); e === nothing ? "" : sprint(showerror, e))

# Names alone cannot establish a constructor argument's scalar/array type.
# Reach execution for result checks that depend on a live sampled value.
function _dtc_constructor_error(ast, data; names::Bool = false)
    return _dtc_error() do
        bound = _dtc_bound(ast, data; names)
        built = build_kernel(bound)
        query = prepare_query(built, bound, :sampler)
        Base.invokelatest(query, [0.25 * cos(i) for i in 1:built.layout.total])
    end
end

# `one` and `each` are the undotted and the dotted spelling of one program
# whose arguments are numbers: they are the same program, with the oracle's
# value and gradient.
function _dtc_same_program(one, each, data, oracle; names::Bool = false)
    a = _dtc_evaluate(one, data; names)
    b = _dtc_evaluate(each, data; names)
    density = u -> oracle(constrain(a.built.layout, u)) + logjac(a.built.layout, u)
    @test a.value ≈ density(a.u)
    @test a.value ≈ b.value rtol = 1e-13
    @test a.grad ≈ b.grad rtol = 1e-13
    @test a.grad ≈ _dtc_difference(density, a.u) rtol = 1e-5 atol = 1e-7
    # Undotted argument guards may differ in the emitted source. Their
    # density and ordinary reverse gradient must agree with the dotted form.
    return a
end

@testset "a declared array under one distribution" begin
    k, y = _dtc_groups(), _dtc_data()[:y]
    data = _dtc_data(k = k, m = 0.7, s = 2.0)
    program(prior) = :(begin
        x[1:3] .~ $prior
        y .~ Normal.(x[k], 0.7)
    end)
    likelihood(th) = sum(logpdf.(Normal.(th.x[k], 0.7), y))
    for names in (false, true)
        _dtc_same_program(program(:(Normal(m, s))), program(:(Normal.(m, s))), data,
            th -> sum(logpdf.(Normal(0.7, 2.0), th.x)) + likelihood(th); names)
    end
    # A wrapper keeps the rule at each level: `truncated.` broadcasts over one
    # `Normal`, and the undotted `truncated` is one truncated distribution.
    truncation(th) = sum(logpdf.(truncated(Normal(0.7, 2.0), -5, 5), th.x)) +
        likelihood(th)
    # Broadcasting a constructor over numbers produces one distribution,
    # so an undotted wrapper also accepts the dotted inner spelling.
    for one in (:(truncated(Normal(m, s), -5, 5)),
            :(truncated.(Normal(m, s), -5, 5)),
            :(truncated(Normal.(m, s), -5, 5))), names in (false, true)
        _dtc_same_program(program(one),
            program(:(truncated.(Normal.(m, s), -5, 5))), data, truncation; names)
    end
    # The data an undotted constructor reads are recorded for binding.
    @test Set(first.(_dtc_plan(program(:(Normal(m, s))), data).number_arguments)) ==
        Set([:m, :s])
    @test isempty(_dtc_plan(program(:(Normal.(m, s))), data).number_arguments)
    # Literal arguments, and a dotted wrapper around one distribution.
    for (prior, extra) in (:(Normal(0, 1)) => (;),
            :(restricted.(Normal(0, 1), 0.0, Inf)) => (;),
            :(truncated.(Normal(0, s), 0, Inf)) => (; s = 2.0))
        @test _dtc_bound(program(prior), _dtc_data(; k, extra...)).n_obs == 4
    end
end

@testset "an array argument of an undotted constructor is refused at binding" begin
    k = _dtc_groups()
    number = _dtc_data(k = k, m = 0.7, s = 2.0)
    vector = _dtc_data(k = k, m = [1.0, -2.0, 3.0], s = 2.0)
    for (prior, spelling) in (
            :(Normal(m, s)) => "Normal.(m, s)",
            :(Normal(2 * m, s)) => string(:(Normal.(2 * m, s))),
            :(truncated(Normal(m, s), -5, 5)) => "truncated.(Normal.(m, s), -5, 5)",
            :(truncated(Normal.(m, s), -5, 5)) => "truncated.(Normal.(m, s), -5, 5)",
            :(truncated.(Normal(m, s), -5, 5)) => "truncated.(Normal.(m, s), -5, 5)")
        ast = :(begin
            x[1:3] .~ $prior
            y .~ Normal.(x[k], 0.7)
        end)
        for names in (false, true)
            # Refused: one distribution takes numbers; the message names the
            # dotted constructor (`julian-model-syntax`).
            plan = _dtc_plan(ast, vector; names)
            error = _dtc_error(() -> bind_data(plan, vector))
            @test error isa ContractValidationError
            @test occursin(spelling, sprint(showerror, error))
        end
        # One plan binds a number and refuses an array, whatever values it
        # was lowered beside.
        plan = _dtc_plan(ast, number)
        @test bind_data(plan, number).n_obs == 4
        @test _dtc_error(() -> bind_data(plan, vector)) isa ContractValidationError
    end
    # The dotted constructor reads the same data per element, or shared.
    dotted = :(begin
        x[1:3] .~ Normal.(m, s)
        y .~ Normal.(x[k], 0.7)
    end)
    for data in (number, vector), names in (false, true)
        @test _dtc_bound(dotted, data; names).n_obs == 4
    end
end

@testset "an argument lowering shapes as an array is refused at lowering" begin
    data = _dtc_data(k = _dtc_groups(), s = 2.0)
    program(prior) = :(begin
        z[1:3] .~ Normal.(0, 1)
        x[1:3] .~ $prior
        y .~ Normal.(x[k], 0.7)
    end)
    for (prior, spelling) in (
            :(Normal(z, s)) => "Normal.(z, s)",
            :(Normal(2 .* z, s)) => "Normal.(2 .* z, s)",
            :(Normal([1.0, -2.0, 3.0], s)) => "Normal.(",
            :(truncated(Normal(z, s), -5, 5)) => "truncated.(Normal.(z, s), -5, 5)",
            :(truncated.(Normal(z, s), -5, 5)) => "truncated.(Normal.(z, s), -5, 5)",
            # An undotted wrapper wraps one distribution.
            :(truncated(Normal.(z, s), -5, 5)) => "truncated.(Normal.(z, s), -5, 5)")
        for names in (false, true)
            # Refused: one distribution takes numbers (`julian-model-syntax`).
            error = _dtc_error(() -> _dtc_plan(program(prior), data; names))
            @test error isa SurfaceLoweringError
            @test occursin(spelling, sprint(showerror, error))
        end
    end
    # The dotted spellings lower, and the scalar statement stays refused.
    for prior in (:(Normal.(z, s)), :(Normal.(2 .* z, s)),
            :(Normal.([1.0, -2.0, 3.0], s)))
        @test _dtc_bound(program(prior), data).n_obs == 4
    end
    # Refused: `~` on a sized declaration with a univariate family (§3).
    @test_throws SurfaceLoweringError _dtc_plan(:(begin
        z[1:3] .~ Normal.(0, 1)
        x[1:3] ~ Normal(z, s)
        y .~ Normal.(x[k], 0.7)
    end), data)
end

@testset "a module call's result is checked where the graph computes it" begin
    k, y = _dtc_groups(), _dtc_data()[:y]
    data = _dtc_data(k = k, s = 2.0)
    program(prior) = :(begin
        t ~ Normal(0, 1)
        x[1:3] .~ $prior
        y .~ Normal.(x[k], 0.7)
    end)
    a = _dtc_evaluate(program(:(Normal(_dtc_double(t), s))), data)
    density = u -> begin
        th = constrain(a.built.layout, u)
        logpdf(Normal(), th.t) + sum(logpdf.(Normal(2 * th.t, 2.0), th.x)) +
            sum(logpdf.(Normal.(th.x[k], 0.7), y)) + logjac(a.built.layout, u)
    end
    @test a.value ≈ density(a.u)
    @test a.grad ≈ _dtc_difference(density, a.u) rtol = 1e-5 atol = 1e-7
    # Refused: the call returns a vector, which one distribution does not take.
    refusal = _dtc_message() do
        bound = _dtc_bound(program(:(Normal(_dtc_three(t), s))), data)
        built = build_kernel(bound)
        query = prepare_query(built, bound, :sampler)
        Base.invokelatest(query, [0.25 * cos(i) for i in 1:built.layout.total])
    end
    @test occursin("Normal.(_dtc_three(t), s)", refusal)
end

@testset "an observed array under one distribution" begin
    y = _dtc_data()[:y]
    data = _dtc_data(m = 0.7, s = 2.0)
    program(law) = :(begin
        t ~ Normal(0, 1)
        y .~ $law
    end)
    prior(th) = logpdf(Normal(), th.t)
    _dtc_same_program(program(:(Normal(m + t, s))), program(:(Normal.(m + t, s))),
        data, th -> prior(th) + sum(logpdf.(Normal(0.7 + th.t, 2.0), y)))
    _dtc_same_program(program(:(StudentT(4, t, s))), program(:(StudentT.(4, t, s))),
        _dtc_data(s = 2.0),
        th -> prior(th) + sum(logpdf.(th.t + 2.0 * TDist(4), y)))
    truncation(th) = prior(th) +
        sum(logpdf.(truncated(Normal(0.7 + th.t, 2.0), -5, 5), y))
    for one in (:(truncated(Normal(m + t, s), -5, 5)),
            :(truncated.(Normal(m + t, s), -5, 5)),
            :(truncated(Normal.(m + t, s), -5, 5))), names in (false, true)
        _dtc_same_program(program(one),
            program(:(truncated.(Normal.(m + t, s), -5, 5))), data, truncation; names)
    end
end

@testset "undotted count and fused families are their dotted programs" begin
    counts = Dict{Symbol,Any}(:y => [1, 0, 3, 2])
    binary = Dict{Symbol,Any}(:y => [1, 0, 1, 1])
    for (statements, one, each, data) in (
            (:(lam ~ Gamma(2, 1)), :(Poisson(lam)), :(Poisson.(lam)), counts),
            (:(a ~ Normal(0, 1)), :(Poisson(exp(a))), :(Poisson.(exp.(a))), counts),
            (:(a ~ Normal(0, 1)), :(PoissonLog(a)), :(PoissonLog.(a)), counts),
            (:(p ~ Beta(2, 2)), :(Binomial(5, p)), :(Binomial.(5, p)), counts),
            (:(p ~ Beta(2, 2)), :(Bernoulli(p)), :(Bernoulli.(p)), binary),
            (:(a ~ Normal(0, 1)), :(BernoulliLogit(a)), :(BernoulliLogit.(a)), binary),
            (:(zi ~ Beta(1, 1)), :(ZeroInflatedBinomial(5, 0.5, zi)),
                :(ZeroInflatedBinomial.(5, 0.5, zi)), counts))
        program(law) = :(begin
            $statements
            y .~ $law
        end)
        a = _dtc_evaluate(program(one), data)
        b = _dtc_evaluate(program(each), data)
        @test a.value ≈ b.value rtol = 1e-13
        @test a.grad ≈ b.grad rtol = 1e-13
    end
end

@testset "numeric-result checks retain stable inverse links" begin
    for (call, link, y) in ((:(exp(a)), LogLink, [1, 0, 3]),
            (:(logistic(a)), LogitLink, [1, 0, 1]))
        family = link === LogLink ? :Poisson : :Bernoulli
        for named in (false, true)
            ast = named ? :(begin
                a ~ Normal(0, 1)
                rate = $call
                y .~ $(Expr(:call, family, :rate))
            end) : :(begin
                a ~ Normal(0, 1)
                y .~ $(Expr(:call, family, call))
            end)
            plan = _dtc_plan(ast, Dict{Symbol,Any}(:y => y))
            @test only(plan.responses).link === link
        end
    end
end

@testset "an observed array refuses an array argument" begin
    data = _dtc_data(x = [0.2, 0.4, 0.6, 0.8], s = 2.0)
    program(law) = :(begin
        t ~ Normal(0, 1)
        mu = t .+ x
        y .~ $law
    end)
    for (law, spelling) in (
            :(Normal(mu, s)) => "Normal.(mu, s)",
            :(Normal(t .+ x, s)) => "Normal.(t .+ x, s)",
            :(StudentT(4, mu, s)) => "StudentT.(4, mu, s)",
            :(truncated(Normal(mu, s), -5, 5)) => "truncated.(Normal.(mu, s), -5, 5)",
            :(truncated.(Normal(mu, s), -5, 5)) => "truncated.(Normal.(mu, s), -5, 5)",
            # An undotted wrapper wraps one distribution.
            :(truncated(Normal.(mu, s), -5, 5)) => "truncated.(Normal.(mu, s), -5, 5)")
        for names in (false, true)
            # Refused: one distribution takes numbers (`julian-model-syntax`).
            error = _dtc_constructor_error(program(law), data; names)
            @test error isa Union{SurfaceLoweringError,ContractValidationError}
            @test occursin(spelling, sprint(showerror, error))
        end
    end
    @test _dtc_bound(program(:(Normal.(mu, s))), data).n_obs == 4
    # A fused head follows the same rule.
    binary = Dict{Symbol,Any}(:y => [1, 0, 1, 1], :x => [0.2, 0.4, 0.6, 0.8])
    error = _dtc_constructor_error(program(:(BernoulliLogit(mu))), binary)
    @test error isa Union{SurfaceLoweringError,ContractValidationError}
    @test occursin("BernoulliLogit.(mu)", sprint(showerror, error))
    @test _dtc_bound(program(:(BernoulliLogit.(mu))), binary).n_obs == 4
    # A number bound as data is an argument; an array bound there later is
    # refused at that binding.
    ast = :(begin
        t ~ Normal(0, 1)
        y .~ Normal(t, s)
    end)
    number = _dtc_data(s = 2.0)
    plan = _dtc_plan(ast, number)
    @test bind_data(plan, number).n_obs == 4
    error = _dtc_error(() -> bind_data(plan, _dtc_data(s = [1.0, 2.0, 3.0, 4.0])))
    @test error isa ContractValidationError
    @test occursin("Normal.(t, s)", sprint(showerror, error))
    wrapped = :(begin
        t ~ Normal(0, 1)
        y .~ truncated(Normal.(t, s), -5, 5)
    end)
    for names in (false, true)
        plan = _dtc_plan(wrapped, number; names)
        @test bind_data(plan, number).n_obs == 4
        error = _dtc_error(() -> bind_data(plan,
            _dtc_data(s = [1.0, 2.0, 3.0, 4.0])))
        @test error isa ContractValidationError
        @test occursin("truncated.(Normal.(t, s), -5, 5)", sprint(showerror, error))
    end
end

# Laws over a whole vector, slices and joint draws read their arguments
# whole, undotted or `Ref`-shared: none of them is a scalar constructor.
@testset "laws over a whole vector keep their spellings" begin
    k = [mod1(i, 3) for i in 1:8]
    y = [0.2 * sin(i) for i in 1:8]
    mu0 = [0.2, -0.3, 0.5]
    L = [1.0 0.0 0.0; 0.2 0.8 0.0; -0.1 0.3 1.2]
    S0 = [1.0 0.2; 0.2 0.8]
    alpha = [1.2, 2.1, 0.8]
    for (ast, extra) in (
            :(begin
                eachrow(B[levels(k), 1:3]) .~ MvNormalCholesky(mu0, L)
                y .~ Normal.(B[k, 1], 0.7)
            end) => (; mu0, L),
            :(begin
                eachrow(B[levels(k), 1:2]) .~ MvNormal(zeros(2), S0)
                y .~ Normal.(B[k, 1], 0.7)
            end) => (; S0),
            :(begin
                eachrow(P[levels(k), 1:3]) .~ Dirichlet(alpha)
                y .~ Normal.(P[k, 1], 0.7)
            end) => (; alpha),
            :(begin
                b[1:3] ~ MvNormalCholesky(mu0, L)
                y .~ Normal.(b[k], 0.7)
            end) => (; mu0, L))
        data = Dict{Symbol,Any}(:y => y, :k => k, pairs(extra)...)
        for names in (false, true)
            bound = _dtc_bound(ast, data; names)
            @test bound.n_obs == 8
            @test isempty(bound.number_arguments)
        end
    end
    codes = Dict{Symbol,Any}(:y => [1, 3, 2, 1])
    shared = lower_rkppl(:(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        y .~ Categorical(w)
    end), codes; conditioned = (:y,))
    @test length(shared.responses) == 1
    @test isempty(shared.number_arguments)
end
