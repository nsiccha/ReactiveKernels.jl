# Group A of the Julia-broadcasting census (rows 14, 15, 19 and 33).
# Authority: the user's Julia-syntax instruction and decisions 07s60xs /
# 0b3qz8z. A dot changes broadcasting, never the meaning of one scalar draw.
using DifferentiationInterface
using Distributions
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

function _ssp_bound(ast, inputs, observations = (;))
    model = RKPPLModel(ast, @__MODULE__)
    return model(; inputs...) | observations
end

function _ssp_difference(f, u; h = cbrt(eps(Float64)))
    map(eachindex(u)) do i
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2h)
    end
end

# Reference densities construct Distributions.jl objects with Julia itself;
# they do not compare one RKPPL spelling against another as the only oracle.
function _ssp_check(ast, inputs, observations, parameters, prior, likelihood)
    original = deepcopy((inputs, observations))
    bound = _ssp_bound(ast, inputs, observations)
    built = build_kernel(bound)
    u = collect(Float64, unconstrain(built.layout, parameters))
    sampler = prepare_sampler(built, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    prior_query = prepare_query(built, bound, :prior)
    likelihood_query = prepare_query(built, bound, :likelihood)
    density(v) = begin
        th = constrain(built.layout, v)
        prior(th) + likelihood(th) + logjac(built.layout, v)
    end
    for shift in (0.0, 0.09)
        v = u .+ shift
        saved = copy(v)
        th = constrain(built.layout, v)
        gradient = similar(v)
        value, _ = sampler_value_and_gradient!(sampler, gradient, v)
        @test value ≈ density(v) rtol = 1e-11 atol = 1e-11
        @test gradient ≈ _ssp_difference(density, v) rtol = 2e-5 atol = 2e-7
        @test Base.invokelatest(prior_query, v) ≈ prior(th) rtol = 1e-11 atol = 1e-11
        @test Base.invokelatest(likelihood_query, v) ≈ likelihood(th) rtol = 1e-11 atol = 1e-11
        @test v == saved
    end
    @test (inputs, observations) == original
    return (; bound, built, u)
end

_ssp_error(f) = try
    f()
    nothing
catch error
    error
end
_ssp_error_message(error) = error === nothing ? "" : sprint(showerror, error)

# A computed value may acquire its type only at binding or preparation.
# Reach evaluation so a silently accepted array cannot pass a lowering test.
function _ssp_constructor_error(ast, inputs, observations = (;))
    return _ssp_error() do
        bound = _ssp_bound(ast, inputs, observations)
        built = build_kernel(bound)
        query = prepare_query(built, bound, :sampler)
        Base.invokelatest(query, zeros(built.layout.total))
    end
end

@testset "one scalar parameter keeps all scalar sampling spellings" begin
    # Census C01:C04, row 14. Both broadcasts over numbers have scalar output.
    inputs = (; m = 0.7, s = 1.3)
    law = Normal.(inputs.m, inputs.s)
    @test law isa Normal
    prior(th) = logpdf(law, th.a)
    for statement in (:(a ~ Normal(m, s)), :(a ~ Normal.(m, s)),
            :(a .~ Normal(m, s)), :(a .~ Normal.(m, s)))
        fx = _ssp_check(Expr(:block, statement), inputs, (;), (; a = -0.2),
            prior, th -> 0.0)
        @test fx.built.layout.total == 1
        @test constrain(fx.built.layout, fx.u).a isa Number
    end
end

@testset "a dotted scalar constructor reads a Ref argument's value" begin
    inputs = (; m = 0.7, s = 1.3)
    law = Normal.(Ref(inputs.m), Ref(inputs.s))
    @test law isa Normal
    for statement in (:(a ~ Normal.(Ref(m), Ref(s))),
            :(a .~ Normal.(Ref(m), Ref(s))),
            :(a ~ truncated(Normal.(Ref(m), Ref(s)), -2, 2)))
        expected = statement.args[3].args[1] === :truncated ?
            truncated(law, -2, 2) : law
        _ssp_check(Expr(:block, statement), inputs, (;), (; a = 0.3),
            th -> logpdf(expected, th.a), th -> 0.0)
    end
    # The early cell API must receive the dotted expression, so it sees
    # which arguments Julia broadcasts before applying the shared check.
    dotted = :(Normal.(Ref(m), 1))
    checked = ReactiveKernelsPPL._one_distribution_call(
        "Ref scalar regression", dotted, dotted, nothing; named = false)
    evaluate = Core.eval(@__MODULE__, Expr(:->, :m, checked))
    @test logpdf(Base.invokelatest(evaluate, 0.7), 0.3) ≈ logpdf(Normal(0.7), 0.3)
    @test_throws ContractValidationError Base.invokelatest(evaluate, [0.2, 0.3])
    undotted = :(Normal(Ref(m), 1))
    checked = ReactiveKernelsPPL._one_distribution_call(
        "Ref scalar regression", undotted, undotted, nothing; named = false)
    evaluate = Core.eval(@__MODULE__, Expr(:->, :m, checked))
    @test_throws MethodError Normal(Ref(0.7), 1)
    @test_throws ContractValidationError Base.invokelatest(evaluate, 0.7)
end

@testset "a dotted scalar wrapper reads a Ref distribution's value" begin
    inputs = (; m = 0.7, s = 1.3)
    law = truncated.(Ref(Normal(inputs.m, inputs.s)), -2, 2)
    nested = truncated.(Ref(truncated(Normal(inputs.m, inputs.s), -3, 3)), -2, 2)
    @test law isa Distributions.UnivariateDistribution
    @test nested isa Distributions.UnivariateDistribution
    for tilde in (:~, Symbol(".~"))
        rhs, expected = :(truncated.(Ref(Normal(m, s)), -2, 2)), law
        statement = Expr(:call, tilde, :a, rhs)
        fx = _ssp_check(Expr(:block, statement), inputs, (;), (; a = 0.3),
            th -> logpdf(expected, th.a), th -> 0.0)
        @test fx.built.layout.total == 1
    end
    # The shared expression-only API preserves nested law values too.
    # Full nested-truncation prior lowering remains a separate grammar gap.
    rhs = :(truncated.(Ref(truncated(Normal(m, s), -3, 3)), -2, 2))
    checked = ReactiveKernelsPPL._one_distribution_call(
        "nested Ref wrapper", rhs, rhs, nothing; named = false)
    evaluate = Core.eval(@__MODULE__, Expr(:->, Expr(:tuple, :m, :s), checked))
    @test logpdf(Base.invokelatest(evaluate, inputs.m, inputs.s), 0.3) ≈
        logpdf(nested, 0.3)
    error = _ssp_constructor_error(Expr(:block, Expr(:call, :~, :a, rhs)), inputs)
    @test error isa SurfaceLoweringError
    @test occursin("nested truncations", _ssp_error_message(error))
    @test_throws MethodError truncated(Ref(Normal(inputs.m, inputs.s)), -2, 2)
    error = _ssp_constructor_error(quote
        a ~ truncated(Ref(Normal(m, s)), -2, 2)
    end, inputs)
    @test error isa Union{SurfaceLoweringError,ContractValidationError}
end

@testset "one observed number keeps all scalar sampling spellings" begin
    # Census B11:B11d, row 14: a scalar datum is one observation for each form.
    inputs, observations = (; m = 0.7, s = 1.3), (; y = -0.4)
    prior(th) = logpdf(Normal(), th.t)
    likelihood(th) = logpdf(Normal.(inputs.m + th.t, inputs.s), observations.y)
    for statement in (:(y ~ Normal(m + t, s)), :(y ~ Normal.(m + t, s)),
            :(y .~ Normal(m + t, s)), :(y .~ Normal.(m + t, s)))
        ast = Expr(:block, :(t ~ Normal(0, 1)), statement)
        fx = _ssp_check(ast, inputs, observations, (; t = 0.2), prior, likelihood)
        @test fx.built.layout.total == 1
    end
end

@testset "names-only scalar declarations retain their scalar role" begin
    inputs = (; m = 0.7, s = 1.3)
    for statement in (:(a ~ Normal(m, s)), :(a ~ Normal.(m, s)),
            :(a .~ Normal(m, s)), :(a .~ Normal.(m, s)))
        plan = lower_rkppl(Expr(:block, statement), keys(inputs); mod = @__MODULE__)
        bound = bind_data(plan, inputs)
        built = build_kernel(bound)
        @test built.layout.total == 1
        u = unconstrain(built.layout, (; a = -0.2))
        @test Base.invokelatest(prepare_query(built, bound, :prior), u) ≈
            logpdf(Normal(inputs.m, inputs.s), -0.2)
    end
    data = merge(inputs, (; y = -0.4))
    for statement in (:(y ~ Normal(m + t, s)), :(y ~ Normal.(m + t, s)),
            :(y .~ Normal(m + t, s)), :(y .~ Normal.(m + t, s)))
        ast = Expr(:block, :(t ~ Normal(0, 1)), statement)
        plan = lower_rkppl(ast, keys(data); conditioned = (:y,), mod = @__MODULE__)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        @test built.layout.total == 1
        u = unconstrain(built.layout, (; t = 0.2))
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
            logpdf(Normal(inputs.m + 0.2, inputs.s), data.y)
    end
end

@testset "a scalar observation broadcasts over an array of laws" begin
    # The scalar target does not make Normal.(mvec, s) one distribution.
    # Julia broadcasts that observation against each constructed law.
    inputs, observations = (; mvec = [-0.7, 0.1, 0.8], s = 1.3), (; y = -0.4)
    ast = :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(mvec .+ t, s)
    end)
    prior(th) = logpdf(Normal(), th.t)
    likelihood(th) = sum(logpdf.(Normal.(inputs.mvec .+ th.t, inputs.s),
        observations.y))
    fx = _ssp_check(ast, inputs, observations, (; t = 0.2), prior, likelihood)
    @test fx.built.layout.total == 1
end

@testset "scalar responses retain the response-family grammar" begin
    poisson = :(begin
        t ~ Normal(0, 1)
        y .~ Poisson.(exp(t))
    end)
    prior(th) = logpdf(Normal(), th.t)
    _ssp_check(poisson, (;), (; y = 2), (; t = 0.2), prior,
        th -> logpdf(Poisson(exp(th.t)), 2))
    censoring = :(begin
        t ~ Normal(0, 1)
        y .~ censored.(Normal.(t, s), lo, hi)
    end)
    inputs = (; s = 1.3, lo = 0.0, hi = 2.0)
    _ssp_check(censoring, inputs, (; y = 0.0), (; t = 0.2), prior,
        th -> logpdf(censored(Normal(th.t, inputs.s), inputs.lo, inputs.hi), 0.0))
end

@testset "an explicitly omitted response can later bind an array" begin
    ast = :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(t, 1)
    end)
    plan = lower_rkppl(ast, (); conditioned = (:y,), mod = @__MODULE__)
    y = [0.1, 0.2]
    bound = bind_data(plan, (; y))
    built = build_kernel(bound)
    @test built.layout.total == 1
    u = unconstrain(built.layout, (; t = 0.3))
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        sum(logpdf.(Normal(0.3, 1), y))
end

@testset "scalar wrapper keyword bounds follow Julia" begin
    inputs = (; m = 0.2, s = 1.3, lo = 0.0)
    ast = :(begin
        a ~ truncated(Normal(m, s); lower = lo, upper = nothing)
    end)
    law = truncated(Normal(inputs.m, inputs.s); lower = inputs.lo, upper = nothing)
    _ssp_check(ast, inputs, (;), (; a = 0.7), th -> logpdf(law, th.a), th -> 0.0)
    for (wrapper, y) in ((:truncated, [0.2, 0.8]), (:censored, [0.0, 0.8]))
        statement = :(y .~ $wrapper(Normal(t, s); lower = lo, upper = nothing))
        source = Expr(:block, :(t ~ Normal(0, 1)), statement)
        construct = wrapper === :truncated ? truncated : censored
        _ssp_check(source, (; s = inputs.s, lo = inputs.lo), (; y), (; t = 0.2),
            th -> logpdf(Normal(), th.t),
            th -> sum(logpdf.(construct(Normal(th.t, inputs.s);
                lower = inputs.lo, upper = nothing), y)))
    end
end

@testset "keyword bound results may switch between a number and nothing" begin
    ast = :(begin
        a ~ truncated(Normal(0, 1); lower = flag ? lo : nothing, upper = nothing)
    end)
    plan = lower_rkppl(ast, (; flag = true, lo = 0.2); mod = @__MODULE__)
    for flag in (true, false, true)
        bound = bind_data(plan, (; flag, lo = 0.2))
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; a = 0.7))
        expected = logpdf(truncated(Normal(); lower = flag ? 0.2 : nothing), 0.7)
        @test Base.invokelatest(prepare_query(built, bound, :prior), u) ≈ expected
    end
end

@testset "one wrapper's keyword bound is not an array" begin
    source = :(begin
        a ~ truncated(Normal(0, 1); lower = lo)
    end)
    plan = lower_rkppl(source, (; lo = 0.0); mod = @__MODULE__)
    @test bind_data(plan, (; lo = 0.1)) isa StructuralPlan
    error = _ssp_error(() -> bind_data(plan, (; lo = [0.0, 0.2])))
    @test error isa ContractValidationError
    @test occursin("truncated.", _ssp_error_message(error))
    for wrapper in (:truncated, :censored)
        ast = Expr(:block, :(t ~ Normal(0, 1)),
            :(y .~ $wrapper(Normal(t, 1); lower = lo)))
        error = _ssp_constructor_error(ast, (; lo = [0.0, 0.2]), (; y = [0.4, 0.7]))
        @test error isa ContractValidationError
        @test occursin(string(wrapper, "."), _ssp_error_message(error))
    end
    # Julia broadcasts positional bounds; keyword arguments themselves
    # would be shared even in a dotted call.
    lo = [0.0, 0.2]
    replacement = :(begin
        x[1:2] .~ truncated.(Normal.(0, 1), lo, Inf)
    end)
    _ssp_check(replacement, (; lo), (;), (; x = [0.4, 0.7]),
        th -> sum(logpdf.(truncated.(Normal(), lo, Inf), th.x)), th -> 0.0)
end

_ssp_keyword_metadata(; tag) = tag

@testset "expression-only wrapper checks preserve keyword semantics" begin
    for wrapper in (:truncated, :censored)
        call = :($wrapper(Normal(0, 1); lower = lo, upper = nothing))
        checked = ReactiveKernelsPPL._one_distribution_call(
            "keyword-bound regression", call, call, nothing; named = false)
        evaluate = Core.eval(@__MODULE__, Expr(:->, :lo, checked))
        construct = wrapper === :truncated ? truncated : censored
        for lo in (0.2, nothing, 0.1)
            got = Base.invokelatest(evaluate, lo)
            expected = construct(Normal(); lower = lo, upper = nothing)
            @test logpdf(got, 0.7) ≈ logpdf(expected, 0.7)
            lo === nothing && @test got isa Normal
        end
        error = _ssp_error(() -> Base.invokelatest(evaluate, [0.0, 0.1]))
        @test error isa ContractValidationError
        @test occursin(string(wrapper, "."), _ssp_error_message(error))
    end
    call = :(_ssp_keyword_metadata(; tag = "metadata"))
    checked = ReactiveKernelsPPL._one_distribution_call(
        "keyword metadata regression", call, call, nothing; named = false)
    @test Core.eval(@__MODULE__, checked) == "metadata"
end

@testset "one scalar definition keeps all scalar sampling spellings" begin
    # Census D01:D04, row 14: the extra density contributes once and creates
    # no extra coordinate, regardless of the two dots.
    inputs = (; m = 0.7, s = 1.3)
    prior(th) = logpdf(Normal(), th.a) + logpdf(Normal(), th.b) +
        logpdf(Normal.(inputs.m, inputs.s), th.a + th.b)
    for statement in (:(total ~ Normal(m, s)), :(total ~ Normal.(m, s)),
            :(total .~ Normal(m, s)), :(total .~ Normal.(m, s)))
        ast = Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 1)),
            :(total = a + b), statement)
        fx = _ssp_check(ast, inputs, (;), (; a = 0.3, b = -0.1), prior, th -> 0.0)
        @test fx.built.layout.total == 2
    end
end

@testset "a dotted definition factor keeps scalar and array argument bindings" begin
    # Census D04 retains Julia broadcasting when a names-only plan is rebound.
    # Conditioning the definition exposes its pointwise density as well as
    # checking its value and ordinary reverse derivative. The preceding D04
    # case checks its unconditioned prior role.
    ast = :(begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        total = a + b
        total .~ Normal.(m, s)
    end)
    plan = lower_rkppl(ast, (:m, :s); conditioned = (:total,), mod = @__MODULE__)
    for m in (0.7, [-0.7, 0.1, 0.8], -0.2)
        data = (; m, s = 1.3)
        saved = deepcopy(data)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        @test built.layout.total == 2
        u = collect(Float64, unconstrain(built.layout, (; a = 0.3, b = -0.1)))
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        prior = prepare_query(built, bound, :prior)
        likelihood = prepare_query(built, bound, :likelihood)
        pointwise = prepare_query(built, bound, :pointwise)
        points(th) = logpdf.(Normal.(data.m, data.s), th.a + th.b)
        factor(th) = m isa Number ? points(th) : sum(points(th))
        parameter_prior(th) = logpdf(Normal(), th.a) + logpdf(Normal(), th.b)
        density(v) = begin
            th = constrain(built.layout, v)
            parameter_prior(th) + factor(th) + logjac(built.layout, v)
        end
        for shift in (0.0, 0.09)
            v = u .+ shift
            original = copy(v)
            th = constrain(built.layout, v)
            gradient = similar(v)
            value, _ = sampler_value_and_gradient!(sampler, gradient, v)
            @test value ≈ density(v) rtol = 1e-11 atol = 1e-11
            @test gradient ≈ _ssp_difference(density, v) rtol = 2e-5 atol = 2e-7
            @test Base.invokelatest(prior, v) ≈ parameter_prior(th)
            @test Base.invokelatest(likelihood, v) ≈ factor(th)
            got, expected = Base.invokelatest(pointwise, v).total, points(th)
            @test got ≈ expected
            @test m isa Number ? got isa Number : size(got) == size(m)
            @test v == original
        end
        @test data == saved
    end
end

@testset "a dotted scalar constructor may be wrapped undotted" begin
    # Census A19/B09d, row 19. This is an ordinary truncated distribution,
    # not an array of distributions just because Normal has a dot.
    inputs = (; m = 0.2, s = 1.4)
    law = truncated(Normal.(inputs.m, inputs.s), 0, Inf)
    ast = :(begin
        a ~ truncated(Normal.(m, s), 0, Inf)
    end)
    fx = _ssp_check(ast, inputs, (;), (; a = 0.6),
        th -> logpdf(law, th.a), th -> 0.0)
    @test fx.built.layout.total == 1
    ast = :(begin
        t ~ Normal(0, 1)
        y .~ truncated(Normal.(m + t, s), 0, Inf)
    end)
    for y in (Float64[], [0.3], [0.2, 0.7, 1.1, 0.5])
        _ssp_check(ast, inputs, (; y), (; t = 0.2),
            th -> logpdf(Normal(), th.t),
            th -> sum(logpdf.(truncated(Normal.(inputs.m + th.t, inputs.s),
                0, Inf), y); init = 0.0))
    end
end

@testset "Ref explicitly shares a scalar distribution under dotted tilde" begin
    # Census R02/R03, row 33. Ref wraps the distribution object, not each of
    # its numeric arguments. Keep the array's extent a runtime input.
    for n in (0, 1, 7)
        inputs = (; n, m = 0.3, s = 1.2)
        ast = :(begin
            t ~ Normal(0, 1)
            x[1:n] .~ Ref(Normal(m + t, s))
        end)
        x = [0.2 * cos(i) for i in 1:n]
        fx = _ssp_check(ast, inputs, (;), (; t = 0.1, x),
            th -> logpdf(Normal(), th.t) +
                sum(logpdf.(Ref(Normal(inputs.m + th.t, inputs.s)), th.x); init = 0.0),
            th -> 0.0)
        @test size(constrain(fx.built.layout, fx.u).x) == (n,)
        y = [0.1 * sin(i) for i in 1:n]
        ast = :(begin
            t ~ Normal(0, 1)
            y .~ Ref(Normal(m + t, s))
        end)
        _ssp_check(ast, (; m = inputs.m, s = inputs.s), (; y), (; t = -0.2),
            th -> logpdf(Normal(), th.t),
            th -> sum(logpdf.(Ref(Normal(inputs.m + th.t, inputs.s)), y); init = 0.0))
    end
end

@testset "an undotted scalar law cannot turn an array into scalar priors" begin
    # Census A13, row 15. The valid replacement allocates a declared array
    # explicitly, rather than reading one vector mean as several scalar means.
    for n in (1, 3)
        @test_throws MethodError Normal(zeros(n), 1)
        error = _ssp_constructor_error(:(begin
            z ~ Normal(zeros(n), 1)
        end), (; n))
        @test error isa Union{SurfaceLoweringError,ContractValidationError}
        @test occursin("Normal.", _ssp_error_message(error))
        ast = :(begin
            z[1:n] .~ Normal.(0, 1)
        end)
        fx = _ssp_check(ast, (; n), (;), (; z = zeros(n)),
            th -> sum(logpdf.(Normal(), th.z); init = 0.0), th -> 0.0)
        @test size(constrain(fx.built.layout, fx.u).z) == (n,)
    end
end

@testset "numeric constructor arguments are checked again at binding" begin
    observations = (; y = [0.1, -0.2, 0.4])
    for (ast, conditioned) in (
            (:(begin a ~ Normal(m, s) end), ()),
            (:(begin a ~ Normal.(m, s) end), ()),
            (:(begin a .~ Normal(m, s) end), ()),
            (:(begin a .~ Normal.(m, s) end), ()),
            (:(begin x[1:3] .~ Ref(Normal(m, s)) end), ()),
            (:(begin t ~ Normal(0, 1); y .~ Ref(Normal(m + t, s)) end), (:y,)))
        data = Dict{Symbol,Any}(:m => 0.3, :s => 1.2)
        isempty(conditioned) || merge!(data, pairs(observations))
        changed = copy(data)
        # Check a direct constructor argument at binding. In the final
        # model m is only an operand of m+t; that complete expression has
        # its own execution-time Julia semantics and result check.
        changed[isempty(conditioned) ? :m : :s] = [0.3, 0.2, -0.1]
        for names in (false, true)
            plan = lower_rkppl(ast, names ? keys(data) : data; conditioned)
            @test bind_data(plan, data) isa StructuralPlan
            error = _ssp_error(() -> bind_data(plan, changed))
            @test error isa ContractValidationError
            @test occursin("Normal", _ssp_error_message(error))
        end
    end
end

@testset "the argument result decides whether a scalar law takes it" begin
    # A constructor takes the result of its argument expression. Requiring
    # every array operand to be a number rejects Julia-valid expressions.
    base = (; v = [0.2, 0.6], m = 0.4, s = 1.3, flag = true)
    y = [0.1, -0.2, 0.4]
    for (expression, location) in (
            :(sum(v)) => sum(base.v),
            :(v[1]) => first(base.v),
            :(v == v) => (base.v == base.v),
            :(ifelse(flag, m, v)) => ifelse(base.flag, base.m, base.v))
        ast = :(begin
            t ~ Normal(0, 1)
            location = $expression
            y .~ Normal(location + t, s)
        end)
        _ssp_check(ast, base, (; y), (; t = 0.2),
            th -> logpdf(Normal(), th.t),
            th -> sum(logpdf.(Normal(location + th.t, base.s), y)))
    end
    # The unused indexed arm must remain lazy, including during preparation.
    ast = :(begin
        t ~ Normal(0, 1)
        location = flag ? m : v[1]
        y .~ Normal(location + t, s)
    end)
    _ssp_check(ast, merge(base, (; v = Float64[])), (; y), (; t = 0.2),
        th -> logpdf(Normal(), th.t),
        th -> sum(logpdf.(Normal(base.m + th.t, base.s), y)))

    # A scalar index or a reduction is not proof of a numeric result: the
    # element type can itself be an array. Julia rejects that constructor.
    nested = [[0.2, 0.6], [0.3, -0.1]]
    for (expression, location) in (:(v[1]) => nested[1], :(sum(v)) => sum(nested))
        @test_throws MethodError Normal(location, 1.3)
        ast = :(begin
            x[1:2] .~ Normal($expression, s)
        end)
        error = _ssp_constructor_error(ast, (; v = nested, s = 1.3))
        @test error isa Union{SurfaceLoweringError,ContractValidationError}
        @test occursin("Normal.", _ssp_error_message(error))
    end
end
