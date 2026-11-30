using Distributions
using ReactiveKernelsPPL
using Test

function _cav_prior(plan, data, a)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    u = collect(Float64, unconstrain(built.layout, (; a)))
    query = prepare_query(built, bound, :prior)
    return Base.invokelatest(query, u)
end

_cav_error(f) = try
    f()
    nothing
catch error
    error
end
_cav_error_message(error) = error === nothing ? "" : sprint(showerror, error)

module ConstructorArgumentPrivateModels
using ReactiveKernelsPPL

# These helpers are deliberately not exported or imported by the test's
# module. Each model must retain the module in which @rkppl was expanded.
_cav_private_number(t) = 2t
_cav_private_vector(t) = [t, t + 1, t + 2]

array_number() = @rkppl begin
    x[1:3] .~ Normal(_cav_private_number(s), s)
end
array_vector() = @rkppl begin
    x[1:3] .~ Normal(_cav_private_vector(s), s)
end
response_number() = @rkppl begin
    t ~ Normal(0, 1)
    y .~ Normal(_cav_private_number(t), s)
end
response_vector() = @rkppl begin
    t ~ Normal(0, 1)
    y .~ Normal(_cav_private_vector(t), s)
end
end

function _cav_private_bound(model, inputs, observations, route)
    route === :captured && return model(; inputs...) | observations
    data = merge(inputs, observations)
    plan = lower_rkppl(model.ast, route === :names ? keys(data) : data;
        mod = model.mod, conditioned = keys(observations))
    return bind_data(plan, data)
end

function _cav_density(bound, parameters)
    built = build_kernel(bound)
    u = collect(Float64, unconstrain(built.layout, parameters))
    query = prepare_query(built, bound, :posterior)
    return Base.invokelatest(query, u)
end

@testset "private module helper results reach constructor validation" begin
    @test !isdefined(@__MODULE__, :_cav_private_number)
    @test !isdefined(@__MODULE__, :_cav_private_vector)
    @test !isdefined(Main, :_cav_private_number)
    @test !isdefined(Main, :_cav_private_vector)
    inputs = (; s = 1.3)
    x, y, t = [-0.2, 0.1, 0.4], [0.1, -0.3, 0.6], 0.25
    for route in (:captured, :names, :values)
        # A data-only helper result is checked during binding/preparation.
        number_model = ConstructorArgumentPrivateModels.array_number()
        @test number_model.mod === ConstructorArgumentPrivateModels
        bound = _cav_private_bound(number_model, inputs, (;), route)
        @test _cav_density(bound, (; x)) ≈
            sum(logpdf.(Normal(2 * inputs.s, inputs.s), x))

        error = _cav_error() do
            model = ConstructorArgumentPrivateModels.array_vector()
            _cav_density(_cav_private_bound(model, inputs, (;), route), (; x))
        end
        @test error isa ContractValidationError
        @test occursin("Normal.", _cav_error_message(error))
        @test !occursin("UndefVarError", _cav_error_message(error))

        # A sampled argument reaches the same helper in the executable
        # graph, so its actual result must be checked there too.
        model = ConstructorArgumentPrivateModels.response_number()
        bound = _cav_private_bound(model, inputs, (; y), route)
        @test _cav_density(bound, (; t)) ≈
            logpdf(Normal(), t) + sum(logpdf.(Normal(2t, inputs.s), y))

        error = _cav_error() do
            model = ConstructorArgumentPrivateModels.response_vector()
            _cav_density(_cav_private_bound(model, inputs, (; y), route), (; t))
        end
        @test error isa ContractValidationError
        @test occursin("Normal.", _cav_error_message(error))
        @test !occursin("UndefVarError", _cav_error_message(error))
    end
end

@testset "ifelse constructor arguments retain whole-value selection" begin
    # Both arms are evaluated, but only the selected value is supplied to
    # Normal. An unselected array does not invalidate a numeric location.
    for (expression, flag) in ((:(ifelse(flag, m, v)), true),
            (:(ifelse(flag, v, m)), false))
        ast = :(begin a ~ Normal($expression, s) end)
        data = (; flag, m = 0.4, v = [0.2, 0.6], s = 1.3)
        for names_only in (false, true)
            plan = lower_rkppl(ast, names_only ? keys(data) : data)
            @test _cav_prior(plan, data, -0.2) ≈
                logpdf(Normal(data.m, data.s), -0.2)
            changed = merge(data, (; m = -0.7, v = [0.1, 0.3, 0.5]))
            @test _cav_prior(plan, changed, 0.1) ≈
                logpdf(Normal(changed.m, changed.s), 0.1)

            # Rebinding may change the selected result to an array. The
            # original plan must check that result at its constructor.
            selected_array = merge(data, (; flag = !flag))
            @test_throws MethodError Normal(selected_array.v, data.s)
            error = _cav_error(() -> _cav_prior(plan, selected_array, -0.2))
            @test error isa ContractValidationError
            @test occursin("Normal", _cav_error_message(error))
        end
    end
end

@testset "ifelse stays eager while a conditional expression stays lazy" begin
    data = (; flag = true, m = 0.4, v = Float64[], s = 1.3)
    @test_throws BoundsError ifelse(data.flag, data.m, data.v[1])
    eager = :(begin a ~ Normal(ifelse(flag, m, v[1]), s) end)
    error = _cav_error() do
        _cav_prior(lower_rkppl(eager, keys(data)), data, -0.2)
    end
    @test error isa Union{BoundsError,ContractValidationError}
    @test occursin("BoundsError", _cav_error_message(error))

    lazy = :(begin a ~ Normal(flag ? m : v[1], s) end)
    plan = lower_rkppl(lazy, keys(data))
    @test _cav_prior(plan, data, -0.2) ≈ logpdf(Normal(data.m, data.s), -0.2)
end
