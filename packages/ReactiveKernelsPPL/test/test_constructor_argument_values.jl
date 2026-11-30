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
