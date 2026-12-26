module DistributionParameterFailureTests

using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp
import ReactiveKernelsJS
using ReactiveKernels: DistributionParameterFailure, NumericalFailure, js_source, js_run
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    _checked_distribution_parameter, _checked_trial_distribution_parameter
import DifferentiationInterface as DI, Enzyme
include("../../ReactiveKernelsJAX/test/jax_python.jl")

# A trial argument and a fixed argument of the same law must be checked
# independently. Keep the arithmetic simple to isolate the two guards.
@kernel checked_pair(x::Float64, b::Float64) = begin
    alpha = _checked_trial_distribution_parameter(x, false)
    beta = _checked_distribution_parameter(b, false)
    score = alpha * beta
    return score
end

const MESSAGE = "distribution parameter must be positive"

@testset "only failed checks at a trial point can reject" begin
    @test DistributionParameterFailure <: NumericalFailure
    @test sprint(showerror, DistributionParameterFailure(MESSAGE)) == MESSAGE
    for nonnegative in (false, true)
        trial(x) = _checked_trial_distribution_parameter(x, nonnegative)
        fixed(x) = _checked_distribution_parameter(x, nonnegative)
        for x in (1, 0.1f0, nextfloat(0.0), Inf)
            @test trial(x) === fixed(x) === Float64(x)
        end
        for x in (-1, -0.5, -nextfloat(0.0))
            @test_throws DomainError trial(x)
            @test_throws DomainError fixed(x)
        end
        for x in (NaN, -Inf, 0.0, -0.0, 0)
            if nonnegative && x == 0
                @test trial(x) === fixed(x) === Float64(x)
            else
                @test_throws DistributionParameterFailure trial(x)
                @test_throws DomainError fixed(x)
            end
        end
    end
end

@testset "prepared value and Enzyme reverse recover after failure" begin
    f = prepare(checked_pair)
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    score(u) = f(u[1], 2.0)
    u = [0.25]
    g = similar(u)
    prep = DI.prepare_gradient(score, backend, u)
    evaluate(x) = DI.value_and_gradient!(score, g, prep, backend, x)
    @test evaluate(u) == (0.5, [2.0])
    for x in (NaN, -Inf, 0.0)
        @test_throws DistributionParameterFailure f(x, 2.0)
        @test_throws DistributionParameterFailure evaluate([x])
        @test_throws DomainError f(0.25, x)
        fill!(g, NaN)
        v, result = evaluate(u)
        @test result === g && v == 0.5 && g == [2.0]
    end
    @test_throws DomainError evaluate([-1.0])
end

@testset "JAX rejects only the numerical failure" begin
    source = jax_source(checked_pair; have = (:x, :b),
                        functions = (density = :score, value = :score), rejecting = (:density,))
    @test occursin("_rk_reject(", string(source))
    if rk_jax_available()
        good = rk_jax_evaluate(source, "density", (0.25, 2.0); grad = :joint)
        @test good.value == good.joint_value == 0.5 && good.grad == 2.0
        for x in (0.0, NaN, -Inf)
            @test rk_jax_evaluate(source, "density", (x, 2.0); grad = :joint).joint_value == -Inf
        end
        for (fn, args) in (("value", (0.0, 2.0)), ("density", (-1.0, 2.0)), ("density", (0.25, NaN)))
            @test_throws Regex(MESSAGE) rk_jax_evaluate(source, fn, args)
        end
    else
        @test_skip false
    end
end

@testset "JavaScript retains the exception type" begin
    source = js_source(checked_pair; have = (:x, :b), want = :score, name = :density)
    @test occursin("DistributionParameterFailure", source)
    if ReactiveKernelsJS.default_node() !== nothing
        good, trial, negative, fixed = js_run(source, :density,
            [(0.25, 2.0), (NaN, 2.0), (-1.0, 2.0), (0.25, NaN)])
        @test good.value == 0.5
        @test trial.julia_error && trial.error == "DistributionParameterFailure" && trial.message == MESSAGE
        @test negative.error == fixed.error == "DomainError"
    else
        @test_skip false
    end
end

@testset "C++ numerical failure status and exception base" begin
    @test ReactiveKernelsCpp._CPP_STATUS_MEANINGS[13] == "distribution parameter failure"
    compiler = Sys.which("c++")
    for runtime in (:portable, :exceptions)
        source = cpp_source(checked_pair; name = :checked, want = :score, runtime)
        if compiler === nothing
            @test_skip false
            continue
        end
        mktempdir() do dir
            file = joinpath(dir, "checked.cpp")
            lib = joinpath(dir, "checked." * Libdl.dlext)
            driver = runtime === :portable ? "" : raw"""
            extern "C" int call_checked(double x, double b, double *out) {
              try { *out = checked(x, b); return 0; }
              catch (const rk_cpp::numerical_failure&) { return 12; }
              catch (const std::domain_error&) { return 4; }
              catch (...) { return -1; }
            }
            """
            write(file, source, "\n", driver)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -fPIC -shared $flags $file -o $lib`)
            Libdl.dlopen(lib) do handle
                entry = Libdl.dlsym(handle, runtime === :portable ? :checked : :call_checked)
                output = Ref(NaN)
                status(x, b) = ccall(entry, Cint, (Cdouble, Cdouble, Ptr{Cdouble}), x, b, output)
                for x in (NaN, -Inf, 0.0)
                    @test status(x, 2.0) == 12
                    @test status(0.25, x) == 4
                end
                @test status(-1.0, 2.0) == 4
                @test status(0.25, 2.0) == 0 && output[] == 0.5
            end
        end
    end
end

end
