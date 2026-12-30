module CppAuthoredErrorTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel checked_repeat(x::Float64, count::Int64) = begin
    result = begin
        if count < 0
            throw(ArgumentError("repeat count must be nonnegative"))
        end
        for i in 1:count
            x += 1
        end
        x
    end
end

@traceable fail_argument() = throw(ArgumentError("selected error"))
@traceable checked_square(x, count) = count >= 0 ? x * x : fail_argument()
@kernel helper_guard(x::Float64, count::Int64) = begin
    result = checked_square(x, count)
end
@kernel short_guard(x::Float64, count::Int64) = begin
    result = begin
        count >= 0 || throw(ArgumentError("negative count"))
        count < 0 && error("unreachable")
        x * x
    end
end
@kernel saved_exception(x::Float64, count::Int64) = begin
    result = begin
        exception = ArgumentError("negative count")
        if count < 0
            throw(exception)
        end
        x * x
    end
end
@kernel loop_error(x::Float64, count::Int64) = begin
    result = begin
        for i in 1:count
            if i == 2
                throw(ArgumentError("second iteration"))
            end
            x += 1
        end
        x
    end
end
@kernel first_error(x::Float64, count::Int64) = begin
    result = begin
        value = sqrt(x)
        if count < 0
            throw(ArgumentError("after sqrt"))
        end
        value
    end
end
@kernel generic_error(x::Float64, count::Int64) = begin
    result = count < 0 ? error("authored error") : x * x
end
@kernel domain_error(x::Float64, count::Int64) = begin
    result = count < 0 ? throw(DomainError(sqrt(x), "authored domain")) : x * x
end
@kernel dimension_error(x::Float64, count::Int64) = begin
    result = count < 0 ? throw(DimensionMismatch("authored shape")) : x * x
end
@kernel overflow_error(x::Float64, count::Int64) = begin
    result = count < 0 ? throw(OverflowError("authored overflow")) : x * x
end
@kernel assertion_error(x::Float64, count::Int64) = begin
    result = count < 0 ? throw(AssertionError("authored assertion")) : x * x
end
@kernel escaped_error(x::Float64, count::Int64) = begin
    result = count < 0 ? error("price \$5: \"λ\"\n") : x * x
end
@kernel vector_error(x::Vector{Float64}, count::Int64) = begin
    result = begin
        result = copy(x)
        if count < 0
            throw(ArgumentError("after allocation"))
        end
        result
    end
end

# `ReactiveKernels._runtime_check(valid, failure)` is `valid || throw(failure)`
# (snag `cpp-source-of-ru-4452e93d`).
const FactorizationFailure = ReactiveKernels.FactorizationFailure
@traceable function checked_log(x, failure)
    ReactiveKernels._runtime_check(x > 0, failure)
    return log(x)
end
@kernel check_argument(x::Float64, count::Int64) = begin
    result = checked_log(x, ArgumentError("x must be positive"))
end
@kernel check_factorization(x::Float64, count::Int64) = begin
    result = checked_log(x, FactorizationFailure("x must be positive"))
end
@kernel check_domain(x::Float64, count::Int64) = begin
    result = checked_log(x, DomainError(x, "x must be positive"))
end
@kernel check_overflow(x::Float64, count::Int64) = begin
    result = checked_log(x, OverflowError("x must be positive"))
end
@kernel check_generic(x::Float64, count::Int64) = begin
    result = checked_log(x, ErrorException("x must be positive"))
end
# Two checks of one value: the first that fails decides.
@traceable function check_range(x, count)
    ReactiveKernels._runtime_check(isfinite(x), FactorizationFailure("x is not finite"))
    ReactiveKernels._runtime_check((x > -1) & (count < 7), ArgumentError("out of range"))
    return nothing
end
@kernel check_order(x::Float64, count::Int64) = begin
    result = begin
        check_range(x, count)
        x * x
    end
end
# The math domain error of `sqrt` comes before the check that follows it.
@kernel check_after_sqrt(x::Float64, count::Int64) = begin
    result = begin
        value = sqrt(x)
        ReactiveKernels._runtime_check(count >= 0, OverflowError("after sqrt"))
        value
    end
end
# A check runs only where its branch and its iteration do.
@kernel check_in_loops(x::Float64, count::Int64) = begin
    result = begin
        total = x
        for i in 1:count
            for j in 1:count
                if j > i
                    ReactiveKernels._runtime_check(i * j < 12, FactorizationFailure("the product is too large"))
                end
                total += i * j
            end
        end
        total
    end
end
@kernel check_in_arm(x::Float64, count::Int64) = begin
    result = if count < 0
        -x
    else
        ReactiveKernels._runtime_check(x >= 0, ArgumentError("negative x"))
        x * x
    end
end
# A predicate known while translating: nothing, or the throw.
@kernel check_decided(x::Float64, count::Int64) = begin
    result = begin
        ReactiveKernels._runtime_check(x isa Float64, ArgumentError("never"))
        if count < 0
            ReactiveKernels._runtime_check(x isa Int64, AssertionError("always"))
        end
        x * x
    end
end
@kernel check_unsupported(x::Float64, count::Int64) = begin
    result = checked_log(x, KeyError(:x))
end

@testset "A runtime check fails as native Julia's, in both C++ runtimes" begin
    specs = (check_argument, check_factorization, check_domain, check_overflow, check_generic,
             check_order, check_after_sqrt, check_in_loops, check_in_arm, check_decided)
    natives = [prepare(spec; want=:result) for spec in specs]
    failure(err) = err isa Union{ArgumentError,DimensionMismatch} ? 1 : err isa DomainError ? 4 :
        err isa OverflowError ? 8 : err isa Union{ErrorException,AssertionError} ? 10 :
        err isa FactorizationFailure ? 11 : rethrow()
    expected(native, x, count) = try
        (0, native(x, count))
    catch err
        (failure(err), -99.0)
    end
    # NaN fails `x > 0`, so the guard negates the comparison, never reverses it.
    points = [(x, count) for x in (-1.0, 0.0, 2.0, NaN, Inf) for count in (-1, 0, 1, 3, 7)]
    reached = [Set(first(expected(native, x, count)) for (x, count) in points) for native in natives]
    @test reached == [Set((0, 1)), Set((0, 11)), Set((0, 4)), Set((0, 8)), Set((0, 10)),
                      Set((0, 1, 11)), Set((0, 4, 8)), Set((0, 11)), Set((0, 1)), Set((0, 10))]

    compiler = Sys.which("c++")
    compiler === nothing && error("C++17 compiler required for runtime-check acceptance")
    for runtime in (:portable, :exceptions)
        sources = [cpp_source(spec; want=:result, name=Symbol("check_", i), runtime)
                   for (i, spec) in enumerate(specs)]
        @test all(s -> !occursin("__RK_CPP_ERROR_RETURN__", s), sources)
        # A check that passes builds neither its message nor its exception:
        # the exception runtime allocates both, so only the throw holds them.
        if runtime === :exceptions
            @test !occursin("\"never\"", sources[10])
            @test !any(s -> occursin(r"auto \w+(?: \[\[maybe_unused\]\])? = (?:std::string|std::\w+_(?:argument|error)|rk_cpp::\w+_failure)\(", s), sources)
        end
        err = try
            cpp_source(check_unsupported; want=:result, runtime)
        catch e
            e
        end
        @test err isa ReactiveKernels.CppEmissionError && occursin("KeyError", sprint(showerror, err))
        if runtime === :exceptions
            for i in eachindex(specs)
                push!(sources, """
                extern "C" int caught_$i(double x, int64_t n, double* out) {
                  try { *out = check_$i(x, n); return 0; }
                  catch (const std::invalid_argument&) { return 1; }
                  catch (const std::domain_error&) { return 4; }
                  catch (const std::overflow_error&) { return 8; }
                  $(i in (2, 6, 8) ? "catch (const rk_cpp::factorization_failure&) { return 11; }" : "")
                  catch (const std::runtime_error&) { return 10; }
                }
                """)
            end
            push!(sources, raw"""
                #include <cstring>
                extern "C" int checked_message() {
                  try { check_2(-1.0, 0); }
                  catch (const rk_cpp::numerical_failure& error) {
                    return std::strcmp(error.what(), "x must be positive") == 0;
                  }
                  return 0;
                }
                """)
        end
        mktempdir() do directory
            source = joinpath(directory, "checks.cpp")
            library = joinpath(directory, "checks." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -Wall -Werror -O1 -fPIC -shared $flags $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                runtime === :exceptions &&
                    @test ccall(Libdl.dlsym(handle, :checked_message), Cint, ()) == 1
                for (i, native) in enumerate(natives)
                    ptr = Libdl.dlsym(handle, Symbol(runtime === :portable ? "check_" : "caught_", i))
                    @test all(points) do (x, count)
                        out = Ref(-99.0)
                        status = ccall(ptr, Cint, (Cdouble, Int64, Ref{Cdouble}), x, count, out)
                        want = expected(native, x, count)
                        status == first(want) && (isequal(out[], last(want)) || out[] ≈ last(want))
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "A portable call to a helper that always throws stays in its arm" begin
    native = prepare(helper_guard; want = :result)
    source = cpp_source(helper_guard; want = :result, name = :square_or_fail, runtime = :portable)
    Libdl.dlopen(cpp_library(source)) do handle
        entry = Libdl.dlsym(handle, :square_or_fail)
        out = Ref(-99.0)
        for (x, n) in ((2.0, typemin(Int64)), (2.0, Int64(0)), (-3.0, Int64(-1)), (-3.0, typemax(Int64)))
            before = out[]
            status = ccall(entry, Cint, (Cdouble, Int64, Ref{Cdouble}), x, n, out)
            if n < 0
                @test_throws ArgumentError native(x, n)
                @test (status, out[]) == (1, before)
            else
                @test (status, out[]) == (0, native(x, n))
            end
        end
    end
end

@testset "Authored failures preserve lazy C++ control flow" begin
    specs = (checked_repeat, helper_guard, short_guard, saved_exception,
             loop_error, first_error, generic_error, domain_error,
             dimension_error, overflow_error, assertion_error, escaped_error)
    # Negative-count rejection is authored semantics, not an emitter policy.
    natives = [prepare(spec; want=:result) for spec in specs]
    for i in (1, 2, 3, 4)
        @test_throws ArgumentError natives[i](2.0, -1)
    end
    @test_throws ArgumentError natives[5](2.0, 3)
    @test_throws DomainError natives[6](-1.0, -1)
    @test_throws ErrorException natives[7](2.0, -1)
    @test_throws DomainError natives[8](2.0, -1)

    compiler = Sys.which("c++")
    compiler === nothing && error("C++17 compiler required for authored-error acceptance")
    for runtime in (:portable, :exceptions)
        sources = [cpp_source(spec; want=:result, name=Symbol("authored_", i), runtime)
                   for (i, spec) in enumerate(specs)]
        push!(sources, cpp_source(vector_error; want=:result, name=:authored_vector, runtime))
        @test all(s -> !occursin("__RK_CPP_ERROR_RETURN__", s), sources)
        # Changing a runtime count reuses the same emitted body.
        @test sources[1] == cpp_source(checked_repeat; want=:result, name=:authored_1, runtime)
        @test occursin("for (", sources[1])
        if runtime === :portable
            @test all(s -> !occursin("throw ", s), sources)
        else
            for i in eachindex(specs)
                push!(sources, """
                extern "C" int checked_$i(double x, int64_t n, double* out) {
                  try { *out = authored_$i(x, n); return 0; }
                  catch (const std::invalid_argument&) { return 1; }
                  catch (const std::domain_error&) { return 4; }
                  catch (const std::overflow_error&) { return 8; }
                  catch (const std::runtime_error&) { return 10; }
                }
                """)
            end
            push!(sources, raw"""
                #include <cstring>
                extern "C" int checked_message() {
                  try { authored_12(2.0, -1); }
                  catch (const std::runtime_error& error) {
                    return std::strcmp(error.what(), "price $5: \042λ\042\n") == 0;
                  }
                  return 0;
                }
                """)
        end
        mktempdir() do directory
            source = joinpath(directory, "errors.cpp")
            library = joinpath(directory, "errors." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -Werror=return-type -O1 -fPIC -shared $flags $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                if runtime === :exceptions
                    @test ccall(Libdl.dlsym(handle, :checked_message), Cint, ()) == 1
                end
                for (i, native) in enumerate(natives)
                    ptr = Libdl.dlsym(handle, Symbol(runtime === :portable ? "authored_" : "checked_", i))
                    for x in (-1.0, 0.0, 2.0), count in (-1, 0, 1, 7)
                        expected = try
                            (0, native(x, count))
                        catch err
                            (err isa Union{ArgumentError,DimensionMismatch} ? 1 : err isa DomainError ? 4 :
                             err isa OverflowError ? 8 : err isa Union{ErrorException,AssertionError} ? 10 : rethrow(), -99.0)
                        end
                        out = Ref(-99.0)
                        status = ccall(ptr, Cint, (Cdouble, Int64, Ref{Cdouble}), x, count, out)
                        @test (status, out[]) == expected
                    end
                end
                if runtime === :portable
                    ptr = Libdl.dlsym(handle, :authored_vector)
                    for input in (Float64[], [1.0], [1.0, 2.0, 3.0]), count in (-1, 0, 8)
                        original = copy(input)
                        buffer = fill(-99.0, length(input))
                        length_out = Ref(Int64(-77))
                        status = ccall(ptr, Cint,
                            (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                            input, length(input), count, buffer, length(buffer), length_out)
                        @test status == (count < 0 ? 1 : 0)
                        @test buffer == (count < 0 ? fill(-99.0, length(input)) : input)
                        @test length_out[] == (count < 0 ? -77 : length(input))
                        @test input == original
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
            # A lost error exit must fail within a bound, even for INT64_MAX.
            # Keep this call outside Julia so its timeout can stop native code.
            loop_name = runtime === :portable ? "authored_5" : "checked_5"
            driver = joinpath(directory, "early_exit.cpp")
            executable = joinpath(directory, "early_exit")
            write(driver, """
                #include <cstdint>
                extern "C" int $loop_name(double, int64_t, double*);
                int main() {
                  double out = -99;
                  int status = $loop_name(2.0, INT64_MAX, &out);
                  return status == 1 && out == -99 ? 0 : 1;
                }
                """)
            run(`$compiler -std=c++17 $driver $library -Wl,-rpath,$directory -o $executable`)
            process = run(`$executable`; wait=false)
            timer = Timer(10) do _
                process_running(process) && kill(process)
            end
            try
                wait(process)
                @test success(process)
            finally
                close(timer)
            end
        end
    end
end

include("test_cpp_authored_errors_ad.jl")

end
