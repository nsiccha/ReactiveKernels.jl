module CppAuthoredErrorTests

using ReactiveKernels, Test, Libdl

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
