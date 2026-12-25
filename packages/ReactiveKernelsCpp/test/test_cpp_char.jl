module CppCharTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

@kernel char_flip(values, direction) = begin
    result = if direction == 'U'
        -values
    else
        values
    end
    return result
end
@kernel char_caller(values::Vector{Float64}) = begin
    flipped = char_flip(values, 'L')
    return sum(flipped)
end
@traceable function checked_direction(value, count, direction)
    direction in ('L', 'U') || throw(ArgumentError(
        "direction $(repr(direction)), count $(repr(count)), bits $(repr(unsigned(count))), separator $(repr('\n'))"))
    direction != 'L' ? -value : value
end
@kernel char_guard(value::Float64, count::Int64) = begin
    direction = count < 0 ? 'λ' : (count == 0 ? 'L' : 'U')
    result = checked_direction(value, count, direction)
end

@testset "C++ character arguments and diagnostic repr" begin
    caller = prepare(char_caller)
    guard = prepare(char_guard; want=:result)
    @test caller([1.0, 2.0]) == 3.0
    for runtime in (:exceptions, :portable)
        portable = runtime === :portable
        sources = [cpp_source(char_caller; name=:char_caller, runtime),
                   cpp_source(char_guard; want=:result, name=:char_guard, runtime)]
        if !portable
            push!(sources, raw"""
            #include <cstring>
            extern "C" int check_guard(double value, int64_t count, double* output, const char* expected) {
              try { *output = char_guard(value, count); return 0; }
              catch (const std::invalid_argument& error) {
                return std::strcmp(error.what(), expected) == 0 ? 1 : -1;
              }
            }
            """)
        end
        mktempdir() do directory
            source = joinpath(directory, "char.cpp")
            library = joinpath(directory, "char." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = portable ? ["-fno-exceptions"] : String[]
            run(`c++ -std=c++17 -Werror=return-type -O1 -fPIC -shared $flags $source -o $library`)
            Libdl.dlopen(library) do handle
                call_flip = Libdl.dlsym(handle, :char_caller)
                for values in (Float64[], [1.0, 2.0], [-3.0, 2.5, 4.0])
                    if portable
                        output = Ref(-99.0)
                        @test ccall(call_flip, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                    values, length(values), output) == 0
                        @test output[] == caller(values)
                    else
                        @test ccall(call_flip, Cdouble, (Ptr{Cdouble}, Int64),
                                    values, length(values)) == caller(values)
                    end
                end
                check = Libdl.dlsym(handle, portable ? :char_guard : :check_guard)
                for count in (0, 1, -1, typemin(Int64))
                    expected, message = try
                        (guard(2.0, count), "")
                    catch err
                        err isa ArgumentError || rethrow()
                        (-99.0, err.msg)
                    end
                    output = Ref(-99.0)
                    status = portable ?
                        ccall(check, Cint, (Cdouble, Int64, Ref{Cdouble}), 2.0, count, output) :
                        ccall(check, Cint, (Cdouble, Int64, Ref{Cdouble}, Cstring), 2.0, count, output, message)
                    @test (status, output[]) == (count < 0 ? 1 : 0, expected)
                end
            end
        end
    end
end

end