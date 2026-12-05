module CppSemanticsTests

using ReactiveKernels, Test, Libdl

@kernel float_division(x::Float32, y::Float32) = begin
    result = x / y
end
@kernel boolean_addition(x::Bool, y::Bool) = begin
    result = x + y
end
@kernel boolean_sum(x::Vector{Bool}) = begin
    result = sum(x)
end
@kernel small_integer_sum(x::Vector{Int32}) = begin
    result = sum(x)
end
@kernel minimum_pair(x::Float64, y::Float64) = begin
    result = min(x, y)
end
@kernel maximum_pair(x::Float64, y::Float64) = begin
    result = max(x, y)
end
@kernel integer_conversion(x::Float64) = begin
    result = Int64(x)
end
@kernel integer_floor(x::Float64) = begin
    result = floor(Int64, x)
end
@kernel small_integer_ceil(x::Float64) = begin
    result = Int64(ceil(Int32, x))
end
@kernel exact_integer_floor(x::Int64) = begin
    result = floor(Int64, x)
end
@kernel single_integer_conversion(x::Float32) = begin
    result = Int64(x)
end
@kernel single_small_integer_conversion(x::Float32) = begin
    result = Int64(Int32(x))
end
@kernel boolean_conversion(x::Float64) = begin
    result = Int64(Bool(x))
end
@kernel integer_store(x::Float64, n::Int64) = begin
    result = begin
        values = zeros(Int64, n)
        values[1] = x
        sum(values)
    end
end
@kernel real_power(x::Float64, y::Float64) = begin
    result = x^y
end
@kernel real_sine(x::Float64) = begin
    result = sin(x)
end
@kernel floating_index(x::Vector{Float64}, i::Float64) = begin
    result = x[i]
end
@kernel boolean_index(x::Vector{Float64}, i::Bool) = begin
    result = x[i]
end
@kernel nonboolean_not(x::Int64) = begin
    result = !x
end
@kernel unsupported_literal(n::Int64) = begin
    result = begin
        byte = 0xff
        doubled = byte + byte
        Int64(doubled) + n
    end
end

@traceable returned_array(x::Vector{Float64}) = x
@kernel helper_alias(n::Int64) = begin
    result = begin
        fresh = zeros(n)
        alias = returned_array(fresh)
        alias[1] = 2.0
        sum(fresh)
    end
end
@kernel branch_alias(n::Int64, flag::Bool) = begin
    result = begin
        fresh = zeros(n)
        alias = flag ? fresh : fresh
        alias[1] = 3.0
        sum(fresh)
    end
end
@kernel call_order(n::Int64) = begin
    result = begin
        fresh = zeros(n)
        ignored = (begin
            fresh[1] = 2.0
            fresh[1]
        end) ^ (begin
            fresh[1] = 3.0
            fresh[1]
        end)
        fresh[1] + 0.0 * ignored
    end
end

# The extra guard bounds a broken lowering too: hoisting the first condition
# must fail a value comparison instead of hanging the test process.
@kernel repeated_condition(x::Float64) = begin
    result = begin
        value = x
        steps = 0
        while value > 1.0
            value /= 2.0
            steps += 1
            if steps > 20
                break
            end
        end
        value
    end
end

@testset "C++ source preserves scalar and local-storage semantics" begin
    @test_throws CppEmissionError cpp_source(floating_index; want = :result)
    @test_throws CppEmissionError cpp_source(boolean_index; want = :result)
    @test_throws CppEmissionError cpp_source(nonboolean_not; want = :result)
    @test_throws CppEmissionError cpp_source(unsupported_literal; want = :result)
    @test_throws CppEmissionError cpp_source(helper_alias; want = :result)
    @test_throws CppEmissionError cpp_source(branch_alias; want = :result)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        specs = ((float_division, :sem_float_division),
            (boolean_addition, :sem_boolean_addition), (boolean_sum, :sem_boolean_sum),
            (small_integer_sum, :sem_small_integer_sum),
            (minimum_pair, :sem_minimum), (maximum_pair, :sem_maximum),
            (integer_conversion, :sem_integer_conversion), (integer_store, :sem_integer_store),
            (real_power, :sem_power), (real_sine, :sem_sine),
            (call_order, :sem_call_order), (repeated_condition, :sem_repeated_condition))
        sources = [cpp_source(spec; want = :result, name) for (spec, name) in specs]
        mktempdir() do dir
            source = joinpath(dir, "semantics.cpp")
            library = joinpath(dir, "semantics." * Libdl.dlext)
            write(source, join(sources, "\n") * raw"""
            extern "C" int checked_conversion(double x, int64_t* result) {
              try { *result = sem_integer_conversion(x); return 0; }
              catch (const std::domain_error&) { return 1; }
            }
            extern "C" int checked_store(double x, int64_t* result) {
              try { *result = sem_integer_store(x, 1); return 0; }
              catch (const std::domain_error&) { return 1; }
            }
            extern "C" int checked_power(double x, double y, double* result) {
              try { *result = sem_power(x, y); return 0; }
              catch (const std::domain_error&) { return 1; }
            }
            extern "C" int checked_sine(double x, double* result) {
              try { *result = sem_sine(x); return 0; }
              catch (const std::domain_error&) { return 1; }
            }
            """)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                divide = Libdl.dlsym(handle, :sem_float_division)
                booladd = Libdl.dlsym(handle, :sem_boolean_addition)
                boolsum = Libdl.dlsym(handle, :sem_boolean_sum)
                intsum = Libdl.dlsym(handle, :sem_small_integer_sum)
                for (x, y) in ((0.1f0, 0.3f0), (floatmin(Float32), 3.0f0))
                    @test isequal(ccall(divide, Cfloat, (Cfloat, Cfloat), x, y), x / y)
                end
                @test ccall(booladd, Int64, (Bool, Bool), true, true) == 2
                for values in (Bool[], [false, true, true])
                    @test ccall(boolsum, Int64, (Ptr{Bool}, Int64), values, length(values)) == sum(values)
                end
                for values in (Int32[], Int32[typemax(Int32), 1])
                    @test ccall(intsum, Int64, (Ptr{Int32}, Int64), values, length(values)) == sum(values)
                end

                minptr = Libdl.dlsym(handle, :sem_minimum)
                maxptr = Libdl.dlsym(handle, :sem_maximum)
                for (x, y) in ((1.0, NaN), (NaN, 1.0), (0.0, -0.0), (-0.0, 0.0), (-3.0, 2.0))
                    @test isequal(ccall(minptr, Cdouble, (Cdouble, Cdouble), x, y), min(x, y))
                    @test isequal(ccall(maxptr, Cdouble, (Cdouble, Cdouble), x, y), max(x, y))
                end

                conversion = Libdl.dlsym(handle, :checked_conversion)
                store = Libdl.dlsym(handle, :checked_store)
                integer_result = Ref{Int64}(0)
                for ptr in (conversion, store)
                    for x in (2.0, -3.0)
                        @test ccall(ptr, Cint, (Cdouble, Ref{Int64}), x, integer_result) == 0
                        @test integer_result[] == Int64(x)
                    end
                    for x in (1.5, Inf, NaN, Float64(typemax(Int64)))
                        @test_throws InexactError Int64(x)
                        @test ccall(ptr, Cint, (Cdouble, Ref{Int64}), x, integer_result) == 1
                    end
                end

                power = Libdl.dlsym(handle, :checked_power)
                sine = Libdl.dlsym(handle, :checked_sine)
                scalar_result = Ref(0.0)
                @test ccall(power, Cint, (Cdouble, Cdouble, Ref{Cdouble}), -1.0, 0.5, scalar_result) == 1
                @test_throws DomainError (-1.0)^0.5
                @test ccall(power, Cint, (Cdouble, Cdouble, Ref{Cdouble}), -2.0, 3.0, scalar_result) == 0
                @test scalar_result[] == -8.0
                @test ccall(sine, Cint, (Cdouble, Ref{Cdouble}), Inf, scalar_result) == 1
                @test_throws DomainError sin(Inf)
                @test ccall(sine, Cint, (Cdouble, Ref{Cdouble}), 0.5, scalar_result) == 0
                @test scalar_result[] ≈ sin(0.5)

                order = Libdl.dlsym(handle, :sem_call_order)
                repeated = Libdl.dlsym(handle, :sem_repeated_condition)
                @test ccall(order, Cdouble, (Int64,), 1) == prepare(call_order; want = :result)(1) == 3.0
                for x in (0.5, 8.0, 4096.0)
                    @test ccall(repeated, Cdouble, (Cdouble,), x) == prepare(repeated_condition; want = :result)(x)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "C++ typed rounding preserves range checks and integer precision" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        specs = ((integer_floor, :sem_floor, "double",
                  (0.0, -0.0, 1.9, -1.9, prevfloat(2.0^63), -2.0^63,
                   prevfloat(-2.0^63), 2.0^63, Inf, -Inf, NaN)),
                 (small_integer_ceil, :sem_ceil, "double",
                  (0.0, 1.9, -1.9, 2.0^31 - 1, -2.0^31, -2.0^31 - 0.25,
                   -2.0^31 - 1, 2.0^31 - 0.25, Inf, -Inf, NaN)),
                 (exact_integer_floor, :sem_exact_floor, "int64_t",
                  (typemin(Int64), typemax(Int64), Int64(2)^53 + 1)),
                 (integer_conversion, :sem_conversion, "double",
                  (2.0^24 + 1, 2.0^53, 2.0^62 + 2.0^11, prevfloat(2.0^63), -2.0^63,
                   2.0^63, 2.0^51 + 0.5, -0.0)),
                 (single_integer_conversion, :sem_single_conversion, "float",
                  (0.0f0, -0.0f0, 1.5f0, 2.0f0^24 + 2, prevfloat(2.0f0^63), -2.0f0^63,
                   prevfloat(-2.0f0^63), 2.0f0^63, Inf32, -Inf32, NaN32)),
                 (single_small_integer_conversion, :sem_single_small_conversion, "float",
                  (0.5f0, prevfloat(2.0f0^31), 2.0f0^31, -2.0f0^31, prevfloat(-2.0f0^31))),
                 (boolean_conversion, :sem_boolean_conversion, "double",
                  (0.0, -0.0, 1.0, 0.5, 2.0, -1.0, Inf, NaN)))
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(spec; want = :result, name, runtime)
                          for (spec, name, _, _) in specs)
            # `long double` is 64, 80 or 128 bits depending on the platform, and
            # exported through LLVM it keeps the producer's x87 encoding, which
            # C compilers elsewhere read differently (snag portable-c-long-47bc0a3f).
            @test !occursin("long double", source)
            if runtime === :exceptions
                for (_, name, input, _) in specs
                    source *= "\nextern \"C\" int checked_$name($input x, int64_t* out) {\n" *
                              "  try { *out = $name(x); return 0; }\n" *
                              "  catch (const std::domain_error&) { return 7; }\n}\n"
                end
            end
            mktempdir() do dir
                file = joinpath(dir, "rounding.cpp")
                library = joinpath(dir, "rounding." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                clang = Sys.which("clang++")
                if clang !== nothing && Sys.ARCH === :x86_64
                    ir = joinpath(dir, "rounding.ll")
                    run(`$clang -std=c++17 -O2 -S -emit-llvm $flags $file -o $ir`)
                    @test !occursin("x86_fp80", read(ir, String))
                end
                handle = Libdl.dlopen(library)
                try
                    for (spec, name, input, values) in specs
                        native = prepare(spec; want = :result)
                        fn = Libdl.dlsym(handle, runtime === :portable ? name : Symbol("checked_", name))
                        call = input == "double" ?
                            (x, out) -> ccall(fn, Cint, (Cdouble, Ref{Int64}), x, out) :
                            input == "float" ?
                            (x, out) -> ccall(fn, Cint, (Cfloat, Ref{Int64}), x, out) :
                            (x, out) -> ccall(fn, Cint, (Int64, Ref{Int64}), x, out)
                        for x in values
                            expected = try
                                native(x)
                            catch err
                                @test err isa InexactError
                                nothing
                            end
                            out = Ref{Int64}(-77)
                            @test call(x, out) == (expected === nothing ? 7 : 0)
                            @test out[] == (expected === nothing ? -77 : expected)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
