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

@kernel runtime_power(base, exponent) = result = base^exponent
@kernel inverse_square(base::Int64) = result = base^-2
@kernel sum_of_squares(values::Vector{Int64}) = result = sum(values .^ 2)
@kernel dotted_powers(values::Vector{Float32}, exponents::Vector{Float64}) = begin
    powers = values .^ exponents
    result = sum(powers) + powers[1]
end
@kernel floor_of(modes, width) = begin
    rho_floor = modes[1] == 1 ? 0.0 : (4 * width / pi) * sqrt(log(100.0) / (modes[1]^2 - 1))
    return rho_floor
end

const FLOAT_POWERS = [(2.0, 0.5), (1.1, 0.1), (1.1, 2.0), (-2.0, 3.0), (-2.0, 0.5), (-Inf, 0.5),
                      (0.0, -1.0), (-0.0, -3.0), (-0.0, 0.5), (-2.0, Inf), (-2.0, NaN), (1.0, NaN)]
const POWER_CASES = (
    (Int64, Int64, [(0, 0), (0, -1), (2, -2), (2, 63), (3, 47), (typemax(Int64), 2),
                    (1, -3), (-1, -3), (-1, typemin(Int64)), (-1, typemax(Int64))]),
    (Int32, UInt64, [(3, 22), (-1, typemax(UInt64))]),
    (UInt64, Int32, [(0, 0), (3, -1), (typemax(UInt64), -3)]),
    (UInt32, Bool, [(7, false), (7, true)]),
    (Bool, Int64, [(false, 0), (false, -2), (true, -3)]),
    (Float64, Int64, [(2.0, -3), (-1.0, typemax(Int64)), (-0.0, 3)]),
    (Float32, Int64, [(1.1, 3), (2.0, -3), (-1.0, typemax(Int64))]),
    # Two floats promote, so a Float32 beside a Float64 gives a Float64.
    (Float32, Float64, FLOAT_POWERS),
    (Float64, Float32, FLOAT_POWERS),
    (Float32, Float32, FLOAT_POWERS),
    (Float64, Float64, FLOAT_POWERS))
power_type(base, exponent) = Base.promote_op(^, base, exponent)

# `ccall` takes its argument types literally, so each pair has its own method.
for (Base_, Exponent_, _) in POWER_CASES
    @eval call_power(pointer, base::$Base_, exponent::$Exponent_, output) =
        ccall(pointer, Cint, ($Base_, $Exponent_, Ref{$(power_type(Base_, Exponent_))}), base, exponent, output)
end
# `std::pow` may differ from Julia's `^` of two floats in the last bits, far
# below the rounding of a Float64 to a Float32.
same_power(x, y, exponent) = x === y
same_power(x::T, y::T, exponent::AbstractFloat) where {T<:AbstractFloat} =
    isapprox(x, y; rtol = 4eps(T), nans = true) && (isnan(y) || signbit(x) == signbit(y))
function check_power(pointer, base, exponent)
    initial = one(power_type(typeof(base), typeof(exponent)))
    output = Ref(initial)
    status = call_power(pointer, base, exponent, output)
    expected = try
        base^exponent
    catch err
        @test err isa DomainError
        nothing
    end
    @test status == (expected === nothing ? 4 : 0)
    @test same_power(output[], expected === nothing ? initial : expected, exponent)
end

@testset "C++ powers have Julia's types, overflow and domain" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        types = (modes = Vector{Int64}, width = Float64)
        for runtime in (:exceptions, :portable)
            portable = runtime === :portable
            sources = [
                portable ? cpp_entry(floor_of; types, name = :floor_of).source :
                    cpp_source(floor_of; types, name = :floor_of),
                cpp_source(inverse_square; want = :result, name = :inverse_square, runtime),
                cpp_source(sum_of_squares; want = :result, name = :sum_of_squares, runtime),
                cpp_source(dotted_powers; want = :result, name = :dotted_powers, runtime)]
            for (index, (base, exponent, _)) in enumerate(POWER_CASES)
                name = Symbol("power_", index)
                push!(sources, cpp_source(runtime_power; types = (base, exponent), want = :result, name, runtime))
                portable && continue
                input = ReactiveKernels._cpp_type(base)
                count = ReactiveKernels._cpp_type(exponent)
                result = ReactiveKernels._cpp_type(power_type(base, exponent))
                push!(sources, """
                extern "C" int checked_$name($input base, $count exponent, $result* output) {
                  try { *output = $name(base, exponent); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """)
            end
            mktempdir() do dir
                file = joinpath(dir, "powers.cpp")
                library = joinpath(dir, "powers." * Libdl.dlext)
                write(file, join(sources, "\n"))
                flags = portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O2 -fPIC -shared $flags $file -o $library`)
                Libdl.dlopen(library) do handle
                    for (index, (base, exponent, inputs)) in enumerate(POWER_CASES)
                        pointer = Libdl.dlsym(handle, Symbol(portable ? "power_" : "checked_power_", index))
                        for (value, power) in inputs
                            check_power(pointer, base(value), exponent(power))
                        end
                    end
                    inverse = Libdl.dlsym(handle, :inverse_square)
                    floorptr = Libdl.dlsym(handle, :floor_of)
                    squares = Libdl.dlsym(handle, :sum_of_squares)
                    scalar = Ref(0.0)
                    total = Ref(Int64(0))
                    dotted = Libdl.dlsym(handle, :dotted_powers)
                    values, exponents = Float32[1.1, 2, 3], [0.1, 0.5, 2.0]
                    if portable
                        @test ccall(dotted, Cint, (Ptr{Float32}, Int64, Ptr{Float64}, Int64, Ref{Float64}),
                                    values, 3, exponents, 3, scalar) == 0
                    else
                        scalar[] = ccall(dotted, Float64, (Ptr{Float32}, Int64, Ptr{Float64}, Int64),
                                         values, 3, exponents, 3)
                    end
                    @test scalar[] ≈ sum(values .^ exponents) + values[1]^exponents[1] rtol = 1e-14
                    for value in (-2, 0, 4)
                        if portable
                            @test ccall(inverse, Cint, (Int64, Ref{Float64}), value, scalar) == 0
                        else
                            scalar[] = ccall(inverse, Float64, (Int64,), value)
                        end
                        @test scalar[] == value^-2
                    end
                    for modes in (Int64[], [1], [4], [4, 2, typemax(Int64)])
                        if portable
                            @test ccall(squares, Cint, (Ptr{Int64}, Int64, Ref{Int64}), modes, length(modes), total) == 0
                        else
                            total[] = ccall(squares, Int64, (Ptr{Int64}, Int64), modes, length(modes))
                        end
                        @test total[] == sum(modes .^ 2)
                        isempty(modes) && continue
                        if portable
                            @test ccall(floorptr, Cint, (Ptr{Int64}, Int64, Float64, Ref{Float64}),
                                        modes, length(modes), 1.5, scalar) == 0
                        else
                            scalar[] = ccall(floorptr, Float64, (Ptr{Int64}, Int64, Float64), modes, length(modes), 1.5)
                        end
                        @test scalar[] ≈ (first(modes) == 1 ? 0.0 : 1.0582263963278007)
                    end
                end
            end
        end
    end
end

@kernel power_loss(x::Vector{Float64}, n::Int64, m::Int64) = result = (sum(x .^ 3) + sum(x .^ n)) * m^2

@kernel mixed_power_loss(y::Vector{Float64}, base::Float32) = result = sum(base .^ y)

@testset "static Enzyme reverse through powers" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        source = join((cpp_source(power_loss; want = :result, name = :power_loss, runtime = :portable, gradient = :x),
                       cpp_source(mixed_power_loss; want = :result, name = :mixed_power_loss, runtime = :portable, gradient = :y)), "\n")
        mktempdir() do dir
            file, ll, ell, bc = (joinpath(dir, "power_loss" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            library = joinpath(dir, "power_loss." * Libdl.dlext)
            run(`$clang -shared -fPIC $bc -o $library`)
            Libdl.dlopen(library) do handle
                fg = Libdl.dlsym(handle, :power_loss_gradient)
                native = prepare(power_loss; want = :result)
                for x in (Float64[], [0.7], [-1.5, 0.25, 2.0]), n in (-3, 0, 1, 2, 5), m in (-3, 2)
                    value, dx = Ref(NaN), fill(NaN, length(x))
                    @test ccall(fg, Cint, (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                                x, length(x), n, m, value, dx) == 0
                    @test value[] ≈ native(x, n, m)
                    # The closed form, an independent reference.
                    @test dx ≈ [(3 * v^2 + n * v^(n - 1)) * m^2 for v in x]
                end
                mixed = Libdl.dlsym(handle, :mixed_power_loss_gradient)
                for y in (Float64[], [0.5], [-1.5, 0.1, 2.0]), base in (1.1f0, 3.0f0)
                    value, dy = Ref(NaN), fill(NaN, length(y))
                    @test ccall(mixed, Cint, (Ptr{Float64}, Int64, Float32, Ref{Float64}, Ptr{Float64}),
                                y, length(y), base, value, dy) == 0
                    @test value[] ≈ sum(base .^ y) rtol = 1e-14
                    @test dy ≈ [base^v * log(Float64(base)) for v in y] rtol = 1e-14
                end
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
