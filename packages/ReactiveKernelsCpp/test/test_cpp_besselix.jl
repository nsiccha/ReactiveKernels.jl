module CppBesselixTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
import SpecialFunctions

@kernel real_order(nu::Float64, x::Float64) = begin
    result = SpecialFunctions.besselix(nu, x)
end
# An integer order from the program, as the harmonic of a periodic Gaussian
# process basis is.
@kernel integer_order(k::Int64, x::Float64) = begin
    result = SpecialFunctions.besselix(k, x)
end
@kernel unscaled(nu::Float64, x::Float64) = begin
    result = SpecialFunctions.besseli(nu, x)
end

# Orders on both sides of the switch to Debye's expansion at 25, integer and
# not; arguments on both sides of the series' limit at 30 and far above 713,
# where the unscaled function overflows.
const ORDERS = (0.0, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 24.0, 24.5, 24.999, 25.0, 26.0, 40.0, 57.3, 73.0, 100.0, 250.0)
const ARGUMENTS = (1e-3, 0.01, 0.68, 5.56, 12.0, 29.9, 30.0, 30.1, 50.0, 300.0, 713.0, 800.0, 2450.0, 1e5)
const ZERO_ARGUMENTS = ((0.0, 0.0), (1.0, 0.0), (2.5, 0.0), (30.0, 0.0))
# SpecialFunctions 2.9.2 is no reference at a NaN operand: it returns 0.0 for
# a NaN argument and crashes in openspecfun for a NaN order.
const NAN_OPERANDS = ((NaN, 1.0), (1.0, NaN), (30.0, NaN), (2.5, NaN))

# The recorded algorithm and SpecialFunctions round independently; a value
# below the normal range has no relative accuracy.
close_value(actual, expected) = isequal(actual, expected) ||
    expected < 1e-290 && abs(actual) < 1e-280 || isapprox(actual, expected; rtol = 2e-12, atol = 0)

function call_real(fn, nu::Float64, x::Float64, portable::Bool)
    portable || return Cint(0), ccall(fn, Cdouble, (Cdouble, Cdouble), nu, x)
    out = Ref(-7.0)
    ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), nu, x, out), out[]
end
function call_integer(fn, k::Int64, x::Float64, portable::Bool)
    portable || return Cint(0), ccall(fn, Cdouble, (Int64, Cdouble), k, x)
    out = Ref(-7.0)
    ccall(fn, Cint, (Int64, Cdouble, Ref{Cdouble}), k, x, out), out[]
end

@testset "Recorded scaled modified Bessel function and its C++ emission" begin
    for nu in ORDERS, x in ARGUMENTS
        @test close_value(ReactiveKernels._besselix_nonnegative(nu, x), SpecialFunctions.besselix(nu, x))
    end
    for (nu, x) in ZERO_ARGUMENTS
        @test ReactiveKernels._besselix_nonnegative(nu, x) === SpecialFunctions.besselix(nu, x)
    end
    for (nu, x) in NAN_OPERANDS
        @test isnan(ReactiveKernels._besselix_nonnegative(nu, x))
    end
    # exp(-x) I_nu(x) tends to 0 as x grows; SpecialFunctions throws there.
    @test ReactiveKernels._besselix_nonnegative(3.0, Inf) === 0.0
    @test ReactiveKernels._besselix_nonnegative(40.0, Inf) === 0.0

    # The unscaled function is refused with the name of the form that emits.
    @test_throws "`besselix(nu, x)`" cpp_source(unscaled; want = :result, name = :unscaled)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            source = cpp_source(real_order; want = :result, name = :real_order, runtime) *
                cpp_source(integer_order; want = :result, name = :integer_order, runtime)
            # No library Bessel function: the algorithm is emitted.
            @test !occursin("cyl_bessel", source)
            mktempdir() do dir
                file = joinpath(dir, "bessel.cpp"); library = joinpath(dir, "bessel." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    real = Libdl.dlsym(handle, :real_order)
                    integer = Libdl.dlsym(handle, :integer_order)
                    portable = runtime === :portable
                    for nu in ORDERS, x in ARGUMENTS
                        status, value = call_real(real, nu, x, portable)
                        @test status == 0
                        @test close_value(value, SpecialFunctions.besselix(nu, x))
                        if isinteger(nu)
                            status, by_integer = call_integer(integer, Int64(nu), x, portable)
                            @test status == 0
                            @test by_integer === value
                        end
                    end
                    for (nu, x) in ZERO_ARGUMENTS
                        @test call_real(real, nu, x, portable) == (0, SpecialFunctions.besselix(nu, x))
                    end
                    for (nu, x) in NAN_OPERANDS
                        status, value = call_real(real, nu, x, portable)
                        @test status == 0 && isnan(value)
                    end
                    if portable
                        # A negative or infinite order or argument is a math
                        # domain error (status 4), and the output is left as
                        # it was. SpecialFunctions throws at an infinite
                        # argument too.
                        for (nu, x) in ((-1.0, 2.0), (1.0, -2.0), (1.0, Inf), (40.0, Inf), (Inf, 2.0))
                            @test call_real(real, nu, x, true) == (4, -7.0)
                        end
                        @test call_integer(integer, Int64(-3), 2.0, true) == (4, -7.0)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
