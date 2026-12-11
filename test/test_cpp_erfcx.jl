module CppErfcxTests

using ReactiveKernels, Test, Libdl
import SpecialFunctions
using SpecialFunctions: erfcx

# The reported form: a function-shaped kernel, emitted with its defaults.
@kernel scaled_erfc(x::Float64) = erfcx(x)
@kernel erfcx64(x::Float64) = result = SpecialFunctions.erfcx(x)
@kernel erfcx32(x::Float32) = result = SpecialFunctions.erfcx(x)
@kernel erfcx_integer(k::Int64) = result = SpecialFunctions.erfcx(k)
# A composition whose reverse multiplies erfcx's derivative by the cotangent
# of `log`: the scaled tail of an exponentially modified normal likelihood.
@kernel log_tail(x::Float64) = result = log(SpecialFunctions.erfcx(exp(x)))

# Both sides of every branch of the vendored algorithm: the overflow cut at
# -26.7, 2 exp(x^2) below -6.1, the Chebyshev pieces in y = 4/(4+x) (y = 1
# only at |x| < 4 eps), the continued fraction above 50 and its one-term form
# above 5e7, with the infinities and NaN.
const POINTS = (-Inf, -30.0, -26.7, -26.6, -10.0, -6.1, -6.0, -1.0, -1e-3, -1e-16, -0.0, 0.0,
    5e-324, 1e-16, 4.4e-16, 1e-15, 0.3, 1.0, 3.9, 4.0, 10.0, 30.0, 49.9, 50.0, 50.1, 1e3, 5e7,
    5.1e7, 1e10, 1e300, Inf, NaN)

function call(fn, x::T, portable::Bool) where {T}
    portable || return Cint(0), (T === Float64 ? ccall(fn, Cdouble, (Cdouble,), x) :
                                 T === Float32 ? ccall(fn, Cfloat, (Cfloat,), x) :
                                 ccall(fn, Cdouble, (Int64,), x))
    if T === Float32
        out = Ref(-7f0)
        return ccall(fn, Cint, (Cfloat, Ref{Cfloat}), x, out), out[]
    end
    out = Ref(-7.0)
    T === Float64 ? (ccall(fn, Cint, (Cdouble, Ref{Cdouble}), x, out), out[]) :
        (ccall(fn, Cint, (Int64, Ref{Cdouble}), x, out), out[])
end

# The emitted function is the one SpecialFunctions calls (libopenspecfun's
# Faddeeva_erfcx_re), compiled separately: values agree to its rounding.
same(actual, expected::T) where {T} =
    isequal(actual, expected) || isapprox(actual, expected; rtol = 4eps(T), atol = 0)

# erfcx'(x) = 2x erfcx(x) - 2/sqrt(pi), with enough digits for its cancellation.
function erfcx_derivative(x::Float64)
    setprecision(BigFloat, 512) do
        b = big(x)
        Float64(2b * SpecialFunctions.erfcx(b) - 2 / sqrt(big(π)))
    end
end

@testset "C++ erfcx from the vendored Faddeeva Package" begin
    @test cpp_source(scaled_erfc) isa String
    for runtime in (:exceptions, :portable)
        source = cpp_source(erfcx64; want = :result, name = :erfcx64, runtime)
        @test occursin("rk_cpp::faddeeva::erfcx(", source)
        @test occursin("RK_CPP_THIRD_PARTY_NOTICE", source) && occursin("Massachusetts Institute of Technology", source)
        @test !occursin("FADDEEVA_RE", source)
        # The section of the vendored file, with its listed changes only.
        @test occursin(ReactiveKernels._cpp_faddeeva_erfcx(), source)
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        natives = (; erfcx64 = prepare(erfcx64; want = :result), erfcx32 = prepare(erfcx32; want = :result),
                   erfcx_integer = prepare(erfcx_integer; want = :result))
        for runtime in (:exceptions, :portable)
            source = cpp_source(erfcx64; want = :result, name = :erfcx64, runtime) *
                cpp_source(erfcx32; want = :result, name = :erfcx32, runtime) *
                cpp_source(erfcx_integer; want = :result, name = :erfcx_integer, runtime)
            mktempdir() do dir
                file = joinpath(dir, "erfcx.cpp"); library = joinpath(dir, "erfcx." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                # CRAN's warning flags (test_cpp_warnings.jl): the vendored section adds none.
                run(`$compiler -std=c++17 -O1 -Wall -pedantic -Werror -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                portable = runtime === :portable
                try
                    fn = Libdl.dlsym(handle, :erfcx64)
                    for x in POINTS
                        status, value = call(fn, x, portable)
                        @test status == 0
                        @test same(value, natives.erfcx64(x))
                        @test same(value, erfcx(x))
                    end
                    fn = Libdl.dlsym(handle, :erfcx32)
                    for x in Float32.(POINTS)
                        status, value = call(fn, x, portable)
                        @test status == 0
                        @test same(value, natives.erfcx32(x))
                    end
                    fn = Libdl.dlsym(handle, :erfcx_integer)
                    for k in (typemin(Int64), -27, -1, 0, 1, 7, 51, typemax(Int64))
                        status, value = call(fn, k, portable)
                        @test status == 0
                        @test same(value, natives.erfcx_integer(k))
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# The ordinary reverse of the emitted code, through static Enzyme. Native
# Julia differentiates `erfcx` only with Enzyme's rule for its library call,
# which registered Enzyme lacks, so the reference is the derivative's closed
# form at 512 bits.
@testset "C++ erfcx ordinary reverse" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        mktempdir() do dir
            source = joinpath(dir, "reverse.cpp")
            primal, reverse, library = source * ".ll", source * ".bc", source * "." * Libdl.dlext
            write(source, cpp_source(erfcx64; want = :result, name = :erfcx64, gradient = :x, runtime = :portable) *
                cpp_source(log_tail; want = :result, name = :log_tail, gradient = :x, runtime = :portable))
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $source -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                gradient(name, x) = begin
                    value, dx = Ref(123.0), Ref(123.0)
                    status = ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                        (Float64, Ref{Float64}, Ref{Float64}), x, value, dx)
                    status, value[], dx[]
                end
                # Where the derivative is a normal Float64. At 0 the vendored
                # function returns a constant, whose derivative the emitted
                # change restores (`_CPP_FADDEEVA_CHANGES`).
                @testset "erfcx at $x" for x in (-26.0, -20.0, -6.2, -6.0, -3.0, -1.0, -1e-16, -0.0, 0.0,
                                                 1e-16, 1e-3, 0.5, 1.0, 2.0, 3.99, 4.0, 4.01, 10.0, 30.0,
                                                 49.9, 50.0, 50.1, 1e3, 5e7, 5.1e7, 1e10)
                    status, value, dx = gradient(:erfcx64, x)
                    @test status == 0
                    @test same(value, erfcx(x))
                    @test dx ≈ erfcx_derivative(x) rtol = 1e-13 atol = 0
                end
                # A NaN operand: the value and its derivative are NaN.
                status, value, dx = gradient(:erfcx64, NaN)
                @test status == 0 && isnan(value) && isnan(dx)
                # d/dx log(erfcx(e^x)) = e^x erfcx'(e^x) / erfcx(e^x), which
                # tends to -1.
                @testset "log(erfcx(exp(x))) at $x" for x in (-2.0, 0.0, 1.0, 3.0, 20.0, 100.0, 432.12332349251784, 700.0)
                    status, value, dx = gradient(:log_tail, x)
                    # 2u and 2 / (sqrt(pi) erfcx(u)) agree to about 2x / log(2) bits.
                    expected = setprecision(BigFloat, 512 + ceil(Int, 3 * max(x, 0.0))) do
                        u = exp(big(x))
                        Float64(u * (2u - 2 / (sqrt(big(π)) * SpecialFunctions.erfcx(u))))
                    end
                    @test status == 0
                    @test value ≈ log(erfcx(exp(x))) rtol = 4eps() atol = 4eps()
                    @test dx ≈ expected rtol = 1e-13 atol = 4eps()
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
