# Names a C++ entry cannot have: `cpp_source` refuses them, because the compiler would.
module CppNameTests

using ReactiveKernels, ReactiveKernelsCpp, SpecialFunctions, Test
using ReactiveKernels.Procedures
using ReactiveKernelsCpp.ProceduresCpp

@kernel doubled(x::Float64) = y = 2x
@kernel pair_of(x::Float64) = begin
    y = 2x
    z = 3x
end
@kernel with_boost(x::Float64) = y = digamma(x)
@kernel with_eigen(A::Matrix{Float64}) = y = rk_cholesky_lower(A)

const COMPILER = cpp_library_tools().clang !== nothing || Sys.which("c++") !== nothing

# A sample of each list: functions, their variants, variables, types, macros, keywords.
const TAKEN = [:round, :exp, :expf, :logl, :nanf32x, :f32addf64, :gamma, :index, :y0, :div, :select, :random,
    :signgam, :size_t, :int64_t, :uint_fast8_t, :va_list, :NAN, :M_PI, :INT32_MAX, :EDOM, :errno, :double,
    :concept, :restrict, :std, :main, :rk_cpp,
    # Used by the headers of macOS or of Windows only, and refused on every system.
    :time, :signal, :wait, :clock, :pthread_create, :timezone, :DOMAIN, :HUGE, :itoa, :strrev, :printf_l]
# Close to those, or taken only in other sources.
const FREE = [:rounded, :gammaf32, :LC_50, :EM, :M_step, :delta_t, :tm, :link, :clone, :raise, :times, :_round]

@testset "cpp_source refuses a name C++ or a header has" begin
    for runtime in (:exceptions, :portable), name in TAKEN
        @test_throws "cannot be called `$name`" cpp_source(doubled; name, runtime)
    end
    @test_throws "cannot be called `round`" cpp_source(doubled; name = "round")
    @test_throws "cannot be called `round`" cpp_entry(doubled; name = :round)
    @test_throws "cannot be called `round`" cpp_header(doubled; name = :round)
    @test_throws "such as `round_kernel`" cpp_source(doubled; name = :round)
    @test_throws "invalid C++ function name" cpp_source(doubled; name = "a b")
end

@testset "a name only some headers have is refused with them" begin
    for (kernel, name) in ((with_boost, :link), (with_boost, :clone), (with_eigen, :clone), (with_eigen, :raise))
        @test_throws "cannot be called `$name`" cpp_source(kernel; want = :y, name, runtime = :portable)
    end
    @test cpp_source(with_eigen; want = :y, name = :link, runtime = :portable) isa String
end

@testset "a free name compiles, a taken one does not" begin
    # The three shapes of an entry: a scalar returned, a status, a record.
    sources = ((doubled, :y, :exceptions), (doubled, :y, :portable), (pair_of, (:y, :z), :portable))
    @test all(name -> cpp_source(doubled; name) isa String, FREE)
    if COMPILER
        for (kernel, want, runtime) in sources
            exceptions = runtime === :exceptions
            joined = join(cpp_source(kernel; want, name, runtime) for name in FREE)
            @test isfile(cpp_library(joined; exceptions))
            # The names above are refused for a reason: the compiler's word on two that
            # the headers of every system have. MinGW has no `index`, for example.
            source = cpp_source(kernel; want, name = :rounded, runtime)
            for name in ("malloc", "size_t")
                @test_throws CppBuildError cpp_library(replace(source, "rounded" => name); exceptions)
            end
        end
    else
        @test_skip "C++17 compiler unavailable"
    end
end

@testset "cpp_function prints an overload, which may share a function's name" begin
    double = Procedure(:double; inputs = [:x => Float64], outputs = :x, body = Step[])
    @test occursin("v_double(", cpp_function(double))
    for name in ("double", "size_t", "M_PI", "NAN", "std")
        @test_throws "is not a name" cpp_function(double; name)
    end
    source = cpp_source(doubled; name = :rounded, runtime = :portable) * cpp_prelude() *
        cpp_function(double; name = "round") * cpp_function(double; name = "index")
    COMPILER ? (@test isfile(cpp_library(source))) : @test_skip "C++17 compiler unavailable"
end

end
