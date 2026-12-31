module CppNanConstantTests
# `===` compares the sign and the payload of a NaN, so a NaN constant in a kernel's code keeps
# both in C++. The bits of every input, constant and result are known here: no arithmetic makes one.
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source
using ReactiveKernelsCpp.ProceduresCpp: ProceduresCpp, CppTarget, cpp_prelude

const NUMBERS = (Float64, Float32)
# `NaN`, another sign, another payload, and both.
bits_of(::Type{Float64}) = (0x7ff8000000000000, 0xfff8000000000000, 0x7ff8000000001234, 0xfff8000000001234)
bits_of(::Type{Float32}) = (0x7fc00000, 0xffc00000, 0x7fc01234, 0xffc01234)

for F in NUMBERS
    a, b, c, d = reinterpret.(F, bits_of(F))
    @eval @kernel $(Symbol(:constant_, F))(k::Int64, x::$F) = begin
        y = k == 1 ? $a : k == 2 ? $b : k == 3 ? $c : k == 4 ? $d : x
    end
    # Which of the constants `x` is.
    @eval @kernel $(Symbol(:matches_, F))(x::$F) = begin
        y = (x === $a) * 1.0 + (x === $b) * 2.0 + (x === $c) * 4.0 + (x === $d) * 8.0
    end
end

hex(v) = "0x" * string(v; base = 16)
c_type(::Type{Float64}) = ("double", "uint64_t")
c_type(::Type{Float32}) = ("float", "uint32_t")

# Prints the bits of each constant and of an input handed through, then what each input matches.
function program(runtime)
    lines = String[]
    portable = runtime === :portable
    call(result, name, arguments) = portable ? "{ $result out{}; status |= $name($arguments, &out); show(out); }" :
        "show($name($arguments));"
    for F in NUMBERS
        number, unsigned = c_type(F)
        given(bits) = "of_bits<$number>($unsigned($(hex(bits))))"
        append!(lines, [call(number, "constant_$F", "$k, $(given(last(bits_of(F))))") for k in 1:5])
        append!(lines, [call("double", "matches_$F", given(bits)) for bits in (bits_of(F)..., reinterpret(Unsigned, one(F)))])
    end
    sources = [cpp_source(getglobal(@__MODULE__, Symbol(name, F)); want = :y, name = Symbol(name, F), runtime)
               for F in NUMBERS for name in (:constant_, :matches_)]
    main_program(join(sources, "\n"), lines)
end

main_program(definitions, lines) = """
    $definitions
    #include <cstdint>
    #include <cstdio>
    #include <cstring>
    template<class T, class U> T of_bits(U bits) { T value; std::memcpy(&value, &bits, sizeof(T)); return value; }
    void show(double value) { uint64_t bits; std::memcpy(&bits, &value, 8); std::printf("%llx\\n", static_cast<unsigned long long>(bits)); }
    void show(float value) { uint32_t bits; std::memcpy(&bits, &value, 4); std::printf("%llx\\n", static_cast<unsigned long long>(bits)); }
    int main() {
      int status = 0;
      $(join(lines, "\n  "))
      return status;
    }
    """

# The printer of procedures has its own literals. No kernel's source is here: what they
# call comes from the prelude, which may stand there twice.
procedure_program() = main_program(
    join((ReactiveKernelsCpp._cpp_portable_runtime(), ReactiveKernelsCpp._cpp_portable_matrix_runtime(),
          ReactiveKernelsCpp._cpp_cube_runtime(true), cpp_prelude(), cpp_prelude()), "\n"),
    ["show($(ProceduresCpp.literal(CppTarget(Symbol[], Set{String}(), 0), reinterpret(F, bits))));"
     for F in NUMBERS for bits in bits_of(F)])

function expected()
    results = String[]
    show(v) = push!(results, string(reinterpret(Unsigned, v); base = 16))
    for F in NUMBERS
        known = bits_of(F)
        foreach(bits -> show(reinterpret(F, bits)), (known..., last(known)))
        foreach(match -> show(match), (1.0, 2.0, 4.0, 8.0, 0.0))
    end
    results
end

# What `text` prints, compiled at `level`.
function printed(compiler, text, level)
    mktempdir() do dir
        source, binary = joinpath(dir, "constants.cpp"), joinpath(dir, "constants")
        write(source, text)
        run(`$compiler -std=c++17 $level $source -o $binary`)
        readlines(`$binary`)
    end
end

@testset "NaN constants keep their bits: $runtime" for runtime in (:exceptions, :portable)
    @testset "Julia, $F" for F in NUMBERS
        constant = prepare(getglobal(@__MODULE__, Symbol(:constant_, F)); want = :y)
        matches = prepare(getglobal(@__MODULE__, Symbol(:matches_, F)); want = :y)
        values = reinterpret.(F, bits_of(F))
        @test all(constant(k, one(F)) === values[k] for k in 1:4)
        @test [matches(v) for v in (values..., one(F))] == [1.0, 2.0, 4.0, 8.0, 0.0]
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted functions"
        continue
    end
    text = program(runtime)
    @testset "$level" for level in ("-O0", "-O2")
        @test printed(compiler, text, level) == expected()
    end
end

@testset "NaN constants of procedures keep their bits" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the printed literals"
    else
        known = [string(bits; base = 16) for F in NUMBERS for bits in bits_of(F)]
        @testset "$level" for level in ("-O0", "-O2")
            @test printed(compiler, procedure_program(), level) == known
        end
    end
end

# The usual NaN is written as before.
@testset "NaN itself" begin
    @kernel usual(x::Float64) = begin
        y = x > 0 ? NaN : x
    end
    text = string(cpp_source(usual; want = :y))
    @test occursin("std::numeric_limits<double>::quiet_NaN()", text)
    @test !occursin("from_bits", text)
end

end
