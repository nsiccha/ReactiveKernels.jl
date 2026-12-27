# Checks programs with generators and comprehensions against native Julia, in both C++
# runtimes; the `test_cpp_generator_*.jl` files include it, each in a module of its own.
# A program agrees with native Julia or is refused with a `CppEmissionError` that names
# the case. They run under the address and undefined-behaviour sanitizers where the
# compiler has them, so a read of a freed array fails.
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source, CppEmissionError, @traceable

# What a refusal says.
const ALIAS = "alias"
const SHARED = "another array while `p` holds its first one"
const NESTED = "nested arrays"
const BORROWED = "holds a borrowed array and is assigned an owned one"
const IDENTITY = "needs their Julia object identity"
const WRITTEN = "its body both writes entries of that array and assigns its name another array"
const INPUT = "writing a borrowed input is not permitted"
const VIEW = "holds a copy of that view's entries, which misses the write"
const PUSHED = "a vector a nested function captures is not lengthened"

# The kernel of each of `cases`: its name, its body, and the message that the exception
# and the portable runtime refuse it with, or `nothing` where it translates. `b` is the
# vector `x .+ 1`.
function define_cases(cases)
    for (name, body, _, _) in cases
        f = Symbol(:run_, name)
        @eval @traceable function $f(x)
            b = x .+ 1
            $body
        end
        @eval @kernel $name(x::Vector{Float64}) = begin
            y = $f(x)
        end
    end
end
kernel(name) = getglobal(@__MODULE__, name)
native(name, x) = getglobal(@__MODULE__, Symbol(:run_, name))(copy(x))
const INPUTS = ([2.0, 3.0], [-0.5, 4.0, 0.25])

# The sanitizers' flags where the compiler can build and run a program with them.
function sanitizers(compiler, dir)
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    probe = joinpath(dir, "probe")
    write(probe * ".cpp", "int main() { return 0; }\n")
    ok = success(pipeline(`$compiler $flags $probe.cpp -o $probe`; stderr = devnull)) &&
        success(pipeline(`$probe`; stderr = devnull))
    ok ? flags : String[]
end

function check_cases(cases)
    @testset "$runtime" for (column, runtime) in ((3, :exceptions), (4, :portable))
        translated = [case[1] for case in cases if case[column] === nothing]
        @testset "$(case[1]) is refused" for case in filter(case -> case[column] !== nothing, cases)
            error = try
                cpp_source(kernel(case[1]); want = :y, runtime)
                nothing
            catch e
                e
            end
            @test error isa CppEmissionError
            @test occursin(case[column], sprint(showerror, error))
        end
        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed to run the emitted functions"
            continue
        end
        sources = [cpp_source(kernel(name); want = :y, name, runtime) for name in translated]
        # Each program runs in a process of its own, as a sanitizer ends one.
        calls = ["if (program == $i) " * (runtime === :portable ?
            "{ double out = 0; int status = $name(x, n, &out); std::printf(\"%d %.17g\\n\", status, out); }" :
            "std::printf(\"0 %.17g\\n\", $name(x, n));") for (i, name) in enumerate(translated)]
        program = """
        $(join(sources, "\n"))
        #include <cstdio>
        #include <cstdlib>
        int main(int, char** args) {
          const int program = std::atoi(args[1]);
          const double inputs[][3] = {$(join(("{" * join(x, ", ") * "}" for x in INPUTS), ", "))};
          const int64_t sizes[] = {$(join(length.(INPUTS), ", "))};
          for (int i = 0; i < $(length(INPUTS)); ++i) {
            const double* x = inputs[i];
            const int64_t n = sizes[i];
            $(join(calls, "\n    "))
          }
        }
        """
        mktempdir() do dir
            file, binary = joinpath(dir, "generators.cpp"), joinpath(dir, "generators")
            write(file, program)
            run(`$compiler -std=c++17 $(sanitizers(compiler, dir)) $file -o $binary`)
            @testset "$name" for (i, name) in enumerate(translated)
                out = IOBuffer()
                @test success(pipeline(ignorestatus(`$binary $i`); stdout = out, stderr = devnull))
                results = split.(split(String(take!(out)), '\n'; keepempty = false))
                @test [(status, parse(Float64, value)) for (status, value) in results] ==
                      [("0", native(name, x)) for x in INPUTS]
            end
        end
    end
end
