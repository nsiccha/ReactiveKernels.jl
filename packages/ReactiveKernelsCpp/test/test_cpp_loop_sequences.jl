module CppLoopSequenceTests

# What a `for` loop over arrays reads while its body changes them, and how often
# `a[f(s)] += v` evaluates its index, in both C++ runtimes. Julia's loop runs over
# the arrays it started with: it sees each write into them, also through `zip` and
# `enumerate`, which read their parts as an iteration starts, and it goes on with
# them where the body assigns their name another array. The exception runtime frees
# such an array, so its loop reads a copy; where the body also writes entries, it
# is refused.

using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source, CppEmissionError

const V = Vector{Float64}

# --- writes into an array that a loop reads ---
@traceable function zip_write(x)
    y = copy(x)
    t = 0.0
    for (a, i) in zip(y, 1:length(y))
        if i < length(y)
            y[i + 1] = a + 1.0
        end
        t += a
    end
    t
end
@traceable function zip_entry(x)
    y = copy(x)
    t = 0.0
    for p in zip(y, 1:length(y))
        if p[2] < length(y)
            y[p[2] + 1] = p[1] + 1.0
        end
        t += p[1]
    end
    t
end
@traceable function zip_nested(x)
    y = copy(x)
    t = 0.0
    for (i, (a, b)) in enumerate(zip(y, x))
        if i < length(y)
            y[i + 1] = a + 1.0
        end
        t += a + 0.5 * b
    end
    t
end
# The shortest part ends the loop, and the entry is read before the body writes it.
@traceable function zip_unequal(x)
    y = copy(x)
    t = 0.0
    for (a, b) in zip(y, 1:2)
        if b <= length(y)
            y[b] = 100.0
        end
        t += a
    end
    t + sum(y)
end
@traceable function zip_exits(x)
    y = copy(x)
    t = 0.0
    for (a, b) in zip(y, x)
        if a < 0.0
            continue
        end
        if b > 15.0
            break
        end
        t += a * b
    end
    t
end
@traceable function enumerate_write(x)
    y = copy(x)
    t = 0.0
    for (i, a) in enumerate(y)
        if i < length(y)
            y[i + 1] = a + 1.0
        end
        t += a
    end
    t
end
@traceable function enumerate_entry(x)
    y = copy(x)
    t = 0.0
    for p in enumerate(y)
        if p[1] < length(y)
            y[p[1] + 1] = p[2] + 1.0
        end
        t += p[2]
    end
    t
end

# The entry is a tuple or a complex number, read before the body writes it.
@traceable function tuple_write(x)
    pairs = [(v, 2.0 * v) for v in x]
    t = 0.0
    for p in pairs
        pairs[1] = (100.0, 100.0)
        t += p[1] + p[2]
    end
    t
end
@traceable function complex_write(x)
    z = [complex(v, 1.0) for v in x]
    t = 0.0
    for v in z
        z[1] = complex(100.0, 2.0)
        t += real(v) + imag(v)
    end
    t
end

# --- the body assigns the name of the array another one ---
@traceable function assigned(x)
    y = copy(x)
    t = 0.0
    for v in y
        y = y .+ 1.0
        t += v
    end
    t + sum(y)
end
@traceable function assigned_enumerate(x)
    y = copy(x)
    t = 0.0
    for (i, v) in enumerate(y)
        y = y .+ 1.0
        t += v * i
    end
    t + sum(y)
end
@traceable function assigned_zip(x)
    y = copy(x)
    t = 0.0
    for (v, i) in zip(y, 1:length(y))
        y = y .+ 1.0
        t += v * i
    end
    t + sum(y)
end
@traceable function assigned_arm(x)
    y = copy(x)
    t = 0.0
    for v in y
        if v > 1.5
            y = y .* 2.0
        end
        t += v
    end
    t + sum(y)
end
@traceable function assigned_inner(x)
    y = copy(x)
    t = 0.0
    for v in y
        for w in y
            y = y .+ 1.0
            t += w
        end
        t += v
    end
    t + sum(y)
end
# The loop ends before the assignment: nothing to keep.
@traceable function assigned_after(x)
    y = copy(x)
    t = 0.0
    for k in 1:3
        for v in y
            t += v
        end
        y = y .+ 1.0
    end
    t + sum(y)
end
@traceable function assigned_written(x)
    y = copy(x)
    t = 0.0
    for v in y
        y[1] = 50.0
        y = y .+ 1.0
        t += v
    end
    t + sum(y)
end

# --- `b[f(s)] += v` evaluates its index once ---
@traceable function next_slot!(s)
    s[1] += 1.0
    Int64(s[1])
end
@traceable function updated_effect(x)
    s = zeros(1)
    b = zeros(length(x) + 1)
    for v in x
        b[next_slot!(s)] += v
    end
    sum(b .* (1:length(b))) + 100.0 * s[1]
end
@traceable function updated_end(x)
    b = vcat(x, 100.0)
    b[min(end, searchsortedfirst(b, 2.5))] += 10.0
    b[max(1, end - 1)] *= 3.0
    sum(b .* (1:length(b)))
end

@kernel k_zip_write(x::V) = begin r = zip_write(x) end
@kernel k_zip_entry(x::V) = begin r = zip_entry(x) end
@kernel k_zip_nested(x::V) = begin r = zip_nested(x) end
@kernel k_zip_unequal(x::V) = begin r = zip_unequal(x) end
@kernel k_zip_exits(x::V) = begin r = zip_exits(x) end
@kernel k_enumerate_write(x::V) = begin r = enumerate_write(x) end
@kernel k_enumerate_entry(x::V) = begin r = enumerate_entry(x) end
@kernel k_tuple_write(x::V) = begin r = tuple_write(x) end
@kernel k_complex_write(x::V) = begin r = complex_write(x) end
@kernel k_assigned(x::V) = begin r = assigned(x) end
@kernel k_assigned_enumerate(x::V) = begin r = assigned_enumerate(x) end
@kernel k_assigned_zip(x::V) = begin r = assigned_zip(x) end
@kernel k_assigned_arm(x::V) = begin r = assigned_arm(x) end
@kernel k_assigned_inner(x::V) = begin r = assigned_inner(x) end
@kernel k_assigned_after(x::V) = begin r = assigned_after(x) end
@kernel k_assigned_written(x::V) = begin r = assigned_written(x) end
@kernel k_updated_effect(x::V) = begin r = updated_effect(x) end
@kernel k_updated_end(x::V) = begin r = updated_end(x) end

const KERNELS = (; k_zip_write, k_zip_entry, k_zip_nested, k_zip_unequal, k_zip_exits, k_enumerate_write,
                 k_enumerate_entry, k_tuple_write, k_complex_write, k_assigned, k_assigned_enumerate, k_assigned_zip, k_assigned_arm,
                 k_assigned_inner, k_assigned_after, k_updated_effect, k_updated_end)
const INPUTS = (Float64[], [3.0], [0.0, 10.0, 20.0], collect(-2.0:8.0))

# A program that runs the kernel its argument numbers at every input and prints the
# values. Each kernel runs in a process of its own, as a sanitizer ends one.
function program(kernels, runtime)
    io = IOBuffer()
    for (name, k) in pairs(kernels)
        println(io, cpp_source(k; want = :r, name, runtime))
    end
    println(io, "#include <cstdio>\n#include <cstdlib>\nint main(int, char** args) {\n  const int kernel = std::atoi(args[1]);")
    for (j, x) in enumerate(INPUTS)
        println(io, "  static const double x$j[] = {", join(isempty(x) ? [0.0] : x, ", "), "};")
    end
    for (i, name) in enumerate(keys(kernels)), (j, x) in enumerate(INPUTS)
        println(io, "  if (kernel == $i)", runtime === :portable ?
            "  { double r = -99; if ($name(x$j, $(length(x)), &r)) return 1; std::printf(\"%a\\n\", r); }" :
            "  std::printf(\"%a\\n\", double($name(x$j, $(length(x)))));")
    end
    println(io, "}")
    String(take!(io))
end
function printed(f, source, flags)
    mktempdir() do dir
        file, binary = joinpath(dir, "loops.cpp"), joinpath(dir, "loops")
        write(file, source)
        run(`$(Sys.which("c++")) -std=c++17 -O1 $flags $file -o $binary`)
        f() do i
            out = IOBuffer()
            ran = success(pipeline(addenv(`$binary $i`, "ASAN_OPTIONS" => "detect_leaks=0"); stdout = out))
            ran, parse.(Float64, split(String(take!(out))))
        end
    end
end
# The flags of the sanitizers the compiler can build and run a program with.
function sanitizers()
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    mktempdir() do dir
        file, probe = joinpath(dir, "probe.cpp"), joinpath(dir, "probe")
        write(file, "int main() { return 0; }\n")
        ok = success(pipeline(`$(Sys.which("c++")) $flags $file -o $probe`; stderr = devnull)) &&
            success(pipeline(`$probe`; stderr = devnull))
        ok ? flags : String[]
    end
end

@testset "C++ loops over arrays their body changes" begin
    # The sources Julia runs, on literal values.
    @test zip_write([0.0, 10.0, 20.0]) == zip_entry([0.0, 10.0, 20.0]) == enumerate_write([0.0, 10.0, 20.0]) == 3.0
    @test assigned([1.0, 2.0, 3.0]) == 21.0
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for the compiled checks"
    else
        flags = sanitizers()
        @testset "$runtime" for runtime in (:exceptions, :portable)
            kernels = runtime === :portable ? merge(KERNELS, (; k_assigned_written)) : KERNELS
            printed(program(kernels, runtime), flags) do run
                @testset "$name" for (i, (name, k)) in enumerate(pairs(kernels))
                    ran, values = run(i)
                    @test ran
                    @test values == [prepare(k; want = :r)(x) for x in INPUTS]
                end
            end
        end
    end
    @test_throws CppEmissionError cpp_source(k_assigned_written; want = :r, name = :refused, runtime = :exceptions)
    # Only a loop whose body assigns the array's name copies it.
    @test !occursin("sequence = rk_cpp::copy", cpp_source(k_assigned_after; want = :r, name = :after, runtime = :exceptions))
end

end
