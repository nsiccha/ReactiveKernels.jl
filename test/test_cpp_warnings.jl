module CppWarningTests

# CRAN compiles an R package's C++ with -Wall -pedantic and reports
# significant compiler warnings, and an R package can compile emitted primal
# entries in its `src/` (docs/src/cpp-bindings.md). Emitted sources compile
# without a warning under -Wall -pedantic with GCC and Clang (snag
# `compiled-portabl-daec44c5`):
#
# - an `if` or `while` condition keeps the one pair of parentheses the
#   statement brings: Clang's -Wparentheses-equality reads `if ((a == b))` as
#   a mistyped assignment;
# - the real transforms name pocketfft's FORWARD and BACKWARD: a source that
#   carries the header inline and reads neither draws Clang's
#   -Wunused-const-variable, also when only `fft` is called;
# - a loop, generator or comprehension element that the Julia code never
#   reads, as in `for _ in 1:n`, is [[maybe_unused]]: -Wunused-variable
#   reports it otherwise.

using ReactiveKernels, Test
using ReactiveKernels: cpp_source
import AbstractFFTs
using AbstractFFTs: rfft, irfft, fft

# A called function's condition compares its own arguments.
@traceable function doubled_where_equal(a, b, x)
    if a == b
        return 2.0 * x
    end
    x
end

@kernel equal_branch(x::Vector{Float64}, k::Int64) = begin
    y = begin
        o = zeros(length(x))
        for i in eachindex(x)
            if i == k
                o[i] = doubled_where_equal(i, k, x[i])
            elseif i == k + 1
                o[i] = -x[i]
            else
                o[i] = x[i]
            end
        end
        o
    end
end
@kernel equal_while(n::Int64) = begin
    steps = begin
        i = 0
        done = 0
        while done == 0
            i += 1
            if i >= n
                done = 1
            end
        end
        i
    end
end
@kernel real_transforms(x::Vector{Float64}) = begin
    y = irfft(rfft(x) .* rfft(x), length(x))
end
@kernel complex_transform(x::Vector{Float64}) = begin
    y = real.(fft(x))
end

# `_`, and a named element left unread; the last generator's outer element
# is read only by the inner sequence.
@kernel unread_loop(n::Int64) = begin
    y = begin
        total = 0.0
        for _ in 1:n
            total += 1.0
        end
        for j in 1:n
            total += 2.0
        end
        total
    end
end
@kernel unread_generator(n::Int64) = begin
    y = sum(1.0 for _ in 1:n) + sum(Float64(i) for i in 1:n, j in 1:2) +
        sum(Float64(j) for i in 1:n, j in 1:i)
end
@kernel unread_comprehension(n::Int64) = begin
    y = [1.0 for j in 1:n]
end

const CONDITIONED = ((equal_branch, :y), (equal_while, :steps))
const UNREAD = ((unread_loop, :y, 2), (unread_generator, :y, 2), (unread_comprehension, :y, 1))
const TRANSFORMS = ((real_transforms, :y), (complex_transform, :y))

# Each distinct C++ compiler of the host among these names.
function compilers()
    found = Dict{String,String}()
    for name in ("c++", "clang++")
        path = Sys.which(name)
        path === nothing || get!(found, realpath(path), path)
    end
    sort!(collect(values(found)))
end

@testset "emitted C++ compiles without a warning under -Wall -pedantic" begin
    @testset "a statement condition keeps one pair of parentheses" begin
        bare = ReactiveKernels._cpp_statement_condition
        @test bare("(a == b)") == "a == b"
        @test bare("((a == b))") == "a == b"
        @test bare("(a) == (b)") == "(a) == (b)"
        @test bare("(a == b) && (c == d)") == "(a == b) && (c == d)"
        @test bare("((a == b) && (c == d))") == "(a == b) && (c == d)"
        @test bare("(f(\")\\\"(\") == b)") == "f(\")\\\"(\") == b"
        @test bare("a == b") == "a == b"
        # What RK does not emit keeps its parentheses.
        @test bare("(c == ')')") == "(c == ')')"
        # The portable runtime's own `if ((a || b))` and
        # `while ((x << c) < n)` draw no warning: no pair there encloses `==`.
        doubled_equality(line) = occursin(r"^\s*(if|while) \(\(", line) && occursin(" == ", line)
        for runtime in (:exceptions, :portable), (spec, want) in CONDITIONED
            source = cpp_source(spec; want, runtime)
            @test occursin(r"(if|while) \([a-z_0-9]+ == ", source)
            @test !any(doubled_equality, eachline(IOBuffer(source)))
        end
    end

    @testset "an element the Julia code never reads is [[maybe_unused]]" begin
        for runtime in (:exceptions, :portable)
            for (spec, want, unread) in UNREAD
                @test count("[[maybe_unused]]", cpp_source(spec; want, runtime)) == unread
            end
            # `equal_branch` reads its loop's element.
            @test !occursin("[[maybe_unused]]", cpp_source(equal_branch; want = :y, runtime))
        end
    end

    @testset "the real transforms read FORWARD and BACKWARD" begin
        for runtime in (:exceptions, :portable)
            source = cpp_source(real_transforms; want = :y, runtime)
            @test occursin("exec(packed + 1, T(1), pocketfft::detail::FORWARD);", source)
            @test occursin("exec(x, scale, pocketfft::detail::BACKWARD);", source)
        end
    end

    available = compilers()
    if isempty(available)
        @test_skip "a C++17 compiler is needed to compile the emitted sources"
        return
    end
    mktempdir() do dir
        for runtime in (:exceptions, :portable)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            # A source with a transform carries pocketfft; the one with `fft`
            # alone calls neither real transform.
            units = ("conditions" => CONDITIONED, "real_transforms" => TRANSFORMS[1:1],
                     "complex_transform" => TRANSFORMS[2:2],
                     "unread_elements" => [(spec, want) for (spec, want, _) in UNREAD])
            for (unit, entries) in units
                file = joinpath(dir, "$(unit)_$runtime.cpp")
                write(file, join((cpp_source(spec; want, name = Symbol(unit, :_, k), runtime)
                                  for (k, (spec, want)) in enumerate(entries)), "\n"))
                for compiler in available
                    log = joinpath(dir, "$(unit)_$runtime.log")
                    compiled = success(pipeline(
                        `$compiler -std=c++17 -O2 -fPIC -Wall -pedantic -Werror $flags -c $file -o $file.o`;
                        stdout = log, stderr = log))
                    compiled || println(compiler, ":\n", read(log, String))
                    @test compiled
                end
            end
        end
    end
end

end
