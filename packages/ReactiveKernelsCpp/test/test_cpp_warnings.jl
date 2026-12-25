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
#   reports it otherwise;
# - so is a local that no C++ reads: one the Julia code leaves unread, and one
#   it reads only to test a `nothing`, which is decided while translating
#   (-Wunused-variable, -Wunused-but-set-variable);
# - a body-level `c && return v` or `c || return v` that more of the body
#   follows continues as `if c; return v; end` does: the short-circuit's
#   own value, `false` or `true`, is not left as a statement, which
#   -Wunused-value reports (snag `cpp-source-short-3c8a3c38`).

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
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

# `_`, and named elements left unread: in the last two sums the second index,
# then the first.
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
        sum(Float64(j) for i in 1:n, j in 1:2)
end
@kernel unread_comprehension(n::Int64) = begin
    y = [1.0 for j in 1:n]
end

# Body-level early returns that more of the body follows.
@traceable function and_return(x)
    x > 1.0 && return 2.0
    return 3.0 * x
end
@traceable function if_return(x)
    if x > 1.0
        return 2.0
    end
    return 3.0 * x
end
@traceable function or_return(x)
    x > 1.0 || return 2.0
    return 3.0 * x
end
@traceable function nested_returns(x)
    if x < 0.0
        x < -1.0 && return x * x
        x > -0.5 || return -x
    end
    return 3.0 * x
end
@kernel and_early(x::Float64) = begin y = and_return(x) end
@kernel if_early(x::Float64) = begin y = if_return(x) end
@kernel or_early(x::Float64) = begin y = or_return(x) end
@kernel nested_early(x::Float64) = begin y = nested_returns(x) end
# RK's own `_logrising_large` returns early twice this way.
@kernel rising(a::Float64, m::Float64) = begin
    y = first(ReactiveKernels._logrising_large(a, m, false))
end

# Locals that no C++ reads. `isnothing(t[2])` is decided from the types.
@traceable unread_local(x) = (t = 2x; x)
@traceable unread_tuple(x) = (t = (nothing,); isnothing(t[1]) ? x : 2x)
@traceable unread_pair(x) = (t = (x, nothing); isnothing(t[2]) ? x : 2x)
@traceable with_nothing(x) = (x, nothing)
@traceable unread_record(x) = isnothing(with_nothing(x)[2]) ? x : 2x
@traceable pair_weight(t) = isnothing(t[2]) ? 1.0 : 2.0
@traceable unread_argument(x) = x + pair_weight((x, nothing))
@traceable function unread_arms(x)
    if x > 0
        t = (x, nothing)
    else
        t = (2x, nothing)
    end
    isnothing(t[2]) ? x : 2x
end
@traceable function unread_number_arms(x)
    if x > 0
        t = x
    else
        t = 2x
    end
    3x
end
@traceable unread_twice(x) = (t = 2x; t = 3x; x)
@traceable unread_array(x) = (t = [x, 2x]; x)
@traceable function unread_chain(x)
    s = 2x
    t = s + 1
    x
end
@traceable keyword_pair(x; d = nothing) = (t = (x, d); isnothing(t[2]) ? x : 2x)
# The result reads the tuple; only the test's own copy of it stays unread.
@traceable function keyword_arms(x; d = nothing)
    if x > 0
        t = (x, d)
    else
        t = (2x, d)
    end
    isnothing(t[2]) ? t[1] : 0.0
end
# The same names where C++ does read them.
@traceable read_local(x) = (t = 2x; t + x)
@traceable read_twice(x) = (t = 2x; t = 3x + t; t)
@kernel local_unread(x::Float64) = begin y = unread_local(x) end
@kernel tuple_unread(x::Float64) = begin y = unread_tuple(x) end
@kernel pair_unread(x::Float64) = begin y = unread_pair(x) end
@kernel record_unread(x::Float64) = begin y = unread_record(x) end
@kernel argument_unread(x::Float64) = begin y = unread_argument(x) end
@kernel arms_unread(x::Float64) = begin y = unread_arms(x) end
@kernel number_arms_unread(x::Float64) = begin y = unread_number_arms(x) end
@kernel twice_unread(x::Float64) = begin y = unread_twice(x) end
@kernel array_unread(x::Float64) = begin y = unread_array(x) end
@kernel chain_unread(x::Float64) = begin y = unread_chain(x) end
@kernel body_unread(x::Float64) = begin
    y = begin
        t = 2x
        x + 1
    end
end
@kernel keyword_unread(x::Float64) = begin y = keyword_pair(x) end
@kernel keyword_arms_unread(x::Float64) = begin y = keyword_arms(x) end
@kernel local_read(x::Float64) = begin y = read_local(x) end
@kernel twice_read(x::Float64) = begin y = read_twice(x) end

const LOCALS = ((local_unread, :y), (tuple_unread, :y), (pair_unread, :y), (record_unread, :y),
                (argument_unread, :y), (arms_unread, :y), (number_arms_unread, :y), (twice_unread, :y),
                (array_unread, :y), (chain_unread, :y), (body_unread, :y),
                (keyword_unread, :y), (keyword_arms_unread, :y))
const CONDITIONED = ((equal_branch, :y), (equal_while, :steps))
const UNREAD = ((unread_loop, :y, 2), (unread_generator, :y, 3), (unread_comprehension, :y, 1))
const TRANSFORMS = ((real_transforms, :y), (complex_transform, :y))
const EARLY = ((and_early, :y), (or_early, :y), (nested_early, :y), (rising, :y))

# Each distinct C++ compiler of the host among these names.
function compilers()
    found = Dict{String,String}()
    for name in ("c++", "clang++")
        path = Sys.which(name)
        path === nothing || get!(found, realpath(path), path)
    end
    sort!(collect(values(found)))
end

# The compiled entries `unit_1`, `unit_2`, ... of one Float64, against native Julia.
function test_values(compiler, object, unit, entries, runtime)
    library = object * "." * Libdl.dlext
    run(`$compiler -shared $object -o $library`)
    Libdl.dlopen(library) do handle
        for (k, (spec, want)) in enumerate(entries), x in (-1.5, 0.0, 3.25)
            entry = Libdl.dlsym(handle, Symbol(unit, :_, k))
            native = prepare(spec; want)(x)
            if runtime === :portable
                out = Ref(NaN)
                @test ccall(entry, Cint, (Cdouble, Ref{Cdouble}), x, out) == 0
                @test out[] === native
            else
                @test ccall(entry, Cdouble, (Cdouble,), x) === native
            end
        end
    end
end

@testset "emitted C++ compiles without a warning under -Wall -pedantic" begin
    @testset "a statement condition keeps one pair of parentheses" begin
        bare = ReactiveKernelsCpp._cpp_statement_condition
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

    @testset "a local that no C++ reads is [[maybe_unused]]" begin
        for runtime in (:exceptions, :portable)
            @testset "form $k ($runtime)" for (k, (spec, want)) in enumerate(LOCALS)
                @test occursin("[[maybe_unused]]", cpp_source(spec; want, runtime))
            end
            for spec in (local_read, twice_read)
                @test !occursin("[[maybe_unused]]", cpp_source(spec; want = :y, runtime))
            end
        end
        marked = ReactiveKernelsCpp._cpp_mark_unread
        unchanged(code) = marked(code) == code
        @test marked("  auto rk_t = f(rk_x);\n  return rk_x;") == "  auto rk_t [[maybe_unused]] = f(rk_x);\n  return rk_x;"
        @test marked("auto&& rk_t = rk_x;") == "auto&& rk_t [[maybe_unused]] = rk_x;"
        @test marked("  std::tuple<double, int64_t> rk_t{};\n  if (rk_c) {\n    rk_t = g(1);\n  }") ==
              "  std::tuple<double, int64_t> rk_t [[maybe_unused]]{};\n  if (rk_c) {\n    rk_t = g(1);\n  }"
        # A name read by its own store, by a longer expression or by a nested body.
        @test unchanged("auto rk_t = 1.0;\nrk_t = rk_t + 1.0;")
        @test unchanged("auto rk_t = 1.0;\nauto rk_u = rk_t;\nreturn rk_u;")
        @test unchanged("auto rk_t = 1.0;\nreturn ([&]() {\n  return rk_t;\n}());")
        # `rk_t` is not `rk_t_2`, and a statement is no declaration.
        @test marked("auto rk_t = 1.0;\nreturn rk_t_2;") == "auto rk_t [[maybe_unused]] = 1.0;\nreturn rk_t_2;"
        @test unchanged("return rk_record{};") && unchanged("rk_t = 1.0;")
        @test unchanged("auto rk_t [[maybe_unused]] = 1.0;")
    end

    @testset "a short-circuit early return leaves no unused value" begin
        dead(line) = occursin(r"^\s*(true|false);$", line)
        for runtime in (:exceptions, :portable), (spec, want) in EARLY
            @test !any(dead, eachline(IOBuffer(cpp_source(spec; want, runtime))))
        end
        # The side where the return does not run continues from `nothing`,
        # as the missing arm of an `if` does.
        body(ex) = Base.remove_linenums!(TraceableSource((:x,), ex, @__MODULE__).body)
        @test body(:(begin x > 1.0 && return 2.0; 3.0 * x end)) == Expr(:block,
              Expr(:if, :(x > 1.0), Expr(:block, 2.0), Expr(:block, nothing, :(3.0 * x))))
        @test body(:(begin x > 1.0 || return 2.0; 3.0 * x end)) == Expr(:block,
              Expr(:if, :(x > 1.0), Expr(:block, nothing, :(3.0 * x)), Expr(:block, 2.0)))
        # With nothing after it, the short-circuit's value is the result.
        @test body(:(x > 1.0 && return 2.0)) ==
              Expr(:if, :(x > 1.0), Expr(:block, 2.0), Expr(:block, false))
        @test body(:(x > 1.0 || return 2.0)) ==
              Expr(:if, :(x > 1.0), Expr(:block, true), Expr(:block, 2.0))
        for x in (-2.0, -0.75, -0.25, 0.5, 1.5)
            @test prepare(and_early)(x) == prepare(if_early)(x) == and_return(x)
            @test prepare(or_early)(x) == or_return(x)
            @test prepare(nested_early)(x) == nested_returns(x)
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
                     "unread_elements" => [(spec, want) for (spec, want, _) in UNREAD],
                     "early_returns" => EARLY, "unread_locals" => LOCALS)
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
                    compiled && unit == "unread_locals" &&
                        test_values(compiler, "$file.o", unit, entries, runtime)
                end
            end
        end
    end
end

end
