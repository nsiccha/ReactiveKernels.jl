module CppCalledFunctionsTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# The portable runtime emits a called source body once, as a C++ function of
# its argument signature, and every call of it calls that function: the
# emitted text follows the size of the source, not the number of places that
# call it (snag `cpp-inlines-ever-b479821e`). Before, each call inlined the
# body as an `always_inline` lambda, and a body inside a body called at k
# places was emitted k times for each copy of its caller.

@traceable function called_term(x, mu)
    d = x - mu
    -0.5 * d * d + log(1.0 + d * d)
end

@traceable called_pair(x, mu) = called_term(x, mu) + called_term(mu, x)

@kernel called_terms(x::Float64, mu::Float64) = begin
    total = called_pair(x, mu) + called_pair(2.0 * x, mu) + called_pair(x, 3.0 * mu)
end

@kernel called_child(y::Float64, mu::Float64) = begin
    lp = (mu - y) * (y - mu) + log(1.0 + mu * mu)
end

@kernel calls_child(y::Float64, mu::Float64) = begin
    near = called_child(y, mu)
    far = called_child(y, 2.0 * mu)
    total = near + far
end

# A body whose `log` refuses a negative operand: the error the called function
# sets is the entry's status.
@traceable called_log(x, s) = log(x - s)

@kernel called_errors(x::Float64, s::Float64) = begin
    total = called_log(x, s) + called_log(x, 2.0 * s)
end

# A function that allocates, called in a loop: the loop still releases each
# iteration's storage (`_cpp_loop_mark!` sees through the call).
@traceable function called_scaled(x, a)
    y = zeros(length(x))
    for i in eachindex(x)
        y[i] = a * x[i]
    end
    y
end

@kernel called_in_loop(x::Vector{Float64}, n::Int64) = begin
    total = begin
        s = 0.0
        for k in 1:n
            s += sum(called_scaled(x, Float64(k)))
        end
        s
    end
end

# A function that copies its argument and writes the copy, called on a
# borrowed input and on an owned local that is read again afterwards: neither
# call may write the storage its argument names.
@traceable function called_bumped(v)
    w = copy(v)
    w[1] += 1.0
    w
end

@kernel called_copies(x::Vector{Float64}) = begin
    total = begin
        a = called_bumped(x)
        b = called_bumped(a)
        sum(a) + sum(b) + x[1]
    end
end

# Bodies and constant arguments are keyed by value and by type: `isequal`
# holds for `0`, `false` and `0.0`, which lower to C++ values of different
# types (snag `cpp-conditional-9ae31fcc`). The literal `0` passed to
# `literal_smoothed` is a body of its own (its argument's recipe), and so is
# the law's constant arm `0.0` inside the loop. When the function of the one
# lowered first served the other too, emission refused the conditional's arms
# ("Int64 and Float64") or the argument `k` ("requires Int64").
@kernel literal_shifted(location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    squared(x::Float64)::Float64 = begin
        z::Float64 = scale == 0 ? 0.0 : standardized(x)
        z * z
    end
end
@kernel literal_smoothed(v::Float64, k::Int64) = begin
    w = k == 0 ? v : v / k
end
@kernel literal_int_first(a::Float64, b::Float64, n::Int64) = begin
    s = literal_smoothed(a, 0)
    total = begin
        acc = s
        for t in 1:n
            acc += literal_shifted(a, b).squared(log(1.0 * t))
        end
        acc
    end
end
@kernel literal_float_first(a::Float64, b::Float64, n::Int64) = begin
    head = begin
        acc = 0.0
        for t in 1:n
            acc += literal_shifted(a, b).squared(log(1.0 * t))
        end
        acc
    end
    total = head + literal_smoothed(a, 0)
end

# A method a package generates (a macro writes it into its caller's module)
# cannot carry `@traceable`: the package hands its source over through a
# registered provider, which `cpp_source` asks as `jax_source` does (snag
# `emitting-c-with-44ed197d`). Each method below is defined from the very
# expression its provider returns, as such a macro would keep it.
const PROVIDED_SOURCES = Dict{Any,TraceableSource}()
const PROVIDER_MODE = Ref(:on)
for (name, formals, body) in (
        (:provided_tail, (:x, :s), quote
            z = x / s
            z > 0 ? log1p(z) : -z * z
        end),
        (:provided_clamped, (:x, :cap), quote
            total = 0.0
            for i in eachindex(x)
                total += x[i] > cap ? cap : x[i]
            end
            total
        end))
    @eval $name($(formals...)) = $body
    PROVIDED_SOURCES[getfield(@__MODULE__, name)] = TraceableSource(formals, body, @__MODULE__)
end
# A recorded `@traceable` source wins over a provider's.
@traceable provided_and_traced(x) = 2.0 * x
PROVIDED_SOURCES[provided_and_traced] = TraceableSource((:x,), :(3.0 * x), @__MODULE__)
provided_source(f, argument_types) =
    PROVIDER_MODE[] === :off ? nothing :
    PROVIDER_MODE[] === :wrong_type ? (haskey(PROVIDED_SOURCES, f) ? (:x, :(x + 1), @__MODULE__) : nothing) :
    get(PROVIDED_SOURCES, f, nothing)
register_source_provider!(provided_source)

@kernel provided_calls(x::Vector{Float64}, s::Float64, cap::Float64) = begin
    total = provided_tail(x[1], s) + provided_clamped(x, cap) + provided_and_traced(s)
end

# Keyword formals, as a generated helper called `hsgp_basis(x; k = M,
# domain = (-L, L))[1]` has them (co-report `ad7852e2` on the same snag). The
# provider declares them; Julia selects a keyword call's method by its
# positional argument types alone.
const KEYWORD_BODY = quote
    total = 0.0
    for j in 1:k
        v = x * j
        total += v < lo ? lo : (v > hi ? hi : v)
    end
    total
end
@eval provided_keywords(x; k::Int, lo = -1.0, hi = lo + 2.0) = $KEYWORD_BODY
PROVIDED_SOURCES[provided_keywords] = TraceableSource((:x,), KEYWORD_BODY, @__MODULE__;
    keywords = (:(k::Int), :(lo = -1.0), :(hi = lo + 2.0)))
provided_pair(x; scale = 1.0) = (x * scale, x / scale)
PROVIDED_SOURCES[provided_pair] = TraceableSource((:x,), :((x * scale, x / scale)), @__MODULE__;
    keywords = (Expr(:kw, :scale, 1.0),))
provided_domain(x; domain) = (x - domain[1]) / (domain[2] - domain[1])
PROVIDED_SOURCES[provided_domain] = TraceableSource((:x,),
    :((x - domain[1]) / (domain[2] - domain[1])), @__MODULE__; keywords = (:domain,))
# `@traceable` keyword methods, one called with an optional positional omitted.
@traceable traced_keywords(x; k::Int = 2, offset = 0.5) = x * k + offset
@traceable traced_defaults(x, y = 3.0; scale = 2.0) = (x + y) * scale

@kernel keyword_calls(x::Vector{Float64}, s::Float64, lo::Float64, k::Int64) = begin
    total = provided_keywords(s; k = k, lo = lo) + provided_keywords(s; k) +
            provided_pair(s; scale = 2.0)[1] + provided_domain(x[1]; domain = (lo, lo + 4.0)) +
            traced_keywords(s) + traced_keywords(s; offset = lo) +
            traced_defaults(s) + traced_defaults(s; scale = lo)
end
keyword_expected(x, s, lo, k) =
    provided_keywords(s; k, lo) + provided_keywords(s; k) + provided_pair(s; scale = 2.0)[1] +
    provided_domain(x[1]; domain = (lo, lo + 4.0)) + traced_keywords(s) +
    traced_keywords(s; offset = lo) + traced_defaults(s) + traced_defaults(s; scale = lo)
# Calls Julia itself refuses.
@kernel keyword_missing(s::Float64) = begin
    y = provided_keywords(s; lo = s)
end
@kernel keyword_mistyped(s::Float64) = begin
    y = provided_keywords(s; k = s)
end
@kernel keyword_unknown(s::Float64, k::Int64) = begin
    y = provided_keywords(s; k, width = s)
end
@kernel keyword_undeclared(s::Float64) = begin
    y = provided_tail(s, s; z = s)
end

# A function definition is found by its parameter list; private names follow
# its definition, independently of the caller's entry name.
definitions(src) = count(m -> true, eachmatch(r"^static [^\n(]+ rk_\w+\(rk_cpp::context& rk_context"m, src))

@testset "cpp_source emits a called body once as a function" begin
    src = cpp_source(called_terms; want = :total, name = :called_terms, runtime = :portable)
    # `called_term`'s body (its `log`) is in the source once, called four
    # times by `called_pair`'s one body, which the kernel's recipe `total`
    # (a function too) calls three times.
    @test count("rk_cpp::log(", src) == 1
    @test definitions(src) == 3
    functions = [m.captures[1] for m in eachmatch(r"^static double (rk_\w+)\(rk_cpp::context& rk_context"m, src)]
    @test count(functions[1] * "(rk_context, ", src) == 2
    @test count(functions[2] * "(rk_context, ", src) == 3
    @test !occursin("RK_CPP_INLINE_LAMBDA -> double {\n  " * ReactiveKernelsCpp._cpp_error_check("double{}") * "\n  auto rk_x", src)
    child = cpp_source(calls_child; want = :total, name = :calls_child, runtime = :portable)
    # The child kernel's plan and its recipe `lp`, each once, for two calls.
    # `lp`'s `log(1.0 + mu * mu)` is its stable form `log1p(mu * mu)`, a
    # helper defined once too; `simplify = false` keeps the literal `log`.
    @test count("rk_cpp::log1p(", child) == 1 && count("rk_cpp::log(", child) == 0
    @test definitions(child) == 3
    literal = ReactiveKernels._with_simplify(false) do
        cpp_source(calls_child; want = :total, name = :calls_child, runtime = :portable)
    end
    @test count("rk_cpp::log(", literal) == 1
    @test definitions(literal) == 2
    # A statement that cannot reach the context (a copy, arithmetic, a
    # literal) is not followed by an error check.
    for s in (src, child)
        # The check these look for is emitted where a statement may set it.
        @test occursin(r"\n\s*if \(RK_CPP_UNLIKELY\(rk_context\.error\)\) return ", s)
        @test !occursin(r"auto rk_\w+ = rk_\w+;\n\s*if \(RK_CPP_UNLIKELY\(rk_context\.error\)\)", s)
        @test !occursin(r"return [^\n]*;\n\s*if \(RK_CPP_UNLIKELY\(rk_context\.error\)\)", s)
    end
    # Every branch that reports an error is marked unlikely, in the program
    # and in the runtime: unmarked, clang counts the calls after a few checks
    # as cold and keeps called functions out of line. The pattern finds an
    # unmarked one.
    unmarked = r"if \((?!RK_CPP_UNLIKELY\()[^\n]*\) \{? ?(?:rk_context|ctx)\.error = |if \((?:rk_context|ctx)\.error\) return"
    @test occursin(unmarked, "  if (x < 0) { ctx.error = 4; return R{}; }") &&
          occursin(unmarked, "if (rk_context.error) return double{};")
    for s in (src, child, ReactiveKernelsCpp._cpp_portable_runtime())
        @test !occursin(unmarked, s)
    end
    # The exception runtime is unchanged: it inlines each call.
    exceptions = cpp_source(called_terms; want = :total, name = :called_terms_x)
    @test !occursin("rk_context", exceptions)
end

@testset "bodies equal up to a literal's type are distinct functions" begin
    E = ReactiveKernelsCpp._CppEqual
    @test E(0) != E(0.0)
    @test E(false) != E(0)
    @test E(:(x + 0)) != E(:(x + 0.0))
    @test E(QuoteNode(1)) != E(QuoteNode(1.0))
    @test E((:k, :constant, 0)) != E((:k, :constant, 0.0))
    @test E(Any[0, 1]) != E(Any[0.0, 1])
    # Equal in value and in type, distinct objects still share one key.
    for x in (:(x + 0), (:k, :constant, 0), [1.0, 2.0], (a = 1, b = Any[2.0]))
        @test E(x) == E(deepcopy(x))
        @test hash(E(x)) == hash(E(deepcopy(x)))
    end
    # The literal's function and the arm's are two functions, in either order.
    for k in (literal_int_first, literal_float_first)
        src = cpp_source(k; want = :total, name = :literal_bodies, runtime = :portable)
        @test occursin(r"^static int64_t rk_\w+\(rk_cpp::context& rk_context\)"m, src)
        @test occursin(r"^static double rk_\w+\(rk_cpp::context& rk_context\)"m, src)
    end
end

@testset "called functions compute what native does" begin
    sources = [
        cpp_source(called_terms; want = :total, name = :called_terms, runtime = :portable),
        cpp_source(calls_child; want = :total, name = :calls_child, runtime = :portable),
        cpp_source(called_errors; want = :total, name = :called_errors, runtime = :portable),
        cpp_source(called_in_loop; want = :total, name = :called_in_loop, runtime = :portable),
        cpp_source(called_copies; want = :total, name = :called_copies, runtime = :portable),
        cpp_source(literal_int_first; want = :total, name = :literal_int_first, runtime = :portable),
        cpp_source(literal_float_first; want = :total, name = :literal_float_first, runtime = :portable),
    ]
    @test occursin("rk_cpp::release_to", sources[4])
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for portable ABI checks"
        return
    end
    terms = prepare(called_terms; want = :total)
    child = prepare(calls_child; want = :total)
    in_loop = prepare(called_in_loop; want = :total)
    copies = prepare(called_copies; want = :total)
    literals = [:literal_int_first => prepare(literal_int_first; want = :total),
                :literal_float_first => prepare(literal_float_first; want = :total)]
    mktempdir() do dir
        file, library = joinpath(dir, "called.cpp"), joinpath(dir, "called." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror=unused-function $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            output = Ref(-99.0)
            for x in (-1.5, 0.0, 2.0), mu in (-0.5, 1.0)
                @test ccall(Libdl.dlsym(handle, :called_terms), Cint, (Cdouble, Cdouble, Ref{Cdouble}),
                            x, mu, output) == 0
                @test output[] ≈ terms(x, mu)
                @test ccall(Libdl.dlsym(handle, :calls_child), Cint, (Cdouble, Cdouble, Ref{Cdouble}),
                            x, mu, output) == 0
                @test output[] ≈ child(x, mu)
            end
            errors = Libdl.dlsym(handle, :called_errors)
            @test ccall(errors, Cint, (Cdouble, Cdouble, Ref{Cdouble}), 3.0, 1.0, output) == 0
            @test output[] ≈ log(2.0) + log(1.0)
            # The second call's operand is negative: its function sets status 4.
            @test ccall(errors, Cint, (Cdouble, Cdouble, Ref{Cdouble}), 3.0, 2.0, output) == 4
            loop = Libdl.dlsym(handle, :called_in_loop)
            for x in ([1.0, 2.0, 3.0], Float64[]), n in (0, 1, 4)
                @test ccall(loop, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}),
                            x, length(x), n, output) == 0
                @test output[] ≈ in_loop(x, n)
            end
            copied = Libdl.dlsym(handle, :called_copies)
            x = [1.0, 2.0, 3.0]
            @test ccall(copied, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, length(x), output) == 0
            @test output[] ≈ copies(x)
            @test x == [1.0, 2.0, 3.0]
            # `b = 0` takes the law's constant arm `0.0`.
            for (name, native) in literals, a in (-1.5, 2.0), b in (0.0, 0.7), n in (0, 3)
                @test ccall(Libdl.dlsym(handle, name), Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}),
                            a, b, n, output) == 0
                @test output[] ≈ native(a, b, n)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "cpp_source translates a method whose source a registered provider supplies" begin
    # Without the provider's answer, a plain method is read from its lowered
    # code, which takes no loop: `provided_clamped`'s is refused.
    try
        PROVIDER_MODE[] = :off
        @test_throws "`provided_clamped` has loops or exception handlers" cpp_source(
            provided_calls; want = :total, name = :provided_calls)
        # A provider returns `nothing` or a `TraceableSource`; anything else
        # is an error, as in `jax_source`, not a silent fallback.
        PROVIDER_MODE[] = :wrong_type
        @test_throws "a provider returns `nothing` or a `TraceableSource`" cpp_source(
            provided_calls; want = :total, name = :provided_calls)
    finally
        PROVIDER_MODE[] = :on
    end
    exceptions = cpp_source(provided_calls; want = :total, name = :provided_calls)
    portable = cpp_source(provided_calls; want = :total, name = :provided_calls, runtime = :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for provided-source checks"
        return
    end
    native = prepare(provided_calls; want = :total)
    mktempdir() do dir
        libraries = map((("exceptions", exceptions, String[]),
                         ("portable", portable, ["-fno-exceptions"]))) do (stem, src, flags)
            file, library = joinpath(dir, stem * ".cpp"), joinpath(dir, stem * "." * Libdl.dlext)
            write(file, src)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
            library
        end
        handles = Libdl.dlopen.(libraries)
        try
            thrown, status = Libdl.dlsym.(handles, :provided_calls)
            output = Ref(-99.0)
            # Both arms of `provided_tail`, loops of two lengths, and
            # `provided_and_traced`'s recorded `2.0 * x`, not the provider's `3.0 * x`.
            for x in ([0.5, 2.0, 4.0], [-1.0, 3.0]), s in (-2.0, 0.5), cap in (1.0, 3.5)
                expected = native(x, s, cap)
                @test expected ≈ provided_tail(x[1], s) + provided_clamped(x, cap) + 2.0 * s
                @test ccall(thrown, Cdouble, (Ptr{Cdouble}, Int64, Cdouble, Cdouble),
                            x, length(x), s, cap) ≈ expected
                @test ccall(status, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ref{Cdouble}),
                            x, length(x), s, cap, output) == 0
                @test output[] ≈ expected
            end
        finally
            foreach(Libdl.dlclose, handles)
        end
    end
end

@testset "cpp_source binds keyword arguments as Julia's keyword sorter does" begin
    # Required keywords, declared types and unknown keywords, as Julia checks them.
    @test_throws "required keyword `k` is missing" cpp_source(keyword_missing; want = :y)
    @test_throws "keyword `k` of `provided_keywords` must have type Int" cpp_source(
        keyword_mistyped; want = :y)
    @test_throws "has no keyword width" cpp_source(keyword_unknown; want = :y)
    # A source without keyword formals cannot take the call's keywords.
    @test_throws "declares no keywords; the call passes z" cpp_source(keyword_undeclared; want = :y)
    # Keyword formals are written as after the `;`, and named once.
    @test TraceableSource((:x,), :x, @__MODULE__; keywords = (:(k = 1),)).keywords == (Expr(:kw, :k, 1),)
    @test_throws "keyword formals as Julia writes them" TraceableSource(
        (:x,), :x, @__MODULE__; keywords = (:(f(k)),))
    @test_throws "keyword name `x` twice, or as an argument name too" TraceableSource(
        (:x,), :x, @__MODULE__; keywords = (:x,))

    exceptions = cpp_source(keyword_calls; want = :total, name = :keyword_calls)
    portable = cpp_source(keyword_calls; want = :total, name = :keyword_calls, runtime = :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for keyword-call checks"
        return
    end
    native = prepare(keyword_calls; want = :total)
    mktempdir() do dir
        libraries = map((("exceptions", exceptions, String[]),
                         ("portable", portable, ["-fno-exceptions"]))) do (stem, src, flags)
            file, library = joinpath(dir, stem * ".cpp"), joinpath(dir, stem * "." * Libdl.dlext)
            write(file, src)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
            library
        end
        handles = Libdl.dlopen.(libraries)
        try
            thrown, status = Libdl.dlsym.(handles, :keyword_calls)
            output = Ref(-99.0)
            # Both clamps of the loop, a default that reads an earlier keyword,
            # and loops of each length.
            for x in ([0.5, 2.0], [-1.5]), s in (-0.7, 0.4), lo in (-0.5, 0.25), k in (1, 3)
                expected = native(x, s, lo, k)
                @test expected ≈ keyword_expected(x, s, lo, k)
                @test ccall(thrown, Cdouble, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Int64),
                            x, length(x), s, lo, k) ≈ expected
                @test ccall(status, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Int64, Ref{Cdouble}),
                            x, length(x), s, lo, k, output) == 0
                @test output[] ≈ expected
            end
        finally
            foreach(Libdl.dlclose, handles)
        end
    end
end

end
