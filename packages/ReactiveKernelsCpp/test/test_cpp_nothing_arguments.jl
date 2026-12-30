module CppNothingArgumentsTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

# A recorded helper whose formal holds `nothing`, in C++ (snag
# `cpp-source-binds-ca8492fc`): a keyword's `nothing` default, the keyword
# passed explicitly, an unused keyword and a positional `nothing`. Before,
# `cpp_source` bound the formal as `auto rk_d = ;`, which no C++ compiler
# accepts. `nothing` holds no bits and a translated reading of it only tests
# its type, so it binds no C++ local and the test picks its arm while
# translating.
@traceable nothing_keyword(x; d = nothing) = d isa Nothing ? x : 2x
@traceable nothing_positional(x, d) = d isa Nothing ? x : 2x
@traceable nothing_unused(x; d = nothing) = x

# The tests Julia code writes for an optional argument: `===`, `!==` and
# `isnothing`, decided for a `nothing` and for a value alike, as a fixed
# domain or a grouping keyword defaults to `nothing`.
@traceable nothing_domain(x; domain = nothing) =
    domain === nothing ? x : (x - first(domain)) / (last(domain) - first(domain))
@traceable nothing_scaled(x; by = nothing) = isnothing(by) ? x : x * by
@traceable nothing_shifted(x; s = nothing) = s !== nothing ? x + s : x

# A local holding `nothing`, read by another local and by the statement form
# of a decided conditional, whose taken arm defines `y` after it.
@traceable function nothing_local(x)
    d = nothing
    e = d
    if e === nothing
        y = x + 1.0
    else
        y = x
    end
    y
end
# Both arms of a runtime conditional assign `nothing`: the local is `nothing`
# after it, still without storage. Julia's `==` of `nothing` is `===`.
@traceable function nothing_arms(x)
    if x > 0
        d = nothing
    else
        d = nothing
    end
    d == nothing ? x : 2x
end

# The check has its own output in the plan. Its two readers need its type
# and the check must still run before either uses the argument.
@traceable function nothing_check(x)
    x >= -2.0 || throw(ArgumentError("x is below -2"))
    nothing
end
@kernel nothing_checked(x::Float64) = begin
    checked = nothing_check(x)
    y = nothing_positional(x, checked) + nothing_positional(2x, checked)
end

@kernel nothing_default(x::Float64) = begin
    y = nothing_keyword(x)
end
@kernel nothing_given(x::Float64) = begin
    y = nothing_positional(x, nothing)
end
@kernel nothing_ignored(x::Float64) = begin
    y = nothing_unused(x)
end
@kernel nothing_passed(x::Float64) = begin
    y = nothing_keyword(x; d = nothing)
end
# The same helper called with `nothing` and with a value: each call takes
# its own arm.
@kernel nothing_mixed(x::Float64, b::Float64) = begin
    y = nothing_keyword(x) + nothing_keyword(x; d = b) + nothing_positional(x, b)
end
@kernel nothing_tests(x::Float64, lo::Float64, hi::Float64, b::Float64) = begin
    y = nothing_domain(x) + nothing_domain(x; domain = (lo, hi)) +
        nothing_scaled(x) + nothing_scaled(x; by = b) +
        nothing_shifted(x) + nothing_shifted(x; s = b)
end
@kernel nothing_locals(x::Float64) = begin
    y = nothing_local(x) + nothing_arms(x)
end

# A tuple or named tuple holds `nothing` as a C++ `nullptr` (0.2.14 and later,
# snag `cpp-nothing-tupl-cf33a68f`). The value beside it is read as from any
# tuple. A `nothing` read back by index, by name, by destructuring or in a
# helper the tuple is passed to is again decided by its type alone.
@traceable nothing_paired(x; d = nothing) = first((x, d))
@traceable function nothing_field(x; d = nothing)
    t = (x, d)
    t[2] === nothing ? t[1] : 2x
end
@traceable function nothing_destructured(x; d = nothing)
    a, b = (x, d)
    b isa Nothing ? a : 2a
end
@traceable function nothing_named(x; d = nothing)
    t = (optional = d, value = x)
    isnothing(t.optional) ? t.value : 2x
end
@traceable nothing_second(t) = isnothing(t[2]) ? t[1] : 2t[1]
@kernel nothing_tuple(x::Float64) = begin
    y = nothing_paired(x)
end
@kernel nothing_tuple_reads(x::Float64) = begin
    y = nothing_field(x) + nothing_destructured(x) + nothing_named(x)
end
# The same callee given a tuple with a `nothing` and one with a value.
@kernel nothing_tuple_passed(x::Float64, b::Float64) = begin
    y = nothing_second((x, nothing)) + nothing_second((x, b))
end

# Any other reading of `nothing` has no C++ value to read, as native Julia has
# no method for it: emission refuses and names the call.
@traceable nothing_added(x; d = nothing) = x + d
@kernel nothing_arithmetic(x::Float64) = begin
    y = nothing_added(x)
end
@traceable nothing_tuple_added(x; d = nothing) = sum_fields((x, d))
@traceable sum_fields(t) = t[1] + t[2]
@kernel nothing_tuple_arithmetic(x::Float64) = begin
    y = nothing_tuple_added(x)
end

function compiled(f, sources, runtime)
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O1 -Wall -Werror -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "A plan forwards a portable Nothing input" begin
    g = Graph()
    n = value!(g, :n, Nothing)
    forwarded = value!(g, :forwarded, Nothing)
    y = value!(g, :y, Bool)
    add!(g, n => forwarded, identity)
    add!(g, forwarded => y, isnothing)
    p = plan(g; have = (n,), want = (y,))
    @test prepare(p)(nothing) === true
    source = cpp_source(p; name = :forward_nothing, runtime = :portable)
    # A bare input name as a statement fails with -Werror=unused-value.
    @test !occursin(r"(?m)^\s*rk_n\s*;", source)
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to call the emitted function"
    else
        wrapper = """
        extern "C" int check_forwarded() {
          forward_nothing_inputs input{};
          forward_nothing_outputs output{};
          const int status = forward_nothing(&input, &output);
          return status == 0 && output.rk_y;
        }
        """
        compiled([source, wrapper], :portable) do handle
            @test ccall(Libdl.dlsym(handle, :check_forwarded), Cint, ()) == 1
        end
    end
end

# A scalar result: the portable runtime's status and value, or the exception
# runtime's value (status 0). `ccall` takes its argument types literally.
function scalar_call(handle, name, runtime, args)
    f = Libdl.dlsym(handle, name)
    argtypes = ntuple(_ -> Cdouble, length(args))
    if runtime === :portable
        out = Ref(NaN)
        status = @eval ccall($f, Cint, ($(argtypes...), Ref{Cdouble}), $(args...), $out)
        return status, out[]
    end
    0, @eval ccall($f, Cdouble, ($(argtypes...),), $(args...))
end

const ENTRIES = (
    (:nothing_default, nothing_default), (:nothing_given, nothing_given),
    (:nothing_ignored, nothing_ignored), (:nothing_passed, nothing_passed),
    (:nothing_mixed, nothing_mixed), (:nothing_tests, nothing_tests),
    (:nothing_locals, nothing_locals), (:nothing_tuple, nothing_tuple),
    (:nothing_tuple_reads, nothing_tuple_reads), (:nothing_tuple_passed, nothing_tuple_passed),
    (:nothing_checked, nothing_checked),
)

@testset "C++ of a helper whose formal or local holds nothing" begin
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(kernel; want = :y, name, runtime) for (name, kernel) in ENTRIES]
        # No C++ local holds a `nothing`, and no declaration is left without a value.
        @test all(source -> !occursin(r"=\s*;", source), sources)
        @test !occursin("rk_d ", sources[1]) && !occursin("rk_d ", sources[2])
        # A decided test emits only its taken arm: a `nothing` takes `x` and
        # leaves out `2x`, which the calls given a value emit, once each.
        doubled(source) = count("int64_t(2)", source)
        @test doubled(sources[1]) == doubled(sources[2]) == doubled(sources[4]) == 0
        @test doubled(sources[5]) == 2
        for (kernel, pattern) in ((nothing_arithmetic, "`+` of `nothing`"), (nothing_tuple_arithmetic, "`+` of `nothing`"))
            error = try
                cpp_source(kernel; want = :y, name = :refused, runtime)
                nothing
            catch e
                e
            end
            @test error isa CppEmissionError && occursin(pattern, error.message)
        end
        Sys.which("c++") === nothing && (@test_skip "a C++17 compiler is needed to call the emitted functions"; continue)
        if runtime === :exceptions
            push!(sources, """
            extern "C" int caught_check(double x, double* out) {
              try { *out = nothing_checked(x); return 0; }
              catch (const std::invalid_argument&) { return 1; }
              catch (...) { return 2; }
            }
            """)
        end
        compiled(sources, runtime) do handle
            checked = runtime === :exceptions ? :caught_check : :nothing_checked
            status, value = scalar_call(handle, checked, :portable, (-3.0,))
            @test status == 1 && isnan(value)
            for x in (-1.5, 0.0, 3.25)
                for (name, kernel) in ENTRIES
                    args = kernel === nothing_mixed || kernel === nothing_tuple_passed ? (x, 0.75) :
                           kernel === nothing_tests ? (x, -2.0, 4.0, 0.75) : (x,)
                    @test scalar_call(handle, name, runtime, args) == (0, prepare(kernel; want = :y)(args...))
                end
            end
        end
    end
end

end
