module CppEvalpolyTests

# `evalpoly(x, p)` and `muladd(x, y, z)` in `cpp_source`, both runtimes
# (src/cpp_base_operations.jl). LogExpFunctions' `logcosh` evaluates its
# kernel as `evalpoly(x², p)` with a tuple of twelve Float64 (six Float32)
# coefficients, and RKPPL's LKJ density takes `logcosh` of every unconstrained
# coordinate (`_ppl_lkj_logdiagonal`), so the C++ export of any model with a
# correlated group-level term stopped with "call to `evalpoly` with types
# Any[Float64, NTuple{12, Float64}] has no C++ translation or captured source
# yet" (snag cpp-source-of-ev-1648cfce). Of a tuple, the call is Base's
# generated Horner expression, fixed by the tuple's type; of a vector, a loop
# over its runtime length. Each compiled entry is compared with the native
# kernel on the same inputs. The gradient checks run where
# `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin, as in
# test_cpp_first_last.jl.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source
using LogExpFunctions: logcosh

# Both of `logcosh`'s branches: the polynomial kernel below 0.7373046875 and
# `abs(x) + log1pexp(-2abs(x)) - log(2)` from there on, whose irrational
# `logtwo` keeps a Float32 operand's type from 0.2.121 (snag
# cpp-irrational-b-5e58a12b). Float32's kernel has six coefficients.
@kernel ep_logcosh(x::Float64) = begin
    total = logcosh(x)
end
@kernel ep_logcosh32(x::Float32) = begin
    total = logcosh(x)
end
@kernel ep_tuple32(x::Float32) = begin
    total = evalpoly(x, (1.0f0, -0.5f0, 0.25f0))
end
# Authored coefficients: floats, mixed integer and float (each `muladd`
# promotes), integers at an integer, one coefficient, and coefficients that
# are inputs.
@kernel ep_tuple(x::Float64) = begin
    total = evalpoly(x, (1.0, -0.5, 0.25, 2.0))
end
@kernel ep_mixed(x::Float64) = begin
    total = evalpoly(x, (1, 2.5, 3))
end
@kernel ep_integer(k::Int64) = begin
    total = evalpoly(k, (3, -2, 1))
end
@kernel ep_single(x::Float64) = begin
    total = evalpoly(x, (2.5,))
end
@kernel ep_inputs(x::Float64, a::Float64, b::Float64) = begin
    total = evalpoly(x * x, (a, b, a * b))
end
# Coefficients in a vector of runtime length; none is Julia's BoundsError.
@kernel ep_vector(x::Float64, c::Vector{Float64}) = begin
    total = evalpoly(x, c)
end
# A plate cell that is exactly `evalpoly(x, c)` over shared coefficients,
# which native lowering evaluates coefficient-outer (test_authored_plate_chains_ad.jl).
@kernel ep_plate_vector(xs::Vector{Float64}, c::Vector{Float64}) = begin
    ys = plate(xs) do x
        evalpoly(x, c)
    end
    total = sum(abs2, ys)
end
# `muladd` itself, of floats and of an integer promoted to Float64 first.
@kernel ep_muladd(x::Float64, k::Int64) = begin
    total = muladd(x, k, 1.5) + muladd(k, k, 2)
end
# `logcosh` of each cell of a plate, and of each entry in a helper's loop, the
# shape of RKPPL's `_ppl_lkj_logdiagonal`.
@kernel ep_cells(u::Vector{Float64}) = begin
    lp = plate(u) do v
        logcosh(v)
    end
    total = sum(lp)
end
@traceable function ep_running(u)
    out = zeros(Float64, length(u))
    s = 0.0
    for p in eachindex(u)
        s = s - logcosh(u[p])
        out[p] = s
    end
    out
end
@kernel ep_loop(u::Vector{Float64}) = begin
    y = ep_running(u)
end
# Not translated: a complex `x` (Base evaluates it by another recurrence), and
# a vector whose element type Base's loop leaves after its first step.
@kernel ep_complex(x::Float64) = begin
    total = real(evalpoly(complex(x, 1.0), (1.0, 2.0)))
end
@kernel ep_promoting(x::Float64, c::Vector{Int64}) = begin
    total = evalpoly(x, c)
end

# (kernel, C name, input types, output type).
const ENTRIES = (
    (ep_logcosh, :ep_logcosh, (Float64,), Float64),
    (ep_logcosh32, :ep_logcosh32, (Float32,), Float32),
    (ep_tuple32, :ep_tuple32, (Float32,), Float32),
    (ep_tuple, :ep_tuple, (Float64,), Float64),
    (ep_mixed, :ep_mixed, (Float64,), Float64),
    (ep_integer, :ep_integer, (Int64,), Int64),
    (ep_single, :ep_single, (Float64,), Float64),
    (ep_inputs, :ep_inputs, (Float64, Float64, Float64), Float64),
    (ep_vector, :ep_vector, (Float64, Vector{Float64}), Float64),
    (ep_plate_vector, :ep_plate_vector, (Vector{Float64}, Vector{Float64}), Float64),
    (ep_muladd, :ep_muladd, (Float64, Int64), Float64),
    (ep_cells, :ep_cells, (Vector{Float64},), Float64),
    (ep_loop, :ep_loop, (Vector{Float64},), Vector{Float64}),
)
want(T) = T <: Vector ? :y : :total
ctype(T) = T === Float64 ? "double" : T === Float32 ? "float" : lowercase(string(T)) * "_t"

# The exception runtime's errors as statuses, so that both runtimes report one.
const CHECKED_RUNTIME = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::out_of_range&) { return 3; }
  catch (...) { return 99; }
}
"""
function checked_wrapper(name, inputs, output)
    params, args = String[], String[]
    for (k, T) in enumerate(inputs)
        if T <: Vector
            append!(params, ["const $(ctype(eltype(T)))* x$k", "int64_t n$k"])
            append!(args, ["x$k", "n$k"])
        else
            push!(params, "$(ctype(T)) x$k"); push!(args, "x$k")
        end
    end
    if output <: Vector
        E = ctype(eltype(output))
        append!(params, ["$E* out", "int64_t capacity", "int64_t* count"])
        call = "*count = $name($(join([args; "out"; "capacity"], ", ")));"
    else
        push!(params, "$(ctype(output))* out")
        call = "*out = $name($(join(args, ", ")));"
    end
    "extern \"C\" int checked_$name($(join(params, ", "))) {\n  return rk_checked([&] { $call });\n}\n"
end

# `call(Val(name), fn, args...)` gives `(status, value)`: the value is
# `nothing` unless the status is 0. ccall's types must be literal, so each
# signature gets its own method.
for (_, name, inputs, output) in ENTRIES
    params = [Symbol(:x, k) for k in eachindex(inputs)]
    types, args = Any[], Any[]
    for (x, T) in zip(params, inputs)
        if T <: Vector
            append!(types, [:(Ptr{$(eltype(T))}), :Int64]); append!(args, [x, :(length($x))])
        else
            push!(types, T); push!(args, x)
        end
    end
    body = if output <: Vector
        E = eltype(output)
        quote
            out, count = Vector{$E}(undef, 64), Ref(Int64(-1))
            status = ccall(fn, Cint, ($(types...), Ptr{$E}, Int64, Ref{Int64}), $(args...), out, 64, count)
            status, status == 0 ? out[1:count[]] : nothing
        end
    else
        quote
            out = Ref{$output}(zero($output))
            status = ccall(fn, Cint, ($(types...), Ref{$output}), $(args...), out)
            status, status == 0 ? out[] : nothing
        end
    end
    @eval call(::Val{$(QuoteNode(name))}, fn, $(params...)) = $body
end

const PREPARED = IdDict{Any,Any}()
native(spec, out, args...) = get!(() -> prepare(spec; want = out), PREPARED, spec)(args...)
function expected_of(spec, out, args...)
    try
        native(spec, out, args...)
    catch err
        err isa BoundsError || rethrow()
        err
    end
end
# Julia's `muladd` may round once or twice, and so may the C++ compiler's
# `x * y + z`: the values agree to a few rounding errors of the result.
close_to(a, b) = isfinite(b) ? isapprox(a, b; rtol = 8eps(typeof(b)), atol = 8eps(typeof(b))) : isequal(a, b)
agrees(a, b) = b isa AbstractFloat ? (typeof(a) === typeof(b) && close_to(a, b)) :
    b isa AbstractVector ? (typeof(a) === typeof(b) && all(close_to.(a, b))) : isequal(a, b)

function check(fn, spec, name, output, args...)
    expected = expected_of(spec, want(output), args...)
    status, value = call(Val(name), fn, args...)
    ok = expected isa BoundsError ? status == 3 : status == 0 && agrees(value, expected)
    ok || @info "C++ and native differ" name args expected status value
    @test ok
end

# Each side of `logcosh`'s threshold, at it, in both tails, at signed zero
# and at the non-finite values.
const XS = (-Inf, -40.0, -0.7373046875, prevfloat(-0.7373046875), -0.5, -1e-3, -0.0, 0.0, 1e-8, 0.3,
            prevfloat(0.7373046875), 0.7373046875, 0.75, 2.0, 30.0, Inf, NaN)
const US = (Float64[], [0.25], [-0.4, 0.1, 0.9, -2.5, 0.0, 0.7373046875], [0.01 * k - 0.6 for k in 1:40])
const COEFFICIENTS = (Float64[], [2.5], [1.0, -0.5, 0.25, 2.0], [0.1 * k for k in 1:30])

@testset "cpp_source: evalpoly and muladd" begin
    @test_throws r"`evalpoly` at a ComplexF64 is not translated yet" cpp_source(ep_complex; want = :total)
    @test_throws r"changes its result's type between Julia's first and later steps" cpp_source(
        ep_promoting; want = :total, runtime = :portable)
    # A tuple's Horner steps are its own structure: no loop, and twelve
    # coefficients are twelve reads of the tuple.
    source = cpp_source(ep_logcosh; want = :total, name = :ep_logcosh, runtime = :portable)
    @test count("std::get<", source) >= 12
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(spec; want = want(output), name, runtime) for (spec, name, _, output) in ENTRIES]
        runtime === :exceptions &&
            push!(sources, CHECKED_RUNTIME, (checked_wrapper(name, inputs, output) for (_, name, inputs, output) in ENTRIES)...)
        mktempdir() do dir
            source, library = joinpath(dir, "evalpoly.cpp"), joinpath(dir, "evalpoly." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                fn(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                @testset "$runtime" begin
                    for x in XS
                        check(fn(:ep_logcosh), ep_logcosh, :ep_logcosh, Float64, x)
                        check(fn(:ep_logcosh32), ep_logcosh32, :ep_logcosh32, Float32, Float32(x))
                        isfinite(x) || continue
                        check(fn(:ep_tuple32), ep_tuple32, :ep_tuple32, Float32, Float32(x))
                        for f in (:ep_tuple, :ep_mixed, :ep_single)
                            check(fn(f), getfield(@__MODULE__, f), f, Float64, x)
                        end
                        check(fn(:ep_inputs), ep_inputs, :ep_inputs, Float64, x, 0.5, -1.25)
                        check(fn(:ep_muladd), ep_muladd, :ep_muladd, Float64, x, 7)
                        for c in COEFFICIENTS
                            check(fn(:ep_vector), ep_vector, :ep_vector, Float64, x, c)
                        end
                    end
                    for k in (-5, 0, 1, 3, 1_000_000)
                        check(fn(:ep_integer), ep_integer, :ep_integer, Int64, k)
                    end
                    for u in US
                        check(fn(:ep_cells), ep_cells, :ep_cells, Float64, u)
                        check(fn(:ep_loop), ep_loop, :ep_loop, Vector{Float64}, u)
                        for c in COEFFICIENTS
                            check(fn(:ep_plate_vector), ep_plate_vector, :ep_plate_vector, Float64, u, c)
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source: the gradient through logcosh and evalpoly" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    source = cpp_source(ep_cells; want = :total, name = :ep_cells, runtime = :portable, gradient = :u) *
             cpp_source(ep_vector; want = :total, name = :ep_vector, runtime = :portable, gradient = :c)
    mktempdir() do dir
        file, ll, ell = (joinpath(dir, "grad" * ext) for ext in (".cpp", ".ll", ".e.ll"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        log = joinpath(dir, "enzyme.log")
        ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
                              stderr = log))
        ok || error("static Enzyme failed:\n" * read(log, String))
        library = joinpath(dir, "grad." * Libdl.dlext)
        run(`$opt -passes=default\<O2\> $ell -o $(joinpath(dir, "grad.bc"))`)
        run(`$clang -shared -fPIC $(joinpath(dir, "grad.bc")) -o $library`)
        handle = Libdl.dlopen(library)
        try
            cells, vector = Libdl.dlsym(handle, :ep_cells_gradient), Libdl.dlsym(handle, :ep_vector_gradient)
            # d logcosh(u) / du = tanh(u), on both sides of the threshold.
            for u in US[2:end]
                value, du = Ref(NaN), fill(NaN, length(u))
                @test ccall(cells, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                            u, length(u), value, du) == 0
                @test value[] ≈ native(ep_cells, :total, u)
                @test du ≈ tanh.(u)
            end
            # d evalpoly(x, c) / dc[k] = x^(k - 1).
            for x in (-0.5, 0.0, 1.5), c in COEFFICIENTS[2:end]
                value, dc = Ref(NaN), fill(NaN, length(c))
                @test ccall(vector, Cint, (Float64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                            x, c, length(c), value, dc) == 0
                @test value[] ≈ native(ep_vector, :total, x, c)
                @test dc ≈ [x^(k - 1) for k in eachindex(c)]
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
