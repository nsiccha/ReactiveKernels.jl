module CppLoopIdiomsTests

# Idioms of one-pass loops over a series that `cpp_source` refused until
# 0.2.97: a loop under `@inbounds` or `@simd`, `isless` of numbers, and a named
# tuple type called on a tuple. Each emitted kernel is compiled and compared
# with the native `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, cpp_entry, CppEmissionError

# Every kernel takes a vector `x`, a number `n` and integers `k`, and gives a
# vector of numbers.
const BOTH = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]  # the exception runtime refuses a tuple holding an array
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

# Loops under `@inbounds` and `@simd`, which change no value: the translation
# checks every index, and no loop here reads outside its array.
@traceable function inbounds_sum(x)
    s = 0.0
    @inbounds for i in 2:length(x)
        s += x[i]
    end
    s
end
@traceable function simd_scaled(x, c)
    out = zeros(length(x))
    @inbounds @simd for i in eachindex(x)
        out[i] = c * x[i]
    end
    out
end
@traceable function qualified_block(x)
    s = 0.0
    m = -Inf
    Base.@inbounds begin
        for v in x
            s += v
        end
        for i in eachindex(x)
            @inbounds m = max(m, x[i])
        end
    end
    [s, m]
end
@traceable function inbounds_while(x)
    i = 1
    s = 0.0
    @inbounds while i <= length(x) && x[i] < 1.75
        s += x[i]
        i += 1
    end
    [s, 1.0 * i]
end
@traceable function guarded_sum(x)
    s = 0.0
    for i in eachindex(x)
        x[i] > 0 && @inbounds s += x[i]
    end
    s
end
@form BOTH inbounds_loop [inbounds_sum(x)]
@form BOTH inbounds_guarded [guarded_sum(x)]
@form BOTH simd_loop simd_scaled(x, 1.0 * n)
@form BOTH inbounds_block qualified_block(x)
@form BOTH inbounds_while_loop inbounds_while(x)
@form BOTH inbounds_in_kernel begin
    s = 0.0
    if n > 0
        @inbounds for i in eachindex(x)
            s += i * x[i]
        end
    end
    [s]
end

# `isless` in Julia's order: NaN after every number, -0.0 before 0.0, an
# integer and a float compared exactly.
@traceable function isless_peak(x)
    peak = 1
    for i in 2:length(x)
        if isless(x[peak], x[i])
            peak = i
        end
    end
    peak
end
@traceable function ordered_pairs(x, k)
    out = zeros(length(x) * (length(x) + 2 * length(k)))
    j = 0
    for a in x
        for b in x
            j += 1
            out[j] = isless(a, b) ? 1.0 : 0.0
        end
        for c in k
            out[j + 1] = isless(a, c) ? 1.0 : 0.0
            out[j + 2] = isless(c, a) ? 1.0 : 0.0
            j += 2
        end
    end
    out
end
@form BOTH peak [1.0 * isless_peak(x)]
@form BOTH pairs ordered_pairs(x, k)
@form BOTH first_and_last [isless(x[1], x[end]) ? 1.0 : 0.0, isless(n, k[1]) ? 1.0 : 0.0]

# A named tuple type called on a tuple: the record the literal gives, its
# values converted to the field types, or Julia's error for another length.
const NT = NamedTuple{(:a, :b),NTuple{2,Float64}}
@traceable typed_record(x) = NT((x[1], x[2]))
@traceable names_record(x, n) = NamedTuple{(:a, :b)}((x[1], n))
@traceable converted_record(x, n) = NamedTuple{(:a, :b),Tuple{Float64,Float64}}((n, x[1]))
@traceable integer_record(x) = NamedTuple{(:i,),Tuple{Int64}}((x[1],))
@traceable short_record(x) = NamedTuple{(:a, :b),Tuple{Float64,Float64}}((x[1],))
@traceable short_names_record(x) = NamedTuple{(:a, :b)}((x[1],))
@form BOTH typed (r = typed_record(x); [r.a, r.b])
@form BOTH typed_in_kernel (r = NT((x[2], 2.0 * x[1])); [r.b - r.a])
@form BOTH names_only (r = names_record(x, n); [r.a + r.b, 1.0 * r.b])
@form BOTH converted (r = converted_record(x, n); [r.a, r.b])
@form BOTH to_integer (r = integer_record(x); [1.0 * r.i])
@form BOTH too_few [n > 1 ? short_record(x).a : -1.0]
@form BOTH too_few_names [n > 1 ? short_names_record(x).a : -1.0]
@form PORTABLE vector_field (r = NamedTuple{(:v, :c)}((x, n)); r.v .* r.c)

# `isless` of anything but numbers stays refused.
@form REFUSED vectors_isless [isless(x, x) ? 1.0 : 0.0]

# One loss reading `x` through each idiom, for the ordinary reverse.
@kernel idioms_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = begin
        r = typed_record(x)
        inbounds_sum(x) * r.a + r.b * x[isless_peak(x)] + sum(abs2, simd_scaled(x, 2.0))
    end
end

# The reported shape: one helper per kernel, its value the kernel's result.
@kernel peak_entry(x::Vector{Float64}) = begin y::Float64 = 1.0 * isless_peak(x); return y end
@kernel sum_entry(x::Vector{Float64}) = begin y::Float64 = inbounds_sum(x); return y end
@kernel record_entry(x::Vector{Float64}) = begin y::NT = typed_record(x); return y end

const CASES = [([NaN, -0.0, 0.0, 1.5, -Inf, Inf, 2.0, -1.0], 2, [0, 2, -1]), ([1.0, 2.0, 3.0], 1, [3]),
               ([2.0, 1.0], 3, [1]), ([-0.0, 0.0], 0, [0]), ([0.0, -0.0], -1, [0]), ([1.0], 2, [1]),
               (Float64[], 0, [0]), ([NaN, NaN], 4, [5])]

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::InexactError) = 7
status_of(::ErrorException) = 10
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 7; }
  catch (const std::runtime_error&) { return 10; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

function entry(fn, x, n, k)
    out, len = fill(-99.0, 128), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 128, len)
    status, status == 0 ? out[1:len[]] : nothing
end

@testset "C++ loop idioms" begin
    @testset "refused: $name ($runtime)" for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end

    # A loop under a macro stays a runtime loop over the data.
    @testset "loops stay loops ($runtime)" for runtime in (:portable, :exceptions)
        @test occursin("for (", cpp_source(inbounds_loop; want = :result, name = :inbounds_loop, runtime))
        @test occursin("for (", cpp_source(simd_loop; want = :result, name = :simd_loop, runtime))
        @test occursin("while (", cpp_source(inbounds_while_loop; want = :result, name = :inbounds_while_loop, runtime))
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    # The reported entries: each helper alone, with its value as the result.
    @testset "cpp_entry of a helper" begin
        for spec in (peak_entry, sum_entry, record_entry)
            @test cpp_entry(spec; types = (Vector{Float64},), name = :k) isa ReactiveKernels.CppEntry
        end
    end

    @testset "static Enzyme gradients" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            mktempdir() do dir
                unit, primal, reverse, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                write(unit, cpp_source(idioms_loss; want = :result, name = :idioms_loss, runtime = :portable,
                                       gradient = :x))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    native = prepare(idioms_loss; want = :result)
                    for (x, n, k) in (([0.5, 1.5, -0.25], 1, [1]), ([2.0, -1.0], 2, Int64[]), ([-0.0, 0.0, 3.0], 0, [2]))
                        expected = zero(x)
                        Enzyme.autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(n), Const(k))
                        value, slopes = Ref(NaN), fill(NaN, length(x))
                        status = ccall(Libdl.dlsym(handle, :idioms_loss_gradient), Cint,
                                       (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ref{Float64}, Ptr{Float64}),
                                       x, length(x), n, k, length(k), value, slopes)
                        @test status == 0 && value[] ≈ native(x, n, k)
                        @test slopes ≈ expected
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
