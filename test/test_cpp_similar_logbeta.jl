module CppSimilarLogbetaTests

# `similar` of a numerical array, a tuple splatted into a call, a destructuring
# assignment in a plain helper, and SpecialFunctions' `logabsgamma`,
# `logabsbeta` and what calls it (`logbeta`, `beta`), which need the two before:
# all refused by `cpp_source` until 0.2.141 (snag `cpp-source-simil-969733fe`). Each kernel is
# compiled in both runtimes and compared with the native `prepare` of the same
# kernel, its errors with Julia's. Static Enzyme gradients run when
# `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin (with clang++-21 and
# opt-21); `RK_CPP_BOOST_INCLUDE` names Boost's headers for their `digamma`.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError
import SpecialFunctions
using SpecialFunctions: beta, logbeta, logabsbeta, logabsgamma, digamma
include("cpp_test_helpers.jl")

# Julia leaves the entries of a new array undefined, so every kernel writes
# each entry it reads.
const SIMILAR = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]  # a tuple of arrays, which the exceptions runtime holds none of
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(v::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

# The snag's reproducer: a length that is data.
@form SIMILAR sized begin
    w = similar(v, n)
    for j in 1:n
        w[j] = 2.0 * j
    end
    w
end
@form SIMILAR same_shape begin
    w = similar(v)
    for j in eachindex(w)
        w[j] = v[j] + 1.0
    end
    w
end
# An element type of its own, which each stored value converts to.
@form SIMILAR typed begin
    w = similar(v, Int64, n)
    for j in 1:n
        w[j] = v[1] * j
    end
    1.0 .* w
end
@form SIMILAR typed_shape begin
    w = similar(v, Bool)
    for j in eachindex(w)
        w[j] = v[j] > 0
    end
    1.0 .* w
end
# The element type of an integer vector or a range is an integer.
@form SIMILAR integers begin
    w = similar(k, n)
    r = similar(1:n)
    for j in 1:n
        w[j] = j
        r[j] = 2 * j
    end
    w ./ 2 .+ r
end
@form SIMILAR matrix_shape begin
    A = reshape(vcat(v, v), length(v), 2)
    B = similar(A)
    for j in 1:2, i in 1:length(v)
        B[i, j] = A[i, j] - i + 10 * j
    end
    B[:]
end
@form SIMILAR matrix_from_vector begin
    B = similar(v, 2, n)
    for j in 1:n, i in 1:2
        B[i, j] = 10.0 * i + j
    end
    B[:]
end
@form SIMILAR shape_tuple begin
    A = reshape(vcat(v, v), length(v), 2)
    B = similar(v, size(A))
    for j in 1:2, i in 1:length(v)
        B[i, j] = 2.0 * A[i, j]
    end
    B[:]
end
@form SIMILAR vector_from_matrix begin
    w = similar(reshape(v, length(v), 1), n)
    for j in 1:n
        w[j] = 1.0 * j
    end
    w
end
@form SIMILAR dotted_operand begin
    w = similar(2.0 .* v)
    for j in eachindex(w)
        w[j] = v[j]
    end
    w
end
# Only the operand's type is read here, and its bounds error stays.
@form SIMILAR operand_error begin
    w = similar(v[1:n], 1)
    w[1] = 3.0
    w
end
# A helper's recorded source, as a package's provider gives it: the writes
# reach the new vector, never the operand.
@traceable function cumulated(x, ends)
    out = similar(x, ends[end])
    total = 0.0
    for j in eachindex(out)
        total += x[j]
        out[j] = total
    end
    return out
end
@form SIMILAR in_helper vcat(cumulated(v, k), v)

# A tuple splatted into a call, as `loggammadiv`, which `logabsbeta` calls,
# passes its promoted operands: evaluated once, in place among the others.
@traceable weighted(a, b, c) = a + 10 * b + 100 * c
@traceable tail_pair(x, i) = (x[i], x[i + 1])
@traceable ends_pair(x) = (first = x[1], last = x[end])
@traceable splat_promoted(x, i) = weighted(promote(x, i, 2.5f0)...)
@traceable splat_mixed(x, i) = weighted(i, tail_pair(x, i)...) + weighted(tail_pair(x, 1)..., i)
@traceable splat_named(x) = weighted(ends_pair(x)..., 1.0)
@traceable splat_empty(x) = weighted(()..., x[1], 2, 3)
@traceable splat_builtin(x) = max(tail_pair(x, 1)...) - hypot(tail_pair(x, 1)...)
@traceable splat_arrays(x) = sum(vcat((x, 2.0 .* x)...))
@form SIMILAR splat_promote [splat_promoted(v[1], n)]
@form SIMILAR splat_places [splat_mixed(v, n)]
@form SIMILAR splat_fields [splat_named(v), splat_empty(v)]
@form SIMILAR splat_base [splat_builtin(v)]
@form PORTABLE splat_vectors [splat_arrays(v)]

# Plain helpers that destructure a pair, as `logbeta` and `beta` do with what
# `logabsbeta` returns: their lowered code steps through `Base.indexed_iterate`.
both(x, i) = (x[i], 10 * x[i])
function destructured(x, i)
    (a, b) = both(x, i)
    (c,) = both(x, i + 1)
    a - b * c
end
function destructured_arms(x, i)
    if x[i] > 0
        (a, b) = both(x, i)
    else
        (b, a) = both(x, i)
    end
    (p, q, r) = x
    a - 2 * b + p + 3 * q - r
end
@form SIMILAR plain_pairs [destructured(v, n)]
@form SIMILAR plain_arms [destructured_arms(v, n)]

@traceable splat_vector(x) = weighted(x...)
@form REFUSED vector_splat [splat_vector(v)]

@form REFUSED nested_elements [1.0 * length(similar([v, v], n))]
@form REFUSED four_axes [1.0 * length(similar(v, 2, 2, 2, n))]
@form SIMILAR three_axes [1.0 * length(similar(v, 2, 2, n))]
@form REFUSED range_extents [1.0 * length(similar(v, axes(v)))]

const CASES = [([0.5, 2.0, -1.0], 3, [1, 3]), ([1.5, -0.5, 3.0], 1, [2]), ([1.5, -0.5, 3.0], 2, [2]),
               ([4.0, 2.0, -1.0, 8.0], 2, [4]), ([2.0], 0, [1]),
               ([2.0], 5, [2]), ([2.0, 1.0], -1, [0]), (Float64[], 0, Int64[])]

# `logabsbeta` and `logabsgamma` return a value and a sign.
@kernel pairs64(a::Float64, b::Float64) = begin
    result = begin
        (lb, sb) = logabsbeta(a, b)
        (lg, sg) = logabsgamma(a)
        [lb, 1.0 * sb, lg, 1.0 * sg]
    end
end
@kernel pairs32(a::Float32, b::Float32) = begin
    result = begin
        (lb, sb) = logabsbeta(a, b)
        (lg, sg) = logabsgamma(a)
        [lb, 1.0f0 * sb, lg, 1.0f0 * sg]
    end
end
# `logbeta` and `beta` call `logabsbeta` in their own code. `logbeta` throws a
# `DomainError` where the beta function is negative.
@kernel logbetas(a::Float64, b::Float64) = begin
    result = [logbeta(a, b)]
end
@kernel betas(a::Float64, b::Float64) = begin
    result = [beta(a, b)]
end
# Integer and mixed operands compute in their `float`.
@kernel integer_operands(v::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = [logbeta(n, 3), logbeta(n, v[1]), logabsgamma(n)[1]]
end
# Both sides of b = 8, where the library changes formula; a large operand,
# whose log-gammas cancel; poles; negative operands; infinities and NaN.
const OPERANDS = [1e-300, 1e-8, 0.3, 1.0, 2.5, 3.0, 7.999999, 8.0, 8.000001, 25.0, 1e5, 1e10, 1e17,
                  0.0, -0.0, -1e-30, -0.5, -1.5, -2.5, -7.3, -1.0, -2.0, -3.0, -9.0, Inf, -Inf, NaN]

# The only `ArgumentError` here is a negative length's.
status_of(::ArgumentError) = 2
status_of(::BoundsError) = 3
status_of(::DomainError) = 4
status_of(::InexactError) = 7
status_of(err) = throw(err)

# The exceptions runtime throws `std::domain_error` for both a math domain error
# and a value that the conversion's type cannot hold.
const CHECKED = raw"""
#include <cstring>
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::domain_error& e) { return std::strstr(e.what(), "inexact") ? 7 : 4; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::length_error&) { return 2; }
  catch (...) { return 99; }
}
"""
const ARRAY_FORMALS = ("const double* v, int64_t nv, int64_t n, const int64_t* k, int64_t nk", "v, nv, n, k, nk")
scalar_formals(T) = ("$T a, $T b", "a, b")
checked(name, (formals, names), T = "double") = """
extern "C" int checked_$name($formals, $T* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name($names, out, capacity); });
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
function entry(fn, v::Vector{Float64}, n, k)
    out, len = fill(-99.0, 64), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   v, length(v), n, k, length(k), out, 64, len)
    status, status == 0 ? out[1:len[]] : nothing
end
# ccall types must be literal, so each element type gets its own method.
for T in (Float64, Float32)
    @eval function entry(fn, a::$T, b::$T)
        out, len = fill($T(-99), 8), Ref(Int64(-1))
        status = ccall(fn, Cint, ($T, $T, Ptr{$T}, Int64, Ref{Int64}), a, b, out, 8, len)
        status, status == 0 ? out[1:len[]] : nothing
    end
end

native_result(native, args...) = try native(deepcopy(args)...) catch err; err end
# The C library's and SpecialFunctions' log-gammas round independently, also
# where they cancel: the allowed error is relative to the largest of them.
agrees(x, y, scale) = isequal(x, y) || isapprox(x, y; rtol = 64eps(typeof(x)), atol = 8eps(typeof(x)) * scale)
function gamma_scale(a, b)
    # The formula above b = 8 subtracts no log-gammas of large operands.
    lo, hi = minmax(a, b)
    terms = lo > 0 && hi > 8 ? (logabsgamma(lo)[1],) : (logabsgamma(a)[1], logabsgamma(b)[1], logabsgamma(a + b)[1])
    maximum(x -> isfinite(x) ? abs(x) : zero(x), terms; init = one(a))
end

# One loss over both formulas, a tie and a new vector of a length that is data.
@kernel beta_loss(x::Vector{Float64}) = begin
    lp = begin
        w = similar(x, length(x) - 1)
        for j in eachindex(w)
            w[j] = logbeta(x[j], x[j + 1])
        end
        s = 0.0
        for j in eachindex(w)
            s += j * w[j]
        end
        s
    end
end

@testset "C++ similar and logbeta" begin
    for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        symbol_name(name) = portable ? name : Symbol(:checked_, name)
        arrays = [SIMILAR; portable ? PORTABLE : []; :integer_operands => integer_operands]
        scalars = [:pairs64 => pairs64, :pairs32 => pairs32, :logbetas => logbetas, :betas => betas]
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in [arrays; scalars]]
        if !portable
            push!(sources, CHECKED, (checked(name, ARRAY_FORMALS) for (name, _) in arrays)...)
            for (name, _) in scalars
                T = name === :pairs32 ? "float" : "double"
                push!(sources, checked(name, scalar_formals(T), T))
            end
        end
        # The kernels share one signature, and few read all of its inputs.
        flags = portable ? ["-fno-exceptions", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Werror"] : ["-Wall", "-Wno-unused-variable"]
        compiled(sources; flags) do symbol
            @testset "$name" for (name, spec) in arrays
                native, fn = prepare(spec; want = :result), symbol(symbol_name(name))
                for (v, n, k) in CASES
                    expected = native_result(native, v, n, k)
                    status, value = entry(fn, v, n, k)
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && length(value) == length(expected) &&
                        all(agrees(x, y, 1.0) for (x, y) in zip(value, expected))
                    same || @info "C++ and native differ" runtime name v n k expected status value
                    @test same
                end
            end
            @testset "$name" for (name, spec) in scalars
                T = name === :pairs32 ? Float32 : Float64
                native, fn = prepare(spec; want = :result), symbol(symbol_name(name))
                for a in T.(OPERANDS), b in T.(OPERANDS)
                    expected = native_result(native, a, b)
                    status, value = entry(fn, a, b)
                    # `beta` is the exponential of the logarithm compared here.
                    scale = gamma_scale(a, b)
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && all(name === :betas ?
                            isequal(x, y) || isapprox(x, y; rtol = 64eps(T) * scale) :
                            agrees(x, y, scale) for (x, y) in zip(value, expected))
                    same || @info "C++ and native differ" runtime name a b expected status value
                    @test same
                end
            end
        end
    end

    @testset "static Enzyme gradients" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        header = "boost/math/special_functions/digamma.hpp"
        boost_flags, boost = cpp_boost(header; compiler = clang)
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        elseif !boost
            @test_skip cpp_boost_skip(header)
        else
            mktempdir() do dir
                unit, primal, reverse, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                write(unit, cpp_source(beta_loss; want = :lp, name = :beta_loss, runtime = :portable, gradient = :x))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $boost_flags -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    native = prepare(beta_loss; want = :lp)
                    for x in ([0.7, 1.3, 1.3, 20.0, 20.0, 3.0, 9.5], [12.0, 0.2], [1e4, 1e-3, 1e4], [2.5, 2.5])
                        # d logbeta(a, b) / da = digamma(a) - digamma(a + b), also at a == b.
                        expected = zero(x)
                        for j in 1:(length(x) - 1)
                            total = digamma(x[j] + x[j + 1])
                            expected[j] += j * (digamma(x[j]) - total)
                            expected[j + 1] += j * (digamma(x[j + 1]) - total)
                        end
                        value, slopes = Ref(NaN), fill(NaN, length(x))
                        status = ccall(Libdl.dlsym(handle, :beta_loss_gradient), Cint,
                                       (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}), x, length(x), value, slopes)
                        @test status == 0 && value[] ≈ native(x)
                        @test slopes ≈ expected rtol = 1e-10
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
