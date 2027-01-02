module CppSeparateRoundingTests

# Julia rounds a product before it is added or subtracted. C++ compilers may
# merge the two into one fused operation where the processor has it, so that
# `a*a - b*b` with `a == b` is a rounding error instead of 0. Every check here
# compiles for this processor and compares with 0 or with Julia's own number.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

const V = Vector{Float64}
@kernel root(a::V, b::V) = begin y = plate(a, b) do s, t; sqrt(s * s - t * t); end end
@kernel conjugate(a::V, b::V) = begin y = imag.(complex.(a, b) .* complex.(a, .-b)) end
@kernel horner(a::V, b::V) = begin y = plate(a, b) do s, t; evalpoly(s, (t, 0.5, -0.25)); end end
# The rounding error of a product where the two are merged, else 0.
@kernel merged(a::V, b::V) = begin y = muladd.(a, b, .-(a .* b)) end
# The portable runtime alone has these two, which include Eigen and sort through the standard library.
@kernel factored(a::Matrix{Float64}) = begin y = rk_cholesky_lower(a); end
@kernel ordered(a::V) = begin y = sort(a); end

const KERNELS = (; root, conjugate, horner, merged)
const A = [1.0 + sin(i) / 3 for i in 1:400]
# On Windows, clang for the MSVC target has other options.
const COMPILERS = unique(realpath, [Sys.which(c) for c in (Sys.iswindows() ? ("g++",) : ("g++", "clang++", "clang++-21"))
                                    if Sys.which(c) !== nothing])
# Code for this processor, so that nothing here can be an illegal instruction.
const NATIVE = Sys.ARCH === :x86_64 ? `-march=native` : ``

fuses(compiler) = occursin(r"__FMA__|__FP_FAST_FMA ", read(pipeline(`$compiler $NATIVE -dM -E -x c++ -`; stdin = devnull), String))
function library(f, compiler, text, runtime)
    mktempdir() do dir
        file, lib = joinpath(dir, "rounding.cpp"), joinpath(dir, "rounding." * Libdl.dlext)
        write(file, text)
        exceptions = runtime === :portable ? `-fno-exceptions` : ``
        run(`$compiler -std=c++17 -O2 $NATIVE $exceptions -Wall -Werror=unknown-pragmas -fPIC -shared $file -o $lib`)
        handle = dlopen(lib)
        try f(handle) finally dlclose(handle) end
    end
end
# One pair per call; NaN where the entry reports an error.
function called(pointer, runtime, a, b)
    map(a, b) do s, t
        x, y, out, n = [s], [t], [NaN], Ref{Int64}(-1)
        if runtime === :portable
            status = ccall(pointer, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                           x, 1, y, 1, out, 1, n)
            status == 0 ? out[1] : NaN
        else
            ccall(pointer, Cint, (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), x, y, out) == 0 ? out[1] : NaN
        end
    end
end
# An exception must not reach Julia.
guarded(name) = """
extern "C" int checked_$name(const double* a, const double* b, double* y) {
  try { $name(a, 1, b, 1, y, 1); return 0; } catch (...) { return 1; }
}
"""
source(runtime) = join([cpp_source(k; want = :y, name = Symbol(:sr_, n), runtime) *
                        (runtime === :portable ? "" : guarded("sr_$n")) for (n, k) in pairs(KERNELS)], "\n")
symbol(runtime, n) = runtime === :portable ? Symbol(:sr_, n) : Symbol(:checked_sr_, n)
without_lines(text) = replace(text, ReactiveKernelsCpp._CPP_SEPARATE_ROUNDING => "", ReactiveKernelsCpp._CPP_COMPILER_ROUNDING => "")

# The caller's own code after a source keeps the compiler's setting.
const OWN = """
extern "C" double sr_own(double a, double b) { return a * a - b * b; }
"""

# GCC inlines no function of a header that stands inside the lines into the caller's own code.
@testset "the lines are around the code and not around headers, $runtime" for runtime in (:portable, :exceptions)
    on, off = ReactiveKernelsCpp._CPP_SEPARATE_ROUNDING, ReactiveKernelsCpp._CPP_COMPILER_ROUNDING
    for k in (runtime === :portable ? (KERNELS..., factored, ordered) : values(KERNELS))
        text = cpp_source(k; want = :y, name = :headers, runtime)
        inside = [first(split(part, off; limit = 2)) for part in split(text, on)[2:end]]
        @test length(inside) == count(off, text) > 1
        @test !any(contains(r"^\s*#\s*include"m), inside)
        @test occursin("headers(", last(inside))
        k === factored && @test occursin("#include <Eigen/Core>", text)
    end
end

isempty(COMPILERS) && @info "No C++ compiler: nothing here was compiled."
@testset "products round on their own ($(basename(compiler)), $runtime)" for compiler in COMPILERS, runtime in (:portable, :exceptions)
    text = source(runtime) * OWN
    library(compiler, text, runtime) do handle
        f(n, a, b) = called(dlsym(handle, symbol(runtime, n)), runtime, a, b)
        @test all(iszero, f(:root, A, A))
        @test all(iszero, f(:conjugate, A, A ./ 3))
        @test f(:root, A, A ./ 2) == sqrt.(A .* A .- (A ./ 2) .* (A ./ 2))
        # Either rounding is Julia's `muladd`, and the merged one is asked for where there is one.
        step = fuses(compiler) ? fma : (x, y, z) -> x * y + z
        @test f(:merged, A, A ./ 3) == step.(A, A ./ 3, .-(A .* (A ./ 3)))
        @test f(:horner, A, A ./ 3) == step.(A, step.(A, -0.25, 0.5), A ./ 3)
        own = [ccall(dlsym(handle, :sr_own), Cdouble, (Cdouble, Cdouble), a, a) for a in A]
        fuses(compiler) ? (@test any(!iszero, own)) : (@test all(iszero, own))
    end
    # The same file without the lines is wrong here, so the checks above can fail.
    if fuses(compiler)
        library(compiler, without_lines(text), runtime) do handle
            f(n, a, b) = called(dlsym(handle, symbol(runtime, n)), runtime, a, b)
            @test !all(iszero, f(:root, A, A)) || !all(iszero, f(:conjugate, A, A ./ 3))
        end
    else
        @info "This processor or compiler has no fused multiply-add" compiler
    end
end

end
