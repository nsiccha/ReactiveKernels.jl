module CppBoolArithmeticTests

# `+` and `*` of a Bool and a float, and of numbers of several types, in both C++
# runtimes. Julia's `false * x` is a zero for every `x`, an infinite or NaN one
# too, and `false + -0.0` stays `-0.0`. `a * b * c` folds from the left, each
# step in the type of its two operands, so two `Int32` wrap before they meet a
# wider number. C++ would convert the Bool to 0 or 1 and widen the integers.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source
import Enzyme

const V = Vector{Float64}

# A mask `c .> 0` with `x`.
@kernel masked(c::V, x::V) = begin r = (c .> 0) .* x end
@kernel masked_right(c::V, x::V) = begin r = x .* (c .> 0) end
@kernel masked_scaled(c::V, x::V) = begin r = 2.0 .* (c .> 0) .* x end
@kernel masked_twice(c::V, x::V) = begin r = (c .> 0) .* (c .> -1) .* x end
@kernel shifted(c::V, x::V) = begin r = (c .> 0) .+ x end
@kernel shifted_right(c::V, x::V) = begin r = x .+ (c .> 0) end
@kernel shifted_twice(c::V, x::V) = begin r = (c .> 5) .+ (c .> 6) .+ x end
@kernel subtracted(c::V, x::V) = begin r = (c .> 0) .- x end
@kernel masked_single(c::V, x::V) = begin r = Float64.((c .> 0) .* Float32.(x)) end
@kernel masked_complex(c::V, x::V) = begin r = imag.((c .> 0) .* complex.(1.0, x)) end
@kernel shifted_complex(c::V, x::V) = begin r = real.((c .> 0) .+ complex.(x, 1.0)) end
@traceable function masked_loop(c, x)
    r = zeros(length(x))
    total = 0.0
    for i in eachindex(x)
        total += (c[i] > 0) * x[i]
        r[i] = total
    end
    r
end
@kernel masked_total(c::V, x::V) = begin r = masked_loop(c, x) end

# One call of three operands, which only the undotted spelling writes: `a .* b .* x`
# is two calls.
@kernel masked_product(c::V, x::V) = begin r = [(c[i] > 0) * (c[i] > -1) * x[i] for i in eachindex(x)] end
@kernel shifted_sum(c::V, x::V) = begin r = [(c[i] > 5) + (c[i] > 6) + x[i] for i in eachindex(x)] end
@kernel narrow_product(c::V, x::V) = begin r = [Int32(c[i]) * Int32(c[i]) * x[i] for i in eachindex(x)] end
@kernel narrow_sum(c::V, x::V) = begin r = [Int32(c[i]) + Int32(c[i]) + x[i] for i in eachindex(x)] end
@kernel narrow_wide(c::V, x::V) = begin r = [Float64(Int32(c[i]) * Int32(c[i]) * Int64(x[i])) for i in eachindex(x)] end
@kernel narrow_wide_sum(c::V, x::V) = begin r = [Float64(Int32(c[i]) + Int32(c[i]) + Int64(x[i])) for i in eachindex(x)] end

@kernel zero_counts(y::Vector{Int64}, p::V) = begin
    total = sum((y .== 0) .* log.(p))
end

const MASKS = (; masked, masked_right, masked_scaled, masked_twice, shifted, shifted_right, shifted_twice,
               subtracted, masked_single, masked_complex, shifted_complex, masked_total, masked_product, shifted_sum)
const MIXED = (; narrow_product, narrow_sum, narrow_wide, narrow_wide_sum)
const C = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
const X = [Inf, -Inf, NaN, -0.0, 2.5, Inf, NaN, -0.0, -3.0]

fixtures(name) = haskey(MASKS, name) ? ((C, X), (Float64[], Float64[])) :
    (([2.0^20, 3.0], [1.0, 1.0]), ([Float64(typemax(Int32)), 3.0], [1.0, 1.0]))

function compiled(f, sources, runtime)
    compiler = Sys.which("c++")
    compiler === nothing && return @test_skip "a C++17 compiler is needed for the compiled checks"
    mktempdir() do dir
        file, library = joinpath(dir, "bool.cpp"), joinpath(dir, "bool." * Libdl.dlext)
        write(file, join(sources, "\n"))
        flags = runtime === :portable ? `-fno-exceptions` : ``
        run(`$compiler -std=c++17 -O1 -ffp-contract=off -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end
function called(pointer, runtime, c::V, x::V)
    out, n = fill(-99.0, length(x)), Ref{Int64}(-1)
    if runtime === :portable
        @test ccall(pointer, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                    c, length(c), x, length(x), out, length(out), n) == 0
        @test n[] == length(x)
    else
        @test ccall(pointer, Int64, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64),
                    c, length(c), x, length(x), out, length(out)) == length(x)
    end
    out
end

@testset "Bool and mixed arithmetic in C++ ($runtime)" for runtime in (:exceptions, :portable)
    kernels = merge(MASKS, MIXED)
    sources = [cpp_source(k; want = :r, name = Symbol(:ba_, n), runtime) for (n, k) in pairs(kernels)]
    push!(sources, cpp_source(zero_counts; want = :total, name = :ba_zero_counts, runtime))
    compiled(sources, runtime) do handle
        @testset "$name" for (name, k) in pairs(kernels)
            native = prepare(k; want = :r)
            for (c, x) in fixtures(name)
                # `isequal` tells -0.0 from 0.0 and takes two NaNs as equal.
                @test isequal(called(Libdl.dlsym(handle, Symbol(:ba_, name)), runtime, c, x), collect(Float64, native(c, x)))
            end
        end
        y, p = [0, 3], [0.5, 0.0]
        entry, out = Libdl.dlsym(handle, :ba_zero_counts), Ref(-99.0)
        if runtime === :portable
            @test ccall(entry, Cint, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}), y, 2, p, 2, out) == 0
        else
            out[] = ccall(entry, Cdouble, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64), y, 2, p, 2)
        end
        @test out[] == prepare(zero_counts; want = :total)(y, p) == log(0.5)
    end
end

@testset "A masked density: native and static ordinary reverse" begin
    f = prepare(zero_counts; want = :total)
    y = [0, 3, 0]
    # The second entry is masked out: at 0.3 its term is finite, at 0.0 it is not.
    points = ([0.5, 0.3, 0.2], [0.5, 0.0, 0.2])
    gradients = [only(Enzyme.gradient(Enzyme.Reverse, q -> f(y, q), p)) for p in points]
    @test gradients[1] ≈ [2.0, 0.0, 5.0]
    @info "Native gradient with a masked entry at 0" gradients[2]
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        source = cpp_source(zero_counts; want = :total, name = :counts, runtime = :portable, gradient = :p)
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "counts" * ext)
                for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :counts_gradient)
                for (p, expected) in zip(points, gradients)
                    value, dp = Ref(-99.0), fill(-99.0, 3)
                    @test ccall(entry, Cint, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}),
                                y, 3, p, 3, value, dp) == 0
                    @test value[] ≈ f(y, p)
                    @test all(isapprox.(dp, expected; nans = true))
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
