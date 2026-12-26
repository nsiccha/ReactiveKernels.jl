module OrderStatisticsTests

# Order statistics of values a kernel computed, in JAX and C++ as natively:
# `sort`, `sortperm`, average ranks, `median` and `quantile`.

using ReactiveKernels, ReactiveKernelsCpp
using Libdl
using Statistics
using Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel ordered(x::Vector{Float64}) = begin
    y = x .* 2.0
    up = sort(y)
    down = sort(y; rev = true)
    positions = sortperm(y)
    downward = sortperm(y; rev = true)
    by_size = sortperm(y; by = abs)
    # Ties share the mean of their ranks.
    s = sort(y)
    ranks = (searchsortedfirst.(Ref(s), y) .+ searchsortedlast.(Ref(s), y)) ./ 2
    result = vcat(up, down, positions, downward, by_size, ranks)
    return result
end
@kernel summary(x::Vector{Float64}) = begin
    y = x .+ 1.0
    probabilities = [0.0, 0.05, 0.5, 0.95, 1.0]
    result = vcat(median(y), quantile(y, 0.3), quantile(y, probabilities), quantile(y, 0.4; alpha = 0.5, beta = 0.5))
    return result
end
@kernel middle_only(x::Vector{Float64}) = begin
    y::Float64 = median(x .* 2.0)
end
@kernel at(x::Vector{Float64}, p::Float64) = begin
    y::Float64 = quantile(x .* 2.0, p)
end
@kernel density(x::Vector{Float64}) = begin
    lp::Float64 = median(x .^ 2) + 3 * quantile(x .^ 3, 0.3) - sum(abs2, sort(x)[1:2])
end
# Numbers of 32 bits: where two are taken as equal, and what is rounded, is in their type.
@kernel single_precision(x::Vector{Float32}, p::Float32) = begin
    y = x .* 2.0f0
    s = sort(y)
    result = vcat(quantile(y, p), quantile(y, 0.3), searchsortedfirst(s, 0.2), searchsortedlast(s, 0.4f0))
    return result
end
@kernel of_integers(x::Vector{Int}, p::Float64) = begin
    y::Float64 = quantile(x .+ 1, p)
end
@kernel shaped(x::Vector{Float64}, alpha::Float64, beta::Float64) = begin
    y::Float64 = quantile(x .* 2.0, 0.4; alpha, beta)
end
const VECTORS = ([0.3, -1.0, 2.0, -1.0, 0.0], [4.0, 1.0, 1.0, 3.0], [2.5], [-0.0, 0.0, -0.0, 1.0, 1.0, 1.0])
ranks(y) = [(count(<(v), y) + 1 + count(<=(v), y)) / 2 for v in y]

@testset "natively" begin
    for x in VECTORS[1:3]
        y = 2 .* x
        @test prepare(ordered)(x) == [sort(y); sort(y; rev = true); sortperm(y); sortperm(y; rev = true); sortperm(y; by = abs); ranks(y)]
    end
end

if rk_jax_available()
    @testset "in JAX" begin
        source = jax_source(ordered)
        for x in (VECTORS..., [1.0, NaN, -Inf, 0.5, NaN])
            @test isequal(only(rk_jax_evaluate(source, "kernel", (x,)).value), prepare(ordered)(x))
        end
        source = jax_source(summary)
        for x in VECTORS
            @test only(rk_jax_evaluate(source, "kernel", (x,)).value) ≈ prepare(summary)(x)
        end
        source = jax_source(single_precision)
        for x in (Float32[0.1, 0.2, 0.15, 0.7], Float32[1, 1 + 1.0f-4, 1 + 3.0f-4, 2]), p in (0.0f0, 0.3f0, 0.77f0)
            @test only(rk_jax_evaluate(source, "kernel", (x, p)).value) ≈ prepare(single_precision)(x, p) rtol = 1e-7
        end
        @test rk_jax_evaluate(jax_source(of_integers; want = :y), "kernel", ([5, 1, 9], 0.4)).value ≈ quantile([6, 2, 10], 0.4)
        source = jax_source(shaped; want = :y)
        @test rk_jax_evaluate(source, "kernel", (VECTORS[1], 0.2, 0.7)).value ≈ prepare(shaped)(VECTORS[1], 0.2, 0.7)
        @test_throws r"alpha parameter out of \[0,1\] range" rk_jax_evaluate(source, "kernel", (VECTORS[1], 1.2, 0.7))
        @test_throws r"beta parameter out of \[0,1\] range" rk_jax_evaluate(source, "kernel", (VECTORS[1], 0.2, -0.1))
        @test isnan(rk_jax_evaluate(jax_source(middle_only; want = :y), "kernel", ([1.0, NaN, 3.0],)).value)
        @test prepare(middle_only)([1.0, NaN, 3.0]) |> isnan
        x = [0.7, -0.4, 1.9, 0.1, -1.3, 0.9]
        gradient = rk_jax_evaluate(jax_source(density; want = :lp), "kernel", (x,); grad = true).grad
        # The middle two of the squares, the third of the cubes with its neighbour, and the two smallest.
        step(i) = (h = 1e-6; e = [j == i ? h : 0.0 for j in 1:6]; (prepare(density)(x + e) - prepare(density)(x - e)) / 2h)
        @test gradient ≈ step.(1:6) rtol = 1e-6
        @test_throws "of one vector with `rev` and `by` it has" jax_source(@kernel matrix_order(x::Matrix{Float64}) = begin
            y = sort(x; dims = 1)
        end)
    end
else
    @test_skip "RK_JAX_PYTHON is not set"
end

@testset "in C++" begin
    source = cpp_source(at; want = :y, name = :at, runtime = :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            Libdl.dlopen(library) do handle
                f = Libdl.dlsym(handle, :at)
                for x in VECTORS, p in (0.0, 0.3, 0.5, 1.0)
                    out = Ref(NaN)
                    @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), x, length(x), p, out) == 0
                    @test out[] ≈ prepare(at)(x, p)
                end
                @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), [1.0, NaN], 2, 0.5, Ref(0.0)) == 1
                @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), [1.0, 2.0], 2, 1.5, Ref(0.0)) == 1
            end
        end
    end
end

end
