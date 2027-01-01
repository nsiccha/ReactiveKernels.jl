module TriangleSums
using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelsDerivatives
include("differences.jl")

# This sum can cancel exactly when Julia walks the triangle in order, yet leave 1.0 in a dense reduction.
@kernel active_triangle(q::Vector{Float64}, K::Matrix{Float64}) = begin
    D = LowerTriangular(K .* q[1])
    lp::Float64 = (iszero(sum(D)) ? 1.0 : 2.0) * q[2]
end
@kernel active_identity(q::Vector{Float64}, K::Matrix{Float64}) = begin
    D = LowerTriangular(K .* q[1])
    lp::Float64 = (iszero(sum(identity, D)) ? 1.0 : 2.0) * q[2]
end

@testset "the active triangle decides the branch" begin
    K, q = zeros(6, 6), [2.0, 0.3]
    K[1], K[4], K[5] = 2.0^53, 0.5, -2.0^53
    D = LowerTriangular(K .* q[1])
    @test sum(D) == sum(identity, D) == 0.0
    for kernel in (active_triangle, active_identity)
        value = prepare(extract(kernel; want = :lp))
        g = gradient_kernel(kernel; active = :q, want = :lp)
        fresh, reuse = prepare(g), prepare_nonallocating(g, q, K)
        for A in (K, ones(6, 6), zeros(0, 0), K)
            s = iszero(sum(LowerTriangular(A .* q[1]))) ? 1.0 : 2.0
            @test value(q, A) == s * q[2]
            @test fresh(q, A) == (s * q[2], [0.0, s])
            @test reuse(q, A) == (s * q[2], [0.0, s])
        end
    end
end

@kernel lower(K::Matrix{Float64}) = begin
    D = LowerTriangular(K)
    lp = sum(D) + 2.0 * sum(identity, D)
end
@kernel upper(K::Matrix{Float64}) = begin
    D = UpperTriangular(K)
    lp = sum(D) + 2.0 * sum(identity, D)
end

@testset "only stored entries receive a slope" begin
    K = [1.0 17.0; 2.0 3.0]
    for (kernel, triangle) in ((lower, LowerTriangular), (upper, UpperTriangular))
        g = gradient_kernel(kernel; active = :K, want = :lp)
        fresh, reuse = prepare(g), prepare_nonallocating(g, K)
        for A in (K, zeros(0, 0), ones(8, 8), K)
            D = triangle(A)
            expected = (sum(D) + 2.0 * sum(identity, D), collect(triangle(fill(3.0, size(A)))))
            @test fresh(A) == expected
            @test reuse(A) == expected
        end
    end
end

@kernel direct_diagonal(v::Vector{Float64}) = begin
    lp = sum(Diagonal(v))
end
@kernel mapped_diagonal(v::Vector{Float64}) = begin
    lp = sum(identity, Diagonal(v))
end

@testset "the diagonal vector and the matrix have separate reduction orders" begin
    for (kernel, total) in ((direct_diagonal, sum), (mapped_diagonal, D -> sum(identity, D)))
        g = gradient_kernel(kernel; active = :v, want = :lp)
        value, fresh, reuse = prepare(extract(kernel; want = :lp)), prepare(g), prepare_nonallocating(g, zeros(6))
        for n in (6, 36, 0, 6)
            v = zeros(n)
            if n > 0
                v[1], v[4], v[5] = 2.0^54, 1.0, -2.0^54
            end
            t = total(Diagonal(v))
            @test value(v) == t
            @test fresh(v) == (t, ones(n))
            @test reuse(v) == (t, ones(n))
        end
    end
end

@kernel lower_total(K::Matrix{Float64}) = begin; lp::Float64 = sum(LowerTriangular(K)); end
@kernel upper_total(K::Matrix{Float64}) = begin; lp::Float64 = sum(UpperTriangular(K)); end
@kernel lower_mapped(K::Matrix{Float64}) = begin; lp::Float64 = sum(identity, LowerTriangular(K)); end
@kernel upper_mapped(K::Matrix{Float64}) = begin; lp::Float64 = sum(identity, UpperTriangular(K)); end
@kernel lower_single(K::Matrix{Float32}) = begin; lp::Float32 = sum(LowerTriangular(K)); end
@kernel diagonal_single(v::Vector{Float32}) = begin; lp::Float32 = sum(identity, Diagonal(v)); end
@kernel turned_upper(K::Matrix{Float64}) = begin; lp::Float64 = sum(transpose(UpperTriangular(K))); end
@kernel lower_of_turned(K::Matrix{Float64}) = begin; lp::Float64 = sum(LowerTriangular(K')); end
# Parts of an array, which Julia holds as a view or in another shape.
@kernel lower_of_a_view(K::Matrix{Float64}) = begin; lp::Float64 = sum(LowerTriangular(view(K, :, :))); end
@kernel mapped_of_a_view(K::Matrix{Float64}) = begin; lp::Float64 = sum(identity, UpperTriangular(view(K, :, :))); end
@kernel upper_of_rows(K::Matrix{Float64}) = begin; lp::Float64 = sum(UpperTriangular(view(K, size(K, 1):-1:1, :))); end
@kernel lower_of_a_slice(K::Array{Float64,3}) = begin; lp::Float64 = sum(LowerTriangular(view(K, :, :, 1))); end
@kernel diagonal_of_a_part(v::Vector{Float64}) = begin; lp::Float64 = sum(identity, Diagonal(view(v, 1:length(v)))); end
@kernel lower_of_symmetric(K::Matrix{Float64}) = begin; lp::Float64 = sum(LowerTriangular(Symmetric(K))); end
@kernel mapped_of_symmetric(K::Matrix{Float64}) = begin; lp::Float64 = sum(identity, UpperTriangular(Symmetric(K, :L))); end
@kernel upper_of_hermitian(K::Matrix{Float64}) = begin; lp::Float64 = sum(UpperTriangular(Hermitian(K))); end
@kernel lower_half(K::Matrix{Float16}) = begin; lp::Float16 = sum(LowerTriangular(K)); end
@kernel upper_half_of_a_view(K::Matrix{Float16}) = begin; lp::Float16 = sum(UpperTriangular(view(K, :, :))); end
@kernel lower_big(K::Matrix{BigFloat}) = begin; lp::BigFloat = sum(LowerTriangular(K)); end
@kernel lower_factor_total(S::Matrix{Float64}) = begin; lp::Float64 = sum(cholesky(Symmetric(S)).L); end
@kernel upper_factor_total(S::Matrix{Float64}) = begin; lp::Float64 = sum(cholesky(Symmetric(S)).U); end

# `-0.0 == 0.0`, and a `NaN` equals nothing.
same_bits(x, y) = typeof(x) === typeof(y) && (isnan(x) ? isnan(y) : x === y)
"Matrices with `n` rows whose sum shows the order of the additions, or which zeros outside of the triangle are added."
function telling(T, n)
    large = T(2) / eps(T)
    single(x, k) = (A = fill(-zero(T), n, n); A[k] = x; A)
    Any[fill(-zero(T), n, n), zeros(T, n, n), T[sin(3i + 5j) for i in 1:n, j in 1:n],
        T[(large, 1, -large, -0.0, 0.5)[mod1(i + 3j, 5)] for i in 1:n, j in 1:n],
        T[(1, large, 1, -large)[mod1(2i + j, 4)] for i in 1:n, j in 1:n],
        (single(x, k) for x in T[NaN, Inf, 0, 1], k in 1:n^2)...]
end
stored_form(g) = occursin("stored_sum", string(code_expr(g)))
const COMPARED = v"1.10" <= VERSION < v"1.15-"

@testset "the bits of Julia's sum from the stored entries: $name" for (name, kernel, T, input, structure, total) in (
        ("sum(L)", lower_total, Float64, identity, LowerTriangular, sum), ("sum(U)", upper_total, Float64, identity, UpperTriangular, sum),
        ("sum(identity, L)", lower_mapped, Float64, identity, LowerTriangular, D -> sum(identity, D)),
        ("sum(identity, U)", upper_mapped, Float64, identity, UpperTriangular, D -> sum(identity, D)),
        ("sum(identity, D)", mapped_diagonal, Float64, diag, Diagonal, D -> sum(identity, D)),
        ("sum(transpose(U))", turned_upper, Float64, identity, K -> transpose(UpperTriangular(K)), sum),
        ("sum(LowerTriangular(K'))", lower_of_turned, Float64, identity, K -> LowerTriangular(K'), sum),
        ("sum(L) of Float32", lower_single, Float32, identity, LowerTriangular, sum),
        ("sum(identity, D) of Float32", diagonal_single, Float32, diag, Diagonal, D -> sum(identity, D)),
        ("sum(L) of a view", lower_of_a_view, Float64, identity, LowerTriangular, sum),
        ("sum(identity, U) of a view", mapped_of_a_view, Float64, identity, UpperTriangular, D -> sum(identity, D)),
        ("sum(U) of rows from the last", upper_of_rows, Float64, identity, K -> UpperTriangular(K[end:-1:1, :]), sum),
        ("sum(L) of a slice", lower_of_a_slice, Float64, K -> reshape(K, size(K)..., 1), K -> LowerTriangular(K[:, :, 1]), sum),
        ("sum(identity, D) of a part", diagonal_of_a_part, Float64, diag, Diagonal, D -> sum(identity, D)),
        ("sum(L) of a symmetric matrix", lower_of_symmetric, Float64, identity, K -> LowerTriangular(Symmetric(K)), sum),
        ("sum(identity, U) of a symmetric matrix", mapped_of_symmetric, Float64, identity, K -> UpperTriangular(Symmetric(K, :L)), D -> sum(identity, D)),
        ("sum(U) of a Hermitian matrix", upper_of_hermitian, Float64, identity, K -> UpperTriangular(Hermitian(K)), sum),
        ("sum(L) of Float16", lower_half, Float16, identity, LowerTriangular, sum),
        ("sum(U) of a view of Float16", upper_half_of_a_view, Float16, identity, UpperTriangular, sum))
    g = gradient_kernel(kernel; active = structure === Diagonal ? :v : :K, want = :lp)
    @test stored_form(g) == COMPARED
    fresh, reuse = prepare(g), prepare_nonallocating(g, input(zeros(T, 9, 9)))
    for n in (0, 1, 2, 9, 1)
        # The sum is linear, so the slope of an entry is the sum where that entry is 1 and the others are 0.
        nothing_there = input(zeros(T, n, n))
        slopes = reshape(T[total(structure((x = copy(nothing_there); x[k] = 1; x))) for k in eachindex(nothing_there)], size(nothing_there))
        @test all(telling(T, n)) do A
            x = input(A)
            before, right = copy(x), total(structure(x))
            all((fresh, reuse)) do f
                value, slope = f(x)
                same_bits(value, right) && slope == slopes && isequal(x, before)
            end
        end
    end
end

@testset "Julia's own sum stays for BigFloat" begin
    g = gradient_kernel(lower_big; active = :K, want = :lp)
    @test !stored_form(g)
    K = BigFloat[1 2; 3 4]
    @test prepare(g)(K) == (8, tril(ones(BigFloat, 2, 2)))
end

@testset "the triangle of a factorization: $name" for (name, kernel, total) in (
        ("L", lower_factor_total, S -> sum(cholesky(Symmetric(S)).L)), ("U", upper_factor_total, S -> sum(cholesky(Symmetric(S)).U)))
    g = gradient_kernel(kernel; active = :S, want = :lp)
    @test stored_form(g) == COMPARED
    fresh, reuse = prepare(g), prepare_nonallocating(g, Matrix(1.0I, 9, 9))
    for n in (1, 2, 9, 2), f in (fresh, reuse)
        S = [i == j ? n + 1.0 : 1 / (i + 2j) for i in 1:n, j in 1:n]
        value, slope = f(S)
        @test value ≈ total(S)
        @test close_to(slope, difference(total, (S,), 1); tolerance = 1e-8)
    end
end

@testset "Julia's own sum stays where a method of the author's may run" begin
    for (method, kernels) in (
            :(Base.getindex(L::LowerTriangular{Float64,Matrix{Float64}}, i::Int, j::Int) = i < j ? 0.0 : 2 * L.data[i, j]) => (lower_total, lower_mapped),
            :(Base.mapfoldl(::typeof(identity), ::typeof(Base.add_sum), U::UpperTriangular{Float64,Matrix{Float64}}) = 7.0) => (upper_total, upper_mapped))
        Core.eval(@__MODULE__, method)
        own = [m for f in (getindex, mapfoldl) for m in Base.invokelatest(methods, f) if m.module === @__MODULE__]
        try
            @test length(own) == 1
            for kernel in kernels
                # The gradient may refuse it. It may not add up what is stored.
                g = try Base.invokelatest(gradient_kernel, kernel; active = :K, want = :lp) catch e; e isa GradientError || rethrow(); nothing end
                @test g === nothing || !stored_form(g)
            end
        finally
            foreach(Base.delete_method, own)
        end
    end
end
end
