module TriangleSums
using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelsDerivatives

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
end
