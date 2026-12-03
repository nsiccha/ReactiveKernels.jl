# Backend-only control for Cholesky integration acceptance. On Julia 1.10.12,
# registered Enzyme 0.13.221 rejects the memmove reading the captured RHS
# with EnzymeMutabilityException. No RK or RKPPL code participates.
using DifferentiationInterface: AutoEnzyme, gradient
using LinearAlgebra, Test
import Enzyme

captured_solve_loss(b) = L -> sum(abs2, LowerTriangular(L) \ b)

@testset "ordinary reverse through a captured triangular RHS" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for n in (2, 5)
        L = [i == j ? 2.0 + i : i > j ? sin(i + j) : 0.0 for i in 1:n, j in 1:n]
        b = [cos(i) for i in 1:n]
        before = copy(b)
        loss = captured_solve_loss(b)
        g = gradient(loss, backend, L)
        @test b == before
        for j in 1:n, i in 1:n
            step = zeros(n, n)
            step[i, j] = 1e-6
            reference = (loss(L + step) - loss(L - step)) / 2e-6
            @test g[i, j] ≈ reference rtol=2e-6 atol=1e-8
        end
    end
end
