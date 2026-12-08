# Julia 1.10.12-kb8, Enzyme dogfood 1c0b0c8f: real reverse passes,
# complex reverse throws EnzymeNoDerivativeError in LAPACK.potrf!.
using Enzyme, LinearAlgebra

function pivot(t, A, D)
    B = A .+ t .* D
    return real(cholesky(Hermitian(B, :L)).L[2, 2])
end

for T in (Float64, ComplexF64)
    A = T[4 0; 1 9]
    D = T[0 0; 1 0]
    T <: Complex && (A[2, 1] += 2im)
    t = 0.35
    z = A[2, 1] + t
    value = sqrt(9 - abs2(z) / 4)
    expected = -real(z) / (4 * value)
    @assert pivot(t, A, D) ≈ value
    println(T, " expected derivative ", expected)
    derivatives = only(autodiff(Reverse, pivot, Active, Active(t), Const(A), Const(D)))
    @assert first(derivatives) ≈ expected
end
