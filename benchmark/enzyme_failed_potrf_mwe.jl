# Enzyme alone: the reverse of a failed real `potrf!` whose factor the program
# discards. The loss is then `A[1, 1]`, so its derivative is 1 there and 0
# elsewhere. Enzyme's reverse of the real `potrf!` divides the zero adjoint of
# the discarded factor by its pivots, which gives NaN for a zero or NaN pivot.
# Its rule for complex matrices skips a failed factorization with a zero adjoint
# (`src/internal_rules/linalg.jl`) and is the control here.
#
#     julia --project=<env with Enzyme> benchmark/enzyme_failed_potrf_mwe.jl
using Enzyme, LinearAlgebra

function loss(A)
    F = copy(A)
    _, info = LAPACK.potrf!('L', F)
    ok = info == 0 && all(i -> real(F[i, i]) > 0, axes(F, 1))
    ok ? real(F[1, 1]) : real(A[1, 1])
end

println("Enzyme ", pkgversion(Enzyme), ", Julia ", VERSION)
for T in (Float64, ComplexF64), (label, A) in (("succeeds", [2.0 0; 0.5 3]), ("last pivot -1", [2.0 0; 0.5 -1]),
        ("first pivot 0", [0.0 0; 1 1]), ("last pivot NaN", [2.0 0; 0.5 NaN]))
    A = T.(A)
    dA = zero(A)
    result = try
        Enzyme.autodiff(Reverse, loss, Active, Duplicated(A, dA))
        dA
    catch err
        first(sprint(showerror, err), 160)
    end
    println(rpad(T, 11), rpad(label, 16), result)
end
