# `rk_symmetric_eigvals` / `rk_symmetric_eigvecs` are the owned
# symmetric-eigendecomposition primitives
# (`src/symmetric_eigen_rules.jl`): their values and both AD directions come
# from the one pure-math graph per output, and the Enzyme adapter in
# ReactiveKernels' own extension reads them from those graphs' cuts. Ordinary
# reverse Enzyme through `eigen(::Symmetric)` fails
# (`EnzymeNoDerivativeError` on the LAPACK `syevr!` `ccall`), so these rules
# are the native-execution replacement path for general eigendecomposition
# calls.
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme
using Enzyme: Const, Duplicated, Forward
using LinearAlgebra: Diagonal, Symmetric, dot, eigen, istriu, qr, tril, triu
using ReactiveKernels
using Test

# Deterministic symmetric inputs with distinct eigenvalues: a fixed
# orthogonal factor around a strictly increasing spectrum (gaps stay above
# 0.05, so the F matrix is well conditioned).
function _seig_case(n, s)
    B = [sin(i + s * j) + 0.5 * cos(2i - j) for i in 1:n, j in 1:n]
    Q0 = Matrix(qr(B).Q)
    lam = [0.5 + 0.07i + 0.01 * sin(s * i) for i in 1:n]
    Matrix(Symmetric(Q0 * Diagonal(lam) * Q0')), lam
end
const _SEIG_CASES = (_seig_case(4, 1.0), _seig_case(30, 2.5))
const _SEIG_S = (1.0, 2.5)

_seig_direction(n, s) = begin
    B = [0.1 * sin(i + 2j + s) for i in 1:n, j in 1:n]
    (B + B') / 2
end
_seig_rbar(n, s) = [0.2 * cos(2i + s) for i in 1:n]
_seig_qbar(n, s) = [0.2 * cos(2i + j + s) for i in 1:n, j in 1:n]

# Eigenvector columns are sign-ambiguous; align a perturbed factor to the
# base point so FD functionals of the vectors are smooth.
function _seig_align!(Qm, Q0)
    for j in axes(Qm, 2)
        dot(view(Qm, :, j), view(Q0, :, j)) < 0 && (view(Qm, :, j) .*= -1)
    end
    Qm
end

# Central FD over symmetric perturbations, the slope of a matrix whose two
# triangles move together. The rules give the whole slope to the upper triangle,
# which is the one they read, so its symmetric part is compared with this.
_seig_symmetric(G) = (G + G') / 2
function _seig_fd_gradient(f, X; h = 1e-6)
    G = similar(X, Float64)
    for i in eachindex(X)
        E = zeros(size(X)); E[i] += 1; E = (E + E') / 2
        G[i] = (f(X + h * E) - f(X - h * E)) / (2h)
    end
    (G + G') / 2
end

@testset "symmetric eigen rules are generated rules on owned callables" begin
    @test rk_symmetric_eigvals isa DerivativeRule
    @test rk_symmetric_eigvecs isa DerivativeRule
    @test sprint(show, rk_symmetric_eigvals) == "DerivativeRule(" *
        ":rk_symmetric_eigvals; inputs = (:A,), branches = forward+reverse)"
    @test sprint(show, rk_symmetric_eigvecs) == "DerivativeRule(" *
        ":rk_symmetric_eigvecs; inputs = (:A,), branches = forward+reverse)"
    # Served by ReactiveKernels' generic generated-rule adapter.
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt) !== nothing
    for (A, _) in _SEIG_CASES
        F = eigen(Symmetric(A))
        @test rk_symmetric_eigvals(A) == F.values
        @test rk_symmetric_eigvecs(A) == F.vectors
    end
    # The cuts are ordinary prepared kernels over the one graph per output.
    A, _ = first(_SEIG_CASES)
    n = size(A, 1)
    dA = _seig_direction(n, 1.0)
    rb = _seig_rbar(n, 1.0)
    qb = _seig_qbar(n, 1.0)
    vprimal = prepare(ReactiveKernels.rk_symmetric_eigvals_rule;
        have = (:A,), want = :R)
    vfwd = prepare(ReactiveKernels.rk_symmetric_eigvals_rule;
        have = (:A, :A_dot), want = (:R, :R_dot))
    vrev = prepare(ReactiveKernels.rk_symmetric_eigvals_rule;
        have = (:A, :R_bar), want = :A_bar)
    @test vprimal(A) == rk_symmetric_eigvals(A)
    @test vfwd(A, dA) == forward_cut(rk_symmetric_eigvals, A, dA)
    @test vrev(A, rb) == only(reverse_cut(rk_symmetric_eigvals, Val(1), A, rb))
    qprimal = prepare(ReactiveKernels.rk_symmetric_eigvecs_rule;
        have = (:A,), want = :Q)
    qfwd = prepare(ReactiveKernels.rk_symmetric_eigvecs_rule;
        have = (:A, :A_dot), want = (:Q, :Q_dot))
    qrev = prepare(ReactiveKernels.rk_symmetric_eigvecs_rule;
        have = (:A, :Q_bar), want = :A_bar)
    @test qprimal(A) == rk_symmetric_eigvecs(A)
    @test qfwd(A, dA) == forward_cut(rk_symmetric_eigvecs, A, dA)
    @test qrev(A, qb) == only(reverse_cut(rk_symmetric_eigvecs, Val(1), A, qb))
end

@testset "symmetric eigen reverse through Enzyme matches finite differences" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (case, (A, _)) in enumerate(_SEIG_CASES)
        s = _SEIG_S[case]
        n = size(A, 1)
        dA = _seig_direction(n, s)
        rb = _seig_rbar(n, s)
        qb = _seig_qbar(n, s)
        F = eigen(Symmetric(A))
        # Values: the generated reverse rule at a sum functional, plus the
        # VJP branch at an arbitrary covector. The sum-functional FD carries
        # LAPACK rounding noise (~eps*||A||/h per eigenvalue, summed over n),
        # so its bound is looser at n = 30; the rule itself is exact (the
        # staged checks below compare against the authored cut, not FD).
        g_rule = gradient(M -> sum(rk_symmetric_eigvals(M)), backend, A)
        g_fd = _seig_fd_gradient(M -> sum(eigen(Symmetric(M)).values), A)
        @test maximum(abs.(_seig_symmetric(g_rule) .- g_fd)) < 5e-8
        (Ab,) = reverse_cut(rk_symmetric_eigvals, Val(1), A, rb)
        @test maximum(abs.(_seig_symmetric(Ab) .-
            _seig_fd_gradient(M -> dot(rb, eigen(Symmetric(M)).values), A))) < 1e-8
        # Vectors: the VJP branch against the sign-aligned functional.
        (Abq,) = reverse_cut(rk_symmetric_eigvecs, Val(1), A, qb)
        aligned_dot(M) = dot(qb,
            _seig_align!(copy(eigen(Symmetric(M)).vectors), F.vectors))
        @test maximum(abs.(_seig_symmetric(Abq) .- _seig_fd_gradient(aligned_dot, A))) < 1e-7
        # Staged reverse equals the self-contained cut; residuals are the
        # covector-independent frontier (Q for values; Q and the F matrix
        # for vectors), computed once.
        yp, res = stage_primal(rk_symmetric_eigvals, Val(1), A)
        @test yp == F.values
        @test stage_residuals(rk_symmetric_eigvals, Val(1)) == (:Q,)
        @test only(stage_reverse(rk_symmetric_eigvals, Val(1), res, rb)) == Ab
        yq, resq = stage_primal(rk_symmetric_eigvecs, Val(1), A)
        @test yq == F.vectors
        @test stage_residuals(rk_symmetric_eigvecs, Val(1)) == (:Q, :Fm)
        @test only(stage_reverse(rk_symmetric_eigvecs, Val(1), resq, qb)) == Abq
        # The two authored branches agree with each other.
        _, Rd = forward_cut(rk_symmetric_eigvals, A, dA)
        @test dot(rb, Rd) ≈ dot(Ab, dA)
        _, Qd = forward_cut(rk_symmetric_eigvecs, A, dA)
        @test dot(qb, Qd) ≈ dot(Abq, dA)
    end
end

@testset "symmetric eigen forward through Enzyme matches finite differences" begin
    for (case, (A, _)) in enumerate(_SEIG_CASES)
        s = _SEIG_S[case]
        n = size(A, 1)
        dA = _seig_direction(n, s)
        F = eigen(Symmetric(A))
        _, Rd = @inferred forward_cut(rk_symmetric_eigvals, A, dA)
        fwd = Enzyme.autodiff(Forward, Const(rk_symmetric_eigvals), Duplicated,
            Duplicated(A, dA))
        @test only(fwd) ≈ Rd
        h = 1e-7
        jvp_fd = (sum(eigen(Symmetric(A + h * dA)).values) -
                  sum(eigen(Symmetric(A - h * dA)).values)) / (2h)
        @test abs(sum(Rd) - jvp_fd) / abs(jvp_fd) < 1e-6
        _, Qd = @inferred forward_cut(rk_symmetric_eigvecs, A, dA)
        fwdq = Enzyme.autodiff(Forward, Const(rk_symmetric_eigvecs), Duplicated,
            Duplicated(A, dA))
        @test only(fwdq) ≈ Qd
        Qp = _seig_align!(eigen(Symmetric(A + h * dA)).vectors, F.vectors)
        Qm = _seig_align!(eigen(Symmetric(A - h * dA)).vectors, F.vectors)
        @test maximum(abs.(Qd .- (Qp .- Qm) / (2h))) < 1e-6
    end
end

# The functions read the upper triangle, so their slope is the slope of its
# entries: zero below the diagonal, and right where only the upper triangle
# depends on what is differentiated. Each entry moves by itself here.
function _seig_entry_slopes(f, X; h = 1e-5)
    map(CartesianIndices(X)) do i
        E = zeros(size(X)); E[i] = h
        (f(X + E) - f(X - E)) / 2h
    end
end

@testset "symmetric eigen slopes belong to the triangle that is read" begin
    (S, _), n = first(_SEIG_CASES), 4
    rb, qb = _seig_rbar(n, 1.0), _seig_qbar(n, 1.0)
    F = eigen(Symmetric(S))
    values_loss(M) = dot(rb, eigen(Symmetric(M)).values)
    vectors_loss(M) = dot(qb, _seig_align!(copy(eigen(Symmetric(M)).vectors), F.vectors))
    # What stands below the diagonal is not read, whether it mirrors the upper triangle or not.
    for A in (S, triu(S), triu(S) + tril(fill(NaN, n, n), -1))
        @test rk_symmetric_eigvals(A) == F.values
        @test rk_symmetric_eigvecs(A) == F.vectors
        (Ab,) = reverse_cut(rk_symmetric_eigvals, Val(1), A, rb)
        @test istriu(Ab)
        @test Ab ≈ _seig_entry_slopes(values_loss, S) atol = 1e-8
        (Abq,) = reverse_cut(rk_symmetric_eigvecs, Val(1), A, qb)
        @test istriu(Abq)
        @test Abq ≈ _seig_entry_slopes(vectors_loss, S) atol = 1e-7
        # A direction counts by its upper triangle as well.
        D = triu(_seig_direction(n, 1.0))
        for dA in (D, D + tril(fill(NaN, n, n), -1))
            _, Rd = forward_cut(rk_symmetric_eigvals, A, dA)
            @test dot(rb, Rd) ≈ dot(Ab, D)
            _, Qd = forward_cut(rk_symmetric_eigvecs, A, dA)
            @test dot(qb, Qd) ≈ dot(Abq, D)
        end
    end
    # The changelog's numbers.
    G = only(reverse_cut(rk_symmetric_eigvals, Val(1), [2.0 0.4; 0.4 1.0], [1.0, 3.0]))
    @test G ≈ [2.7809 1.2494; 0.0 1.2191] atol = 1e-4
    # An entry on the diagonal counts once and is never doubled on the way.
    @test only(reverse_cut(rk_symmetric_eigvals, Val(1), fill(4.0, 1, 1), [1e308])) == fill(1e308, 1, 1)
    A = [1.0 0.125 0.125; 0.125 1.0 0.0; 0.125 0.0 1.15]
    R, V = eigen(Symmetric(A))
    H = [i == j ? 0.0 : 8e307 * sign(V[1, i] * V[1, j]) for i in 1:3, j in 1:3]
    large = V * (H .* (R' .- R))
    (Abl,) = reverse_cut(rk_symmetric_eigvecs, Val(1), A, large)
    @test Abl[1, 1] > 1.4e308 && all(isfinite, Abl)
    @test Abl ./ 1e307 ≈ only(reverse_cut(rk_symmetric_eigvecs, Val(1), A, large ./ 1e307))
    # The mean of two numbers whose sum is too large, and of the two smallest ones.
    A = [1.5 0.5; 0.5 1.5]
    V = eigen(Symmetric(A)).vectors
    (Abl,) = reverse_cut(rk_symmetric_eigvecs, Val(1), A, V * [0.0 1e308; -1e308 0.0])
    d = sign(V[1, 1] * V[1, 2])      # The columns of `V` are defined up to sign.
    @test Abl ./ 1e308 ≈ [d 0.0; 0.0 -d]
    A = [1.0 0.0; 0.0 2.0]
    V = eigen(Symmetric(A)).vectors
    (Abs,) = reverse_cut(rk_symmetric_eigvecs, Val(1), A, V * [0.0 5e-324; -5e-324 0.0])
    @test abs.(Abs) == [0.0 1e-323; 0.0 0.0]
end

# Only the upper triangle follows `q`: a right value and a wrong slope before
# ReactiveKernels 0.2.379, 10.5527 instead of 11.0189 at `q = 0.4`.
@kernel _seig_upper_loss(q::Vector{Float64}, X::Matrix{Float64}) = begin
    S::Matrix{Float64} = triu(X .* q[1]) + X
    R::Vector{Float64} = rk_symmetric_eigvals(S)
    values::Float64 = sum(R .* [1.0, 2.0, 4.0])
    # `S` keeps its eigenvectors: read as symmetric it is `(1 + q) * X`. These turn.
    P::Matrix{Float64} = triu(X .* q[1], 1) + X
    Q::Matrix{Float64} = rk_symmetric_eigvecs(P)
    vectors::Float64 = sum((Q .^ 2) * [1.0, 2.0, 4.0] .* [3.0, 1.0, 2.0])
end

@testset "a kernel that fills only the upper triangle has the right slope" begin
    X, q = [2.0 0.4 0.3; 0.4 1.0 -0.2; 0.3 -0.2 0.5], [0.4]
    for (want, slope) in ((:values, 11.0189), (:vectors, nothing))
        k = prepare(_seig_upper_loss; have = (:q, :X), want)
        prep = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q, X; active = :q)
        value, g = ReactiveKernels.ad_value_and_gradient!(prep, similar(q), q, X)
        h = 1e-5
        @test value ≈ k(q, X)
        @test only(g) ≈ (k(q .+ h, X) - k(q .- h, X)) / 2h rtol = 1e-7
        slope === nothing || @test only(g) ≈ slope atol = 1e-4
    end
end

# A kernel using BOTH rules in a gauge-invariant loss (whitened quadratic
# plus log-eigenvalues at n = 4): `prepare_ad` with
# `AutoEnzyme(Reverse)` differentiates it, which raw `eigen(Symmetric)`
# cannot do.
@kernel _seig_mini_loss(u::Vector{Float64}, y::Vector{Float64},
        M0::Matrix{Float64}) = begin
    A::Matrix{Float64} = M0 + u * transpose(u)
    R::Vector{Float64} = rk_symmetric_eigvals(A)
    Q::Matrix{Float64} = rk_symmetric_eigvecs(A)
    w::Vector{Float64} = transpose(Q) * y
    e::Vector{Float64} = R .+ 0.5
    quad::Float64 = sum(w .^ 2 ./ e)
    ld::Float64 = sum(log.(e))
    loss::Float64 = quad + ld
    return loss
end

@testset "prepare_ad reverse over a kernel using both eigen rules" begin
    M0, _ = _seig_case(4, 7.0)
    y = [0.5, -0.3, 0.8, 0.1]
    u0 = 0.1 .* sin.((1:4) .+ 0.5)
    k = prepare(_seig_mini_loss; have = (:u, :y, :M0), want = :loss)
    @test isfinite(k(u0, y, M0))
    prep = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), u0, y, M0;
        active = :u)
    value, g = ReactiveKernels.ad_value_and_gradient!(prep, similar(u0),
        u0, y, M0)
    f(uu) = k(uu, y, M0)
    h = 1e-6
    gfd = map(eachindex(u0)) do i
        up = copy(u0); up[i] += h
        um = copy(u0); um[i] -= h
        (f(up) - f(um)) / (2h)
    end
    @test value ≈ f(u0)
    @test g ≈ gfd rtol = 1e-5
end
