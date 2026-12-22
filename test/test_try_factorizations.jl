module TryFactorizationTests

# `rk_try_cholesky_lower` and `rk_try_triangular_solve` (src/cholesky.jl),
# `rk_try_symmetric_eigen` and `rk_try_qr` (src/dense_factorizations.jl): one
# set of cases on every target. Native Julia is checked against LinearAlgebra,
# then JAX (one matrix, a batch with failed lanes, host preparation), the
# portable C++ runtime and WebAssembly are compared with native Julia: the same
# `ok`, the same entries after a failure, and the same factor and solution to
# rounding where it succeeds. Targets whose tools are missing are skipped
# (`jax_python.jl`, `test_cpp_linear_algebra.jl`). The nonallocating kernels
# are in `test_nonallocating_ownership.jl`.

using ReactiveKernels, Test, Libdl, LinearAlgebra
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme, Eigen_jll
include("jax_python.jl")

@kernel try_factor(A::Matrix{Float64}) = begin
    (L, ok) = rk_try_cholesky_lower(A)
end
# A chain of both: a failed factor makes the solve report failure.
@kernel try_solve(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, factored) = rk_try_cholesky_lower(A)
    (z, ok) = rk_try_triangular_solve(L, b)
end
@kernel try_upper(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    (Z, ok) = rk_try_triangular_solve(UpperTriangular(A), B)
end
@kernel try_transposed(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (z, ok) = rk_try_triangular_solve(transpose(LowerTriangular(A)), b)
end
# A method that keeps its previous factor when the new matrix has none.
@kernel try_metric(A::Matrix{Float64}, previous::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, ok) = rk_try_cholesky_lower(A)
    factor = ok ? L : LowerTriangular(previous)
    loss = sum(abs2, factor \ b)
end
# A method that takes another branch after a failure.
@kernel try_loss(A::Matrix{Float64}, b::Vector{Float64}) = begin
    (L, factored) = rk_try_cholesky_lower(A)
    (z, ok) = rk_try_triangular_solve(L, b)
    loss = ok ? sum(abs2, z) + L[1, 1] : sum(abs2, b) + A[1, 1]
end

@kernel try_eigen(A::Matrix{Float64}) = begin
    (values, vectors, ok) = rk_try_symmetric_eigen(A)
    # Depends on the order and on the sign of the vectors.
    loss = ok ? values[1] * vectors[1, 1] + sum(abs2, values) : A[1, 1]
end
@kernel try_qr(A::Matrix{Float64}) = begin
    (Q, R, ok) = rk_try_qr(A)
    loss = ok ? R[1, 1] * Q[1, 1] + sum(R) : A[1, 1]
end

# Symmetric and well conditioned, with a NaN in every upper entry, which the
# factorization must not read. `n = 40` takes the libraries' blocked code.
function spd(n)
    A = [i == j ? 1.0 + i / n : 0.4 / (n * (1 + abs(i - j))) for i in 1:n, j in 1:n]
    for j in 1:n, i in 1:(j - 1)
        A[i, j] = NaN
    end
    A
end
function failing(n, pivot, value)
    A = spd(n)
    A[pivot, pivot] = value
    A
end
vector(n) = collect(range(0.5; step = -0.37, length = n))
const SUCCEED = [spd(n) for n in (1, 3, 8, 40)]
const FAIL = [fill(0.0, 1, 1), fill(-1.0, 1, 1), fill(NaN, 1, 1), failing(3, 1, 0.0),
              failing(3, 3, -2.0), failing(8, 5, NaN), failing(40, 37, -1.0), [1.0 NaN; 1.0 1.0]]
const CASES = [SUCCEED; FAIL]
close(a, b) = size(a) == size(b) && isapprox(a, b; rtol = 1e-10, atol = 1e-11)
# Equal after a failure, entry by entry with NaN equal to NaN; else to rounding.
same(ok, a, b) = ok ? close(a, b) : isequal(a, b)
failed_factor(n) = [i >= j ? NaN : 0.0 for i in 1:n, j in 1:n]
# The derivative of the branch `try_loss` takes after a failure.
fallback_gradient(A, b) = ([i == j == 1 ? 1.0 : 0.0 for i in axes(A, 1), j in axes(A, 2)], 2b)
# Whether elimination meets a pivot that is exactly zero, or NaN.
function zero_or_nan_pivot(A)
    F = [i >= j ? A[i, j] : 0.0 for i in axes(A, 1), j in axes(A, 2)]
    _, info = LAPACK.potrf!('L', F)
    pivot = info == 0 ? NaN : F[info, info]
    isnan(pivot) || pivot == 0
end
# Symmetric with distinct eigenvalues, and NaN in every lower entry, which the
# eigendecomposition must not read. The squares of the extreme entries here and
# in `QR_FULL` overflow or underflow.
eigen_case(n) = [i <= j ? cos(i * j) + (i == j) * 3.0i : NaN for i in 1:n, j in 1:n]
const EIGEN_DISTINCT = [fill(-2.0, 1, 1), [2.0 1; NaN 2], [2.0 -1; NaN 2], [1.0 0; NaN 0.5],
                        eigen_case(3), eigen_case(12), 1e200 .* eigen_case(3), 1e-200 .* eigen_case(3)]
# Eigenvalues 1, 1 and 4, then 0, 0 and 0: only the projectors are determined.
const EIGEN_REPEATED = [[2.0 1 1; NaN 2 1; NaN NaN 2], zeros(3, 3)]
const EIGEN_FAIL = [fill(NaN, 1, 1), [1.0 NaN; 0 1], [1.0 0; 0 -Inf], [1.0 0 Inf; 0 1 0; 0 0 1]]
qr_case(m, n) = [sin(i * j) + (i == j) * (isodd(i) ? -2.0 : 2.0) for i in 1:m, j in 1:n]
const QR_FULL = [fill(-2.0, 1, 1), [3.0 4; 0 5], qr_case(5, 3), qr_case(4, 4), qr_case(2, 5), qr_case(40, 6),
                 qr_case(5, 3) .* [1e200 1 1e-200], 1e300 .* qr_case(2, 5)]
# A zero column and a repeated one: `Q * R`, not the factors, is determined.
const QR_DEFICIENT = [[0.0 1; 0 2; 0 3], [1.0 1 2; 2 2 0; 3 3 1; 4 4 5]]
const QR_FAIL = [fill(Inf, 1, 1), [1.0 2; NaN 3; 4 5], [1.0 2 3; 4 5 -Inf]]
projector(values, vectors, value) = (V = vectors[:, abs.(values .- value) .< 1e-8]; V * V')
# Equal factors where the rule determines them, else what is determined.
relative(a, b) = size(a) == size(b) && isapprox(a, b; rtol = 1e-10, atol = 1e-11 * maximum(abs, b; init = 0.0))
columns(a, b) = size(a) == size(b) && all(relative(a[:, j], b[:, j]) for j in axes(b, 2))
function same_eigen(A, got, expected)
    (w, V), (values, vectors, ok) = got, expected
    ok || return isequal(w, values) && isequal(V, vectors)
    any(isequal(A), EIGEN_REPEATED) || return relative(w, values) && close(V, vectors)
    close(w, values) && all(close(projector(w, V, x), projector(values, vectors, x)) for x in values)
end
function same_qr(A, got, expected)
    (Q, R), (Q0, R0, ok) = got, expected
    ok || return isequal(Q, Q0) && isequal(R, R0)
    any(isequal(A), QR_DEFICIENT) || return close(Q, Q0) && columns(R, R0)
    close(Q' * Q, Q0' * Q0) && close(Q * R, A) && all(>=(0), diag(R))
end
# The same for the numbers of all outputs in one row, `ok` last.
function same_eigen_row(A, row)
    n, expected = size(A, 1), rk_try_symmetric_eigen(A)
    length(row) == n + n^2 + 1 && row[end] == expected[3] &&
        same_eigen(A, (row[1:n], reshape(row[(n + 1):(end - 1)], n, n)), expected)
end
function same_qr_row(A, row)
    (m, n), k, expected = size(A), minimum(size(A)), rk_try_qr(A)
    length(row) == m * k + k * n + 1 && row[end] == expected[3] &&
        same_qr(A, (reshape(row[1:(m * k)], m, k), reshape(row[(m * k + 1):(end - 1)], k, n)), expected)
end
# `loss` by central differences in the entries of `A` that it reads.
function differences(loss, A, reads)
    [reads(i, j) ? (E = zeros(size(A)); E[i, j] = 1e-6; (loss(A + E) - loss(A - E)) / 2e-6) : 0.0
     for i in axes(A, 1), j in axes(A, 2)]
end
loss_reference(A, b) = sum(abs2, cholesky(Symmetric(A, :L)).L \ b) + cholesky(Symmetric(A, :L)).L[1, 1]

const factor = prepare(try_factor; want = (:L, :ok))
const solve = prepare(try_solve; want = (:z, :ok))
const upper = prepare(try_upper; want = (:Z, :ok))
const transposed = prepare(try_transposed; want = (:z, :ok))
const metric = prepare(try_metric; want = :loss)
const loss = prepare(try_loss; want = :loss)
const eigen_loss = prepare(try_eigen; want = :loss)
const qr_loss = prepare(try_qr; want = :loss)

@testset "success as a value: native Julia" begin
    for A in CASES
        n, b, before = size(A, 1), vector(size(A, 1)), copy(A)
        L, ok = @inferred rk_try_cholesky_lower(A)
        z, solved = @inferred rk_try_triangular_solve(L, b)
        @test isequal(A, before)
        @test ok === solved === any(isequal(A), SUCCEED)
        if ok
            @test L == rk_cholesky_lower(A) && z == L \ b
            @test close(Matrix(L), Matrix(cholesky(Symmetric(A, :L)).L))
        else
            @test_throws PosDefException rk_cholesky_lower(A)
            @test isequal(parent(L), failed_factor(n)) && isequal(z, fill(NaN, n))
        end
        @test isequal(Matrix(factor(A)[1]), Matrix(L)) && factor(A)[2] === ok
        @test isequal(solve(A, b), (z, ok))
    end
    @test rk_try_cholesky_lower(zeros(0, 0)) == (LowerTriangular(zeros(0, 0)), true)
    @test_throws ArgumentError rk_try_cholesky_lower(zeros(2, 3))
    @test_throws DimensionMismatch rk_try_triangular_solve(LowerTriangular(ones(2, 2)), ones(3))
    # Element types are those of `\`, after a failure too.
    for (T, b) in ((Float32[2 0; 1 4], Float32[1, 2]), ([2 0; 1 4], [1, 2]), ([2 0; 1 4], Float32[1 2; 3 4]))
        x, ok = rk_try_triangular_solve(LowerTriangular(T), b)
        T[1, 1] = 0
        y, failed = rk_try_triangular_solve(LowerTriangular(T), b)
        @test ok && !failed && typeof(x) === typeof(y) && all(isnan, y) && size(y) == size(b)
    end
end

@testset "one order and sign: native Julia" begin
    # The first entry that ties with the largest is positive.
    leading(v) = v[findfirst(>=((1 - 1e-6) * maximum(abs, v)), abs.(v))] > 0
    for A in [EIGEN_DISTINCT; EIGEN_REPEATED]
        S, before = Matrix(Symmetric(A)), copy(A)
        values, vectors, ok = @inferred rk_try_symmetric_eigen(A)
        @test ok && isequal(A, before) && issorted(values) && all(leading, eachcol(vectors))
        @test relative(S * vectors, vectors * Diagonal(values)) && close(vectors'vectors, Matrix(I, size(A)...))
        @test values == eigen(Symmetric(A)).values
        @test isequal(prepare(try_eigen; want = (:values, :vectors, :ok))(A), (values, vectors, ok))
    end
    @test rk_try_symmetric_eigen([2.0 1; 1 2])[2] ≈ [1 1; -1 1] / sqrt(2)
    for A in EIGEN_FAIL
        n = size(A, 1)
        @test isequal(@inferred(rk_try_symmetric_eigen(A)), (fill(NaN, n), fill(NaN, n, n), false))
        @test eigen_loss(A) === A[1, 1] || isequal(eigen_loss(A), A[1, 1])
    end
    for A in [QR_FULL; QR_DEFICIENT]
        (m, n), k, before = size(A), minimum(size(A)), copy(A)
        Q, R, ok = @inferred rk_try_qr(A)
        @test ok && A == before && size(Q) == (m, k) && size(R) == (k, n)
        @test columns(Q * R, A) && close(Q'Q, Matrix(I, k, k)) && istriu(R) && all(>=(0), diag(R))
        @test isequal(prepare(try_qr; want = (:Q, :R, :ok))(A), (Q, R, ok))
    end
    for A in QR_FAIL
        (m, n), k = size(A), minimum(size(A))
        @test isequal(@inferred(rk_try_qr(A)), (fill(NaN, m, k), [i <= j ? NaN : 0.0 for i in 1:k, j in 1:n], false))
        @test isequal(qr_loss(A), A[1, 1])
    end
    @test rk_try_symmetric_eigen(zeros(0, 0)) == (zeros(0), zeros(0, 0), true)
    @test rk_try_qr(zeros(4, 0)) == (zeros(4, 0), zeros(0, 0), true)
    @test_throws DimensionMismatch rk_try_symmetric_eigen(zeros(2, 3))
end

@testset "success as a value: ordinary reverse" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for A in CASES
        n, b = size(A, 1), vector(size(A, 1))
        g = gradient(a -> loss(a, b), backend, A)
        gb = gradient(b -> loss(A, b), backend, b)
        if last(rk_try_cholesky_lower(A))
            @test loss(A, b) ≈ loss_reference(A, b)
            h = 1e-6
            for (i, j) in unique([(1, 1), (n, 1), (n, n)])
                E = zeros(n, n)
                E[i, j] = h
                @test g[i, j] ≈ (loss_reference(A + E, b) - loss_reference(A - E, b)) / 2h rtol = 1e-5 atol = 1e-7
            end
            @test all(iszero, triu(g, 1))
        else
            # The other branch's derivative, with nothing from the factor.
            @test isequal(loss(A, b), sum(abs2, b) + A[1, 1]) && gb == 2b
            if zero_or_nan_pivot(A)
                # Enzyme's reverse of a failed `potrf!` turns the discarded
                # factor's zero adjoint into NaN
                # (`benchmark/enzyme_failed_potrf_mwe.jl`).
                @test_broken g == first(fallback_gradient(A, b))
            else
                @test g == first(fallback_gradient(A, b))
            end
        end
    end
end

@testset "success as a value: JAX" begin
    source = jax_source(try_factor; want = (:L, :ok))
    # One emitted body whatever the matrix, and no check that raises.
    @test occursin("symmetrize_input=False", source.text) && !occursin("positive definite", source.text)
    hosted = [jax_source(try_solve; have = (:A, :b), want = (:z, :ok), data = (; A)) for A in (first(SUCCEED), last(FAIL))]
    @test hosted[1].text == hosted[2].text
    # One decomposition, inside the branch a failed matrix does not take.
    @test count("jnp.linalg.eigh(", jax_source(try_eigen; want = (:values, :vectors, :ok)).text) == 1
    @test count("jnp.linalg.qr(", jax_source(try_qr; want = (:Q, :R, :ok)).text) == 1
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            sources = (; factor = source, solve = jax_source(try_solve; want = (:z, :ok)),
                       upper = jax_source(try_upper; want = (:Z, :ok)),
                       transposed = jax_source(try_transposed; want = (:z, :ok)),
                       metric = jax_source(try_metric; want = :loss), loss = jax_source(try_loss; want = :loss),
                       hosted = first(hosted),
                       eigen = jax_source(try_eigen; want = (:values, :vectors, :ok)),
                       eigen_loss = jax_source(try_eigen; want = :loss),
                       qr = jax_source(try_qr; want = (:Q, :R, :ok)), qr_loss = jax_source(try_qr; want = :loss))
            for (name, src) in pairs(sources)
                write(joinpath(dir, string(name) * ".py"), src)
            end
            program = """
                import importlib.util, pathlib
                import jax, jax.numpy as jnp, numpy as np
                def load(name):
                    spec = importlib.util.spec_from_file_location(name, pathlib.Path($(_rk_py(dir))) / (name + '.py'))
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    return m
                factor, solve, upper, transposed, metric, loss, hosted, eigen, eigen_loss, qr, qr_loss = map(load,
                    ('factor', 'solve', 'upper', 'transposed', 'metric', 'loss', 'hosted',
                     'eigen', 'eigen_loss', 'qr', 'qr_loss'))
                def same(got, expected, ok):
                    got, expected = np.asarray(got), np.asarray(expected)
                    assert got.shape == expected.shape, (got.shape, expected.shape)
                    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-11, equal_nan=True)
                    ok or np.testing.assert_array_equal(got, expected)
                """
            backend = AutoEnzyme(; mode = Enzyme.Reverse)
            loss_gradient(A, b) = last(rk_try_cholesky_lower(A)) ?
                (gradient(a -> loss(a, b), backend, A), gradient(b -> loss(A, b), backend, b)) :
                fallback_gradient(A, b)
            for A in CASES
                n = size(A, 1)
                b = vector(n)
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, b)
                g, gb = loss_gradient(A, b)
                program *= """
                    A, b, ok = $(_rk_py_input(A)), $(_rk_py_input(b)), $(_rk_py(ok))
                    L, got = jax.jit(factor.kernel)(A)
                    assert got.dtype == jnp.bool_ and bool(got) == ok
                    same(L, $(_rk_py_input(Matrix(L))), ok)
                    z, got = jax.jit(solve.kernel)(A, b)
                    assert bool(got) == ok
                    same(z, $(_rk_py_input(z)), ok)
                    z, got = jax.jit(hosted.kernel)(b=b, **hosted.prepare_data(A=A))
                    assert bool(got) == ok
                    same(z, $(_rk_py_input(z)), ok)
                    value, (g, gb) = jax.jit(jax.value_and_grad(loss.kernel, argnums=(0, 1)))(A, b)
                    np.testing.assert_allclose(value, $(_rk_py(loss(A, b))), rtol=1e-11, equal_nan=True)
                    np.testing.assert_allclose(g, $(_rk_py_input(g)), rtol=1e-9, atol=1e-11)
                    np.testing.assert_allclose(gb, $(_rk_py_input(gb)), rtol=1e-9, atol=1e-11)
                    """
            end
            # A batch: failed lanes beside lanes that succeed. Each lane's
            # value, flag and gradient are those of the lane alone.
            lanes = [failing(3, 1, 0.0), spd(3), failing(3, 3, -2.0), 2 .* spd(3), failing(3, 2, NaN)]
            b, previous = vector(3), [2.0 0 0; 1 3 0; 0.5 0.25 1.5]
            program *= """
                As = np.stack([$(join(_rk_py_input.(lanes), ", "))])
                b, previous = $(_rk_py_input(b)), $(_rk_py_input(previous))
                oks = $(_rk_py([last(rk_try_cholesky_lower(A)) for A in lanes]))
                Ls, got = jax.jit(jax.vmap(factor.kernel))(As)
                assert got.tolist() == oks
                same(Ls, np.stack([$(join((_rk_py_input(Matrix(first(rk_try_cholesky_lower(A)))) for A in lanes), ", "))]), True)
                values = jax.jit(jax.vmap(lambda A: metric.kernel(A, previous, b)))(As)
                np.testing.assert_allclose(values, $(_rk_py([metric(A, previous, b) for A in lanes])), rtol=1e-11)
                values, g = jax.jit(jax.vmap(jax.value_and_grad(loss.kernel), in_axes=(0, None)))(As, b)
                np.testing.assert_allclose(values, $(_rk_py([loss(A, b) for A in lanes])), rtol=1e-11)
                np.testing.assert_allclose(g, np.stack([$(join((_rk_py_input(first(loss_gradient(A, b))) for A in lanes), ", "))]), rtol=1e-9, atol=1e-11)
                """
            for U in (UpperTriangular([2.0 1; 0 4]), UpperTriangular([2.0 1; 0 0]), UpperTriangular([NaN 1; 0 4]))
                B = [1.0 2 3; 4 5 6]
                A = Matrix(U)
                Z, ok = rk_try_triangular_solve(U, B)
                lower = Matrix(transpose(U))
                z, _ = rk_try_triangular_solve(U, B[:, 1])
                program *= """
                    Z, got = jax.jit(upper.kernel)($(_rk_py_input(A)), $(_rk_py_input(B)))
                    assert bool(got) == $(_rk_py(ok))
                    same(Z, $(_rk_py_input(Z)), $(_rk_py(ok)))
                    z, got = jax.jit(transposed.kernel)($(_rk_py_input(lower)), $(_rk_py_input(B[:, 1])))
                    assert bool(got) == $(_rk_py(ok))
                    same(z, $(_rk_py_input(z)), $(_rk_py(ok)))
                    """
            end
            # The factors go back to Julia, which compares them as it does those
            # of C++. The batches hold failed lanes; each lane's gradient is that
            # of the lane alone.
            eigens = [EIGEN_DISTINCT; EIGEN_REPEATED; EIGEN_FAIL]
            qrs = [QR_FULL; QR_DEFICIENT; QR_FAIL]
            eigen_lanes = [EIGEN_FAIL[2], eigen_case(2), EIGEN_FAIL[3], [2.0 1; NaN 2]]
            qr_lanes = [QR_FAIL[2], qr_case(3, 2), [1.0 2; 3 Inf; 0 1], 2 .* qr_case(3, 2)]
            first_only(A) = [i == j == 1 ? 1.0 : 0.0 for i in axes(A, 1), j in axes(A, 2)]
            eigen_gradients = [last(rk_try_symmetric_eigen(A)) ? differences(eigen_loss, A, <=) : first_only(A)
                               for A in eigen_lanes]
            qr_gradients = [last(rk_try_qr(A)) ? differences(qr_loss, A, (i, j) -> true) : first_only(A) for A in qr_lanes]
            program *= """
                def show(*arrays):
                    print('FACTORS', *(repr(float(x)) for a in arrays for x in np.asarray(a).ravel(order='F')))
                for A in ($(join(_rk_py_input.(eigens), ", ")),):
                    show(*jax.jit(eigen.kernel)(A))
                for A in ($(join(_rk_py_input.(qrs), ", ")),):
                    show(*jax.jit(qr.kernel)(A))
                for f, g, As, expected in (
                        (eigen, eigen_loss, np.stack([$(join(_rk_py_input.(eigen_lanes), ", "))]),
                         np.stack([$(join(_rk_py_input.(eigen_gradients), ", "))])),
                        (qr, qr_loss, np.stack([$(join(_rk_py_input.(qr_lanes), ", "))]),
                         np.stack([$(join(_rk_py_input.(qr_gradients), ", "))]))):
                    batch = jax.jit(jax.vmap(f.kernel))(As)
                    assert batch[2].tolist() == [False, True, False, True]
                    for i, A in enumerate(As):
                        for got, one in zip(batch, jax.jit(f.kernel)(A)):
                            same(got[i], one, False if i % 2 == 0 else True)
                    np.testing.assert_allclose(jax.jit(jax.vmap(jax.grad(g.kernel)))(As), expected, rtol=1e-6, atol=1e-7)
                assert [x.shape for x in eigen.kernel(np.zeros((0, 0)))] == [(0,), (0, 0), ()]
                assert [x.shape for x in qr.kernel(np.zeros((4, 0)))] == [(4, 0), (0, 0), ()]
                """
            program *= """
                try:
                    jax.block_until_ready(factor.kernel(np.zeros((2, 3))))
                except Exception as e:
                    assert 'needs a square matrix' in str(e), str(e)
                else:
                    raise AssertionError('a matrix that is not square did not raise')
                jax.effects_barrier()
                print('success as a value in JAX passed')
                """
            script = joinpath(dir, "check.py")
            write(script, program)
            output = IOBuffer()
            @test success(pipeline(`$RK_JAX_PYTHON $script`; stdout = output, stderr))
            rows = [parse.(Float64, split(line)[2:end]) for line in eachline(seekstart(output)) if startswith(line, "FACTORS")]
            @test length(rows) == length(eigens) + length(qrs)
            for (A, row) in zip(eigens, rows)
                @test same_eigen_row(A, row)
            end
            for (A, row) in zip(qrs, rows[(length(eigens) + 1):end])
                @test same_qr_row(A, row)
            end
        end
    end
end

# --- C++ and WebAssembly -------------------------------------------------------

const EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorIn; data::Ptr{Float64}; length::Int64; end
struct MatrixOut; data::Ptr{Float64}; capacity::Int64; rows::Int64; cols::Int64; end
struct VectorOut; data::Ptr{Float64}; capacity::Int64; length::Int64; end
port(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)
port(x::Vector{Float64}) = VectorIn(pointer(x), length(x))

# `(status, values..., ok)` of an entry with array outputs and then a Bool.
function call(handle, name, outputs::Tuple, args...)
    buffers = map(_ -> fill(-99.0, 2048), outputs)
    inputs = Ref(map(port, args))
    GC.@preserve args buffers begin
        empty = map((O, buffer) -> O === MatrixOut ? MatrixOut(pointer(buffer), 2048, -1, -1) :
                                   VectorOut(pointer(buffer), 2048, -1), outputs, buffers)
        out = Ref((empty..., 0x07))
        status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, out)
        status == 0 || return (status, map(_ -> nothing, outputs)..., nothing)
        ok = last(out[])
        @assert ok in (0x00, 0x01)
        values = map((r, buffer) -> r isa MatrixOut ? reshape(buffer[1:(r.rows * r.cols)], r.rows, r.cols) :
                                    buffer[1:r.length], Base.front(out[]), buffers)
        return (status, values..., ok == 0x01)
    end
end
call(handle, name, O::Type, args...) = call(handle, name, (O,), args...)

const ENTRIES = [cpp_entry(spec; want, name) for (spec, want, name) in (
    (try_factor, (:L, :ok), :try_factor), (try_solve, (:z, :ok), :try_solve),
    (try_upper, (:Z, :ok), :try_upper), (try_transposed, (:z, :ok), :try_transposed),
    (try_loss, :loss, :try_loss), (try_metric, :loss, :try_metric),
    (try_eigen, (:values, :vectors, :ok), :try_eigen), (try_qr, (:Q, :R, :ok), :try_qr))]

@testset "success as a value: C++" begin
    @test_throws CppEmissionError cpp_source(try_factor; want = :L, runtime = :exceptions)
    compiler = Sys.which("c++")
    if compiler === nothing || !isdir(EIGEN_INCLUDE)
        @test_skip "a C++17 compiler and Eigen's headers are needed"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, join(getfield.(ENTRIES, :source), "\n"))
            run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $library`)
            handle = Libdl.dlopen(library)
            for A in CASES
                b = vector(size(A, 1))
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, b)
                status, value, got = call(handle, :try_factor, MatrixOut, A)
                @test status == 0 && got === ok && same(ok, value, Matrix(L))
                status, value, got = call(handle, :try_solve, VectorOut, A, b)
                @test status == 0 && got === ok && same(ok, value, z)
            end
            for A in ([2.0 1; 0 4], [2.0 1; 0 0], [NaN 1; 0 4])
                B = [1.0 2 3; 4 5 6]
                Z, ok = upper(A, B)
                status, value, got = call(handle, :try_upper, MatrixOut, A, B)
                @test status == 0 && got === ok && same(ok, value, Z)
                lower = Matrix(transpose(A))
                z, ok = transposed(lower, B[:, 1])
                status, value, got = call(handle, :try_transposed, VectorOut, lower, B[:, 1])
                @test status == 0 && got === ok && same(ok, value, z)
            end
            for A in [EIGEN_DISTINCT; EIGEN_REPEATED; EIGEN_FAIL; [zeros(0, 0)]]
                status, values, vectors, got = call(handle, :try_eigen, (VectorOut, MatrixOut), A)
                expected = rk_try_symmetric_eigen(A)
                @test status == 0 && got === expected[3] && same_eigen(A, (values, vectors), expected)
            end
            for A in [QR_FULL; QR_DEFICIENT; QR_FAIL; [zeros(4, 0)]]
                status, Q, R, got = call(handle, :try_qr, (MatrixOut, MatrixOut), A)
                expected = rk_try_qr(A)
                @test status == 0 && got === expected[3] && same_qr(A, (Q, R), expected)
            end
            @test first(call(handle, :try_eigen, (VectorOut, MatrixOut), zeros(2, 3))) == 1
            # A wrong shape is an argument error, status 1, not a failure.
            @test first(call(handle, :try_factor, MatrixOut, zeros(2, 3))) == 1
            @test first(call(handle, :try_solve, VectorOut, spd(3), vector(2))) == 1
            Libdl.dlclose(handle)
        end
    end
end

@testset "success as a value: WebAssembly" begin
    sysroot = get(ENV, "RK_WASI_SYSROOT", "")
    node = Sys.which("node")
    clang, clangxx = Sys.which("clang-21"), Sys.which("clang++-21")
    wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
    if isempty(sysroot) || node === nothing || clang === nothing || clangxx === nothing || wasmld === nothing
        @test_skip "the WebAssembly build needs RK_WASI_SYSROOT, clang-21, clang++-21, wasm-ld and Node"
    else
        mktempdir() do dir
            target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
            cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                   "-fno-exceptions"; "-std=c++17"; "-O2"; "-isystem"; EIGEN_INCLUDE]
            write(joinpath(dir, "unit.cpp"), join(getfield.(ENTRIES, :source), "\n"))
            run(`$clangxx $cxx -c $(joinpath(dir, "unit.cpp")) -o $(joinpath(dir, "kernel.o"))`)
            bindings = cpp_wasm_bindings(ENTRIES)
            write(joinpath(dir, "shim.c"), bindings.c)
            write(joinpath(dir, "bindings.mjs"), bindings.js)
            run(`$clang $target -O2 -c $(joinpath(dir, "shim.c")) -o $(joinpath(dir, "shim.o"))`)
            lib = joinpath(sysroot, "lib", "wasm32-wasip1")
            wasm = joinpath(dir, "module.wasm")
            run(`$wasmld --no-entry -o $wasm $(joinpath(dir, "kernel.o")) $(joinpath(dir, "shim.o"))
                 $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
            js(x::Float64) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Infinity" : "-Infinity") : repr(x)
            js(x::Vector) = "[" * join(js.(x), ", ") * "]"
            js(x::Matrix) = "{ data: " * js(vec(x)) * ", rows: $(size(x, 1)), cols: $(size(x, 2)) }"
            cases = [A for A in CASES if size(A, 1) <= 8]
            eigens = [EIGEN_DISTINCT; EIGEN_REPEATED; EIGEN_FAIL]
            qrs = [QR_FULL; QR_DEFICIENT; QR_FAIL]
            write(joinpath(dir, "driver.mjs"), """
            import { readFileSync } from 'node:fs';
            import { bind } from './bindings.mjs';
            const module = await WebAssembly.compile(readFileSync(process.argv[2]));
            const imports = {};
            for (const { module: m, name } of WebAssembly.Module.imports(module)) {
              imports[m] ??= {};
              imports[m][name] = () => { throw new Error(`import \${m}.\${name} called`); };
            }
            const rk = bind((await WebAssembly.instantiate(module, imports)).exports);
            for (const [A, b] of [$(join(("[$(js(A)), $(js(vector(size(A, 1))))]" for A in cases), ", "))]) {
              const f = rk.try_factor({ A }), s = rk.try_solve({ A, b });
              console.log([Number(f.ok), Number(s.ok), ...f.L.data, ...s.z].map(v => v.toPrecision(17)).join(' '));
            }
            for (const A of [$(join(js.(eigens), ", "))]) {
              const e = rk.try_eigen({ A });
              console.log([...e.values, ...e.vectors.data, Number(e.ok)].map(v => v.toPrecision(17)).join(' '));
            }
            for (const A of [$(join(js.(qrs), ", "))]) {
              const f = rk.try_qr({ A });
              console.log([...f.Q.data, ...f.R.data, Number(f.ok)].map(v => v.toPrecision(17)).join(' '));
            }
            """)
            lines = readlines(`$node $(joinpath(dir, "driver.mjs")) $wasm`)
            for (A, line) in zip(cases, lines)
                n = size(A, 1)
                L, ok = rk_try_cholesky_lower(A)
                z, _ = rk_try_triangular_solve(L, vector(n))
                values = parse.(Float64, split(line))
                @test values[1] == values[2] == ok
                @test same(ok, reshape(values[3:(2 + n^2)], n, n), Matrix(L)) && same(ok, values[(3 + n^2):end], z)
            end
            @test length(lines) == length(cases) + length(eigens) + length(qrs)
            rows = [parse.(Float64, split(line)) for line in lines[(length(cases) + 1):end]]
            for (A, row) in zip(eigens, rows)
                @test same_eigen_row(A, row)
            end
            for (A, row) in zip(qrs, rows[(length(eigens) + 1):end])
                @test same_qr_row(A, row)
            end
        end
    end
end

end
