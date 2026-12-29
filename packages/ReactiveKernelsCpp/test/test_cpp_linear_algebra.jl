module CppLinearAlgebraTests

# Dense linear algebra in emitted C++ (src/cpp_linalg.jl): Cholesky factors,
# triangular solves, QR factorizations and symmetric eigendecompositions
# through Eigen in the portable runtime, and matrix products in both runtimes.
# Each emitted kernel is compiled and compared with the native `prepare` of
# the same kernel. Eigen's headers come from Eigen_jll, or from
# `RK_CPP_EIGEN_INCLUDE`. Static Enzyme gradients run when
# `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin of libEnzyme
# `a3d684b9` or later (with clang++-21 and opt-21), and a WebAssembly build when `RK_WASI_SYSROOT` names a
# wasi-sysroot and clang-21, clang++-21, wasm-ld and Node are installed.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, LinearAlgebra, Enzyme
import Eigen_jll

const EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end

@kernel la_cholesky(A::Matrix{Float64}) = begin L = rk_cholesky_lower(A) end
@kernel la_solves(A::Matrix{Float64}, b::Vector{Float64}, B::Matrix{Float64}) = begin
    lower = LowerTriangular(A) \ b
    upper = UpperTriangular(A) \ b
    lower_t = transpose(LowerTriangular(A)) \ b
    upper_t = UpperTriangular(A)' \ b
    lower_m = LowerTriangular(A) \ B
    upper_tm = transpose(UpperTriangular(A)) \ B
end
# PPL's covariance factor: its failure is the caller's exception.
@kernel la_covariance_factor(A::Matrix{Float64}) = begin
    F = ReactiveKernels._cholesky_lower(A, ArgumentError("the covariance is not positive definite"))
end
@kernel la_cholesky_solve(A::Matrix{Float64}, b::Vector{Float64}) = begin
    L = rk_cholesky_lower(A)
    x = transpose(L) \ (L \ b)
end
@kernel la_qr(A::Matrix{Float64}) = begin
    F = qr(A)
    Q = Matrix(F.Q)
    R = F.R
end
@kernel la_qr_pair(A::Matrix{Float64}) = begin
    Q = begin
        (Qf, Rf) = qr(A)
        Matrix(Qf)
    end
end
@kernel la_least_squares(A::Matrix{Float64}, y::Vector{Float64}) = begin
    x = begin
        F = qr(A)
        UpperTriangular(F.R) \ (transpose(Matrix(F.Q)) * y)
    end
end
@kernel la_eigen(A::Matrix{Float64}) = begin
    E = eigen(Symmetric(A))
    values = E.values
    vectors = E.vectors
    lower_values = eigvals(Symmetric(A, :L))
end
@kernel la_products(M::Matrix{Float64}, N::Matrix{Float64}, P::Matrix{Float64}, v::Vector{Float64}) = begin
    MN = M * N
    Mtv = transpose(M) * v
    MtP = M' * P
    MMt = M * transpose(M)
    MNtt = M * transpose(transpose(N))
    Mt = Matrix(transpose(M))
end
@kernel la_structured(A::Matrix{Float64}, v::Vector{Float64}, N::Matrix{Float64}) = begin
    Lv = LowerTriangular(A) * v
    Utv = transpose(UpperTriangular(A)) * v
    LN = LowerTriangular(A) * N
    NU = N * UpperTriangular(A)
    UNt = UpperTriangular(A) * transpose(N)
    S = Symmetric(A)
    SL = Symmetric(A, :L)
    L = LowerTriangular(A)
end

# Ordinary reverse through the solves, the products and the factor.
@kernel la_solve_loss(A::Matrix{Float64}, b::Vector{Float64}, w::Vector{Float64}) = begin
    result = dot(transpose(LowerTriangular(A)) \ (LowerTriangular(A) \ b), w) +
             dot(UpperTriangular(A) \ b, w)
end
@kernel la_product_loss(M::Matrix{Float64}, N::Matrix{Float64}, w::Vector{Float64}, u::Vector{Float64}) = begin
    result = dot(transpose(M) * ((M * N) * w), u)
end
@kernel la_cholesky_loss(A::Matrix{Float64}, b::Vector{Float64}, w::Vector{Float64}) = begin
    result = dot(rk_cholesky_lower(A) \ b, w)
end

@kernel la_entries(A::Matrix{Float64}) = begin
    y_exp = exp.(A)
    y_log = log.(A)
    y_sqrt = sqrt.(A)
    y_sin = sin.(A)
    y_cos = cos.(A)
    y_tan = tan.(A)
    y_tanh = tanh.(A)
    y_atanh = atanh.(A)
end

# Kernels the emitter refuses.
@kernel la_dense_solve(A::Matrix{Float64}, b::Vector{Float64}) = begin x = A \ b end
@kernel la_plain_eigen(A::Matrix{Float64}) = begin v = eigvals(A) end
@kernel la_implicit_q(A::Matrix{Float64}, y::Vector{Float64}) = begin x = qr(A).Q * y end
@traceable function written_in_la_wrapper_write(A)
    T = LowerTriangular(A)
    T[2, 1] = 1.0
    T
end
@kernel la_wrapper_write(A::Matrix{Float64}) = begin
    L = written_in_la_wrapper_write(A)
end
@kernel la_double_transpose(M::Matrix{Float64}) = begin P = transpose(M) * transpose(M) end

# Each compiled entry is one WANT of one kernel: (kernel, WANT, entry name).
const ENTRIES = Tuple{Any,Symbol,Symbol}[]
for (spec, name, wants) in (
        (la_cholesky, :la_cholesky, (:L,)), (la_covariance_factor, :la_covariance_factor, (:F,)),
        (la_solves, :la_solves, (:lower, :upper, :lower_t, :upper_t, :lower_m, :upper_tm)),
        (la_cholesky_solve, :la_cholesky_solve, (:x,)), (la_qr, :la_qr, (:Q, :R)),
        (la_qr_pair, :la_qr_pair, (:Q,)), (la_least_squares, :la_least_squares, (:x,)),
        (la_eigen, :la_eigen, (:values, :vectors, :lower_values)),
        (la_products, :la_products, (:MN, :Mtv, :MtP, :MMt, :MNtt, :Mt)),
        (la_structured, :la_structured, (:Lv, :Utv, :LN, :NU, :UNt, :S, :SL, :L)),
        (la_entries, :la_entries, (:y_exp, :y_log, :y_sqrt, :y_sin, :y_cos, :y_tan, :y_tanh, :y_atanh)))
    for want in wants
        push!(ENTRIES, (spec, want, Symbol(name, :_, want)))
    end
end
entry_name(spec, want) = only(e[3] for e in ENTRIES if e[1] === spec && e[2] === want)

const PREPARED = IdDict{Any,Any}()
native(spec, want, args...) = get!(() -> prepare(spec; want), PREPARED, (spec, want))(args...)

# The portable record ABI: inputs in HAVE order, one output.
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorIn; data::Ptr{Float64}; length::Int64; end
struct MatrixOut; data::Ptr{Float64}; capacity::Int64; rows::Int64; cols::Int64; end
struct VectorOut; data::Ptr{Float64}; capacity::Int64; length::Int64; end
port(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)
port(x::Vector{Float64}) = VectorIn(pointer(x), length(x))

# `(status, value)` of the entry; `value` is `nothing` unless the status is 0.
function call(handle, name, matrix::Bool, args...; capacity = 2048)
    fn = Libdl.dlsym(handle, name)
    out = fill(-99.0, capacity)
    inputs = Ref(map(port, args))
    GC.@preserve args out begin
        if matrix
            o = Ref((MatrixOut(pointer(out), capacity, -1, -1),))
            status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, o)
            r = o[][1]
            return status, status == 0 ? reshape(out[1:(r.rows * r.cols)], r.rows, r.cols) : nothing
        end
        o = Ref((VectorOut(pointer(out), capacity, -1),))
        status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, o)
        return status, status == 0 ? out[1:o[][1].length] : nothing
    end
end

# A symmetric positive definite matrix of size n with `upper` in its strict
# upper triangle, which the factorization must not read.
function spd(n; upper = NaN)
    X = reshape(collect(range(-1.0; step = 0.37, length = n * n)), n, n)
    A = X * X' + n * I
    for j in 1:n, i in 1:(j - 1)
        A[i, j] = upper
    end
    A
end
# Symmetric, with eigenvalues near 1, ..., n and at least 0.7 apart
# (Gershgorin), so that each eigenvector is determined up to its sign.
symmetric(n) = [i == j ? Float64(i) : 0.1 / (i + j) for i in 1:n, j in 1:n]
# Distinct entries in both halves and a well-conditioned diagonal.
square(n) = [i == j ? 2.0 + 0.1i : 0.3 * sin(i + 2j) for i in 1:n, j in 1:n]
vector(n) = collect(range(0.5; step = -0.37, length = n))
block(m, n) = [0.3 * cos(i - 2j) + (i == j ? 2.0 : 0.0) for i in 1:m, j in 1:n]
# Eigen and LAPACK round differently; these inputs are well conditioned.
close(a, b) = size(a) == size(b) && isapprox(a, b; rtol = 1e-10, atol = 1e-11)
# Each column of `V` is `W`'s up to its sign: eigenvectors of distinct
# eigenvalues, and QR columns of a full-rank matrix.
same_columns(V, W) = size(V) == size(W) &&
    all(j -> close(V[:, j], W[:, j]) || close(V[:, j], -W[:, j]), axes(V, 2))

const SIZES = (0, 1, 3, 8, 24)

@testset "C++ dense linear algebra" begin
    @testset "emission" begin
        source = cpp_source(la_cholesky; want = :L, runtime = :portable)
        # Eigen's headers and notice are emitted with an Eigen call only.
        @test occursin("#include <Eigen/Cholesky>", source)
        @test occursin("RK_CPP_THIRD_PARTY_NOTICE", source) && occursin("Mozilla Public License", source)
        @test count("rk_cpp::linalg_cholesky<double>(rk_context, ", source) == 1
        # A product needs Eigen's core only, and can be built without it.
        products = cpp_source(la_products; want = :MN, runtime = :portable)
        @test occursin("#include <Eigen/Core>", products) && !occursin("Eigen/Cholesky", products)
        @test occursin("defined(RK_CPP_MATVEC_LOOP)", products)
        @test !occursin("Eigen", cpp_source(la_products; want = :Mt, runtime = :portable))
        @test_throws CppEmissionError cpp_source(la_cholesky_solve; want = :x, runtime = :exceptions)
        # A dense `\` is an LU solve, which is not translated, nor is the
        # eigendecomposition of a matrix not wrapped as `Symmetric`, Julia's
        # implicit full Q as an operator, a write through a wrapper (Julia
        # writes the parent, which the translation does not share), or a
        # product of two transposed matrices.
        for (spec, want) in ((la_dense_solve, :x), (la_plain_eigen, :v), (la_implicit_q, :x),
                             (la_wrapper_write, :L), (la_double_transpose, :P))
            @test_throws CppEmissionError cpp_source(spec; want, runtime = :portable)
        end
    end

    compiler = Sys.which("c++")
    if compiler === nothing || !isdir(EIGEN_INCLUDE)
        @test_skip "a C++17 compiler and Eigen's headers are needed for numerical checks"
        return
    end
    dir = mktempdir()
    file = joinpath(dir, "linalg.cpp")
    library = joinpath(dir, "linalg." * Libdl.dlext)
    write(file, join((cpp_source(spec; want, name, runtime = :portable) for (spec, want, name) in ENTRIES), "\n"))
    run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $library`)
    handle = Libdl.dlopen(library)
    # The compiled entry of a WANT and the native value, for `args`.
    both(spec, want, args...) = (call(handle, entry_name(spec, want), native(spec, want, args...) isa AbstractMatrix, args...),
                                 native(spec, want, args...))
    status(spec, want, args...; matrix = false) = first(call(handle, entry_name(spec, want), matrix, args...))

    @testset "Cholesky factor" begin
        for n in SIZES
            A = spd(n)
            (s, L), expected = both(la_cholesky, :L, A)
            @test s == 0 && close(L, Matrix(expected))
            b = vector(n)
            (s, x), expected = both(la_cholesky_solve, :x, A, b)
            @test s == 0 && close(x, expected)
        end
        # Not square: ArgumentError, status 1. A pivot that is not positive,
        # NaN included: PosDefException, status 4.
        for (A, failure) in ((zeros(3, 2), ArgumentError), ([1.0 NaN; 2.0 1.0], PosDefException),
                             ([NaN 0.0; 0.0 1.0], PosDefException), ([1.0 0.0; 0.0 -1.0], PosDefException))
            @test_throws failure native(la_cholesky, :L, A)
            @test status(la_cholesky, :L, A; matrix = true) == (failure === ArgumentError ? 1 : 4)
        end
        for n in SIZES
            (s, F), expected = both(la_covariance_factor, :F, spd(n))
            @test s == 0 && close(F, expected)
        end
        @test_throws ArgumentError native(la_covariance_factor, :F, [1.0 0.0; 0.0 -1.0])
        @test status(la_covariance_factor, :F, [1.0 0.0; 0.0 -1.0]; matrix = true) == 1
    end

    @testset "a function of each entry" begin
        # Between 0.1 and 0.9, where all of them are defined.
        for n in SIZES, want in (:y_exp, :y_log, :y_sqrt, :y_sin, :y_cos, :y_tan, :y_tanh, :y_atanh)
            (s, y), expected = both(la_entries, want, [0.5 + 0.4 * sin(i + 2j) for i in 1:n, j in 1:n])
            @test s == 0 && close(y, expected)
        end
    end

    @testset "triangular solves" begin
        for n in SIZES
            A, b, B = square(n), vector(n), block(n, 2)
            for want in (:lower, :upper, :lower_t, :upper_t, :lower_m, :upper_tm)
                (s, x), expected = both(la_solves, want, A, b, B)
                @test s == 0 && close(x, expected)
            end
        end
        # Rows that differ: DimensionMismatch, status 1. A zero on the
        # diagonal: Julia's LAPACKException, from 1.11 on SingularException,
        # status 4. A matrix that is not square cannot be a triangle:
        # DimensionMismatch, status 1.
        A = square(3)
        @test_throws DimensionMismatch native(la_solves, :lower, A, vector(4), block(3, 2))
        @test status(la_solves, :lower, A, vector(4), block(3, 2)) == 1
        @test status(la_solves, :lower_m, A, vector(3), block(4, 2); matrix = true) == 1
        A[2, 2] = 0.0
        singular = VERSION < v"1.11" ? LAPACKException : SingularException
        @test_throws singular native(la_solves, :upper_t, A, vector(3), block(3, 2))
        @test status(la_solves, :upper_t, A, vector(3), block(3, 2)) == 4
        @test_throws DimensionMismatch native(la_solves, :lower, zeros(3, 2), vector(3), block(3, 2))
        @test status(la_solves, :lower, zeros(3, 2), vector(3), block(3, 2)) == 1
    end

    @testset "QR factorization" begin
        for (m, n) in ((0, 0), (3, 0), (1, 1), (3, 3), (5, 3), (3, 5), (24, 8), (8, 24))
            A = block(m, n)
            (sq, Q), expected_q = both(la_qr, :Q, A)
            (sr, R), expected_r = both(la_qr, :R, A)
            @test sq == sr == 0
            # LAPACK's reflector signs: the factors are Julia's to rounding.
            @test close(Q, expected_q) && close(R, expected_r)
            @test size(Q) == (m, min(m, n)) && size(R) == (min(m, n), n)
            @test close(Q * R, A) && close(Q' * Q, Matrix(I, min(m, n), min(m, n)))
            (s, Q2), expected = both(la_qr_pair, :Q, A)
            @test s == 0 && close(Q2, expected)
        end
        # Columns without rows: status 1. Julia's dense QR raises ArgumentError
        # up to 1.11 and factors such a matrix from 1.12 on; the statuses are
        # documented as Julia 1.10's.
        # (LAPACK reports the illegal argument on standard output first.)
        VERSION < v"1.12" && @test_throws ArgumentError redirect_stdout(devnull) do
            try
                native(la_qr, :R, zeros(0, 3))
            finally
                Libc.flush_cstdio()
            end
        end
        @test status(la_qr, :R, zeros(0, 3); matrix = true) == 1
        for n in (1, 3, 8)
            A, y = block(n + 4, n), vector(n + 4)
            (s, x), expected = both(la_least_squares, :x, A, y)
            @test s == 0 && close(x, expected) && close(x, A \ y)
        end
    end

    @testset "symmetric eigendecomposition" begin
        for n in SIZES
            # `Symmetric(U)` reads the upper triangle and `Symmetric(L, :L)`
            # the lower one: the other holds a number neither may read.
            S = symmetric(n)
            U, L = copy(S), copy(S)
            for j in 1:n, i in (j + 1):n
                U[i, j] = 7.5
                L[j, i] = 7.5
            end
            (s, values), expected = both(la_eigen, :values, U)
            @test s == 0 && close(values, expected) && issorted(values)
            (s, vectors), expected = both(la_eigen, :vectors, U)
            @test s == 0 && same_columns(vectors, expected)
            @test close(vectors * Diagonal(values) * vectors', S) && close(vectors' * vectors, Matrix(I, n, n))
            (s, lower), expected = both(la_eigen, :lower_values, L)
            @test s == 0 && close(lower, expected) && close(lower, values)
        end
        # A non-finite entry the eigensolver reads: ArgumentError, status 1;
        # one in the triangle it does not read changes nothing.
        A = [1.0 NaN; 0.5 2.0]
        @test_throws ArgumentError native(la_eigen, :values, A)
        @test status(la_eigen, :values, A) == 1
        (s, lower), expected = both(la_eigen, :lower_values, A)
        @test s == 0 && close(lower, expected)
    end

    @testset "products" begin
        for (m, k, p) in ((0, 0, 0), (3, 2, 4), (1, 5, 1), (8, 8, 8), (24, 3, 7), (2, 0, 3))
            M, N, P, v = block(m, k), block(k, p), block(m, p), vector(m)
            for want in (:MN, :Mtv, :MtP, :MMt, :MNtt, :Mt)
                (s, value), expected = both(la_products, want, M, N, P, v)
                @test s == 0 && close(value, expected)
            end
        end
        @test_throws DimensionMismatch native(la_products, :MN, block(3, 2), block(3, 2), block(3, 2), vector(3))
        @test status(la_products, :MN, block(3, 2), block(3, 2), block(3, 2), vector(3); matrix = true) == 1
        @test status(la_products, :Mtv, block(3, 2), block(2, 2), block(3, 2), vector(4)) == 1
        for n in SIZES
            A, v, N = square(n), vector(n), block(2, n)
            for want in (:Lv, :Utv, :LN, :NU, :UNt, :S, :SL, :L)
                args = want in (:LN,) ? (A, v, block(n, 2)) : (A, v, N)
                (s, value), expected = both(la_structured, want, args...)
                @test s == 0 && close(value, Array(expected))
            end
        end
        # A triangle's zero half meets no entry of the other operand: an
        # infinite entry only it would multiply leaves the other sums finite.
        A, v = square(4), [1.0, 2.0, 3.0, Inf]
        (s, value), expected = both(la_structured, :Lv, A, v, block(2, 4))
        @test s == 0 && isequal(value, expected) && all(isfinite, value[1:3])
        N = [1.0 2.0 3.0 4.0; Inf 0.5 0.25 0.125]
        (s, value), expected = both(la_structured, :LN, A, vector(4), Matrix(transpose(N)))
        @test s == 0 && isequal(value[:, 1], expected[:, 1]) && all(isfinite, value[:, 1])
    end

    @testset "static Enzyme reverse" begin
        if any(isnothing, cpp_library_tools())
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            function reverse(spec, active, constants)
                shadows = map(zero, active)
                Enzyme.autodiff(Enzyme.Reverse, prepare(spec; want = :result), Enzyme.Active,
                                map(Enzyme.Duplicated, map(copy, active), shadows)..., map(Enzyme.Const, constants)...)
                shadows
            end
            # Gradient entries' ports are vectors and scalars, so these
            # drivers call the record entries with `__enzyme_autodiff`
            # themselves, which makes the matrices active too.
            driver = raw"""
            extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
            #define RK_SOLVE_DRIVER(name)                                                              \
            static double name##_value(const double* A, int64_t n, const double* b, const double* w) {  \
              name##_inputs in = {{A, n, n}, {b, n}, {w, n}};                                         \
              name##_outputs out = {};                                                                \
              return name(&in, &out) ? 1e300 : out.rk_result;                                          \
            }                                                                                          \
            extern "C" void name##_reverse(const double* A, double* dA, int64_t n, const double* b,    \
                                           double* db, const double* w) {                            \
              __enzyme_autodiff((void*)name##_value, enzyme_dup, A, dA, enzyme_const, n,               \
                                enzyme_dup, b, db, enzyme_const, w);                                  \
            }
            """
            products = raw"""
            RK_SOLVE_DRIVER(la_solve_loss)
            static double product_value(const double* M, const double* N, int64_t m, int64_t k, int64_t p,
                                        const double* w, const double* u) {
              la_product_loss_inputs in = {{M, m, k}, {N, k, p}, {w, p}, {u, k}};
              la_product_loss_outputs out = {};
              return la_product_loss(&in, &out) ? 1e300 : out.rk_result;
            }
            extern "C" void la_product_loss_reverse(const double* M, double* dM, const double* N, double* dN,
                                                    int64_t m, int64_t k, int64_t p, const double* w, const double* u) {
              __enzyme_autodiff((void*)product_value, enzyme_dup, M, dM, enzyme_dup, N, dN, enzyme_const, m,
                                enzyme_const, k, enzyme_const, p, enzyme_const, w, enzyme_const, u);
            }
            """
            mktempdir() do gdir
                # The reverse library of `sources` and `extra`.
                build(tag, sources, extra) = Libdl.dlopen(cpp_library(join(sources, "\n") * "\n" * driver * extra;
                    dir = gdir, name = tag, flags = ["-isystem", EIGEN_INCLUDE]))
                # A gradient entry (docs/src/cpp-gradient.md) differentiates
                # the vector port `b`, with the matrix constant.
                g = build("solves", [cpp_source(la_solve_loss; want = :result, name = :la_solve_loss, runtime = :portable),
                                     cpp_source(la_product_loss; want = :result, name = :la_product_loss, runtime = :portable),
                                     cpp_source(la_solve_loss; want = :result, name = :la_solve_grad, runtime = :portable,
                                                gradient = :b)],
                          products)
                for n in (1, 3, 8)
                    A, b, w = square(n), vector(n), collect(range(0.3; step = 0.21, length = n))
                    dA, db = zero(A), zero(b)
                    ccall(Libdl.dlsym(g, :la_solve_loss_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Int64, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                          A, dA, n, b, db, w)
                    expected_A, expected_b = reverse(la_solve_loss, (A, b), (w,))
                    @test close(dA, expected_A) && close(db, expected_b)
                    value, db = Ref(NaN), zero(b)
                    inputs = Ref((port(A), port(b), port(w)))
                    s = GC.@preserve A b w ccall(Libdl.dlsym(g, :la_solve_grad_gradient), Cint,
                                                 (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}), inputs, value, db)
                    @test s == 0 && value[] ≈ native(la_solve_loss, :result, A, b, w) && close(db, expected_b)
                end
                for (m, k, p) in ((2, 3, 2), (5, 4, 3), (1, 1, 1))
                    M, N, w, u = block(m, k), block(k, p), vector(p), collect(1.0:k)
                    dM, dN = zero(M), zero(N)
                    ccall(Libdl.dlsym(g, :la_product_loss_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64,
                           Ptr{Float64}, Ptr{Float64}), M, dM, N, dN, m, k, p, w, u)
                    expected_M, expected_N = reverse(la_product_loss, (M, N), (w, u))
                    @test close(dM, expected_M) && close(dN, expected_N)
                end
                # Eigen's Cholesky factorization needs libEnzyme `a3d684b9` or
                # later: earlier builds stop the Enzyme pass in
                # `llt_inplace::unblocked`, even for a gradient entry whose
                # factored matrix is constant (Enzyme snag
                # `static-enzyme-ei-246a6a7a`; benchmark/cpp_eigen_enzyme/).
                # `symmetric(n)` is well conditioned at every n (`spd(40)`'s
                # condition number is about 1e6); its strict upper triangle
                # is NaN, which neither reads, and n = 40 takes Eigen's
                # blocked factorization.
                c = build("cholesky", [cpp_source(la_cholesky_loss; want = :result, name = :la_cholesky_loss, runtime = :portable),
                                       cpp_source(la_cholesky_loss; want = :result, name = :la_cholesky_grad,
                                                  runtime = :portable, gradient = :b)],
                          "RK_SOLVE_DRIVER(la_cholesky_loss)\n")
                for n in (1, 3, 8, 40)
                    A = tril(symmetric(n)) + triu(fill(NaN, n, n), 1)
                    b, w = vector(n), collect(range(0.3; step = 0.21, length = n))
                    dA, db = zero(A), zero(b)
                    ccall(Libdl.dlsym(c, :la_cholesky_loss_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Int64, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                          A, dA, n, b, db, w)
                    expected_A, expected_b = reverse(la_cholesky_loss, (A, b), (w,))
                    @test close(dA, expected_A) && close(db, expected_b)
                    value, db = Ref(NaN), zero(b)
                    inputs = Ref((port(A), port(b), port(w)))
                    s = GC.@preserve A b w ccall(Libdl.dlsym(c, :la_cholesky_grad_gradient), Cint,
                                                 (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}), inputs, value, db)
                    @test s == 0 && value[] ≈ native(la_cholesky_loss, :result, A, b, w) && close(db, expected_b)
                end
            end
        end
    end

    @testset "WebAssembly" begin
        sysroot = get(ENV, "RK_WASI_SYSROOT", "")
        node = Sys.which("node")
        wclang, wclangxx = Sys.which("clang-21"), Sys.which("clang++-21")
        wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
        if isempty(sysroot) || node === nothing || wclang === nothing || wclangxx === nothing || wasmld === nothing
            @test_skip "the WebAssembly build needs RK_WASI_SYSROOT, clang-21, clang++-21, wasm-ld and Node"
        else
            mktempdir() do wdir
                entries = [cpp_entry(la_cholesky_solve; want = :x, name = :la_cholesky_solve),
                           cpp_entry(la_qr; want = :R, name = :la_qr_R)]
                target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
                cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                       "-fno-exceptions"; "-std=c++17"; "-O2"; "-isystem"; EIGEN_INCLUDE]
                unit = joinpath(wdir, "unit.cpp")
                write(unit, join(getfield.(entries, :source), "\n"))
                run(`$wclangxx $cxx -c $unit -o $(joinpath(wdir, "kernel.o"))`)
                bindings = cpp_wasm_bindings(entries)
                write(joinpath(wdir, "shim.c"), bindings.c)
                write(joinpath(wdir, "bindings.mjs"), bindings.js)
                run(`$wclang $target -O2 -c $(joinpath(wdir, "shim.c")) -o $(joinpath(wdir, "shim.o"))`)
                lib = joinpath(sysroot, "lib", "wasm32-wasip1")
                module_path = joinpath(wdir, "module.wasm")
                # Eigen's allocation-failure path calls `operator new`, which
                # wasi's C++ ABI library defines.
                run(`$wasmld --no-entry -o $module_path $(joinpath(wdir, "kernel.o")) $(joinpath(wdir, "shim.o"))
                     $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
                A, b, Q = spd(5), vector(5), block(6, 4)
                js(x::Vector) = "[" * join(repr.(x), ", ") * "]"
                js(x::Matrix) = "{ data: " * js(vec(x)) * ", rows: $(size(x, 1)), cols: $(size(x, 2)) }"
                write(joinpath(wdir, "driver.mjs"), """
                import { readFileSync } from 'node:fs';
                import { bind } from './bindings.mjs';
                const module = await WebAssembly.compile(readFileSync(process.argv[2]));
                const imports = {};
                for (const { module: m, name } of WebAssembly.Module.imports(module)) {
                  imports[m] ??= {};
                  imports[m][name] = () => { throw new Error(`import \${m}.\${name} called`); };
                }
                const rk = bind((await WebAssembly.instantiate(module, imports)).exports);
                const x = rk.la_cholesky_solve({ A: $(js(A)), b: $(js(b)) });
                console.log(Array.from(x, v => v.toPrecision(17)).join(' '));
                const R = rk.la_qr_R({ A: $(js(Q)) });
                console.log(Array.from(R.data, v => v.toPrecision(17)).join(' '));
                """)
                lines = readlines(`$node $(joinpath(wdir, "driver.mjs")) $module_path`)
                @test close(parse.(Float64, split(lines[1])), native(la_cholesky_solve, :x, A, b))
                @test close(reshape(parse.(Float64, split(lines[2])), 4, 4), native(la_qr, :R, Q))
            end
        end
    end
end

# Julia's `exp` of a matrix is a function of the whole matrix. `exp.(A)`, of each entry, is
# compiled and compared above.
for f in (:exp, :log, :sqrt, :sin, :cos, :tan, :tanh, :atanh)
    @eval @kernel $(Symbol(:whole_, f))(A::Matrix{Float64}) = begin y = $f(A) end
end
@testset "`$f` of a whole matrix is refused by its name" for f in (:exp, :log, :sqrt, :sin, :cos, :tan, :tanh, :atanh)
    whole = getglobal(@__MODULE__, Symbol(:whole_, f))
    message = "`$f` of a whole `Matrix{Float64}` is not translated; write `$f.(x)` if each entry is meant"
    refusal = try cpp_source(whole; want = :y, runtime = :portable); nothing catch e; e end
    @test refusal isa CppEmissionError && occursin(message, sprint(showerror, refusal))
end

end
