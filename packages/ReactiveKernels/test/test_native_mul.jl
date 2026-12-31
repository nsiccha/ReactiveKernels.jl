module NativeMulTests
using ReactiveKernels, LinearAlgebra, Test
const RK = ReactiveKernels

# A lazily indexed vector, as RKPPL's compact-cell overlay is: its views and
# their reshapes are not strided, so Base's `*` of them runs LinearAlgebra's
# generic `mul!`. It opts in to the companion's loop.
struct LazyVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::LazyVector) = size(v.data)
Base.IndexStyle(::Type{<:LazyVector}) = IndexLinear()
Base.getindex(v::LazyVector, i::Int) = v.data[i]
RK._native_mul_operand(::LazyVector) = true
struct Unopted <: AbstractVector{Float64} end
Base.size(::Unopted) = (2,)
Base.getindex(::Unopted, i::Int) = Float64(i)

_values(T, n, offset) = T === Bool ? Bool[isodd(i + offset) for i in 1:n] :
    T[T(i + offset) for i in 1:n]
_matrix(T, m, n, offset = 0) = reshape(_values(T, m * n, offset), m, n)

# Same value and type as Base, or the same exception.
function _same_as_base(args...)
    expected = try
        *(args...)
    catch err
        err
    end
    actual = try
        RK._native_mul(args...)
    catch err
        err
    end
    expected isa Exception &&
        return typeof(actual) == typeof(expected) &&
               sprint(showerror, actual) == sprint(showerror, expected)
    typeof(actual) == typeof(expected) && size(actual) == size(expected) &&
        isequal(actual, expected)
end

_bytes(args...) = (RK._native_mul(args...); @allocated RK._native_mul(args...))

@testset "native matrix product follows Base" begin
    for T in (Float64, Float32, Int, Bool)
        u = LazyVector(_values(T, 24, 0))
        Z = reshape(view(u, 1:12), 6, 2)
        row = view(Z, 3:3, :)
        products = ((Z, _matrix(T, 2, 3)), (row, transpose(_matrix(T, 3, 2, 1))),
                    (row, _matrix(T, 2, 2)'), (Z, _values(T, 2, 5)),
                    (_matrix(T, 3, 6), Z), (transpose(Z), _matrix(T, 6, 2)),
                    (Z', _values(T, 6, 2)), (_matrix(T, 2, 2), view(u, 13:14)),
                    (Z, view(u, 13:14)), (Z, reshape(view(u, 13:16), 2, 2)),
                    (reshape(view(u, 1:0), 0, 2), _matrix(T, 2, 3)),
                    (reshape(view(u, 1:0), 3, 0), _matrix(T, 0, 2)),
                    (reshape(view(u, 1:0), 3, 0), view(u, 1:0)))
        for args in products
            @test _same_as_base(args...)
            # The companion's own loop allocates only its result, where
            # Julia 1.10's generic `mul!` allocates two 10 KB tile buffers.
            @test _bytes(args...) < 1024
        end
        # A mismatched shared dimension throws Base's error.
        @test _same_as_base(Z, _matrix(T, 3, 3))
        @test _same_as_base(_matrix(T, 3, 3), Z)
        @test _same_as_base(Z, _values(T, 3, 0))
        @test u.data == _values(T, 24, 0)
    end
    # Mixed element types promote as Base's product does.
    u = LazyVector(_values(Float64, 12, 0))
    Z = reshape(view(u, 1:6), 3, 2)
    for args in ((Z, [1 2; 3 4]), (Z, [true, false]), ([1 2; 3 4; 5 6], view(u, 1:2)),
                 (Z, Float32[1 2; 3 4]), (Int8[1 2; 3 4], reshape(view(u, 1:4), 2, 2)))
        @test _same_as_base(args...)
    end
    # Operand lists the companion does not compute keep Base's call: two
    # strided operands (BLAS, or Base's own methods for them; a real
    # matrix-vector pair makes Base's BLAS call itself, tested below), structured,
    # row-vector, non-isbits, complex and offset-axes operands, three factors.
    lazy = LazyVector(ComplexF64[1 + 2im, 3 - im, 2im, 4])
    for args in (([1.0 2.0; 3.0 4.0], [5.0, 6.0]), ([1 2; 3 4], [5 6; 7 8]),
                 (view([1.0 2.0; 3.0 4.0], 1:1, :), [5.0 6.0; 7.0 8.0]),
                 (Diagonal([1.0, 2.0]), reshape(view(u, 1:4), 2, 2)),
                 (reshape(view(u, 1:4), 2, 2), Diagonal([1.0, 2.0])),
                 (LowerTriangular([1.0 0.0; 2.0 3.0]), view(u, 1:2)),
                 (transpose(view(u, 1:3)), Z),
                 (reshape(view(u, 1:3), 3, 1), transpose(view(u, 4:6))),
                 (reshape(view(lazy, 1:4), 2, 2), [1.0, 2.0]),
                 (reshape(view(LazyVector(big.(collect(1:4))), 1:4), 2, 2), [1, 2]),
                 (view(Z, Base.IdentityUnitRange(2:3), :), [1.0, 2.0]),
                 (Z, [1.0 2.0; 3.0 4.0], [1.0, 2.0]), (2.0, Z), (Z, 2.0), (2.0, 3.0))
        @test _same_as_base(args...)
    end
    # A lazy array that does not opt in keeps Base's call.
    @test !RK._native_mul_operand(view(Unopted(), 1:2))
    @test _same_as_base(reshape(view(Unopted(), 1:2), 2, 1), [1.0 2.0])
    # A fresh result: writing it never reaches an operand.
    out = RK._native_mul(Z, [1.0 2.0; 3.0 4.0])
    out .= 0
    @test u.data == _values(Float64, 12, 0)
end

# A strided real matrix times a strided vector, and a row vector times a strided
# matrix, make Base's BLAS call without LinearAlgebra's `gemv!`, whose fallback
# dispatches at run time (snag `in-an-rkppl-dott-921fa09d`): Base's bits and
# type, and its error. Strides BLAS cannot take are summed in Base's order.
@testset "strided matrix-vector products follow Base" begin
    for T in (Float64, Float32)
        M = _matrix(T, 4, 3)
        v, w = _values(T, 3, 1), _values(T, 4, 2)
        S = _matrix(T, 8, 3, 3)
        stepped = view(S, 1:2:7, :)
        for args in ((M, v), (transpose(M), w), (M', w), (transpose(w), M), (w', M),
                     (stepped, v), (transpose(stepped), w), (view(S, 2:5, :), v),
                     (M, view(_values(T, 6, 0), 2:2:6)), (transpose(view(w, 1:4)), M),
                     (reshape(view(_values(T, 12, 0), 1:12), 4, 3), v),
                     (_matrix(T, 0, 3), v), (_matrix(T, 4, 0), T[]),
                     (M, w), (transpose(M), v), (transpose(v), M))
            @test _same_as_base(args...)
        end
        @test RK._native_mul_gemv(M, v) && RK._native_mul_gemv(transpose(stepped), w)
        # A fresh result: writing it never reaches an operand.
        out = RK._native_mul(M, v)
        out .= 0
        @test M == _matrix(T, 4, 3) && v == _values(T, 3, 1)
    end
    # Integer and mixed element types keep Base's call.
    @test !RK._native_mul_gemv([1 2; 3 4], [1, 2])
    @test !RK._native_mul_gemv([1.0 2.0; 3.0 4.0], Float32[1, 2])
end

# Two strided matrices of element types BLAS does not take: Base's product bit
# for bit, the sign of a zero included, on every version. On Julia 1.10 RK sums
# them itself, without the call Base dispatches at run time (snag
# `reverse-gradient-eb4c27d8`). Base adds the shared dimension in blocks of 36
# entries of 8 bytes, 51 of 4, and writes 2x2 and 3x3 products out.
@testset "dense matrix products of other element types follow Base" begin
    # Rounded sums, zeros of both signs and, for `Bool`, both values.
    entries(T, m, n) = T <: AbstractFloat ?
        T[iszero((i + 2j) % 5) ? -0.0 : iszero((i + j) % 4) ? 0.0 : sin(i + 7j) for i in 1:m, j in 1:n] :
        T === Bool ? Bool[isodd(i * j + i) for i in 1:m, j in 1:n] :
        T[(3i + 5j) % 7 - 3 for i in 1:m, j in 1:n]
    # Every storage of an `m` by `n` matrix.
    storages(T, m, n) = (entries(T, m, n), transpose(entries(T, n, m)), entries(T, n, m)',
                         view(entries(T, 2m, n), 1:2:2m, :), reshape(view(vec(entries(T, m, n)), 1:m*n), m, n))
    sizes = ((2, 2, 2), (3, 3, 3), (3, 3, 1), (5, 3, 3), (40, 36, 3), (5, 37, 2), (3, 110, 4),
             (0, 3, 2), (3, 0, 2), (3, 2, 0))
    # Every storage beside a plain and a transposed one, then other types. Each
    # pair of types takes Julia 1.10 about a second to compile.
    pairs = [(Float64, Int, a, b) for a in 1:5, b in 1:5 if min(a, b) <= 2 && a + b <= 6]
    for (TA, TB) in ((Float32, Int), (Bool, Float64), (Int, Int), (Float16, Float16)), (a, b) in ((1, 2), (2, 1))
        push!(pairs, (TA, TB, a, b))
    end
    for (TA, TB, a, b) in pairs
        @test all(sizes) do (m, n, p)
            _same_as_base(storages(TA, m, n)[a], storages(TB, n, p)[b])
        end
    end
    # A `BitMatrix`, plain and transposed, on either side.
    bits(m, n) = (BitMatrix(entries(Bool, m, n)), transpose(BitMatrix(entries(Bool, n, m))))
    for a in 1:2, b in 1:2
        @test all(sizes) do (m, n, p)
            _same_as_base(bits(m, n)[a], storages(Float64, n, p)[b]) &&
                _same_as_base(storages(Float64, m, n)[a], bits(n, p)[b])
        end
    end
    A, B = entries(Float64, 5, 3), entries(Int, 3, 3)
    # The rows of zeros of `C` have the sign Base gives them.
    @test _same_as_base([-1.0 -1.0; 1.0 1.0], [0 1; 0 1])
    @test _same_as_base([-1.0 -1.0; 1.0 1.0; -2.0 -2.0], [0 1; 0 1])
    @test _same_as_base([NaN 1.0; Inf 1.0], [false true; true false])
    for (left, right) in ((A, B'), (A', A * B), (B, A), (transpose(B), transpose(B[:, 1:2])))
        @test _same_as_base(left, right)
    end
    @test RK._native_mul_matmat(A, transpose(B)) == (VERSION < v"1.11-")
    @test RK._native_mul_matmat(A, isodd.(B)') == (VERSION < v"1.11-")
    # BLAS's own element types, vectors, wrappers other than these and number
    # types that can have a `*` of their own keep Base's call.
    @test !RK._native_mul_matmat(A, A') && !RK._native_mul_matmat(A, Float32[1 2; 3 4; 5 6])
    @test !RK._native_mul_matmat(B, A[1, :]) && !RK._native_mul_matmat(B, A[:, 1]')
    @test !RK._native_mul_matmat(LowerTriangular(B), B) && !RK._native_mul_matmat(big.(B), B)
    @test !RK._native_mul_matmat(A, B .// 1) && !RK._native_mul_matmat(A, Union{Bool,Int}[true 2 3]')
    # No tile buffers for the product a batched plate's tile makes.
    @test _bytes(ones(Float64, 16, 3), transpose(B)) < 1024
    # A fresh result: writing it never reaches an operand.
    out = RK._native_mul(A, B)
    out .= 0
    @test A == entries(Float64, 5, 3) && B == entries(Int, 3, 3)
end

# The native body calls the companion for Base's `*`, by any resolved
# spelling; a local named `*` keeps its own meaning.
@testset "native bodies call the product companion" begin
    body = RK._kernel_native_body(:(A * B), @__MODULE__, Set([:A, :B]))
    @test body == Expr(:call, GlobalRef(RK, :_native_mul), :A, :B)
    qualified = RK._kernel_native_body(:(Base.:*(A, B)), @__MODULE__, Set([:A, :B]))
    @test qualified == Expr(:call, GlobalRef(RK, :_native_mul), :A, :B)
    shadowed = RK._kernel_native_body(:(A * B), @__MODULE__, Set([:A, :B, :*]))
    @test shadowed == :(A * B)
end
end
