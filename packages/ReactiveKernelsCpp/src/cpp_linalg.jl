# Dense linear algebra in emitted C++, with Julia's semantics:
#
# - the portable runtime calls Eigen for `rk_cholesky_lower` (and PPL's
#   `_cholesky_lower`), `rk_try_cholesky_lower`, `rk_try_triangular_solve`,
#   `LowerTriangular(A)` / `UpperTriangular(A)` and their
#   solves `\` (also with a transposed factor), `Symmetric(A)`, unpivoted
#   `qr(A)` with `F.Q`, `F.R`, `Matrix(F.Q)` and `Q, R = F`, and `eigen` /
#   `eigvals` of a `Symmetric` matrix (`rk_cpp::linalg_*`, below);
# - both runtimes lower the products least squares needs, `M * N`,
#   `transpose(M) * v`, `transpose(M) * N` and `M * transpose(N)`, and
#   `Matrix(transpose(M))`, as recorded Julia loops, as `m * v` already is.
#
# Each value keeps its Julia type, so later calls dispatch on it as Julia does.
# A triangular or symmetric matrix is fresh column-major storage holding the
# matrix it represents: zeros in a triangle's other half, a symmetric
# matrix's mirrored entries. Every matrix operation reads it as a dense
# matrix. Julia's wrappers share their parent's memory; these copies don't,
# so writing through one is refused (`_cpp_wrapper_write!`). A factorization
# is a tuple of its factors (`_cpp_factor_types`): QR's thin Q and R, the
# eigenvalues and eigenvectors. Julia's `F.Q` is an implicit full Q; it is
# read only through `Matrix(F.Q)`, its thin columns, and refused elsewhere.
#
# Eigen checks no input for us: each `rk_cpp::linalg_*` checks what Julia
# checks, with its status, before Eigen writes into storage the call owns.
# Eigen allocates its own workspaces, so an allocation failure inside Eigen
# aborts the process under `-fno-exceptions` (Eigen's `throw_std_bad_alloc`)
# instead of returning status 5. The emitted source includes Eigen's headers
# (`<Eigen/Dense>` modules) and carries their MPL-2.0 notice.

_cpp_is_qr(T) = T isa DataType && T <: LinearAlgebra.QRCompactWY
_cpp_is_qr_q(T) = T isa DataType && T <: LinearAlgebra.QRCompactWYQ
_cpp_is_eigen(T) = T isa DataType && T <: LinearAlgebra.Eigen
_cpp_is_svd(T) = T isa DataType && T <: LinearAlgebra.SVD
_cpp_is_triangular(T) = T isa DataType && T <: Union{LowerTriangular,UpperTriangular}
_cpp_is_wrapper(T) = T isa DataType &&
    T <: Union{LowerTriangular,UpperTriangular,Symmetric,Transpose,Adjoint}

# The C++ fields of a factorization or an immutable struct (`_record_struct`),
# both held as a tuple, or `nothing`.
function _cpp_factor_types(T)
    _cpp_is_qr(T) && return (LinearAlgebra.QRCompactWYQ{T.parameters...}, Matrix{eltype(T)})
    (_cpp_is_eigen(T) || _cpp_is_svd(T)) && return fieldtypes(T)
    _record_struct(T) && return fieldtypes(T)
    nothing
end

# A lazily transposed matrix, as `_CppRowVector` is a lazily transposed
# vector: Julia's `Transpose` shares the matrix's memory, and this keeps the
# matrix's code and ownership. Products and solves read it in place;
# `Matrix(transpose(M))` copies it.
struct _CppTransposedMatrix
    matrix::Union{_CppValue,_CppCapture}
    wrapper::Function
end
_CppTransposedMatrix(matrix) = _CppTransposedMatrix(matrix, transpose)
_cpp_value(ctx, ::_CppTransposedMatrix) = _cpp_error(ctx,
    "a transposed matrix has no C++ storage of its own: it is translated where it is named, passed to a ",
    "kernel or function, measured, indexed, reduced, or an operand of `*`, `\\`, `transpose`, `adjoint`, `vcat`, ",
    "`hcat` or a dotted call; to return or store it, copy it with `Matrix(transpose(M))`")

# A transposed vector or matrix as a broadcast operand (`A .* v'`,
# `A .+ transpose(B)`): Julia's `1 × n` row and `n × m` matrix, read in place
# from the stored array. Their extents join the broadcast's axis check as a
# stored matrix's do; an axis of extent 1 repeats.
_cpp_broadcast_arrays!(ctx, arrays, x::Union{_CppRowVector,_CppTransposedMatrix}) = push!(arrays, x)
_cpp_broadcast_rank(::Union{_CppRowVector,_CppTransposedMatrix}) = 2
_cpp_broadcast_extent(x::_CppRowVector, d) = d == 2 ? _cpp_array_extent(x.vector, 1) : "int64_t(1)"
_cpp_broadcast_extent(x::_CppTransposedMatrix, d) =
    d in (1, 2) ? _cpp_array_extent(x.matrix, 3 - d) : "int64_t(1)"
function _cpp_broadcast_element(ctx, x::_CppRowVector, indices)
    n = _cpp_array_extent(x.vector, 1)
    _cpp_broadcast_read(x.vector, ["$n == 1 ? 1 : $(indices[2])"])
end
function _cpp_broadcast_element(ctx, x::_CppTransposedMatrix, indices)
    rows, cols = _cpp_array_extent(x.matrix, 1), _cpp_array_extent(x.matrix, 2)
    _cpp_broadcast_read(x.matrix, ["$rows == 1 ? 1 : $(indices[2])", "$cols == 1 ? 1 : $(indices[1])"])
end

# Which entries of a product operand may be nonzero: 0 all, 1 a lower and 2 an
# upper triangle. A transposed triangle is the other one.
_cpp_structure(T) = T <: LowerTriangular ? 1 : T <: UpperTriangular ? 2 : 0
_cpp_structure(a::_CppValue) = _cpp_structure(a.T)
_cpp_structure(a::_CppTransposedMatrix) = (0, 2, 1)[_cpp_structure(a.matrix.T) + 1]

function _cpp_linalg!(ctx, f)
    _cpp_is_portable(ctx) || _cpp_error(ctx, "`", f, "` is translated by the portable runtime ",
        "(`runtime = :portable`), which calls Eigen; the exception runtime does not translate it")
    push!(ctx.features, :matrix, :linalg)
    nothing
end

# The type Julia infers for `f(args...)`: one concrete type, or a refusal.
function _cpp_linalg_type(ctx, f, types...)
    T = Core.Compiler.return_type(f, Tuple{types...})
    isconcretetype(T) || _cpp_error(ctx, "`", f, "` of ", collect(types),
        " has no concrete result type to translate")
    T
end

function _cpp_linalg_matrix(ctx, f, a)
    value = _cpp_value(ctx, a)
    _cpp_is_matrix(value) && eltype(value.T) in _CPP_REAL_ELEMENTS || _cpp_error(ctx, "`", f,
        "` is translated for a matrix of Float64, Float32, Int64 or Int32, got ", value.T)
    _cpp_matrix_operand!(ctx, value)
end

function _cpp_linalg_element(ctx, f, E)
    E in (Float64, Float32) || _cpp_error(ctx, "`", f, "` computes in ", E,
        "; Eigen's translation computes in Float64 or Float32")
    _cpp_type(E)
end

function _cpp_linalg_bind(ctx, base, code, T)
    name = _cpp_name!(ctx, base)
    _cpp_line!(ctx, "auto $name = $code;")
    _CppValue(name, T, _cpp_common_owned(T, [true]))
end

function _cpp_linalg_call(ctx, f, args)
    (f === rk_cholesky_lower || f === _cholesky_lower) && return _cpp_cholesky(ctx, f, args)
    f === rk_try_cholesky_lower && return _cpp_try_cholesky(ctx, args)
    f === rk_try_triangular_solve && return _cpp_triangular_solve(ctx, f, args)
    (f === LowerTriangular || f === UpperTriangular) && return _cpp_triangle(ctx, f, args)
    f === Symmetric && return _cpp_symmetric(ctx, args)
    f === (\) && return _cpp_left_division(ctx, args)
    f === qr && return _cpp_qr(ctx, args)
    (f === eigen || f === eigvals) && return _cpp_symmetric_eigen(ctx, f, args)
    f === svd && return _cpp_svd(ctx, args)
    (f === Matrix || (f isa Type && f <: Matrix)) && length(args) == 1 &&
        return _cpp_matrix_conversion(ctx, f, args)
    f === getproperty && length(args) == 2 && args[1] isa _CppValue && args[2] isa Symbol &&
        return _cpp_field(ctx, args[1], args[2])
    nothing
end

# `rk_cholesky_lower(A)`: the lower factor of the lower triangle, in Float64;
# a non-square matrix is status 1 (ArgumentError), a failed or NaN pivot
# status 4 (PosDefException). With a second argument `failure` it is that
# exception's status (11 for a `FactorizationFailure`, a numerical failure).
# `_cholesky_lower(A, failure)` factors in A's element type.
function _cpp_cholesky(ctx, f, args)
    n = length(args)
    n == 2 || n == 1 && f === rk_cholesky_lower || _cpp_error(ctx, "`", f,
        "` takes a matrix and the exception its failure throws")
    _cpp_linalg!(ctx, f)
    A = _cpp_linalg_matrix(ctx, f, args[1])
    failure = if n == 1
        "4"
    else
        e = _cpp_value(ctx, args[2])
        _cpp_exception_info(e.T) === nothing && _cpp_error(ctx,
            "the failure of `", f, "` must be a translated exception, got ", e.T)
        e.code
    end
    T = _cpp_linalg_type(ctx, f, A.T, (n == 1 ? () : (_cpp_value(ctx, args[2]).T,))...)
    E = _cpp_linalg_element(ctx, f, eltype(T))
    _cpp_linalg_bind(ctx, :factor, "rk_cpp::linalg_cholesky<$E>(rk_context, $(A.code), $failure)", T)
end

# `rk_try_cholesky_lower(A)`: the same factor beside whether every pivot was
# positive. A failed one sets no status; a non-square matrix is status 1.
function _cpp_try_cholesky(ctx, args)
    f = rk_try_cholesky_lower
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one matrix")
    _cpp_linalg!(ctx, f)
    A = _cpp_linalg_matrix(ctx, f, only(args))
    T = _cpp_linalg_type(ctx, f, A.T)
    E = _cpp_linalg_element(ctx, f, eltype(fieldtype(T, 1)))
    _cpp_linalg_bind(ctx, :factor, "rk_cpp::linalg_try_cholesky<$E>(rk_context, $(A.code))", T)
end

# `LowerTriangular(A)` and `UpperTriangular(A)` of a square matrix (status 1,
# DimensionMismatch). A wrapper of the same kind is returned as it is.
function _cpp_triangle(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` takes one matrix")
    _cpp_linalg!(ctx, f)
    A = _cpp_linalg_matrix(ctx, f, only(args))
    A.T <: f && return A
    T = _cpp_linalg_type(ctx, f, A.T)
    lower = f === LowerTriangular ? "true" : "false"
    _cpp_linalg_bind(ctx, :triangle,
        "rk_cpp::linalg_triangle<$(_cpp_type(eltype(T)))>(rk_context, $(A.code), $lower)", T)
end

# `Symmetric(A)` and `Symmetric(A, :L)`: the named triangle (`:U` by default)
# and its mirror, of a square matrix (status 1, DimensionMismatch).
function _cpp_symmetric(ctx, args)
    length(args) in (1, 2) || _cpp_error(ctx, "`Symmetric` takes a matrix and optionally `:U` or `:L`")
    upper = true
    if length(args) == 2
        uplo = args[2] isa _CppValue ? args[2].literal : args[2]
        uplo in (:U, :L) || _cpp_error(ctx, "the triangle of `Symmetric` must be the literal `:U` or `:L`")
        upper = uplo === :U
    end
    _cpp_linalg!(ctx, Symmetric)
    A = _cpp_linalg_matrix(ctx, Symmetric, first(args))
    if A.T <: Symmetric
        length(args) == 1 && return A
        _cpp_error(ctx, "`Symmetric` of a `Symmetric` matrix with a named triangle is not translated")
    end
    T = _cpp_linalg_type(ctx, Symmetric, A.T, Symbol)
    _cpp_linalg_bind(ctx, :symmetric, "rk_cpp::linalg_symmetric<$(_cpp_type(eltype(T)))>(rk_context, " *
                     "$(A.code), $(upper ? "true" : "false"))", T)
end

# `L \ b` with a triangular `L` or its transpose, and a vector or matrix `b`:
# rows that differ are status 1 (DimensionMismatch), a zero on the diagonal
# status 4 (SingularException). Eigen solves on a copy of `b` in the promoted
# element type.
function _cpp_left_division(ctx, args)
    length(args) == 2 || return nothing
    l = first(args)
    l isa _CppTransposedMatrix || (l isa _CppValue && l.T <: AbstractMatrix) || return nothing
    _cpp_triangular_solve(ctx, \, args)
end

# The solve of `L \ b` and of `rk_try_triangular_solve(L, b)`, which returns
# whether the diagonal has no zero or NaN beside the solution, with no status.
function _cpp_triangular_solve(ctx, f, args)
    length(args) == 2 || _cpp_error(ctx, "`", f, "` takes a triangular matrix and a right-hand side")
    l, b = args
    stored = l isa _CppTransposedMatrix ? l.matrix : l
    factor = l isa _CppTransposedMatrix ? _cpp_transposed_type(l) :
             l isa _CppValue ? l.T : Core.Typeof(l)
    stored isa _CppValue && _cpp_is_triangular(stored.T) || _cpp_error(ctx,
        "`", f, "` is translated with a `LowerTriangular` or `UpperTriangular` matrix, or its ",
        "transpose, on the left; got ", factor)
    _cpp_linalg!(ctx, f)
    B = _cpp_value(ctx, b)
    (_cpp_is_vector(B) || _cpp_is_matrix(B)) && !(B.T <: AbstractRange) &&
        eltype(B.T) in _CPP_REAL_ELEMENTS || _cpp_error(ctx,
        "`", f, "` is translated for a vector or matrix of Float64, Float32, Int64 or Int32 on the right; got ", B.T)
    eltype(stored.T) in _CPP_REAL_ELEMENTS || _cpp_error(ctx,
        "`", f, "` is translated for a factor of Float64, Float32, Int64 or Int32; got ", stored.T)
    T = _cpp_linalg_type(ctx, f, factor, B.T)
    E = _cpp_linalg_element(ctx, f, eltype(f === (\) ? T : fieldtype(T, 1)))
    L = _cpp_matrix_operand!(ctx, stored)
    B = _cpp_matrix_operand!(ctx, B)
    uplo = stored.T <: LowerTriangular ? "Eigen::Lower" : "Eigen::Upper"
    transposed = l isa _CppTransposedMatrix ? "true" : "false"
    operation = (f === (\) ? "linalg_solve_" : "linalg_try_solve_") * (_cpp_is_vector(B) ? "vector" : "matrix")
    _cpp_linalg_bind(ctx, :solution, "rk_cpp::$operation<$E, $uplo, $transposed>(rk_context, " *
                     "$(L.code), $(B.code))", T)
end

# `qr(A)`: Householder QR with LAPACK's reflector signs, held as its thin Q
# (m x min(m, n)) and R (min(m, n) x n). A matrix with columns and no rows is
# status 1, as Julia's dense QR refuses it.
function _cpp_qr(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "`qr` is translated without pivoting or options: `qr(A)`")
    _cpp_linalg!(ctx, qr)
    A = _cpp_linalg_matrix(ctx, qr, only(args))
    T = _cpp_linalg_type(ctx, qr, A.T)
    _cpp_is_qr(T) || _cpp_error(ctx, "`qr` of ", A.T, " gives a ", T, "; the translation computes a dense ",
        "`QRCompactWY` factorization")
    E = _cpp_linalg_element(ctx, qr, eltype(T))
    _cpp_linalg_bind(ctx, :qr, "rk_cpp::linalg_qr<$E>(rk_context, $(A.code))", T)
end

# `eigen(S)` and `eigvals(S)` of a real `Symmetric` matrix: ascending
# eigenvalues, and eigenvectors in Eigen's choice of sign, as LAPACK's and
# JAX's signs are each their own. A non-finite entry of the represented
# matrix is status 1 (ArgumentError); the solver not converging, status 4.
function _cpp_symmetric_eigen(ctx, f, args)
    length(args) == 1 || _cpp_error(ctx, "`", f, "` is translated for one `Symmetric` matrix")
    S = _cpp_value(ctx, only(args))
    S.T isa DataType && S.T <: Symmetric && eltype(S.T) in _CPP_REAL_ELEMENTS || _cpp_error(ctx,
        "`", f, "` is translated for a `Symmetric` matrix of Float64, Float32, Int64 or Int32; got ", S.T,
        ". Wrap a symmetric matrix as `Symmetric(A)`")
    _cpp_linalg!(ctx, f)
    T = _cpp_linalg_type(ctx, f, S.T)
    values = f === eigen ? fieldtype(T, 1) : T
    E = _cpp_linalg_element(ctx, f, eltype(values))
    S = _cpp_matrix_operand!(ctx, S)
    operation = f === eigen ? "linalg_symmetric_eigen" : "linalg_symmetric_eigvals"
    _cpp_linalg_bind(ctx, :spectrum, "rk_cpp::$operation<$E>(rk_context, $(S.code))", T)
end

# `svd(A)`: the thin singular value decomposition, held as Julia's fields `U`,
# `S` and `Vt`, with Eigen's choice of signs. A non-finite entry is status 1
# (ArgumentError).
function _cpp_svd(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "`svd` is translated for one matrix and no options: `svd(A)`")
    _cpp_linalg!(ctx, svd)
    A = _cpp_linalg_matrix(ctx, svd, only(args))
    T = _cpp_linalg_type(ctx, svd, A.T)
    _cpp_is_svd(T) || _cpp_error(ctx, "`svd` of ", A.T, " gives a ", T, "; the translation computes an `SVD`")
    E = _cpp_linalg_element(ctx, svd, eltype(T))
    _cpp_linalg_bind(ctx, :singular, "rk_cpp::linalg_svd<$E>(rk_context, $(A.code))", T)
end

# `Matrix(x)`: a fresh dense copy of a matrix, a wrapper, a transposed matrix,
# or the thin columns of a QR factorization's `F.Q`.
function _cpp_matrix_conversion(ctx, f, args)
    a = only(args)
    if a isa _CppRowVector
        T = _cpp_linalg_type(ctx, f, _cpp_transposed_type(a))
        T === Matrix{eltype(a.vector.T)} || _cpp_error(ctx, "`", f, "` of ", _cpp_transposed_type(a), " gives ", T,
            "; the translation keeps the element type")
        return _cpp_transposed_copy(ctx, a)
    end
    if a isa _CppTransposedMatrix
        m = a.matrix
        _cpp_real_array(ctx, "Matrix(transpose(M))", m)
        T = _cpp_linalg_type(ctx, f, _cpp_transposed_type(a))
        result = _cpp_call(ctx, _cpp_linear_transposed_copy, Any[m, _cpp_literal(ctx, zero(eltype(m.T)))])
        return T === Matrix{eltype(m.T)} ? _CppValue(result.code, T, result.owned) : _cpp_array_copy(ctx, f, result)
    end
    value = _cpp_value(ctx, a)
    if _cpp_is_qr_q(value.T)
        T = _cpp_linalg_type(ctx, f, value.T)
        T === Matrix{eltype(value.T)} || _cpp_error(ctx, "`", f, "` of a QR factor gives ", T,
            "; the translation keeps its element type")
        return _cpp_call(ctx, copy, Any[_CppValue(value.code, T, value.owned)])
    end
    _cpp_is_matrix(value) || _cpp_error(ctx, "`", f, "` is translated for a matrix, a transposed ",
        "matrix or `F.Q` of a QR factorization; got ", value.T)
    T = _cpp_linalg_type(ctx, f, value.T)
    T === Matrix{eltype(value.T)} || _cpp_error(ctx, "`", f, "` of ", value.T, " gives ", T,
        "; the translation keeps the element type")
    _cpp_call(ctx, copy, Any[value])
end

# The position of a factorization's property among its factors (`_cpp_field`):
# `F.Q` and `F.R` of a QR factorization, `values` and `vectors` of an `Eigen`.
function _cpp_factor_field(ctx, T, field::Symbol)
    _cpp_is_qr(T) || return findfirst(==(field), fieldnames(T))
    field === :Q ? 1 : field === :R ? 2 : _cpp_error(ctx, "the QR property `", field,
        "` is not translated; `F.Q` (read through `Matrix(F.Q)`) and `F.R` are")
end

function _cpp_wrapper_write!(ctx, array)
    _cpp_is_wrapper(array.T) && _cpp_error(ctx, "writing an entry of a ", array.T,
        " is not translated: Julia writes its parent matrix, which the translation's copy does not share")
    nothing
end

# Products whose operands are not both plain: a triangle's structural zeros
# are never multiplied, as in Julia's triangular products, so an infinite or
# NaN entry of the other operand they would meet adds no NaN. Each entry is
# the sum of its products in index order from zero.
function _cpp_linalg_product(ctx, a, b)
    left = a isa _CppTransposedMatrix ? a.matrix : a
    _cpp_real_array(ctx, "a matrix product", left)
    sa = _cpp_literal(ctx, Int64(_cpp_structure(a)))
    if _cpp_is_vector(b)
        a isa _CppTransposedMatrix && _cpp_matvec_supported(ctx, left, b) &&
            return _cpp_derivative_rule_call(ctx, rk_matvec_transpose, Any[left, b])
        _cpp_triangle_supported(ctx, left, b) && return _cpp_triangle_vector(ctx, _cpp_triangle_storage(left), b,
            left.T <: LowerTriangular, a isa _CppTransposedMatrix)
        _cpp_real_array(ctx, "a matrix-vector product", b)
        zero_value = _cpp_literal(ctx, zero(_cpp_product_eltype(left, b)))
        f = a isa _CppTransposedMatrix ? _cpp_linear_transposed_matrix_vector : _cpp_linear_structured_matrix_vector
        return _cpp_call(ctx, f, Any[left, b, zero_value, sa])
    end
    right = b isa _CppTransposedMatrix ? b.matrix : b
    _cpp_real_array(ctx, "a matrix product", right)
    a isa _CppTransposedMatrix && b isa _CppTransposedMatrix && _cpp_error(ctx,
        "a product of two transposed matrices is not translated yet; one transposed operand is")
    _cpp_matmul_supported(ctx, left, right) && return _cpp_matmul(ctx,
        a isa _CppTransposedMatrix ? rk_matmul_left : b isa _CppTransposedMatrix ? rk_matmul_right : rk_matmul,
        left, right)
    sb = _cpp_literal(ctx, Int64(_cpp_structure(b)))
    zero_value = _cpp_literal(ctx, zero(_cpp_product_eltype(left, right)))
    f = a isa _CppTransposedMatrix ? _cpp_linear_transposed_matrix_matrix :
        b isa _CppTransposedMatrix ? _cpp_linear_matrix_transposed_matrix : _cpp_linear_matrix_matrix
    _cpp_call(ctx, f, Any[left, right, zero_value, sa, sb])
end

# The recorded products. `sa` and `sb` are the structures of the operands as
# the product reads them (`_cpp_structure`): entry (i, k) of a lower triangle
# is zero above the diagonal (k > i), of an upper one below it (k < i).
@_record_source function _cpp_linear_structured_matrix_vector(a, x, zero_value, sa)
    size(a, 2) == length(x) ||
        throw(DimensionMismatch("matrix column count differs from vector length"))
    result = fill(zero_value, size(a, 1))
    for i in 1:size(a, 1)
        total = zero_value
        for k in ifelse(sa == 2, i, 1):ifelse(sa == 1, i, size(a, 2))
            total += a[i, k] * x[k]
        end
        result[i] = total
    end
    return result
end

@_record_source function _cpp_linear_transposed_matrix_vector(a, x, zero_value, sa)
    size(a, 1) == length(x) ||
        throw(DimensionMismatch("matrix row count differs from vector length"))
    result = fill(zero_value, size(a, 2))
    for i in 1:size(a, 2)
        total = zero_value
        for k in ifelse(sa == 2, i, 1):ifelse(sa == 1, i, size(a, 1))
            total += a[k, i] * x[k]
        end
        result[i] = total
    end
    return result
end

@_record_source function _cpp_linear_matrix_matrix(a, b, zero_value, sa, sb)
    size(a, 2) == size(b, 1) ||
        throw(DimensionMismatch("matrix column count differs from the other matrix's row count"))
    result = fill(zero_value, size(a, 1), size(b, 2))
    for j in 1:size(b, 2)
        for i in 1:size(a, 1)
            total = zero_value
            for k in max(ifelse(sa == 2, i, 1), ifelse(sb == 1, j, 1)):min(ifelse(sa == 1, i, size(a, 2)), ifelse(sb == 2, j, size(a, 2)))
                total += a[i, k] * b[k, j]
            end
            result[i, j] = total
        end
    end
    return result
end

@_record_source function _cpp_linear_transposed_matrix_matrix(a, b, zero_value, sa, sb)
    size(a, 1) == size(b, 1) ||
        throw(DimensionMismatch("matrix row counts differ"))
    result = fill(zero_value, size(a, 2), size(b, 2))
    for j in 1:size(b, 2)
        for i in 1:size(a, 2)
            total = zero_value
            for k in max(ifelse(sa == 2, i, 1), ifelse(sb == 1, j, 1)):min(ifelse(sa == 1, i, size(a, 1)), ifelse(sb == 2, j, size(a, 1)))
                total += a[k, i] * b[k, j]
            end
            result[i, j] = total
        end
    end
    return result
end

@_record_source function _cpp_linear_matrix_transposed_matrix(a, b, zero_value, sa, sb)
    size(a, 2) == size(b, 2) ||
        throw(DimensionMismatch("matrix column counts differ"))
    result = fill(zero_value, size(a, 1), size(b, 1))
    for j in 1:size(b, 1)
        for i in 1:size(a, 1)
            total = zero_value
            for k in max(ifelse(sa == 2, i, 1), ifelse(sb == 1, j, 1)):min(ifelse(sa == 1, i, size(a, 2)), ifelse(sb == 2, j, size(a, 2)))
                total += a[i, k] * b[j, k]
            end
            result[i, j] = total
        end
    end
    return result
end

@_record_source function _cpp_linear_transposed_copy(a, zero_value)
    result = fill(zero_value, size(a, 2), size(a, 1))
    for j in 1:size(a, 1)
        for i in 1:size(a, 2)
            result[i, j] = a[j, i]
        end
    end
    return result
end

# Retained by the maintainer C exporter as well as in emitted C++.
_cpp_eigen_notice() = raw"""
/* RK_CPP_THIRD_PARTY_NOTICE
The dense Cholesky factorization, triangular solves, Householder QR and
symmetric eigensolver of this source are Eigen's (https://eigen.tuxfamily.org),
from its headers Eigen/Cholesky, Eigen/QR, Eigen/Eigenvalues and Eigen/SVD. Eigen is
licensed under the Mozilla Public License, version 2.0, which is available at
https://mozilla.org/MPL/2.0/. Eigen's source code is available at
https://gitlab.com/libeigen/eigen.
*/
"""

_cpp_linalg_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_LINALG_HPP
#define REACTIVEKERNELS_CPP_LINALG_HPP
#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
namespace rk_cpp {
// Dense factorizations and solves through Eigen, over RK's column-major
// storage (`Eigen::Map`). Each operation first checks what Julia checks, with
// its status, then lets Eigen write into storage the call owns.
template<class T> using eigen_matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template<class T> using eigen_vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template<class A> using linalg_element = typename std::decay<decltype(*std::declval<const A&>().data)>::type;
// A fresh R matrix of `a`'s entries: all of them (`part` 0), or only the
// lower (1) or upper (2) triangle, the other entries zero.
template<class R, class A> matrix<R> linalg_matrix(context& ctx, const A& a, int part) {
  auto result = filled_matrix<R>(ctx, a.rows, a.cols, R{});
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  for (int64_t j = 0; j < a.cols; ++j)
    for (int64_t i = 0; i < a.rows; ++i)
      if (part == 0 || (part == 1 ? i >= j : i <= j))
        result.data[j * a.rows + i] = static_cast<R>(a.data[j * a.rows + i]);
  return result;
}
// `LowerTriangular(a)` and `UpperTriangular(a)`: a square matrix (status 1,
// Julia's DimensionMismatch), its other triangle zero.
template<class T, class A> matrix<T> linalg_triangle(context& ctx, const A& a, bool lower) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (RK_CPP_UNLIKELY(a.rows != a.cols)) { ctx.error = 1; return {}; }
  return linalg_matrix<T>(ctx, a, lower ? 1 : 2);
}
// `Symmetric(a, :U)` or `Symmetric(a, :L)`: the named triangle and its mirror.
template<class T, class A> matrix<T> linalg_symmetric(context& ctx, const A& a, bool upper) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (RK_CPP_UNLIKELY(a.rows != a.cols)) { ctx.error = 1; return {}; }
  const int64_t n = a.rows;
  auto result = filled_matrix<T>(ctx, n, n, T{});
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i)
      result.data[j * n + i] = (upper ? i <= j : i >= j) ? a.data[j * n + i] : a.data[i * n + j];
  return result;
}
// The lower Cholesky factor of the symmetric matrix `a`'s lower triangle
// gives, in R arithmetic: Eigen's LLT in place on a copy of that triangle.
// `ok` is false for a failed pivot, and for a NaN one Eigen's test lets
// through, as Julia checks the factor's diagonal. A non-square `a` is status 1.
template<class R, class A> matrix<R> linalg_cholesky_factor(context& ctx, const A& a, bool& ok) {
  ok = false;
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (RK_CPP_UNLIKELY(a.rows != a.cols)) { ctx.error = 1; return {}; }
  auto l = linalg_matrix<R>(ctx, a, 1);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  const int64_t n = a.rows;
  ok = true;
  if (n == 0) return l;
  Eigen::Map<eigen_matrix<R>> storage(l.data, n, n);
  Eigen::LLT<Eigen::Ref<eigen_matrix<R>>, Eigen::Lower> factor(storage);
  ok = factor.info() == Eigen::Success;
  for (int64_t j = 0; ok && j < n; ++j) ok = l.data[j * n + j] > 0;
  return l;
}
// `rk_cholesky_lower(a)`: a failed pivot is the status `failure`.
template<class R, class A> matrix<R> linalg_cholesky(context& ctx, const A& a, int failure) {
  bool ok = false;
  auto l = linalg_cholesky_factor<R>(ctx, a, ok);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (RK_CPP_UNLIKELY(!ok)) { ctx.error = failure; return {}; }
  return l;
}
// `rk_try_cholesky_lower(a)`: the factor and whether it exists. After a
// failed pivot its lower triangle is NaN, never the partial factor.
template<class R, class A> std::tuple<matrix<R>, bool> linalg_try_cholesky(context& ctx, const A& a) {
  bool ok = false;
  auto l = linalg_cholesky_factor<R>(ctx, a, ok);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (!ok)
    for (int64_t j = 0; j < l.cols; ++j)
      for (int64_t i = j; i < l.rows; ++i) l.data[j * l.rows + i] = std::numeric_limits<R>::quiet_NaN();
  return std::make_tuple(l, ok);
}
// Solves in place with the triangle `UpLo` of the stored factor `l`, or with
// its transpose, whose triangle is the other one.
template<unsigned UpLo, bool Transposed, class F, class B> void linalg_triangular_apply(const F& l, B& b) {
  if constexpr (Transposed)
    l.transpose().template triangularView<UpLo == Eigen::Lower ? Eigen::Upper : Eigen::Lower>().solveInPlace(b);
  else
    l.template triangularView<UpLo>().solveInPlace(b);
}
template<class R, unsigned UpLo, bool Transposed, class L, class B> void linalg_triangular_solve(context& ctx, const L& l, B& b) {
  const int64_t n = l.rows;
  if constexpr (std::is_same<linalg_element<L>, R>::value) {
    Eigen::Map<const eigen_matrix<R>> factor(l.data, n, n);
    linalg_triangular_apply<UpLo, Transposed>(factor, b);
  } else {
    auto converted = linalg_matrix<R>(ctx, l, 0);
    if (RK_CPP_UNLIKELY(ctx.error)) return;
    Eigen::Map<const eigen_matrix<R>> factor(converted.data, n, n);
    linalg_triangular_apply<UpLo, Transposed>(factor, b);
  }
}
// Julia checks the right-hand side's rows (status 1, DimensionMismatch),
// then each diagonal entry (status 4, SingularException), before it solves.
template<class L> bool linalg_triangular_shape(context& ctx, const L& l, int64_t rows) {
  if (RK_CPP_UNLIKELY(ctx.error)) return false;
  if (RK_CPP_UNLIKELY(l.cols != l.rows || rows != l.rows)) { ctx.error = 1; return false; }
  return true;
}
template<class L> bool linalg_triangular_valid(context& ctx, const L& l, int64_t rows) {
  if (!linalg_triangular_shape(ctx, l, rows)) return false;
  for (int64_t i = 0; i < l.rows; ++i)
    if (RK_CPP_UNLIKELY(l.data[i * l.rows + i] == 0)) { ctx.error = 4; return false; }
  return true;
}
// `rk_try_triangular_solve`'s success: no diagonal entry is zero or NaN.
template<class L> bool linalg_triangular_regular(const L& l) {
  for (int64_t i = 0; i < l.rows; ++i) {
    const auto pivot = l.data[i * l.rows + i];
    if (!(pivot > 0 || pivot < 0)) return false;
  }
  return true;
}
// The solution of a system whose shape and diagonal are checked.
template<class R, unsigned UpLo, bool Transposed, class L, class B>
array<R> linalg_solved_vector(context& ctx, const L& l, const B& b) {
  auto x = filled<R>(ctx, b.n, R{});
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  for (int64_t i = 0; i < b.n; ++i) x.data[i] = static_cast<R>(b.data[i]);
  if (b.n == 0) return x;
  Eigen::Map<eigen_vector<R>> rhs(x.data, b.n);
  linalg_triangular_solve<R, UpLo, Transposed>(ctx, l, rhs);
  return ctx.error ? array<R>{nullptr, 0} : x;
}
template<class R, unsigned UpLo, bool Transposed, class L, class B>
matrix<R> linalg_solved_matrix(context& ctx, const L& l, const B& b) {
  auto x = linalg_matrix<R>(ctx, b, 0);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (b.rows * b.cols == 0) return x;
  Eigen::Map<eigen_matrix<R>> rhs(x.data, b.rows, b.cols);
  linalg_triangular_solve<R, UpLo, Transposed>(ctx, l, rhs);
  return ctx.error ? matrix<R>{} : x;
}
template<class R, unsigned UpLo, bool Transposed, class L, class B>
array<R> linalg_solve_vector(context& ctx, const L& l, const B& b) {
  if (!linalg_triangular_valid(ctx, l, b.n)) return {nullptr, 0};
  return linalg_solved_vector<R, UpLo, Transposed>(ctx, l, b);
}
template<class R, unsigned UpLo, bool Transposed, class L, class B>
matrix<R> linalg_solve_matrix(context& ctx, const L& l, const B& b) {
  if (!linalg_triangular_valid(ctx, l, b.rows)) return {};
  return linalg_solved_matrix<R, UpLo, Transposed>(ctx, l, b);
}
// `rk_try_triangular_solve(l, b)`: NaN and false where the solve has no value.
template<class R, unsigned UpLo, bool Transposed, class L, class B>
std::tuple<array<R>, bool> linalg_try_solve_vector(context& ctx, const L& l, const B& b) {
  if (!linalg_triangular_shape(ctx, l, b.n)) return {};
  if (!linalg_triangular_regular(l))
    return std::make_tuple(filled<R>(ctx, b.n, std::numeric_limits<R>::quiet_NaN()), false);
  return std::make_tuple(linalg_solved_vector<R, UpLo, Transposed>(ctx, l, b), true);
}
template<class R, unsigned UpLo, bool Transposed, class L, class B>
std::tuple<matrix<R>, bool> linalg_try_solve_matrix(context& ctx, const L& l, const B& b) {
  if (!linalg_triangular_shape(ctx, l, b.rows)) return {};
  if (!linalg_triangular_regular(l))
    return std::make_tuple(filled_matrix<R>(ctx, b.rows, b.cols, std::numeric_limits<R>::quiet_NaN()), false);
  return std::make_tuple(linalg_solved_matrix<R, UpLo, Transposed>(ctx, l, b), true);
}
// Divides a column whose largest entry is so large or small that its square
// may overflow or underflow by 2^e, which rounds nothing, and gives e.
template<class R> int linalg_scale_column(R* x, int64_t n) {
  R largest = 0;
  for (int64_t i = 0; i < n; ++i) largest = std::fabs(x[i]) > largest ? std::fabs(x[i]) : largest;
  if (largest == R(0) || !std::isfinite(largest)) return 0;
  const int e = std::ilogb(largest), safe = std::numeric_limits<R>::max_exponent / 4;
  if (-safe < e && e < safe) return 0;
  for (int64_t i = 0; i < n; ++i) x[i] = std::ldexp(x[i], -e);
  return e;
}
// `qr(a)` as its thin factors (Q, R): Householder QR in place on a copy of
// `a`, with LAPACK's reflector signs, Q's first min(m, n) columns and the
// min(m, n) x n upper triangle. Julia's dense QR refuses a matrix with
// columns and no rows (status 1). Eigen squares the entries where LAPACK
// scales them, so extreme columns are scaled here: that leaves Q as it is and
// scales the same column of R.
template<class R, class A> std::tuple<matrix<R>, matrix<R>> linalg_qr(context& ctx, const A& a) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  const int64_t m = a.rows, n = a.cols, k = m < n ? m : n;
  if (RK_CPP_UNLIKELY(m == 0 && n != 0)) { ctx.error = 1; return {}; }
  auto packed = linalg_matrix<R>(ctx, a, 0);
  auto q = filled_matrix<R>(ctx, m, k, R{});
  auto r = filled_matrix<R>(ctx, k, n, R{});
  auto exponents = filled<int64_t>(ctx, n, 0);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (k > 0) {
    for (int64_t j = 0; j < n; ++j) exponents.data[j] = linalg_scale_column(packed.data + j * m, m);
    Eigen::Map<eigen_matrix<R>> work(packed.data, m, n);
    Eigen::HouseholderQR<Eigen::Ref<eigen_matrix<R>>> factor(work);
    Eigen::Map<eigen_matrix<R>> thin(q.data, m, k);
    thin.setIdentity();
    thin.applyOnTheLeft(factor.householderQ());
    Eigen::Map<eigen_matrix<R>>(r.data, k, n) = work.topRows(k).template triangularView<Eigen::Upper>();
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; exponents.data[j] != 0 && i < k; ++i)
        r.data[i + j * k] = std::ldexp(r.data[i + j * k], static_cast<int>(exponents.data[j]));
  }
  return std::make_tuple(q, r);
}
// `svd(a)` as (U, S, Vt): with k = min(m, n), m x k, k and k x n, singular
// values descending. Eigen scales `a` itself. A non-finite entry is status 1
// (Julia's ArgumentError), and so is a matrix with columns and no rows, for
// which Julia gives a Vt of another shape; the solver failing is status 4.
template<class R, class A> std::tuple<matrix<R>, array<R>, matrix<R>> linalg_svd(context& ctx, const A& a) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  const int64_t m = a.rows, n = a.cols, k = m < n ? m : n;
  if (RK_CPP_UNLIKELY(m == 0 && n != 0)) { ctx.error = 1; return {}; }
  for (int64_t i = 0; i < m * n; ++i)
    if (RK_CPP_UNLIKELY(!std::isfinite(static_cast<double>(a.data[i])))) { ctx.error = 1; return {}; }
  auto u = filled_matrix<R>(ctx, m, k, R{});
  auto s = filled<R>(ctx, k, R{});
  auto vt = filled_matrix<R>(ctx, k, n, R{});
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (k > 0) {
    Eigen::Map<const eigen_matrix<linalg_element<A>>> input(a.data, m, n);
#if EIGEN_VERSION_AT_LEAST(3, 4, 90)
    Eigen::BDCSVD<eigen_matrix<R>, Eigen::ComputeThinU | Eigen::ComputeThinV> solver(input.template cast<R>());
#else
    Eigen::BDCSVD<eigen_matrix<R>> solver(input.template cast<R>(), Eigen::ComputeThinU | Eigen::ComputeThinV);
#endif
    if (RK_CPP_UNLIKELY(solver.info() != Eigen::Success)) { ctx.error = 4; return {}; }
    Eigen::Map<eigen_matrix<R>>(u.data, m, k) = solver.matrixU();
    Eigen::Map<eigen_vector<R>>(s.data, k) = solver.singularValues();
    Eigen::Map<eigen_matrix<R>>(vt.data, k, n) = solver.matrixV().transpose();
  }
  return std::make_tuple(u, s, vt);
}
// The ascending eigenvalues, and with `vectors` the eigenvectors, of the
// symmetric matrix `a` holds in full. A non-finite entry is status 1 (Julia's
// ArgumentError); the solver not converging, status 4.
template<class R, class A> bool linalg_symmetric_eigen_into(context& ctx, const A& a, array<R>& values,
                                                            matrix<R>* vectors) {
  const int64_t n = a.rows;
  if (RK_CPP_UNLIKELY(a.cols != n)) { ctx.error = 1; return false; }
  for (int64_t i = 0; i < n * n; ++i)
    if (RK_CPP_UNLIKELY(!std::isfinite(static_cast<double>(a.data[i])))) { ctx.error = 1; return false; }
  values = filled<R>(ctx, n, R{});
  if (vectors) *vectors = filled_matrix<R>(ctx, n, n, R{});
  if (RK_CPP_UNLIKELY(ctx.error)) return false;
  if (n == 0) return true;
  Eigen::Map<const eigen_matrix<linalg_element<A>>> input(a.data, n, n);
  Eigen::SelfAdjointEigenSolver<eigen_matrix<R>> solver(input.template cast<R>(),
      vectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
  if (RK_CPP_UNLIKELY(solver.info() != Eigen::Success)) { ctx.error = 4; return false; }
  Eigen::Map<eigen_vector<R>>(values.data, n) = solver.eigenvalues();
  if (vectors) Eigen::Map<eigen_matrix<R>>(vectors->data, n, n) = solver.eigenvectors();
  return true;
}
template<class R, class A> std::tuple<array<R>, matrix<R>> linalg_symmetric_eigen(context& ctx, const A& a) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  array<R> values{nullptr, 0};
  matrix<R> vectors{};
  if (!linalg_symmetric_eigen_into<R>(ctx, a, values, &vectors)) return {};
  return std::make_tuple(values, vectors);
}
template<class R, class A> array<R> linalg_symmetric_eigvals(context& ctx, const A& a) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  array<R> values{nullptr, 0};
  if (!linalg_symmetric_eigen_into<R>(ctx, a, values, nullptr)) return {nullptr, 0};
  return values;
}
}
#endif
"""
