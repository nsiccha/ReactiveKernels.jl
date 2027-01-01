# Matrices with a structure: triangles, symmetric matrices, Cholesky factorizations,
# and solves with them. The kernel keeps the values its author made, such as
# `LowerTriangular(M)`, and LinearAlgebra computes every product, solve and
# factorization. This file adds how a cotangent gets back to the plain matrix.
#
# The cotangent of a value with a structure is a plain matrix: what each entry that
# can be read has given. The rule of the wrapper decides which entry of the matrix
# below it that belongs to. What no rule covers is refused by name.

const Triangle{T,M} = Union{LowerTriangular{T,M},UpperTriangular{T,M}}
const Factored = Cholesky{<:LinearAlgebra.BlasReal,<:Matrix}

"Whether an array filled like one of type `T` is not itself of type `T`."
is_structured(T::Type) = T <: Union{LinearAlgebra.AbstractTriangular,Symmetric,Hermitian,Diagonal,
    Transpose,Adjoint,Cholesky,LinearAlgebra.UniformScaling}
# Whether Julia's dots look at the numbers in a `T` to choose the type of the result.
keeps_zeros(T::Type) = T <: Union{LinearAlgebra.AbstractTriangular,Diagonal}
# A factorization is no array, and yet a gradient flows through it.
is_followed(T::Type) = T <: Union{Factored,Cholesky{<:LinearAlgebra.BlasReal,<:Diagonal},LinearAlgebra.UniformScaling{<:AbstractFloat}}

# --- what a generated kernel calls ---------------------------------------------------
# `identity.(A)`, not `copy(A)`: before MutatingFunctions 0.1.14 a copied matrix is a new
# one at every call. Julia runs both as one `copyto!`.

# Where `\` finds no buffer of its own. `b` has the entries of the result.
ReactiveKernels.@traceable solve_factored(C, b) = ldiv!(C, identity.(b))
# `C.factors` as the triangle that holds the factor, not copied.
upper_factor(C) = UpperTriangular(C.factors)
lower_factor(C) = LowerTriangular(C.factors)
# `C.factors` itself, of which only the diagonal has a cotangent.
stored_factor(C) = C.factors
# The matrix below a triangle that a call has made, of which only the diagonal is read.
stored_triangle(L) = parent(L)
ReactiveKernels.@traceable diagonal(A) = copy_diagonal!(zeros(eltype(A), min(size(A, 1), size(A, 2))), A)
# The loops over a diagonal are written out: a view of it allocates.
function copy_diagonal!(out, A)
    for j in 1:length(out)
        out[j] = A[j, j]
    end
    out
end
function diagonal_sum(A)
    total = zero(eltype(A))
    for j in 1:min(size(A, 1), size(A, 2))
        total += A[j, j]
    end
    total
end
# What Julia's `sum(identity, D)` gives, bit for bit, from the entries that `D` stores. Julia walks the whole matrix column by
# column and adds one entry after the other. What is not stored is a zero, which changes a total only where that is `-0.0`.
# The first zero makes it `0.0`, and no later entry makes it `-0.0` again. The `L` of a factorization is held as the other triangle, turned.
stores_its_entries(T) = T <: Triangle{<:Base.IEEEFloat} ? is_julias_storage(fieldtype(T, :data)) :
    T <: Diagonal{<:Base.IEEEFloat} && is_julias_storage(fieldtype(T, :diag))
"Whether an `M` is an `Array`, or one that Julia reads in another way: a part of it, turned, in another shape, or one half for both."
is_julias_storage(M) = M <: Array || M <: Union{SubArray,Base.ReshapedArray,Transpose,Adjoint} && is_julias_storage(fieldtype(M, :parent)) ||
    M <: Union{Symmetric,Hermitian} && is_julias_storage(fieldtype(M, :data))
function stored_sum(L::LowerTriangular)
    A, n = L.data, size(L.data, 1)
    n == 0 && return zero(eltype(A))
    total = A[1, 1]
    for i in 2:n
        total += A[i, 1]
    end
    n == 1 || (total += zero(total))
    for j in 2:n, i in j:n
        total += A[i, j]
    end
    total
end
function stored_sum(U::UpperTriangular)
    A, n = U.data, size(U.data, 1)
    n == 0 && return zero(eltype(A))
    total = A[1, 1]
    n == 1 || (total += zero(total))
    for j in 2:n, i in 1:j
        total += A[i, j]
    end
    total
end
function stored_sum(D::Diagonal)
    d = D.diag
    isempty(d) && return zero(eltype(d))
    total = d[1]
    length(d) == 1 || (total += zero(total))
    for i in 2:length(d)
        total += d[i]
    end
    total
end
# The versions of Julia on which the two were compared, 1.14 as a beta. `test/triangle_sums.jl` compares them wherever it runs.
const ADDS_IN_THIS_ORDER = v"1.10" <= VERSION < v"1.15-"
# `A` with the check that `cholesky(A)` makes of a matrix not marked as symmetric.
checked_symmetric(A) = LinearAlgebra.ishermitian(A) ? A : throw(LinearAlgebra.PosDefException(-1))
# `cholesky(Diagonal(d))` in steps that have a reverse and need no matrix: `d` with the check that Julia
# makes, and the factorization over the square roots `r` of its entries, not copied.
function checked_positive(d)
    for i in 1:length(d)
        d[i] > 0 || throw(LinearAlgebra.PosDefException(i))
    end
    d
end
factored_diagonal(r) = Cholesky(Diagonal(r), 'U', 0)
# `d` with the check that `Diagonal(d) \ y` makes.
function checked_nonzero(d)
    for i in 1:length(d)
        iszero(d[i]) && throw(LinearAlgebra.SingularException(i))
    end
    d
end
# `y` with the check that a solve with a diagonal of the entries `r` makes: dots would repeat a single row.
checked_rows(y, r) = size(y, 1) == length(r) ? y :
    throw(DimensionMismatch("a solve with a diagonal matrix of size ($(length(r)), $(length(r))) and an array with $(size(y, 1)) rows"))

# Each of these adds to `out`, an array the calling expression has just made, as
# `add_at!` does.

entry_of(c::Number, places...) = c
entry_of(c::AbstractArray, places...) = c[places...]

# The plain matrix of the size of `x` with `c` at each place.
ReactiveKernels.@traceable all_entries(x, c) = add_entries!(zeros(eltype(x), size(x, 1), size(x, 2)), c)
# `A + s * I`.
ReactiveKernels.@traceable shifted(A, s) = add_to_diagonal!(identity.(A), s, LinearAlgebra.checksquare(A))
# `A .+ s .* Matrix(I, rows, columns)`.
ReactiveKernels.@traceable shifted(A, s, rows, columns) =
    add_to_diagonal!(identity.(with_size(A, rows, columns)), s, rows)
# The same where the unit matrix has numbers for its zeros, `nought`: `s * 0.0` is `NaN` for an infinite `s`,
# where `s * false` is 0, and `s * 1.0f0` rounds a large whole number.
ReactiveKernels.@traceable shifted(A, s, rows, columns, nought) =
    add_unit!(identity.(with_size(A, rows, columns)), s * oneunit(nought), s * nought, rows)
@inline with_size(A, rows, columns) = (size(A, 1) == rows == columns == size(A, 2) || sizes_differ(A, A); A)
# `Matrix{E}(I, rows, columns)`. The core keeps the matrix from call to call where `zeros` names an
# argument, not a type parameter; Julia compiles for each `E` where there is a parameter.
ReactiveKernels.@traceable unit_matrix(E::Type{T}, rows, columns) where {T} = add_to_diagonal!(zeros(E, rows, columns), true)
# The diagonal of `I(n)`.
ReactiveKernels.@traceable all_true(n) = fill(true, n)
# `Matrix{E}(s * I, rows, columns)`, which has zeros beside the diagonal for any `s`.
ReactiveKernels.@traceable scaled_unit(E::Type{T}, rows, columns, s) where {T} = add_to_diagonal!(zeros(E, rows, columns), s)
# The structured matrix `x` as a plain one.
ReactiveKernels.@traceable dense(x) = add_entries!(zeros(eltype(x), size(x, 1), size(x, 2)), x)
# `tril(A)` and `triu(A)`, for which `A` need not be square.
ReactiveKernels.@traceable lower_part(A) = add_lower!(zeros(eltype(A), size(A, 1), size(A, 2)), A)
ReactiveKernels.@traceable upper_part(A) = add_upper!(zeros(eltype(A), size(A, 1), size(A, 2)), A)
function add_entries!(out, c)
    out .+= c
    out
end
function add_lower!(out, c)
    for j in 1:size(out, 2), i in j:size(out, 1)
        out[i, j] += entry_of(c, i, j)
    end
    out
end
function add_upper!(out, c)
    for j in 1:size(out, 2), i in 1:min(j, size(out, 1))
        out[i, j] += entry_of(c, i, j)
    end
    out
end
# To the entries that `Symmetric(A)` or `Symmetric(A, :L)` reads, the parts of both
# places at which each can be read.
function add_folded!(out, c, uplo, s = true)
    for j in 1:size(out, 2)
        out[j, j] += s * entry_of(c, j, j)
        for i in 1:j-1
            both = s * (entry_of(c, i, j) + entry_of(c, j, i))
            uplo === :U ? (out[i, j] += both) : (out[j, i] += both)
        end
    end
    out
end
function add_to_diagonal!(out, c, n = min(size(out, 1), size(out, 2)))
    for j in 1:n
        out[j, j] += entry_of(c, j)
    end
    out
end
# `beside` is 0 or `NaN`.
function add_unit!(out, s, beside, n)
    if !(beside == 0)
        for j in 1:n, i in 1:n
            i == j || (out[i, j] += beside)
        end
    end
    add_to_diagonal!(out, s, n)
end
# The reverse of the sum of the logarithms of the diagonal of `L`.
function add_inverse_diagonal!(out, c, L)
    for j in 1:size(out, 1)
        out[j, j] += c / L[j, j]
    end
    out
end
# `out + s * u * v'`, and only its lower or upper triangle.
add_outer!(out, s, u, v) = mul!(out, u, transpose(v), s, true)
add_outer!(out::Matrix{T}, s, u::StridedVector{T}, v::StridedVector{T}) where {T<:LinearAlgebra.BlasReal} =
    BLAS.ger!(T(s), u, v, out)
add_outer!(out::Matrix{T}, s, u::StridedMatrix{T}, v::StridedMatrix{T}) where {T<:LinearAlgebra.BlasReal} =
    BLAS.gemm!('N', 'T', T(s), u, v, one(T), out)
# What the printers read for the methods that call BLAS. For `s == 0`, `ger!` leaves `out` as it is, also
# beside an infinite entry, and `gemm!` does not.
printed_as(::typeof(add_outer!), ::Type{<:Tuple{Matrix{T},Any,StridedVector{T},StridedVector{T}}}) where {T<:LinearAlgebra.BlasReal} =
    ReactiveKernels.TraceableSource((:out, :s, :u, :v),
        :(out .+= ifelse.(iszero(s), zero(eltype(out)), s .* u .* transpose(v)); out), @__MODULE__)
printed_as(::typeof(add_outer!), ::Type{<:Tuple{Matrix{T},Any,StridedMatrix{T},StridedMatrix{T}}}) where {T<:LinearAlgebra.BlasReal} =
    ReactiveKernels.TraceableSource((:out, :s, :u, :v),
        :(out .+= s .* (u * transpose(v)); out), @__MODULE__)
function add_lower_outer!(out, s, u, v)
    for j in 1:size(out, 2)
        add_column!(out, s, u, v, j:size(out, 1), j)
    end
    out
end
function add_upper_outer!(out, s, u, v)
    for j in 1:size(out, 2)
        add_column!(out, s, u, v, 1:j, j)
    end
    out
end
@inline function add_column!(out, s, u::AbstractVector, v::AbstractVector, rows, j)
    view(out, rows, j) .+= view(u, rows) .* (s * v[j])
    nothing
end
@inline function add_column!(out, s, u::AbstractMatrix, v::AbstractMatrix, rows, j)
    mul!(view(out, rows, j), view(u, rows, :), view(v, j, :), s, true)
    nothing
end
# The diagonal of `s * u * v'`, added to the vector `out`.
function add_diagonal_outer!(out, s, u, v)
    for k in 1:size(u, 2), j in 1:length(out)
        out[j] += s * u[j, k] * v[j, k]
    end
    out
end
# What `s * u * v'` gives the triangle that a symmetric matrix is read from.
function add_symmetric_outer!(out, uplo, s, u, v)
    for k in 1:size(u, 2), j in 1:size(out, 2)
        out[j, j] += s * u[j, k] * v[j, k]
        for i in 1:j-1
            both = s * (u[i, k] * v[j, k] + u[j, k] * v[i, k])
            uplo === :U ? (out[i, j] += both) : (out[j, i] += both)
        end
    end
    out
end
function add_symmetric_outer!(out::Matrix{T}, uplo, s, u::StridedVecOrMat{T}, v::StridedVecOrMat{T}) where {T<:LinearAlgebra.BlasReal}
    BLAS.syr2k!(uplo === :U ? 'U' : 'L', 'N', T(s), u, v, one(T), out)
    # An entry of the diagonal has one place, not two.
    for k in 1:size(u, 2), j in 1:size(out, 2)
        out[j, j] -= s * u[j, k] * v[j, k]
    end
    out
end
printed_as(::typeof(add_symmetric_outer!), ::Type{<:Tuple{Matrix{T},Any,Any,StridedVecOrMat{T},StridedVecOrMat{T}}}) where {T<:LinearAlgebra.BlasReal} =
    ReactiveKernels.TraceableSource((:out, :uplo, :s, :u, :v),
        :(add_folded!(out, u * transpose(v), uplo, s)), @__MODULE__)

# The same for `s * x * x'`.
function add_symmetric_square!(out, uplo, s, x)
    add_symmetric_outer!(out, uplo, s, x, x)
end
function add_symmetric_square!(out::Matrix{T}, uplo, s, x::StridedVecOrMat{T}) where {T<:LinearAlgebra.BlasReal}
    half = uplo === :U ? 'U' : 'L'
    x isa AbstractVector ? BLAS.syr!(half, T(2s), x, out) : BLAS.syrk!(half, 'N', T(2s), x, one(T), out)
    # An entry of the diagonal has one place, not two.
    for k in 1:size(x, 2), j in 1:size(out, 2)
        out[j, j] -= T(s) * abs2(x[j, k])
    end
    out
end

# With so many columns for each row, `Z * Z'` and two solves with a square matrix are
# faster than one solve with `Z`. Timed with OpenBLAS on one thread, with 2 to 50 rows
# and 1 to 1,000 columns.
const COLUMNS_FOR_EACH_ROW = 2
many_columns(Z) = size(Z, 2) > COLUMNS_FOR_EACH_ROW * size(Z, 1)
# `X * X'` for `X = U \ Z` without `X`.
ReactiveKernels.@traceable squares_solved(U, Z) =
    solve_both_sides!(U, add_squares!(zeros(eltype(Z), size(Z, 1), size(Z, 1)), Z))
# `mul!` calls `syrk!`, which computes one triangle. With fewer rows than this `gemm!` was
# faster, timed as above with 3 and 10 columns for each of 3 to 500 rows.
const ROWS_FOR_SYRK = 50
add_squares!(out, Z) = mul!(out, Z, transpose(Z), true, true)
add_squares!(out::Matrix{T}, Z::StridedMatrix{T}) where {T<:LinearAlgebra.BlasReal} =
    size(Z, 1) < ROWS_FOR_SYRK ? BLAS.gemm!('N', 'T', one(T), Z, Z, one(T), out) : mul!(out, Z, transpose(Z), true, true)
# A solve with another matrix may write into it: one with a `Tridiagonal` does since Julia 1.11.
solve_both_sides!(U::UpperTriangular, S) = rdiv!(ldiv!(U, S), transpose(U))
# What `s * X * X'` gives, where `S` is `X * X'` for many columns and `X` for few.
add_solved!(out, uplo, s, S, many) = many ? add_folded!(out, S, uplo, s) : add_symmetric_square!(out, uplo, s, S)

"""
    add_inverse!(out, C, k) -> out

`out`, all zeros, with what `k * sum(log, diag(C.L))` gives the triangle that
`C = cholesky(Symmetric(A, uplo))` reads: `k / 2 * inv(A)`, the parts of both
places of an entry together.
"""
function add_inverse!(out::Matrix{T}, C::Cholesky{T,Matrix{T}}, k) where {T<:LinearAlgebra.BlasReal}
    F, upper, n = C.factors, C.uplo == 'U', size(out, 1)
    # Timed with OpenBLAS on one thread: from here on the blocked reverse is faster.
    n >= 100 && return factor_back!(add_inverse_diagonal!(out, k, F), C)
    for j in 1:n, i in (upper ? (1:j) : (j:n))
        out[i, j] = F[i, j]
    end
    LinearAlgebra.LAPACK.potri!(C.uplo, out)
    for j in 1:n
        for i in (upper ? (1:j-1) : (j+1:n))
            out[i, j] *= T(k)
        end
        out[j, j] *= T(k) / 2
    end
    out
end
add_inverse!(out, L::LowerTriangular, k) = add_inverse!(out, Cholesky(parent(L), 'L', 0), k)

"""
    factor_back!(G, C) -> G

The cotangent of the triangle that `C = cholesky(Symmetric(A, uplo))` reads, in
place of the cotangent `G` of the triangle that `C.factors` holds. The other
triangle becomes zero. LAPACK has no reverse of its factorization. This is the
blocked one of I. Murray, "Differentiation of the Cholesky decomposition",
arXiv:1602.07527 (2016), section 4.2, with his formula for a whole matrix
(section 3.2) for each block on the diagonal.
"""
function factor_back!(G::Matrix{T}, C::Cholesky{T,Matrix{T}}) where {T<:LinearAlgebra.BlasReal}
    F, upper, n = C.factors, C.uplo == 'U', size(G, 1)
    upto = n
    while upto > 0
        from = max(1, upto - BLOCK + 1)
        here, after, before = from:upto, upto+1:n, 1:from-1
        D, D_bar = view(F, here, here), view(G, here, here)
        if upper
            R, R_bar = view(F, before, here), view(G, before, here)
            S, S_bar = view(F, here, after), view(G, here, after)
            BLAS.trsm!('L', 'U', 'N', 'N', one(T), D, S_bar)
            BLAS.gemm!('N', 'T', -one(T), S, S_bar, one(T), D_bar)
            block_back!(D_bar, D, 'U')
            BLAS.gemm!('N', 'N', -one(T), R, S_bar, one(T), view(G, before, after))
            BLAS.gemm!('N', 'T', -one(T), view(F, before, after), S_bar, one(T), R_bar)
            BLAS.symm!('R', 'U', -one(T), D_bar, R, one(T), R_bar)
        else
            R, R_bar = view(F, here, before), view(G, here, before)
            S, S_bar = view(F, after, here), view(G, after, here)
            BLAS.trsm!('R', 'L', 'N', 'N', one(T), D, S_bar)
            BLAS.gemm!('T', 'N', -one(T), S_bar, S, one(T), D_bar)
            block_back!(D_bar, D, 'L')
            BLAS.gemm!('N', 'N', -one(T), S_bar, R, one(T), view(G, after, before))
            BLAS.gemm!('T', 'N', -one(T), S_bar, view(F, after, before), one(T), R_bar)
            BLAS.symm!('L', 'L', -one(T), D_bar, R, one(T), R_bar)
        end
        upto = from - 1
    end
    upper ? triu!(G) : tril!(G)
    for j in 1:n
        G[j, j] /= 2
    end
    G
end
factor_back!(G::Matrix{T}, L::LowerTriangular{T,Matrix{T}}) where {T<:LinearAlgebra.BlasReal} =
    factor_back!(G, Cholesky(parent(L), 'L', 0))
const BLOCK = 64
# One block: `inv(L') * sym(L' * L_bar) * inv(L)`, where `sym` mirrors the lower
# triangle. Its diagonal is twice the cotangent, as the products with it need.
function block_back!(G, F, uplo)
    one_ = one(eltype(G))
    if uplo == 'U'
        triu!(G)
        BLAS.trmm!('R', 'U', 'T', 'N', one_, F, G)
        mirror!(G, uplo)
        BLAS.trsm!('L', 'U', 'N', 'N', one_, F, G)
        BLAS.trsm!('R', 'U', 'T', 'N', one_, F, G)
    else
        tril!(G)
        BLAS.trmm!('L', 'L', 'T', 'N', one_, F, G)
        mirror!(G, uplo)
        BLAS.trsm!('L', 'L', 'T', 'N', one_, F, G)
        BLAS.trsm!('R', 'L', 'N', 'N', one_, F, G)
    end
    G
end
function mirror!(G, uplo)
    for j in 1:size(G, 2), i in 1:j-1
        uplo == 'U' ? (G[j, i] = G[i, j]) : (G[i, j] = G[j, i])
    end
    G
end

# `Symmetric(A, :L)` in a form whose type follows from that of `A`.
from_lower(A) = Symmetric(A, :L)

# Written twice, these are computed once.
union!(ALWAYS_THE_SAME, Any[cholesky, \, logdet, Symmetric, Hermitian, LowerTriangular, UpperTriangular, Diagonal,
    ReactiveKernels.rk_cholesky_lower, solve_factored, upper_factor, lower_factor, stored_factor, stored_triangle,
    from_lower, checked_symmetric, diagonal, dense, stored_sum, lower_part, upper_part, unit_matrix, scaled_unit, all_true, transposed_times,
    many_columns, squares_solved, checked_positive, checked_nonzero, factored_diagonal, checked_rows])
# These give arrays of their own, so what they read may be written into afterwards.
append!(OWN_MEMORY, Any[cholesky, ReactiveKernels.rk_cholesky_lower, \, solve_factored, shifted, diagonal, dense, lower_part, upper_part,
    transposed_times, squares_solved])
append!(SIZED_BY_ARRAYS, Any[cholesky, ReactiveKernels.rk_cholesky_lower, \, solve_factored, Symmetric, Hermitian,
    LowerTriangular, UpperTriangular, Diagonal, from_lower, checked_symmetric, upper_factor, lower_factor, stored_factor,
    stored_triangle, shifted, diagonal, dense, lower_part, upper_part, transposed_times, checked_positive, checked_nonzero,
    factored_diagonal])

# --- from the author's calls to steps ----------------------------------------------------

"The step for a call that is written in another way than its author wrote it, or `nothing`."
matrix_call!(b::Builder, f, args) = nothing

"""
The step for `sum(identity, x)` of a triangle or a diagonal matrix `x`, which for a triangle is `sum(x)` too, or `nothing` where
Julia's own call has to stay: for other numbers, such as `BigFloat`, whose sum Julia writes in another way, for storage that
`is_julias_storage` does not know, on a version of Julia whose order has not been compared, and where Julia may run a method of the author's on the way.
"""
function sum_of_stored!(b::Builder, x)
    T, id = atom_type(b, x), typeof(identity)
    ADDS_IN_THIS_ORDER && is_active(b, x) && stores_its_entries(T) || return nothing
    E = eltype(T)
    own_fold(b, sum, id, x) === nothing && !has_an_own_way(b, sum, id, Any[T]) && !runs_an_own_method(b, identity, Any[E]) &&
        !runs_an_own_method(b, Base.add_sum, Any[E, E]) || return nothing
    write!(b, stored_sum, x)
end
# A triangle and a plain matrix with the same entries can sum in a different order. Keep the order of the sum Julia wrote.
function matrix_call!(b::Builder, ::typeof(sum), args)
    length(args) == 1 && is_active(b, only(args)) || return nothing
    x = only(args)
    T = atom_type(b, x)
    # LinearAlgebra sums the stored vector for sum(D), but walks the matrix for sum(identity, D).
    T <: Diagonal && runs_an_own_reduction(b, sum, fieldtype(T, :diag)) &&
        refuse("`sum` of a diagonal runs a method of yours for its vector")
    stored = T <: Diagonal ? nothing : sum_of_stored!(b, x)
    stored === nothing || return stored
    # The sum of `v'` is that of `v`, which Julia also takes of no numbers at all.
    row = T <: RowVector ? get(b.definitions, x, nothing) : nothing
    row isa Statement && is_one_of(row.f, (adjoint, transpose)) ? write_instead!(b, sum, only(row.args)) : nothing
end
function matrix_call!(b::Builder, M::Type{<:Matrix}, args)
    T = atom_type(b, args[1])
    # `Matrix(…)` keeps the type of the entries, `Matrix{Float64}(…)` names it.
    E = M === Matrix ? eltype(T) : M isa DataType ? eltype(M) : Any
    isconcretetype(E) || return nothing
    if length(args) == 3 && T <: LinearAlgebra.UniformScaling
        # `Matrix(1.0I, n, n)` is a common way to write `Matrix{Float64}(I, n, n)`.
        s = constant(args[1]) === I ? true : shift_of!(b, args[1])
        return s isa Number && isone(s) ? write!(b, unit_matrix, type_name(E), args[2], args[3]) :
            write!(b, scaled_unit, type_name(E), args[2], args[3], s)
    end
    if M === Matrix && length(args) == 1 && b.forward && runs_an_own_method(b, Matrix{E}, Any[T])
        # Julia's `Matrix(A)` can come to this constructor of the author's. Its own call stays for data.
        is_active(b, args[1]) && refuse("Julia's `Matrix` can run a method of yours for `", Matrix{E}, "` here, which the gradient does not take")
        return nothing
    end
    length(args) == 1 && is_structured(T) && !(T <: Cholesky) ? with_entries!(b, E, write!(b, dense, args[1])) : nothing
end
# `Matrix{Float64}(…)`, whose type is an expression and not a name.
function typed_matrix!(b::Builder, s::Scope, head::Expr, args)
    parts = Any[named_constant(s, a) for a in head.args]
    length(parts) == 2 && first(parts) === Matrix && last(parts) isa Type || return nothing
    M, atoms = Matrix{last(parts)}, Any[lower!(b, s, a) for a in args]
    if b.forward && runs_an_own_method(b, M, Any[atom_type(b, a) for a in atoms])
        any(a -> is_active(b, a), atoms) && refuse("`", M, "` runs a method of yours here, which the gradient does not take")
        return apply!(b, M, reference!(b, M), atoms, false)
    end
    made = matrix_call!(b, M, atoms)
    keep_maker!(b, made, MadeBy(M, atoms, false))
    made
end
named_constant(s::Scope, x) = x
named_constant(s::Scope, x::Expr) = nothing
named_constant(s::Scope, x::GlobalRef) = isdefined(x.mod, x.name) && isconst(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
named_constant(s::Scope, x::Symbol) = haskey(s.names, x) ? nothing : named_constant(s, GlobalRef(s.mod, x))
matrix_call!(b::Builder, f::Union{typeof(tril),typeof(triu)}, args) =
    length(args) == 1 && atom_type(b, only(args)) <: StridedMatrix && is_active(b, only(args)) ?
    write!(b, f === tril ? lower_part : upper_part, only(args)) : nothing
# A number times a triangle stays a triangle, and one times a diagonal matrix that.
function matrix_call!(b::Builder, ::typeof(*), args)
    length(args) == 2 && any(a -> is_active(b, a) || is_unit(b, a), args) || return nothing
    row = get(b.definitions, args[1], nothing)
    # `x' * A` is `(A' * x)'`.
    if row isa Statement && atom_type(b, args[1]) <: RowVector && is_one_of(row.f, (adjoint, transpose)) &&
            atom_type(b, args[2]) <: AbstractMatrix && !(atom_type(b, args[2]) <: RowVector)
        A, x = args[2], only(row.args)
        refuse_an_own_method(b, *, Any[Base.promote_op(row.f, atom_type(b, A)), atom_type(b, x)])
        return write!(b, row.f, write!(b, transposed_times, A, x))
    end
    k, X = is_number(atom_type(b, args[1])) ? args : reverse(args)
    is_number(atom_type(b, k)) ? in_triangle!(b, X, entries -> over_entries!(b, *, k, entries)) : nothing
end
matrix_call!(b::Builder, ::typeof(/), args) =
    length(args) == 2 && any(a -> is_active(b, a), args) && is_number(atom_type(b, args[2])) ?
    in_triangle!(b, args[1], entries -> over_entries!(b, /, entries, args[2])) : nothing
# `n` where `X` is `I(n)`. A number times it gets a buffer also where no gradient flows through it.
function size_of_unit(b::Builder, X)
    s = get(b.definitions, X, nothing)
    s isa Statement && s.f === Diagonal || return nothing
    d = get(b.definitions, only(s.args), nothing)
    d isa Statement && d.f === all_true ? only(d.args) : nothing
end
is_unit(b::Builder, X) = size_of_unit(b, X) !== nothing
# `k .* I(n)` is a diagonal matrix for any `k`, since `false` times a number is 0.
function dotted_unit!(b::Builder, args)
    length(args) == 2 || return nothing
    k, X = is_unit(b, args[2]) ? args : reverse(args)
    is_number(atom_type(b, k)) && is_unit(b, X) ? in_triangle!(b, X, entries -> over_entries!(b, *, k, entries)) : nothing
end
# What is not stored in `X` stays 0, also times `Inf` or divided by 0. The ones of a unit triangle are entries here.
function in_triangle!(b::Builder, X, scaled!)
    for (kind, wrapper, entries) in ((Union{LowerTriangular,UnitLowerTriangular}, LowerTriangular, dense),
            (Union{UpperTriangular,UnitUpperTriangular}, UpperTriangular, dense), (Diagonal, Diagonal, diagonal))
        atom_type(b, X) <: kind || continue
        return call!(b, wrapper, GlobalRef(LinearAlgebra, nameof(wrapper)), Any[scaled!(write!(b, entries, X))])
    end
    nothing
end
function matrix_call!(b::Builder, ::typeof(dot), args)
    if length(args) == 3 && any(a -> is_active(b, a), args)
        ordered = dot_in_julias_order!(b, args)
        return ordered === nothing ? write_instead!(b, dot, args[1], write_instead!(b, *, args[2], args[3])) : ordered
    end
    # Julia takes matrices of different sizes here if they have as many entries.
    length(args) == 2 && any(a -> is_active(b, a), args) && all(a -> a isa Symbol && atom_type(b, a) <: AbstractMatrix, args) &&
        same_size!(b, size_name(b, args[1]), size_name(b, args[2]))
    nothing
end
# `I(n)` is a diagonal matrix, and a product with it leaves out what stands beside the diagonal.
function matrix_call!(b::Builder, f::LinearAlgebra.UniformScaling, args)
    f === I && length(args) == 1 && atom_type(b, only(args)) <: Integer || return nothing
    call!(b, Diagonal, GlobalRef(LinearAlgebra, :Diagonal), Any[write!(b, all_true, only(args))])
end
# `A + s * I`, for which there is no buffer otherwise.
matrix_call!(b::Builder, ::typeof(+), args) = plus_identity!(b, args, identity)
matrix_call!(b::Builder, ::typeof(-), args) = plus_identity!(b, args, -)
function plus_identity!(b::Builder, args, sign_)
    length(args) == 2 && any(a -> is_active(b, a), args) || return nothing
    A, J = sign_ === identity && atom_type(b, args[1]) <: LinearAlgebra.UniformScaling ? reverse(args) : args
    atom_type(b, J) <: LinearAlgebra.UniformScaling && atom_type(b, A) <: AbstractMatrix || return nothing
    shift = shift_of!(b, J)
    sign_ === identity || (shift = write!(b, -, shift))
    A = with_entries!(b, promote_type(eltype(atom_type(b, A)), atom_type(b, shift)), A)
    is_structured(atom_type(b, A)) && (A = write!(b, dense, A))
    write!(b, shifted, A, shift)
end
# The number `s` of `s * I`.
function shift_of!(b::Builder, J)
    d = get(b.definitions, J, nothing)
    d isa Statement && d.f === (*) && any(is_number, atom_type.(Ref(b), d.args)) && I in constant.(d.args) &&
        return d.args[findfirst(a -> is_number(atom_type(b, a)), d.args)]
    is_active(b, J) && refuse("a multiple of `I` that is not written as `s * I`")
    write!(b, getproperty, J, QuoteNode(:λ))
end
# `A .+ s .* Matrix(I, n, n)` and `A .+ Matrix(s * I, n, n)` need no matrix for the second term.
function plus_unit_matrix!(b::Builder, args)
    length(args) == 2 && any(a -> is_active(b, a), args) || return nothing
    for (A, term) in (args, reverse(args))
        atom_type(b, A) <: StridedMatrix || continue
        s = get(b.definitions, term, nothing)
        if s isa Statement && s.f === scaled_unit
            _, rows, columns, shift = s.args
            rows === columns && atom_type(b, shift) === eltype(atom_type(b, term)) || continue
            A = with_entries!(b, promote_type(eltype(atom_type(b, A)), atom_type(b, shift)), A)
            return write!(b, shifted, A, shift, rows, columns)
        end
        scaled = number_times_unit(b, term)
        scaled === nothing && continue
        shift, E, n = scaled
        A = with_entries!(b, promote_type(eltype(atom_type(b, A)), atom_type(b, shift), E), A)
        return write!(b, shifted, A, shift, n, n, (E === Bool ? () : (zero(E),))...)
    end
    nothing
end
# The number, the type of the ones and `n` where `x` is `s .* Matrix{E}(I, n, n)`, `s .* I(n)` or `s * I(n)`.
function number_times_unit(b::Builder, x)
    below(s) = get(b.definitions, only(s.args), nothing)
    s = get(b.definitions, x, nothing)
    s isa Statement && s.f === dense && (s = below(s))
    # `s * I(n)` is a `Diagonal` of `s` times the ones.
    of_diagonal = s isa Statement && s.f === Diagonal
    of_diagonal && (s = below(s))
    s isa Statement && s.dotted && s.f === (*) && length(s.args) == 2 || return nothing
    for (shift, unit) in (s.args, reverse(s.args))
        u = get(b.definitions, unit, nothing)
        u isa Statement && is_number(atom_type(b, shift)) || continue
        !of_diagonal && u.f === unit_matrix && u.args[2] === u.args[3] && return shift, eltype(atom_type(b, unit)), u.args[2]
        n = u.f === (of_diagonal ? diagonal : dense) ? size_of_unit(b, only(u.args)) : nothing
        n === nothing || return shift, Bool, n
    end
    nothing
end
constant(a) = a isa GlobalRef ? getglobal(a.mod, a.name) : nothing
function matrix_call!(b::Builder, ::Type{Diagonal}, args)
    length(args) == 1 && atom_type(b, only(args)) <: AbstractMatrix || return nothing
    d = matrix_call!(b, diag, args)
    d === nothing && return is_active(b, only(args)) ? refuse("`Diagonal` of a ", atom_type(b, only(args))) : nothing
    call!(b, Diagonal, GlobalRef(LinearAlgebra, :Diagonal), Any[d])
end
function matrix_call!(b::Builder, ::typeof(\), args)
    C, y = args
    atom_type(b, C) <: Diagonal && return solve_diagonal!(b, C, y)
    r = factored_roots(b, C)
    r !== nothing || atom_type(b, C) <: Factored || return nothing
    keeps_zeros(atom_type(b, y)) && (y = write!(b, dense, y))
    atom_type(b, y) <: StridedVecOrMat || return nothing
    r === nothing || return dotted!(b, /, dotted!(b, /, write!(b, checked_rows, y, r), r), r)
    write!(b, solve_factored, C, with_entries!(b, promote_type(eltype(atom_type(b, C)), eltype(atom_type(b, y))), y))
end
function matrix_call!(b::Builder, ::Union{Type{Symmetric},Type{Hermitian}}, args)
    length(args) == 2 && args[2] == QuoteNode(:L) && atom_type(b, args[1]) <: AbstractMatrix{<:Real} || return nothing
    write!(b, from_lower, args[1])
end
function matrix_call!(b::Builder, ::typeof(cholesky), args)
    d = length(args) == 1 ? diagonal_below(b, only(args)) : nothing
    d === nothing || return write!(b, factored_diagonal, dotted!(b, sqrt, write!(b, checked_positive, d)))
    length(args) == 1 && atom_type(b, only(args)) <: Diagonal{<:LinearAlgebra.BlasReal} && (args = plain!(b, args))
    # A plain matrix is factored in a buffer once it is marked as symmetric.
    length(args) == 1 && atom_type(b, only(args)) <: StridedMatrix{<:LinearAlgebra.BlasReal} || return nothing
    # Julia's own call stays for data where the author has a method for the marked one.
    K = atom_type(b, only(args))
    !is_active(b, only(args)) && (runs_an_own_method(b, Symmetric, Any[K]) || runs_an_own_method(b, cholesky, Any[Base.promote_op(Symmetric, K)])) && return nothing
    write!(b, cholesky, call!(b, Symmetric, GlobalRef(LinearAlgebra, :Symmetric), Any[write!(b, checked_symmetric, only(args))]))
end
# `D \ y` for a `Diagonal`, whose reverse is that of a division.
function solve_diagonal!(b::Builder, D, y)
    keeps_zeros(atom_type(b, y)) && (is_active(b, D) || is_active(b, y)) && (y = write!(b, dense, y))
    atom_type(b, y) <: StridedVecOrMat{<:Real} || return nothing
    d = diagonal_below(b, D)
    d === nothing && return nothing
    atom_type(b, y) <: AbstractMatrix && (y = write!(b, checked_rows, y, d))
    dotted!(b, /, y, write!(b, checked_nonzero, d))
end
dotted!(b::Builder, f, args...) = call!(b, f, GlobalRef(Base, nameof(f)), Any[args...]; dotted = true)
# The entries of the diagonal where `A` is a `Diagonal`, also inside `Symmetric` or `Hermitian` or transposed, or `nothing`.
function diagonal_below(b::Builder, A)
    s = get(b.definitions, A, nothing)
    s isa Statement && !s.dotted && is_one_of(s.f, (Symmetric, Hermitian, from_lower, adjoint, transpose)) && return diagonal_below(b, first(s.args))
    atom_type(b, A) <: Diagonal{<:LinearAlgebra.BlasReal} || return nothing
    s isa Statement && !s.dotted && s.f === Diagonal && atom_type(b, only(s.args)) <: AbstractVector && return only(s.args)
    is_active(b, A) ? nothing : write!(b, getproperty, A, QuoteNode(:diag))
end
# The square roots that the factorization `C` of a diagonal is made of, or `nothing`.
function factored_roots(b::Builder, C)
    s = get(b.definitions, C, nothing)
    s isa Statement && s.f === factored_diagonal ? only(s.args) : nothing
end
function matrix_call!(b::Builder, ::typeof(logdet), args)
    r = factored_roots(b, only(args))
    r === nothing && return nothing
    # Julia adds the logarithms up in a loop, which runs no `sum` of the author's. Its own call stays for data.
    !is_active(b, r) && runs_an_own_reduction(b, sum, atom_type(b, r)) && return nothing
    call!(b, *, GlobalRef(Base, :*), Any[2, call!(b, sum, GlobalRef(Base, :sum), Any[dotted!(b, log, r)])])
end
"""
Whether Julia comes to a method of the author's for `diag` where it computes `diag(A)` for an `A` of type `T`: it calls `diag(A, 0)`, and for a
triangle or a `Symmetric` the `diag` of the matrix below.
"""
comes_to_an_own_diag(b::Builder, T) = runs_an_own_method(b, diag, Any[T]) || runs_an_own_method(b, diag, Any[T, Int]) ||
    any(N -> comes_to_an_own_diag(b, N), asked_by(diag, T)) || any(N -> comes_to_an_own_diag(b, N), with_its_own_matrix(T))
# The triangle of a factorization that Julia copies out of the other one lies over the transposed matrix here.
with_its_own_matrix(T) = ()
with_its_own_matrix(::Type{<:LowerTriangular{E,<:Union{Transpose{E,M},Adjoint{E,M}}}}) where {E,M<:AbstractMatrix{E}} = (LowerTriangular{E,M},)
with_its_own_matrix(::Type{<:UpperTriangular{E,<:Union{Transpose{E,M},Adjoint{E,M}}}}) where {E,M<:AbstractMatrix{E}} = (UpperTriangular{E,M},)
# The matrices in a matrix of type `T` that Julia's `f` for this type may ask. The one for any matrix asks none.
asked_by(f, T) = T isa DataType && !is_for_any_matrix(f, T) ? filter(N -> N isa Type && N <: AbstractMatrix, collect(Any, T.parameters)) : Any[]
function is_for_any_matrix(f, T)
    found = Base._which(Tuple{typeof(f),T}; raise = false)
    found !== nothing && found.method.sig isa DataType && AbstractMatrix <: found.method.sig.parameters[2]
end
# Julia's `tr` for any matrix is `sum(diag(A))`. That of a `Matrix` reads the entries, and that of a triangle or a `Symmetric` asks the matrix below.
trace_comes_to_an_own_diag(b::Builder, T) = is_for_any_matrix(tr, T) ? comes_to_an_own_diag(b, T) : any(N -> trace_comes_to_an_own_diag(b, N), asked_by(tr, T))
refuse_an_own_diag() = refuse("Julia reads the diagonal of a matrix with a method of yours for `diag` here, which the gradient does not take")
function matrix_call!(b::Builder, ::typeof(tr), args)
    b.forward && length(args) == 1 && is_active(b, only(args)) && atom_type(b, only(args)) <: AbstractMatrix || return nothing
    trace_comes_to_an_own_diag(b, atom_type(b, only(args))) ? refuse_an_own_diag() : nothing
end
function matrix_call!(b::Builder, ::typeof(diag), args)
    length(args) == 1 && atom_type(b, only(args)) <: AbstractMatrix || return nothing
    A = only(args)
    if b.forward && comes_to_an_own_diag(b, atom_type(b, A))
        # Of data Julia's own call stays, which runs what the author wrote.
        return is_active(b, A) ? refuse_an_own_diag() : nothing
    end
    # These all have the diagonal of the matrix below them; `adjoint` and `Hermitian` only of real numbers.
    while true
        s = get(b.definitions, A, nothing)
        s isa Statement && !s.dotted || break
        s.f === Diagonal && atom_type(b, only(s.args)) <: AbstractVector && return only(s.args)
        if is_one_of(s.f, (LowerTriangular, UpperTriangular, Symmetric, Hermitian, from_lower, transpose, adjoint)) &&
                atom_type(b, first(s.args)) <: (s.f in (adjoint, Hermitian) ? AbstractMatrix{<:Real} : AbstractMatrix)
            A = first(s.args)
        elseif is_one_of(s.f, (lower_factor, upper_factor))
            A = write!(b, stored_factor, only(s.args))
        else
            break
        end
    end
    atom_type(b, A) <: Triangle{<:Any,<:Matrix} && (A = write!(b, stored_triangle, A))
    atom_type(b, A) <: Union{StridedMatrix,Symmetric,Hermitian,Triangle,Adjoint{<:Complex,<:Matrix}} ? write!(b, diagonal, A) : nothing
end
function matrix_call!(b::Builder, ::typeof(getproperty), args)
    length(args) == 2 && args[2] isa QuoteNode || return nothing
    C, name = args
    r = factored_roots(b, C)
    r !== nothing && name.value in (:L, :U, :UL, :factors) && return call!(b, Diagonal, GlobalRef(LinearAlgebra, :Diagonal), Any[r])
    atom_type(b, C) <: Factored && is_active(b, C) || return nothing
    name = name.value
    name === :factors && return write!(b, stored_factor, C)
    name in (:L, :U) || refuse("`.", name, "` of a Cholesky factorization")
    upper = triangle_held(b, C) === :U
    triangle = write!(b, upper ? upper_factor : lower_factor, C)
    upper == (name === :U) ? triangle : write!(b, transpose, triangle)
end

# `y` with entries of the type `T`.
with_entries!(b::Builder, T::Type, y) = eltype(atom_type(b, y)) === T ? y :
    call!(b, T, type_name(T), Any[y]; dotted = true)

# The matrix that the factorization `C` reads, and a triangle of it that a cotangent
# can be given to. That need not be the triangle `C` holds: of a symmetric matrix
# that is not made here, such as `copy(Symmetric(A, :L))`, only the value says which
# it reads. Its own rule folds what it is given, so there either triangle will do.
function factorized(b::Builder, C)
    s = get(b.definitions, C, nothing)
    # A factorization that waits for a check.
    s isa Statement && s.f === after && return factorized(b, first(s.args))
    any(step -> step isa Choice && C in step.names, b.steps) &&
        refuse("a solve with a Cholesky factorization that a branch chooses, or a triangle of it; let the branch choose the matrix")
    s isa Statement && s.f === cholesky && length(s.args) == 1 ||
        refuse("a Cholesky factorization that is not the result of `cholesky(A)`")
    w = view_read(b, only(s.args))
    w === nothing ? (only(s.args), :U) : (first(w.args), triangle_of(w))
end
# The call that says which triangle of a plain matrix `A` is, or `nothing`.
function view_read(b::Builder, A)
    w = get(b.definitions, A, nothing)
    w isa Statement && w.f === after && return view_read(b, first(w.args))
    is_symmetric_view(w) && !(atom_type(b, first(w.args)) <: Union{Symmetric,Hermitian}) ? w : nothing
end
function triangle_held(b::Builder, C)
    first(factorized(b, C))     # refuses what is no factorization of a matrix known here
    s = b.definitions[C]
    s.f === after && return triangle_held(b, first(s.args))
    w = view_read(b, only(s.args))
    w === nothing ? refuse("`.L` or `.U` of a factorization of a symmetric matrix that is not written as ",
        "`cholesky(Symmetric(A))` or `cholesky(Symmetric(A, :L))`") : triangle_of(w)
end
is_symmetric_view(s) = s isa Statement && is_one_of(s.f, (Symmetric, Hermitian, from_lower))
triangle_of(s::Statement) = s.f === from_lower ? :L : length(s.args) == 1 ? :U : s.args[2] isa QuoteNode ? s.args[2].value :
    refuse("`", nameof(s.f), "` with a triangle that is not written as `:U` or `:L`")

# --- the reverse ------------------------------------------------------------------------------

"A cotangent that `f(out, args...)` adds to the array `out` in place."
struct Update
    f::GlobalRef
end
give_update!(w::Sweep, x, f, args...) =
    give_entry!(w, x, Update(GlobalRef(@__MODULE__, nameof(f))), Any[args...])
added(new, c::Update, args) = Expr(:call, c.f, new, args...)

"""
What a use of the factor of `A` hands on. `through` is the `Update` of the factor's
own cotangent, which goes back through the factorization. `direct` is what `A` gets
from this use alone, if no other use needs that way.
"""
struct FactorUpdate
    through::Tuple{Update,Vector{Any}}
    direct::Tuple{Symbol,Any,Any}       # :inverse, k, nothing or :square, s, x
end
added(new, c::FactorUpdate, args) = added(new, c.through...)

"A new array that nothing else reads, as the cotangent of a whole matrix."
struct Fresh
    expression::Any
    type::Type
end
added(new, c::Fresh, args) = added(new, Update(GlobalRef(@__MODULE__, :add_entries!)), Any[c.expression])

is_update(::Union{Update,FactorUpdate,Fresh}) = true

# The same as a step of its own, in a statement with loops: a later write there may change
# what the call reads, so it does not wait for the other parts.
function update_now!(w::Sweep, x::Symbol, c, args)
    b, parts = w.b, Tuple{Any,Vector{Any}}[(c, args)]
    new = start_of_total(b, x, nothing, parts)
    foreach(((c, args),) -> new = added(new, c, args), parts)
    name = fresh!(b, string(x, "_bar"))
    b.types[name] = total_type(b.types[x])
    shaped_like!(b, name, x)
    push!(b.steps, Written(name, new, true))
    give!(w, x, name)
end

# What the cotangents of `x` are added to: one of them that is a new array, or an
# array of zeros, or the sum of those that are whole. Takes the first out of `entries`.
function start_of_total(b::Builder, x::Symbol, whole, entries = nothing)
    T = b.types[x]
    k = whole !== nothing || entries === nothing ? nothing :
        findfirst(((c, _),) -> c isa Fresh && c.type === (is_structured(T) ? total_type(T) : T), entries)
    k === nothing || return first(popat!(entries, k)).expression
    if is_structured(T)
        refuse_an_own_method(b, zeros, Any[Type{eltype(T)}, Int, Int])
        zeros_ = Expr(:call, GlobalRef(Base, :zeros), Expr(:call, GlobalRef(Base, :eltype), x),
            Expr(:call, GlobalRef(Base, :size), x, 1), Expr(:call, GlobalRef(Base, :size), x, 2))
        return whole === nothing ? zeros_ : added(zeros_, Update(GlobalRef(@__MODULE__, :add_entries!)), Any[whole])
    end
    whole === nothing || return computed_anew(b, x, whole)
    refuse_an_own_method(b, zero, Any[eltype(T)])
    refuse_dots_of_the_authors(b, zero, Any[T])
    Expr(:., GlobalRef(Base, :zero), Expr(:tuple, x))
end
total_type(T::Type) = is_structured(T) ? Matrix{eltype(T)} : T
# The cotangent `c` of `x` as each arm of a branch hands it out: of one type.
handed_out!(b::Builder, x::Symbol, c) = !is_structured(b.types[x]) ? of_type!(b, x, c) :
    c !== nothing && atom_type(b, c) == total_type(b.types[x]) ? c : write!(b, all_entries, x, c === nothing ? 0 : c)

# `s * u * v'` as the cotangent of `x`, handed on to the plain matrix below it.
function give_outer!(w::Sweep, x, s, u, v)
    is_active(w.b, x) || return
    u, v = (is_structured(atom_type(w.b, a)) ? write!(w.b, dense, a) : a for a in (u, v))
    d = get(w.b.definitions, x, nothing)
    if d isa Statement && !d.dotted
        is_one_of(d.f, (transpose, adjoint)) && return give_outer!(w, only(d.args), s, v, u)
        is_one_of(d.f, (LowerTriangular, lower_factor)) && return give_update!(w, only(d.args), add_lower_outer!, s, u, v)
        is_one_of(d.f, (UpperTriangular, upper_factor)) && return give_update!(w, only(d.args), add_upper_outer!, s, u, v)
        is_symmetric_view(d) &&
            return give_update!(w, first(d.args), add_symmetric_outer!, QuoteNode(triangle_of(d)), s, u, v)
        d.f === Diagonal &&
            return give_update!(w, below_diagonal(w.b, d), add_diagonal_outer!, s, u, v)
    end
    atom_type(w.b, x) <: AbstractVector && refuse("a row vector times a ", atom_type(w.b, v))
    give_update!(w, x, add_outer!, s, u, v)
end

# `x * y'` with two vectors.
function give_outer_factors!(w::Sweep, s::Statement, c)
    b = w.b
    x, row = s.args
    d = get(b.definitions, row, nothing)
    d isa Statement && is_one_of(d.f, (adjoint, transpose)) || refuse("a vector times a ", atom_type(b, row))
    y, C = only(d.args), with_bits!(b, eltype(b.types[s.name]), filled!(b, s.name, c))
    is_active(b, x) && give!(w, x, write!(b, *, C, y))
    is_active(b, y) && give!(w, y, write!(b, transposed_times, C, x))
end
function array_rule!(w::Sweep, ::typeof(transposed_times), s::Statement, c)
    b = w.b
    A, x = s.args
    c = with_bits!(b, eltype(b.types[s.name]), filled!(b, s.name, c))
    is_active(b, x) && give!(w, x, write!(b, *, A, c))
    is_structured(atom_type(b, A)) && return give_outer!(w, A, 1, x, c)
    is_active(b, A) && give!(w, A, over_entries!(b, *, x, write!(b, transpose, c)))
end
function array_rule!(w::Sweep, ::typeof(shifted), s::Statement, c)
    b = w.b
    A, shift = s.args[1:2]
    give!(w, A, c)
    is_active(b, shift) || return
    is_number(atom_type(b, c)) || return give!(w, shift, write!(b, tr, with_bits!(b, b.types[shift], c)))
    T, count = b.types[shift], write!(b, size, A, 1)
    give!(w, shift, counted!(b, T, times!(b, T, c, count), count))
end
function array_rule!(w::Sweep, ::typeof(scaled_unit), s::Statement, c)
    b = w.b
    _, rows, columns, shift = s.args
    is_number(atom_type(b, c)) || return give!(w, shift, write!(b, diagonal_sum, with_bits!(b, b.types[shift], c)))
    T, count = b.types[shift], write!(b, min, rows, columns)
    give!(w, shift, counted!(b, T, times!(b, T, c, count), count))
end
array_rule!(w::Sweep, ::typeof(tr), s::Statement, c) = give_update!(w, only(s.args), add_to_diagonal!, c)
array_rule!(w::Sweep, ::Union{typeof(dense),typeof(stored_sum)}, s::Statement, c) = give!(w, only(s.args), c)

array_rule!(w::Sweep, ::Union{Type{LowerTriangular},typeof(lower_part)}, s::Statement, c) = give_update!(w, only(s.args), add_lower!, c)
array_rule!(w::Sweep, ::Union{Type{UpperTriangular},typeof(upper_part)}, s::Statement, c) = give_update!(w, only(s.args), add_upper!, c)
array_rule!(w::Sweep, ::typeof(lower_factor), s::Statement, c) = give_update!(w, only(s.args), add_lower!, c)
array_rule!(w::Sweep, ::typeof(upper_factor), s::Statement, c) = give_update!(w, only(s.args), add_upper!, c)
array_rule!(w::Sweep, ::Type{Diagonal}, s::Statement, c) =
    give!(w, below_diagonal(w.b, s), is_number(atom_type(w.b, c)) ? c : write!(w.b, diagonal, c))
below_diagonal(b::Builder, s::Statement) = atom_type(b, only(s.args)) <: AbstractVector ? only(s.args) :
    refuse("`Diagonal` of a ", atom_type(b, only(s.args)))
array_rule!(w::Sweep, ::Union{Type{Symmetric},Type{Hermitian},typeof(from_lower)}, s::Statement, c) =
    give_update!(w, first(s.args), add_folded!, with_bits!(w.b, eltype(w.b.types[s.name]), c), QuoteNode(triangle_of(s)))
# Only `diagonal` reads it, so nothing of `c` lies outside the triangle.
array_rule!(w::Sweep, ::typeof(stored_triangle), s::Statement, c) = give!(w, only(s.args), c)
array_rule!(w::Sweep, ::Union{typeof(checked_symmetric),typeof(checked_positive),typeof(checked_nonzero),typeof(checked_rows)},
        s::Statement, c) =
    give!(w, first(s.args), c)
array_rule!(w::Sweep, ::typeof(stored_factor), s::Statement, c) =
    refuse("`.factors` of a Cholesky factorization outside `diag(…)`")

function array_rule!(w::Sweep, ::typeof(diagonal), s::Statement, c)
    b, A = w.b, only(s.args)
    d = get(b.definitions, A, nothing)
    d isa Statement && is_one_of(d.f, (stored_factor, stored_triangle)) || return give_update!(w, A, add_to_diagonal!, c)
    k = over_entries_of(b, c, s.name)
    k === nothing ? give_update!(w, only(d.args), add_to_diagonal!, c) : give_log_diagonal!(w, only(d.args), k, A)
end
# The number `k` with `c == k ./ d`, where that can be read off, or `nothing`.
function over_entries_of(b::Builder, c, d)
    s = made_by(b, c)
    s === nothing && return nothing
    if s.f === (-) && length(s.args) == 1
        k = over_entries_of(b, only(s.args), d)
        return k === nothing ? nothing : negative!(b, eltype(b.types[d]), k)
    end
    s.f === (/) && s.args[2] === d && is_number(atom_type(b, s.args[1])) ? s.args[1] : nothing
end
# `k * sum(log, diag(X))` for a factor `X` whose entries are in `F`.
function give_log_diagonal!(w::Sweep, X, k, F)
    through = Update(GlobalRef(@__MODULE__, :add_inverse_diagonal!)), Any[k, F]
    give_entry!(w, X, is_factor(w.b, X) ? FactorUpdate(through, (:inverse, k, nothing)) : first(through), last(through))
end
is_factor(b::Builder, X) = (s = get(b.definitions, X, nothing); s isa Statement && is_one_of(s.f, (cholesky, ReactiveKernels.rk_cholesky_lower)))
# The factorization whose lower factor is `L`, or `nothing`.
function factor_below(b::Builder, L)
    atom_type(b, L) <: LowerTriangular || return nothing
    while !is_factor(b, L)
        s = get(b.definitions, L, nothing)
        s isa Statement && is_one_of(s.f, (transpose, adjoint, upper_factor, lower_factor)) || return nothing
        L = only(s.args)
    end
    L
end

function array_rule!(w::Sweep, ::typeof(logdet), s::Statement, c)
    b, A = w.b, only(s.args)
    T = atom_type(b, A)
    if T <: Factored
        give_log_diagonal!(w, A, times!(b, b.types[s.name], c, 2), write!(b, stored_factor, A))
    elseif T <: Triangle
        F = factor_below(b, A)
        F === nothing ? give_update!(w, A, add_inverse_diagonal!, c, A) : give_log_diagonal!(w, F, c, A)
    else
        refuse("`logdet` of a ", T)
    end
end

function array_rule!(w::Sweep, ::typeof(\), s::Statement, c)
    b = w.b
    A, y = s.args
    atom_type(b, A) <: Triangle || refuse("a solve with a ", atom_type(b, A))
    F, k = factor_below(b, A), multiple_of(b, c, s.name)
    if F === nothing || k === nothing || !is_active(b, F)
        y_bar = write!(b, \, write!(b, transpose, A), with_bits!(b, eltype(b.types[s.name]), filled!(b, s.name, c)))
        give!(w, y, y_bar)
        return give_outer!(w, A, -1, y_bar, s.name)
    end
    # Half of `k * sum(abs2, L \ y)`, which is `k * dot(y, x)` with `x = (L * L') \ y`.
    T = eltype(b.types[s.name])
    x = write!(b, \, write!(b, transpose, A), s.name)
    is_active(b, y) && give!(w, y, times!(b, T, x, k))
    minus = negative!(b, T, k)
    upper = last(read_by(b, F)) === :U
    through = upper ? (Update(GlobalRef(@__MODULE__, :add_upper_outer!)), Any[minus, s.name, x]) :
        (Update(GlobalRef(@__MODULE__, :add_lower_outer!)), Any[minus, x, s.name])
    give_entry!(w, F, FactorUpdate(through, (:square, times!(b, T, minus, 0.5), x)), Any[])
end
# The matrix and the triangle of it that a factorization reads.
read_by(b::Builder, F) = b.types[F] <: Factored ? factorized(b, F) : (first(b.definitions[F].args), :L)

function array_rule!(w::Sweep, ::typeof(solve_factored), s::Statement, c)
    b = w.b
    C, y = s.args
    # In `dot(y, C \ y)` the second solve would give the first one's result again.
    k = multiple_of(b, c, y)
    if k === nothing
        y_bar = write!(b, solve_factored, C, with_bits!(b, eltype(b.types[s.name]), filled!(b, s.name, c)))
        give!(w, y, y_bar)
        is_active(b, C) || return
        A, uplo = factorized(b, C)
        return give_update!(w, A, add_symmetric_outer!, QuoteNode(uplo), -1, y_bar, s.name)
    end
    T = eltype(b.types[s.name])
    is_active(b, y) && give!(w, y, times!(b, T, s.name, k))
    is_active(b, C) || return
    A, uplo = factorized(b, C)
    give_update!(w, A, add_symmetric_square!, QuoteNode(uplo), negative!(b, T, k), s.name)
end
# The number `k` with `c == k * y`, where that can be read off, or `nothing`.
function multiple_of(b::Builder, c, y)
    c === y && return 1
    s = made_by(b, c)
    s === nothing && return nothing
    if s.f === (-) && length(s.args) == 1
        k = multiple_of(b, only(s.args), y)
        return k === nothing ? nothing : negative!(b, eltype(b.types[y]), k)
    end
    s.f === (*) && length(s.args) == 2 || return nothing
    for (k, other) in (s.args, reverse(s.args))
        is_number(atom_type(b, k)) && other isa Symbol || continue
        inner = multiple_of(b, other, y)
        inner === nothing || return times!(b, eltype(b.types[y]), k, inner)
    end
    nothing
end

# A factor that is read by its determinant and by quadratic forms alone, as in a
# normal density: what `A` gets from those needs no way back through the factorization.
function hand_back_unfactored!(w::Sweep, s::Statement)
    b = w.b
    is_factor(b, s.name) && !haskey(w.whole, s.name) || return false
    entries = get(w.entries, s.name, nothing)
    entries !== nothing && all(((c, _),) -> c isa FactorUpdate, entries) || return false
    T = eltype(b.types[s.name])
    A, uplo = read_by(b, s.name)
    new, k = start_of_total(b, s.name, nothing), nothing
    for (c, _) in entries
        kind, factor, _ = c.direct
        kind === :inverse && (k = k === nothing ? factor : plus!(b, T, k, factor))
    end
    k === nothing || (new = added(new, Update(GlobalRef(@__MODULE__, :add_inverse!)), Any[s.name, k]))
    for (c, _) in entries
        kind, factor, x = c.direct
        kind === :square || continue
        solved = squares_apart!(w, x)
        new = solved === nothing ? added(new, Update(GlobalRef(@__MODULE__, :add_symmetric_square!)), Any[QuoteNode(uplo), factor, x]) :
            added(new, Update(GlobalRef(@__MODULE__, :add_solved!)), Any[QuoteNode(uplo), factor, solved...])
    end
    give_entry!(w, A, Fresh(new, Matrix{T}), Any[])
    true
end
# For the matrix `x = U \ z` of the rule for `z = L \ y`, where nothing else of the reverse
# reads `x`: `x * x'` if `z` has many columns, as the solves then come after the product,
# and `x` if it has few. With it, which of the two it is. Else `nothing`.
function squares_apart!(w::Sweep, x)
    b = w.b
    U, z = b.definitions[x].args
    w.inside === nothing && b.types[z] <: Matrix && by_row_sums(w, b.definitions[z].args[2]) || return nothing
    many, few = nested(b), nested(b)
    squares, solution = write!(many, squares_solved, U, z), write!(few, \, U, z)
    b.types[squares] === b.types[solution] || return nothing
    name, condition = fresh!(b, :solved), write!(b, many_columns, z)
    b.types[name] = b.types[solution]
    push!(b.steps, Choice([name], condition, Block(many.steps, Any[squares], many.sizes), Block(few.steps, Any[solution], few.sizes)))
    name, condition
end
# Whether the reverse of `y` reads its cotangent by the sums over its rows alone, as for
# `Y .- m`, as far as that is known here: no other use of `y` has handed anything back.
function by_row_sums(w::Sweep, y)
    b = w.b
    is_active(b, y) || return true
    s = get(b.definitions, y, nothing)
    length(get(w.whole, y, ())) < 2 && !haskey(w.entries, y) && s isa Statement && s.dotted && is_one_of(s.f, (+, -)) &&
        all(a -> !is_active(b, a) || b.types[a] <: AbstractVector, s.args)
end
# The sums over the rows of a multiple of `U \ z` are the same multiple of `U \ (those of z)`:
# a solve with one column. These sums and `z`, or `nothing` where `c` is something else.
function solved_row_sums!(b::Builder, T::Type, c)
    s = c in b.own ? nothing : get(b.definitions, c, nothing)
    s isa Statement || return nothing
    if s.f === (\) && atom_type(b, s.args[1]) <: Triangle && atom_type(b, s.args[2]) <: AbstractMatrix
        U, z = s.args
        return write!(b, \, U, write!(b, row_sums, z)), z
    elseif s.f === (-) && length(s.args) == 1
        solved = solved_row_sums!(b, T, only(s.args))
        return solved === nothing ? nothing : (negative!(b, T, first(solved)), last(solved))
    elseif s.f === (*) && s.dotted && length(s.args) == 2
        for (k, x) in (s.args, reverse(s.args))
            is_number(atom_type(b, k)) && x isa Symbol || continue
            solved = solved_row_sums!(b, T, x)
            return solved === nothing ? nothing : (times!(b, T, first(solved), for_columns!(b, T, k, last(solved))), last(solved))
        end
    end
    nothing
end
# The factor `k` of what comes from the columns of `z`: 0 where there are none, also if
# `k` is infinite.
for_columns!(b::Builder, T::Type, k, z) = k isa Number ? k : counted!(b, T, k, write!(b, size, z, 2))
array_rule!(w::Sweep, ::Union{typeof(cholesky),typeof(ReactiveKernels.rk_cholesky_lower)}, s::Statement, c) =
    give_factored!(w, first(read_by(w.b, s.name)), s, c)
function give_factored!(w::Sweep, A, s::Statement, c)
    b = w.b
    # The array to work in. A sum over entries that `total!` has just made is read
    # by nobody else, so it is written here instead of in a step of its own.
    new = haskey(w.entries, s.name) ? pop!(b.steps).expression : start_of_total(b, s.name, c)
    back = Expr(:call, GlobalRef(@__MODULE__, :factor_back!), new, s.name)
    give_entry!(w, A, Fresh(back, Matrix{eltype(b.types[s.name])}), Any[])
end

keep_nothing!(add_outer!, add_lower_outer!, add_upper_outer!, add_symmetric_outer!, add_symmetric_square!, add_squares!, add_entries!)
writes_first!(copy_diagonal!, add_entries!, add_lower!, add_upper!, add_folded!, add_to_diagonal!, add_unit!, add_inverse_diagonal!,
    add_outer!, add_lower_outer!, add_upper_outer!, add_diagonal_outer!, add_symmetric_outer!, add_symmetric_square!, add_squares!,
    add_solved!, add_inverse!, factor_back!)
writes_second!(solve_both_sides!)
