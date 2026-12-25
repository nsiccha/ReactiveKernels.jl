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
    Transpose,Adjoint,Cholesky}
# Whether Julia's dots look at the numbers in a `T` to choose the type of the result.
keeps_zeros(T::Type) = T <: Union{LinearAlgebra.AbstractTriangular,Diagonal}
# A factorization is no array, and yet a gradient flows through it.
is_followed(T::Type) = T <: Factored

# --- what a generated kernel calls ---------------------------------------------------

# Where `\` finds no buffer of its own. `b` has the entries of the result.
ReactiveKernels.@traceable solve_factored(C, b) = ldiv!(C, copy(b))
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
# `A` with the check that `cholesky(A)` makes of a matrix not marked as symmetric.
checked_symmetric(A) = LinearAlgebra.ishermitian(A) ? A : throw(LinearAlgebra.PosDefException(-1))

# Each of these adds to `out`, an array the calling expression has just made, as
# `add_at!` does.

entry_of(c::Number, places...) = c
entry_of(c::AbstractArray, places...) = c[places...]

# The plain matrix of the size of `x` with `c` at each place.
ReactiveKernels.@traceable all_entries(x, c) = add_all!(zeros(eltype(x), size(x, 1), size(x, 2)), c)
# `Matrix(I, rows, columns)`.
ReactiveKernels.@traceable unit_matrix(rows, columns) = add_to_diagonal!(zeros(Bool, rows, columns), true)
# The structured matrix `x` as a plain one.
ReactiveKernels.@traceable dense(x) = add_all!(zeros(eltype(x), size(x, 1), size(x, 2)), x)
function add_all!(out, c)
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
function add_folded!(out, c, uplo)
    for j in 1:size(out, 2)
        out[j, j] += entry_of(c, j, j)
        for i in 1:j-1
            both = entry_of(c, i, j) + entry_of(c, j, i)
            uplo === :U ? (out[i, j] += both) : (out[j, i] += both)
        end
    end
    out
end
function add_to_diagonal!(out, c)
    for j in 1:min(size(out, 1), size(out, 2))
        out[j, j] += entry_of(c, j)
    end
    out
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

# --- from the author's calls to steps ----------------------------------------------------

"The step for a call that is written in another way than its author wrote it, or `nothing`."
matrix_call!(b::Builder, f, args) = nothing

# These read a triangle as the plain matrix with its entries, which gets a buffer.
matrix_call!(b::Builder, ::typeof(sum), args) = length(args) == 1 && any(a -> is_active(b, a), args) &&
    keeps_zeros(atom_type(b, only(args))) ? write!(b, sum, write!(b, dense, only(args))) : nothing
function matrix_call!(b::Builder, ::Type{<:Matrix}, args)
    T = atom_type(b, args[1])
    length(args) == 3 && T === LinearAlgebra.UniformScaling{Bool} && return write!(b, unit_matrix, args[2], args[3])
    length(args) == 1 && is_structured(T) && !(T <: Cholesky) ? write!(b, dense, args[1]) : nothing
end
matrix_call!(b::Builder, f::Union{typeof(tril),typeof(triu)}, args) =
    length(args) == 1 && atom_type(b, only(args)) <: StridedMatrix && is_active(b, only(args)) ?
    write!(b, dense, call!(b, f === tril ? LowerTriangular : UpperTriangular,
        GlobalRef(LinearAlgebra, f === tril ? :LowerTriangular : :UpperTriangular), args)) : nothing
# A number times a triangle stays a triangle, and one times a diagonal matrix that.
function matrix_call!(b::Builder, ::typeof(*), args)
    length(args) == 2 && any(a -> is_active(b, a), args) || return nothing
    k, X = is_number(atom_type(b, args[1])) ? args : reverse(args)
    is_number(atom_type(b, k)) || return nothing
    for (wrapper, entries) in ((LowerTriangular, dense), (UpperTriangular, dense), (Diagonal, diagonal))
        atom_type(b, X) <: wrapper || continue
        scaled = over_entries!(b, *, k, write!(b, entries, X))
        return call!(b, wrapper, GlobalRef(LinearAlgebra, nameof(wrapper)), Any[scaled])
    end
    nothing
end
function matrix_call!(b::Builder, ::Type{Diagonal}, args)
    length(args) == 1 && atom_type(b, only(args)) <: StridedMatrix || return nothing
    call!(b, Diagonal, GlobalRef(LinearAlgebra, :Diagonal), Any[write!(b, diagonal, only(args))])
end
function matrix_call!(b::Builder, ::typeof(\), args)
    C, y = args
    atom_type(b, C) <: Factored && atom_type(b, y) <: StridedVecOrMat || return nothing
    write!(b, solve_factored, C, with_entries!(b, promote_type(eltype(atom_type(b, C)), eltype(atom_type(b, y))), y))
end
function matrix_call!(b::Builder, ::Union{Type{Symmetric},Type{Hermitian}}, args)
    length(args) == 2 && args[2] == QuoteNode(:L) && atom_type(b, args[1]) <: AbstractMatrix{<:Real} || return nothing
    write!(b, from_lower, args[1])
end
function matrix_call!(b::Builder, ::typeof(cholesky), args)
    # A plain matrix is factored in a buffer once it is marked as symmetric.
    length(args) == 1 && atom_type(b, only(args)) <: StridedMatrix{<:LinearAlgebra.BlasReal} || return nothing
    write!(b, cholesky, call!(b, Symmetric, GlobalRef(LinearAlgebra, :Symmetric), Any[write!(b, checked_symmetric, only(args))]))
end
function matrix_call!(b::Builder, ::typeof(diag), args)
    length(args) == 1 && atom_type(b, only(args)) <: AbstractMatrix || return nothing
    A = only(args)
    # These all have the diagonal of the matrix below them.
    while true
        s = get(b.definitions, A, nothing)
        s isa Statement && !s.dotted || break
        if s.f in (LowerTriangular, UpperTriangular, Symmetric, Hermitian, from_lower, transpose, adjoint) &&
                atom_type(b, first(s.args)) <: AbstractMatrix
            A = first(s.args)
        elseif s.f in (lower_factor, upper_factor)
            A = write!(b, stored_factor, only(s.args))
        else
            break
        end
    end
    atom_type(b, A) <: Triangle{<:Any,<:Matrix} && (A = write!(b, stored_triangle, A))
    atom_type(b, A) <: StridedMatrix ? write!(b, diagonal, A) : nothing
end
function matrix_call!(b::Builder, ::typeof(getproperty), args)
    C, name = args
    atom_type(b, C) <: Factored && is_active(b, C) || return nothing
    name = name.value
    name === :factors && return write!(b, stored_factor, C)
    name in (:L, :U) || refuse("`.", name, "` of a Cholesky factorization")
    upper = last(factorized(b, C)) === :U
    triangle = write!(b, upper ? upper_factor : lower_factor, C)
    upper == (name === :U) ? triangle : write!(b, transpose, triangle)
end

# `y` with entries of the type `T`.
with_entries!(b::Builder, T::Type, y) = eltype(atom_type(b, y)) === T ? y :
    call!(b, T, GlobalRef(parentmodule(T), nameof(T)), Any[y]; dotted = true)

# The matrix that the factorization `C` reads, and the triangle it reads.
function factorized(b::Builder, C)
    s = get(b.definitions, C, nothing)
    s isa Statement && s.f === cholesky && length(s.args) == 1 ||
        refuse("a Cholesky factorization that is not the result of `cholesky(A)`")
    A = only(s.args)
    w = get(b.definitions, A, nothing)
    is_symmetric_view(w) ? (first(w.args), triangle_of(w)) : (A, :U)
end
is_symmetric_view(s) = s isa Statement && s.f in (Symmetric, Hermitian, from_lower)
triangle_of(s::Statement) = s.f === from_lower ? :L : length(s.args) == 1 ? :U : s.args[2] isa QuoteNode ? s.args[2].value :
    refuse("`", nameof(s.f), "` with a triangle that is not written as `:U` or `:L`")

# --- the reverse ------------------------------------------------------------------------------

"A cotangent that `f(out, args...)` adds to the array `out` in place."
struct Update
    f::GlobalRef
end
give_update!(w::Sweep, x, f, args...) =
    give_entry!(w, x, Update(GlobalRef(@__MODULE__, nameof(f))), Any[args...])
updated(new, c::Update, args) = Expr(:call, c.f, new, args...)

# What the cotangents of `x` are added to: an array of zeros, or the sum of those
# that are whole.
function start_of_total(b::Builder, x::Symbol, whole)
    if is_structured(b.types[x])
        zeros_ = Expr(:call, GlobalRef(Base, :zeros), Expr(:call, GlobalRef(Base, :eltype), x),
            Expr(:call, GlobalRef(Base, :size), x, 1), Expr(:call, GlobalRef(Base, :size), x, 2))
        return whole === nothing ? zeros_ : updated(zeros_, Update(GlobalRef(@__MODULE__, :add_all!)), Any[whole])
    end
    whole === nothing ? Expr(:., GlobalRef(Base, :zero), Expr(:tuple, x)) :
        Expr(:., GlobalRef(@__MODULE__, :of_kind), Expr(:tuple, x, whole))
end
total_type(T::Type) = is_structured(T) ? Matrix{eltype(T)} : T

# `s * u * v'` as the cotangent of `x`, handed on to the plain matrix below it.
function give_outer!(w::Sweep, x, s, u, v)
    is_active(w.b, x) || return
    u, v = (is_structured(atom_type(w.b, a)) ? write!(w.b, dense, a) : a for a in (u, v))
    d = get(w.b.definitions, x, nothing)
    if d isa Statement && !d.dotted
        d.f in (transpose, adjoint) && return give_outer!(w, only(d.args), s, v, u)
        d.f in (LowerTriangular, lower_factor) && return give_update!(w, only(d.args), add_lower_outer!, s, u, v)
        d.f in (UpperTriangular, upper_factor) && return give_update!(w, only(d.args), add_upper_outer!, s, u, v)
        is_symmetric_view(d) &&
            return give_update!(w, first(d.args), add_symmetric_outer!, QuoteNode(triangle_of(d)), s, u, v)
        d.f === Diagonal &&
            return give_update!(w, only(d.args), add_diagonal_outer!, s, u, v)
    end
    give_update!(w, x, add_outer!, s, u, v)
end

# `x * y'` with two vectors.
function give_outer_factors!(w::Sweep, s::Statement, c)
    b = w.b
    x, row = s.args
    d = get(b.definitions, row, nothing)
    d isa Statement && d.f in (adjoint, transpose) || refuse("a vector times a ", atom_type(b, row))
    y, C = only(d.args), filled!(b, s.name, c)
    is_active(b, x) && give!(w, x, write!(b, *, C, y))
    is_active(b, y) && give!(w, y, write!(b, transposed_times, C, x))
end
array_rule!(w::Sweep, ::typeof(dense), s::Statement, c) = give!(w, only(s.args), c)

array_rule!(w::Sweep, ::Type{LowerTriangular}, s::Statement, c) = give_update!(w, only(s.args), add_lower!, c)
array_rule!(w::Sweep, ::Type{UpperTriangular}, s::Statement, c) = give_update!(w, only(s.args), add_upper!, c)
array_rule!(w::Sweep, ::typeof(lower_factor), s::Statement, c) = give_update!(w, only(s.args), add_lower!, c)
array_rule!(w::Sweep, ::typeof(upper_factor), s::Statement, c) = give_update!(w, only(s.args), add_upper!, c)
array_rule!(w::Sweep, ::Type{Diagonal}, s::Statement, c) =
    give!(w, only(s.args), is_number(atom_type(w.b, c)) ? c : write!(w.b, diagonal, c))
array_rule!(w::Sweep, ::Union{Type{Symmetric},Type{Hermitian},typeof(from_lower)}, s::Statement, c) =
    give_update!(w, first(s.args), add_folded!, c, QuoteNode(triangle_of(s)))
# Only `diagonal` reads it, so nothing of `c` lies outside the triangle.
array_rule!(w::Sweep, ::typeof(stored_triangle), s::Statement, c) = give!(w, only(s.args), c)
array_rule!(w::Sweep, ::typeof(checked_symmetric), s::Statement, c) = give!(w, only(s.args), c)
array_rule!(w::Sweep, ::typeof(stored_factor), s::Statement, c) =
    refuse("`.factors` of a Cholesky factorization outside `diag(…)`")

function array_rule!(w::Sweep, ::typeof(diagonal), s::Statement, c)
    A = only(s.args)
    d = get(w.b.definitions, A, nothing)
    d isa Statement && d.f === stored_factor && (A = only(d.args))
    give_update!(w, A, add_to_diagonal!, c)
end

function array_rule!(w::Sweep, ::typeof(logdet), s::Statement, c)
    b, A = w.b, only(s.args)
    T = atom_type(b, A)
    if T <: Factored
        give_update!(w, A, add_inverse_diagonal!, times!(b, b.types[s.name], c, 2), write!(b, getproperty, A, QuoteNode(:factors)))
    elseif T <: Triangle
        give_update!(w, A, add_inverse_diagonal!, c, A)
    else
        refuse("`logdet` of a ", T)
    end
end

function array_rule!(w::Sweep, ::typeof(\), s::Statement, c)
    b = w.b
    A, y = s.args
    atom_type(b, A) <: Triangle || refuse("a solve with a ", atom_type(b, A))
    y_bar = write!(b, \, write!(b, transpose, A), filled!(b, s.name, c))
    give!(w, y, y_bar)
    give_outer!(w, A, -1, y_bar, s.name)
end

function array_rule!(w::Sweep, ::typeof(solve_factored), s::Statement, c)
    b = w.b
    C, y = s.args
    # In `dot(y, C \ y)` the second solve would give the first one's result again.
    k = multiple_of(b, c, y)
    y_bar = k === nothing ? write!(b, solve_factored, C, filled!(b, s.name, c)) :
        times!(b, eltype(b.types[s.name]), s.name, k)
    give!(w, y, y_bar)
    is_active(b, C) || return
    A, uplo = factorized(b, C)
    give_update!(w, A, add_symmetric_outer!, QuoteNode(uplo), -1, y_bar, s.name)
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
        other === y && is_number(atom_type(b, k)) && return k
    end
    nothing
end

array_rule!(w::Sweep, ::typeof(cholesky), s::Statement, c) =
    give_factored!(w, first(factorized(w.b, s.name)), s, c)
array_rule!(w::Sweep, ::typeof(ReactiveKernels.rk_cholesky_lower), s::Statement, c) =
    give_factored!(w, first(s.args), s, c)
function give_factored!(w::Sweep, A, s::Statement, c)
    b = w.b
    G = fresh!(b, string(A, "_bar"))
    b.types[G] = Matrix{eltype(b.types[s.name])}
    # The array to work in. A sum over entries that `total!` has just made is read
    # by nobody else, so it is written in this step instead of its own.
    new = haskey(w.entries, s.name) ? pop!(b.steps).expression : start_of_total(b, s.name, c)
    expression = Expr(:call, GlobalRef(@__MODULE__, :factor_back!), new, s.name)
    b.parent[G] = size_name(b, A)
    push!(b.steps, Written(G, expression, true))
    give!(w, A, G)
end
