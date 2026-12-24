# Products of matrices as Julia multiplies them: a `Diagonal` scales rows or
# columns, and `A * B * x` runs from the right.

# --- a diagonal matrix ----------------------------------------------------------------

# `Diagonal(v)` is a dense matrix in the module, for the readers that need one
# (`A + Diagonal(v)`, `cholesky`). A product reads its vector: multiplying by the
# dense matrix takes a full matrix product, and its zeros make NaN of an infinite
# entry that Julia never multiplies by zero.
#
# The vector is recorded under the matrix's code with the scope that built it, and a
# name bound to the matrix keeps the record (`_jax_bound_alias!`).
_jax_record_diagonal!(ctx::_JaxContext, code::AbstractString, vector::_PyVal) =
    (ctx.mod.helper_names[(:diagonal, ctx.scope, String(code))] = vector; nothing)
function _jax_recorded_diagonal(ctx::_JaxContext, code::AbstractString)
    for scope in _jax_scope_chain(ctx.scope)
        vector = get(ctx.mod.helper_names, (:diagonal, scope, String(code)), nothing)
        vector === nothing || return vector
    end
    nothing
end
_jax_is_diagonal(v::_PyVal) = v.T isa Type && v.T <: LinearAlgebra.Diagonal &&
    isconcretetype(v.T) && eltype(v.T) <: Real

function _jax_diagonal_matrix(ctx::_JaxContext, v::_PyVal)
    # Host arrays are mutable, so a name there is not one value: read the matrix.
    ctx.host === nothing && (v = _jax_bind!(ctx, :diagonal, v))
    code = "jnp.diag(" * v.code * ")"
    ctx.host === nothing && _jax_record_diagonal!(ctx, code, v)
    _PyVal(code, LinearAlgebra.Diagonal{eltype(v.T),v.T}, false, v.extent, "", isempty(v.extent) ? 0 : 3)
end
# The vector of the diagonal matrix `D`: the recorded one, else its entries.
function _jax_diagonal_vector(ctx::_JaxContext, D::_PyVal)
    vector = _jax_recorded_diagonal(ctx, D.code)
    vector === nothing || return vector
    _jax_bind!(ctx, :diagonal, _PyVal("jnp.diagonal(" * D.code * ")", fieldtype(D.T, :diag), D.static,
                                      D.extent, "", isempty(D.extent) ? 0 : 1))
end

# The product of two arrays of which one is a `Diagonal`, or `nothing` where the
# dense product stands: matrices padded on their own axes, and complex numbers.
function _jax_diagonal_product(ctx::_JaxContext, a::_PyVal, b::_PyVal)
    left, right = _jax_is_diagonal(a), _jax_is_diagonal(b)
    left || right || return nothing
    other = left ? b : a
    _jax_is_array(other.T) && _jax_eltype(other.T) <: Real || return nothing
    row = right && _jax_adjoint_vector(other.T)
    vector = left && other.T <: AbstractVector
    left && right || row || vector || _jax_rank(other.T) == 2 && !_jax_adjoint_vector(other.T) &&
        other.T <: AbstractMatrix && isempty(a.extent) && isempty(b.extent) || return nothing
    d = _jax_diagonal_vector(ctx, left ? a : b)
    if left && right
        e = _jax_diagonal_vector(ctx, b)
        _jax_diagonal_lengths!(ctx, _jax_vector_length(ctx, d), _jax_vector_length(ctx, e))
        return _jax_diagonal_matrix(ctx, _jax_broadcast(ctx, *, [d, e]))
    end
    other = _jax_bind!(ctx, :factor, other)
    if row || vector
        x = _PyVal(other.code, Vector{eltype(other.T)}, other.static, other.extent, other.limit,
                   isempty(other.extent) ? 0 : 1)
        _jax_diagonal_lengths!(ctx, _jax_vector_length(ctx, d), _jax_vector_length(ctx, x))
        v = _jax_broadcast(ctx, *, vector ? [d, x] : [x, d])
        return vector ? v : _jax_call(ctx, adjoint, [v])
    end
    _jax_diagonal_lengths!(ctx, _jax_vector_length(ctx, d),
                           _jax_function_call(ctx, size, [other, _jax_literal(left ? 1 : 2)]))
    left ? _jax_broadcast(ctx, *, [d, other]) :
           _jax_broadcast(ctx, *, [other, _jax_call(ctx, adjoint, [d])])
end
_jax_vector_length(ctx::_JaxContext, v::_PyVal) = _jax_function_call(ctx, size, [v, _jax_literal(1)])
# A product refuses a vector of one entry beside a longer one, a broadcast expands it.
function _jax_diagonal_lengths!(ctx::_JaxContext, n::_PyVal, m::_PyVal)
    n.code == m.code && return nothing
    mark = length(ctx.scope.lines)
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr("matrix multiplication: incompatible dimensions"), DimensionMismatch)])
    _jax_unless_cell_verdict!(ctx, mark, () -> _jax_equal_sizes_proof(ctx, n, m))
    nothing
end

# --- the order of a longer product ----------------------------------------------------

# Julia multiplies three and four factors in the order that saves work
# (LinearAlgebra's `*(A, B, x)` methods), five and more from the left. A product
# with a vector or a row runs from it, a leading or trailing number comes last, and
# matrices alone are paired by their sizes, which the module reads while tracing.
const _JAX_MATRIX_CHAINS = """
def _rk_product_of_three(a, b, c):
    # The cheaper of (a b) c and a (b c), by the sizes alone.
    n, m = a.shape
    k, l = c.shape
    if m * k * l + n * m * l < n * m * k + n * k * l:
        return a @ (b @ c)
    return (a @ b) @ c
"""
const _JAX_MATRIX_CHAIN_OF_FOUR = """
def _rk_product_of_four(a, b, c, d):
    # The cheapest of the five orders, by the sizes alone.
    n, m = a.shape
    k, l = c.shape
    p = d.shape[1]
    ab, bc, cd = n * m * k, m * k * l, k * l * p
    costs = (ab + cd + n * k * p, ab + n * k * l + n * l * p, cd + m * k * p + n * m * p,
             bc + n * m * l + n * l * p, bc + m * l * p + n * m * p)
    order = costs.index(min(costs))
    if order == 0:
        return (a @ b) @ (c @ d)
    if order == 1:
        return ((a @ b) @ c) @ d
    if order == 2:
        return a @ (b @ (c @ d))
    if order == 3:
        return (a @ (b @ c)) @ d
    return a @ ((b @ c) @ d)
"""
function _jax_long_product(ctx::_JaxContext, args::Vector{_PyVal})
    times(parts...) = _jax_call(ctx, *, _PyVal[parts...])
    from_left() = foldl(times, args)
    length(args) in (3, 4) && all(a -> a.T isa Type, args) || return from_left()
    number(a) = a.T <: Number
    vector(a) = a.T <: AbstractVector
    row(a) = _jax_adjoint_vector(a.T)
    matrix(a) = a.T <: AbstractMatrix && !row(a)
    all(a -> number(a) || vector(a) || row(a) || matrix(a), args) || return from_left()
    arrays = [a for a in args if !number(a)]
    count(matrix, args) > 0 && length(arrays) > 1 || return from_left()
    # Two matrices in a row are multiplied first only where nothing narrower is near.
    if number(first(args))
        # `α * B * x` scales the product, the shorter of the two.
        number(args[2]) && return times(times(args[1], args[2]), args[3:end]...)
        return times(first(args), times(args[2:end]...))
    elseif number(last(args))
        number(args[end-1]) && return times(args[1:end-2]..., times(args[end-1], args[end]))
        return times(times(args[1:end-1]...), last(args))
    end
    any(number, args) && return from_left()
    if vector(last(args)) && matrix(args[end-1])
        # `x' * B * y` runs from the row, unless `B` is an adjoint itself.
        length(args) == 3 && row(first(args)) && !(args[2].T <: LinearAlgebra.AdjOrTrans) && return from_left()
        return times(args[1:end-2]..., times(args[end-1], args[end]))
    elseif vector(first(args)) && row(args[2])
        return times(first(args), times(args[2:end]...))
    end
    all(a -> _jax_dense_factor(ctx, a), args) || return from_left()
    name = length(args) == 3 ? _jax_helper!(ctx, "_rk_product_of_three", _JAX_MATRIX_CHAINS) :
        _jax_helper!(ctx, "_rk_product_of_four", _JAX_MATRIX_CHAIN_OF_FOUR)
    _jax_result(*, args, name * "(" * join((a.code for a in args), ", ") * ")")
end
# A matrix whose product with another is NumPy's `@` of the two.
_jax_dense_factor(ctx::_JaxContext, a::_PyVal) = isempty(a.extent) && !_jax_packed_matrix(a) &&
    _jax_eltype(a.T) <: AbstractFloat && a.T <: Union{Matrix,LinearAlgebra.Adjoint{<:Any,<:Matrix},
                                                      LinearAlgebra.Transpose{<:Any,<:Matrix}}
