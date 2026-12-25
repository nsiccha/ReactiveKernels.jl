# Products of matrices as Julia multiplies them: a `Diagonal` scales rows or
# columns, a `Bool` matrix selects them, and `A * B * x` runs from the right.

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

# --- a matrix of flags ----------------------------------------------------------------

# Julia's `false * x` is zero for an infinite or NaN `x` too (`_rk_bool_times`), so a
# `Bool` matrix leaves out the rows or columns it does not select. The product of the
# two as floats is NaN there. A product without a NaN is thus the right one, and only
# another is computed again: the sum of the selected entries alone takes tens of times
# as long as the product.
const _JAX_BOOL_MATMUL_MARKED = """
def _rk_bool_matmul_marked(a, b):
    # Finite numbers are multiplied, the others counted where a true flag meets them.
    flags_first = a.dtype == bool
    x = b if flags_first else a

    def times(x):
        return a @ x if flags_first else x @ b

    def meets(marked):
        return times(marked.astype(x.dtype)) > 0
    up, down, nan = meets(x == jnp.inf), meets(x == -jnp.inf), meets(jnp.isnan(x))
    product = times(jnp.where(jnp.isfinite(x), x, 0))
    product = jnp.where(down, -jnp.inf, jnp.where(up, jnp.inf, product))
    return jnp.where(nan | (up & down), jnp.nan, product)
"""
const _JAX_BOOL_MATMUL = """
def _rk_bool_matmul_lane(a, b):
    # A NaN in the product as floats is wrong where a false flag meets an infinite or NaN
    # number. The smaller of the product and the numbers tells whether that can be.
    product = a @ b
    x = b if a.dtype == bool else a
    suspect = jnp.isnan(product) if product.size < x.size else ~jnp.isfinite(x)
    return jax.lax.cond(_rk_any_active(suspect),
                        lambda: _rk_bool_matmul_marked(a, b), lambda: product)


_rk_bool_matmul_lanes = jax.custom_batching.custom_vmap(_rk_bool_matmul_lane)


@_rk_bool_matmul_lanes.def_vmap
def _rk_bool_matmul_batch(lanes, mapped, a, b):
    # The rows or the columns of all lanes make one product, which takes less copying.
    if all(mapped):
        return jax.vmap(_rk_bool_matmul_lane)(a, b), True
    n, k, m = a.shape[-2], a.shape[-1], b.shape[-1]
    if mapped[0]:
        product = _rk_bool_matmul_lanes(a.reshape(lanes * n, k), b)
        return product.reshape(lanes, n, m), True
    product = _rk_bool_matmul_lanes(a, jnp.moveaxis(b, 0, 1).reshape(k, lanes * m))
    return jnp.moveaxis(product.reshape(n, lanes, m), 1, 0), True


@jax.custom_jvp
def _rk_bool_matmul(a, b):
    # Julia's product of two matrices, one of them Bool: a false flag gives zero for
    # an infinite or NaN number too.
    return _rk_bool_matmul_lanes(a, b)


@_rk_bool_matmul.defjvp
def _rk_bool_matmul_jvp(primals, tangents):
    (a, b), (da, db) = primals, tangents
    if a.dtype == bool:
        slope, selects = a @ db, jnp.any(a, axis=1)[:, None]
    else:
        slope, selects = da @ b, jnp.any(b, axis=0)
    # An entry that sums nothing is constant, also where a root of it is steep.
    return _rk_bool_matmul(a, b), jnp.where(selects, slope, 0)
"""
const _HOST_BOOL_MATMUL = """
def _rk_bool_matmul(a, b):
    # Julia's product of two matrices, one of them Bool: a false flag gives zero for
    # an infinite or NaN number too. Their product as floats has a NaN there.
    with np.errstate(invalid="ignore"):
        product = a @ b
    return _rk_bool_matmul_marked_np(a, b) if np.any(np.isnan(product)) else product
"""
function _jax_bool_matmul!(ctx::_JaxContext, known::Bool)
    if known
        _host_helper!(ctx, "_rk_bool_matmul_marked", _JAX_BOOL_MATMUL_MARKED)
        return _host_helper!(ctx, "_rk_bool_matmul", _HOST_BOOL_MATMUL)
    end
    _jax_helper!(ctx, "_rk_any_active", _JAX_ANY_ACTIVE)
    _jax_helper!(ctx, "_rk_bool_matmul_marked", _JAX_BOOL_MATMUL_MARKED)
    _jax_helper!(ctx, "_rk_bool_matmul", _JAX_BOOL_MATMUL)
end

# How the product of `a` and `b` selects by flags, or `nothing` where it is the product
# of two arrays of numbers: `code(left, right)` prints it, and `product` and `times` are
# Python functions of two factors whose flags may be integers, padded with zeros.
# Julia converts a vector of flags to floats beside a matrix (`X * b`, `b' * X`).
function _jax_selecting_product(ctx::_JaxContext, a::_PyVal, b::_PyVal)
    row, column = _jax_adjoint_vector(a.T), b.T <: AbstractVector
    leading = _jax_is_bool(a) && !row && _jax_maybe_nonfinite(b)
    leading || _jax_is_bool(b) && !column && _jax_maybe_nonfinite(a) || return nothing
    known = _jax_known(ctx, a) && _jax_known(ctx, b)
    code(left, right) = if leading ? column : row
        # One vector: the sum of its entries at the flags of each row or column.
        flags, x = leading ? (left, right) : (_py_atom(right) * ".T", left)
        _jax_bool_dot(ctx, _PyVal(flags, Matrix{Bool}, known), _PyVal(x, Vector{Float64}, known))
    else
        _jax_bool_matmul!(ctx, known) * "(" * left * ", " * right * ")"
    end
    product = "lambda a, b: " * (leading ? code("a != 0", "b") : code("a", "b != 0"))
    flag, x = leading ? ("a != 0", "b") : ("b != 0", "a")
    times() = "lambda a, b: " * _jax_bool_times(ctx, _PyVal(flag, Bool, known), _PyVal(x, Float64, known))
    (; code, product, times)
end
function _jax_matmul_code(ctx::_JaxContext, a::_PyVal, b::_PyVal, left::AbstractString, right::AbstractString)
    selecting = _jax_selecting_product(ctx, a, b)
    selecting === nothing ? _py_infix("@", [left, right]) : selecting.code(left, right)
end
# The arguments that make a helper for packed matrices select by flags.
function _jax_selecting_arguments(ctx::_JaxContext, a::_PyVal, b::_PyVal)
    selecting = _jax_selecting_product(ctx, a, b)
    selecting === nothing ? String[] : ["product=" * selecting.product, "times=" * selecting.times()]
end
# A vector times a row: each entry of the one meets each of the other.
function _jax_outer_code(ctx::_JaxContext, a::_PyVal, b::_PyVal)
    column(v) = _PyVal(_py_atom(v.code) * "[:, None]", v.T, v.static)
    row(v) = _PyVal(_py_atom(v.code) * "[None, :]", v.T, v.static)
    _jax_is_bool(a) && _jax_maybe_nonfinite(b) ? _jax_bool_times(ctx, column(a), row(b)) :
        _jax_is_bool(b) && _jax_maybe_nonfinite(a) ? _jax_bool_times(ctx, row(b), column(a)) :
        "jnp.outer(" * a.code * ", " * b.code * ")"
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
