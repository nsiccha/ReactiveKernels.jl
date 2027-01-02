# Base operations a helper writes in plain Julia (snag `cpp-source-jax-s-3b9a0201`,
# from BayesianRegressionModels' HSGP helpers). Each is translated as Julia
# computes it: the reductions and constructions below as recorded Julia source
# the emitter lowers like any helper, so their loops, checks and element order
# are the ones written here; the scalar operations as the C++ standard
# library's, with Julia's semantics where the two differ.

# `maximum(f, x)` and `minimum(f, x)` (`maximum(x)`: `f` is `identity`) of a
# vector, a matrix or a range: `f` of every entry in order, combined by `max`
# or `min`, which propagate a NaN and order -0.0 below 0.0 as Julia's do. An
# empty collection has no extremum. Julia throws before calling `f`
# (MethodError on Julia 1.10, ArgumentError from 1.11 on), here status 10.
# The exception is that Julia's `maximum(abs, x)` and `maximum(abs2, x)` of no entries
# is `f` of zero (`Base.mapreduce_empty`), which `_cpp_maximum_or_zero` keeps.
const _CPP_EMPTY_REDUCTION =
    "reducing over an empty collection is not allowed; consider supplying `init` to the reducer"
@_record_source function _cpp_maximum_of(f, x)
    n = length(x)
    n > 0 || error(_CPP_EMPTY_REDUCTION)
    m = f(x[1])
    for i in 2:n
        m = max(m, f(x[i]))
    end
    return m
end
@_record_source function _cpp_maximum_or_zero(f, x)
    n = length(x)
    m = f(zero(eltype(x)))
    if n > 0
        m = f(x[1])
        for i in 2:n
            m = max(m, f(x[i]))
        end
    end
    return m
end
@_record_source function _cpp_minimum_of(f, x)
    n = length(x)
    n > 0 || error(_CPP_EMPTY_REDUCTION)
    m = f(x[1])
    for i in 2:n
        m = min(m, f(x[i]))
    end
    return m
end
# `maximum(f, x; init)` and `minimum(f, x; init)`: Julia's `mapfoldl`, which
# starts from `init` and combines `f` of every entry in order, so no entries
# give `init`. `init` arrives converted to the promoted result type, as `max`
# and `min` convert it with the first entry; so is each `f(x[i])`.
@_record_source function _cpp_maximum_init(f, x, init)
    m = init
    for i in 1:length(x)
        m = max(m, oftype(m, f(x[i])))
    end
    return m
end
@_record_source function _cpp_minimum_init(f, x, init)
    m = init
    for i in 1:length(x)
        m = min(m, oftype(m, f(x[i])))
    end
    return m
end
# `sum(f, x; init)` and `prod(f, x; init)`, the same fold. `init` arrives converted to the
# result type, in which every step is then computed.
@_record_source function _cpp_sum_init(f, x, init)
    total = init
    for i in 1:length(x)
        total += f(x[i])
    end
    return total
end
@_record_source function _cpp_prod_init(f, x, init)
    total = init
    for i in 1:length(x)
        total *= f(x[i])
    end
    return total
end
# A `Bool` `init` of a product of floats, which arrives as it is: Julia's `false * Inf` is
# zero and `0.0 * Inf` is NaN. `none` is `init` as a float, the value of no entries.
@_record_source function _cpp_prod_bool_init(f, x, init, none)
    n = length(x)
    total = none
    if n > 0
        total = init * f(x[1])
        for i in 2:n
            total *= f(x[i])
        end
    end
    return total
end
# Of each reduction that `init` starts: the operation Julia folds with, whose result type
# is the reduction's, and the one that computes a step in that type.
const _CPP_FOLDS = Dict{Any,NTuple{2,Any}}(sum => (Base.add_sum, +), prod => (Base.mul_prod, *),
                                           maximum => (max, max), minimum => (min, min))
# `all(f, x)` and `any(f, x)`: `f` of each entry in order until one decides the
# value, as Julia's short circuit; `true` and `false` for no entries. `f` must
# return a Bool, as Julia requires.
@_record_source function _cpp_all_of(f, x)
    n = length(x)
    i = 1
    result = true
    while result && i <= n
        if !f(x[i])
            result = false
        end
        i += 1
    end
    return result
end
@_record_source function _cpp_any_of(f, x)
    n = length(x)
    i = 1
    result = false
    while !result && i <= n
        if f(x[i])
            result = true
        end
        i += 1
    end
    return result
end
# `x in v` of a vector: whether an entry `==` `x`, each entry compared first,
# as Julia's `in` compares (`y == x`), until one is. A NaN is in no vector and
# `0.0` is in `[-0.0]`, as `==` decides.
@_record_source function _cpp_in_vector(x, v)
    n = length(v)
    i = 1
    result = false
    while !result && i <= n
        if v[i] == x
            result = true
        end
        i += 1
    end
    return result
end
# `sum(f, x)` and `prod(f, x)` are the sum and product of `f.(x)`, which Julia
# computes for every entry before it reduces. Over no entries Julia's value is
# `f` of the operation's identity for `identity`, `abs` and `abs2`
# (`Base.mapreduce_empty`), as `sum` and `prod` of no values give it, and an
# error otherwise (the MethodError of an empty `maximum`).
@_record_source _cpp_sum_of(f, x) = sum(f.(x))
@_record_source _cpp_prod_of(f, x) = prod(f.(x))
@_record_source function _cpp_sum_of_nonempty(f, x)
    length(x) > 0 || error(_CPP_EMPTY_REDUCTION)
    return sum(f.(x))
end
@_record_source function _cpp_prod_of_nonempty(f, x)
    length(x) > 0 || error(_CPP_EMPTY_REDUCTION)
    return prod(f.(x))
end
# `collect(x)` of a vector or a range: a fresh vector of its entries.
@_record_source _cpp_collect(x) = [x[i] for i in 1:length(x)]
# `Vector{E}(x)` and `Matrix{E}(A)`: a fresh array of the entries converted to
# `E`, with Julia's InexactError where one has no value there.
@_record_source _cpp_converted_vector(x, E) = [E(x[i]) for i in 1:length(x)]
@_record_source _cpp_converted_matrix(A, E) = [E(A[i, j]) for i in 1:size(A, 1), j in 1:size(A, 2)]
@_record_source _cpp_converted_cube(A, E) = [E(A[i, j, k]) for i in 1:size(A, 1), j in 1:size(A, 2), k in 1:size(A, 3)]
# `Matrix{E}(I, m, n)`: `scale` converted to `E` on the diagonal of zeros.
@_record_source function _cpp_diagonal_filled(E, m, n, scale)
    out = zeros(E, m, n)
    value = E(scale)
    for i in 1:min(m, n)
        out[i, i] = value
    end
    return out
end
# `one(A)` of a matrix: the identity of its size, where it is square.
@_record_source function _cpp_identity_like(A, E)
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch(_NO_IDENTITY_MATRIX))
    out = zeros(E, n, n)
    for i in 1:n
        out[i, i] = one(E)
    end
    return out
end
# `clamp(x, lo, hi)` in Base's order of tests, so a NaN `x` stays NaN and
# bounds out of order give `hi` before `lo`. `T` is the operands' promoted
# type; only the chosen operand is converted, and it receives the cotangent.
@_record_source _cpp_clamped(x, lo, hi, T) = x > hi ? T(hi) : (x < lo ? T(lo) : T(x))
# `reduce(vcat, rows)` of vectors of numbers: their entries, one vector after
# another, in one fresh vector. `E` is the rows' element type. Julia's reduction
# has no value over no rows.
@_record_source function _cpp_concatenated(rows, E)
    length(rows) > 0 || error(_CPP_EMPTY_REDUCTION)
    n = 0
    for i in 1:length(rows)
        n += length(rows[i])
    end
    out = zeros(E, n)
    k = 0
    for i in 1:length(rows)
        for j in 1:length(rows[i])
            k += 1
            out[k] = rows[i][j]
        end
    end
    return out
end
# `repeat(x, m)` of a vector or a range: `m` copies of its entries, one after
# another, in a fresh vector; a negative count is Julia's ArgumentError.
@_record_source function _cpp_repeat(x, m)
    m >= 0 || throw(ArgumentError("no outer repetition count may be negative; got ($m,)"))
    n = length(x)
    return [x[(k - 1) % n + 1] for k in 1:(n * m)]
end
# `repeat(x; inner = k, outer = m)` of a vector or a range: each entry `k` times
# in a row, and that sequence `m` times, in a fresh vector of `length(x) * k * m`
# entries. A count left out is 1; a negative one is Julia's ArgumentError, the
# inner count's first.
@_record_source function _cpp_repeat_counts(x, k, m)
    k >= 0 || throw(ArgumentError("no inner repetition count may be negative; got $k"))
    m >= 0 || throw(ArgumentError("no outer repetition count may be negative; got $m"))
    n = length(x)
    return [x[div(j - 1, k) % n + 1] for j in 1:(n * k * m)]
end
# `map(f, x)` of one array or range: `f` of each entry in order, in a fresh
# array of `x`'s shape (a vector for a range), whose element type is `f`'s
# result's, as Julia's `map` of one collection gives it.
@_record_source _cpp_mapped(f, x) = [f(v) for v in x]
# Statistics' `median(x)` and `quantile(x, p; alpha, beta)` of a vector or a matrix
# of numbers (`ReactiveKernelsStatisticsExt`): the recorded sources of
# `../../ReactiveKernels/src/order_statistics.jl`.
function _cpp_ordered_values(ctx, f, x)
    x = _cpp_value(ctx, x isa _CppBroadcast ? _cpp_materialize(ctx, x) : x)
    x.T <: AbstractMatrix && _stored_array(x.T) && (x = _cpp_value(ctx, _cpp_call(ctx, vec, Any[x])))
    E = x.T <: AbstractArray ? eltype(x.T) : nothing
    _cpp_is_vector(x) && !(x.T <: AbstractRange) && E in _CPP_SCALAR_TYPES && E !== Bool ||
        _cpp_error(ctx, "`", f, "` of a ", x.T, " is not translated yet; of a vector or a matrix of numbers it is")
    x, E
end
function _cpp_median(ctx, x)
    x, E = _cpp_ordered_values(ctx, "median", x)
    E <: AbstractFloat ? _cpp_call(ctx, _median_of_floats, Any[x, E]) : _cpp_call(ctx, _median_of_integers, Any[x])
end
function _cpp_quantile(ctx, x, p)
    x, E = _cpp_ordered_values(ctx, "quantile", x)
    p isa _CppBroadcast && (p = _cpp_materialize(ctx, p))
    Q = only(_cpp_argtypes(Any[p]))
    several = Q <: AbstractVector
    P, near = _quantile_types(E, several ? eltype(Q) : Q)
    one = _cpp_literal(ctx, 1.0)
    _cpp_call(ctx, several ? _quantiles_of : _quantile_of, Any[x, p, one, one, P, _cpp_literal(ctx, near)])
end
# `repeat(x; inner, outer)` with integer counts (`_cpp_repeat_counts`).
function _cpp_repeat_keywords(ctx, args, kw)
    length(args) == 1 && all(k -> first(k) in (:inner, :outer), kw) && allunique(first.(kw)) || return nothing
    x = only(args)
    x = _cpp_value(ctx, x isa _CppBroadcast ? _cpp_materialize(ctx, x) : x)
    counted(name) = (i = findfirst(k -> first(k) === name, kw);
                   i === nothing ? _cpp_literal(ctx, Int64(1)) : _cpp_value(ctx, last(kw[i])))
    k, m = counted(:inner), counted(:outer)
    x.T <: AbstractVector && k.T <: Integer && m.T <: Integer && k.T !== Bool && m.T !== Bool ||
        _cpp_error(ctx, "`repeat` of a ", x.T, " with inner and outer counts of types ", k.T, " and ", m.T,
                   " is not translated yet; of a vector or a unit range with integer counts it is")
    _cpp_call(ctx, _cpp_repeat_counts, Any[x, k, m])
end
# `first(v, n)` and `last(v, n)` of a vector: its first or last
# `min(n, length(v))` entries in a fresh vector, the slices Base's definitions
# take (`v[range(begin; length = m)]`, `v[range(; stop = lastindex(v),
# length = m)]`); a negative count is Julia's ArgumentError. A ragged row
# counts its own length.
const _CPP_NEGATIVE_COUNT = "Number of elements must be nonnegative"
@_record_source function _cpp_leading(v, n)
    n >= 0 || throw(ArgumentError(_CPP_NEGATIVE_COUNT))
    return v[1:min(n, length(v))]
end
@_record_source function _cpp_trailing(v, n)
    n >= 0 || throw(ArgumentError(_CPP_NEGATIVE_COUNT))
    k = length(v)
    return v[(k - min(n, k) + 1):k]
end
# `sum(A; dims = d)` and `prod(A; dims = d)` of a matrix: a matrix with one row
# (`d == 1`) or one column (`d == 2`), each entry its column's or row's
# entries combined in index order from the operation's identity, as Julia's
# reduction over a dimension computes it. `R` is Julia's result element type.
@_record_source function _cpp_sum_columns(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = zeros(R, 1, cols)
    for j in 1:cols
        s = zero(R)
        for i in 1:rows
            s += A[i, j]
        end
        out[1, j] = s
    end
    return out
end
@_record_source function _cpp_sum_rows(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = zeros(R, rows, 1)
    for j in 1:cols
        for i in 1:rows
            out[i, 1] = out[i, 1] + A[i, j]
        end
    end
    return out
end
# The same loops for `sum(abs2, A; dims = d)`, which square each entry they read.
@_record_source function _cpp_square_columns(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = zeros(R, 1, cols)
    for j in 1:cols
        s = zero(R)
        for i in 1:rows
            s += abs2(A[i, j])
        end
        out[1, j] = s
    end
    return out
end
@_record_source function _cpp_square_rows(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = zeros(R, rows, 1)
    for j in 1:cols
        for i in 1:rows
            out[i, 1] = out[i, 1] + abs2(A[i, j])
        end
    end
    return out
end
@_record_source function _cpp_prod_columns(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = ones(R, 1, cols)
    for j in 1:cols
        s = one(R)
        for i in 1:rows
            s *= A[i, j]
        end
        out[1, j] = s
    end
    return out
end
@_record_source function _cpp_prod_rows(A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    out = ones(R, rows, 1)
    for j in 1:cols
        for i in 1:rows
            out[i, 1] = out[i, 1] * A[i, j]
        end
    end
    return out
end
# `maximum(f, A; dims = d)` and `minimum`'s of a matrix (`f` is `identity`
# without one): the same shapes, each entry `f` of its column's or row's
# entries in index order, combined from the first one's by `op`, `max` or
# `min`, which propagate a NaN and order -0.0 below 0.0. A reduced dimension
# without entries has no extremum, whatever the other one holds: Julia's
# ArgumentError. A kept dimension without entries gives an empty matrix. `R` is
# the type of `f`'s values.
@_record_source function _cpp_extremum_columns(op, f, A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    rows > 0 || throw(ArgumentError(_CPP_EMPTY_REDUCTION))
    out = zeros(R, 1, cols)
    for j in 1:cols
        m = f(A[1, j])
        for i in 2:rows
            m = op(m, f(A[i, j]))
        end
        out[1, j] = m
    end
    return out
end
@_record_source function _cpp_extremum_rows(op, f, A, R)
    rows = size(A, 1)
    cols = size(A, 2)
    cols > 0 || throw(ArgumentError(_CPP_EMPTY_REDUCTION))
    out = zeros(R, rows, 1)
    for i in 1:rows
        out[i, 1] = f(A[i, 1])
    end
    for j in 2:cols
        for i in 1:rows
            out[i, 1] = op(out[i, 1], f(A[i, j]))
        end
    end
    return out
end
# The same from `init`, which no entries give: `maximum(f, A; dims, init)` and
# `minimum`'s, and `maximum` of `abs` or `abs2`, which Julia starts from zero.
# `init` has the result's type, to which `op` converts each value of `f`.
@_record_source function _cpp_extremum_columns_init(op, f, A, init)
    rows = size(A, 1)
    cols = size(A, 2)
    out = fill(init, 1, cols)
    for j in 1:cols
        m = init
        for i in 1:rows
            m = op(m, oftype(m, f(A[i, j])))
        end
        out[1, j] = m
    end
    return out
end
@_record_source function _cpp_extremum_rows_init(op, f, A, init)
    rows = size(A, 1)
    cols = size(A, 2)
    out = fill(init, rows, 1)
    for j in 1:cols
        for i in 1:rows
            out[i, 1] = op(out[i, 1], oftype(init, f(A[i, j])))
        end
    end
    return out
end

# The translation of one of these Base calls, or `nothing` for any other.
function _cpp_base_call(ctx, f, args)
    number = _cpp_number_call(ctx, f, args)
    number === nothing || return number
    f in (get, checkbounds) && return _cpp_total_read(ctx, f, args)
    if f === repr && length(args) == 1 && only(args) isa _CppValue
        return _cpp_repr(ctx, only(args))
    end
    # `!p` of a function known while translating is Julia's `(!) ∘ p`, a
    # function known too (`all(!isinf, x)`); a composed function calls its
    # inner function, then its outer one.
    f === (!) && length(args) == 1 && args[1] isa Function && return !args[1]
    f isa ComposedFunction && return _cpp_call(ctx, f.outer, Any[_cpp_call(ctx, f.inner, args)])
    if f in (sum, prod)
        folded = _cpp_tuple_reduction(ctx, f, args, Pair{Symbol,Any}[])
        folded === nothing || return folded
    end
    f === sizehint! && length(args) == 2 && return _cpp_sizehint(ctx, args...)
    if f in (argmin, argmax, findmin, findmax)
        found = _cpp_extreme(ctx, f, args)
        found === nothing || return found
    end
    f isa Type && f <: CartesianIndex && !isempty(args) && return _cpp_position_of(ctx, args)
    if f === only && length(args) == 1
        x = _cpp_value(ctx, only(args))
        x.T <: AbstractArray || return nothing
        return _cpp_call(ctx, _only_indexed, Any[x])
    elseif f in (maximum, minimum) && length(args) in (1, 2)
        g, x = length(args) == 1 ? (identity, args[1]) : (args[1], args[2])
        _cpp_reduced_collection(ctx, f, x) || return nothing
        helper = f === minimum ? _cpp_minimum_of : g in (abs, abs2) ? _cpp_maximum_or_zero : _cpp_maximum_of
        return _cpp_call(ctx, helper, Any[g, x])
    elseif f in (all, any, sum, prod) && length(args) == 2
        _cpp_reduced_collection(ctx, f, args[2]; text = true) || return nothing
        args[1] isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
        total = args[1] in (identity, abs, abs2)
        helper = f === all ? _cpp_all_of : f === any ? _cpp_any_of :
                 f === sum ? (total ? _cpp_sum_of : _cpp_sum_of_nonempty) :
                             (total ? _cpp_prod_of : _cpp_prod_of_nonempty)
        return _cpp_call(ctx, helper, Any[args[1], args[2]])
    elseif f === fieldnames && length(args) == 1 && args[1] isa DataType && isconcretetype(args[1])
        # A type's field names are known while translating: a tuple of
        # Symbols, as `Tuple(f(q) for q in fieldnames(T))` iterates them.
        return fieldnames(args[1])
    elseif f === map && length(args) == 2 && _cpp_indexed(args[2])
        args[1] isa _CppValue && _cpp_error(ctx, "`map` of a runtime callable is not translated yet")
        x = args[2] isa _CppBroadcast ? _cpp_materialize(ctx, args[2]) : args[2]
        return _cpp_call(ctx, _cpp_mapped, Any[args[1], x])
    elseif f in (getfield, getproperty) && length(args) == 2 && args[1] isa _CppValue &&
           args[1].T <: Union{Tuple,NamedTuple}
        # A field named while translating, `getfield(r, :a)` (also broadcast,
        # `getfield.(rows, :a)`) or `getfield(t, 2)`, is the record's field.
        field = args[2] isa _CppValue ? args[2].literal : args[2]
        field isa Symbol || field isa Integer && f === getfield || _cpp_error(ctx,
            "`", f, "` of a `", args[1].T, "` with a field not known while translating is not translated")
        return _cpp_record_field(ctx, args[1], field)
    elseif (f === in || f === ∉) && length(args) == 2 && args[2] isa _CppValue
        needle, collection = args
        if _cpp_searched_vector(collection.T)
            found = _cpp_call(ctx, _cpp_in_vector, args)
        elseif needle isa _CppValue && needle.T === Char && collection.T <: Tuple{Vararg{Char}}
            found = _cpp_in_char_tuple(ctx, needle, collection)
        else
            return nothing
        end
        return f === in ? found : _cpp_call(ctx, !, Any[found])
    elseif f === collect && length(args) == 1
        x = _cpp_value(ctx, only(args))
        x.T <: AbstractVector || _cpp_error(ctx, "`collect` of a ", x.T,
            " is not translated yet; of a vector or a unit range it is")
        return _cpp_call(ctx, _cpp_collect, Any[x])
    elseif (length(args) == 1 && (f in (sort, unique, issorted) || _cpp_default_levels(f, only(args)))) ||
           (f in (searchsortedfirst, searchsortedlast) && length(args) == 2)
        return _cpp_vector_order(ctx, f, args)
    elseif f in (sort!, sortperm) && length(args) == 1
        return _cpp_order_call(ctx, f, args, Pair{Symbol,Any}[])
    elseif f === clamp && length(args) == 3
        x, lo, hi = _cpp_value.(Ref(ctx), args)
        all(v -> v.T in _CPP_SCALAR_TYPES, (x, lo, hi)) || _cpp_error(ctx, "`clamp` of a ", x.T, " between a ", lo.T,
            " and a ", hi.T, " is not translated yet; of numbers it is")
        return _cpp_call(ctx, _cpp_clamped, Any[x, lo, hi, promote_type(x.T, lo.T, hi.T)])
    elseif f === reduce && length(args) == 2 && args[1] in (vcat, _native_vcat) && _cpp_indexed(args[2])
        rows = _cpp_value(ctx, args[2])
        rows.T <: AbstractVector && eltype(rows.T) <: AbstractVector && _cpp_passed_element(eltype(eltype(rows.T))) ||
            _cpp_error(ctx, "`reduce(vcat, x)` of a ", rows.T, " is not translated yet; of a vector of vectors of ",
                       _CPP_PASSED_ELEMENTS, " it is")
        eltype(eltype(rows.T)) in _CPP_SCALAR_TYPES || return _cpp_joined(ctx, rows)
        return _cpp_call(ctx, _cpp_concatenated, Any[rows, eltype(eltype(rows.T))])
    elseif f in (first, last) && length(args) == 1 && _cpp_indexed(args[1])
        return _cpp_end_entry(ctx, f, _cpp_value(ctx, args[1]))
    elseif f === step && length(args) == 1 && args[1] isa _CppValue && args[1].T === _CppStepRange
        return _cpp_step_range_field(ctx, args[1], "step")
    elseif f in (first, last) && length(args) == 2 && _cpp_indexed(args[1])
        return _cpp_end_entries(ctx, f, _cpp_value.(Ref(ctx), args)...)
    elseif f === push!
        _cpp_error(ctx, _CPP_PUSH_TARGET)
    elseif f isa Type && f <: Array && length(args) == 1 && _cpp_indexed(args[1])
        return _cpp_array_copy(ctx, f, _cpp_value(ctx, args[1]))
    elseif f === repeat && length(args) == 2
        x, m = _cpp_value.(Ref(ctx), args)
        x.T <: AbstractVector && m.T <: Integer || _cpp_error(ctx, "`repeat` of a ", x.T, " and a ", m.T,
            " is not translated yet; `repeat(x, m)` of a vector or a unit range and an integer count is")
        return _cpp_call(ctx, _cpp_repeat, Any[x, m])
    elseif f === eps
        return _cpp_eps(ctx, args)
    elseif f === floatmin && length(args) == 1
        # The least normal float of the operand's type, as `floatmax` is its greatest.
        T = args[1] isa Type ? args[1] : _cpp_value(ctx, args[1]).T
        T in (Float32, Float64) || _cpp_error(ctx, "floatmin of ", T, " is not translated yet")
        return _cpp_literal(ctx, floatmin(T))
    elseif f === sign && length(args) == 1
        x = _cpp_value(ctx, only(args))
        x.T in _CPP_SCALAR_TYPES || _cpp_error(ctx, "sign of a ", x.T, " is not translated yet")
        x.T === Bool && return x
        T = _cpp_type(x.T)
        x.T <: Unsigned && return _CppValue("static_cast<$T>(($(x.code)) != 0)", x.T)
        # Evaluate the operand once. As in Base, return the operand itself
        # for either signed zero and for NaN.
        return _CppValue("[]($T a) { return a < 0 ? $T(-1) : a > 0 ? $T(1) : a; }($(x.code))", x.T)
    elseif f === signbit && length(args) == 1
        x = _cpp_value(ctx, only(args))
        x.T <: AbstractFloat && x.T in _CPP_SCALAR_TYPES && return _CppValue("std::signbit($(x.code))", Bool)
        x.T <: Signed && x.T in _CPP_SCALAR_TYPES && return _CppValue("($(x.code) < 0)", Bool)
        x.T <: Union{Unsigned,Bool} && x.T in _CPP_SCALAR_TYPES && return _cpp_static_value(ctx, x, false)
        _cpp_error(ctx, "signbit of a ", x.T, " is not translated yet")
    elseif f === abs2 && length(args) == 1 && args[1] isa _CppValue && args[1].T in _CPP_SCALAR_TYPES
        # Julia's `abs2` of a real number is `x * x`, with `*`'s promotion and wrapping.
        x = only(args)
        if !_cpp_is_local_name(ctx, x.code) && x.literal === nothing
            name = _cpp_name!(ctx, :abs2_operand)
            _cpp_line!(ctx, "const auto $name = $(x.code);")
            x = _CppValue(name, x.T)
        end
        return _cpp_call(ctx, *, Any[x, x])
    elseif f === copysign && length(args) == 2
        return _cpp_copysign(ctx, _cpp_value.(Ref(ctx), args)...)
    elseif f === hypot && length(args) == 2
        return _cpp_hypot(ctx, _cpp_value.(Ref(ctx), args)...)
    elseif f === muladd && length(args) == 3
        return _cpp_muladd(ctx, _cpp_value.(Ref(ctx), args)...)
    elseif f === promote && !isempty(args)
        return _cpp_promote(ctx, _cpp_value.(Ref(ctx), args))
    elseif f === evalpoly && length(args) == 2
        return _cpp_evalpoly(ctx, _cpp_value.(Ref(ctx), args)...)
    elseif f === isequal && length(args) == 2
        return _cpp_isequal(ctx, args...)
    elseif f === isless && length(args) == 2
        return _cpp_isless(ctx, args...)
    elseif (f === (===) || f === (!==)) && length(args) == 2
        same = _cpp_egal(ctx, args...)
        f === (===) && return same
        decided = _cpp_static_condition(same)
        return decided === nothing ? _CppValue("(!" * same.code * ")", Bool) : _cpp_static_bool(!decided)
    elseif f isa Type && f <: Array && !isempty(args) && args[1] isa UndefInitializer
        return _cpp_undef_array(ctx, f, args[2:end])
    elseif f isa Type && f <: Array && !isempty(args) && args[1] isa LinearAlgebra.UniformScaling
        return _cpp_scaled_identity(ctx, f, args[1], args[2:end])
    elseif f === similar && !isempty(args) && _cpp_indexed(args[1])
        return _cpp_similar(ctx, args)
    end
    nothing
end

# A number is a collection of one entry, itself (Base's `number.jl`): its
# `length` and its first and last index are 1, its `size` and `axes` are `()`
# with extent 1 along every dimension, and `first(x)`, `last(x)`, `copy(x)` and
# `x[1]` are `x`. Its type decides all of them, so no runtime function takes a
# number as an array, and a program reading `length(x[i])` is the same Julia
# source whether `x[i]` is a number or a vector. `nothing` for any other call.
const _CPP_NUMBER_READS = (length, firstindex, lastindex, isempty, eachindex, size, axes, first, last, copy, getindex)
function _cpp_number_call(ctx, f, args)
    f in _CPP_NUMBER_READS && !isempty(args) || return nothing
    x = first(args)
    x isa Number && (x = _cpp_value(ctx, x))
    _cpp_is_number(x) && !_cpp_is_bottom(x) || return nothing
    f === getindex && return _cpp_number_at(ctx, x, args[2:end])
    one_entry = _cpp_literal(ctx, Int64(1))
    if length(args) == 1
        f in (first, last, copy) && return x
        _cpp_evaluated!(ctx, x)
        f in (size, axes) && return _cpp_tuple(_CppValue[])
        f === isempty && return _cpp_static_bool(false)
        return f === eachindex ? _CppValue("rk_cpp::range{1, 1}", UnitRange{Int64}) : one_entry
    elseif length(args) == 2 && f in (size, axes, firstindex, lastindex)
        # Every dimension has extent 1; one below 1 is Julia's BoundsError.
        _cpp_evaluated!(ctx, x)
        dimension = _cpp_name!(ctx, :dimension)
        _cpp_line!(ctx, "const int64_t $dimension = $(_cpp_index(ctx, args[2]));")
        _cpp_guard!(ctx, "$dimension < 1", 3, "std::out_of_range(\"RK scalar dimension\")")
        return f === axes ? _CppValue("rk_cpp::range{1, 1}", UnitRange{Int64}) : one_entry
    end
    nothing
end

# `x[i...]` of a number, whose indices are evaluated (with their statements
# `lines`): `x` where each is 1, and otherwise Julia's BoundsError. `x` is
# evaluated before its indices, as Julia evaluates it.
function _cpp_number_at(ctx, x, indices; lines = String[])
    checked = filter(index -> !(index isa _CppValue && index.literal === Int64(1)), indices)
    if isempty(checked)
        append!(ctx.lines, lines)
        return x
    end
    if !_cpp_is_local_name(ctx, x.code)
        held = _cpp_name!(ctx, :number)
        _cpp_line!(ctx, "const auto $held = $(x.code);")
        x = _CppValue(held, x.T, x.owned, x.literal)
    end
    append!(ctx.lines, lines)
    positions = map(checked) do index
        _cpp_is_optional_index(index) && (index = _cpp_present_index(ctx, index))
        position = _cpp_name!(ctx, :number_index)
        _cpp_line!(ctx, "const auto $position = $(_cpp_index(ctx, index));")
        position
    end
    _cpp_guard!(ctx, join(("$position != 1" for position in positions), " || "), 3,
                "std::out_of_range(\"RK number index\")")
    x
end
# A number as the tuple of its one entry, for a translation that reads a
# collection entry by entry (a loop, `sum`, `prod`); any other value as it is.
_cpp_number_entries(x) = _cpp_is_number(x) && !_cpp_is_bottom(x) ? _cpp_tuple(_CppValue[x]) : x
# The same read as source spells it, where `begin` and `end` are 1.
function _cpp_number_ref(ctx, x, indices)
    child = _cpp_subcontext(ctx)
    child.locals[:begin] = child.locals[:end] = _cpp_literal(ctx, Int64(1))
    values = Any[_cpp_expr(child, index) for index in indices]
    _cpp_number_at(ctx, x, values; lines = child.lines)
end

# `first(x)` and `last(x)` of an array: its first or last entry, in
# column-major order, whose read is out of bounds (status 3) where the array is
# empty. A unit range holds its ends, so an empty one has both, as in Julia:
# `last(3:1)` is 2.
function _cpp_end_entry(ctx, f, x)
    x.T === _CppStepRange && return _cpp_step_range_field(ctx, x, f === first ? "first" : "last")
    if x.T <: AbstractUnitRange
        r = _cpp_name!(ctx, :range_operand)
        _cpp_line!(ctx, "const rk_cpp::range $r = $(x.code);")
        code = f === first ? "$r.first" : "($r.last < $r.first ? rk_cpp::subtract<int64_t>($r.first, 1) : $r.last)"
        E = eltype(x.T)
        return _CppValue(E === Int64 ? code : "static_cast<$(_cpp_type(E))>($code)", E)
    end
    x = _cpp_matrix_operand!(ctx, x)
    index = f === first ? _cpp_literal(ctx, Int64(1)) : _CppValue("rk_cpp::length($(x.code))", Int64)
    _cpp_call(ctx, getindex, Any[x, index])
end

# `first(v, n)` and `last(v, n)` of a numerical vector (`_cpp_leading`,
# `_cpp_trailing`). A range would keep its type in Julia, and a matrix gives
# its leading entries in column-major order; neither is translated yet.
function _cpp_end_entries(ctx, f, v, n)
    v.T <: AbstractVector && !(v.T <: AbstractRange) && eltype(v.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "`", f, "(v, n)` of a ", v.T, " is not translated yet; of a numerical vector it is")
    n.T isa Type && n.T <: Integer || _cpp_error(ctx, "`", f, "(v, n)` with a count of type ", n.T,
        " has no method in Julia; the count is an integer")
    _cpp_call(ctx, f === first ? _cpp_leading : _cpp_trailing, Any[v, n])
end

# `Vector(x)`, `Matrix(A)` and `Array(x)`, or with an element type
# `Vector{E}(x)`: a fresh array of `x`'s entries, as Julia's constructors give
# it, where the type names an array of `x`'s dimensions.
function _cpp_array_copy(ctx, A, x)
    (x.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(x.T)) && eltype(x.T) in _CPP_SCALAR_TYPES || _cpp_error(ctx,
        "`", A, "` of a ", x.T, " is not translated yet; of a numerical vector, matrix or unit range it is")
    N = ndims(x.T)
    Array{eltype(x.T),N} <: A &&
        return _cpp_call(ctx, _cpp_lazy_range(x.T) ? _cpp_collect : copy, Any[x])
    E = eltype(A)
    E in _CPP_SCALAR_TYPES && Array{E,N} <: A || _cpp_error(ctx, "`", A, "` of a ", x.T, " is not translated; ",
        "an array type of the operand's dimensions, with a numerical element type or none, is")
    _cpp_call(ctx, (_cpp_converted_vector, _cpp_converted_matrix, _cpp_converted_cube)[N], Any[x, E])
end

# `get(A, i, default)`, `get(f, A, i)` and `checkbounds(Bool, A, i...)` of an
# array (`_entry_or`, `_index_within`), or `nothing` for any other call. The
# index of `get` is one integer, or a tuple of one integer per axis.
function _cpp_total_read(ctx, f, args)
    if f === checkbounds
        length(args) >= 3 && args[1] === Bool && _cpp_indexed(args[2]) || return nothing
        A = _cpp_value(ctx, args[2])
        return _cpp_call(ctx, _index_within, Any[A; _cpp_entry_indices(ctx, f, A, args[3:end])])
    end
    length(args) == 3 || return nothing
    computed = _cpp_is_function(args[1])
    A, index, default = computed ? (args[2], args[3], args[1]) : args
    _cpp_indexed(A) || return nothing
    A = _cpp_value(ctx, A)
    if index isa _CppValue && index.T <: Tuple
        index = Any[_cpp_call(ctx, getindex, Any[index, _cpp_literal(ctx, k)]) for k in 1:fieldcount(index.T)]
    else
        index = Any[index]
    end
    indices = _cpp_entry_indices(ctx, f, A, index)
    computed && return _cpp_call(ctx, _entry_or_call, Any[A; default; indices])
    default = _cpp_value(ctx, default)
    E = eltype(A.T)
    E in _CPP_SCALAR_TYPES && default.T in _CPP_SCALAR_TYPES && E !== default.T &&
        _cpp_error(ctx, "`get` of a `", A.T, "` with a default of type `", default.T, "` has a result of two types, ",
                   "which no C++ value holds; give the entries and the default one type")
    _cpp_call(ctx, _entry_or, Any[A; default; indices])
end
_cpp_indexed(A) = A isa _CppBroadcast || A isa _CppValue && A.T <: AbstractArray
function _cpp_entry_indices(ctx, f, A, indices)
    types = Any[i isa _CppValue ? i.T : _cpp_operand_type(i) for i in indices]
    (length(indices) == 1 || length(indices) == ndims(A.T)) &&
        all(T -> T isa Type && T <: Integer && T !== Bool, types) && return indices
    _cpp_error(ctx, "`", f, "` of a `", A.T, "` with ", length(indices) == 1 ? "an index" : "indices", " of type ",
               join(("`$T`" for T in types), ", "), " is not translated; one integer or one per axis is")
end

# Julia's isless puts NaNs last and negative zero before positive zero.
# Keep the ordinary comparison translation for exact integer/float and
# signed/unsigned comparisons. Both operands here are lambda parameters.
function _cpp_order_less(ctx, A, B)
    A <: Tuple && B <: Tuple && return _cpp_tuple_order_less(ctx, A, B)
    a, b = _CppValue("a", A), _CppValue("b", B)
    less = _cpp_call(ctx, <, Any[a, b]).code
    if A <: AbstractFloat || B <: AbstractFloat
        less = "!std::isnan(a) && (std::isnan(b) || (std::signbit(a) && !std::signbit(b)) || $less)"
    end
    "[]($(_cpp_backend_type(ctx, A)) a, $(_cpp_backend_type(ctx, B)) b) RK_CPP_INLINE_LAMBDA { return $less; }"
end

function _cpp_order_runtime!(ctx)
    get!(ctx.helpers.cache, :vector_order_runtime) do
        push!(ctx.helpers.definitions, _cpp_vector_order_runtime())
        true
    end
end

_cpp_orderable(x) = _cpp_is_vector(x) && !(x.T <: AbstractRange) && _cpp_order_element(eltype(x.T))

function _cpp_vector_order(ctx, f, args)
    x = first(args)
    _cpp_orderable(x) || return nothing
    T = eltype(x.T)
    _cpp_order_runtime!(ctx)
    if f in (searchsortedfirst, searchsortedlast)
        key = _cpp_value(ctx, args[2])
        (T === String ? key.T === String : T <: Tuple ? key.T <: Tuple && _cpp_order_element(key.T) :
            key.T in _CPP_SCALAR_TYPES) || return nothing
        f === searchsortedlast && return _cpp_search_last(ctx, x, key)
        less = _cpp_order_less(ctx, T, key.T)
        return _CppValue("rk_cpp::search_first($(x.code), $(key.code), $less)", Int64)
    end
    # Julia's `issorted(x)`: no entry before the one ahead of it in `isless`
    # order, the order `sort` gives.
    f === issorted && return _CppValue("rk_cpp::is_sorted($(x.code), $(_cpp_order_less(ctx, T, T)))", Bool)
    child = _cpp_subcontext(ctx)
    input, indices, n, out = (_cpp_name!(ctx, s) for s in
        (:order_input, :order_indices, :order_length, :order_output))
    less = _cpp_order_less(ctx, T, T)
    type = _cpp_array_element(ctx, T)
    _cpp_line!(child, "const auto& $input = $(x.code);")
    _cpp_line!(child, "auto $indices = rk_cpp::filled<int64_t>(rk_cpp::length($input), 0);")
    # sort keeps all entries, unique restores encounter order, and levels
    # keeps the distinct entries in the order the first sort already gave.
    order = f === sort ? "false" : f === unique ? "true" : "true, true"
    _cpp_line!(child, "const int64_t $n = rk_cpp::order_indices<$order>($input, $indices, $less);")
    _cpp_line!(child, "auto $out = rk_cpp::filled<$type>($n, $type{});")
    _cpp_line!(child, "rk_cpp::gather_ordered($input, $indices, $out, $n);")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Vector{T})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{T}, true)
end

# A pair of fresh loop locals. Only a call to Base.enumerate has this
# meaning; names in the recorded source can shadow Base bindings.
function _cpp_enumeration(ctx, iterator, shadow = nothing)
    Meta.isexpr(iterator, :(=), 2) || return nothing
    target, iter = iterator.args
    Meta.isexpr(target, :tuple, 2) && all(x -> x isa Symbol, target.args) || return nothing
    shadow === nothing || !_kernel_mentions_any(iter, Set([shadow])) || return nothing
    Meta.isexpr(iter, :call, 2) && !(iter.args[1] isa Expr) &&
        _cpp_expr(ctx, iter.args[1]) === enumerate || return nothing
    (target.args[1], target.args[2], iter.args[2])
end

function _cpp_enumerate!(ctx, pair, body)
    index, element, source = pair
    x = _cpp_value(ctx, _cpp_expr(ctx, source))
    _cpp_is_bottom(x) && return _cpp_bottom!(ctx, x)
    _cpp_is_vector(x) && eltype(x.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "enumerate of ", x.T, " is not translated yet")
    # Evaluate the vector once. The existing loop lowering owns the scope,
    # exits and iteration storage. The hidden induction variable advances
    # even on continue and is independent of assignments to either local.
    copied = _CppTakenView[]
    sequence = _cpp_loop_array!(ctx, x, body, copied)
    slot = Symbol(:position, gensym())
    loop = Expr(:for, Expr(:(=), slot, Expr(:call, eachindex, sequence)),
        Expr(:block, Expr(:local, Expr(:(=), index, slot)),
             Expr(:local, Expr(:(=), element, Expr(:ref, sequence, slot))), body))
    _cpp_statement!(ctx, loop)
    _cpp_check_loop_copies(ctx, copied)
end

# `for x in t` over a tuple runs its body once per element, each time with that
# element's own type (a C++ range loop needs one element type, and a
# `std::tuple` has no iterator). The tuple's length and element types are
# known while translating, so the loop is unrolled: the tuple is evaluated
# once, and each element's iteration is a block of its own that binds the
# element (`_cpp_let_scope`), as Julia gives each iteration a fresh scope.
# A body that can leave its iteration by `continue` or `break` runs each
# iteration as a loop that runs once, `do { ... } while (false)`, which both
# leave. A `break` also sets a flag that the later iterations test, so none of
# them runs; the last iteration needs none.
function _cpp_tuple_loop!(ctx, symbol, x, body)
    Base.isvatuple(x.T) && _cpp_error(ctx, "a loop over a ", x.T, " of unknown length is not translated")
    # Authored sources refuse a `return` that crosses a loop before they
    # reach the emitter (`_traceable_tail_body`), so none is translated here.
    _cpp_returns(body) && _cpp_error(ctx, "`return` in a loop over a tuple is not translated yet")
    n = fieldcount(x.T)
    if n == 0
        isempty(x.code) || _cpp_line!(ctx, "static_cast<void>(" * x.code * ");")
        return
    end
    name = _cpp_name!(ctx, :tuple)
    _cpp_line!(ctx, "const auto& $name = $(x.code);")
    sequence = _CppValue(name, x.T)
    leaves = _cpp_leaves_loop(body)
    broken = n > 1 && _cpp_leaves_loop(body, (:break,)) ? _cpp_name!(ctx, :tuple_break) : nothing
    broken === nothing || _cpp_line!(ctx, "bool $broken = false;")
    for i in 1:n
        element = Expr(:(=), symbol, Expr(:call, getindex, sequence, i))
        child, value = _cpp_let_scope(ctx, Any[element], body)
        if value === nothing
            child.locals[_CPP_BREAK_KEY] = broken === nothing || i == n ? nothing :
                at -> _cpp_line!(at, broken * " = true;")
            mark = length(ctx.ownership.changes)
            value = _cpp_body!(child, body)
            _cpp_settle_owned!(ctx, mark)
        end
        guarded = broken !== nothing && i > 1
        indent = guarded ? "  " : ""
        guarded && _cpp_line!(ctx, "if (!$broken) {")
        _cpp_line!(ctx, indent * (leaves ? "do {" : "{"))
        append!(ctx.lines, indent * "  " .* child.lines)
        append!(ctx.returns, child.returns)
        _cpp_line!(ctx, indent * (leaves ? "} while (false);" : "}"))
        guarded && _cpp_line!(ctx, "}")
        # An iteration that always throws ends the loop there, unless the
        # body may leave it first.
        !leaves && _cpp_is_bottom(value) && return value
    end
    return
end
# The key, among the locals of a loop's body, of what a `break` of that loop
# emits first, a function of the context it stands in, or `nothing`: a loop over a
# tuple sets its flag, and a `while true` loop stores the locals it defines.
const _CPP_BREAK_KEY = gensym(:cpp_break)
# Whether `ex` has one of `heads`, `break` or `continue`, of the loop around
# it: outside a nested function or loop.
function _cpp_leaves_loop(ex, heads = (:break, :continue))
    ex isa Expr || return false
    ex.head in (:function, :(->), :for, :while) && return false
    ex.head in heads && return true
    any(x -> _cpp_leaves_loop(x, heads), ex.args)
end

# A local Dict filled by get!(d, key, position) in encounter order and
# subsequently only read by get. A stable permutation of a snapshot gives
# exactly its first positions, including when the original keys later change.
# Keep both vectors local to the build, never copying them per query.
struct _CppFirstPositions
    keys::String
    indices::String
    keytype::DataType
end

function _cpp_first_positions!(ctx, assignment, loop)
    Meta.isexpr(loop, :for, 2) && Meta.isexpr(assignment, :(=), 2) || return false
    table, init = assignment.args
    table isa Symbol && !haskey(ctx.locals, table) && !haskey(ctx.pending, table) &&
        Meta.isexpr(init, :call, 1) && Meta.isexpr(init.args[1], :curly, 3) || return false
    iterator, body = loop.args
    if Meta.isexpr(body, :block)
        statements = filter(x -> !(x isa LineNumberNode), body.args)
        length(statements) == 1 || return false
        body = only(statements)
    end
    Meta.isexpr(body, :call, 4) && body.args[2] === table || return false
    pair = _cpp_enumeration(ctx, iterator, table)
    pair === nothing && return false
    index, key, source = pair
    allunique((table, index, key)) && body.args[3] === key && body.args[4] === index ||
        return false
    insert = body.args[1]
    !(insert isa Expr) && !(insert in (table, key, index)) && _cpp_expr(ctx, insert) === get! ||
        return false
    T = _cpp_expr(ctx, init.args[1])
    T isa DataType && T <: Dict && Base.valtype(T) === Int64 && keytype(T) in _CPP_SCALAR_TYPES &&
        T <: get(ctx.declarations, table, Any) ||
        _cpp_error(ctx, "expected a numeric first-position Dict with Int64 values, got ", T)
    x = _cpp_value(ctx, _cpp_expr(ctx, source))
    _cpp_orderable(x) && eltype(x.T) === keytype(T) ||
        _cpp_error(ctx, "first-position lookup expects vector elements of type ", keytype(T))
    _cpp_order_runtime!(ctx)
    keys, indices = _cpp_name!(ctx, :keys), _cpp_name!(ctx, :positions)
    less = _cpp_order_less(ctx, keytype(T), keytype(T))
    _cpp_line!(ctx, "const auto $keys = rk_cpp::copy($(x.code));")
    _cpp_line!(ctx, "auto $indices = rk_cpp::filled<int64_t>(rk_cpp::length($keys), 0);")
    _cpp_line!(ctx, "rk_cpp::order_indices<false>($keys, $indices, $less);")
    ctx.locals[table] = _CppFirstPositions(keys, indices, keytype(T))
    true
end

function _cpp_get_position(ctx, table, key, default)
    # Both operands are eager in Julia, even on a hit.
    k = _cpp_argument!(ctx, _cpp_expr(ctx, key), false)
    _cpp_is_bottom(k) && return k
    d = _cpp_argument!(ctx, _cpp_expr(ctx, default), false)
    _cpp_is_bottom(d) && return d
    k isa _CppValue && k.T in _CPP_SCALAR_TYPES && d isa _CppValue && d.T === Int64 ||
        _cpp_error(ctx, "first-position get expects a numeric key and an Int64 default")
    less = _cpp_order_less(ctx, table.keytype, k.T)
    reverse = _cpp_order_less(ctx, k.T, table.keytype)
    _CppValue("rk_cpp::first_position($(table.keys), $(table.indices), $(k.code), $(d.code), $less, $reverse)", Int64)
end

_cpp_vector_order_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_VECTOR_ORDER_HPP
#define REACTIVEKERNELS_CPP_VECTOR_ORDER_HPP
#include <numeric>
namespace rk_cpp {
template<class X, class Key, class Less>
int64_t search_first(const X& x, Key key, Less less) {
  if (x.begin() == x.end()) return 1;
  auto it = std::lower_bound(x.begin(), x.end(), key, less);
  return static_cast<int64_t>(it - x.begin()) + 1;
}
// Whether no entry is before the one ahead of it: Julia's issorted. A custom
// comparator keeps std::is_sorted in the header, also in Wasm.
template<class X, class Less>
bool is_sorted(const X& x, Less less) {
  return std::is_sorted(x.begin(), x.end(), less);
}
// The count of entries not after `key`: Julia's searchsortedlast.
template<class X, class Key, class Less>
int64_t search_last(const X& x, Key key, Less less) {
  if (x.begin() == x.end()) return 0;
  auto it = std::upper_bound(x.begin(), x.end(), key, less);
  return static_cast<int64_t>(it - x.begin());
}

// Sort indices, breaking ties by original position. This is stable even for
// distinct NaN payloads and keeps all temporary storage in the RK workspace.
template<bool Distinct, bool Sorted = !Distinct, class X, class Indices, class Less>
int64_t order_indices(const X& x, Indices& indices, Less less) {
  auto first = indices.begin(), last = indices.end();
  if (first == last) return 0;
  std::iota(first, last, int64_t(0));
  auto value = x.begin();
  std::sort(first, last, [=](int64_t i, int64_t j) RK_CPP_INLINE_LAMBDA {
    return less(value[i], value[j]) || (i < j && !less(value[j], value[i]));
  });
  if constexpr (Distinct) {
    // Equivalence under isless is isequal. Keep the first of each group.
    last = std::unique(first, last, [=](int64_t i, int64_t j) RK_CPP_INLINE_LAMBDA {
      return !less(value[i], value[j]) && !less(value[j], value[i]);
    });
  }
  if constexpr (!Sorted) {
    // Restore encounter order for unique. With the default comparator
    // libc++ calls an external __sort unavailable in Wasm.
    std::sort(first, last, [](int64_t i, int64_t j) RK_CPP_INLINE_LAMBDA { return i < j; });
  }
  return static_cast<int64_t>(last - first);
}
template<class X, class Indices, class Key, class Less, class Reverse>
int64_t first_position(const X& x, const Indices& indices, Key key, int64_t fallback,
                       Less less, Reverse reverse) {
  auto first = indices.begin(), last = indices.end();
  if (first == last) return fallback;
  auto values = x.begin();
  auto it = std::lower_bound(first, last, key, [=](int64_t i, Key k) RK_CPP_INLINE_LAMBDA { return less(values[i], k); });
  // lower_bound ruled out x[i] < key. Equivalence under Julia's isless
  // also needs !(key < x[i]), and the positional tie break picks the first.
  return it == last || reverse(key, values[*it]) ? fallback : *it + 1;
}
template<class X, class Indices, class Out>
void gather_ordered(const X& x, const Indices& indices, Out& out, int64_t n) {
  for (int64_t i = 0; i < n; ++i) out.begin()[i] = x.begin()[indices.begin()[i]];
}
}
#endif
"""

# Whether `x` is a collection these reductions translate: a numerical vector,
# matrix or unit range, or a categorical column, whose labels each call reads
# as labels (`cpp_labels.jl`). With `text`, for a reduction calling a function
# on each entry (`any(isequal("a"), v)`, `sum(length, v)`), a vector of text
# too. A tuple keeps its own translations.
function _cpp_reduced_collection(ctx, f, x; text = false)
    x isa _CppValue || return false
    x.T <: Union{Tuple,NamedTuple} && return false
    (x.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(x.T)) && eltype(x.T) in _CPP_SCALAR_TYPES && return true
    _cpp_label_column(x.T) && return true
    text && x.T <: AbstractVector{String} && return true
    _cpp_error(ctx, "`", f, "` over a ", x.T, " is not translated yet; over a numerical vector, ",
               "matrix or unit range it is", text ? ", and over a vector of text" : "")
end
# A vector whose entries a loop reads one by one, as `findfirst(f, v)`
# (`_cpp_find_first`) does: a vector or range of numbers, a vector of text, or
# a categorical column, whose entries are its labels.
_cpp_entry_vector(T) = T <: AbstractVector &&
    (eltype(T) in _CPP_SCALAR_TYPES || eltype(T) === String || _cpp_label_column(T))
# Whether `x in v` searches `v` entry by entry (`_cpp_in_vector`): such a
# vector, whose labels it compares. A range, a tuple and a set keep their own
# translations.
_cpp_searched_vector(T) = _cpp_entry_vector(T) && !(T <: AbstractRange)

function _cpp_in_char_tuple(ctx, needle, collection)
    item = _cpp_argument!(ctx, needle, false)
    record = _cpp_held_record(ctx, collection)
    count = fieldcount(record.T)
    count == 0 && return _cpp_static_bool(false)
    comparisons = (_cpp_record_field(ctx, record, index).code * " == " * item.code for index in 1:count)
    _CppValue("(" * join(comparisons, " || ") * ")", Bool)
end

# A value known while translating whose operand is still evaluated, as Julia
# evaluates it, for any effect or error it has.
function _cpp_static_value(ctx, x, value::Bool)
    _cpp_evaluated!(ctx, x)
    _cpp_static_bool(value)
end
function _cpp_evaluated!(ctx, x)
    isempty(x.code) || _cpp_is_local_name(ctx, x.code) || x.literal !== nothing ||
        _cpp_line!(ctx, "static_cast<void>($(x.code));")
    nothing
end

# `eps(T)` and `eps()` (Float64's) are constants of the type; `eps(x)` of a
# float is the spacing of floats at `x`, as Julia's: `eps(T)` scaled by `x`'s
# binary exponent for a normal `x`, the least subnormal below `floatmin`, and
# NaN for an infinite or NaN `x`.
function _cpp_eps(ctx, args)
    isempty(args) && return _cpp_literal(ctx, eps(Float64))
    length(args) == 1 || _cpp_error(ctx, "eps takes a type or a float")
    a = only(args)
    if a isa Type
        a in (Float32, Float64) || _cpp_error(ctx, "eps of ", a, " is not translated yet")
        return _cpp_literal(ctx, eps(a))
    end
    x = _cpp_value(ctx, a)
    x.T in (Float32, Float64) || _cpp_error(ctx, "eps of a ", x.T, " is not translated yet")
    name = _cpp_name!(ctx, :eps_operand)
    _cpp_line!(ctx, "const auto $name = $(x.code);")
    T = _cpp_type(x.T)
    small, spacing, least, nan = (_cpp_literal(ctx, v).code for v in
        (floatmin(x.T), eps(x.T), nextfloat(zero(x.T)), x.T(NaN)))
    code = "(std::isfinite($name) ? (std::fabs($name) >= $small ? " *
           "static_cast<$T>(std::ldexp($spacing, std::ilogb($name))) : $least) : $nan)"
    _CppValue(code, x.T)
end

# `copysign(x, y)`: `x` with the sign of `y`. A float `x` takes the sign bit of
# `y` converted to its type, which a conversion keeps; a signed integer `x` is
# negated, wrapping as Julia's, when its sign differs from `y`'s.
function _cpp_copysign(ctx, x, y)
    (x.T in _CPP_SCALAR_TYPES && y.T in _CPP_SCALAR_TYPES && x.T !== Bool && y.T !== Bool) ||
        _cpp_error(ctx, "copysign of a ", x.T, " and a ", y.T, " is not translated yet")
    if x.T <: AbstractFloat
        y = y.T === x.T ? y : _cpp_call(ctx, x.T, Any[y])
        return _CppValue("std::copysign($(x.code), $(y.code))", x.T)
    end
    x.T <: Signed || _cpp_error(ctx, "copysign of an unsigned ", x.T, " is not translated yet")
    a, b = _cpp_name!(ctx, :copysign_value), _cpp_name!(ctx, :copysign_sign)
    _cpp_line!(ctx, "const auto $a = $(x.code);")
    _cpp_line!(ctx, "const auto $b = $(y.code);")
    sx = _cpp_call(ctx, signbit, Any[_CppValue(a, x.T)])
    sy = _cpp_call(ctx, signbit, Any[_CppValue(b, y.T)])
    T = _cpp_type(x.T)
    _CppValue("($(sx.code) != $(sy.code) ? rk_cpp::subtract<$T>(0, $a) : $a)", x.T)
end

# The numbers `values`, each converted to `T` unless it is one already.
_cpp_converted(ctx, T, values) =
    Any[v.T === T ? v : _cpp_value(ctx, _cpp_call(ctx, T, Any[v])) for v in values]

# `promote(x, y, ...)` of real numbers: the tuple of them in the one type they
# promote to.
function _cpp_promote(ctx, values)
    all(v -> v.T in _CPP_SCALAR_TYPES, values) || _cpp_error(ctx, "`promote` of argument types ",
        Any[v.T for v in values], " is not translated yet; of real numbers it is")
    _cpp_tuple(_cpp_converted(ctx, promote_type((v.T for v in values)...), values))
end

# `hypot(x, y)` of real numbers: `sqrt(x^2 + y^2)` without overflow or
# underflow in between, in the float type the operands promote to, as Julia's
# (`hypot(3, 4) === 5.0`, `hypot(3f0, 4) === 5f0`). An infinite operand gives
# Inf even beside a NaN, in both. Each is within an ulp of the exact result, so
# the last bit may differ from Julia's.
function _cpp_hypot(ctx, x, y)
    (x.T in _CPP_SCALAR_TYPES && y.T in _CPP_SCALAR_TYPES && x.T !== Bool && y.T !== Bool) ||
        _cpp_error(ctx, "hypot of a ", x.T, " and a ", y.T, " is not translated yet; of two real numbers it is")
    T = float(promote_type(x.T, y.T))
    x, y = _cpp_converted(ctx, T, (x, y))
    _CppValue("std::hypot($(x.code), $(y.code))", T)
end

# `muladd(x, y, z)` of real numbers, as Julia's: the operands promoted to one
# type (`muladd(promote(x, y, z)...)`), then `x * y + z`, which Julia lets the
# compiler fuse into one rounding or not. The emitted code asks for one
# operation by name (`multiply_add`), because it turns the compiler's own merging
# off (`_CPP_SEPARATE_ROUNDING`), and only where the processor has it: elsewhere,
# as in wasm, `std::fma` is a slow library call.
function _cpp_muladd(ctx, x, y, z)
    all(v -> v.T in _CPP_SCALAR_TYPES, (x, y, z)) || _cpp_error(ctx, "`muladd` of a ", x.T, ", a ", y.T,
        " and a ", z.T, " is not translated yet; of real numbers it is")
    T = promote_type(x.T, y.T, z.T)
    x, y, z = _cpp_converted(ctx, T, (x, y, z))
    T <: AbstractFloat && return _CppValue("rk_cpp::multiply_add<$(_cpp_type(T))>($(x.code), $(y.code), $(z.code))", T)
    _cpp_call(ctx, +, Any[_cpp_call(ctx, *, Any[x, y]), z])
end

# `evalpoly(x, p)` of a real number and real coefficients, as Base evaluates
# it: Horner's rule from the last coefficient, each step a `muladd`. Of a
# tuple, Base's generated method, `muladd(x, … muladd(x, p[N], p[N - 1]) …,
# p[1])`: the tuple's length is part of its type, so that expression is fixed
# structure, the same whatever the coefficients are, and each step keeps
# Julia's own type (LogExpFunctions' `logcosh`, which RKPPL's LKJ density
# calls, evaluates its kernel this way with twelve Float64 coefficients). Of a vector,
# `_cpp_evalpoly_vector`'s loop over its runtime length. A complex `x` (Base
# evaluates it by another recurrence) is refused by name.
function _cpp_evalpoly(ctx, x, p)
    x.T in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`evalpoly` at a ", x.T,
        " is not translated yet; at a real number it is")
    if p.T <: Tuple
        all(T -> T in _CPP_SCALAR_TYPES, fieldtypes(p.T)) || _cpp_error(ctx, "`evalpoly` with coefficients ",
            p.T, " is not translated yet; with real numbers it is")
        n = fieldcount(p.T)
        n > 0 || _cpp_error(ctx, "`evalpoly` with no coefficients reads `p[end]` of an empty tuple, ",
                            "a BoundsError in Julia")
        # Each operand is read once per step: name it once.
        x, p = _cpp_held_part(ctx, x), _cpp_held_part(ctx, p)
        entry(i) = _cpp_value(ctx, _cpp_call(ctx, getindex, Any[p, _cpp_literal(ctx, Int64(i))]))
        result = entry(n)
        for i in (n - 1):-1:1
            result = _cpp_value(ctx, _cpp_call(ctx, muladd, Any[x, result, entry(i)]))
        end
        return result
    end
    p.T <: AbstractVector && _stored_array(p.T) && eltype(p.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "`evalpoly` with coefficients ", p.T, " is not translated yet; with a tuple or a ",
                   "vector of real numbers it is")
    # Base's loop starts from `p[end]` and then holds `muladd`'s type: one
    # type throughout only when the coefficients already have it.
    T = eltype(p.T)
    promote_type(x.T, T) === T || _cpp_error(ctx, "`evalpoly` at a ", x.T, " with coefficients ", p.T,
        " changes its result's type between Julia's first and later steps; convert the coefficients ",
        "to ", promote_type(x.T, T), " first")
    _cpp_call(ctx, _cpp_evalpoly_vector, Any[x, p])
end
# Base's `evalpoly(x, p)` of a vector (`Base._evalpoly`): from `p[end]` (no
# coefficient is Julia's BoundsError, status 3), then `muladd(x, result,
# p[i])` for `i` from `end - 1` down to 1, in a loop over the runtime length.
@_record_source function _cpp_evalpoly_vector(x, p)
    n = length(p)
    result = p[n]
    for k in 1:(n - 1)
        result = muladd(x, result, p[n - k])
    end
    return result
end

# `isequal(a, b)` of numbers, as Julia's: with a float operand, both NaN, or
# equal (`==`, which compares an integer and a float exactly) with one sign
# bit, so `isequal(0.0, -0.0)` is false; of integers and Booleans, `==`.
function _cpp_isequal(ctx, a, b)
    a, b = _cpp_value(ctx, a), _cpp_value(ctx, b)
    a.T === b.T === String && return _cpp_call(ctx, ==, Any[a, b])
    (a.T in _CPP_SCALAR_TYPES && b.T in _CPP_SCALAR_TYPES) ||
        _cpp_error(ctx, "isequal of a ", a.T, " and a ", b.T, " is not translated yet; of numbers it is")
    a.T <: AbstractFloat || b.T <: AbstractFloat || return _cpp_call(ctx, ==, Any[a, b])
    x, y = _cpp_name!(ctx, :isequal_left), _cpp_name!(ctx, :isequal_right)
    _cpp_line!(ctx, "const auto $x = $(a.code);")
    _cpp_line!(ctx, "const auto $y = $(b.code);")
    a, b = _CppValue(x, a.T), _CppValue(y, b.T)
    nan(v) = v.T <: AbstractFloat ? "std::isnan($(v.code))" : "false"
    equal = _cpp_value(ctx, _cpp_call(ctx, ==, Any[a, b]))
    sa, sb = (_cpp_value(ctx, _cpp_call(ctx, signbit, Any[v])) for v in (a, b))
    _CppValue("(($(nan(a)) && $(nan(b))) || ($(sa.code) == $(sb.code) && $(equal.code)))", Bool)
end

# `isless(a, b)` of numbers, in Julia's order, the one `sort` uses
# (`_cpp_order_less`): NaN after every other number, -0.0 before 0.0, an
# integer and a float compared exactly.
function _cpp_isless(ctx, a, b)
    a, b = _cpp_value(ctx, a), _cpp_value(ctx, b)
    a.T in _CPP_SCALAR_TYPES && b.T in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "isless of a ", a.T, " and a ", b.T, " is not translated yet; of numbers it is")
    _CppValue("($(_cpp_order_less(ctx, a.T, b.T)))($(a.code), $(b.code))", Bool)
end

# `a === b`. Values of two types (Julia's concrete types) are never `===`, and
# `nothing === nothing`: both known while translating, as a type test is. Two
# numbers of one type are `===` when their bits are equal (a float's NaN
# payloads and signed zeros included), two strings or two `Symbol`s when their
# text is. One operand may be a Julia value known while translating (the literal
# `:plain`) and the other a value that C++ holds (`t.mode`): the same rules
# compare those two.
function _cpp_egal(ctx, a, b)
    a, b = (x isa _CppTransposed ? _cpp_value(ctx, x) : x for x in (a, b))
    a isa _CppValue || b isa _CppValue || return _cpp_static_bool(a === b)
    S, T = (x isa Type ? typeof(x) : _cpp_operand_type(x) for x in (a, b))
    isconcretetype(S) && isconcretetype(T) || _cpp_error(ctx, "`===` of a ", S, " and a ", T,
        " is not translated yet")
    # A record whose Julia field is `π` holds the nearest Float64 in C++.
    any(x -> x isa AbstractIrrational, (a, b)) && Float64 in (S, T) && _cpp_error(ctx, "`===` of a ", S,
        " and a ", T, " is not translated yet: C++ holds both as a Float64")
    if S !== T
        for x in (a, b)
            x isa _CppValue && _cpp_evaluated!(ctx, x)
        end
        return _cpp_static_bool(false)
    end
    S === Nothing && return _cpp_static_bool(true)
    S in (String, Symbol) && return _cpp_call(ctx, ==, Any[a, b])
    both = a isa _CppValue && b isa _CppValue
    both && S <: Array && return _cpp_array_egal(ctx, a, b)
    both && S in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`===` of two ", S,
        " values compares their identity, which is not translated yet; of numbers, strings and `Symbol`s it is")
    get!(ctx.helpers.cache, :egal_runtime) do
        push!(ctx.helpers.definitions, _cpp_egal_runtime())
        true
    end
    _CppValue("rk_cpp::egal($(a.code), $(b.code))", Bool)
end

# Equal data pointers cannot establish Julia identity. Different empty
# arrays can both have null data, and reshape can share storage. Decide
# only when we can trace the two values to the same binding or to distinct
# allocations. Even a statically decided comparison evaluates both operands.
function _cpp_array_egal(ctx, a, b)
    left, right = _cpp_array_origin(ctx, a.code), _cpp_array_origin(ctx, b.code)
    same = if a.code == b.code && _cpp_is_local_name(ctx, a.code)
        true
    elseif _cpp_is_new_array(ctx, a.code) || _cpp_is_new_array(ctx, b.code)
        false
    elseif left !== nothing && right !== nothing && (left == right || left.fresh || right.fresh)
        left == right
    else
        _cpp_error(ctx, "`===` of two ", a.T, " values needs their Julia object identity, ",
                   "which their C++ storage alone cannot determine")
    end
    _cpp_line!(ctx, "static_cast<void>($(a.code));")
    _cpp_line!(ctx, "static_cast<void>($(b.code));")
    _cpp_static_bool(same)
end

_cpp_egal_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_EGAL_HPP
#define REACTIVEKERNELS_CPP_EGAL_HPP
#include <cstring>
namespace rk_cpp {
// Julia's `===` of two numbers of one type: equal bits.
template<class T> bool egal(T a, T b) {
  if constexpr (std::is_floating_point<T>::value) return std::memcmp(&a, &b, sizeof(T)) == 0;
  else return a == b;
}
}
#endif
"""

# `Array{T,N}(undef, dims...)` (`Vector{T}(undef, n)`, `Matrix{T}(undef, m, n)`)
# of numbers: fresh storage of those extents. Julia leaves its entries
# undefined, so any values are Julia's; these are zeros.
function _cpp_undef_array(ctx, A, dims)
    E = eltype(A)
    E isa Type && E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", A, "(undef, ...)` is not translated yet; ",
        "a vector or matrix of numbers is")
    rank = length(dims) == 1 && dims[1] isa _CppValue && dims[1].T <: Tuple ? fieldcount(dims[1].T) : length(dims)
    A isa DataType && ndims(A) != rank && _cpp_error(ctx, "`", A, "(undef, ...)` takes ", ndims(A),
        " extents, got ", rank)
    rank in 1:3 || _cpp_error(ctx, "an array of ", rank, " dimensions is not translated yet")
    _cpp_call(ctx, zeros, Any[E, dims...])
end

# `Matrix{E}(I, m, n)`, `Matrix(2I, size(A))`: the scaling's factor on the
# diagonal of a fresh matrix of zeros (`_cpp_diagonal_filled`).
function _cpp_scaled_identity(ctx, A, J, dims)
    E = _identity_array_eltype(A, J)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", A, "` of a ", typeof(J), " is not translated yet; ",
        "a matrix of numbers is")
    if length(dims) == 1 && dims[1] isa _CppValue && dims[1].T <: Tuple
        shape = _cpp_held_record(ctx, dims[1])
        dims = Any[_cpp_call(ctx, getindex, Any[shape, _cpp_literal(ctx, k)]) for k in 1:fieldcount(shape.T)]
    end
    length(dims) == 2 || _cpp_error(ctx, "`", A, "` of a ", typeof(J), " takes two extents, got ", length(dims))
    _cpp_call(ctx, _cpp_diagonal_filled, Any[E, dims..., _cpp_literal(ctx, J.λ)])
end
# `one(A)` of a matrix (`_cpp_identity_like`), as the triangle Julia returns
# for a triangular `A`.
function _cpp_identity_of(ctx, A)
    E = eltype(A.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "one of a ", A.T, " is not translated yet; ",
        "one of a matrix of numbers is")
    identity = _cpp_call(ctx, _cpp_identity_like, Any[_cpp_matrix_operand!(ctx, A), E])
    A.T <: LowerTriangular ? _cpp_call(ctx, LowerTriangular, Any[identity]) :
    A.T <: UpperTriangular ? _cpp_call(ctx, UpperTriangular, Any[identity]) : identity
end

# `similar(A)`, `similar(A, T)`, `similar(A, dims...)` and
# `similar(A, T, dims...)` of a numerical vector, range or matrix: the new
# `Array{T}(undef, dims...)` Julia makes, of `A`'s element type without `T` and
# of its shape without extents. With extents it reads only `A`'s type; `A` is
# still evaluated for any error it has.
function _cpp_similar(ctx, args)
    A = args[1] isa _CppBroadcast ? _cpp_materialize(ctx, args[1]) : _cpp_value(ctx, args[1])
    rest = args[2:end]
    E = !isempty(rest) && rest[1] isa Type ? popfirst!(rest) : eltype(A.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`similar` of a ", A.T, " with element type ", E,
        " is not translated yet; a new vector or matrix of numbers is")
    isempty(rest) && return _cpp_undef_array(ctx, Array{E}, _cpp_shape!(ctx, A))
    extents(d) = d isa _CppValue && (d.T <: Integer || d.T <: Tuple{Vararg{Integer}} && length(rest) == 1)
    all(extents, rest) || _cpp_error(ctx, "`similar` of a ", A.T, " with extents of types ",
        _cpp_argtypes(rest), " is not translated yet; integers or one tuple of integers, such as `size(A)`, are")
    _cpp_static_value(ctx, A, false)
    _cpp_undef_array(ctx, Array{E}, rest)
end

# `maximum(x; init)`, `maximum(f, x; init)` and those of `minimum`, `sum` and `prod`: a
# fold from `init` (`_cpp_maximum_init`) in the type its operation gives for `init` and
# `f` of an entry. `nothing` for any other keyword call.
function _cpp_init_reduction(ctx, f, args, kw)
    haskey(_CPP_FOLDS, f) && length(args) in (1, 2) && length(kw) == 1 && first(only(kw)) === :init ||
        return nothing
    g, x = length(args) == 1 ? (identity, args[1]) : (args[1], args[2])
    g isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
    x isa _CppTransposed && (x = _cpp_transposed_entries(ctx, x))
    _cpp_reduced_collection(ctx, f, x; text = f in (sum, prod)) || return nothing
    init = _cpp_value(ctx, last(only(kw)))
    init.T <: Real || _cpp_error(ctx, "`", f, "(x; init)` with an `init` of type ", init.T,
                                 " is not translated yet; a real number is")
    # What a function written in the call returns is known once its body is translated.
    if g isa _CppClosure
        entry = gensym(:entry)
        return _cpp_generator_reduction(ctx, f, g, Expr(:generator, entry, Expr(:(=), entry, x)), init)
    end
    R = Base.promote_op(first(_CPP_FOLDS[f]), init.T, Core.Compiler.return_type(g, Tuple{eltype(x.T)}))
    R in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", f, "(f, x; init)` with result type ", R,
                                         " is not translated yet")
    start = init.T === R ? init : _cpp_value(ctx, _cpp_call(ctx, R, Any[init]))
    f === prod && init.T === Bool && R <: AbstractFloat &&
        return _cpp_call(ctx, _cpp_prod_bool_init, Any[g, x, init, start])
    helper = f === sum ? _cpp_sum_init : f === prod ? _cpp_prod_init :
             f === maximum ? _cpp_maximum_init : _cpp_minimum_init
    _cpp_call(ctx, helper, Any[g, x, start])
end

# `sizehint!(v, n)` only reserves room: Julia returns `v` itself, and no value
# depends on the hint (a portable vector's block doubles as it grows). The
# size is still converted as Julia converts it, with its error: Julia 1.10
# passes it to C as a `UInt` (an `InexactError` for a negative size), later
# versions take `Int(n)`. `nothing` for anything but a vector of numbers.
function _cpp_sizehint(ctx, v, n)
    v isa _CppValue && v.T <: Vector && !(v.T <: AbstractRange) || return nothing
    n = _cpp_value(ctx, n)
    n.T <: Integer || _cpp_error(ctx, "`sizehint!` with a size of type ", n.T, " is not translated; an integer is")
    converted = _cpp_value(ctx, _cpp_call(ctx, VERSION < v"1.11" ? UInt64 : Int64, Any[n]))
    isempty(converted.code) || _cpp_is_local_name(ctx, converted.code) || converted.literal !== nothing ||
        _cpp_line!(ctx, "static_cast<void>($(converted.code));")
    v
end
# `sizehint!(v, n)` written in source, both operands evaluated here, in
# Julia's order. A vector that is new storage (`sizehint!(T[], n)`) stays new
# to the name it is returned to, as a `push!` on that name needs
# (`_cpp_check_grown_bind`): when the size has code to run, the vector's
# expression and then the size run in one lambda whose value is that storage.
function _cpp_sizehint_new!(ctx, vector, size)
    v = _cpp_value(ctx, _cpp_expr(ctx, vector))
    _cpp_is_bottom(v) && return _cpp_bottom!(ctx, v)
    fresh = v.code in ctx.ownership.fresh
    if _cpp_new_storage(ctx, v) && v.T <: Vector && !_cpp_is_local_name(ctx, v.code)
        child = _cpp_subcontext(ctx)
        held = _cpp_name!(ctx, :hinted)
        _cpp_line!(child, "auto $held = $(v.code);")
        n = _cpp_value(child, _cpp_expr(child, size))
        _cpp_is_bottom(n) && (append!(ctx.lines, child.lines); return _cpp_bottom!(ctx, n))
        held_value = _CppValue(held, v.T, v.owned)
        _cpp_sizehint(child, held_value, n)
        # A size with nothing to run leaves the vector's expression as it is.
        length(child.lines) == 1 && return v
        _cpp_line!(child, "return $held;")
        code = _cpp_wrap(ctx, child.lines, v.T)
        push!(fresh ? ctx.ownership.fresh : ctx.ownership.built, code)
        return _CppValue(code, v.T, true)
    end
    n = _cpp_value(ctx, _cpp_expr(ctx, size))
    _cpp_is_bottom(n) && return _cpp_bottom!(ctx, n)
    hinted = _cpp_sizehint(ctx, v, n)
    hinted === nothing && _cpp_error(ctx, "`sizehint!` of a ", v.T, " is not translated yet; of a vector it is")
    hinted
end

# `sum(t)`, `sum(f, t)`, `sum(f, t; init)` and `prod`'s of a tuple `t`, whose
# elements may differ in type (a Vararg helper's trailing arguments,
# `sum(length, args; init = 0)`), or of a record's fields. Julia folds a tuple from the left: from
# `init`, or from `Base.reduce_first` of the first element, by `Base.add_sum`
# or `Base.mul_prod`, each step in the type those give; the tuple's length and
# element types are known while translating, so the fold is unrolled like a
# loop over the tuple (`_cpp_tuple_loop!`), each step held in a local in that
# order. `maximum` and `minimum` with `init` fold the same way, by `max` and `min`.
# A number is reduced as the tuple of itself. `nothing` for any other
# operand or for other keywords.
function _cpp_tuple_reduction(ctx, f, args, kw)
    haskey(_CPP_FOLDS, f) && (f in (sum, prod) || !isempty(kw)) &&
        length(args) in (1, 2) && all(((k, _),) -> k === :init, kw) && length(kw) <= 1 || return nothing
    t = _cpp_number_entries(last(args))
    t isa _CppValue && t.T <: Union{Tuple,NamedTuple} || return nothing
    g = length(args) == 1 ? identity : first(args)
    g isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
    Base.isvatuple(t.T) && _cpp_error(ctx, "`", f, "` over a ", t.T, " of unknown length is not translated")
    op, combine = _CPP_FOLDS[f]
    acc = isempty(kw) ? nothing : _cpp_value(ctx, last(only(kw)))
    n = fieldcount(t.T)
    n == 0 && acc === nothing && _cpp_error(ctx, "`", f, "` of an empty tuple without `init` is not translated; ",
                                            "Julia throws for it")
    # An empty tuple reads nothing: the fold is `init` itself, and binding the
    # tuple would leave an unused local that `-Werror` builds refuse.
    n == 0 && return acc
    name = _cpp_name!(ctx, :tuple)
    _cpp_line!(ctx, "const auto& $name = $(t.code);")
    sequence = _CppValue(name, t.T)
    for i in 1:n
        element = _cpp_expr(ctx, Expr(:call, getindex, sequence, i))
        v = _cpp_value(ctx, _cpp_call(ctx, g, Any[element]))
        _cpp_is_bottom(v) && return _cpp_bottom!(ctx, v)
        R = acc === nothing ? Core.Compiler.return_type(Base.reduce_first, Tuple{typeof(op),v.T}) :
            Base.promote_op(op, acc.T, v.T)
        R in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", f, "` over a ", t.T, " with ",
                                             acc === nothing ? "first term" : "a step", " of type ", R,
                                             " is not translated yet; of numbers it is")
        # Julia's `add_sum` and `mul_prod` of numbers promote, as `+` and `*`
        # do, widening small integers and `Bool` to `Int`: the same values as
        # each operand converted to that type first.
        v.T === R || (v = _cpp_value(ctx, _cpp_call(ctx, R, Any[v])))
        if acc !== nothing
            acc.T === R || (acc = _cpp_value(ctx, _cpp_call(ctx, R, Any[acc])))
            v = _cpp_value(ctx, _cpp_call(ctx, combine, Any[acc, v]))
        end
        step = _cpp_name!(ctx, :reduced)
        _cpp_line!(ctx, "const " * _cpp_type(R) * " " * step * " = " * v.code * ";")
        acc = _CppValue(step, R)
    end
    acc
end

# `sum(A; dims = d)`, `sum(abs2, A; dims = d)`, `prod(A; dims = d)` and
# LogExpFunctions' `logsumexp(A; dims = d)` of a matrix, for a dimension `d` written
# as an integer: the translation, or `nothing` for any other keyword call.
function _cpp_dims_reduction(ctx, f, args, kw)
    squares = f === sum && length(args) == 2 && first(args) === abs2
    squares || f in (sum, prod, LogExpFunctions.logsumexp) && length(args) == 1 || return nothing
    first.(kw) == [:dims] || return nothing
    A = _cpp_dims_operand(ctx, last(args))
    A === nothing && return nothing
    d = _cpp_written_dimension(ctx, f, last(only(kw)))
    E = eltype(A.T)
    f === LogExpFunctions.logsumexp && return _cpp_call(ctx,
        d == 1 ? _cpp_logsumexp_columns : _cpp_logsumexp_rows,
        Any[A, _cpp_literal(ctx, float(E)(-Inf))])
    R = Base.promote_op(f === sum ? Base.add_sum : Base.mul_prod, E, E)
    R in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", f, "(A; dims)` of a ", A.T, " is not translated yet")
    helper = squares ? (d == 1 ? _cpp_square_columns : _cpp_square_rows) :
             f === sum ? (d == 1 ? _cpp_sum_columns : _cpp_sum_rows) :
                         (d == 1 ? _cpp_prod_columns : _cpp_prod_rows)
    _cpp_call(ctx, helper, Any[A, R])
end
# The matrix of numbers a reduction over `dims` reads. `nothing` for any other
# operand, which keeps the keyword call's own translation or refusal.
function _cpp_dims_operand(ctx, A)
    A isa _CppTransposed && (A = _cpp_transposed_copy(ctx, A))
    A isa _CppValue && A.T <: AbstractMatrix && !_cpp_is_wrapper(A.T) && eltype(A.T) in _CPP_SCALAR_TYPES ?
        A : nothing
end
function _cpp_written_dimension(ctx, f, d)
    d isa _CppValue && d.literal isa Integer && d.literal in (1, 2) || _cpp_error(ctx, "`", f,
        "(A; dims)` is translated for `dims` written as 1 or 2")
    d.literal
end
# `maximum(A; dims = d)`, `maximum(f, A; dims = d)` and `minimum`'s of such a
# matrix, with or without an `init`. Julia's result has the type of `init`,
# into which it stores each step: an `init` that `f`'s values would widen
# (`init = 0` of floats, an InexactError for most of them) is refused.
function _cpp_dims_extremum(ctx, f, args, kw)
    f in (maximum, minimum) && length(args) in (1, 2) && first.(kw) in ([:dims], [:dims, :init], [:init, :dims]) ||
        return nothing
    g, A = length(args) == 1 ? (identity, args[1]) : (args[1], args[2])
    g isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
    A = _cpp_dims_operand(ctx, A)
    A === nothing && return nothing
    keywords = Dict(kw)
    d = _cpp_written_dimension(ctx, f, keywords[:dims])
    op = f === maximum ? max : min
    R = Core.Compiler.return_type(g, Tuple{eltype(A.T)})
    R in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", f, "(f, A; dims)` with values of type ", R,
                                         " is not translated yet")
    if haskey(keywords, :init)
        init = _cpp_value(ctx, keywords[:init])
        init.T in _CPP_SCALAR_TYPES && Base.promote_op(op, init.T, R) === init.T || _cpp_error(ctx, "`", f,
            "(A; dims, init)` with an `init` of type ", init.T, " and values of type ", R,
            " is not translated; an `init` whose type holds those values is")
    elseif f === maximum && g in (abs, abs2)
        init = _cpp_literal(ctx, zero(R))
    else
        return _cpp_call(ctx, d == 1 ? _cpp_extremum_columns : _cpp_extremum_rows, Any[op, g, A, R])
    end
    _cpp_call(ctx, d == 1 ? _cpp_extremum_columns_init : _cpp_extremum_rows_init, Any[op, g, A, init])
end

# `T{P, ...}`, a type applied to parameters known while translating
# (`Tuple{Real,Real}` in a type test, `Matrix{Float64}` constructing an array,
# the names of `NamedTuple{(:a, :b)}`).
function _cpp_curly(ctx, ex)
    parts = Any[]
    # `AbstractVector{<:Integer}` is Julia's `AbstractVector{T} where T<:Integer`.
    bounded = TypeVar[]
    for x in ex.args
        if Meta.isexpr(x, (:<:, :>:), 1)
            bound = _cpp_expr(ctx, x.args[1])
            bound isa Type || _cpp_error(ctx, "the bound of `", x, "` in the type `", ex, "` is not a type")
            push!(bounded, x.head === :<: ? TypeVar(:T, bound) : TypeVar(:T, bound, Any))
            push!(parts, last(bounded))
            continue
        end
        value = x isa Integer ? x : _cpp_written_names(x)
        value === nothing && (value = _cpp_expr(ctx, x))
        value isa _CppValue && _cpp_error(ctx, "the type `", ex, "` has a parameter that is a runtime value; ",
            "a type of types and integers known while translating is translated")
        push!(parts, value)
    end
    try
        foldr(UnionAll, bounded; init = Core.apply_type(parts...))
    catch err
        err isa Union{TypeError,ErrorException,MethodError} || rethrow()
        _cpp_error(ctx, "the type `", ex, "` is not a type: ", sprint(showerror, err))
    end
end

# A type parameter written as a symbol, `:a`, or a tuple of them, `(:a, :b)`:
# its value, or `nothing` for any other expression.
function _cpp_written_names(x)
    x isa QuoteNode && x.value isa Symbol && return x.value
    Meta.isexpr(x, :tuple) && all(a -> a isa QuoteNode && a.value isa Symbol, x.args) || return nothing
    Tuple(a.value for a in x.args)
end

# The dotted assignments `A .= x` and `A .op= x`.
_cpp_is_broadcast_assignment(ex) = ex isa Expr && length(ex.args) == 2 &&
    startswith(String(ex.head), ".") && _kernel_assignment_head(ex.head)

# `A .= x`, Julia's `broadcast!` into the array `A`, and `A .op= x`, which is
# `A .= A .op x`. Its value is `A`. The destination is a local or a fresh array
# the call owns (an input is read-only, as for an indexed write). Each operand
# must have the destination's extent or extent 1, which is checked before any
# entry is computed (status 1, Julia's DimensionMismatch). Julia computes a
# right-hand side that reads arrays as if from copies of them, so a
# right-hand side reading the destination itself reads its old entries: here
# it is computed into fresh storage first, then stored. A right-hand side of
# numbers alone is computed for each entry, as Julia's is.
function _cpp_broadcast_assign!(ctx, ex)
    head = String(ex.head)
    lhs, rhs = ex.args
    # `x[i] .= v` into an element its nested array alone holds writes that
    # element's entries (`_cpp_element_target`).
    element = Meta.isexpr(lhs, :ref) ? _cpp_element_target(ctx, lhs) : nothing
    Meta.isexpr(lhs, :ref) && element === nothing && return _cpp_indexed_broadcast_assign!(ctx, ex)
    if head != ".="
        rhs = Expr(:call, Symbol(head[1:end-1]), lhs, rhs)
    end
    destination = element === nothing ? _cpp_keep!(ctx, _cpp_value(ctx, _cpp_expr(ctx, lhs)),
        _cpp_operand_order(Any[lhs, rhs]), 1; read = true, written = true) : element
    _cpp_is_bottom(destination) && return _cpp_bottom!(ctx, destination)
    cube = element === nothing && _cpp_is_cube(destination.T)
    cube || destination.T <: Union{AbstractVector,AbstractMatrix} && !(destination.T <: AbstractRange) ||
        _cpp_error(ctx, "`.=` into a ", destination.T, " is not translated yet; into a vector or matrix it is")
    destination.owned || _cpp_refuse_write(ctx, destination)
    _cpp_wrapper_write!(ctx, destination)
    if !_cpp_is_local_name(ctx, destination.code)
        name = _cpp_name!(ctx, :broadcast_destination)
        _cpp_line!(ctx, "auto $name = $(destination.code);")
        destination = _CppValue(name, destination.T, true)
    end
    if cube
        # The slice with every axis whole.
        op = head == ".=" ? nothing : getfield(Base, Symbol(chop(head; head = 1, tail = 1)))
        _cpp_slice_broadcast!(ctx, destination, Any[Colon(), Colon(), Colon()], last(ex.args); op)
        return destination
    end
    rhs = _kernel_native_broadcasts(rhs; in_dotted = true)
    _cpp_read_in_place!(ctx, rhs)
    source = _cpp_expr(ctx, rhs)
    itself = _cpp_reads_itself!(Set{String}(), lhs, rhs, source)
    source isa _CppBroadcastScalar && _cpp_error(ctx, "`.=` of a `Ref` is not translated yet")
    # Julia computes the operands of the dotted calls (`A[1]` in `A .= A[1] .* 2`)
    # once, in order, before it stores any entry.
    source isa _CppBroadcast && (source = _cpp_hoist_operands(ctx, source))
    if !(source isa _CppBroadcast)
        source = _cpp_value(ctx, source)
        _cpp_is_bottom(source) && return _cpp_bottom!(ctx, source)
        # A right-hand side that is not a dotted call is one value, computed once.
        name = _cpp_name!(ctx, :broadcast_operand)
        _cpp_line!(ctx, (source.T <: AbstractArray ? "auto&& " : "const auto ") * "$name = $(source.code);")
        source = _CppValue(name, source.T, source.owned)
    end
    E = eltype(destination.T)
    matrix = destination.T <: AbstractMatrix
    matrix && push!(ctx.features, :matrix)
    n, i = _cpp_name!(ctx, :destination_length), _cpp_name!(ctx, :destination_index)
    _cpp_line!(ctx, "const int64_t $n = rk_cpp::length($(destination.code));")
    arrays = Any[]
    source isa _CppBroadcast && _cpp_broadcast_arrays!(ctx, arrays, source)
    source isa _CppValue && source.T <: AbstractArray && push!(arrays, source)
    if isempty(arrays)
        # Numbers alone: each entry computes a dotted right-hand side.
        cell = _cpp_subcontext(ctx)
        value = _cpp_value(cell, _cpp_broadcast_element(cell, source, [i]))
        value.T <: E || (value = _cpp_value(cell, _cpp_call(cell, E, Any[value])))
        # A matrix's entries in linear (column-major) order.
        _cpp_store!(cell, destination.code, i, value.code)
        _cpp_entry_loop!(ctx, i, n, cell, value)
        return destination
    end
    if matrix
        _cpp_broadcast_into_matrix!(ctx, destination, source, arrays)
        return destination
    end
    for array in arrays
        array isa _CppValue && array.T <: AbstractVector ||
            _cpp_error(ctx, "`.=` of a ", _cpp_operand_type(array), " into a vector is not translated yet")
        _cpp_guard!(ctx, "rk_cpp::length($(array.code)) != $n && rk_cpp::length($(array.code)) != 1", 1,
                    "std::invalid_argument(\"array could not be broadcast to match destination\")")
    end
    if _cpp_stores_in_place(ctx, ex, destination, source, arrays, itself)
        cell = _cpp_subcontext(ctx)
        # The destination spans the axis too, so an operand of extent 1 repeats.
        spans = _cpp_spans_name!(ctx, Any[destination; arrays], :broadcast)
        axes = _cpp_axis_indices(Any[destination; arrays], [i], spans)
        value = _cpp_repeated_once(ctx, arrays) do
            _cpp_value(cell, _cpp_broadcast_element(cell, source, axes))
        end
        value.T <: E || (value = _cpp_value(cell, _cpp_call(cell, E, Any[value])))
        held = _cpp_name!(ctx, :broadcast_value)
        _cpp_line!(cell, "auto $held = $(value.code);")
        _cpp_store!(cell, destination.code, i, held; in_range = true)
        _cpp_spans_flag!(ctx, spans, arrays, n, cell, value)
        _cpp_entry_loop!(ctx, i, n, cell, value)
        return destination
    end
    # A dotted right-hand side computes into fresh storage; an array value is
    # read from a copy unless it is the destination, whose entry `i` is read
    # before it is written.
    values = source isa _CppBroadcast ? _cpp_value(ctx, _cpp_materialize(ctx, source)) :
        source.code == destination.code ? source : _cpp_value(ctx, _cpp_call(ctx, copy, Any[source]))
    computed = _cpp_name!(ctx, :broadcast_values)
    _cpp_line!(ctx, "auto&& $computed = $(values.code);")
    cell = _cpp_subcontext(ctx)
    # The guards above leave extents of `n` and 1 only.
    value = _cpp_broadcast_element(cell, _CppValue(computed, values.T, true), [_CppAxisIndex(i, false)])
    value.T <: E || (value = _cpp_value(cell, _cpp_call(cell, E, Any[value])))
    held = _cpp_name!(ctx, :broadcast_value)
    _cpp_line!(cell, "auto $held = $(value.code);")
    _cpp_store!(cell, destination.code, i, held; in_range = _cpp_in_range_vector(destination))
    _cpp_entry_loop!(ctx, i, n, cell, value)
    destination
end

# Whether `A .= x` may store each entry as it computes it, with no array for
# the right-hand side. It may where computing entry `i` reads no entry of `A`
# but the `i`th: the dotted calls are plain functions of numbers, and each
# array operand is `A` itself (`itself` holds the codes of those) or shares no
# storage with it. That is known where nothing but the name `A` holds its
# storage: it was given it alone, and no use of `A` ahead of the assignment `ex`,
# on an earlier pass of a loop either, can have handed it on
# (`_cpp_alone_stores`). The record of what each local holds
# (`_cpp_trace`) follows neither a loop's passes nor an array's elements, so it
# only finds the operands of this assignment that read `A` another way.
function _cpp_stores_in_place(ctx, ex, destination, source, arrays, itself)
    _cpp_is_portable(ctx) && source isa _CppBroadcast && _cpp_in_range_vector(destination) &&
        all(_cpp_in_range_vector, arrays) && _cpp_reads_entries(source) || return false
    callees = get(_cpp_last_read_names(ctx).stores, ex, nothing)
    callees !== nothing && all(f -> _cpp_header_callee(ctx, f, _CPP_NUMBER_CALLEES), callees) || return false
    parameter = get(ctx.ownership.views.parameters, destination.code, nothing)
    (parameter === nothing ? destination.code in ctx.ownership.alone : parameter.sole) || return false
    storage = _cpp_trace(ctx, destination.code).storage
    isempty(storage) && return false
    all(a -> a.code in itself || isdisjoint(storage, _cpp_view_roots(ctx, a.code)), arrays)
end
# The codes of the operands of `low`, the dotted expression `syn` lowered, that
# are written as the local `name` itself.
function _cpp_reads_itself!(codes, name, syn, low)
    name isa Symbol && !_cpp_assigns(syn, name) && _cpp_is_broadcasted(syn) && low isa _CppBroadcast &&
        length(syn.args) == length(low.args) + 2 || return codes
    for (x, value) in _zip(@view(syn.args[3:end]), low.args)
        x === name && value isa _CppValue && value.T <: Vector ? push!(codes, value.code) :
            _cpp_reads_itself!(codes, name, x, value)
    end
    codes
end
# Whether a cell of the lazy dotted call `x` reads its array operands at its own
# index only: no function that carries values, and no array as a scalar operand.
_cpp_reads_entries(x::_CppBroadcast) = (x.f isa Type || x.f isa Function && Base.issingletontype(typeof(x.f))) &&
    all(_cpp_reads_entries, x.args)
_cpp_reads_entries(x::_CppBroadcastScalar) = x.value isa _CppValue && !_cpp_has_array(x.value.T)
_cpp_reads_entries(x::_CppValue) = true
_cpp_reads_entries(x) = false

# `a[I...] .= x` and `a[I...] .op= x` with a colon or unit range among the
# indices of an owned vector or matrix (`_cpp_slice_broadcast!`).
# `a[I...] .op= x` reads the slice's old entries; the indices are computed once.
function _cpp_indexed_broadcast_assign!(ctx, ex)
    head = String(ex.head)
    lhs, rhs = ex.args
    array = _cpp_element_target(ctx, lhs.args[1])
    array === nothing && (array = _cpp_keep!(ctx, _cpp_value(ctx, _cpp_expr(ctx, lhs.args[1])),
        _cpp_operand_order(Any[lhs.args; rhs]), 1; read = true, written = true))
    _cpp_is_bottom(array) && return _cpp_bottom!(ctx, array)
    array.T <: AbstractArray || _cpp_error(ctx, "`", ex, "` into a ", array.T, " is not translated yet")
    array.owned || _cpp_refuse_write(ctx, array)
    _cpp_element_needs_alias(eltype(array.T)) && _cpp_error(ctx,
        "replacing an array element that contains arrays needs storage-escape tracking; not translated yet")
    _cpp_wrapper_write!(ctx, array)
    array, indices = _cpp_matrix_indices(ctx, array, lhs.args[2:end])
    any(_cpp_is_slice_index, indices) || _cpp_error(ctx, "`", ex, "`, a broadcast into one indexed entry, ",
        "is not translated yet; into a slice with a colon or unit range index, a local or a fresh array it is")
    op = head == ".=" ? nothing : getfield(Base, Symbol(chop(head; head = 1, tail = 1)))
    _cpp_slice_broadcast!(ctx, array, indices, rhs; op)
end

# `x` with each number operand of its dotted calls computed into a local.
function _cpp_hoist_operands(ctx, x)
    x isa _CppBroadcast && return _CppBroadcast(x.f, Any[_cpp_hoist_operands(ctx, a) for a in x.args])
    x isa _CppValue && !(x.T <: AbstractArray) && !isempty(x.code) && x.literal === nothing &&
        !_cpp_is_local_name(ctx, x.code) || return x
    name = _cpp_name!(ctx, :broadcast_operand)
    _cpp_line!(ctx, "const auto $name = $(x.code);")
    _CppValue(name, x.T, x.owned, x.literal)
end

# The loop over entries `1:n` of a destination whose body `cell` computes and
# stores one entry; storage an iteration allocates is released after it, as
# `_cpp_materialize` releases it.
function _cpp_entry_loop!(ctx, i, n, cell, value)
    mark = _cpp_loop_mark!(ctx, cell.lines, value.code)
    _cpp_line!(ctx, "for (int64_t $i = 1; $i <= $n; ++$i) {")
    append!(ctx.lines, "  " .* cell.lines)
    mark === nothing || push!(ctx.lines, "  " * _cpp_loop_release(mark))
    _cpp_line!(ctx, "}")
    nothing
end

# A matrix destination takes a matrix (whose extents are the destination's or
# 1) or a vector (a column: its length is the rows' or 1) as its right-hand
# side; a fused broadcast of arrays into a matrix is not translated.
function _cpp_broadcast_into_matrix!(ctx, destination, source, arrays)
    source isa _CppValue || _cpp_error(ctx, "a broadcast of arrays into a matrix is not translated yet; ",
        "a number, a matrix or a vector is")
    source.T <: Union{AbstractVector,AbstractMatrix} && eltype(source.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "`.=` of a ", source.T, " into a matrix is not translated yet")
    source = _cpp_matrix_operand!(ctx, source)
    copied = _cpp_name!(ctx, :broadcast_source)
    _cpp_line!(ctx, "auto $copied = rk_cpp::copy($(source.code));")
    rows, cols = _cpp_name!(ctx, :source_rows), _cpp_name!(ctx, :source_cols)
    if source.T <: AbstractMatrix
        _cpp_line!(ctx, "const int64_t $rows = rk_cpp::size($copied, int64_t(1));")
        _cpp_line!(ctx, "const int64_t $cols = rk_cpp::size($copied, int64_t(2));")
    else
        _cpp_line!(ctx, "const int64_t $rows = rk_cpp::length($copied);")
        _cpp_line!(ctx, "const int64_t $cols = 1;")
    end
    m, k = _cpp_name!(ctx, :destination_rows), _cpp_name!(ctx, :destination_cols)
    _cpp_line!(ctx, "const int64_t $m = rk_cpp::size($(destination.code), int64_t(1));")
    _cpp_line!(ctx, "const int64_t $k = rk_cpp::size($(destination.code), int64_t(2));")
    _cpp_guard!(ctx, "($rows != $m && $rows != 1) || ($cols != $k && $cols != 1)", 1,
                "std::invalid_argument(\"array could not be broadcast to match destination\")")
    E = eltype(destination.T)
    r, c = _cpp_name!(ctx, :destination_row), _cpp_name!(ctx, :destination_col)
    _cpp_line!(ctx, "for (int64_t $c = 1; $c <= $k; ++$c) {")
    _cpp_line!(ctx, "  for (int64_t $r = 1; $r <= $m; ++$r) {")
    cell = _cpp_subcontext(ctx)
    at = source.T <: AbstractMatrix ?
        "rk_cpp::at($copied, $rows == 1 ? 1 : $r, $cols == 1 ? 1 : $c)" :
        "rk_cpp::at($copied, $rows == 1 ? 1 : $r)"
    value = _CppValue(eltype(source.T) === Bool ? "static_cast<bool>($at)" : at, eltype(source.T))
    value.T <: E || (value = _cpp_value(cell, _cpp_call(cell, E, Any[value])))
    _cpp_store!(cell, destination.code, "$r, $c", value.code)
    append!(ctx.lines, "    " .* cell.lines)
    _cpp_line!(ctx, "  }")
    _cpp_line!(ctx, "}")
    nothing
end

function _cpp_character(ctx, character::Char)
    get!(ctx.helpers.cache, :character_runtime) do
        push!(ctx.helpers.definitions, raw"""
#ifndef REACTIVEKERNELS_CPP_CHARACTER_HPP
#define REACTIVEKERNELS_CPP_CHARACTER_HPP
namespace rk_cpp {
struct character {
  uint32_t bits;
  const char* representation;
  bool operator==(character other) const { return bits == other.bits; }
  bool operator!=(character other) const { return bits != other.bits; }
};
}
#endif
""")
        true
    end
    bits = string(reinterpret(UInt32, character); base = 10)
    representation = _cpp_string_literal(repr(character))
    _CppValue("rk_cpp::character{$(bits)U, $representation}", Char, false, character)
end

function _cpp_repr(ctx, value)
    value.T === Char || value.T in _CPP_INTEGER_TYPES || value.T === Bool || return nothing
    value.literal === nothing || return _cpp_literal(ctx, repr(value.literal))
    if value.T === Char
        return _CppValue("$(_cpp_backend_type(ctx, String))(($(value.code)).representation)", String)
    end
    if _cpp_is_portable(ctx)
        _cpp_line!(ctx, "static_cast<void>($(value.code));")
        text = _cpp_literal(ctx, "\$(repr(...))")
        return _CppValue(text.code, _CppMessageTemplate, false, text.literal)
    end
    _cpp_print_string_helpers!(ctx)
    printer = value.T <: Unsigned ? "repr_unsigned" : "print_string"
    _CppValue("rk_cpp::$printer($(value.code))", String)
end

function _cpp_print_string_helpers!(ctx)
    get!(ctx.helpers.cache, :print_string_runtime) do
        push!(ctx.helpers.definitions, _cpp_print_string_runtime())
        true
    end
end

# `"text $x more"`, a string Julia interpolates, and `string("text ", x, " more")`,
# the call Julia lowers it to: each value is computed in order, as Julia
# computes it. The exception runtime builds the message, each number printed as
# Julia's `print` prints it (a float's shortest digits that read back as it,
# "1.0e-5", "NaN"); the portable runtime reports an exception by its status
# alone, so its message keeps the authored text. Parts all known while
# translating are joined there, into a literal.
#
# `evaluate` gives each part's value: the translation of its source expression,
# or, for a call whose operands are translated already (`_cpp_string_call`),
# the operand as it is (as `_cpp_vector_literal`'s does).
function _cpp_interpolation(ctx, parts, evaluate = part -> _cpp_expr(ctx, part))
    pieces = String[]
    template = IOBuffer()
    known = true
    for part in parts
        value = part isa String ? nothing : _cpp_value(ctx, evaluate(part))
        text = value === nothing ? part : _cpp_known_text(value)
        if text !== nothing
            print(template, text)
            push!(pieces, _cpp_literal(ctx, text).code)
            continue
        end
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        known = false
        print(template, "\$(", part isa _CppValue ? "..." : part, ")")
        if _cpp_is_portable(ctx)
            # The template keeps the authored text, so any value may be
            # interpolated: it is computed, in order, and never printed.
            isempty(value.code) || _cpp_line!(ctx, "static_cast<void>($(value.code));")
            continue
        end
        _cpp_textual(value.T) || value.T in _CPP_SCALAR_TYPES || _cpp_error(ctx, "interpolating a ", value.T,
            " into a string is translated by the portable runtime, whose message keeps the authored text; ",
            "the exception runtime prints a number, a Boolean, a string or a symbol")
        name = _cpp_name!(ctx, :interpolated)
        _cpp_line!(ctx, "const auto $name = $(value.code);")
        push!(pieces, "rk_cpp::print_string($name)")
    end
    known && return _cpp_literal(ctx, String(take!(template)))
    if _cpp_is_portable(ctx)
        text = _cpp_literal(ctx, String(take!(template)))
        return _CppValue(text.code, _CppMessageTemplate, false, text.literal)
    end
    _cpp_print_string_helpers!(ctx)
    # The first piece is a `std::string`, so `+` appends each later one.
    _CppValue("(std::string() + " * join(pieces, " + ") * ")", String)
end
# The text Julia prints for a value known while translating, or `nothing`. A
# message template's literal is its authored text, not the computed one.
_cpp_known_text(value) = value.T !== _CppMessageTemplate && value.literal isa Union{String,Char,Integer} ?
    string(value.literal) : nothing

# `string(a, b, ...)` of operands translated already: a call in source is
# translated as the interpolation it is (`_cpp_expr`), and one operand, or a
# callee known only while translating (StanBlocks' `jcall(Val{:string}(), ...)`),
# arrives here. `string` of one text is that text, a `Symbol`'s its name.
function _cpp_string_call(ctx, args)
    if length(args) == 1
        value = _cpp_value(ctx, only(args))
        value.T === Symbol && return _CppValue(value.code, String)
        _cpp_textual(value.T) && return value
    end
    _cpp_interpolation(ctx, args, identity)
end

# `join(parts, delimiter, last)`, the text a message lists sizes or names with,
# such as StanBlocks' `join((string("`", s[1], "` = ", s[2]) for s in sites), ", ")`.
# The generator's clauses are the loops they stand for (a loop over a tuple
# visits its elements, whose number is part of its type). The exception runtime
# collects each element as `string` prints it, then joins them; the portable
# runtime keeps no computed text, so it runs the elements in order for their
# errors alone and the result is a message, as an interpolation's is. Julia
# evaluates the first clause's collection, then the delimiters, then the elements.
function _cpp_join(ctx, generator, delimiters)
    levels = Tuple{Any,Any}[]
    element = _cpp_comprehension_levels!(ctx, levels,
        Meta.isexpr(generator, :generator) ? _cpp_destructured_generator(generator) : generator)
    iterator, condition = first(levels)
    if !all(d -> d isa Union{String,Char,Symbol,QuoteNode,_CppValue}, delimiters)
        collection = gensym(:joined_collection)
        _cpp_statement!(ctx, Expr(:(=), collection, iterator.args[2]))
        levels[1] = (Expr(:(=), iterator.args[1], collection), condition)
    end
    separators = _CppValue[]
    for delimiter in delimiters
        value = _cpp_value(ctx, _cpp_expr(ctx, delimiter))
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        push!(separators, _cpp_string_call(ctx, Any[value]))
    end
    portable = _cpp_is_portable(ctx)
    parts = portable ? nothing : _cpp_name!(ctx, :joined_parts)
    portable || _cpp_line!(ctx, "std::vector<std::string> $parts;")
    body = Expr(:call, _CppJoinedPart(parts), Expr(:call, string, element))
    for (iterator, condition) in Iterators.reverse(levels)
        condition === nothing || (body = Expr(:if, condition, Expr(:block, body)))
        body = Expr(:for, iterator, Expr(:block, body))
    end
    _cpp_statement!(ctx, body)
    if portable
        message = _cpp_literal(ctx, "\$(join(...))")
        return _CppValue(message.code, _CppMessageTemplate, false, message.literal)
    end
    get!(ctx.helpers.cache, :join_strings_runtime) do
        push!(ctx.helpers.definitions, _cpp_join_strings_runtime())
        true
    end
    _CppValue("rk_cpp::join_strings(" * join([parts; (s.code for s in separators)...], ", ") * ")", String)
end
# The callee of one element of a `join`: it appends the text to the C++ vector
# named `parts`, or drops it in the portable runtime (`nothing`).
struct _CppJoinedPart
    parts::Union{String,Nothing}
end
function _cpp_joined_part!(ctx, f, text)
    _cpp_line!(ctx, f.parts === nothing ? "static_cast<void>($(text.code));" : "$(f.parts).push_back($(text.code));")
    _CppValue("", Nothing)
end
# Julia's `join`: `last` separates the final two parts.
_cpp_join_strings_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_JOIN_STRINGS_HPP
#define REACTIVEKERNELS_CPP_JOIN_STRINGS_HPP
namespace rk_cpp {
inline std::string join_strings(const std::vector<std::string>& parts, const std::string& delimiter,
                                const std::string& last) {
  std::string text;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) text += i + 1 == parts.size() ? last : delimiter;
    text += parts[i];
  }
  return text;
}
inline std::string join_strings(const std::vector<std::string>& parts, const std::string& delimiter = std::string()) {
  return join_strings(parts, delimiter, delimiter);
}
}
#endif
"""

# `a * b * ...` of strings, which Julia joins (`string(a, b, ...)`), such as a
# message split over lines, `"a positive " * "value for $n entries"`. Literals
# are joined while translating, into a literal. Otherwise the exception
# runtime joins the operands, each computed in order first, as Julia computes
# them; the portable runtime reports an exception by its status alone, so the
# result is a message that keeps the authored text, as an interpolation's
# does (`_cpp_interpolation`), with `$(...)` for a string known only at run
# time. Julia's `*` has no method for a string beside a number or a symbol.
function _cpp_string_product(ctx, args)
    values = _CppValue[]
    for arg in args
        value = _cpp_value(ctx, arg)
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        _cpp_julia_type(value.T) === String || _cpp_error(ctx, "`*` of a string and a ", value.T,
            " has no method in Julia, which joins only strings with `*`; interpolate the value instead: \"…\$(x)…\"")
        push!(values, value)
    end
    texts = [v.literal isa String ? v.literal : nothing for v in values]
    all(v -> v.T === String && v.literal isa String, values) && return _cpp_literal(ctx, join(texts))
    if _cpp_is_portable(ctx)
        for (value, text) in _zip(values, texts)
            text === nothing && !_cpp_is_local_name(ctx, value.code) &&
                _cpp_line!(ctx, "static_cast<void>($(value.code));")
        end
        text = _cpp_literal(ctx, join(something(t, "\$(...)") for t in texts))
        return _CppValue(text.code, _CppMessageTemplate, false, text.literal)
    end
    pieces = String[]
    for value in values
        if value.literal isa String || _cpp_is_local_name(ctx, value.code)
            push!(pieces, value.code)
        else
            name = _cpp_name!(ctx, :joined)
            _cpp_line!(ctx, "const std::string $name = $(value.code);")
            push!(pieces, name)
        end
    end
    # The first piece is a `std::string`, so `+` appends each later one.
    _CppValue("(std::string() + " * join(pieces, " + ") * ")", String)
end

# Julia's `print` of a number: an integer in decimal, a Boolean as `true` or
# `false`, and a float as `Base.Ryu.writeshortest` writes it for `print`: its
# shortest decimal digits that read back as the same float, in fixed notation
# when the decimal point falls after at most 6 and before at most 4 leading
# zeros (`123456.0`, `0.0001`), else as `d.ddde±x` (`1.0e6`, `1.0e-5`), with
# `NaN`, `Inf` and `-Inf` spelled out.
_cpp_print_string_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_PRINT_STRING_HPP
#define REACTIVEKERNELS_CPP_PRINT_STRING_HPP
#include <charconv>
namespace rk_cpp {
template<class T> std::string print_float(T x) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "Inf" : "-Inf";
  std::string text = std::signbit(x) ? "-" : "";
  if (x == 0) return text + "0.0";
  char buffer[64];
  const auto written = std::to_chars(buffer, buffer + sizeof buffer, std::fabs(x), std::chars_format::scientific);
  std::string digits;
  const char* p = buffer;
  for (; p != written.ptr && *p != 'e'; ++p) if (*p != '.') digits += *p;
  int exponent = 0;
  std::from_chars(p + 1 + (p[1] == '+'), written.ptr, exponent);
  const int olength = static_cast<int>(digits.size()), pt = exponent + 1, nexp = pt - olength;
  bool fixed = -4 < pt && pt <= 6;
  if (fixed && pt >= olength) {
    // Julia's `abs(mod(x + 0.05, 10^(pt - olength)) - 0.05) > 0.05`.
    double scale = 1;
    for (int k = 0; k < nexp; ++k) scale *= 10;
    double r = std::fmod(static_cast<double>(x) + 0.05, scale);
    if (r != 0 && (r < 0) != (scale < 0)) r += scale;
    if (std::fabs(r - 0.05) > 0.05) fixed = false;
  }
  if (fixed) {
    if (pt <= 0) return text + "0." + std::string(-pt, '0') + digits;
    if (pt >= olength) return text + digits + std::string(nexp, '0') + ".0";
    return text + digits.substr(0, pt) + "." + digits.substr(pt);
  }
  text += digits.substr(0, 1) + "." + (olength > 1 ? digits.substr(1) : std::string("0")) + "e";
  return text + std::to_string(pt - 1);
}
inline std::string print_string(const std::string& x) { return x; }
inline std::string print_string(bool x) { return x ? "true" : "false"; }
inline std::string print_string(double x) { return print_float(x); }
inline std::string print_string(float x) { return print_float(x); }
template<class T, typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value, int>::type = 0>
std::string print_string(T x) { return std::to_string(x); }
template<class Integer> std::string repr_unsigned(Integer value) {
  std::string text(2 + 2 * sizeof(Integer), '0');
  text[1] = 'x';
  for (auto index = text.size(); index > 2; value >>= 4)
    text[--index] = "0123456789abcdef"[value & 15];
  return text;
}
}
#endif
"""
