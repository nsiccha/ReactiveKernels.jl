# JAX source emission (todo `1l3nni7`; route: agent call `0rnbx63`).
#
# `jax_source` translates a planned program into a Python module whose
# function computes the plan's WANT values from its HAVE values with
# `jax.numpy`. The translation is structural: the plan is walked in execution
# order, an ordinary recipe becomes one assignment translated from its authored
# right-hand side, a plate becomes `jax.vmap` of its cell, a scan becomes
# `jax.lax.scan` of its step and a lazy branch becomes `jax.lax.cond` of its
# arms. Nothing is unrolled per element (`CONTRIBUTING.md`, "Preserve
# data-dependent iteration"), and sizes are read from the inputs, so one
# emitted module serves every data size of the same program. Gradients are
# `jax.grad` of the emitted callable; scalar derivative rules contribute
# activity-selected cuts of their mathematical graph. A construct the emitter cannot translate raises a
# `JAXEmissionError` naming the recipe and the construct.
#
# Conventions. Arrays keep Julia's dimension order (a Julia `n × p` matrix is
# an `(n, p)` array), and Julia's broadcasting, which aligns leading
# dimensions, is reproduced by padding trailing axes from the known ranks.
# Integer index data stay 1-based; the emitted code subtracts one where it
# indexes.

# An expression in a message reads as the author wrote it, without places in
# files and without names the compiler made.
_jax_message_part(part) = part
_jax_message_part(part::Expr) = _display_text(_jax_as_written(part))
_jax_error(message...) =
    throw(JAXEmissionError(_authored_names(string(map(_jax_message_part, message)...))))

# The target JAX requests are answered by (`Emission.emit`).
struct JAXTarget <: Emission.Target end
Emission.register_target!(:jax, JAXTarget())

# A translated value: its Python expression and the Julia type it stands for.
# `static` marks a value known while JAX traces the function (a literal, a
# shape, or arithmetic on those): Python control flow may branch on it.
#
# Ragged values. An array of arrays of different lengths (a ragged plate's
# per-group data) is a padded array, one row per group, whose `extent` is the
# Python expression of its lengths vector. Inside a cell, one group's padded
# vector has the scalar length as its `extent`. Padding repeats each row's last
# valid entry, so every padded slot holds a valid value: computations over it
# stay finite, and reductions mask by length.
# A reshaped block keeps its flat storage. Its extent is the pair of logical
# dimensions (`_JaxPackedMatrix`, jax_packed_matrices.jl).
#
# `limit` is a static upper bound of a data-dependent integer (a padded group
# vector's length is at most its padded size): loops run to it and arrays of
# that length are allocated at it. A packed matrix from a conditional also
# keeps the static bound on its row count for a matrix-vector product.
#
# `padded` records which Julia axes of an array of rank two or more its
# `extent` pads, as a bitmask (bit `k - 1` for axis `k`): a padded vector
# broadcast against a matrix pads the result's first axis, `I(n)` at a padded
# size both. Zero where no translation recorded them; a vector pads its one
# axis and an adjoint vector its second, by type (`_jax_padded_axes`).
# For a tuple, or a vector of tuples (a tuple-valued plate's values), whose
# `extent` is a tuple of its fields' lengths, `padded` records instead which
# fields have one (bit `k - 1` for field `k`, `_jax_padded_fields`): the
# others are `None` there, and no length at all.
#
# `origin` records where a data integer comes from (`_JaxOrigin`), so a loop
# over a range whose ends are entries of the prepared data has a static
# number of steps (`_jax_trip_bound`).
# The constructor converts a field only where it has another type (`_field`): a default
# constructor calls `convert(String, ::Any)`, which other packages extend, and loading
# one then drops the printer's compiled code. The structs below do the same.
struct _PyVal
    code::String
    T::Any
    static::Bool
    extent::String
    limit::String
    padded::Int
    origin::Any
    # A tuple's individual length expressions. Keeping them separate lets
    # projection retain a field's prepared-input provenance, even when other
    # fields have different ragged lengths. Empty for non-tuple values.
    field_extents::Tuple{Vararg{String}}
    _PyVal(code, @nospecialize(T), static, extent, limit, padded, @nospecialize(origin),
           field_extents) =
        new(_field(String, code), T, _field(Bool, static), _field(String, extent),
            _field(String, limit), _field(Int, padded), origin,
            _field(Tuple{Vararg{String}}, field_extents))
end
_PyVal(code::AbstractString, @nospecialize(T), static::Bool, extent::AbstractString,
       limit::AbstractString, padded::Int, origin) =
    _PyVal(String(code), T, static, String(extent), String(limit), padded, origin, ())
_PyVal(code::AbstractString, @nospecialize(T), static::Bool, extent::AbstractString,
       limit::AbstractString, padded::Int) =
    _PyVal(String(code), T, static, String(extent), String(limit), padded, nothing)
# An integer array of the prepared data, `prepared[key]` (`position ===
# nothing`), or an entry of one, `scale * prepared[key][position] + offset`:
# `position` is the gather's index code, or a token naming a plate cell's
# entry, and `scale` and `offset` static integers (`2 * n[i] + 1` of two
# interleaved reads per entry). Entries of two arrays at one position are
# entries of one record (`starts[r]:stops[r]`), so their difference is
# bounded by the arrays' largest difference, which `prepare_data` computes.
struct _JaxOrigin
    key::String
    position::Union{Nothing,String}
    offset::String
    path::String
    scale::String
    _JaxOrigin(key, position, offset, path, scale) =
        new(_field(String, key), _field(Union{Nothing,String}, position),
            _field(String, offset), _field(String, path), _field(String, scale))
end
_JaxOrigin(key::String, position::Union{Nothing,String}, offset::String, path::String = "") =
    _JaxOrigin(key, position, offset, path, "1")
# A data-only cell recipe that can be moved to prepare_data if a later loop
# needs a bound on its integer result. The existing host split does the work.
struct _JaxCellData
    plate::Int
    recipe::Int
end
# A traced integer of the prepared data, by its keys: a prepared integer
# scalar, or integer arithmetic of such scalars. A use that needs it while
# tracing records those keys (`_jax_static_scalar!`), and the module is
# emitted again with them as `StaticInt`s.
struct _JaxPreparedScalar
    keys::Vector{String}
end
# A record of the prepared data: a keyed record input, or the record at
# `path` (its Python indices, `[1][0]`) within one. An integer leaf read from
# it (`_jax_record_field`) is a prepared integer scalar like a top-level one,
# keyed by the record's key and the leaf's path (`d[0]`): traced in
# arithmetic, and once a use needs it while tracing, in the module's
# `static_scalars`, a `StaticInt` of the record `prepare_data` returns
# (`_host_static_record`). `static` and `traced` are the module's
# `static_scalars` and `dynamic_scalars`: a leaf read traced joins the latter,
# for the error-path fallback (`_jax_static_scalars_needed`).
struct _JaxPreparedRecord
    key::String
    path::String
    static::Set{String}
    traced::Set{String}
    _JaxPreparedRecord(key, path, static, traced) =
        new(_field(String, key), _field(String, path), _field(Set{String}, static), _field(Set{String}, traced))
end
# An integer array, including a ragged array of integer arrays. Bounds are
# computed over its prepared representation, not over a Julia exemplar.
_jax_integer_data(@nospecialize(T)) = T isa Type &&
    (T <: Integer || _stored_array(T) && _jax_integer_data(eltype(T)))
# Selecting a row keeps its original prepared array and records the row's
# position. A later scalar selection completes that position. This lets two
# ends in the same row/scan step share a span bound without confusing entries
# read from different rows.
function _jax_selected_origin(source::_PyVal, @nospecialize(T), position::String)
    o = source.origin
    o isa _JaxMatrixCells && return o.packed ? _jax_cell_matrix(o) : nothing
    o isa _JaxCellData && _jax_integer_data(T) && return o
    o isa _JaxOrigin && o.position === nothing && _jax_integer_data(T) || return nothing
    path = isempty(o.path) ? position : repr((o.path, position))
    T <: Integer ? _JaxOrigin(o.key, path, "0") : _JaxOrigin(o.key, nothing, "0", path)
end
# An element of a loop's or generator's range: at least `lo` and at most
# `hi`, its ends, so a range from or to it is bounded by theirs (`for s in
# starts[r]:t` with `t` of `starts[r]:stops[r]`, `for j in i:n` with `i` of
# `1:n`).
struct _JaxBetween
    lo::_PyVal
    hi::_PyVal
end
# The value whose static bounds bound `v` from below (above): the first
# (last) end of the range `v` is an element of, or `v` itself.
_jax_lower_end(v::_PyVal) = _jax_lower_end(v, v.origin)
_jax_upper_end(v::_PyVal) = _jax_upper_end(v, v.origin)
_jax_lower_end(v::_PyVal, origin) = v
_jax_upper_end(v::_PyVal, origin) = v
_jax_lower_end(v::_PyVal, origin::_JaxBetween) = _jax_lower_end(origin.lo)
_jax_upper_end(v::_PyVal, origin::_JaxBetween) = _jax_upper_end(origin.hi)
# Bounds known while tracing, including a padded length's interval. These
# are Python shape expressions, never the dimensions of an emission exemplar.
function _jax_static_integer_bounds(v::_PyVal)
    v.T isa Type && v.T <: Integer || return nothing
    v.static && return (v.code, v.code)
    if v.origin isa _JaxBetween
        lo, hi = _jax_lower_end(v), _jax_upper_end(v)
        lo.static && hi.static && return (lo.code, hi.code)
    end
    nothing
end
function _jax_integer_interval(v::_PyVal, lo::String, hi::String)
    origin = _JaxBetween(_PyVal(lo, Int, true), _PyVal(hi, Int, true))
    limit = !isempty(v.limit) ? v.limit : "max(" * hi * ", 0)"
    _PyVal(v.code, v.T, v.static, v.extent, limit, v.padded, origin, v.field_extents)
end
# A range element's index value `index`, between `lo` and `hi`.
_jax_range_index(index::AbstractString, lo::_PyVal, hi::_PyVal) =
    _PyVal(index, Int, false, "", "", 0, _JaxBetween(lo, hi))
_jax_with_origin(v::_PyVal, origin) =
    _PyVal(v.code, v.T, v.static, v.extent, v.limit, v.padded, origin, v.field_extents)
struct _JaxCallable{F}
    f::F
end
# Values assembled while translating retain their fields as translated values,
# not Julia exemplars. In particular, numeric closure captures remain inputs.
struct _JaxClosure <: Function
    F::Type
    captures::Vector{_PyVal}
    _JaxClosure(@nospecialize(F), captures) =
        new(_field(Type, F), _field(Vector{_PyVal}, captures))
end
# An anonymous function written in source (`i -> w[i]`, a desugared `do`
# block), carrying its lexical module and the outer locals and recipe captures
# it reads free. Like `_JaxClosure`, its captured runtime values are lifted
# into helper parameters when passed into module-level helpers or kernels.
struct _JaxLambda <: Function
    params::Vector{Symbol}
    param_types::Vector{Any}
    body::Any
    source_module::Module
    capture_names::Vector{Symbol}
    captures::Vector{_PyVal}
    source_captures::Any
    write_error::Union{Nothing,String}
    _JaxLambda(params, param_types, @nospecialize(body), source_module, capture_names,
               captures, @nospecialize(source_captures), write_error) =
        new(_field(Vector{Symbol}, params), _field(Vector{Any}, param_types), body,
            _field(Module, source_module), _field(Vector{Symbol}, capture_names),
            _field(Vector{_PyVal}, captures), source_captures,
            _field(Union{Nothing,String}, write_error))
end
struct _JaxAggregate
    T::Type
    fields::Vector{_PyVal}
    _JaxAggregate(@nospecialize(T), fields) =
        new(_field(Type, T), _field(Vector{_PyVal}, fields))
end
# `value.endpoint` of a `KernelObjectValue`: the endpoint's kernel over the
# value's parameters (`_kernel_object_value_endpoint`), called with the
# endpoint's own arguments.
struct _JaxKernelObjectEndpoint
    spec::KernelSpec
    parameters::Vector{_PyVal}
    _JaxKernelObjectEndpoint(spec, parameters) =
        new(_field(KernelSpec, spec), _field(Vector{_PyVal}, parameters))
end
# Field names are structural values, even after a Python local or helper
# renames their expression. This metadata never stores numerical values.
struct _JaxSymbols
    value::Union{Symbol,Tuple{Vararg{Symbol}}}
end
_jax_symbols(v::_PyVal) = v.origin isa _JaxSymbols ? v.origin : nothing
# A record's field metadata is structural, unlike the lengths carried beside
# its numerical leaves. An array of records also has its own mapped extent:
# padding on that axis must not be confused with padding inside a field.
struct _JaxRecordLayout
    fields::Vector{_PyVal}
    axis_extent::String
    padded_axes::Int
    _JaxRecordLayout(fields, axis_extent, padded_axes) =
        new(_field(Vector{_PyVal}, fields), _field(String, axis_extent),
            _field(Int, padded_axes))
end
_jax_callable_type(f) = Core.Typeof(f)
_jax_callable_type(f::_JaxClosure) = f.F
_jax_argument_type(v::_PyVal) = v.T isa _JaxCallable ? _jax_callable_type(v.T.f) :
    v.T isa _JaxAggregate ? v.T.T : v.T
_jax_translation_only(v::_PyVal) =
    v.T isa Union{_JaxCallable,_JaxAggregate,_JaxCellRows,_JaxPartitionKey,_JaxPartitionRows}
_PyVal(code::AbstractString, @nospecialize(T)) = _PyVal(String(code), T, false, "", "", 0)
_PyVal(code::AbstractString, @nospecialize(T), static::Bool) =
    _PyVal(String(code), T, static, "", "", 0)
_PyVal(code::AbstractString, @nospecialize(T), static::Bool, extent::AbstractString) =
    _PyVal(String(code), T, static, String(extent), "", 0)
_PyVal(code::AbstractString, @nospecialize(T), static::Bool, extent::AbstractString,
       limit::AbstractString) = _PyVal(String(code), T, static, String(extent), String(limit), 0)
_jax_static(v::_PyVal) = _PyVal(v.code, v.T, true, v.extent, v.limit, v.padded, v.origin, v.field_extents)
_jax_ragged(@nospecialize(T)) = _stored_array(T) && eltype(T) isa Type &&
    _stored_array(eltype(T))
_jax_nested_rows(@nospecialize(T)) = T isa Type &&
    T <: AbstractVector{<:AbstractVector{<:AbstractVector{<:Number}}}
function _jax_nested_eltype(@nospecialize(T))
    E = eltype(eltype(eltype(T)))
    _jax_dtype_name(E) == "object" && _jax_error("nested rows of unsupported JAX element type `", E, "`")
    E
end
# After selecting a group, both its row count and the length of each row
# still travel with the values. Helpers pass them as one lengths tuple.
_jax_group_rows(v::_PyVal) = _jax_ragged(v.T) && length(v.field_extents) == 2
_jax_length_pair(extent) = (_py_atom(extent) * "[0]", _py_atom(extent) * "[1]")
_jax_row_lengths(v::_PyVal) = _jax_group_rows(v) ? v.field_extents[2] : v.extent
function _jax_group_value(code, T, count, lengths, origin = nothing)
    levels = (count, lengths)
    _PyVal(code, T, false, "(" * join(levels, ", ") * ")", "", 0, origin, levels)
end
function _jax_extent(args)
    for a in args
        isempty(a.extent) || return a.extent
    end
    ""
end
# A padded vector's valid-entry mask, over the leading axis of its stored
# array: a vector of tuples is held as a Python tuple of columns, whose first
# column carries that axis (`_jax_mapped_array`).
_jax_mask(v::_PyVal) = "(jnp.arange(" * _py_atom(_jax_mapped_array(v)) * ".shape[0]) < " *
                       v.extent * ")"
# A vector or an adjoint (transposed) vector: stored as one 1-D array.
_jax_vector_like(@nospecialize(T)) = T isa Type && (T <: AbstractVector && _stored_array(T) ||
    T <: Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
               LinearAlgebra.Transpose{<:Any,<:AbstractVector}})
# The Julia axes a padded value's `extent` pads, as a bitmask: those recorded
# in `padded`, else a vector's one axis and an adjoint vector's second. Zero
# for a value that is not padded, a ragged value (its lengths pad each row),
# or an array whose padded axes no translation recorded.
function _jax_padded_axes(v::_PyVal)
    isempty(v.extent) && return 0
    v.padded == 0 || _jax_tuple_valued(v.T) || return v.padded
    T = v.T
    T isa Type && !_jax_ragged(T) || return 0
    T <: AbstractVector && return 1
    _jax_vector_like(T) && return 2
    0
end
# The padded axes of an elementwise combination of `args` (a broadcast aligns
# their leading axes, as `+` of equal shapes does): the union of theirs when
# one extent pads them all; zero (not recorded) when operands are padded by
# different extents or an operand's padded axes are not known.
function _jax_padded_union(args)
    axes = 0
    extent = ""
    for a in args
        isempty(a.extent) && continue
        m = _jax_padded_axes(a)
        m == 0 && return 0
        isempty(extent) || extent == a.extent || return 0
        extent = a.extent
        axes |= m
    end
    axes
end
# Operands padded along the same axes by different extents: two per-row
# arguments broadcast together (`(x .- m) ./ s` with `x` and `s` ragged rows
# of one cell), each with its own lengths. Julia's broadcast gives each such
# axis one length, the operands' length other than one (one when all are
# one). The operands are returned with that length as their common extent,
# `_rk_broadcast_length(...)` of their extents (sorted, so every combination
# of the same rows reads alike and combines again by string equality), an
# expression of their extents, valid wherever they are. Lengths Julia
# refuses to broadcast (two lengths other than one differ) raise its
# `DimensionMismatch` when the module runs. Operands padding
# different axes by different extents (`x .* s'`) need an extent per axis
# unless one axis has a common width. Without that width a broadcast
# records no padded axes and a reduction of it raises.
#
# An unpadded array beside them (`x .- M` with `x` a ragged row and `M` a
# matrix) has its own length along the padded axis, which Julia's broadcast
# length includes: a row of one entry is read against every row of `M`. That
# length joins the common extent, and each padded operand is read at it
# (`_rk_fit_length`), its single valid entry repeated. Operands padded along
# two axes by one extent keep that extent: an unpadded length along either
# axis must then be one or the extent itself, which the module checks.
const _JAX_BROADCAST_LENGTH = """
def _rk_broadcast_length(*lengths):
    # Julia's broadcast length along an axis its operands pad: the length
    # other than one, or one when every operand has length one.
    n = lengths[0]
    for m in lengths[1:]:
        n = jnp.where(n == 1, m, n)
    return n
"""
const _JAX_FIT_LENGTH = """
def _rk_fit_length(x, n, axis, *sizes):
    # A padded array beside unpadded arrays of `sizes` entries along its
    # padded axis: Julia's broadcast repeats a single entry along a longer
    # axis. The stored axis is read at that length, the last valid entry
    # repeated. The module has checked that `n` is that length or one.
    x = jnp.asarray(x)
    size = max(sizes)
    if size == 1:
        return x
    if x.shape[axis] == 0:
        return jnp.zeros(x.shape[:axis] + (size,) + x.shape[axis + 1:], dtype=x.dtype)
    return jnp.take(x, jnp.minimum(jnp.arange(size), jnp.maximum(n - 1, 0)), axis=axis)
"""
const _JAX_BROADCAST_CELL_AXIS = """
def _rk_broadcast_cell_axis(value: Any, shape: tuple) -> Any:
    def widen(x):
        rank = len(shape)
        return x if x.shape[:rank] == shape else jnp.broadcast_to(x, shape + x.shape[rank:])
    return jax.tree.map(widen, value)
"""
const _JAX_SAME_WIDTH = """
def _rk_same_width(rows, lengths, stretch=False):
    # Padded rows whose stored widths differ: each is widened to the widest,
    # its last valid entry repeated, as padding repeats it. Rows of one
    # stored width are returned as they are. With `stretch`, a row of one
    # entry stands beside longer ones: that entry fills it, since a running
    # sum or a store leaves other values after the end.
    width = max(row.shape[0] for row in rows)
    def widen(row, n):
        if row.shape[0] == width:
            return jnp.where(n == 1, row[:1], row) if stretch else row
        if row.shape[0] == 0:
            return jnp.zeros((width,), dtype=row.dtype)
        return row[jnp.minimum(jnp.arange(width), jnp.maximum(n - 1, 0))]
    return tuple(widen(row, n) for row, n in zip(rows, lengths))
"""
function _jax_broadcast_extent(ctx, extents)
    parts = String[]
    for extent in extents
        append!(parts, get(ctx.mod.helper_names, (:broadcast_length, extent), [extent]))
    end
    sort!(unique!(parts))
    name = _jax_helper!(ctx, "_rk_broadcast_length", _JAX_BROADCAST_LENGTH)
    extent = name * "(" * join(parts, ", ") * ")"
    ctx.mod.helper_names[(:broadcast_length, extent)] = parts
    extent
end
# An unpadded numeric array among a broadcast's operands, whose stored shape
# gives its length along each axis while tracing.
_jax_unpadded_array(a::_PyVal) = isempty(a.extent) && a.T isa Type &&
    a.T <: AbstractArray{<:Number} && !_jax_translation_only(a)
# The length of the unpadded array `a` along Julia axis `k`, as an expression
# of its stored shape; `nothing` for a known singleton axis. An adjoint
# vector is stored with its one axis, Julia's second. Broadcasting adjoints
# alone materializes the first axis, but it still has length one.
function _jax_unpadded_length(ctx, a::_PyVal, k::Int)
    _jax_adjoint_vector(a.T) &&
        return k == 2 ? "jnp.shape(" * a.code * ")[0]" : nothing
    k == 1 && _jax_has_fact(ctx, :single_row, a.code) && return nothing
    ndims(a.T) >= k ? "jnp.shape(" * a.code * ")[" * string(k - 1) * "]" : nothing
end
const _JAX_BROADCAST_MISMATCH = "DimensionMismatch: arrays could not be broadcast to a common size"
function _jax_common_extent(ctx, args::Vector{_PyVal}; unpadded::Bool = false, equal_sizes::Bool = false)
    ctx.host === nothing || return args
    padded = [a for a in args if !isempty(a.extent)]
    isempty(padded) && return args
    # In the common-column layout a table padded along its rows supplies
    # the width for a transposed vector. Fit that vector to the columns,
    # leaving only the table's row count for a subsequent gather. If the
    # table has just one column, the vector itself must fill the width.
    if unpadded && !equal_sizes && length(args) == length(padded) == 2 &&
       haskey(ctx.mod.helper_names, :common_matrix_columns)
        for (i, j) in ((1, 2), (2, 1))
            table = args[j]
            _jax_adjoint_vector(args[i].T) && table.T isa Type &&
                table.T <: AbstractMatrix{<:Number} && _jax_padded_axes(table) == 1 || continue
            row = _jax_bind!(ctx, :scale, args[i])
            width = _jax_unpadded_length(ctx, table, 2)
            n = row.extent
            valid = "(($n == $(row.code).shape[0]) if $width == 1 else (($n == 1) | ($n == $width)))"
            _jax_masked_check(ctx, _PyVal(valid, Bool), repr(_JAX_BROADCAST_MISMATCH *
                " (the broadcast needs a common column count)"))
            fit = _jax_helper!(ctx, "_rk_fit_length", _JAX_FIT_LENGTH)
            aligned = copy(args)
            aligned[i] = _PyVal("$fit($(row.code), $n, 0, $width)", row.T)
            return aligned
        end
    end
    several = length(_unique(a.extent for a in padded)) > 1
    masks = _unique(_jax_padded_axes(a) for a in padded)
    if !(length(masks) == 1 && only(masks) != 0)
        return args
    end
    axes = only(masks)
    # Unpadded arrays have their own lengths along the padded axes. A packed
    # row (`:chains`) is read by its own translation.
    beside = unpadded && ctx.mod.layout !== :chains &&
        all(a -> a.T isa Type && a.T <: AbstractArray{<:Number}, padded) ?
        findall(_jax_unpadded_array, args) : Int[]
    if !isempty(beside) && count_ones(axes) > 1
        # One extent pads two axes: an unpadded length along either must be
        # one or that extent, since the padded operands are not read wider.
        (several || equal_sizes) && return args
        extent = only(_unique(a.extent for a in padded))
        for i in beside, k in 1:2
            axes & (1 << (k - 1)) == 0 && continue
            n = _jax_unpadded_length(ctx, args[i], k)
            n === nothing && continue
            _jax_masked_check(ctx, _PyVal("((" * n * " == 1) | (" * n * " == " * extent * "))", Bool),
                repr(_JAX_BROADCAST_MISMATCH * " (an array padded along two axes is read at its own length)"))
        end
        return args
    end
    sizes = String[]
    if !isempty(beside)
        k = trailing_zeros(axes) + 1
        args = copy(args)
        for i in beside
            _jax_unpadded_length(ctx, args[i], k) === nothing && continue
            args[i] = _jax_bind!(ctx, :operand, args[i])
            push!(sizes, _jax_unpadded_length(ctx, args[i], k))
        end
        unique!(sizes)
    end
    several || !isempty(sizes) || return args
    # Array arithmetic has checked equality already. It still needs the
    # storage alignment below, since equal logical lengths can have different
    # padded widths.
    extent = first(padded).extent
    if !equal_sizes
        lengths = unique(vcat([a.extent for a in padded], sizes))
        extent = _jax_broadcast_extent(ctx, lengths)
        # The common extent names the sorted, distinct lengths that must
        # broadcast together. Each operand has already checked its own
        # lengths, so (x .* y) .- y needs only the first check of x and y
        # in the same scope under the same guards.
        message = repr(_JAX_BROADCAST_MISMATCH)
        _jax_check_once!(ctx, extent, message) do
            valid = join(("(($n == $extent) | ($n == 1))" for n in lengths), " & ")
            _jax_masked_check(ctx, _PyVal(valid, Bool), message)
        end
    end
    # Padded vectors may also be stored with different widths (a window of
    # one row beside another row of its length): each is widened to the
    # widest, as padding does, before JAX broadcasts their storage.
    codes = Dict{String,String}()
    if all(a -> a.T isa Type && a.T <: AbstractVector{<:Number}, padded)
        rows = _unique((a.code, a.extent) for a in padded)
        widened = _jax_fresh(ctx, :rows)
        _jax_emit!(ctx, widened * " = " * _jax_helper!(ctx, "_rk_same_width", _JAX_SAME_WIDTH) *
            "((" * join((first(r) for r in rows), ", ") * ",), (" *
            join((last(r) for r in rows), ", ") * ",)" * (several && !equal_sizes ? ", True)" : ")"))
        for (k, row) in enumerate(rows)
            codes[first(row)] = widened * "[" * string(k - 1) * "]"
        end
    end
    # Beside an unpadded array each padded operand is read at the broadcast
    # length along its padded axis.
    fit = isempty(sizes) ? "" : _jax_helper!(ctx, "_rk_fit_length", _JAX_FIT_LENGTH)
    function read(a)
        code = get(codes, a.code, a.code)
        isempty(sizes) && return code
        axis = _jax_vector_like(a.T) ? 0 : trailing_zeros(axes)
        fit * "(" * code * ", " * a.extent * ", " * string(axis) * ", " * join(sizes, ", ") * ")"
    end
    _PyVal[isempty(a.extent) ? a : _PyVal(read(a), a.T, a.static, extent, "",
                                    a.padded, a.origin, a.field_extents)
     for a in args]
end
# A vector's adjoint or transpose, stored as the vector's one axis.
_jax_adjoint_vector(@nospecialize(T)) = _jax_vector_like(T) && !(T <: AbstractVector)
# An adjoint vector as the matrix of one row it is, stored with both axes and
# padded along its second, as the vector is along its one. What reads it as a
# matrix (an entry `x'[1, j]`, a size, a concatenation, a broadcast of adjoint
# vectors alone) takes this form; beside another array in a broadcast the one
# stored axis already aligns as the row (NumPy aligns trailing axes).
_jax_row_matrix(x::_PyVal) = _PyVal(_py_atom(x.code) * "[None, :]", Matrix{eltype(x.T)},
    x.static, x.extent, x.limit, isempty(x.extent) ? 0 : 2)
_jax_row_matrices(args::Vector{_PyVal}) =
    _PyVal[_jax_adjoint_vector(a.T) ? _jax_row_matrix(a) : a for a in args]
# A broadcast's operands, when its arrays are adjoint vectors alone
# (`f.(x')`, `clamp.(x', lo', hi')`, `2 .* x'`): Julia's result is a matrix
# of one row, and NumPy's over their stored axes would be a vector, so each
# broadcasts as its row.
_jax_only_adjoint_vectors(args::Vector{_PyVal}) =
    any(a -> _jax_adjoint_vector(a.T), args) &&
    !any(a -> _jax_rank(a.T) > 0 && !_jax_adjoint_vector(a.T), args)
# The padded axes an elementwise function of `x` keeps: `x`'s, unless `x` is
# an adjoint vector, whose result (typed a matrix) is stored with one axis.
_jax_padded_like(x::_PyVal) = _jax_adjoint_vector(x.T) ? 0 : _jax_padded_axes(x)
# The padded axes of a broadcast of rank `R` over `args`. Its stored array
# has all `R` axes: adjoint vectors alone broadcast as rows
# (`_jax_row_matrices`), and beside another array that array has them.
_jax_broadcast_padded(args, R::Int) = R >= 2 ? _jax_padded_union(args) : 0
# An elementwise result over arrays of one shape (`A + B`, `-A`, `c * A`)
# keeps their padded axes.
function _jax_elementwise_result(f, args::Vector{_PyVal}, code::AbstractString)
    v = _jax_result(f, args, code)
    _jax_is_array(v.T) && !_jax_vector_like(v.T) || return v
    # A package's elementwise translation can operate on the flat buffer.
    # Keep its shape so the next operation still sees the logical matrix.
    packed = findfirst(_jax_packed_matrix, args)
    if packed !== nothing
        x = args[packed]
        all(a -> !_jax_is_array(a.T) || _jax_packed_matrix(a) && a.extent == x.extent, args) ||
            _jax_error("an elementwise result without a common packed shape")
        return _jax_packed_result(v.code, v.T, x, args)
    end
    _PyVal(v.code, v.T, v.static, v.extent, v.limit, _jax_padded_union(args))
end
# The valid-entry mask of a padded array over its padded axes `axes` (a
# subset of `_jax_padded_axes(x)`), shaped to broadcast against the stored
# array; `nothing` when its padded axes are not known. `x` is read once per
# axis, so a caller binds it to a name first.
function _jax_padded_mask(x::_PyVal, axes::Int = _jax_padded_axes(x))
    axes == 0 && return nothing
    _jax_packed_matrix(x) && return _jax_mask(_jax_packed_vector(x))
    _jax_vector_like(x.T) && return _jax_mask(x)
    R = _jax_rank(x.T)
    parts = String[]
    for k in 1:R
        axes & (1 << (k - 1)) == 0 && continue
        push!(parts, "(jnp.arange(" * _py_atom(x.code) * ".shape[" * string(k - 1) * "]) < " *
                     x.extent * ")[" * join((j == k ? ":" : "None" for j in 1:R), ", ") * "]")
    end
    join(parts, " & ")
end
# The code of `v` as a reduction reads it: a padded array's padding replaced
# by the reduction's identity `neutral`. An array whose padded axes are not
# known is read whole, as before they were recorded; `_jax_padded_reduced`
# refuses it instead.
function _jax_masked(v::_PyVal, neutral::AbstractString)
    isempty(v.extent) && return v.code
    mask = _jax_vector_like(v.T) ? _jax_mask(v) : _jax_padded_mask(v)
    mask === nothing && return v.code
    "jnp.where(" * mask * ", " * v.code * ", " * neutral * ")"
end
# `v` (an array) as a whole-array reduction reads it, padding replaced by
# `neutral`; a padded array whose padded axes are not known raises, since
# reading its padding as entries gives a wrong value.
function _jax_padded_reduced(ctx, f, v::_PyVal, neutral::AbstractString)
    isempty(v.extent) && return v.code
    if _jax_vector_like(v.T) || !_jax_is_array(v.T)
        # A `:chains` cell's row can be a lazy `_RKChainRow` (an elementwise
        # map of one, `sum(abs2, r .- m)`), which `jnp.where` does not take:
        # read it into array storage first.
        if ctx.host === nothing && ctx.mod.layout === :chains
            _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
            v = _jax_bind!(ctx, :row, _PyVal("_rk_vcat_tail(" * v.code * ")", v.T, v.static,
                v.extent, v.limit, v.padded, v.origin, v.field_extents))
        end
        return "jnp.where(" * _jax_mask(v) * ", " * v.code * ", " * neutral * ")"
    end
    _jax_padded_axes(v) == 0 && _jax_error("`", f, "` of a padded `", v.T,
        "` whose padded axes are not known", _jax_where(ctx))
    x = _jax_bind!(ctx, :padded, v)
    "jnp.where(" * _jax_padded_mask(x) * ", " * x.code * ", " * neutral * ")"
end
# The identity that the reduction `f` of `x`'s entries reads in place of padding
# or masked entries: `float`, the one it reads among floats, unless the entries
# are integers or `Bool`s. Beside those a float identity would make JAX's value
# a float, its default float (float64 under 64-bit mode), where Julia's is an
# integer; a float32 module's lazy branch or loop then refuses it beside a
# float32 value. `maximum` and `minimum` of integers take the bounds of the
# entries' dtype, which reads `x` again: it is a name there.
function _jax_reduction_identity(f, x::_PyVal, float::AbstractString)
    x.T isa Type && x.T !== Union{} || return float
    E = _jax_eltype(x.T)
    E isa Type && E <: Integer || return float
    f === sum && return "0"
    f === prod && return "1"
    f === maximum || f === minimum || return float
    E === Bool && return f === maximum ? "False" : "True"
    "jnp.iinfo(jnp.result_type(" * x.code * "))." * (f === maximum ? "min" : "max")
end

# The static (while tracing) total length of the rows, plus any scalar prefix
# added to every row. Only the count crosses a helper boundary. A prepared input also has
# the `positions` of its entries among its padded rows, which are `width` entries long.
struct _JaxFlatRows
    total::String
    prefix::Int
    positions::String
    width::String
    _JaxFlatRows(total, prefix, positions = "", width = "") =
        new(_field(String, total), _field(Int, prefix), _field(String, positions), _field(String, width))
end
# The length of a `vcat` by its parts: how many numbers it joins, the stored
# lengths of its unpadded vectors, and the lengths of its padded rows.
struct _JaxJoinedLength
    numbers::Int
    widths::Vector{String}
    rows::Vector{String}
    _JaxJoinedLength(numbers, widths, rows) =
        new(_field(Int, numbers), _field(Vector{String}, widths),
            _field(Vector{String}, rows))
end

# A one-dimensional plate with a pure numeric cell. A scan over the same
# operation axis can call this cell at a requested index, keeping small shared
# tables outside the scan without expanding their gathered entries over time.
struct _JaxPlateCell
    name::String
    args::Vector{String}
    mapped::BitVector
    axis_inputs::Vector{ValueId}
    record_reads::Vector{Tuple{Int,Int}}
    _JaxPlateCell(name, args, mapped, axis_inputs, record_reads) =
        new(_field(String, name), _field(Vector{String}, args), _field(BitVector, mapped),
            _field(Vector{ValueId}, axis_inputs),
            _field(Vector{Tuple{Int,Int}}, record_reads))
end

struct _JaxScanRowRead
    token::String
    table::_PyVal
    index::String
    guard::String
    fallback::String
    checked_fallback::Bool
    # What the read's own bounds check holds for at its program point, masked
    # by the data guards in force there, for a step whose other checks keep
    # a hoisted row's check in place (`_jax_scan_row_inputs!`); `nothing`
    # where no check can be emitted there.
    step_held::Union{Nothing,String}
    _JaxScanRowRead(token, table, index, guard, fallback, checked_fallback, step_held) =
        new(_field(String, token), _field(_PyVal, table), _field(String, index),
            _field(String, guard), _field(String, fallback), _field(Bool, checked_fallback),
            _field(Union{Nothing,String}, step_held))
end

# `stacked` names, for each uniform record table a step reads one row of, the
# array of its columns that is built once before the scan
# (`_jax_scan_stacked_table!`). A lowering that reads rows another way leaves
# it out.
struct _JaxScanRowInputs
    tables::Set{String}
    sequences::Dict{String,_PyVal}
    reads::Vector{_JaxScanRowRead}
    padded::Bool
    direct_bounds::Union{Nothing,Vector{Tuple{String,String,String}}}
    stacked::Union{Nothing,Dict{String,String}}
end
_JaxScanRowInputs(tables, sequences, reads; padded = false, direct_bounds = nothing, stacked = nothing) =
    _JaxScanRowInputs(tables, sequences, reads, padded, direct_bounds, stacked)

struct _JaxPrefixChecks
    ports::Dict{String,Tuple{_PyVal,Bool}}
    lengths::Dict{String,String}
    guards::Vector{String}
end

# Row reads whose table and selector are already inputs to a padded plate
# cell. Only a read under the cell's own activity guard can move to its entry.
struct _JaxGuardedCellRows
    tables::Set{_PyVal}
    selectors::Set{String}
    active::String
    bindings::Vector{Pair{String,String}}
end

# One Python function body under construction. `links` maps an input of a
# nested plan (a branch arm's, a plate cell's unmapped argument) to the
# `(plan, value)` of the enclosing plan it is the same value as, so the
# stable rewrites find that value's definition (`_stable_definition`).
# `flat_positions` maps a ragged value's lengths expression to its static
# flat size, from a prepared input or a broadcast of prepared row lengths.
# `carried` names the outer locals a branch arm's body leaves through its
# branch (`_jax_if`), which a helper's writeback may rebind there.
mutable struct _JaxScope
    lines::Vector{String}
    indent::Int
    used::Set{String}
    values::Dict{ValueId,_PyVal}
    parent::Union{Nothing,_JaxScope}
    links::Dict{ValueId,Any}
    hints::Dict{ValueId,Symbol}
    named_hints::Dict{Symbol,Symbol}
    flat_positions::Dict{String,_JaxFlatRows}
    # The length of a `vcat` with padded rows inside a plate cell, by its
    # parts, before the plate substitutes its arguments and can identify which
    # prepared inputs own those rows.
    joined_lengths::Dict{String,_JaxJoinedLength}
    # Device names of prepared integer vectors and row lengths, and the
    # selected row lengths, selector and logical number of selectable rows.
    prepared_keys::Dict{String,String}
    chain_layouts::Dict{String,String}
    selected_lengths::Dict{String,NTuple{3,String}}
    carried::Set{Symbol}
    plates::Dict{ValueId,_JaxPlateCell}
    # Branches and scalar helpers retain the current step's indexed reads.
    # A nested data loop gets its own scope to avoid repeating a cell there.
    scan_reads::Dict{String,_JaxPlateCell}
    # A plate cell emitted with plate layouts (`jax_layout.jl`): the name of
    # its argument holding the widths its row reads are cut to, and each such
    # read's lengths and selector as the cell names them.
    row_width_param::String
    row_widths::Vector{Tuple{String,String}}
    scan_rows::Union{Nothing,_JaxScanRowInputs}
    guarded_rows::Union{Nothing,_JaxGuardedCellRows}
    prefix_checks::Union{Nothing,_JaxPrefixChecks}
    # A record gather at entry to this scope, before any statements. A
    # conditional can share it if both of its arms start with the same read.
    first_record::Union{Nothing,@NamedTuple{name::String, expression::String}}
    # Cell inputs that a guarded scalar expression may read before its branch.
    scalar_parameters::Union{Nothing,Set{Symbol}}
    conditional_arm::Bool
    # The guarded scalar calls this cell computes before its branches: each
    # call, the guards of the cells it is computed for, and the local holding
    # it (`_jax_guarded_scalar`).
    shared_scalars::Vector{@NamedTuple{call::String, guards::Vector{String}, name::String}}
    # The argument and broadcast checks this scope has emitted, with the position
    # and text of their lines (`_jax_check_once!`).
    checked::Dict{String,Tuple{Int,Vector{String}}}
end
_JaxScope(parent::Union{Nothing,_JaxScope} = nothing; same_step::Bool = false) =
    _JaxScope(String[], 1, parent === nothing ? Set{String}() : copy(parent.used),
              Dict{ValueId,_PyVal}(), parent, Dict{ValueId,Any}(), Dict{ValueId,Symbol}(),
              parent === nothing ? Dict{Symbol,Symbol}() : parent.named_hints,
              parent === nothing ? Dict{String,_JaxFlatRows}() : copy(parent.flat_positions),
              parent === nothing ? Dict{String,_JaxJoinedLength}() : copy(parent.joined_lengths),
              parent === nothing ? Dict{String,String}() : parent.prepared_keys,
              parent === nothing ? Dict{String,String}() : copy(parent.chain_layouts),
              Dict{String,NTuple{3,String}}(),
              Set{Symbol}(), Dict{ValueId,_JaxPlateCell}(),
              same_step ? parent.scan_reads : Dict{String,_JaxPlateCell}(),
              "", Tuple{String,String}[],
              same_step ? parent.scan_rows : nothing, nothing, nothing, nothing, nothing, false,
              @NamedTuple{call::String, guards::Vector{String}, name::String}[],
              Dict{String,Tuple{Int,Vector{String}}}())
# The `flat_positions` entry of the lengths of cells that each fill their stored
# rows: a plate's cells returning vectors whose length the cell's own expression
# fixes (`vcat(a, b)` of scalars), or matrices of a fixed shape. Every stored
# entry is valid, so their flattening reads the rows in order, and a later
# plate reads each cell as a dense array. It is translation-time knowledge, not
# a Python value: nothing emits it, and a helper receives it without an argument.
const _JAX_FULL_ROWS = _JaxFlatRows("", 0)

# An authored lexical region of an otherwise transparent graph. The authoring
# frontend supplies its explicit boundary and names; RK owns the graph cut and
# the executable Python callable. This metadata does not change native plans.
struct _JaxSourceRegion
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    names::Dict{Symbol,Symbol}
    doc::String
end

# The whole module: its helper definitions and module-level constants.
mutable struct _JaxModule
    layout::Symbol
    helpers::Vector{String}
    helper_names::_AnyTable
    used::Set{String}
    counter::Int
    # Python raises reached while tracing, distinct from the checks that
    # run on the device. A vectorized call can reach one even with no lanes.
    trace_raises::Int
    # Why `prepare_data` leaves a data-only recipe (by id in the functions'
    # graph, `host_graph`) to the functions: its host translation's error.
    host_reasons::Dict{Int,JAXEmissionError}
    host_graph::Any
    # The names `jax_source`'s `definitions` give a value of: a data-only
    # recipe of one of them that neither side translates takes its value from
    # the definition instead (`_JaxPromote`).
    host_definitions::Set{Symbol}
    # The module those definitions' globals resolve in (`jax_source`'s
    # `definitions_module`).
    definitions_module::Module
    # Why `prepare_data` leaves a plate cell's data-only recipe to the
    # functions, by (plate recipe id, cell recipe id) (`_jax_cell_split`,
    # jax_host.jl).
    cell_reasons::Dict{Tuple{Int,Int},JAXEmissionError}
    cell_data::Set{Tuple{Int,Int}}
    # The recipes being emitted, outermost first, each with its plan; and for
    # an emission error, that chain where it was raised (`_jax_plan_recipe!`).
    path::Vector{Tuple{Plan,Recipe}}
    # (`IdDict` converts what it stores, with a method that StaticArrays
    # extends, so its values are typed where they are read.)
    failure_paths::IdDict{Any,Any}
    regions::Vector{_JaxSourceRegion}
    # The prepared integer scalars this emission keeps static (`StaticInt`);
    # those `prepare_data` returns traced, those the functions read traced,
    # and those a use needed while tracing (`_jax_static_scalar!`,
    # `_JaxStaticScalars`).
    static_scalars::Set{String}
    traced_entries::Set{String}
    dynamic_scalars::Set{String}
    scalar_demands::Set{String}
end
_JaxModule(layout::Symbol = :default) = _JaxModule(layout, String[], _AnyTable(), Set{String}(), 0, 0,
                          Dict{Int,JAXEmissionError}(), nothing, Set{Symbol}(), Main,
                          Dict{Tuple{Int,Int},JAXEmissionError}(), Set{Tuple{Int,Int}}(),
                          Tuple{Plan,Recipe}[],
                          IdDict{Any,Any}(), _JaxSourceRegion[],
                          Set{String}(), Set{String}(), Set{String}(), Set{String}())

# Translation state: the module, the current function scope, the current
# recipe (for messages) and the module that resolves its source's globals.
# `host` is `nothing` for JAX code and the host state (`jax_host.jl`) for the
# NumPy code of `prepare_data`.
# `target` is the expression being bound to an authored name and that name
# (`_jax_with_target`), or `nothing`.
mutable struct _JaxContext
    mod::_JaxModule
    scope::_JaxScope
    recipe::Any
    source_module::Module
    locals::Dict{Symbol,_PyVal}
    captures::Any
    traced_branches::Int
    host::Any
    target::Any
    # Locals a conditional assigns on only some of its paths, each with the
    # scope the conditional is in (`_jax_branch_locals!`); a function body
    # translated has its own.
    unbound::Dict{Symbol,_JaxScope}
    # The context this one translates for, or `nothing`: a helper's body (a
    # module-level function, a rule's, a probe's) is translated while its
    # caller waits at the call, in the scope it is in then. A helper named
    # now must not be any of their locals (`_jax_named_function`).
    caller::Union{Nothing,_JaxContext}
end
_JaxContext(mod, scope, recipe, source_module, locals, captures; caller = nothing) =
    _JaxContext(mod, scope, recipe, source_module, locals, captures, 0, nothing, nothing,
                Dict{Symbol,_JaxScope}(), caller)

# A value known while the code runs its Python control flow: a static value
# under JAX, any value on the host.
_jax_known(ctx::_JaxContext, v::_PyVal) = ctx.host !== nothing || v.static

_jax_where(ctx::_JaxContext) = ctx.recipe isa Recipe ?
    " in recipe `" * _authored_recipe_line(ctx.recipe) * "`" : ""

_jax_emit!(ctx::_JaxContext, line::AbstractString) =
    push!(ctx.scope.lines, "    "^ctx.scope.indent * line)

# A fresh Python identifier derived from `hint`.
# Names follow the program's structure alone (`_stable_generated_name`), so one
# declaration emits one module text.
_jax_stable_name(hint) = _stable_generated_name(hint)
# The naming rules are the core's (`Emission.python_identifier`), for packages
# that write Python themselves.
const _JAX_RESERVED = Emission.PYTHON_RESERVED
const _jax_identifier = Emission.python_identifier
const _jax_param_name = Emission.python_parameter

# A generated module-level helper's name: an identifier with one leading
# underscore, so the module's public names are its documented functions
# alone. It drops an `rk_` prefix (`_standardized`): the fixed helpers own the
# `_rk_` names (`_rk_isequal` and its host twin `_rk_isequal_np`), which they
# take without consulting `used`, so a generated `_rk_isequal_np` shadowed
# one and recursed.
function _jax_private_identifier(used::Set{String}, hint)
    base = replace(_jax_identifier(Set{String}(), hint), r"^rk_" => "")
    candidate = "_" * base
    n = 1
    while candidate in used
        n += 1
        candidate = string("_", base, "_", n)
    end
    push!(used, candidate)
    candidate
end

# A data value's key at the module's data interface: `prepare_data`'s keyword
# and the dict it returns, `**prepared`, and the metadata (`DATA`, `INPUTS`,
# `PREPARED`, `UNTRANSLATED`). It is the value's own name when that is an
# identifier, also one Python reserves (`class`, `lambda`, `id`): only the
# Python local that holds it is respelled (`_jax_param_name`), so a caller
# binds the data by the names the model reads (snag jax-source-renam-c36033de).
# A name that is no identifier (a submodel's `r.g`) takes a fresh one (`r_g`).
function _jax_key_name(used::Set{String}, name; stable::Bool = true)
    text = stable ? _jax_stable_name(name) : String(Symbol(name))
    if occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text) && !(text in used)
        push!(used, text)
        return text
    end
    _jax_identifier(used, name)
end

# A helper may be emitted after locals of the functions that call it. A local
# avoids every module name given before it (`_jax_fresh`); a helper avoids the
# module's names and the locals of every function that can call it, so no
# local shadows a callable. Those functions are the one being translated, the
# ones its scope is nested in, and each caller waiting for it (`caller`), at
# the scope its call is in: a guarded helper's variant named for one call can
# be called by a later one (snag reactivekernels-cb4072bb).
function _jax_named_function(ctx::_JaxContext, hint; private::Bool = false)
    used = copy(ctx.mod.used)
    c = ctx
    while c !== nothing
        s = c.scope
        while s !== nothing
            union!(used, s.used)
            s = s.parent
        end
        c = c.caller
    end
    name = private ? _jax_private_identifier(used, hint) : _jax_identifier(used, hint)
    push!(ctx.mod.used, name)
    name
end

function _jax_body_hint(ctx, recipe, suffix)
    value = first(recipe.outputs)
    name = get(ctx.scope.hints, value.id, value.name)
    Symbol(get(ctx.scope.named_hints, name, name), :_, suffix)
end

function _jax_fresh(ctx::_JaxContext, hint)
    hint = get(ctx.scope.named_hints, Symbol(hint), hint)
    name = _jax_identifier(union(ctx.scope.used, ctx.mod.used), hint)
    push!(ctx.scope.used, name)
    name
end

# Bind `value` to a Python local holding `v`; a plain name is reused, and a
# type or callable value (`Val{2}` of a lowered literal power) exists only
# while translating.
function _jax_bind!(ctx::_JaxContext, hint, v::_PyVal)
    v = _jax_closed_binding!(ctx, hint, v)
    (_jax_translation_only(v) || occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", v.code)) && return v
    name = _jax_fresh(ctx, hint)
    _jax_emit!(ctx, name * " = " * v.code)
    _jax_bound_alias!(ctx, name, v)
    ctx.host === nothing || _host_note_holder!(ctx.host, name, v)
    _PyVal(name, v.T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end

# A recipe can supply a function or type directly or in a tuple such as
# `(abs, sum(x))`. Keep placeholders like `<function abs>` in the translator
# and bind each runtime field once. The function `:` has valid Python code, `None`.
_jax_placeholder(v::_PyVal) = startswith(v.code, '<') ? _jax_closed_callable(v) : nothing
_jax_holds_placeholder(v::_PyVal) = v.origin isa _JaxRecordLayout &&
    _any_of(f -> _jax_placeholder(f) !== nothing || _jax_holds_placeholder(f), v.origin.fields)
function _jax_closed_binding!(ctx::_JaxContext, hint, v::_PyVal)
    closed = _jax_placeholder(v)
    closed === nothing || return closed
    !_jax_translation_only(v) && _jax_holds_placeholder(v) || return v
    fields = _PyVal[_jax_bind!(ctx, hint, f) for f in v.origin.fields]
    _PyVal("<record>", _JaxAggregate(v.T, fields), _all_of(f -> f.static, fields))
end

# --- types and ranks ----------------------------------------------------------------

# A record array (`_record_array`) is the tuple of its fields, not entries.
_jax_rank(@nospecialize(T)) = _stored_array(T) ? ndims(T) : 0
_jax_is_array(@nospecialize(T)) = _stored_array(T)
# A logical index: an array of `Bool`s (`BitVector`, `Vector{Bool}`).
_jax_logical(@nospecialize(T)) = _jax_is_array(T) && eltype(T) === Bool
_jax_is_scalar(@nospecialize(T)) = T isa Type && T <: Number
_jax_eltype(@nospecialize(T)) = _stored_array(T) ? eltype(T) : T

function _jax_return_type(f, argtypes)
    f isa _JaxLambda && return Any
    types = _any_of(T -> T === _JaxLambda, argtypes) ?
        Any[T === _JaxLambda ? Function : T for T in argtypes] : argtypes
    T = try
        Core.Compiler.return_type(Tuple{_jax_callable_type(f), types...})
    catch
        Any
    end
    T
end

# --- Python operator precedence ---------------------------------------------------
#
# Infix expressions are printed with only the parentheses Python's grammar
# needs. An operand's precedence is that of its loosest operator outside
# brackets; an atom (a name, a literal, a call, a subscript) binds tightest.

const _PY_PRECEDENCE = Dict{String,Int}(
    "if" => 1, "or" => 2, "and" => 3, "not" => 4,
    "<" => 5, ">" => 5, "<=" => 5, ">=" => 5, "==" => 5, "!=" => 5, "is" => 5,
    "|" => 6, "^" => 7, "&" => 8, "+" => 10, "-" => 10,
    "*" => 11, "/" => 11, "@" => 11, "//" => 11, "%" => 11,
    "unary" => 12, "**" => 13)
const _PY_ATOM = 100

function _py_precedence(code::AbstractString)
    lowest = _PY_ATOM
    depth = 0
    quote_char = nothing
    previous = :start   # what precedes position i: :start, :operand or :operator
    chars = collect(code)
    i = 1
    while i <= length(chars)
        c = chars[i]
        if quote_char !== nothing
            c == '\\' && (i += 2; continue)
            c == quote_char && (quote_char = nothing; previous = :operand)
            i += 1; continue
        end
        if c == '"' || c == '\''
            quote_char = c; i += 1; continue
        end
        if c in ('(', '[', '{')
            depth += 1; i += 1; continue
        elseif c in (')', ']', '}')
            depth -= 1; previous = :operand; i += 1; continue
        end
        if depth == 0
            two = i < length(chars) ? string(c, chars[i + 1]) : ""
            if two in ("**", "<=", ">=", "==", "!=", "//")
                lowest = min(lowest, _PY_PRECEDENCE[two]); previous = :operator; i += 2; continue
            elseif c == '-' || c == '+'
                lowest = min(lowest, previous === :operand ? 10 : 12)
                previous = :operator; i += 1; continue
            elseif c in ('*', '/', '@', '%', '<', '>', '|', '^', '&')
                lowest = min(lowest, _PY_PRECEDENCE[string(c)]); previous = :operator; i += 1; continue
            elseif isletter(c) || c == '_'
                j = i
                while j <= length(chars) && (isletter(chars[j]) || isdigit(chars[j]) || chars[j] == '_')
                    j += 1
                end
                word = String(chars[i:j-1])
                if word in ("if", "else", "or", "and", "not", "is", "in", "lambda")
                    lowest = min(lowest, get(_PY_PRECEDENCE, word, 1)); previous = :operator
                else
                    previous = :operand
                end
                i = j; continue
            end
        end
        isspace(c) || (previous = :operand)
        i += 1
    end
    lowest
end

# `a op b` (or `op a` for unary minus), parenthesizing operands as needed.
function _py_infix(op::AbstractString, operands::AbstractVector{<:AbstractString})
    p = _PY_PRECEDENCE[op]
    if op == "**"
        length(operands) == 2 || error("** takes two operands")
        left = _py_precedence(operands[1]) <= p ? "(" * operands[1] * ")" : operands[1]
        right = _py_precedence(operands[2]) < p ? "(" * operands[2] * ")" : operands[2]
        return left * " ** " * right
    end
    parts = String[]
    for (k, x) in enumerate(operands)
        q = _py_precedence(x)
        # Python's binary operators associate left, so a later operand of the
        # same level keeps its parentheses: `*`, `/` and `@` share one level
        # (`a * (B @ w)` is not `(a * B) @ w`), and floating-point `+` and `*`
        # are not associative either. Comparisons do not chain as Julia's
        # binary calls mean them.
        needs = q < p || (k > 1 && q == p) || (p == 5 && q == 5)
        push!(parts, needs ? "(" * x * ")" : x)
    end
    join(parts, " " * op * " ")
end
# An operand of a postfix (`.shape`, `[i]`), parenthesized unless an atom.
_py_atom(x::AbstractString) = _py_precedence(x) < _PY_ATOM ? "(" * x * ")" : x
_py_negate(x::AbstractString) = (_py_precedence(x) < _PY_PRECEDENCE["unary"] ? "-(" * x * ")" : "-" * x)

# The code of each of `args`, whatever inference knows of them.
_jax_operand_codes(args) = _vector(a -> a.code, String, args)

# The inputs or outputs of a function, `name => type`. `Pair{String,Any}(name, T)`
# converts the name with a method that CategoricalArrays extends.
_named_type(name, @nospecialize(T)) = _runtime_call(Pair{String,Any}, name, T)::Pair{String,Any}
_named_types(pairs::Pair...) = Pair{String,Any}[_named_type(first(p), last(p)) for p in pairs]

# --- literals -----------------------------------------------------------------------

_jax_literal(x::Bool) = _PyVal(x ? "True" : "False", Bool, true)
# Whether `v` is a truth value known while emitting, as a test of types is.
_jax_known_truth(v::_PyVal) = v.T === Bool && v.static && v.code in ("True", "False")
_jax_literal(x::Integer) = _PyVal(string(x), typeof(x), true)
function _jax_literal(x::AbstractFloat)
    isnan(x) && return _PyVal("jnp.nan", typeof(x), true)
    isinf(x) && return _PyVal(x > 0 ? "jnp.inf" : "-jnp.inf", typeof(x), true)
    _PyVal(repr(Float64(x)), typeof(x), true)
end
function _jax_literal(x::Complex)
    code = "complex(" * _jax_scalar_text(real(x)) * ", " * _jax_scalar_text(imag(x)) * ")"
    _PyVal(code, typeof(x), true)
end
# `pi` alone is a `Float64` wherever a number is stored or returned. Beside a `Float32` value
# Julia rounds it to `Float32`, so the value keeps its type (`_jax_constants_beside_single`).
struct _JaxIrrational
    T::Type
end
# `c = pi` that a loop or a branch gives another value: one text reads both, and beside a `Float32`
# number they have different types.
struct _JaxSometimesIrrational end
_jax_is_constant(v::_PyVal) = v.origin isa Union{_JaxIrrational,_JaxSometimesIrrational}
_jax_has_constant(v) = _jax_is_constant(v) ||
    v.origin isa _JaxRecordLayout && any(_jax_has_constant, v.origin.fields)
_jax_sometimes(vs::_PyVal...) = _any_of(_jax_is_constant, vs) ? _JaxSometimesIrrational() : nothing
# `Float64(pi)`, or `pi` in a `Float64` local, is a number as any other.
_jax_rounded(v::_PyVal) = v.origin isa _JaxIrrational ? _PyVal(v.code, v.T, v.static) : v
# `pi isa Float64` is false: a declared local converts it for that reason.
_jax_authored_type(v::_PyVal) = v.origin isa _JaxIrrational ? v.origin.T : _jax_argument_type(v)
_jax_irrational(code, x::Irrational) = _PyVal(code, Float64, true, "", "", 0, _JaxIrrational(typeof(x)))
_jax_literal(x::Irrational{:π}) = _jax_irrational("jnp.pi", x)
_jax_literal(x::Irrational{:ℯ}) = _jax_irrational("jnp.e", x)
_jax_literal(x::Irrational) = _jax_irrational(_jax_literal(Float64(x)).code, x)
_jax_literal(::Nothing) = _PyVal("None", Nothing, true)
_jax_literal(x::AbstractString) = _PyVal(repr(String(x)), String, true)
# Julia stores a Char as UTF-8 bytes packed into a UInt32, most significant
# byte first. Keep that representation: it preserves equality and ordering,
# including malformed characters, and is a valid JAX array element.
_jax_literal(x::Char) = _PyVal("np.uint32(" * string(reinterpret(UInt32, x)) * ")", Char, true)
_jax_literal(x::Symbol) = _PyVal(repr(String(x)), Symbol, true, "", "", 0, _JaxSymbols(x))

function _jax_literal(x::AbstractArray{<:Union{Real,Complex}})
    T = eltype(x)
    body = _jax_nested_list(x)
    dtype = _jax_dtype(T)
    _PyVal("jnp.asarray(" * body * ", dtype=" * dtype * ")", typeof(x))
end
# Python nesting is row-major: the outer list runs over the first dimension.
function _jax_nested_list(x::AbstractArray)
    ndims(x) == 0 && return _jax_literal(x[]).code
    ndims(x) == 1 && return "[" * join((_jax_scalar_text(v) for v in x), ", ") * "]"
    "[" * join((_jax_nested_list(selectdim(x, 1, i)) for i in axes(x, 1)), ", ") * "]"
end
_jax_scalar_text(v::Bool) = v ? "True" : "False"
_jax_scalar_text(v::Integer) = string(v)
_jax_scalar_text(v::Complex) = _jax_literal(v).code
function _jax_scalar_text(v::AbstractFloat)
    isnan(v) && return "float('nan')"
    isinf(v) && return v > 0 ? "float('inf')" : "float('-inf')"
    repr(Float64(v))
end
function _jax_literal(x::Tuple)
    parts = _vector(_jax_literal, _PyVal, x)
    _PyVal("(" * join((p.code for p in parts), ", ") * (length(x) == 1 ? ",)" : ")"), typeof(x),
           all(p -> p.static, parts))
end
_jax_literal(x::Tuple{Vararg{Symbol}}) =
    _PyVal(_jax_tuple_code(_jax_literal.(x)), typeof(x), true, "", "", 0, _JaxSymbols(x))
_jax_literal(x::NamedTuple) = (t = _jax_literal(Tuple(x)); _PyVal(t.code, typeof(x), t.static))
_jax_literal(x) = _jax_error("no JAX literal for a value of type `", typeof(x), "`")

# A constant the source reads (a captured array, a module constant): small
# values inline, arrays become module-level constants. `code` is the value's
# Python text, an array's literal unless given (a captured record's tuple of
# its field constants).
function _jax_constant(ctx::_JaxContext, hint, x, code = nothing)
    x isa Union{AbstractArray,NamedTuple} || return _jax_literal(x)
    host = ctx.host !== nothing
    name = get(ctx.mod.helper_names, (:constant, objectid(x), host), nothing)
    if name === nothing
        name = _jax_identifier(ctx.mod.used, uppercase(string(hint)) * (host ? "_NP" : ""))
        line = name * " = " * something(code, _jax_literal(x).code)
        push!(ctx.mod.helpers, host ? _host_text(line) : line)
        ctx.mod.helper_names[(:constant, objectid(x), host)] = name
    end
    _PyVal(name, typeof(x))
end

# --- expression translation ---------------------------------------------------------

# Resolve a callee or global in the source's module.
function _jax_resolve(ctx::_JaxContext, ex)
    ex isa QuoteNode && return ex.value
    ex isa GlobalRef && return getglobal(ex.mod, ex.name)
    if ex isa Symbol
        ctx.captures isa NamedTuple && haskey(ctx.captures, ex) &&
            return getfield(ctx.captures, ex)
        isdefined(ctx.source_module, ex) ||
            _jax_error("`", ex, "` is not defined in module `", ctx.source_module, "`",
                       _jax_where(ctx))
        return getglobal(ctx.source_module, ex)
    end
    if ex isa Expr && ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        owner = _jax_resolve(ctx, ex.args[1])
        return getproperty(owner, ex.args[2].value)
    end
    if ex isa Expr && ex.head === :curly
        variables = TypeVar[]
        parameters = Any[]
        for a in ex.args[2:end]
            if a isa Expr && a.head in (:<:, :>:) && length(a.args) == 1
                bound = _jax_type_argument(ctx, only(a.args))
                variable = a.head === :<: ? TypeVar(gensym(:T), Union{}, bound) :
                    TypeVar(gensym(:T), bound, Any)
                push!(variables, variable)
                push!(parameters, variable)
            else
                push!(parameters, _jax_type_argument(ctx, a))
            end
        end
        T = _jax_resolve(ctx, ex.args[1]){parameters...}
        return foldr(UnionAll, variables; init = T)
    end
    # A value spliced into generated source (a module, a function, a type).
    ex isa Expr || return ex
    _jax_error("cannot resolve `", ex, "`", _jax_where(ctx))
end

_jax_has_local(ctx::_JaxContext, s::Symbol) = haskey(ctx.locals, s)

# A type parameter in source: a local holding a type value, or a global.
function _jax_type_argument(ctx::_JaxContext, a)
    a isa Symbol && haskey(ctx.locals, a) && return _jax_callable(ctx.locals[a])
    a isa Integer && return a
    # Literal tuples name record fields, including `NamedTuple{()}`.
    a isa Expr && a.head === :tuple &&
        return _tuple(_jax_type_argument(ctx, x) for x in a.args)
    # A type computed by a call (`Dict{eltype(v),Int}`).
    a isa Expr && a.head === :call && return _jax_callable(_jax_expr(ctx, a))
    _jax_resolve(ctx, a)
end

function _jax_expr(ctx::_JaxContext, ex)
    ex === nothing && return _PyVal("None", Nothing, true)
    ex isa LineNumberNode && return _PyVal("None", Nothing, true)
    ex isa Number && return _jax_literal(ex)
    ex isa QuoteNode && return _jax_value(ctx, ex.value, :constant)
    ex isa Symbol && return _jax_symbol(ctx, ex)
    ex isa GlobalRef && return _jax_value(ctx, getglobal(ex.mod, ex.name), ex.name)
    ex isa Expr || return _jax_value(ctx, ex, :constant)
    _jax_expr(ctx, Val(ex.head), ex)
end

function _jax_symbol(ctx::_JaxContext, s::Symbol)
    haskey(ctx.locals, s) && return ctx.host === nothing ? ctx.locals[s] :
        _host_read(ctx, ctx.locals[s])
    # A local of the source is never a global, also where it is unassigned: in
    # the scope of its conditional, not after a loop whose body it is local to.
    unbound = get(ctx.unbound, s, nothing)
    unbound === nothing || !_jax_scope_within(ctx.scope, unbound) ||
        _jax_error("`", s, "` ", _JAX_SOME_PATHS, _jax_where(ctx))
    s === :nothing && return _PyVal("None", Nothing, true)
    s === :Inf && return _jax_literal(Inf)
    s === :NaN && return _jax_literal(NaN)
    _jax_value(ctx, _jax_resolve(ctx, s), s)
end

# A Julia value met in source (a resolved global or capture).
_jax_value(ctx::_JaxContext, x::Union{Number,Nothing,AbstractString,Char,Symbol}, hint) = _jax_literal(x)
_jax_value(ctx::_JaxContext, x::AbstractArray{<:Real}, hint) = _jax_constant(ctx, hint, x)
_jax_value(ctx::_JaxContext, x::Tuple, hint) = _jax_literal(x)
# A captured record read whole (`metadata = (; weights, indices)` passed to a
# helper): the Python tuple of its fields, as every named tuple is in a module
# (a named-tuple HAVE crosses as one, and a field read indexes it by position).
# Each field is a value of its own, so an array field is a typed module
# constant named after the record and the field (`METADATA_WEIGHTS`) with
# Julia's shape and element type. A record of literals stays a static literal;
# one holding an array is a module constant as well (`METADATA`), so a call
# reads that one name and not every field.
function _jax_value(ctx::_JaxContext, x::NamedTuple, hint)
    # A record of singletons (`(; f = exp)`, `(;)`) carries everything in its
    # type, as any singleton does.
    Base.issingletontype(typeof(x)) && return _PyVal("None", typeof(x), true)
    for k in keys(x)
        v = getfield(x, k)
        v isa Union{Function,Type} && _jax_error("the field `", k, "` of the captured value `",
            hint, "` is a ", v isa Type ? "type" : "function",
            "; a captured named tuple translates with data fields only", _jax_where(ctx))
    end
    fields = _PyVal[_jax_value(ctx, getfield(x, k), Symbol(hint, :_, k)) for k in keys(x)]
    all(f -> f.static, fields) && return _PyVal(_jax_tuple_code(fields), typeof(x), true)
    _jax_constant(ctx, hint, x, _jax_tuple_code(fields))
end
# A function passed as a value (`sum(abs2, z)`): its type carries it, and only
# a call that takes a function argument reads it.
_jax_value(ctx::_JaxContext, x::Function, hint) =
    Base.issingletontype(typeof(x)) ? _PyVal("<function " * string(hint) * ">", typeof(x)) :
    _jax_error("the closure `", hint, "` passed as a value has no JAX translation",
               _jax_where(ctx))
# A kernel passed on as a value, such as an argument of a derivative kernel: the
# kernel that takes it calls it, and the call is translated there.
_jax_value(ctx::_JaxContext, x::Union{KernelSpec,PreparedKernel,_ShapedKernel,ADDerivativeKernel}, hint) =
    _PyVal("<kernel " * string(hint) * ">", _JaxCallable(x), true)
# `:` as a value (a `reshape` dimension, also inside a tuple) is Python's
# `None`; the calls that take it read its type.
_jax_value(ctx::_JaxContext, ::Colon, hint) = _PyVal("None", Colon, true)
# `:` as a value, also as lowered code passes it (a callable global).
_jax_is_colon(v::_PyVal) = v.T === Colon || v.T isa _JaxCallable{Colon}
# A type passed as a value (`ones(Float64, n)`, `Float64.(x)`): static, read
# by the calls that take a type argument.
_jax_value(ctx::_JaxContext, x::Type, hint) = _PyVal("<type " * string(x) * ">", Type{x}, true)
# A singleton (`RoundDown`, `Val(:logit)`) carries everything in its type.
_jax_value(ctx::_JaxContext, x, hint) = Base.issingletontype(typeof(x)) ?
    _PyVal("None", typeof(x), true) :
    _jax_error("the value `", hint, "` of type `", typeof(x), "` has no JAX translation",
               _jax_where(ctx))
_jax_is_singleton_value(v::_PyVal) = v.T isa Type && v.T !== Nothing && !(v.T <: Function) &&
    Base.issingletontype(v.T)
# The type a type value carries: `Type{T}` from source, or a callable type from
# lowered code and type-level calls (`Float64` read as a global, a `where T`
# parameter, `promote_type(...)`), as `clamp`'s `convert(T, x)` passes it.
_jax_type_of_value(v::_PyVal) = v.T isa _JaxCallable ? (v.T.f isa Type ? v.T.f : nothing) :
    v.T isa DataType && v.T <: Type && length(v.T.parameters) == 1 ?
        v.T.parameters[1] : nothing
_jax_dtype(@nospecialize(E)) = (E === Char ? "jnp.uint32" : E <: Bool ? "jnp.bool_" : E <: Integer ? _jax_int_dtype(E) :
    E <: Complex ? (E in (ComplexF32,ComplexF64) ? "jnp." * _jax_dtype_name(E) :
        _jax_error("no JAX dtype for `", E, "`")) :
    E <: AbstractFloat ? "jnp." * _jax_dtype_name(E) : "jnp." * _jax_float_name())::String

# The module's float type, `jax_source`'s `float_type`: the dtype of every
# float value the program does not type `Float32` explicitly (Julia's default
# `Float64`, a sampler boundary's values, data). It is set for the task that
# emits one module, so modules emitted concurrently do not share it.
const _JAX_FLOAT_TYPE_KEY = :reactivekernels_jax_float_type
_jax_float_type() = get(task_local_storage(), _JAX_FLOAT_TYPE_KEY, Float64)::DataType
_jax_float_name() = _jax_float_type() === Float32 ? "float32" : "float64"
# In a float32 module, JAX's active x64 setting determines whether 64-bit
# integers are available. Narrower integers keep their declared width.
function _jax_int_dtype(@nospecialize(T))
    name = _jax_dtype_name(T)
    if _jax_float_type() === Float32
        name == "int64" && return "int"
        name == "uint64" && return "jnp.result_type(jnp.uint64)"
    end
    "jnp." * name
end
# The `min` or `max` (`field`) of the integer type `T`, as the dtype
# `_jax_int_dtype` gives `T` holds it. In a float32 module that dtype has 32
# bits unless JAX's 64-bit mode is on, and JAX refuses a Python integer the
# dtype beside it cannot hold.
_jax_wide_integer(@nospecialize(T)) = _jax_float_type() === Float32 &&
    _jax_dtype_name(T) in ("int64", "uint64")
function _jax_integer_limit(@nospecialize(T), field::Symbol)
    T <: Unsigned && field === :min && return "0"
    _jax_wide_integer(T) || return string(field === :min ? typemin(T) : typemax(T))
    "jnp.iinfo(jnp.result_type(" * (T <: Unsigned ? "jnp.uint64" : "int") * "))." * string(field)
end
# An integer operand of a comparison with such a limit, in the dtype of its
# type `T`: a caller's int32 array beside a 64-bit Python integer would wrap
# that integer to 32 bits. Host values and values known while tracing are
# Python or NumPy integers, which compare exactly.
_jax_limited_integer(ctx, x::_PyVal, @nospecialize(T)) =
    ctx.host !== nothing || x.static ? _py_atom(x.code) :
    "jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(T) * ")"
function _jax_with_float_type(f, float_type)
    float_type in (Float64, Float32) || throw(ArgumentError(
        "jax_source: `float_type` is `Float64` or `Float32`; got `$float_type`"))
    task_local_storage(f, _JAX_FLOAT_TYPE_KEY, float_type)
end

# `jax_source`'s `runtime_checks`: how a failed runtime check is reported.
# `:raise` calls the host to raise, as the native program throws
# (`_JAX_CHECK`); `:nan` answers NaN in the value of the functions `rejecting`
# names, with no host callback (`_JAX_IN_BAND`); `:checkify` leaves it to the
# caller's `checkify` in every function (`_JAX_CARRYING`); `:debug_check` does
# too, and without one checks nothing (`_JAX_CHECK_ON_REQUEST`). A compiled program
# with any host callback runs every call through JAX's Python dispatch path
# instead of its C++ one.
const _JAX_RUNTIME_CHECKS_KEY = :reactivekernels_jax_runtime_checks
_jax_runtime_checks() = get(task_local_storage(), _JAX_RUNTIME_CHECKS_KEY, :raise)::Symbol
function _jax_with_runtime_checks(f, runtime_checks)
    runtime_checks in (:raise, :nan, :checkify, :debug_check) || throw(ArgumentError(
        "jax_source: `runtime_checks` is `:raise`, `:nan`, `:checkify` or `:debug_check`; got `$(repr(runtime_checks))`"))
    task_local_storage(f, _JAX_RUNTIME_CHECKS_KEY, runtime_checks)
end

# `jax_source`'s `static`: the integer inputs that are Python integers while JAX
# traces, by name.
const _JAX_STATIC_INPUTS_KEY = :reactivekernels_jax_static_inputs
_jax_static_inputs() = get(task_local_storage(), _JAX_STATIC_INPUTS_KEY, ())::Tuple{Vararg{Symbol}}
function _jax_with_static_inputs(f, static, plans, types, data)
    names = static isa Symbol ? (static,) : Tuple(Symbol(n) for n in static)
    isempty(names) && return f()
    prepared = data === nothing ? () : data isa NamedTuple ? keys(data) : Tuple(data)
    for n in names
        n in prepared && throw(ArgumentError(
            "jax_source: `static` names `$n`, which is prepared data (`data`); `prepare_data` fixes such an integer itself"))
        found = false
        for (_, (p, _)) in plans, (v, T) in _zip(p.have, _jax_have_types(p, types))
            v.name === n || continue
            found = true
            T <: Integer || throw(ArgumentError("jax_source: `static` names `$n`, a `$T`, not an integer"))
        end
        found || throw(ArgumentError("jax_source: `static` names `$n`, which is not an input of the module"))
    end
    task_local_storage(f, _JAX_STATIC_INPUTS_KEY, names)
end
# A static input as a Python integer, and a traced value refused where it enters:
# the helper the form's own printer uses.
_jax_static_input() = replace(rstrip(ProceduresJAX.STATIC_HELPER), "def _static(" => "def _rk_static_input(")

const _translate_in_latest_world = Emission.in_latest_world

_jax_expr(ctx::_JaxContext, ::Val{H}, ex) where {H} =
    _jax_error("the construct `", H, "` (`", ex, "`) has no JAX translation yet",
               _jax_where(ctx))

_jax_expr(ctx::_JaxContext, ::Val{:block}, ex) = _jax_statements(ctx, ex.args)
# A subtype test of types known while emitting (`eltype(x) <: Number`).
_jax_expr(ctx::_JaxContext, ::Val{:<:}, ex) =
    _jax_literal(_jax_type_operand(ctx, ex.args[1]) <: _jax_type_operand(ctx, ex.args[2]))
function _jax_type_operand(ctx::_JaxContext, ex)
    v = _jax_expr(ctx, ex)
    v.T isa _JaxCallable && v.T.f isa Type && return v.T.f
    T = _jax_type_of_value(v)
    T isa Type && return T
    v.T isa Type && v.T <: Type && return v.T.parameters[1]
    _jax_error("the subtype test of `", ex, "`, which is not a type", _jax_where(ctx))
end
_jax_expr(ctx::_JaxContext, ::Val{:(::)}, ex) = _jax_expr(ctx, ex.args[1])
_jax_expr(ctx::_JaxContext, ::Val{:return}, ex) = ctx.host === nothing ?
    _jax_expr(ctx, ex.args[1]) : _host_return(ctx, ex)
_jax_expr(ctx::_JaxContext, ::Val{:break}, ex) = ctx.host === nothing ?
    _jax_error("`break` has no JAX translation", _jax_where(ctx)) : _host_jump(ctx, "break")
_jax_expr(ctx::_JaxContext, ::Val{:continue}, ex) = ctx.host === nothing ?
    _jax_error("`continue` has no JAX translation", _jax_where(ctx)) : _host_jump(ctx, "continue")
# Macros that leave a translation's values as they are: `@view x[r]` and
# `@views` read the same entries as indexing does (a NumPy basic slice is a
# view, as Julia's is; a JAX array is never written in place).
const _JAX_TRANSPARENT_MACROS = (Symbol("@inbounds"), Symbol("@fastmath"), Symbol("@inline"),
                                 Symbol("@noinline"), Symbol("@view"), Symbol("@views"),
                                 Symbol("@simd"), Symbol("@boundscheck"))
# `ex` without the mark that `@simd` leaves in its loop, as generated source writes it
# without the macro: a hint, like the macro. It is taken out before a loop is read, as a
# loop of one statement has translations of its own (`_jax_prefix_store`).
_jax_without_loop_marks(ex) = ex
function _jax_without_loop_marks(ex::Expr)
    args = Any[_jax_without_loop_marks(a) for a in ex.args if !Meta.isexpr(a, :loopinfo)]
    length(args) == length(ex.args) && _all_of(k -> args[k] === ex.args[k], eachindex(args)) ? ex :
        Expr(ex.head, args...)
end
function _jax_expr(ctx::_JaxContext, ::Val{:macrocall}, ex)
    name = ex.args[1]
    name isa GlobalRef && (name = name.name)
    name === _JAX_ADDED_STORE && return _jax_added_store(ctx, ex)
    name === _JAX_TRACK_RETURN && return _jax_expr(ctx, Val(:call), ex.args[end], ex.args[2].value)
    name === _JAX_REFUSED_FUNCTION && _jax_error(ex.args[2].value, _jax_where(ctx))
    name === _JAX_SHARED_CALL && return _jax_shared_call(ctx, ex)
    name === _JAX_POSITIONS_APART && return _jax_positions_apart(ctx, ex)
    name === Symbol("@views") && ctx.host === nothing &&
        return _jax_expr(ctx, _jax_views_arguments(ctx, ex.args[end]))
    ctx.host !== nothing && name in (Symbol("@view"), Symbol("@views")) &&
        return _host_with_views(() -> _jax_expr(ctx, ex.args[end]), ctx)
    name in _JAX_TRANSPARENT_MACROS ||
        _jax_error("the macro call `", name, "` has no JAX translation", _jax_where(ctx))
    _jax_expr(ctx, ex.args[end])
end

# A sequence of statements: assignments bind locals, the last value is the
# result.
# A statement sequence; its value is its last statement's. A statement whose
# value is discarded (one not last, or any in a loop body) is an effect.
function _jax_statements(ctx::_JaxContext, statements; value::Bool = true)
    result = _PyVal("None", Nothing)
    last = findlast(s -> !(s isa LineNumberNode), statements)
    for (k, statement) in enumerate(statements)
        statement isa LineNumberNode && continue
        result = value && k == last ? _jax_statement(ctx, statement) : _jax_effect(ctx, statement)
    end
    result
end

# A statement translated for its effect only: an `if` there carries just the
# locals its arms assign, so arms whose values differ in type still combine.
function _jax_effect(ctx::_JaxContext, ex)
    ex isa Expr && ex.head === :block && return _jax_statements(ctx, ex.args; value = false)
    ex isa Expr && ex.head in (:if, :elseif) && return _jax_if(ctx, ex, false)
    if ctx.host === nothing && ex isa Expr && ex.head in (:&&, :||)
        a, b = ex.args
        return _jax_if(ctx, ex.head === :&& ? Expr(:if, a, b, nothing) :
                                              Expr(:if, a, nothing, b), false)
    end
    _jax_statement(ctx, ex)
end

# `A .= x` and `A .op= x` write the array `A` holds, as `A[i] = v` does.
_jax_dotted_store(ex) = ex isa Expr && length(ex.args) == 2 && startswith(String(ex.head), ".") &&
    _kernel_assignment_head(ex.head)
const _JAX_UPDATING = Dict{Symbol,Symbol}(:+= => :+, :-= => :-, :*= => :*, :/= => :/,
    :&= => :&, :|= => :|, :⊻= => :⊻,
                                           :^= => :^)

# The value an array of element type `E` stores: `convert(E, v)`, as Julia's
# `setindex!` stores it, entry by entry for an array value (a row or slice).
# For a number `convert(E, v)` is `E(v)`, so the store is `E.(v)`'s
# translation. JAX's `.at[i].set(v)` of a value of another dtype leaves that
# cast to the scatter, which performs it with a FutureWarning and will refuse
# it in a later release, so a value whose dtype is not the array's is
# converted here.
function _jax_stored(ctx::_JaxContext, @nospecialize(E), v::_PyVal)
    S = _jax_eltype(v.T)
    E isa Type && S isa Type && isconcretetype(E) && isconcretetype(S) &&
        E <: _JaxBranchReal && S <: _JaxBranchReal && _jax_dtype(E) != _jax_dtype(S) ||
        return v
    _jax_broadcast(ctx, E, [v])
end

function _jax_statement(ctx::_JaxContext, ex)
    if ex isa Expr && ex.head === :(=) && length(ex.args) == 2
        return _jax_assign!(ctx, ex.args[1], ex.args[2])
    end
    if ex isa Expr && haskey(_JAX_UPDATING, ex.head) && length(ex.args) == 2
        lhs = _jax_update_target!(ctx, ex.args[1])
        return _jax_assign!(ctx, lhs, Expr(:call, _JAX_UPDATING[ex.head], lhs, ex.args[2]))
    end
    if ex isa Expr && ex.head === :local
        v = _PyVal("None", Nothing)
        for a in ex.args
            a isa Expr && (a.head === :(=) || haskey(_JAX_UPDATING, a.head)) &&
                (v = _jax_statement(ctx, a))
        end
        return v
    end
    _jax_expr(ctx, ex)
end

# The target of `A[f(x)] += v`, which is read and then written, with an index that is
# computed once, as in Julia.
function _jax_update_target!(ctx::_JaxContext, lhs)
    Meta.isexpr(lhs, :ref) || return lhs
    arithmetic(f) = _symbol_in(f, (:+, :-, :*, :(:)))
    calls(ex) = ex isa Expr && (Meta.isexpr(ex, (:quote, :inert)) ? false :
        Meta.isexpr(ex, :call) && !arithmetic(ex.args[1]) || any(calls, ex.args))
    indices = _vector(Any, lhs.args[2:end]) do index
        # The meaning of `end` depends on the array.
        calls(index) && !_kernel_mentions(index, :end) && !_kernel_mentions(index, :begin) || return index
        name = gensym(:index)
        _jax_assign!(ctx, name, index)
        name
    end
    Expr(:ref, lhs.args[1], indices...)
end

# `A .= x`, Julia's `broadcast!` into the array `A` a local names, and
# `A .op= x`, which is `A .= A .op x`: a functional update rebinding `A`, as
# `A[i] = v` is, whose value is the new `A`. The right-hand side is computed
# whole first, as Julia computes it as if from copies of the arrays it reads;
# each entry stored is converted to `A`'s element type. A vector stored into
# a matrix is a column, as Julia broadcasts it. Arrays of static shape: a
# shape `x` does not broadcast to raises while JAX traces, where Julia throws
# a DimensionMismatch.
function _jax_broadcast_assign!(ctx::_JaxContext, ex)
    head = String(ex.head)
    lhs, rhs = ex.args
    head == ".=" || (rhs = Expr(:call, Symbol(head[1:end-1]), lhs, rhs))
    ctx.host === nothing || return _host_broadcast_assign!(ctx, ex, lhs, rhs)
    if Meta.isexpr(lhs, :ref)
        # `A[:, j] .= x`: what a store into the entries, as an array of their
        # own, would hold is stored at their place in `A`.
        v = _jax_expr(ctx, _kernel_native_broadcasts(rhs; in_dotted = true))
        entries = _jax_expr(ctx, lhs)
        _jax_is_scalar(entries.T) && _jax_dotted_entry_error(ctx, ex)
        v = _jax_broadcast_stored(ctx, entries, v, ex)
        _jax_destructure!(ctx, lhs, v)
        return _jax_expr(ctx, lhs)
    end
    if !(lhs isa Symbol)
        # A fresh array (`Matrix{Float64}(undef, m, n) .= 0.0`): stored, then returned.
        # Any other expression may be part of an array that has a name.
        _jax_fresh_array(ctx, lhs) || _jax_error("`", ex, "` writes into the value of an expression, ",
            "which may share the memory of another array, and has no JAX translation; write into ",
            "the array by its name, `A[...] ", head, " x`", _jax_where(ctx))
        value = _jax_expr(ctx, lhs)
        lhs = gensym(:broadcast_destination)
        _jax_destructure!(ctx, lhs, value)
    end
    haskey(ctx.locals, lhs) || _jax_error("`", ex, "` writes `", lhs, "`, which is not a local",
                                          _jax_where(ctx))
    target = ctx.locals[lhs]
    v = _jax_expr(ctx, _kernel_native_broadcasts(rhs; in_dotted = true))
    ctx.locals[lhs] = _jax_broadcast_store!(ctx, lhs, target, v, ex)
end

# `a[2] .= 1.0` for a vector of numbers: `a[2]` is a number, which Julia cannot write into.
_jax_dotted_entry_error(ctx, ex) = _jax_error("`", ex, "` writes into a number, for which Julia throws ",
    "a MethodError; write `", ex.args[1], " ", String(ex.head)[2:end], " ", ex.args[2], "`", _jax_where(ctx))

# Whether the value of `ex` is a new array (`copy(x)`, `zeros(n)`, `x[r]`,
# `x .* y`), so that a write to it reaches no other value. `r.field`, an entry
# of a vector of arrays and a view may share the memory of a named array, and
# so may what a function returns that is given one.
function _jax_fresh_array(ctx::_JaxContext, ex)
    ex isa Expr || return false
    ex.head in (:comprehension, :typed_comprehension, :vect, :vcat, :hcat, :typed_vcat,
                :typed_hcat) && return true
    ex.head === :. && return Meta.isexpr(ex.args[2], :tuple)
    if ex.head === :ref
        # Chosen rows of a vector of rows are still the rows of that vector.
        T = _jax_source_type(ctx, ex.args[1])
        T === nothing && return !_jax_names_array(ctx, ex.args[1]) ||
            any(_jax_written_slice, ex.args[2:end])
        return _jax_eltype(T) isa Type && _jax_eltype(T) <: Number
    end
    ex.head === :call || return false
    f, arguments = ex.args[1], ex.args[2:end]
    f isa Symbol && startswith(String(f), ".") && return true
    # A local function may return a view of an array it closes over.
    f isa Symbol && _jax_has_local(ctx, f) && return false
    any(a -> _jax_names_array(ctx, a), arguments) || return true
    f isa Union{Symbol,GlobalRef,QuoteNode} || Meta.isexpr(f, (:., :curly)) || return false
    f = _jax_resolve(ctx, f)
    f isa Type && return f <: Array
    any(g -> g === f, (zeros, ones, fill, similar, copy, deepcopy, collect, zero, vcat, hcat)) ||
        length(arguments) > 1 && any(g -> g === f, (+, -, *, /))
end
# The type of a local, or of a field of one; `nothing` where source does not tell.
function _jax_source_type(ctx::_JaxContext, ex)
    ex isa Symbol && return haskey(ctx.locals, ex) ? ctx.locals[ex].T : nothing
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol || return nothing
    T, field = _jax_source_type(ctx, ex.args[1]), ex.args[2].value
    T isa DataType && hasfield(T, field) ? fieldtype(T, field) : nothing
end
# Whether `ex` hands on a local that is no number, or an array the kernel
# captured or its module holds; a length and a size are numbers.
function _jax_names_array(ctx::_JaxContext, ex)
    if ex isa Symbol && haskey(ctx.locals, ex)
        T = ctx.locals[ex].T
        return !(T isa Type && T <: Number)
    elseif ex isa Union{Symbol,GlobalRef}
        known = ex isa GlobalRef ? isdefined(ex.mod, ex.name) :
            ctx.captures isa NamedTuple && haskey(ctx.captures, ex) ||
            isdefined(ctx.source_module, ex)
        return known && _jax_resolve(ctx, ex) isa Union{AbstractArray,Tuple,NamedTuple,Module}
    end
    ex isa Expr && !(ex.head === :call && _symbol_in(ex.args[1], (:length, :size, :ndims))) &&
        any(a -> _jax_names_array(ctx, a), ex.args)
end

# Source assignments and lowered materialize! calls have the same store
# semantics. The caller owns the binding that subsequent reads should see.
function _jax_broadcast_store!(ctx, hint, target, v, ex)
    r = _jax_rank(target.T)
    r >= 1 && !_jax_slots(target) && !_jax_ragged(target.T) &&
        !(target.origin isa _JaxRowView && !_jax_followed_store(ctx, ex, target) ||
          target.origin isa _JaxRowShape &&
          (target.origin.stored || _jax_borrowed_buffer(ctx, target))) ||
        _jax_error("`", ex, "` into a ", target.T, " of nested or aliased storage has no JAX ",
                   "translation yet; into a local array of static shape it has", _jax_where(ctx))
    stored = _jax_broadcast_stored(ctx, target, v, ex)
    name = _jax_fresh(ctx, hint)
    _jax_emit!(ctx, name * " = " * _py_atom(target.code) * ".at[...].set(" * stored.code * ")")
    _PyVal(name, target.T, false, target.extent, target.limit, target.padded, _jax_carried_origin(target))
end

# `v` as `target .= v` stores it: of `target`'s element type, and with an axis
# of one entry for every axis of `target` that it lacks. JAX lines the axes up
# from the last one, Julia from the first.
function _jax_broadcast_stored(ctx, target, v, ex)
    r = _jax_rank(target.T)
    _jax_translation_only(v) && _jax_error("`", ex, "` stores a callable or type", _jax_where(ctx))
    # A row and its length-sized temporary have the same logical axis.
    # Different logical lengths cannot be compared by their storage widths.
    same_axes = target.extent == v.extent && _jax_padded_axes(target) == _jax_padded_axes(v)
    !_jax_ragged(v.T) && (same_axes || _jax_is_scalar(v.T)) ||
        _jax_error("`", ex, "` with incompatible padded axes", _jax_where(ctx))
    s = _jax_rank(v.T)
    s <= r || _jax_error("`", ex, "` stores an array of ", s, " dimensions into one of ", r,
                         _jax_where(ctx))
    stored = _jax_stored(ctx, _jax_eltype(target.T), v)
    1 <= s < r || return stored
    code = _py_atom(stored.code) * "[" * join(fill(":", s), ", ") * repeat(", None", r - s) * "]"
    _PyVal(code, target.T, false, target.extent, target.limit, target.padded, nothing)
end
for head in (:.=, :.+=, :.-=, :.*=, :./=, :.^=)
    @eval _jax_expr(ctx::_JaxContext, ::Val{$(QuoteNode(head))}, ex) = _jax_broadcast_assign!(ctx, ex)
end

function _jax_assign!(ctx::_JaxContext, lhs, rhs)
    ctx.host !== nothing && lhs isa Expr && lhs.head === :call &&
        return _host_local_function!(ctx, lhs, rhs)
    Meta.isexpr(lhs, (:call, :where)) && _jax_refused_local_function(ctx, lhs)
    name = lhs isa Expr && lhs.head === :(::) ? lhs.args[1] : lhs
    shared = nothing
    if ctx.host !== nothing
        outer, made = ctx.host.made, _host_made(ctx, name, rhs)
        ctx.host.made = made
        try
            return _jax_assign_value!(ctx, lhs, name, rhs)
        finally
            ctx.host.made = outer
        end
    end
    _jax_assign_value!(ctx, lhs, name, rhs)
end
function _jax_assign_value!(ctx::_JaxContext, lhs, name, rhs)
    shared = nothing
    if ctx.host !== nothing
        Meta.isexpr(name, :tuple) ? _each(n -> _host_own_shared!(ctx, n, rhs), name.args) : (shared = _host_own_shared!(ctx, name, rhs))
    end
    # On the host `y = x` of a local names the same value, as Julia's does, so
    # a list grown through either name is grown through both.
    ctx.host !== nothing && name isa Symbol && rhs isa Symbol && haskey(ctx.locals, rhs) &&
        (v = ctx.locals[rhs]; _jax_destructure!(ctx, lhs, v); return _host_read(ctx, v))
    if ctx.host !== nothing && _jax_names_beside(lhs, rhs)
        # `b, c = v, x[1]` is `b = v; c = x[1]`, so `b` is the array itself.
        values = Any[a isa Symbol && haskey(ctx.locals, a) ? a : _jax_bind!(ctx, :value, _jax_expr(ctx, a)) for a in rhs.args]
        _each(((n, a),) -> a isa Symbol ? _jax_assign!(ctx, n, a) : _jax_destructure!(ctx, n, a), _zip(lhs.args, values))
        return _jax_expr(ctx, lhs)
    end
    v = _jax_with_target(() -> _jax_expr(ctx, rhs), ctx, rhs, name)
    shared === nothing || _host_returned_array!(ctx, v, shared)
    _jax_destructure!(ctx, lhs, v)
    v
end
# Whether `lhs = rhs` gives each of several names a value of its own, and reads none of them.
_jax_names_beside(lhs, rhs) = Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple) && length(lhs.args) == length(rhs.args) &&
    _all_of(n -> n isa Symbol, lhs.args) && allunique(Symbol[n::Symbol for n in lhs.args]) && _any_of(a -> a isa Symbol, rhs.args) &&
    !_any_of(a -> Meta.isexpr(a, (:parameters, :(=), :kw, :...)), rhs.args) &&
    isdisjoint(Symbol[n::Symbol for n in lhs.args], _jax_all_symbols!(Set{Symbol}(), rhs))

# The Python index of the entries that `A[...] = v` writes, from the read
# `indexed` of the same entries. One index into a matrix counts through its
# columns: the read ravels the matrix, and the write finds the entry's position
# on each axis. A position past the end stays past the end of the last axis,
# as in a vector.
function _jax_store_position(ctx::_JaxContext, target::_PyVal, lhs, indexed::_PyVal)
    flat = "jnp.ravel(" * target.code * ", order=\"F\")"
    startswith(indexed.code, flat * "[") ||
        return indexed.code[ncodeunits(target.code)+1:end]
    source, N = _py_atom(target.code), ndims(target.T)
    code = indexed.code[ncodeunits(flat)+2:end-1]
    if _jax_written_slice(lhs.args[2])
        code = "jnp.arange(" * source * ".size).at[" * code * "].get(mode=\"fill\", fill_value=" *
               source * ".size)"
    elseif !_jax_is_scalar(indexed.T)
        _jax_error("`", lhs, " = ...`, a write to a matrix through one array of positions, has no ",
                   "JAX translation yet", _jax_where(ctx))
    end
    entry = _jax_fresh(ctx, :entry)
    _jax_emit!(ctx, entry * " = " * code)
    axes = map(1:N) do d
        before = join((source * ".shape[$(k - 1)]" for k in 1:d-1), " * ")
        rest = d == 1 ? entry : entry * " // (" * before * ")"
        d == N ? rest : rest * " % " * source * ".shape[$(d - 1)]"
    end
    "[" * join(axes, ", ") * "]"
end

# `v` as a local declared with the type `T` holds it: `convert(T, v)`. A function or a
# type has no conversion, and is held as it is.
function _jax_declared_value(ctx::_JaxContext, type, v::_PyVal)
    _jax_translation_only(v) && return v
    T = _jax_type_argument(ctx, type)
    T isa Type || _jax_error("the declared type `", type, "` of a local is not a type", _jax_where(ctx))
    _jax_declared_conversion(ctx, T, v)
end

function _jax_destructure!(ctx::_JaxContext, lhs, v::_PyVal)
    Meta.isexpr(lhs, :(::), 2) &&
        return _jax_destructure!(ctx, lhs.args[1], _jax_declared_value(ctx, lhs.args[2], v))
    ctx.host === nothing || lhs isa Expr && lhs.head === :tuple ||
        return _host_assign!(ctx, lhs, v)
    if lhs isa Symbol
        # A local such as `let f = abs` binds the function itself. Source
        # can carry it in a singleton type instead of a lowered callable.
        v = _jax_closed_binding!(ctx, lhs, v)
        closed = _jax_closed_callable(v)
        closed === nothing || (ctx.locals[lhs] = closed; return)
        _jax_rebinding!(ctx, lhs)
        # So does one of a truth value known while emitting (`matrix = B isa
        # AbstractMatrix`): a branch on it translates only the arm Julia runs.
        _jax_known_truth(v) && (ctx.locals[lhs] = v; return)
        name = _jax_fresh(ctx, lhs)
        _jax_emit!(ctx, name * " = " * v.code)
        _jax_bound_alias!(ctx, name, v)
        ctx.locals[lhs] = _PyVal(name, v.T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
        return
    end
    if lhs isa Expr && lhs.head === :ref && _symbol_haskey(ctx.locals, lhs.args[1])
        # `A[i] = v`: a functional update rebinding `A`.
        _jax_translation_only(v) &&
            _jax_error("storing a callable or type in an array has no JAX translation", _jax_where(ctx))
        array = lhs.args[1]::Symbol
        target = ctx.locals[array]
        _jax_slots(target) && return _jax_slots_write!(ctx, lhs, target, v)
        (target.origin isa _JaxRowView && !_jax_followed_store(ctx, lhs, target) ||
            target.origin isa _JaxRowShape &&
            (target.origin.stored || _jax_borrowed_buffer(ctx, target))) &&
            _jax_error("mutation through a row alias or helper argument needs reference writeback", _jax_where(ctx))
        indexed = _jax_index(ctx, target, lhs.args[2:end]; target = true)
        position = _jax_store_position(ctx, target, lhs, indexed)
        if _jax_group_rows(target) && target.T <: AbstractVector{<:AbstractVector{<:Number}} &&
                _jax_vector_like(v.T) && _jax_fixed_dims(v) !== nothing && length(lhs.args) == 2 &&
                _jax_vector_like(indexed.T) && isempty(v.extent)
            # A fixed slice may replace a wider row of a local list. The
            # physical width alone cannot tell a later sum how much to read.
            extend = _jax_helper!(ctx, "_rk_extend_rows", _JAX_EXTEND_ROWS)
            rows, row = _jax_fresh(ctx, :rows), _jax_fresh(ctx, :row)
            v = _jax_bind!(ctx, :replacement, _jax_stored(ctx, eltype(eltype(target.T)), v))
            _jax_emit!(ctx, rows * ", " * row * " = " * extend * "((" * target.code * ", " * v.code * "))")
            sizes = _jax_fresh(ctx, :row_lengths)
            _jax_emit!(ctx, sizes * " = " * _py_atom(_jax_row_lengths(target)) * ".at" * position *
                            ".set(" * v.code * ".shape[0])")
            name = _jax_fresh(ctx, array)
            _jax_emit!(ctx, name * " = " * rows * ".at" * position * ".set(" * row * ")")
            ctx.locals[array] = _jax_group_value(name, target.T, target.field_extents[1], sizes, target.origin)
            return
        end
        if _jax_ragged(target.T) && _jax_vector_like(v.T) && !isempty(_jax_row_lengths(target))
            # The rows keep their lengths, which a loop could not carry.
            v = _jax_bind!(ctx, :row, v)
            n = isempty(v.extent) ? "jnp.shape(" * v.code * ")[0]" : v.extent
            kept = _jax_row_lengths(target) * position
            n == kept || _jax_masked_check(ctx, _PyVal("(" * n * " == " * kept * ")", Bool),
                repr("a store cannot replace a row by one of another length in JAX"))
        end
        name = _jax_fresh(ctx, array)
        stored = _jax_stored(ctx, _jax_eltype(target.T), v)
        dense = target.origin isa _JaxDenseRows
        if dense && _jax_is_array(v.T) && !_jax_ragged(v.T)
            isempty(v.extent) || _jax_error("`", lhs, " = ...` stores a row with a length of its own ",
                "among rows of one length, which has no JAX translation yet", _jax_where(ctx))
            # A row of another shape fails here: `.set` would repeat one entry.
            row, rows = stored.code, _py_atom(target.code)
            stored = _PyVal(_jax_rank(v.T) == 1 ? "jnp.reshape(" * row * ", " * rows * ".shape[1:])" :
                "jnp.concatenate((" * _py_atom(row) * "[None], " * rows * "[:0]))[0]", stored.T)
        end
        update = _py_atom(target.code) * ".at" * position * ".set(" * stored.code * ")"
        _jax_emit!(ctx, name * " = " * _jax_empty_axis_write(ctx, target, indexed, update))
        ctx.locals[array] = _PyVal(name, target.T, false, target.extent, target.limit,
                                   target.padded, dense ? target.origin : nothing,
                                   target.field_extents)
        return
    end
    if _jax_property_destructuring(lhs)
        # `(; a, b) = x`: each name takes the field of that name, as Julia's
        # `getproperty(x, :a)` does; `x` is computed once.
        bound = _jax_bind!(ctx, :record, v)
        for s in lhs.args[1].args
            _jax_destructure!(ctx, s, _jax_property(ctx, bound, _jax_typed_name(s) ? s.args[1] : s))
        end
        return
    end
    if lhs isa Expr && lhs.head === :tuple
        bound = _jax_bind!(ctx, :tuple, v)
        fields = _jax_destructure_elements(ctx, bound, eachindex(lhs.args))
        for (target, field) in _zip(lhs.args, fields)
            _jax_destructure!(ctx, target, field)
        end
        return
    end
    _jax_error("the assignment target `", lhs, "` has no JAX translation", _jax_where(ctx))
end

# The names `ex` declares `local` in its own scope, not in one nested in it.
function _jax_declared_locals!(names::Set{Symbol}, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :->, :function, :let, :for, :while,
                                 :generator, :comprehension)) || return names
    ex.head === :local || (_each(a -> _jax_declared_locals!(names, a), ex.args); return names)
    _each(a -> _jax_binder_names!(names, a isa Expr && a.head !== :(::) && a.head !== :tuple ?
                                           a.args[1] : a), ex.args)
    names
end

# A `let` owns the names it binds and those its body declares `local`. They
# end with it; an assignment to any other outer local outlives it.
function _jax_expr(ctx::_JaxContext, ::Val{:let}, ex)
    ctx.host === nothing || return _host_let(ctx, ex)
    bindings, body = ex.args
    saved = copy(ctx.locals)
    after, hidden = saved, empty(saved)
    hide!(s) = haskey(ctx.locals, s) && get!(hidden, s, ctx.locals[s])
    frame = _jax_frame()
    frame === nothing || (frame.lets += 1)
    try
        list = bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings]
        for binding in list
            binding isa LineNumberNode && continue
            binding isa Symbol && (hide!(binding); continue)
            binding isa Expr && binding.head === :(=) ||
                _jax_error("the let binding `", binding, "` has no JAX translation",
                           _jax_where(ctx))
            lhs, rhs = binding.args
            name = Meta.isexpr(lhs, :(::)) ? lhs.args[1] : lhs
            v = _jax_with_target(() -> _jax_expr(ctx, rhs), ctx, rhs, name)
            _each(hide!, _jax_binder_names!(Set{Symbol}(), lhs))
            _jax_destructure!(ctx, lhs, v)
        end
        _each(hide!, _jax_declared_locals!(Set{Symbol}(), body))
        # Its locals are Python names of this function, so its value is an
        # expression as any other: its caller names it or reads it once.
        result = _jax_expr(ctx, body)
        after = empty(saved)
        for (s, v) in saved
            after[s] = get(hidden, s, get(ctx.locals, s, v))
        end
        return result
    finally
        frame === nothing || (frame.lets -= 1)
        empty!(ctx.locals)
        merge!(ctx.locals, after)
    end
end

function _jax_expr(ctx::_JaxContext, ::Val{:tuple}, ex)
    if !isempty(ex.args) && all(a -> a isa Expr && a.head in (:(=), :kw), ex.args)
        names = _tuple(Symbol(a.args[1]) for a in ex.args)
        values = _vector(a -> _jax_expr(ctx, a.args[2]), _PyVal, ex.args)
        return _jax_record_value(values, NamedTuple{names,Tuple{(_jax_argument_type(v) for v in values)...}})
    end
    if length(ex.args) == 1 && ex.args[1] isa Expr && ex.args[1].head === :parameters
        fields = Any[_literal_field(a) for a in ex.args[1].args]
        any(isnothing, fields) && _jax_error("the named tuple `", ex, "` has no JAX translation", _jax_where(ctx))
        names = _tuple(first(field) for field in fields)
        values = _vector(((_, value),) -> _jax_expr(ctx, value), _PyVal, fields)
        return _jax_record_value(values, NamedTuple{names,Tuple{(_jax_argument_type(v) for v in values)...}})
    end
    _jax_call_positional(ctx, tuple, _jax_positional_values(ctx, ex.args))
end
# Positional arguments (of a call or a tuple literal) as values: a splat
# `rest...` passes the elements of `rest`, as `_jax_splat_elements` reads them.
function _jax_positional_values(ctx::_JaxContext, args)
    values = _PyVal[]
    for a in args
        a isa Expr && a.head === :... && length(a.args) == 1 ?
            append!(values, _jax_splat_elements(ctx, _jax_expr(ctx, a.args[1]))) :
            push!(values, _jax_expr(ctx, a))
    end
    values
end
# The elements a splat passes: the fields of a tuple or named tuple, whose
# count is its type's (a record's fields, a helper's result over a tuple of
# field names), so splatting is fixed structure, never data-sized iteration.
# A collection whose length is data (a vector) has no fixed count to pass.
function _jax_splat_elements(ctx::_JaxContext, v::_PyVal)
    v.T isa _JaxAggregate && v.T.T <: Union{Tuple,NamedTuple} && return copy(v.T.fields)
    v.T isa Type && v.T <: Union{Tuple,NamedTuple} && _jax_is_tuple(v.T) ||
        _jax_error("splatting a `", v.T, "` has no JAX translation", _jax_where(ctx))
    _PyVal[_jax_tuple_element(ctx, v, _PyVal(string(k), Int, true)) for k in 1:fieldcount(v.T)]
end
# The extents of a tuple's padded elements, as a Python tuple (`None` for an
# element that is not padded), or "" when none is; and which elements are
# padded, as `padded` records them for a tuple.
_jax_tuple_extent(values) = _all_of(v -> isempty(v.extent), values) ? "" :
    "(" * join((isempty(v.extent) ? "None" : v.extent for v in values), ", ") *
    (length(values) == 1 ? ",)" : ")")
_jax_tuple_fields(values) =
    foldl((m, (k, v)) -> isempty(v.extent) ? m : m | 1 << (k - 1), enumerate(values); init = 0)
_jax_tuple_valued(@nospecialize(T)) = _jax_is_tuple(T) ||
    T isa Type && T <: AbstractArray && _jax_is_tuple(eltype(T))
# A tuple whose fields are all numbers: none of them has a length.
_jax_number_fields(@nospecialize(T)) = _jax_is_tuple(T) && all(F -> F <: Number, fieldtypes(T))
# The fields of a tuple (or of a vector of tuples' entries) that have a
# length in its extent, as a bitmask; zero when none was recorded, in which
# case every field with an array type is taken to have one.
_jax_padded_fields(v::_PyVal) = isempty(v.extent) || !_jax_tuple_valued(v.T) ? 0 : v.padded
# The extent of a tuple's field `k` of type `T`: its entry of the tuple's
# extent when it has a length, else none ("").
function _jax_field_extent(x::_PyVal, k::Int, @nospecialize(T))
    (isempty(x.extent) || !(_jax_is_array(T) || _jax_is_tuple(T))) && return ""
    isempty(x.field_extents) || return x.field_extents[k]
    fields = _jax_padded_fields(x)
    fields == 0 || fields & (1 << (k - 1)) != 0 || return ""
    _py_atom(x.extent) * "[" * string(k - 1) * "]"
end
_jax_tuple_code(values) = "(" * join((v.code for v in values), ", ") *
                          (length(values) == 1 ? ",)" : ")")

function _jax_record_value(values, T)
    values = _PyVal[values...]
    any(_jax_translation_only, values) &&
        return _PyVal("<record>", _JaxAggregate(T, values), all(v -> v.static, values))
    T <: Tuple{Vararg{Symbol}} && all(v -> _jax_symbols(v) !== nothing, values) &&
        return _jax_literal(_tuple(v.origin.value for v in values))
    _PyVal(_jax_tuple_code(values), T, all(v -> v.static, values),
           _jax_tuple_extent(values), _jax_tuple_limit(values), _jax_tuple_fields(values),
           _JaxRecordLayout(values, "", 0), _tuple(v.extent for v in values))
end

function _jax_record_field(x::_PyVal, k::Integer)
    _jax_symbols(x) === nothing || return _jax_literal(x.origin.value[k])
    # A tuple that is still written out has its elements at hand. `(a, b)[1]` would
    # repeat all of them for each, and again in every call that passes them on.
    x.origin isa _JaxRecordLayout && x.code == _jax_tuple_code(x.origin.fields) &&
        return x.origin.fields[k]
    T = fieldtype(x.T, k)
    code = _py_atom(x.code) * "[" * string(k - 1) * "]"
    extent = _jax_field_extent(x, k, T)
    x.origin isa _JaxPreparedRecord && return _jax_prepared_field(x.origin, k, T, code, x.static, extent)
    x.origin isa _JaxRecordLayout || return _jax_read_by_layout(_PyVal(code, T, x.static, extent))
    field = x.origin.fields[k]
    # Field extents in the original cell use that cell's local names. Project
    # the returned lengths tree instead when the record has crossed a scope.
    parts = _jax_group_rows(field) ? _jax_length_pair(extent) : ()
    _PyVal(code, T, x.static || field.static, extent, "", field.padded, field.origin, parts)
end
# Field `k` (of type `T`, read by `code`) of a record of the prepared data
# (`_JaxPreparedRecord`). An integer scalar or dense integer array is
# classified as a top-level prepared input is (`_jax_function!`); a record
# field keeps the origin, so its leaves are classified at any depth.
function _jax_prepared_field(o::_JaxPreparedRecord, k::Integer, @nospecialize(T), code, static, extent)
    path = o.path * "[" * string(k - 1) * "]"
    if T isa Type && T <: Integer
        key = o.key * path
        _jax_static_leaf(T, key, o.static) && return _PyVal(code, T, true, extent)
        push!(o.traced, key)
        return _PyVal(code, T, false, extent, "", 0, _JaxPreparedScalar([key]))
    end
    # Dense integer arrays retain the root key and field path, just as a
    # top-level prepared array retains its key. A mixed record's other fields
    # do not change this field's data provenance.
    _stored_array(T) && T <: AbstractArray{<:Integer} &&
        return _PyVal(code, T, static, extent, "", 0, _JaxOrigin(o.key * path, nothing, "0"))
    _jax_is_tuple(T) && _jax_integer_leaves(T) || return _PyVal(code, T, static, extent)
    _PyVal(code, T, static, extent, "", 0, _JaxPreparedRecord(o.key, path, o.static, o.traced))
end
# Whether the prepared integer `key` of type `T` is a `StaticInt`: a use
# needed it while tracing (`static_scalars`), or JAX cannot trace its width
# (an `Int` in a module without 64-bit floats, `_jax_traceable_integer`).
_jax_static_leaf(@nospecialize(T), key::AbstractString, static_scalars) =
    !_jax_traceable_integer(T) || key in static_scalars
# Whether a record has integer scalars or dense integer arrays at any depth.
_jax_integer_leaves(@nospecialize(T)) = T isa Type &&
    (T <: Integer || _stored_array(T) && T <: AbstractArray{<:Integer} ||
     _jax_is_tuple(T) && any(_jax_integer_leaves, fieldtypes(T)))

function _jax_numeric_record(v::_PyVal)
    T = v.T
    _jax_is_tuple(T) && return all(k -> _jax_numeric_record(_jax_record_field(v, k)), 1:fieldcount(T))
    T <: Number || T <: AbstractArray{<:Number} ||
        T <: AbstractVector{<:AbstractVector{<:Number}} && !_jax_slots(v)
end

# Empty fields carry no array leaf. Find a stored field over the fixed schema.
function _jax_record_leaf(code, T)
    _jax_is_tuple(T) || return (code, T)
    for k in 1:fieldcount(T)
        leaf = _jax_record_leaf(_py_atom(code) * "[" * string(k - 1) * "]", fieldtype(T, k))
        leaf === nothing || return leaf
    end
    nothing
end

# The array's mapped axes, independent of any per-field lengths tree.
function _jax_record_axis(v::_PyVal)
    v.origin isa _JaxRecordLayout && _jax_is_array(v.T) || return v
    code, E = _jax_record_leaf(v.code, eltype(v.T))
    # Shape/mask users need only the mapped dimensions, even when the first
    # leaf is itself an array. No cell or array element is read here.
    E <: AbstractArray && (code = "jnp.empty(" * code * ".shape[:" * string(ndims(v.T)) * "])")
    _PyVal(code, Array{Float64,ndims(v.T)}, false, v.origin.axis_extent, "", v.origin.padded_axes)
end

# `[a; b]` and `[a b]` are Julia's `vcat(a, b)` and `hcat(a, b)`; a literal
# with rows (`[a b; c d]`, `hvcat`) is not translated.
_jax_expr(ctx::_JaxContext, ::Val{:vcat}, ex) = _jax_concatenation_literal(ctx, vcat, ex)
_jax_expr(ctx::_JaxContext, ::Val{:hcat}, ex) = _jax_concatenation_literal(ctx, hcat, ex)
function _jax_concatenation_literal(ctx::_JaxContext, f, ex)
    any(a -> Meta.isexpr(a, :row), ex.args) &&
        _jax_error("the construct `hvcat` (`", ex, "`) has no JAX translation yet", _jax_where(ctx))
    values = _PyVal[_jax_expr(ctx, a) for a in ex.args]
    any(_jax_translation_only, values) &&
        _jax_error("storing a callable or type in an array has no JAX translation", _jax_where(ctx))
    _jax_call(ctx, f, values)
end
_jax_expr(ctx::_JaxContext, ::Val{:vect}, ex) =
    _jax_function_call(ctx, Base.vect, _PyVal[_jax_expr(ctx, a) for a in ex.args])
# A vector literal fixes the number of rows, not their widths. Stack at the
# widest stored width and keep each logical length, even for an empty row.
const _JAX_EXTEND_ROWS = """
def _rk_extend_rows(rows):
    width = max(r.shape[-1] for r in rows)
    def extend(r):
        # A masked log or sqrt of zero can still give a NaN derivative.
        if r.shape[-1] == width:
            return r
        if not r.shape[-1]:
            return jnp.ones(r.shape[:-1] + (width,), dtype=r.dtype)
        return jnp.pad(r, [(0, 0)] * (r.ndim - 1) + [(0, width - r.shape[-1])], mode="edge")
    return [extend(r) for r in rows]
"""
const _JAX_LITERAL_ROWS = """
def _rk_literal_rows(rows, lengths):
    sizes = [r.shape[0] if n is None else n for r, n in zip(rows, lengths)]
    return jnp.stack(_rk_extend_rows(rows)), (len(rows), jnp.asarray(sizes))
"""
function _jax_function_call(ctx::_JaxContext, ::typeof(Base.vect), values::Vector{_PyVal})
    any(_jax_translation_only, values) &&
        _jax_error("storing a callable or type in an array has no JAX translation", _jax_where(ctx))
    T = isempty(values) ? Float64 : promote_type((_jax_authored_type(v) for v in values)...)
    # [pi, 1f0] is a Float32 vector. Both stack implementations would use
    # the Float64 storage of pi when inferring the common element type.
    if T <: Irrational
        _jax_error("an array of irrational constants has no matching element type", _jax_where(ctx))
    elseif T <: Union{Float16,Float32} && any(_jax_is_constant, values)
        values = _PyVal[_jax_as_float(ctx, v, T) for v in values]
    end
    isempty(values) && ctx.host !== nothing && return _host_list(ctx, Vector{T})
    isempty(values) && return _PyVal("jnp.zeros((0,), dtype=" * _jax_dtype(T) * ")", Vector{T})
    rows = ctx.host === nothing ? nothing : _host_literal_rows(values, T)
    rows === nothing || return rows
    ctx.host === nothing && _host_tuple_vector(Vector{T}) &&
        _jax_error("a literal of records needs columns for its fields, which JAX cannot stack as one array",
                   _jax_where(ctx))
    if ctx.host === nothing && T <: Union{AbstractVector{<:Number},Matrix{<:Number}}
        values = _jax_joined_integers(ctx, values)
        # A matrix needs both sizes. Use the same column-major blocks as a
        # plate whose matrix cells have different numbers of rows and columns.
        layout = nothing
        if T <: Matrix
            layout = _JaxMatrixCells(3, true)
            values = map(values) do a
                _jax_packed_matrix(a) && return a
                a = _jax_bind!(ctx, :matrix, a)
                dim(k) = _jax_function_call(ctx, size, [a, _jax_literal(k)]).code
                _jax_pack_matrix(ctx, a, dim(1), dim(2))
            end
        end
        # A surrounding plate must stack this two-level lengths tree along
        # with its values, rather than substitute batched inputs into it.
        _jax_helper!(ctx, "_rk_extend_rows", _JAX_EXTEND_ROWS)
        stack = _jax_helper!(ctx, "_rk_literal_rows", _JAX_LITERAL_ROWS)
        name = _jax_fresh(ctx, :literal_rows)
        sizes = _jax_fresh(ctx, :literal_lengths)
        lengths = join((isempty(a.extent) ? "None" : a.extent for a in values), ", ")
        _jax_emit!(ctx, name * ", " * sizes * " = " * stack * "([" * _jax_args(values) * "], [" * lengths * "])")
        count, row_lengths = _jax_length_pair(sizes)
        return _jax_group_value(name, Vector{T}, count, row_lengths, layout)
    end
    values = _jax_joined_integers(ctx, values)
    v = _PyVal("jnp.stack([" * join((v.code for v in values), ", ") * "])", Vector{T})
    all(v -> _jax_is_scalar(v.T), values) ? _jax_row_shape(v, (length(values),)) : v
end

# `x[i...]`, or a typed array literal `T[a, b]`.
# The entries of a literal `T[a, b]` as Julia converts them. An array of integers would
# cut off what is no `T`; to a float type the array's own conversion is Julia's.
_jax_literal_entries(ctx::_JaxContext, T, values) =
    T isa Type && T <: Integer && isconcretetype(T) ?
        _PyVal[v.T isa Type && v.T <: Real ? _jax_declared_conversion(ctx, T, v) : v for v in values] : values
function _jax_expr(ctx::_JaxContext, ::Val{:ref}, ex)
    head = ex.args[1]
    if head isa Symbol && !_jax_has_local(ctx, head) && isdefined(ctx.source_module, head) &&
       getglobal(ctx.source_module, head) isa Type
        T = getglobal(ctx.source_module, head)
        values = _vector(a -> _jax_expr(ctx, a), _PyVal, ex.args[2:end])
        any(_jax_translation_only, values) &&
            _jax_error("storing a callable or type in an array has no JAX translation", _jax_where(ctx))
        dtype = _jax_dtype(T)
        values = _jax_literal_entries(ctx, T, values)
        isempty(values) && ctx.host !== nothing && return _host_list(ctx, Vector{T})
        isempty(values) && return _PyVal("jnp.zeros((0,), dtype=" * dtype * ")", Vector{T})
        return _PyVal("jnp.asarray([" * join((v.code for v in values), ", ") *
                      "], dtype=" * dtype * ")", Vector{T})
    end
    x = ctx.host === nothing ? _jax_expr(ctx, head) : _host_raw(ctx, head)
    if x.T isa _JaxCallable && x.T.f isa Type
        # A typed array literal whose element type is computed (`eltype(c)[]`).
        T = x.T.f
        values = _jax_literal_entries(ctx, T, _vector(a -> _jax_expr(ctx, a), _PyVal, ex.args[2:end]))
        isempty(values) && ctx.host !== nothing && return _host_list(ctx, Vector{T})
        isempty(values) && return _PyVal("jnp.zeros((0,), dtype=" * _jax_dtype(T) * ")", Vector{T})
        return _PyVal("jnp.asarray([" * join((v.code for v in values), ", ") * "], dtype=" *
                      _jax_dtype(T) * ")", Vector{T})
    end
    if ctx.host === nothing && head isa Symbol
        x = _jax_read_reshaped_matrix(ctx, head, x)
    end
    v = _host_slice(ctx, x, _jax_index(ctx, x, ex.args[2:end]))
    # A helper can return a fixed-length slice to a loop. The bounds
    # check in _jax_index ensures that Python cannot silently shorten it.
    if ctx.host === nothing && v.origin === nothing && isempty(v.extent) &&
       v.T isa Type && v.T <: Vector{<:Number} && length(ex.args) == 2
        i = ex.args[2]
        if Meta.isexpr(i, :call, 3) && _jax_colon_name(i.args[1]) &&
           i.args[2] isa Int && i.args[3] isa Int
            return _jax_with_origin(v, (; slice_length = length(i.args[2]:i.args[3])))
        end
    end
    v
end

# Indices that Julia requires to be 1 (past an array's rank, or of a
# number): a literal 1 needs nothing, any other index a check that it is 1
# (while tracing when it is known then, else when the program runs).
function _jax_unit_indices!(ctx::_JaxContext, indices, what::AbstractString)
    for index in indices
        v = _jax_expr(ctx, index)
        v.T isa Type && v.T <: Integer ||
            _jax_error("indexing ", what, " by a `", v.T, "`", _jax_where(ctx))
        v.code == "1" && continue
        _jax_call(ctx, _runtime_check,
                  [_PyVal("(" * v.code * " == 1)", Bool, _jax_known(ctx, v)),
                   _PyVal(repr("BoundsError: an index of " * what * " must be 1"), BoundsError)])
    end
end

_jax_uniform_record(E) = E isa Type && E <: Union{Tuple,NamedTuple} && isconcretetype(E) &&
    fieldcount(E) > 1 && fieldtype(E, 1) <: Number && allequal(fieldtypes(E))

const _JAX_PACK_RECORD = raw"""
def _rk_pack_record(columns):
    # Some callers supply columns at their own precision, or packed ragged
    # views. Their original column reads preserve each value's dtype/layout.
    first = columns[0]
    def compatible(c):
        return (getattr(c, "ndim", None) == 1 and c.shape == first.shape and c.dtype == first.dtype
                and getattr(c, "weak_type", False) == getattr(first, "weak_type", False))
    if all(compatible(c) for c in columns):
        return jnp.stack(columns, axis=-1)
    return columns
"""

const _JAX_RECORD_AT = raw"""
def _rk_record_at(columns, at):
    # A scalar consumer may use only some fields. Separate reads let JAX
    # discard the other columns before forming the reverse scatter updates.
    def read(column):
        # NumPy columns need device indexing when at is traced. A packed
        # ragged view supplies its own scalar lookup.
        if isinstance(column, np.ndarray):
            column = jnp.asarray(column)
        return column[at]
    return tuple(read(column) for column in columns)
"""

function _jax_bind_record_entry(ctx, row)
    ctx.host === nothing || return row
    # A short circuit can add a guard in the same scope. Only a first,
    # unconditional read can be shared by both arms.
    at_entry = isempty(ctx.scope.lines) && !any(g -> first(g) === ctx.scope, _JAX_GUARDS)
    entry = _jax_bind!(ctx, :record_entry, row)
    if at_entry && entry.code != row.code
        ctx.scope.first_record = (; name = entry.code, expression = row.code)
    end
    entry
end

# A vector of records with a record layout, read at `at` (a Python index into its own axis):
# the same entries of each field's array. `extent` is the number of rows read where the
# rest are padding.
function _jax_layout_at(ctx::_JaxContext, x::_PyVal, at::AbstractString, @nospecialize(T), extent::AbstractString)
    # A field's rows that the chains layout packs are selected as rows, not as its arrays.
    packed = ctx.mod.layout === :chains && _jax_field_lengths(x) ? ", is_leaf=lambda a: isinstance(a, _RKChainRows)" : ""
    isempty(packed) || _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
    select(code) = "jax.tree_util.tree_map(lambda a: a[" * at * "], " * code * packed * ")"
    _PyVal(select(x.code), T, false, isempty(x.extent) ? "" : select(x.extent), "",
           _jax_padded_fields(x), _JaxRecordLayout(x.origin.fields, extent, isempty(extent) ? 0 : 1))
end
# `rows[2:end]`, `rows[positions]` or `rows[mask]` of such a vector. The index is written and
# checked as one into a vector of numbers as long as `rows`.
function _jax_layout_rows(ctx::_JaxContext, x::_PyVal, index)
    axis = _jax_record_axis(x)
    part, _, i = _jax_index_part(ctx, axis, 1, index)
    part == ":" && return x
    _jax_array_bounds!(ctx, axis, [part], Union{Nothing,_PyVal}[i], nothing)
    extent = i === nothing ? "" : i.extent
    # Each array is read at the positions, which are computed once.
    i === nothing || occursin(':', part) || (part = _jax_bind!(ctx, :positions, _PyVal(part, Vector{Int})).code)
    _jax_layout_at(ctx, x, part, x.T, extent)
end

# Index `x` with Julia indices `indices` (source expressions). An assignment
# `target` reads the position only, so its gather carries no extent.
function _jax_index(ctx::_JaxContext, x::_PyVal, indices; target::Bool = false)
    if x.T isa _JaxCellRows
        !target && length(indices) == 1 || _jax_error("a cell producer needs one read index", _jax_where(ctx))
        return _jax_cell_read(ctx, x.T, _jax_bound_expr(ctx, x, 1, only(indices)))
    end
    _jax_record_operand(x) && return _jax_record_index(ctx, x, indices, target)
    if _jax_position(x.T)
        k = length(indices) == 1 ? _jax_expr(ctx, only(indices)) : nothing
        k !== nothing && _jax_int_literal(k) && 1 <= parse(Int, k.code) <= _jax_position_axes(x.T) ||
            _jax_error("a `", x.T, "` needs one literal axis as its index", _jax_where(ctx))
        return _jax_position_entry(x, parse(Int, k.code))
    end
    _jax_packed_matrix(x) && return _jax_packed_index(ctx, x, indices; target)
    _jax_slots(x) && return _jax_slots_index(ctx, x, indices)
    if !target && length(indices) == 1 && (haskey(ctx.scope.scan_reads, x.code::String) ||
       (ctx.scope.scan_rows !== nothing && (x.code::String) in ctx.scope.scan_rows.tables &&
        only(indices) isa Union{Symbol,_PyVal} &&
        (ctx.scope.scan_rows.padded || !isempty(_JAX_GUARDS)))) &&
       !_jax_written_slice(only(indices))
        i = _jax_bound_expr(ctx, x, 1, only(indices))
        read = _jax_scan_plate_read(ctx, x, i)
        read === nothing || return read
        indices = [i]
    end
    if !target && x.origin isa _JaxHistoryLayout
        read = _jax_history_read!(ctx, x, indices)
        read === nothing || return read
    end
    if ctx.host !== nothing
        v = _host_index(ctx, x, indices)
        v === nothing || return v
    end
    if ctx.mod.layout === :chains && ctx.host === nothing && !target && !isempty(x.extent) &&
       x.T isa Type && x.T <: AbstractVector && !_jax_field_lengths(x) &&
       (eltype(x.T) <: Number || _jax_number_fields(eltype(x.T))) &&
       length(indices) == 1 && !_jax_written_slice(only(indices))
        i = _jax_bound_expr(ctx, x, 1, only(indices))
        i.T isa Type && i.T <: Integer && i.T !== Bool && return _jax_chain_entry(ctx, x, i)
        indices = [i]
    end
    if _jax_is_tuple(x.T)
        length(indices) == 1 || _jax_error("a tuple needs one integer index", _jax_where(ctx))
        i = only(indices) === :end ? _jax_literal(fieldcount(x.T)) : _jax_expr(ctx, only(indices))
        return _jax_tuple_element(ctx, x, i)
    end
    # A number indexed by ones is itself (`s[1, 1, 1]`, as Julia's).
    if x.T isa Type && x.T <: Number
        _jax_unit_indices!(ctx, indices, "a number")
        return x
    end
    _jax_is_array(x.T) || _jax_error("indexing a value of type `", x.T, "`", _jax_where(ctx))
    # An adjoint vector is read as the matrix of one row it is (`x'[1, j]`,
    # `x'[:, j]`, `x'[k]`), not by its one stored axis.
    !target && _jax_adjoint_vector(x.T) && (x = _jax_row_matrix(x))
    prefix = target ? nothing : _jax_prefix(ctx, x, indices)
    prefix === nothing || return prefix
    # A slice, a gather or a mask of rows whose vector fields have lengths of their own
    # keeps those lengths apart from its number of rows, as a record layout does.
    if ctx.host === nothing && !target && x.T <: AbstractVector && _jax_field_lengths(x) && length(indices) == 1
        rows = x.origin isa _JaxRecordLayout ? x : _jax_with_origin(x, _jax_element_layout(eltype(x.T)))
        index = only(indices)
        if !_jax_written_slice(index)
            index = _jax_bound_expr(ctx, _jax_column(rows, 1), 1, index)
            indices = [index]
        end
        index isa _PyVal && index.T isa Type && index.T <: Integer && index.T !== Bool ||
            return _jax_layout_rows(ctx, rows, index)
    end
    # A record table's own axis is separate from the lengths of its fields.
    # Resolve `end` on that axis before projecting any field columns.
    if ctx.host === nothing && !target && x.T <: AbstractVector &&
       x.origin isa _JaxRecordLayout && length(indices) == 1 &&
       !_jax_written_slice(only(indices))
        i = _jax_bound_expr(ctx, _jax_record_axis(x), 1, only(indices))
        indices = [i]
        if !_jax_columns(x.T) && i.T isa Type && i.T <: Integer && i.T !== Bool
            at = _jax_minus_one(_jax_bind!(ctx, :record_index, i))
            return _jax_bind_record_entry(ctx, _jax_layout_at(ctx, x, at, eltype(x.T), ""))
        end
    end
    if ctx.host === nothing && !target && x.T <: AbstractVector && !_jax_columns(x.T) &&
       x.origin isa _JaxRecordLayout && length(indices) == 1
        return _jax_layout_rows(ctx, x, only(indices))
    end
    # Tuple arrays cross to JAX as columns. Host arrays retain their rows
    # (`_host_tuple_vector`).
    if _jax_columns(x.T) && ctx.host === nothing
        E = eltype(x.T)
        types = _jax_column_types(E)
        if !target && x.T <: AbstractVector && _jax_uniform_record(E) &&
           length(indices) == 1 && !_jax_written_slice(only(indices))
            i = _jax_bound_expr(ctx, _jax_column(x, 1), 1, only(indices))
            if i.T isa Type && i.T <: Integer && i.T !== Bool
                stacked = _jax_scan_stacked_table!(ctx, x)
                row = if stacked === nothing
                    read = _jax_helper!(ctx, "_rk_record_at", _JAX_RECORD_AT)
                    _PyVal(read * "(" * x.code * ", " * _jax_minus_one(i) * ")", E)
                else
                    _PyVal("_rk_stacked_row(" * stacked * ", " * _jax_minus_one(i) * ")", E)
                end
                row = _jax_cell_record_read!(ctx, x, i, row)
                return _jax_bind_record_entry(ctx, row)
            end
            indices = [i]
        end
        parts = _vector(k -> _jax_index(ctx, _jax_column(x, k), indices), _PyVal, eachindex(types))
        # An element reads each field's value; a slice, each field's column.
        element = all(k -> parts[k].T == types[k], eachindex(types))
        number = findfirst(F -> F <: Number, types)
        # One record of a vector whose fields have their own lengths keeps them.
        if element
            row = _jax_field_lengths(x) ?
                _PyVal(_jax_tuple_code(parts), E, false, _jax_tuple_extent(parts), "",
                       _jax_tuple_fields(parts)) : _PyVal(_jax_tuple_code(parts), E)
            # Contextual helpers close over arguments. Capture the row at its
            # Julia read so each use in the helper shares the same gathers.
            return _jax_bind_record_entry(ctx, row)
        end
        return _PyVal(_jax_tuple_code(parts), Array{E,ndims(first(parts).T)}, false,
                      number === nothing ? "" : parts[number].extent)
    end
    N = ndims(x.T)
    # Linear indexing reads the array in Julia's column-major order. A `Bool`
    # mask of the array's shape (`A[A .> 0]`) selects in that order too.
    if length(indices) == 1 && N > 1 && !_jax_ragged(x.T) && isempty(x.extent)
        flat = _PyVal("jnp.ravel(" * x.code * ", order=\"F\")", Vector{eltype(x.T)}, x.static)
        _jax_written_slice(indices[1]) && return _jax_index(ctx, flat, indices; target)
        i = _jax_bound_expr(ctx, flat, 1, indices[1])
        read = _jax_position_read(ctx, x, i; target)
        read === nothing || return read
        if _jax_logical(i.T) && ndims(i.T) > 1
            ndims(i.T) == N && isempty(i.extent) ||
                _jax_error("a rank-", ndims(i.T), " `Bool` mask of a rank-", N, " array",
                           _jax_where(ctx))
            _jax_call(ctx, _runtime_check,
                      [_PyVal("(jnp.shape(" * x.code * ") == jnp.shape(" * i.code * "))", Bool, true),
                       _PyVal(repr("BoundsError: a `Bool` mask must have the shape of the array it indexes"),
                              BoundsError)])
            i = _PyVal("jnp.ravel(" * i.code * ", order=\"F\")", Vector{Bool}, i.static)
        end
        return _jax_index(ctx, flat, [i]; target)
    end
    # Julia accepts indices past the rank that are 1 (`v[i, 1, 1]`): one
    # known while tracing is checked then, and dropped.
    if length(indices) > N >= 1 && !_jax_ragged(x.T) && isempty(x.extent)
        _jax_unit_indices!(ctx, indices[N+1:end], "a rank-" * string(N) * " array past its rank")
        indices = indices[1:N]
    end
    length(indices) == N ||
        (length(indices) == 1 && N == 1) ||
        _jax_error("indexing a rank-", N, " array with ", length(indices),
                   " indices", _jax_where(ctx))
    parts = String[]
    values = Union{Nothing,_PyVal}[]
    keeps_dims = Int[]
    kept = 0
    for (dim, index) in enumerate(indices)
        part, keeps, value = _jax_index_part(ctx, x, dim, index; target)
        push!(parts, part)
        push!(values, value)
        push!(keeps_dims, keeps)
        kept += keeps
    end
    E = eltype(x.T)
    T = kept == 0 ? E : Array{E,kept}
    if !_jax_numpy_placement(parts, values, keeps_dims)
        # NumPy places these indices' axes otherwise than Julia does: index
        # each axis on its own, as Julia's result has them.
        isempty(x.extent) && !_jax_ragged(x.T) &&
            all(v -> v === nothing || isempty(v.extent), values) ||
            _jax_error("several index arrays, or an index array apart from an integer ",
                       "index, into a padded or ragged array", _jax_where(ctx))
        parts = _jax_orthogonal_parts(ctx, x, parts, values, keeps_dims)
    end
    if ctx.host === nothing && ctx.mod.layout === :chains && !target && length(values) == 1 &&
       x.T <: AbstractVector{<:Number}
        i = only(values)
        if i !== nothing && i.T <: AbstractArray{<:Integer} && !_jax_logical(i.T) &&
           (!isempty(i.extent) || !isempty(x.extent))
            # A higher-rank index reads as its column-major vector, reshaped.
            shape = ndims(i.T) > 1 ? _py_atom(i.code) * ".shape" : ""
            isempty(shape) ||
                (i = _PyVal("jnp.ravel(" * i.code * ", order=\"F\")", Vector{eltype(i.T)}, i.static))
            _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
            row_length = isempty(x.extent) ? _py_atom(x.code) * ".shape[0]" : x.extent
            nindices = isempty(i.extent) ? _py_atom(i.code) * ".shape[0]" : i.extent
            if only(parts) == i.code
                # A mask gathers at its zero-based positions, which are on the axis
                # (`_jax_array_bounds!`). `_rk_row_gather` counts from one.
                i = _PyVal(_py_infix("+", [i.code, "1"]), i.T, i.static, i.extent)
                # A row that is computed entry by entry has no gather of its own.
                isempty(x.extent) || (x = _PyVal("_rk_vcat_tail(" * x.code * ")", x.T, x.static, x.extent))
            elseif !_jax_prefix_index_guard!(ctx, x, i)
                valid = "_rk_valid_indices(" * join((i.code, nindices, row_length), ", ") * ")"
                _jax_masked_check(ctx, _PyVal(valid, Bool), repr("BoundsError: index outside subject row"))
            end
            gather = "_rk_row_gather(" * join((x.code, i.code, row_length), ", ") * ")"
            isempty(shape) && return _PyVal(gather, T, false, i.extent)
            return _PyVal("jnp.reshape(" * gather * ", " * shape * ", order=\"F\")", T)
        end
    end
    if _jax_ragged(x.T) && !_jax_outer_rows(x)
        isempty(x.extent) && _jax_error("a ragged array without its lengths", _jax_where(ctx))
        all(v -> v === nothing || _jax_rank(v.T) <= 1, values) ||
            _jax_error("an index array of rank 2 or more into a ragged array", _jax_where(ctx))
        return _jax_ragged_index(ctx, x, parts, T, values, kept; target)
    end
    if !isempty(x.extent) && kept > 0
        # A gather from a padded group vector by an index vector, or from a
        # matrix along its one padded axis (`B[idx, k]`, `B[idx, :]` of a
        # matrix padded along its rows): the indices are valid entries, and
        # the result is padded as the index is.
        if _jax_padded_gather_axis(x, values; target) === nothing
            # A slice that keeps every padded axis whole (`sol[:, j]` of a
            # matrix padded along its rows) is padded along those axes.
            axes = _jax_whole_padded_slice(x, parts, keeps_dims)
            axes === nothing &&
                _jax_error("slicing a padded group vector has no JAX translation", _jax_where(ctx))
            _jax_array_bounds!(ctx, x, parts, values, nothing)
            access = _jax_empty_axis_access(ctx, x, values, keeps_dims)
            v = _PyVal(_py_atom(x.code) * "[" * join(parts, ", ") * "]", T, false, x.extent,
                       "", axes)
            return target ? _jax_empty_axis_target(v, access) :
                _jax_empty_axis_read(ctx, x, parts, v, access)
        end
        return _jax_gather_result(ctx, x, parts, T, values, kept; target)
    end
    # A scalar index into an axis that may be empty, in code that may never
    # run (`_jax_empty_axis_access`).
    access = _jax_empty_axis_access(ctx, x, values, keeps_dims)
    v = _jax_gather_result(ctx, x, parts, T, values, kept; target,
                           access = _jax_empty_axis_reports(access))
    target && return _jax_empty_axis_target(v, access)
    kept == 0 || return _jax_empty_axis_read(ctx, x, parts, v, access)
    hoisted = _jax_entry_before_branch(ctx, x, parts, v, access)
    v = hoisted === v ? _jax_empty_axis_read(ctx, x, parts, v, access) : hoisted
    # An entry of a prepared integer array keeps where it comes from, so a
    # loop over a range it ends has a static number of steps.
    _jax_with_origin(v, _jax_selected_origin(x, T, join(parts, ", ")))
end

# A batched `jax.lax.cond` selects each operand its arms capture once per
# lane. An arm that reads fixed entries of an array defined before the branch
# captures the whole array, so every such read transposes to an array of the
# captured size for each lane. Read the entry before the outermost branch the
# array is defined outside of: the arms then capture that number. The read is
# of a traced array at positions written in the source, so it has the same
# value, and raises under the same conditions, at either place. A read that
# may index an empty axis (`access`, a `_JaxEmptyAxisAccess` of
# `jax_empty_axes.jl`, which is included after this file) moves with its
# check where every guard it is read under is defined there, so the arm reads
# only the name; elsewhere it moves as the entry or a zero and keeps its check
# where it is read (`_jax_empty_axis_hoisted`).
function _jax_entry_before_branch(ctx::_JaxContext, x::_PyVal, parts, v::_PyVal,
                                  access = nothing)
    scope = ctx.scope
    (ctx.host === nothing && scope.conditional_arm && !x.static) || return v
    source = x.code
    occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", source) && _all_of(p -> occursin(r"^\d+$", p), parts) ||
        return v
    v.code == source * "[" * join(parts, ", ") * "]" || return v
    # A name of an enclosing scope is never defined again in a scope nested
    # in it, so one a parent scope knows was bound there or further out.
    outside = scope
    while outside.conditional_arm && outside.parent !== nothing && source in outside.parent.used
        outside = outside.parent
    end
    outside === scope && return v
    checked = access === nothing || _all_of(g -> _jax_scope_within(outside, first(g)), _JAX_GUARDS)
    read = access === nothing ? v.code :
        checked ? _jax_empty_axis_select(ctx, source, access, x.T, v.code,
                                         _jax_empty_axis_zero(source, access, parts)) :
        _jax_empty_axis_entry(source, access, parts, v.code)
    key = (:entry_before_branch, outside, read)
    name = get(ctx.mod.helper_names, key, nothing)
    line = name === nothing ? "" : "    "^outside.indent * name * " = " * read
    if name === nothing || !(line in outside.lines)
        # A translation that was rolled back took its read with it.
        name === nothing && (name = _jax_fresh(ctx, Symbol(source, :_at_, join(parts, "_"))))
        ctx.mod.helper_names[key] = name
        push!(outside.lines, "    "^outside.indent * name * " = " * read)
    end
    while true
        push!(scope.used, name)
        scope === outside && break
        scope = scope.parent
    end
    hoisted = _PyVal(name, v.T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
    checked ? hoisted : _jax_empty_axis_hoisted(ctx, source, access, x.T, hoisted)
end
# Gather the requested row (and its length, for ragged storage) before the
# batched conditional. The gather fills inactive indices without reading a
# table entry. Report an invalid active read at its original program point.
function _jax_guarded_cell_row(ctx, x, indices; target)
    rows = ctx.scope.guarded_rows
    (rows === nothing || target || !(x in rows.tables) || length(indices) != 1) && return nothing
    i = only(indices)
    (i === nothing || !(i.code in rows.selectors)) && return nothing
    (isempty(_JAX_GUARDS) || last(_JAX_GUARDS) != (ctx.scope, rows.active)) && return nothing
    lengths = _jax_ragged(x.T) && !_jax_outer_rows(x) ? _jax_row_lengths(x) : ""
    table = isempty(lengths) ? x.code : "(" * x.code * ", " * lengths * ")"
    count = _jax_group_rows(x) ? x.field_extents[1] :
            isempty(lengths) && !isempty(x.extent) ? x.extent : x.code * ".shape[0]"
    gather = _jax_helper!(ctx, "_rk_scan_rows", _JAX_SCAN_ROWS)
    call = gather * "(" * join((table, i.code, rows.active, count), ", ") * ")"
    binding = findfirst(p -> last(p) == call, rows.bindings)
    name = if binding === nothing
        name = _jax_fresh(ctx, :selected_row)
        push!(rows.bindings, name => call)
        name
    else
        first(rows.bindings[binding])
    end
    message = _jax_group_rows(x) ? "BoundsError: row index exceeds the number of rows in the group" :
                                   "BoundsError: index outside shared plate input"
    _jax_masked_check(ctx, _PyVal(name * "[1]", Bool), repr(message))
    isempty(lengths) ? (name * "[0]", "") : (name * "[0][0]", name * "[0][1]")
end

function _jax_ragged_index(ctx, x, parts, T, values, kept; target)
    index = join(parts, ", ")
    select(s) = _py_atom(s) * "[" * index * "]"
    code = select(x.code)
    index == ":" && return _PyVal(code, T, x.static, x.extent, x.limit, x.padded,
                                   x.origin, x.field_extents)
    origin = kept == 0 && !target ? _jax_selected_origin(x, T, index) : nothing
    if _jax_nested_rows(x.T)
        lengths = map(select, _jax_length_pair(x.extent))
        _jax_group_rows(x) || _jax_array_bounds!(ctx, x, parts, values, nothing; rows = true)
        kept == 0 && return _jax_group_value(code, T, lengths..., origin)
        return _PyVal(code, T, false, "(" * join(lengths, ", ") * ")")
    end
    rows = _jax_row_lengths(x)
    extent = select(rows)
    selected = _jax_guarded_cell_row(ctx, x, values; target)
    if selected !== nothing
        code, extent = selected
    elseif _jax_group_rows(x) && length(values) == 1 && only(values) !== nothing
        i = only(values)
        at = _jax_tested_index(ctx, i).code
        valid = "((" * at * " >= 1) & (" * at * " <= " * x.field_extents[1] * "))"
        isempty(i.extent) || (valid = "jnp.logical_or(~" * _jax_mask(i) * ", " * valid * ")")
        _jax_call(ctx, _runtime_check, [_PyVal("jnp.all(" * valid * ")", Bool),
            _PyVal(repr("BoundsError: row index exceeds the number of rows in the group"), BoundsError)])
    elseif !_jax_group_rows(x)
        # `_jax_empty_ragged_row` reports a read of one row where there are none.
        one = length(values) == 1 && kept == 0 && !target && only(values) !== nothing
        access = one ? _jax_empty_axis_reports(_jax_empty_row_access(ctx, x)) : nothing
        _jax_array_bounds!(ctx, x, parts, values, access; rows = true)
    end
    if kept == 1 && length(values) == 1 && only(values) !== nothing && !isempty(only(values).extent)
        layout = x.origin isa _JaxMatrixCells ? x.origin : nothing
        return _jax_group_value(code, T, only(values).extent, extent, layout)
    end
    # Rows selected by a dense one-based index vector, `x[index - 1]`.
    if length(values) == 1 && kept == 1 && !target && selected === nothing &&
       ctx.host === nothing && !_jax_group_rows(x) && only(values) !== nothing &&
       isempty(only(values).extent) && only(parts) == _py_infix("-", [only(values).code, "1"])
        _jax_record_selected_source!(ctx, code, (_py_atom(x.code), only(values).code))
    end
    if length(values) == 1 && kept == 0 && !target && only(values) !== nothing
        if selected === nothing
            code, extent = _jax_empty_ragged_row(ctx, x, parts, code, rows, extent)
        end
        count = _jax_group_rows(x) ? x.field_extents[1] : "None"
        ctx.scope.selected_lengths[extent] = (rows, only(values).code, count)
        # The prepared layout records the width of a numeric row read by each group.
        if !_jax_group_rows(x) && ctx.host === nothing && !isempty(ctx.scope.row_width_param) &&
           T <: AbstractVector{<:Number}
            push!(ctx.scope.row_widths, (rows, only(values).code))
            code *= "[:" * ctx.scope.row_width_param * "[" *
                    string(length(ctx.scope.row_widths) - 1) * "]]"
        end
    end
    kept > 0 && x.origin isa _JaxMatrixCells && (origin = x.origin)
    _PyVal(code, T, false, extent, "", kept == 0 ? _jax_cell_axes(x) : 0, origin)
end
# The position of the index array that gathers from padded `x`, by index
# values `values`: a padded vector's one index, or the one integer index
# array of a read along the only padded axis of a higher-rank array. The
# other indices then read axes without padding. `nothing` for any other
# index, and for a write into a higher-rank array.
function _jax_padded_gather_axis(x::_PyVal, values; target::Bool = false)
    integer(v) = v !== nothing && _jax_is_array(v.T) && eltype(v.T) <: Integer
    length(values) == 1 && return integer(only(values)) ? 1 : nothing
    target && return nothing
    arrays = findall(v -> v !== nothing && _jax_is_array(v.T), values)
    length(arrays) == 1 && integer(values[only(arrays)]) || return nothing
    d = only(arrays)
    _jax_padded_axes(x) == 1 << (d - 1) ? d : nothing
end

# Dense integer indices in JAX wrap at zero and clamp past the end. Julia
# checks the original one-based position, including on an indexed write.
# Trace-static indices can use the shape directly. An induction variable
# whose entire range fits needs no device check for that trace.
# `n`, the length of `x`'s axis `dim`, in each spelling a static bound may
# have: a vector's `length` is `x.size`, the number `x.shape[0]` is.
function _jax_axis_lengths(x::_PyVal, dim::Int, n::AbstractString)
    whole = _py_atom(x.code)
    dim == 1 && x.T isa Type && x.T <: AbstractVector && n == whole * ".shape[0]" ?
        (n, whole * ".size") : (n,)
end
# `empty_rows`, when not `nothing`, is the static condition under which the
# caller reads no row along axis 1 and reports there any index selecting one
# (`_jax_gather_result`'s stand-in for a gather from an empty axis). `rows` says that
# the values select rows of a list of rows.
function _jax_array_bounds!(ctx, x, parts, values, access; empty_rows = nothing, rows::Bool = false)
    ctx.host === nothing && (rows || eltype(x.T) <: Number) || return
    for (dim, i) in enumerate(values)
        i === nothing && continue
        i.T isa Type && _jax_eltype(i.T) <: Integer || continue
        padded = !rows && !iszero(_jax_padded_axes(x) & (1 << (dim - 1)))
        n = padded ? x.extent : _jax_dim_code(ctx, x, dim)
        lengths = rows ? (n,) : _jax_axis_lengths(x, dim, n)
        scalar = !_jax_is_array(i.T)
        # On a nonempty axis both endpoints exist. The empty-axis check
        # already guards this read and can move with it before a branch.
        access !== nothing && scalar && i.static && (i.code == "1" || i.code in lengths) && continue
        index = _py_atom(_jax_tested_index(ctx, i).code)
        # A mask gathers at its zero-based positions, which are on the axis:
        # the mask was checked to be as long (`_jax_mask_part`).
        scalar || parts[dim] != i.code || continue
        # Padding slots are ignored.
        valid = "(($index >= 1) & ($index <= $n))"
        if !scalar
            mask = _jax_padded_mask(i)
            mask === nothing || (valid = "jnp.where($mask, $valid, True)")
            valid = "jnp.all($valid)"
            # The stand-in for a gather from an empty axis reports it.
            dim == 1 && empty_rows !== nothing && (valid = "($empty_rows or $valid)")
        elseif access !== nothing
            # The empty-axis stand-in reports the error at the original read.
            valid = "($n == 0 or $valid)"
        end
        message = !scalar && (padded || !isempty(i.extent)) ?
            repr("BoundsError: index outside selected row") : repr("BoundsError: index outside array axis $dim")
        _jax_check_once!(ctx, valid, message) do
            bounds = padded || !scalar ? nothing : _jax_static_integer_bounds(_jax_history_value(i))
            if bounds !== nothing
                lo, hi = bounds
                lo == "1" && hi in lengths && return
                within = "(($lo) >= 1 and ($hi) <= $n)"
                access === nothing || (within = "($n == 0 or $within)")
                check = _jax_masked_check_expr(ctx, _PyVal(valid, Bool), message)
                _jax_emit!(ctx, "if not $within: $check")
                _JAX_EFFECTS[] += 1
                i.static && (_JAX_STATIC_EFFECTS[] += 1)
            else
                mark = length(ctx.scope.lines)
                _jax_masked_check(ctx, _PyVal(valid, Bool), message)
                _jax_unless_cell_verdict!(ctx, mark, () ->
                    _jax_index_check_proof(ctx, i, true, n, !padded)) && return
                proof = padded || !scalar ? nothing : _jax_entry_range_proof(ctx, i, n)
                proof === nothing || _jax_unless_proven!(ctx, mark, proof, nothing)
            end
        end
    end
end

# The index vector determines how many rows of the gathered array are valid.
# A single advanced index beside basic slices keeps its axis. Multiple array
# indices would select pairs in JAX, whereas Julia selects their product.
function _jax_gather_result(ctx::_JaxContext, x::_PyVal, parts, T, values, kept::Int;
                            target=false, access=nothing)
    source = _py_atom(x.code)
    code = source * "[" * join(parts, ", ") * "]"
    selected = _jax_guarded_cell_row(ctx, x, values; target)
    selected === nothing || return _PyVal(first(selected), T)
    array_index(v) = v !== nothing && _jax_is_array(v.T)
    k = findfirst(v -> array_index(v) && !isempty(v.extent), values)
    # A padded matrix stores no rows when every cell's matrix has none, and
    # JAX cannot trace a gather from that axis, whether the index is padded.
    matrix_read = length(parts) > 1 && !isempty(x.extent)
    matrix_read && k === nothing && (k = findfirst(array_index, values))
    # An empty selected row can be indexed by a padded vector inside the
    # cell. Even an untaken cond arm must have a traceable result shape.
    vector_read = length(parts) == 1 && ctx.scope.guarded_rows !== nothing &&
                  x.T <: AbstractVector{<:Number}
    # The `empty_rows` stand-in below reads no row of an empty axis 1 and
    # reports any index that selects one.
    stand_in = !target && k == 1 && !(kept == 1 && !vector_read && !matrix_read)
    _jax_array_bounds!(ctx, x, parts, values, access;
                       empty_rows = stand_in ? source * ".shape[0] == 0" : nothing)
    target && return _PyVal(code, T)
    k === nothing && return _PyVal(code, T)
    extent = values[k].extent
    kept == 1 && !vector_read && !matrix_read && return _PyVal(code, T, false, extent)
    k == 1 && count(array_index, values) == 1 ||
        _jax_error("a non-leading padded index or multiple array indices ",
                   "beside another kept dimension have no JAX translation", _jax_where(ctx))
    # Raw padded storage can have a positive capacity even if every group is
    # empty. In that case there is no source row to read for a padding slot.
    empty_shape = vector_read ? "()" : source * "[:0, " * join(parts[2:end], ", ") * "].shape[1:]"
    width = _py_atom(values[k].code) * ".shape[0]"
    entries = isempty(extent) ? width : extent
    empty_rows = function()
        _jax_call(ctx, _runtime_check, [_PyVal(entries * " == 0", Bool),
            _PyVal(repr("BoundsError: cannot gather rows from an empty axis"), BoundsError)])
        _PyVal("jnp.zeros((" * width * ",) + " * empty_shape * ", dtype=" * source * ".dtype)", T)
    end
    result = _jax_conditional(ctx, _PyVal(source * ".shape[0] == 0", Bool, true),
                              empty_rows, () -> _PyVal(code, T))
    isempty(extent) && return _PyVal(result.code, T)
    _PyVal(result.code, T, false, extent, "", 1)
end

# A literal colon or a written range `a:b`, which `_jax_index_part` slices
# from the source expression (never a value it evaluates first).
# A printed method names it `Base.:(:)`.
_jax_written_colon(index) = _jax_colon_name(index) || index == :(Colon())
_jax_colon_name(x) = x === :(:) || x == GlobalRef(Base, :(:)) || x == :(Base.:(:))
_jax_written_slice(index) = _jax_written_colon(index) ||
    index isa Expr && index.head === :call && _jax_colon_name(index.args[1]) && length(index.args) == 3

# The padded axes of a slice of `x` (index parts `parts`, `keeps[d]` whether
# axis `d` is kept) that reads each padded axis of `x` whole, renumbered among
# the kept axes; `nothing` when an index selects within a padded axis or the
# padded axes are not known.
function _jax_whole_padded_slice(x::_PyVal, parts, keeps)
    axes = _jax_padded_axes(x)
    (axes == 0 || _jax_vector_like(x.T)) && return nothing
    result, position = 0, 0
    for (d, part) in enumerate(parts)
        padded = axes & (1 << (d - 1)) != 0
        padded && part != ":" && return nothing
        keeps[d] == 1 || continue
        position += 1
        padded && (result |= 1 << (position - 1))
    end
    result
end

# Julia indexes each axis on its own: the result has the axes of each
# non-scalar index in order, and an integer index drops its axis. NumPy pairs
# its advanced indices (index arrays, and integers beside one) by broadcasting
# them, and puts their axes first when a slice separates them. So `A[I, J]`
# and `A[1, :, I]` read otherwise there; one index array whose integer
# indices are its neighbours, or that no slice precedes, reads as Julia's.
# The kind of an index part: `:scalar`, `:slice` (a Python slice, which NumPy
# applies to its axis alone) or `:array`.
function _jax_part_kind(part::AbstractString, value, keeps::Int)
    keeps == 0 && return :scalar
    (value === nothing || value.T === Colon || !_jax_is_array(value.T) ||
     _py_top_level_colon(part)) && return :slice
    :array
end
function _py_top_level_colon(code::AbstractString)
    depth = 0
    for c in code
        c in "([{" && (depth += 1)
        c in ")]}" && (depth -= 1)
        c == ':' && depth == 0 && return true
    end
    false
end
function _jax_numpy_placement(parts, values, keeps)
    kinds = map(_jax_part_kind, parts, values, keeps)
    arrays = findall(kind -> kind === :array, kinds)
    isempty(arrays) && return true
    length(arrays) == 1 || return false
    advanced = findall(kind -> kind !== :slice, kinds)
    last(advanced) - first(advanced) + 1 == length(advanced) ||
        !_any_of(kind -> kind === :slice, kinds[1:only(arrays)-1])
end
# Index parts that read each axis on its own: every non-scalar part becomes
# an array of positions whose axes are where Julia's result has them, with
# unit axes elsewhere, so the parts broadcast to Julia's result shape (in a
# read and in a write through `.at[...]` alike).
function _jax_orthogonal_parts(ctx::_JaxContext, x::_PyVal, parts, values, keeps)
    np = ctx.host === nothing ? "jnp" : "np"
    rank, offset = sum(keeps), 0
    map(enumerate(parts)) do (d, part)
        r = keeps[d]
        r == 0 && return part
        index = if _jax_part_kind(part, values[d], r) === :slice
            np * ".arange(" * _jax_dim_code(ctx, x, d) * ")" * (part == ":" ? "" : "[" * part * "]")
        else
            part
        end
        axes = [0:offset-1; offset+r:rank-1]
        offset += r
        isempty(axes) && return index
        np * ".expand_dims(" * index * ", (" * join(axes, ", ") * (length(axes) == 1 ? ",))" : "))")
    end
end

# The slice `lo:hi` of an axis, whose ends are known while tracing, as an index part;
# `nothing` for other ends. Python checks the ends while JAX traces.
function _jax_static_slice(ctx::_JaxContext, x::_PyVal, dim::Int, lo::_PyVal, hi::_PyVal)
    _jax_known(ctx, lo) && _jax_known(ctx, hi) || return nothing
    if isempty(x.extent)
        n = _jax_dim_code(ctx, x, dim)
        a, b = _py_atom(lo.code), _py_atom(hi.code)
        _jax_call(ctx, _runtime_check, [
            _PyVal("(($b < $a) or (1 <= $a and $b <= $n))", Bool, true),
            _PyVal(repr("BoundsError: range exceeds array bounds"), BoundsError)])
        # A negative Python stop counts from the end. Julia's range is
        # empty whenever its stop precedes its start.
        return ("(" * _jax_minus_one(lo) * " if $a <= $b else 0):($b if $a <= $b else 0)", 1, nothing)
    end
    ctx.host === nothing && x.T isa Type && x.T <: AbstractVector{<:Number} || return nothing
    # Read from a padded vector: a slice of its static length. Within the
    # vector's length it holds valid entries alone, and Julia refuses any
    # other, so the slice is not padded: its positions are the static range's.
    n = _jax_call(ctx, length, [x])::_PyVal
    _jax_call(ctx, _runtime_check,
        [_PyVal("jnp.logical_or(" * hi.code * " < " * lo.code * ", jnp.logical_and(" *
                lo.code * " >= 1, " * hi.code * " <= " * n.code * "))", Bool),
         _PyVal(repr("BoundsError: range exceeds array bounds"), BoundsError)])
    # A negative Python stop counts from the end; Julia's range is empty.
    stop = occursin(r"^[0-9]+$", hi.code) ? hi.code : "max(" * hi.code * ", 0)"
    (_jax_minus_one(lo) * ":" * stop, 1,
     _PyVal("jnp.arange(" * lo.code * ", " * _jax_plus_one(hi) * ")", UnitRange{Int}, true))
end

# One index position: the Python index text, how many dimensions it keeps (an
# index array keeps its own), and the index's value (`nothing` for a literal
# colon or a written range).
function _jax_index_part(ctx::_JaxContext, x::_PyVal, dim::Int, index; target::Bool = false)
    _jax_written_colon(index) && return (":", 1, nothing)
    if index isa Expr && index.head === :call && index.args[1] === :(:) &&
       length(index.args) == 3
        lo = _jax_range_end(ctx, _jax_bound_expr(ctx, x, dim, index.args[2]))
        hi = _jax_range_end(ctx, _jax_bound_expr(ctx, x, dim, index.args[3]))
        # Ends that are data with a static number of elements (a stop with a
        # static limit, or ends `_jax_trip_bound` bounds): a gather by the
        # range's elements, padded (`_jax_call_positional(::Colon)`).
        if !(_jax_known(ctx, lo) && _jax_known(ctx, hi))
            window = _jax_constant_range(ctx, lo, hi)
            window === nothing || return (_jax_index_positions(ctx, x, dim, window; target), 1, window)
            if !target && !isempty(x.extent) && x.T <: AbstractVector{<:Number} &&
                    _jax_mentions(index, :end)
                # The range uses this row's end, including in expressions
                # like end + 1. Check both bounds against its logical length.
                i = _jax_window(ctx, x, lo, hi)
                return (_py_infix("-", [i.code, "1"]), 1, i)
            end
            if _jax_known(ctx, lo) && !isempty(hi.limit) || _jax_trip_bound(ctx, lo, hi) !== nothing
                i = _jax_call_positional(ctx, Colon(), [lo, hi])
                return (_jax_index_positions(ctx, x, dim, i; target), 1, i)
            end
            # Ends that are data without a bound of their own, read from a
            # vector: the slice lies within the vector, whose stored size
            # bounds it (`_jax_window`).
            if !target && x.T isa Type && x.T <: AbstractVector{<:Number}
                i = _jax_window(ctx, x, lo, hi)
                return (_py_infix("-", [i.code, "1"]), 1, i)
            end
        end
        part = _jax_static_slice(ctx, x, dim, lo, hi)
        part === nothing || return part
        return (_jax_minus_one(lo) * ":" * hi.code, 1, nothing)
    end
    i = _jax_bound_expr(ctx, x, dim, index)
    i.T === Colon && return (":", 1, i)
    # `Bool <: Integer`, but a `Bool` index is no position: an array selects
    # with a mask of them, and refuses a single one, as Julia does.
    i.T === Bool && _jax_bool_index_error(ctx, index)
    _jax_logical(i.T) && return _jax_mask_part(ctx, x, i, dim; target)
    if _jax_is_scalar(i.T) && i.T <: Integer
        return (ctx.host === nothing ? _jax_minus_one(i) : _host_position(ctx, i), 0, i)
    end
    if _jax_is_array(i.T) && eltype(i.T) <: Integer
        # An index array keeps its axes, as Julia's `V[I]` has `I`'s shape.
        # `_jax_index` places them among the other indices' (`_jax_orthogonal_parts`).
        # Padding marks the valid entries of a vector only.
        r = ndims(i.T)
        r >= 1 || _jax_error("a gather by a rank-0 index array", _jax_where(ctx))
        r == 1 || isempty(i.extent) ||
            _jax_error("a gather by a padded rank-", r, " index array", _jax_where(ctx))
        # A range with a name, or one that a helper is given, is a slice too.
        ends = isempty(i.extent) && eltype(x.T) <: Number ? _jax_range_ends(ctx, i) : nothing
        part = ends === nothing ? nothing : _jax_static_slice(ctx, x, dim, ends.lo, ends.hi)
        part === nothing || return part
        return (ctx.host === nothing ? _jax_index_positions(ctx, x, dim, i; target) :
                _host_position(ctx, i), r, i)
    end
    _jax_error("the index `", index, "` (of type `", i.T, "`) has no JAX translation",
               _jax_where(ctx))
end
# The zero-based positions of the one-based index vector `i` along `x`'s axis
# `dim`. A read may use the padding of `i`, which repeats a position; an empty
# index has none to repeat, and the values stored there may be others. So a
# write's padding goes past the axis, where JAX drops the update.
function _jax_index_positions(ctx::_JaxContext, x::_PyVal, dim::Int, i::_PyVal; target::Bool)
    positions = _py_infix("-", [i.code, "1"])
    target && ctx.host === nothing && !isempty(i.extent) || return positions
    "jnp.where(" * _jax_mask(i) * ", " * positions * ", " * _jax_dim_code(ctx, x, dim) * ")"
end

# The positions of a slice `x[lo:hi]` of a vector whose ends are data. The
# slice has at most the vector's stored size, a static number, so it is a
# gather of that many positions from `lo`, the last one repeated past `hi`
# (padding repeats the last valid entry), with the range's length as the
# extent that reductions mask by. It is stored as wide as the vector; a
# broadcast or a scan that combines it with a row of its length stored
# narrower brings them to one width (`_jax_common_extent`,
# `_jax_scan_width`). A prefix `x[1:n]` keeps the vector's own storage or
# its range's (`_jax_prefix`). Julia checks a nonempty range's ends against
# the vector; an empty range reads nothing.
function _jax_window(ctx::_JaxContext, x::_PyVal, lo::_PyVal, hi::_PyVal)
    lo = _jax_bind!(ctx, :slice_start, lo)
    hi = _jax_bind!(ctx, :slice_stop, hi)
    count = _jax_bind!(ctx, :slice_length, _PyVal("jnp.maximum(" *
        _py_infix("+", [_py_infix("-", [hi.code, lo.code]), "1"]) * ", 0)", Int))
    n = _jax_call(ctx, length, [x])::_PyVal
    _jax_call(ctx, _runtime_check,
        [_PyVal("jnp.logical_or(" * count.code * " == 0, jnp.logical_and(" * lo.code *
                " >= 1, " * hi.code * " <= " * n.code * "))", Bool),
         _PyVal(repr("BoundsError: range exceeds array bounds"), BoundsError)])
    _PyVal("jnp.clip(" * lo.code * " + jnp.arange(" * _jax_dim_code(ctx, x, 1) * "), 1, " *
           "jnp.maximum(" * hi.code * ", 1))", Vector{Int}, false, count.code)
end

_jax_bool_index_error(ctx::_JaxContext, index) =
    _jax_error("indexing an array by the `Bool` `", index, "` (Julia refuses it: invalid index)",
               _jax_where(ctx))

# A logical index (a `Bool` vector, `A[mask, j]`): the entries where it is
# true, in order. The host takes NumPy's boolean mask, which also refuses a
# mask of another length, as Julia does. JAX shapes are static, so the device
# gathers at a padded position vector instead: the true positions, then the
# last of them repeated (padding repeats the last valid entry), with their
# count as the extent that reductions mask by. A write's padding is past the
# end, where JAX drops the update, so an all-false mask writes nothing. A
# padded mask counts only its valid entries.
function _jax_mask_part(ctx::_JaxContext, x::_PyVal, i::_PyVal, dim::Int; target::Bool = false)
    ndims(i.T) == 1 || _jax_error("a rank-", ndims(i.T), " `Bool` mask beside other indices",
                                  _jax_where(ctx))
    ctx.host === nothing || return ("np.asarray(" * i.code * ", dtype=bool)", 1, i)
    _jax_ragged(x.T) && _jax_error("a `Bool` mask of the groups of a ragged value has no ",
                                   "JAX translation", _jax_where(ctx))
    count_x = iszero(_jax_padded_axes(x) & (1 << (dim - 1))) ? _jax_dim_code(ctx, x, dim) : x.extent
    count_i = isempty(i.extent) ? _jax_dim_code(ctx, i, 1) : i.extent
    count_x == count_i || _jax_call(ctx, _runtime_check, [
        _PyVal("($count_x == $count_i)", Bool, isempty(i.extent) && isempty(x.extent)),
        _PyVal(repr("BoundsError: mask length differs from array axis $dim"), BoundsError)])
    # The positions of a mask that is data, or of the entries it leaves out,
    # computed once with their number.
    rest = match(r"^jnp\.logical_not\((\w+)\)$", i.code)
    key = isempty(i.extent) ? get(ctx.scope.prepared_keys, rest === nothing ? i.code : rest[1], nothing) : nothing
    if key !== nothing
        positions = _jax_prepared_bound!(ctx, rest === nothing ? :mask_positions : :rest_positions, key)
        return (positions, 1, _PyVal(positions, Vector{Int}))
    end
    if !isempty(i.extent) && ctx.mod.layout === :chains
        # A `:chains` cell's mask can be an `_RKChainRow`, which `jnp.logical_and` does not take.
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        i = _jax_bind!(ctx, :row, _PyVal("_rk_vcat_tail(" * i.code * ")", i.T, i.static,
            i.extent, i.limit, i.padded, i.origin, i.field_extents))
    end
    valid = isempty(i.extent) ? i.code : "jnp.logical_and(" * i.code * ", " * _jax_mask(i) * ")"
    mask = _jax_bind!(ctx, :mask, _PyVal(valid, Vector{Bool}))
    n = _py_atom(mask.code) * ".shape[0]"
    count = _jax_bind!(ctx, :count, _PyVal("jnp.sum(" * mask.code * ")", Int))
    fill = target ? n : "jnp.max(jnp.where(" * mask.code * ", jnp.arange(" * n * "), 0), initial=0)"
    positions = _jax_bind!(ctx, :positions,
        _PyVal("jnp.nonzero(" * mask.code * ", size=" * n * ", fill_value=" * fill * ")[0]",
               Vector{Int}, false, count.code))
    (positions.code, 1, positions)
end

# An index, or a range's end, of a prepared integer scalar is a `StaticInt`:
# its bounds are checked and its slice sized while tracing.
_jax_bound_expr(ctx::_JaxContext, x::_PyVal, dim::Int, index) =
    _jax_static_scalar!(ctx, _jax_index_expr(ctx, x, dim, index))
# The index `i` where a test compares it with a size. That is a Python integer,
# which would take the type of `i`: 300 does not fit 8 bits, nor 40000 an `Int16`.
function _jax_tested_index(ctx::_JaxContext, i::_PyVal)
    E = _jax_eltype(i.T)
    _jax_narrow_integer(E) && sizeof(E) < 4 ? _jax_as_integer(ctx, i, Int) : i
end
# An index expression in which `end` and `begin` name the bounds of `x`'s
# dimension `dim`.
function _jax_index_expr(ctx::_JaxContext, x::_PyVal, dim::Int, index)
    # A history access may already have resolved its index while checking
    # the storage layout. Reuse it without repeating any emitted effects.
    index isa _PyVal && return index
    function last_index()
        _jax_refuse_listed(ctx, x)
        ctx.host === nothing && !isempty(x.extent) && _jax_is_array(x.T) &&
            (!_jax_ragged(x.T) || _jax_group_rows(x)) ? _jax_call(ctx, size, [x, _jax_literal(dim)]) :
            _PyVal(_jax_dim_code(ctx, x, dim), Int, true)
    end
    index === :end && return last_index()
    index === :begin && return _PyVal("1", Int)
    if index isa Expr && (_jax_mentions(index, :end) || _jax_mentions(index, :begin))
        saved = copy(ctx.locals)
        try
            ctx.locals[:end] = last_index()
            ctx.locals[:begin] = _PyVal("1", Int)
            return _host_index_value(ctx, _jax_expr(ctx, index))
        finally
            empty!(ctx.locals); merge!(ctx.locals, saved)
        end
    end
    _host_index_value(ctx, _jax_expr(ctx, index))
end
# A host index that may be `nothing` (`findfirst`'s result): checked where it
# is used, raising as Julia's `x[nothing]` does, and an integer after.
function _host_index_value(ctx::_JaxContext, v::_PyVal)
    T = v.T
    (ctx.host === nothing || !(T isa Union) || !(Nothing <: T)) && return v
    S = Base.nonnothingtype(T)
    S isa Type && S <: Integer || return v
    x = _jax_bind!(ctx, :index, v)
    _jax_emit!(ctx, "if " * x.code * " is None:")
    _jax_emit!(ctx, "    raise IndexError(\"ArgumentError: invalid index: nothing of type Nothing\")")
    _PyVal(x.code, S, true)
end
# The length of `x`'s dimension `dim`; a host value may be a Python list.
_jax_dim_code(ctx::_JaxContext, x::_PyVal, dim::Int) = ctx.host === nothing ?
    (_jax_slots(x) ? _jax_slot_mask(x) : _py_atom(x.code)) * ".shape[" * string(dim - 1) * "]" :
    dim == 1 ? "len(" * x.code * ")" : "np.shape(" * x.code * ")[" * string(dim - 1) * "]"
_jax_mentions(ex, s::Symbol) = ex === s ||
    (ex isa Expr && !(ex.head === :ref) && any(a -> _jax_mentions(a, s), ex.args))

function _jax_minus_one(i::_PyVal)
    m = match(r"^-?[0-9]+$", i.code)
    m === nothing ? _py_infix("-", [i.code, "1"]) : string(parse(Int, i.code) - 1)
end

# `x.field` on a named tuple, or a dotted call `f.(args...)`.
function _jax_expr(ctx::_JaxContext, ::Val{:.}, ex)
    if length(ex.args) == 2 && ex.args[2] isa QuoteNode
        field = ex.args[2].value
        owner = ex.args[1]
        if owner isa Symbol && !_jax_has_local(ctx, owner)
            return _jax_value(ctx, _jax_resolve(ctx, ex), field)
        end
        x = _jax_expr(ctx, owner)
        return _jax_property(ctx, x, field)
    end
    if length(ex.args) == 2 && ex.args[2] isa Expr && ex.args[2].head === :tuple
        callee = ex.args[1]
        f = if callee isa Symbol && _jax_has_local(ctx, callee)
            _jax_local_callable(ctx, callee)
        elseif callee isa Expr && (callee.head === :-> ||
                (callee.head === :function && length(callee.args) == 2 &&
                 !(Meta.isexpr(callee.args[1], :call) || Meta.isexpr(callee.args[1], :where))))
            _jax_lambda_expr(ctx, callee).T.f
        elseif _jax_local_rooted(ctx, callee)
            # `d.cdf.(x)` of a local kernel object or record `d`.
            _jax_callable(_jax_expr(ctx, callee))
        else
            _jax_resolve(ctx, callee)
        end
        args = [_jax_expr(ctx, a) for a in ex.args[2].args]
        if _kernel_literal_power(callee, ex.args[2].args)
            args = _jax_literal_power_operands(ctx, f, args[1], ex.args[2].args[2])
            f = Base.literal_pow
        end
        return _jax_broadcast(ctx, f, args)
    end
    _jax_error("the construct `", ex, "` has no JAX translation", _jax_where(ctx))
end

function _jax_expr(ctx::_JaxContext, ::Val{Symbol("'")}, ex)
    x = _jax_expr(ctx, ex.args[1])
    _jax_call(ctx, adjoint, [x])
end

# Short-circuit operators: a static left side decides while tracing, so the
# right side runs only when Julia's would (a guard `n == k || throw(...)`); a
# traced left side combines both sides, and a throw on the right side is a
# check masked by the left (`_jax_call_positional(ctx, throw, ...)`).
_jax_expr(ctx::_JaxContext, ::Val{:&&}, ex) = _jax_short_circuit(ctx, ex, false)
_jax_expr(ctx::_JaxContext, ::Val{:||}, ex) = _jax_short_circuit(ctx, ex, true)

# Shared operands in a comparison chain are evaluated once. Later operands
# belong to the taken continuation, including their checks and accesses.
function _jax_expr(ctx::_JaxContext, ::Val{:comparison}, ex)
    function compare(left, i, right = _jax_expr(ctx, ex.args[i + 1]))
        last = i + 1 == length(ex.args)
        last || (right = _jax_bind!(ctx, :compared, right))
        condition = _jax_call(ctx, _jax_resolve(ctx, ex.args[i]), [left, right])
        last && return condition
        _jax_conditional(ctx, condition, () -> compare(right, i + 2),
                         () -> _jax_literal(false))
    end
    # Julia takes `b` first in `a < b < c`.
    if length(ex.args) > 3 && ex.args[1] isa Expr && ex.args[3] isa Expr
        second = _jax_bind!(ctx, :compared, _jax_expr(ctx, ex.args[3]))
        return compare(_jax_expr(ctx, ex.args[1]), 2, second)
    end
    compare(_jax_expr(ctx, ex.args[1]), 2)
end

function _jax_short_circuit(ctx::_JaxContext, ex, is_or::Bool)
    ctx.host === nothing || return _host_short_circuit(ctx, ex, is_or)
    a = _jax_lane_decision(ctx, ex)
    # A right side that rebinds an outer local (an assignment, or a helper's
    # writeback, `_jax_carried_names!`) runs only where Julia's does: it is
    # the `if` it means, whose branch carries the local out, as a statement
    # `a && b` is (`_jax_effect`).
    if any(n -> haskey(ctx.locals, n), _jax_carried_names!(ctx, Set{Symbol}(), ex.args[2]))
        condition = a === nothing ? ex.args[1] : a.code == "True"
        return _jax_if(ctx, is_or ? Expr(:if, condition, true, ex.args[2]) :
                                    Expr(:if, condition, ex.args[2], false), true)
    end
    a === nothing && (a = _jax_expr(ctx, ex.args[1]))
    if a.static
        rest = () -> _jax_expr(ctx, ex.args[2])
        decided = () -> _jax_literal(is_or)
        return is_or ? _jax_conditional(ctx, a, decided, rest) :
                       _jax_conditional(ctx, a, rest, decided)
    end
    # The right side runs where Julia's would, so a check in it (or a throw,
    # which is one) is masked by that: `a` for `&&`, `!a` for `||`.
    ctx.traced_branches += 1
    b = try
        _jax_with_guard(() -> _jax_expr(ctx, ex.args[2]), ctx.scope,
                        is_or ? "jnp.logical_not(" * a.code * ")" : a.code)
    finally
        ctx.traced_branches -= 1
    end
    # A right side that throws (`scale >= 0 || throw(...)`) is its check, and
    # the value is the left side's wherever the module does not raise.
    b.T === Union{} && return a
    _PyVal((is_or ? "jnp.logical_or(" : "jnp.logical_and(") * a.code * ", " * b.code * ")", Bool)
end

# The padding of a mapped collection's own axis (its entries past a valid
# count), apart from lengths inside its entries: a ragged row vector's
# lengths and a record vector's field lengths belong to each entry.
function _jax_entry_axis_extent(c::_PyVal)
    _jax_group_rows(c) && return c.field_extents[1]
    c.origin isa _JaxRecordLayout && _jax_is_array(c.T) && return c.origin.axis_extent
    _jax_entry_lengths(c) && return ""
    c.extent
end
# Whether a collection's `extent` holds lengths inside each entry: one row
# length per entry of a ragged vector of vectors, or a lengths tree per
# record of a vector of records with padded fields.
_jax_entry_lengths(c::_PyVal) = !isempty(c.extent) && _jax_is_array(c.T) &&
    ((_jax_ragged(c.T) && !_jax_outer_rows(c)) || _jax_holds_vectors(eltype(c.T)))
# Whether a record has an array among its fields, or in a record it holds. Where
# it has none, the extent of a vector of such records counts its rows, as after
# a selection by a mask.
_jax_holds_vectors(@nospecialize(T)) = _jax_is_tuple(T) &&
    any(F -> !(F isa Type) || F <: AbstractArray || _jax_holds_vectors(F), fieldtypes(T))

const _jax_desugar_do = Emission.desugar_do

# An element of the mapped collection `c`, named from `n`: its parameters of
# the mapped function are added to `params_code`, and what they are mapped over
# to `args_code`. An entry that carries lengths (a ragged row, a record with
# padded fields) keeps them: they are mapped beside the collection, as a plate
# maps a ragged argument with its lengths.
function _jax_mapped_element!(ctx::_JaxContext, params_code, args_code, n::Symbol, c::_PyVal, with_lengths::Bool)
    _jax_refuse_listed(ctx, c)
    element = _jax_fresh(ctx, n)
    push!(params_code, element); push!(args_code, c.code)
    with_lengths || return _PyVal(element, eltype(c.T))
    lengths = _jax_fresh(ctx, Symbol(n, :_lengths))
    push!(params_code, lengths); push!(args_code, _jax_row_lengths(c))
    padded = _jax_ragged(c.T) ? _jax_cell_axes(c) : _jax_padded_fields(c)
    levels = _jax_nested_rows(c.T) ? _jax_length_pair(lengths) : ()
    origin = c.origin isa _JaxRecordLayout ? _JaxRecordLayout(c.origin.fields, "", 0) :
             c.origin isa _JaxMatrixCells ? _jax_selected_origin(c, eltype(c.T), element) : nothing
    _PyVal(element, eltype(c.T), false, lengths, "", padded, origin, levels)
end

# `map(xs...) do args... body end`: the body as a function of one element of
# each collection, vectorized over them (padded collections stay padded). Any
# other `do` block is desugared into the call passing its lambda first.
function _jax_expr(ctx::_JaxContext, ::Val{:do}, ex)
    ctx.host === nothing || return _host_do(ctx, ex)
    call, lambda = ex.args
    call isa Expr && call.head === :call && lambda isa Expr && lambda.head === :-> ||
        _jax_error("the do-block `", ex, "` has no JAX translation", _jax_where(ctx))
    head = call.args[1]
    f = head isa Symbol && _jax_has_local(ctx, head) ? _jax_local_callable(ctx, head) :
        _jax_resolve(ctx, head)
    f === map || return _jax_expr(ctx, _jax_desugar_do(call, lambda))
    _jax_lambda_check_writes!(ctx, lambda, ex, Set{Symbol}())
    # A buffer of rows maps its assigned rows (`_jax_slots_rows` checks them).
    collections = [_jax_slots_rows(ctx, _jax_expr(ctx, a)) for a in call.args[2:end]]
    _all_of(c -> _jax_rank(c.T) == 1, collections) ||
        _jax_error("`map` over collections that are not vectors", _jax_where(ctx))
    params = lambda.args[1]
    names = params isa Symbol ? Symbol[params] : Symbol[p for p in params.args]
    length(names) == length(collections) ||
        _jax_error("a do-block with ", length(names), " arguments over ", length(collections),
                   " collections", _jax_where(ctx))
    _jax_map_elements(ctx, names, collections, _jax_element_hint(ctx, ex)) do elements
        for (n, e) in _zip(names, elements)
            ctx.locals[n] = e
        end
        _jax_expr(ctx, lambda.args[2])
    end
end

# Where a broadcast reads its vectors when their numbers of entries `counts` are known at
# run time only: a single entry at every position, and any other vector's last entry past
# its end, as padding does.
const _JAX_COMMON_POSITIONS = """
def _rk_common_positions(widths, counts):
    steps = jnp.arange(max(widths) if min(widths) else 0)
    return tuple(jnp.minimum(steps, jnp.maximum(n - 1, 0)) for n in counts)
"""
# The vectors `collections` with one common number of entries, where masks have selected
# some of them (`f.(rows[keep], w[other])`). Julia's broadcast (`repeating`) raises where
# the numbers differ and none is one; `map` stops at the shortest vector. Where one of them
# cannot be read so, `map` over vectors of which one mask selected some leaves the lengths
# to JAX, and the result is `nothing` otherwise.
function _jax_common_rows(ctx::_JaxContext, collections; repeating::Bool)
    extents = _unique(_jax_entry_axis_extent(c) for c in collections)
    length(extents) > 1 || return collections
    all(_jax_reads_rows, collections) ||
        return repeating || count(!isempty, extents) > 1 ? nothing : collections
    collections = [_jax_bind!(ctx, :operand, c) for c in collections]
    widths = [_py_atom(_jax_mapped_array(c)) * ".shape[0]" for c in collections]
    counts = _vector(_jax_entry_axis_extent, String, collections)
    for k in eachindex(counts)
        isempty(counts[k]) && (counts[k] = widths[k])
    end
    if !repeating
        # Past the common end each vector repeats its last common entry: Julia does not
        # reach the entries that a longer one has there, for which the function may have no
        # value or no derivative.
        extent = _jax_bind!(ctx, :count, _PyVal(foldl((n, m) -> "jnp.minimum($n, $m)", unique(counts)), Int)).code
        at = _jax_bind!(ctx, :positions, _PyVal("jnp.minimum(jnp.arange(min(" * join(widths, ", ") *
                                                ")), jnp.maximum($extent - 1, 0))", Vector{Int})).code
        return [_jax_rows_at(ctx, c, at, extent) for c in collections]
    end
    extent = _jax_broadcast_extent(ctx, unique(counts))
    message = repr(_JAX_BROADCAST_MISMATCH)
    _jax_check_once!(ctx, extent, message) do
        valid = join(("(($n == $extent) | ($n == 1))" for n in unique(counts)), " & ")
        _jax_masked_check(ctx, _PyVal(valid, Bool), message)
    end
    extent = _jax_bind!(ctx, :count, _PyVal(extent, Int)).code
    at = _jax_fresh(ctx, :positions)
    _jax_emit!(ctx, at * " = " * _jax_helper!(ctx, "_rk_common_positions", _JAX_COMMON_POSITIONS) *
        "((" * join(widths, ", ") * ",), (" * join(counts, ", ") * ",))")
    [_jax_rows_at(ctx, c, at * "[" * string(k - 1) * "]", extent) for (k, c) in enumerate(collections)]
end
# Whether `_jax_rows_at` reads the vector `c`: numbers, rows of numbers, or records. The
# extent of records that hold vectors has these vectors' lengths, not the number of rows.
_jax_reads_rows(c::_PyVal) = _jax_rank(c.T) == 1 && !_jax_adjoint_vector(c.T) &&
    (c.origin isa Union{_JaxRecordLayout,_JaxDenseRows} ||
     eltype(c.T) <: Number && c.origin isa Union{Nothing,_JaxOrigin,_JaxScanRange} ||
     c.origin === nothing && (_jax_record_rows(c.T) && !_jax_holds_vectors(eltype(c.T)) ||
      _jax_ragged(c.T) && eltype(eltype(c.T)) <: Number && !isempty(_jax_row_lengths(c))))
# The entries of `c` at the positions `at`, of which `extent` count.
function _jax_rows_at(ctx::_JaxContext, c::_PyVal, at::AbstractString, extent::AbstractString)
    c.origin isa _JaxRecordLayout && return _jax_layout_at(ctx, c, at, c.T, extent)
    read(code) = _py_atom(code) * "[" * at * "]"
    c.origin isa _JaxDenseRows && return _PyVal(read(c.code), c.T, false, extent, "", c.padded, c.origin)
    _jax_ragged(c.T) && return _jax_group_value(read(c.code), c.T, extent, read(_jax_row_lengths(c)))
    eltype(c.T) <: Number || return _PyVal("jax.tree.map(lambda a: a[" * at * "], " * c.code * ")", c.T, false, extent)
    # A `:chains` cell's row can be a lazy `_RKChainRow`, which reads one position at a time.
    lazy = ctx.mod.layout === :chains && ctx.host === nothing
    lazy && _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
    _PyVal(read(lazy ? "_rk_vcat_tail(" * c.code * ")" : c.origin === nothing ? c.code : "jnp.asarray(" * c.code * ")"),
           Vector{eltype(c.T)}, false, extent)
end

# The vector of `value(elements)`, where `elements` holds the element of each
# of `collections` at one position, named from `names`. With `repeating`, a
# collection of length one repeats for the others, as in a broadcast.
function _jax_map_elements(value, ctx::_JaxContext, names, collections, hint; repeating::Bool = false)
    aligned = _jax_common_rows(ctx, collections; repeating)
    aligned === nothing &&
        _jax_error(repeating ? "a broadcast" : "`map`", " over collections padded to different lengths", _jax_where(ctx))
    # Past their common end such vectors repeat an entry that Julia reads, but with no
    # entry selected there is none, and the function runs for no other.
    selected = ""
    if aligned !== collections
        collections, repeating = aligned, false
        selected = "(" * _jax_entry_axis_extent(first(collections)) * " > 0)"
    end
    mapped(call) = isempty(selected) ? call : _jax_if_nonempty(ctx, selected, "lambda: " * call)
    elements = _PyVal[]
    params_code = String[]
    args_code = String[]
    for (n, c) in _zip(names, collections)
        push!(elements, _jax_mapped_element!(ctx, params_code, args_code, n, c, _jax_entry_lengths(c)))
    end
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    group_index = isempty(selected) ? findfirst(_jax_group_rows, collections) : nothing
    active = group_index === nothing ? nothing : _jax_identifier(inner.used, :active)
    if active !== nothing
        group = collections[group_index]
        push!(params_code, active)
        push!(args_code, "jnp.arange(" * _py_atom(group.code) * ".shape[0]) < " * group.field_extents[1])
    end
    options = ""
    if repeating && ctx.mod.layout === :chains
        options = ", broadcast=True"
    elseif repeating
        _jax_helper!(ctx, "_rk_broadcast_cell_axis", _JAX_BROADCAST_CELL_AXIS)
        args_code = ["*" * _jax_helper!(ctx, "_rk_repeated_rows", _JAX_REPEATED_ROWS) *
                     "(" * join(args_code, ", ") * ")"]
    end
    saved = copy(ctx.locals)
    ctx.scope = inner
    result = try
        body() = value(elements)
        active !== nothing ? _jax_with_guard(body, inner, active) :
        isempty(selected) ? body() : _jax_with_guard(body, outer, selected)
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    _jax_translation_only(result) &&
        _jax_error("returning a callable or type from `map` has no JAX translation", _jax_where(ctx))
    E = _jax_typeof(result)
    T = Vector{E}
    axis = ""
    for c in collections
        a = _jax_entry_axis_extent(c)
        isempty(a) || (axis = a)
    end
    # An element with lengths of its own (a padded row of a ragged entry, a
    # record with such a field) returns them beside its value: the mapped
    # values are ragged rows, or records whose fields keep their lengths.
    if !isempty(result.extent)
        row = _jax_is_array(E) && E <: AbstractVector && eltype(E) <: Number
        matrix = E <: AbstractMatrix{<:Number}
        row || matrix || _jax_tuple_valued(E) && _jax_is_tuple(E) ||
            _jax_error("`map` whose elements are padded `", E, "` values", _jax_where(ctx))
        row || matrix || isempty(axis) ||
            _jax_error("`map` over a padded collection whose elements have lengths of their own",
                       _jax_where(ctx))
        fn = _jax_element_callable!(ctx, inner, hint, params_code,
                                    "(" * result.code * ", " * result.extent * ")")
        active === nothing || (fn = _jax_slots_active_cell(ctx, _py_atom(fn), params_code))
        values = _jax_fresh(ctx, row ? :rows : matrix ? :matrices : :records)
        lengths = _jax_fresh(ctx, row ? :row_lengths : matrix ? :matrix_sizes : :record_lengths)
        _jax_emit!(ctx, values * ", " * lengths * " = " *
                        mapped(_jax_mapper(ctx) * "(" * fn * options * ")(" * join(args_code, ", ") * ")"))
        if row || matrix
            layout = matrix ? _jax_matrix_cells(result) : nothing
            return isempty(axis) ? _PyVal(values, T, false, lengths, "", 0, layout) :
                                   _jax_group_value(values, T, axis, lengths, layout)
        end
        layout = result.origin isa _JaxRecordLayout ?
            _JaxRecordLayout(_vector(k -> _jax_record_field(result, k), _PyVal, 1:(fieldcount(E)::Int)), "", 0) : nothing
        return _PyVal(values, T, false, lengths, "", _jax_padded_fields(result), layout)
    end
    fn = _jax_element_callable!(ctx, inner, hint, params_code, result.code)
    active === nothing || (fn = _jax_slots_active_cell(ctx, _py_atom(fn), params_code))
    # Julia calls the function for no element of an empty vector. `jax.vmap` traces it then
    # too, and a check in it can raise: an empty vector maps to no values, as in a
    # comprehension (`_jax_collection_values`). Arrays keep their width where nothing raises.
    unmapped = isempty(selected) && active === nothing && !repeating && isempty(axis) && E isa Type &&
        (E <: Number || (_jax_element_array(E) || _jax_element_record(E)) &&
                        any(line -> startswith(lstrip(line), "raise "), inner.lines))
    if unmapped
        rows = _jax_bind!(ctx, :collection, first(collections))
        args_code[1] = rows.code
        entries = eltype(rows.T)
        stored = _jax_is_tuple(entries) ? first(_jax_record_leaf(rows.code, entries)) : rows.code
    end
    call = _jax_mapper(ctx) * "(" * fn * options * ")(" * join(args_code, ", ") * ")"
    unmapped && (call = _jax_unless_empty(call, _jax_no_values(E, false),
                                          _py_infix("<", ["0", _py_atom(stored) * ".shape[0]"])))
    v = _PyVal(mapped(call), T, false, axis)
    # Numerical arrays of one stored shape (every mapped element has the
    # shape of the others under `vmap`) stack into rows without padding: a
    # row read is the dense array it is, as an earlier plate's full rows are.
    _jax_ragged(T) && eltype(E) <: Number && return _jax_with_origin(v, _JaxDenseRows())
    # Records keep a padded collection's count on their own axis, apart from
    # any lengths of their fields.
    _jax_is_tuple(E) && !isempty(axis) &&
        return _PyVal(v.code, T, false, "", "", 0,
                      _JaxRecordLayout(_vector(k -> _jax_record_field(result, k), _PyVal, 1:(fieldcount(E)::Int)),
                                       axis, 1))
    v
end

# Generators and comprehensions: the element expression as a function of the
# iteration variable, `jax.vmap`ped over the range (a range with a
# data-dependent bound runs to its static limit; reductions mask the rest).
# Reductions combine the mapped values with any initial value.
const _JAX_GENERATOR_REDUCTIONS = Dict{Any,Tuple{String,String}}(
    sum => ("jnp.sum", "0.0"), prod => ("jnp.prod", "1.0"),
    maximum => ("jnp.max", "-jnp.inf"), minimum => ("jnp.min", "jnp.inf"),
    any => ("jnp.any", "False"), all => ("jnp.all", "True"))

# Whether a range from `lo` to `hi`, Python integers known while JAX traces,
# has elements: `true` or `false` when both are literals, else the Python
# condition. JAX traces a loop's body, and a `vmap`ped element, even for no
# steps, and one that gathers from an empty array then fails (`a[r]` in
# `for r in 1:length(a)` with `a` empty), so an empty range runs neither.
function _jax_nonempty(lo::AbstractString, hi::AbstractString)
    a, b = tryparse(Int, lo), tryparse(Int, hi)
    a !== nothing && b !== nothing && return a <= b
    _py_infix("<=", [lo, hi])
end
# `target = call` where `nonempty` (`_jax_nonempty`) holds, else `target =
# empty`, as Python decides while JAX traces.
function _jax_emit_unless_empty!(ctx::_JaxContext, target::AbstractString, call::AbstractString,
                                 empty::AbstractString, nonempty)
    nonempty === true && return _jax_emit!(ctx, target * " = " * call)
    nonempty === false && return _jax_emit!(ctx, target * " = " * empty)
    _jax_emit!(ctx, target * " = " * call * " if " * nonempty * " else " * empty)
end
# A loop's initial carry, bound to a name when the loop may not run (both
# branches of `_jax_emit_unless_empty!` read it).
function _jax_initial_carry(ctx::_JaxContext, initial, nonempty)
    code = "(" * join((v.code for v in initial), ", ") * (length(initial) == 1 ? ",)" : ")")
    nonempty === true ? code : _jax_bind!(ctx, :carry_init, _PyVal(code, Any)).code
end
# The values of a `vmap` over no elements: `E`s, and the filter's mask, of
# the static `shape` (one empty axis, or several, any of them empty). Records
# are no values of each field, and an array has no width.
_jax_no_values(@nospecialize(E), filtered::Bool, shape::AbstractString = "(0,)") =
    _jax_element_record(E) ? _jax_chain_tuple(_vector(F -> _jax_no_values(F, false, shape), String, fieldtypes(E))) :
    E <: AbstractArray ? _jax_no_values(eltype(E), false, rstrip(chop(shape), ',') * ", 0"^ndims(E) * ")") :
    filtered ? "(jnp.zeros(" * shape * ", dtype=" * _jax_dtype(E) * "), jnp.zeros(" * shape * ", dtype=jnp.bool_))" :
    "jnp.zeros(" * shape * ", dtype=" * _jax_dtype(E) * ")"
# `call` where `nonempty` (`_jax_nonempty`) holds, else `empty`, as one
# expression Python decides while JAX traces (`_jax_emit_unless_empty!` binds
# it instead).
_jax_unless_empty(call::AbstractString, empty::AbstractString, nonempty) =
    nonempty === true ? call : nonempty === false ? empty :
    call * " if " * nonempty * " else " * empty

# The value a translation is binding to an authored name, `target = <ex>`:
# a recipe's whole source (`c = [f(k) for k in 1:K]` in a kernel body) or an
# assignment's right side. A comprehension or `map` that is that whole
# expression names its element function after the target (`c_element`);
# any other is an `element`.
function _jax_with_target(build, ctx::_JaxContext, ex, name)
    saved = ctx.target
    ctx.target = name isa Symbol ? (ex, name) : nothing
    try
        build()
    finally
        ctx.target = saved
    end
end
_jax_element_hint(ctx::_JaxContext, ex) =
    ctx.target !== nothing && first(ctx.target) === ex ?
        Symbol(_jax_stable_name(last(ctx.target)), :_element) : :element

# The function a `jax.vmap` maps over the elements: `lambda <params>: <value>`
# when its body emitted no statement, as a branch arm without statements is
# (`_jax_emit_arm!`); otherwise a nested function, emitted before the call and
# named from `hint` against the names its body uses too.
function _jax_element_callable!(ctx::_JaxContext, inner::_JaxScope, hint, params, value_code)
    isempty(inner.lines) && return "lambda " * join(params, ", ") * ": " * value_code
    outer = ctx.scope
    fname = _jax_identifier(union(outer.used, inner.used, ctx.mod.used), hint)
    push!(outer.used, fname)
    push!(outer.lines, "    "^outer.indent * "def " * fname * "(" * join(params, ", ") * "):")
    append!(outer.lines, inner.lines)
    push!(outer.lines, "    "^inner.indent * "return " * value_code)
    fname
end

# A loop or generator range `_jax_loop_range` reads: `a:b`, `eachindex(x)`,
# `axes(x, 1)`, `Base.OneTo(n)`.
_jax_is_range_form(ctx::_JaxContext, iter) =
    iter isa Expr && iter.head === :call &&
    (_jax_colon_call(ctx, iter) ||
     length(iter.args) >= 2 && _jax_iterator_callee(ctx, iter) in (eachindex, axes) ||
     _jax_oneto_call(ctx, iter))
# The function that a loop's iterator `f(xs)` calls: `nothing` for any other
# iterator, and for `2 .* xs`, whose operator is no function.
_jax_iterator_callee(ctx::_JaxContext, iter) =
    iter isa Expr && iter.head === :call && _broadcast_operator_callee(iter.args[1]) === nothing &&
    !(iter.args[1] isa Symbol && _jax_has_local(ctx, iter.args[1])) ? _jax_resolve(ctx, iter.args[1]) : nothing
# `Base.OneTo(n)`, the range `1:n`.
_jax_oneto_call(ctx::_JaxContext, iter) =
    iter isa Expr && iter.head === :call && length(iter.args) == 2 &&
    _jax_iterator_callee(ctx, iter) in (Base.OneTo, Base.OneTo{Int}, Base.oneto)
# `a:b`, also as a generated body spells it, its callee qualified
# (`Base.:(:)`): a kernel's loop embedded in another kernel's loop is
# translated from that body (`_jax_source_call`). There `2 .* xs` has a qualified
# operator too, which is no function.
_jax_colon_call(ctx::_JaxContext, iter, nargs = 2) =
    iter isa Expr && iter.head === :call && length(iter.args) == nargs + 1 &&
    (iter.args[1] === :(:) ||
     iter.args[1] isa Union{GlobalRef,QuoteNode} && _broadcast_operator_callee(iter.args[1]) === nothing &&
     _jax_resolve(ctx, iter.args[1]) === Colon())

# A generator's element and whether its filter keeps it (`nothing` without a
# filter). Julia evaluates the filter at every element, and the element only
# where it holds. The mapped function runs at every element, so a filtered one
# is the conditional `c(j) ? f(j) : 0`, whose value the filter then drops: a
# skipped element's checks hold, and it reaches no derivative (`1 / x` at a
# skipped zero has an infinite one, which a mask alone turns into NaN).
function _jax_filtered_element(ctx::_JaxContext, body, condition)
    condition === nothing && return _jax_generator_element(ctx, body, true), nothing
    keep = _jax_static_scalar!(ctx, _jax_expr(ctx, condition))
    # A filter decided while emitting keeps every element or none. The
    # reduction over none still has the element's type.
    keep.code == "True" && return _jax_generator_element(ctx, body), keep
    keep.code == "False" && return _jax_with_guard(() -> _jax_generator_element(ctx, body), ctx.scope, keep.code), keep
    E = Ref{Any}()
    value = _jax_conditional(ctx, keep, () -> begin
            element = _jax_generator_element(ctx, body)
            E[] = _jax_typeof(element)
            element
        end, () -> _jax_literal(zero(E[] === Union{} ? Bool : E[])))
    value, keep
end
# An element every generator maps: a number, or with `arrays` also an array or
# a record (`_jax_element_record`), nothing of which is padded.
function _jax_generator_element(ctx::_JaxContext, body, arrays::Bool = false)
    value = _jax_expr(ctx, body)
    _jax_translation_only(value) &&
        _jax_error("storing a callable or type in a comprehension or generator has no JAX translation",
                   _jax_where(ctx))
    E = _jax_typeof(value)
    arrays && isempty(value.extent) && (_jax_element_array(E) || _jax_element_record(E)) ||
        _jax_number_element(ctx, E)
    value
end
_jax_element_vector(@nospecialize(E)) = E isa Type && E <: AbstractVector{<:Number} && isconcretetype(E) &&
    !(E <: AbstractRange)
_jax_element_array(@nospecialize(E)) = _jax_element_vector(E) ||
    E isa Type && E <: Array{<:Number} && isconcretetype(E) && ndims(E) > 0
# A tuple or named tuple of numbers, numerical arrays and further such records.
_jax_element_record(@nospecialize(E)) = E isa Type && E <: Union{Tuple,NamedTuple} && isconcretetype(E) &&
    fieldcount(E) > 0 && all(fieldtypes(E)) do F
        F <: Number || _jax_element_array(F) || _jax_element_record(F)
    end
# What `code` holds, the values of a generator with elements `E` and `rank`
# axes: an array of numbers, arrays as dense rows, or records as the tuple of
# their fields' arrays, the generator's axes first.
function _jax_generated(code, @nospecialize(E), rank::Int)
    T = Array{E,rank}
    origin = _jax_element_array(E) ? _JaxDenseRows() :
        _jax_element_record(E) && !_jax_columns(T) ? _jax_element_layout(E) : nothing
    _PyVal(code, T, false, "", "", 0, origin)
end
_jax_element_layout(@nospecialize(E)) = _JaxRecordLayout(
    [_PyVal("", F, false, "", "", 0, _jax_is_tuple(F) ? _jax_element_layout(F) : nothing) for F in fieldtypes(E)], "", 0)
# A reduction, a filter and a range that ends at data take numbers only.
_jax_number_element(ctx::_JaxContext, @nospecialize(E)) =
    E <: Number || _jax_error("a generator whose elements are `", E, "`", _jax_where(ctx))

# A generator over a vector's elements (`o.square for o in out`): `jax.vmap`
# of the element over the vector, or over the columns of a vector of tuples;
# a padded vector masks its padding as a filter does. An array of numbers or
# records with several axes has one map per axis. Returns the values, their
# masks and the number of elements of a padded vector.
function _jax_collection_values(ctx::_JaxContext, body, var::Symbol, iter, condition, hint)
    xs = _jax_stored_entries(ctx, _jax_expr(ctx, iter))
    # Dense rows (`_jax_dense_rows`) map one array per element.
    rows = _jax_dense_rows(ctx, xs)
    rows === nothing || (xs = rows)
    rank = _jax_rank(xs.T)
    # Where records have fields with lengths of their own, or a record layout,
    # the vector's own length is kept apart from its fields' lengths.
    with_lengths = _jax_entry_lengths(xs) && (xs.origin isa _JaxRecordLayout || _jax_padded_fields(xs) != 0)
    axis = with_lengths || xs.origin isa _JaxRecordLayout ? _jax_entry_axis_extent(xs) : xs.extent
    rank == 1 && (!_jax_ragged(xs.T) || rows !== nothing) ||
        xs.T <: Array && (eltype(xs.T) <: Number || _jax_element_record(eltype(xs.T))) &&
        isempty(xs.extent) && isempty(axis) && !_jax_packed_matrix(xs) ||
        _jax_error("a generator over a `", xs.T, "`", _jax_where(ctx))
    # An empty collection maps no element (`_jax_nonempty`).
    xs = _jax_bind!(ctx, :collection, xs)
    params_code, args_code = String[], String[]
    element = _jax_mapped_element!(ctx, params_code, args_code, var, xs, with_lengths)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    union!(inner.used, params_code)
    saved = copy(ctx.locals)
    ctx.scope = inner
    value, keep = try
        ctx.locals[var] = element
        _jax_filtered_element(ctx, body, condition)
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    f = _jax_element_callable!(ctx, inner, hint, params_code,
                               keep === nothing ? value.code : "(" * value.code * ", " * keep.code * ")")
    E = _jax_typeof(value)
    isempty(axis) || _jax_number_element(ctx, E)
    stored = _jax_is_tuple(eltype(xs.T)) ? first(_jax_record_leaf(xs.code, eltype(xs.T))) : xs.code
    lengths = [_py_atom(stored) * ".shape[" * string(k - 1) * "]" for k in 1:rank]
    nonempty = _jax_all_nonempty([_py_infix("<", ["0", n]) for n in lengths])
    shape = rank == 1 ? "(0,)" : "(" * join(lengths, ", ") * ")"
    masks = String[]
    for _ in 1:rank
        f = _jax_mapper(ctx) * "(" * f * ")"
    end
    mapped = f * "(" * join(args_code, ", ") * ")"
    if keep === nothing && isempty(axis)
        # Values no mask reads are an expression: the comprehension's target,
        # or the reduction over them, names them.
        values = _jax_unless_empty(mapped, _jax_no_values(E, false, shape), nonempty)
    elseif keep === nothing
        values = _jax_fresh(ctx, :values)
        _jax_emit_unless_empty!(ctx, values, mapped, _jax_no_values(E, false, shape), nonempty)
    else
        values = _jax_fresh(ctx, :values)
        kept = _jax_fresh(ctx, :kept)
        _jax_emit_unless_empty!(ctx, values * ", " * kept, mapped, _jax_no_values(E, true, shape), nonempty)
        push!(masks, kept)
    end
    isempty(axis) || push!(masks, "(jnp.arange(" * only(lengths) * ") < " * axis * ")")
    _jax_generated(values, E, rank), masks, axis
end

function _jax_generator_values(ctx::_JaxContext, gen::Expr, hint::Symbol = :element; reduction = nothing)
    # The elements are computed at once: a write to what is around them would
    # be lost.
    _jax_lambda_check_writes!(ctx, gen, gen, Set{Symbol}())
    body = gen.args[1]
    specs = Any[gen.args[2:end]...]
    condition = nothing
    if length(specs) == 1 && specs[1] isa Expr && specs[1].head === :filter
        condition = specs[1].args[1]
        specs = Any[specs[1].args[2:end]...]
    end
    !isempty(specs) && all(s -> s isa Expr && s.head === :(=) && length(s.args) == 2, specs) ||
        _jax_error("the generator `", gen, "` has no JAX translation", _jax_where(ctx))
    if length(specs) == 1
        target, iter = only(specs).args
        target isa Symbol && !_jax_is_range_form(ctx, iter) && !_jax_loop_iterator(ctx, iter) &&
            return _jax_collection_values(ctx, body, target, iter, condition, hint)
    end
    # A reduction consumes the whole range, except for short-circuiting
    # any/all. With a filter, only the predicate must run at every position.
    required = reduction in (sum, prod, maximum, minimum) ?
        (condition === nothing ? body : condition) : nothing
    _jax_product_values(ctx, body, specs, condition, hint, required)
end
# A generator over one or more iterators (`[f(i, j) for i in a, j in b]`): every
# iterator's indices, from the first iterator to the last, then the element
# over all of them (`_jax_indexed_values`). Julia evaluates each iterator
# before any element, outside the others' targets. A range is read as a
# range; any other iterator (a vector, `enumerate`, `zip`, a destructured
# element) is its positions, as one iterator's generator reads it.
function _jax_product_values(ctx::_JaxContext, body, specs::Vector{Any}, condition, hint, required,
                             vars::Vector{Any} = Any[], ranges::Vector{Tuple{_PyVal,_PyVal}} =
                             Tuple{_PyVal,_PyVal}[])
    k = length(vars) + 1
    k > length(specs) && return _jax_indexed_values(ctx, body, vars, condition, hint, ranges, required)
    target, iter = specs[k].args
    if target isa Symbol && _jax_is_range_form(ctx, iter)
        return _jax_product_values(ctx, body, specs, condition, hint, required, Any[vars..., target],
                                   [ranges..., _jax_range_ends(ctx, iter)])
    end
    _jax_with_loop_element(ctx, specs[k]) do var, n
        _jax_product_values(ctx, body, specs, condition, hint, required, Any[vars..., var],
                            [ranges..., (_jax_literal(1), n)])
    end
end
# Whether `iter` is a call of an iterator `_jax_loop_element` reads.
_jax_loop_iterator(ctx::_JaxContext, iter) = _jax_iterator_callee(ctx, iter) in (enumerate, zip, pairs)

# One index range of a generator: its ends, the number of steps where the ends
# are data, and whether a mask selects its elements.
const _JaxRangeAxis = @NamedTuple{lo::_PyVal, hi::_PyVal, bound::String, steps::String,
                                  stepped::Bool, reach::Union{Nothing,_PyVal}, masked::Bool}

# Prefer bounds from the range itself. A reduction can also bound the
# steps by a required read. Include one excess step to expose bad reads.
function _jax_generator_axis(ctx, lo, hi, required, var, vars)
    lo, hi, bound, steps = _jax_loop_range(ctx, lo, hi)
    unbounded = steps === nothing
    if unbounded
        n = required !== nothing && all(v -> v isa Symbol, vars) && allunique(vars) &&
            _jax_straight_element(required) ? _jax_read_capacity(ctx, required, var, vars) : nothing
        n === nothing && _jax_error("a loop whose ", lo.static ? "trip count" : "first index",
            " depends on data has no JAX translation: its number of steps needs a static ",
            "bound. Ends that are entries of integer arrays of the prepared data ",
            "(`jax_source(...; data)`) have one", _jax_where(ctx))
        if lo.static && lo.code == "1"
            bound, hi, steps = hi.code, _PyVal(_py_infix("+", [n, "1"]), Int, true), ""
        else
            steps = _py_infix("+", [n, "1"])
            lo, hi = _jax_bind!(ctx, :first, lo), _jax_bind!(ctx, :last, hi)
        end
    end
    stepped = !isempty(steps)
    reach = nothing
    if stepped
        reach = _jax_bind!(ctx, :reach, _PyVal(_py_infix("-", [hi.code, lo.code]), Int))
        if unbounded
            # A subtraction can wrap in either direction. On a nonempty
            # range a negative difference reaches every mapped step.
            span = "jnp.where(" * lo.code * " > " * hi.code * ", -1, jnp.where(" *
                   reach.code * " < 0, " * steps * ", " * reach.code * "))"
            reach = _jax_bind!(ctx, :reach, _PyVal(span, Int))
        end
    end
    _JaxRangeAxis((lo, hi, _field(String, bound), _field(String, steps), stepped, reach,
                   stepped || !isempty(bound)))
end

# The values over the product of index ranges `ranges`, one per target in
# `vars`: an array with one axis per range, entry `[i, j]` the element at the
# `i`th index of the first range and the `j`th of the second, Julia's
# `[f(a, b) for a in r, b in s]`. One range gives a vector.
function _jax_indexed_values(ctx::_JaxContext, body, vars::Vector{Any}, condition, hint,
                             ranges::Vector{Tuple{_PyVal,_PyVal}}, required)
    rank = length(ranges)
    # Ends that are data (`steps`): the element at step `k` is the range's
    # `lo + k` (clamped to `hi`), Julia's while `k <= hi - lo`. It is a lazy
    # branch, `jax.lax.cond`, whose other arm is a zero the reduction masks,
    # so a later step's reads reach neither value nor derivative (as a
    # stepped `for`, `_jax_stepped_for`).
    axes = _vector(_JaxRangeAxis, _zip(ranges, vars)) do ((lo, hi), var)
        _jax_generator_axis(ctx, lo, hi, required, var, vars)
    end
    masked = any(a -> a.masked, axes)
    indices_names = _vector(((a, var),) -> _jax_fresh(ctx, a.stepped ? :step : _jax_loop_hint(var)),
                            String, _zip(axes, vars))
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    union!(inner.used, indices_names)
    saved = copy(ctx.locals)
    ctx.scope = inner
    run = masked ? _JaxScope(inner) : inner
    returned = try
        if masked
            kept = _jax_fresh(ctx, :kept)
            within = String[_py_infix("<=", [index, a.stepped ? a.reach.code : a.bound])
                            for (a, index) in _zip(axes, indices_names) if a.masked]
            _jax_emit!(ctx, kept * " = " * (length(within) == 1 ? only(within) : _py_infix("&", within)))
            run_name = _jax_fresh(ctx, :element_body)
            run.indent = inner.indent + 1
            ctx.scope = run
        end
        element_indices = _vector(String, _zip(axes, vars, indices_names)) do (a, var, index)
            a.stepped || return index
            element_index = _jax_fresh(ctx, _jax_loop_hint(var))
            _jax_emit!(ctx, element_index * " = jnp.minimum(" * _py_infix("+", [a.lo.code, index]) *
                            ", " * a.hi.code * ")")
            element_index
        end
        # A collection's element is read under the guard, as the body's own
        # reads are.
        element = () -> (foreach((a, var, index) -> _jax_bind_loop!(ctx, var, _jax_range_index(index, a.lo, a.hi)),
                                 axes, vars, element_indices);
                         _jax_filtered_element(ctx, body, condition))
        value, keep = masked ? _jax_with_data_reach(() -> _jax_with_guard(element, run, kept)) :
            element()
        masked && _jax_number_element(ctx, _jax_typeof(value))
        if masked
            E = _jax_typeof(value)
            # Both arms return the element's type, and a filter's `Bool`.
            arm = "jnp.asarray(" * value.code * ", dtype=" * _jax_dtype(E) * ")"
            zero = "jnp.zeros((), dtype=" * _jax_dtype(E) * ")"
            if keep !== nothing
                arm = "(" * arm * ", jnp.asarray(" * keep.code * ", dtype=jnp.bool_))"
                zero = "(" * zero * ", jnp.zeros((), dtype=jnp.bool_))"
            end
            ctx.scope = inner
            push!(inner.lines, "    "^inner.indent * "def " * run_name * "():")
            append!(inner.lines, run.lines)
            push!(inner.lines, "    "^run.indent * "return " * arm)
            (value, keep, "jax.lax.cond(" * kept * ", " * run_name * ", lambda: " * zero * ")")
        else
            (value, keep, keep === nothing ? value.code : "(" * value.code * ", " * keep.code * ")")
        end
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    value, keep, element_code = returned
    # The arrays read at the index itself are mapped beside it.
    element_code, entries = rank == 1 && !masked ?
        _jax_mapped_entries!(ctx, inner, only(indices_names), only(axes), element_code) :
        (element_code, Pair{String,String}[])
    alone = isempty(entries) || _jax_names(vcat(inner.lines, element_code), only(indices_names))
    f = _jax_element_callable!(ctx, inner, hint, [alone ? indices_names : String[]; first.(entries)], element_code)
    # A range is bound only when a mask reads it: a data-dependent bound or
    # end compares each index with it.
    indices = _vector(String, axes) do a
        range = "jnp.arange(" * (a.stepped ? a.steps : a.lo.code * ", " * _jax_plus_one(a.hi)) * ")"
        a.masked ? _jax_bind!(ctx, a.stepped ? :steps : :indices, _PyVal(range, Vector{Int})).code : range
    end
    # Several ranges: one map per axis, the last innermost, each mapping its
    # own indices and passing the others whole, so the outermost axis is the
    # array's first.
    mapper = _jax_mapper(ctx)
    for k in (rank == 1 ? (1:0) : (rank:-1:1))
        f = mapper * "(" * f * ", in_axes=(" * join((j == k ? "0" : "None" for j in 1:rank), ", ") * "))"
    end
    mapped = rank == 1 ? mapper * "(" * f * ")(" *
        join([alone ? [only(indices)] : String[]; last.(entries)], ", ") * ")" :
        f * "(" * join(indices, ", ") * ")"
    E = _jax_typeof(value)
    # An empty range maps no element (`_jax_nonempty`); several map none when
    # any of them is empty.
    nonempty = _jax_all_nonempty([a.stepped ? _jax_nonempty("1", a.steps) : _jax_nonempty(a.lo.code, a.hi.code)
                                  for a in axes])
    shape = rank == 1 ? "(0,)" : "(" * join(_vector(_jax_axis_length, String, axes), ", ") * ")"
    masks = String[]
    if keep === nothing && !masked
        # Values no mask reads are an expression: the comprehension's target,
        # or the reduction over them, names them.
        values = _jax_unless_empty(mapped, _jax_no_values(E, false, shape), nonempty)
    elseif keep === nothing
        values = _jax_fresh(ctx, :values)
        _jax_emit_unless_empty!(ctx, values, mapped, _jax_no_values(E, false, shape), nonempty)
    else
        values = _jax_fresh(ctx, :values)
        kept = _jax_fresh(ctx, :kept)
        _jax_emit_unless_empty!(ctx, values * ", " * kept, mapped, _jax_no_values(E, true, shape), nonempty)
        push!(masks, kept)
    end
    # A data-dependent range masks the indices past its end, along its own
    # axis of several.
    for (k, (axis, index)) in enumerate(_zip(axes, indices))
        axis.masked || continue
        mask = _py_infix("<=", [index, axis.stepped ? axis.reach.code : axis.bound])
        rank == 1 || (mask = _py_atom(mask) * "[" * join((j == k ? ":" : "None" for j in 1:rank), ", ") * "]")
        push!(masks, mask)
    end
    # The number of Julia's elements, a comprehension's length. Several
    # ranges with data ends have none (a comprehension over them refuses).
    only_axis = first(axes)
    count = rank > 1 ? "" :
        only_axis.stepped ? "jnp.maximum(" * _py_infix("+", [only_axis.reach.code, "1"]) * ", 0)" :
        !isempty(only_axis.bound) ? _jax_range_count(only_axis.lo, _PyVal(only_axis.bound, Int)) : ""
    _jax_generated(values, E, rank), masks, count
end
# Whether every one of ranges' `_jax_nonempty` conditions holds: `true`,
# `false`, or the Python condition of those not known before tracing (each
# once, as two equal ranges test one).
function _jax_all_nonempty(conditions::Vector)
    any(c -> c === false, conditions) && return false
    pending = unique!(String[c for c in conditions if c !== true])
    isempty(pending) ? true : length(pending) == 1 ? only(pending) : _py_infix("and", pending)
end
# The static number of indices one axis of `_jax_indexed_values` maps: its
# steps, or its range's (to its static limit), at least zero.
function _jax_axis_length(a)
    a.stepped && return a.steps
    lo, hi = tryparse(Int, a.lo.code), tryparse(Int, a.hi.code)
    lo !== nothing && hi !== nothing && return string(max(hi - lo + 1, 0))
    "max(" * _jax_range_count(a.lo, a.hi) * ", 0)"
end

# The type of Julia's `sum` or `prod` of entries of type `E`: `Int` for a
# `Bool` or a narrow integer, which other reductions keep.
function _jax_reduced_type(f, @nospecialize(E))
    f in (sum, prod) && E isa Type && E <: Integer && isconcretetype(E) || return E
    R = _jax_return_type(f, Any[Vector{E}])
    R isa Type && R <: Integer && isconcretetype(R) ? R : E
end
# The same for each entry of an array reduced or accumulated along an axis.
function _jax_reduced_array_type(f, @nospecialize(T))
    T isa Type && T <: AbstractArray || return T
    E = _jax_reduced_type(f, eltype(T))
    E === eltype(T) ? T : Array{E,ndims(T)}
end

# The filter and every dynamic range must hold. Python's & binds more
# tightly than the comparison in an axis mask.
_jax_generator_mask(masks) = length(masks) == 1 ? only(masks) : _py_infix("&", masks)

# Julia throws for a sum, product or extremum without elements and without `init`.
# A length that JAX knows while tracing is tested then, and one that is data by
# `prepare_data` where it can (`_jax_nonempty_proof`).
function _jax_generator_nonempty!(ctx::_JaxContext, values::_PyVal, masks, count)
    check(valid) = _jax_call(ctx, _runtime_check, [valid,
        _PyVal(repr("ArgumentError: reducing over an empty collection is not allowed"), ArgumentError)])
    if isempty(masks)
        check(_PyVal("(" * _py_atom(values.code) * ".size > 0)", Bool, true))
    elseif length(masks) == 1 && !isempty(count)
        n, mark = _PyVal(count, Int), length(ctx.scope.lines)
        check(_jax_call(ctx, >, [n, _jax_literal(0)]))
        _jax_unless_cell_verdict!(ctx, mark, () -> _jax_nonempty_proof(ctx, n))
    else
        mask = _jax_generator_mask(masks)
        # Another, unmasked axis can have length zero.
        ndims(values.T) > 1 && (mask = "jnp.broadcast_to(" * mask * ", " * values.code * ".shape)")
        check(_PyVal("jnp.any(" * mask * ")", Bool))
    end
    nothing
end
function _jax_generator_reduce(ctx::_JaxContext, f, gen::Expr, kwargs)
    ctx.host === nothing || return _host_generator_reduce(ctx, f, gen, kwargs)
    values, masks, count = _jax_generator_values(ctx, gen; reduction = f)
    if f in (sum, prod, maximum, minimum) && !any(kw -> first(kw) === :init, kwargs)
        values = _jax_bind!(ctx, :values, values)
        _jax_generator_nonempty!(ctx, values, masks, count)
    end
    reduce, neutral = _JAX_GENERATOR_REDUCTIONS[f]
    E = eltype(values.T)
    _jax_number_element(ctx, E)
    if f in (maximum, minimum) && length(kwargs) == 1 && first(only(kwargs)) === :init
        init = _jax_expr(ctx, last(only(kwargs)))
        return _jax_generator_extremum(ctx, f, values.code, masks, E, init)
    end
    if !isempty(masks)
        (f === maximum || f === minimum) && E isa Type && E <: Integer && E !== Bool &&
            (values = _jax_bind!(ctx, :values, values))
        neutral = _jax_reduction_identity(f, values, neutral)
    end
    operand = isempty(masks) ? values.code :
        "jnp.where(" * _jax_generator_mask(masks) * ", " * values.code * ", " * neutral * ")"
    R = f in (any, all) ? Bool : _jax_reduced_type(f, E)
    result = _PyVal(reduce * "(" * operand * ")", R)
    for (k, v) in kwargs
        k === :init && f in (sum, prod) ||
            _jax_error("the keyword `", k, "` of `", f, "` over a generator", _jax_where(ctx))
        init = _jax_expr(ctx, v)
        # As `sum(x; init)` of an array (`_jax_entries_beside_init`).
        _jax_check_generator_init(ctx, init, E)
        _jax_float_type() === Float64 && init.T === Float64 && _jax_is_single(result) &&
            (result = _PyVal(reduce * "(jnp.asarray(" * operand * ", dtype=jnp.float64))", Float64))
        result = _PyVal(_py_infix(f === sum ? "+" : "*", [init.code, result.code]),
                        promote_type(_jax_typeof(init), R))
    end
    result
end

# The result of starting with pi is pi for no entries and a single
# precision number after the first. Neither Python reduction preserves both.
function _jax_check_generator_init(ctx, init, E)
    _jax_is_constant(init) && E isa Type && E <: Union{Float16,Float32} &&
        _jax_error("a generator of ", E, " with an irrational initial value has no fixed result type",
                   _jax_where(ctx))
end

# Give NumPy and JAX the initial value even when there are no entries.
# Their reductions convert it to the array's dtype, so promote first.
function _jax_generator_extremum(ctx, f, entries, masks, E, init)
    R = promote_type(E, _jax_typeof(init))
    R <: Real && isconcretetype(R) ||
        _jax_error("a generator extremum with initial type `", init.T, "` and entries `", E, "`", _jax_where(ctx))
    device = ctx.host === nothing
    np = device ? "jnp." : "np."
    dtype = device ? _jax_dtype(R) : _host_dtype(R)
    values = np * "asarray(" * entries * ", dtype=" * dtype * ")"
    mask = isempty(masks) ? "" : ", where=" * _jax_generator_mask(masks)
    name = f === maximum ? "max" : "min"
    _PyVal(np * name * "(" * values * ", initial=" * init.code * mask * ")", R, !device)
end

function _jax_expr(ctx::_JaxContext, ::Val{:comprehension}, ex)
    gen = only(ex.args)
    ctx.host !== nothing && gen isa Expr && gen.head === :flatten &&
        return _host_comprehension(ctx, gen)
    gen isa Expr && gen.head === :generator ||
        _jax_error("the comprehension `", ex, "` has no JAX translation", _jax_where(ctx))
    ctx.host === nothing || return _host_comprehension(ctx, gen)
    _jax_device_comprehension(ctx, gen, _jax_element_hint(ctx, ex))
end
# The JAX value of the comprehension `[gen]`, its element function named
# from `hint`. `collect(gen)` is the same array, and `stack(gen)` stacks it: with
# `stacked` the elements may also be arrays over several axes.
function _jax_device_comprehension(ctx::_JaxContext, gen::Expr, hint::Symbol; stacked::Bool = false)
    gen.args[2] isa Expr && gen.args[2].head === :filter &&
        _jax_error("a filtered comprehension has a data-dependent length", _jax_where(ctx))
    values, masks, count = _jax_generator_values(ctx, gen, hint)
    stacked || _jax_rank(values.T) == 1 || !_jax_element_array(eltype(values.T)) ||
        _jax_error("an array of ", _jax_element_vector(eltype(values.T)) ? "vectors" : "arrays", " with ", _jax_rank(values.T), " axes has no JAX translation. ",
                   "`stack(generator)` gives one array", _jax_where(ctx))
    isempty(masks) && return values
    # A padded array carries one length (`_PyVal`'s `extent`), so a matrix
    # whose axes end at data has no representation; a reduction masks them.
    _jax_rank(values.T) == 1 ||
        _jax_error("a comprehension over several iterators, one of whose ranges ends at data, ",
                   "has no JAX translation: its axes would need lengths of their own. ",
                   "A reduction over the same generator (`sum(f(i, j) for i in a, j in b)`) has one",
                   _jax_where(ctx))
    # A range with a data-dependent end: the vector is padded to its static
    # length, and its length is the number of the range's elements.
    _jax_repeat_last_valid(ctx, _PyVal(values.code, values.T, false, count))
end

# A typed comprehension `T[f(x) for x in xs]`: the comprehension, its
# elements converted to `T`. Each converts as Julia's `convert` does: one that
# `T` does not hold raises.
function _jax_expr(ctx::_JaxContext, ::Val{:typed_comprehension}, ex)
    T = _jax_type_operand(ctx, ex.args[1])
    gen = ex.args[2]
    gen isa Expr && (gen.head === :generator || ctx.host !== nothing && gen.head === :flatten) ||
        _jax_error("the comprehension `", ex, "` has no JAX translation", _jax_where(ctx))
    ctx.host === nothing || return _host_comprehension(ctx, gen, T)
    v = _jax_expr(ctx, Expr(:comprehension, gen))
    E = _jax_eltype(v.T)
    E isa Type && E <: T && return v
    T isa Type && isconcretetype(T) && T <: Union{AbstractFloat,Integer} && E isa Type && E <: Real ||
        _jax_error("converting the elements (`", E, "`) of `", ex, "` to `", T,
                   "` has no JAX translation", _jax_where(ctx))
    _jax_declared_conversion(ctx, Array{T,_jax_rank(v.T)}, v)
end

# A loop's carried value `k` after the loop. An array padded past its
# length (a data-sized allocation the loop fills, under any name for that
# length) leaves the loop with its padding repeating its last valid entry
# (`_jax_repeat_last_valid`), as a padded input's does. An entry past the
# length is not Julia's, so values are unchanged; but an allocation's zeros
# there would meet functions with no finite derivative at zero (`sqrt`,
# `log`), and a masked reduction's zero cotangent times that derivative is
# NaN in a reverse-mode gradient.
function _jax_loop_carried(ctx::_JaxContext, result::AbstractString, k::Int, v::_PyVal,
                           after::_PyVal = v)
    if _jax_moving(v)
        moved = _jax_length_unport(ctx, result * "[" * string(k - 1) * "]", v.T, v.origin.layout)
        return _jax_is_array(v.T) && !_jax_ragged(v.T) ? _jax_repeat_last_valid(ctx, moved) : moved
    end
    carried = _PyVal(result * "[" * string(k - 1) * "]", v.T, false, v.extent, v.limit,
                     v.padded, _jax_handed_origin(v), v.field_extents)
    carried = _jax_branch_constant(carried, v, after)
    if carried.origin === nothing
        carried = _jax_authored_branch_types(carried, v, after)
        if carried.origin isa NamedTuple && haskey(carried.origin, :authored_type_alternatives)
            carried = _PyVal(carried.code, carried.T, carried.static, carried.extent, carried.limit,
                carried.padded, merge(carried.origin::NamedTuple, (; authored_direct_branch = false)), carried.field_extents)
        end
    end
    ctx.host === nothing && _jax_is_array(v.T) && !_jax_ragged(v.T) && !isempty(v.extent) ||
        return carried
    _jax_repeat_last_valid(ctx, carried)
end

# A `while` loop: `jax.lax.while_loop` over the outer locals the body assigns.
# JAX differentiates it forward only; `jax.grad` through it raises JAX's own
# error, so a differentiated program writes the loop as a `for` over a range.
function _jax_expr(ctx::_JaxContext, ::Val{:while}, ex)
    ctx.host === nothing || return _host_while(ctx, ex)
    # A continue may skip the counter update, so that loop is not counted.
    body = _jax_continue_body(ex.args[2])
    counted = body === ex.args[2] ? _jax_counted_while(ctx, ex) : nothing
    counted === nothing || return _jax_device_for(ctx, counted...)
    exited = _jax_break_loop(ctx, ex)
    exited === nothing || return exited
    _jax_settled_carry(() -> _jax_carried_while(ctx, ex.args[1], body), ctx, ex)
end
function _jax_carried_while(ctx::_JaxContext, condition_ex, body)
    assigned = _jax_loop_carried_names(ctx, body)
    _jax_slot_aliases!(ctx, assigned)
    carried = sort!([n for n in assigned if haskey(ctx.locals, n)])
    isempty(carried) && _jax_error("a `while` loop that assigns no outer local", _jax_where(ctx))
    # Evaluate the first condition before turning the locals into device
    # carry. A shape-only false condition then avoids tracing an unreachable
    # body (which can index an empty array). Carry subsequent conditions so
    # every authored condition is evaluated exactly once.
    condition = _jax_bind!(ctx, :loop_test, _jax_expr(ctx, condition_ex))
    initial = [_jax_carry_value(ctx, ctx.locals[n]) for n in carried]
    # An inactive lane enters with a false test and takes no step
    # (`_jax_live_loop`). Its own test could otherwise hold forever there.
    live = _jax_live_loop(ctx)
    entry = live === nothing ? condition.code :
        "jnp.logical_and(" * condition.code * ", jnp.any(" * live * "))"
    carry_code = "(" * join((v.code for v in initial), ", ") * ", " * entry * ")"
    function loop_function(hint, build)
        fname = _jax_fresh(ctx, hint)
        carry = _jax_fresh(ctx, :carry)
        outer = ctx.scope
        inner = _JaxScope(outer)
        inner.indent = outer.indent + 1
        push!(inner.used, carry)
        saved = copy(ctx.locals)
        ctx.scope = inner
        result = try
            names = [_jax_identifier(inner.used, n) for n in carried]
            # `jax.vmap` runs the body for every row until the last one stops.
            # The carried test says whether this row still runs. Once it does
            # not, its checks hold.
            running = _jax_identifier(inner.used, :running)
            unpacked = "(" * join(names, ", ") * ", " * running * ") = " * carry
            _jax_emit!(ctx, unpacked)
            for (n, name, v) in _zip(carried, names, initial)
                ctx.locals[n] = _jax_carried_local(ctx, name, v)
            end
            built = _jax_with_lane(build, inner, running)
            named = Regex("\\b" * running * "\\b")
            any(line -> occursin(named, line), @view inner.lines[2:end]) || occursin(named, built) ||
                (inner.lines[1] = replace(inner.lines[1], ", " * running * ") = " => ", _) = "))
            built
        finally
            ctx.scope = outer
            empty!(ctx.locals); merge!(ctx.locals, saved)
        end
        push!(outer.lines, "    "^outer.indent * "def " * fname * "(" * carry * "):")
        append!(outer.lines, inner.lines)
        push!(outer.lines, "    "^inner.indent * "return " * result)
        fname
    end
    # A data first test may take no step where the loop runs.
    body_f = loop_function(:loop_body, () -> _jax_with_data_reach(!condition.static) do
        outside = copy(ctx.locals)
        _jax_hide_body_locals!(ctx, body)
        _jax_statements(ctx, body isa Expr && body.head === :block ? body.args : Any[body];
                        value = false)
        # The next test reads the outer locals again.
        _each(_jax_declared_locals!(Set{Symbol}(), body)) do n
            haskey(outside, n) ? (ctx.locals[n] = outside[n]) : delete!(ctx.locals, n)
        end
        _jax_carry_widens(ctx, carried, initial)
        next_condition = _jax_expr(ctx, condition_ex)
        left = _vector(((n, v),) -> _jax_carried_left(ctx, ctx.locals[n], v).code, String, _zip(carried, initial))
        "(" * join(left, ", ") * ", " * next_condition.code * ")"
    end)
    result = _jax_fresh(ctx, :loop_carry)
    call = "jax.lax.while_loop(lambda carry: carry[-1], " * body_f * ", " * carry_code * ")"
    _jax_emit_unless_empty!(ctx, result, call, carry_code, condition.static ? condition.code : true)
    for (k, (n, v)) in enumerate(_zip(carried, initial))
        ctx.locals[n] = _jax_carried_local(ctx, result * "[" * string(k - 1) * "]", v)
    end
    _PyVal("None", Nothing, true)
end

# A counted `while i < n` (or `<=`) whose body ends in its only assignment
# of `i`, `i = i + 1`, and assigns nothing `n` reads: the `for` over
# `i:(n - 1)` that sets `i` first, which `jax.grad` reverses (a `while_loop`
# only goes forward), with that range's translated ends. `n` is static or,
# from a static `i`, data with a static limit (a padded row's `length`, such
# as a vector computed in a plate cell). The loop leaves `i` at the value the
# `while` would.
function _jax_counted_while(ctx::_JaxContext, ex)
    condition, body = ex.args
    condition isa Expr && condition.head === :call && length(condition.args) == 3 &&
        condition.args[1] in (:<, :<=) && condition.args[2] isa Symbol || return nothing
    i, limit = condition.args[2], condition.args[3]
    haskey(ctx.locals, i) && _jax_typeof(ctx.locals[i]) <: Integer || return nothing
    statements = body isa Expr && body.head === :block ? body.args : Any[body]
    last = findlast(st -> !(st isa LineNumberNode), statements)
    last === nothing && return nothing
    step = statements[last]
    step == :($i = $i + 1) || step == :($i += 1) || return nothing
    assigned = Set{Symbol}()
    _each(st -> _jax_carried_names!(ctx, assigned, st), statements[1:last-1])
    i in assigned && return nothing
    # A body that changes the limit is not counted: the `while` reads it at
    # every step, a range only once.
    any(in(assigned), _kernel_collect_symbols!(Set{Symbol}(), limit)) && return nothing
    last_ex = condition.args[1] === :< ? :($limit - 1) : limit
    lo, hi = ctx.locals[i], _jax_expr(ctx, last_ex)
    _jax_typeof(hi) <: Integer || return nothing
    hi.static || lo.static && !isempty(hi.limit) || return nothing
    k = gensym(i)
    Expr(:for, :($k = $i:$last_ex), Expr(:block, :($i = $k), statements...)), (lo, hi)
end

# `x`, a padded array, with each slot past its extent along its padded axes
# holding the last valid entry along that axis (the first, when there is
# none): the padding a padded value holds (`_PyVal`'s `extent`). An array
# whose padded axes are not known is returned as it is.
function _jax_repeat_last_valid(ctx::_JaxContext, x::_PyVal)
    _jax_slots(x) && return _jax_slots_repeat(ctx, x)
    axes = _jax_vector_like(x.T) && !(x.T <: AbstractVector) ? 0 : _jax_padded_axes(x)
    axes == 0 && return x
    final = _jax_bind!(ctx, :last_valid, _PyVal("jnp.maximum(" * x.extent * " - 1, 0)", Int))
    for k in 1:_jax_rank(x.T)
        axes & (1 << (k - 1)) == 0 && continue
        y = _jax_bind!(ctx, :padded, x)
        edge = "jax.lax.dynamic_index_in_dim(" * y.code * ", " * final.code * ", " *
               string(k - 1) * ", keepdims=True)"
        filled = "jnp.where(" * _jax_padded_mask(y, 1 << (k - 1)) * ", " * y.code * ", " * edge * ")"
        # A shape-derived capacity can be zero. There is no edge to read
        # then; select at Python trace time before building the indexed read.
        filled = "(" * y.code * " if " * y.code * ".shape[" * string(k - 1) *
                 "] == 0 else " * filled * ")"
        x = _jax_bind!(ctx, :padded, _PyVal(filled, x.T, false, x.extent, x.limit, x.padded,
                                              x.origin, x.field_extents))
    end
    x
end

# A range loop carries the outer locals the body updates, including indexed
# writes. An early exit or a data-dependent extent can stop its value loop.
# The same guarded body has a bounded scan representation for ordinary AD.
# Iteration over a collection binds its elements from the current position.
function _jax_expr(ctx::_JaxContext, ::Val{:for}, ex)
    # `for j in a, i in b` is the nest of its loops (`_nested_loop_iterations`).
    nest = _nested_loop_iterations(ex)
    if nest !== ex
        _jax_respell_source!(ctx, ex, nest)
        return _jax_expr(ctx, nest)
    end
    ctx.host === nothing || return _host_for(ctx, ex)
    _jax_device_for(ctx, ex)
end

function _jax_device_for(ctx, ex, bounds = nothing)
    exited = _jax_break_loop(ctx, ex, bounds)
    exited === nothing || return exited
    binding, authored = ex.args
    body = _jax_continue_body(authored)
    body === authored || _jax_respell_source!(ctx, authored, body)
    _jax_for(ctx, binding, body, nothing, bounds)
end

function _jax_for(ctx, binding, body, running, bounds)
    binding isa Expr && binding.head === :(=) && length(binding.args) == 2 ||
        _jax_error("the loop binding `", binding, "` has no JAX translation", _jax_where(ctx))
    target, iter = binding.args
    if target isa Symbol && _jax_is_range_form(ctx, iter)
        ends = bounds === nothing ? _jax_range_ends(ctx, iter) : bounds
        return _jax_range_for(ctx, target, body, ends...; running)
    elseif target isa Symbol && _jax_colon_call(ctx, iter, 3) && iter.args[3] === -1
        # Evaluate the ends once, in source order. The increasing counter
        # spans the same interval, including when the interval is empty.
        hi = _jax_descending_end(ctx, :first, iter.args[2])
        lo = _jax_descending_end(ctx, :last, iter.args[4])
        return _jax_range_for(ctx, _JaxDescendingIndex(target), body, lo, hi; running)
    end
    _jax_with_loop_element(ctx, binding) do var, n
        _jax_range_for(ctx, var, body, _jax_literal(1), n; running)
    end
end

# The end `v` of a range of `Int`s, whose steps and counts are computed with it:
# `n + 1` of a `UInt8` n of 255 would be 0.
_jax_range_end(ctx::_JaxContext, v::_PyVal) =
    _jax_narrow_integer(v.T) ? _jax_as_integer(ctx, v, Int) : v
# A literal -1 promotes narrower endpoints to Int in Julia. It has no `UInt64`.
function _jax_descending_end(ctx, hint, ex)
    v = _jax_static_scalar!(ctx, _jax_expr(ctx, ex))
    _jax_fixed_integer(v.T) && v.T !== UInt64 ||
        _jax_error("a descending loop end of type `", v.T, "`", _jax_where(ctx))
    v = _jax_declared_conversion(ctx, Int, v)
    _jax_int_literal(v) ? v : _jax_bind!(ctx, hint, v)
end

# A loop from `lo` to `hi` binding `var` (a name, or a collection's element
# targets, `_JaxLoopElement`) at each index.
function _jax_range_for(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal; running = nothing)
    if running === nothing && var isa Symbol && lo.static && lo.code == "1" && hi.static
        copied = _jax_prefix_store(ctx, var, body, hi)
        copied === nothing || return copied
        mapped = _jax_signed_map(ctx, var, body, lo, hi)
        mapped === nothing || return mapped
    end
    if running === nothing
        mapped = @something(_jax_mapped_rows(ctx, var, body, lo, hi),
                            _jax_recurring_rows(ctx, var, body, lo, hi), Some(nothing))
        mapped === nothing || return mapped
    end
    _jax_sequential_range(ctx, var, body, lo, hi; running)
end
_jax_sequential_range(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal; running = nothing) =
    _jax_settled_carry(() -> _jax_carried_range(ctx, var, body, lo, hi; running), ctx, body)
function _jax_carried_range(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal; running = nothing)
    exact = ctx.mod.layout === :chains && _jax_padded_stop(lo, hi)
    if !exact
        if _jax_padded_stop(lo, hi)
            return _jax_stepped_for(ctx, var, body, lo, hi, _jax_trip_bound(ctx, lo, hi); running)
        end
        lo, hi, _, steps = _jax_loop_range(ctx, lo, hi)
        steps === nothing || isempty(steps) || return _jax_stepped_for(ctx, var, body, lo, hi, steps; running)
    end
    assigned = _jax_loop_carried_names(ctx, body)
    _jax_slot_aliases!(ctx, assigned)
    targets = _jax_loop_targets(var)
    carried = sort!([n for n in assigned if haskey(ctx.locals, n) && !(n in targets)])
    initial = [_jax_carry_value(ctx, ctx.locals[n]) for n in carried]
    fname = _jax_fresh(ctx, :loop_body)
    index = _jax_fresh(ctx, _jax_loop_hint(var))
    carry = _jax_fresh(ctx, :carry)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    push!(inner.used, index, carry)
    saved = copy(ctx.locals)
    ctx.scope = inner
    names = String[_jax_identifier(inner.used, n) for n in carried]
    updated = try
        isempty(names) || _jax_emit!(ctx, _jax_tuple_code([_PyVal(n, Any) for n in names]) * " = " * carry)
        for (n, name, v) in _zip(carried, names, initial)
            ctx.locals[n] = _jax_carried_local(ctx, name, v)
        end
        # A range with a data end may take no step where the loop runs.
        take_step() = _jax_with_data_reach(!(lo.static && hi.static)) do
            _jax_bind_loop!(ctx, var, _jax_range_index(index, lo, hi))
            _jax_hide_body_locals!(ctx, body)
            statements = body isa Expr && body.head === :block ? body.args : Any[body]
            _jax_statements(ctx, statements; value = false)
            _jax_carry_widens(ctx, carried, initial)
        end
        # `jax.vmap` runs the body for every cell until the longest loop ends.
        # A finished cell's index stays one past its own last step, where its
        # checks hold.
        if exact || (lo.static && hi.static)
            take_step()
        else
            _jax_with_lane(take_step, inner, _py_infix("<=", [index, hi.code]))
        end
        _vector(((n, v),) -> _jax_carried_left(ctx, ctx.locals[n], v), _PyVal, _zip(carried, initial))
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    any(_jax_translation_only, updated) &&
        _jax_error("carrying a callable or type across a loop has no JAX translation", _jax_where(ctx))
    checks = _jax_loop_checks!(ctx, inner, names, carry)
    push!(outer.lines, "    "^outer.indent * "def " * fname * "(" * index * ", " * carry * "):")
    append!(outer.lines, inner.lines)
    results = checks === nothing ? updated : push!(_PyVal[v for v in updated], checks.failed)
    push!(outer.lines, "    "^inner.indent * "return " * _jax_tuple_code(results))
    # An empty range runs no loop: the carry keeps its initial values
    # (`_jax_nonempty`).
    nonempty = exact ? _jax_nonempty(lo.code, hi.limit) :
               lo.static && hi.static ? _jax_nonempty(lo.code, hi.code) : true
    init = _jax_initial_carry(ctx, append!(_PyVal[v for v in initial], _jax_checks_start(checks)), nonempty)
    result = _jax_fresh(ctx, :loop_carry)
    # `fori_loop` takes bounds of one integer type, as Julia's range has one. A
    # caller's int32 for an `Int` input would differ from a bound computed as int64.
    first_step, stop = lo.code, _jax_plus_one(hi)
    if !lo.static && !hi.static && lo.T isa Type && hi.T isa Type && lo.T <: Integer && hi.T <: Integer
        T = promote_type(lo.T, hi.T)
        first_step = _jax_limited_integer(ctx, lo, T)
        stop = _jax_limited_integer(ctx, _PyVal(stop, hi.T), T)
    end
    args = join((first_step, stop, fname, init), ", ")
    call = if exact
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        slot = running === nothing ? "" : ", " * string(_jax_running_slot(carried, running))
        "_rk_chain_fori(" * args * ", " * hi.limit * slot * ")"
    else
        _jax_fori_call(ctx, args, carried, running)
    end
    _jax_emit_unless_empty!(ctx, result, call, init, nonempty)
    _jax_report_checks!(ctx, checks, result * "[-1]")
    for (k, (n, v)) in enumerate(_zip(carried, initial))
        ctx.locals[n] = _jax_loop_carried(ctx, result, k, v, updated[k])
    end
    _PyVal("None", Nothing, true)
end

# At counter k in lo:hi, bind the authored index of hi:-1:lo. Keep its
# interval proof for nested loops such as (i + 1):hi in back substitution.
struct _JaxDescendingIndex
    target::Symbol
end
_jax_loop_targets(var::_JaxDescendingIndex) = (var.target,)
_jax_loop_hint(::_JaxDescendingIndex) = :position
function _jax_bind_loop!(ctx::_JaxContext, var::_JaxDescendingIndex, index::_PyVal)
    bounds = index.origin::_JaxBetween
    offset = _py_infix("-", [index.code, bounds.lo.code])
    code = _py_infix("-", [bounds.hi.code, offset])
    ctx.locals[var.target] = _jax_bind!(ctx, var.target, _jax_range_index(code, bounds.lo, bounds.hi))
    nothing
end

# A loop over the elements of a vector, or of `enumerate` of one, is the
# loop over its positions `1:length(xs)` (static, padded or data ends, as
# `_jax_range_for` takes them), which binds the authored targets at each
# position to the element Julia's iteration produces there: `v in xs` binds
# `xs[k]`, `(i, v) in enumerate(xs)` the pair `(k, xs[k])`. The targets are
# the iteration's own, as Julia's `for` binds them afresh, so they are never
# carried and an outer local of the same name keeps its value. A collection
# that is a local is read at each position, so a body writing it reads its
# own writes at later positions, as Julia's array iteration does; any other
# collection is computed once, before the loop.
struct _JaxLoopElement
    target::Any       # the authored target, a name or a tuple of targets
    element::Any      # the element at `position`, as source
    position::Symbol  # the position's name in `element`
end
_jax_loop_targets(var::Symbol) = (var,)
_jax_loop_targets(e::_JaxLoopElement) = _jax_assigned_target!(Set{Symbol}(), e.target)
_jax_loop_hint(var::Symbol) = var
_jax_loop_hint(::_JaxLoopElement) = :position
_jax_bind_loop!(ctx::_JaxContext, var::Symbol, index::_PyVal) = (ctx.locals[var] = index; nothing)
function _jax_bind_loop!(ctx::_JaxContext, e::_JaxLoopElement, index::_PyVal)
    ctx.locals[e.position] = index
    _jax_bind_targets!(ctx, e.target, e.element)
end
# `target = element`, where an element that is a tuple of parts
# (`enumerate`'s pair) binds a tuple target part by part, and a name bound to
# the position names the position itself.
function _jax_bind_targets!(ctx::_JaxContext, target, element)
    if target isa Expr && target.head === :tuple && !_jax_property_destructuring(target) &&
       element isa Expr && element.head === :tuple && length(target.args) == length(element.args)
        foreach((t, e) -> _jax_bind_targets!(ctx, t, e), target.args, element.args)
    elseif target isa Symbol && element isa Symbol
        ctx.locals[target] = ctx.locals[element]
    else
        _jax_destructure!(ctx, target, _jax_expr(ctx, element))
    end
    nothing
end

# `f(var, n)` of the targets of `binding`, a loop over a collection, and its
# number of elements: the elements are bound from the position,
# `_JaxLoopElement`. Collections computed for it are bound before `f` runs
# and released after.
function _jax_with_loop_element(f, ctx::_JaxContext, binding::Expr)
    target, iter = binding.args
    temporaries = Symbol[]
    position = gensym(:position)
    try
        n, element = _jax_loop_element(ctx, binding, iter, position, temporaries)
        f(_JaxLoopElement(target, element, position), n)
    finally
        _each(t -> delete!(ctx.locals, t), temporaries)
    end
end

# The number of elements `iter` iterates and its element at `position`, as
# source: `enumerate` and `pairs` pair the position with the element, `zip`
# runs to its shortest iterator (a padded length's limit the least of the
# limits, as for any padded range), and any other iterator is a vector,
# read at the position.
function _jax_loop_element(ctx::_JaxContext, binding, iter, position::Symbol,
                           temporaries::Vector{Symbol})
    f = _jax_iterator_callee(ctx, iter)
    # The keys of a vector, which `pairs` gives, are its positions.
    if (f === enumerate || f === pairs) && length(iter.args) == 2
        n, element = _jax_loop_element(ctx, binding, iter.args[2], position, temporaries)
        return n, Expr(:tuple, position, element)
    elseif f === zip && length(iter.args) >= 2 && !_any_of(a -> a isa Expr && a.head === :..., iter.args)
        parts = [_jax_loop_element(ctx, binding, a, position, temporaries) for a in iter.args[2:end]]
        return _jax_shortest(ctx, binding, first.(parts)), Expr(:tuple, last.(parts)...)
    end
    if _jax_is_range_form(ctx, iter)
        # `1:n` and `eachindex(xs)` give the position itself.
        lo, hi = _jax_range_ends(ctx, iter)
        lo.static && lo.code == "1" && return hi, position
    end
    (f === Colon() || _jax_is_range_form(ctx, iter)) &&
        _jax_error("the loop range `", iter, "` in `", binding, "` has no JAX translation",
                   _jax_where(ctx))
    collection = if iter isa Symbol && _jax_has_local(ctx, iter) &&
                    !(get(ctx.locals, iter, nothing) isa _PyVal && _jax_record_array(ctx.locals[iter]))
        iter
    else
        name = gensym(:collection)
        ctx.locals[name] = _jax_bind!(ctx, :collection, _jax_stored_entries(ctx, _jax_expr(ctx, iter)))
        push!(temporaries, name)
        name
    end
    xs = ctx.locals[collection]
    # A range value (`r = 1:n`, or one `prepare_data` computed, such as
    # `1:prod(d.modes)`) is the vector of its elements, as a generator over it
    # reads it: the loop runs over its positions, to its stored length.
    _jax_is_array(xs.T) && _jax_rank(xs.T) == 1 ||
        _jax_error("the loop binding `", binding, "` iterates a `", xs.T, "`: a JAX loop ",
                   "iterates a range, or the elements of a vector", _jax_where(ctx))
    _jax_function_call(ctx, length, [xs]), Expr(:ref, collection, position)
end
# The least of iterators' lengths `ns`, `zip`'s: static when every one is,
# else data whose limit is the least static bound (a static length, or a
# padded length's limit).
function _jax_shortest(ctx::_JaxContext, binding, ns::Vector{_PyVal})
    length(ns) == 1 && return only(ns)
    all(n -> n.static, ns) && return _PyVal("min(" * join((n.code for n in ns), ", ") * ")", Int, true)
    bounds = [n.static ? n.code : n.limit for n in ns]
    any(isempty, bounds) &&
        _jax_error("the loop binding `", binding, "` zips an iterator whose length is data ",
                   "without a static bound", _jax_where(ctx))
    code = foldl((a, b) -> "jnp.minimum(" * a * ", " * b * ")", (n.code for n in ns))
    _PyVal(code, Int, false, "", "min(" * join(bounds, ", ") * ")")
end

# A continue ends only this loop's iteration. Normalize its remaining
# statements into the falling-through branch, using the same continuation
# transformation as body-level returns. Nested loops normalize themselves.
function _jax_continue_body(body, break_flag = nothing)
    changed = Ref(false)
    function replace_jump(ex)
        ex isa Expr || return ex
        ex.head in (:for, :while, :->, :function, :quote, :inert) && return ex
        if ex.head === :continue
            changed[] = true
            return Expr(:return, nothing)
        elseif ex.head === :break && break_flag !== nothing
            changed[] = true
            return Expr(:block, Expr(:(=), break_flag, false), Expr(:return, nothing))
        end
        Expr(ex.head, Any[replace_jump(a) for a in ex.args]...)
    end
    normalized = replace_jump(body)
    changed[] || return body
    try
        _traceable_tail_body(normalized, :iteration, "jax_source")
    catch e
        e isa ArgumentError || rethrow()
        _jax_error("a nested `break` or `continue` in the loop has no JAX translation. ",
                   "Move the exit to the body of the loop")
    end
end

# An exit belongs to its nearest loop. The existing continuation transform
# skips the rest of the current iteration. The for loop's carried Boolean
# also tells the runtime when to stop advancing its index.
function _jax_break_loop(ctx, ex, bounds = nothing)
    function has_break(body)
        body isa Expr || return false
        body.head in (:for, :while, :->, :function, :quote, :inert) && return false
        body.head === :break || any(has_break, body.args)
    end
    body = ex.args[2]
    has_break(body) || return nothing
    running = gensym(:running)
    ctx.locals[running] = _jax_literal(true)
    body = _jax_continue_body(body, running)
    try
        if ex.head === :for
            return _jax_for(ctx, ex.args[1], Expr(:if, running, body), running, bounds)
        end
        _jax_expr(ctx, Expr(:while, Expr(:if, running, ex.args[1], false), body))
    finally
        delete!(ctx.locals, running)
    end
end

# Runs a kernel traced with JAX as a Triton function, where Pallas has no Triton.
Base.include_dependency(joinpath(@__DIR__, "jax_lane_triton.py"))
const _JAX_LANE_TRITON = read(joinpath(@__DIR__, "jax_lane_triton.py"), String)
Base.include_dependency(joinpath(@__DIR__, "jax_prefix_loop.py"))
const _JAX_PREFIX_FORI = read(joinpath(@__DIR__, "jax_prefix_loop.py"), String)

_jax_running_slot(carried, running) = (findfirst(==(running), carried)::Int) - 1

# The runtime checks of a loop's body, reported once after the loop. A check is a
# branch with a host callback: at every step it keeps XLA from optimizing the
# loop (ten thousand steps with one index check took 480 us, and take 60 so).
# The body carries `failed` instead, the number of the first of `checks` that
# did not hold, so the loop reports the error that Julia throws.
#
# Collects the checks of `body`, whose lines start by unpacking the carried
# `names`, if any: each check's function, its message and, for one that runs
# only where tracing cannot rule the failure out, that condition, so the loop's
# report runs only there too. A condition on a name of the loop (of `body` or
# of `around`, the lines between the loop and `body`) is unknown after it, and
# left out. `nothing` where there are none, or where one is inside a nested
# function or a helper: that one reports at its own step, before an earlier
# failure the loop would report at its end.
function _jax_loop_checks!(ctx, body::_JaxScope, names::Vector{String}, carry::AbstractString,
                           around::Vector{String} = String[])
    margin = "    "^body.indent
    found = Pair{Int,Union{Nothing,RegexMatch}}[
        i => match(_PY_CHECK_STATEMENT, line) for (i, line) in enumerate(body.lines)
        if startswith(line, margin) && !startswith(line, margin * " ") && occursin(_PY_CHECK_CALL, line)]
    isempty(found) && return nothing
    _all_of(((_, m),) -> m !== nothing && !occursin(_PY_CHECK_CALL, m[4]), found) || return nothing
    rest = [body.lines[setdiff(eachindex(body.lines), first.(found))];
            [String(m[4]) for (_, m) in found]]
    any(text -> any(line -> occursin(_PY_CHECK_CALL, line), eachsplit(text, '\n')),
        [rest; _jax_reached_helpers(ctx.mod, rest)]) && return nothing
    failed = _jax_identifier(body.used, :failed)
    checks = NTuple{3,String}[]
    inside = [around; body.lines]
    for (i, m) in found
        known = m[2] !== nothing && _jax_reads_outside(inside, m[2])
        check = (String(m[3]), String(m[5]), known ? "if " * m[2] * ": " : "")
        check in checks || push!(checks, check)
        body.lines[i] = margin * (m[2] === nothing ? "" : "if " * m[2] * ": ") * failed *
            " = jnp.where((" * failed * " == 0) & " * _jax_not(_jax_all(m[4])) * ", " *
            string(findfirst(==(check), checks)) * ", " * failed * ")"
    end
    line = margin * _jax_tuple_code([_PyVal(n, Any) for n in [names; failed]]) * " = " * carry
    isempty(names) ? pushfirst!(body.lines, line) : (body.lines[1] = line)
    (; failed = _PyVal(failed, Int32), checks)
end
# The carried number before the first step, and the checks after the last one.
_jax_checks_start(checks) = checks === nothing ? _PyVal[] : _PyVal[_PyVal("jnp.int32(0)", Int32)]
function _jax_report_checks!(ctx, checks, result::AbstractString)
    checks === nothing && return nothing
    for (k, (check, message, condition)) in enumerate(checks.checks)
        _jax_emit!(ctx, condition * check * "(" * result * " != " * string(k) * ", " * message * ")")
    end
end

# The runtime checks of a function, reported once for each straight run of its
# code. A check is a branch on a value of the device: on a GPU the host reads
# the outcome of every check, at every step of a loop around them (64 gradient
# steps with seven checks took 14.3 ms, and take 11.4 with one read for all).
#
# `text` is a block of the finished module. The checks at the indentation of a
# function's body, of a nested function's or of an `if` block's become flags,
# and one `_rk_check` of all of them raises the first that failed. A run ends,
# and its checks are reported, before a statement that
#   - can report a failure itself, or while JAX traces: an earlier check that
#     failed has to come first;
#   - starts a loop whose number of steps is data: after a failed check that
#     number can be anything, and a report that waits for the loop never comes;
#   - returns, also from inside an `if` block (`_jax_returns`).
# An access in its empty-axis form (`_jax_empty_axis_select`) becomes a flag too,
# and so do the checks of a branch that only checks (`_jax_lift_checks!`).
# `reporting` names the module's helpers that do one of these.
function _jax_gathered_checks(text::AbstractString, reporting::Set{String})
    count(_PY_CHECK_CALL, text) > 1 || return text
    used = Set{String}(m.match for m in eachmatch(_PY_NAME, text))
    lines = _jax_lift_checks!(String.(split(text, '\n')), reporting)
    gathered = _jax_gather_block(lines, copy(reporting), used)
    gathered == lines ? text : join(gathered, '\n')
end
# Puts the checks of a branch that does nothing else (a helper's
# `n < 50 || throw(...)`) in the place of the branch: each of them holds where
# the branch is not taken (`_jax_check_held`).
function _jax_lift_checks!(lines::Vector{String}, reporting::Set{String})
    uses = Dict{String,Int}()
    for line in lines, m in eachmatch(_PY_NAME, line)
        uses[m.match] = get(uses, m.match, 0) + 1
    end
    lifted = true
    while lifted    # A branch may only check once those inside it are gone.
        lifted = false
        i = 0
        while (i = findnext(line -> occursin(_PY_ARM, line), lines, i + 1)) !== nothing
            margin, arm = match(_PY_ARM, lines[i]).captures
            stop = findnext(line -> !_jax_is_check(line, margin * "    "), lines, i + 1)
            stop !== nothing && i + 1 < stop < length(lines) &&
                lines[stop] == margin * "    return None" || continue
            m = match(_PY_CHECKING_BRANCH, lines[stop+1])
            m !== nothing && m[1] == margin && something(m[4], m[5]) == arm &&
                uses[arm] == 2 && uses[m[2]] == 1 && !_jax_reports(m[3], reporting) || continue
            splice!(lines, i:stop+1, [line[5:end] for line in lines[i+1:stop-1]])
            lifted = true
        end
    end
    lines
end
function _jax_is_check(line::String, margin::AbstractString)
    m = match(_PY_CHECK_STATEMENT, line)
    m !== nothing && m[1] == margin && m[3] == "_rk_check"
end
const _PY_ARM = r"^( *)def (\w+)\(\):$"
const _PY_CHECKING_BRANCH =
    r"^( *)(\w+) = jax\.lax\.cond\((.*), (?:lambda: None, (\w+)|(\w+), lambda: None)\)$"
function _jax_gather_block(lines::Vector{String}, reporting::Set{String}, used::Set{String})
    first_line = findfirst(!isempty, lines)
    first_line === nothing && return lines
    margin = _py_indent(lines[first_line])
    # Each statement's lines at the margin: more than one with an `else:`.
    clauses = Vector{Int}[]
    for i in first_line:length(lines)
        (isempty(lines[i]) || _py_indent(lines[i]) > margin) && continue
        if isempty(clauses) || !occursin(_PY_CONTINUES, lines[i])
            push!(clauses, [i])
        else
            push!(last(clauses), i)
        end
    end
    out = lines[1:first_line-1]
    # The run's checks: the place of each in `out`, what it tests, the shape
    # test it runs under, if any, and its message. `accesses` holds the lines
    # of `out` with an access whose check is a flag of the run (`access`).
    run = @NamedTuple{at::Int, holds::String, shape::Union{Nothing,String}, message::String, access::Bool}[]
    accesses = Pair{Int,String}[]
    dropped = Int[]
    function report!()
        # An access alone fails only on a shape: no value is read for it.
        if count(c -> !c.access, run) > 1
            flags = map(run) do c
                flag = _jax_identifier(used, :holds)
                out[c.at] = " "^margin * flag * " = " *
                    (c.shape === nothing ? c.holds : "(" * c.holds * ") if " * c.shape * " else None")
                flag
            end
            push!(out, " "^margin * "_rk_check((" * join(flags, ", ") * "), (" *
                       join((c.message for c in run), ", ") * "))")
            for (i, line) in accesses
                out[i] = line
            end
        else
            append!(dropped, (c.at for c in run if c.access))
        end
        empty!(run); empty!(accesses)
    end
    for (k, at) in enumerate(clauses)
        stop = k == length(clauses) ? length(lines) : first(clauses[k+1]) - 1
        statement = lines[first(at):stop]
        if length(statement) == 1
            line = only(statement)
            m = match(_PY_CHECK_STATEMENT, line)
            check = m !== nothing && m[3] == "_rk_check" &&
                (m[2] === nothing || !_jax_reports(m[2], reporting))
            bare, checks = _jax_empty_access_checks(check ? String(m[4]) : line)
            if !_jax_reports(bare, reporting) &&
               (check || !isempty(checks) && !occursin(_PY_RETURN, bare))
                for (shape, holds, message) in checks
                    empty = "not (" * shape * ")"
                    check && m[2] !== nothing && (empty = "(" * m[2] * ") and " * empty)
                    push!(out, "")
                    push!(run, (; at = length(out), holds, shape = empty, message, access = true))
                end
                push!(out, line)
                check ? push!(run, (; at = length(out), holds = bare, shape = m[2], message = m[5], access = false)) :
                        push!(accesses, length(out) => bare)
                continue
            end
        end
        reports = _jax_reports(join(statement, '\n'), reporting)
        defined = match(_PY_NESTED_DEFINITION, first(statement))
        if defined !== nothing
            # Defining a function runs none of it. Its uses do.
            reports && push!(reporting, defined[1])
        elseif reports || _jax_returns(statement)
            report!()
        end
        for (j, i) in enumerate(at)
            push!(out, lines[i])
            block = lines[i+1:(j == length(at) ? stop : at[j+1] - 1)]
            isempty(block) || append!(out, _jax_gather_block(block, copy(reporting), used))
        end
    end
    report!()
    deleteat!(out, dropped)
end
# A statement without the checks of its accesses in their empty-axis form
# (`_jax_empty_axis_select`), and those checks: the shape test under which an
# access has entries, where its check holds, and its message. None where the
# statement decides anything else in Python, as an access may then not run.
function _jax_empty_access_checks(line::String)
    checks = NTuple{3,String}[]
    tests = count(r"\bif\b", line)
    (tests == 0 || tests != count(_PY_EMPTY_ACCESS, line) || occursin(r"\b(?:lambda|for)\b", line)) &&
        return line, checks
    bare = line
    while (m = match(_PY_EMPTY_ACCESS, bare)) !== nothing
        from = m.offset + ncodeunits(m.match)
        arguments, stop = _py_call_arguments(bare, from, 3)
        length(arguments) == 3 && bare[stop] == ')' || return line, empty!(checks)
        push!(checks, (m[1], arguments[2], arguments[3]))
        bare = bare[1:prevind(bare, from - ncodeunits("_rk_empty_access("))] * arguments[1] *
               bare[nextind(bare, stop):end]
    end
    bare, checks
end
_py_indent(line::AbstractString) = length(line) - length(lstrip(line, ' '))
const _PY_NESTED_DEFINITION = r"^ *def ([A-Za-z_]\w*)\("
const _PY_CONTINUES = r"^ *(?:(?:else|elif|except|finally)\b|[)\]}])"
const _PY_RETURN = r"^ *return\b"
const _PY_REPORTS = r"\braise\b|\b_rk_(?:check|reject)\(|callback\(|\bwhile_loop\(|\bdiffrax\."
const _PY_COUNTED_LOOP = r"\b(?:fori_loop|_rk_prefix_fori|_rk_chain_fori)\("
# The bounds of a loop that tracing knows: literals and the sizes of arrays.
const _PY_STATIC_BOUND = r"^(?:\d+|\w+\.shape\[\d+\]|\w+\.size|\bmin\b|\bmax\b|[-+*(), ]|//)*$"
const _JAX_COUNTED_LOOPS = ("_rk_prefix_fori", "_rk_chain_fori")
# Whether code ends a run of checks, by what it calls itself or by a name.
function _jax_reports(code::AbstractString, reporting::Set{String})
    occursin(_PY_REPORTS, code) && return true
    for m in eachmatch(_PY_COUNTED_LOOP, code)
        bounds, _ = _py_call_arguments(code, m.offset + ncodeunits(m.match), 2)
        length(bounds) == 2 && all(b -> occursin(_PY_STATIC_BOUND, b), bounds) || return true
    end
    any(m -> m.match in reporting, eachmatch(_PY_NAME, code))
end
# Whether a statement can leave the function it is in: it holds a `return` that is
# not of a function defined inside it. No line after such a statement is sure to run.
function _jax_returns(statement::Vector{String})
    defined = typemax(Int)    # the indentation of the definition the line is in
    for line in statement
        isempty(line) && continue
        margin = _py_indent(line)
        margin > defined && continue
        defined = occursin(_PY_NESTED_DEFINITION, line) ? margin : typemax(Int)
        occursin(_PY_RETURN, line) && return true
    end
    false
end
# The first `n` arguments of the call whose arguments start at `from`, and
# where the last of them ends.
function _py_call_arguments(code::AbstractString, from::Int, n::Int)
    found, depth, start, i, quoted = String[], 0, from, from, false
    while i <= lastindex(code)
        c = code[i]
        if quoted
            c == '\\' ? (i = nextind(code, i)) : c == '"' && (quoted = false)
        elseif c == '"'
            quoted = true
        elseif c in "([{"
            depth += 1
        elseif depth == 0 && c in ",)"
            push!(found, strip(code[start:prevind(code, i)]))
            (c == ')' || length(found) == n) && return found, i
            start = nextind(code, i)
        elseif c in ")]}"
            depth -= 1
        end
        i = nextind(code, i)
    end
    found, i
end
# The names that the module's helpers define, where using one can end a run.
function _jax_reporting_names(helpers)
    defined = [String[m[1] for m in eachmatch(_PY_DEFINITION, text)] for text in helpers]
    reporting = Set{String}()
    pending = true
    while pending
        pending = false
        for (names, text) in _zip(defined, helpers)
            all(in(reporting), names) && continue
            any(in(_JAX_COUNTED_LOOPS), names) && continue
            _jax_reports(text, reporting) || continue
            union!(reporting, names)
            pending = true
        end
    end
    reporting
end
# Gathers the checks of the finished module. In the other modes of
# `runtime_checks` a check reads nothing on the host.
function _jax_gather_checks!(mod, bodies::Vector{String})
    _jax_runtime_checks() === :raise && !_jax_checkified(mod) || return nothing
    reporting = _jax_reporting_names(mod.helpers)
    gathered = false
    for texts in (mod.helpers, bodies), i in eachindex(texts)
        text = _jax_gathered_checks(texts[i], reporting)
        text == texts[i] && continue
        texts[i] = text
        gathered = true
    end
    gathered && replace!(mod.helpers, rstrip(_JAX_CHECK) => rstrip(_JAX_CHECK_GATHERED))
    nothing
end

function _jax_fori_call(ctx, args, carried, running; last_step = nothing)
    isnothing(running) && isnothing(last_step) && return "jax.lax.fori_loop(" * args * ")"
    isnothing(running) || _jax_helper!(ctx, "_rk_triton_call", _JAX_LANE_TRITON)
    _jax_helper!(ctx, "_rk_prefix_fori", _JAX_PREFIX_FORI)
    slot = isnothing(running) ? "None" : string(_jax_running_slot(carried, running))
    # The loop takes no step where its code is inactive (`_jax_live_loop`).
    live = _jax_live_loop(ctx)
    "_rk_prefix_fori(" * args * ", " * slot * ", " * something(last_step, "None") *
        (live === nothing ? "" : ", " * live) * ")"
end

# The condition a loop's code runs under (a data-dependent branch arm, a
# plate mask, a padded step), or nothing. Julia runs the loop only where it
# holds, so elsewhere the loop's value is unused and it need not iterate.
# Under `jax.vmap` JAX runs every arm of a branch whose condition differs
# between lanes: without this an untaken arm's loop iterates on operands
# it was never written for, to its own exit or its range's end (snag
# transit-prefix-l-f232d82e: 3.3 million series steps per batched gradient
# where the unbatched program took 165 thousand).
_jax_live_loop(ctx::_JaxContext) = ctx.host === nothing ? _jax_active_condition(ctx) : nothing

# A `for` over a range whose ends are data, `lo:hi`, taking a static number
# of `steps` (`_jax_loop_range`): step `k` is a lazy branch, `jax.lax.cond`,
# that runs the body at `lo + k` (clamped to `hi`) when `k <= hi - lo`,
# Julia's elements, and otherwise keeps the carry. A later step does not run
# the body (CONTRIBUTING.md, "Lazy branches"): its reads at an element Julia
# never reaches cannot reach the value or the derivative. Under `jax.vmap`
# (a plate cell) JAX runs both arms and selects, reading the untaken one's
# inputs through `stop_gradient`, so a non-finite value there reaches neither.
function _jax_stepped_for(ctx::_JaxContext, var, body, lo::_PyVal, hi::_PyVal,
                          steps::AbstractString; running = nothing)
    assigned = _jax_loop_carried_names(ctx, body)
    _jax_slot_aliases!(ctx, assigned)
    targets = _jax_loop_targets(var)
    carried = sort!([n for n in assigned if haskey(ctx.locals, n) && !(n in targets)])
    initial = [_jax_carry_value(ctx, ctx.locals[n]) for n in carried]
    # The steps that are Julia's: `k <= last - first`.
    reach = _jax_bind!(ctx, :reach, _PyVal(_py_infix("-", [hi.code, lo.code]), Int))
    fname = _jax_fresh(ctx, :loop_body)
    step = _jax_fresh(ctx, :step)
    carry = _jax_fresh(ctx, :carry)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    push!(inner.used, step, carry)
    saved = copy(ctx.locals)
    ctx.scope = inner
    local checks
    try
        kept = _jax_fresh(ctx, :kept)
        _jax_emit!(ctx, kept * " = " * _py_infix("<=", [step, reach.code]))
        # The step's body, a function of the carry, which the branch runs.
        run_name = _jax_fresh(ctx, :step_body)
        run_carry = _jax_fresh(ctx, :carry)
        run = _JaxScope(inner)
        run.indent = inner.indent + 1
        push!(run.used, run_carry)
        ctx.scope = run
        names = String[_jax_identifier(run.used, n) for n in carried]
        isempty(names) || _jax_emit!(ctx, _jax_tuple_code([_PyVal(n, Any) for n in names]) * " = " * run_carry)
        for (n, name, v) in _zip(carried, names, initial)
            ctx.locals[n] = _jax_carried_local(ctx, name, v)
        end
        index = _jax_fresh(ctx, _jax_loop_hint(var))
        _jax_emit!(ctx, index * " = jnp.minimum(" * _py_infix("+", [lo.code, step]) * ", " *
                        hi.code * ")")
        statements = body isa Expr && body.head === :block ? body.args : Any[body]
        # A collection's element is read at the steps Julia runs, as the
        # body's own reads are.
        _jax_with_guard(run, kept) do
            _jax_with_data_reach() do
                _jax_bind_loop!(ctx, var, _jax_range_index(index, lo, hi))
                _jax_hide_body_locals!(ctx, body)
                _jax_statements(ctx, statements; value = false)
            end
        end
        _jax_carry_widens(ctx, carried, initial)
        # The arms return the carry's types (each value coerced as it entered).
        for n in carried
            _jax_translation_only(ctx.locals[n]) &&
                _jax_error("carrying a callable or type across a loop has no JAX translation",
                           _jax_where(ctx))
        end
        updated = _PyVal[_jax_moving(v) ? _jax_carried_left(ctx, ctx.locals[n], v) :
                         _jax_carry_value(ctx, _PyVal(ctx.locals[n].code, v.T))
                         for (n, v) in _zip(carried, initial)]
        checks = _jax_loop_checks!(ctx, run, names, run_carry, inner.lines)
        checks === nothing || push!(updated, checks.failed)
        ctx.scope = inner
        push!(inner.lines, "    "^inner.indent * "def " * run_name * "(" * run_carry * "):")
        append!(inner.lines, run.lines)
        push!(inner.lines, "    "^run.indent * "return " * _jax_tuple_code(updated))
        _jax_emit!(ctx, "return jax.lax.cond(" * kept * ", " * run_name * ", lambda c: c, " *
                        carry * ")")
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    push!(outer.lines, "    "^outer.indent * "def " * fname * "(" * step * ", " * carry * "):")
    append!(outer.lines, inner.lines)
    nonempty = _jax_nonempty("1", steps)
    init = _jax_initial_carry(ctx, append!(_PyVal[v for v in initial], _jax_checks_start(checks)), nonempty)
    result = _jax_fresh(ctx, :loop_carry)
    args = join(("0", steps, fname, init), ", ")
    _jax_emit_unless_empty!(ctx, result, _jax_fori_call(ctx, args, carried, running; last_step = reach.code), init, nonempty)
    _jax_report_checks!(ctx, checks, result * "[-1]")
    for (k, (n, v)) in enumerate(_zip(carried, initial))
        ctx.locals[n] = _jax_loop_carried(ctx, result, k, v)
    end
    _PyVal("None", Nothing, true)
end

# A step of a loop can give a local a wider number type than it enters with:
# after `s = 0`, the first `s += x[i]` makes `s` a `Float64` in Julia, while a
# JAX carry has one dtype. Such a loop is translated again with the local
# entering as the wider type, which holds the number it starts from. Its type
# before the first step, or after a loop of no steps, is then not Julia's, so
# a body that asks for it is refused.
struct _JaxCarryWidens <: Exception
    types::Dict{Symbol,Any}
end
_jax_widened_type(@nospecialize(S), @nospecialize(T)) = S
function _jax_widened_type(S::Type, T::Type)
    S === T && return S
    S <: Number && T <: Number && isconcretetype(S) && isconcretetype(T) && return promote_type(S, T)
    isconcretetype(S) && isconcretetype(T) || return S
    if S <: NamedTuple && T <: NamedTuple && fieldnames(S) == fieldnames(T)
        W = _jax_widened_type(Tuple{fieldtypes(S)...}, Tuple{fieldtypes(T)...})
        return NamedTuple{fieldnames(S),W}
    end
    S <: Tuple && T <: Tuple && fieldcount(S) == fieldcount(T) || return S
    Tuple{(_jax_widened_type(s, t) for (s, t) in _zip(fieldtypes(S), fieldtypes(T)))...}
end
# A loop can carry a logical length in a fixed buffer. Two arrays with
# different fixed storage sizes cannot be the same JAX loop variable.
_jax_fixed_dims(v) = v.origin isa _JaxRowShape ? v.origin.dims :
    v.origin isa NamedTuple && haskey(v.origin, :slice_length) ? (v.origin.slice_length,) : nothing
# Raise where a step leaves a carried local a wider type than its `initial`.
function _jax_carry_widens(ctx::_JaxContext, carried, initial)
    types = Dict{Symbol,Any}()
    for (n, v) in _zip(carried, initial)
        before, after = _jax_fixed_dims(v), _jax_fixed_dims(ctx.locals[n])
        before === nothing || after === nothing || before == after ||
            _jax_error("loop variable `", n, "` changes shape from ", before, " to ", after,
                       " but JAX requires a fixed shape", _jax_where(ctx))
        T = _jax_widened_type(v.T, ctx.locals[n].T)
        T === v.T || (types[n] = T)
    end
    isempty(types) || throw(_JaxCarryWidens(types))
    _jax_carry_lengths(ctx, carried, initial)
end
function _jax_asks_type(ex, name::Symbol)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    if ex.head === :call
        f = ex.args[1] isa GlobalRef ? ex.args[1].name : ex.args[1]
        _symbol_in(f, (:isa, :typeof)) && _any_of(a -> a === name, ex.args[2:end]) && return true
    end
    any(a -> _jax_asks_type(a, name), ex.args)
end
function _jax_settled_carry(translate, ctx::_JaxContext, body)
    ctx.host === nothing || return translate()
    outer, entered = ctx.scope, Dict{Symbol,_PyVal}()
    # Each retry widens a type or carries one more length, so there is a last one.
    while true
        locals, unbound, used = copy(ctx.locals), copy(ctx.unbound), copy(outer.used)
        emitted, effects = length(outer.lines), _jax_effects_mark()
        try
            result = translate()
            for (n, v) in entered
                ctx.locals[n] = _jax_authored_branch_types(ctx.locals[n], v, ctx.locals[n])
            end
            return result
        catch e
            e isa Union{_JaxCarryWidens,_JaxCarryLengths} || rethrow()
            ctx.scope = outer
            empty!(ctx.locals); merge!(ctx.locals, locals)
            ctx.unbound = unbound
            empty!(outer.used); union!(outer.used, used)
            resize!(outer.lines, emitted)
            _jax_restore_effects!(effects)
            if e isa _JaxCarryLengths
                for (n, layout) in e.layouts
                    ctx.locals[n] = _jax_moving_local(ctx.locals[n], layout)
                end
                continue
            end
            for (n, T) in e.types
                _jax_asks_type(body, n) &&
                    _jax_error("a loop that asks for the type of `", n, "`, which a step changes from `",
                               ctx.locals[n].T, "` to `", T, "`", _jax_where(ctx))
                v = ctx.locals[n]
                get!(entered, n, v)
                ctx.locals[n] = _jax_carry_value(ctx,
                    _PyVal(v.code, T, false, v.extent, "", v.padded, _jax_carried_origin(v), v.field_extents))
            end
        end
    end
end

# A loop carry enters with a fixed dtype, as `fori_loop` requires. A tuple
# (or `NamedTuple`) stays a Python tuple, its elements coerced one by one, so
# it has the structure the loop body and a branch's arms return.
# A scan's initial carry. A float32 module types it as a loop's carry is: a
# literal (`level[1] = 0.0`) is float64 under 64-bit mode, and the carry would
# stay float64 through the step's float32 arithmetic.
_jax_scan_init(ctx::_JaxContext, v::_PyVal) =
    _jax_float_type() === Float64 ? v : _jax_carry_value(ctx, v)
function _jax_carry_value(ctx::_JaxContext, v::_PyVal)
    _jax_translation_only(v) &&
        _jax_error("carrying a callable or type across a loop has no JAX translation", _jax_where(ctx))
    _jax_moving(v) && return _jax_moving_entry(ctx, v)
    _jax_optional_payload(v.T) === nothing || return v
    _jax_is_array(v.T) && return v
    if _jax_is_tuple(v.T)
        t = _jax_bind!(ctx, :carried, v).code
        parts = _vector(_PyVal, 1:(fieldcount(v.T)::Int)) do k
            _jax_carry_value(ctx, _PyVal(_py_atom(t) * "[" * string(k - 1) * "]", fieldtype(v.T, k)))
        end
        return _PyVal(_jax_tuple_code(parts), v.T, false, v.extent, v.limit, v.padded,
                      _jax_has_constant(v) ? _jax_handed_origin(v) : nothing)
    end
    T = v.T isa Type ? v.T : Float64
    _PyVal(_jax_cast_code(ctx, v, T), T, false, "", "", 0, _jax_sometimes(v))
end
# `v` as a JAX value of the number type `T`. An `Int64` may be a float32
# module's 64-bit key, which no integer dtype there holds; one known while
# tracing is an integer.
_jax_cast_code(ctx::_JaxContext, v::_PyVal, @nospecialize(T)) =
    T === Int64 && !v.static && _jax_typed_keys(ctx) ?
        _jax_key_or_integer!(ctx) * "(" * v.code * ")" :
        "jnp.asarray(" * v.code * ", dtype=" * _jax_dtype(T) * ")"

# The locals a loop body assigns, including arrays it writes by index.
function _jax_assigned_names!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert, :->, :function) && return names
    if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 || _jax_dotted_store(ex)
        _jax_assigned_target!(names, ex.args[1])
    end
    _each(a -> _jax_assigned_names!(names, a), _assignment_children(ex))
    names
end
# The local an assignment target writes, as `_jax_destructure!` binds it: a
# name, an array written by index (`A[i]`), or each element of a tuple target,
# indexed ones included (`loc[p], scale[p] = l, s` writes both arrays).
function _jax_assigned_target!(names::Set{Symbol}, target)
    target isa Expr && target.head === :(::) && (target = target.args[1])
    while target isa Expr && target.head === :ref
        target = target.args[1]
    end
    target isa Symbol && push!(names, target)
    target isa Expr && target.head === :tuple &&
        _each(t -> _jax_assigned_target!(names, t), _jax_target_parts(target))
    names
end

# The locals a loop body or branch arm `ex` rebinds, which leave the construct
# through its carry: those it assigns (`_jax_assigned_names!`), and each local
# it passes to a helper that may write that argument in place, which the
# call's writeback rebinds (`_jax_writeback!`). A helper is read whatever
# argument types select it (`_jax_may_write`), so the set may name a local
# that a call leaves unchanged; carrying that local keeps its value.
function _jax_carried_names!(ctx::_JaxContext, names::Set{Symbol}, ex)
    _jax_assigned_names!(names, ex)
    _jax_argument_writes!(names, ex, s -> haskey(ctx.locals, s),
                          head -> _jax_call_callee(ctx, head), _jax_written_arguments(ctx))
end
# Those a loop with this body carries. A name the body declares `local` is its
# own in each pass, also where an outer local has the same name: the loop does
# not carry that one, and the body does not see it (`_jax_hide_body_locals!`).
# An outer loop still carries it, unchanged.
_jax_loop_carried_names(ctx::_JaxContext, body) =
    setdiff!(_jax_carried_names!(ctx, Set{Symbol}(), body), _jax_declared_locals!(Set{Symbol}(), body))
_jax_hide_body_locals!(ctx::_JaxContext, body) =
    _each(n -> delete!(ctx.locals, n), _jax_declared_locals!(Set{Symbol}(), body))

# Julia's conditional opens no scope: a local first assigned in its arms is
# defined after it on every path that assigned it. The locals every arm that
# completes assigns leave the branch with it, as the outer locals its arms
# assign do (`_jax_if`); returned in name order. A branch decided while
# emitting has the one arm Julia takes. A local some completing path leaves
# unassigned, where Julia raises UndefVarError, is recorded in `ctx.unbound`
# with the conditional's scope, so a read of it after the conditional refuses
# (snag jax-source-local-b84f3811).
const _JAX_SOME_PATHS = "is assigned on only some paths through a conditional and read after it, " *
    "where Julia raises UndefVarError on the others; JAX emission does not translate that yet"
function _jax_branch_locals!(ctx::_JaxContext, condition::_PyVal, then_arm, else_arm)
    candidates = Set{Symbol}()
    _jax_scope_assigned!(candidates, then_arm)
    _jax_scope_assigned!(candidates, else_arm)
    filter!(n -> !haskey(ctx.locals, n), candidates)
    isempty(candidates) && return Symbol[]
    arms = condition.code == "True" ? (then_arm,) :
        condition.code == "False" ? (else_arm,) : (then_arm, else_arm)
    definite = nothing
    for arm in arms
        names = _jax_definitely_assigned(ctx, arm)
        names === nothing && continue
        definite = definite === nothing ? names : intersect!(definite, names)
    end
    fresh = sort!([n for n in candidates if definite !== nothing && n in definite])
    for n in candidates
        n in fresh || (ctx.unbound[n] = ctx.scope)
    end
    fresh
end
# A fresh local where an arm completes: an element of the branch's value, with
# its length beside it (`_jax_settle_lengths!`). An assignment bitmap is layout
# the arm builds, which an element of the value does not carry.
function _jax_fresh_local(ctx::_JaxContext, n::Symbol)
    c = get(ctx.locals, n, nothing)
    c === nothing && _jax_error("`", n, "` ", _JAX_SOME_PATHS, _jax_where(ctx))
    c.T isa Type && c.T !== Union{} && !_jax_translation_only(c) ||
        _jax_error("`", n, "` is first assigned in the arms of a conditional a value that ",
                   "has no JAX translation after it (a callable or type)", _jax_where(ctx))
    # A fresh numerical row's shape is only a hint for later nested-row
    # storage. The array itself is a complete branch value. Stored rows and
    # assignment bitmaps still need their alias/layout information carried.
    fresh_row = c.origin isa _JaxRowShape && !c.origin.stored
    (_jax_carried_origin(c) === nothing || c.origin isa _JaxDenseRows || fresh_row) ||
        _jax_error("`", n, "` is first assigned in the arms of a conditional a `", c.T,
                   "` with assignment slots, which JAX emission ",
                   "carries out of a conditional only for a local assigned before it",
                   _jax_where(ctx))
    c
end
# The names an assignment target binds: a name, each name of a tuple target,
# not an array written by index (`A[i] = v` binds no local).
function _jax_bound_target!(names::Set{Symbol}, target)
    target isa Expr && target.head === :(::) && (target = target.args[1])
    target isa Symbol && push!(names, target)
    target isa Expr && target.head === :tuple &&
        _each(t -> _jax_bound_target!(names, t), _jax_target_parts(target))
    names
end
# The names `ex` may assign in its own scope: not in a loop, `let`, `try`,
# comprehension or function, each of which opens a scope of its own.
function _jax_scope_assigned!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert, :->, :function, :for, :while, :let, :try,
                :comprehension, :generator, :do) && return names
    if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 &&
            !Meta.isexpr(ex.args[1], :call)
        _jax_bound_target!(names, ex.args[1])
    end
    _each(a -> _jax_scope_assigned!(names, a), _assignment_children(ex))
    names
end
# The names `ex` assigns on every path through it that completes, or `nothing`
# where none completes (an arm ending in `throw`). A loop may run no step, and
# the right side of `&&`/`||` may not run, so neither assigns definitely.
function _jax_definitely_assigned(ctx::_JaxContext, ex)
    ex isa Expr || return Set{Symbol}()
    head = ex.head
    if head === :block
        names = Set{Symbol}()
        for statement in ex.args
            assigned = _jax_definitely_assigned(ctx, statement)
            assigned === nothing && return nothing
            union!(names, assigned)
        end
        return names
    elseif head in (:if, :elseif)
        names = _jax_definitely_assigned(ctx, ex.args[1])
        names === nothing && return nothing
        a = _jax_definitely_assigned(ctx, ex.args[2])
        b = length(ex.args) >= 3 ? _jax_definitely_assigned(ctx, ex.args[3]) : Set{Symbol}()
        arms = a === nothing ? b : b === nothing ? a : intersect!(a, b)
        return arms === nothing ? nothing : union!(names, arms)
    elseif head in (:&&, :||, :return)
        return _jax_definitely_assigned(ctx, ex.args[1])
    elseif head === :local
        names = Set{Symbol}()
        for a in ex.args
            assigned = _jax_definitely_assigned(ctx, a)
            assigned === nothing && return nothing
            union!(names, assigned)
        end
        return names
    elseif head === :macrocall
        return _jax_definitely_assigned(ctx, ex.args[end])
    elseif (head === :(=) || haskey(_JAX_UPDATING, head)) && length(ex.args) == 2
        Meta.isexpr(ex.args[1], :call) && return Set{Symbol}()
        names = _jax_definitely_assigned(ctx, ex.args[2])
        return names === nothing ? nothing : _jax_bound_target!(names, ex.args[1])
    elseif head === :call && !isempty(ex.args)
        # `error(msg)` too, as the translation reads it: a call Julia infers
        # never returns is the arm's `raise` (`_jax_traceable_or_lowered`).
        f = _jax_call_callee(ctx, ex.args[1])
        any(g -> f === g, (throw, rethrow, error)) && return nothing
    end
    Set{Symbol}()
end
# Adds to `names` each name `candidate` accepts that `ex` passes as a
# positional argument to a call that may write that argument in place
# (`_jax_may_write`); `callee` resolves a call's head, `nothing` when it is
# not known before translation. An anonymous function's body keeps its own,
# as for `_jax_assigned_names!`, and a splatted call's positions are not its
# expressions'.
function _jax_argument_writes!(names::Set{Symbol}, ex, candidate, callee, memo, returned = _AnyTable())
    ex isa Expr || return names
    ex.head in (:quote, :inert, :->, :function) && return names
    if ex.head === :call && !any(a -> a isa Expr && a.head === :..., ex.args)
        positional = Any[a for a in ex.args[2:end]
                         if !(a isa Expr && a.head in (:parameters, :kw))]
        written = [k for (k, a) in enumerate(positional)
                   if a isa Symbol && !(a in names) && candidate(a)]
        f = isempty(written) ? nothing : callee(ex.args[1])
        if f !== nothing
            for k in written
                _jax_may_write(f, k, memo; returned) && push!(names, positional[k])
            end
        end
    end
    if ex.head === :call
        for (k, a) in _jax_given_keywords(ex.args[2:end])
            a isa Symbol && !(a in names) && candidate(a) &&
                _jax_may_write_keyword(callee(ex.args[1]), k, memo) && push!(names, a)
        end
    end
    _each(a -> _jax_argument_writes!(names, a, candidate, callee, memo, returned), ex.args)
    names
end
# The function a call's head names before translation: a local's singleton
# function value, a capture, or a global of the source's module.
function _jax_call_callee(ctx::_JaxContext, head)
    if head isa Symbol && _jax_has_local(ctx, head)
        T = ctx.locals[head].T
        return T isa _JaxCallable ? T.f :
            T isa Type && T <: Function && Base.issingletontype(T) ? T.instance : nothing
    end
    head isa Symbol && ctx.captures isa NamedTuple && haskey(ctx.captures, head) &&
        return getfield(ctx.captures, head)
    _jax_static_callee(ctx.source_module, head, ())
end
# The global a call's head names in module `mod`: `nothing` for a name in
# `shadowed` (a local of the source) or one the module does not define.
function _jax_static_callee(mod::Module, head, shadowed)
    head isa QuoteNode && return head.value
    head isa GlobalRef && return isdefined(head.mod, head.name) ? getglobal(head.mod, head.name) : nothing
    head isa Symbol && return head in shadowed || !isdefined(mod, head) ? nothing : getglobal(mod, head)
    if head isa Expr && head.head === :. && length(head.args) == 2 && head.args[2] isa QuoteNode
        owner = _jax_static_callee(mod, head.args[1], shadowed)
        name = head.args[2].value
        owner isa Module && name isa Symbol && isdefined(owner, name) && return getglobal(owner, name)
    end
    nothing
end
# The argument that a function of Julia without a recorded source writes, 0 for none.
_jax_written_position(f) = f === filter! ? 2 :
    _any_of(g -> g === f, (push!, append!, sort!, unique!, reverse!)) ? 1 : 0
# Whether a recorded source of `f` (`_jax_recorded_sources`) may write its
# `k`th positional argument in place: by index (`w[i] = v`, `w[i] += v`),
# whole (`w .= v`), or by passing it on to a callee that may. `memo` holds each `(typeof(f), k)`
# decided, `false` while deciding it (a recursive call adds no write).
# Where only the types of a call can tell, as in `r = rows[k]; r .= 0`, the
# answer is `perhaps`.
function _jax_may_write(f, k::Int, memo::Dict{Tuple{Any,Int},Bool}; perhaps = false, returned = nothing)
    k == _jax_written_position(f) && return true
    key = (typeof(f), perhaps ? -k : k)
    haskey(memo, key) && return memo[key]
    memo[key] = false
    # A caller's other callees can reach this same function. Their analysis
    # needs the same summaries of its returned aliases and stores.
    returned = returned === nothing ? _AnyTable() : _jax_function_facts(returned)
    written = any(_jax_recorded_sources(f)) do (names, body, mod, vararg, captures)
        trailing = vararg && k >= length(names)
        trailing || k <= length(names) - vararg || return false
        formal = names[trailing ? end : k]
        # A store through a second name of the argument writes it too, and one into a new value
        # of the parameter does not.
        given(head) = head isa Symbol && haskey(captures, head) ? getfield(captures, head) : _jax_static_callee(mod, head, ())
        body = _jax_parted_parameters(body, (formal,), given, memo)
        completed = _jax_complete_writes(body, names, given; live = names, memo, returned)
        completed === body || (body = perhaps ? completed : _jax_certain_stores(completed))
        rebound, inplace = Set{Symbol}(), Set{Symbol}()
        _jax_write_targets!(rebound, inplace, body)
        _symbol_in(formal, inplace) && return true
        # The trailing arguments' tuple is passed on only as a whole.
        trailing && return false
        shadowed = union(Set{Symbol}(names), rebound)
        callee(head) = head isa Symbol && haskey(captures, head) && !(head in shadowed) ?
            getfield(captures, head) : _jax_static_callee(mod, head, shadowed)
        _symbol_in(formal, _jax_argument_writes!(Set{Symbol}(), body, s -> s === formal, callee, memo, returned))
    end
    memo[key] = written
end
# Whether `f` may write into the array that it is given for the keyword `name`.
_jax_may_write_keyword(f, name::Symbol, memo) = false
function _jax_may_write_keyword(f::Function, name::Symbol, memo)
    key = ((typeof(f), name), 0)
    haskey(memo, key) && return memo[key]
    memo[key] = false
    memo[key] = any(_jax_recorded_sources(f)) do (_, body, mod, _, captures, others)
        name in others && !isempty(_jax_written_names(body, Set{Symbol}((name,)), _jax_source_callee(mod, captures),
                                                      memo, Dict{Symbol,Vector{Int}}()))
    end
end
# The arguments decided for the functions this module calls.
_jax_written_arguments(ctx::_JaxContext) =
    get!(() -> Dict{Tuple{Any,Int},Bool}(), ctx.mod.helper_names, :written_arguments)

# Expressions and local names belong to one translation frame. Facts
# computed from recorded Julia functions belong to the whole module.
function _jax_frame_facts(ctx::_JaxContext)
    local_facts = _AnyTable()
    local_facts[:functions] = get!(() -> _AnyTable(), ctx.mod.helper_names, :function_facts)
    local_facts
end
_jax_function_facts(returned) = get(returned, :functions, returned)

# Each recorded `@traceable` source of `f` (`_traceable_source`, and
# `_traceable_keyword_source` for a method with keywords), whatever argument
# types select it, as `(names, body, module, vararg, captures)`. Only a
# record's constant part (its formal names, body and module) is read.
# A `compile_helper` function has one source, its own body, whose free names
# read its captures first.
function _jax_recorded_sources(f::_CompiledHelper)
    formals, body, captures = _jax_op_body(f.target)
    ((formals, body, _jax_record_module(f.target), false, captures, Symbol[], Pair{Symbol,Any}[]),)
end
function _jax_recorded_sources(f)
    f isa Type && return ()
    records = Tuple[]
    for registry in (_traceable_source, _traceable_keyword_source)
        for (; source) in _recorded_sources(f, registry)
            # The names of its keywords, and of arguments that this method leaves out.
            others = Set{Symbol}()
            for k in 7:length(source)
                list = source[k]
                list isa Union{Tuple,AbstractVector} && _each(d -> _jax_binder_names!(others, d), list)
            end
            keywords = length(source) >= 7 ? Any[d for d in source[7] if Meta.isexpr(d, :kw, 2)] : Any[]
            defaults = Pair{Symbol,Any}[only(_jax_binder_names!(Set{Symbol}(), d.args[1])) => d.args[2] for d in keywords]
            push!(records, (source[1], source[2], source[3], source[6] === true, (;), sort!(collect(others)), defaults))
        end
    end
    records
end
# `(; a, b)`, a target that binds each name to the field of that name.
_jax_property_destructuring(lhs) = lhs isa Expr && lhs.head === :tuple && length(lhs.args) == 1 &&
    lhs.args[1] isa Expr && lhs.args[1].head === :parameters &&
    _all_of(a -> a isa Symbol || _jax_typed_name(a), lhs.args[1].args)
# The targets of a tuple target: its elements, or the names of `(; a, b)`.
_jax_target_parts(target::Expr) =
    _jax_property_destructuring(target) ? target.args[1].args : target.args

# A loop range: `a:b`, `eachindex(x)`, `axes(x, 1)`, as
# `(first, last, bound, steps)`.
#
# - Static ends: the loop runs from `first` to `last`; `bound` and `steps`
#   are empty.
# - A stop that is data with a static limit (a padded group's length): the
#   loop runs from `first` to `last`, the limit, and Julia's elements are
#   those up to `bound`, the stop.
# - Ends that are data with a static number of steps (`_jax_trip_bound`:
#   entries of the prepared data, `starts[r]:stops[r]`): the loop takes
#   `steps` steps, element `first + k` at step `k`, and Julia's elements are
#   those up to `last`; `first` and `last` are bound to names.
# - No static bound from the ends: `steps` is `nothing`. A carried loop
#   runs to the end and a generator needs a bound from an indexed read.
_jax_loop_range(ctx::_JaxContext, iter) = _jax_loop_range(ctx, _jax_range_ends(ctx, iter)...)
# A stop that is a padded group's length: data with a static limit, from a
# static start (a `for` can use the logical prefix up to this limit).
_jax_padded_stop(lo::_PyVal, hi::_PyVal) = lo.static && !hi.static && !isempty(hi.limit)

# The count `n` of `Base.OneTo(n)`: an `Int`, as the entries then are.
function _jax_oneto_count(ctx::_JaxContext, n::_PyVal)
    _jax_argument_type(n) === Int || _jax_error("`Base.OneTo` of a `", n.T, "`", _jax_where(ctx))
    n
end
# The translated ends `(first, last)` of a loop range.
function _jax_range_ends(ctx::_JaxContext, iter)
    if _jax_colon_call(ctx, iter)
        lo, hi = _jax_expr(ctx, iter.args[2]), _jax_expr(ctx, iter.args[3])
    elseif _jax_oneto_call(ctx, iter)
        lo, hi = _jax_literal(1), _jax_oneto_count(ctx, _jax_expr(ctx, iter.args[2]))
    elseif iter isa Expr && iter.head === :call && _jax_resolve(ctx, iter.args[1]) === eachindex
        lo = _jax_literal(1)
        hi = _jax_eachindex_length(ctx, _vector(a -> _jax_expr(ctx, a), _PyVal, iter.args[2:end]))
    elseif iter isa Expr && iter.head === :call && length(iter.args) >= 2 &&
           _jax_resolve(ctx, iter.args[1]) === axes
        x = _jax_expr(ctx, iter.args[2])
        lo = _jax_literal(1)
        if length(iter.args) == 3
            hi = _jax_function_call(ctx, size, [x, _jax_expr(ctx, iter.args[3])])
        else
            _jax_rank(x.T) == 1 || _jax_error("a loop over the indices of a `", x.T, "`",
                                              _jax_where(ctx))
            # Lengths inside the entries (a ragged vector's rows, a record
            # vector's fields) do not pad the vector itself.
            hi = _jax_outer_rows(x) || _jax_entry_lengths(x) || x.origin isa _JaxRecordLayout ||
                 !isempty(x.extent) && _jax_is_tuple(eltype(x.T)) ?
                _jax_function_call(ctx, length, [x]) :
                isempty(x.extent) ? _PyVal(_py_atom(x.code) * ".shape[0]", Int, true) :
                _PyVal(x.extent, Int, false, "", _py_atom(x.code) * ".shape[0]")
        end
    else
        _jax_error("the loop range `", iter, "` has no JAX translation", _jax_where(ctx))
    end
    # A loop's trip count is static: a prepared integer end is a `StaticInt`.
    (_jax_range_end(ctx, _jax_static_scalar!(ctx, lo)), _jax_range_end(ctx, _jax_static_scalar!(ctx, hi)))
end
function _jax_loop_range(ctx::_JaxContext, lo::_PyVal, hi::_PyVal)
    lo.static && hi.static && return (lo, hi, "", "")
    _jax_padded_stop(lo, hi) && return (lo, _PyVal(hi.limit, Int, true), hi.code, "")
    steps = _jax_trip_bound(ctx, lo, hi)
    # A dynamic fori_loop retains iteration but is not reverse-differentiable
    # by JAX itself. An owned derivative rule can supply its authored reverse
    # branch. A generator reduction instead looks for a bound in its reads.
    steps === nothing && return (lo, hi, "", nothing)
    (_jax_bind!(ctx, :first, lo), _jax_bind!(ctx, :last, hi), "", steps)
end

# A static number of steps for a range from `lo` to `hi`, at least each
# range's length, as Python code (`nothing` when none is known). Entries of
# two prepared arrays at one position (`starts[r]:stops[r]`) take the arrays'
# largest difference, so the loop runs to the longest record's length, and so
# do entries a constant number of positions apart (`ptr[g]:(ptr[g + 1] - 1)`);
# ends whose code differs by a constant have that many steps (`jax_ranges.jl`);
# otherwise the bound is a static upper bound of `hi` (a static value, a
# padded length's limit, or the largest entry of its prepared array) less a
# static lower bound of `lo` (a static value, or the least entry of its array).
function _jax_trip_bound(ctx::_JaxContext, lo::_PyVal, hi::_PyVal)
    width = _jax_greatest_width(ctx, lo, hi)
    width === nothing || return string(width)
    lo, hi = _jax_lower_end(lo), _jax_upper_end(hi)
    a, b = lo.origin, hi.origin
    for o in (a, b)
        o isa _JaxCellData || continue
        throw(_CellHostNeeded(o.plate, o.recipe, JAXEmissionError(
            "a data-only integer used as a loop end needs a bound from `prepare_data`" * _jax_where(ctx))))
    end
    # Ends at one position with one positive scale differ by that scale times
    # the arrays' difference there, at most that times their largest one.
    count = a isa _JaxOrigin && b isa _JaxOrigin ? _jax_entry_span(ctx, a, b) : nothing
    if count === nothing
        upper = hi.static ? hi.code : !isempty(hi.limit) ? hi.limit :
            b isa _JaxOrigin && b.position !== nothing ? _jax_entry_bound(ctx, b, true) : nothing
        lower = lo.static ? lo.code : a isa _JaxOrigin && a.position !== nothing ?
            _jax_entry_bound(ctx, a, false) : nothing
        upper === nothing || lower === nothing || (count = _py_infix("-", [upper, lower]))
    end
    count === nothing ? nothing : "max(" * _py_infix("+", [count, "1"]) * ", 0)"
end
# A static upper (`upper`) or lower bound of a prepared entry `o`,
# `scale * prepared[key][i] + offset`: the scale times the array's largest
# entry, or its least where the scale is negative (either where its sign is
# known only while tracing), plus the offset.
function _jax_entry_bound(ctx::_JaxContext, o::_JaxOrigin, upper::Bool)
    sign = _jax_static_sign(o.scale)
    extreme(kind) = _jax_scaled(o.scale, _jax_prepared_bound!(ctx, kind, o.key))
    bound = sign > 0 ? extreme(upper ? :max : :min) :
        sign < 0 ? extreme(upper ? :min : :max) :
        (upper ? "max(" : "min(") * extreme(:max) * ", " * extreme(:min) * ")"
    _jax_offset(bound, "+", o.offset)
end
# `code op offset`, a static integer offset; nothing added for a zero one.
_jax_offset(code::AbstractString, op::AbstractString, offset::AbstractString) =
    offset == "0" ? code : _py_infix(op, [code, offset])
# `scale * code`, a static integer scale; nothing multiplied for a unit one.
_jax_scaled(scale::AbstractString, code::AbstractString) =
    scale == "1" ? code : _py_infix("*", [scale, code])
# The sign of a static integer's code when it is a literal, else 0 (known
# only while tracing).
function _jax_static_sign(code::AbstractString)
    m = match(r"^-?[0-9]+$", code)
    m === nothing ? 0 : sign(parse(Int, code))
end
# `x op y` of static integers' codes, folded when both are literals.
function _jax_static_integer_op(op::AbstractString, x::AbstractString, y::AbstractString)
    literal = r"^-?[0-9]+$"
    if occursin(literal, x) && occursin(literal, y)
        a, b = parse(Int, x), parse(Int, y)
        return string(op == "+" ? a + b : op == "-" ? a - b : a * b)
    end
    _py_infix(op, [x, y])
end

# The name of a static bound of prepared integer arrays `keys` (`:min` and
# `:max` of one array's entries, `:span` the largest difference of the second
# array's entries less the first's at one position), which `prepare_data`
# computes and returns with the data (`_jax_prepared_bounds`).
function _jax_prepared_bound!(ctx::_JaxContext, kind::Symbol, keys::String...)
    key = (:prepared_bound, kind, keys)
    haskey(ctx.mod.helper_names, key) && return ctx.mod.helper_names[key]::String
    base = replace("_rk_" * string(kind) * "_" * join(keys, "_"), r"[^A-Za-z0-9_]" => "_")
    taken = Set{String}(v for (k, v) in ctx.mod.helper_names
                        if k isa Tuple && first(k) === :prepared_bound)
    name, n = base, 1
    while name in taken || name in ctx.mod.used
        n += 1
        name = base * "_" * string(n)
    end
    push!(ctx.mod.used, name)
    ctx.mod.helper_names[key] = name
end
# The prepared bounds requested so far, in name order: `(name, kind, keys)`.
function _jax_prepared_bounds(mod::_JaxModule)
    bounds = Tuple{String,Symbol,Tuple{Vararg{String}}}[]
    for (k, v) in mod.helper_names
        k isa Tuple && first(k) === :prepared_bound || continue
        push!(bounds, (v::String, k[2]::Symbol, k[3]::Tuple{Vararg{String}}))
    end
    # By the names alone: a sort of tuples of no concrete type copies them
    # through `convert(Ptr{T}, _)`, which LLVM.jl extends.
    order = sortperm(_vector(first, String, bounds))
    _vector(k -> bounds[k], eltype(bounds), order)
end

# The number of elements of a range from `lo` to `hi`, `hi - lo + 1`, as code.
_jax_range_count(lo::_PyVal, hi::_PyVal) =
    lo.code == "1" ? hi.code : _py_infix("-", [_jax_plus_one(hi), lo.code])

# A lazy branch: `jax.lax.cond` of one function per arm, so only the taken
# arm runs (under `jax.vmap` JAX itself decides how to batch the region).
_jax_expr(ctx::_JaxContext, ::Val{:if}, ex) = _jax_if(ctx, ex, true)

# An `if`; with `value = false` its arms' values are discarded.
function _jax_if(ctx::_JaxContext, ex, value::Bool)
    # A condition a partitioned plate decides for its cells (`jax_lanes.jl`).
    decided = _jax_lane_decision(ctx, ex)
    ex.head === :elseif && (ex = Expr(:if, ex.args[1] isa Expr && ex.args[1].head === :block ?
                                      ex.args[1].args[end] : ex.args[1], ex.args[2:end]...))
    ctx.host === nothing || return _host_if(ctx, ex, value)
    condition = decided === nothing ? _jax_expr(ctx, ex.args[1]) : decided
    otherwise = length(ex.args) >= 3 ? ex.args[3] : nothing
    translate(body) = value ? _jax_expr(ctx, body) :
        (_jax_effect(ctx, body); _PyVal("None", Nothing))
    # Outer locals an arm assigns leave the branch with it: each arm returns
    # its value followed by those locals, and the branch rebinds them.
    assigned = Set{Symbol}()
    _each(a -> _jax_carried_names!(ctx, assigned, a), ex.args[2:end])
    _jax_slot_aliases!(ctx, assigned)
    carried = sort!([n for n in assigned if haskey(ctx.locals, n)])
    # So do the locals every completing arm assigns first (`_jax_branch_locals!`).
    fresh = _jax_branch_locals!(ctx, condition, ex.args[2], otherwise)
    isempty(carried) && isempty(fresh) && return _jax_conditional(ctx, condition,
        () -> translate(ex.args[2]), () -> translate(otherwise))
    before = Dict(n => ctx.locals[n] for n in carried)
    # Each fresh local's value in the arms that complete, for its bound.
    reached = Dict(n => _PyVal[] for n in fresh)
    # The locals each arm leaves, by the arm's number, for their lengths.
    left = Dict{Int,Vector{_PyVal}}()
    outer = ctx.scope
    outside(v) = ctx.scope === outer ? v : _jax_bound_outside(ctx.scope, v)
    arm(number, body) = () -> begin
        # An arm translated in its own scope (`_jax_arm_function`) leaves the
        # carried locals through the branch, a helper's writeback included
        # (`_jax_writeback_reaches`).
        ctx.scope === outer || union!(ctx.scope.carried, carried, fresh)
        # A statement's arm that throws need not assign a fresh local: its
        # effect's value (`Union{}`) says it throws.
        v = value || isempty(fresh) ? translate(body) : _jax_effect(ctx, body)
        # An arm that throws carries nothing out: the branch is the other arm.
        v.T === Union{} && return v
        value || (v = _PyVal("None", Nothing))
        _jax_translation_only(v) &&
            _jax_error("returning a callable or type from a conditional has no JAX translation",
                       _jax_where(ctx))
        # A carried number is an array (`_jax_carry_value`) of the type the
        # arm gives it, which the branch promotes with the other arm's
        # (`_jax_branch_type`). So is an integer value known while tracing:
        # it may be a prepared `StaticInt`, which is not a JAX value.
        none = _PyVal("None", Nothing)
        values = _PyVal[v.T === Nothing ? none :
                        v.static && v.T isa Type && v.T <: Integer && !(v.T <: Bool) ?
                        _jax_carry_value(ctx, v) : v]
        types = Any[_jax_typeof(v)]
        for n in carried
            c = ctx.locals[n]
            push!(values, _jax_without_row_count(_jax_carry_value(ctx, c)))
            push!(types, _jax_is_scalar(c.T) && isconcretetype(c.T) ? c.T : before[n].T)
        end
        for n in fresh
            c = _jax_fresh_local(ctx, n)
            push!(reached[n], outside(c))
            push!(values, c.T === Nothing ? none : _jax_without_row_count(_jax_carry_value(ctx, c)))
            push!(types, c.T)
        end
        left[number] = _PyVal[outside(v); _PyVal[outside(ctx.locals[n]) for n in carried]; _PyVal[last(reached[n]) for n in fresh]]
        # Each element keeps what is known of it (`_JaxRecordLayout`), as an
        # explicit tuple's do: a value known while tracing (`-Inf` beside a
        # carried local) takes the branch's dtype (`_jax_branch_field`). The
        # tuple has no length of its own: a carried array's crosses the branch
        # with its local (`before`), and another one as a port (`moved`).
        _PyVal(_jax_tuple_code(values), Tuple{types...}, false, "", "", 0,
               _JaxRecordLayout(values, "", 0))
    end
    # The locals with other lengths after an arm: the layout and the type of each.
    # And the branch's value (`nothing`), which has no length from before either.
    moved = Dict{Union{Nothing,Symbol},Any}()
    names = Union{Nothing,Symbol}[nothing; carried; fresh]
    settle(arms) = _jax_settle_lengths!(ctx, moved, arms, left, names, Union{Nothing,_PyVal}[get(before, n, nothing) for n in names])
    function cond()
        paths = String[]
        _each(((k, n),) -> haskey(moved, n) && _jax_length_paths!(paths, first(moved[n]), string(k - 1) * ", "),
              collect(enumerate(names)))
        isempty(paths) ? "jax.lax.cond" : _jax_helper!(ctx, "_rk_lengths_cond", _JAX_LENGTHS_COND) *
            "((" * join(paths, ", ") * ",))"
    end
    branch = _jax_conditional(ctx, condition, arm(1, ex.args[2]), arm(2, otherwise); settle, cond)
    branch.T === Union{} && return branch
    result = _jax_bind!(ctx, :branch, branch)
    function port(n, k)
        layout, T = moved[n]
        v = _jax_length_unport(ctx, _py_atom(result.code) * "[" * string(k) * "]", T, layout)
        layout isa Tuple ? _jax_bind!(ctx, something(n, :value), v) : v
    end
    for (k, n) in enumerate(carried)
        haskey(moved, n) && (ctx.locals[n] = port(n, k); continue)
        b = before[n]
        T = _jax_is_tuple(result.T) && result.T <: Tuple && _jax_is_scalar(fieldtype(result.T, k + 1)) ?
            fieldtype(result.T, k + 1) : b.T
        ctx.locals[n] = _PyVal(_py_atom(result.code) * "[" * string(k) * "]", T, false, b.extent,
                               b.limit, b.padded, _jax_handed_origin(b), b.field_extents)
        # A count an arm changes has the larger of the arms' bounds, not the one from before.
        ends = _PyVal[left[j][k + 1] for j in sort!(collect(keys(left)))]
        isempty(ends) || _jax_is_array(T) || (ctx.locals[n] = _jax_branch_constant(ctx.locals[n], first(ends), last(ends)))
        _all_of(v -> v.code == b.code && v.limit == b.limit, ends) || isempty(b.limit) || _jax_is_array(T) ||
            (v = ctx.locals[n]; ctx.locals[n] = _jax_branch_bound(ctx,
                _PyVal(v.code, T, false, v.extent, "", v.padded, v.origin, v.field_extents), first(ends), last(ends)))
    end
    # A fresh local has the branch's type for it; an integer keeps the larger
    # of the arms' bounds, as the branch's own value does (`_jax_branch_bound`).
    for (j, n) in enumerate(fresh)
        k = length(carried) + j
        haskey(moved, n) && (ctx.locals[n] = port(n, k); continue)
        T = _jax_is_tuple(result.T) && result.T <: Tuple ? fieldtype(result.T, k + 1) : Any
        v = _jax_read_by_layout(_PyVal(_py_atom(result.code) * "[" * string(k) * "]", T, false))
        values = reached[n]
        ctx.locals[n] = isempty(values) ? v : _jax_branch_bound(ctx, v, first(values), last(values))
    end
    haskey(moved, nothing) && return port(nothing, 0)
    _jax_read_by_layout(_PyVal(_py_atom(result.code) * "[0]", result.T isa Type && result.T <: Tuple ? fieldtype(result.T, 1) : Any))
end

# The arms with a port in place of each local whose lengths an arm changes
# (`moved` records it): `before` is the local before the branch, or nothing
# where the arms assign it first, as for the branch's own value. Both arms carry
# the length then, the one that leaves the local as it was too.
function _jax_settle_lengths!(ctx, moved, arms, left, names, before)
    number(j) = length(arms) == 1 ? only(keys(left)) : j
    complete = [j for j in eachindex(arms) if arms[j].value.T !== Union{}]
    isempty(complete) && return arms
    for (k, n) in enumerate(names)
        ends = _PyVal[left[number(j)][k] for j in complete]
        _all_of(v -> _jax_has_lengths(v.T), ends) || continue
        same(v) = before[k] === nothing ? isempty(v.extent) && !_jax_counts_rows(v) : _jax_same_lengths(before[k], v)
        _all_of(same, ends) && continue
        layout, T = _jax_length_layout(ctx, n, first(ends)), first(ends).T
        for v in ends[2:end]
            layout, T = _jax_common_lengths(ctx, layout, _jax_length_layout(ctx, n, v)), _jax_branch_type(T, v.T)
        end
        moved[n] = (layout, T)
    end
    isempty(moved) && return arms
    _vector(_JaxArm, eachindex(arms)) do j
        j in complete || return arms[j]
        outer, arm = ctx.scope, arms[j]
        ctx.scope = arm.scope
        try
            values = copy(arm.value.origin.fields)
            types = Any[fieldtypes(arm.value.T)...]
            for (k, n) in enumerate(names)
                haskey(moved, n) || continue
                values[k] = _jax_length_port(ctx, left[number(j)][k], first(moved[n]))
                types[k] = values[k].T
            end
            outer === arm.scope || union!(outer.used, arm.scope.used)
            _JaxArm(arm.hint, arm.scope, _PyVal(_jax_tuple_code(values), Tuple{types...}, false, "", "", 0,
                                                _JaxRecordLayout(values, "", 0)))
        finally
            ctx.scope = outer
        end
    end
end

# An arm of a conditional, translated but not yet emitted: the name hint of
# its zero-argument nested function, the scope holding its body, and its
# value. The function is named only when it is emitted as one: a branch
# whose arms are expressions names nothing (`_jax_emit_arm!`).
struct _JaxArm
    hint::Symbol
    scope::_JaxScope
    value::_PyVal
end

# A batched cond broadcasts its captured operands across lanes. For two
# arms starting with the same row read, capture the row instead of its
# columns. The same row must be reached directly from each arm's entry.
function _jax_share_branch_record!(ctx, condition, arms)
    reads = map(arms) do arm
        scope = arm.scope
        read = scope.first_record
        (read === nothing || isempty(scope.lines)) && return nothing
        # Some translations roll their emitted statements back.
        assignment = "    "^scope.indent * read.name * " = " * read.expression
        first(scope.lines) == assignment ? read : nothing
    end
    a, b = reads
    (a === nothing || b === nothing || a.expression != b.expression) && return condition
    # Preserve the evaluation order even when computing the predicate can
    # raise. Both arms would next evaluate precisely this gather.
    predicate = _jax_bind!(ctx, :condition, condition)
    _jax_emit!(ctx, a.name * " = " * a.expression)
    for arm in arms
        popfirst!(arm.scope.lines)
        arm.scope.first_record = nothing
    end
    a.name == b.name || _jax_emit!(ctx, b.name * " = " * a.name)
    predicate
end

# An emitted arm: what `jax.lax.cond` takes (`callable`: a nested function's
# name, or `lambda: <expression>` for an arm without statements) and the code
# that evaluates it in place (`call`), with its value's type and staticness.
struct _JaxEmittedArm
    callable::String
    call::String
    lambda::Bool
    T::Any
    static::Bool
end

# A conditional: a static condition is a Python conditional, decided while JAX
# traces; any other is `jax.lax.cond`, whose arms JAX traces both of.
#
# A shape check may raise while tracing only if no enclosing data-dependent
# branch guards it. Inside such a branch the throw uses the enclosing guard.
# `settle` gets the translated arms, or the one that is taken, and may change
# their values; `cond` names the function that then runs them.
function _jax_conditional(ctx::_JaxContext, condition::_PyVal, then_build, else_build; settle = identity,
                          cond = () -> "jax.lax.cond")
    ctx.host === nothing || return _host_conditional(ctx, condition, then_build, else_build)
    # A prepared Bool deciding a branch decides it while tracing.
    condition = _jax_static_scalar!(ctx, condition)
    seldom = !condition.static && condition.origin === _JaxBranchMark(:seldom)
    always = !condition.static && condition.origin === _JaxBranchMark(:only_saves_work)
    # A condition known while emitting (`n === nothing` on a singleton) takes
    # its arm alone: the other is not translated, as Julia never runs it. So
    # does a branch that only saves work.
    if always || condition.code in ("True", "False")
        saved = copy(ctx.locals)
        try
            value = (always || condition.code == "True" ? then_build : else_build)()
            return only(settle(_JaxArm[_JaxArm(:arm, ctx.scope, value)])::Vector{_JaxArm}).value
        finally
            empty!(ctx.locals); merge!(ctx.locals, saved)
        end
    end
    traced = ctx.traced_branches
    condition.static || (ctx.traced_branches += 1)
    effects = _JAX_EFFECTS[]
    then_built, else_built = try
        condition.static ? (_jax_arm_function(ctx, :then_arm, then_build),
                            _jax_arm_function(ctx, :else_arm, else_build)) :
            (_jax_with_guard(() -> _jax_arm_function(ctx, :then_arm, then_build; conditional_arm = true),
                             ctx.scope, condition.code),
             _jax_with_guard(() -> _jax_arm_function(ctx, :else_arm, else_build; conditional_arm = true),
                             ctx.scope, "jnp.logical_not(" * condition.code * ")"))
    finally
        ctx.traced_branches = traced
    end
    then_built, else_built = settle(_JaxArm[then_built, else_built])::Vector{_JaxArm}
    if !condition.static
        condition = _jax_share_branch_record!(ctx, condition, (then_built, else_built))
    end
    A, B = then_built.value.T, else_built.value.T
    (_jax_translation_only(then_built.value) || _jax_translation_only(else_built.value)) &&
        _jax_error("returning a callable or type from a conditional has no JAX translation",
                   _jax_where(ctx))
    T = A === Union{} ? B : B === Union{} ? A :
        _jax_branch_type(_jax_typeof(then_built.value), _jax_typeof(else_built.value))
    if _jax_has_optional(T)
        then_built = _jax_optional_arm(ctx, then_built, T)
        else_built = _jax_optional_arm(ctx, else_built, T)
    end
    # Logical array lengths cross a branch as runtime values alongside the
    # physical arrays. A local length name cannot escape either arm's scope.
    if A !== Union{} && B !== Union{}
        port = _jax_conditional_ports(ctx, condition, then_built, else_built, T, seldom)
        port === nothing || return condition.static ? port :
            _jax_authored_branch_types(port, then_built.value, else_built.value)
    end
    # A Python conditional returns the taken arm's value as Julia does.
    bounded(v) = begin
        result = _jax_branch_bound(ctx, _jax_read_by_layout(v), _jax_bound_outside(then_built.scope, then_built.value),
                                   _jax_bound_outside(else_built.scope, else_built.value))
        condition.static ? result : _jax_authored_branch_types(result, then_built.value, else_built.value)
    end
    condition.static && return bounded(_jax_static_branch!(ctx, condition, then_built, else_built, T))
    # A `jax.lax.cond`'s arms return the branch's type (`_jax_branch_value`).
    # An arm that throws (`scale >= 0 ? scale : throw(...)`) has no value: it
    # is its check, masked by its condition, and the branch is the other arm.
    # Where the check passes the other arm is the one Julia takes; where it
    # fails the module raises, so nothing computed there is returned. Both
    # arms' statements run in place, the check first.
    if A === Union{} || B === Union{}
        throwing, valued = A === Union{} ? (then_built, else_built) : (else_built, then_built)
        _jax_run_arm!(ctx, throwing)
        value = _jax_run_arm!(ctx, valued)
        valued.value.T === Union{} && return _PyVal("None", Union{}, true)
        v = valued.value
        return _jax_bind!(ctx, :value, _PyVal(value, T, v.static, v.extent,
            v.limit, v.padded, v.origin, v.field_extents))
    end
    selected = seldom ? nothing : _jax_selection(ctx, condition, then_built, else_built, T)
    selected === nothing || return bounded(selected)
    then_arm = _jax_emit_arm!(ctx, then_built, T)
    else_arm = _jax_emit_arm!(ctx, else_built, T)
    branch = _PyVal(_jax_branch_call(ctx, cond(), condition, _jax_typed_arm(then_arm, T),
                                     _jax_typed_arm(else_arm, T), seldom), T)
    # An arm with a runtime check runs even when the branch value is unused.
    bounded(_JAX_EFFECTS[] == effects ? branch : _jax_bind!(ctx, :branch, branch))
end

_jax_authored_type_alternatives(v::_PyVal) =
    v.origin isa NamedTuple && haskey(v.origin, :authored_type_alternatives) ?
    v.origin.authored_type_alternatives : (v.T,)
_jax_authored_has_types(v::_PyVal) =
    v.origin isa NamedTuple && haskey(v.origin, :authored_type_alternatives) ||
    v.origin isa _JaxRecordLayout && _any_of(_jax_authored_has_types, v.origin.fields)
function _jax_authored_branch_types(value::_PyVal, a::_PyVal, b::_PyVal)
    if _jax_is_tuple(value.T) && _jax_is_tuple(a.T) && _jax_is_tuple(b.T)
        a.T === b.T && !_jax_authored_has_types(a) && !_jax_authored_has_types(b) && return value
        fields = _PyVal[_jax_authored_branch_types(_jax_record_field(value, k),
                            _jax_record_field(a, k), _jax_record_field(b, k))
                        for k in 1:fieldcount(value.T)]
        old = value.origin
        origin = _JaxRecordLayout(fields, old isa _JaxRecordLayout ? old.axis_extent : "",
                                 old isa _JaxRecordLayout ? old.padded_axes : 0)
        return _PyVal(value.code, value.T, value.static, value.extent, value.limit,
                      value.padded, origin, value.field_extents)
    end
    types = _unique((_jax_authored_type_alternatives(a)..., _jax_authored_type_alternatives(b)...))
    length(types) > 1 && all(T -> T isa Type && T <: Union{Number,AbstractArray}, types) || return value
    # The branch constructors (including array-port unpacking) create a new
    # value without an origin. Bounds live in `limit` and remain unchanged.
    origin = (; authored_type_alternatives = Tuple(types), previous = value.origin,
               authored_direct_branch = true)
    _PyVal(value.code, value.T, value.static, value.extent, value.limit, value.padded, origin, value.field_extents)
end

# The integer `v` an arm leaves, its value or bound in names from outside: a
# name the arm assigns stands for what it assigns. One it defines another way
# (`def`, a tuple's names) gives no bound.
function _jax_bound_outside(scope::_JaxScope, v::_PyVal)
    v.T isa Type && v.T <: Integer && (v.static || !isempty(v.limit)) || return v
    bound = v.static ? v.code : v.limit
    occursin(r"^[0-9]+$", bound) && return v
    word(n) = Regex("(?<![A-Za-z0-9_.])" * n * "(?![A-Za-z0-9_]|=[^=])")
    for line in Iterators.reverse(scope.lines)
        defined = match(r"^\s*(?:def )?([A-Za-z_][A-Za-z_0-9, ]*?)(?: = (.+)|\(.*:)$"s, line)
        defined === nothing && continue
        for n in eachsplit(defined[1], ", ")
            occursin(n, bound) && occursin(word(n), bound) || continue
            defined[2] === nothing || defined[1] != n || occursin('\n', defined[2]) ?
                (return _PyVal(v.code, v.T, false, v.extent, "", v.padded, v.origin, v.field_extents)) :
                (bound = replace(bound, word(n) => Returns(_py_atom(defined[2]))))
        end
    end
    v.static ? _PyVal(bound, v.T, true, v.extent, v.limit, v.padded, v.origin, v.field_extents) :
        _PyVal(v.code, v.T, false, v.extent, bound, v.padded, v.origin, v.field_extents)
end
# `v` is `pi` where an arm is taken, and may be a number where the other is.
_jax_branch_constant(v, a, b) =
    v.origin === nothing && v.T === Float64 ? _jax_with_origin(v, _jax_sometimes(a, b)) : v
function _jax_branch_bound(ctx, v, a, b)
    v = _jax_branch_constant(v, a, b)
    v.static && return v
    v.T isa Type && v.T <: Integer || return v
    upper(x) = x.static ? x.code : !isempty(x.limit) ? x.limit :
        x.origin isa _JaxOrigin ? _jax_entry_bound(ctx, x.origin, true) : nothing
    lo, hi = upper(a), upper(b)
    lo === nothing || hi === nothing ? v :
        _PyVal(v.code, v.T, false, v.extent, lo == hi ? lo : "max(" * lo * ", " * hi * ")",
               v.padded, v.origin, v.field_extents)
end
# A static arm's value, a Python literal (`return 1.0`) or a NumPy scalar, is
# float64 under 64-bit mode, and `jax.lax.cond` refuses arms of different
# dtypes: where the branch's float dtype is another (a float32 module, a
# `Float32` program), the arm returns its value as that dtype.
function _jax_typed_arm(arm::_JaxEmittedArm, @nospecialize(T))
    dtype = arm.static ? _jax_static_arm_dtype(T) : nothing
    dtype === nothing && return arm.callable
    arm.lambda ? "lambda: jnp.asarray(" * arm.call * ", dtype=" * dtype * ")" :
        "(lambda: jnp.asarray(" * arm.call * ", dtype=" * dtype * "))"
end
# The dtype a static arm's value takes in a branch of type `T`: `nothing`
# where its Python literal already has it.
function _jax_static_arm_dtype(@nospecialize(T))
    E = _jax_eltype(T)
    E === Char && return "jnp.uint32"
    E isa Type && E <: AbstractFloat && (T === E || T <: AbstractArray) || return nothing
    dtype = _jax_dtype(E)
    dtype == "jnp.float64" ? nothing : dtype
end

# A branch whose condition JAX traces and whose arms are each an atom, a
# literal or a value already bound (`s == 0 && y == m ? 1.0 : s`), selects
# between them: `jnp.where(condition, a, b)`. Both arms are valid values
# already computed, so selecting one evaluates nothing that the conditional
# would not, and its value and derivative are the conditional's: the untaken
# arm receives a zero cotangent from either form. An arm with any statement
# or computation stays lazy in `jax.lax.cond` (CONTRIBUTING, lazy branches).
function _jax_selection(ctx::_JaxContext, condition::_PyVal, then_built::_JaxArm,
                        else_built::_JaxArm, @nospecialize(T))
    T isa Type && isconcretetype(T) && T <: _JaxBranchReal || return nothing
    arms = (then_built, else_built)
    all(arm -> isempty(arm.scope.lines) && _jax_selectable(arm.value), arms) || return nothing
    values = map(arms) do arm
        outer = ctx.scope
        ctx.scope = arm.scope
        try
            _jax_branch_value(ctx, arm.value, T)
        finally
            ctx.scope = outer
        end
    end
    # A conversion is an expression, never a statement; anything else keeps
    # the conditional.
    all(arm -> isempty(arm.scope.lines), arms) || return nothing
    a, b = values
    # Two Python literals select a value of the default float dtype: give one
    # the branch's own (`_jax_typed_arm`).
    dtype = a.static && b.static ? _jax_static_arm_dtype(T) : nothing
    a_code = dtype === nothing ? a.code : "jnp.asarray(" * a.code * ", dtype=" * dtype * ")"
    _PyVal("jnp.where(" * condition.code * ", " * a_code * ", " * b.code * ")", T)
end
# An arm value `jnp.where` may select: a scalar literal or a bound name (a
# dotted constant such as `jnp.inf` too), possibly negated.
_jax_selectable(v::_PyVal) =
    isempty(v.extent) && isempty(v.limit) && v.T isa Type && v.T <: _JaxBranchReal &&
    occursin(r"^-?(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$",
             v.code) && !(v.code in ("None", "-None"))

# A conditional decided while JAX traces: Python's own, over the arms'
# statements in place. Arms without statements (which therefore cannot raise)
# are a conditional expression `(a if condition else b)`. An arm that raises
# runs in program order, even when the branch's value is unused (a guard
# `n == k || throw(...)` is `if not (n == k): raise ...`).
function _jax_static_branch!(ctx::_JaxContext, condition::_PyVal, then_built::_JaxArm,
                             else_built::_JaxArm, @nospecialize(T))
    a, b = then_built.value, else_built.value
    plain(arm) = isempty(arm.scope.lines)
    if plain(then_built) && plain(else_built) && a.T !== Union{} && b.T !== Union{}
        return _PyVal(_py_conditional(a.code, condition.code, b.code), T, a.static && b.static)
    end
    # An arm without statements whose value is unused, or that the other arm
    # leaves as the branch's only value, needs no block of its own.
    nothing_value(v) = v.T === Union{} || v.code == "None"
    valued = [arm for arm in (then_built, else_built) if !nothing_value(arm.value)]
    result = if isempty(valued)
        nothing
    elseif length(valued) == 1 && plain(only(valued)) &&
            (only(valued) === then_built ? b : a).T === Union{}
        # The other arm raises: where this one is taken, its expression is
        # the branch's value, evaluated after the check.
        only(valued).value
    else
        _PyVal(_jax_fresh(ctx, :value), T, a.static && b.static)
    end
    named = result !== nothing && !(length(valued) == 1 && result === only(valued).value)
    block(arm) = begin
        lines = copy(arm.scope.lines)
        if named && arm.value.T !== Union{}
            push!(lines, "    "^arm.scope.indent * result.code * " = " * arm.value.code)
        end
        lines
    end
    then_lines, else_lines = block(then_built), block(else_built)
    if isempty(then_lines) && isempty(else_lines)
        # Nothing runs in either arm.
    elseif isempty(then_lines)
        _jax_emit!(ctx, "if " * _py_not(condition.code) * ":")
        append!(ctx.scope.lines, else_lines)
    else
        _jax_emit!(ctx, "if " * condition.code * ":")
        append!(ctx.scope.lines, then_lines)
        if !isempty(else_lines)
            _jax_emit!(ctx, "else:")
            append!(ctx.scope.lines, else_lines)
        end
    end
    result === nothing &&
        return _PyVal("None", a.T === Union{} && b.T === Union{} ? Union{} : Nothing, true)
    result.T === T ? result : _PyVal(result.code, T, result.static, result.extent, result.limit,
                                     result.padded, result.origin, result.field_extents)
end
# Python's `a if condition else b`, parenthesized as one atom.
_py_conditional(a::AbstractString, condition::AbstractString, b::AbstractString) =
    "(" * _py_operand(a, "if") * " if " * _py_operand(condition, "if") * " else " *
    _py_operand(b, "if") * ")"
_py_operand(x::AbstractString, op::AbstractString) =
    _py_precedence(x) <= _PY_PRECEDENCE[op] ? "(" * x * ")" : x
# `not condition`: a comparison or looser operand keeps its parentheses, as a
# reader takes `not a == b` for `(not a) == b`.
_py_not(x::AbstractString) =
    "not " * (_py_precedence(x) <= _PY_PRECEDENCE["<"] ? "(" * x * ")" : x)
# `throw` in a branch decided while tracing raises then. Under conditions that
# depend on data it is `_runtime_check(false, e)` there: a check masked by
# those conditions, which raises when the module runs on values that take the
# throwing arm, as the native program throws on them. A numerical failure
# (`_jax_numerical_failure`) there is a rejecting check.
function _jax_call_positional(ctx::_JaxContext, ::typeof(throw), args::Vector{_PyVal})
    e = only(args)
    message = _jax_exception_message(e)
    if ctx.traced_branches == 0
        ctx.mod.trace_raises += 1
        _jax_emit!(ctx, "raise ValueError(" * message * ")")
    else
        _jax_masked_check(ctx, nothing, message; reject = _jax_numerical_failure(e))
    end
    _PyVal("None", Union{}, true)
end
_jax_exception_message(e::_PyVal) =
    e.T isa Type && e.T <: Exception && e.code != "None" ? e.code : repr(string(e.T))
# Whether an exception value is a `ReactiveKernels.NumericalFailure` (a failed
# ODE solve, a failed factorization): a check of it that the traced program
# decides is a numerical failure (`_JAX_REJECT`), where the functions
# `rejecting` names answer -inf instead of raising. A check decided while
# tracing, or in host code, reads only data, so it fails at every point of
# the parameters alike and raises, as before.
_jax_numerical_failure(e::_PyVal) = e.T isa Type && e.T <: NumericalFailure
# A domain check (`_runtime_check(valid, error)`) decided while tracing
# raises then. An ordinary runtime check calls the host on failure. Under a
# data-dependent condition the check holds where the condition does not:
# JAX evaluates both arms of a vmapped condition, and a padded loop's padded
# steps, so an unmasked check would fail for lanes that never take it.
const _JAX_CHECK = """
def _rk_check(valid: ArrayLike, message: str) -> None:
    # ReactiveKernels._runtime_check: raises when the program runs on values
    # that fail the check.
    def check(v):
        import numpy as np
        if not np.all(v):
            raise ValueError(message)
    # A plate checks all active lanes together. Re-entering checked
    # batches outer vmap axes too; an empty axis executes no checks.
    @jax.custom_batching.custom_vmap
    def checked(v):
        # Keep a successful check on the device, including inside scans.
        jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
        return ()
    @checked.def_vmap
    def checked_batch(axis_size, in_batched, v):
        if axis_size:
            # The lanes' flags are stored first. Without the barrier the GPU
            # compiler puts what computes them into the reducing kernel.
            checked(jnp.all(jax.lax.optimization_barrier(v)))
        return (), ()
    # Indexed reads may batch this call: every lane shares its failure guard.
    checked_batch._rk_checks_all_lanes = True
    checked(valid)
"""
# `_rk_check` in a module where a function reports several checks at once
# (`_jax_gather_checks!`).
const _JAX_CHECK_GATHERED = """
def _rk_check(valid: ArrayLike, message: str) -> None:
    # ReactiveKernels._runtime_check: raises when the program runs on values
    # that fail the check. Tuples hold the checks of one run of code in their
    # order, and the first that fails raises. None is a check that cannot fail.
    several = isinstance(message, tuple)
    if several:
        held = [(jnp.all(v), m) for v, m in zip(valid, message) if v is not None]
        if not held:
            return
        valid, message = jnp.stack([v for v, _ in held]), tuple(m for _, m in held)
    def check(v):
        import numpy as np
        if not np.all(v):
            raise ValueError(message[int(np.argmin(v))] if several else message)
    # A plate checks all active lanes together. Re-entering checked
    # batches outer vmap axes too; an empty axis executes no checks.
    @jax.custom_batching.custom_vmap
    def checked(v):
        # Keep a successful check on the device, including inside scans.
        jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
        return ()
    @checked.def_vmap
    def checked_batch(axis_size, in_batched, v):
        if axis_size:
            # The lanes' flags are stored first. Without the barrier the GPU
            # compiler puts what computes them into the reducing kernel.
            checked(jnp.all(jax.lax.optimization_barrier(v), axis=0 if several else None))
        return (), ()
    # Indexed reads may batch this call: every lane shares its failure guard.
    checked_batch._rk_checks_all_lanes = True
    checked(valid)
"""
function _jax_call_positional(ctx::_JaxContext, ::typeof(_runtime_check), args::Vector{_PyVal})
    valid, e = args
    message = _jax_exception_message(e)
    reject = _jax_numerical_failure(e)
    ctx.host === nothing || return _host_check(ctx, valid, message)
    if valid.static
        error_arm = () -> _jax_call(ctx, throw, [_PyVal(message, reject ? e.T : ErrorException)])
        effects = _JAX_EFFECTS[]
        _jax_conditional(ctx, valid, () -> _PyVal("None", Nothing), error_arm)
        _JAX_STATIC_EFFECTS[] += _JAX_EFFECTS[] - effects
        return _PyVal("None", Nothing, true)
    end
    _jax_masked_check(ctx, valid, message; reject)
    _PyVal("None", Nothing, true)
end

# Authored contracts are distinct from inferred type metadata. A target's
# array representation erases Julia storage classes, but retains numerical
# rank and element dtype. Check those before any ABI precision conversion.
function _jax_authored_dtype_test(ctx::_JaxContext, code, T)
    # A 64-bit key of a float32 module (`src/jax_random.jl`) is an `Int64` of
    # the program.
    (T === Int64 || T === Integer) && _jax_typed_keys(ctx) &&
        return _jax_integer_dtype_test(code, T) * " or jnp.issubdtype(" * code * ", jax.dtypes.prng_key)"
    _jax_integer_dtype_test(code, T)
end
function _jax_integer_dtype_test(code, T)
    T === Any && return "True"
    T === Number && return "jnp.issubdtype(" * code * ", jnp.number) or " * code * " == jnp.bool_"
    T === Real && return "jnp.issubdtype(" * code * ", jnp.integer) or jnp.issubdtype(" * code *
                        ", jnp.floating) or " * code * " == jnp.bool_"
    T === Integer && return "jnp.issubdtype(" * code * ", jnp.integer) or " * code * " == jnp.bool_"
    T === AbstractFloat && return "jnp.issubdtype(" * code * ", jnp.floating)"
    T <: Union{Bool,Integer,AbstractFloat,ComplexF32,ComplexF64} && isconcretetype(T) || return nothing
    # A float32 module runs without JAX's 64-bit mode, which stores a 64-bit
    # array at 32 bits; imported after a float64 module it keeps 64. Either
    # representation satisfies a 64-bit declaration, named by its kind and
    # width so the module names no 64-bit dtype.
    if _jax_float_type() === Float32 && T !== Bool && sizeof(T) == 8
        kind = T <: AbstractFloat ? "jnp.floating" : T <: Signed ? "jnp.signedinteger" :
               "jnp.unsignedinteger"
        return "jnp.issubdtype(" * code * ", " * kind * ") and " * code * ".itemsize >= 4"
    end
    code * " == " * _jax_dtype(T)
end
function _jax_authored_argument(ctx, T, x::_PyVal; boundary = false)
    S = _jax_argument_type(x)
    alternatives = _jax_authored_type_alternatives(x)
    matches = map(A -> A isa Type && A <: T, alternatives)
    any(matches) && !all(matches) && _jax_error("authored argument type ", T,
        " depends on branch types ", alternatives, " erased by JAX promotion", _jax_where(ctx))
    message = repr("authored argument requires " * string(T))
    if S isa Type && typeintersect(S, T) === Union{}
        _jax_check_once!(ctx, "False", message) do
            _jax_call(ctx, _runtime_check, [_jax_literal(false), _PyVal(message, MethodError)])
        end
        return _PyVal("None", Nothing, true)
    end
    T === Any && return _PyVal("None", Nothing, true)
    # An immutable struct keeps its Julia type, so the declared type is
    # checked here (`_record_struct`).
    _record_struct(S) && S <: T && return _PyVal("None", Nothing, true)
    # Check numerical representations even when their metadata agrees: an
    # untyped outer port can acquire an inferred child's type without an
    # authored boundary contract of its own.
    R, E = 0, T
    while E isa Type && E <: AbstractArray
        rank = try ndims(E) catch; nothing end
        rank === nothing && _jax_error("checking authored array rank for ", T)
        R += rank
        E = eltype(E)
    end
    api = ctx.host === nothing ? "jnp" : "np"
    # A static scalar of a function may be a prepared `StaticInt`, an `int`
    # that converts to the default integer: one of a `Bool` or a sized integer
    # is read at the dtype it records. A host value is a raw input.
    code = ctx.host === nothing && R == 0 && x.static && _jax_static_declared(E) ?
        _jax_helper!(ctx, "_rk_static_array", _JAX_STATIC_ARRAY) * "(" * x.code * ")" : x.code
    a = api * ".asarray(" * code * ")"
    dtype = _jax_authored_dtype_test(ctx, a * ".dtype", E)
    # Records and categorical objects keep their existing typed target ABI.
    # Their Julia storage identity cannot be recovered from that encoding.
    if dtype === nothing
        S isa Type && S <: T && return _PyVal("None", Nothing, true)
        _jax_error("checking authored argument type ", T, " from ", S,
                   " is unsupported by this target representation")
    end
    # One physical vector per matrix, including in an authored helper.
    if _jax_packed_storage(x)
        R -= 1
    end
    valid = a * ".ndim == " * string(R) * " and (" * dtype * ")"
    if ctx.host !== nothing && _jax_ragged(T)
        row = "np.asarray(_rk_item)"
        dtype = _jax_authored_dtype_test(ctx, row * ".dtype", E)
        valid = "all(" * row * ".ndim == " * string(R - 1) * " and (" * dtype *
                ") for _rk_item in " * x.code * ")"
    elseif ctx.mod.layout === :chains && _jax_ragged(T)
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        packed = "jnp.asarray(" * x.code * ".values)"
        packed_dtype = _jax_authored_dtype_test(ctx, packed * ".dtype", E)
        valid = _py_conditional(packed * ".ndim == " * string(R - 1) * " and (" *
            packed_dtype * ")", "isinstance(" * x.code * ", _RKChainRows)", valid)
    elseif ctx.host === nothing && ctx.mod.layout === :chains && T <: AbstractVector
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        row_dtype = _jax_authored_dtype_test(ctx, _py_atom(x.code) * ".dtype", E)
        valid = _py_conditional("len(" * _py_atom(x.code) * ".shape) == " * string(R) *
            " and (" * row_dtype * ")", "isinstance(" * x.code * ", _RKChainRow)", valid)
    end
    _jax_check_once!(ctx, valid, message) do
        _jax_call(ctx, _runtime_check, [_PyVal(valid, Bool, true), _PyVal(message, MethodError)])
    end
    _PyVal("None", Nothing, true)
end
# Emit a check with `emit` unless the current scope already holds the same
# check under the same data-dependent guards. The condition key is the
# predicate itself or the canonical broadcast extent. An inlined call checks its
# arguments before each recipe of its body, and every plan that reads an
# argument checks it: in one scope the first check holds for the rest. A
# nested scope checks again, as a check inside a lazy arm does not run for
# the code after it. The earlier check counts only while its lines are still
# where it emitted them: a rolled back, captured or re-indented emission
# (`_host_capture`, `_jax_unless_proven!`) is emitted again.
function _jax_check_once!(emit, ctx::_JaxContext, condition::AbstractString, message::AbstractString)
    key = join([_jax_lanes(ctx); last.(_JAX_GUARDS)], " & ") * "\n" * condition * "\n" * message
    scope = ctx.scope
    lines = scope.lines
    seen = get(scope.checked, key, nothing)
    if seen !== nothing
        from, text = seen
        to = from + length(text) - 1
        to <= length(lines) && view(lines, from:to) == text && return nothing
    end
    from = length(lines) + 1
    emit()
    scope.checked[key] = (from, lines[from:end])
    nothing
end
_jax_call_positional(ctx::_JaxContext, ::_AuthoredInputCheck{T}, args::Vector{_PyVal}) where {T} =
    _jax_authored_argument(ctx, T, only(args))
_jax_value(ctx::_JaxContext, check::Union{_AuthoredInputCheck,_AuthoredCallCheck}, hint) =
    _PyVal("<authored check>", _JaxCallable(check), true)
function _jax_call_positional(ctx::_JaxContext, ::typeof(_input_check), args::Vector{_PyVal})
    check = first(args)
    check.T isa _JaxCallable && _authored_check(check.T.f) &&
        return _jax_call(ctx, check.T.f, args[2:end])
    _jax_traceable_or_lowered(ctx, _input_check, args)
end
function _jax_call_positional(ctx::_JaxContext, check::_AuthoredCallCheck, args::Vector{_PyVal})
    for (each, x) in _zip(_authored_argument_checks(check), args)
        _jax_call_positional(ctx, each, _PyVal[x])
    end
    _PyVal("None", Nothing, true)
end

# `whole` states that `x` holds whole numbers, NaN or infinities: a rounded float
# needs only the range check, which NaN and the infinities fail too.
function _jax_declared_conversion(ctx, T, x::_PyVal; whole::Bool = false)
    if x.T isa _JaxCellRows && T <: AbstractVector
        read(at) = _jax_declared_conversion(ctx, eltype(T), x.T.read(at))
        return _PyVal("", _JaxCellRows(x.T.shape, read))
    end
    S = _jax_argument_type(x)
    alternatives = _jax_authored_type_alternatives(x)
    if length(alternatives) > 1 && !_all_of(A -> A <: T, alternatives)
        if S === T && get(x.origin, :authored_direct_branch, false) &&
                (T <: AbstractFloat || T <: Array && eltype(T) <: AbstractFloat)
            # The representation's promotion is exactly this authored float
            # conversion. Its result now has one source type as well.
            x = _PyVal(x.code, x.T, x.static, x.extent, x.limit, x.padded,
                       x.origin.previous, x.field_extents)
        else
            _jax_error("authored local conversion to ", T, " depends on branch types ",
                       alternatives, " erased by JAX promotion", _jax_where(ctx))
        end
    end
    S isa Type && S <: T && return _jax_rounded(x)
    if S isa Type && _jax_return_type(convert, Any[Type{T}, S]) === Union{}
        _jax_error("authored local conversion from ", S, " to ", T,
                   " has no returning Julia method", _jax_where(ctx))
    end
    E = T <: AbstractArray ? eltype(T) : T
    F = S isa Type && S <: AbstractArray ? eltype(S) : S
    (E === BigInt || F === BigInt) && _jax_bigint_error(ctx)
    rank = T <: AbstractArray ? (try ndims(T) catch; nothing end) : 0
    compatible = T <: Number && S isa Type && S <: Real ||
        T <: Array && S isa Type && S <: AbstractArray &&
        (rank === nothing || rank == ndims(S)) && F <: Real
    F isa Type && F <: Complex && E <: Real &&
        _jax_error("checked authored local conversion from ", S, " to ", T, " is unsupported")
    compatible && E <: Union{Bool,Integer,AbstractFloat} ||
        return _jax_call(ctx, convert, [_jax_type_value(T), x])
    widening_integer = F isa Type && F <: Integer && isconcretetype(F) && E <: Integer &&
        typemin(E) <= typemin(F) && typemax(F) <= typemax(E)
    if E <: Integer && !widening_integer
        value = _py_atom(x.code)
        valid = if E === Bool
            "(" * value * " == 0) | (" * value * " == 1)"
        elseif F <: Integer && isconcretetype(F)
            value = _jax_limited_integer(ctx, x, F)
            lower, upper = _jax_integer_limit(E, :min), _jax_integer_limit(E, :max)
            # `UInt32` reaches past an `Int64` that JAX holds in 32 bits.
            E === UInt32 && F === Int64 && _jax_wide_integer(F) && ctx.host === nothing && !x.static &&
                (upper = "min(" * upper * ", " * _jax_integer_limit(F, :max) * ")")
            bounds = String[]
            typemin(E) > typemin(F) && push!(bounds, "(" * value * " >= " * lower * ")")
            typemax(E) < typemax(F) && push!(bounds, "(" * value * " <= " * upper * ")")
            join(bounds, " & ")
        else
            # The integers of `E` lie in [typemin, typemax + 1), whose ends are
            # powers of two (or 0): exact as floats.
            wide = _jax_wide_integer(E)
            lower = wide ? "float(" * _jax_integer_limit(E, :min) * ")" : repr(Float64(typemin(E)))
            upper = wide ? "(" * _jax_integer_limit(E, :max) * " + 1.0)" :
                repr(Float64(big(typemax(E)) + 1))
            in_range = "(" * value * " >= " * lower * ") & (" * value * " < " * upper * ")"
            whole ? in_range : "jnp.isfinite(" * value * ") & (jnp.trunc(" * value * ") == " *
                               value * ") & " * in_range
        end
        mask = _jax_padded_mask(x)
        mask === nothing || (valid = "jnp.where(" * mask * ", " * valid * ", True)")
        _jax_call(ctx, _runtime_check, [_PyVal("jnp.all(" * valid * ")", Bool),
            _PyVal(repr("InexactError: inexact conversion to " * string(T)), InexactError)])
    end
    result_type = T <: Array ? Array{E,ndims(S)} : T
    # A JAX conversion stages even a literal. Use the ordinary result path
    # so a static conversion has host code, rather than a tracer mislabeled
    # static (and later passed to a NumPy scalar constructor).
    result = _jax_typed_result(result_type, [x],
        "jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(E) * ")")
    _PyVal(result.code, result.T, result.static,
           x.extent, x.limit, x.padded, x.origin, x.field_extents)
end
# A numerical method that cannot produce a value at a valid input
# (`ReactiveKernels.NumericalFailure`, e.g. a failed ODE solve) is a
# `checkify` check, which JAX carries out of every `vmap`, `scan`, `cond` and
# loop as a value. The module's functions then answer `-inf` there (those
# named in `jax_source`'s `rejecting`) or raise, as the native program throws
# (`_JAX_CHECKIFIED`).
#
# `_JAX_CHECKIFY_BASE` is what every module that runs its functions through
# `checkify` needs: `_JAX_REJECT` starts with it, and a `runtime_checks = :nan`
# module without a numerical failure defines it alone.
const _JAX_CHECKIFY_BASE = """
from jax.experimental import checkify


def _rk_is_rejection(exc):
    return "_rk_rejection" in getattr(exc, "kwargs", {})


def _rk_checkify_message(message):
    # checkify formats a check's message with str.format: braces stay literal.
    return message.replace("{", "{{").replace("}", "}}")


# A concurrent trace must not reduce the caller's chains as plate cells.
_RK_TRACING = _ContextVar("rk_tracing", default=False)
_RK_DIAGNOSING = _ContextVar("rk_diagnosing", default=False)


def _rk_traced(f, /, *args, **kwargs):
    token = _RK_TRACING.set(True)
    try:
        return f(*args, **kwargs)
    finally:
        _RK_TRACING.reset(token)


@jax.custom_batching.custom_vmap
def _rk_all_cells(valid):
    return valid


@_rk_all_cells.def_vmap
def _rk_all_cells_batch(axis_size, in_batched, valid):
    # A map inside the traced body (a plate's cells) fails as one value, as
    # checkify reduces a mapped check; reducing first spares checkify's sort
    # of the lanes for each check. A map around the module function (the
    # caller's chains) keeps its lanes apart.
    if not _RK_TRACING.get():
        return valid, True
    return _rk_all_cells(jnp.all(valid)), False
"""
const _JAX_REJECT = _JAX_CHECKIFY_BASE * "\n\n" * """
def _rk_reject(valid, message):
    # A numerical method failed at a valid input (ReactiveKernels'
    # NumericalFailure): a density function answers -inf, another raises.
    # An empty tuple tags the error's static metadata without adding a
    # device operand. An authored check may have the very same message.
    checkify.check(_rk_all_cells(jnp.all(jnp.asarray(valid))),
                   _rk_checkify_message(message), _rk_rejection=())
"""
# `_rk_check` in a module whose functions run through `checkify` (it has a
# `_rk_reject`, or `runtime_checks = :nan`): every runtime check is then a
# checkify check, so checkify keeps the first failure in program order, as the
# native program stops at its first throw. A check reading a failed solve's
# state (a solve continuing from it) then neither raises nor hides the
# failure. checkify takes one Boolean, so an array of them is reduced, as
# `_JAX_CHECK` reduces it, and so are a plate's cells (`_rk_all_cells`).
const _JAX_CHECK_CHECKIFIED = """
def _rk_check(valid: ArrayLike, message: str) -> None:
    # ReactiveKernels._runtime_check: fails when the program runs on values
    # that fail the check, unless a numerical failure came first.
    checkify.check(_rk_all_cells(jnp.all(jnp.asarray(valid))), _rk_checkify_message(message))
"""
# `_rk_check` in a `runtime_checks = :debug_check` module, for numerical
# failures too. A check is one operand-only primitive that lowers to nothing, so
# XLA drops what only it reads; `checkify` turns it into a value. The functions
# stay as they are: collecting their checks (`_JAX_CARRYING`) is what costs.
const _JAX_CHECK_ON_REQUEST = """
from jax.experimental import checkify


def _rk_check(valid: ArrayLike, message: str) -> None:
    # Checked only in a program run through checkify.checkify, which returns the
    # first failure beside the result (runtime_checks = :debug_check).
    # checkify formats the message with str.format: braces stay literal.
    checkify.debug_check(jnp.all(jnp.asarray(valid)), message.replace("{", "{{").replace("}", "}}"))
"""
# What such a module needs of the JAX it is imported with.
const _JAX_CHECKIFY_NEEDED = """
$_JAX_CHECKIFY_GUARD
    # A JAX release's checkify differentiates a custom_vjp (every diffrax
    # solve) wrongly or not at all after a check, and has no has_error.
    raise ImportError(
        "this module runs its functions through jax.experimental.checkify, so it needs "
        "a JAX whose checkify has Error.has_error and differentiates custom_jvp and "
        "custom_vjp after a check: pip install '$_JAX_FORK'")
"""
# The module functions of a module that has a `_rk_reject`, around the
# function computing their value.
const _JAX_CHECKIFIED = _JAX_CHECKIFY_NEEDED * "\n\n" * """
def _rk_raise_unless_rejected(error):
    # Raises the first failed check (of each mapped lane), unless it is a
    # numerical failure, where the value is -inf.
    first = error.get_exception()
    if first is None:
        return
    for e in getattr(first, "error_mapping", {(): first}).values():
        if not _rk_is_rejection(e):
            raise e


def _rk_rejecting(f, /, *args, **kwargs):
    # f's value, or -inf where a numerical method failed first; another
    # failed check raises. checkify traces a closure, so static arguments (an
    # entry's name) stay Python values.
    error, value = checkify.checkify(lambda: _rk_traced(f, *args, **kwargs))()
    jax.debug.callback(_rk_raise_unless_rejected, error)
    return jnp.where(error.has_error(), -jnp.inf, value)


def _rk_raising(f, /, *args, **kwargs):
    # f's value; raises the first failed check, a numerical failure too.
    error, value = checkify.checkify(lambda: _rk_traced(f, *args, **kwargs))()
    def throw(e):
        e.throw()
    jax.debug.callback(throw, error)
    return value
"""
# Shared by `_rk_in_band` (`_JAX_IN_BAND`) and `_rk_carrying_rejecting`
# (`_JAX_CARRYING`), after `_JAX_FIRST_FAILURE`.
const _JAX_FIRST_REJECTS = """
def _rk_first_failure_rejects(error):
    # Whether the first failed check is a numerical failure (_rk_reject).
    rejections = [code for code, e in _rk_failure_kinds(error) if _rk_is_rejection(e)]
    if not rejections:
        return False
    return jnp.isin(_rk_first_failure(error), jnp.asarray(rejections, dtype=jnp.int32))
"""
# The functions `rejecting` names in a `runtime_checks = :nan` module
# (`_rk_in_band`), after `_JAX_CHECKIFIED`: their value carries a failed check
# as NaN, and nothing calls the host, so a jitted call of one keeps JAX's C++
# dispatch path. Functionalizing inside the function matters: checkify around
# a caller's `value_and_grad` drops a check inside a `scan` or `fori_loop`
# body. `explain` raises the check such a NaN stands for.
#
# checkify records each code's exception in the error's static metadata. No
# public checkify accessor reads it or the failing code inside a traced
# function, so `_JAX_FIRST_FAILURE` reads the error's fields.
const _JAX_IN_BAND = _JAX_FIRST_REJECTS * "\n\n" * """
def _rk_in_band(f, /, *args, **kwargs):
    # f's value: NaN where a runtime check fails, -inf where a numerical method
    # failed first (runtime_checks = :nan). No host callback, except under
    # explain, which raises as _rk_raising does.
    if _RK_EXPLAINING.get():
        return _rk_raising(f, *args, **kwargs)
    error, value = checkify.checkify(lambda: _rk_traced(f, *args, **kwargs))()
    if _RK_DIAGNOSING.get():
        status = _rk_status(error)
        return jnp.where(status == 0, value, jnp.where(status < 0, -jnp.inf, jnp.nan)), status
    rejected = _rk_first_failure_rejects(error)
    return jnp.where(error.has_error(), jnp.where(rejected, -jnp.inf, jnp.nan), value)


from threading import Lock as _RKLock
_RK_MESSAGE_LOCK = _RKLock()


def _rk_status(error):
    # JAX assigns fresh check numbers on each trace. Intern just the static
    # messages in this module, including when two shapes trace concurrently.
    first = _rk_first_failure(error)
    status = jnp.int32(0)
    for code, exc in _rk_failure_kinds(error):
        if _rk_is_rejection(exc):
            number = -1
        else:
            message = exc.fmt_string.format()
            with _RK_MESSAGE_LOCK:
                number = _RK_MESSAGES.setdefault(message, len(_RK_MESSAGES) + 1)
        status = jnp.where(first == code, number, status)
    return status


def _rk_checked_gradient(f):
    # The value's checks are already data in the auxiliary result, even
    # inside scans. The outer transform sees only the pullback's checks.
    gradient = checkify.checkify(jax.value_and_grad(f, has_aux=True))

    def evaluate(*args, **kwargs):
        token = _RK_DIAGNOSING.set(True)
        try:
            error, ((value, status), grad) = gradient(*args, **kwargs)
        finally:
            _RK_DIAGNOSING.reset(token)
        return value, grad, jnp.where(status != 0, status, _rk_status(error))
    return evaluate
"""
# The module functions of a `runtime_checks = :checkify` module that runs a
# check. A caller's `jax.vmap` runs both arms of its own `jax.lax.cond` and
# the finished lanes of its `jax.lax.while_loop`, and no callback can tell
# (`_JAX_CHECK`). A `checkify` check is a value there, which JAX selects with
# the arm's other results, where the caller's `checkify` is inside the `vmap`.
# Each function collects its own checks and fails once: checkify around a
# caller's gradient drops a check inside a `scan` body, and a check of a
# plate's cells is reduced first, as in `_rk_in_band`.
const _JAX_CARRYING = """
def _rk_carrying(f, /, *args, **kwargs):
    # f's value. Its first failed check, a numerical failure too, fails a
    # checkify check of the calling program (runtime_checks = :checkify).
    error, value = checkify.checkify(lambda: _rk_traced(f, *args, **kwargs))()
    checkify.check_error(error)
    return value
"""
const _JAX_CARRYING_REJECTING = """
from dataclasses import replace as _rk_replace


def _rk_carrying_rejecting(f, /, *args, **kwargs):
    # As _rk_carrying, but -inf where a numerical method failed first.
    error, value = checkify.checkify(lambda: _rk_traced(f, *args, **kwargs))()
    rejected = _rk_first_failure_rejects(error)
    checkify.check_error(_rk_replace(error, _pred={
        effect: failed & jnp.logical_not(rejected) for effect, failed in error._pred.items()}))
    return jnp.where(rejected, -jnp.inf, value)
"""
const _JAX_UNCHECKED_GRADIENT = """
def _rk_checked_gradient(f):
    gradient = jax.value_and_grad(f)

    def evaluate(*args, **kwargs):
        value, grad = gradient(*args, **kwargs)
        return value, grad, jnp.int32(0)
    return evaluate
"""
# Even a density with no device-side checks has the same diagnostic API.
# It need not import checkify for that.
const _JAX_EXPLAIN = """
_RK_EXPLAINING = _ContextVar("rk_explaining", default=False)
_RK_MESSAGES = {}


def checked_value_and_grad(f, /):
    \"\"\"Return a function of the same arguments yielding value, gradient
    with respect to the first argument and an int32 check status. A positive
    status identifies an error, a negative one a numerical rejection.
    Zero means no check failed, even if the arithmetic produced NaN.
    \"\"\"
    if f not in _RK_DENSITIES:
        raise ValueError("expected an uncompiled density named by rejecting in this module")
    return _rk_checked_gradient(f)


def raise_failed(code, /):
    \"\"\"On the host, raise the ordinary check identified by one positive
    status from this module. Zero and numerical rejections return None.
    \"\"\"
    from operator import index
    code = index(code)
    if code <= 0:
        return
    for message, number in _RK_MESSAGES.copy().items():
        if code == number:
            raise RuntimeError(message)
    raise ValueError("unknown check status for this module")


def explain(f, /, *args, **kwargs):
    \"\"\"Raise the first runtime check that `f(*args, **kwargs)` fails.

    This module's density functions answer NaN where a runtime check fails,
    and -inf where a numerical method fails, instead of raising. `explain`
    evaluates `f` at the same arguments with those functions raising, as the
    native program throws, and returns None when every check passes. `f` is
    a module function or a composition of them (`jax.vmap(log_density)`);
    an already compiled function keeps answering NaN.
    \"\"\"
    token = _RK_EXPLAINING.set(True)
    try:
        jax.block_until_ready(f(*args, **kwargs))
        jax.effects_barrier()
    finally:
        _RK_EXPLAINING.reset(token)
"""
_jax_rejects(mod) = haskey(mod.helper_names, (:helper, "_rk_reject"))
# Whether the module's functions run through `checkify` (`_JAX_CHECKIFIED`):
# it has a numerical failure, or a runtime check that is reported without
# calling the host and without being asked for.
_jax_checkified(mod) = _jax_rejects(mod) ||
    _jax_runtime_checks() in (:nan, :checkify) && haskey(mod.helper_names, (:helper, "_rk_check"))

# A check of `valid` (`nothing`: a throw, which no value passes) where the
# code runs: it holds where any data-dependent condition the code runs under
# is false. `reject = true` makes it a numerical failure (`_JAX_REJECT`)
# instead of an error.
function _jax_masked_check(ctx::_JaxContext, valid::Union{Nothing,_PyVal}, message::AbstractString;
                           reject::Bool = false)
    _jax_emit!(ctx, _jax_masked_check_expr(ctx, valid, message; reject))
    _JAX_EFFECTS[] += 1
    nothing
end
# The call `_jax_masked_check` emits, as an expression.
function _jax_masked_check_expr(ctx::_JaxContext, valid::Union{Nothing,_PyVal}, message::AbstractString;
                                reject::Bool = false)
    held = _jax_check_held(ctx, valid)
    name = reject && _jax_runtime_checks() !== :debug_check ? _jax_helper!(ctx, "_rk_reject", _JAX_REJECT) :
        _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
    name * "(" * held * ", " * message * ")"
end
# The condition such a check holds for: `valid` (`nothing`, a throw: never)
# where the code runs, or wherever a data guard it runs under or a lane
# (`_JAX_LANES`) is false.
function _jax_check_held(ctx::_JaxContext, valid::Union{Nothing,_PyVal})
    guards = _jax_lanes(ctx)
    for (scope, guard) in _JAX_GUARDS
        _jax_scope_within(ctx.scope, scope) || _jax_error(
            valid === nothing ? "a throw" : "a runtime check",
            " in a helper called under a condition that depends on data ",
            "has no JAX translation", _jax_where(ctx))
        push!(guards, guard)
    end
    taken = _jax_all_conditions(guards)
    if valid === nothing
        # Every traced condition records its guard, so a throw has one.
        isempty(_JAX_GUARDS) && _jax_error("a throw that depends on data has no JAX translation",
                                        _jax_where(ctx))
        _jax_not(taken)
    else
        taken === nothing ? valid.code : "jnp.logical_or(" * valid.code * ", " * _jax_not(taken) * ")"
    end
end
# `jnp.all` of `code`, unless it already is one.
_jax_all(code::AbstractString) = startswith(code, "jnp.all(") && endswith(code, ")") &&
    _jax_balanced(chop(code; head = length("jnp.all("), tail = 1)) ? code : "jnp.all(" * code * ")"
# `jnp.logical_not` of `code`, cancelling a negation `code` already is (the
# mask of an `else` arm, whose guard is the negated condition).
function _jax_not(code::AbstractString)
    prefix = "jnp.logical_not("
    if startswith(code, prefix) && endswith(code, ")")
        inner = code[nextind(code, lastindex(prefix)):prevind(code, lastindex(code))]
        _jax_balanced(inner) && return inner
    end
    prefix * code * ")"
end
# Whether every parenthesis in `code` closes within it (so `code` is one
# operand, not the tail of `a) and (b`).
function _jax_balanced(code::AbstractString)
    depth = 0
    for c in code
        depth += c == '(' ? 1 : c == ')' ? -1 : 0
        depth < 0 && return false
    end
    depth == 0
end

# Runtime checks emitted so far: a branch whose arms emit one is kept.
const _JAX_EFFECTS = Ref(0)
# Those of them a condition decided while JAX traces guards, such as an
# array arithmetic shape check (`_runtime_check` of a static condition): the
# traced program holds one only where that condition fails.
const _JAX_STATIC_EFFECTS = Ref(0)
# A mark of the checks emitted so far, to restore when emitted code is
# discarded (`_jax_restore_effects!`).
_jax_effects_mark() = (_JAX_EFFECTS[], _JAX_STATIC_EFFECTS[])
function _jax_restore_effects!(mark)
    _JAX_EFFECTS[], _JAX_STATIC_EFFECTS[] = mark
    nothing
end
# The checks emitted since `mark` whose outcome can differ between the rows
# of a plate. A traced program holds a static one only where its condition
# fails, and then every row that reaches it raises the same error, so cells
# that emit no other check run in any grouping (`_jax_ragged_lane_sum`).
_jax_ordered_effects_since(mark) =
    (_JAX_EFFECTS[] - mark[1]) - (_JAX_STATIC_EFFECTS[] - mark[2])

# The data-dependent conditions the code being emitted runs under, each with
# the scope whose code may read it (a runtime check is masked by them).
const _JAX_GUARDS = Tuple{_JaxScope,String}[]
function _jax_with_guard(f, scope::_JaxScope, guard::AbstractString)
    push!(_JAX_GUARDS, (scope, guard))
    try
        return f()
    finally
        pop!(_JAX_GUARDS)
    end
end
# Conditions under which native code runs the code being emitted, while JAX
# runs it elsewhere too and drops the result: a scan's step past the end of a
# padded sequence, and a `while` body on a row whose loop has stopped while
# another row's still runs. Runtime checks hold where one is false. Nothing
# else reads them: a guard would also keep the scan from sharing its row reads
# and refuse a helper whose checks no guard can mask.
const _JAX_LANES = Tuple{_JaxScope,String}[]
function _jax_with_lane(f, scope::_JaxScope, lane::AbstractString)
    push!(_JAX_LANES, (scope, lane))
    try
        return f()
    finally
        pop!(_JAX_LANES)
    end
end
# Those of them the code being emitted can read. A module-level function reads
# none of its caller's, and takes them as an argument (`_jax_named_function!`).
_jax_lanes(ctx::_JaxContext) =
    String[lane for (scope, lane) in _JAX_LANES if _jax_scope_within(ctx.scope, scope)]
_jax_all_conditions(codes) =
    isempty(codes) ? nothing : foldl((a, b) -> "jnp.logical_and(" * a * ", " * b * ")", codes)
_jax_scope_within(s::_JaxScope, ancestor::_JaxScope) =
    s === ancestor || (s.parent !== nothing && _jax_scope_within(s.parent, ancestor))
# Conditions that hold on every lane where the code being emitted runs, beside
# its data guards, with the scope whose code may read each: an independent
# map's sign group holds the sign its branch tested (`_jax_signed_map`), a
# partitioned plate's pattern its decided conditions (`_jax_with_lane_facts`).
# Unlike a guard, a fact masks no check; it only proves one cannot fail.
const _JAX_FACTS = Tuple{_JaxScope,String}[]

# Whether the real scalar `code` is not negative (`!(code < 0)`, so NaN too)
# wherever the code being emitted runs, because a data guard or fact in force
# there says so: `x > 0` for `x`, `x < 0` for `-x`. A name is bound once in a
# scope and its nested ones (`_jax_identifier`, closures without parameters),
# so equal code text there is the same value.
function _jax_guarded_nonnegative(ctx::_JaxContext, code::AbstractString)
    target = _jax_py_expr(code)
    target === nothing && return false
    for (scope, condition) in Iterators.flatten((_JAX_GUARDS, _JAX_FACTS))
        _jax_scope_within(ctx.scope, scope) &&
            _jax_implies_nonnegative(_jax_py_expr(condition), target) && return true
    end
    false
end
# Python code of a comparison, call or arithmetic expression, parsed as the
# Julia expression it also spells, or `nothing` for other code.
function _jax_py_expr(code::AbstractString)
    ex = Meta.parse(code; raise = false)
    Meta.isexpr(ex, (:error, :incomplete)) ? nothing : ex
end
# Whether `condition` (a parsed Python condition) holding implies that the
# parsed real value `target` is not negative.
function _jax_implies_nonnegative(condition, target)
    Meta.isexpr(condition, :call) || return false
    f, args = condition.args[1], condition.args[2:end]
    (f == :(jnp.logical_and) || f === :&) &&
        return any(c -> _jax_implies_nonnegative(c, target), args)
    if f == :(jnp.logical_not) && length(args) == 1
        # `not (a < c)` is `a >= c` or a NaN, which is not negative either.
        inner = only(args)
        Meta.isexpr(inner, :call, 3) || return false
        op = get(_JAX_NEGATED_COMPARISON, inner.args[1], nothing)
        op === nothing && return false
        return _jax_bound_nonnegative(op, inner.args[2], inner.args[3], target)
    end
    f isa Symbol && length(args) == 2 || return false
    _jax_bound_nonnegative(f, args[1], args[2], target)
end
const _JAX_NEGATED_COMPARISON = Dict{Any,Symbol}(:< => :>=, :<= => :>, :> => :<=, :>= => :<)
const _JAX_MIRRORED_COMPARISON = Dict{Symbol,Symbol}(:< => :>, :<= => :>=, :> => :<, :>= => :<=)
# `a op b` holding, for a comparison `op` with one side a literal: a lower
# bound of at least zero proves `a`, an upper bound of at most zero proves `-a`.
function _jax_bound_nonnegative(op::Symbol, a, b, target)
    haskey(_JAX_MIRRORED_COMPARISON, op) || return false
    c = _jax_constant_real(b)
    if c === nothing
        c = _jax_constant_real(a)
        c === nothing && return false
        op, a = _JAX_MIRRORED_COMPARISON[op], b
    end
    op in (:>, :>=) && c >= 0 && return _same_source(target, a)
    op in (:<, :<=) && c <= 0 && return _same_source(target, Expr(:call, :-, a))
    false
end
# An exception value: its message, for `throw` and `_runtime_check`: the first
# string argument (`DomainError(x, "message")` reads its second), else a first
# argument known while tracing, else none, which names the type. A traced
# value is never the message: a check's message is a constant of the module.
function _jax_call_positional(ctx::_JaxContext, T::Type{<:Exception}, args::Vector{_PyVal})
    i = findfirst(a -> a.T isa Type && a.T <: AbstractString, args)
    message = i !== nothing ? args[i].code :
        !isempty(args) && args[1].static ? args[1].code : "None"
    _PyVal(message, T, true)
end

# String calls and interpolation share the same translation, including in
# exception messages. Do not lower `string` into Julia's printing machinery.
function _jax_call_positional(ctx::_JaxContext, ::typeof(string), parts::Vector{_PyVal})
    parts = _jax_static_scalars!(ctx, parts)
    # Packed character storage is not its printed decimal value. Leave
    # character printing to Julia's method lowering, as for other calls
    # without a direct text translation.
    any(p -> _jax_eltype(p.T) === Char, parts) &&
        return _jax_traceable_or_lowered(ctx, string, parts)
    _PyVal("\"\".join([" * join(("str(" * p.code * ")" for p in parts), ", ") * "])",
           String, all(p -> p.static, parts))
end

# Python strings are host values, including while JAX traces a shape guard.
# Keep the iterable in the emitted program: its length never expands source.
function _jax_call_positional(ctx::_JaxContext, ::typeof(join), args::Vector{_PyVal})
    1 <= length(args) <= 3 || _jax_error("`join` expects an iterable and up to two delimiters", _jax_where(ctx))
    any(a -> _jax_eltype(a.T) === Char, args) &&
        return _jax_traceable_or_lowered(ctx, join, args)
    _each(a -> _jax_python_value(ctx, a), args)
    delimiter = length(args) >= 2 ? args[2].code : "\"\""
    values = "(str(_rk_item) for _rk_item in " * args[1].code * ")"
    if length(args) < 3
        return _PyVal(_py_atom(delimiter) * ".join(" * values * ")", String, true)
    end
    helper = _jax_helper!(ctx, "_rk_join", raw"""
def _rk_join(items, delimiter, last):
    parts = list(items)
    if len(parts) < 2:
        return delimiter.join(parts)
    return delimiter.join(parts[:-1]) + last + parts[-1]
""")
    _PyVal(helper * "(" * values * ", " * delimiter * ", " * args[3].code * ")", String, true)
end

function _jax_expr(ctx::_JaxContext, ::Val{:generator}, ex)
    element, clauses, _, _ = _host_generator(ctx, ex; column_major = true)
    _PyVal("(" * element * " " * clauses * ")", Base.Generator, true)
end
_jax_expr(ctx::_JaxContext, ::Val{:string}, ex) =
    _jax_call_positional(ctx, string, _PyVal[_jax_expr(ctx, a) for a in ex.args])
_jax_expr(ctx::_JaxContext, ::Val{:elseif}, ex) = _jax_expr(ctx, Val(:if),
    Expr(:if, ex.args[1] isa Expr && ex.args[1].head === :block ?
         ex.args[1].args[end] : ex.args[1], ex.args[2:end]...))

_jax_typeof(v::_PyVal) = v.T isa Type ? v.T : Any

# Translate an arm's body `build` in a scope of its own.
function _jax_arm_function(ctx::_JaxContext, hint, build; conditional_arm = false)
    outer = ctx.scope
    inner = _JaxScope(outer; same_step = true)
    inner.conditional_arm = conditional_arm
    inner.indent = outer.indent + 1
    saved_locals = copy(ctx.locals)
    ctx.scope = inner
    result = try
        build()
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved_locals)
    end
    union!(outer.used, inner.used)
    _JaxArm(Symbol(hint), inner, result)
end

# Emit an arm, returning its value as type `T` when `T` is given
# (`_jax_branch_value`): an arm with statements is a nested function, one
# without is `lambda: <expression>`, which names nothing.
function _jax_emit_arm!(ctx::_JaxContext, arm::_JaxArm, @nospecialize(T) = nothing)
    outer = ctx.scope
    result = arm.value
    if T !== nothing
        ctx.scope = arm.scope
        try
            result = _jax_branch_value(ctx, result, T)
        finally
            ctx.scope = outer
        end
        union!(outer.used, arm.scope.used)
    end
    if isempty(arm.scope.lines)
        return _JaxEmittedArm("lambda: " * result.code, result.code, true, result.T, result.static)
    end
    name = _jax_fresh(ctx, arm.hint)
    push!(outer.lines, "    "^outer.indent * "def " * name * "():")
    append!(outer.lines, arm.scope.lines)
    push!(outer.lines, "    "^arm.scope.indent * "return " * result.code)
    _JaxEmittedArm(name, name * "()", false, result.T, result.static)
end

# Run an arm unconditionally where the branch is: its statements in place,
# one level out, returning its value's code. An arm whose statements do not
# move out cleanly (a line that is not one statement at the arm's level) runs
# as its nested function, called here.
function _jax_run_arm!(ctx::_JaxContext, arm::_JaxArm)
    prefix = "    "^arm.scope.indent
    if all(l -> startswith(l, prefix) && !occursin('\n', l), arm.scope.lines)
        for line in arm.scope.lines
            push!(ctx.scope.lines, line[5:end])
        end
        return arm.value.code
    end
    emitted = _jax_emit_arm!(ctx, arm)
    arm.value.T === Union{} && _jax_emit!(ctx, emitted.call)
    emitted.call
end

# The type of a branch whose arms have types `A` and `B`: Julia's promotion,
# element by element for tuples of one length (an `if` returning its value
# with the locals it assigns), where `promote_type` would give `Real`.
function _jax_branch_type(@nospecialize(A), @nospecialize(B))
    A isa Type && B isa Type || return Any
    optional = _jax_optional_branch_type(A, B)
    optional === nothing || return optional
    A <: Tuple && B <: Tuple && isconcretetype(A) && isconcretetype(B) &&
        fieldcount(A) == fieldcount(B) &&
        return Tuple{(_jax_branch_type(fieldtype(A, k), fieldtype(B, k)) for k in 1:fieldcount(A))...}
    promote_type(A, B)
end

# An arm's value `v` as the branch's type `T`. JAX requires both arms of a
# `jax.lax.cond` to return one structure of one dtype, where Julia's arms may
# differ in type (`s == 0 ? 1.0 : s` with an integer `s`). A number whose type
# is not `T` becomes an array of `T`'s dtype, and so does an integer known
# while tracing: it may be a prepared `StaticInt`, a pytree node without
# leaves where the other arm returns an array. An array converts its element
# type, and a tuple converts element by element, each element as known while
# tracing or not by itself (`_jax_branch_field`). A tuple's element known
# while tracing (`-Inf` of `c ? (x, y) : (-Inf, y)`, or a literal an `if`
# assigns to a local) also takes the branch's dtype where its Python literal
# has another (`_jax_static_arm_dtype`): each element is an output of its
# own, which the whole arm's dtype (`_jax_typed_arm`) does not reach.
function _jax_branch_value(ctx::_JaxContext, v::_PyVal, @nospecialize(T); field::Bool = false)
    v.T === Union{} && return v
    optional = _jax_optional_value(ctx, v, T)
    optional === nothing || return optional
    _jax_branch_converts(v, T, field) || return v
    S = _jax_typeof(v)
    if S <: Tuple
        t = _jax_bind!(ctx, :arm_value, v)
        parts = _vector(_PyVal, 1:(fieldcount(T)::Int)) do k
            _jax_branch_value(ctx, _jax_tuple_element(ctx, t, _jax_literal(k)), fieldtype(T, k); field = true)
        end
        value = _jax_call_positional(ctx, tuple, parts)
        return _PyVal(value.code, T, value.static, value.extent, value.limit,
            value.padded, value.origin, value.field_extents)
    end
    E = T <: AbstractArray ? eltype(T) : T
    _PyVal(_jax_cast_code(ctx, v, E), T,
        false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end
function _jax_branch_converts(v::_PyVal, @nospecialize(T), field::Bool)
    S, static = _jax_typeof(v), v.static
    _jax_optional_payload(T) === nothing || return S !== T
    isconcretetype(T) && isconcretetype(S) || return false
    if T <: Tuple
        return S <: Tuple && fieldcount(S) == fieldcount(T) &&
            any(_jax_branch_converts(_jax_branch_field(v, k), fieldtype(T, k), true) for k in 1:fieldcount(T))
    end
    field && static && _jax_static_arm_dtype(T) !== nothing && return true
    if T <: _JaxBranchReal
        return S <: _JaxBranchReal && (S !== T || static && T <: Integer && !(T <: Bool))
    elseif T <: AbstractArray
        return _stored_array(S) && ndims(S) == ndims(T) && eltype(S) <: _JaxBranchReal &&
            isconcretetype(eltype(T)) && eltype(T) <: _JaxBranchReal && eltype(S) !== eltype(T)
    end
    false
end
# Element `k` of a tuple `v` as the conversion decides it: its type, and
# whether it is known while tracing, as `_jax_record_field` reads it (a static
# tuple's elements are, and a tuple built from values keeps each one's). It
# reads nothing else: a record of the prepared data classifies its leaves
# only where the element is read.
function _jax_branch_field(v::_PyVal, k::Integer)
    T = fieldtype(_jax_typeof(v), k)
    v.origin isa _JaxRecordLayout || return _PyVal("", T, v.static)
    f = v.origin.fields[k]
    _PyVal(f.code, T, v.static || f.static, f.extent, f.limit, f.padded, f.origin, f.field_extents)
end
# The numbers whose dtype `_jax_dtype` names.
const _JaxBranchReal = Union{Integer,AbstractFloat}

function _jax_expr(ctx::_JaxContext, ::Val{:call}, ex, tracked = 0)
    head = ex.args[1]
    args = ex.args[2:end]
    kwargs = Pair{Symbol,Any}[]
    positional = Any[]
    for a in args
        if a isa Expr && a.head === :parameters
            for p in a.args
                p isa Expr && p.head === :kw ? push!(kwargs, p.args[1] => p.args[2]) :
                    p isa Symbol ? push!(kwargs, p => p) :
                    _jax_error("the keyword argument `", p, "`", _jax_where(ctx))
            end
        elseif a isa Expr && a.head === :kw
            push!(kwargs, a.args[1] => a.args[2])
        else
            push!(positional, a)
        end
    end
    # A dotted operator, `a .+ b`.
    callee = _broadcast_operator_callee(head)
    if callee !== nothing && !(head isa Symbol && _jax_has_local(ctx, head))
        f = _jax_resolve(ctx, callee)
        flagged = f === (*) ? _jax_flagged_factors(ctx, positional, true) : nothing
        flagged === nothing || return _jax_broadcast(ctx, f, flagged)
        values = _jax_positional_values(ctx, positional)
        if _kernel_literal_power(callee, positional)
            values = _jax_literal_power_operands(ctx, f, values[1], positional[2])
            f = Base.literal_pow
        end
        return _jax_broadcast(ctx, f, values)
    end
    # `(w -> 2w)(x)` calls a function where it is written.
    f = head isa Symbol && _jax_has_local(ctx, head) ? _jax_local_callable(ctx, head) :
        _jax_local_rooted(ctx, head) || Meta.isexpr(head, :->) ? _jax_callable(_jax_expr(ctx, head)) :
        _jax_resolve(ctx, head)
    if f === _KernelSource && isempty(kwargs)
        lifted = _translation_lambda(positional)
        lifted === nothing && _jax_error("unrecognized source record constructor", _jax_where(ctx))
        lambda, captures, mod = lifted
        inputs = _PyVal[_jax_expr(ctx, x) for x in Base.values(captures)]
        return _jax_source_expr(ctx, lambda, keys(captures), inputs, mod, nothing)
    end
    f isa ADDerivativeKernel && return _jax_derivative(ctx, f, positional, kwargs)
    if isempty(kwargs) && isempty(ctx.locals)
        structural = _jax_structural_call(ctx, f, positional)
        structural === nothing || return structural
    end
    # Host calls that read a list or dictionary in place (`push!`, `haskey`).
    if ctx.host !== nothing
        v = _host_call(ctx, f, positional, kwargs)
        v === nothing || return v
    end
    # A reduction over a generator, `sum(f(i) for i in r; init = x)`.
    if length(positional) == 1 && positional[1] isa Expr && positional[1].head === :generator &&
       haskey(_JAX_GENERATOR_REDUCTIONS, f)
        return _jax_generator_reduce(ctx, f, positional[1], kwargs)
    end
    # `collect(f(x) for x in xs)` is Julia's comprehension `[f(x) for x in xs]`
    # (the host's is in `_host_call`).
    if ctx.host === nothing && (f === collect && isempty(kwargs) || f === stack) && length(positional) == 1 &&
       positional[1] isa Expr && positional[1].head === :generator
        values = _jax_device_comprehension(ctx, positional[1], _jax_element_hint(ctx, ex); stacked = f === stack)
        return f === collect ? values :
            _jax_call(ctx, stack, [values], Pair{Symbol,_PyVal}[k => _jax_expr(ctx, v) for (k, v) in kwargs])
    end
    # Indexing spelled as a call reads its index expressions as indexing does.
    if _jax_is_indexing(f) && length(positional) >= 2 && isempty(kwargs)
        x = _jax_expr(ctx, positional[1])
        read() = _jax_row_alias(f, [x], _host_slice(ctx, x, _jax_index(ctx, x, positional[2:end])))
        v = ctx.host !== nothing && f === view ? _host_with_views(read, ctx) : read()
        return f === view ? _jax_record_view!(ctx, ex, v) : v
    end
    if ctx.host === nothing && f === ntuple && length(positional) == 2 && isempty(kwargs) &&
       positional[1] isa Expr && positional[1].head === :->
        return _jax_source_ntuple(ctx, positional...)
    end
    if f === map && isempty(kwargs) && length(positional) >= 2 &&
       positional[1] isa Expr && positional[1].head === :->
        return _jax_expr(ctx, Val(:do), Expr(:do, Expr(:call, head, positional[2:end]...), positional[1]))
    end
    if ctx.host === nothing && isempty(kwargs) && any(a -> Meta.isexpr(a, :->), positional)
        v = _jax_lambda_call(ctx, f, positional)
        v === nothing || return v
    end
    flagged = f === (*) && isempty(kwargs) ? _jax_flagged_factors(ctx, positional, false) :
        f === _native_broadcasted && length(positional) >= 3 && _jax_static_callee(ctx.source_module,
            positional[1], keys(ctx.locals)) === (*) ? _jax_flagged_factors(ctx, positional[2:end], true) : nothing
    flagged === nothing || return f === (*) ? _jax_call(ctx, f, flagged) : _jax_broadcast(ctx, *, flagged)
    values = _jax_positional_values(ctx, positional)
    isempty(kwargs) && _kernel_literal_power(head, positional) &&
        return _jax_call(ctx, Base.literal_pow,
                         _jax_literal_power_operands(ctx, f, values[1], positional[2]))
    kw = Pair{Symbol,_PyVal}[k => _jax_expr(ctx, v) for (k, v) in kwargs]
    result = _jax_with_call_arguments(ctx, f, positional, ex) do
        if tracked != 0
            pair = _jax_traceable_call(ctx, f, values, kw; tracked)
            pair === nothing && _jax_error("cannot follow the array returned by `", f, "`", _jax_where(ctx))
            return pair
        end
        _jax_any_call(ctx, f, values, kw)
    end
    if ctx.host === nothing && ctx.target !== nothing && first(ctx.target) === ex &&
       isempty(kw) && result.T isa Type && result.T <: Union{Vector,Matrix}
        if (f === reshape || f === vec) && !isempty(positional) && first(positional) isa Symbol
            _jax_record_matrix_reshape!(ctx, last(ctx.target), ex, first(positional))
        else
            _jax_record_private_array!(ctx, last(ctx.target), ex, f, values, result.padded)
        end
    end
    result
end

_jax_literal_power_operands(ctx, f, x, n::Int) =
    _PyVal[_jax_value(ctx, f, :^), x, _jax_value(ctx, Val(n), :exponent)]

# A compiler integration may decode its own closed, quoted constructor syntax
# before ordinary expression translation. Model inputs remain runtime values.
_jax_structural_call(ctx::_JaxContext, f, positional) = nothing

# A callee that takes an anonymous function in model code may translate the
# call itself, from its untranslated arguments; model code has no
# translation of an anonymous function as a value (`_jax_expr(ctx, Val(:->), ex)`).
_jax_lambda_call(ctx::_JaxContext, f, positional) = nothing

# `body` translated with each of `params` bound to the value `values` holds
# at its position, in a local frame of its own: an anonymous function called
# in line on translated arguments.
function _jax_inline_lambda(ctx::_JaxContext, params::Vector{Symbol}, body,
        values::Vector{_PyVal})
    saved = ctx.locals
    try
        ctx.locals = copy(saved)
        for (p, v) in _zip(params, values)
            ctx.locals[p] = v
        end
        return _jax_expr(ctx, body)
    finally
        ctx.locals = saved
    end
end

# A literal/type-level tuple arity is structural, unlike a data-derived
# collection length. Record its fields in order, with runtime captures and
# lazy branches inside each field. The lambda has its own local frame.
function _jax_source_ntuple(ctx, lambda, count)
    arity = _jax_expr(ctx, count).T
    arity isa Type && arity <: Val && arity.parameters[1] isa Integer &&
        arity.parameters[1] >= 0 ||
        _jax_error("a source `ntuple` needs an authored `Val` arity", _jax_where(ctx))
    param = lambda.args[1]
    param isa Expr && param.head === :tuple && length(param.args) == 1 && (param = only(param.args))
    param isa Expr && param.head === :(::) && (param = param.args[1])
    param isa Symbol || _jax_error("an `ntuple` lambda needs one named argument", _jax_where(ctx))
    body = _traceable_tail_body(lambda.args[2], :ntuple, "jax_source")
    assigned, written = _host_targets(Any[body])
    any(s -> s !== param && haskey(ctx.locals, s), union(assigned, written)) &&
        _jax_error("an `ntuple` lambda mutating its caller needs reference writeback", _jax_where(ctx))
    saved = ctx.locals
    fields = _PyVal[]
    try
        for i in 1:arity.parameters[1]
            ctx.locals = copy(saved)
            ctx.locals[param] = _jax_literal(i)
            push!(fields, _jax_expr(ctx, body))
        end
    finally
        ctx.locals = saved
    end
    _jax_call_positional(ctx, tuple, fields)
end

const _jax_strip_lnns = Emission.without_line_numbers

_jax_mentions_head(ex, head::Symbol) =
    ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === head || any(a -> _jax_mentions_head(a, head), ex.args))

function _jax_lambda_params(ctx::_JaxContext, params_ex, ex)
    list = params_ex isa Expr && params_ex.head === :tuple ? Any[params_ex.args...] : Any[params_ex]
    names = Symbol[]
    param_types = Any[]
    for p in list
        if p isa Symbol
            push!(names, p); push!(param_types, nothing)
        elseif p isa Expr && p.head === :(::) && length(p.args) == 2 && p.args[1] isa Symbol
            T = _jax_type_argument(ctx, p.args[2])
            T isa Type || _jax_error("the parameter type `", p.args[2], "` of the anonymous ",
                                     "function `", ex, "` is not a type", _jax_where(ctx))
            push!(names, p.args[1]); push!(param_types, T)
        elseif p isa Expr && p.head === :tuple
            _jax_error("the anonymous function `", ex, "` destructures its arguments, which has ",
                       "no JAX translation", _jax_where(ctx))
        elseif p isa Expr && p.head === :parameters
            _jax_error("the anonymous function `", ex, "` has keyword parameters, which has no ",
                       "JAX translation", _jax_where(ctx))
        elseif p isa Expr && p.head in (:kw, :(=))
            _jax_error("the anonymous function `", ex, "` has default parameter values, which has ",
                       "no JAX translation", _jax_where(ctx))
        elseif p isa Expr && p.head === :...
            _jax_error("the anonymous function `", ex, "` has vararg parameters, which has no ",
                       "JAX translation", _jax_where(ctx))
        else
            _jax_error("the anonymous function `", ex, "` has unsupported parameter `", p, "`",
                       _jax_where(ctx))
        end
    end
    length(unique(names)) == length(names) ||
        _jax_error("the anonymous function `", ex, "` repeats a parameter name", _jax_where(ctx))
    names, param_types
end

const _JAX_MUTATING_CALLS = (:push!, :append!, :union!, :delete!, :sort!, :unique!, :filter!)

# Refuses a write that the body of an anonymous function or of a generator
# (`outer_ex`) makes to a local around it.
_jax_writer(outer_ex) =
    string(Meta.isexpr(outer_ex, :generator) ? "the generator `" : "the anonymous function `",
           _display_text(_jax_as_written(Meta.isexpr(outer_ex, :do) ? outer_ex.args[2] : outer_ex)))
function _jax_lambda_check_writes!(ctx::_JaxContext, ex, outer_ex, shadowed::Set{Symbol})
    ex isa Expr || return nothing
    ex.head in (:quote, :inert, :meta, :line) && return nothing
    if ex.head === :macrocall && ex.args[1] === _JAX_ADDED_STORE
        a = ex.args[2].value::_JaxAddedStore
        (a.name in shadowed || !haskey(ctx.locals, a.name)) && return nothing
        # The types of the names inside are not known here.
        type(x) = x isa Symbol && !(x in shadowed) && haskey(ctx.locals, x) ? _jax_source_type(ctx, x) : nothing
        (a.index || _any_of(((l, _),) -> _jax_link_apart(type, l, a.missed.through), a.missed.steps) || _jax_numbers_apart(type, a)) &&
            return nothing
        # The body itself refuses what functions made in it write.
        if a.unseen !== nothing
            seen(p) = p === nothing || p === _JAX_NAMED_WRITER || p === _JAX_SHOWN_WRITER || !_symbol_in(_jax_path_root(p), shadowed) && _symbol_haskey(ctx.locals, _jax_path_root(p))
            _any_of(u -> _all_of(seen, Any[u.head; u.given]) && _jax_unseen_stores(ctx, [u]) !== :none, a.unseen) ||
                return nothing
        end
        _jax_error(_jax_writer(outer_ex), "` mutates the outer local `", a.name,
                   "`, which has no JAX translation: `", a.missed.site, "` writes into an array that `", a.name,
                   "` holds too. Write into a copy, or return a new array", _jax_where(ctx))
    end
    if ex.head === :-> && length(ex.args) == 2
        inner = _jax_binder_names!(copy(shadowed), ex.args[1])
        return _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, inner)
    end
    if ex.head === :function && length(ex.args) == 2
        if !(Meta.isexpr(ex.args[1], :call) || Meta.isexpr(ex.args[1], :where))
            inner = _jax_binder_names!(copy(shadowed), ex.args[1])
            return _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, inner)
        end
        return nothing
    end
    if ex.head in (:tuple, :parameters)
        for a in ex.args
            _jax_lambda_check_writes!(ctx,
                a isa Expr && a.head in (:(=), :kw) && length(a.args) == 2 ? a.args[2] : a,
                outer_ex, shadowed)
        end
        return nothing
    end
    if ex.head === :kw && length(ex.args) == 2
        return _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, shadowed)
    end
    if ex.head === :local
        for a in ex.args
            if a isa Expr && a.head === :(=) && length(a.args) == 2
                _jax_lambda_check_writes!(ctx, a.args[2], outer_ex, shadowed)
                _jax_binder_names!(shadowed, a.args[1])
            else
                _jax_binder_names!(shadowed, a)
            end
        end
        return nothing
    end
    if ex.head === :let && length(ex.args) == 2
        inner = copy(shadowed)
        list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        for b in list
            b isa LineNumberNode && continue
            if Meta.isexpr(b, :(=), 2)
                _jax_lambda_check_writes!(ctx, b.args[2], outer_ex, inner)
                _jax_binder_names!(inner, b.args[1])
            else
                _jax_binder_names!(inner, b)
            end
        end
        return _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, inner)
    end
    if ex.head === :for && length(ex.args) == 2
        inner = copy(shadowed)
        specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        for sp in specs
            sp isa LineNumberNode && continue
            if Meta.isexpr(sp, :(=), 2)
                _jax_lambda_check_writes!(ctx, sp.args[2], outer_ex, inner)
                _jax_binder_names!(inner, sp.args[1])
            else
                _jax_lambda_check_writes!(ctx, sp, outer_ex, inner)
            end
        end
        return _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, inner)
    end
    if ex.head === :generator
        inner = copy(shadowed)
        for sp in ex.args[2:end]
            _jax_generator_spec_writes!(ctx, sp, outer_ex, inner)
        end
        return _jax_lambda_check_writes!(ctx, ex.args[1], outer_ex, inner)
    end
    if ex.head in (:if, :elseif)
        _jax_lambda_check_writes!(ctx, ex.args[1], outer_ex, shadowed)
        b1 = copy(shadowed)
        _jax_lambda_check_writes!(ctx, ex.args[2], outer_ex, b1)
        if length(ex.args) >= 3
            b2 = copy(shadowed)
            _jax_lambda_check_writes!(ctx, ex.args[3], outer_ex, b2)
            union!(shadowed, b1, b2)
        else
            union!(shadowed, b1)
        end
        return nothing
    end
    if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 || _jax_dotted_store(ex)
        lhs, rhs = ex.args
        if ex.head === :(=) && Meta.isexpr(lhs, :call)
            lhs.args[1] isa Symbol && push!(shadowed, lhs.args[1])
            return nothing
        end
        _jax_lambda_check_writes!(ctx, rhs, outer_ex, shadowed)
        target = lhs isa Expr && lhs.head === :(::) ? lhs.args[1] : lhs
        _jax_lambda_check_entries!(ctx, target, outer_ex, shadowed, _jax_dotted_store(ex))
        (target isa Expr && target.head === :ref || _jax_dotted_store(ex)) && return nothing
        assigned = _jax_binder_names!(Set{Symbol}(), target)
        for s in sort!(collect(assigned))
            !(s in shadowed) && haskey(ctx.locals, s) &&
                _jax_error(_jax_writer(outer_ex), "` rebinds the outer local `",
                           s, "`, which has no JAX translation", _jax_where(ctx))
        end
        union!(shadowed, assigned)
        return nothing
    end
    if ex.head === :call && !isempty(ex.args) && _symbol_in(ex.args[1], _JAX_MUTATING_CALLS) && length(ex.args) >= 2
        target_arg = ex.args[1] === :filter! && length(ex.args) >= 3 ? ex.args[3] : ex.args[2]
        if target_arg isa Symbol && !(target_arg in shadowed) && haskey(ctx.locals, target_arg)
            _jax_error(_jax_writer(outer_ex), "` mutates the outer local `",
                       target_arg, "`, which has no JAX translation", _jax_where(ctx))
        end
    end
    if Meta.isexpr(outer_ex, (:do, :generator)) && ex.head === :call &&
            !isempty(ex.args) && !_symbol_in(ex.args[1], shadowed)
        # A direct call of a closure propagates helper writes to its
        # captures in _jax_call_positional. The parallel elements of a
        # map or generator have no slot for that changed array.
        for (k, a) in enumerate(filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end]))
            a isa Symbol && !(a in shadowed) && haskey(ctx.locals, a) &&
                _jax_is_array(ctx.locals[a].T) || continue
            f = _jax_call_callee(ctx, ex.args[1])
            f isa Function && _jax_may_write(f, k, _jax_written_arguments(ctx)) &&
                _jax_error(_jax_writer(outer_ex), "` calls `", f, "` which writes the captured array `",
                           a, "`. Pass a copy or return the changed array", _jax_where(ctx))
        end
    end
    _each(a -> _jax_lambda_check_writes!(ctx, a, outer_ex, shadowed), ex.args)
    nothing
end
# The entries a target writes, `a[i]`, also as one of several, `(a[i], t) = v`;
# `whole` for a dotted store, which writes a named array too.
function _jax_lambda_check_entries!(ctx::_JaxContext, target, outer_ex, shadowed, whole)
    target isa Expr && target.head === :(::) && (target = target.args[1])
    target isa Expr && target.head === :tuple && return _each(
        t -> _jax_lambda_check_entries!(ctx, t, outer_ex, shadowed, whole), _jax_target_parts(target))
    whole || target isa Expr && target.head === :ref || return nothing
    while target isa Expr && target.head === :ref
        for idx in target.args[2:end]
            _jax_lambda_check_writes!(ctx, idx, outer_ex, shadowed)
        end
        target = target.args[1]
    end
    target isa Symbol && !(target in shadowed) && haskey(ctx.locals, target) &&
        _jax_error(_jax_writer(outer_ex), "` mutates the outer local `",
                   target, "`, which has no JAX translation", _jax_where(ctx))
    nothing
end
function _jax_generator_spec_writes!(ctx::_JaxContext, sp, outer_ex, inner::Set{Symbol})
    if Meta.isexpr(sp, :filter)
        for sub in sp.args[2:end]
            _jax_generator_spec_writes!(ctx, sub, outer_ex, inner)
        end
        _jax_lambda_check_writes!(ctx, sp.args[1], outer_ex, inner)
    elseif Meta.isexpr(sp, :(=), 2)
        _jax_lambda_check_writes!(ctx, sp.args[2], outer_ex, inner)
        _jax_binder_names!(inner, sp.args[1])
    else
        _jax_lambda_check_writes!(ctx, sp, outer_ex, inner)
    end
end

function _jax_lambda_expr(ctx::_JaxContext, ex)
    names, param_types = _jax_lambda_params(ctx, ex.args[1], ex)
    body = ex.args[2]
    _jax_mentions_head(body, :return) &&
        _jax_error("the anonymous function `", ex, "` has a `return`, which has no JAX ",
                   "translation", _jax_where(ctx))
    # Check for outer-local rebinding/mutation against the defining scope, but
    # defer raising until the lambda is called so specialized callees like
    # `sort(...; by = ...)` can report their own projection requirement first.
    write_error = try
        _jax_lambda_check_writes!(ctx, body, ex, Set{Symbol}(names))
        nothing
    catch e
        e isa JAXEmissionError || rethrow()
        e.message
    end
    free = _jax_symbols_read!(Symbol[], body, Set{Symbol}(names))
    capture_names = Symbol[s for s in free if haskey(ctx.locals, s)]
    captures = _PyVal[ctx.locals[s] for s in capture_names]
    source_captures = if ctx.captures isa NamedTuple
        ks = Tuple(s for s in free if !haskey(ctx.locals, s) && haskey(ctx.captures, s))
        isempty(ks) ? nothing : NamedTuple{ks}(Tuple(getfield(ctx.captures, k) for k in ks))
    else
        nothing
    end
    static = ctx.host !== nothing || all(c -> c.static, captures)
    _PyVal("<lambda>", _JaxCallable(_JaxLambda(names, param_types, body, ctx.source_module,
                                               capture_names, captures, source_captures,
                                               write_error)), static)
end
_jax_expr(ctx::_JaxContext, ::Val{:->}, ex) = _jax_lambda_expr(ctx, ex)

function _translation_lambda(args)
    lifted = Emission.recorded_lambda(_jax_error, args)
    lifted === nothing && return nothing
    lambda, captures, mod = lifted
    Emission.written_generators(_jax_error, lambda, mod), captures, mod
end

function _jax_call_positional(ctx::_JaxContext, f::_JaxLambda, args::Vector{_PyVal})
    f.write_error === nothing || throw(JAXEmissionError(f.write_error))
    length(args) == length(f.params) ||
        _jax_error("an anonymous function of ", length(f.params), " arguments called with ",
                   length(args), _jax_where(ctx))
    for (p, T, a) in _zip(f.params, f.param_types, args)
        T === nothing && continue
        S = _jax_argument_type(a)
        T isa Type && S isa Type && S <: T ||
            _jax_error("argument `", p, "` of anonymous function requires `", T, "`; got `",
                       S, "`", _jax_where(ctx))
    end
    # On the host a captured vector that grows, before this or since the function was made, is a list.
    captures = ctx.host === nothing ? f.captures :
        _PyVal[_jax_translation_only(a) ? a : _host_read(ctx, a) for a in f.captures]
    ctx.host !== nothing && (_host_writes_captures(ctx, f) || _host_writes_arguments(ctx, f, args)) &&
        return _host_function_call(ctx, f, Symbol[f.params; f.capture_names], f.body, f.source_module,
                                   _PyVal[args; f.captures]; source_captures = f.source_captures)
    host_args = ctx.host === nothing ? args :
        _PyVal[_jax_translation_only(a) ? a : _host_read(ctx, a) for a in args]
    bound_args = _PyVal[_jax_translation_only(a) ? a : _jax_bind!(ctx, p, a)
                        for (p, a) in _zip(f.params, host_args)]
    locals = Dict{Symbol,_PyVal}()
    for (n, v) in _zip(f.capture_names, captures)
        locals[n] = v
    end
    for (p, a) in _zip(f.params, bound_args)
        locals[p] = a
    end
    saved = (ctx.locals, ctx.source_module, ctx.captures, ctx.host, ctx.unbound)
    ctx.unbound = Dict{Symbol,_JaxScope}()
    frame = ctx.host === nothing ?
        _JaxFrame(ctx.scope, f.params, false, f.body, locals) : nothing
    ctx.locals = locals
    ctx.source_module = f.source_module
    ctx.captures = f.source_captures
    if ctx.host !== nothing
        ctx.host = _host_inside!(
            _HostState(Set{String}(a.code for a in bound_args if !_jax_translation_only(a))), saved[4])
        _host_rebound_arguments!(ctx, f)
        # The caller may read what the function writes, in an argument as in a capture.
        names = [f.params; f.capture_names]
        _host_note_names!(ctx, f.body, names; live = names)
    end
    frame === nothing || push!(_jax_frames(), frame)
    stored = Pair{Symbol,_PyVal}[]
    value = try
        v = _jax_expr(ctx, f.body)
        frame === nothing || append!(stored, n => ctx.locals[n] for n in f.capture_names if n in frame.written)
        ctx.host === nothing || _jax_translation_only(v) ? v : _host_read(ctx, v)
    finally
        frame === nothing || pop!(_jax_frames())
        ctx.locals, ctx.source_module, ctx.captures, ctx.host, ctx.unbound = saved
    end
    # What a helper stored into a captured array is in the array of the caller.
    for (n, v) in stored
        haskey(ctx.locals, n) && ctx.locals[n].code == captures[findfirst(==(n), f.capture_names)].code ||
            _jax_error("a function that is given to another one writes into `", n, "`, a local of the first: ",
                       "give it the array as an argument", _jax_where(ctx))
        _jax_writeback!(ctx, "an anonymous function", n, n, v)
    end
    value
end

# A local called as a function: a function value (including an anonymous
# function or closure passed as an argument), or a type value.
function _jax_local_callable(ctx::_JaxContext, name::Symbol)
    v = ctx.locals[name]
    v.T isa _JaxCallable && return v.T.f
    v.T isa Type && v.T <: Function && Base.issingletontype(v.T) && return v.T.instance
    _jax_error("calling the local `", name, "` has no JAX translation", _jax_where(ctx))
end

_jax_is_indexing(f) = f === getindex || f === view || f === Base.maybeview

_jax_call(ctx::_JaxContext, f, args::Vector{_PyVal}) = _jax_any_call(ctx, f, args, Pair{Symbol,_PyVal}[])
# A call of an `f` that inference cannot know. An extension gives its function a
# method here (`quantile` with keywords), and a call that inference matched
# with that method would drop the compiled code of every caller.
_jax_any_call(ctx::_JaxContext, f, args::Vector{_PyVal}, kw) = _runtime_call(_jax_call, ctx, f, args, kw)

function _jax_call(ctx::_JaxContext, f, args::Vector{_PyVal}, kw)
    keys = _jax_scalar_keys(args, kw)
    if !isempty(keys)
        _jax_scalar_arithmetic(f, args) && return _jax_scalar_result(
            _jax_note_nonnegative!(ctx, f, args, _jax_call_unnoted(ctx, f, args, kw)), keys)
        args = _PyVal[_jax_static_scalar!(ctx, a) for a in args]
        kw = Pair{Symbol,_PyVal}[k => _jax_static_scalar!(ctx, v) for (k, v) in kw]
    end
    result = _jax_note_nonnegative!(ctx, f, args, _jax_call_unnoted(ctx, f, args, kw))
    f === ifelse && length(args) == 3 ? _jax_branch_constant(result, args[2], args[3]) : result
end
# A prepared integer scalar (`_JaxPreparedScalar`) stays traced through scalar
# arithmetic, and an integer result keeps its keys. Any other use (a range, a
# size, an index, a comparison, a branch, a helper's argument) needs it while
# tracing: `_jax_static_scalar!` records its keys, for the module emitted
# again with them as `StaticInt`s, and gives this emission a known copy.
const _JAX_SCALAR_ARITHMETIC = Base.IdSet{Any}(Any[+, -, *, /, \, ^, div, rem, mod, fld, cld,
    abs, abs2, sign, inv, min, max, muladd, fma, float, exp, log, sqrt, cbrt, log1p, expm1,
    log2, log10, exp2, Base.literal_pow, Base.add_sum, Base.mul_prod, identity, zero, one,
    _rw_float])
_jax_number_type(v::_PyVal) = v.T isa DataType && v.T <: Type && v.T.parameters[1] isa Type &&
    v.T.parameters[1] <: Number
# A stable rewrite of such arithmetic (`log(1 + n)`) is arithmetic too, and
# `_rw_float` reads only its operands' types. A
# declared type's check reads only the value's dtype and rank, which a traced
# value has while tracing too; `_input_check` runs a check whose calls are
# classified as they are made.
_jax_scalar_arithmetic(f, args::Vector{_PyVal}) = f in _JAX_SCALAR_ARITHMETIC ||
    f isa Type && f <: Number || f === convert && length(args) == 2 && _jax_number_type(args[1]) ||
    f isa _JaxElementwiseStableForm || _authored_check(f) || f === _input_check
function _jax_scalar_keys(args::Vector{_PyVal}, kw)
    keys = String[]
    for v in args
        v.origin isa _JaxPreparedScalar && union!(keys, v.origin.keys)
    end
    for (_, v) in kw
        v.origin isa _JaxPreparedScalar && union!(keys, v.origin.keys)
    end
    keys
end
_jax_scalar_result(v::_PyVal, keys) =
    !v.static && v.origin === nothing && v.T isa Type && v.T <: Integer ?
        _PyVal(v.code, v.T, false, v.extent, v.limit, v.padded, _JaxPreparedScalar(keys),
               v.field_extents) : v
function _jax_static_scalar!(ctx::_JaxContext, v::_PyVal)
    v.origin isa _JaxPreparedScalar || return v
    union!(ctx.mod.scalar_demands, v.origin.keys)
    _PyVal(v.code, v.T, true, v.extent, v.limit, v.padded, nothing, v.field_extents)
end
_jax_static_scalars!(ctx::_JaxContext, args::Vector{_PyVal}) =
    any(a -> a.origin isa _JaxPreparedScalar, args) ?
        _PyVal[_jax_static_scalar!(ctx, a) for a in args] : args
function _jax_call_unnoted(ctx::_JaxContext, f, args::Vector{_PyVal}, kw)
    _jax_check_label_order(ctx, f, args)
    # A generator passed as a value is a lazy Python iterator on the host.
    # NumPy's reductions require an array. A generator written directly in
    # the reduction goes through _jax_generator_reduce instead.
    f in (sum, prod, maximum, minimum) && any(a -> a.T === Base.Generator, args) &&
        _jax_error("reducing a generator passed as a value has no translation in `", f, "`",
                   _jax_where(ctx))
    if any(_jax_record_operand, args)
        result = _jax_record_call(ctx, f, args, kw)
        result === nothing || return result
    end
    if any(_jax_packed_matrix, args)
        result = _jax_packed_call(ctx, f, args, kw)
        result === nothing || return result
    end
    if any(_jax_qr_object, args)
        if isempty(kw) && f === Matrix && length(args) == 1 && only(args).T <: _JaxImplicitQ
            q = only(args)
            return _PyVal(q.code, Matrix{eltype(q.T)}, q.static)
        end
        if !(f in (getproperty, tuple, identity, typeof, isa))
            # A helper may itself project the factors. Library operations on the
            # packed representation would otherwise act on different values.
            if f isa Function && !(parentmodule(typeof(f)) in (Base, Core, LinearAlgebra))
                return isempty(kw) ? _jax_traceable_or_lowered(ctx, f, args) :
                       _jax_call_keywords(ctx, f, args, kw)
            end
            _jax_error("`", f, "` on an implicit QR factor; use `F.R` or `Matrix(F.Q)`",
                       _jax_where(ctx))
        end
    end
    if any(_jax_slots, args) && !(f in (isassigned, length, size, eachindex, axes, lastindex,
                                      identity, getindex, view, Base.maybeview))
        # Numerical-array mappings cannot consume the storage/bitmap pair.
        # Translate the Julia helper instead, so its individual reads retain
        # assignment checks, or report the unsupported operation at emission.
        isempty(kw) || _jax_error("keyword calls on a reference-element buffer", _jax_where(ctx))
        return _jax_traceable_or_lowered(ctx, f, args)
    end
    _jax_row_alias(f, args, _jax_call_keywords(ctx, f, args, kw))
end
function _jax_call_keywords(ctx::_JaxContext, f, args::Vector{_PyVal}, kw)
    if !isempty(kw)
        value = _jax_traceable_call(ctx, f, args, kw)
        value === nothing || return value
        _jax_error("keyword arguments to `", f, "` have no JAX translation", _jax_where(ctx))
    end
    _jax_call_positional(ctx, f, args)
end
# `sum(x; init)` and `prod(x; init)`: the reduction combined with `init`,
# which is also the value of an empty `x` (RKPPL's per-group counts).
# `dims = d` (with these, `maximum`, `minimum`, `any` and `all`) reduces axis `d`
# and keeps it, of length one, as Julia does.
const _JAX_AXIS_REDUCTIONS = Dict{Any,String}(sum => "sum", prod => "prod",
                                              maximum => "max", minimum => "min",
                                              any => "any", all => "all")
function _jax_call_keywords(ctx::_JaxContext,
                   f::Union{typeof(sum),typeof(prod),typeof(maximum),typeof(minimum),
                            typeof(any),typeof(all)},
                   args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, f, args)
    names = first.(kw)
    if names == [:dims]
        d = last(only(kw))
        # `sum(f, A; dims)` reduces `f.(A)`.
        length(args) == 2 && ctx.host === nothing && _jax_is_array(args[2].T) && isempty(args[2].extent) &&
            (args = [_jax_broadcast(ctx, _jax_function_of(args[1]), [args[2]])])
        length(args) == 1 ||
            _jax_error("`", f, "` with a function over `dims` of a `", last(args).T, "`", _jax_where(ctx))
        x = only(args)
        # A transposed vector reduces as the matrix of one row it is.
        _jax_adjoint_vector(x.T) && (x = _jax_row_matrix(x))
        _jax_is_array(x.T) && _jax_known(ctx, d) && d.T isa Type && d.T <: Integer &&
            (isempty(x.extent) || _jax_padded_dims_reducible(ctx, x, d)) ||
            _jax_error("`", f, "` over `dims` of a `", x.T, "`", _jax_where(ctx))
        isempty(x.extent) || return _jax_padded_dims_reduction(ctx, f, x, parse(Int, d.code))
        np = ctx.host === nothing ? "jnp." : "np."
        return _PyVal(np * _JAX_AXIS_REDUCTIONS[f] * "(" * x.code * ", axis=" *
                      _py_infix("-", [d.code, "1"]) * ", keepdims=True)", _jax_reduced_array_type(f, x.T))
    end
    f in (sum, prod) && names == [:init] ||
        _jax_error("keyword arguments ", join(names, ", "), " to `", f,
                   "` have no JAX translation", _jax_where(ctx))
    # A tuple folds from `init`, so an empty one gives `init` itself.
    length(args) in (1, 2) && _jax_fixed_tuple_type(args[end]) !== nothing &&
        return _jax_tuple_fold(ctx, f, length(args) == 2 ? _jax_function_of(args[1]) : nothing,
                               args[end], last(only(kw)))
    reduced = _jax_call_positional(ctx, f, _jax_entries_beside_init(ctx, args, last(only(kw))))
    _jax_call(ctx, f === sum ? (+) : (*), [last(only(kw)), reduced])
end
# Julia combines the entries with `init` one by one, so from a `Float64` it adds up `Float32`
# entries as `Float64`s: they are converted before the reduction, not its result after it.
function _jax_entries_beside_init(ctx::_JaxContext, args::Vector{_PyVal}, init::_PyVal)
    x = last(args)
    widen = _jax_float_type() === Float64 && init.T === Float64 && _jax_is_array(x.T) &&
            !_jax_ragged(x.T) && _jax_is_single(x)
    # With an initial value the mapping itself can be empty, just as in f.(x).
    widen || length(args) == 2 && ctx.host === nothing && _jax_unpadded_array(x) || return args
    if length(args) == 2
        mapped = _jax_broadcast(ctx, _jax_function_of(args[1]), [x])
        x = _PyVal(mapped.code, mapped.T, mapped.static, x.extent, "", _jax_padded_axes(x))
    end
    _PyVal[widen && _jax_is_single(x) ? _jax_broadcast(ctx, Float64, [x]) : x]
end
# A padded array reduces over `dims = d` when its padded axes are known, it is
# stored with its own axes (not an adjoint vector's one) and `d` is an integer
# literal, so the emitter knows whether `d` is a padded axis.
function _jax_padded_dims_reducible(ctx::_JaxContext, x::_PyVal, d::_PyVal)
    ctx.host === nothing && _jax_padded_axes(x) != 0 &&
        (_jax_rank(x.T) == 1 || !_jax_vector_like(x.T)) || return false
    k = tryparse(Int, d.code)
    k !== nothing && 1 <= k <= _jax_rank(x.T)
end
# `f(x; dims = k)` of a padded array. Along a padded axis the padding is
# replaced by `f`'s identity, so the reduction reads the valid entries only,
# and the result is no longer padded along `k`; along another axis it keeps
# its padding, which other reductions mask.
const _JAX_REDUCTION_IDENTITIES = Dict{Any,String}(sum => "0.0", prod => "1.0",
                                                   maximum => "-jnp.inf", minimum => "jnp.inf",
                                                   any => "False", all => "True")
function _jax_padded_dims_reduction(ctx::_JaxContext, f, x::_PyVal, k::Int)
    axes = _jax_padded_axes(x)
    bit = 1 << (k - 1)
    x = _jax_bind!(ctx, :padded, x)
    read = axes & bit == 0 ? x.code :
        "jnp.where(" * _jax_padded_mask(x, bit) * ", " * x.code * ", " *
        _jax_reduction_identity(f, x, _JAX_REDUCTION_IDENTITIES[f]) * ")"
    rest = axes & ~bit
    _PyVal("jnp." * _JAX_AXIS_REDUCTIONS[f] * "(" * read * ", axis=" * string(k - 1) *
           ", keepdims=True)", _jax_reduced_array_type(f, x.T), false, rest == 0 ? "" : x.extent, "", rest)
end

# `dropdims(x; dims = d)`: `x` without its axis `d`, of length one.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(dropdims), args::Vector{_PyVal}, kw)
    x = only(args)
    length(kw) == 1 && first(only(kw)) === :dims ||
        _jax_error("`dropdims` without one `dims` keyword", _jax_where(ctx))
    d = last(only(kw))
    if ctx.host === nothing && _jax_columns(x.T) && isempty(x.extent)
        E = eltype(x.T)
        parts = _vector(k -> _jax_call_keywords(ctx, dropdims, [_jax_column(x, k)], kw), _PyVal,
                        eachindex(_jax_column_types(E)))
        return _PyVal(_jax_tuple_code(parts), Array{E,ndims(x.T) - 1})
    end
    _jax_adjoint_vector(x.T) && (x = _jax_row_matrix(x))
    _jax_is_array(x.T) && isempty(x.extent) && !_jax_ragged(x.T) && _jax_known(ctx, d) &&
        d.T isa Type && d.T <: Integer ||
        _jax_error("`dropdims` over `dims` of a `", x.T, "`", _jax_where(ctx))
    np = ctx.host === nothing ? "jnp." : "np."
    _PyVal(np * "squeeze(" * x.code * ", axis=" * _py_infix("-", [d.code, "1"]) * ")",
           Array{eltype(x.T),ndims(x.T) - 1}, x.static)
end

# `cumsum(x; dims = d)`: the running sum along axis `d`, a static integer, as
# the axis reductions above take it.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(cumsum), args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, cumsum, args)
    first.(kw) == [:dims] || _jax_error("keyword arguments ", join(first.(kw), ", "),
        " to `cumsum` have no JAX translation", _jax_where(ctx))
    x, d = only(args), last(only(kw))
    _jax_is_array(x.T) && isempty(x.extent) && !_jax_ragged(x.T) && _jax_known(ctx, d) &&
        d.T isa Type && d.T <: Integer ||
        _jax_error("`cumsum` over `dims` of a `", x.T, "`", _jax_where(ctx))
    np = ctx.host === nothing ? "jnp." : "np."
    if _jax_adjoint_vector(x.T)
        # Julia keeps a transposed vector transposed: along its row
        # (`dims = 2`) the running sum of its entries, along any other axis,
        # of length one, the entries themselves.
        occursin(r"^[0-9]+$", d.code) ||
            _jax_error("`cumsum` of a transposed vector over a computed `dims`", _jax_where(ctx))
        x = _jax_summed_integers(ctx, x)
        d.code == "2" || return _PyVal(x.code, x.T, x.static)
        return _PyVal(np * "cumsum(" * x.code * ")", x.T)
    end
    x = _jax_summed_integers(ctx, x)
    _PyVal(np * "cumsum(" * x.code * ", axis=" * _py_infix("-", [d.code, "1"]) * ")",
           _jax_reduced_array_type(sum, x.T))
end

# `logsumexp(x; dims = d)` over a known axis `d` of an unpadded array, kept of
# length one as LogExpFunctions keeps it: a traced value takes the module's
# `_rk_logsumexp` along that axis, a host or static one SciPy's, as the
# positional call does (`_jax_function_call(::typeof(logsumexp))`).
function _jax_call_keywords(ctx::_JaxContext, f::typeof(LogExpFunctions.logsumexp),
                            args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, f, args)
    first.(kw) == [:dims] || _jax_error("keyword arguments ", join(first.(kw), ", "),
        " to `logsumexp` have no JAX translation", _jax_where(ctx))
    x, d = only(args), last(only(kw))
    _jax_is_array(x.T) && isempty(x.extent) && !_jax_ragged(x.T) && !_jax_adjoint_vector(x.T) &&
        _jax_known(ctx, d) && d.T isa Type && d.T <: Integer ||
        _jax_error("`logsumexp` over `dims` of a `", x.T, "`", _jax_where(ctx))
    axis = _py_infix("-", [d.code, "1"])
    !x.static && ctx.host === nothing && return _PyVal(_jax_helper!(ctx, "_rk_logsumexp",
        _JAX_PRELUDE["_rk_logsumexp"]) * "(" * x.code * ", " * axis * ")", x.T)
    _PyVal("jsp.logsumexp(" * x.code * ", axis=" * axis * ", keepdims=True)", x.T)
end

# `diff(x; dims = d)` along a literal axis `d`: a vector's differences
# (`_jax_function_call(::typeof(diff))`, which Base's `diff(x)` calls), or an
# unpadded array's along that axis.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(diff), args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, diff, args)
    first.(kw) == [:dims] || _jax_error("keyword arguments ", join(first.(kw), ", "),
        " to `diff` have no JAX translation", _jax_where(ctx))
    x, d = only(args), last(only(kw))
    _jax_known(ctx, d) && d.T isa Type && d.T <: Integer && occursin(r"^[0-9]+$", d.code) ||
        _jax_error("`diff` over a computed `dims`", _jax_where(ctx))
    _jax_adjoint_vector(x.T) && (x = _jax_row_matrix(x))
    _jax_rank(x.T) == 1 && d.code == "1" && return _jax_function_call(ctx, diff, [x])
    _jax_is_array(x.T) && isempty(x.extent) && !_jax_ragged(x.T) ||
        _jax_error("`diff` over `dims` of a `", x.T, "`", _jax_where(ctx))
    np = ctx.host === nothing ? "jnp." : "np."
    _PyVal(np * "diff(" * x.code * ", axis=" * _py_infix("-", [d.code, "1"]) * ")", x.T)
end

# `stack(rows; dims)` of a vector of equal-length vectors, held as the 2-D
# array of its rows: a matrix with those rows (`dims = 1`) or columns. On the
# host a plate of vectors is a list of arrays, which `np.stack` joins. Without
# `dims` the entries may be arrays of any rank, whose own axes come first.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(stack), args::Vector{_PyVal}, kw)
    x = only(args)
    T = x.T
    if T isa Type && T <: Array && ndims(T) > 1 && x.origin isa _JaxDenseRows && isempty(kw)
        # The arrays of a generator over several axes: their axes come first.
        x = _jax_bind!(ctx, :rows, x)
        _jax_call(ctx, _runtime_check, [_PyVal("0 not in " * x.code * ".shape[:" * string(ndims(T)) * "]", Bool, true),
            _PyVal(repr("stack: stacking an empty collection is not allowed"), ArgumentError)])
        return _jax_entries_first(x, ndims(T))
    end
    if ctx.host === nothing && isempty(kw) && T isa Type && T <: AbstractVector && eltype(T) <: Array{<:Number} && ndims(eltype(T)) > 1
        rows = _jax_dense_rows(ctx, x)
        rows === nothing || !isempty(rows.extent) ||
            return _jax_entries_first(first(_jax_uniform_rows(ctx, rows, "stack: the arrays differ in size",
                "stack: stacking an empty collection is not allowed"; vectors = false)), 1)
    end
    T isa Type && T <: AbstractVector && eltype(T) <: AbstractVector{<:Number} ||
        _jax_error("`stack` of a `", T, "`", _jax_where(ctx))
    dims = isempty(kw) ? "2" : (only(kw).first === :dims ? only(kw).second.code :
        _jax_error("the keyword `", only(kw).first, "` of `stack`", _jax_where(ctx)))
    dims in ("1", "2") || _jax_error("`stack` along dimension ", dims, _jax_where(ctx))
    ctx.host === nothing ||
        return _PyVal("np.stack(" * x.code * ", axis=" * (dims == "1" ? "0" : "1") * ")",
                      Matrix{eltype(eltype(T))}, x.static)
    rows, width = _jax_uniform_rows(ctx, x, "stack: the vectors differ in length",
                                    "stack: stacking an empty collection is not allowed")
    _jax_stacked_vectors(ctx, rows, dims == "1", width)
end

# The array of dense rows `x` over `n` leading axes, as Julia stacks them: the
# axes of an entry first.
function _jax_entries_first(x::_PyVal, n::Int)
    E = eltype(x.T)
    r = ndims(E)
    order = r == 1 ? ", -1, 0)" : ", " * join(("(" * join(axes, ", ") * ")" for axes in (n:n+r-1, 0:r-1)), ", ") * ")"
    _PyVal("jnp.moveaxis(" * x.code * order, Array{eltype(E),n+r})
end

# The group's count is the logical size of the new axis. A common vector
# length `width` shorter than the stored rows is the other axis: the matrix
# keeps both sizes in the packed layout (`_jax_pack_matrix`), whose storage
# the stored rows already bound. Their count is the static bound on the
# rows of a matrix-vector product.
function _jax_stacked_vectors(ctx::_JaxContext, rows::_PyVal, as_rows::Bool, width = nothing)
    count = _jax_entry_axis_extent(rows)
    code = as_rows ? rows.code : "jnp.transpose(" * rows.code * ")"
    E = eltype(eltype(rows.T))
    if width !== nothing
        n = isempty(count) ? _py_atom(rows.code) * ".shape[0]" : count
        packed = _jax_pack_matrix(ctx, _PyVal(code, Matrix{E}), (as_rows ? (n, width) : (width, n))...)
        bound = _py_atom(rows.code) * ".shape[" * (as_rows ? "0" : "1") * "]"
        return _PyVal(packed.code, Matrix{E}, false, packed.extent, bound, 3,
                      _JaxPackedMatrix(as_rows ? 1 : 2))
    end
    axis = as_rows ? 1 : 2
    _PyVal(code, Matrix{E}, false, count, "", isempty(count) ? 0 : axis)
end

# A vector of arrays of one size, stored one array per row along the leading
# axis. Only active rows count. The row length can be one scalar shared by an
# entire plate or a vector with one length per row. Returns the rows and,
# for vectors, their common length when it can be shorter than the stored
# width: inside a plate cell, or for a group of a nested input, the stored
# width is the longest vector of every cell or group, not of these rows.
# Elsewhere, and for matrices, every row must fill the stored width.
function _jax_uniform_rows(ctx::_JaxContext, x::_PyVal, message, empty_message;
                           vectors::Bool = true)
    rows = _jax_bind!(ctx, :rows, x)
    # Both stack and reduce(hcat, ...) require a nonempty collection.
    # A group's backing array can have rows even when the group has none.
    n = _jax_function_call(ctx, length, [rows])
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
        _PyVal(repr(empty_message), ArgumentError)])
    _jax_entry_lengths(rows) || return rows, nothing
    lengths = _jax_row_lengths(rows)
    # Rows that fill their storage in every cell already share its width.
    _jax_flat_positions(ctx, lengths) == _JAX_FULL_ROWS && return rows, nothing
    shared = _jax_group_rows(rows) || any(pr -> _is_authored_plate_op(last(pr).op), ctx.mod.path)
    if !(vectors && shared)
        full = _py_atom(lengths) * " == " * rows.code * ".shape[1]"
        if _jax_group_rows(rows)
            full = "jnp.logical_or(jnp.arange(" * rows.code * ".shape[0]) >= " * n.code * ", " * full * ")"
        end
        _jax_call(ctx, _runtime_check,
                  [_PyVal("jnp.all(" * full * ")", Bool),
                   _PyVal(repr(message * " (each must fill the padded width, the longest length)"),
                          DimensionMismatch)])
        return rows, nothing
    end
    stored = _py_atom(rows.code) * ".shape[0]"
    each = _jax_bind!(ctx, :row_lengths,
                      _PyVal("jnp.broadcast_to(" * lengths * ", (" * stored * ",))", Vector{Int}))
    active = _jax_bind!(ctx, :active_rows, _PyVal("jnp.arange(" * stored * ") < " * n.code, Vector{Bool}))
    width = _jax_bind!(ctx, :width, _PyVal("jnp.max(jnp.where(" * active.code * ", " * each.code *
                                           ", 0), initial=0)", Int))
    _jax_call(ctx, _runtime_check,
              [_PyVal("jnp.all(jnp.logical_or(jnp.logical_not(" * active.code * "), " * each.code *
                      " == " * width.code * "))", Bool),
               _PyVal(repr(message), DimensionMismatch)])
    rows, width.code
end
# `reduce(hcat, columns)`: the columns side by side, as Julia's
# `reduce(hcat, ::AbstractVector{<:AbstractVecOrMat})` builds them; a vector of
# matrices gives each matrix's columns in turn. Under JAX a vector of vectors
# is stored one vector per row, so the matrix is its transpose, and a vector
# of `r×c` matrices, stored `(n, r, c)`, is `(r, n*c)`. On the host, NumPy's
# `column_stack` does the same for a list of arrays or a stored array.
function _jax_reduce_hcat(ctx::_JaxContext, x::_PyVal)
    T = x.T
    C = T isa Type && T <: AbstractVector ? eltype(T) : nothing
    C isa Type && (C <: AbstractVector || C <: AbstractMatrix) && eltype(C) <: Number ||
        _jax_error("`reduce(hcat, x)` of a `", T, "` (a vector of numeric vectors or ",
                   "matrices translates; of numbers, `permutedims(x)` is the row)", _jax_where(ctx))
    E = eltype(C)
    ctx.host === nothing ||
        return _PyVal("np.column_stack([np.asarray(c) for c in " * x.code * "])", Matrix{E}, true)
    v, width = _jax_uniform_rows(ctx, x, "reduce(hcat, columns): the columns differ in length",
                                 "reduce(hcat, columns): reducing over an empty collection is not allowed";
                                 vectors = C <: AbstractVector)
    C <: AbstractVector && return _jax_stacked_vectors(ctx, v, false, width)
    count = _jax_entry_axis_extent(v)
    width = isempty(count) ? "" : _py_atom(count) * " * " * v.code * ".shape[2]"
    _PyVal("jnp.reshape(jnp.transpose(" * v.code * ", (1, 0, 2)), (" * v.code * ".shape[1], " *
           v.code * ".shape[0] * " * v.code * ".shape[2]))", Matrix{E}, false, width, "",
           isempty(width) ? 0 : 2)
end

_jax_call_positional(ctx::_JaxContext, f, args::Vector{_PyVal}) =
    _jax_error("the function `", f, "` (", typeof(f), ") has no JAX translation",
               _jax_where(ctx), ". Give it one with a `ReactiveKernelsJAX.translate_positional` ",
               "method, or author it as a kernel")

# A result is static when its operands are. Under `jax.jit` a `jax.numpy` call
# is staged even on constants, so its value would be traced and could not
# decide a Python conditional: on static operands the call is computed with
# NumPy instead, as host code is (a guard `isfinite(jitter) || throw(...)` of
# a literal `jitter`). A call with no NumPy spelling stays staged.
function _jax_result(f, args::Vector{_PyVal}, code::AbstractString)
    value = _jax_typed_result(_jax_return_type(f, Any[a.T isa Type ? a.T : Any for a in args]), args, code)
    choices = Any[_jax_authored_type_alternatives(a) for a in args]
    any(c -> length(c) > 1, choices) || return value
    value.T isa Type && value.T <: Union{Number,AbstractArray} || return value
    # Keep only source type information needed by a later authored contract.
    # The product enumerates structural Julia types, never values or lengths.
    types = _unique(_jax_return_type(f, Any[ts...]) for ts in Iterators.product(choices...))
    length(types) > 1 || return value
    # `_jax_typed_result` has no origin. Do not replace an array alias or an
    # integer bound's existing origin to add this declaration provenance.
    origin = (; authored_type_alternatives = Tuple(types), previous = nothing,
               authored_direct_branch = false)
    _PyVal(value.code, value.T, value.static, value.extent, value.limit,
           value.padded, origin, value.field_extents)
end
# The same, of a result whose Julia type `T` the caller knows (a call with
# keywords, whose positional types do not determine it).
function _jax_typed_result(@nospecialize(T), args::Vector{_PyVal}, code::AbstractString)
    # A host `Set` is its `isequal` keys, in no order Julia's follows.
    any(a -> a.T isa Type && a.T <: AbstractSet, args) &&
        _jax_error("a `Set` read as a collection of values has no translation (Julia ",
                   "iterates a set in its hash order); `in`, `push!`, `append!`, `delete!`, ",
                   "`length` and `isempty` read one")
    static = !isempty(args) && all(a -> a.static, args)
    if static && _jax_stages(code, args)
        host = _host_static_text(code)
        host === nothing ? (static = false) : (code = _host_float_value(host, T))
    end
    _PyVal(code, T, static, _jax_is_array(T) ? _jax_extent(args) : "")
end
# NumPy computes a static float as float64, a strongly typed value that turns
# the JAX arithmetic it meets float64: in a float32 module it is rounded to
# the module's float type (`np.float32(np.log(2 * np.pi))`).
function _host_float_value(code::AbstractString, @nospecialize(T))
    E = _jax_eltype(T)
    E isa Type && E <: AbstractFloat || return code
    dtype = _host_dtype(E)
    dtype == "np.float64" && return code
    T === E ? dtype * "(" * code * ")" : "np.asarray(" * code * ", dtype=" * dtype * ")"
end
function _jax_stages(code::AbstractString, args::Vector{_PyVal})
    # Ignore complete operands, whose static status is already known (a
    # shape can contain a staged array expression). Substring removal would
    # erase `n` from `jnp.isfinite(n)` too and hide the staging operation.
    # Match longer operands first, outside identifiers and string literals.
    operation = replace(code, _PY_STRING => "\"\"")
    operands = sort!(unique!([replace(a.code, _PY_STRING => "\"\"") for a in args]);
                     by = ncodeunits, rev = true)
    for operand in operands
        isempty(operand) && continue
        pattern = Regex("(?<![.\\w])\\Q" * replace(operand, "\\E" => "\\E\\\\E\\Q") * "\\E(?!\\w)")
        operation = replace(operation, pattern => " ")
    end
    occursin(r"\b(?:jnp|jsp|jax)\.(?!(?:pi|e|inf|nan)\b)", operation)
end
_jax_args(args) = join((a.code for a in args), ", ")

# Elementwise numeric functions, as their `jax.numpy` counterparts. Each is
# applied to scalars directly and to arrays elementwise when broadcast.
const _JAX_ELEMENTWISE = Dict{Any,String}(
    exp => "jnp.exp", log => "jnp.log", log1p => "jnp.log1p", expm1 => "jnp.expm1",
    sqrt => "jnp.sqrt", abs => "jnp.abs", abs2 => "jnp.square",
    sin => "jnp.sin", cos => "jnp.cos", tan => "jnp.tan", tanh => "jnp.tanh",
    sinh => "jnp.sinh", cosh => "jnp.cosh", asin => "jnp.arcsin", acos => "jnp.arccos",
    atan => "jnp.arctan", asinh => "jnp.arcsinh", acosh => "jnp.arccosh", atanh => "jnp.arctanh",
    exp2 => "jnp.exp2", log2 => "jnp.log2", log10 => "jnp.log10", cbrt => "jnp.cbrt",
    sign => "jnp.sign", floor => "jnp.floor", ceil => "jnp.ceil", round => "jnp.round",
    isnan => "jnp.isnan", isinf => "jnp.isinf", isfinite => "jnp.isfinite",
    signbit => "jnp.signbit",
    min => "jnp.minimum", max => "jnp.maximum",
    rem => "jnp.fmod", mod => "jnp.mod",
    ifelse => "jnp.where", (!) => "jnp.logical_not",
    # Both `logaddexp`s, RK's tie-exact one (mixture and log-sum-exp folds,
    # the hidden-Markov forward pass) included: see `_rk_logaddexp` below.
    LogExpFunctions.logaddexp => "_rk_logaddexp",
    _tie_exact_logaddexp => "_rk_logaddexp",
    LogExpFunctions.logistic => "jax.nn.sigmoid",
    LogExpFunctions.logit => "jsp.logit",
    LogExpFunctions.log1pexp => "_rk_softplus",
    LogExpFunctions.xlogy => "jsp.xlogy",
    LogExpFunctions.xlog1py => "jsp.xlog1py",
    LogExpFunctions.log1mexp => "_rk_log1mexp",
    LogExpFunctions.loglogistic => "jax.nn.log_sigmoid",
    LogExpFunctions.log1mlogistic => "_rk_log1mlogistic",
    _native_exp => "jnp.exp", _native_scalar_exp => "jnp.exp",
    sinpi => "_rk_sinpi", cospi => "_rk_cospi",
)
# LogExpFunctions functions that only some of its supported versions define.
for (name, py) in ((:log1msq, "_rk_log1msq"), (:logcosh, "_rk_logcosh"),
                   (:log2mexp, "_rk_log2mexp"), (:cexpexp, "_rk_cexpexp"),
                   (:loglogistic, "jax.nn.log_sigmoid"),
                   (:log1mlogistic, "_rk_log1mlogistic"))
    isdefined(LogExpFunctions, name) &&
        (_JAX_ELEMENTWISE[getglobal(LogExpFunctions, name)] = py)
end
# Two-argument `atan` is `arctan2`; the table keys one name per function, so
# its arity selects the name. Two-argument `hypot` is `jnp.hypot` (Base's own
# promotes mixed arguments through a tuple, which has no translation).
const _JAX_BINARY_NAMES = Dict{Any,String}(atan => "jnp.arctan2", hypot => "jnp.hypot")

# How many arguments the translation of `f` takes.
_jax_elementwise_arguments(f) = !haskey(_JAX_ELEMENTWISE, f) ? typemax(Int) : f === ifelse ? 3 :
    haskey(_JAX_BINARY_NAMES, f) || f in (min, max, rem, mod, LogExpFunctions.logaddexp, _tie_exact_logaddexp,
                                          LogExpFunctions.xlogy, LogExpFunctions.xlog1py) ? 2 : 1

# Small helpers the emitted module defines when it uses them: stable forms of
# LogExpFunctions functions whose `jax.numpy` spelling is not one call.
const _JAX_PRELUDE = Dict{String,String}(
    "_rk_softplus" => """
def _rk_softplus(x):
    return jax.nn.softplus(x)
""",
    "_rk_log1mlogistic" => """
def _rk_log1mlogistic(x):
    # log(1 - logistic(x)) (LogExpFunctions.log1mlogistic).
    return -jax.nn.softplus(x)
""",
    # `_tie_exact_logaddexp` (src/codegen.jl) as JAX selections, so ordinary
    # `jax.grad` gives its derivatives: (1/2, 1/2) at a finite tie, and at an
    # infinite tie, whose value is `x`, (1, 0). `jnp.logaddexp` has the
    # same values, but its derivative at a tie of two `-inf`s (a hidden-Markov
    # state that no move reaches) is NaN, and reverse mode multiplies even a
    # zero cotangent by it, so one such term made every gradient entry NaN
    # (snag jax-grad-of-the-3dac142a). Both arms see finite operands at a
    # tie, so the unselected one never makes a NaN.
    "_rk_logaddexp" => """
def _rk_logaddexp(x, y):
    # log(exp(x) + exp(y)), as ReactiveKernels' tie-exact logaddexp.
    tie = jnp.isinf(x) & (x == y)
    first = x >= y
    high = jnp.where(tie, 0.0, jnp.where(first, x, y))
    low = jnp.where(tie, 0.0, jnp.where(first, y, x))
    return jnp.where(tie, x, high + jnp.log1p(jnp.exp(low - high)))
""",
    # The value of `LogExpFunctions.logsumexp`. One maximum stays outside the
    # log, and that occurrence leaves the remaining mass, so a finite tie
    # shares the softmax derivative. The first +Inf supplies its derivative,
    # while all -Inf and NaN return constants: every entry -inf (a hand-written
    # forward pass over a state no move reaches) gives the derivative 0, as
    # native Enzyme's of `logsumexp` is, where `jsp.logsumexp`'s is NaN.
    # `counts` (`_plate_repeated_logsumexp`) holds each entry's multiplicity.
    # Over an `axis`, each lane keeps its own first maximum outside the log,
    # and the axis is kept, of length one, as `logsumexp(x; dims)` keeps it.
    "_rk_logsumexp" => """
def _rk_logsumexp(x, axis=None, counts=None):
    if axis is not None:
        x = jnp.asarray(x)
        axis = axis % x.ndim
        if x.shape[axis] == 0:
            return jnp.full(x.shape[:axis] + (1,) + x.shape[axis + 1:], -jnp.inf, dtype=x.dtype)
        first = jnp.expand_dims(jnp.argmax(x, axis=axis), axis)
        top = jnp.take_along_axis(x, first, axis=axis)
        finite = jnp.isfinite(top)
        shift = jnp.where(finite, top, 0.0)
        lane = jnp.arange(x.shape[axis]).reshape((-1,) + (1,) * (x.ndim - axis - 1))
        rest = finite & (lane != first)
        tail = jnp.sum(jnp.exp(jnp.where(rest, x - shift, -jnp.inf)), axis=axis, keepdims=True)
        edge = jnp.where(top > 0, top, jnp.where(top < 0, -jnp.inf, jnp.nan))
        return jnp.where(finite, shift + jnp.log1p(tail), edge)
    flat = jnp.ravel(x, order="F")
    if flat.size == 0:
        return jnp.asarray(-jnp.inf, dtype=flat.dtype)
    first = jnp.argmax(flat)
    top = flat[first]
    finite = jnp.isfinite(top)
    shift = jnp.where(finite, top, 0.0)
    rest = finite & (jnp.arange(flat.size) != first)
    mass = jnp.exp(jnp.where(rest, flat - shift, -jnp.inf))
    if counts is None:
        tail = jnp.sum(mass)
    else:
        copies = jnp.ravel(counts, order="F")
        tail = (copies[first] - 1) + jnp.sum(copies * mass)
    edge = jnp.where(top > 0, top, jnp.where(top < 0, -jnp.inf, jnp.nan))
    return jnp.where(finite, shift + jnp.log1p(tail), edge)
""",
    "_rk_log1mexp" => """
def _rk_log1mexp(x):
    # log(1 - exp(x)) for x <= 0 (LogExpFunctions.log1mexp).
    small = x < -0.6931471805599453
    safe_small = jnp.where(small, x, -1.0)
    safe_large = jnp.where(small, -1.0, x)
    return jnp.where(small, jnp.log1p(-jnp.exp(safe_small)),
                     jnp.log(-jnp.expm1(safe_large)))
""",
    "_rk_log1msq" => """
def _rk_log1msq(x):
    # log(1 - x^2) (LogExpFunctions.log1msq).
    return jnp.log1p(-jnp.square(x))
""",
    "_rk_sinpi" => """
def _rk_sinpi(x):
    # sin(pi * x) (Base.sinpi), its argument reduced to [-1, 1] first, so a
    # large x (a day count) keeps full precision.
    return jnp.sin(jnp.pi * (x - 2.0 * jnp.round(x / 2.0)))
""",
    "_rk_cospi" => """
def _rk_cospi(x):
    # cos(pi * x) (Base.cospi), its argument reduced to [-1, 1] first.
    return jnp.cos(jnp.pi * (x - 2.0 * jnp.round(x / 2.0)))
""",
    "_rk_logcosh" => """
def _rk_logcosh(x):
    # log(cosh(x)) (LogExpFunctions.logcosh).
    a = jnp.abs(x)
    return a + jnp.log1p(jnp.exp(-2.0 * a)) - jnp.log(2.0)
""",
    "_rk_cexpexp" => """
def _rk_cexpexp(x):
    # 1 - exp(-exp(x)) (LogExpFunctions.cexpexp).
    return -jnp.expm1(-jnp.exp(x))
""",
    "_rk_log1mlogistic" => """
def _rk_log1mlogistic(x):
    # log(1 - logistic(x)) (LogExpFunctions.log1mlogistic).
    return jax.nn.log_sigmoid(-x)
""",
    "_rk_log2mexp" => """
def _rk_log2mexp(x):
    # log(2 - exp(x)) (LogExpFunctions.log2mexp).
    return jnp.log1p(-jnp.expm1(x))
""",
)

# `fma(x, y, z)` rounds `x * y + z` once. JAX has no fused multiply-add, and
# XLA contracts `x * y + z` only sometimes (on CPU under `jax.jit`, never
# eagerly), so a floating-point `fma` calls a module helper that rounds once
# however it runs (snag jax-scalar-fma-h-ad6e34c6). Each text is the helper's
# JAX form with `BARRIER(` for `jax.lax.optimization_barrier(`, which keeps
# XLA from fusing a rounded product into a later sum, and `STOP(` for
# `jax.lax.stop_gradient(`; the host twin in plain NumPy needs neither.
# The rounded value carries no derivative. The helper subtracts a term that is
# exactly +0 and has the derivatives of `x * y + z`, so ordinary `jax.grad`
# differentiates `fma` as Julia does, (y, x, 1), with no derivative rule.
# Non-finite operands give IEEE `fma`'s value: `z` for finite `x` and `y`,
# otherwise `x * y + z`.
const _JAX_FMA_TAIL = """
    value = jnp.where(ok, value, jnp.where(finite, z, x * y + z))
    xs = jnp.where(ok, x, 0.0)
    ys = jnp.where(ok, y, 0.0)
    zs = jnp.where(ok, z, 0.0)
    return value - (((STOP(xs) - xs) * ys + STOP(xs) * (STOP(ys) - ys)) + (STOP(zs) - zs))
"""
const _JAX_FMA = Dict{DataType,Tuple{String,String}}(
    Float64 => ("_rk_fma", """
def _rk_fma(x, y, z):
    # x * y + z rounded once (Base.fma of Float64). The product of the
    # mantissas, scaled to [0.5, 1) so no partial term under- or overflows, is
    # exact (Dekker), z is added exactly, and the remaining tail is rounded to
    # odd before the one rounding to nearest (Boldo and Melquiond, IEEE Trans.
    # Comput. 57(4), 2008).
    x = jnp.asarray(x, dtype=jnp.float64)
    y = jnp.asarray(y, dtype=jnp.float64)
    z = jnp.asarray(z, dtype=jnp.float64)
    finite = jnp.isfinite(x) & jnp.isfinite(y)
    ok = finite & jnp.isfinite(z)
    a = jnp.where(ok, STOP(x), 1.0)
    b = jnp.where(ok, STOP(y), 1.0)
    c = jnp.where(ok, STOP(z), 1.0)
    ma, ea = jnp.frexp(a)
    mb, eb = jnp.frexp(b)
    mc, ec = jnp.frexp(c)
    k = ea + eb
    d = ec - k
    near = jnp.abs(d) <= 110
    # Far below the product, z only decides a tie: any small value of its sign does.
    cs = jnp.where(near, jnp.ldexp(c, jnp.where(near, -k, 0)), jnp.copysign(2.0 ** -200, c))
    split = 1.5 * 2.0 ** 26
    ah = BARRIER(ma + split) - split
    al = ma - ah
    bh = BARRIER(mb + split) - split
    bl = mb - bh
    ph = BARRIER(ma * mb)
    pl = ((ah * bh - ph) + ah * bl + al * bh) + al * bl
    th = cs + ph
    tb = th - cs
    tl = (cs - (th - tb)) + (ph - tb)
    s = tl + pl
    sb = s - tl
    se = (tl - (s - sb)) + (pl - sb)
    even = jnp.fmod(jnp.ldexp(jnp.frexp(s)[0], 53), 2.0) == 0
    v = jnp.where((se != 0) & even, jnp.nextafter(s, jnp.copysign(jnp.inf, se)), s)
    r = th + v
    # A subnormal result rounds again when scaled back. Where r lies on a
    # midpoint of that coarser grid, the exact residual's sign decides.
    rb = r - th
    re = (th - (r - rb)) + (v - rb)
    rest = jnp.where(re != 0, jnp.sign(re), jnp.where(v == s, jnp.sign(se), -jnp.sign(se)))
    tiny = jnp.frexp(r)[1] + k <= -1022
    t = jnp.ldexp(r, jnp.where(tiny, k + 1075, 0))
    tie = tiny & (rest != 0) & (t == jnp.floor(t)) & (jnp.fmod(t, 2.0) != 0)
    r = jnp.where(tie, jnp.nextafter(r, jnp.copysign(jnp.inf, rest)), r)
    value = jnp.where(d > 110, c, jnp.ldexp(r, k))
    value = jnp.where(mc == 0, a * b, value)
    value = jnp.where((ma == 0) | (mb == 0), a * b + c, value)
""" * _JAX_FMA_TAIL),
    Float32 => ("_rk_fma32", """
def _rk_fma32(x, y, z):
    # x * y + z rounded once (Base.fma of Float32): the float64 product is
    # exact, and the float64 sum rounded to odd rounds to float32 correctly.
    x = jnp.asarray(x, dtype=jnp.float32)
    y = jnp.asarray(y, dtype=jnp.float32)
    z = jnp.asarray(z, dtype=jnp.float32)
    finite = jnp.isfinite(x) & jnp.isfinite(y)
    ok = finite & jnp.isfinite(z)
    a = jnp.asarray(STOP(x), dtype=jnp.float64)
    b = jnp.asarray(STOP(y), dtype=jnp.float64)
    c = jnp.asarray(STOP(z), dtype=jnp.float64)
    p = a * b
    s = p + c
    sb = s - p
    se = (p - (s - sb)) + (c - sb)
    even = jnp.fmod(jnp.ldexp(jnp.frexp(s)[0], 53), 2.0) == 0
    odd = jnp.isfinite(s) & (se != 0) & even
    value = jnp.asarray(jnp.where(odd, jnp.nextafter(s, jnp.copysign(jnp.inf, se)), s),
                        dtype=jnp.float32)
""" * _JAX_FMA_TAIL),
)

# The `fma` helper for `T` values: its NumPy twin on static operands or in
# host preparation, so a static value stays static, otherwise its JAX form.
function _jax_fma_helper!(ctx::_JaxContext, ::Type{T}, static::Bool) where {T}
    name, text = _JAX_FMA[T]
    (static || ctx.host !== nothing) &&
        return _host_helper!(ctx, name, replace(text, "BARRIER(" => "(", "STOP(" => "("))
    _jax_helper!(ctx, name, replace(text, "BARRIER(" => "jax.lax.optimization_barrier(",
                                    "STOP(" => "jax.lax.stop_gradient("))
end

function _jax_use_prelude!(ctx::_JaxContext, name::AbstractString)
    haskey(_JAX_PRELUDE, name) || return
    _jax_helper!(ctx, name, _JAX_PRELUDE[name])
end

# Define the module-level helper `name` (Python source `text`) once.
function _jax_helper!(ctx::_JaxContext, name::AbstractString, text::AbstractString)
    ctx.host === nothing || return _host_helper!(ctx, name, text)
    _jax_module_helper!(ctx.mod, name, text)
end
function _jax_module_helper!(mod, name::AbstractString, text::AbstractString)
    key = (:helper, name)
    haskey(mod.helper_names, key) && return name
    mod.helper_names[key] = name
    push!(mod.used, name)
    push!(mod.helpers, rstrip(text))
    name
end

"""
    _jax_elementwise(f) -> Union{Nothing,String,Pair{String,String}}

The `jax.numpy` expression of the scalar function `f`, applied elementwise to
arrays when broadcast (`"jnp.exp"`), or `name => source` for a module-level helper `name`
that `source` defines, or `nothing`. A package adds a translation for its own
scalar function with a method of this function.
An ordinary array call uses `_jax_function_call`: `exp(A)` and `exp.(A)`
have different Julia semantics. See the JAX source guide's package translation
contract for the whole-call hook, result metadata and host preparation.
"""
function _jax_elementwise(f)
    name = get(_JAX_ELEMENTWISE, f, nothing)
    name === nothing && return nothing
    haskey(_JAX_PRELUDE, name) ? name => _JAX_PRELUDE[name] : name
end

"""
    _jax_elementwise_call(ctx, f, args) -> Union{Nothing,_PyVal}

The translation of the scalar function `f` called on `args` when it depends
on the arguments themselves, not only on `f` (a literal order selecting a
`jax.scipy.special` function), or `nothing`. It is applied to scalars and, in
a broadcast, elementwise to arrays, so its code must act elementwise. A
package adds one for its own function with a method of this function.
"""
_jax_elementwise_call(ctx::_JaxContext, f, args::Vector{_PyVal}) = nothing
_jax_elementwise_call(ctx::_JaxContext, ::typeof(!), args::Vector{_PyVal}) =
    length(args) == 1 && _jax_known_truth(args[1]) ? _jax_literal(args[1].code == "False") : nothing

# The value of Python arithmetic on numeric literals and `pi` (`2 / jnp.pi`),
# computed as Python does in float64, or `nothing` for any other code or a
# value that is not finite.
function _jax_constant_real(code::AbstractString)
    value = _jax_constant_real(Meta.parse(code; raise = false))
    value === nothing || isfinite(value) ? value : nothing
end
_jax_constant_real(x::Real) = x isa Bool ? nothing : Float64(x)
function _jax_constant_real(ex)
    (ex == :(jnp.pi) || ex == :(np.pi)) && return Float64(π)
    ex isa Expr && ex.head === :call || return nothing
    op, terms = ex.args[1], Any[_jax_constant_real(a) for a in ex.args[2:end]]
    any(isnothing, terms) && return nothing
    (op == :(jnp.float64) || op == :(np.float64)) && length(terms) == 1 && return only(terms)
    op === :- && length(terms) == 1 && return -(only(terms)::Float64)
    length(terms) == 2 && op in (:+, :-, :*, :/) || return nothing
    a, b = terms[1]::Float64, terms[2]::Float64
    op === :+ ? a + b : op === :- ? a - b : op === :* ? a * b : a / b
end
# Results known not to be negative (or NaN) wherever they are defined, by
# their Python code and the scopes that computed them, so that a square root
# of one emits no domain check: even literal powers, `abs2` and `abs` of
# floating-point values, `exp` and `sqrt`, sums, products and `max` of such
# results or nonnegative literals (`ks' .^ 2 .+ s .^ 2`), and their quotients
# by a positive literal. A
# floating-point base keeps a square from overflowing to a negative integer,
# as `k^2` of a large `Int` does in Julia too. A name is bound once in a scope
# and the scopes nested in it, and never reused there, so equal code in a
# scope within the recording one is the same value.
#
# Such a result can also rest on traced scalars that a data guard bounds:
# `1.0 * s` under `s > 0`, as a law reads its `Float64` scale (`scale = 1.0 *
# s_2` in the arm of `jax.lax.cond(s_2 > 0, ...)`). A guard bounds only the
# code it guards, so that result is not a fact of its scope: it records the
# operands its sign rests on (`:nonnegative_if`), a name bound to it records
# the value it names, and a check reading either tests them where it runs
# (`_jax_nonnegative`): by the guards in force there, or by what they rest on.
function _jax_note_nonnegative!(ctx::_JaxContext, f, args::Vector{_PyVal}, v)
    v isa _PyVal && ctx.host === nothing && !v.static && !_jax_translation_only(v) &&
        _jax_record_nonnegative!(ctx, v.code, _jax_nonnegative_result(ctx, f, args))
    v
end
# An operand a sign rests on: its code, and whether a guard can bound it.
const _JaxSignNeed = Tuple{String,Bool}
function _jax_record_nonnegative!(ctx::_JaxContext, code::AbstractString, needs)
    needs === nothing && return nothing
    isempty(needs) && return _jax_record_fact!(ctx, :nonnegative, code)
    push!(get!(() -> Tuple{_JaxScope,Vector{_JaxSignNeed}}[], ctx.mod.helper_names,
               (:nonnegative_if, String(code))), (ctx.scope, needs))
    nothing
end
# A fresh alias keeps the value's sign, row shape and selected source.
function _jax_bound_alias!(ctx::_JaxContext, name::AbstractString, v::_PyVal)
    ctx.host === nothing || return nothing
    _jax_record_nonnegative!(ctx, name, _jax_nonnegative_needs(ctx, v))
    _jax_has_fact(ctx, :single_row, v.code) && _jax_record_fact!(ctx, :single_row, name)
    source = _jax_selected_source(ctx, v.code)
    source === nothing || _jax_record_selected_source!(ctx, name, source)
    _jax_record_integer_offset!(ctx, name, v)
    if _jax_is_diagonal(v)
        vector = _jax_recorded_diagonal(ctx, v.code)
        vector === nothing || _jax_record_diagonal!(ctx, name, vector)
    end
    _jax_shadow_alias!(ctx, name, v)
    nothing
end
_jax_record_fact!(ctx::_JaxContext, fact::Symbol, code::AbstractString) =
    push!(get!(() -> _JaxScope[], ctx.mod.helper_names, (fact, String(code))), ctx.scope)
function _jax_has_fact(ctx::_JaxContext, fact::Symbol, code::AbstractString)
    scopes = get(ctx.mod.helper_names, (fact, code), nothing)
    scopes !== nothing && _any_of(s -> _jax_scope_within(ctx.scope, s), scopes)
end
# Whether `x` is not negative where the code being emitted runs: by value, or
# because the data guards in force here bound it or what it rests on.
function _jax_nonnegative(ctx::_JaxContext, x::_PyVal)
    needs = _jax_nonnegative_needs(ctx, x)
    needs !== nothing && all(need -> _jax_need_holds(ctx, need, Set{String}()), needs)
end
# A traced scalar, which a data guard can bound (`x > 0`).
_jax_guardable(ctx::_JaxContext, x::_PyVal) =
    ctx.host === nothing && !x.static && !_jax_is_array(x.T)
# What `x` not being negative rests on: no operand when it is known by value,
# `x` itself when a guard or what it was computed from may bound it, and
# `nothing` when nothing can.
function _jax_nonnegative_needs(ctx::_JaxContext, x::_PyVal)
    c = x.static ? _jax_constant_real(x.code) : nothing
    c === nothing || return c < 0 ? nothing : _JaxSignNeed[]
    _jax_has_fact(ctx, :nonnegative, x.code) && return _JaxSignNeed[]
    guardable = _jax_guardable(ctx, x)
    guardable || haskey(ctx.mod.helper_names, (:nonnegative_if, x.code)) ?
        [(String(x.code), guardable)] : nothing
end
# A name is bound once in a scope and its nested ones, so an operand recorded
# in a scope the code being emitted is within is the value it read; `seen`
# stops a value that reads as its own operand.
function _jax_need_holds(ctx::_JaxContext, (code, guardable)::_JaxSignNeed, seen::Set{String})
    code in seen && return false
    _jax_has_fact(ctx, :nonnegative, code) && return true
    guardable && _jax_guarded_nonnegative(ctx, code) && return true
    push!(seen, code)
    held = _any_of(get(ctx.mod.helper_names, (:nonnegative_if, code), ())) do (scope, needs)
        _jax_scope_within(ctx.scope, scope) && _all_of(n -> _jax_need_holds(ctx, n, seen), needs)
    end
    delete!(seen, code)
    held
end
# The operands every one of `needs` rests on, or `nothing` if one is not known.
function _jax_all_needs(needs)
    operands = _JaxSignNeed[]
    for n in needs
        n === nothing && return nothing
        union!(operands, n)
    end
    operands
end
function _jax_nonnegative_result(ctx::_JaxContext, f, args::Vector{_PyVal})
    floating(a) = (E = _jax_eltype(a.T); E isa Type && E <: AbstractFloat)
    even(n) = n isa Integer && !(n isa Bool) && n >= 0 && iseven(n)
    exponent(a) = a.T isa DataType && a.T <: Val ? only(a.T.parameters) : nothing
    known(b::Bool) = b ? _JaxSignNeed[] : nothing
    if f isa _JaxStableForm
        f.helper === Base.literal_pow && length(f.fixed) == 3 && f.fixed[3] isa Val || return nothing
        return known(length(args) == 1 && even(only(typeof(f.fixed[3]).parameters)) && floating(only(args)))
    end
    f === Base.literal_pow && length(args) == 3 && return known(even(exponent(args[3])) && floating(args[2]))
    f in (abs, abs2) && length(args) == 1 && return known(floating(only(args)))
    if f in (exp, exp2, exp10, sqrt) && length(args) == 1
        E = _jax_eltype(only(args).T)
        return known(E isa Type && E <: Real)
    end
    f === (*) && length(args) == 2 && args[1].code == args[2].code && floating(args[1]) && return _JaxSignNeed[]
    # Integer terms are literals: a sum or product of results cannot overflow.
    term(a) = floating(a) || a.static ? _jax_nonnegative_needs(ctx, a) : nothing
    f in (+, *) && length(args) >= 2 && return _jax_all_needs(term(a) for a in args)
    # A zero may be `-0.0` (`sqrt(-0.0)`), and dividing by it gives `-Inf`.
    positive(a) = a.static && (c = _jax_constant_real(a.code); c !== nothing && c > 0)
    f === (/) && length(args) == 2 && return positive(args[2]) ? term(args[1]) : nothing
    if f === max && length(args) >= 2
        # One operand that is not negative suffices: a known one, else the first
        # a guard may bound.
        needs = filter(!isnothing, [_jax_nonnegative_needs(ctx, a) for a in args])
        return isempty(needs) ? nothing : argmin(length, needs)
    end
    nothing
end
const _JaxRealDomainFunction = Union{typeof(sqrt),typeof(log),typeof(log2),typeof(log10),
    typeof(log1p),typeof(asin),typeof(acos),typeof(atanh),typeof(acosh)}
function _jax_real_domain(ctx::_JaxContext, f, x::_PyVal)
    # Test for a violation so that NaN propagates as it does in Julia.
    # Padded broadcast storage contains no authored scalar invocations.
    api = x.static || ctx.host !== nothing ? "np" : "jnp"
    bounded = f in (asin, acos, atanh)
    lower = bounded || f === log1p ? -1 : f === acosh ? 1 : 0
    a = _py_atom(x.code)
    invalid = bounded ? "(($a < -1) | ($a > 1))" : "$a < $lower"
    valid = "$api.logical_not($invalid)"
    mask = _jax_padded_mask(x)
    mask === nothing || (valid = api * ".where(" * replace(mask, "jnp." => api * ".") * ", " * valid * ", True)")
    # A constant operand (`sqrt(2.0)`, `sqrt(2 / π)`) is decided while
    # emitting, so no raise is emitted where none can happen: a shared helper
    # cannot mask one, and its callers under a data branch refuse its checks.
    literal = x.static && mask === nothing ? _jax_constant_real(x.code) : nothing
    # So is an operand a condition it runs under bounds (`sqrt(x)` where
    # `x > 0`, `sqrt(-x)` where `x < 0`, `log(scale)` of `scale = 1.0 * s`
    # where `s > 0`): a check would never fail.
    proven = lower <= 0 && !bounded && ctx.host === nothing && !x.static && _jax_nonnegative(ctx, x)
    if !proven && (literal === nothing || literal < lower || bounded && literal > 1)
        mark = length(ctx.scope.lines)
        reason = bounded ? "outside [-1, 1]" : lower == 0 ? "of a negative real value" : "below $lower"
        _jax_call(ctx, _runtime_check, [_PyVal(literal === nothing ? api * ".all(" * valid * ")" : "False",
                                               Bool, x.static),
            _PyVal(repr("DomainError: $f $reason"), DomainError)])
        lower == 0 && literal === nothing && !x.static &&
            _jax_unless_cell_verdict!(ctx, mark, () -> _jax_nonnegative_proof(ctx, x))
    end
    code = _JAX_ELEMENTWISE[f] * "(" * x.code * ")"
    # A broadcast hands its whole operand. Julia's result type then comes
    # from the scalar method, even for matrices with their own log and sqrt.
    _jax_is_array(x.T) || return _jax_result(f, [x], code)
    _jax_typed_result(Array{_jax_return_type(f, Any[eltype(x.T)]),ndims(x.T)}, [x], code)
end
function _jax_elementwise_call(ctx::_JaxContext, f::_JaxRealDomainFunction, args::Vector{_PyVal})
    length(args) == 1 || return nothing
    x = only(args)
    x.T isa Type && x.T <: Real || return nothing
    _jax_real_domain(ctx, f, x)
end

function _jax_elementwise_call(ctx::_JaxContext, ::typeof(copysign), args::Vector{_PyVal})
    length(args) == 2 || return nothing
    x, y = args
    _jax_eltype(x.T) <: AbstractFloat && _jax_eltype(y.T) <: Real || return nothing
    _jax_result(copysign, args, "jnp.asarray(jnp.copysign(" * _jax_args(args) *
                "), dtype=" * _jax_dtype(_jax_eltype(x.T)) * ")")
end

for (predicate, comparison) in ((isodd, (!=)), (iseven, (==)))
    @eval function _jax_elementwise_call(ctx::_JaxContext, ::typeof($predicate),
                                         args::Vector{_PyVal})
        length(args) == 1 || return nothing
        x = only(args)
        T = _jax_eltype(x.T)
        T isa Type && T <: Integer || return nothing
        remainder = _jax_call(ctx, mod, [x, _jax_literal(2)])
        _jax_call(ctx, $comparison, [remainder, _jax_literal(0)])
    end
end

# `x * y + z` as the source spelling translates. Julia's `muladd` may or may
# not fuse, so this is its translation, and XLA may fuse it in turn; integer
# `fma` is this too.
_jax_mul_add(ctx::_JaxContext, args::Vector{_PyVal}) =
    _jax_call(ctx, +, [_jax_call(ctx, *, args[1:2]), args[3]])
_jax_real_operands(args::Vector{_PyVal}) =
    length(args) == 3 && all(a -> a.T isa Type && a.T <: Real, args)
_jax_elementwise_call(ctx::_JaxContext, ::typeof(muladd), args::Vector{_PyVal}) =
    _jax_real_operands(args) ? _jax_mul_add(ctx, args) : nothing

# Julia's `fma` of real numbers promotes them; integer `fma` is `x * y + z`.
function _jax_elementwise_call(ctx::_JaxContext, ::typeof(fma), args::Vector{_PyVal})
    _jax_real_operands(args) || return nothing
    T = promote_type((a.T for a in args)...)
    T <: Integer && return _jax_mul_add(ctx, args)
    # A float32 module's default float is float32, so its `fma` rounds once
    # to float32 (`_rk_fma32`, which turns on 64-bit mode for its float64
    # product: `_jax_needs_x64`).
    T <: AbstractFloat && T !== Float32 && _jax_float_type() === Float32 && (T = Float32)
    haskey(_JAX_FMA, T) ||
        _jax_error("`fma` of `", T, "` values has no JAX translation (`Float64`, `Float32` ",
                   "and integer `fma` do)", _jax_where(ctx))
    name = _jax_fma_helper!(ctx, T, all(a -> a.static, args))
    _jax_result(fma, args, name * "(" * _jax_args(args) * ")")
end

# Julia's integer shifts `x << n`, `x >> n` and `x >>> n`, as `_cpp_shift`
# translates them for C++: a count at or beyond the width of `x` shifts every
# bit out (`<<` and `>>>` give 0, `>>` the sign, which is 0 for an unsigned
# integer), and a negative count shifts the other way. `>>>` shifts in zeros
# whatever the sign. Operands known while tracing (a literal, a size) are
# shifted as Python integers, so the value stays static and can size an array
# (`zeros((1 << depth) - 1)`); others elementwise in JAX (NumPy in host
# preparation), so a broadcast `x .<< n` translates too.
const _JAX_SHIFT_TYPES = (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)
const _JAX_SHIFT_STATIC = raw"""
def _rk_shift_int(x, n, kind, bits, signed):
    # Julia's `x << n`, `x >> n` or `x >>> n` (`kind`) of integers known while
    # tracing, `x` of `bits` bits: Python integers, so the value stays static.
    x, n = int(x), int(n)
    if n < 0:
        kind, n = (">>" if kind == "<<" else "<<"), -n
    if kind == ">>" and signed:
        return x >> n
    mask = (1 << bits) - 1
    if n >= bits:
        r = 0
    elif kind == "<<":
        r = (x << n) & mask
    else:
        r = (x & mask) >> n
    return r - (1 << bits) if signed and r >> (bits - 1) else r
"""
const _JAX_SHIFT = raw"""
def _rk_shift(x, n, kind, dtype):
    # Julia's `x << n`, `x >> n` or `x >>> n` (`kind`) of integers, `x` of
    # dtype `dtype`, elementwise. Every count is clipped below the width
    # before it is shifted by, so no shift is out of range.
    x = jnp.asarray(x, dtype=dtype)
    n = jnp.asarray(n)
    bits = jnp.iinfo(x.dtype).bits
    if jnp.issubdtype(n.dtype, jnp.signedinteger):
        negative = n < 0
        # |n|, less one where n is negative: `~n` is `-n - 1`, which never overflows.
        m = jnp.where(negative, ~n, n)
        out = jnp.where(negative, m >= bits - 1, m >= bits)
        k = jnp.minimum(m, bits) + negative
    else:
        negative = jnp.zeros(jnp.shape(n), dtype=bool)
        out = n >= bits
        k = jnp.minimum(n, bits)
    k = jnp.where(out, 0, k).astype(x.dtype)
    left = ~negative if kind == "<<" else negative
    shifted_left = jnp.where(out, 0, jnp.left_shift(x, k))
    if kind != ">>>" and jnp.issubdtype(x.dtype, jnp.signedinteger):
        shifted_right = jnp.right_shift(x, jnp.where(out, bits - 1, k))
    else:
        # Unsigned bits shift in zeros.
        u = jnp.dtype("uint%d" % bits)
        shifted_right = jnp.where(out, 0, jnp.right_shift(x.astype(u), k.astype(u)).astype(x.dtype))
    return jnp.where(left, shifted_left, shifted_right)
"""
function _jax_shift(ctx::_JaxContext, f, args::Vector{_PyVal})
    length(args) == 2 || return nothing
    x, n = args
    X = x.T
    X in _JAX_SHIFT_TYPES && n.T in _JAX_SHIFT_TYPES || return nothing
    kind = repr(string(f))
    if x.static && n.static
        name = _jax_helper!(ctx, "_rk_shift_int", _JAX_SHIFT_STATIC)
        return _jax_result(f, args, name * "(" * x.code * ", " * n.code * ", " * kind * ", " *
            string(8 * (sizeof(X)::Int)) * ", " * (X <: Signed ? "True" : "False") * ")")
    end
    name = _jax_helper!(ctx, "_rk_shift", _JAX_SHIFT)
    dtype = ctx.host === nothing ? _jax_dtype(X) : _host_dtype(X)
    _jax_result(f, args, name * "(" * x.code * ", " * n.code * ", " * kind * ", " * dtype * ")")
end
for f in (<<, >>, >>>)
    @eval _jax_elementwise_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
        _jax_shift(ctx, $f, args)
end

# Julia's `count_ones`, `count_zeros`, `trailing_ones` and `trailing_zeros` of
# an integer, as `_cpp_bit_count` translates them for C++. An operand known
# while tracing keeps the count static.
const _BIT_COUNTS = Emission.BIT_COUNTS
const _JAX_BIT_COUNT_STATIC = raw"""
def _rk_bit_count_int(x, kind, bits):
    # `kind` of an integer of `bits` bits known while tracing.
    mask = (1 << bits) - 1
    x = int(x) & mask
    if kind in ("count_zeros", "trailing_zeros"):
        x = ~x & mask
    if kind in ("trailing_ones", "trailing_zeros"):
        x = x & ~(x + 1)
    return bin(x).count("1")
"""
const _JAX_BIT_COUNT = raw"""
def _rk_bit_count(x, kind, dtype, count_dtype):
    # `kind` of integers of dtype `dtype`, elementwise. The bits are counted
    # as unsigned ones: `bitwise_count` takes a signed integer's absolute value.
    x = jnp.asarray(x, dtype=dtype)
    u = x.astype(jnp.dtype("uint%d" % jnp.iinfo(x.dtype).bits))
    if kind in ("count_zeros", "trailing_zeros"):
        u = ~u
    if kind in ("trailing_ones", "trailing_zeros"):
        u = u & ~(u + 1)
    return jnp.bitwise_count(u).astype(count_dtype)
"""
function _jax_bit_count(ctx::_JaxContext, f, args::Vector{_PyVal})
    length(args) == 1 && only(args).T in _JAX_SHIFT_TYPES || return nothing
    x = only(args)
    kind = repr(string(nameof(f)))
    if x.static
        name = _jax_helper!(ctx, "_rk_bit_count_int", _JAX_BIT_COUNT_STATIC)
        return _jax_result(f, args, name * "(" * x.code * ", " * kind * ", " * string(8 * (sizeof(x.T)::Int)) * ")")
    end
    name = _jax_helper!(ctx, "_rk_bit_count", _JAX_BIT_COUNT)
    dtype = ctx.host === nothing ? _jax_dtype : _host_dtype
    _jax_result(f, args, name * "(" * x.code * ", " * kind * ", " * dtype(x.T) * ", " * dtype(Int) * ")")
end
for f in _BIT_COUNTS
    @eval _jax_elementwise_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal}) =
        _jax_bit_count(ctx, $f, args)
end

function _jax_elementwise_name(ctx::_JaxContext, f, args::Vector{_PyVal})
    length(args) == 2 && haskey(_JAX_BINARY_NAMES, f) && return _JAX_BINARY_NAMES[f]
    translation = _runtime_call(_jax_elementwise, f)
    translation === nothing && return nothing
    translation isa Pair || return _field(String, translation)
    name, text = _field(Pair{String,String}, translation)
    # On static operands the helper's NumPy twin keeps the value static, as
    # `_jax_result` does for a `jax.numpy` call.
    !isempty(args) && all(a -> a.static, args) && _host_static_text(text) !== nothing &&
        return _host_helper!(ctx, name, text)
    _jax_helper!(ctx, name, text)
end

# Arithmetic operators keep Python's infix forms.
const _JAX_INFIX = Dict{Any,String}((+) => "+", (-) => "-", (/) => "/", (<) => "<", (>) => ">",
    (<=) => "<=", (>=) => ">=", (==) => "==", (!=) => "!=", (&) => "&", (|) => "|",
    xor => "^")

# A comparison of integer literals (a rank, `size(v, 2) == 1` of a vector)
# is known while emitting, so a conditional on it takes its arm alone.
const _JAX_COMPARISONS = ((==), (!=), (<), (<=), (>), (>=))
_jax_int_literal(v::_PyVal) = occursin(r"^-?[0-9]+$", v.code)
# Base's array `+` and `-` call `promote_shape`: common dimensions must
# agree, and only missing trailing dimensions may be singleton. In
# particular, a length-one vector does not expand as it does in broadcast.
function _jax_array_arithmetic(ctx::_JaxContext, f, args::Vector{_PyVal})
    hasmethod(f, Tuple{(a.T for a in args)...}) ||
        return _jax_traceable_or_lowered(ctx, f, args)
    rank = maximum(_jax_rank(a.T) for a in args)
    for dim in 1:rank
        sizes = _vector(_PyVal, args) do a
            if _jax_adjoint_vector(a.T) && isempty(a.extent)
                dim == 1 ? _jax_literal(1) : _PyVal(_py_atom(a.code) * ".shape[0]", Int, true)
            else
                _jax_function_call(ctx, size, [a, _jax_literal(dim)])
            end
        end
        first_size = first(sizes)
        for next_size in sizes[2:end]
            first_size.code == next_size.code && continue
            mark = length(ctx.scope.lines)
            _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [first_size, next_size]),
                _PyVal(repr("array arithmetic: dimensions must match"), DimensionMismatch)])
            _jax_unless_cell_verdict!(ctx, mark, () -> _jax_equal_sizes_proof(ctx, first_size, next_size))
        end
    end
    if rank == 0 || all(a -> _jax_adjoint_vector(a.T), args)
        common = _jax_common_extent(ctx, args; equal_sizes = true)
        return _jax_elementwise_result(f, common, _py_infix(_JAX_INFIX[f], _jax_operand_codes(common)))
    end
    # Adjoint vectors are stored with their sole non-singleton axis. Give
    # broadcasting their logical matrix rank before aligning trailing axes.
    v = _jax_broadcast(ctx, f, _jax_row_matrices(args); equal_sizes = true)
    # Inference gives `Any` for the sum of two vectors of arrays.
    ctx.host !== nothing && _jax_ragged(v.T) && return v
    T = _jax_return_type(f, Any[a.T for a in args])
    _PyVal(v.code, T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end
# Check only the applications Julia would make. Under broadcast a scalar
# argument can be paired with an empty or padded array.
function _jax_binary_domain!(ctx, api, valid, message, error, broadcast)
    if broadcast !== nothing
        T, extent, axes = broadcast
        mask = _jax_padded_mask(_PyVal(valid, T, false, extent, "", axes))
        mask === nothing || (valid = "$api.where($mask, $valid, True)")
    end
    _jax_call(ctx, _runtime_check, [
        _PyVal("$api.all($valid)", Bool, api == "np"), _PyVal(repr(message), error)])
end

# A *runtime* negative integer exponent on an integer base is a domain
# error except for the units. A literal exponent goes through literal_pow
# instead (2^-2 == 0.25). For the units only the parity matters.
function _jax_power_code(ctx, x, p; broadcast = nothing)
    X, P = _jax_eltype(x.T), _jax_eltype(p.T)
    if _jax_mixed_integers((x, p)) && !_jax_int_literal(p) && !(ctx.host === nothing && p.static)
        return _jax_mixed_power_code(ctx, x, p; broadcast)
    end
    api = ctx.host !== nothing || x.static && p.static ? "np" : "jnp"
    base, exponent = _py_atom(x.code), _py_atom(p.code)
    if X isa Type && X <: Integer && P isa Type && P <: Signed && !_jax_nonnegative(ctx, p)
        unit = X <: Signed ? "(($base == 1) | ($base == -1))" : "($base == 1)"
        valid = "(($exponent >= 0) | $unit)"
        _jax_binary_domain!(ctx, api, valid, "DomainError: cannot raise an integer to a negative power",
                            DomainError, broadcast)
        return "$api.power($base, $api.where($exponent < 0, $exponent % 2, $exponent))"
    elseif X isa Type && X <: Real && P isa Type && P <: AbstractFloat && !_jax_nonnegative(ctx, x)
        # Julia rejects a finite, nonintegral real exponent on a negative
        # base. NaN propagates and infinite exponents have limiting values.
        literal = p.static ? _jax_constant_real(p.code) : nothing
        if literal === nothing || !isinteger(literal)
            fractional = "($api.isfinite($exponent) & ($api.trunc($exponent) != $exponent))"
            valid = "$api.logical_not(($base < 0) & $fractional)"
            _jax_binary_domain!(ctx, api, valid, "DomainError: negative base with a fractional power",
                                DomainError, broadcast)
        end
    end
    _py_infix("**", [x.code, p.code])
end

# `x ^ p` of integers of two types is a power in the type of `x`, which may
# wrap. JAX would take the type of `p` for a literal `x` (`2^n`), and a float
# beside a `UInt64`. The power in 64 bits has the bits of the narrower one.
function _jax_mixed_power_code(ctx, x, p; broadcast)
    X, P = _jax_eltype(x.T), _jax_eltype(p.T)
    W = UInt64 in (X, P) ? UInt64 : Int64
    api = ctx.host === nothing ? "jnp" : "np"
    if P <: Signed && !_jax_nonnegative(ctx, p)
        base, exponent = _py_atom(x.code), _py_atom(p.code)
        unit = X <: Signed ? "(($base == 1) | ($base == -1))" : "($base == 1)"
        _jax_binary_domain!(ctx, api, "(($exponent >= 0) | $unit)",
                            "DomainError: cannot raise an integer to a negative power", DomainError, broadcast)
        p = _PyVal("$api.where($exponent < 0, $exponent % 2, $exponent)", p.T, p.static)
    end
    power = "$api.power(" * _jax_args(_PyVal[_jax_as_integer(ctx, x, W), _jax_as_integer(ctx, p, W)]) * ")"
    _jax_as_integer(ctx, _PyVal(power, W), X).code
end

function _jax_integer_divisor!(ctx, f, x, y; broadcast = nothing)
    X, Y = _jax_eltype(x.T), _jax_eltype(y.T)
    X isa Type && X <: Integer && Y isa Type && Y <: Integer || return
    b = y.static ? _jax_constant_real(y.code) : nothing
    overflow = f === div && X === Y && X <: Signed && isbitstype(X)
    b !== nothing && b != 0 && !(overflow && b == -1) && return
    api = ctx.host !== nothing || x.static && y.static ? "np" : "jnp"
    u, v = _py_atom(x.code), _py_atom(y.code)
    valid = "($v != 0)"
    if overflow
        # `typemin(X) ÷ -1`, in the integers `div` divides.
        dividend = api == "np" ? u : _jax_limited_integer(ctx, x, X)
        lowest = api == "np" ? string(typemin(X)) : _jax_integer_limit(X, :min)
        valid = "($valid & (($dividend != $lowest) | ($v != -1)))"
    elseif broadcast !== nothing && _jax_is_array(x.T)
        valid = "$api.broadcast_arrays($u, $valid)[1]"
    end
    _jax_binary_domain!(ctx, api, valid, "DivideError: integer division error", DivideError, broadcast)
end
# An operand `*` multiplies as a number (`2x`, `c * A`). Any other operand (an
# object a package's `*` method gives a meaning) takes that method's
# translation. On the host an optional number (`findfirst`'s result) is a
# Python `None` or number, and `None * 2` raises where Julia's `nothing * 2`
# does; a function keeps it as its (present, value) pair instead.
_jax_multiplied_as_number(ctx::_JaxContext, a::_PyVal) = a.T isa Type &&
    (a.T <: Number || a.T <: AbstractArray{<:Number} ||
     ctx.host !== nothing && _jax_optional_payload(a.T) !== nothing)
function _jax_scalar_or_elementwise(ctx::_JaxContext, f, args::Vector{_PyVal})
    if any(a -> _jax_eltype(a.T) === Char, args)
        # A character's storage is not its numeric value. Mixed comparison
        # and arithmetic follow Julia's methods, not integer operators.
        all(a -> _jax_eltype(a.T) === Char, args) && f in _JAX_COMPARISONS || return nothing
    end
    any(c -> c === f, _JAX_COMPARISONS) && length(args) == 2 && all(_jax_int_literal, args) &&
        return _jax_literal(f(parse(Int, args[1].code), parse(Int, args[2].code)))
    args = _jax_constants_beside_single(f, args)
    if f === log && length(args) == 2
        # `log(b, x)` is `log(x) / log(b)`, which NumPy would write into `x`. Julia promotes both numbers first.
        E = _jax_eltype(_jax_return_type(f, Any[a.T isa Type ? a.T : Any for a in args]))
        logs = _vector(_PyVal, reverse(args)) do a
            S = _jax_eltype(a.T)
            # A `Float32` literal is a Python number, which NumPy takes for a `Float64`.
            literal = E !== Float64 && !_jax_is_array(a.T) && _jax_constant_real(a.code) !== nothing
            E isa Type && E <: AbstractFloat && S isa Type && S <: Union{AbstractFloat,Integer} && (S !== E || literal) &&
                (a = _jax_as_float(ctx, a, E))
            _jax_scalar_or_elementwise(ctx, log, _PyVal[a])
        end
        return _jax_scalar_or_elementwise(ctx, /, logs)
    end
    # `n * 300 * x` of a `UInt8` n is `(n * 300) * x`: each step has a type of its own.
    length(args) > 2 && _jax_mixed_integers(args) && f in _JAX_PROMOTING_OPERATIONS &&
        return _jax_folded_operation(ctx, f, args)
    args = _jax_float_operands(ctx, f, args)
    args = _jax_bool_operands(f, args)
    if _jax_mixed_integers(args)
        v = _jax_integer_comparison(ctx, f, args)
        v === nothing || return v
        args = _jax_integer_operands(ctx, f, args)
    end
    any(a -> !a.static, args) && (args = _vector(a -> _jax_float_static(ctx, a), _PyVal, args))
    args = _jax_double_beside_single(ctx, f, _jax_literal_operands(ctx, f, args))
    f in ((-), (/)) && _host_scales_rows(ctx, args) && return _jax_broadcast(ctx, f, args)
    if haskey(_JAX_INFIX, f)
        op = _JAX_INFIX[f]
        length(args) == 1 && f === (-) &&
            return _jax_elementwise_result(f, args, _py_negate(args[1].code))
        if length(args) == 1 && f === (+)
            ctx.host !== nothing && args[1].T isa Type && args[1].T !== Union{} && args[1].T <: Array || return args[1]
            # Of an `Array` it is a new one, which a store may go into. Of a view, whose type here is
            # that of an array, it is the view, and no store after it would reach the array.
            args[1].code in ctx.host.viewed && _jax_error("`+` of a view is the view itself in Julia, which has no host ",
                "translation: leave out the `+`, or take a `copy`", _jax_where(ctx))
            return _PyVal(_py_atom(args[1].code) * ".copy()", args[1].T, true)
        end
        length(args) >= 2 || return nothing
        f in ((+), (-)) && all(a -> _jax_is_array(a.T), args) &&
            return _jax_array_arithmetic(ctx, f, args)
        # A literal zero divisor would make Python raise before JAX sees
        # Julia's floating division. Keep Inf, -Inf and NaN in the result.
        if f === (/) && length(args) == 2 && args[2].static &&
           _jax_constant_real(args[2].code) == 0
            return _jax_elementwise_result(f, args, "jnp.divide(" * _jax_args(args) * ")")
        end
        return _jax_elementwise_result(f, args, _py_infix(op, _jax_operand_codes(args)))
    end
    if f === (*) && any(a -> a.T isa Type && a.T <: AbstractString, args)
        return _PyVal(_py_infix("+", _jax_operand_codes(args)), String,
                      all(a -> a.static, args))
    end
    if f === (*) && count(a -> _jax_is_array(a.T), args) <= 1 &&
       all(a -> _jax_multiplied_as_number(ctx, a), args)
        return _jax_elementwise_result(f, args, _jax_product_code(ctx, args))
    end
    if f === (^) && length(args) == 2 && !_jax_is_array(args[1].T)
        return _jax_result(f, args, _jax_power_code(ctx, args...))
    end
    f in (rem, mod) && length(args) == 2 && return _jax_result(f, args, _jax_remainder_code(ctx, f, args...))
    # `max(a, b, c)` is `max(max(a, b), c)`. NumPy would write into another argument
    # (`numpy.maximum(a, b, out)`).
    f in (min, max) && length(args) > 2 &&
        return foldl((a, b) -> _jax_scalar_or_elementwise(ctx, f, _PyVal[a, b]), args)
    v = _jax_elementwise_call(ctx, f, args)
    v === nothing || return v
    length(args) > _jax_elementwise_arguments(f) && return nothing
    name = _jax_elementwise_name(ctx, f, args)
    name === nothing && return nothing
    _jax_result(f, args, name * "(" * _jax_args(args) * ")")
end

# The number or array `a` with elements of the float type `E`.
function _jax_as_float(ctx::_JaxContext, a::_PyVal, E)
    T = a.T <: AbstractArray ? Array{E,ndims(a.T)} : E
    host = ctx.host !== nothing || a.static
    code = (host ? "np" : "jnp") * ".asarray(" * a.code * ", dtype=" * (host ? _host_dtype(E) : _jax_dtype(E)) * ")"
    _PyVal(host && !(a.T <: AbstractArray) ? code * "[()]" : code, T, a.static, a.extent, a.limit, a.padded, nothing)
end

# A float that a float32 module computes from traced integers or `Bool`s
# alone (`log(k)`, `i / j`, `0.5 * k`, `(x > 0) / 2`) would be JAX's default
# float, float64 under 64-bit mode: they are cast to the module's float
# first, as Julia's promotion makes them `Float64`, the module's float type.
# A float operand beside them (`x ^ n`) keeps them integers, and `ifelse`
# keeps its condition (`_jax_literal_operands` types its values). So does a
# function of integers as such, a random draw's key and counter
# (`_jax_reads_integers`).
#
# JAX and NumPy give the float of an integer of 32 bits or fewer fewer digits
# than Julia's `Float64` too (`log(n)` of an `Int32` n in JAX, of a `UInt8` in
# NumPy), and JAX divides two such integers as `Float32`s.
_jax_reads_integers(f) = f === ifelse
function _jax_float_operands(ctx::_JaxContext, f, args::Vector{_PyVal})
    _jax_reads_integers(f) && return args
    integer(a) = (E = _jax_eltype(a.T); E isa Type && E <: Integer)
    if _jax_float_type() === Float64
        narrow(a) = _jax_narrow_integer(_jax_eltype(a.T)) && !_jax_int_literal(a)
        any(narrow, args) && all(integer, args) || return args
        T = _jax_return_type(f, Any[_jax_eltype(a.T) for a in args])
        T === Float64 || return args
        return _vector(a -> narrow(a) ? _jax_as_float(ctx, a, Float64) : a, _PyVal, args)
    end
    ctx.host === nothing || return args
    any(a -> !a.static && integer(a), args) || return args
    all(a -> a.static || integer(a), args) || return args
    T = _jax_return_type(f, Any[a.T isa Type ? a.T : Any for a in args])
    E = _jax_eltype(T)
    E isa Type && E <: AbstractFloat || return args
    _vector(_PyVal, args) do a
        (a.static || !integer(a)) && return a
        F = a.T <: AbstractArray ? Array{Float64,ndims(a.T)} : Float64
        _PyVal("jnp.asarray(" * a.code * ", dtype=" * _jax_dtype(Float64) * ")", F, false,
               a.extent, a.limit, a.padded, nothing)
    end
end

# Julia's `+` and `-` of a `Bool` convert it to `Int` (`true + true == 2`,
# `-true == -1`, `+(true) === 1`), while JAX's `+` of two bools is a logical
# or and its `-` of a bool is refused. Where Julia's sum or difference is an
# integer, each `Bool` operand is cast to that integer first. A `Bool` result
# (`b * c`) or a float one (`b + 1.5`, which JAX promotes as Julia does)
# keeps its operands.
function _jax_bool_operands(f, args::Vector{_PyVal})
    f === (+) || f === (-) || return args
    boolean(a) = _jax_eltype(a.T) === Bool
    any(boolean, args) || return args
    E = _jax_eltype(_jax_return_type(f, Any[a.T isa Type ? a.T : Any for a in args]))
    E isa Type && E <: Integer && !(E <: Bool) || return args
    _vector(_PyVal, args) do a
        boolean(a) || return a
        a.static && a.code in ("True", "False") && return _jax_literal(E(a.code == "True"))
        T = a.T <: AbstractArray ? Array{E,ndims(a.T)} : E
        _PyVal("jnp.asarray(" * a.code * ", dtype=" * _jax_dtype(E) * ")", T, false,
               a.extent, a.limit, a.padded, nothing)
    end
end

# Julia converts two integers of different types to one type before it computes
# with them: `1 - n` of a `UInt8` n is a difference of `Int64`s. JAX and NumPy
# have rules of their own. A Python integer, as a literal or a size is written,
# takes the type of the value beside it, where the result wraps (`1 - n` was 57
# for `n = 200`) or the integer does not fit. An `Int64` and a `UInt64` give a
# float. So where the types of the operands differ, each is converted to the type
# that Julia computes in. Operands of one type keep their text.
_jax_fixed_integer(@nospecialize(T)) = T isa Type && haskey(_JAX_INTEGER_DTYPES, T)
_jax_narrow_integer(@nospecialize(T)) = _jax_fixed_integer(T) && sizeof(T) < 8
function _jax_mixed_integers(args)
    first_type = nothing
    for a in args
        E = _jax_eltype(a.T)
        _jax_fixed_integer(E) || continue
        first_type === nothing ? (first_type = E) : E === first_type || return true
    end
    false
end
# The integers `a` as the integer type `W`, as `a % W` converts them.
function _jax_as_integer(ctx::_JaxContext, a::_PyVal, @nospecialize(W))
    E = _jax_eltype(a.T)
    E === W && return a
    T = !(a.T isa Type && a.T <: AbstractArray) ? W :
        _jax_adjoint_vector(a.T) ? Adjoint{W,Vector{W}} : Array{W,ndims(a.T)}
    code = if _jax_int_literal(a)
        # A Python integer has the type of the value beside it if it fits. JAX
        # reads one alone as an `Int64`.
        n = parse(Int128, a.code) % W
        n > typemax(Int64) ? "np.uint64(" * string(n) * ")" : string(n)
    elseif ctx.host !== nothing
        "np.asarray(" * a.code * ").astype(" * _host_dtype(W) * ")"
    elseif a.static && W <: Signed && T === W
        # So has a size. A `static` input may be a NumPy integer.
        "int(" * a.code * ")"
    elseif a.static
        "np.asarray(" * a.code * ").astype(np." * _jax_dtype_name(W) * ")"
    else
        "jnp.asarray(" * a.code * ", dtype=" * _jax_dtype(W) * ")"
    end
    _PyVal(code, T, a.static, a.extent, a.limit, a.padded, a.origin, a.field_extents)
end
# The parts of an array, `[n, 300]` or `vcat(x, 300)`: Julia converts each to the one
# type of the array's entries.
function _jax_joined_integers(ctx::_JaxContext, args::Vector{_PyVal})
    _jax_mixed_integers(args) || return args
    W = promote_type((_jax_eltype(a.T) for a in args)...)
    _jax_fixed_integer(W) || return args
    map(args) do a
        E = _jax_eltype(a.T)
        _jax_fixed_integer(E) && E !== W || return a
        a = _jax_as_integer(ctx, a, W)
        # NumPy makes an `Int64` of each Python integer that it joins.
        W === UInt64 && occursin(r"^[0-9]+$", a.code) ? _PyVal("np.uint64(" * a.code * ")", a.T, a.static) : a
    end
end
# `cumsum` adds narrow integers as `Int` or `UInt`, as `sum` does. Of the two, only
# JAX's `sum` does too.
function _jax_summed_integers(ctx::_JaxContext, x::_PyVal)
    E = _jax_eltype(x.T)
    _jax_narrow_integer(E) ? _jax_as_integer(ctx, x, E <: Unsigned ? UInt : Int) : x
end
# The operations that promote their operands and then compute in that type.
const _JAX_PROMOTING_OPERATIONS = ((+), (-), (*), (&), (|), xor, min, max)
function _jax_integer_operands(ctx::_JaxContext, f, args::Vector{_PyVal})
    # `ifelse(c, n, 300)` is one array entry, whichever value it takes.
    f === ifelse && length(args) == 3 && return _PyVal[args[1]; _jax_common_integers(ctx, args[2:3])]
    f in _JAX_PROMOTING_OPERATIONS ? _jax_common_integers(ctx, args) : args
end
function _jax_common_integers(ctx::_JaxContext, args::Vector{_PyVal})
    length(args) == 2 && _jax_mixed_integers(args) || return args
    W = promote_type((_jax_eltype(a.T) for a in args)...)
    _vector(a -> _jax_as_integer(ctx, a, W), _PyVal, args)
end
# `f(a, b, c)` as `f(f(a, b), c)`.
function _jax_folded_operation(ctx::_JaxContext, f, args::Vector{_PyVal})
    v = args[1]
    for a in Iterators.drop(args, 1)
        v = _jax_scalar_or_elementwise(ctx, f, _PyVal[v, a])
        v === nothing && return nothing
    end
    v
end
# Julia compares integers of two types by their values, also a negative one with
# an unsigned one. `Int64` holds the values of both types, unless one is `UInt64`.
# NumPy compares by value too.
function _jax_integer_comparison(ctx::_JaxContext, f, args::Vector{_PyVal})
    f in _JAX_COMPARISONS && length(args) == 2 && ctx.host === nothing || return nothing
    E = _vector(a -> _jax_eltype(a.T), Any, args)
    all(_jax_fixed_integer, E) && E[1] !== E[2] || return nothing
    fits(k) = _jax_int_literal(args[k]) && (T = E[3 - k]; typemin(T) <= parse(Int128, args[k].code) <= typemax(T))
    (fits(1) || fits(2) || all(a -> a.static, args)) && return nothing
    compared(values) = _py_infix(_JAX_INFIX[f], _jax_operand_codes(values))
    if !(UInt64 in E) || all(T -> T <: Unsigned, E)
        W = UInt64 in E ? UInt64 : Int64
        return _jax_elementwise_result(f, args, compared(_vector(a -> _jax_as_integer(ctx, a, W), _PyVal, args)))
    end
    k = E[1] === UInt64 ? 2 : 1
    signed = _jax_int_literal(args[k]) ? args[k] : _jax_bind!(ctx, :signed, args[k])
    values = copy(args)
    values[k] = _jax_as_integer(ctx, signed, UInt64)
    # A negative integer is below each unsigned one.
    below = f === (!=) || f in (k == 1 ? ((<), (<=)) : ((>), (>=)))
    sign = _py_infix(below ? "<" : ">=", [signed.code, "0"])
    _jax_elementwise_result(f, args, _py_infix(below ? "|" : "&", [sign, compared(values)]))
end
# No integer type holds the values of a `UInt64` and of a negative integer, but
# `UInt64` holds their magnitudes.
const _JAX_SIGNED_DIVISION = raw"""
def _rk_signed_division(x, y, operation, dtype):
    # Julia's `div(x, y)`, `rem(x, y)` or `mod(x, y)` of a uint64 and a signed integer.
    x, y = jnp.asarray(x), jnp.asarray(y)
    a, b = x.astype(jnp.uint64), y.astype(jnp.uint64)
    a = jnp.where(x < 0, jnp.negative(a), a)
    b = jnp.where(y < 0, jnp.negative(b), b)
    differ = (x < 0) != (y < 0)
    if operation == "div":
        r, negative = jnp.floor_divide(a, b), differ
    else:
        r, negative = jnp.fmod(a, b), x < 0
        if operation == "mod":
            r, negative = jnp.where(differ & (r != 0), b - r, r), y < 0
    return jnp.where(negative, jnp.negative(r), r).astype(dtype)
"""
_jax_no_negative(a::_PyVal) =
    _jax_eltype(a.T) <: Unsigned || _jax_int_literal(a) && !startswith(a.code, "-")
# The type in which to divide integers of types `X` and `Y`, or `nothing` where none
# holds both.
_jax_division_type(x::_PyVal, y::_PyVal) = !(UInt64 in (_jax_eltype(x.T), _jax_eltype(y.T))) ? Int64 :
    _jax_no_negative(x) && _jax_no_negative(y) ? UInt64 : nothing
function _jax_signed_division(ctx::_JaxContext, f, x::_PyVal, y::_PyVal, @nospecialize(R))
    helper = _jax_helper!(ctx, "_rk_signed_division", _JAX_SIGNED_DIVISION)
    dtype = ctx.host === nothing ? _jax_dtype(R) : _host_dtype(R)
    helper * "(" * join((x.code, y.code, repr(string(f)), dtype), ", ") * ")"
end
# `rem(x, y)` and `mod(x, y)`. Of integers of two types both have the value that
# `Int64`s give, in a type of their own (`mod(n, 7)` of an `Int32` n is an `Int64`).
function _jax_remainder_code(ctx::_JaxContext, f, x::_PyVal, y::_PyVal; broadcast = nothing)
    call(x, y) = _JAX_ELEMENTWISE[f] * "(" * _jax_args(_PyVal[x, y]) * ")"
    X, Y = _jax_eltype(x.T), _jax_eltype(y.T)
    mixed = _jax_mixed_integers((x, y))
    R = mixed ? _jax_return_type(f, Any[X, Y]) : nothing
    if mixed && _jax_fixed_integer(R)
        W = _jax_division_type(x, y)
        W === nothing || ((x, y) = (_jax_as_integer(ctx, x, W), _jax_as_integer(ctx, y, W)))
        _jax_integer_divisor!(ctx, f, x, y; broadcast)
        W === nothing && return _jax_signed_division(ctx, f, x, y, R)
        return _jax_as_integer(ctx, _PyVal(call(x, y), W), R).code
    end
    _jax_integer_divisor!(ctx, f, x, y; broadcast)
    call(x, y)
end

# Julia's product of a `Bool` and a float is the float or a zero of its sign,
# also where the float is infinite or NaN (`false * -Inf === -0.0`), as in
# `sum((y .== 0) .* log.(p))`; the product of the two as floats is NaN there.
const _JAX_BOOL_TIMES = raw"""
def _rk_bool_times(flag, x):
    # Julia's `flag * x`: a false flag gives zero for an infinite or NaN x too.
    return jnp.where(flag, x, jnp.copysign(0.0, x))
"""
# NumPy's `where` of two numbers is an array of no axes; `[()]` is its number.
const _HOST_BOOL_TIMES = raw"""
def _rk_bool_times(flag, x):
    # Julia's `flag * x`: a false flag gives zero for an infinite or NaN x too.
    return np.where(flag, x, np.copysign(0.0, x))[()]
"""
# The same in a sum of products: `flags` times `x` along the last axis.
const _JAX_BOOL_DOT = raw"""
def _rk_bool_dot(flags, x):
    # Julia's `flags * x`: a false flag gives zero for an infinite or NaN x too.
    if flags.shape[-1:] != x.shape:
        raise ValueError(f"DimensionMismatch: {flags.shape} flags times {x.shape} numbers")
    return jnp.sum(jnp.where(flags, x, jnp.copysign(0.0, x)), axis=-1)
"""
_jax_is_bool(a::_PyVal) = _jax_eltype(a.T) === Bool
# A float that may be infinite or NaN: any but a finite number in the source.
_jax_maybe_nonfinite(a::_PyVal) = (E = _jax_eltype(a.T); E isa Type && E <: AbstractFloat) &&
    _jax_constant_real(a.code) === nothing
function _jax_bool_times(ctx::_JaxContext, flag::_PyVal, x::_PyVal)
    name = _jax_known(ctx, flag) && _jax_known(ctx, x) ?
        _host_helper!(ctx, "_rk_bool_times", _HOST_BOOL_TIMES) :
        _jax_helper!(ctx, "_rk_bool_times", _JAX_BOOL_TIMES)
    name * "(" * _jax_args(_PyVal[flag, x]) * ")"
end
# The code of the sum of products of `flags` (`Bool`, a vector or a matrix's
# rows) and the vector `x`, whose padding is masked already.
function _jax_bool_dot(ctx::_JaxContext, flags::_PyVal, x::_PyVal)
    helper = _jax_known(ctx, flags) && _jax_known(ctx, x) ? _host_helper! : _jax_helper!
    helper(ctx, "_rk_bool_dot", _JAX_BOOL_DOT) * "(" * flags.code * ", " * x.code * ")"
end
# Julia's sum of products of two `Bool`s is an integer, JAX's `dot` and `@` of
# two `Bool` arrays a logical or: one of them enters as integers.
function _jax_integer_factors(args::Vector{_PyVal})
    all(_jax_is_bool, args) || return args
    a = first(args)
    [_PyVal("jnp.asarray(" * a.code * ", dtype=" * _jax_dtype(Int) * ")", Array{Int,ndims(a.T)}, a.static,
            a.extent, a.limit, a.padded, a.origin, a.field_extents); args[2:end]]
end
# The elementwise product of numbers or arrays, multiplied from the left as Julia does.
function _jax_product_code(ctx::_JaxContext, args::Vector{_PyVal})
    any(_jax_is_bool, args) && any(_jax_maybe_nonfinite, args) || _jax_mixed_integers(args) ||
        return _py_infix("*", [a.code for a in args])
    foldl(args) do a, b
        a, b = _jax_integer_operands(ctx, *, _PyVal[a, b])
        code = _jax_is_bool(a) && _jax_maybe_nonfinite(b) ? _jax_bool_times(ctx, a, b) :
            _jax_is_bool(b) && _jax_maybe_nonfinite(a) ? _jax_bool_times(ctx, b, a) :
            _py_infix("*", [a.code, b.code])
        E = _jax_return_type(*, Any[_jax_eltype(a.T), _jax_eltype(b.T)])
        _PyVal(code, E, a.static && b.static)
    end.code
end

# An operation whose float operands are all literals (`ifelse(isfinite(x),
# 0.0, NaN)`, `(x > 0) * 0.5`, `k .+ 0.5` of an integer vector) has no
# operand with a float dtype: JAX gives its value its default float, float64
# under 64-bit mode, which `jax.lax.cond` refuses beside a float32 arm and a
# loop refuses as a float32 carry. Where Julia's value is a float of another
# dtype (a float32 module, a `Float32` program), one scalar literal takes it,
# as a static branch arm does (`_jax_static_arm_dtype`), and a traced integer
# or `Bool` beside it follows it. `ifelse`'s condition only selects.
const _JAX_LITERAL_FLOAT_OPERATIONS = (ifelse, (+), (-), (*), (/), (^), min, max)
function _jax_literal_operands(ctx::_JaxContext, f, args::Vector{_PyVal})
    ctx.host === nothing && f in _JAX_LITERAL_FLOAT_OPERATIONS && any(a -> !a.static, args) ||
        return args
    f === ifelse && length(args) != 3 && return args
    values = f === ifelse ? (2, 3) : Tuple(eachindex(args))
    # A value that never returns (`Union{}`, an arm that throws) has no entries.
    E = Any[a.T isa Type && a.T !== Union{} ? _jax_eltype(a.T) : nothing for a in args]
    all(k -> E[k] isa Type && E[k] <: Real && (args[k].static || E[k] <: Integer), values) ||
        return args
    # A scalar literal: a static array keeps its layout fields.
    literal(a) = a.static && a.T isa Type && a.T <: AbstractFloat
    k = something(findfirst(k -> literal(args[k]), values), 0)
    k == 0 && return args
    k = values[k]
    # The type of one entry of the value, from the operands' entries (a
    # broadcast's operands are arrays, of which `+` has no method).
    R = f === ifelse ? promote_type(E[2], E[3]) : _jax_return_type(f, Any[E...])
    R isa Type && R !== Union{} || return args
    dtype = _jax_static_arm_dtype(R)
    dtype === nothing && return args
    typed = copy(args)
    typed[k] = _PyVal("jnp.asarray(" * args[k].code * ", dtype=" * dtype * ")", args[k].T)
    typed
end

# A static float that NumPy computed (a host helper's value, `np.log(...)`) is
# float64, a strongly typed value that turns the float32 arithmetic it meets
# float64 under 64-bit mode: where it meets a traced value in a float32
# module, it is rounded to the module's float. A Python literal is weakly
# typed and follows the traced value as it is.
# A Python literal (weakly typed), or a value already rounded to float32.
const _JAX_WEAK_OR_SINGLE = Regex("^(?:" * join((raw"-?[0-9.]+(?:[eE][-+]?[0-9]+)?",
    raw"-?jnp\.(?:inf|nan|pi|e)", raw"float\('-?(?:inf|nan)'\)", raw"np\.float32\(.*",
    raw"np\.asarray\(.*dtype=np\.float32\)"), "|") * ")\$")
function _jax_float_static(ctx::_JaxContext, a::_PyVal)
    a.static && ctx.host === nothing && _jax_float_type() !== Float64 || return a
    occursin(_JAX_WEAK_OR_SINGLE, a.code) && return a
    code = _host_float_value(a.code, a.T)
    code == a.code ? a : _PyVal(code, a.T, true, a.extent, a.limit, a.padded, a.origin, a.field_extents)
end

# Julia computes `0.1 * y` of a `Float32` y as a `Float64`. A Python number, a literal or an
# input that the caller gives as one, has no dtype of its own beside an array: JAX and NumPy
# would take the array's and compute in single precision. Beside a value of a smaller float
# type, a `Float64` number is written with its dtype. The base of a power is converted instead,
# whose exponent may be a literal that the translation reads (`_jax_power_code`).
function _jax_double_beside_single(ctx::_JaxContext, f, args::Vector{_PyVal})
    # NumPy's Int64 scalar would promote a Float32 to Float64. Julia
    # converts the integer to the float's type before doing arithmetic.
    if ctx.host !== nothing && length(args) == 2 && f in ((+), (-), (*), (/))
        k = findfirst(a -> a.T isa Type && a.T !== Union{} && _jax_eltype(a.T) <: Integer, args)
        if k !== nothing && _jax_is_single(args[3-k])
            E = _jax_eltype(args[3-k].T)
            E <: AbstractFloat && return _PyVal[i == k ? _jax_as_float(ctx, a, E) : a for (i, a) in enumerate(args)]
        end
    end
    _jax_float_type() === Float64 &&
        any(a -> _jax_is_single(a) && (ctx.host !== nothing || !a.static), args) || return args
    api = ctx.host === nothing ? "jnp" : "np"
    if f === (^) && length(args) == 2 && args[2].T === Float64 && args[2].static
        x = first(args)
        T = x.T <: AbstractArray ? Array{Float64,ndims(x.T)} : Float64
        return [_PyVal(api * ".asarray(" * x.code * ", dtype=" * api * ".float64)", T, x.static, x.extent,
                       x.limit, x.padded, nothing), args[2]]
    end
    map(args) do a
        a.T === Float64 || return a
        _PyVal(api * ".float64(" * a.code * ")", Float64, a.static, a.extent, a.limit, a.padded, a.origin,
               a.field_extents)
    end
end
# Julia's `pi * x` of a `Float32` x is a `Float32`, and `2pi * x` a `Float64`: `pi` takes the
# type of the value it meets, in a longer sum or product that of the terms before it.
function _jax_constants_beside_single(f, args::Vector{_PyVal})
    constant(a) = a.origin isa _JaxIrrational
    sometimes(a) = (a.origin isa NamedTuple ? get(a.origin, :previous, nothing) : a.origin) isa _JaxSometimesIrrational
    # A tuple assignment can swap the constant and the Float32. Either
    # local may now be Float64, even the one that began as a Float32.
    any(sometimes, args) && any(a -> _jax_is_single(a) ||
        sometimes(a) && Float32 in _jax_authored_type_alternatives(a), args) &&
        _jax_error("a constant such as `pi`, which a loop or a branch replaces by another number, beside a `Float32` number: ",
                   "convert it first, `c = Float32(pi)`")
    any(constant, args) && any(_jax_is_single, args) || return args
    E = Any[constant(a) ? a.origin.T : a.T isa Type ? _jax_eltype(a.T) : Any for a in args]
    chained = f in ((+), (*)) && length(args) > 2
    met(k) = !chained || k <= 2 ? (chained ? E[1:2] : E) : Any[_jax_return_type(f, E[1:k-1]), E[k]]
    _PyVal[(R = constant(a) ? _jax_return_type(f, met(k)) : nothing;
            R isa Type && R !== Union{} && R <: Union{Float32,Float16} ? _PyVal(a.code, R, true) : a)
           for (k, a) in enumerate(args)]
end
_jax_is_single(a::_PyVal) = (E = a.T isa Type ? _jax_eltype(a.T) : nothing;
                             E isa Type && E !== Union{} && E <: Union{Float32,Float16,ComplexF32})

# A call on scalars is its elementwise form. A call with an array argument
# has Julia's array semantics (`exp(A)` is the matrix exponential), except the
# operators that act elementwise on arrays too: `+` and `-`, and `/` by a scalar.
function _jax_call_positional(ctx::_JaxContext, f::Function, args::Vector{_PyVal})
    # An optional argument's forwarding method uses the native spelling.
    f === _native_mul && all(a -> a.T isa Type && a.T <: Number, args) &&
        return _jax_call_positional(ctx, *, args)
    f === (*) && length(args) == 1 && _jax_is_array(only(args).T) &&
        _jax_return_type(f, Any[only(args).T]) === Union{} &&
        _jax_error("unary `*` has no method for `", only(args).T, "`", _jax_where(ctx))
    if ctx.host !== nothing && f in ((==), (!=)) && length(args) == 2 &&
       all(a -> _host_is_numeric_array(a.T), args)
        return _host_array_equality(ctx, f, args)
    end
    # A type or singleton argument (`floor(Int, x)`, `rem(x, y, RoundDown)`)
    # selects a method, not an elementwise form.
    any(a -> _jax_type_of_value(a) !== nothing || _jax_is_singleton_value(a), args) &&
        return _jax_function_call(ctx, f, args)
    if !any(a -> _jax_is_array(a.T), args) ||
       ((f === (+) || f === (-)) && all(a -> _jax_is_array(a.T), args)) ||
       (f === (/) && length(args) == 2 && !_jax_is_array(args[2].T)) ||
       (f === (*) && count(a -> _jax_is_array(a.T), args) <= 1)
        if ctx.mod.layout === :chains && ctx.host === nothing && any(a -> !isempty(a.extent), args) &&
           f in ((+), (-), (*), (/)) && all(a -> a.T isa Type &&
               (a.T <: Number || a.T <: AbstractVector{<:Number}), args)
            result = _jax_chain_broadcast(ctx, f, args; broadcast = false)
            result === nothing || return result
        end
        v = _jax_scalar_or_elementwise(ctx, f, args)
        v === nothing || return _jax_shifted_limit(f, args, v)
    end
    result = _jax_function_call(ctx, f, args)
    _jax_history_index_result(f, args, _jax_guard_matrix_exp(ctx, args, result))
end

# `j ± c` of an integer `j` with a static bound and a static integer `c`
# keeps a bound (`j + c` at most the bound plus `c`, `j - c` at most the bound
# less `c`), so a loop up to it still runs to a static limit, and ranges and
# arrays it sizes pad to the width Julia's have when `j` is at its bound:
# `x[2:n] .- x[1:(n - 1)]` of a padded row's length `n` pads both alike.
function _jax_shifted_limit(f, args::Vector{_PyVal}, v::_PyVal)
    # A history index can also be a prepared integer used as a loop bound.
    # Propagate the ordinary integer origin before adding its lag proof.
    values = _vector(_jax_history_value, _PyVal, args)
    _jax_history_index_result(f, args, _jax_shifted_integer_limit(f, values, v))
end
function _jax_shifted_integer_limit(f, args::Vector{_PyVal}, v::_PyVal)
    isempty(v.limit) && !v.static || return v
    all(a -> a.T isa Type && a.T <: Integer, args) || return v
    interval = _jax_arithmetic_interval(f, args)
    bounded = _jax_one_sided_integer_limit(f, args, v)
    interval === nothing ? bounded : _jax_integer_interval(bounded, interval...)
end
# Retain a simpler existing bound when one side suffices (literal positive
# scaling or a shift), alongside any two-sided proof used by later arithmetic.
function _jax_one_sided_integer_limit(f, args::Vector{_PyVal}, v::_PyVal)
    if f === min || f === max
        upper(a) = a.static ? a.code : isempty(a.limit) ? nothing : a.limit
        bounds = upper.(args)
        # min(x, n) is bounded by n even when x has no known bound; max
        # needs a bound on every operand. Neither operation freezes x or n.
        f === max && any(isnothing, bounds) && return v
        limits = String[b for b in bounds if b !== nothing]
        isempty(limits) && return v
        limit = length(limits) == 1 ? only(limits) :
            string(f) * "(" * join(limits, ", ") * ")"
        return _PyVal(v.code, v.T, v.static, v.extent, "max(" * limit * ", 0)",
            v.padded, v.origin, v.field_extents)
    end
    f === (*) && return _jax_scaled_integer_limit(args, v)
    # `-j` is `-1 * j`.
    f === (-) && length(args) == 1 && return _jax_scaled_integer_limit([_jax_literal(-1), args[1]], v)
    (f === (+) || f === (-)) && length(args) == 2 || return v
    a, b = args
    entry(x) = x.origin isa _JaxOrigin && x.origin.position !== nothing
    # An entry of the prepared data shifted by a static integer keeps its
    # origin, shifted: `stops[r] - 1` is at most the largest stop less one.
    if entry(a) && b.static
        o = a.origin
        offset = o.offset == "0" && f === (+) ? b.code :
            _py_infix(f === (+) ? "+" : "-", [o.offset, b.code])
        return _jax_with_origin(v, _JaxOrigin(o.key, o.position, offset, o.path, o.scale))
    elseif entry(b) && a.static
        # `c - j` is `-1 * j + c`.
        o = f === (-) ? _jax_scaled_origin(b.origin, "-1") : b.origin
        return _jax_with_origin(v, _JaxOrigin(o.key, o.position, _jax_offset(a.code, "+", o.offset),
                                              o.path, o.scale))
    end
    if !isempty(a.limit) && b.static && (f === (+) || occursin(r"^[0-9]+$", b.code))
        limit = f === (-) ? _jax_limit_minus(a.limit, b.code) : _py_infix("+", [a.limit, b.code])
    elseif f === (+) && !isempty(b.limit) && a.static
        limit = _py_infix("+", [b.limit, a.code])
    else
        return v
    end
    _PyVal(v.code, v.T, v.static, v.extent, limit, v.padded, v.origin, v.field_extents)
end
# Propagate both ends when they are available. A static multiplier need not
# be a literal and can have either sign: Python selects the extrema while
# tracing. Keeping the lower bound also handles `-length(row)` and shifts
# before a later multiplication, without assuming a size expression positive.
function _jax_arithmetic_interval(f, args::Vector{_PyVal})
    f in (+, -, *) || return nothing
    bounds = map(_jax_static_integer_bounds, args)
    any(isnothing, bounds) && return nothing
    op = _jax_static_integer_op
    if f === (-) && length(bounds) == 1
        lo, hi = only(bounds)
        return (op("*", "-1", hi), op("*", "-1", lo))
    end
    length(bounds) >= 2 || return nothing
    foldl(bounds) do a, b
        if f === (+)
            (op("+", a[1], b[1]), op("+", a[2], b[2]))
        elseif f === (-)
            (op("-", a[1], b[2]), op("-", a[2], b[1]))
        else
            products = unique([op("*", x, y) for x in a for y in b])
            length(products) == 1 ? (only(products), only(products)) :
                ("min(" * join(products, ", ") * ")", "max(" * join(products, ", ") * ")")
        end
    end
end
# `k * j` of static integers `k` and one integer `j` with a static bound
# keeps a bound: an entry of the prepared data keeps its origin, scaled
# (`2 * n[i]` is at most twice the largest entry), and a nonnegative literal
# scales a static limit (`2 * length(r)` of a padded row).
function _jax_scaled_integer_limit(args::Vector{_PyVal}, v::_PyVal)
    count(a -> !a.static, args) == 1 && length(args) >= 2 || return v
    j = only(a for a in args if !a.static)
    k = foldl((x, y) -> _jax_static_integer_op("*", x, y), (a.code for a in args if a.static))
    j.origin isa _JaxOrigin && j.origin.position !== nothing &&
        return _jax_with_origin(v, _jax_scaled_origin(j.origin, k))
    !isempty(j.limit) && occursin(r"^[0-9]+$", k) || return v
    _PyVal(v.code, v.T, v.static, v.extent, _jax_scaled(k, j.limit), v.padded, v.origin, v.field_extents)
end
# `k` times an entry's origin: its scale and offset times `k`.
_jax_scaled_origin(o::_JaxOrigin, k::AbstractString) =
    _JaxOrigin(o.key, o.position, o.offset == "0" ? "0" : _jax_static_integer_op("*", k, o.offset),
               o.path, o.scale == "1" ? k : _jax_static_integer_op("*", k, o.scale))
# The static bound `limit - c` of `j - c`, a literal `c`: never below zero,
# since it sizes arrays and ranges.
function _jax_limit_minus(limit::AbstractString, c::AbstractString)
    c == "0" && return String(limit)
    occursin(r"^[0-9]+$", limit) && return string(max(parse(Int, limit) - parse(Int, c), 0))
    "max(" * _py_infix("-", [limit, c]) * ", 0)"
end

"""
    _jax_function_call(ctx::_JaxContext, f, args::Vector{_PyVal}) -> _PyVal

Translate a positional call, including one with Julia's whole-array semantics.
A package specializes on `typeof(f)` for its own function. Each argument carries
its Python expression (`code`) and Julia type (`T`); return a translated `_PyVal`,
usually from `_jax_result(f, args, expression)`, not a string or `nothing`.
The default method translates recorded/provider source or straight-line lowered
code. It is reached after any applicable scalar/elementwise mapping.

The hook also runs for host `prepare_data` (`ctx.host !== nothing`). The JAX
source guide documents host spelling, helper definitions, static operands and
ragged metadata, with the executable `examples/jax_translations.jl` example.
"""
_jax_function_call(ctx::_JaxContext, f, args::Vector{_PyVal}) =
    _jax_traceable_or_lowered(ctx, f, args)
_jax_bigint_error(ctx) = _jax_error(
    "JAX cannot represent arbitrary-precision BigInt values. Use a fixed-width ",
    "integer if the values fit, or run the kernel natively", _jax_where(ctx))
function _jax_function_call(ctx::_JaxContext, ::typeof(big), args::Vector{_PyVal})
    length(args) == 1 && only(args).T isa Type && only(args).T <: Integer &&
        _jax_return_type(big, Any[only(args).T]) === BigInt && _jax_bigint_error(ctx)
    _jax_traceable_or_lowered(ctx, big, args)
end
function _jax_traceable_or_lowered(ctx::_JaxContext, f, args::Vector{_PyVal})
    # Recorded/provider source preserves the authored diagnostic even when
    # Julia infers that the helper never returns.
    v = _jax_traceable_call(ctx, f, args)
    v === nothing || return v
    # Lowering Base's storage resize would lose the vector whose
    # length changes. The host can grow a list in place.
    if ctx.host === nothing && (f === push! || f === append!) && length(args) >= 2 &&
            first(args).T isa DataType && first(args).T <: Vector
        _jax_error("`", f, "` grows a `", first(args).T, "` on the device", _jax_where(ctx),
                   ". Use a comprehension or allocate the output before writing it")
    end
    # A call Julia infers never returns is an error path (an out-of-line
    # `throw_mismatch(...)`): a Python `raise`, under the same rule as `throw`.
    if all(a -> a.T isa Type, args) && _jax_return_type(f, Any[a.T for a in args]) === Union{}
        hasmethod(f, Tuple{(a.T for a in args)...}) ||
            _jax_error("the function `", f, "` has no applicable Julia method for argument types (",
                       join((string(a.T) for a in args), ", "), ")", _jax_where(ctx))
        return _jax_call(ctx, throw, [_PyVal(repr(string(nameof_or(f), " threw")), ErrorException)])
    end
    v = _jax_named_lowered_call(ctx, f, args)
    v === nothing || return v
    v = _jax_lowered_call(ctx, f, args)
    v === nothing || return v
    _jax_error("the function `", f, "` has no JAX translation for argument types (",
               join((string(a.T) for a in args), ", "), ")", _jax_where(ctx),
               ". Give it one with a `ReactiveKernelsJAX.translate_call` method, or ",
               "author it as a kernel")
end

# Contract at the logical length. Two views with that length may have been
# padded to different physical widths. Mask both sides before multiplication
# so unused entries contribute neither values nor cotangents.
const _JAX_PADDED_CONTRACTION = """
def _rk_padded_matmul(a, b, n, product=jnp.matmul):
    width = min(a.shape[-1], b.shape[0])
    valid = jnp.arange(width) < n
    left = jnp.where(valid, a[..., :width], 0)
    right = jnp.where(valid if b.ndim == 1 else valid[:, None], b[:width], 0)
    return product(left, right)
"""
function _jax_padded_matmul(ctx, args)
    a, b = args
    left_axes, right_axes = _jax_padded_axes(a), _jax_padded_axes(b)
    ((!isempty(a.extent) && iszero(left_axes)) || (!isempty(b.extent) && iszero(right_axes))) &&
        _jax_error("matrix multiplication with unknown padded axes", _jax_where(ctx))
    row = !iszero(left_axes & 1)
    col = !iszero(right_axes & 2)
    # Julia treats a left vector as a column and a right adjoint vector as a
    # row. JAX can use the one-dimensional storage of the other two cases.
    left = a.T <: AbstractVector ? _py_atom(a.code) * "[:, None]" : a.code
    right = _jax_adjoint_vector(b.T) ? _py_atom(b.code) * "[None, :]" : b.code
    if !iszero(left_axes & 2) || !iszero(right_axes & 1)
        n = iszero(left_axes & 2) ? _PyVal(_py_atom(left) * ".shape[-1]", Int, true) : _PyVal(a.extent, Int)
        m = iszero(right_axes & 1) ? _PyVal(_py_atom(right) * ".shape[0]", Int, true) : _PyVal(b.extent, Int)
        n.code == m.code || _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
            _PyVal(repr("matrix multiplication: incompatible dimensions"), DimensionMismatch)])
        name = _jax_helper!(ctx, "_rk_padded_matmul", _JAX_PADDED_CONTRACTION)
        selecting = _jax_selecting_product(ctx, a, b)
        code = name * "(" * left * ", " * right * ", " * n.code *
            (selecting === nothing ? ")" : ", " * selecting.product * ")")
    else
        code = _jax_matmul_code(ctx, a, b, left, right)
    end
    v = _jax_result(*, args, code)
    # A single extent can describe both axes only when they share it.
    # Otherwise carry the two output lengths through subsequent plates.
    row && col && a.extent != b.extent && return _jax_pack_matrix(ctx, v, a.extent, b.extent)
    _PyVal(v.code, v.T, v.static, row ? a.extent : col ? b.extent : "", "", Int(row) | Int(col) << 1)
end

# Julia's `*` on arrays is the matrix product.
function _jax_function_call(ctx::_JaxContext, ::typeof(*), args::Vector{_PyVal})
    length(args) == 2 || return _jax_long_product(ctx, args)
    a, b = args
    if _jax_is_array(a.T) && _jax_is_array(b.T)
        hasmethod(*, Tuple{a.T,b.T}) || return _jax_traceable_or_lowered(ctx, *, args)
        scaled = _jax_diagonal_product(ctx, a, b)
        scaled === nothing || return scaled
        if _jax_adjoint_vector(a.T) && ndims(b.T) == 1
            if _jax_is_bool(a) != _jax_is_bool(b) && all(v -> _jax_eltype(v.T) <: Real, args)
                return _jax_function_call(ctx, LinearAlgebra.dot,
                    _PyVal[_PyVal(a.code, Vector{eltype(a.T)}, a.static, a.extent, a.limit, a.padded), b])
            end
            _jax_equal_lengths_check!(ctx, "*", a, b)
            a, b = _jax_integer_factors(args)
            return _jax_result(*, args, "jnp.dot(" * _jax_masked(a, "0") * ", " *
                                        _jax_masked(b, "0") * ")")
        end
        if ndims(a.T) == 1 && _jax_adjoint_vector(b.T)
            v = _jax_result(*, args, _jax_outer_code(ctx, a, b))
            # Padded as `a .* b` is: `a` along the rows, `b` along the columns.
            return _PyVal(v.code, v.T, v.static, v.extent, v.limit, _jax_padded_union(args))
        end
        a, b = args = _jax_integer_factors(args)
        (!isempty(a.extent) || !isempty(b.extent)) && return _jax_padded_matmul(ctx, args)
        # Julia's vector times a matrix (of one row) is the vector as a
        # one-column matrix times it, the outer product; NumPy's `@` would
        # contract the vector instead.
        left = ndims(a.T) == 1 && ndims(b.T) == 2 ? _py_atom(a.code) * "[:, None]" : a.code
        return _jax_result(*, args, _jax_matmul_code(ctx, a, b, left, b.code))
    end
    _host_scales_rows(ctx, args) && return _jax_broadcast(ctx, *, args)
    all(a -> _jax_multiplied_as_number(ctx, a), args) ||
        return _jax_traceable_or_lowered(ctx, *, args)
    _jax_elementwise_result(*, args, _jax_product_code(ctx, args))
end
const _JAX_ANY_ACTIVE = raw"""
@jax.custom_batching.custom_vmap
def _rk_any_active(active):
    return jnp.any(active)

@_rk_any_active.def_vmap
def _rk_any_active_batch(axis_size, in_batched, active):
    # Re-enter the reduction so enclosing maps also contribute their flags.
    return _rk_any_active(active), False
"""
# A branch whose first arm the author calls `seldom` taken. Under `jax.vmap` a
# condition per lane runs both arms for every lane. Here the arm runs only
# where some lane of the enclosing maps takes it.
# A condition marked `only_saves_work` prints the first arm alone.
struct _JaxBranchMark
    name::Symbol
end
const _JAX_SELDOM = """
def _rk_seldom(branch, predicate, yes, no):
    # A false predicate runs `no` alone, in the shapes `branch` gives it.
    return jax.lax.cond(_rk_any_active(predicate), lambda: branch(predicate, yes, no),
                        no if branch is jax.lax.cond else lambda: branch(False, yes, no))
"""
function _jax_function_call(::_JaxContext, f::Union{typeof(seldom),typeof(only_saves_work)}, args::Vector{_PyVal})
    c = only(args)
    c.static || c.origin isa _JaxPreparedScalar ? c :
        _PyVal(c.code, c.T, false, c.extent, c.limit, c.padded, _JaxBranchMark(nameof(f)), c.field_extents)
end
function _jax_branch_call(ctx, branch, condition, yes, no, seldom)
    arguments = condition.code * ", " * yes * ", " * no * ")"
    seldom || return branch * "(" * arguments
    _jax_helper!(ctx, "_rk_any_active", _JAX_ANY_ACTIVE)
    _jax_helper!(ctx, "_rk_seldom", _JAX_SELDOM) * "(" * branch * ", " * arguments
end
Base.include_dependency(joinpath(@__DIR__, "jax_guarded_expm.py"))
const _JAX_GUARDED_EXPM = read(joinpath(@__DIR__, "jax_guarded_expm.py"), String)

# Whole-call extensions return a Python expression. Recognize the exact
# backend call with its original operand, including mappings owned by other
# packages. A surrounding expression can have different domain or effects.
function _jax_guard_matrix_exp(ctx, args, result)
    (ctx.host === nothing && !result.static && !isempty(_JAX_GUARDS) &&
     length(args) == 1 && startswith(result.code, "jax.scipy.linalg.expm(")) || return result
    x = only(args)
    result.code == "jax.scipy.linalg.expm(" * x.code * ")" || return result
    _jax_helper!(ctx, "_rk_any_active", _JAX_ANY_ACTIVE)
    helper = _jax_helper!(ctx, "_rk_guarded_expm", _JAX_GUARDED_EXPM)
    code = helper * "(" * x.code * ", " * _jax_active_condition(ctx) * ")"
    _PyVal(code, result.T, result.static, result.extent, result.limit,
           result.padded, result.origin, result.field_extents)
end

function _jax_function_call(ctx::_JaxContext, ::typeof(_native_exp), args::Vector{_PyVal})
    x = only(args)
    _jax_is_array(x.T) && ndims(x.T) == 2 ||
        _jax_error("`exp` of a `", x.T, "`", _jax_where(ctx))
    _jax_result(_native_exp, args, "jax.scipy.linalg.expm(" * x.code * ")")
end
_jax_function_call(ctx::_JaxContext, ::typeof(exp), args::Vector{_PyVal}) =
    _jax_function_call(ctx, _native_exp, args)

const _JaxReducedQR = Union{LinearAlgebra.QR,LinearAlgebra.QRCompactWY}
const _JaxImplicitQ = Union{LinearAlgebra.QRCompactWYQ,LinearAlgebra.QRPackedQ}
_jax_qr_object(v::_PyVal) = v.T isa Type && v.T !== Union{} && v.T <: Union{_JaxReducedQR,_JaxImplicitQ}

# Julia iterates an unpivoted factorization as (implicit Q, dense R).
function _jax_qr_component(ctx, x, k)
    k == 1 && return _PyVal(_py_atom(x.code) * "[0]", _jax_return_type(f -> f.Q, [x.T]), x.static)
    k == 2 && return _PyVal(_py_atom(x.code) * "[1]", Matrix{eltype(x.T)}, x.static)
    _jax_error("an unpivoted QR factorization has two factors", _jax_where(ctx))
end

function _jax_function_call(ctx::_JaxContext, ::typeof(qr), args::Vector{_PyVal})
    length(args) == 1 && args[1].T isa Type &&
        args[1].T <: AbstractMatrix{<:Union{Float32,Float64,Integer}} ||
        return _jax_traceable_or_lowered(ctx, qr, args)
    A = only(args)
    isempty(A.extent) || _jax_error("reduced QR of a padded matrix with a variable extent",
                                    _jax_where(ctx))
    T = _jax_return_type(qr, [A.T])
    T <: _JaxReducedQR && eltype(T) in (Float32, Float64) ||
        return _jax_traceable_or_lowered(ctx, qr, args)
    A = _jax_bind!(ctx, :matrix, A)
    rows, cols = (_jax_dim_code(ctx, A, d) for d in (1, 2))
    # Julia's dense LAPACK path rejects a zero-row matrix with columns.
    valid = _PyVal("(" * rows * " != 0 or " * cols * " == 0)", Bool, true)
    _jax_call(ctx, _runtime_check, [valid, _PyVal(repr("QR needs a row for nonempty columns"), ArgumentError)])
    a = "jnp.asarray(" * A.code * ", dtype=" * _jax_dtype(eltype(T)) * ")"
    _jax_typed_result(T, args, "jnp.linalg.qr(" * a * ", mode=\"reduced\")")
end

# Scale by a power of two before squaring. Its exponent is locally constant,
# and finite nonzero vectors retain their norm and ordinary derivative even
# when the unscaled sum of squares would overflow or underflow.
const _JAX_VECTOR_NORM = """
def _rk_vector_norm(x):
    peak = jnp.max(jnp.abs(x), initial=0)
    exponent = jnp.frexp(peak)[1]
    scale = jnp.ldexp(jnp.ones_like(peak), exponent - 1)
    scaled = x / scale
    squares = jnp.sum(scaled * scaled)
    return jnp.where(peak == 0, 0, scale * jnp.sqrt(jnp.where(peak == 0, 1, squares)))
"""
function _jax_function_call(ctx::_JaxContext, ::typeof(norm), args::Vector{_PyVal})
    length(args) == 1 && args[1].T isa Type &&
        args[1].T <: AbstractVector{<:Union{Float32,Float64,Integer}} ||
        return _jax_traceable_or_lowered(ctx, norm, args)
    x = only(args)
    T = _jax_return_type(norm, [x.T])
    T in (Float32, Float64) || return _jax_traceable_or_lowered(ctx, norm, args)
    helper = _jax_known(ctx, x) ? _host_helper! : _jax_helper!
    name = helper(ctx, "_rk_vector_norm", _JAX_VECTOR_NORM)
    code = "jnp.asarray(" * _jax_masked(x, "0") * ", dtype=" * _jax_dtype(T) * ")"
    _jax_result(norm, args, name * "(" * code * ")")
end

# RK's factorization uses the lower triangle only, even when the ignored
# upper entries are nonfinite. JAX otherwise symmetrizes its input. Both
# libraries supply their ordinary derivatives; no backend-specific rule is
# authored here. Padding is an independent identity block.
const _HOST_CHOLESKY_LOWER = raw"""
def _rk_cholesky_lower(A):
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        # The adapter's runtime check supplies the caller's error message.
        return np.full_like(A, np.nan)
"""

function _jax_function_call(ctx::_JaxContext,
                            f::Union{typeof(rk_cholesky_lower),typeof(_cholesky_lower)},
                            args::Vector{_PyVal})
    (; matrix, T, host, extent) = _jax_cholesky_operand!(ctx, f, args, _jax_return_type(f, [a.T for a in args]))
    L = _jax_bind!(ctx, :factor, _PyVal(_jax_cholesky_code!(ctx, matrix, host), T, host, extent, "",
                                        isempty(extent) ? 0 : 3))
    failure = length(args) == 1 ?
        _PyVal(repr("rk_cholesky_lower: a pivot is not positive definite"), PosDefException) :
        args[2]
    _jax_call(ctx, _runtime_check, [_jax_positive_pivots(L.code, host), failure])
    L
end

# The matrix a factorization of type `T` reads, checked for its shape and
# converted, its padding replaced by an independent identity block.
function _jax_cholesky_operand!(ctx::_JaxContext, f, args::Vector{_PyVal}, @nospecialize(T))
    A = _jax_bind!(ctx, :covariance, first(args))
    n = _jax_function_call(ctx, size, [A, _jax_literal(1)])
    m = _jax_function_call(ctx, size, [A, _jax_literal(2)])
    name = f === rk_try_cholesky_lower ? "rk_try_cholesky_lower" : "rk_cholesky_lower"
    _jax_call(ctx, _runtime_check,
        [_jax_call(ctx, ==, [n, m]),
         _PyVal(repr(name * " needs a square matrix"), ArgumentError)])
    host = _jax_known(ctx, A)
    api = host ? "np" : "jnp"
    dtype = host ? _host_dtype(eltype(T)) : _jax_dtype(eltype(T))
    code = api * ".asarray(" * A.code * ", dtype=" * dtype * ")"
    extent = ""
    if ctx.host === nothing && !isempty(A.extent)
        # The two stored axes can have different capacities although their
        # valid square block has one size. Extend storage, never source code.
        width = _jax_bind!(ctx, :width, _PyVal("max(" * A.code * ".shape)", Int, true))
        code = "jnp.pad(" * code * ", ((0, " * width.code * " - " * A.code *
               ".shape[0]), (0, " * width.code * " - " * A.code * ".shape[1])))"
        mask = _jax_bind!(ctx, :valid_rows,
            _PyVal("jnp.arange(" * width.code * ") < " * n.code, Vector{Bool}))
        code = "jnp.where(" * mask.code * "[:, None] & " * mask.code *
               "[None, :], " * code * ", jnp.eye(" * width.code * ", dtype=" * dtype * "))"
        extent = n.code
    end
    (; matrix = code, T, host, extent)
end
function _jax_cholesky_code!(ctx::_JaxContext, matrix::AbstractString, host::Bool)
    host || return "jnp.linalg.cholesky(" * matrix * ", symmetrize_input=False)"
    _host_helper!(ctx, "_rk_cholesky_lower", _HOST_CHOLESKY_LOWER) * "(" * matrix * ")"
end
function _jax_positive_pivots(factor::AbstractString, host::Bool)
    api = host ? "np" : "jnp"
    _PyVal(api * ".all(" * api * ".diagonal(" * factor * ") > 0)", Bool, host)
end

# The value form decides success from a factorization without a derivative,
# then factors the matrix, or an identity where that failed. JAX's Cholesky
# derivative divides by the factor, so selecting the result alone would send
# NaN to `A` from a lane that failed and whose factor the program never used.
function _jax_function_call(ctx::_JaxContext, f::typeof(rk_try_cholesky_lower), args::Vector{_PyVal})
    result = _jax_return_type(f, [a.T for a in args])
    (; matrix, T, host, extent) = _jax_cholesky_operand!(ctx, f, args, fieldtype(result, 1))
    padded = isempty(extent) ? 0 : 3
    if host
        L = _jax_bind!(ctx, :factor, _PyVal(_jax_cholesky_code!(ctx, matrix, true), T, true))
        ok = _jax_bind!(ctx, :factored, _jax_positive_pivots(L.code, true))
        code = L.code * " if " * ok.code * " else np.tril(np.full_like(" * L.code * ", np.nan))"
        L = _jax_bind!(ctx, :factor, _PyVal("(" * code * ")", T, true))
        return _jax_record_value((L, ok), result)
    end
    A = _jax_bind!(ctx, :matrix, _PyVal(matrix, T, false, extent, "", padded))
    probe = _jax_cholesky_code!(ctx, "jax.lax.stop_gradient(" * A.code * ")", false)
    ok = _jax_bind!(ctx, :factored, _jax_positive_pivots(probe, false))
    safe = "jnp.where(" * ok.code * ", " * A.code * ", jnp.eye(" * A.code * ".shape[0], dtype=" * A.code * ".dtype))"
    L = _jax_bind!(ctx, :factor, _PyVal(_jax_cholesky_code!(ctx, safe, false), T, false, extent, "", padded))
    code = "jnp.where(" * ok.code * ", " * L.code * ", jnp.tril(jnp.full_like(" * L.code * ", jnp.nan)))"
    L = _jax_bind!(ctx, :factor, _PyVal(code, T, false, extent, "", padded))
    _jax_record_value((L, ok), result)
end

_jax_triangular_system(args) = length(args) == 2 && args[1].T isa Type &&
    args[1].T <: Union{LowerTriangular,UpperTriangular} && _jax_rank(args[2].T) in (1, 2)
_jax_function_call(ctx::_JaxContext, ::typeof(\), args::Vector{_PyVal}) =
    _jax_triangular_system(args) ? _jax_triangular_solve(ctx, \, args) :
    _jax_traceable_or_lowered(ctx, \, args)
function _jax_function_call(ctx::_JaxContext, f::typeof(rk_try_triangular_solve), args::Vector{_PyVal})
    _jax_triangular_system(args) || _jax_error("`", f, "` needs a `LowerTriangular` or `UpperTriangular` ",
        "matrix and a vector or matrix", _jax_where(ctx))
    _jax_triangular_solve(ctx, f, args)
end

# `L \ b`, whose zero pivot is a runtime check, and `rk_try_triangular_solve`,
# which returns whether the diagonal has no zero or NaN beside the solution.
function _jax_triangular_solve(ctx::_JaxContext, f, args::Vector{_PyVal})
    L, b = args
    # One _PyVal extent cannot describe independently padded rows and
    # columns. A padded RHS row axis shares L's extent by the size check.
    ctx.host === nothing && !isempty(L.extent) && _jax_padded_axes(b) == 2 &&
        L.extent != b.extent && _jax_error(
            "a triangular solve with independently padded rows and columns", _jax_where(ctx))
    n = _jax_function_call(ctx, size, [L, _jax_literal(1)])
    m = _jax_function_call(ctx, size, [b, _jax_literal(1)])
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr("triangular solve: incompatible dimensions"), DimensionMismatch)])
    factor, rhs = L.code, b.code
    if ctx.host === nothing && (!isempty(L.extent) || !isempty(b.extent))
        L = _jax_bind!(ctx, :factor, L)
        b = _jax_bind!(ctx, :rhs, b)
        factor = _jax_masked(L, "jnp.eye(" * L.code * ".shape[0], dtype=" * L.code * ".dtype)")
        rhs = _jax_masked(b, "0")
        width = L.code * ".shape[0]"
        padding = "(0, max(0, " * width * " - " * b.code * ".shape[0]))"
        _jax_rank(b.T) == 2 && (padding = "(" * padding * ", (0, 0))")
        rhs = "jnp.pad(" * rhs * ", " * padding * ")[:" * width * "]"
    end
    # Test the padded factor after its unused block has become an identity.
    ok = nothing
    if f === (\)
        # LAPACK's triangular solve throws on an exact zero pivot.
        _jax_call(ctx, _runtime_check, [_PyVal("jnp.all(jnp.diag(" * factor * ") != 0)", Bool),
            _PyVal(repr("triangular solve: singular matrix"), SingularException)])
    else
        # Solve an identity system where this one has no value, so that its
        # derivative, which divides by the pivots, stays finite there.
        factor = _jax_bind!(ctx, :factor, _PyVal(factor, L.T, L.static)).code
        ok = _jax_bind!(ctx, :solved, _jax_typed_result(Bool, [L],
            "jnp.all(jnp.abs(jnp.diag(" * factor * ")) > 0)"))
        factor = "jnp.where(" * ok.code * ", " * factor * ", jnp.eye(" * factor *
                 ".shape[0], dtype=" * factor * ".dtype))"
    end
    # SciPy promotes a Float32 factor and an integer RHS to Float64.
    # Julia solves in Float32. Promote both operands as Julia's solve does.
    T = _jax_return_type(\, [L.T, b.T])
    if _jax_is_array(T) && eltype(T) in (Float32, Float64)
        dtype = ", dtype=" * _jax_dtype(eltype(T)) * ")"
        eltype(L.T) == eltype(T) || (factor = "jnp.asarray(" * factor * dtype)
        eltype(b.T) == eltype(T) || (rhs = "jnp.asarray(" * rhs * dtype)
    end
    # SciPy's optional full-array finite check would read the unused triangle.
    lower = L.T <: LowerTriangular ? "True" : "False"
    code = "jax.scipy.linalg.solve_triangular(" * factor * ", " * rhs *
           ", lower=" * lower * ", check_finite=False)"
    ok === nothing || (code = "jnp.where(" * ok.code * ", " * code * ", jnp.nan)")
    result = _jax_typed_result(T, args, code)
    padded = _jax_padded_axes(b) | (isempty(L.extent) ? 0 : 1)
    x = _PyVal(result.code, result.T, result.static, result.extent, "", padded)
    ok === nothing && return x
    _jax_record_value((_jax_bind!(ctx, :solution, x), ok), Tuple{T,Bool})
end

# Materialize the logical symmetric matrix before passing it to a numerical
# operation. Selection also sends gradients back to the authoritative triangle.
function _jax_call_positional(ctx::_JaxContext, ::Type{Symmetric}, args::Vector{_PyVal})
    length(args) in (1, 2) && args[1].T isa Type && args[1].T !== Union{} &&
        args[1].T <: AbstractMatrix{<:Real} ||
        _jax_error("Symmetric needs a real matrix", _jax_where(ctx))
    A = _jax_bind!(ctx, :matrix, first(args))
    length(args) == 1 && A.T <: Symmetric && return A
    length(args) == 2 && A.T <: Union{Symmetric, Hermitian} &&
        _jax_error("checking the original triangle of an already wrapped matrix", _jax_where(ctx))
    half = length(args) == 1 ? :U : _jax_static_symbol(ctx, args[2])
    half in (:U, :L) || _jax_error("Symmetric triangle must be :U or :L", _jax_where(ctx))
    T = _jax_return_type(Symmetric, [a.T for a in args])
    n, m = (_jax_function_call(ctx, size, [A, _jax_literal(d)]) for d in (1, 2))
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr("Symmetric needs a square matrix"), DimensionMismatch)])
    api = _jax_known(ctx, A) ? "np" : "jnp"
    code = api * ".asarray(" * A.code * ")"
    if !isempty(A.extent)
        # A square logical block fits in the smaller of the two storage axes.
        width = _jax_bind!(ctx, :width, _PyVal("min(" * A.code * ".shape)", Int, true))
        code *= "[:" * width.code * ", :" * width.code * "]"
    end
    matrix = _jax_bind!(ctx, :matrix, _PyVal(code, A.T, A.static))
    indices = _jax_bind!(ctx, :axis, _PyVal(api * ".arange(" * matrix.code * ".shape[0])",
                                            Vector{Int}, A.static))
    cmp = half === :U ? " <= " : " >= "
    code = api * ".where(" * indices.code * "[:, None]" * cmp * indices.code * ", " *
           matrix.code * ", " * matrix.code * ".T)"
    _PyVal(code, T, A.static, A.extent, "", isempty(A.extent) ? 0 : 3)
end

function _jax_function_call(ctx::_JaxContext, f::Union{typeof(eigen),typeof(LinearAlgebra.eigvals)},
                            args::Vector{_PyVal})
    length(args) == 1 && only(args).T isa Type && only(args).T !== Union{} &&
        only(args).T <: Symmetric{<:Real} ||
        return _jax_traceable_or_lowered(ctx, f, args)
    A = _jax_bind!(ctx, :symmetric, only(args))
    isempty(A.extent) || _jax_error("a symmetric eigensolver cannot include padding in the spectrum",
                                    _jax_where(ctx))
    T = _jax_return_type(f, [A.T])
    E = eltype(T)
    E in (Float32, Float64) || _jax_error("`", f, "` with result type ", T, _jax_where(ctx))
    host = _jax_known(ctx, A)
    api = host ? "np" : "jnp"
    _jax_call(ctx, _runtime_check, [_PyVal(api * ".all(" * api * ".isfinite(" * A.code * "))", Bool, host),
        _PyVal(repr("matrix contains Infs or NaNs"), ArgumentError)])
    dtype = host ? _host_dtype(E) : _jax_dtype(E)
    op = f === eigen ? "eigh" : "eigvalsh"
    matrix = api * ".asarray(" * A.code * ", dtype=" * dtype * ")"
    result = _PyVal(api * ".linalg." * op * "(" * matrix *
                    (host ? ")" : ", symmetrize_input=False)"), T, host)
    # A derivative cut can read both fields several times.
    f === eigen ? _jax_bind!(ctx, :eigenpairs, result) : result
end

# The thin factorization, held as Julia's fields `U`, `S` and `Vt`. Signs are
# each library's own.
function _jax_function_call(ctx::_JaxContext, ::typeof(LinearAlgebra.svd), args::Vector{_PyVal})
    length(args) == 1 && only(args).T isa Type && only(args).T !== Union{} &&
        only(args).T <: AbstractMatrix{<:Union{Float32,Float64,Integer}} ||
        return _jax_traceable_or_lowered(ctx, LinearAlgebra.svd, args)
    A = _jax_bind!(ctx, :matrix, only(args))
    isempty(A.extent) || _jax_error("the singular values of a padded matrix with a variable extent",
                                    _jax_where(ctx))
    # Julia gives a `Vt` of another shape there.
    rows, cols = (_jax_dim_code(ctx, A, d) for d in (1, 2))
    _jax_call(ctx, _runtime_check, [_PyVal("(" * rows * " != 0 or " * cols * " == 0)", Bool, true),
        _PyVal(repr("svd needs a row for nonempty columns"), ArgumentError)])
    T = _jax_return_type(LinearAlgebra.svd, [A.T])
    T <: LinearAlgebra.SVD && eltype(T) in (Float32, Float64) ||
        return _jax_traceable_or_lowered(ctx, LinearAlgebra.svd, args)
    host = _jax_known(ctx, A)
    api = host ? "np" : "jnp"
    _jax_call(ctx, _runtime_check, [_PyVal(api * ".all(" * api * ".isfinite(" * A.code * "))", Bool, host),
        _PyVal(repr("matrix contains Infs or NaNs"), ArgumentError)])
    matrix = api * ".asarray(" * A.code * ", dtype=" * (host ? _host_dtype : _jax_dtype)(eltype(T)) * ")"
    _jax_bind!(ctx, :singular, _PyVal(api * ".linalg.svd(" * matrix * ", full_matrices=False)", T, host))
end

function _jax_function_call(ctx::_JaxContext, ::typeof(LinearAlgebra.diag), args::Vector{_PyVal})
    length(args) == 1 && _jax_rank(args[1].T) == 2 ||
        return _jax_traceable_or_lowered(ctx, LinearAlgebra.diag, args)
    A = only(args)
    result = _jax_result(LinearAlgebra.diag, args, "jnp.diag(" * A.code * ")")
    extent = if ctx.host === nothing && !isempty(A.extent)
        n = _jax_function_call(ctx, size, [A, _jax_literal(1)])
        m = _jax_function_call(ctx, size, [A, _jax_literal(2)])
        n.code == m.code ? n.code : "jnp.minimum(" * n.code * ", " * m.code * ")"
    else
        ""
    end
    _host_detached(ctx, A, _PyVal(result.code, result.T, result.static, extent))
end

function _jax_function_call(ctx::_JaxContext, ::typeof(LinearAlgebra.diagm), args::Vector{_PyVal})
    length(args) == 1 && _jax_rank(args[1].T) == 1 ||
        return _jax_traceable_or_lowered(ctx, LinearAlgebra.diagm, args)
    result = _jax_result(LinearAlgebra.diagm, args, "jnp.diag(" * only(args).code * ")")
    _PyVal(result.code, result.T, result.static, result.extent, "", isempty(result.extent) ? 0 : 3)
end

# The native body's companions of Base's `*` and concatenations compute what
# those do (core.jl). A kernel called in an arm of a branch is read as that body.
for (native, f) in ((_native_mul, *), (_native_vcat, vcat), (_native_hcat, hcat), (_native_hvcat, hvcat))
    @eval _jax_function_call(ctx::_JaxContext, ::typeof($native), args::Vector{_PyVal}) =
        _jax_function_call(ctx, $f, args)
end
# A transposed padded matrix is padded along the swapped axes.
for f in (adjoint, transpose)
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        x = args[1]
        ndims(x.T) == 1 && return _jax_result($f, args, x.code)
        v = _jax_result($f, args, "jnp.transpose(" * x.code * ")")
        m = ndims(x.T) == 2 ? _jax_padded_like(x) : 0
        _PyVal(v.code, v.T, v.static, v.extent, v.limit, (m & 1) << 1 | (m & 2) >> 1)
    end
end
function _jax_function_call(ctx::_JaxContext, ::typeof(^), args::Vector{_PyVal})
    _jax_error("a matrix power has no JAX translation", _jax_where(ctx))
end
# `permutedims` reorders axes (a vector becomes a one-row matrix); a
# permutation is a static tuple of 1-based axes.
function _jax_function_call(ctx::_JaxContext, ::typeof(permutedims), args::Vector{_PyVal})
    x = args[1]
    R = _jax_rank(x.T)
    E = _jax_eltype(x.T)
    if length(args) == 1
        R == 1 && return _host_detached(ctx, x, _PyVal(_py_atom(x.code) * "[None, :]", Matrix{E}, false,
                                x.extent, "", isempty(x.extent) ? 0 : 2))
        if R == 2
            source = _jax_adjoint_vector(x.T) ? _py_atom(x.code) * "[None, :]" : x.code
            m = _jax_padded_axes(x)
            return _host_detached(ctx, x, _PyVal("jnp.transpose(" * source * ")", Matrix{E}, false,
                                                 x.extent, "", (m & 1) << 1 | (m & 2) >> 1))
        end
        _jax_error("`permutedims` of a rank-", R, " array without a permutation", _jax_where(ctx))
    end
    perm = args[2]
    _jax_known(ctx, perm) && perm.T isa Type && perm.T <: NTuple{R,Integer} ||
        _jax_error("`permutedims` by a permutation that is not a static tuple", _jax_where(ctx))
    axes = "tuple(a - 1 for a in " * perm.code * ")"
    source = _jax_adjoint_vector(x.T) ? _py_atom(x.code) * "[None, :]" : x.code
    code = "jnp.transpose(" * source * ", " * axes * ")"
    isempty(x.extent) && return _host_detached(ctx, x, _PyVal(code, Array{E,R}))
    padded = _jax_padded_axes(x)
    padded == (1 << R) - 1 && return _PyVal(code, Array{E,R}, false, x.extent, "", padded)
    order = _jax_integer_tuple_literals(perm)
    order === nothing && _jax_error("reordering padded axes needs a literal permutation", _jax_where(ctx))
    permuted = sum(((padded >> (k - 1)) & 1) << (i - 1) for (i, k) in enumerate(order))
    _PyVal(code, Array{E,R}, false, x.extent, "", permuted)
end
# `eachrow(M)` / `eachcol(M)`: a matrix's slices, one per entry, as a plate's
# collection. The slices are the matrix's leading axis (rows) or its
# transpose's (columns), so the plate's `jax.vmap` hands each cell one slice.
function _jax_function_call(ctx::_JaxContext, f::Union{typeof(eachrow),typeof(eachcol)},
                            args::Vector{_PyVal})
    length(args) == 1 && _jax_rank(args[1].T) == 2 ||
        _jax_error("`", f, "` of a value that is not one matrix has no JAX translation",
                   _jax_where(ctx))
    x = only(args)
    code = f === eachrow ? x.code : "jnp.transpose(" * x.code * ")"
    _PyVal(code, Vector{Vector{_jax_eltype(x.T)}})
end
function _jax_function_call(ctx::_JaxContext, ::typeof(/), args::Vector{_PyVal})
    _jax_error("a matrix division has no JAX translation", _jax_where(ctx))
end

# A tuple of numbers that a reduction takes as its collection
# (`logsumexp((a, b))`, `maximum((a, b))`, `sum((x, n))`), as the code of one
# array of the entries' promoted type (`float` of it for `float = true`), as a
# vector literal `[a, b]` is: `jax.numpy` reductions refuse a Python tuple.
# The tuple's type fixes how many entries it stacks. Any other value (an
# array, a tuple of arrays, whose Julia reductions differ) gives `nothing`.
function _jax_tuple_array_code(x::_PyVal; float::Bool = false)
    T = x.T
    T isa Type && T <: Union{Tuple,NamedTuple} && isconcretetype(T) && fieldcount(T) > 0 &&
        all(F -> F <: Number, fieldtypes(T)) || return nothing
    E = promote_type(fieldtypes(T)...)
    "jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(float ? Base.float(E) : E) * ")"
end
# The code of a reduction's collection: a numeric tuple's array, else its own.
_jax_collection_code(x::_PyVal; float::Bool = false) =
    something(_jax_tuple_array_code(x; float), x.code)

# A vector of numerical arrays stored as dense rows, one array per entry of
# the leading axis: a `map` or a buffer's assigned rows (`_JaxDenseRows`),
# or an earlier plate's cells that fill their stored rows; `nothing` for
# rows with lengths of their own.
function _jax_dense_rows(ctx::_JaxContext, v::_PyVal)
    _jax_ragged(v.T) || return nothing
    _jax_slots(v) && return _jax_slots_rows(ctx, v)
    v.origin isa _JaxDenseRows && return v
    _jax_full_rows(ctx, v) && return _jax_with_origin(_jax_without_lengths(v), _JaxDenseRows())
    nothing
end
# `sum` of a vector of arrays, Julia's `+` of its entries: the sum along the
# leading axis of their dense rows, over the valid entries of a padded
# vector. Julia refuses an empty collection without `init`, and so does the
# module, at run time when the number of entries is data.
function _jax_rows_sum(ctx::_JaxContext, x::_PyVal)
    rows = _jax_dense_rows(ctx, x)
    rows === nothing &&
        _jax_error("`sum` of a vector of arrays whose entries have lengths of their own",
                   _jax_where(ctx))
    n = _jax_function_call(ctx, length, [rows])
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
        _PyVal(repr("ArgumentError: reducing over an empty collection is not allowed"),
               ArgumentError)])
    E = eltype(rows.T)
    code = rows.code
    if !isempty(rows.extent)
        r = ndims(E)
        code = "jnp.where(" * _jax_mask(rows) * "[:" * ", None"^r * "], " * code * ", 0)"
    end
    # Julia adds two `Bool` arrays as integers.
    _PyVal("jnp.sum(" * code * ", axis=0)", Array{eltype(E) === Bool ? Int : eltype(E),ndims(E)})
end
# A total integer reduction of an entire prepared dense array can cross the
# same host boundary as a prepared integer scalar. Keep arithmetic traced;
# only a use needing a static integer (a range, size, etc.) requests its host
# value through the existing scalar-demand pass. Selected rows and padded
# arrays are not the whole prepared value and keep their usual translation.
function _jax_prepared_integer_reduction(ctx::_JaxContext, f, x::_PyVal)
    o = x.origin
    ctx.host === nothing && o isa _JaxOrigin && o.position === nothing &&
        isempty(o.path) && isempty(x.extent) && o.offset == "0" && o.scale == "1" &&
        x.T isa Type && x.T <: AbstractArray{<:Integer} || return nothing
    T = _jax_return_type(f, Any[x.T])
    T isa Type && T <: Integer || return nothing
    dtype = _host_dtype(T)
    kind = f === sum ? :integer_sum : :integer_prod
    key = _jax_prepared_bound!(ctx, kind, o.key, dtype)
    if _jax_static_leaf(T, key, ctx.mod.static_scalars)
        return _PyVal(key, T, true)
    end
    push!(ctx.mod.dynamic_scalars, key)
    result = _jax_result(f, [x], (f === sum ? "jnp.sum(" : "jnp.prod(") * x.code * ")")
    _jax_scalar_result(result, [key])
end

# A mapped reduction without an initial value still needs an element for a
# general function. Skipping its body on an empty input must not turn
# `sum(f, x)` into `sum(f.(x))`.
function _jax_reduction_entries(ctx, f, x)
    before = ctx.mod.trace_raises
    mapped = _jax_broadcast(ctx, f, [x])
    if ctx.host === nothing && ctx.mod.trace_raises != before && _jax_unpadded_array(mapped)
        mapped = _jax_bind!(ctx, :entries, mapped)
        _jax_generator_nonempty!(ctx, mapped, (), "")
    end
    mapped
end

function _jax_function_call(ctx::_JaxContext, ::typeof(sum), args::Vector{_PyVal})
    prepared = length(args) == 1 ? _jax_prepared_integer_reduction(ctx, sum, args[1]) : nothing
    prepared === nothing || return prepared
    if length(args) == 1 && _jax_rank(args[1].T) == 1 && _jax_ragged(args[1].T)
        ctx.host !== nothing && isempty(args[1].extent) && return _host_sum_arrays(ctx, args[1])
        return _jax_rows_sum(ctx, args[1])
    end
    # Fixed structural lag windows reduce a numeric tuple, of mixed element
    # types too. Tuples of arrays have different Julia sum semantics.
    stacked = length(args) == 1 ? _jax_tuple_array_code(args[1]) : nothing
    stacked === nothing || return _jax_result(sum, args, "jnp.sum(" * stacked * ")")
    if length(args) == 1 && !isempty(args[1].extent) && _jax_rank(args[1].T) == 1
        x = args[1]
        if ctx.host === nothing && ctx.mod.layout === :chains
            _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
            return _PyVal("_rk_chain_sum(" * x.code * ", " * x.extent * ")", _jax_reduced_type(sum, eltype(x.T)))
        end
        return _PyVal("jnp.sum(jnp.where(" * _jax_mask(x) * ", " * x.code * ", " *
                      _jax_reduction_identity(sum, x, "0.0") * "))", _jax_reduced_type(sum, eltype(x.T)))
    end
    # A padded array of rank two or more: its valid entries, along each
    # padded axis.
    length(args) == 1 && !isempty(args[1].extent) && _jax_is_array(args[1].T) &&
        !_jax_ragged(args[1].T) &&
        return _PyVal("jnp.sum(" * _jax_padded_reduced(ctx, sum, args[1],
                          _jax_reduction_identity(sum, args[1], "0.0")) * ")",
                      _jax_reduced_type(sum, eltype(args[1].T)))
    length(args) == 1 && return _jax_result(sum, args, "jnp.sum(" * args[1].code * ")")
    length(args) == 2 && _jax_fixed_tuple_type(args[2]) !== nothing &&
        return _jax_tuple_fold(ctx, sum, _jax_function_of(args[1]), args[2], nothing)
    length(args) == 2 && _jax_is_array(args[2].T) || _jax_error("this `sum` call", _jax_where(ctx))
    mapped = _jax_reduction_entries(ctx, _jax_function_of(args[1]), args[2])
    # A row function can itself return an array. Reduce its results along
    # their outer axis, with the lengths of those results.
    _jax_ragged(args[2].T) && return _jax_function_call(ctx, sum, [mapped])
    # `f` of a padded array's padding is not part of the sum.
    R = _jax_reduced_type(sum, eltype(mapped.T))
    masked = _PyVal(mapped.code, mapped.T, false, args[2].extent, "", _jax_padded_axes(args[2]))
    _PyVal("jnp.sum(" * _jax_padded_reduced(ctx, sum, masked, "0") * ")", R)
end
# The type of a tuple value whose length its type fixes (a Vararg formal's
# trailing arguments, a tuple literal, a record, whose fields Julia reads and
# folds as a tuple's), also one holding a function, or `nothing`.
function _jax_fixed_tuple_type(v::_PyVal)
    T = v.T isa _JaxAggregate ? v.T.T : v.T
    T isa Type && T <: Union{Tuple,NamedTuple} && isconcretetype(T) ? T : nothing
end
# `sum`/`prod` of such a tuple, `t[; init]` or `g, t[; init]`: each element
# (or `g` of it) combined in order from `init` with `add_sum`/`mul_prod`, as
# Julia folds a tuple, so an empty tuple gives `init` itself and small
# integers widen as Julia's do. The fold follows the tuple's fixed length, as
# `afoldl` folds a fixed argument list, never a data length; `g = nothing`
# reads each element itself.
function _jax_tuple_fold(ctx::_JaxContext, f, g, t::_PyVal, init)
    op = f === sum ? Base.add_sum : Base.mul_prod
    n = fieldcount(_jax_fixed_tuple_type(t))
    # Read a tuple expression's elements from one binding, not one copy each.
    n > 1 && (t = _jax_bind!(ctx, :values, t))
    total = init
    for k in 1:n
        v = _jax_tuple_element(ctx, t, _PyVal(string(k), Int, true))
        g === nothing || (v = _jax_call(ctx, g, [v]))
        # `sum((true,))` is the integer 1.
        total = total !== nothing ? _jax_call(ctx, op, [total, v]) :
            f === sum && v.T === Bool ? _jax_call(ctx, +, [v]) : v
    end
    total === nothing && _jax_error("`", f, "` of an empty tuple without `init`", _jax_where(ctx))
    total
end
# Raise Julia's error where the padded `x` has no entry: its storage has one
# for the longest row, which a reduction or a read would take for a value.
function _jax_nonempty_check!(ctx::_JaxContext, x::_PyVal, message::AbstractString, @nospecialize(E))
    ctx.host === nothing && !isempty(x.extent) || return nothing
    n = _jax_function_call(ctx, length, [x])
    mark = length(ctx.scope.lines)
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]), _PyVal(repr(message), E)])
    _jax_unless_cell_verdict!(ctx, mark, () -> _jax_nonempty_proof(ctx, n))
    nothing
end
# Raise Julia's error where two vectors, one of them padded, have different lengths.
function _jax_equal_lengths_check!(ctx::_JaxContext, f, a::_PyVal, b::_PyVal)
    ctx.host === nothing && all(v -> _jax_is_array(v.T) && _jax_rank(v.T) == 1 || _jax_adjoint_vector(v.T), (a, b)) &&
        !(isempty(a.extent) && isempty(b.extent)) || return nothing
    size_of(v) = isempty(v.extent) ? _PyVal(_py_atom(v.code) * ".shape[0]", Int, true) : _PyVal(v.extent, Int)
    n, m = size_of(a), size_of(b)
    n.code == m.code && return nothing
    mark = length(ctx.scope.lines)
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr("$f: the vectors have different lengths"), DimensionMismatch)])
    _jax_unless_cell_verdict!(ctx, mark, () -> _jax_equal_sizes_proof(ctx, n, m))
    nothing
end
# Julia's isless order as sortable integer keys, shared with host preparation.
# Use the float's actual width so float32 modules work with x64 disabled.
const _JAX_ORDER_KEY = """
def _rk_order_key(x):
    x = jnp.asarray(x)
    if x.dtype.kind != "f":
        return x
    bits = x.view(f"i{x.dtype.itemsize}")
    mask = jnp.iinfo(bits.dtype).max
    keys = jnp.where(bits < 0, bits ^ mask, bits)
    return jnp.where(jnp.isnan(x), mask, keys)
"""

function _jax_function_call(ctx::_JaxContext, ::typeof(argmax), args::Vector{_PyVal})
    length(args) == 1 && _jax_rank(args[1].T) == 1 && eltype(args[1].T) <: _JaxBranchReal ||
        return _jax_traceable_or_lowered(ctx, argmax, args)
    x = _jax_bind!(ctx, :values, only(args))
    n = _jax_function_call(ctx, length, [x])
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
        _PyVal(repr("argmax of an empty vector is undefined"), ArgumentError)])

    # Padding follows the valid prefix. Repeating its first value cannot
    # change the first maximum, even when every valid value is -Inf or NaN.
    keys = _jax_padded_reduced(ctx, argmax, x, x.code * "[0]")
    if !(eltype(x.T) <: Integer)
        helper = _jax_known(ctx, x) ? _host_helper! : _jax_helper!
        keys = helper(ctx, "_rk_order_key", _JAX_ORDER_KEY) * "(" * keys * ")"
    end
    # JAX traces inactive arms too. Avoid staging argmax on a zero-width
    # buffer there; the check above raises if the empty reduction is taken.
    index = "jnp.argmax(" * keys * ") + 1"
    ctx.traced_branches > 0 && (index = _py_conditional(index, "len(" * x.code * ")", "1"))
    _jax_typed_result(Int, [x], index)
end
# Use the integer width JAX actually gives the operand. iinfo returns a
# Python int, so type the bound too: an unsigned maximum can exceed the
# largest signed integer JAX accepts as a Python scalar.
function _jax_integer_extremum(ctx, f, name, x)
    x = _jax_bind!(ctx, :entries, x)
    E = _jax_eltype(x.T)
    neutral = if E === Bool
        f === maximum ? "False" : "True"
    else
        dtype = _jax_fresh(ctx, :dtype)
        _jax_emit!(ctx, dtype * " = jnp.result_type(" * x.code * ")")
        field = f === maximum ? "min" : "max"
        _jax_bind!(ctx, :identity, _PyVal("$dtype.type(jnp.iinfo($dtype).$field)", E, true)).code
    end
    operand = _jax_padded_reduced(ctx, f, x, neutral)
    if x.origin isa _JaxOrigin
        # A reduction of prepared entries is bounded by the same dataset's
        # extremes, including when x is one row of ragged data.
        n = _jax_function_call(ctx, length, [x])
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
            _PyVal(repr("reducing over an empty collection is not allowed"), ArgumentError)])
        return _PyVal(name * "(" * operand * ", initial=" * neutral * ")", E,
                      isempty(x.extent) && x.static, "", _jax_entry_bound(ctx, x.origin, true))
    end
    _jax_nonempty_check!(ctx, x, "reducing over an empty collection is not allowed", ArgumentError)
    _PyVal(name * "(" * operand * ")", E)
end
for (f, name, neutral) in ((prod, "jnp.prod", "1.0"), (maximum, "jnp.max", "-jnp.inf"),
                           (minimum, "jnp.min", "jnp.inf"))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        $f === prod && length(args) == 2 && _jax_fixed_tuple_type(args[2]) !== nothing &&
            return _jax_tuple_fold(ctx, prod, _jax_function_of(args[1]), args[2], nothing)
        if length(args) == 2 && _jax_is_array(args[2].T) && !_jax_ragged(args[2].T)
            # `f` of each entry, then the reduction of those values; `f` of a
            # padded array's padding is not part of it, as for `sum(f, x)`.
            x = args[2]
            g = _jax_function_of(args[1])
            mapped = _jax_reduction_entries(ctx, g, x)
            masked = _PyVal(mapped.code, mapped.T, false, x.extent, "", _jax_padded_axes(x))
            if $f === maximum && (g === abs || g === abs2) && _jax_eltype(mapped.T) <: AbstractFloat
                # Julia's `maximum` of `abs` or `abs2` over no entries is zero
                # (`Base.mapreduce_empty`); over entries, which are not below
                # zero, a zero `initial` leaves it unchanged.
                code = isempty(x.extent) ? mapped.code : _jax_padded_reduced(ctx, maximum, masked, "0.0")
                return _PyVal("jnp.max(" * code * ", initial=0.0)", eltype(mapped.T))
            end
            return _jax_function_call(ctx, $f, [masked])
        end
        length(args) == 1 || _jax_error("this `", $f, "` call", _jax_where(ctx))
        x = args[1]
        if $f === prod
            prepared = _jax_prepared_integer_reduction(ctx, prod, x)
            prepared === nothing || return prepared
        end
        if $f !== prod && _jax_integer_data(x.T) && x.origin isa _JaxCellData
            o = x.origin
            throw(_CellHostNeeded(o.plate, o.recipe, JAXEmissionError(
                "an integer reduction needs prepared entry bounds" * _jax_where(ctx))))
        end
        if $f !== prod && x.T isa Type && _jax_eltype(x.T) <: Integer &&
                (!isempty(x.extent) || x.origin isa _JaxOrigin)
            return _jax_integer_extremum(ctx, $f, $name, x)
        end
        $f === prod || _jax_nonempty_check!(ctx, x, "reducing over an empty collection is not allowed",
                                            ArgumentError)
        isempty(x.extent) && return _jax_result($f, args, $name * "(" * _jax_collection_code(x) * ")")
        _PyVal($name * "(" * _jax_padded_reduced(ctx, $f, x, _jax_reduction_identity($f, x, $neutral)) *
               ")", _jax_reduced_type($f, eltype(x.T)))
    end
end
# `div(a, b)` of integers truncates toward zero, as Julia's does (lowered
# code reaches it as `checked_sdiv_int`): Python integers when both are
# known while tracing, else `jax.lax.div`.
function _jax_function_call(ctx::_JaxContext, ::typeof(div), args::Vector{_PyVal})
    length(args) == 2 && all(a -> a.T isa Type && a.T <: Integer, args) ||
        return _jax_traceable_or_lowered(ctx, div, args)
    a, b = args
    _jax_integer_divisor!(ctx, div, a, b)
    R = _jax_return_type(div, Any[a.T, b.T])
    _jax_fixed_integer(R) || (R = Int)
    if _jax_known(ctx, a) && _jax_known(ctx, b)
        code = "(abs(" * a.code * ") // abs(" * b.code * ") * (1 if (" * a.code * " >= 0) == (" *
               b.code * " >= 0) else -1))"
        return _PyVal(code, R, true)
    end
    ctx.host === nothing || _jax_error("`div` of host values that are not known", _jax_where(ctx))
    W = _jax_division_type(a, b)
    W === nothing && return _PyVal(_jax_signed_division(ctx, div, a, b, R), R)
    _jax_as_integer(ctx, _PyVal("jax.lax.div(jnp.asarray(" * a.code * ", dtype=" * _jax_dtype(W) *
                                "), jnp.asarray(" * b.code * ", dtype=" * _jax_dtype(W) * "))", W), R)
end

# `x in t` for a scalar `x` and a tuple of scalars `t`: Python's `in` when
# both are known while tracing (a shape test `size(x, 1) in (1, K)` decides
# then), else `jnp.isin`.
function _jax_function_call(ctx::_JaxContext, ::typeof(in), args::Vector{_PyVal})
    length(args) == 2 || return _jax_traceable_or_lowered(ctx, in, args)
    x, t = args
    scalar(T) = T isa Type && (T <: Number || T === Char)
    t.T isa Type && t.T <: Tuple && !(t.T <: NamedTuple) && isconcretetype(t.T) &&
        scalar(x.T) && all(i -> scalar(fieldtype(t.T, i)), 1:fieldcount(t.T)) ||
        return _jax_traceable_or_lowered(ctx, in, args)
    (x.T === Char || Char in fieldtypes(t.T)) &&
        !(x.T === Char && all(==(Char), fieldtypes(t.T))) &&
        return _jax_traceable_or_lowered(ctx, in, args)
    m = match(r"^\((-?[0-9]+(?:, -?[0-9]+)*),?\)$", t.code)
    _jax_int_literal(x) && m !== nothing &&
        return _jax_literal(parse(Int, x.code) in parse.(Int, split(m.captures[1], ", ")))
    _jax_known(ctx, x) && _jax_known(ctx, t) &&
        return _PyVal("(" * x.code * " in " * t.code * ")", Bool, x.static && t.static)
    ctx.host === nothing || _jax_error("`in` of host values that are not known", _jax_where(ctx))
    _PyVal("jnp.isin(" * x.code * ", jnp.asarray(" * t.code * "))", Bool)
end

# A matrix literal of numbers (`[a b; c d]`, lowered `hvcat((2, 2), a, b, c, d)`)
# with a literal row shape.
function _jax_function_call(ctx::_JaxContext, ::typeof(hvcat), args::Vector{_PyVal})
    m = match(r"^\(([0-9]+(?:, [0-9]+)*),?\)$", args[1].code)
    xs = args[2:end]
    m !== nothing && all(a -> a.T isa Type && a.T <: Number, xs) ||
        return _jax_traceable_or_lowered(ctx, hvcat, args)
    widths = parse.(Int, split(m.captures[1], ", "))
    allequal(widths) && sum(widths) == length(xs) ||
        _jax_error("`hvcat` with rows of unequal widths", _jax_where(ctx))
    xs = _jax_joined_integers(ctx, xs)
    rows = [xs[sum(widths[1:i-1]; init = 0)+1:sum(widths[1:i])] for i in eachindex(widths)]
    np = ctx.host === nothing ? "jnp." : "np."
    code = np * "array([" * join(("[" * join((x.code for x in r), ", ") * "]" for r in rows), ", ") * "])"
    _PyVal(code, Matrix{promote_type((x.T for x in xs)...)}, all(x -> x.static, xs))
end

# A recipe's computation through RK's stable algebraic rewrites
# (`stable_rewrites.jl`, on unless `simplify = false`), as native preparation
# rewrites its inlined body: the same rule catalogue, through the adapter every
# source-reading backend shares (`stable_recipes.jl`). Each input that a
# single-output recipe of this plan computed is bound to that recipe's
# expression, so a composition across statements (`v = exp(a)` read as
# `log(v)`) is found as native finds it, and the rewrite reads the producer's
# operand where this scope holds it. Returns the rewritten expression with the
# names and values it reads (the producers' operands appended) and the module
# its free names resolve in, or `nothing` when no rule applies. The helpers a
# rewrite introduces translate from their recorded sources.
function _jax_stable_rewrite(ctx::_JaxContext, p::Plan, recipe::Recipe, inputs)
    _simplify() || return nothing
    view = _stable_view(recipe)
    view === nothing && return nothing
    # A function's call over its inputs composes only with their definitions.
    _stable_rewrite(ctx, p, view, recipe.inputs, inputs; alone = !(recipe.op isa Function))
end
# The JAX scope chain answers the adapter's lookups (`stable_recipes.jl`).
Emission.translated_value(ctx::_JaxContext, g::Graph, v::Value) = _jax_find(ctx, g, v)
Emission.enclosing_value(ctx::_JaxContext, g::Graph, v::Value) = _jax_link(ctx, g, v)
Emission.translated_type(::_JaxContext, x) = _jax_argument_type(x)

# A dotted stable form (`_rk_one_minus_of.(1, logistic, x)`) broadcasts its
# numbers. An operand that carries no data, the function a rule matched or a
# literal power's `Val`, is the same in every element's call: the form with
# those operands fixed is a function of the numeric ones, which broadcasts as
# any scalar function does. `fixed` holds each such operand in its place and
# `nothing` in a place left open.
struct _JaxStableForm{H,A<:Tuple} <: Function
    helper::H
    fixed::A
end
const _JaxStableHelper = Union{map(typeof, _RK_STABLE_HELPERS)...}
_jax_dataless(v::_PyVal) = v.T isa Type && v.T <: Union{Function,Val} &&
    Base.issingletontype(v.T)
# The helper's operands, `open` in the places left open; a fixed one as the
# translation carries a value of its type, which exists only while emitting.
function _jax_stable_form_operands(g::_JaxStableForm, open::Vector{_PyVal})
    rest = Iterators.Stateful(open)
    _PyVal[x === nothing ? popfirst!(rest) :
           _PyVal(x isa Function ? "<function " * string(_runtime_call(nameof, x)::Symbol) * ">" : "None",
                  Core.Typeof(x)) for x in g.fixed]
end
function _jax_return_type(g::_JaxStableForm, argtypes)
    rest = Iterators.Stateful(argtypes)
    _jax_return_type(g.helper,
                     Any[x === nothing ? popfirst!(rest) : Core.Typeof(x) for x in g.fixed])
end
_jax_call_positional(ctx::_JaxContext, g::_JaxStableForm, args::Vector{_PyVal}) =
    _jax_call(ctx, g.helper, _jax_stable_form_operands(g, args))
nameof_or(g::_JaxStableForm) = nameof(g.helper)

# The stable forms each of whose stable methods is arithmetic of elementwise
# functions (`stable_rewrites.jl`): every helper but a kernel of a
# log-magnitude, whose declared form may branch, and the log-sum-exp of a
# whole array.
const _JaxElementwiseStableForm = Union{typeof(_rk_log_of),typeof(_rk_log_unit_of),typeof(_rk_log1p_of),
    typeof(_rk_log1p_neg_of),typeof(_rk_log_one_minus_of),typeof(_rk_one_minus_of),
    typeof(_rk_log_one_plus),typeof(_rk_log_one_plus_of),typeof(_rk_log_add_of),
    typeof(_rk_logit_of),typeof(_rk_log_odds_of),typeof(_rk_exp_log_of),
    typeof(_rk_minus_one_of),typeof(_rk_inv_of),typeof(_rk_div_by_of),typeof(_rk_div_by_unit_of),typeof(_rk_pow_of),
    typeof(_rk_sqrt_of),typeof(_rk_log_sigmoid),typeof(_rk_log1m_sigmoid)}
# Over real numbers, with the functions the rules name (`_rw_ref`), such a
# form runs its stable method, whose translation over the operands themselves
# acts on each element, as a dotted `exp` is `jnp.exp` of its array. Any other
# form is a scalar function vectorized over its operands.
function _jax_elementwise_call(ctx::_JaxContext, g::_JaxStableForm, args::Vector{_PyVal})
    literal = _jax_literal_power(ctx, g, args)
    literal === nothing || return literal
    ctx.host === nothing && g.helper isa _JaxElementwiseStableForm &&
        all(x -> x === nothing || x isa Union{_RwNonNegative,Val}, g.fixed) &&
        all(a -> a.T isa Type && a.T <: Real, args) || return nothing
    _jax_call_positional(ctx, g, args)
end

# A dotted literal integer power, `x .^ 2` (`literal_pow(^, x, Val(2))`), of a
# real number other than a `Bool`: the power of the operand itself, as a dotted
# power with a float exponent is (`x .^ 2.0`), not a scalar helper vectorized
# over it. Julia's methods multiply the operand (`x*x`, `x*x*x`), as `x ** n`
# does, and raise the reciprocal to a negative power (`i = inv(x); i*i`), so
# that is computed first: `x ** -2` would be `1 / (x*x)`. An integer base's
# negative literal power is a float (`2 .^ -2 == [0.25]`), so the base takes the
# result's float type first. A runtime negative exponent of an integer base
# raises instead (`_jax_power_code`); a literal one never does.
function _jax_literal_power(ctx::_JaxContext, g::_JaxStableForm, args::Vector{_PyVal})
    g.helper === Base.literal_pow && length(g.fixed) == 3 &&
        g.fixed[1] === (^) && g.fixed[2] === nothing && g.fixed[3] isa Val &&
        length(args) == 1 || return nothing
    n = only(typeof(g.fixed[3]).parameters)
    n isa Int || return nothing
    x = only(args)
    X = x.T
    X isa Type && isconcretetype(X) && X <: Real && !(X <: Bool) || return nothing
    E = _jax_return_type(g, Any[X])
    E isa Type && isconcretetype(E) && E <: Real || return nothing
    ctx.host === nothing || return _host_literal_power(ctx, x, X, E, n)
    base = X <: Integer && E <: AbstractFloat ?
        "jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(E) * ")" : x.code
    n < 0 && (base = _py_infix("/", ["1", base]))
    abs(n) == 1 && return _PyVal(base, E)
    _PyVal(_py_infix("**", [base, string(abs(n))]), E)
end

# RK's tie-exact `logsumexp` of a stable rewrite (`_rk_log_sum_of`), as
# `LogExpFunctions.logsumexp` translates.
_jax_function_call(ctx::_JaxContext, ::typeof(_rk_logsumexp), args::Vector{_PyVal}) =
    _jax_function_call(ctx, LogExpFunctions.logsumexp, args)
# `_rw_float(xs...)`: the float type of the operands' promotion, known while
# emitting.
_jax_function_call(ctx::_JaxContext, ::typeof(_rw_float), args::Vector{_PyVal}) =
    _PyVal("None", Type{float(promote_type((a.T for a in args)...))}, true)

# `merge(a, b)` of named tuples (tuples of their fields, in order): each
# field of the merged type from the last argument that has it.
function _jax_function_call(ctx::_JaxContext, ::typeof(merge), args::Vector{_PyVal})
    all(a -> a.T isa Type && a.T <: NamedTuple && isconcretetype(a.T), args) ||
        return _jax_traceable_or_lowered(ctx, merge, args)
    T = _jax_return_type(merge, Any[a.T for a in args])
    T isa Type && T <: NamedTuple && isconcretetype(T) ||
        _jax_error("`merge` of `", join((a.T for a in args), "`, `"), "`", _jax_where(ctx))
    fields = _vector(_PyVal, fieldnames(T)) do name
        a = args[findlast(a -> name in fieldnames(a.T), args)]
        _PyVal(_py_atom(a.code) * "[" * string(findfirst(==(name), fieldnames(a.T)) - 1) * "]",
               fieldtype(a.T, name))
    end
    _PyVal(_jax_tuple_code(fields), T)
end

function _jax_function_call(ctx::_JaxContext, ::typeof(vec), args::Vector{_PyVal})
    x = only(args)
    _jax_packed_matrix(x) && return _jax_packed_vector(x)
    (_jax_rank(x.T) == 1 || _jax_ragged(x.T)) && return x
    _jax_is_array(x.T) || _jax_error("`vec` of a `", x.T, "`", _jax_where(ctx))
    E = eltype(x.T)
    if ctx.host === nothing && _jax_columns(x.T)
        parts = _vector(k -> _jax_function_call(ctx, vec, [_jax_column(x, k)]), _PyVal,
                        eachindex(_jax_column_types(E)))
        return _PyVal(_jax_tuple_code(parts), Vector{E})
    end
    ctx.host === nothing && _jax_is_tuple(E) && return _jax_records_vec(ctx, x)
    isempty(x.extent) && return _PyVal("jnp.ravel(" * x.code * ", order=\"F\")", Vector{E})
    # An adjoint vector is stored as its vector, padded alike.
    _jax_adjoint_vector(x.T) && return _PyVal(x.code, Vector{E}, false, x.extent)
    # A padded array: its valid entries first, in Julia's column-major order
    # (a stable sort on validity), the number of them the extent, and the
    # last of them repeated as the padding, as a padded vector's is.
    _jax_padded_axes(x) == 0 && _jax_error("`vec` of a padded `", x.T,
        "` whose padded axes are not known", _jax_where(ctx))
    x = _jax_bind!(ctx, :padded, x)
    valid = _jax_fresh(ctx, :valid)
    _jax_emit!(ctx, valid * " = jnp.ravel(jnp.broadcast_to(" * _jax_padded_mask(x) * ", " *
                    x.code * ".shape), order=\"F\")")
    count = _jax_fresh(ctx, :count)
    _jax_emit!(ctx, count * " = jnp.sum(" * valid * ")")
    entries = _jax_fresh(ctx, :entries)
    _jax_emit!(ctx, entries * " = jnp.ravel(" * x.code * ", order=\"F\")[jnp.argsort(" *
                    "jnp.logical_not(" * valid * "), stable=True)]")
    # When every cell has zero rows there is no storage to pad. Even an
    # empty jnp.where would trace the read of the last entry.
    _PyVal("($entries if $entries.size == 0 else jnp.where(jnp.arange($entries.size) < " *
           "$count, $entries, $entries[$count - 1]))", Vector{E}, false, count)
end
# An array of records (tuples or named tuples) is stored as the tuple of its
# fields' arrays, the array's axes leading each (a plate's records over a
# matrix, `_JaxRecordLayout`), as a vector of records is with its one axis.
# `vec` and `reshape` of it reshape those leading axes of every field in
# Julia's column-major order, the records' field lengths alike, and keep the
# record structure. A padded array's `vec` takes its valid records first, in
# that order, the number of them its axis extent and the last of them
# repeated as the padding, as `vec` of a padded numerical array orders its
# entries.
const _JAX_RESHAPE_RECORDS = """
def _rk_reshape_records(records, rank, shape, order=None):
    # An array of records, the tuple of its fields' arrays with the array's
    # `rank` axes first, reshaped to `shape` (`None`: the remaining length)
    # in Julia's column-major order, each field's own axes kept; a vector's
    # records are then taken in `order`.
    def reshape(a):
        n = int(np.prod(a.shape[:rank]))
        known = int(np.prod([d for d in shape if d is not None]))
        if None in shape and known == 0:
            raise ValueError("DimensionMismatch: array size %d must be divisible by the product of the new dimensions %r" % (n, shape))
        dims = tuple(n // known if d is None else d for d in shape)
        a = jnp.reshape(a, dims + a.shape[rank:], order="F")
        return a if order is None else a[order]
    return jax.tree_util.tree_map(reshape, records)
"""
# `x` reshaped to the Python shape `shape` (`None` for a `Colon`), a device
# array of records; `order` takes a vector's records in that order.
function _jax_reshape_records!(ctx::_JaxContext, x::_PyVal, shape::AbstractString, N::Int;
                               order::AbstractString = "", count::AbstractString = "")
    helper = _jax_helper!(ctx, "_rk_reshape_records", _JAX_RESHAPE_RECORDS)
    call(code) = helper * "(" * code * ", " * string(_jax_rank(x.T)) * ", " * shape *
                 (isempty(order) ? "" : ", " * order) * ")"
    values = _jax_fresh(ctx, :records)
    _jax_emit!(ctx, values * " = " * call(x.code))
    lengths = ""
    if !isempty(x.extent)
        lengths = _jax_fresh(ctx, :record_lengths)
        _jax_emit!(ctx, lengths * " = " * call(x.extent))
    end
    origin = x.origin isa _JaxRecordLayout ?
        _JaxRecordLayout(x.origin.fields, count, isempty(count) ? 0 : 1) : nothing
    _PyVal(values, Array{eltype(x.T),N}, false, lengths, "", _jax_padded_fields(x), origin)
end
function _jax_records_vec(ctx::_JaxContext, x::_PyVal)
    layout = x.origin isa _JaxRecordLayout ? x.origin : nothing
    # Without a record layout an extent's axes are not known.
    layout === nothing && !isempty(x.extent) &&
        _jax_error("`vec` of a padded `", x.T, "` whose padded axes are not known", _jax_where(ctx))
    order = count = ""
    if layout !== nothing && !isempty(layout.axis_extent)
        axis = _jax_bind!(ctx, :axis, _jax_record_axis(x))
        mask = _jax_padded_mask(axis)
        mask === nothing && _jax_error("`vec` of a padded `", x.T,
            "` whose padded axes are not known", _jax_where(ctx))
        valid = _jax_fresh(ctx, :valid)
        _jax_emit!(ctx, valid * " = jnp.ravel(jnp.broadcast_to(" * mask * ", " * axis.code *
                        ".shape), order=\"F\")")
        count = _jax_fresh(ctx, :count)
        _jax_emit!(ctx, count * " = jnp.sum(" * valid * ")")
        order = _jax_fresh(ctx, :order)
        _jax_emit!(ctx, order * " = jnp.argsort(jnp.logical_not(" * valid * "), stable=True)")
        _jax_emit!(ctx, order * " = " * order * "[jnp.minimum(jnp.arange(" * order * ".shape[0]), " *
                        count * " - 1)]")
    end
    _jax_reshape_records!(ctx, x, "(None,)", 1; order, count)
end
# Julia reshapes in column-major order. A `Colon` dimension (`reshape(v, 1, :)`)
# is the remaining length, NumPy's `-1`. The dimensions may be one tuple
# (`reshape(v, size(w))`, `reshape(v, (1, :))`).
function _jax_function_call(ctx::_JaxContext, ::typeof(reshape), args::Vector{_PyVal})
    x, dims = args[1], args[2:end]
    # Records with a record layout keep their fields' lengths
    # (`_jax_reshape_records!`); only their own axis may not be padded.
    records = ctx.host === nothing && _jax_is_array(x.T) && _jax_is_tuple(eltype(x.T))
    padded = records && x.origin isa _JaxRecordLayout ? !isempty(x.origin.axis_extent) : !isempty(x.extent)
    packed = length(dims) == 1 && dims[1].T isa Type && dims[1].T <: Tuple
    types = packed ? (isconcretetype(dims[1].T) ? fieldtypes(dims[1].T) : nothing) :
        Tuple(_jax_is_colon(d) ? Colon : d.T for d in dims)
    types !== nothing && all(T -> T === Colon || T isa Type && T <: Integer, types) ||
        _jax_error("`reshape` with dimensions of types ",
                   packed ? string(dims[1].T) : "(" * join((string(d.T) for d in dims), ", ") * ")",
                   _jax_where(ctx))
    count(T -> T === Colon, types) <= 1 ||
        _jax_error("`reshape` with more than one `Colon` dimension (Julia raises a ",
                   "`DimensionMismatch`)", _jax_where(ctx))
    padded && return _jax_padded_reshape(ctx, x, dims, types)
    if records
        shape = packed ? dims[1].code : "(" * join((_jax_is_colon(d) ? "None" : d.code for d in dims), ", ") *
                                        (length(dims) == 1 ? ",)" : ")")
        return _jax_reshape_records!(ctx, x, shape, length(types))
    end
    # A tuple holds `:` as `None` (`_jax_value`).
    shape = !packed ? "(" * join((_jax_is_colon(d) ? "-1" : d.code for d in dims), ", ") *
                     (length(dims) == 1 ? ",)" : ")") :
        Colon in types ? "tuple(-1 if d is None else d for d in " * dims[1].code * ")" :
        dims[1].code
    _PyVal("jnp.reshape(" * x.code * ", " * shape * ", order=\"F\")",
           Array{eltype(x.T),length(types)})
end
function _jax_function_call(ctx::_JaxContext, ::typeof(LogExpFunctions.logsumexp), args::Vector{_PyVal})
    length(args) == 1 || _jax_error("this `logsumexp` call", _jax_where(ctx))
    x = args[1]
    # A traced value takes the module's `_rk_logsumexp`: `jsp.logsumexp`'s
    # derivative is NaN when every entry is -inf (see that helper). Host and
    # static values, never differentiated, keep SciPy's.
    name = !x.static && ctx.host === nothing ?
        _jax_helper!(ctx, "_rk_logsumexp", _JAX_PRELUDE["_rk_logsumexp"]) : "jsp.logsumexp"
    isempty(x.extent) || return _PyVal(name * "(" * _jax_padded_reduced(ctx, LogExpFunctions.logsumexp,
                                                                     x, "-jnp.inf") * ")", eltype(x.T))
    # A tuple of candidate log densities (`logsumexp((a, b))`) is one float
    # array: the helper's `jnp.max` refuses a tuple, and its `-inf` neutral
    # needs a float dtype.
    _jax_result(LogExpFunctions.logsumexp, args,
                name * "(" * _jax_collection_code(x; float = true) * ")")
end
function _jax_function_call(ctx::_JaxContext, ::typeof(_plate_repeated_logsumexp), args::Vector{_PyVal})
    x, counts = args
    name = _jax_helper!(ctx, "_rk_logsumexp", _JAX_PRELUDE["_rk_logsumexp"])
    _PyVal(name * "(" * _jax_masked(x, "-jnp.inf") * ", counts=" * _jax_masked(counts, "0") * ")",
           eltype(x.T))
end
function _jax_function_call(ctx::_JaxContext, ::typeof(length), args::Vector{_PyVal})
    x = only(args)
    x.T isa Type && x.T <: Number && return _jax_literal(1)
    ctx.host === nothing || return _host_length(ctx, x)
    _jax_refuse_listed(ctx, x)
    _jax_group_rows(x) && return _jax_integer_interval(
        _PyVal(x.field_extents[1], Int), "0", _py_atom(x.code) * ".shape[0]")
    _jax_outer_rows(x) && return isempty(x.extent) ?
        _PyVal((_jax_slots(x) ? _jax_slot_mask(x) : _py_atom(x.code)) * ".shape[0]", Int, true) :
        _PyVal(x.extent, Int, false, "", (_jax_slots(x) ? _jax_slot_mask(x) : _py_atom(x.code)) * ".shape[0]")
    if x.origin isa _JaxRecordLayout && _jax_is_array(x.T)
        axis = _jax_record_axis(x)
        sizes = [_jax_function_call(ctx, size, [axis, _PyVal(string(k), Int, true)])
                 for k in 1:ndims(x.T)]
        return foldl((a, b) -> _jax_call(ctx, *, [a, b]), sizes)
    end
    _jax_columns(x.T) && return _jax_function_call(ctx, length, [_jax_column(x, 1)])
    _jax_packed_matrix(x) && return _jax_function_call(ctx, length, [_jax_packed_vector(x)])
    if x.T isa Type && x.T <: AbstractMatrix{<:Number} && !_jax_vector_like(x.T) &&
       _jax_padded_axes(x) != 0
        sizes = [_jax_padded_size(ctx, x, [_jax_literal(k)]) for k in 1:ndims(x.T)]
        return foldl((a, b) -> _jax_call(ctx, *, [a, b]), sizes)
    end
    isempty(x.extent) || _jax_ragged(x.T) ||
        return _jax_integer_interval(
            _PyVal(x.extent, Int, false, "", _py_atom(x.code) * ".shape[0]"),
            "0", _py_atom(x.code) * ".shape[0]")
    _jax_ragged(x.T) && return _PyVal(_py_atom(x.code) * ".shape[0]", Int, true)
    x.T isa Type && x.T <: Union{Tuple,NamedTuple} && return _PyVal(string(fieldcount(x.T)), Int, true)
    _PyVal(_py_atom(x.code) * ".size", Int, true)
end
# `size(x, d)` of a literal dimension, or of one that is static while JAX traces
# (an integer a helper returns, `size(U, _slice_dims(o))`); a dimension that
# is data has no static shape entry.
function _jax_function_call(ctx::_JaxContext, ::typeof(size), args::Vector{_PyVal})
    x = args[1]
    length(args) == 1 && x.T isa Type && x.T <: Number && return _PyVal("()", Tuple{}, true)
    _jax_refuse_listed(ctx, x)
    if _jax_outer_rows(x) || _jax_group_rows(x)
        n = _jax_function_call(ctx, length, [x])
        length(args) == 1 && return _PyVal("(" * n.code * ",)", Tuple{Int}, n.static)
        args[2].code == "1" && return n
        args[2].static && return _PyVal("1", Int, true)
        _jax_error("a nested-vector size with a computed dimension", _jax_where(ctx))
    end
    ctx.host === nothing && x.origin isa _JaxRecordLayout && _jax_is_array(x.T) &&
        return _jax_function_call(ctx, size, [_jax_record_axis(x); args[2:end]])
    if ctx.host !== nothing && x.T isa Type && x.T <: Iterators.ProductIterator
        length(args) == 1 || _jax_error("`size` of a product iterator takes no dimension", _jax_where(ctx))
        shape = "tuple(n for a in " * x.code * " for n in np.shape(a))"
        R = ndims(_jax_return_type(collect, Any[x.T]))
        return _PyVal(shape, NTuple{R,Int}, true)
    end
    ctx.host === nothing && _jax_columns(x.T) &&
        return _jax_function_call(ctx, size, [_jax_column(x, 1); args[2:end]])
    ctx.host === nothing && !isempty(x.extent) && _jax_is_array(x.T) && !_jax_ragged(x.T) &&
        return _jax_padded_size(ctx, x, args[2:end])
    # An adjoint vector's sizes are its one-row matrix's, not its stored axis's.
    _jax_adjoint_vector(x.T) && (args = _PyVal[_jax_row_matrix(x); args[2:end]])
    shape = ctx.host === nothing ? _py_atom(args[1].code) * ".shape" : "np.shape(" * args[1].code * ")"
    length(args) == 2 || return _PyVal(shape, NTuple{_jax_rank(args[1].T),Int}, true)
    d = args[2]
    T = args[1].T
    # Past an array's rank Julia's `size` is 1 (a vector is a 1-column
    # matrix), and so is every size of a number.
    if occursin(r"^[0-9]+$", d.code)
        k = parse(Int, d.code)
        T isa Type && (T <: Number || T <: AbstractArray && k > _jax_rank(T)) &&
            return _PyVal("1", Int, true)
        return _PyVal(shape * "[" * string(k - 1) * "]", Int, true)
    end
    _jax_known(ctx, d) && d.T isa Type && d.T <: Integer ||
        _jax_error("`size` with a computed dimension", _jax_where(ctx))
    T isa Type && T <: Number && return _PyVal("1", Int, true)
    entry = shape * "[" * _py_infix("-", [d.code, "1"]) * "]"
    T isa Type && T <: AbstractArray || return _PyVal(entry, Int, true)
    _PyVal("(" * entry * " if " * _py_atom(d.code) * " <= " * string(_jax_rank(T)) *
           " else 1)", Int, true)
end
# `size` of a padded value (a ragged row in its cell, an allocation at a data
# length): along an axis its extent pads, its length, the extent, bounded by
# the stored size, as `length` gives it; along another axis, the stored size.
# The dimension is a literal or static while JAX traces. The padded width is
# not a size Julia has, so a value whose padded axes are not known is refused.
function _jax_padded_size(ctx::_JaxContext, x::_PyVal, dims::Vector{_PyVal})
    axes = _jax_padded_axes(x)
    axes == 0 && _jax_error("`size` of a padded `", x.T, "` whose padded axes are not known",
                            _jax_where(ctx))
    R = _jax_rank(x.T)
    function entry(k)
        k > R && return _PyVal("1", Int, true)
        _jax_packed_matrix(x) && return _PyVal(_py_atom(x.extent) * "[" * string(k - 1) * "]", Int)
        # An adjoint vector is stored as its one (second) axis.
        adjoint = _jax_adjoint_vector(x.T)
        adjoint && k == 1 && return _PyVal("1", Int, true)
        stored = _py_atom(x.code) * ".shape[" * string(adjoint ? 0 : k - 1) * "]"
        axes & (1 << (k - 1)) == 0 && return _PyVal(stored, Int, true)
        _jax_integer_interval(_PyVal(x.extent, Int, false, "", stored), "0", stored)
    end
    if isempty(dims)
        parts = _PyVal[entry(k) for k in 1:R]
        return _PyVal(_jax_tuple_code(parts), NTuple{R,Int}, false, "", _jax_tuple_limit(parts))
    end
    d = only(dims)
    occursin(r"^[0-9]+$", d.code) && return entry(parse(Int, d.code))
    # A dimension static while JAX traces (a helper's argument, as StanBlocks'
    # dimension check of a typed argument passes it): Python selects the entry
    # then, and past the rank the size is 1.
    d.static && d.T isa Type && d.T <: Integer ||
        _jax_error("`size` of a padded value along a computed dimension", _jax_where(ctx))
    parts = _PyVal[entry(k) for k in 1:R]
    select(codes) = foldr((k, rest) -> "(" * codes[k] * " if " * _py_atom(d.code) * " == " *
                          string(k) * " else " * rest * ")", 1:R; init = "1")
    static = _all_of(p -> p.static, parts)
    bounded = _all_of(p -> p.static || !isempty(p.limit), parts)
    _PyVal(select([p.code for p in parts]), Int, static, "",
           static || !bounded ? "" : select([p.static ? p.code : p.limit for p in parts]))
end
# `lastindex` (the lowered `end` of `x[a:end]` in a plain helper): the length
# or the dimension's size, static as `end` in source is. A padded (ragged)
# value's dimension size is its padding's, so that form is refused.
function _jax_function_call(ctx::_JaxContext, ::typeof(lastindex), args::Vector{_PyVal})
    length(args) == 1 && return _jax_function_call(ctx, length, args)
    isempty(args[1].extent) && !_jax_ragged(args[1].T) || _jax_error(
        "`lastindex` along a dimension of a ragged value", _jax_where(ctx))
    _jax_function_call(ctx, size, args)
end
function _jax_function_call(ctx::_JaxContext, ::typeof(firstindex), args::Vector{_PyVal})
    x = first(args)
    (length(args) == 1 && (_jax_is_array(x.T) || _jax_is_tuple(x.T))) ||
        return _jax_traceable_or_lowered(ctx, firstindex, args)
    _jax_literal(1)
end
_jax_function_call(ctx::_JaxContext, ::typeof(identity), args::Vector{_PyVal}) = only(args)
function _jax_function_call(ctx::_JaxContext, ::typeof(only), args::Vector{_PyVal})
    length(args) == 1 && _jax_is_array(only(args).T) ||
        return _jax_traceable_or_lowered(ctx, only, args)
    _jax_traceable_call(ctx, _only_indexed, args)
end
# `rem(x, y, mode)`: the remainder of the division rounded by `mode`.
function _jax_function_call(ctx::_JaxContext, ::typeof(rem), args::Vector{_PyVal})
    length(args) == 2 && return _jax_result(rem, args, "jnp.fmod(" * _jax_args(args) * ")")
    length(args) == 3 && args[3].T isa Type && args[3].T <: RoundingMode ||
        return _jax_traceable_or_lowered(ctx, rem, args)
    x, y = args[1].code, args[2].code
    code = args[3].T === RoundingMode{:Down} ? "jnp.mod(" * x * ", " * y * ")" :
        args[3].T === RoundingMode{:ToZero} ? "jnp.fmod(" * x * ", " * y * ")" :
        args[3].T === RoundingMode{:Up} ? _py_infix("-", [x, _py_infix("*", [y, "jnp.ceil(" *
            _py_infix("/", [x, y]) * ")"])]) :
        args[3].T === RoundingMode{:Nearest} ? _py_infix("-", [x, _py_infix("*", [y, "jnp.round(" *
            _py_infix("/", [x, y]) * ")"])]) :
        _jax_error("`rem` with the rounding mode `", args[3].T, "`", _jax_where(ctx))
    _jax_result(rem, args, code)
end

# Rounding to an integer type, `floor(Int, x)`: Julia rounds, then converts, and
# raises an `InexactError` for a value the type does not hold. An integer is
# converted as it is, since a float does not hold every `Int64`.
for (f, name) in ((trunc, "jnp.trunc"), (floor, "jnp.floor"), (ceil, "jnp.ceil"),
                  (round, "jnp.round"))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        T = length(args) == 2 ? _jax_type_of_value(args[1]) : nothing
        T isa Type && T <: Integer ||
            return _jax_traceable_or_lowered(ctx, $f, args)
        x = args[2]
        result = _jax_is_array(x.T) ? Array{T,ndims(x.T)} : T
        E = _jax_is_array(x.T) ? eltype(x.T) : x.T
        E isa Type && E <: Integer && return _jax_declared_conversion(ctx, result, x)
        E isa Type && E <: AbstractFloat || (E = Float64)
        rounded = _jax_bind!(ctx, :rounded, _PyVal($name * "(" * x.code * ")",
            _jax_is_array(x.T) ? Array{E,ndims(x.T)} : E, false, x.extent, "", _jax_padded_like(x)))
        _jax_declared_conversion(ctx, result, rounded; whole = true)
    end
end
_jax_call_positional(ctx::_JaxContext, ::typeof(typeassert), args::Vector{_PyVal}) = args[1]
# These predicates over built-in real scalars (and the negation `!p` of one)
# are pure and total, so testing every entry preserves all/any's short-circuit
# result and observable behavior. Do not apply this reduction to arbitrary
# predicates: those may throw or have effects in entries Julia would not visit.
const _JAX_TOTAL_PREDICATES = (typeof(iszero), typeof(isfinite), typeof(isnan), typeof(isinf),
                               typeof(signbit))
function _jax_zero_predicate_reduction(ctx::_JaxContext, f, name, args)
    length(args) == 2 || _jax_error("this `", f, "` call", _jax_where(ctx))
    predicate = _jax_function_of(args[1])
    predicate_type = _jax_callable_type(predicate)
    negated = predicate_type <: ComposedFunction && predicate_type.parameters[1] === typeof(!)
    P = negated ? predicate_type.parameters[2] : predicate_type
    x = args[2]
    E = _jax_eltype(x.T)
    E in (Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64,
          Float16, Float32, Float64) && P in _JAX_TOTAL_PREDICATES ||
        _jax_error("`", f, "(p, x)` translates a predicate `p` that is total and pure over numbers ",
                   "(`iszero`, `isfinite`, `isnan`, `isinf`, `signbit`, or `!` of one), which may be ",
                   "tested on every entry; Julia stops at the first entry that decides the value, ",
                   "so another predicate, which may throw or have effects there, has no translation ",
                   "of `", f, "` over a ", x.T, _jax_where(ctx))
    mapped = if P === typeof(iszero)
        _jax_broadcast(ctx, negated ? (!=) : (==), [x, _jax_literal(0)])
    else
        tested = _jax_broadcast(ctx, P.instance, [x])
        negated ? _jax_broadcast(ctx, !, [tested]) : tested
    end
    code = _jax_padded_reduced(ctx, f, mapped, f === all ? "True" : "False")
    text = name * "(" * code * ")"
    x.static && (text = _host_static_text(text))
    _PyVal(text, Bool, x.static)
end
for (f, name) in ((all, "jnp.all"), (any, "jnp.any"))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        # Padding is not an entry: `all` of an empty row is true, `any` false.
        length(args) == 1 && return _PyVal($name * "(" *
            _jax_padded_reduced(ctx, $f, args[1], $(f === all ? "True" : "False")) * ")",
            Bool, args[1].static)
        ctx.host !== nothing && length(args) == 2 &&
            return _host_predicate_reduce(ctx, $f, _jax_function_of(args[1]), args[2])
        _jax_zero_predicate_reduction(ctx, $f, $name, args)
    end
end
# `isequal(a, b)` of two numbers, Julia's `isequal` for a float operand: both
# NaN, or equal with one sign bit (`isequal(0.0, -0.0)` is false); of integers
# or Booleans, `==`.
function _jax_function_call(ctx::_JaxContext, ::typeof(isequal), args::Vector{_PyVal})
    length(args) == 2 && all(a -> a.T isa Type && a.T <: Real && !_jax_is_array(a.T), args) ||
        return _jax_traceable_or_lowered(ctx, isequal, args)
    a, b = args
    equal = _jax_call(ctx, ==, [a, b])
    any(v -> v.T <: AbstractFloat, args) || return equal
    a, b = _jax_bind!(ctx, :left, a), _jax_bind!(ctx, :right, b)
    equal = _jax_call(ctx, ==, [a, b])
    nan = _jax_call(ctx, &, [_jax_call(ctx, isnan, [a]), _jax_call(ctx, isnan, [b])])
    sign = _jax_call(ctx, ==, [_jax_call(ctx, signbit, [a]), _jax_call(ctx, signbit, [b])])
    _jax_call(ctx, |, [nan, _jax_call(ctx, &, [sign, equal])])
end
# `copysign(x, y)` of a signed integer `x`: `-x`, wrapping as Julia's, where
# the signs differ (`signbit` of a float `y` reads its sign bit, as Julia's
# reinterpretation does). A float `x` keeps its lowered translation.
function _jax_function_call(ctx::_JaxContext, ::typeof(copysign), args::Vector{_PyVal})
    length(args) == 2 && all(a -> a.T isa Type && a.T <: Real && !_jax_is_array(a.T), args) &&
        args[1].T <: Signed || return _jax_traceable_or_lowered(ctx, copysign, args)
    x, y = _jax_bind!(ctx, :value, args[1]), args[2]
    flip = _jax_call(ctx, !=, [_jax_call(ctx, signbit, [x]), _jax_call(ctx, signbit, [y])])
    _jax_call(ctx, ifelse, [flip, _jax_call(ctx, -, [x]), x])
end
# `eps(x)` of a float, the spacing of floats at `x`, as Julia's: `eps` of its
# type scaled by its binary exponent for a normal `x`, the least subnormal
# below the least normal float, and NaN for an infinite or NaN `x`. The
# float type is the traced value's own (`float_type`).
function _jax_function_call(ctx::_JaxContext, ::typeof(eps), args::Vector{_PyVal})
    length(args) == 1 && args[1].T isa Type && args[1].T <: AbstractFloat && !_jax_is_array(args[1].T) ||
        return _jax_traceable_or_lowered(ctx, eps, args)
    x = _jax_bind!(ctx, :value, _PyVal("jnp.asarray(" * args[1].code * ")", args[1].T))
    f = _jax_bind!(ctx, :float_info, _PyVal("jnp.finfo(" * x.code * ".dtype)", Nothing, true))
    code = "jnp.where(jnp.isfinite(" * x.code * "), jnp.where(jnp.abs(" * x.code * ") >= " * f.code *
           ".tiny, jnp.ldexp(jnp.asarray(" * f.code * ".eps, " * x.code * ".dtype), jnp.frexp(" * x.code *
           ")[1] - 1), jnp.asarray(" * f.code * ".smallest_subnormal, " * x.code * ".dtype)), jnp.nan)"
    _PyVal(code, args[1].T)
end
# Identity comparisons decide while tracing, on static values only.
for (f, op) in (((===), " is "), ((!==), " is not "))
    @eval function _jax_call_positional(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        a, b = args
        if a.T === Char || b.T === Char
            other = a.T === Char ? b.T : a.T
            same = if other === Char
                _jax_call(ctx, ==, args)
            elseif other isa Type && typeintersect(other, Char) === Union{}
                _jax_literal(false)
            else
                _jax_error("character identity with an unresolved argument type `", other,
                           "` has no runtime type tag", _jax_where(ctx))
            end
            return $f === (===) ? same : _jax_call(ctx, !, [same])
        end
        if a.T === Nothing || b.T === Nothing
            x = a.T === Nothing ? b : a
            v = _jax_call_positional(ctx, isnothing, [x])
            return $f === (===) ? v : _jax_call(ctx, !, [v])
        end
        a.T isa Type && b.T isa Type && Base.issingletontype(a.T) && Base.issingletontype(b.T) &&
            return _jax_literal($f(a.T.instance, b.T.instance))
        _jax_known(ctx, a) && _jax_known(ctx, b) ||
            _jax_error("`", $f, "` of values that depend on data", _jax_where(ctx))
        _PyVal("(" * a.code * $op * b.code * ")", Bool, true)
    end
end
function _jax_function_call(ctx::_JaxContext, ::typeof(float), args::Vector{_PyVal})
    length(args) == 1 || _jax_error("`float` expects one argument", _jax_where(ctx))
    x = only(args)
    T = _jax_type_of_value(x)
    T === nothing || return _jax_type_value(_jax_type_call(ctx, float, T))
    E = _jax_type_call(ctx, float, _jax_eltype(_jax_argument_type(x)))
    _jax_result(float, args, "jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(E) * ")")
end
# `convert(T, x)`: `x` itself when it is a `T` already (`convert(::Type{T}, x::T)`
# returns `x`), else, to a concrete float or integer type, the conversion `T(x)`.
function _jax_function_call(ctx::_JaxContext, ::typeof(convert), args::Vector{_PyVal})
    T = length(args) == 2 ? _jax_type_of_value(args[1]) : nothing
    x = args[end]
    T isa Type && x.T isa Type || return _jax_traceable_or_lowered(ctx, convert, args)
    x.T <: T && return _jax_rounded(x)
    isconcretetype(T) && T <: Union{AbstractFloat,Integer} && x.T <: Real &&
        return _jax_declared_conversion(ctx, T, x)
    _jax_traceable_or_lowered(ctx, convert, args)
end
function _jax_function_call(ctx::_JaxContext, ::typeof(LinearAlgebra.dot), args::Vector{_PyVal})
    # `dot(x, A, y)` is `dot(x, A * y)`, `x` conjugated as in two-argument
    # `dot`; the product takes the rule of `*` for `A`, a `Diagonal` included.
    # Julia sums over `x` first, which shows where flags leave out an infinite entry of it.
    length(args) == 3 && _jax_is_bool(args[2]) && _jax_maybe_nonfinite(args[1]) &&
        return _jax_function_call(ctx, LinearAlgebra.dot,
            [_jax_call(ctx, *, [_jax_call(ctx, adjoint, [args[2]]), args[1]]), args[3]])
    length(args) == 3 &&
        return _jax_function_call(ctx, LinearAlgebra.dot, [args[1], _jax_call(ctx, *, args[2:3])])
    # Julia pairs linear indices when the shapes differ. NumPy's default
    # flattening order pairs different entries of a matrix and a vector.
    function linear(a)
        code = _jax_masked(a, _jax_is_bool(a) ? "False" : "0")
        _jax_is_array(a.T) && ndims(a.T) > 1 ? "jnp.ravel($code, order=\"F\")" : code
    end
    length(args) == 2 && _jax_equal_lengths_check!(ctx, "dot", args[1], args[2])
    if length(args) == 2 && all(a -> _jax_is_array(a.T), args) && count(_jax_is_bool, args) == 1
        flags, x = _jax_is_bool(args[1]) ? args : reverse(args)
        _jax_maybe_nonfinite(x) && return _jax_result(LinearAlgebra.dot, args,
            _jax_bool_dot(ctx, _PyVal(linear(flags), flags.T, flags.static), _PyVal(linear(x), x.T, x.static)))
    end
    args = _jax_integer_factors(args)
    _jax_result(LinearAlgebra.dot, args, "jnp.vdot(" * join(linear.(args), ", ") * ")")
end
# `sizehint!(x, n)` only reserves room: Julia returns `x` itself.
function _jax_function_call(ctx::_JaxContext, ::typeof(sizehint!), args::Vector{_PyVal})
    length(args) == 2 || _jax_error("`sizehint!` with ", length(args), " arguments",
                                    _jax_where(ctx))
    args[1]
end
# Record the parts of a joined length; a row that is itself a `vcat` counts by
# its own.
_jax_joined_length(scope, extent) =
    get(scope.joined_lengths, extent, _JaxJoinedLength(0, String[], [extent]))
function _jax_record_joined!(scope, extent, joined::_JaxJoinedLength)
    rows = [_jax_joined_length(scope, row) for row in joined.rows]
    scope.joined_lengths[extent] = _JaxJoinedLength(
        joined.numbers + sum(r -> r.numbers, rows; init = 0),
        reduce(vcat, (r.widths for r in rows); init = joined.widths),
        reduce(vcat, (r.rows for r in rows); init = String[]))
end
# The static total of joined rows over all cells: `total(row)` gives each
# padded row's `_JaxFlatRows`, and each of `widths`, the lengths of the
# unpadded vectors, counts once per cell. `nothing` when a part is not known.
function _jax_joined_total(total, joined::_JaxJoinedLength, widths, cells::AbstractString)
    rows = _vector(total, Any, joined.rows)
    _any_of(r -> r === nothing || r == _JAX_FULL_ROWS, rows) && return nothing
    _any_of(isnothing, widths) && return nothing
    parts = _vector(r -> r.total, String, rows)
    _each(w -> push!(parts, _py_infix("*", [w, cells])), widths)
    _JaxFlatRows(_py_infix("+", parts), joined.numbers + _sum_of(r -> r.prefix, rows))
end
# `vcat` of arrays of which one before the last is padded along its rows (two
# ragged rows of a plate cell): joined as stored, the padding of each argument
# would sit between valid entries. Every position of the result reads its entry
# past the padding of the arguments before it, so the valid entries come first
# in Julia's order, and the positions after them repeat the last one, as
# padding does. The code has one step per argument, whatever the rows' lengths.
const _JAX_VCAT_PADDED = """
def _rk_vcat_padded(parts, lengths):
    # Arrays joined along their first axis, each with the number of its valid
    # entries there (`None`: all of them). The entries after the last valid
    # one repeat it.
    stored = jnp.concatenate(parts)
    size = stored.shape[0]
    if size == 0:
        return stored
    counts = [part.shape[0] if n is None else n for part, n in zip(parts, lengths)]
    at = jnp.minimum(jnp.arange(size), jnp.maximum(sum(counts) - 1, 0))
    read, end = at, 0
    for part, n in zip(parts[:-1], counts):
        end = end + n
        read = read + jnp.where(at >= end, part.shape[0] - n, 0)
    return stored[jnp.minimum(read, size - 1)]
"""
function _jax_function_call(ctx::_JaxContext, ::typeof(vcat), args::Vector{_PyVal})
    # An adjoint vector is a row of the result (`[x'; y']`).
    args = _jax_row_matrices(args)
    padded = findall(a -> !isempty(a.extent), args)
    # The rows of ragged collections are a ragged collection.
    _jax_vcat_of_rows(ctx, args) && return _jax_vcat_rows(ctx, args)
    # A matrix may be padded along its rows, the axis `vcat` joins.
    rank = isempty(padded) ? 1 : _jax_rank(args[first(padded)].T)
    all(k -> _jax_padded_axes(args[k]) == 1 && !_jax_packed_matrix(args[k]), padded) &&
        (rank == 1 || all(a -> _jax_rank(a.T) == rank, args)) ||
        _jax_error("`vcat` of a value padded (ragged) along another axis than its rows, or of ",
                   "a padded matrix beside a vector", _jax_where(ctx))
    compact = any(<(length(args)), padded)
    compact && any(a -> _jax_columns(a.T), args) &&
        _jax_error("`vcat` of padded (ragged) rows of records", _jax_where(ctx))
    if !isempty(padded) && ctx.host === nothing && ctx.mod.layout === :chains
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        args = [isempty(a.extent) ? a : _PyVal("_rk_vcat_tail(" * a.code * ")", a.T, a.static,
                                               a.extent, a.limit, a.padded) for a in args]
    end
    if compact
        # Each argument is read for its entries and its stored length.
        args = [isempty(a.extent) ? a : _jax_bind!(ctx, :row, a) for a in args]
    end
    parts = String[_jax_is_array(a.T) ? a.code : "jnp.atleast_1d(" * a.code * ")"
                   for a in _jax_joined_integers(ctx, args)]
    joined = "jnp.concatenate([" * join(parts, ", ") * "])"
    isempty(padded) && return _jax_result(vcat, args, joined)
    counts = String[!isempty(a.extent) ? a.extent :
                    _jax_is_array(a.T) ? _py_atom(a.code) * ".shape[0]" : "1" for a in args]
    # A padded vector last (a scan's steps after its seeds) is already in place.
    if compact
        joined = _jax_helper!(ctx, "_rk_vcat_padded", _JAX_VCAT_PADDED) * "((" * join(parts, ", ") *
            "), (" * join((isempty(a.extent) ? "None" : a.extent for a in args), ", ") * "))"
    end
    v = _jax_result(vcat, args, joined)
    extent = _py_infix("+", counts)
    length(args) > 1 && _jax_record_joined!(ctx.scope, extent, _JaxJoinedLength(
        count(a -> !_jax_is_array(a.T), args),
        [n for (n, a) in _zip(counts, args) if isempty(a.extent) && _jax_is_array(a.T)],
        counts[padded]))
    _PyVal(v.code, v.T, v.static, extent, "", rank == 1 ? 0 : 1)
end
# `vcat` of vectors of vectors: the rows of each argument in turn, Julia's
# `vcat` of collections (`vcat(vcat.(x), rows)`, single-entry rows beside
# longer ones; `vcat(rows, more)`). Under JAX a vector of vectors is stored as
# a matrix, one padded row per vector, with the rows' lengths as its `extent`
# when they differ (a ragged input, `pad_ragged`), and without when every row
# fills it (`vcat.(x)`, of width one); a `plate_layout = :chains` module packs
# prepared rows of different lengths one after another instead, read back here
# as padded rows. The parts are widened to the widest one, each row repeating
# its last entry as padding does, then stacked, and their lengths joined: a
# part without lengths contributes its width for each row. Joining rows that
# all fill their storage keeps the stacked matrix (`jnp.concatenate`, as for
# vectors), so no lengths appear where none were: such parts need one width.
# On the host a vector of vectors is a list of arrays, joined as lists.
_jax_vcat_of_rows(ctx::_JaxContext, args::Vector{_PyVal}) =
    any(a -> _jax_ragged(a.T) && (ctx.host !== nothing || !isempty(a.extent)), args)
const _JAX_VCAT_ROWS = """
def _rk_vcat_rows(parts, lengths, dtype):
    # Collections of rows, each stored as a matrix of padded rows with the rows'
    # lengths (`None`: every row fills its matrix), joined into one: narrower
    # matrices are widened to the widest, each row repeating its last entry
    # (an empty row zeros), and the lengths are joined in the same order.
    parts = [_rk_rows_matrix(part, n, dtype) for part, n in zip(parts, lengths)]
    width = max([1] + [part.shape[1] for part in parts])
    rows, counts = [], []
    for part, n in zip(parts, lengths):
        n = jnp.full((part.shape[0],), part.shape[1]) if n is None else jnp.asarray(n)
        if part.shape[1] == 0:
            part = jnp.zeros((part.shape[0], width), dtype=dtype)
        elif part.shape[1] < width:
            last = jnp.maximum(n - 1, 0)[:, None]
            part = jnp.take_along_axis(part, jnp.minimum(jnp.arange(width)[None, :], last), axis=1)
        rows.append(part)
        counts.append(n)
    return jnp.concatenate(rows), jnp.concatenate(counts)

def _rk_rows_matrix(part, n, dtype):
    # Rows a `plate_layout="chains"` module packs one after another (their
    # `values` and row `offsets`), as a matrix of padded rows at the longest
    # length; any other part is already one.
    if not hasattr(part, "offsets"):
        return jnp.asarray(part, dtype=dtype)
    offsets = jnp.asarray(part.offsets)
    values = jnp.asarray(part.values, dtype=dtype)
    width = max(part.max_length, 1)
    if values.shape[0] == 0:
        return jnp.zeros((offsets.shape[0] - 1, width), dtype=dtype)
    n = offsets[1:] - offsets[:-1] if n is None else jnp.asarray(n)
    at = jnp.minimum(jnp.arange(width)[None, :], jnp.maximum(n - 1, 0)[:, None])
    read = values[jnp.minimum(offsets[:-1, None] + at, values.shape[0] - 1)]
    return jnp.where(n[:, None] > 0, read, jnp.zeros((), dtype=dtype))
"""
function _jax_vcat_rows(ctx::_JaxContext, args::Vector{_PyVal})
    T = _jax_return_type(vcat, Any[a.T for a in args])
    T isa Type && T <: AbstractVector && eltype(T) isa Type &&
        eltype(T) <: AbstractVector && eltype(eltype(T)) <: Number ||
        _jax_error("`vcat` of a vector of vectors with values that are not vectors of ",
                   "numbers (a `", T, "`; give each value its own one-entry vector, `vcat.(x)`)",
                   _jax_where(ctx))
    for a in args
        a.T isa Type && a.T <: AbstractVector && eltype(a.T) isa Type &&
            eltype(a.T) <: AbstractVector ||
            _jax_error("`vcat` of a `", a.T, "` beside vectors of vectors", _jax_where(ctx))
        _jax_group_rows(a) && _jax_error("`vcat` of the rows of a group in a plate cell ",
            "(their number is padded, so padding would sit between valid rows)", _jax_where(ctx))
    end
    E = eltype(eltype(T))
    if ctx.host !== nothing
        parts = [isempty(a.extent) ? a.code : "[r[:n] for r, n in zip(" * a.code * ", " *
                 a.extent * ")]" for a in args]
        return _PyVal("[np.asarray(r, dtype=" * _host_dtype(E) * ") for part in (" *
                      join(parts, ", ") * ",) for r in part]", T, all(a -> a.static, args))
    end
    helper = _jax_helper!(ctx, "_rk_vcat_rows", _JAX_VCAT_ROWS)
    rows, lengths = _jax_fresh(ctx, :rows), _jax_fresh(ctx, :row_lengths)
    _jax_emit!(ctx, rows * ", " * lengths * " = " * helper * "((" *
        join((a.code for a in args), ", ") * ",), (" *
        join((isempty(a.extent) ? "None" : a.extent for a in args), ", ") * ",), " *
        _jax_dtype(E) * ")")
    _PyVal(rows, T, false, lengths)
end
# `reduce(vcat, cells)`: the cells' entries in order. On the host, a list of
# arrays concatenated; under JAX an equal-length vector of vectors is a matrix,
# read row by row, as are cells that fill their stored rows (`_JAX_FULL_ROWS`),
# and a ragged one's padded entries are dropped: its valid positions number its
# total length, computed from the prepared rows and any scalar prefix per cell.
# A runtime check confirms that the lengths add up to this static shape.
function _jax_call_positional(ctx::_JaxContext, ::typeof(reduce), args::Vector{_PyVal})
    # The reducer is a value: its type at the program level, a callable
    # (`_JaxCallable`) inside a helper's lowered body.
    op = length(args) == 2 ? _jax_argument_type(args[1]) : nothing
    op === typeof(hcat) && return _jax_reduce_hcat(ctx, args[2])
    op === typeof(vcat) && _jax_vector_cells(args[2].T) || return _jax_function_call(ctx, reduce, args)
    _jax_reduce_vcat(ctx, args[2])
end
_jax_vector_cells(@nospecialize(T)) =
    T isa Type && T <: AbstractVector && eltype(T) isa Type && eltype(T) <: AbstractVector
# `reduce(vcat, cells; init)`: the vector `init` followed by the cells'
# entries, so no cells give `init` itself.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(reduce), args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, reduce, args)
    names = first.(kw)
    length(args) == 2 && names == [:init] && _jax_argument_type(args[1]) === typeof(vcat) &&
        _jax_vector_cells(args[2].T) && _jax_rank(last(only(kw)).T) == 1 ||
        _jax_error("keyword arguments ", join(names, ", "), " to `reduce` have no JAX translation, ",
                   "except a vector `init` of `reduce(vcat, cells)` over vectors", _jax_where(ctx))
    init = last(only(kw))
    ctx.host === nothing || return _PyVal("np.concatenate([np.atleast_1d(r) for r in [" * init.code *
        ", *" * args[2].code * "]])", _jax_return_type(vcat, [init.T, eltype(args[2].T)]), true)
    _jax_call(ctx, vcat, _PyVal[init, _jax_reduce_vcat(ctx, args[2]; nonempty = false)])
end
function _jax_reduce_vcat(ctx::_JaxContext, x::_PyVal; nonempty::Bool = true)
    E = eltype(eltype(x.T))
    ctx.host === nothing || return _PyVal("np.concatenate([np.atleast_1d(r) for r in " *
        x.code * "])", Vector{E}, true)
    padded = _jax_bind!(ctx, :cells, x)
    grouped = _jax_group_rows(x)
    if nonempty
        # An uninitialized reduction needs a row even when its rows have no entries.
        count = grouped ? x.field_extents[1] : _py_atom(padded.code) * ".shape[0]"
        _jax_call(ctx, _runtime_check, [_PyVal(count * " > 0", Bool, !grouped),
            _PyVal(repr("reduce(vcat, cells): reducing over an empty collection is not allowed"), ArgumentError)])
    end
    row_lengths = _jax_row_lengths(x)
    flat = isempty(row_lengths) ? _JAX_FULL_ROWS : _jax_flat_positions(ctx, row_lengths)
    grouped && (flat = nothing)
    flat == _JAX_FULL_ROWS && return _PyVal("jnp.reshape(" * padded.code * ", (-1,))", Vector{E})
    in_cell = any(pr -> _is_authored_plate_op(last(pr).op), ctx.mod.path)
    exact = flat !== nothing && get(ctx.scope.flat_positions, x.extent, nothing) === flat
    located_entries(positions, width) = _PyVal(_jax_helper!(ctx, "_rk_located_entries", """
def _rk_located_entries(rows, positions, width):
    if rows.shape[1] != width:
        positions = positions // width * rows.shape[1] + positions % width
    return rows.ravel()[positions]
""") * "(" * padded.code * ", " * positions * ", " * width * ")", Vector{E})
    # The rows have the lengths of a prepared input, whose entries it has located.
    exact && !isempty(flat.positions) && return located_entries(flat.positions, flat.width)
    # `prepare_data` can locate the entries of rows whose lengths follow from several
    # inputs, or that it selected.
    key = grouped || in_cell || ctx.mod.layout === :chains ? nothing : _jax_padded_row_key(ctx, x.extent)
    if key !== nothing
        located = _jax_prepared_bound!(ctx, :row_positions, _jax_prepared_bound!(ctx, :row_layout, key, ""))
        _jax_call(ctx, _runtime_check, [_PyVal(located * "[1] > 0", Bool, true),
            _PyVal(repr("reduce(vcat, cells): the cells' rows are missing or do not fit together"), ArgumentError)])
        return located_entries(located * "[0]", located * "[1]")
    end
    flat === nothing && !grouped && !in_cell && _jax_error("flattening a ragged value whose lengths are not those of a ",
        "prepared ragged input (`prepare_data`) has no JAX translation", _jax_where(ctx))
    if grouped
        row_lengths = "jnp.where(jnp.arange(" * padded.code * ".shape[0]) < " *
                      x.field_extents[1] * ", " * row_lengths * ", 0)"
    end
    lengths = _jax_bind!(ctx, :lengths, _PyVal(row_lengths, Vector{Int}))
    mask = "(jnp.arange(" * padded.code * ".shape[1])[None, :] < " * lengths.code * "[:, None])"
    if flat === nothing
        # Different cells in a vmap can produce different lengths. Gather in
        # native concatenation order and carry the valid count out of the cell.
        return _jax_index_values(ctx, _PyVal("jnp.ravel(" * padded.code * ")", Vector{E}),
                                  [_PyVal("jnp.ravel(" * mask * ")", Vector{Bool})])
    end
    total = flat.total
    if flat.prefix != 0
        total *= " + " * string(flat.prefix) * " * " * padded.code * ".shape[0]"
    end
    _jax_call(ctx, _runtime_check, [_PyVal("jnp.sum(" * lengths.code * ") == " * total, Bool),
        _PyVal(repr("reduce(vcat, cells): the cells' lengths do not add up to their input's total"),
               ArgumentError)])
    if ctx.mod.layout === :chains
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        return _PyVal("_rk_join_rows(" * padded.code * ", " * lengths.code * ", " * total * ")", Vector{E})
    end
    positions = _jax_fresh(ctx, :positions)
    _jax_emit!(ctx, positions * " = jnp.nonzero(jnp.ravel(" * mask * "), size=max(0, " * total * "))[0]")
    _PyVal("jnp.ravel(" * padded.code * ")[" * positions * "]", Vector{E})
end
# The flat positions of the prepared ragged input whose lengths `extent` reads,
# or `_JAX_FULL_ROWS` when `extent` is exactly the lengths of cells that fill
# their rows. Only that exact extent qualifies: a length computed from such
# lengths (`n - 1`, a gather of them) need not fill its cells' storage.
function _jax_flat_positions(ctx::_JaxContext, extent::AbstractString)
    exact = get(ctx.scope.flat_positions, extent, nothing)
    exact === nothing || return exact
    if haskey(ctx.scope.joined_lengths, extent)
        # The number of cells, for an unpadded vector in each, is known where
        # the plate collects them.
        joined = ctx.scope.joined_lengths[extent]
        return isempty(joined.widths) ?
            _jax_joined_total(row -> _jax_flat_positions(ctx, row), joined, (), "") : nothing
    end
    found = _JaxFlatRows[]
    for (key, flat) in ctx.scope.flat_positions
        flat == _JAX_FULL_ROWS && continue
        occursin(Regex("(?<![.\\w])\\Q" * key * "\\E(?!\\w)"), extent) && push!(found, flat)
    end
    length(unique(found)) == 1 ? only(unique(found)) : nothing
end
# A ragged value whose cells fill their stored rows (`_JAX_FULL_ROWS`): its
# lengths are its stored sizes, so it is the dense array of its cells. A
# plate cell that receives it whole selects one cell with an index
# (`units[k]`), as it does a row of any dense rows.
_jax_full_rows(ctx::_JaxContext, v::_PyVal) = !isempty(v.extent) && _jax_ragged(v.T) &&
    isempty(v.field_extents) && _jax_flat_positions(ctx, v.extent) == _JAX_FULL_ROWS
_jax_without_lengths(v::_PyVal) = _PyVal(v.code, v.T, v.static, "", "", 0,
    v.origin === nothing ? _JaxDenseRows() : v.origin)
# What a flattening of a value with lengths `extent` reads, for keying a helper
# translated over it: nothing known, full rows, or a prepared input's positions.
function _jax_flat_kind(ctx::_JaxContext, extent::AbstractString)
    flat = _jax_flat_positions(ctx, extent)
    flat === nothing ? :none : flat == _JAX_FULL_ROWS ? :full_rows : (:positions, flat.prefix)
end

_jax_function_call(ctx::_JaxContext, ::typeof(zero), args::Vector{_PyVal}) =
    _jax_is_array(args[1].T) ? _jax_result(zero, args, "jnp.zeros_like(" * args[1].code * ")") :
    _PyVal("0.0", args[1].T)
_jax_function_call(ctx::_JaxContext, ::typeof(one), args::Vector{_PyVal}) =
    _jax_is_array(args[1].T) ? _jax_identity_of(ctx, args[1]) : _PyVal("1.0", args[1].T)
# `one(A)` of a matrix: the identity matrix of its size and element type, as
# Julia's. A matrix that is not square has none. Its two sizes are then equal,
# so a padded block needs only the first as its extent.
function _jax_identity_of(ctx::_JaxContext, A::_PyVal)
    _jax_rank(A.T) == 2 || _jax_error("`one` of a `", A.T, "`, which has no identity in Julia",
                                      _jax_where(ctx))
    A = _jax_bind!(ctx, :matrix, A)
    n, m = (_jax_function_call(ctx, size, [A, _jax_literal(d)]) for d in (1, 2))
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr(_NO_IDENTITY_MATRIX), DimensionMismatch)])
    v = _jax_identity(ctx, one, [n, n], eltype(A.T), A.code * ".dtype", true)
    typed = _jax_result(one, [A], v.code)
    _PyVal(typed.code, typed.T, false, v.extent, "", v.padded)
end
# The matrix with `scale` on its diagonal and zeros elsewhere, `dims` its two
# sizes, of element type `E` stored as `dtype`.
function _jax_identity(ctx::_JaxContext, f, dims::Vector{_PyVal}, E, dtype::AbstractString, scale)
    dims = _jax_dimension_values(dims)
    length(dims) == 2 || _jax_error("a matrix needs two dimensions", _jax_where(ctx))
    shape, extent, axes, _ = something(_jax_padded_dims(ctx, f, dims),
                                       (first(_jax_dims(ctx, f, dims)), "", 0, 2))
    eye = "jnp.eye(*" * shape * ", dtype=" * dtype * ")"
    scale = convert(E, scale)
    code = isone(scale) ? eye : "jnp.where(" * eye * ", " * _jax_literal(scale).code *
                                ", 0).astype(" * dtype * ")"
    _PyVal(code, Matrix{E}, false, extent, "", axes)
end

_jax_function_call(ctx::_JaxContext, ::typeof(_readonly_gather), args::Vector{_PyVal}) =
    _jax_index_values(ctx, args[1], args[2:end])
# Normalize a shape tuple before checking allocation sizes or deciding rank.
function _jax_dimension_values(dims::Vector{_PyVal})
    if length(dims) == 1 && dims[1].T isa Type && dims[1].T <: Tuple
        shape = only(dims)
        return [_PyVal(_py_atom(shape.code) * "[" * string(k - 1) * "]",
                       fieldtype(shape.T, k), shape.static, "",
                       isempty(shape.limit) ? "" : _py_atom(shape.limit) * "[" * string(k - 1) * "]")
                for k in 1:fieldcount(shape.T)]
    end
    dims
end
# The dimensions of an allocation, given as integers or as one tuple of them.
function _jax_dims(ctx::_JaxContext, f, dims::Vector{_PyVal})
    dims = _jax_dimension_values(dims)
    all(a -> a.T isa Type && a.T <: Integer, dims) ||
        _jax_error("`", f, "` with shape arguments of types ", _tuple(a.T for a in dims),
                   _jax_where(ctx))
    "(" * join((a.code for a in dims), ", ") * (length(dims) == 1 ? ",)" : ")"), length(dims)
end
# Bounded dimensions allocate at their capacities and retain the logical
# extent. Several axes may share one extent; independently ragged axes need
# a richer layout than the current padded-axis bitmap.
function _jax_padded_dims(ctx::_JaxContext, f, dims::Vector{_PyVal})
    dims = _jax_dimension_values(dims)
    all(d -> d.T isa Type && d.T <: Integer, dims) || return nothing
    all(d -> _jax_known(ctx, d), dims) && return nothing
    sizes = [_jax_allocation_size(ctx, d) for d in dims]
    extents = _unique(last(s) for s in sizes if !isempty(last(s)))
    length(extents) == 1 ||
        _jax_error("an allocation with independently padded dimensions", _jax_where(ctx))
    extent = only(extents)
    _jax_call(ctx, _runtime_check, [_PyVal("(" * extent * " >= 0)", Bool),
        _PyVal(repr("ArgumentError: negative array dimension"), ArgumentError)])
    axes = sum(1 << (k - 1) for k in eachindex(sizes) if !isempty(last(sizes[k])))
    shape = "(" * join(first.(sizes), ", ") * (length(sizes) == 1 ? ",)" : ")")
    shape, extent, axes, length(dims)
end
for (f, name) in ((ones, "jnp.ones"), (zeros, "jnp.zeros"))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        E = isempty(args) ? nothing : _jax_type_of_value(args[1])
        E === nothing ? (E = Float64) : (args = args[2:end])
        padded = _jax_padded_dims(ctx, $f, args)
        padded === nothing ||
            return _PyVal($name * "(" * padded[1] * ", dtype=" * _jax_dtype(E) * ")", Array{E,padded[4]},
                          false, padded[2], "", padded[3])
        shape, N = _jax_dims(ctx, $f, args)
        v = _PyVal($name * "(" * shape * ", dtype=" * _jax_dtype(E) * ")", Array{E,N})
        dims = _jax_dimension_values(args)
        all(d -> d.static && occursin(r"^[0-9]+$", d.code), dims) ?
            _jax_row_shape(v, Tuple(parse(Int, d.code) for d in dims)) : v
    end
end
function _jax_function_call(ctx::_JaxContext, ::typeof(fill), args::Vector{_PyVal})
    x, dims = args[1], args[2:end]
    _jax_is_constant(x) &&
        _jax_error("`fill` of an irrational constant has no matching array element type",
                   _jax_where(ctx))
    _jax_is_array(x.T) && return _jax_filled_rows(ctx, x, _jax_dimension_values(dims))
    E = _jax_eltype(x.T)
    padded = _jax_padded_dims(ctx, fill, dims)
    padded === nothing || return _PyVal("jnp.full(" * padded[1] * ", " * x.code * ", dtype=" *
                                        _jax_dtype(E) * ")", Array{E,padded[4]}, false, padded[2], "", padded[3])
    shape, N = _jax_dims(ctx, fill, dims)
    _PyVal("jnp.full(" * shape * ", " * x.code * ", dtype=" * _jax_dtype(E) * ")", Array{E,N})
end
# `fill(x, n)` of an array is a list that has `x` at each of its `n` places, as `[x, x]` is.
function _jax_filled_rows(ctx::_JaxContext, row::_PyVal, dims::Vector{_PyVal})
    x = _jax_bind!(ctx, :filled, row)
    if ctx.host === nothing && length(dims) == 1 && dims[1].T isa Type && dims[1].T <: Integer &&
       x.T <: AbstractVector{<:Number}
        # One row per place, with the rows' lengths beside them.
        size, count = _jax_allocation_size(ctx, only(dims))
        v = _jax_bind!(ctx, :filled_rows, _PyVal("jnp.broadcast_to(" * x.code * ", (" * size * ",) + " *
                                                 _py_atom(x.code) * ".shape)", Vector{_jax_argument_type(x)}))
        sizes = _jax_fresh(ctx, :filled_lengths)
        _jax_emit!(ctx, sizes * " = (" * (isempty(count) ? size : count) * ", jnp.full((" * size * ",), " *
                        (isempty(x.extent) ? _py_atom(x.code) * ".shape[0]" : x.extent) * "))")
        rows, lengths = _jax_length_pair(sizes)
        isempty(x.extent) && (ctx.scope.flat_positions[lengths] = _JAX_FULL_ROWS)
        return _jax_group_value(v.code, v.T, rows, lengths)
    end
    count = length(dims) == 1 && occursin(r"^[1-9][0-9]?$", dims[1].code) ? parse(Int, dims[1].code) : 0
    count == 0 && _jax_error("`fill` of this array has no JAX translation: `fill(x, n)` of a vector of numbers and ",
                             "`fill(A, 2)` of an array with a written length from 1 to 99 have one", _jax_where(ctx))
    _jax_function_call(ctx, Base.vect, _PyVal[x for _ in 1:count])
end
# `similar(A)` and `similar(A, T)`: a new numerical array of `A`'s shape, with
# its padding (a padded row's length), of `A`'s element type or `T`. Julia
# leaves the entries undefined, so a program reads only entries it writes
# first; zeros are such an allocation. With dimensions, `similar(A, [T,]
# dims...)` is the allocation `zeros(T, dims...)` is.
function _jax_function_call(ctx::_JaxContext, ::typeof(similar), args::Vector{_PyVal})
    x = args[1]
    ctx.host === nothing && x.T isa Type && x.T <: Union{Array,AbstractRange} && !_jax_ragged(x.T) &&
        !_jax_columns(x.T) && eltype(x.T) <: Number || return _jax_traceable_or_lowered(ctx, similar, args)
    rest = args[2:end]
    E = isempty(rest) ? nothing : _jax_type_of_value(rest[1])
    E === nothing ? (E = eltype(x.T)) : (rest = rest[2:end])
    E isa Type && E <: Number || return _jax_traceable_or_lowered(ctx, similar, args)
    isempty(rest) ||
        return _jax_function_call(ctx, zeros, [_PyVal("<type>", _JaxCallable(E)); rest])
    _PyVal("jnp.zeros_like(" * x.code * ", dtype=" * _jax_dtype(E) * ")",
           Array{E,ndims(x.T)}, false, x.extent, x.limit, x.padded)
end
# `repeat(A, counts...)` is Julia's `repeat(A; outer = counts)`: `A` tiled
# `counts[d]` times along axis `d`, as `jnp.tile` does. `inner` first repeats
# each entry along each axis, as `jnp.repeat` does. The result has as many
# axes as the most of `A` and either count list, `A` taking trailing axes of
# length one as Julia's `repeat` does (NumPy's `tile` would prepend them).
# Shapes are static while JAX traces, so the functions need static counts;
# `prepare_data` computes a repeat whose counts are data (a matrix of
# per-term prior scales repeated once per category, snag
# emit-an-independ-8a0b322b).
function _jax_function_call(ctx::_JaxContext, ::typeof(repeat), args::Vector{_PyVal})
    _jax_is_array(args[1].T) || return _jax_traceable_or_lowered(ctx, repeat, args)
    _jax_repeat(ctx, args[1], nothing, args[2:end])
end
function _jax_call_keywords(ctx::_JaxContext, ::typeof(repeat), args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, repeat, args)
    names = first.(kw)
    length(args) == 1 && _jax_is_array(args[1].T) && allunique(names) &&
        all(in((:inner, :outer)), names) ||
        _jax_error("keyword arguments ", join(names, ", "), " to `repeat` of a `",
                   args[1].T, "` have no JAX translation", _jax_where(ctx))
    counts(name) = (i = findfirst(k -> first(k) === name, kw);
                    i === nothing ? nothing : _jax_repeat_counts(ctx, last(kw[i])))
    _jax_repeat(ctx, only(args), counts(:inner), counts(:outer))
end
function _jax_integer_tuple_literals(v::_PyVal)
    m = match(r"^\(\s*(-?[0-9]+(?:\s*,\s*-?[0-9]+)*)\s*,?\s*\)$", v.code)
    m === nothing ? nothing : parse.(Int, strip.(split(m.captures[1], ',')))
end
# The counts of an `inner` or `outer` keyword: `nothing` (not given), one
# integer, or a tuple of them.
function _jax_repeat_counts(ctx::_JaxContext, v::_PyVal)
    v.T === Nothing && return nothing
    v.T isa Type && v.T <: Integer && return [v]
    v.T isa Type && v.T <: Tuple && isconcretetype(v.T) ||
        _jax_error("`repeat` with counts of type `", v.T, "`", _jax_where(ctx))
    # A literal tuple (`inner = (1, 2)`) gives its literal counts.
    values = _jax_integer_tuple_literals(v)
    values === nothing || return _jax_literal.(values)
    _jax_dimension_values([v])
end
function _jax_repeat(ctx::_JaxContext, x::_PyVal, inner::Union{Nothing,Vector{_PyVal}},
                     outer::Union{Nothing,Vector{_PyVal}})
    isempty(x.extent) && !_jax_ragged(x.T) ||
        _jax_error("`repeat` of a padded (ragged) value", _jax_where(ctx))
    inner_counts, outer_counts = something(inner, _PyVal[]), something(outer, _PyVal[])
    counts = [inner_counts; outer_counts]
    all(c -> c.T isa Type && c.T <: Integer, counts) ||
        _jax_error("`repeat` with counts of types ", Tuple(c.T for c in counts), _jax_where(ctx))
    ctx.host === nothing && !all(c -> c.static, counts) &&
        _jax_error("`repeat` with counts that are not static while JAX traces (a recipe ",
                   "of data alone computes it in `prepare_data`)", _jax_where(ctx))
    n = _jax_rank(x.T)
    # Julia's own checks (`Base._RepeatInnerOuter.check`), as runtime checks:
    # no count is negative, and with `inner` both count lists name every
    # axis of `A`.
    for (name, list) in (("inner", inner), ("outer", outer)), c in something(list, _PyVal[])
        occursin(r"^[0-9]+$", c.code) && continue
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, >=, [c, _jax_literal(0)]),
            _PyVal(repr("no " * name * " repetition count may be negative"), ArgumentError)])
    end
    if inner !== nothing
        for (name, list) in (("inner", inner), ("outer", outer))
            list !== nothing && length(list) < n || continue
            _jax_call(ctx, _runtime_check, [_PyVal("False", Bool, true),
                _PyVal(repr("number of " * name * " repetitions (" * string(length(list)) *
                            ") cannot be less than number of dimensions of input array (" *
                            string(n) * ")"), ArgumentError)])
        end
    end
    r = max(n, length(inner_counts), length(outer_counts))
    code = r == n ? x.code : _py_atom(x.code) * "[..., " * join(fill("None", r - n), ", ") * "]"
    for (d, c) in enumerate(inner_counts)
        c.code == "1" || (code = "jnp.repeat(" * code * ", " * c.code * ", axis=" * string(d - 1) * ")")
    end
    reps = String[d <= length(outer_counts) ? outer_counts[d].code : "1" for d in 1:r]
    # Without an `inner` repeat, `jnp.tile` also makes the copy Julia returns.
    (startswith(code, "jnp.repeat(") && all(==("1"), reps)) ||
        (code = "jnp.tile(" * code * ", (" * join(reps, ", ") * (r == 1 ? ",))" : "))"))
    _jax_typed_result(Array{eltype(x.T),r}, [x; counts], code)
end
# `hcat` of scalars, vectors (columns) and matrices; an adjoint vector is its
# matrix of one row.
function _jax_function_call(ctx::_JaxContext, ::typeof(hcat), args::Vector{_PyVal})
    any(a -> !isempty(a.extent), args) && return _jax_padded_hcat(ctx, args)
    args = _jax_joined_integers(ctx, _jax_row_matrices(args))
    _PyVal(_jax_hcat_code(ctx, args), Matrix{_jax_hcat_eltype(args)})
end
_jax_hcat_eltype(args) = promote_type((_jax_eltype(a.T) for a in args)...)
# Each argument as the block of columns it adds, the blocks side by side.
_jax_hcat_block(ctx::_JaxContext, a::_PyVal) = let r = _jax_rank(a.T)
    r == 0 ? "jnp.reshape(" * a.code * ", (1, 1))" :
    r == 1 ? _py_atom(a.code) * "[:, None]" :
    r == 2 ? a.code : _jax_error("`hcat` of a rank-", r, " array", _jax_where(ctx))
end
_jax_hcat_code(ctx::_JaxContext, args, blocks = [_jax_hcat_block(ctx, a) for a in args]) =
    "jnp.concatenate([" * join(blocks, ", ") * "], axis=1)"
# Arguments padded along their rows (a plate cell's ragged rows, a product
# with such a matrix) each have a row count. Julia's `hcat` requires every
# argument to have the same number of rows and gives the result that many, so
# the result keeps the first padded argument's count as its extent, and a
# runtime check compares every other argument's rows with it (snag
# plate-hcat-drops-c3addaf7). Every other block is cut, or padded by
# repeating its last row, to that argument's stored rows, which hold every
# valid row. Padding along the columns would sit between valid columns,
# except in the last argument (`[a x']`, as `vcat` takes a padded vector
# last), whose valid columns follow the others'.
const _JAX_HCAT_ROWS = """
def _rk_hcat_rows(x, rows):
    # A block of columns stored with `rows` rows, keeping its valid rows: its
    # stored rows cut, or padded by repeating its last row.
    if x.shape[0] >= rows:
        return x[:rows]
    if x.shape[0] == 0:
        return jnp.zeros((rows,) + x.shape[1:], dtype=x.dtype)
    return jnp.concatenate([x, jnp.repeat(x[-1:], rows - x.shape[0], axis=0)])
"""
function _jax_padded_hcat(ctx::_JaxContext, args::Vector{_PyVal})
    # A `plate_layout = :chains` module can hold a padded vector as a packed
    # row; concatenation reads it into array storage, as `vcat` does.
    if ctx.host === nothing && ctx.mod.layout === :chains &&
       any(a -> !isempty(a.extent) && _jax_vector_like(a.T), args)
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        args = [isempty(a.extent) || !_jax_vector_like(a.T) ? a :
                _PyVal("_rk_vcat_tail(" * a.code * ")", a.T, a.static, a.extent, a.limit, a.padded)
                for a in args]
    end
    args = _jax_joined_integers(ctx, _jax_row_matrices(args))
    E = _jax_hcat_eltype(args)
    axes = map(args) do a
        isempty(a.extent) && return 0
        _jax_packed_matrix(a) && _jax_error("`hcat` of a matrix whose two sizes both vary ",
                                            "by cell (a packed padded matrix)", _jax_where(ctx))
        m = _jax_padded_axes(a)
        m == 0 && _jax_error("`hcat` of a padded (ragged) value whose padded axes are not ",
                             "known", _jax_where(ctx))
        m
    end
    rows = findall(m -> !iszero(m & 1), axes)
    if any(m -> !iszero(m & 2), axes)
        findall(m -> !iszero(m & 2), axes) == [length(args)] && axes[end] == 2 && isempty(rows) ||
            _jax_error("`hcat` with a value padded along its columns before other values, ",
                       "or beside values padded along their rows", _jax_where(ctx))
        before = String[_jax_rank(a.T) == 2 ? _py_atom(a.code) * ".shape[1]" : "1"
                        for a in args[1:end-1]]
        return _PyVal(_jax_hcat_code(ctx, args), Matrix{E}, false,
                      _py_infix("+", [before; args[end].extent]), "", 2)
    end
    p = first(rows)
    count = _PyVal(args[p].extent, Int)
    for (k, a) in enumerate(args)
        k == p && continue
        n = !iszero(axes[k] & 1) ? _PyVal(a.extent, Int) :
            _jax_rank(a.T) == 0 ? _jax_literal(1) :
            _PyVal(_py_atom(a.code) * ".shape[0]", Int, true)
        n.code == count.code && continue
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [count, n]),
            _PyVal(repr("hcat: the arguments differ in their number of rows"), DimensionMismatch)])
    end
    stored = _jax_bind!(ctx, :hcat_rows, _PyVal(_jax_hcat_block(ctx, args[p]), Matrix{E}))
    helper = _jax_helper!(ctx, "_rk_hcat_rows", _JAX_HCAT_ROWS)
    blocks = String[k == p ? stored.code :
                    helper * "(" * _jax_hcat_block(ctx, a) * ", " * stored.code * ".shape[0])"
                    for (k, a) in enumerate(args)]
    _PyVal(_jax_hcat_code(ctx, args, blocks), Matrix{E}, false, args[p].extent, "", 1)
end

# Index with already translated index values (an integer, an integer array
# or a `Bool` mask).
function _jax_index_values(ctx::_JaxContext, x::_PyVal, indices::Vector{_PyVal})
    x.T isa _JaxCellRows && return _jax_index(ctx, x, indices)
    _jax_packed_matrix(x) && return _jax_packed_index(ctx, x, indices)
    _jax_slots(x) && return _jax_slots_index(ctx, x, indices)
    # On the host a ragged value is a list of arrays: `prepare_data` gathers
    # its rows as `x[i]` does (a selected data column, `pk_lloq[idx]`).
    if ctx.host !== nothing
        v = _host_index(ctx, x, indices)
        v === nothing || return v
    end
    if length(indices) == 1
        read = _jax_scan_plate_read(ctx, x, only(indices))
        read === nothing || return read
    end
    _jax_is_array(x.T) && length(indices) == ndims(x.T) ||
        _jax_error("a gather from `", x.T, "`", _jax_where(ctx))
    parts = String[]
    # A mask gathers at its positions, which carry the gather's extent.
    gathered = copy(indices)
    kept = 0
    for (k, i) in enumerate(indices)
        if _jax_is_colon(i)
            # A whole axis; a ragged value's padding would show through it.
            isempty(x.extent) ||
                _jax_error("a whole-axis slice of a ragged value", _jax_where(ctx))
            push!(parts, ":"); kept += 1
        elseif i.T === Bool
            _jax_bool_index_error(ctx, i.code)
        elseif _jax_logical(i.T)
            part, _, gathered[k] = _jax_mask_part(ctx, x, i, k)
            push!(parts, part); kept += 1
        elseif i.T isa Type && i.T <: Integer
            push!(parts, _jax_minus_one(i))
        elseif _jax_is_array(i.T) && eltype(i.T) <: Integer && ndims(i.T) == 1
            push!(parts, _py_infix("-", [i.code, "1"])); kept += 1
        else
            _jax_error("the index of type `", i.T, "`", _jax_where(ctx))
        end
    end
    E = eltype(x.T)
    code = _py_atom(x.code) * "[" * join(parts, ", ") * "]"
    T = kept == 0 ? E : Array{E,kept}
    # Rows of a ragged value keep their lengths, as `x[i]` does (`_jax_index`);
    # dense rows are the arrays they store.
    if _jax_ragged(x.T) && !_jax_outer_rows(x)
        isempty(x.extent) && _jax_error("a ragged array without its lengths", _jax_where(ctx))
        return _jax_ragged_index(ctx, x, parts, T, gathered, kept; target=false)
    end
    v = _jax_gather_result(ctx, x, parts, T, gathered, kept)
    if kept == 0 && x.origin isa _JaxDenseRows
        return _jax_empty_axis_read(ctx, x, parts, v, _jax_empty_row_access(ctx, x))
    end
    v
end

# A range value, `a:b`: the array of its elements. JAX arrays have static
# shapes, so an end that is data needs a static limit (a padded group's
# length); otherwise the range is refused here rather than emitted as a
# `jnp.arange` that JAX rejects when it traces the module.
function _jax_call_positional(ctx::_JaxContext, ::Colon, args::Vector{_PyVal})
    args = _vector(v -> _jax_range_end(ctx, v), _PyVal, _jax_static_scalars!(ctx, args))
    a, b = args[1], args[end]
    limited = !isempty(b.limit) && (length(args) == 2 || args[2].code == "1")
    unit = length(args) == 2 || args[2].code == "1"
    # Ends that are data with a static number of steps (`_jax_trip_bound`,
    # entries of the prepared data).
    if !(_jax_known(ctx, a) && (_jax_known(ctx, b) || limited)) && unit
        window = _jax_constant_range(ctx, a, b)
        window === nothing || return window
        steps = _jax_trip_bound(ctx, a, b)
        steps === nothing || return _jax_bounded_range(ctx, a, b, steps)
    end
    _jax_known(ctx, a) && (_jax_known(ctx, b) || limited) ||
        _jax_error("a range whose length depends on data has no JAX translation (its ",
                   "stop needs a static limit, its start and step must be static, or its ",
                   "ends entries of integer arrays of the prepared data; name an integer ",
                   "input that is fixed while the module is traced in `static`)", _jax_where(ctx))
    if length(args) == 3
        a, step, b = args
        step.code == "1" && return _jax_call_positional(ctx, Colon(), [a, b])
        m = match(r"^-?[1-9][0-9]*$", step.code)
        m === nothing && _jax_error("a range whose step is not an integer literal",
                                    _jax_where(ctx))
        stop = parse(Int, step.code) > 0 ? _jax_plus_one(b) : _py_infix("-", [b.code, "1"])
        return _PyVal("jnp.arange(" * a.code * ", " * stop * ", " * step.code * ")",
                      StepRange{Int,Int})
    end
    a, b = args
    # A stop that is data with a static limit (a padded group's length): the
    # range runs to the limit, and its extent is the number of entries up to
    # the stop, as a padded value's (reductions and scans mask the rest). Past
    # the stop it repeats the stop, as padding repeats a row's last entry, so
    # a gather by it (`x[1:(n - 1)]`) pads with its own last entry.
    if !_jax_known(ctx, b) && !isempty(b.limit) && _jax_known(ctx, a)
        b = _jax_bind!(ctx, :last, b)
        count = "jnp.maximum(" * _py_infix("-", [_jax_plus_one(b), a.code]) * ", 0)"
        return _PyVal("jnp.minimum(jnp.arange(" * a.code * ", " *
                      _jax_plus_one(_PyVal(b.limit, Int)) * "), " * b.code * ")",
                      UnitRange{Int}, false, count)
    end
    _jax_with_origin(_PyVal("jnp.arange(" * a.code * ", " * _jax_plus_one(b) * ")", UnitRange{Int}),
                     _JaxScanRange(a.code))
end
# The range `a:b` of ends that are data, as `steps` elements from `a`, a
# static number at least its length: the ones past `b` repeat `b` as padding
# does, and the range's length is the extent that reductions and gathers
# mask by.
function _jax_bounded_range(ctx::_JaxContext, a::_PyVal, b::_PyVal, steps::AbstractString)
    a, b = _jax_bind!(ctx, :first, a), _jax_bind!(ctx, :last, b)
    count = "jnp.maximum(" * _py_infix("+", [_py_infix("-", [b.code, a.code]), "1"]) * ", 0)"
    _jax_bind!(ctx, :range, _PyVal("jnp.minimum(" *
        _py_infix("+", [a.code, "jnp.arange(" * steps * ")"]) * ", " * b.code * ")",
        UnitRange{Int}, false, count))
end
# `range` with keywords over integers: the range `start:stop` or
# `start:step:stop` that Julia builds from the ends, step and length given,
# so the `Colon` rule above decides its static or data-limited length. A
# start that is data with a length that has a static bound (a ragged row's
# `last(row, k)`) takes that bound as its number of steps. Base's
# `first(v, n)` calls `range(firstindex(v); length = m)` and `last(v, n)`
# calls `range(; stop = lastindex(v), length = m)`. A start, a stop and a
# length together build a floating-point range, which is refused.
function _jax_call_keywords(ctx::_JaxContext, ::typeof(range), args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, range, args)
    length(args) <= 2 ||
        _jax_error("`range` with ", length(args), " positional arguments and keywords has no ",
                   "JAX translation", _jax_where(ctx))
    given = Dict{Symbol,_PyVal}(_zip((:start, :stop), args))
    for (name, v) in kw
        name in (:start, :stop, :step, :length) ||
            _jax_error("the keyword `", name, "` to `range` has no JAX translation", _jax_where(ctx))
        haskey(given, name) && _jax_error("`range` given `", name, "` twice", _jax_where(ctx))
        given[name] = v
    end
    for (name, v) in given
        v.T isa Type && v.T <: Integer && !(v.T <: Bool) ||
            _jax_error("`range` with a `", name, "` of type `", v.T, "` has no JAX translation ",
                       "(integer starts, stops, steps and lengths do)", _jax_where(ctx))
    end
    start, stop, step, len = (get(given, k, nothing) for k in (:start, :stop, :step, :length))
    unity = _jax_literal(1)
    minus_one(v) = _jax_call(ctx, -, [v, unity])
    if len !== nothing
        start !== nothing && stop !== nothing &&
            _jax_error("`range` with a start, a stop and a length (a floating-point range) has ",
                       "no JAX translation", _jax_where(ctx))
        if start === nothing && stop === nothing
            step === nothing ||
                _jax_error("`range` with a step and a length but no start or stop has no JAX ",
                           "translation", _jax_where(ctx))
            start = unity
        end
        span = step === nothing ? minus_one(len) : _jax_call(ctx, *, [step, minus_one(len)])
        start === nothing ? (start = _jax_call(ctx, -, [stop, span])) :
                            (stop = _jax_call(ctx, +, [start, span]))
    end
    stop === nothing &&
        _jax_error("`range` without a stop or a length has no JAX translation", _jax_where(ctx))
    start === nothing && step === nothing && (start = unity)
    start === nothing &&
        _jax_error("`range` with a step and a stop but no start or length has no JAX translation",
                   _jax_where(ctx))
    if step === nothing && len !== nothing && !_jax_known(ctx, start)
        steps = len.static ? "max(" * len.code * ", 0)" : isempty(len.limit) ? nothing : len.limit
        steps === nothing || return _jax_bounded_range(ctx, start, stop, steps)
    end
    _jax_call(ctx, Colon(), step === nothing ? [start, stop] : [start, step, stop])
end
_jax_plus_one(b::_PyVal) = match(r"^-?[0-9]+$", b.code) === nothing ?
    _py_infix("+", [b.code, "1"]) : string(parse(Int, b.code) + 1)
# For one-based vectors, equality of the logical lengths is equality of the
# index domains. A ragged row's capacity is only the static bound for JAX.
function _jax_eachindex_length(ctx::_JaxContext, args)
    # `eachindex(IndexLinear(), A)` counts the entries of an array of any rank.
    if length(args) == 2 && _jax_argument_type(first(args)) === IndexLinear && _jax_is_array(last(args).T)
        x = last(args)
        return ctx.host === nothing ? _jax_function_call(ctx, length, [x]) : _host_length(ctx, x)
    end
    types = _runtime_collect(a.T for a in args)
    !isempty(args) && all(T -> _jax_rank(T) == 1, types) ||
        _jax_error("`eachindex` of ", types, _jax_where(ctx))
    if length(args) > 1
        domain = _jax_return_type(eachindex, types)
        domain !== Union{} && domain <: Base.OneTo ||
            _jax_error("`eachindex` without a one-based linear index domain for ", types, _jax_where(ctx))
    end
    lengths = _vector(_PyVal, args) do x
        ctx.host === nothing ? _jax_function_call(ctx, size, [x, _jax_literal(1)]) : _host_length(ctx, x)
    end
    n = first(lengths)
    length(lengths) == 1 && return n
    for other in Iterators.drop(lengths, 1)
        valid = _jax_call(ctx, ==, [n, other])
        _jax_call(ctx, _runtime_check, [valid,
            _PyVal(repr("DimensionMismatch: all inputs to eachindex must have the same indices"),
                   DimensionMismatch)])
    end
    # A traced but untaken branch may have mismatched shapes, even an empty
    # second storage axis. Only trace reads that fit every operand's storage.
    # For equal logical axes their common length fits all these capacities.
    ctx.host !== nothing && return n
    widths = _unique(l.static ? l.code : l.limit for l in lengths)
    capacity = length(widths) == 1 ? only(widths) : "min(" * join(widths, ", ") * ")"
    all(l -> l.static, lengths) ? _PyVal(capacity, Int, true) :
        _PyVal(n.code, Int, false, "", capacity)
end
function _jax_function_call(ctx::_JaxContext, ::typeof(eachindex), args::Vector{_PyVal})
    n = _jax_eachindex_length(ctx, args)
    capacity = n.static ? n.code : n.limit
    _PyVal("jnp.arange(1, " * capacity * " + 1)", Base.OneTo{Int}, false, n.static ? "" : n.code)
end
function _jax_function_call(ctx::_JaxContext, ::typeof(axes), args::Vector{_PyVal})
    # On the host, `axes(x)` is the tuple of its ranges (`_host_axes`).
    ctx.host === nothing || length(args) != 1 || return _host_axes(ctx, only(args))
    length(args) == 2 || _jax_error("`axes` without a dimension", _jax_where(ctx))
    d = match(r"^[0-9]+$", args[2].code)
    d === nothing && _jax_error("`axes` with a computed dimension", _jax_where(ctx))
    _jax_axis(ctx, args[1], parse(Int, args[2].code))
end
# An axis of a padded row has the row's valid length, even though its
# storage spans the padded width. Scans and reductions must mask that tail.
function _jax_axis(ctx::_JaxContext, x::_PyVal, dim::Int)
    extent = ""
    if _jax_group_rows(x) && dim == 1
        extent = x.field_extents[1]
    elseif ctx.host === nothing && !isempty(x.extent) && (!_jax_ragged(x.T) || _jax_outer_rows(x))
        size = _jax_padded_size(ctx, x, [_PyVal(string(dim), Int, true)])
        isempty(size.limit) || (extent = size.code)
    end
    _PyVal("jnp.arange(1, " * _jax_dim_code(ctx, x, dim) * " + 1)",
           Base.OneTo{Int}, false, extent)
end
# `map` with its function as a value, a runtime helper's nested function or a
# named one: the `do` block that calls it on one element of each vector.
function _jax_function_call(ctx::_JaxContext, ::typeof(map), args::Vector{_PyVal})
    ctx.host === nothing && length(args) >= 2 &&
        all(a -> a.T isa Type && a.T <: Vector, args[2:end]) ||
        return _jax_traceable_or_lowered(ctx, map, args)
    fun, elements = gensym(:element), [gensym(:entry) for _ in args[2:end]]
    collections = [gensym(:collection) for _ in elements]
    saved = ctx.locals
    ctx.locals = copy(saved)
    try
        for (name, value) in _zip((fun, collections...), args)
            ctx.locals[name] = value
        end
        return _jax_expr(ctx, Val(:do), Expr(:do, Expr(:call, GlobalRef(Base, :map), collections...),
            Expr(:->, Expr(:tuple, elements...), Expr(:call, fun, elements...))))
    finally
        ctx.locals = saved
    end
end
function _jax_function_call(ctx::_JaxContext, ::typeof(collect), args::Vector{_PyVal})
    if length(args) == 2
        # `collect(T, x)`: the entries of `x`, each converted to `T`.
        T, values = _jax_type_of_value(args[1]), _jax_function_call(ctx, collect, args[2:2])
        stored = _jax_stored(ctx, T, values)
        T isa Type && _jax_eltype(stored.T) === T ||
            _jax_error("`collect` of a ", args[2].T, " to ", args[1].code, _jax_where(ctx))
        return stored
    end
    x = only(args)
    if x.T isa _JaxAggregate && x.T.T <: Base.Generator
        f, indices = x.T.fields
        # A lowered comprehension stores the closure and its index domain in
        # a Generator. Reuse the source comprehension's host iteration and
        # masked device mapping, with the same captured runtime values.
        fun, stop = gensym(:element), gensym(:stop)
        saved = ctx.locals
        ctx.locals = copy(saved)
        try
            ctx.locals[fun] = f
            ctx.locals[stop] = _jax_function_call(ctx, length, [indices])
            return _jax_expr(ctx, :([$fun(i) for i in 1:$stop]))
        finally
            ctx.locals = saved
        end
    end
    ctx.host !== nothing && x.T isa Type && x.T <: Iterators.ProductIterator &&
        return _host_collect_product(ctx, x)
    if ctx.host !== nothing && x.T isa Type && x.T <: Base.Iterators.Zip
        iterable, E = _host_iterable_value(ctx, x)
        return _host_collected("list(" * iterable * ")", E)
    end
    # The host has an array for the range, too, which may have another name.
    x.T isa Type && x.T <: AbstractRange &&
        return _PyVal(ctx.host === nothing || startswith(x.code, "np.arange(") && _host_one_call(x.code) ? x.code :
                      _py_atom(x.code) * ".copy()", Vector{eltype(x.T)}, x.static, x.extent)
    _jax_is_array(x.T) || _jax_error("`collect` of `", x.T, "`", _jax_where(ctx))
    # An adjoint vector collects to its matrix of one row.
    _jax_adjoint_vector(x.T) && return _jax_row_matrix(x)
    # The host's list of arrays or records: the collected one holds the same entries.
    ctx.host !== nothing && (_jax_ragged(x.T) || _host_tuple_vector(x.T)) && ndims(x.T) == 1 &&
        return _PyVal("list(" * x.code * ")", Vector{eltype(x.T)}, true)
    # The copy has the lengths `x` has, of a row, of a group's rows or of
    # records. It is a new array, so the mark of a view is not its own.
    _host_detached(ctx, x, _PyVal(x.code, Array{eltype(x.T),ndims(x.T)}, false, x.extent, x.limit,
           x.padded, _jax_row_metadata(x) ? nothing : x.origin, x.field_extents))
end
_jax_function_call(ctx::_JaxContext, ::typeof(cumsum), args::Vector{_PyVal}) =
    length(args) == 1 && _jax_rank(args[1].T) == 1 ?
    _jax_result(cumsum, args, "jnp.cumsum(" * _jax_summed_integers(ctx, args[1]).code * ")") :
    _jax_error("this `cumsum` call", _jax_where(ctx))
# `diff(x)` of a vector: the differences of neighbouring entries. A padded
# row's differences are padded too, with one valid entry fewer (none for an
# empty or one-entry row); their padding repeats the last valid difference, as
# a padded row's repeats its last entry, so a function of it stays finite
# where the differences are in its domain.
function _jax_function_call(ctx::_JaxContext, ::typeof(diff), args::Vector{_PyVal})
    x = only(args)
    _jax_is_array(x.T) && _jax_rank(x.T) == 1 && !_jax_ragged(x.T) ||
        _jax_error("`diff` of a `", x.T, "`", _jax_where(ctx))
    np = ctx.host === nothing ? "jnp." : "np."
    isempty(x.extent) && return _jax_result(diff, args, np * "diff(" * x.code * ")")
    ctx.host === nothing ||
        _jax_error("`diff` of a padded vector in `prepare_data`", _jax_where(ctx))
    x = _jax_bind!(ctx, :x, x)
    n = _jax_bind!(ctx, :n, _PyVal("jnp.maximum(" * _py_infix("-", [x.extent, "1"]) * ", 0)", Int))
    stored = _py_infix("-", [_py_atom(x.code) * ".shape[0]", "1"])
    code = "jnp.diff(" * x.code * ")[jnp.minimum(jnp.arange(" * stored * "), jnp.maximum(" *
        _py_infix("-", [n.code, "1"]) * ", 0))]"
    _PyVal(code, _jax_return_type(diff, [x.T]), false, n.code)
end

# Type-level calls run now, on the values' Julia types.
function _jax_type_call(ctx, f, args...)
    try
        f(args...)
    catch e
        e isa Union{MethodError,TypeError,ArgumentError} || rethrow()
        _jax_error("cannot resolve `", f, "(", join(args, ", "), ")`", _jax_where(ctx),
                   ": ", sprint(showerror, e))
    end
end
_jax_type_value(T) = _PyVal("<type>", _JaxCallable(T), true)
_jax_type_of(v::_PyVal) = v.T isa _JaxCallable ? v.T.f : something(_jax_type_of_value(v), v.T)
_jax_call_positional(ctx::_JaxContext, ::typeof(eltype), args::Vector{_PyVal}) =
    _jax_type_value(eltype(_jax_type_of(only(args))))
_jax_call_positional(ctx::_JaxContext, ::typeof(typeof), args::Vector{_PyVal}) =
    _jax_type_value(_jax_authored_type(only(args)))
function _jax_call_positional(ctx::_JaxContext, ::typeof(isa), args::Vector{_PyVal})
    x, target = args
    S, T = _jax_authored_type(x), _jax_type_of_value(target)
    if S isa Type && T isa Type
        S <: T && return _jax_literal(true)
        # An abstract annotation is an upper bound. Only disjoint types prove
        # false; a partial overlap still needs a runtime type test.
        typeintersect(S, T) === Union{} && return _jax_literal(false)
    end
    _jax_error("`isa` cannot be decided from the Julia argument type `", S,
               "` and target type `", T, "`", _jax_where(ctx))
end
# `fieldtype(T, i)` of a type known while emitting, which a constructor's
# lowered `new` reads to convert each field.
function _jax_call_positional(ctx::_JaxContext, ::typeof(fieldtype), args::Vector{_PyVal})
    length(args) == 2 || _jax_error("`fieldtype` takes a type and a field", _jax_where(ctx))
    T = _jax_type_of_value(args[1])
    T isa DataType || _jax_error("`fieldtype` of a type not known while emitting", _jax_where(ctx))
    _jax_type_value(fieldtype(T, _jax_static_parameter(ctx, args[2])))
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(promote_type), args::Vector{_PyVal})
    types = map(_jax_type_of_value, args)
    all(T -> T isa Type, types) ||
        _jax_error("`promote_type` requires type arguments", _jax_where(ctx))
    _jax_type_value(_jax_type_call(ctx, promote_type, types...))
end
# `Base.nonmissingtype(eltype(labels))`, a column's element type without
# `Missing`. Its own code splits the `Union` with `<:` on type values, which
# has no translation, so it runs now.
function _jax_call_positional(ctx::_JaxContext, ::typeof(Base.nonmissingtype),
                              args::Vector{_PyVal})
    T = length(args) == 1 ? _jax_type_of_value(only(args)) : nothing
    T isa Type || _jax_error("`nonmissingtype` of `", join((a.T for a in args), ", "),
                             "`, which is not one type", _jax_where(ctx))
    _jax_type_value(Base.nonmissingtype(T))
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(floatmax), args::Vector{_PyVal})
    # `floatmax(T)` of a type, or `floatmax(x)` of a value's type.
    T = isempty(args) ? Float64 : _jax_type_of(only(args))
    T in (Float32, Float64) || _jax_error("`floatmax` of ", T, _jax_where(ctx))
    return _jax_literal(floatmax(T === Float32 ? Float32 : _jax_float_type()))
end
function _jax_call_positional(ctx::_JaxContext, f::Union{typeof(one),typeof(zero)},
                              args::Vector{_PyVal})
    x = only(args)
    type_value = _jax_type_of_value(x)
    T = type_value === nothing ? x.T : type_value
    T isa Type && T <: Number && type_value === nothing && !x.static &&
        return _jax_result(f, args, (f === one ? "jnp.ones_like(" : "jnp.zeros_like(") * x.code * ")")
    _jax_is_array(T) && type_value === nothing && return _jax_function_call(ctx, f, args)
    T isa Type && T <: Number || _jax_error("`", f, "` of `", T, "`", _jax_where(ctx))
    _jax_literal(f(T))
end
_jax_value(ctx::_JaxContext, ::UndefInitializer, hint) = _PyVal("<undef>", UndefInitializer, true)

# The size of an allocation: a static integer, or a data-dependent one at its
# static bound (the array is then padded, its length the value).
function _jax_allocation_size(ctx::_JaxContext, n::_PyVal)
    _jax_known(ctx, n) && return (n.code, "")
    isempty(n.limit) || return (n.limit, n.code)
    n.origin isa _JaxOrigin && return (_jax_entry_bound(ctx, n.origin, true), n.code)
    n.origin isa _JaxCellData && throw(_CellHostNeeded(n.origin.plate, n.origin.recipe,
        JAXEmissionError("a data-only allocation size needs a bound from `prepare_data`" * _jax_where(ctx))))
    _jax_error("an array whose length depends on data has no JAX translation (length expression: `", n.code,
               "`; name an integer input that is fixed while the module is traced in `static`)",
               _jax_where(ctx))
end

# `I(n)` (a `UniformScaling` called with a size): the n×n identity, scaled.
# When `n` is data with a static bound (a ragged cell's length) the matrix is
# allocated at the bound, its rows and columns past `n` padding the extent
# marks, as a padded vector's are.
_jax_value(ctx::_JaxContext, J::LinearAlgebra.UniformScaling, hint) =
    _PyVal("<uniform scaling>", _JaxCallable(J), true)
function _jax_call_positional(ctx::_JaxContext, J::LinearAlgebra.UniformScaling,
                              args::Vector{_PyVal})
    length(args) == 1 && args[1].T isa Type && args[1].T <: Integer ||
        _jax_error("`I` called with `", join((a.T for a in args), ", "), "`", _jax_where(ctx))
    size, extent = _jax_allocation_size(ctx, only(args))
    np = ctx.host === nothing ? "jnp." : "np."
    # Its entries are the default float, the module's float type in a float32 one.
    dtype = _jax_float_type() === Float64 ? "" :
        ", dtype=" * (ctx.host === nothing ? _jax_dtype(Float64) : _host_dtype(Float64))
    code = np * "eye(" * size * dtype * ")"
    J.λ == true || (code = _py_infix("*", [_jax_literal(J.λ).code, code]))
    _PyVal(code, typeof(J(1)), false, extent, "", isempty(extent) ? 0 : 3)
end

# An ordinary Julia helper lowers a comprehension over eachindex to
# collect(Generator(f, indices)). The generator itself evaluates no element.
function _jax_call_positional(ctx::_JaxContext, ::Type{Base.Generator}, args::Vector{_PyVal})
    length(args) == 2 && args[2].T isa Type && args[2].T <: Base.OneTo ||
        _jax_error("constructing a generator over this iterator", _jax_where(ctx))
    f, indices = args
    T = Base.Generator{indices.T,_jax_argument_type(f)}
    _PyVal("<generator>", _JaxAggregate(T, args))
end

# Fixed arguments are captured runtime values, just as in anonymous closures.
function _jax_call_positional(ctx::_JaxContext, T::Union{Type{Base.Fix1},Type{Base.Fix2}},
                              args::Vector{_PyVal})
    length(args) == 2 || return _jax_error("constructing `", T, "` requires two arguments",
                                         _jax_where(ctx))
    # Source passes singleton functions by their type; lowered calls carry a
    # callable. Normalize that field before Base's Fix1/Fix2 body reads it.
    captures = [_PyVal("<callable>", _JaxCallable(_jax_function_of(args[1]))), args[2]]
    F = T{_jax_argument_type(args[1]),_jax_argument_type(args[2])}
    _PyVal("<closure>", _JaxCallable(_JaxClosure(F, captures)), false)
end

# Preserve both the triangle's numerical entries and its solve dispatch.
function _jax_call_positional(ctx::_JaxContext, T::Union{Type{LowerTriangular},Type{UpperTriangular}},
                              args::Vector{_PyVal})
    length(args) == 1 && _jax_rank(only(args).T) == 2 ||
        _jax_error("`", T, "` needs a matrix", _jax_where(ctx))
    A = _jax_bind!(ctx, :matrix, only(args))
    n, m = (_jax_function_call(ctx, size, [A, _jax_literal(d)]) for d in (1, 2))
    _jax_call(ctx, _runtime_check, [_jax_call(ctx, ==, [n, m]),
        _PyVal(repr("triangular matrix must be square"), DimensionMismatch)])
    op = T === LowerTriangular ? "jnp.tril" : "jnp.triu"
    code = _jax_padded_reduced(ctx, T, A, "0")
    extent = A.extent
    if !isempty(extent)
        # The logical block is square even for different storage capacities.
        width = "min(" * A.code * ".shape)"
        code = code * "[:" * width * ", :" * width * "]"
    end
    v = _jax_result(T, args, op * "(" * code * ")")
    _PyVal(v.code, v.T, v.static, extent, "", isempty(extent) ? 0 : 3)
end

# A Julia type called as a function: a conversion.
function _jax_call_positional(ctx::_JaxContext, T::Type, args::Vector{_PyVal})
    T <: Real && length(args) == 1 && (args = [_jax_rounded(only(args))])
    # The standard empty constructor uses the literal record representation.
    isempty(args) && T === NamedTuple &&
        return _jax_record_value(_PyVal[], typeof(NamedTuple()))
    isempty(args) && Base.issingletontype(T) && return _PyVal("None", T)
    record = _jax_construct_record(ctx, T, args)
    record === nothing || return record
    if (T === Ref || T === Base.RefValue) && length(args) == 1
        x = _jax_bind!(ctx, :referenced, only(args))
        R = Base.RefValue{_jax_argument_type(x)}
        return _PyVal("<ref>", _JaxAggregate(R, [x]), x.static)
    end
    # `Val(:name)`, `Val(2)`: the singleton of a parameter known while emitting.
    T === Val && length(args) == 1 && return _PyVal("None", Val{_jax_static_parameter(ctx, only(args))})
    # A keyword call's arguments in lowered code, `NamedTuple{names}((a, b))`:
    # the tuple's value under those names.
    if T <: NamedTuple && length(args) == 1 && _jax_is_tuple(args[1].T) &&
       !(args[1].T <: NamedTuple)
        names = Base.unwrap_unionall(T).parameters[1]
        if names isa Tuple && fieldcount(args[1].T) == length(names)
            v = args[1]
            return _PyVal(v.code, NamedTuple{names,v.T}, v.static, v.extent, v.limit,
                          v.padded, v.origin, v.field_extents)
        end
    end
    if ctx.host !== nothing
        v = _host_construct(ctx, T, args)
        v === nothing || return v
    end
    # `Base.OneTo(n)`: the range `1:n`, of its own type.
    if (T === Base.OneTo || T === Base.OneTo{Int}) && length(args) == 1
        v = _jax_call(ctx, Colon(), [_jax_literal(1), _jax_oneto_count(ctx, only(args))])
        return _PyVal(v.code, Base.OneTo{Int}, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
    end
    # `Diagonal(v)` of a vector: the dense diagonal matrix (padded alike).
    if T === LinearAlgebra.Diagonal && length(args) == 1 && args[1].T isa Type &&
       args[1].T <: AbstractVector{<:Number}
        return _jax_diagonal_matrix(ctx, only(args))
    end
    if T <: Array && !isempty(args) && args[1].T isa _JaxCallable{<:LinearAlgebra.UniformScaling}
        J = first(args).T.f
        E = _identity_array_eltype(T, J)
        E isa Type && E <: Union{Integer,AbstractFloat} ||
            _jax_error("a `", T, "` of a uniform scaling", _jax_where(ctx))
        return _jax_identity(ctx, T, args[2:end], E, _jax_dtype(E), J.λ)
    end
    if T <: AbstractArray && !isempty(args) && args[1].T === UndefInitializer
        dims = _jax_dimension_values(args[2:end])
        E = eltype(T)
        E isa TypeVar && (E = Float64)
        E <: AbstractArray && return _jax_slots_allocate(ctx, T, dims)
        dtype = _jax_dtype(E)
        padded = _jax_padded_dims(ctx, T, dims)
        padded === nothing ||
            return _PyVal("jnp.zeros(" * padded[1] * ", dtype=" * dtype * ")", Array{E,padded[4]}, false, padded[2], "", padded[3])
        shape, N = _jax_dims(ctx, T, dims)
        return _PyVal("jnp.zeros(" * shape * ", dtype=" * dtype * ")", Array{E,N})
    end
    if T <: AbstractArray && length(args) == 1 && _jax_is_array(args[1].T)
        x = only(args)
        # Matrix(A) and Array(A) inherit the source element type. Querying
        # eltype on the unparameterized constructor would widen it to Any.
        E = T <: Array ? Base.unwrap_unionall(T).parameters[1] : eltype(T)
        E isa TypeVar && (E = eltype(x.T))
        dtype = _jax_dtype(E)
        code = "jnp.asarray(" * x.code * ", dtype=" * dtype * ")"
        _jax_adjoint_vector(x.T) && (code *= "[None, :]")
        result = _jax_typed_result(Array{E,ndims(x.T)}, args, code)
        return _host_detached(ctx, x, _PyVal(result.code, result.T, result.static, x.extent, "", _jax_padded_axes(x)))
    end
    if T <: Union{AbstractFloat,Integer} && length(args) == 1
        T <: Integer && _jax_argument_type(only(args)) <: Real &&
            return _jax_declared_conversion(ctx, T, only(args))
        return _PyVal("jnp.asarray(" * args[1].code * ", dtype=" * _jax_dtype(T) * ")", T)
    end
    # `Complex(re, im)` and `Complex(x)` of real numbers, as `Complex.(re, im)`.
    if T === Complex
        v = _jax_elementwise_call(ctx, Complex, args)
        v === nothing || return v
    end
    # The fields of a record as a tuple: Julia's own `map(f, record)` takes them so.
    T === Tuple && length(args) == 1 && _jax_is_tuple(_jax_argument_type(only(args))) &&
        return _jax_call_positional(ctx, tuple, _jax_splat_elements(ctx, only(args)))
    _jax_error("constructing a `", T, "` has no JAX translation", _jax_where(ctx))
end

# The callable a value stands for, for `sum(f, x)`.
_jax_function_of(v::_PyVal) = v.T isa _JaxCallable ? v.T.f :
    v.T isa Type && v.T <: Function && Base.issingletontype(v.T) ?
    v.T.instance : _jax_error("`", v.code, "` is not a function")

# A row can have storage but no elements. A reduction's mask is too late
# to protect the derivative of an element function at an invalid fill value.
# Trace the result shape without executing the function on that row.
const _JAX_IF_NONEMPTY = """
def _rk_if_nonempty(active, compute):
    def empty():
        return jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype),
                                      jax.eval_shape(compute))
    return jax.lax.cond(active, compute, empty)
"""

function _jax_nonempty_condition(args)
    lengths = _unique(a.extent for a in args if !_jax_ragged(a.T) && _jax_padded_axes(a) != 0)
    join(("(" * n * " > 0)" for n in lengths), " & ")
end

function _jax_if_nonempty(ctx, condition, compute)
    helper = _jax_helper!(ctx, "_rk_if_nonempty", _JAX_IF_NONEMPTY)
    helper * "(" * condition * ", " * compute * ")"
end

# A dotted call `f.(args...)`: Julia broadcasting aligns leading dimensions.
# Add trailing singleton axes in the body, where NumPy broadcasts the operands.
_jax_broadcast(ctx::_JaxContext, f, args::Vector{_PyVal}; equal_sizes::Bool = false) =
    _host_dotted(ctx, args, _jax_note_nonnegative!(ctx, f, args, _jax_broadcast_unnoted(ctx, f, args; equal_sizes)))
function _jax_broadcast_unnoted(ctx::_JaxContext, f, args::Vector{_PyVal}; equal_sizes::Bool = false)
    _jax_check_label_order(ctx, f, args)
    # The right operand of `x .|> f` is the function to apply. Its
    # translation-time spelling is not an argument for NumPy or JAX.
    # Keep a callback on whole rows visible to the write checks below,
    # including a callback that writes inside a reduction over those rows.
    if f === (|>) && length(args) == 2 && !_jax_ragged(first(args).T)
        callback = _jax_type_callee(args[2].T)
        callback === nothing || return _jax_broadcast(ctx, callback, args[1:1]; equal_sizes)
    end
    if any(a -> _jax_ragged(a.T), args)
        for a in args
            callback = _jax_type_callee(a.T)
            callback isa _JaxLambda && !isempty(_jax_lambda_writes(callback, _jax_written_arguments(ctx))) &&
                _jax_error("a callback passed to a broadcast over rows writes its argument. ",
                           "Use a loop so that each write reaches the row", _jax_where(ctx))
        end
    end
    shifted = _jax_shifted_range(ctx, f, args)
    shifted === nothing || return shifted
    _any_of(_jax_record_array, args) && (args = _PyVal[_jax_stored_entries(ctx, a) for a in args])
    f === getindex && length(args) == 2 && _jax_positions(args[1].T) &&
        return _jax_position_column(ctx, args...)
    args = _jax_literal_operands(ctx, f, _jax_constants_beside_single(f, args))
    _any_of(_jax_packed_matrix, args) && return _jax_packed_elementwise(ctx, f, args; broadcast = true)
    # Stable forms and literal powers broadcast their numeric operands;
    # functions and `Val`s keep their Julia dispatch role (`_JaxStableForm`).
    if f isa _JaxStableHelper || f === Base.literal_pow
        fixed = Tuple(_jax_dataless(a) ? a.T.instance : nothing for a in args)
        return _jax_broadcast(ctx, _JaxStableForm(f, fixed), args[.!_jax_dataless.(args)])
    end
    # A broadcast over numbers alone is the scalar call: Julia materializes
    # `f.(a, b)` as `f(a, b)`, a number. The scalar call keeps a static
    # operand static, so `nlags .- 1` of a static integer sizes an array
    # while tracing, as `nlags - 1` does.
    !isempty(args) && _all_of(a -> a.T isa Type && a.T <: Number, args) &&
        return _jax_call(ctx, f, args)
    # `floor.(Int, x)`: the rule of `floor(Int, x)` takes an array's entries too.
    if f in (trunc, floor, ceil, round) && length(args) == 2
        T = _jax_type_of_value(args[1])
        T isa Type && T <: Integer && return _jax_function_call(ctx, f, args)
    end
    # Beside a vector, (v,) repeats v whole, just as Ref(v) does. NumPy
    # would expose v's own axes. Longer tuples need their own element axis.
    for (i, a) in pairs(args)
        T = _jax_fixed_tuple_type(a)
        T !== nothing && T <: Tuple && _jax_holds_vectors(T) || continue
        fieldcount(T) == 1 && fieldtype(T, 1) <: AbstractArray &&
            any(x -> _jax_rank(x.T) == 1, args) ||
            _jax_error("broadcasting over a tuple containing arrays needs a single array beside a vector",
                       _jax_where(ctx))
        args = copy(args)
        args[i] = _jax_call_positional(ctx, Ref, [_jax_tuple_element(ctx, a, _jax_literal(1))])
    end
    rows = _host_row_broadcast(ctx, f, args)
    rows === nothing || return rows
    ctx.host === nothing && any(a -> _jax_record_rows(a.T) || _jax_ragged(a.T), args) &&
        return _jax_broadcast_rows(ctx, f, args)
    single_row = _jax_only_adjoint_vectors(args)
    single_row && (args = _jax_row_matrices(args))
    # A packed row computes each element only when a consumer visits it.
    if ctx.host === nothing && ctx.mod.layout === :chains &&
       _any_of(a -> a.T isa Type && a.T <: AbstractVector && !isempty(a.extent), args) && _all_of(a -> a.T isa Type &&
           (a.T <: Number || a.T <: AbstractVector{<:Number}), args)
        result = _jax_chain_broadcast(ctx, f, args)
        result === nothing || return result
    end
    meta = _jax_common_extent(ctx, args; unpadded = true, equal_sizes)
    condition = ctx.host === nothing ? _jax_nonempty_condition(meta) : ""
    if isempty(condition)
        v = _jax_broadcast_body(ctx, f, args, meta)
        single_row && ctx.host === nothing && _jax_record_fact!(ctx, :single_row, v.code)
        return v
    end
    # A gathered row is already an operand. Capture it in the branch, so
    # batching the condition does not broadcast the table it came from.
    meta = [_jax_is_array(a.T) ? _jax_bind!(ctx, :row_operand, a) : a for a in meta]
    condition = _jax_bind!(ctx, :has_entries, _PyVal(condition, Bool)).code
    ctx.traced_branches += 1
    arm = try
        _jax_with_guard(ctx.scope, condition) do
            _jax_arm_function(ctx, :row_broadcast, () -> _jax_broadcast_body(ctx, f, args, meta))
        end
    finally
        ctx.traced_branches -= 1
    end
    code = _jax_if_nonempty(ctx, condition, _jax_emit_arm!(ctx, arm).callable)
    v = arm.value
    _jax_bind!(ctx, :row_values, _PyVal(code, v.T, false, v.extent, v.limit, v.padded,
                                        v.origin, v.field_extents))
end

# A vector of records, stored as one array for each number of a record.
_jax_record_rows(@nospecialize(T)) = _jax_rank(T) == 1 && _jax_is_tuple(eltype(T))

# Vectors broadcast together: one of length one repeats for the others.
const _JAX_REPEATED_ROWS = """
def _rk_repeated_rows(*vectors):
    shape = jnp.broadcast_shapes(*[jax.tree.leaves(v)[0].shape[:1] for v in vectors])
    return tuple(_rk_broadcast_cell_axis(v, shape) for v in vectors)
"""

# A dotted call over a vector of records or arrays, `f.(rows, x)`: `f` of
# each entry, as `map` applies it. Scalar vectorization would descend into
# the entries and lose their individual lengths.
function _jax_broadcast_rows(ctx::_JaxContext, f, args::Vector{_PyVal})
    refused(a) = _jax_error("broadcasting `", nameof_or(f), "` over rows and a `",
        _jax_argument_type(a), "`: beside the rows, only numbers, `Ref`s and vectors are translated",
        _jax_where(ctx))
    args = _vector(a -> _jax_slots_rows(ctx, a), _PyVal, args)
    mapped = findall(a -> _jax_rank(a.T) == 1 && !_jax_adjoint_vector(a.T), args)
    shared = copy(args)
    for (k, a) in pairs(args)
        k in mapped && continue
        T = _jax_argument_type(a)
        if a.T isa _JaxAggregate && T <: Ref
            shared[k] = only(a.T.fields)
        elseif !(_jax_is_scalar(T) || a.T isa _JaxCallable ||
                 T isa Type && T <: Union{Symbol,AbstractString,Char,Function,Type,Val,Nothing})
            refused(a)
        end
    end
    _jax_check_broadcast_writes(ctx, f, shared, [a.T isa _JaxAggregate && a.T.T <: Ref for a in args],
                                [_jax_ragged(a.T) for a in args])
    vectors = args[mapped]
    # Vectors padded by one length have it in common.
    extents = _unique(_jax_entry_axis_extent(a) for a in vectors)
    repeating = length(vectors) > 1 && (length(extents) > 1 || isempty(only(extents)))
    names = _vector(a -> _jax_record_rows(a.T) || _jax_ragged(a.T) ? :row : :element, Symbol, vectors)
    _jax_map_elements(ctx, names, vectors, :row_value; repeating) do elements
        shared[mapped] = elements
        _jax_call(ctx, f, shared)
    end
end

# Functions of one number that Julia defines by a single elementwise expression
# (`inv(x)` is `one(x) / x`). A broadcast writes that expression on the whole
# array (`jnp.zeros_like(x)`), where another function without a `jax.numpy`
# name is a helper under `jnp.vectorize`. The real ones take real numbers only:
# Julia has other methods of theirs for complex numbers.
const _JAX_FILLS = (zero, one, oneunit)
const _JAX_REAL_EXPRESSIONS = (inv, float, iszero, isone, deg2rad, rad2deg)
function _jax_array_expression(ctx::_JaxContext, f, args::Vector{_PyVal})
    length(args) == 1 || return nothing
    x = only(args)
    x.T isa Type || return nothing
    any(g -> g === f, _JAX_FILLS) && x.T <: Number &&
        return _jax_call(ctx, f === zero ? zero : one, args)
    any(g -> g === f, _JAX_REAL_EXPRESSIONS) && x.T <: Real || return nothing
    _jax_call(ctx, f, [_jax_bind!(ctx, :operand, x)])
end

function _jax_broadcast_body(ctx::_JaxContext, f, args::Vector{_PyVal}, meta)
    R = maximum((_jax_rank(a.T) for a in args); init = 0)
    referenced = [a.T isa _JaxAggregate && a.T.T <: Ref for a in args]
    values = _vector(((a, ref),) -> ref ? only(a.T.fields) : a, _PyVal, _zip(args, referenced))
    # A numeric type broadcast over a value converts it, `Float64.(x)`.
    # `Complex.(x)` names no dtype: its rule picks one from `x`, as Julia does.
    if f isa Type && f <: Number && f !== Complex && length(args) == 1 && !any(referenced)
        x = only(meta)
        f <: Integer && _jax_eltype(_jax_argument_type(x)) <: Real &&
            return _jax_declared_conversion(ctx, R == 0 ? f : Array{f,R}, x)
        return _PyVal("jnp.asarray(" * x.code * ", dtype=" * _jax_dtype(f) * ")",
                      R == 0 ? f : Array{f,R}, false, x.extent, "", _jax_padded_like(x))
    end
    # The result's extent and padded axes: rows padded by different lengths
    # along the same axes take Julia's broadcast length (`_jax_common_extent`),
    # and are read at one stored width.
    values = _vector(_PyVal, _zip(values, meta, referenced)) do (a, m, ref)
        ref || m.code == a.code ? a :
            _PyVal(m.code, a.T, a.static, a.extent, a.limit, a.padded, a.origin, a.field_extents)
    end
    padded = _vector(_PyVal, _zip(values, referenced)) do (a, ref)
        r = _jax_rank(a.T)
        !ref && 0 < r < R ? _PyVal(_py_atom(a.code) * "[" * join(fill("...", 1), "") *
                           repeat(", None", R - r) * "]", a.T) : a
    end
    eltypes = Any[ref ? _jax_argument_type(a) : _jax_eltype(_jax_argument_type(a))
                 for (a, ref) in _zip(values, referenced)]
    E = _jax_return_type(f, eltypes)
    T = R == 0 ? E : Array{E,R}
    if f isa _JaxRealDomainFunction && length(meta) == 1 && only(eltypes) <: Real && !any(referenced)
        v = _jax_real_domain(ctx, f, _jax_narrow_integer(only(eltypes)) ?
            only(_jax_float_operands(ctx, f, _PyVal[only(meta)])) : only(meta))
        return _PyVal(v.code, T, false, R == 0 ? "" : _jax_extent(meta), "",
                      _jax_broadcast_padded(meta, R))
    end
    scalars = _vector(_PyVal, _zip(padded, referenced)) do (p, ref)
        ref || _jax_translation_only(p) ? p : _PyVal(p.code, eltype_or_self(p.T))
    end
    # Ref arguments are whole scalar objects even when their payload is an
    # array. A captured callable and these objects live in the enclosing
    # Python scope, so their values and padding metadata are not lost in a
    # module-level helper or accidentally vectorized by NumPy/JAX.
    if any(referenced) || f isa Union{_JaxClosure,_JaxLambda,_JaxKernelObjectEndpoint} ||
       any(_jax_translation_only, scalars)
        R == 0 && return _jax_call(ctx, f, scalars)
        code, E = _jax_captured_broadcast(ctx, f, scalars, padded, referenced)
        return _PyVal(code, Array{E,R}, false, _jax_extent(meta), "",
                      _jax_broadcast_padded(meta, R))
    end
    v = _jax_elementwise_call(ctx, f, scalars)
    v === nothing && (v = _jax_array_expression(ctx, f, scalars))
    v === nothing || return _PyVal(v.code, T, false, R == 0 ? "" : _jax_extent(meta), "",
                                   _jax_broadcast_padded(meta, R))
    direct_char = !any(a -> a.T === Char, scalars) ||
        all(a -> a.T === Char, scalars) && f in _JAX_COMPARISONS
    if direct_char && (haskey(_JAX_INFIX, f) || f === (*) || f === (^) ||
       _jax_elementwise_name(ctx, f, scalars) !== nothing)
        any(a -> !a.static, padded) && (padded = map(a -> _jax_float_static(ctx, a), padded))
        padded = _jax_double_beside_single(ctx, f, padded)
        v = if f === (*)
            _PyVal(_jax_product_code(ctx, padded), E)
        elseif f === (^)
            broadcast = (T, _jax_extent(meta), _jax_broadcast_padded(meta, R))
            _PyVal(_jax_power_code(ctx, padded...; broadcast), E)
        elseif f in (rem, mod) && length(padded) == 2
            broadcast = (T, _jax_extent(meta), _jax_broadcast_padded(meta, R))
            _PyVal(_jax_remainder_code(ctx, f, padded...; broadcast), E)
        else
            _jax_scalar_or_elementwise(ctx, f, scalars)
        end
        v === nothing && _jax_error("broadcasting `", f, "`", _jax_where(ctx))
        return _PyVal(v.code, T, false, R == 0 ? "" : _jax_extent(meta), "",
                      _jax_broadcast_padded(meta, R))
    end
    # Any other scalar function: a module-level function translated once over
    # scalar arguments, vectorized over the operands.
    # A scalar helper with checks needs the enclosing row's activity. The
    # local element function can close over it and pass it to the helper.
    if R > 0 && ctx.host === nothing &&
       (!isempty(_JAX_GUARDS) || _jax_lane_checks(ctx, f, eltypes))
        code, E = _jax_captured_broadcast(ctx, f, scalars, padded, referenced)
        return _PyVal(code, Array{E,R}, false, _jax_extent(meta), "", _jax_broadcast_padded(meta, R))
    end
    E === Union{} && _jax_error("the broadcast of `", f, "` has no known result type for ", eltypes, _jax_where(ctx))
    before = ctx.mod.trace_raises
    name = _jax_scalar_function!(ctx, f, eltypes)
    # NumPy's `vectorize` needs the result type for empty arrays.
    ctx.host === nothing || return _PyVal("np.vectorize(" * name * ", otypes=[" *
        _host_dtype(E) * "])(" * _jax_args([_host_broadcast_operand(ctx, a) for a in padded]) * ")", T)
    _PyVal(_jax_vectorized_call(ctx, name, padded, E, before), T, false,
           R == 0 ? "" : _jax_extent(meta), "", _jax_broadcast_padded(meta, R))
end

# jnp.vectorize traces the scalar function even for an empty broadcast.
# Only a function that can raise while tracing needs a Python branch. Test
# the combined shape so a singleton repeats zero times, incompatible sizes
# still fail, and an empty matrix keeps its other dimension.
function _jax_vectorized_call(ctx, name, operands, E, before)
    call(args) = "jnp.vectorize(" * name * ")(" * _jax_args(args) * ")"
    ctx.mod.trace_raises != before && E isa Type && isconcretetype(E) && E <: Number ||
        return call(operands)
    args = [_jax_bind!(ctx, :operand, a) for a in operands]
    shapes = ["jnp.shape(" * a.code * ")" for a in args if _jax_is_array(a.T)]
    isempty(shapes) && return call(args)
    shape = first(shapes)
    if length(shapes) > 1
        shape = _jax_fresh(ctx, :broadcast_shape)
        _jax_emit!(ctx, shape * " = jnp.broadcast_shapes(" * join(shapes, ", ") * ")")
    end
    _py_conditional(call(args), "0 not in " * shape, _jax_no_values(E, false, shape))
end

# `f.(Ref(v), 1:3)` gives each call the whole array as the previous call
# left it. In `f.(rows)` or `rows .|> f` the rows can also share storage.
function _jax_check_broadcast_writes(ctx, f, scalars, referenced, rows)
    piped = f === (|>) && length(scalars) == 2 && scalars[2].T isa _JaxCallable ? scalars[2].T.f : f
    if ctx.host === nothing && piped isa _JaxLambda && (any(referenced) || any(rows))
        written = _jax_written_names(piped.body, Set{Symbol}(piped.params), _jax_lambda_callee(piped), _jax_written_arguments(ctx),
                                     Dict{Symbol,Vector{Int}}())
        for (p, ref) in _zip(piped.params, referenced)
            ref && p in written && _jax_error("a broadcast gives `", p, "` whole to each call of a local function (`Ref`), ",
                "and the function writes into it. JAX emission has no translation of that: write into the array in a loop",
                _jax_where(ctx))
        end
        for (p, row) in _zip(piped.params, rows)
            row && p in written && _jax_error("a broadcast calls a local function for each array in `", p, "`, and the function ",
                "writes into it. JAX emission has no translation of that: define the function with `@traceable`, or use a loop",
                _jax_where(ctx))
        end
    end
end
function _jax_captured_broadcast(ctx::_JaxContext, f, scalars, padded, referenced)
    excluded = referenced .| _jax_translation_only.(scalars)
    rows = Bool[!skipped && _jax_is_array(a.T) for (skipped, a) in _zip(excluded, scalars)]
    _jax_check_broadcast_writes(ctx, f, scalars, referenced, rows)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    name = _jax_fresh(ctx, :elementwise)
    params = [_jax_identifier(inner.used, Symbol(:element, k)) for k in findall(!, excluded)]
    inputs = copy(scalars)
    for (k, param) in _zip(findall(!, excluded), params)
        inputs[k] = _PyVal(param, scalars[k].T, ctx.host !== nothing)
    end
    saved = copy(ctx.locals), ctx.host
    ctx.scope = inner
    ctx.host === nothing || (ctx.host = _host_nested_state(ctx, params))
    before = ctx.mod.trace_raises
    v = try
        _jax_call(ctx, f, inputs)
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved[1])
        ctx.host = saved[2]
    end
    _jax_translation_only(v) &&
        _jax_error("returning a callable or type from a broadcast has no JAX translation",
                   _jax_where(ctx))
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * join(params, ", ") * "):")
    append!(outer.lines, inner.lines)
    push!(outer.lines, "    "^inner.indent * "return " * v.code)
    union!(outer.used, inner.used)
    operands = padded[.!excluded]
    ctx.host === nothing && return _jax_vectorized_call(ctx, name, operands, v.T, before), v.T
    vectorize = "np.vectorize(" * name * ", otypes=[" * _host_dtype(v.T) * "])"
    operands = [_host_broadcast_operand(ctx, a) for a in operands]
    vectorize * "(" * _jax_args(operands) * ")", v.T
end

# Whether the code being emitted runs in a lane (`_JAX_LANES`) and `f`'s shared
# helper (`_jax_scalar_function!`), which cannot read it, has a runtime check.
function _jax_lane_checks(ctx::_JaxContext, f, types)
    isempty(_jax_lanes(ctx)) && return false
    get!(ctx.mod.helper_names, (:scalar_checks, objectid(f), Tuple(types))) do
        _jax_scratch_effects(probe -> _jax_scalar_function!(probe, f, types), ctx) != 0
    end
end

# A module-level Python function computing `f` on scalars of `types`.
function _jax_scalar_function!(ctx::_JaxContext, f, types)
    host = ctx.host !== nothing
    key = (:scalar, objectid(f), Tuple(types), host)
    if haskey(ctx.mod.helper_names, key)
        name, raises = ctx.mod.helper_names[key]
        ctx.mod.trace_raises += raises
        _jax_shared_guard_check(ctx, name)
        return name
    end
    raises_before = ctx.mod.trace_raises
    before = _JAX_EFFECTS[]
    named = _jax_vectorized_named_function!(ctx, f, types)
    if named !== nothing
        _jax_shared_effects!(ctx, named, _JAX_EFFECTS[] - before)
        ctx.mod.helper_names[key] = (named, ctx.mod.trace_raises != raises_before)
        return named
    end
    hint = Symbol("_rk_", replace(string(nameof_or(f)), r"[^A-Za-z0-9_]" => "_"), host ? "_np" : "")
    name = _jax_private_identifier(ctx.mod.used, hint)
    ctx.mod.helper_names[key] = (name, false)
    scope = _JaxScope()
    params = [_jax_identifier(scope.used, Symbol(:x, i)) for i in eachindex(types)]
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module,
                        Dict{Symbol,_PyVal}(), nothing; caller = ctx)
    host && (inner.host = _HostState(Set{String}(params)))
    v = _jax_shared_function(ctx, name) do
        _jax_call(inner, f, [_PyVal(p, T) for (p, T) in _zip(params, types)])
    end
    lines = String["def " * name * "(" * join(params, ", ") * "):"]
    append!(lines, scope.lines)
    push!(lines, "    return " * v.code)
    push!(ctx.mod.helpers, host ? _host_helper_text(ctx, join(lines, "\n")) : join(lines, "\n"))
    ctx.mod.helper_names[key] = (name, ctx.mod.trace_raises != raises_before)
    _jax_shared_guard_check(ctx, name)
    name
end
nameof_or(f) = f isa Function && Base.issingletontype(typeof(f)) ? _runtime_call(nameof, f)::Symbol :
    f isa Union{ScalarDerivativeRule,DerivativeRule} ? typeof(f).parameters[1] : :function
eltype_or_self(@nospecialize(T)) = _stored_array(T) ? eltype(T) : T


# A source operation called directly (an embedded kernel's operation spliced
# into another recipe's source, or one step of a derivative rule): its
# runtime-generated body, whose globals are qualified, over the arguments,
# with the operation's module for the names the body leaves to it. The body
# embeds execution copies of the objects its recipe source embeds, and the copy
# of a prepared kernel (a prepared child in a lazy arm, or one of two outputs)
# keeps no plan. A spliced operation retains that recipe source (`source`,
# `_kernel_inline_endpoint_call`), so the body is translated with each copy
# replaced by its object (`_embedded_originals`), as `cpp_source` lowers it.
_jax_call_positional(ctx::_JaxContext, op::_KernelSourceOp, args::Vector{_PyVal}) =
    _jax_source_call(ctx, op.f, args, _kernel_endpoint_source_module(op), getfield(op, :source))
# A source record called without its operation: a lowering's callables table
# holds the record, not the `_KernelSourceOp` around it (`_lowering_tables`),
# so a derivative rule's primal cut calls its records directly.
_jax_call_positional(ctx::_JaxContext,
                     f::Union{_KernelSource,_KernelSplit,_KernelReduction,_KernelBranch},
                     args::Vector{_PyVal}) =
    _jax_source_call(ctx, f, args, _jax_record_module(f))
const _jax_record_module = Emission.record_module
function _jax_source_call(ctx::_JaxContext,
        f::Union{_KernelSource,_KernelSplit,_KernelReduction}, args::Vector{_PyVal}, mod,
        source = _NO_KERNEL_SOURCE)
    params, body, captures = _translation_op_body(f, source)
    length(params) == length(args) ||
        _jax_error("an embedded operation takes ", length(params), " arguments, not ",
                   length(args), _jax_where(ctx))
    body = _stable_spliced_body(body, params, captures, mod)
    ctx.host === nothing ||
        return _jax_bind!(ctx, :value, _jax_source_expr(ctx, body, params, args, mod, captures))
    # The spliced body is translated in place as authored code is: its value
    # is an expression its caller names or reads once, so an arm made of it
    # alone is a `lambda:` or a `jnp.where` (`_jax_conditional`). An argument
    # the body reads more than once is bound first, under the body's own name
    # for it, so its expression is not repeated.
    args = _PyVal[_jax_reads(body, p) > 1 && !_jax_atom(a) ? _jax_bind!(ctx, p, a) : a
                  for (p, a) in _zip(params, args)]
    _jax_source_expr(ctx, body, params, args, mod, captures)
end
# A lazy branch called as a value (a cell's branch spliced into its plate's
# body): its condition over the arguments at `CI`, and an arm over those at
# `TI` or `EI`, as a conditional that keeps the arms lazy.
function _jax_source_call(ctx::_JaxContext, b::_KernelBranch{CI,TI,EI},
                          args::Vector{_PyVal}, mod,
                          source = _NO_KERNEL_SOURCE) where {CI,TI,EI}
    if _translate_whole_branch(b, source)
        return _jax_source_call(ctx, b.call, args, mod, source)
    end
    # The branch's recipe source embeds the objects of both arms.
    condition = _jax_source_call(ctx, b.condition, args[collect(Int, CI)], mod, source)
    v = _jax_conditional(ctx, condition,
                         () -> _jax_source_call(ctx, b.then_arm, args[collect(Int, TI)], mod, source),
                         () -> _jax_source_call(ctx, b.else_arm, args[collect(Int, EI)], mod, source))
    ctx.host === nothing ? v : _jax_bind!(ctx, :value, v)
end
_jax_numeric_literal(code::AbstractString) =
    occursin(r"^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$", code)
# How often `body` reads the name `name` (assignments to it count too, which
# only errs towards binding).
_jax_reads(body, name::Symbol) = body === name ? 1 :
    body isa Expr ? sum((_jax_reads(a, name) for a in body.args); init = 0) : 0
# A Python value reading which twice costs nothing: a name, a dotted name
# (`jnp.inf`) or a number, possibly negated.
_jax_atom(v::_PyVal) =
    occursin(r"^-?(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$",
             v.code)
_jax_source_call(ctx::_JaxContext, f, args::Vector{_PyVal}, mod, source = _NO_KERNEL_SOURCE) =
    _jax_call(ctx, f, args)

# The parameters, body and captures of a source function, refused in this
# target's words (`Emission.operation_body`).
# A function built with `compile_helper` keeps no other source of its generators.
function _jax_op_body(f)
    params, body, captures = Emission.operation_body(_jax_error, f)
    params, Emission.written_generators(_jax_error, body, Emission.record_module(f)), captures
end
_translation_op_body(f, source) = Emission.operation_body(_jax_error, f, source)
const _translate_whole_branch = Emission.translates_whole_branch

# Scalar rules retain their mathematical derivative authority in JAX. The
# adapter contains only activity selection and the scalar chain rule.
_jax_call_positional(ctx::_JaxContext,
        rule::ScalarDerivativeRule{Name,N,Inputs,Primal}, args::Vector{_PyVal}) where {Name,N,Inputs,Primal} =
    _jax_scalar_rule(ctx, rule, args)
_jax_call_positional(ctx::_JaxContext,
        rule::DerivativeRule{Name,N,Inputs,Primal}, args::Vector{_PyVal}) where {Name,N,Inputs,Primal} =
    _jax_derivative_rule(ctx, rule, args)

function _jax_rule_primal(ctx::_JaxContext, rule, Primal, args::Vector{_PyVal})
    value = _jax_rule_body(ctx, Primal, rule.primal_ops, args)
    T = _jax_return_type(rule, Any[a.T for a in args])
    # A primal of static arguments is NumPy's float64 value: rounded in a
    # float32 module (`_jax_float_static`), as the rule's result is not static.
    value.static && (value = _jax_float_static(ctx, _PyVal(value.code, T, true, "", "", 0)))
    _PyVal(value.code, T)
end

# The steps of a rule body that check its arguments before any operation
# (`_lower_with_ops` runs a check reading only inputs at entry).
function _jax_rule_entry_checks(spec)
    signature, steps, _ = spec
    entry = Int[]
    for (k, (output, index, arguments)) in enumerate(steps)
        index === :local && continue
        output === nothing && all(a -> a isa Symbol && a in signature, arguments) || break
        push!(entry, k)
    end
    entry
end

# A scalar rule's helpers are shared by every call site and translated without
# the caller's branch guard, so its entry checks run at each call site instead:
# a check that fails under a data-dependent branch then fails for the lanes
# that take the call, as natively. Every cut checks the same arguments.
function _jax_rule_call_checks!(ctx::_JaxContext, specs, args::Vector{_PyVal})
    emitted = Set{Any}()
    for spec in specs
        env = Dict{Symbol,_PyVal}(_zip(spec[1], args))
        for k in _jax_rule_entry_checks(spec)
            _, index, arguments = spec[2][k]
            (index, arguments) in emitted && continue
            push!(emitted, (index, arguments))
            _jax_call(ctx, _rule_step_check(index), _PyVal[env[a] for a in arguments])
        end
    end
end

function _jax_rule_body(ctx::_JaxContext, spec, ops, args::Vector{_PyVal};
                        entry_checks::Bool = true)
    signature, steps, ret = spec
    env = Dict{Symbol,_PyVal}(_zip(signature, args))
    # The rule's authored declarations (`_rule_step_declared_type`): a
    # declared local converts its assignment, as a plan's declared local does.
    declared = Dict{Symbol,Any}()
    assign!(name, v) = env[name] = haskey(declared, name) ?
        _jax_declared_conversion(ctx, declared[name], v) : v
    skipped = entry_checks ? Int[] : _jax_rule_entry_checks(spec)
    for (k, (output, index, arguments)) in enumerate(steps)
        if index === :local
            declared[output] = _rule_step_declared_type(arguments)
            continue
        end
        k in skipped && continue
        inputs = _PyVal[a isa Symbol ? env[a] : _jax_literal(a) for a in arguments]
        if output === nothing
            # An authored argument check, emitted as a plan's own checks are.
            _jax_call(ctx, _rule_step_check(index), inputs)
            continue
        end
        v = _jax_call(ctx, ops[index], inputs)
        if output isa Symbol
            assign!(output, v)
        else
            bound = _jax_bind!(ctx, :outputs, v)
            for (k, o) in enumerate(output)
                assign!(o, _jax_tuple_element(ctx, bound, _jax_literal(k)))
            end
        end
    end
    ret isa Symbol && return env[ret]
    values = _PyVal[env[r] for r in ret]
    _jax_call_positional(ctx, tuple, values)
end

_jax_rule_function!(ctx, name, spec, ops, types; owner = name) =
    first(_jax_rule_function(ctx, name, spec, ops, types; owner))
function _jax_rule_function(ctx, name, spec, ops, types; owner = name,
                            layouts = nothing, pack = false, guarded = false,
                            entry_checks = guarded)
    scope = _JaxScope()
    params = [_jax_identifier(scope.used, Symbol(:x, i)) for i in eachindex(types)]
    guard = guarded ? _jax_identifier(scope.used, :active) : nothing
    guard === nothing || push!(params, guard)
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module,
                        Dict{Symbol,_PyVal}(), nothing; caller = ctx)
    inner.traced_branches = ctx.traced_branches
    function emit()
        arguments = layouts === nothing ? [_PyVal(p, T) for (p, T) in _zip(params, types)] :
            [_jax_port_unpack(inner, p, T, layout) for (p, T, layout) in _zip(params, types, layouts)]
        # A guarded helper masks its own checks with its caller's activity.
        # A scalar rule's callers check its arguments (`_jax_rule_call_checks!`),
        # guarded or not; a derivative rule's helpers check them themselves.
        _jax_rule_body(inner, spec, ops, arguments; entry_checks)
    end
    # A rule's helpers are keyed without their callers' loops.
    result = guarded ? _jax_without_data_reach(() -> _jax_with_function_guard(emit, scope, guard)) :
                       _jax_shared_function(emit, ctx, owner)
    lines = ["def " * name * "(" * join(params, ", ") * "):"]
    append!(lines, scope.lines)
    push!(lines, "    return " * (pack ? first(_jax_port_pack(inner, result)) : result.code))
    join(lines, "\n"), result
end

# A rule's helpers are shared by its call sites and translated with traced
# parameters (`_jax_rule_function`), so a call passes each integer as a JAX
# value. An integer known while tracing may be a prepared `StaticInt` (a
# prepared count a rule reads is one, `_jax_static_scalar!`), a pytree node
# without leaves: in the helpers it would meet a `jax.lax.cond` arm of the
# traced type (`count = product ? m : zero(m)` of `_logrising_value`), which
# JAX refuses as a different structure (snag `jax-logrising-co-bb43c92a`). A
# Python literal is a leaf already and stays as it is. The call's own checks
# (`_jax_rule_call_checks!`) still read the value known while tracing.
_jax_rule_arguments(ctx::_JaxContext, args::Vector{_PyVal}) =
    _PyVal[_jax_rule_static_integer(a) ? _jax_carry_value(ctx, a) : a for a in args]
_jax_rule_static_integer(a::_PyVal) = a.static && a.T isa Type && a.T <: Integer &&
    !occursin(r"^(?:-?\d+|True|False)$", a.code)

function _jax_scalar_rule(ctx::_JaxContext,
        rule::ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts},
        args::Vector{_PyVal}) where {Name,N,Inputs,Primal,Cuts}
    # Data preparation and literal/shape expressions need ordinary host values.
    (ctx.host !== nothing || all(a -> a.static, args)) &&
        return _jax_rule_primal(ctx, rule, Primal, args)
    types = Tuple(a.T for a in args)
    masked = _jax_scalar_rule_masked(ctx, rule, types)
    name = _jax_scalar_rule_helpers!(ctx, rule, types, masked)
    _jax_rule_call_checks!(ctx, (Primal, Cuts...), args)
    args = _jax_rule_arguments(ctx, args)
    value = _PyVal(name * "(" * _jax_args(args) * ")", _jax_return_type(rule, collect(types)))
    shared = _jax_guarded_scalar(ctx, name, args, value, N, Cuts; masked)
    shared === nothing || return shared
    masked && (value = _PyVal(name * "(" * _jax_args([args; _PyVal(_jax_check_condition(ctx), Bool)]) * ")",
                              value.T))
    _jax_bind!(ctx, :value, value)
end

# A scalar rule's helpers are shared by its call sites and translated without
# their branch guards. Where a call site runs under a data-dependent condition
# and those helpers run a runtime check (a nested rule's, an authored
# argument's, a domain check such as `sqrt`'s), the site calls a masked
# variant instead: each helper takes the site's activity as a last argument,
# `active`, and its checks hold where that is false, as a guarded authored
# function's do (`_jax_function_guard!`). Native code checks only where the
# call runs. Helpers without checks are shared by every site, guarded or not.
function _jax_scalar_rule_masked(ctx, rule, types)
    isempty(_JAX_GUARDS) && isempty(_jax_lanes(ctx)) && return false
    name = get(ctx.mod.helper_names, (:scalar_rule, objectid(rule), types), nothing)
    name === nothing || return get(ctx.mod.helper_names, (:shared_effects, name), 0) != 0
    # Whether the helpers check is known once they are translated. Translate
    # the masked variant into a copy of the module to find out, so a site
    # whose rule checks nothing emits the shared helpers alone.
    get!(ctx.mod.helper_names,
         (:scalar_rule_checks, objectid(rule), types, ctx.traced_branches > 0)) do
        _jax_scratch_effects(probe -> _jax_scalar_rule_helpers!(probe, rule, types, true), ctx) != 0
    end
end

# The runtime checks `f(probe)` emits, where `probe` translates into a copy
# of `ctx`'s module that is then discarded: what a translation would emit,
# without emitting it.
function _jax_scratch_effects(f, ctx::_JaxContext)
    mod = ctx.mod
    # Field by field: the constructor converts each to its type, with methods
    # that StaticArrays extends.
    scratch = _JaxModule()
    for k in fieldnames(_JaxModule)
        v = getfield(mod, k)
        setfield!(scratch, k, v isa Union{AbstractVector,AbstractDict,AbstractSet} ? _runtime_call(copy, v) : v)
    end
    probe = _JaxContext(scratch, _JaxScope(), ctx.recipe, ctx.source_module,
                        Dict{Symbol,_PyVal}(), nothing; caller = ctx)
    probe.traced_branches = ctx.traced_branches
    effects, positions = _JAX_EFFECTS[], _JAX_CELL_POSITIONS[]
    effects_mark = _jax_effects_mark()
    try
        f(probe)
        return _JAX_EFFECTS[] - effects
    finally
        _jax_restore_effects!(effects_mark)
        _JAX_CELL_POSITIONS[] = positions
    end
end

# A scalar rule's module-level helpers for arguments of `types`: its primal, a
# function per group of activity masks computing their partials, and the
# `custom_jvp` rule joining them. A masked variant's helpers take `active`
# last (`_jax_scalar_rule_masked`). The primal's name.
function _jax_scalar_rule_helpers!(ctx, rule::ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts},
                                   types, masked::Bool) where {Name,N,Inputs,Primal,Cuts}
    key = (:scalar_rule, objectid(rule), types)
    masked && (key = (key..., :masked, ctx.traced_branches > 0))
    name = get(ctx.mod.helper_names, key, nothing)
    if name !== nothing
        # Translating them counted their checks; every later call runs them too.
        masked && (_JAX_EFFECTS[] += ctx.mod.helper_names[(:masked_effects, name)])
        return name
    end
    before = _JAX_EFFECTS[]
    name = _jax_private_identifier(ctx.mod.used, Symbol("_rk_", Name, masked ? "_masked" : ""))
    ctx.mod.helper_names[key] = name
    helper(f, spec, ops) = masked ?
        first(_jax_rule_function(ctx, f, spec, ops, types; guarded = true, entry_checks = false)) :
        _jax_rule_function!(ctx, f, spec, ops, types; owner = name)
    push!(ctx.mod.helpers, _jax_custom_jvp!(ctx.mod, helper(name, Primal, rule.primal_ops)))

    # Joint recipes often serve several activity masks. Emit their body
    # once, with the union of its requested outputs; each mask selects
    # only its own partials. No numerical algorithm lives in this adapter.
    groups = Dict{Any,Vector{Int}}()
    for mask in eachindex(Cuts)
        signature, steps, _ = Cuts[mask]
        push!(get!(() -> Int[], groups,
                   (signature, steps, rule.cut_ops[mask])), mask)
    end
    calls = Dict{Int,Tuple{String,Vector{Symbol}}}()
    for masks in sort!(collect(values(groups)); by = first)
        mask = first(masks)
        outputs = unique(Symbol[r for m in masks for r in Cuts[m][3]])
        signature, steps, _ = Cuts[mask]
        cutname = _jax_private_identifier(ctx.mod.used, Symbol(name, "_partials_", mask))
        push!(ctx.mod.helpers, helper(cutname, (signature, steps, Tuple(outputs)), rule.cut_ops[mask]))
        for m in masks
            calls[m] = (cutname, outputs)
        end
    end
    ctx.mod.helper_names[(:scalar_cuts, name)] = calls
    _jax_scalar_jvp!(ctx, name, N, Cuts, calls; masked)
    masked && (ctx.mod.helper_names[(:masked_effects, name)] = _JAX_EFFECTS[] - before)
    name
end

# A scalar rule's `custom_jvp`: each set of active arguments calls the cut
# computing their partials. `guarded` is the call of a conditional cell's
# shared scalar (`_jax_guarded_scalar`), whose first arguments select the
# cells and the demand; `masked`, a rule whose helpers take `active` last,
# which no tangent reaches.
function _jax_scalar_jvp!(ctx, name, N, Cuts, calls; guarded = false, masked = false)
    jvp = _jax_private_identifier(ctx.mod.used, Symbol(name, "_jvp"))
    lines = ["def " * jvp * "(primals, tangents):"]
    if guarded
        push!(lines, "    selected, demand, *args = primals", "    tangents = tangents[2:]")
    elseif masked
        push!(lines, "    tangents = tangents[:-1]")
    end
    append!(lines, [
        "    active = tuple(not isinstance(t, jax.custom_derivatives.SymbolicZero) for t in tangents)",
        "    mask = sum((1 << i) for i, a in enumerate(active) if a)",
        "    if mask == 0:",
        "        value = " * name * "(*primals)",
        "        return value, jnp.zeros_like(value)"])
    for mask in eachindex(Cuts)
        cutname, outputs = calls[mask]
        ret = Cuts[mask][3]
        indices = [i for i in 1:N if (mask >> (i - 1)) & 1 == 1]
        tangent(i) = guarded ?
            _jax_helper!(ctx, "_rk_cell_tangent", _JAX_CELL_TANGENT) * "(selected, tangents[" * string(i - 1) * "])" :
            "tangents[" * string(i - 1) * "]"
        terms = ["values[" * string(findfirst(==(ret[k + 1]), outputs) - 1) *
                 "] * " * tangent(i) for (k, i) in enumerate(indices)]
        call = guarded ? _jax_selected_cut!(ctx, cutname; masked) * "(selected, demand, *args)" :
                         cutname * "(*primals)"
        append!(lines, ["    if mask == " * string(mask) * ":",
            "        values = " * call,
            "        return values[" * string(findfirst(==(ret[1]), outputs) - 1) *
            "], " * join(terms, " + ")])
    end
    push!(lines, name * ".defjvp(" * jvp * ", symbolic_zeros=True)")
    push!(ctx.mod.helpers, join(lines, "\n"))
end

# A prepared kernel called as a function (a distribution endpoint a helper
# calls): a module-level function translated from its plan, once per kernel
# and argument types.
function _jax_call_positional(ctx::_JaxContext, k::PreparedKernel, args::Vector{_PyVal},
                              hint::Symbol = length(k.plan.want) == 1 ? only(k.plan.want).name : :kernel)
    p = k.plan
    # An execution copy (`_execution_copy_object`) keeps the compiled body and
    # discards the plan this translation reads. A body that embeds one is
    # translated with its original (`_embedded_originals`) wherever its recipe
    # source reaches the translation; say which kernel it is where none does.
    p === _EXECUTION_PLAN && _jax_error("the embedded prepared kernel for `",
        join((v.name for v in outputs(k)), ", "), "` (called with ", length(args),
        " arguments) is an execution copy whose plan was discarded, and no recipe ",
        "source that embeds the kernel itself reached its call", _jax_where(ctx))
    length(p.have) == length(args) ||
        _jax_error("a prepared kernel of ", length(p.have), " inputs called with ",
                   length(args), _jax_where(ctx))
    # Internal calls carry logical lengths and record fields in addition to
    # their physical arrays. The public signature builder below accepts only
    # types and cannot represent these ports.
    # The kernel keeps its own rewrite setting, as a native caller keeps it
    # (a literal child stays a call; a simplifying one is spliced rewritten).
    batching = k.f isa _ArrayFunction ? k.f.batching : nothing
    _with_simplify(k.simplify) do
        batching === nothing && return _jax_plan_call(ctx, k, p, args, hint)
        _jax_plan_call(ctx, k, _jax_batched_plan(ctx, k, batching), args, hint)
    end
end

# A batched kernel (`plate(spec; batched, reduce)`) is called with its plan's
# ports, the batched ones broadcast: the plan of that call is a plate over
# its plan, the cell, mapping those ports and passing the others whole, and
# the reduction of the cells' values. One per kernel and module.
function _jax_batched_plan(ctx::_JaxContext, k::PreparedKernel, batching::_PlateBatching)
    get!(ctx.mod.helper_names, (:batched_plan, objectid(k))) do
        cell = k.plan
        positions = _plate_batching_positions(batching)
        reduce = _plate_batching_reduce(batching)
        reduce === nothing || reduce === :+ || reduce === (+) ||
            _jax_error("a batched kernel reducing its cells with `", reduce,
                       "` has no JAX translation; `+` (the default) and `nothing` have one",
                       _jax_where(ctx))
        g = Graph()
        have = Value[value!(g, v.name, i in positions ? Any : valtype(v))
                     for (i, v) in enumerate(cell.have)]
        want = only(cell.want)
        atomic = Tuple(i for i in eachindex(have) if !(i in positions))
        cells = value!(g, reduce === nothing ? want.name : Symbol(want.name, :_cells), Any)
        add!(g, Tuple(have) => cells, _authored_plate_op(k, atomic))
        reduce === nothing && return plan(g; have = Tuple(have), want = (cells,))
        total = value!(g, want.name, valtype(want))
        add!(g, cells => total, sum)
        plan(g; have = Tuple(have), want = (total,))
    end
end

function _host_plan_call(ctx, owner, p::Plan, args, hint)
    scope = _JaxScope()
    params, passed = String[], _PyVal[]
    arguments = _PyVal[_host_function_input!(scope, params, passed, v.name, a)
                       for (v, a) in _zip(p.have, args)]
    written = _host_written_arguments(ctx, passed)
    key = (:host_kernel, objectid(owner), _tuple(_host_input_key(a) for a in args), written)
    name = get(ctx.mod.helper_names, key, nothing)
    if name === nothing
        name = _jax_private_identifier(ctx.mod.used, Symbol("_rk_", hint, "_np"))
        inner = _JaxContext(ctx.mod, scope, ctx.recipe, Main, Dict{Symbol,_PyVal}(), nothing;
                            caller = ctx)
        inner.host = _HostState(Set{String}(params); in_function = true)
        union!(inner.host.enclosing, params[collect(Bool, written)])
        for (v, arg) in _zip(p.have, arguments)
            if !_jax_translation_only(arg)
                for declaration in _authored_boundary_declarations(p.graph, v)
                    _jax_authored_argument(inner, declaration.type, arg; boundary = true)
                end
                T = arg.T
                if _jax_nested_rows(T)
                    _jax_emit!(inner, arg.code * " = " * _host_input!(inner, arg.code, T))
                elseif _jax_ragged(T)
                    _jax_emit!(inner, arg.code * " = [np.asarray(a) for a in " * arg.code * "]")
                elseif _jax_is_array(T) && eltype(T) <: Number
                    _jax_emit!(inner, arg.code * " = np.asarray(" * arg.code * ")")
                end
            end
            scope.values[canon_id(p.graph, v.id)] = arg
        end
        _jax_plan!(inner, p)
        values = _PyVal[_host_read(inner, _jax_lookup(inner, p.graph, output)) for output in p.want]
        any(_jax_translation_only, values) &&
            _jax_error("returning a callable or reference from a kernel has no host translation",
                       _jax_where(ctx))
        ret = length(values) == 1 ? only(values) : _jax_call_positional(inner, tuple, values)
        lines = String["def " * name * "(" * join(params, ", ") * "):"]
        append!(lines, scope.lines)
        ret.T === Union{} || push!(lines, "    return " * ret.code)
        push!(ctx.mod.helpers, _host_helper_text(ctx, join(lines, "\n")))
        ctx.mod.helper_names[key] = name
        ctx.mod.helper_names[(:host_kernel_type, name)] = ret.T
    end
    T = ctx.mod.helper_names[(:host_kernel_type, name)]
    call_args = _PyVal[_jax_translation_only(a) ? a : _host_read(ctx, a) for a in passed]
    _jax_bind!(ctx, :value, _PyVal(name * "(" * _jax_args(call_args) * ")", T, true))
end

function _jax_plan_call(ctx, owner, p::Plan, args, hint = nothing)
    ctx.host === nothing ||
        return _host_plan_call(ctx, owner, p, args, something(hint, nameof_or(owner)))
    function emit(inner, arguments)
        for (input, argument) in _zip(p.have, arguments)
            _jax_define!(inner, p.graph, input, argument; bind=false)
        end
        _jax_plan!(inner, p)
        values = [_jax_lookup(inner, p.graph, output) for output in p.want]
        length(values) == 1 ? only(values) : _jax_call_positional(inner, tuple, values)
    end
    _jax_named_function_call(ctx, owner, [v.name for v in p.have], args,
        ReactiveKernels, emit, () -> emit(ctx, args), "from its kernel plan", hint)
end

# A prepared child a source calls (a distribution's `standardized` step):
# its prepared kernel, named after the child.
_jax_call_positional(ctx::_JaxContext, c::_KernelPreparedChild, args::Vector{_PyVal}) =
    _jax_call_positional(ctx, c.kernel, args, c.name)

# A kernel prepared for a named or nested WANT: its results in that shape.
function _jax_call_positional(ctx::_JaxContext, k::_ShapedKernel{S,N}, args::Vector{_PyVal}) where {S,N}
    v = _jax_bind!(ctx, :results, _jax_call_positional(ctx, k.target, args))
    _jax_shaped_results(S, N == 1 ? _PyVal[v] : _PyVal[_jax_record_field(v, i) for i in 1:N])
end
_jax_shaped_results(position::Int, flat) = flat[position]
function _jax_shaped_results(shape::Union{Tuple,NamedTuple}, flat)
    fields = _PyVal[_jax_shaped_results(s, flat) for s in values(shape)]
    T = Tuple{(f.T for f in fields)...}
    _jax_record_value(fields, shape isa NamedTuple ? NamedTuple{keys(shape),T} : T)
end
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_ShapedKernel, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_call_positional(ctx, op, inputs))

# An authored kernel called as a function, which Julia runs as
# `prepare(spec)(args...)` (a binder's data-only definition `m = mean_of(x)`
# calling a program-level `@kernel`): that prepared kernel, prepared once per
# module. Called with no arguments, a kernel is a graph view, not a value; and
# a kernel with keyword arguments or defaults fills them by its signature.
function _jax_call_positional(ctx::_JaxContext, spec::KernelSpec, args::Vector{_PyVal})
    isempty(args) && _jax_error("the kernel `", spec, "` called with no arguments is a ",
                                "graph view, not a value", _jax_where(ctx))
    k = get!(() -> prepare(spec), ctx.mod.helper_names, (:prepared_spec, objectid(spec)))
    k isa PreparedKernel ||
        _jax_error("the kernel `", spec, "` has keyword arguments or defaults; its call ",
                   "has no JAX translation", _jax_where(ctx))
    _jax_call_positional(ctx, k, args)
end

# A prepared kernel with keyword arguments or defaults, as a runtime helper
# holds the one it calls (`_helper_capture`): its signature's source around its
# prepared kernel (`_provided_source`), which fills them as Julia does.
function _jax_call_positional(ctx::_JaxContext, k::_KernelSignatureCallable, args::Vector{_PyVal})
    v = _jax_traceable_call(ctx, k, args)
    v === nothing && _jax_error("the kernel `", k.target, "` does not accept argument types ",
        Tuple(_jax_argument_type(a) for a in args), _jax_where(ctx))
    v
end

# A kernel object called with values (`lognormal(mu, s)`,
# `gamma(; shape, scale)`): its `KernelObjectValue`, held while translating as
# the record of its parameters behind the object itself, a structural first
# field. It is translation-only (`_jax_translation_only`), so a function it is
# passed to is translated in place; there a field read is the parameter, and
# an endpoint the call of the endpoint's kernel (`_jax_kernel_object_property`).
function _jax_call_positional(ctx::_JaxContext, f::Union{_KernelObjectSkeleton,KernelObjectSpec},
                              args::Vector{_PyVal})
    names = _kernel_object_parameter_names(f)
    names isa Tuple{Vararg{Symbol}} && length(names) == length(args) ||
        _jax_error("the kernel object `", f, "` called with ", length(args), " value(s); its ",
                   "parameters are ", names === nothing ? "named only" : join(names, ", "),
                   _jax_where(ctx))
    _jax_kernel_object_value(ctx, f, names, args)
end
function _jax_call_keywords(ctx::_JaxContext, f::Union{_KernelObjectSkeleton,KernelObjectSpec},
                            args::Vector{_PyVal}, kw)
    isempty(kw) && return _jax_call_positional(ctx, f, args)
    isempty(args) && !all(p -> first(p) in (:have, :want), kw) ||
        _jax_error("the kernel object `", f, "` called with both positional and named ",
                   "parameters, or as a graph view", _jax_where(ctx))
    _jax_kernel_object_value(ctx, f, Tuple(first.(kw)), _PyVal[last(p) for p in kw])
end
function _jax_kernel_object_value(ctx::_JaxContext, f, names, args::Vector{_PyVal})
    for a in args
        _jax_translation_only(a) && _jax_error("the kernel object `", f, "` called with `",
            a.code, "`: a kernel-valued port has no JAX translation", _jax_where(ctx))
    end
    P = NamedTuple{names,Tuple{(_jax_argument_type(a) for a in args)...}}
    T = KernelObjectValue{typeof(f),P}
    _PyVal("<" * string(_kernel_object_name(_kernel_object_skeleton(f))) * ">",
           _JaxAggregate(T, _PyVal[_PyVal("<kernel object>", _JaxCallable(f)); args]),
           all(a -> a.static, args))
end
function _jax_kernel_object_property(ctx::_JaxContext, x::_PyVal, name::Symbol)
    object = _jax_callable(x.T.fields[1])
    names = fieldnames(x.T.T.parameters[2])
    parameters = x.T.fields[2:end]
    k = findfirst(==(name), names)
    k === nothing || return parameters[k]
    name === :object && return x.T.fields[1]
    name === :parameters && return _PyVal("<tuple>",
        _JaxAggregate(x.T.T.parameters[2], parameters), _all_of(p -> p.static, parameters))
    spec = try
        _kernel_object_value_endpoint(object, names, name)
    catch err
        err isa ArgumentError || rethrow()
        _jax_error(err.msg, _jax_where(ctx))
    end
    _PyVal("<" * string(name) * ">", _JaxCallable(_JaxKernelObjectEndpoint(spec, parameters)))
end
_jax_call_positional(ctx::_JaxContext, e::_JaxKernelObjectEndpoint, args::Vector{_PyVal}) =
    _jax_call_positional(ctx, e.spec, _PyVal[e.parameters; args])
# A call head read from a local (`d.cdf(x)`), or a function written in place: its
# value, called.
_jax_local_rooted(ctx::_JaxContext, ex) = ex isa Symbol ? _jax_has_local(ctx, ex) :
    _jax_function_literal(ex) || Meta.isexpr(ex, :macrocall) && ex.args[1] === _JAX_REFUSED_FUNCTION ||
    ex isa Expr && ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode &&
        _jax_local_rooted(ctx, ex.args[1])

# A `@traceable` helper, or a method whose source a registered provider
# supplies: its authored body over the arguments, as the compiled
# path reads it. Its locals are scoped to the call.
function _jax_traceable_call(ctx::_JaxContext, f, args::Vector{_PyVal}, kw = Pair{Symbol,_PyVal}[]; tracked = 0)
    source = _jax_traceable_body(ctx, f, args, kw)
    source === nothing && return nothing
    names, body, mod, inputs = source
    _jax_inside_call(ctx, f, Any[_jax_argument_type(a) for a in args]) do
        ctx.host === nothing ||
            return _host_function_call(ctx, f, names, body, mod, args, inputs; kw)
        call = _jax_authored_call(ctx, f)
        given = call === nothing ? nothing : _jax_take_given!(ctx, call, args, inputs)
        if tracked != 0
            # A separate signature keeps ordinary calls of this helper unchanged.
            flag = _jax_unused_name(_jax_all_symbols!(Set(names), body), "same_array")
            body = _jax_tracking_body(body, names[tracked], flag)
            names = Symbol[names..., flag]
            inputs = _PyVal[inputs..., _PyVal("True", Bool)]
        end
        _jax_authored_function_call(ctx, f, names, body, mod, inputs, given)
    end
end

# `translate()`, the code of a call of `f`, unless the call belongs to a
# recursion without an end (`_translation_endless`).
function _jax_inside_call(translate, ctx::_JaxContext, f, types)
    signature = Tuple{Core.Typeof(f),types...}
    endless = _translation_endless(_JAX_SOURCE_CALLS, signature)
    endless === nothing || _jax_error("the function `", f, "` ", first(endless), ". Its translation follows every ",
        "call, so it has no end. Use a loop", _jax_where(ctx))
    push!(_JAX_SOURCE_CALLS, signature)
    try
        return translate()
    finally
        pop!(_JAX_SOURCE_CALLS)
    end
end
# The calls of helpers being translated, outermost first, by signature.
const _JAX_SOURCE_CALLS = Any[]

# `f`'s recorded or provided source over `args`: `(names, body, module,
# inputs)`, or `nothing`.
function _jax_traceable_body(ctx::_JaxContext, f, args::Vector{_PyVal}, kw = Pair{Symbol,_PyVal}[])
    # A function passed as an argument dispatches on its own type (a stable
    # rewrite's `_rk_log_of(exp, x)` selects its `::typeof(exp)` method).
    types = Any[_jax_argument_type(a) for a in args]
    all(T -> T isa Type, types) || return nothing
    source = _traceable_keyword_source(typeof(f), types...)
    if source !== nothing
        # A more specific unrecorded method must keep its own body. Julia's
        # keyword sorter may select a different method than a positional call.
        calltypes, expected = if isempty(kw)
            (Tuple{typeof(f),types...}, source[4])
        else
            KT = NamedTuple{Tuple(first.(kw)),Tuple{(_jax_argument_type(a) for (_, a) in kw)...}}
            (Tuple{typeof(Core.kwcall),KT,typeof(f),types...}, source[8])
        end
        called = try which(calltypes) catch; nothing end
        (called === nothing || called.sig != expected) && (source = nothing)
    end
    source === nothing && isempty(kw) && (source = _traceable_source(typeof(f), types...))
    # A method a package generates: its source from a registered provider.
    # Julia selects the method of a keyword call by its positional argument
    # types alone, so a keyword call asks the same question; only a source
    # that declares keyword formals binds the call's keywords. Without them
    # the call keeps its translation from lowered code.
    source === nothing && (source = _provided_source(f, types))
    source === nothing || isempty(kw) || length(source) >= 7 || (source = nothing)
    source === nothing && return nothing
    names, body, mod = source
    length(source) >= 5 && (body = _jax_static_parameters(body, source[5]))
    # A Vararg source's last formal is the tuple of the trailing arguments.
    inputs = _traceable_arguments(source, args, rest -> _jax_call_positional(ctx, tuple, rest))
    inputs === nothing && return nothing
    inputs = _PyVal[v for v in inputs]
    names = collect(Symbol, names)
    length(source) >= 9 && !isempty(source[9]) &&
        return _jax_default_forward(f, source, names, inputs, kw)
    length(source) >= 7 && ctx.host === nothing && _jax_check_left_out(ctx, f, first.(kw))
    length(source) >= 7 && _jax_bind_keywords!(ctx, f, source, names, inputs, kw)
    names, body, mod, inputs
end

# Julia's optional-positional wrappers fill the omitted arguments and call the
# function again. Redispatch before binding keyword defaults: the filled-in
# types can select a more specific method with a different body or defaults.
function _jax_default_forward(f, source, names, inputs, kw)
    positional = Any[names...]
    body = Expr(:block)
    for declaration in source[9]
        formal = declaration.args[1]
        name = formal isa Symbol ? formal : formal.args[1]
        expression = _jax_static_parameters(declaration.args[2], source[5])
        push!(body.args, Expr(:(=), name, expression))
        push!(positional, name)
    end
    parameters = Expr(:parameters)
    for (key, value) in kw
        name = Symbol("_kw_", key)
        while name in names || (let tried = name; _any_of(taken -> taken === tried, positional) end)
            name = Symbol(name, "_")
        end
        push!(names, name)
        push!(inputs, value)
        push!(parameters.args, Expr(:kw, key, name))
    end
    call = isempty(kw) ? Expr(:call, QuoteNode(f), positional...) :
        Expr(:call, QuoteNode(f), parameters, positional...)
    push!(body.args, call)
    names, body, source[3], inputs
end

# Bind defaults in the method's lexical scope, left to right, and only when
# omitted. All bound values remain arguments of the emitted helper, including
# runtime array extents and keyword values that differ between calls.
function _jax_bind_keywords!(ctx, f, source, names, inputs, kw)
    saved = (ctx.locals, ctx.source_module, ctx.captures)
    ctx.locals = Dict{Symbol,_PyVal}(_zip(names, inputs))
    ctx.source_module = source[3]
    ctx.captures = nothing
    remaining = Dict(kw)
    try
        for declaration in source[7]
            defaulted = declaration isa Expr && declaration.head === :kw
            formal = defaulted ? declaration.args[1] : declaration
            typed = formal isa Expr && formal.head === :(::)
            name = typed ? formal.args[1] : formal
            name isa Symbol || _jax_error("the keyword declaration `", declaration,
                                           "` of `", f, "`", _jax_where(ctx))
            value = if haskey(remaining, name)
                pop!(remaining, name)
            elseif defaulted
                expression = _jax_static_parameters(declaration.args[2], source[5])
                _jax_expr(ctx, expression)
            else
                _jax_error("required keyword `", name, "` is missing from `", f, "`", _jax_where(ctx))
            end
            if typed
                annotation = _jax_static_parameters(formal.args[2], source[5])
                T = _jax_type_argument(ctx, annotation)
                S = _jax_argument_type(value)
                T isa Type && S isa Type && S <: T ||
                    _jax_error("keyword `", name, "` of `", f, "` must have type ",
                               annotation, "; got ", S, _jax_where(ctx))
            end
            # Singleton functions and type values are passed structurally by
            # the helper emitter, never assigned from their display strings.
            ctx.host === nothing || (value = _host_read(ctx, value))
            callable = value.T isa Type && value.T <: Function && Base.issingletontype(value.T)
            value = _jax_atom(value) || callable || _jax_type_of_value(value) !== nothing ?
                value : _jax_bind!(ctx, name, value)
            ctx.locals[name] = value
            push!(names, name)
            push!(inputs, value)
        end
        isempty(remaining) || _jax_error("unknown keywords to `", f, "`: ",
                                         join(keys(remaining), ", "), _jax_where(ctx))
    finally
        ctx.locals, ctx.source_module, ctx.captures = saved
    end
    nothing
end

# Whether a call of `f` reaches the default translation (recorded source or
# lowered code): no translation hook has a method for `f` itself.
function _jax_default_translation(f)
    F = typeof(f)
    which(_jax_call, Tuple{_JaxContext,F,Vector{_PyVal},Any}) ===
        which(_jax_call, Tuple{_JaxContext,Any,Vector{_PyVal},Any}) &&
    which(_jax_call_keywords, Tuple{_JaxContext,F,Vector{_PyVal},Any}) ===
        which(_jax_call_keywords, Tuple{_JaxContext,Any,Vector{_PyVal},Any}) &&
    which(_jax_call_positional, Tuple{_JaxContext,F,Vector{_PyVal}}) ===
        which(_jax_call_positional, Tuple{_JaxContext,Function,Vector{_PyVal}}) &&
    which(_jax_function_call, Tuple{_JaxContext,F,Vector{_PyVal}}) ===
        which(_jax_function_call, Tuple{_JaxContext,Any,Vector{_PyVal}})
end

# A broadcast of a helper with a named function (`toy_mean.(a, b, t)` of an
# authored `toy_mean`) vectorizes that function itself when it takes exactly
# the scalar arguments, rather than a private wrapper around a call of it.
# Otherwise `nothing` (a function with no named form, or one that needs
# extra bound/guard arguments, a tuple-valued result or its caller's scope).
function _jax_vectorized_named_function!(ctx::_JaxContext, f, types)
    ctx.host === nothing && isempty(_JAX_GUARDS) && f isa Function &&
        Base.issingletontype(typeof(f)) && _jax_default_translation(f) || return nothing
    scope = _JaxScope()
    inner = _JaxContext(ctx.mod, scope, ctx.recipe, ctx.source_module,
                        Dict{Symbol,_PyVal}(), nothing; caller = ctx)
    params = [_jax_identifier(scope.used, Symbol(:x, i)) for i in eachindex(types)]
    args = [_PyVal(p, T) for (p, T) in _zip(params, types)]
    defined = nothing
    source = _jax_traceable_body(inner, f, args)
    if source !== nothing
        names, body, mod, inputs = source
        emit(c, arguments) = _jax_function_body(c, names, body, mod, arguments)
        defined = _jax_named_function!(inner, f, names, inputs, mod, emit,
                                       "from its authored source")
    elseif !_jax_internal_function(f) &&
           _jax_return_type(f, Any[types...]) !== Union{}
        m = try
            which(Tuple{typeof(f), types...})
        catch
            nothing
        end
        if m !== nothing && !m.isva && length(Base.method_argnames(m)) == length(types) + 1 &&
           length(try _jax_lowered_code(f, types) catch; () end) == 1
            emit_lowered(c, arguments) = _jax_lowered_call(c, f, arguments)
            defined = _jax_named_function!(inner, f, Base.method_argnames(m)[2:end], args,
                                           ctx.source_module, emit_lowered,
                                           "from its Julia definition")
        end
    end
    defined === nothing && return nothing
    name, v, bounds, passed, flat, _, _ = defined
    passed == params && isempty(bounds) && flat === nothing && isempty(v.extent) &&
        isempty(v.limit) && v.origin === nothing || return nothing
    name
end

# Source-backed helpers keep their authored names and formal arguments. The
# extra extent/bound arguments are the same runtime representation used by
# plates; none is a value baked into the module from a particular dataset.
# `given`: what the call says that its arguments share (`_JaxGiven`). The
# function takes the arrays of the caller that this is spelled with as well.
function _jax_authored_function_call(ctx, f, names, body, source_module, inputs, given = nothing)
    emit(inner, arguments) = _jax_function_body(inner, names, body, source_module, arguments, given)
    inline() = _jax_source_expr(ctx, body, names, inputs, source_module, nothing; given)
    given === nothing && return _jax_named_function_call(ctx, f, names, inputs, source_module, emit, inline,
                                                         "from its authored source")
    _jax_named_function_call(ctx, f, Symbol[names..., map(_jax_hidden_name, given.shared.hidden)...],
                             _PyVal[inputs..., given.hidden...], source_module, emit, inline,
                             "from its authored source"; given)
end

# A function's body, translated in the function's own scope.
function _jax_function_body(ctx::_JaxContext, names, body, mod::Module, arguments, given = nothing)
    formals, body, mod, captures = _jax_function_source(names, body, mod)
    if given !== nothing
        # The function's own names of the values it is given besides its arguments.
        given = _JaxGiven(given.shared, arguments[length(formals)+1:end], given.trailing)
        arguments = arguments[1:length(formals)]
    end
    _jax_source_expr(ctx, body, formals, arguments, mod, captures; function_body = true, given)
end
# The formals, body, module and captures of a function whose source is `body`
# over `names`. The source of a `compile_helper` function is only a call of the
# record that holds its authored body (`_provided_source`). That body is the
# function's, on the device and on the host, so what holds for a function's
# body (which arrays are its own, which arguments it writes) is read from the
# authored statements. A record spliced into another source is no function's
# body (`_jax_source_call`).
function _jax_function_source(names, body, mod::Module)
    Meta.isexpr(body, :call, length(names) + 1) && body.args[1] isa QuoteNode &&
        body.args[1].value isa _KernelSource && all(body.args[2:end] .=== names) ||
        return names, body, mod, nothing
    record = body.args[1].value
    formals, body, captures = _jax_op_body(record)
    mod = _jax_record_module(record)
    formals, _stable_spliced_body(body, formals, captures, mod), mod, captures
end

# A plain helper without recorded source, outside Julia and ReactiveKernels:
# its straight-line lowered code becomes a named function as well, with the
# method's argument names and the function's docstring, so an authored helper
# reads as one whether or not it is `@traceable`. Julia's and ReactiveKernels'
# own functions, a Vararg method and a closure stay translated in place.
function _jax_named_lowered_call(ctx::_JaxContext, f, args::Vector{_PyVal})
    ctx.host === nothing && f isa Function && Base.issingletontype(typeof(f)) &&
        !_jax_internal_function(f) || return nothing
    types = Any[_jax_argument_type(a) for a in args]
    _all_of(T -> T isa Type, types) || return nothing
    m = try
        which(Tuple{typeof(f), types...})
    catch
        return nothing
    end
    m.isva && return nothing
    names = Base.method_argnames(m)[2:end]
    length(names) == length(args) || return nothing
    infos = try
        _jax_lowered_code(f, types)
    catch
        return nothing
    end
    length(infos) == 1 || return nothing
    # A lowered dispatcher can pass the callable, its arguments and its
    # scalar result to an adapter. A contextual helper closes over these
    # inputs. If its entire body returns the result, keep the expression
    # visible to proofs such as _jax_map_sign. Check the selected overload
    # and allow only the empty statements left by e.g. @inline.
    if !isempty(_JAX_LOWERING_STACK) && _any_of(a -> a.T isa _JaxCallable, args) &&
       _any_of(_jax_contextual_value, args) && _jax_is_scalar(last(args).T)
        code = only(infos).code
        ret = last(code)
        ret isa Core.ReturnNode && isdefined(ret, :val) &&
            ret.val === Core.SlotNumber(length(args) + 1) &&
            _all_of(isnothing, @view code[1:end-1]) && return last(args)
    end
    emit(inner, arguments) = _jax_lowered_call(inner, f, arguments)
    inline() = _jax_lowered_call(ctx, f, args)
    _jax_named_function_call(ctx, f, names, args, ctx.source_module, emit, inline,
                             "from its Julia definition")
end

const _jax_internal_function = Emission.is_internal_function
const _jax_internal_module = Emission.is_internal_module

# A helper a reader does not call: an emitter-internal one, or one whose
# authored name already marks it private (`_scaled`).
_jax_private_function(f) = startswith(String(nameof_or(f)), "_") || _jax_internal_function(f)

# Julia passes arrays by reference: a helper that writes its array argument in
# place (`w[i] += x`, also through a helper it calls) writes its caller's
# array, which the caller reads afterwards (a sequential update shared across
# calls). A JAX array is a value, so the helper's function returns each array
# argument it wrote after its value (`_jax_written_parameters`), and the caller
# rebinds the local it passed to the written value (`_jax_writeback!`), as
# host preparation writes the caller's array itself (`_host_function_call`).
#
# A device source is translated in a frame: its scope, its input names,
# whether it is a function's body, its source, its locals (final, for a
# function's body), the locals a callee wrote back in it, and for each array
# argument the body rebinds by name (`w = copy(w)`) its value just before
# (`detached`), or, rebound inside a loop, branch or `let` (`ambiguous`),
# nothing: which writes reach the caller then depends on the path taken.
mutable struct _JaxFrame
    scope::_JaxScope
    names::Vector{Symbol}
    function_body::Bool
    source::Any
    locals::Dict{Symbol,_PyVal}
    written::Set{Symbol}
    detached::Dict{Symbol,_PyVal}
    ambiguous::Set{Symbol}
    lets::Int
    private_arrays::Set{Symbol}
    fresh_arrays::Dict{Symbol,Any}
    matrix_reshape_sources::Dict{Symbol,Symbol}
    # The length of each axis of a fresh array, as its allocation spells it,
    # and of each slice that a mapped loop's step owns, every spelling known
    # (`_jax_mapped_rows`).
    fresh_lengths::Dict{Symbol,Vector{String}}
    owned_rows::Dict{Symbol,Vector{Vector{String}}}
end
_JaxFrame(scope, names, function_body, source, locals) =
    _JaxFrame(scope, names, function_body, source, locals, Set{Symbol}(),
              Dict{Symbol,_PyVal}(), Set{Symbol}(), 0, Set{Symbol}(),
              Dict{Symbol,Any}(), Dict{Symbol,Symbol}(), Dict{Symbol,Vector{String}}(),
              Dict{Symbol,Vector{Vector{String}}}())
_jax_frame() = (frames = _jax_frames(); isempty(frames) ? nothing : last(frames))
# A function body's argument rebound by name: Julia's writes until here
# reached the caller's array, and later ones reach the new value.
function _jax_rebinding!(ctx::_JaxContext, s::Symbol)
    frame = _jax_frame()
    frame !== nothing && frame.function_body && ctx.locals === frame.locals &&
        s in frame.names && haskey(ctx.locals, s) || return
    (haskey(frame.detached, s) || s in frame.ambiguous) && return
    ctx.scope === frame.scope && frame.lets == 0 ?
        (frame.detached[s] = ctx.locals[s]) : push!(frame.ambiguous, s)
    nothing
end
const _JAX_FRAMES_KEY = :reactivekernels_jax_frames
const _JAX_LAST_BODY_KEY = :reactivekernels_jax_last_body
const _JAX_CALL_ARGUMENTS_KEY = :reactivekernels_jax_call_arguments
_jax_frames() = get!(() -> _JaxFrame[], task_local_storage(), _JAX_FRAMES_KEY)::Vector{_JaxFrame}
# The last function body translated (set by its frame), returned and replaced.
function _jax_last_body!(frame)
    previous = get(task_local_storage(), _JAX_LAST_BODY_KEY, nothing)
    task_local_storage(_JAX_LAST_BODY_KEY, frame)
    previous
end
# An authored call's argument expressions, for the named function the call
# reaches (`_jax_take_call_arguments!`): which local a written argument is.
# A splatted call's positions are not its expressions' (`nothing`).
function _jax_with_call_arguments(f, ctx::_JaxContext, callee, arguments, call = nothing)
    stack = get!(() -> Any[], task_local_storage(), _JAX_CALL_ARGUMENTS_KEY)::Vector{Any}
    splat = any(a -> a isa Expr && a.head === :..., arguments)
    push!(stack, (callee, ctx.locals, splat ? nothing : Any[arguments...], call))
    try
        f()
    finally
        pop!(stack)
    end
end
function _jax_take_call_arguments!(ctx::_JaxContext, f)
    stack = get(task_local_storage(), _JAX_CALL_ARGUMENTS_KEY, nothing)
    (stack === nothing || isempty(stack)) && return nothing
    callee, locals, arguments, call = last(stack)
    callee === f && locals === ctx.locals || return nothing
    stack[end] = (nothing, nothing, arguments, call)
    arguments
end
# The authored call of `f` that is being translated.
function _jax_authored_call(ctx::_JaxContext, f)
    stack = get(task_local_storage(), _JAX_CALL_ARGUMENTS_KEY, nothing)
    (stack === nothing || isempty(stack)) && return nothing
    callee, locals, _, call = last(stack)
    callee === f && locals === ctx.locals ? call : nothing
end

# The names a source rebinds (`x = v`, `x += v`, loop and `let` targets) and
# those it writes by index (`x[i] = v`, `x[i] += v`) or whole (`x .= v`), as
# `_jax_destructure!` translates each; an anonymous function's body keeps its own.
function _jax_write_targets!(rebound::Set{Symbol}, inplace::Set{Symbol}, ex)
    ex isa Expr || return
    ex.head in (:quote, :inert, :->, :function) && return
    (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 &&
        _jax_write_target!(rebound, inplace, ex.args[1])
    _jax_dotted_store(ex) && _jax_write_target!(inplace, inplace, ex.args[1])
    _each(a -> _jax_write_targets!(rebound, inplace, a), ex.args)
end
function _jax_write_target!(rebound, inplace, target)
    target isa Expr && target.head === :(::) && (target = target.args[1])
    if target isa Symbol
        push!(rebound, target)
    elseif target isa Expr && target.head === :ref
        while target isa Expr && target.head === :ref
            target = target.args[1]
        end
        target isa Symbol && push!(inplace, target)
    elseif target isa Expr && target.head === :tuple
        _each(t -> _jax_write_target!(rebound, inplace, t), _jax_target_parts(target))
    end
end

# The array arguments a function's body (`frame`) wrote in place, by index or
# through a helper it called, as `position => value`: the caller's array as
# the body left it, or as it was when the body rebound the name.
function _jax_written_parameters(f, names, arguments, frame::_JaxFrame, given = nothing)
    rebound, inplace = Set{Symbol}(), Set{Symbol}()
    # The translation notes the stores it added (`_jax_added_store`).
    _jax_write_targets!(rebound, inplace, _jax_kept_stores(a -> false, frame.source))
    written = Pair{Int,_PyVal}[]
    for (k, (formal, a)) in enumerate(_zip(names, arguments))
        # A store through another argument can refresh a tuple field
        # for a read here. The caller already propagates that store
        # from the written argument, so the tuple needs no writeback.
        given === nothing || k in given.shared.written || _symbol_in(formal, given.shared.stored) || continue
        if _symbol_in(formal, frame.written) && a.T isa Type && a.T <: Union{Tuple,NamedTuple}
            _jax_error("the helper `", f, "` writes an array in its tuple argument `", formal,
                       "`, but cannot return the changed tuple to the caller. Pass the array itself")
        end
        _jax_is_array(a.T) && !_jax_slots(a) && _symbol_haskey(frame.locals, formal) || continue
        n = formal::Symbol
        # A loop can carry an argument for a possible store through another
        # name. Even when the types rule out that store, the loop gives the
        # argument a new spelling. Require a store in the source or one the
        # translation actually made (through another name or a callee).
        n in inplace || n in frame.written || continue
        n in frame.ambiguous &&
            _jax_error("the helper `", f, "` writes its array argument `", n, "` and ",
                       "rebinds it inside a loop, branch or `let`, so which writes reach ",
                       "its caller depends on the path taken; its caller writeback has no ",
                       "JAX translation (rebind it once, before any write: `", n, " = copy(",
                       n, ")`)")
        value = get(frame.detached, n, frame.locals[n])
        value.code == a.code || push!(written, k => value)
    end
    written
end

# The caller's side of a helper that wrote array argument `param` (passed as
# the authored expression `argument`; `nothing` when unknown): the local it
# names takes the written value `final`, as Julia's caller reads its array.
function _jax_writeback!(ctx::_JaxContext, f, param, argument, final::_PyVal)
    frame = _jax_frame()
    if argument isa Symbol && haskey(ctx.locals, argument)
        s = argument
        # An input of a computation that is not a function (a kernel
        # recipe, a spliced body, a branch arm) is shared with the
        # computations that read it later, which a rebound name is not.
        frame !== nothing && !frame.function_body && s in frame.names &&
            _jax_error("the helper `", f, "` writes `", s, "` in place, a value this computation ",
                       "receives; later reads of `", s, "` would not see the write in JAX. Pass a ",
                       "local copy (`copy(", s, ")`) instead", _jax_where(ctx))
        l = ctx.locals[s]
        _jax_writeback_reaches(ctx, frame, s, l) ||
            _jax_error("the helper `", f, "` writes its argument `", s, "` in place inside a ",
                       "loop or branch that does not carry `", s, "`: neither assigns it nor ",
                       "names a function before translation whose `@traceable` source writes it ",
                       "(`_jax_carried_names!`); its caller writeback has no JAX translation ",
                       "there", _jax_where(ctx))
        name = _jax_fresh(ctx, s)
        _jax_emit!(ctx, name * " = " * final.code)
        ctx.locals[s] = _PyVal(name, l.T, false, l.extent, l.limit, l.padded,
                               l.origin isa _JaxDenseRows ? l.origin : nothing, l.field_extents)
        frame === nothing || push!(frame.written, s)
        return
    end
    _jax_fresh_array(ctx, argument) && return
    argument === nothing && _jax_error("the helper `", f, "` writes its argument `", param,
        "` in place, and this call (a kernel statement, or lowered code) has no local its JAX ",
        "translation can rebind; write a local array (`w = copy(...)`) inside a `@traceable` ",
        "helper and call the writing helper there", _jax_where(ctx))
    _jax_error("the helper `", f, "` writes its argument `", param, "` in place; its JAX ",
               "translation takes a local name or a new array (`copy(x)`) there, as Julia ",
               "writes the caller's value, which another expression may share", _jax_where(ctx))
end
# A rebinding of `s` (now `l`) inside a loop body or branch arm reaches the
# code after it only through that construct's carry (`_jax_carried_names!`):
# the local's value must be bound in the current scope (a loop's carried
# name, or one bound there), not an enclosing one, or the scope is a branch
# arm that carries `s` out (`_JaxScope`'s `carried`).
function _jax_writeback_reaches(ctx::_JaxContext, frame, s::Symbol, l::_PyVal)
    frame !== nothing && ctx.scope === frame.scope && return true
    parent = ctx.scope.parent
    parent === nothing && return true
    s in ctx.scope.carried && return true
    m = match(r"^[A-Za-z_][A-Za-z0-9_]*", l.code)
    m !== nothing && !(m.match in parent.used)
end

# The value of `f` over `inputs` through its named function, defining that
# function on its first use (`emit` translates the body in the function's
# scope); `inline()` translates it in place when its value exists only during
# translation (a type, a closure).
function _jax_named_function_call(ctx, f, names, inputs, source_module, emit, inline, origin,
                                  hint = nothing; given = nothing)
    arguments = _jax_take_call_arguments!(ctx, f)
    defined = _jax_named_function!(ctx, f, names, inputs, source_module, emit, origin, hint; given)
    defined === nothing && return inline()
    name, v, bounds, passed, flat, identity, lengths, written = defined
    call = name * "(" * join([passed; bounds], ", ") * ")"
    result = if _jax_plain_function_result(v)
        _jax_bind!(ctx, name, _PyVal(call, v.T, v.static, "", "", v.padded, v.origin))
    else
        returned = _jax_bind!(ctx, name, _PyVal(call, Any))
        _jax_identity_return(ctx, _jax_function_return!(ctx, v, flat, returned.code), identity, lengths,
                             returned.code)
    end
    isempty(written) && return result
    # The value, then each array argument the function wrote (`_jax_writeback!`).
    for (j, k) in enumerate(written)
        argument = arguments === nothing || k > length(arguments) ? nothing : arguments[k]
        _jax_writeback!(ctx, f, names[k], argument, _jax_record_field(result, j + 1))
    end
    _jax_record_field(result, 1)
end

# A literal prepared child (`simplify = false`) stays a call of its own in a
# native caller (`_literal_body_call`, codegen.jl), and Enzyme accumulates its
# adjoint before adding it to its caller's. Under JAX's ordinary reverse the
# child's function is `jax.jit`ed for the same reason: JAX transposes a jitted
# call as a unit, so the derivative contributions inside the child are summed
# before they meet its caller's. Spliced, a caller's later read of a shared
# input is added between two of the child's terms; where those cancel
# (`loggamma(x + n) - loggamma(x)` at `x = 2^62`, where `x + n == x`) the
# caller's contribution is absorbed and lost. Arguments known while tracing
# stay static, as the child needs them (a size, a branch). Only a function
# whose parameters are its plain numeric arguments is wrapped; any other keeps
# the spliced form.
function _jax_literal_child_boundary!(lines, ctx, f, name, v, arguments, params, contextual)
    f isa PreparedKernel && !f.simplify && !contextual && !v.static || return
    length(arguments) == length(params) || return
    _all_of(_zip(arguments, params)) do (a, param)
        a.code == param && a.T isa Type &&
            (a.static ? a.T <: Number : a.T <: Union{Number,AbstractArray{<:Number}})
    end || return
    static = findall(a -> a.static, arguments) .- 1
    indices = "(" * join(static, ", ") * (isempty(static) ? ")" : ",)")
    if _any_of(a -> a.static && !(a.T <: Integer), arguments)
        helper = _jax_helper!(ctx, "_rk_jit_static_scalars", _JAX_JIT_STATIC_SCALARS)
        push!(lines, name * " = " * helper * "(" * name * ", " * indices * ")")
    else
        push!(lines, name * " = jax.jit(" * name * ", static_argnums=" * indices * ")")
    end
    nothing
end

# `jax.jit` keys a static argument by Python equality, which equates the two
# signed zeros: a trace for `-0.0` would serve `0.0`. Each static scalar is
# keyed by its type, dtype and bytes; the child still receives the scalar.
const _JAX_JIT_STATIC_SCALARS = """
def _rk_jit_static_scalars(function, positions):
    class StaticScalar:
        def __init__(self, value):
            self.value = value
            array = np.asarray(value)
            self.key = (type(value), array.dtype, array.tobytes())

        def __hash__(self):
            return hash(self.key)

        def __eq__(self, other):
            return type(self) is type(other) and self.key == other.key

    def inner(*args):
        return function(*(arg.value if i in positions else arg for i, arg in enumerate(args)))

    compiled = jax.jit(inner, static_argnums=positions)

    def call(*args):
        return compiled(*(StaticScalar(arg) if i in positions else arg for i, arg in enumerate(args)))

    return call
"""

# A returned length that is one of the function's own length arguments (the
# field of a retained tuple passed through, `getfield(pair, 2)`): the caller
# reads its own expression for that length, which keeps the length's prepared
# flat positions for a later `reduce(vcat, cells)`. `identity` pairs each
# packed result length with its source length, by parts for a joined one. A
# helper within a cell can return a joined row before the enclosing plate is
# known.
function _jax_identity_extents(scope, v, result)
    out = Pair{String,_JaxJoinedLength}[]
    for (e, p) in _zip((v.extent, v.field_extents...), (result.extent, result.field_extents...))
        isempty(e) || isempty(p) || push!(out, p => _jax_joined_length(scope, e))
    end
    out
end
# Each length expression of a function's arguments (`inner`, its parameters)
# mapped to the caller's for the same length (`outer`, what it passed).
function _jax_argument_extents!(out, inner::_PyVal, outer::_PyVal)
    for (a, b) in _zip((inner.extent, inner.limit, inner.field_extents...),
                      (outer.extent, outer.limit, outer.field_extents...))
        isempty(a) || isempty(b) || (out[a] = b)
    end
    # An unpadded vector's length is its stored one.
    isempty(inner.extent) && _jax_is_array(inner.T) && _jax_rank(inner.T) == 1 &&
        (out[_py_atom(inner.code) * ".shape[0]"] = _py_atom(outer.code) * ".shape[0]")
    if inner.T isa _JaxAggregate && outer.T isa _JaxAggregate
        foreach((x, y) -> _jax_argument_extents!(out, x, y), inner.T.fields, outer.T.fields)
    elseif inner.T isa _JaxCallable && outer.T isa _JaxCallable &&
           ((inner.T.f isa _JaxClosure && outer.T.f isa _JaxClosure) ||
            (inner.T.f isa _JaxLambda && outer.T.f isa _JaxLambda))
        foreach((x, y) -> _jax_argument_extents!(out, x, y), inner.T.f.captures,
                outer.T.f.captures)
    end
    out
end
# The caller's expression for the function's length expression `e`: an
# argument's own length, or a field of one (`pair_lengths[1]` of a tuple whose
# fields share one lengths value), else `nothing`.
_jax_caller_length(lengths, e) = _jax_caller_length(lengths, _field(String, e))
function _jax_caller_length(lengths, e::String)
    haskey(lengths, e) && return lengths[e]
    m = match(r"^([A-Za-z_][A-Za-z0-9_]*)((?:\[[0-9]+\])+)$", e)
    m === nothing && return nothing
    base = get(lengths, m[1], nothing)
    base === nothing ? nothing : _py_atom(base) * m[2]
end
function _jax_identity_return(ctx, v, identity, lengths, returned)
    sub = Dict{String,String}()
    function caller(e)
        length = _jax_caller_length(lengths, e)
        length === nothing && haskey(ctx.mod.helper_names, (:broadcast_length, e)) || return length
        parts = [_jax_caller_length(lengths, part) for part in ctx.mod.helper_names[(:broadcast_length, e)]]
        _all_of(!isnothing, parts) ? _jax_broadcast_extent(ctx, parts) : nothing
    end
    for (p, joined) in identity
        rows, widths = map(caller, joined.rows), map(caller, joined.widths)
        _any_of(isnothing, [rows; widths]) && continue
        extent = replace(p, "__rk_function_result__" => returned)
        if joined.numbers == 0 && isempty(widths) && length(rows) == 1
            sub[extent] = only(rows)
        else
            _jax_record_joined!(ctx.scope, extent, _JaxJoinedLength(joined.numbers, widths, rows))
        end
    end
    isempty(sub) && return v
    swap(e) = get(sub, e, e)
    _PyVal(v.code, v.T, v.static, swap(v.extent), v.limit, v.padded, v.origin,
           map(swap, v.field_extents))
end

# `f`'s named function for arguments like `inputs`: `(name, value, bounds,
# passed, flat, identity, lengths, written)`, the call's arguments being
# `passed` then `bounds` (`identity` and `lengths` for `_jax_identity_return`),
# or `nothing` when the value exists only during translation. A function that
# writes array arguments in place returns the tuple of its value and those
# arguments' final values, in the order of their positions `written`.
_jax_source_captures_key(::Nothing) = nothing
_jax_source_captures_key(c::NamedTuple) =
    NamedTuple{keys(c)}(Tuple(v isa Union{Number,Symbol,Type,Module,Function} ? v : objectid(v)
                              for v in values(c)))
function _jax_input_key(ctx, a::_PyVal)
    # Authored Boolean literals can select a helper's branch while emitting.
    # Values read from data have identifiers, so remain runtime arguments.
    _jax_known_truth(a) && return (:boolean_literal, a.code)
    if a.T isa _JaxAggregate
        return (:aggregate, a.T.T, Tuple(_jax_input_key(ctx, f) for f in a.T.fields))
    elseif a.T isa _JaxCallable && a.T.f isa _JaxClosure
        return (:closure, a.T.f.F, Tuple(_jax_input_key(ctx, c) for c in a.T.f.captures))
    elseif a.T isa _JaxCallable && a.T.f isa _JaxLambda
        f = a.T.f
        return (:lambda, Tuple(f.params), Tuple(f.param_types), _jax_strip_lnns(f.body),
                f.source_module, Tuple(f.capture_names),
                Tuple(_jax_input_key(ctx, c) for c in f.captures),
                _jax_source_captures_key(f.source_captures))
    end
    (a.T, a.static, !isempty(a.extent), !isempty(a.limit), a.padded, a.origin,
     get(ctx.scope.prepared_keys, a.code, nothing),
     Tuple(!isempty(e) for e in a.field_extents),
     Tuple(_jax_flat_kind(ctx, e) for e in (a.extent, a.field_extents...)))
end
function _jax_contextual_input_key(a::_PyVal)
    if a.T isa _JaxAggregate
        return (:aggregate, Tuple(_jax_contextual_input_key(f) for f in a.T.fields))
    elseif a.T isa _JaxCallable && (a.T.f isa _JaxClosure || a.T.f isa _JaxLambda)
        return (:captures, Tuple(_jax_contextual_input_key(c) for c in a.T.f.captures))
    end
    (a.code, a.extent, a.limit)
end
function _jax_has_scan_read(ctx, v::_PyVal)
    haskey(ctx.scope.scan_reads, v.code) && return true
    v.T isa _JaxAggregate && return _any_of(f -> _jax_has_scan_read(ctx, f), v.T.fields)
    v.T isa _JaxCallable && (v.T.f isa _JaxClosure || v.T.f isa _JaxLambda) &&
        return _any_of(c -> _jax_has_scan_read(ctx, c), v.T.f.captures)
    false
end

# Base.Docs.doc needs the REPL on recent Julia versions. Use the authored
# text even when the REPL has already cached a Markdown rendering in .object.
function _jax_doc_text(doc::Base.Docs.DocStr)
    isempty(doc.text) && return string(doc.object)
    io = IOBuffer()
    for part in doc.text
        # Packages can supply a formatter for their interpolated values.
        if applicable(Base.Docs.formatdoc, io, doc, part)
            Base.Docs.formatdoc(io, doc, part)
        else
            print(io, part)
        end
    end
    String(take!(io))
end

function _jax_helper_doc(f, julia_name)
    binding = Base.Docs.Binding(parentmodule(typeof(f)), julia_name)
    docs = String[]
    for m in Base.Docs.modules
        metadata = Base.Docs.meta(m; autoinit = false)
        metadata === nothing && continue
        group = get(metadata, binding, nothing)
        group === nothing && continue
        if isempty(docs)
            custom = Base.Docs.getdoc(f, Union{})
            custom === nothing || return string(custom)
        end
        for sig in group.order
            push!(docs, rstrip(_jax_doc_text(group.docs[sig])))
        end
    end
    isempty(docs) ? nothing : join(docs, "\n\n")
end

function _jax_named_function!(ctx, f, names, inputs, source_module, emit, origin, hint = nothing;
                              given = nothing)
    # Integer provenance and history access proofs refer to the surrounding
    # loop/scan. Keep those helpers lexically nested so the scan can still
    # resolve its access placeholders and prove a bounded history carry.
    # A helper reading a plate cell also closes over that cell's operands.
    contextual = _any_of(a -> _jax_contextual_value(a) || _jax_has_scan_read(ctx, a), inputs)
    lane = contextual ? nothing : _jax_all_conditions(_jax_lanes(ctx))
    key = (:authored_function, objectid(f), Tuple(names),
           given === nothing ? nothing : (string(_jax_shared_key(given.shared)), given.trailing),
           _tuple(_jax_input_key(ctx, a) for a in inputs), !isempty(_JAX_GUARDS), lane !== nothing,
           ctx.traced_branches > 0, _JAX_DATA_REACH[] > 0,
           contextual ? (ctx.scope, _tuple(_jax_contextual_input_key(a) for a in inputs),
                         Tuple(last.(copy(_JAX_GUARDS))), Tuple(_jax_lanes(ctx))) : nothing)
    cached = get(ctx.mod.helper_names, key, nothing)
    scope = _JaxScope(contextual ? ctx.scope : nothing; same_step = contextual)
    params, passed = String[], String[]
    arguments = contextual ? inputs :
        _vector(((n, a),) -> _jax_function_input!(ctx, scope, params, passed, n, a), _PyVal,
                _zip(names, inputs))
    guard = contextual ? nothing : _jax_function_guard!(ctx, scope, params, passed)
    running = lane === nothing ? nothing : _jax_identifier(scope.used, :running)
    if cached === nothing
        inner = _JaxContext(ctx.mod, scope, ctx.recipe, source_module,
                            Dict{Symbol,_PyVal}(), nothing; caller = ctx)
        inner.traced_branches = ctx.traced_branches
        before = _JAX_EFFECTS[]
        raises_before = ctx.mod.trace_raises
        _jax_last_body!(nothing)
        v = if contextual
            emit(inner, arguments)
        else
            _jax_with_function_guard(scope, guard) do
                running === nothing ? emit(inner, arguments) :
                    _jax_with_lane(() -> emit(inner, arguments), scope, running)
            end
        end
        body = _jax_last_body!(nothing)
        effects = _JAX_EFFECTS[] - before
        # Types and callable closures belong to translation. Their captured
        # runtime leaves still need the caller's lexical names.
        (_jax_translation_only(v) || _jax_type_of_value(v) !== nothing) && return nothing
        writes = body === nothing || body.scope !== scope ? Pair{Int,_PyVal}[] :
            _jax_written_parameters(f, body.names, arguments, body, given)
        written = first.(writes)
        isempty(writes) || (v = _jax_call_positional(inner, tuple, _PyVal[v; last.(writes)]))
        julia_name = nameof_or(f)
        name = _jax_named_function(ctx, something(hint, julia_name);
                                   private = _jax_private_function(f))
        text = join(scope.lines, "\n") * "\n" * v.code * "\n" * v.extent * "\n" * v.limit
        bounds = contextual ? String[] : String[bn for (bn, _, _) in _jax_prepared_bounds(ctx.mod)
                  if occursin(Regex("\\b" * bn * "\\b"), text)]
        # Only a runtime check reads the caller's lanes.
        laned = running !== nothing && occursin(Regex("\\b" * running * "\\b"), text)
        laned && push!(params, running)
        append!(params, bounds)
        quantity = hint === nothing ? julia_name : lstrip(name, '_')
        doc = _jax_helper_doc(f, julia_name)
        doc === nothing && (doc = "Compute `$quantity` " * origin * ".")
        signature = [n * ": ArrayLike" for n in params]
        lines = ["def " * name * "(" * join(signature, ", ") * ") -> " *
                 (_jax_plain_function_result(v) ?
                    _jax_return_annotation(:value, [v]) : "tuple") * ":",
                 _jax_docstring(doc, "    ")]
        append!(lines, scope.lines)
        returned, result, flat = _jax_function_result(inner, v)
        identity = _jax_identity_extents(scope, v, result)
        push!(lines, "    return " * returned)
        _jax_literal_child_boundary!(lines, ctx, f, name, v, arguments, params, contextual)
        if contextual
            _each(line -> _jax_emit!(ctx, line), lines)
        else
            push!(ctx.mod.helpers, join(lines, "\n"))
        end
        cached = (name, result, bounds, effects, flat, identity, written, laned,
                  ctx.mod.trace_raises != raises_before)
        ctx.mod.helper_names[key] = cached
    else
        # A reused check still prevents its caller's branch from being
        # discarded, even though this call emits no new helper definition.
        _JAX_EFFECTS[] += cached[4]
        ctx.mod.trace_raises += cached[9]
    end
    name, v, bounds, _, flat, identity, written, laned = cached
    laned && push!(passed, lane)
    lengths = Dict{String,String}()
    # Lexically nested helpers capture these same expressions rather than
    # passing them, but identity field reads still retain their caller lengths.
    foreach((a, b) -> _jax_argument_extents!(lengths, a, b), arguments, inputs)
    (name, v, bounds, passed, flat, identity, lengths, written)
end

_jax_contextual_value(v::_PyVal) =
    (v.origin !== nothing && _jax_symbols(v) === nothing && !_jax_row_metadata(v) &&
     !(v.origin isa _JaxPreparedRecord)) ||
    _jax_contextual_type(v.T)
_jax_contextual_type(T) = false
_jax_contextual_type(T::_JaxAggregate) = any(_jax_contextual_value, T.fields)
_jax_contextual_type(T::_JaxCallable) =
    (T.f isa _JaxClosure || T.f isa _JaxLambda) && _any_of(_jax_contextual_value, T.f.captures)

# A returned value's extents and integer proofs are part of its execution
# boundary too. Return their numerical leaves explicitly, rather than losing
# the proof or retaining a name local to the helper's body.
_jax_plain_function_result(v::_PyVal) = isempty(v.extent) && isempty(v.limit) &&
    (v.origin === nothing || _jax_symbols(v) !== nothing || _jax_row_metadata(v) ||
     _jax_fixed_dims(v) !== nothing || v.origin isa _JaxPreparedRecord)
function _jax_function_result(ctx, v)
    _jax_plain_function_result(v) && return v.code, v, nothing
    parts = String[]
    pack(code) = isempty(code) ? "" : begin
        push!(parts, code)
        "__rk_function_result__[" * string(length(parts) - 1) * "]"
    end
    result = _jax_map_value(v, pack)
    flat = Pair{String,_JaxFlatRows}[]
    extents = isempty(v.field_extents) ? (v.extent,) : v.field_extents
    returned_extents = isempty(v.field_extents) ? (result.extent,) : result.field_extents
    for (extent, returned_extent) in _zip(extents, returned_extents)
        isempty(extent) && continue
        rows = _jax_flat_positions(ctx, extent)
        rows === nothing || push!(flat, returned_extent => _JaxFlatRows(pack(rows.total), rows.prefix))
    end
    "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")"), result, flat
end
function _jax_function_return!(ctx, v, flat, returned)
    code(s) = replace(s, "__rk_function_result__" => returned)
    result = _jax_map_value(v, code)
    if flat !== nothing
        for (extent, rows) in flat
            ctx.scope.flat_positions[code(extent)] = _JaxFlatRows(code(rows.total), rows.prefix)
        end
    end
    result
end
_jax_map_value(v::_PyVal, code) = _PyVal(code(v.code), v.T, v.static,
    code(v.extent), code(v.limit), v.padded, _jax_map_origin(v.origin, code),
    map(code, v.field_extents))
_jax_map_origin(origin, code) = origin
_jax_map_origin(o::_JaxOrigin, code) =
    _JaxOrigin(o.key, o.position, code(o.offset), o.path, code(o.scale))
_jax_map_origin(o::_JaxBetween, code) =
    _JaxBetween(_jax_map_value(o.lo, code), _jax_map_value(o.hi, code))
_jax_map_origin(o::_JaxRecordLayout, code) = isempty(o.axis_extent) ? o :
    _JaxRecordLayout(o.fields, code(o.axis_extent), o.padded_axes)

# A module-level function cannot close over a caller's branch/plate mask.
# Pass that mask explicitly, then translate the body in its own guard scope.
function _jax_active_condition(ctx)
    isempty(_JAX_GUARDS) && return nothing
    guards = String[]
    for (parent, guard) in _JAX_GUARDS
        _jax_scope_within(ctx.scope, parent) ||
            _jax_error("a function's active condition is outside its caller's scope", _jax_where(ctx))
        push!(guards, guard)
    end
    foldl((a, b) -> "jnp.logical_and(" * a * ", " * b * ")", guards)
end
# That condition together with the lanes, for a helper whose checks alone read
# it, or `nothing`.
function _jax_check_condition(ctx)
    guard = _jax_active_condition(ctx)
    _jax_all_conditions(guard === nothing ? _jax_lanes(ctx) : [_jax_lanes(ctx); guard])
end
function _jax_function_guard!(ctx, scope, params, passed)
    guard = _jax_active_condition(ctx)
    guard === nothing && return nothing
    name = _jax_identifier(scope.used, :active)
    push!(params, name)
    push!(passed, guard)
    name
end
function _jax_with_function_guard(f, scope, guard)
    saved = copy(_JAX_GUARDS)
    empty!(_JAX_GUARDS)
    try
        guard === nothing ? f() : _jax_with_guard(f, scope, guard)
    finally
        empty!(_JAX_GUARDS)
        append!(_JAX_GUARDS, saved)
    end
end
# A module-level helper every call site shares (a derivative rule's primal
# and partials, a broadcast scalar function) is keyed without its caller's
# active condition, and its body cannot read the caller's branch masks: it is
# translated under none, so a source-backed helper it calls is too. A runtime
# check inside it would run on lanes a guarded caller masks out, so such a
# caller refuses it (`_jax_shared_guard_check`), as `_jax_masked_check` does.
function _jax_shared_function(f, ctx, owner::AbstractString)
    before = _JAX_EFFECTS[]
    try
        return _jax_without_data_reach(() -> _jax_with_function_guard(f, nothing, nothing))
    finally
        _jax_shared_effects!(ctx, owner, _JAX_EFFECTS[] - before)
    end
end
function _jax_shared_effects!(ctx, owner::AbstractString, n::Integer)
    key = (:shared_effects, owner)
    ctx.mod.helper_names[key] = get(ctx.mod.helper_names, key, 0) + n
end
function _jax_shared_guard_check(ctx, owner::AbstractString)
    isempty(_JAX_GUARDS) && return nothing
    get(ctx.mod.helper_names, (:shared_effects, owner), 0) == 0 && return nothing
    _jax_error("a runtime check in a helper called under a condition that depends on data ",
               "has no JAX translation", _jax_where(ctx))
end

_jax_function_input!(ctx, scope, params, passed, hint, v::_PyVal) =
    _jax_function_input!(ctx, scope, params, passed, hint, v, v.T)
function _jax_function_input!(ctx, scope, params, passed, hint, v::_PyVal, T)
    T === Bool && v.static && v.code in ("True", "False") && return v
    if T isa Type && T <: Function && Base.issingletontype(T)
        return _PyVal(v.code, _JaxCallable(T.instance), true)
    end
    type = _jax_type_of_value(v)
    type === nothing || return _PyVal(v.code, _JaxCallable(type), true)
    union!(scope.used, ctx.mod.used)
    name = _jax_identifier(scope.used, hint)
    push!(params, name); push!(passed, v.code)
    key = get(ctx.scope.prepared_keys, v.code, nothing)
    key === nothing || (scope.prepared_keys[name] = key)
    extent = isempty(v.extent) ? "" : _jax_identifier(scope.used, Symbol(hint, :_lengths))
    limit = isempty(v.limit) ? "" : _jax_identifier(scope.used, Symbol(hint, :_bound))
    function carry_flat(source, target, hint)
        flat = _jax_flat_positions(ctx, source)
        if flat == _JAX_FULL_ROWS
            scope.flat_positions[target] = flat
        elseif flat !== nothing
            flat_name = _jax_identifier(scope.used, Symbol(hint, :_total))
            push!(params, flat_name); push!(passed, flat.total)
            scope.flat_positions[target] = _JaxFlatRows(flat_name, flat.prefix)
        end
    end
    if !isempty(extent)
        push!(params, extent); push!(passed, v.extent)
        isempty(v.field_extents) && carry_flat(v.extent, extent, hint)
    end
    field_extents = Tuple(begin
        if isempty(source)
            ""
        else
            target = extent * "[" * string(i - 1) * "]"
            carry_flat(source, target, Symbol(hint, :_, i))
            target
        end
    end for (i, source) in enumerate(v.field_extents))
    if !isempty(limit)
        push!(params, limit); push!(passed, v.limit)
    end
    _PyVal(name, T, v.static, extent, limit, v.padded, v.origin, field_extents)
end
function _jax_function_input!(ctx, scope, params, passed, hint, v::_PyVal, T::_JaxCallable)
    if T.f isa _JaxClosure
        captures = [_jax_function_input!(ctx, scope, params, passed, Symbol(hint, :_, i), a)
                    for (i, a) in enumerate(T.f.captures)]
        return _PyVal(v.code, _JaxCallable(_JaxClosure(T.f.F, captures)), v.static)
    elseif T.f isa _JaxLambda
        captures = [_jax_function_input!(ctx, scope, params, passed, Symbol(hint, :_, n), a)
                    for (n, a) in _zip(T.f.capture_names, T.f.captures)]
        return _PyVal(v.code, _JaxCallable(_JaxLambda(
            T.f.params, T.f.param_types, T.f.body, T.f.source_module,
            T.f.capture_names, captures, T.f.source_captures, T.f.write_error)), v.static)
    end
    v
end
function _jax_function_input!(ctx, scope, params, passed, hint, v::_PyVal, T::_JaxAggregate)
    fields = _vector(((i, a),) -> _jax_function_input!(ctx, scope, params, passed, Symbol(hint, :_, i), a),
                     _PyVal, enumerate(T.fields))
    _PyVal(v.code, _JaxAggregate(T.T, fields), v.static)
end

const _jax_static_parameters = Emission.splice_static_parameters

# A plain Julia helper with no translation of its own: its lowered code, when
# that is straight-line or has terminal forward branches. Loops and joins
# still require recorded source, whose structured control flow is retained.
const _JAX_LOWERING_STACK = Any[]

function _jax_lowered_call(ctx::_JaxContext, f, args::Vector{_PyVal})
    f isa Function || f isa Type || return nothing
    # A function, type or module passed on as an argument (lowered code reads
    # globals as `_JaxCallable`s) dispatches on its own type.
    types = Any[_jax_argument_type(a) for a in args]
    all(T -> T isa Type, types) || return nothing
    # A type's constructor is lowered only where it builds an immutable struct
    # (`_record_struct`); every other type keeps its own translation.
    f isa Type && !_record_struct(Core.Compiler.return_type(f, Tuple{types...})) && return nothing
    key = (f, Tuple(types))
    key in _JAX_LOWERING_STACK && _jax_error("the function `", f, "` calls itself with argument ",
        "types (", join(types, ", "), ") in its lowered code, which has no JAX ",
        "translation", _jax_where(ctx))
    push!(_JAX_LOWERING_STACK, key)
    try
        return _jax_inside_call(() -> _jax_lowered_call_body(ctx, f, args, types), ctx, f, types)
    finally
        pop!(_JAX_LOWERING_STACK)
    end
end

# `Base.code_lowered(f, Tuple{types...})`, without code of this package that hangs
# on the methods Base calls there (DataStructures extends one).
function _jax_lowered_code(f, types)
    signature = Base.signature_type(f, Tuple{types...})
    found = Base._methods_by_ftype(signature, -1, Base.get_world_counter())
    found isa Vector && length(found) == 1 || return Core.CodeInfo[]
    m = (only(found)::Core.MethodMatch).method
    Base.hasgenerator(m) && return _runtime_call(Base.code_lowered, f, Tuple{types...})
    [Base.uncompressed_ast(m)]
end
function _jax_lowered_code(f::_JaxClosure, types)
    m = which(Tuple{f.F, types...})
    Base.hasgenerator(m) && return Core.CodeInfo[]
    [Base.uncompressed_ast(m)]
end
function _jax_call_positional(ctx::_JaxContext, f::_JaxClosure, args::Vector{_PyVal})
    v = _jax_lowered_call(ctx, f, args)
    v === nothing && _jax_error("the captured callable `", f.F, "` has no JAX translation",
                               _jax_where(ctx))
    v
end

function _jax_lowered_call_body(ctx::_JaxContext, f, args::Vector{_PyVal}, types)
    m = try
        which(Tuple{_jax_callable_type(f), types...})
    catch
        nothing
    end
    # Julia 1.13 forwards even a positional call through pairs((;)). For
    # Base's unary methods, pass the original capture so writes reach the
    # caller's array. More specific methods still need their own bodies.
    if f isa _JaxClosure && m !== nothing && m.module === Base &&
            m.sig in (Tuple{Base.Fix1,Any}, Tuple{Base.Fix2,Any})
        g, x = f.captures
        y = only(args)
        return _jax_call(ctx, _jax_function_of(g), f.F <: Base.Fix1 ? [x, y] : [y, x])
    end
    infos = try
        _jax_lowered_code(f, types)
    catch
        return nothing
    end
    length(infos) == 1 || return nothing
    ci = only(infos)
    # Forward jumps are ordinary acyclic joins; each returning region follows
    # them without unrolling a data-dependent loop. `cpp_source` reads the
    # same code (`_lowered_source`).
    (; cyclic_or_exceptional, writes) = _lowered_control(ci)
    cyclic_or_exceptional &&
        _jax_error("the function `", f, "` has loops or branches, so its lowered code is ",
                   "not translated", _jax_where(ctx), ". Define it with `@traceable` (its ",
                   "authored body is translated), author it as a kernel, or give it a ",
                   "`ReactiveKernelsJAX.translate_call` method; for a method ",
                   "a package generates, the package supplies its source with ",
                   "`ReactiveKernels.register_source_provider!`")
    ssa = Vector{Any}(undef, length(ci.code))
    # A call whose value is read once stays an expression at that read, as an
    # authored body composes it (`level + trend * t`, not three temporaries); a
    # value read more than once, or never (its call may be an effect), is
    # bound. An assignment binds the authored local's name.
    uses = zeros(Int, length(ci.code))
    count_uses(x) = x isa Core.SSAValue ? (uses[x.id] += 1; nothing) :
        x isa Expr ? _each(count_uses, x.args) : nothing
    for st in ci.code
        st isa Core.ReturnNode ? (isdefined(st, :val) && count_uses(st.val)) :
        st isa Core.GotoIfNot ? count_uses(st.cond) : count_uses(st)
    end
    # A Vararg method's last slot holds its trailing arguments as one tuple.
    # `splats` keeps them as values, so a splat of that slot (`g(args...)`,
    # lowered `Core._apply_iterate`) passes them on as they came.
    nfixed = m !== nothing && m.isva ? Int(m.nargs) - 2 : length(args)
    slots = Dict{Int,_PyVal}(i + 1 => a for (i, a) in enumerate(args[1:nfixed]))
    slots[1] = _PyVal("<callable>", _JaxCallable(f))
    splats = Dict{Int,Vector{_PyVal}}()
    fields = Dict{Int,Vector{_PyVal}}()
    if nfixed < length(args) || (m !== nothing && m.isva)
        rest = args[nfixed+1:end]
        # A function or type among them has no Python value, so the tuple
        # exists only to be splatted (`value` refuses any other read of it).
        any(a -> a.T isa _JaxCallable, rest) ||
            (slots[nfixed + 2] = _jax_call_positional(ctx, tuple, rest))
        splats[nfixed + 2] = rest
    end
    # The method's static parameters (`where T`), as the call's types bind them.
    sparams = try
        ccall(:jl_type_intersection_with_env, Any, (Any, Any),
              Tuple{_jax_callable_type(f), types...}, m.sig)[2]
    catch
        Core.svec()
    end
    # A slot and the SSA copies Julia makes of it (including the destination
    # of a dotted assignment) refer to one allocation. Keep that reference
    # stable and look up its current functional value only at a read.
    buffers = writes ? Dict{String,Tuple{_PyVal,Bool}}() : nothing
    reference(x) = x isa Core.SSAValue ? ssa[x.id] :
        x isa Expr && x.head === :boundscheck ? _jax_literal(true) :
        x isa Expr && x.head === :static_parameter ?
            (x.args[1] <= length(sparams) && !(sparams[x.args[1]] isa TypeVar) ?
             _jax_global_value(ctx, sparams[x.args[1]], :parameter) :
             _jax_error("an unbound static parameter in `", f, "`", _jax_where(ctx))) :
        x isa Core.SlotNumber ? (haskey(slots, x.id) ? slots[x.id] :
                                 haskey(splats, x.id) ?
                                 _jax_error("the Vararg arguments of `", f, "` hold a function ",
                                            "or type and are read other than splatted",
                                            _jax_where(ctx)) :
                                 _jax_error("an unassigned local in `", f, "`")) :
        x isa Core.Argument ? slots[x.n] :
        x isa Expr && x.head === :new ? _jax_lowered_new(ctx, value(x.args[1]),
                                                       _PyVal[value(a) for a in x.args[2:end]]) :
        x isa GlobalRef ? _jax_global_value(ctx, getglobal(x.mod, x.name), x.name) :
        x isa QuoteNode ? _jax_global_value(ctx, x.value, :constant) :
        x isa Number ? _jax_literal(x) :
        _jax_global_value(ctx, x, :constant)
    function value(x, escape = true)
        v = reference(x)
        buffers === nothing && return v
        entry = get(buffers, v.code, nothing)
        entry === nothing && return v
        current, writable = entry
        # A view, captured value or aggregate can outlive the next write.
        # Without writeback through it only reads remain sound.
        escape && writable && (buffers[v.code] = (current, false))
        current
    end
    function region(start)
        i = start
        while i <= length(ci.code)
            st = ci.code[i]
            if st isa Core.ReturnNode
                return isdefined(st, :val) ? value(st.val) : _PyVal("None", Union{}, true)
            elseif st isa Core.GotoNode
                i = Int(st.label)
                continue
            elseif st isa Core.GotoIfNot
                # Translate each returning region under the
                # ordinary source conditional, including its lazy error effects.
                condition = value(st.cond)
                saved_ssa, saved_slots = copy(ssa), copy(slots)
                saved_splats, saved_fields = copy(splats), copy(fields)
                saved_buffers = buffers === nothing ? nothing : copy(buffers)
                arm(next) = () -> begin
                    copyto!(ssa, saved_ssa)
                    empty!(slots); merge!(slots, saved_slots)
                    empty!(splats); merge!(splats, saved_splats)
                    empty!(fields); merge!(fields, saved_fields)
                    buffers === nothing || merge!(empty!(buffers), saved_buffers)
                    region(next)
                end
                return _jax_conditional(ctx, condition, arm(i + 1), arm(Int(st.dest)))
            elseif st isa Expr && st.head === :(=)
                id = (st.args[1]::Core.SlotNumber).id
                hint = _jax_slot_hint(ci, id)
                # An expression a single-read call left unbound is bound here.
                v = _jax_bind!(ctx, hint, value_of_rhs(ctx, st.args[2], value, reference,
                                                       buffers, splats, fields; hint))
                slots[id] = v
                delete!(splats, id)
                ssa[i] = v
            elseif st isa Expr && st.head === :call
                ssa[i] = value_of_rhs(ctx, st, value, reference, buffers, splats, fields;
                                      hint = uses[i] == 1 ? nothing : :t)
                _jax_lowered_fields!(fields, i, st, value)
            elseif st isa Expr && st.head in (:meta, :code_coverage_effect, :inbounds, :boundscheck)
                ssa[i] = nothing
            elseif st === nothing || st isa LineNumberNode || st isa Core.NewvarNode
                ssa[i] = nothing
            else
                ssa[i] = reference(st)
            end
            i += 1
        end
        _jax_error("the lowered code of `", f, "` does not return", _jax_where(ctx))
    end
    region(1)
end
function value_of_rhs(ctx::_JaxContext, rhs, value, reference, buffers, splats, fields; hint = :t)
    rhs isa Expr && rhs.head === :call || return reference(rhs)
    callee = rhs.args[1]
    # In a method with `where T`, Julia can put the static parameter directly
    # in the callee slot of `T(x)`. Resolve it in the same scope as a read of T.
    g = callee isa GlobalRef ? getglobal(callee.mod, callee.name) :
        callee isa Union{Core.SSAValue,Core.SlotNumber,Core.Argument} ||
            Meta.isexpr(callee, :static_parameter) ?
            _jax_callable(value(callee)) :
        callee isa QuoteNode ? callee.value : callee
    bind(v) = hint === nothing ? v : _jax_bind!(ctx, hint, v)
    g === Core._apply_iterate &&
        return bind(_jax_lowered_splat(ctx, rhs.args[2:end], value, splats, fields))
    g === Core.kwcall &&
        return bind(_jax_lowered_kwcall(ctx, rhs.args[2:end], value, fields))
    buffers === nothing && return bind(_jax_call(ctx, g, _PyVal[value(a) for a in rhs.args[2:end]]))
    if g === Base.materialize! && length(rhs.args) == 3
        dest = reference(rhs.args[2])
        entry = get(buffers, dest.code, nothing)
        entry !== nothing && last(entry) ||
            _jax_error("`materialize!` needs a fresh local array whose aliases have not escaped",
                       _jax_where(ctx))
        updated = _jax_broadcast_store!(ctx, dest.code, first(entry), value(rhs.args[3], false), rhs)
        buffers[dest.code] = (updated, true)
        return dest
    end
    # These reads compute values without retaining an alias to the buffer.
    escape = !any(f -> f === g, (Base.broadcasted, length, size, eltype, typeof, sum, similar))
    args = _PyVal[value(a, escape) for a in rhs.args[2:end]]
    result = bind(_jax_call(ctx, g, args))
    if ctx.host === nothing && result.T isa Type && result.T <: Array{<:Real} &&
       (any(f -> f === g, (similar, zeros, ones, fill)) ||
        g isa Type && g <: Array && !isempty(args) && args[1].T === UndefInitializer)
        result = _jax_bind!(ctx, something(hint, :buffer), result)
        buffers[result.code] = (result, true)
    end
    result
end
# The name a lowered assignment binds: its authored local's, when it has one.
function _jax_slot_hint(ci, id)
    names = ci.slotnames
    id <= length(names) || return :t
    name = String(names[id])
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", name) ? Symbol(name) : :t
end
# `f(args...; kw...)` in lowered code, `Core.kwcall(NamedTuple{names}(values),
# f, args...)`: the call with those keyword arguments, as source spells it.
# `fields` holds the values of the tuples the lowered code built, so each
# keyword argument is the value it was given, not an element read of a tuple.
function _jax_lowered_kwcall(ctx::_JaxContext, args, value, fields)
    nt = value(args[1])
    nt.T isa Type && nt.T <: NamedTuple && _jax_is_tuple(nt.T) ||
        _jax_error("a keyword call whose keyword arguments are not known while emitting",
                   _jax_where(ctx))
    names = fieldnames(nt.T)
    values = args[1] isa Core.SSAValue && haskey(fields, args[1].id) ? fields[args[1].id] :
        [_jax_tuple_element(ctx, nt, _PyVal(string(k), Int, true)) for k in eachindex(names)]
    kw = Pair{Symbol,_PyVal}[n => v for (n, v) in _zip(names, values)]
    _jax_any_call(ctx, _jax_function_of(value(args[2])), _PyVal[value(a) for a in args[3:end]], kw)
end
# The values a lowered `Core.tuple(...)` call (and a `NamedTuple{names}` of
# it) was built from, by statement.
function _jax_lowered_fields!(fields, i::Int, st::Expr, value)
    callee = st.args[1]
    if callee isa GlobalRef && callee.mod === Core && callee.name === :tuple
        fields[i] = _PyVal[value(a) for a in st.args[2:end]]
    elseif callee isa Core.SSAValue && length(st.args) == 2 && st.args[2] isa Core.SSAValue &&
           haskey(fields, st.args[2].id)
        T = value(callee).T
        T isa _JaxCallable && T.f isa Type && T.f <: NamedTuple &&
            (fields[i] = fields[st.args[2].id])
    end
    fields
end
# `g(xs...)` in lowered code, `Core._apply_iterate(iterate, g, xs...)`: each
# splatted collection is a tuple of known length, a Vararg method's trailing
# arguments (`splats`), a tuple the lowered code built (`fields`: its elements
# pass as they were given, so a function among them stays a function) or a
# tuple or named tuple value (`_jax_splat_elements`), and its elements are
# `g`'s arguments.
function _jax_lowered_splat(ctx::_JaxContext, args, value, splats,
                            fields = Dict{Int,Vector{_PyVal}}())
    _jax_function_of(value(args[1])) === iterate ||
        _jax_error("a splat that iterates with `", args[1], "` has no JAX translation",
                   _jax_where(ctx))
    g = _jax_function_of(value(args[2]))
    elements = _PyVal[]
    for x in args[3:end]
        id = x isa Core.SlotNumber ? x.id : x isa Core.Argument ? x.n : 0
        if haskey(splats, id)
            append!(elements, splats[id])
            continue
        end
        if x isa Core.SSAValue && haskey(fields, x.id)
            append!(elements, fields[x.id])
            continue
        end
        append!(elements, _jax_splat_elements(ctx, value(x)))
    end
    _jax_call(ctx, g, elements)
end
# `%new(T, captures...)` retains the translated captures. No example values
# are constructed, and no captured numerical value is specialized into source.
function _jax_lowered_new(ctx::_JaxContext, T::_PyVal, captures::Vector{_PyVal})
    F = T.T isa _JaxCallable ? T.T.f : nothing
    _record_struct(F) && return _jax_new_record(ctx, F, captures)
    F isa DataType && F <: Function && !ismutabletype(F) && fieldcount(F) == length(captures) ||
        _jax_error("constructing a `", F, "` in lowered code has no JAX translation",
                   _jax_where(ctx))
    isempty(captures) && Base.issingletontype(F) && return _PyVal("None", F, true)
    _PyVal("<closure>", _JaxCallable(_JaxClosure(F, captures)), false)
end
# A global read in lowered code: callables pass as themselves, data as values.
_jax_global_value(ctx::_JaxContext, x, hint) = x isa Union{Function,Type,PreparedKernel,Module} ?
    _PyVal("<callable>", _JaxCallable{typeof(x)}(x)) : _jax_value(ctx, x, hint)
# A function passed as a value carries its singleton in its type
# (`_jax_value`), and lowered code may call it: `literal_pow(f, x, Val(p))` is
# `f(x, p)` for an exponent without its own method, such as `10^4`.
_jax_callable(v::_PyVal) = v.T isa _JaxCallable ? v.T.f :
    v.T isa DataType && v.T <: Function && Base.issingletontype(v.T) ? v.T.instance :
    _jax_error("`", v.code, "` is called but is not a callable")

# The calls Julia's lowering writes for ordinary syntax: dotted calls, literal
# powers, tuples, field reads and type applications.
_jax_call_positional(ctx::_JaxContext, ::typeof(Base.broadcasted), args::Vector{_PyVal}) =
    _jax_broadcast(ctx, _jax_function_of(args[1]), args[2:end])
_jax_call_positional(ctx::_JaxContext, ::typeof(Base.materialize), args::Vector{_PyVal}) = only(args)
# `afoldl` folds the fixed argument list, not an array's data-derived length.
# Each call still goes through the scalar/source/lowered translation machinery.
function _jax_call_positional(ctx::_JaxContext, ::typeof(Base.afoldl), args::Vector{_PyVal})
    f = _jax_function_of(args[1])
    foldl(args[3:end]; init = args[2]) do acc, x
        _jax_call(ctx, f, [acc, x])
    end
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(tuple), args::Vector{_PyVal})
    # Tuple literals, record fields and splatted varargs are built here, not
    # through `_jax_call`; a prepared scalar in one (a shape `(n,)`, a range
    # end) is needed while tracing.
    args = _jax_static_scalars!(ctx, args)
    T = Tuple{(_jax_argument_type(a) for a in args)...}
    any(_jax_translation_only, args) &&
        return _PyVal("<tuple>", _JaxAggregate(T, args), all(a -> a.static, args))
    _jax_record_value(args, T)
end
# A shape tuple may carry a padded vector's length through a local or helper.
# Its bound refers to the padded input shape, not an observed length literal.
_jax_tuple_limit(args) = _any_of(a -> !isempty(a.limit), args) &&
    _all_of(a -> a.T isa Type && a.T <: Integer && (a.static || !isempty(a.limit)), args) ?
    _jax_tuple_code([_PyVal(a.static ? a.code : a.limit, a.T) for a in args]) : ""
function _jax_call_positional(ctx::_JaxContext, ::typeof(Base.literal_pow), args::Vector{_PyVal})
    # Julia's selected method owns the arithmetic and result type. Negative
    # integer literal powers use floating-point arithmetic; a locally bound
    # `^` may select an entirely different function.
    _jax_traceable_or_lowered(ctx, Base.literal_pow, args)
end
# A symbol known while emitting: a quoted `:name` in lowered code, or a symbol
# constant such as a static parameter's (a Python string literal).
function _jax_static_symbol(ctx::_JaxContext, v::_PyVal)
    v.T === Symbol || _jax_error("`", v.code, "` is not a symbol known while emitting",
                                 _jax_where(ctx))
    _jax_symbols(v) === nothing || return v.origin.value::Symbol
    startswith(v.code, ':') && return Symbol(v.code[2:end])
    parsed = Meta.parse(v.code; raise = false)
    parsed isa String && return Symbol(parsed)
    _jax_error("`", v.code, "` is not a symbol known while emitting", _jax_where(ctx))
end
# NamedTuple keys depend only on its field schema, never on its values or
# the lengths of array fields. Other collections retain their normal path.
function _jax_call_positional(ctx::_JaxContext, ::typeof(keys), args::Vector{_PyVal})
    if length(args) == 1
        T = only(args).T
        if T isa Type && T <: NamedTuple
            names = Base.unwrap_unionall(T).parameters[1]
            names isa Tuple && return _jax_literal(names)
        end
    end
    _jax_function_call(ctx, keys, args)
end
# A module's global, read while emitting as lowered code reads it: functions,
# types and modules pass as themselves, data as values (`_jax_global_value`).
function _jax_module_global(ctx::_JaxContext, m::Module, name::Symbol, read)
    isdefined(m, name) ||
        _jax_error("`", name, "` is not defined in module `", m, "`", _jax_where(ctx))
    _jax_global_value(ctx, read(m, name), name)
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(getproperty), args::Vector{_PyVal})
    x, field = args
    x.T isa _JaxCallable && x.T.f isa _JaxClosure &&
        return _jax_function_call(ctx, getproperty, args)
    name = _jax_static_symbol(ctx, field)
    # `StanBlocks.jcall` in lowered code is `getproperty(StanBlocks, :jcall)`.
    x.T isa _JaxCallable{Module} && return _jax_module_global(ctx, x.T.f, name, getproperty)
    _jax_property(ctx, x, name)
end

_jax_record_fields(T) = T isa Type && T !== Union{} &&
    (T <: Union{NamedTuple,LinearAlgebra.Eigen,LinearAlgebra.SVD} || _record_struct(T)) ? fieldnames(T) : nothing

function _jax_property(ctx, x::_PyVal, name)
    x.T isa _JaxAggregate && x.T.T <: KernelObjectValue &&
        return _jax_kernel_object_property(ctx, x, name)
    _jax_record_operand(x) && return _jax_struct_property(ctx, x, name)
    if x.T isa _JaxAggregate && x.T.T <: NamedTuple
        k = findfirst(==(name), fieldnames(x.T.T))
        k === nothing && _jax_error("`", x.T.T, "` has no field `", name, "`", _jax_where(ctx))
        return x.T.fields[k]
    end
    if x.T isa Type && x.T !== Union{} && x.T <: _JaxReducedQR
        name === :R && return _jax_qr_component(ctx, x, 2)
        name === :Q && return _jax_qr_component(ctx, x, 1)
        _jax_error("QR property `", name, "`; use `F.R` or `Matrix(F.Q)`", _jax_where(ctx))
    end
    fields = _jax_record_fields(x.T)
    fields === nothing &&
        _jax_error("the field read `", name, "` on `", x.T, "`", _jax_where(ctx))
    k = findfirst(==(name), fields)
    k === nothing && _jax_error("`", x.T, "` has no field `", name, "`", _jax_where(ctx))
    _jax_named_field(x, k)
end
# Field `k` of a named tuple, read by position. A field of a static record (a
# captured record of literals) is static, as a tuple element is.
_jax_named_field(x::_PyVal, k::Integer) = _jax_record_field(x, k)
# `getglobal(M, name)` of a module and a name known while emitting (a method's
# static parameters `where {M,name}`).
function _jax_call_positional(ctx::_JaxContext, ::typeof(getglobal), args::Vector{_PyVal})
    length(args) == 2 && args[1].T isa _JaxCallable{Module} ||
        _jax_error("`getglobal` of a module not known while emitting", _jax_where(ctx))
    _jax_module_global(ctx, args[1].T.f, _jax_static_symbol(ctx, args[2]), getglobal)
end
# A tuple element by a static index (lowered `getindex`/`getfield`, and
# `first`/`last`), or an array's first or last element.
function _jax_tuple_element(ctx::_JaxContext, x::_PyVal, i::_PyVal)
    # Tuples accept Bool positions as Julia integers (arrays do not).
    if i.T === Bool
        i = i.code == "True" ? _jax_literal(1) : i.code == "False" ? _jax_literal(0) :
            _PyVal("jnp.asarray(" * i.code * ", dtype=" * _jax_dtype(Int) * ")", Int)
    end
    m = match(r"^[0-9]+$", i.code)
    if m === nothing
        T = _jax_fixed_tuple_type(x)
        fields = T === nothing ? () : fieldtypes(T)
        if ctx.host !== nothing && !isempty(fields) && i.T isa Type && i.T <: Integer &&
           (allequal(fields) || i.origin isa _HostPlateIndex)
            return _host_tuple_element(ctx, x, i, fields)
        end
        ctx.host === nothing && !isempty(fields) && first(fields) <: Number &&
            all(==(first(fields)), fields) && i.T isa Type && i.T <: Integer ||
            _jax_error("a computed tuple index needs homogeneous numerical fields and an integer index",
                       _jax_where(ctx))
        code = x.T isa _JaxAggregate ? _jax_tuple_code(x.T.fields) : x.code
        _jax_tuple_index_check(ctx, i, length(fields))
        # With one field the bounds check completely determines the result.
        # Keep its shape/provenance metadata for allocations and loops.
        length(fields) == 1 && return x.T isa _JaxAggregate ?
            only(x.T.fields) : _jax_record_field(x, 1)
        return _PyVal("jnp.asarray(" * code * ", dtype=" * _jax_dtype(first(fields)) *
                      ")[" * _jax_minus_one(i) * "]", first(fields))
    end
    k = parse(Int, i.code)
    x.T isa _JaxAggregate && return x.T.fields[k]
    _jax_record_field(x, k)
end
# Julia's bounds check of a computed index `i` into a tuple of `n` fields. A
# run-time check is a branch, and on a GPU every branch the program takes
# waits for the device and reads its condition back to the host: a check in
# a loop body pays that on every step (snag transit-series-l-9d376f8b). An
# index whose ends are known while tracing (a loop's index over `1:3` or
# `1:length(t)`, `_jax_static_integer_bounds`) cannot leave the tuple where
# both ends lie in `1:n`. Literal ends decide that while emitting, and the
# check is not emitted. Other ends are Python shape expressions, so the
# emitted check runs only where tracing finds an end outside `1:n`. Any
# other index keeps the run-time check.
function _jax_tuple_index_check(ctx::_JaxContext, i::_PyVal, n::Integer)
    valid = _PyVal("((" * i.code * " >= 1) & (" * i.code * " <= " * string(n) * "))", Bool)
    message = repr("BoundsError: tuple index out of bounds")
    bounds = _jax_static_integer_bounds(i)
    within = String[]
    if bounds !== nothing
        lo, hi = bounds
        l, h = tryparse(Int, lo), tryparse(Int, hi)
        l === nothing ? push!(within, "(" * lo * ") >= 1") : l < 1 && (bounds = nothing)
        h === nothing ? push!(within, "(" * hi * ") <= " * string(n)) : h > n && (bounds = nothing)
    end
    if bounds === nothing
        _jax_call(ctx, _runtime_check, [valid, _PyVal(message, BoundsError)])
        return nothing
    end
    isempty(within) && return nothing
    _jax_emit!(ctx, "if not (" * _py_infix("and", within) * "): " *
                    _jax_masked_check_expr(ctx, valid, message))
    _JAX_EFFECTS[] += 1
    nothing
end
# A value held as the tuple of its fields: a tuple, a named tuple or an
# immutable struct (jax_records.jl).
_jax_is_tuple(@nospecialize(T)) = T isa Type &&
    (T <: Union{Tuple,NamedTuple} && isconcretetype(T) || _record_struct(T))
# Indexing called with values (lowered code). A view is the gather: JAX
# arrays are values, as the indexing spelling `view(x, i)` already reads.
function _jax_call_positional(ctx::_JaxContext,
        f::Union{typeof(getindex),typeof(getfield),typeof(view),typeof(Base.maybeview)},
        args::Vector{_PyVal})
    x = args[1]
    if ctx.host !== nothing && f === getindex && x.T isa Type && x.T <: AbstractDict
        length(args) == 2 || _jax_error("a dictionary key of several indices", _jax_where(ctx))
        return _PyVal(_py_atom(x.code) * "[" * args[2].code * "]", Base.valtype(x.T), true)
    end
    if ctx.host !== nothing && f === getindex && _jax_is_array(x.T) &&
       length(args) == 2 && args[2].T isa Type && args[2].T <: Integer
        result = _host_index(ctx, x, args[2:end])
        result === nothing || return result
    end
    if x.T isa _JaxCallable && x.T.f isa _JaxClosure && f === getfield
        closure = x.T.f
        field = args[2]
        k = field.T === Symbol ? findfirst(==(_jax_static_symbol(ctx, field)), fieldnames(closure.F)) :
            _jax_int_literal(field) ? parse(Int, field.code) : nothing
        k === nothing && _jax_error("a closure field not known while emitting", _jax_where(ctx))
        return closure.captures[k]
    end
    if x.T isa _JaxAggregate
        x.T.T <: Tuple && length(args) == 2 && return _jax_tuple_element(ctx, x, args[2])
        x.T.T <: Ref && f === getindex && length(args) == 1 && return only(x.T.fields)
    end
    # A field by its name, as in `getfield.(rows, :b)`.
    _jax_is_tuple(x.T) && length(args) == 2 && args[2].T === Symbol && (f === getfield || x.T <: NamedTuple) &&
        return _jax_property(ctx, x, _jax_static_symbol(ctx, args[2]))
    _jax_is_tuple(x.T) && length(args) >= 2 && return _jax_tuple_element(ctx, x, args[2])
    if f !== getfield && _jax_is_array(x.T)
        ctx.host === nothing && return _jax_index_values(ctx, x, args[2:end])
        read() = _host_slice(ctx, x, _jax_index_values(ctx, x, args[2:end]))
        return f === getindex ? read() : _host_with_views(read, ctx)
    end
    _jax_function_call(ctx, f, args)
end
for (f, position) in ((first, 1), (last, 0))
    @eval function _jax_function_call(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        length(args) == 1 || return _jax_traceable_or_lowered(ctx, $f, args)
        x = only(args)
        if _jax_is_tuple(x.T)
            k = $position == 1 ? 1 : fieldcount(x.T)
            return _jax_tuple_element(ctx, x, _PyVal(string(k), Int, true))
        end
        _jax_is_array(x.T) && ndims(x.T) == 1 && (!_jax_ragged(x.T) || x.origin isa _JaxDenseRows) ||
            return _jax_traceable_or_lowered(ctx, $f, args)
        ctx.host === nothing && _jax_is_tuple(eltype(x.T)) &&
            return _jax_index(ctx, x, [$position == 1 ? 1 : :end])
        _jax_nonempty_check!(ctx, x, "BoundsError: the " * ($position == 1 ? "first" : "last") *
                             " entry of an empty vector", BoundsError)
        # A padded vector's last entry is the one at its length.
        isempty(x.extent) || $position == 1 ||
            return _PyVal(_py_atom(x.code) * "[" * _py_infix("-", [x.extent, "1"]) * "]",
                          eltype(x.T))
        _PyVal(_py_atom(x.code) * ($position == 1 ? "[0]" : "[-1]"), eltype(x.T))
    end
end

function _jax_call_positional(ctx::_JaxContext, ::typeof(Core.apply_type), args::Vector{_PyVal})
    _jax_type_value(_jax_type_call(ctx, Core.apply_type, map(a -> _jax_static_parameter(ctx, a), args)...))
end
# `x isa AbstractVector{<:Real}` lowers to `TypeVar(:T, Real)`, an
# `apply_type` over it and a `UnionAll`: types built while emitting from
# parameters known then, as `apply_type` builds one.
_jax_call_positional(ctx::_JaxContext, ::Type{TypeVar}, args::Vector{_PyVal}) =
    _PyVal("<type variable>", _JaxCallable(TypeVar(map(a -> _jax_static_parameter(ctx, a), args)...)))
_jax_call_positional(ctx::_JaxContext, ::Type{UnionAll}, args::Vector{_PyVal}) =
    _PyVal("<type>", _JaxCallable(UnionAll(map(a -> _jax_static_parameter(ctx, a), args)...)))
# A type parameter known while emitting: a type, function or module, a symbol
# (`Val{:name}`), a tuple of symbols (a keyword call's `NamedTuple{(:a, :b)}`)
# or a Boolean/integer literal.
function _jax_static_parameter(ctx::_JaxContext, a::_PyVal)
    a.T isa _JaxCallable && return a.T.f
    _jax_symbols(a) === nothing || return a.origin.value
    a.T isa Type && a.T <: Function && Base.issingletontype(a.T) && return a.T.instance
    a.T === Symbol && return _jax_static_symbol(ctx, a)
    _jax_known_truth(a) && return a.code == "True"
    if a.static && a.T isa Type && a.T <: Tuple{Vararg{Symbol}}
        ex = Meta.parse(a.code)
        ex isa Expr && ex.head === :tuple && all(x -> x isa String, ex.args) &&
            return _tuple(Symbol(a) for a in ex.args)
    end
    m = match(r"^-?[0-9]+$", a.code)
    m === nothing && _jax_error("a type applied to a computed parameter", _jax_where(ctx))
    parse(Int, a.code)
end
_jax_call_positional(ctx::_JaxContext, c::_JaxCallable, args::Vector{_PyVal}) =
    _jax_call(ctx, c.f, args)

# --- programs -----------------------------------------------------------------------

# The Python value of graph value `v` in the current scope chain.
function _jax_lookup(ctx::_JaxContext, g::Graph, v::Value)
    val = _jax_find(ctx, g, v)
    val === nothing && _jax_error("the value `", v.name, "` is read before it is computed")
    val
end
# The `(plan, value)` of an enclosing plan that the nested plan's input `v` is
# (`_JaxScope`'s `links`), or `nothing`.
function _jax_link(ctx::_JaxContext, g::Graph, v::Value)
    id = canon_id(g, v.id)
    scope = ctx.scope
    while scope !== nothing
        haskey(scope.links, id) && return scope.links[id]
        scope = scope.parent
    end
    nothing
end
# The Python value of `v` in the current scope chain, or `nothing`.
function _jax_find(ctx::_JaxContext, g::Graph, v::Value)
    id = canon_id(g, v.id)
    scope = ctx.scope
    while scope !== nothing
        haskey(scope.values, id) && return scope.values[id]
        scope = scope.parent
    end
    nothing
end

function _jax_define!(ctx::_JaxContext, g::Graph, v::Value, val::_PyVal; bind::Bool = true)
    id = canon_id(g, v.id)
    if ctx.host === nothing && !val.static && val.origin === nothing &&
       _jax_integer_data(val.T) && length(ctx.mod.path) == 2
        key = (last(ctx.mod.path[1]).id, last(ctx.mod.path[2]).id)
        key in ctx.mod.cell_data && (val = _jax_with_origin(val, _JaxCellData(key...)))
    end
    # A literal the authoring layer materialized under a generated port name
    # (`normal(0, s)`'s `location_binding`) is read as the literal: the source
    # spelled a number, not a name.
    bind && ctx.host === nothing && val.static && !haskey(ctx.scope.hints, id) &&
        occursin('#', String(v.name)) && _jax_numeric_literal(val.code) && (bind = false)
    # A value that exists only while translating (a law value, a callable)
    # has no Python value to bind, as in `_jax_bind!`: its readers use it.
    bind && (val = _jax_closed_binding!(ctx, v.name, val))
    _jax_translation_only(val) && (bind = false)
    if bind
        name = _jax_fresh(ctx, get(ctx.scope.hints, id, v.name))
        _jax_emit!(ctx, name * " = " * val.code)
        _jax_bound_alias!(ctx, name, val)
        val = _PyVal(name, val.T, val.static, val.extent, val.limit, val.padded, val.origin, val.field_extents)
    end
    ctx.scope.values[id] = val
    val
end

# Emit every recipe of plan `p` into the current scope. Device code lowers a
# gathered row sum as the one operation the plan rewrite makes of it
# (`_gathered_sum_plan`); `prepare_data`'s host code keeps the statements.
# With `fixed`, a scan step's `_JaxFixedWork`, the recipes that every step would
# compute alike are left there, for the caller to emit once.
function _jax_plan!(ctx::_JaxContext, p::Plan; first_cell = nothing, fixed = nothing)
    if ctx.host === nothing && _has_plate_cells(p)
        p = _cell_row_plan(_jax_error, p, [_jax_argument_type(_jax_lookup(ctx, p.graph, v)) for v in p.have])
    end
    ctx.host === nothing && (p = _gathered_sum_plan(p))
    done = fixed === nothing || !isempty(ctx.mod.regions) ? () : _jax_fixed_work!(ctx, p, fixed)
    if ctx.host === nothing && !isempty(ctx.mod.regions)
        # Lexical calls also occur in plate/scan bodies and lazy arms. Their
        # own plans keep the call boundary; the outer graph alone cannot see
        # a return value produced inside one of these bodies.
        labels = [:all]
        demand = Dict(r.id => labels for r in p.recipes)
        available = Dict(id => labels for id in keys(ctx.scope.values))
        for v in p.have
            available[canon_id(p.graph, v.id)] = labels
        end
        _jax_demanded_recipes!(ctx, p, demand, labels, "\"all\"", available)
    else
        # The plan's input checks (`InputCheck`), each as soon as its arguments
        # are known, as natively: one that reads inputs alone comes before every
        # read of them. Each translates as its function's JAX translation,
        # usually a runtime check.
        pending = copy(p.checks)
        run_check!(c) = _jax_input_check!(ctx, p.graph, c)
        run_checks!() = _emit_ready_checks!(run_check!, pending, c -> _jax_check_ready(ctx, p.graph, c))
        run_checks!()
        for recipe in p.recipes
            recipe.id in done && continue
            first_cell === nothing ? _jax_plan_recipe!(ctx, p, recipe) :
                _host_cell_recipe!(ctx, p, recipe, first_cell)
            run_checks!()
        end
        # A check whose argument no recipe computes is an emission error.
        _each(run_check!, pending)
    end
end
# An input check of a plan over `g`, and whether the scope holds its arguments.
_jax_input_check!(ctx::_JaxContext, g::Graph, c::InputCheck) =
    _jax_call(ctx, c.f, _PyVal[a isa Value ? _jax_lookup(ctx, g, a) :
                               _PyVal(repr(a), typeof(a), true) for a in c.args])
_jax_check_ready(ctx::_JaxContext, g::Graph, c::InputCheck) =
    _check_arguments_known(a -> _jax_find(ctx, g, a) !== nothing, c)
# Each emitted recipe is on `ctx.mod.path` while it is emitted; an emission
# error records the path where it was raised, innermost recipe last, so the
# caller can tell a plate cell's recipe from its plate (`_jax_cell_failure`).
function _jax_plan_recipe!(ctx::_JaxContext, p::Plan, recipe::Recipe)
    # Region emission may select recipes individually instead of walking
    # `_jax_plan!`; invocation checks still precede their child body.
    for c in p.checks
        c.f isa _AuthoredCallCheck || continue
        _any_of(v -> _any_of(o -> canon_id(p.graph, o.id) == canon_id(p.graph, v.id), recipe.outputs), c.f.body) || continue
        _jax_check_ready(ctx, p.graph, c) && _jax_input_check!(ctx, p.graph, c)
    end
    path = ctx.mod.path
    push!(path, (p, recipe))
    try
        _jax_plan_recipe_reasoned!(ctx, p, recipe)
    catch e
        e isa JAXEmissionError && !haskey(ctx.mod.failure_paths, e) &&
            (ctx.mod.failure_paths[e] = copy(path))
        rethrow()
    finally
        pop!(path)
    end
end
function _jax_plan_recipe_reasoned!(ctx::_JaxContext, p::Plan, recipe::Recipe)
    ctx.host === nothing && p.graph === ctx.mod.host_graph &&
        haskey(ctx.mod.host_reasons, recipe.id) || return _jax_plan_recipe_body!(ctx, p, recipe)
    # A data-only recipe `prepare_data` left to the functions: when they cannot
    # compute it either, the error names both reasons, unless a definition
    # gives its values (`_JaxPromote`), or gives the values of the recipes its
    # values reach the results through (a statement of a `@kernel` that a
    # definition calls, `_jax_definition_cover`).
    try
        _jax_plan_recipe_body!(ctx, p, recipe)
    catch e
        e isa JAXEmissionError || rethrow()
        defined = ctx.mod.host_definitions
        _jax_promotable(defined, recipe) && throw(_JaxPromote(recipe.id))
        err = JAXEmissionError(rstrip(e.message, '.') * ". The recipe reads data alone, " *
                               "and `prepare_data` does not compute it on the host either: " *
                               ctx.mod.host_reasons[recipe.id].message)
        cover = isempty(defined) ? Int[] : _jax_definition_cover(p, recipe, defined)
        isempty(cover) || throw(_JaxPromote(cover, err))
        throw(err)
    end
end
function _jax_plan_recipe_body!(ctx::_JaxContext, p::Plan, recipe::Recipe)
    inputs = _PyVal[_jax_lookup(ctx, p.graph, v) for v in recipe.inputs]
    ctx.recipe = recipe
    first_line = length(ctx.scope.lines) + 1
    outputs = _jax_recipe(ctx, p, recipe, recipe.op, inputs)
    # On the host, a list a recipe ends with is the array it stands for.
    ctx.host === nothing || (outputs = [_host_read(ctx, o) for o in outputs])
    length(outputs) == length(recipe.outputs) ||
        _jax_error("recipe produced ", length(outputs), " values for ",
                   length(recipe.outputs), " outputs", _jax_where(ctx))
    for (v, val) in _zip(recipe.outputs, outputs)
        id = canon_id(p.graph, v.id)
        # A collateral output never replaces a value already computed.
        any(s -> haskey(s.values, id), _jax_scope_chain(ctx.scope)) && continue
        T = _assigned_type(recipe, v)
        T === Any || (val = _jax_declared_conversion(ctx, T, val))
        _jax_define!(ctx, p.graph, v, val)
    end
    ctx.host === nothing || _host_lines!(ctx, first_line)
end
_jax_scope_chain(scope) = scope === nothing ? _JaxScope[] : [scope; _jax_scope_chain(scope.parent)]

# A source assignment and a multi-output recipe read a prefix. A plate cell
# has already bound the whole result and reads one position per recipe.
# In either case keep each field's provenance, staticness and logical length.
function _jax_destructure_elements(ctx::_JaxContext, bound::_PyVal, indices)
    _jax_record_operand(bound) && _jax_error("destructuring a `", _jax_argument_type(bound),
        "` iterates it, which has no JAX translation; read its fields by name", _jax_where(ctx))
    T = bound.T
    T isa Type && T <: _JaxReducedQR &&
        return _vector(i -> _jax_qr_component(ctx, bound, i), _PyVal, indices)
    if _jax_is_tuple(T) || T isa _JaxAggregate && T.T <: Union{Tuple,NamedTuple}
        return _vector(i -> _jax_tuple_element(ctx, bound, _jax_literal(i)), _PyVal, indices)
    end
    # On the host an optional tuple (both arms of `if m === nothing ... else m
    # end`) is a Python `None` or tuple. Its elements are the tuple's, and
    # `None` raises where Julia's destructuring of `nothing` does.
    if ctx.host !== nothing && T isa Union && Nothing <: T && _jax_is_tuple(Base.nonnothingtype(T))
        tuple = _PyVal(bound.code, Base.nonnothingtype(T), bound.static)
        return _vector(i -> _jax_tuple_element(ctx, tuple, _jax_literal(i)), _PyVal, indices)
    end
    if _jax_is_array(T) && !isempty(indices)
        n = _jax_call(ctx, length, [bound])
        _jax_call(ctx, _runtime_check,
            [_PyVal("(" * n.code * " >= " * string(last(indices)) * ")", Bool, n.static),
             _PyVal(repr("BoundsError: not enough elements to destructure"), BoundsError)])
        return _vector(i -> _jax_index(ctx, bound, [_jax_literal(i)]), _PyVal, indices)
    end
    _PyVal[_PyVal(_py_atom(bound.code) * "[" * string(i - 1) * "]", Any, bound.static)
           for i in indices]
end

function _jax_split_outputs(ctx::_JaxContext, recipe::Recipe, v::_PyVal)
    length(recipe.outputs) == 1 && return [v]
    _jax_destructure_elements(ctx, _jax_bind!(ctx, :outputs, v), eachindex(recipe.outputs))
end

# An operation without a recipe-specific translation.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op, inputs) =
    _jax_error("the operation `", typeof(op), "` has no JAX translation", _jax_where(ctx))

# A prepared kernel as a recipe's operation (`a = child(x, s)`, a batched
# kernel's sum `y = batched(x, c)`): its call, as inside authored source.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::PreparedKernel, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_call_positional(ctx, op, inputs))

const _JAX_ALIAS_EQUAL = """
def _rk_alias_equal(a, b):
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return jnp.asarray(False)
    equal = (a == b) | (jnp.isnan(a) & jnp.isnan(b))
    if jnp.issubdtype(a.dtype, jnp.floating):
        equal = equal & ((a != 0) | (jnp.signbit(a) == jnp.signbit(b)))
    return jnp.all(equal)
"""
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
                     op::_AliasInputs{Names}, inputs) where {Names}
    first_input = first(inputs)
    numeric(T) = T isa Type && (T <: Real || _stored_array(T) && T <: AbstractArray{<:Real})
    _all_of(x -> numeric(x.T), inputs) || _jax_error(
        "alias consistency for non-numeric inputs has no JAX translation", _jax_where(ctx))
    helper = _jax_helper!(ctx, "_rk_alias_equal", _JAX_ALIAS_EQUAL)
    for i in 2:length(inputs)
        other = inputs[i]
        valid = first_input.T === other.T ?
            _PyVal(helper * "(" * first_input.code * ", " * other.code * ")", Bool) :
            _jax_literal(false)
        message = repr("ArgumentError: HAVE ports $(Names[1]) and $(Names[i]) have conflicting values for one graph value")
        _jax_masked_check(ctx, valid, message)
    end
    [first_input]
end

# Recipe registration wraps type constructors to retain their concrete identity.
# Use the same constructor translation as a call inside authored source.
_jax_call_positional(ctx::_JaxContext, op::_TypeOperation, inputs::Vector{_PyVal}) =
    _jax_call(ctx, _type_operation_type(op), inputs)
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_TypeOperation, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_call_positional(ctx, op, inputs))

# A kernel object called with values as a recipe of its own
# (`d = lognormal(mu, s)`): its value, as in authored source.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
            op::Union{_KernelObjectSkeleton,KernelObjectSpec}, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_call_positional(ctx, op, inputs))

# The results of a called kernel as one record (`p = child(x)`).
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_KernelRecord, inputs) =
    _jax_split_outputs(ctx, recipe, _jax_record_value(inputs,
        NamedTuple{_record_names(op),Tuple{(_jax_argument_type(v) for v in inputs)...}}))

# A port `record_input` reads from a record: the field read `record.Name`.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, ::_RecordField{Name}, inputs) where {Name} =
    [_jax_property(ctx, only(inputs), Name)]

_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, ::_KernelDestructureElement{I}, inputs) where {I} =
    _jax_destructure_elements(ctx, only(inputs), (I,))
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, ::typeof(_kernel_destructure_first), inputs) =
    _jax_destructure_elements(ctx, only(inputs), (1,))

# A bare function identity (`+`, `sum`, `log`): its call on the inputs.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::Function, inputs)
    # A call whose operands' definitions compose with it (`log(v)` of
    # `v = exp(a)`): the stable form native computes.
    stable = _jax_stable_rewrite(ctx, p, recipe, inputs)
    stable === nothing && return _jax_split_outputs(ctx, recipe, _jax_call(ctx, op, inputs))
    _jax_split_outputs(ctx, recipe, _jax_source_expr(ctx, stable.expr, stable.names,
                                                     stable.values, stable.mod, nothing))
end

# An operation synthesized from authored source: translate that source over
# the recipe's inputs, named as the source names them.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_KernelSourceOp, inputs)
    _jax_with_lane_facts(ctx, recipe, op, inputs) do
        _jax_source_recipe(ctx, p, recipe, op, inputs)
    end
end
function _jax_source_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_KernelSourceOp, inputs)
    f = op.f
    read_later = _has_source(recipe) ? _jax_check_statement_stores(ctx, p, recipe, inputs) : Symbol[]
    f isa _KernelBranch && return _jax_split_outputs(ctx, recipe,
        _jax_branch(ctx, p, recipe, f, inputs))
    _has_source(recipe) || _jax_error("a source operation without its source", _jax_where(ctx))
    # The JAX plate is already a batched array. Use its native reduction
    # when the resolved mapper, operator and seed have the same sum type.
    length(inputs) == 1 && _jax_is_array(only(inputs).T) &&
        _plate_array_fold(p, recipe, eltype(only(inputs).T)) === :sum &&
        return _jax_split_outputs(ctx, recipe, _jax_call(ctx, sum, inputs))
    # A partitioned plate's decided branches take their arm before rewriting.
    recipe = _jax_lane_pruned(recipe)
    stable = _jax_stable_rewrite(ctx, p, recipe, inputs)
    # A recipe's whole source is bound to its one output's name.
    target = length(recipe.outputs) == 1 ? (out = only(recipe.outputs);
        get(ctx.scope.hints, canon_id(p.graph, out.id), out.name)) : nothing
    v = stable === nothing ?
        _jax_with_target(ctx, recipe.source, target) do
            _jax_source_expr(ctx, recipe.source, _recipe_source_names(recipe), inputs,
                             _jax_source_module(op), _jax_source_captures(op); read_later)
        end :
        _jax_source_expr(ctx, stable.expr, stable.names, stable.values, stable.mod,
                         _jax_source_captures(op))
    _jax_split_outputs(ctx, recipe, v)
end

_jax_source_module(op::_KernelSourceOp) = _kernel_endpoint_source_module(op)
function _jax_closure_module(f)
    f isa Function || return Main
    ms = methods(f)
    isempty(ms) ? parentmodule(typeof(f)) : first(ms).module
end
_jax_source_captures(op::_KernelSourceOp) = _jax_captures(op.f)
const _jax_captures = Emission.captured_values

# Translate `source` with `names[i]` bound to `inputs[i]`.
function _jax_source_expr(ctx::_JaxContext, source, names, inputs, mod::Module, captures;
                          function_body::Bool = false, given = nothing, read_later = ())
    links, back = _JaxLink[], function_body ? names : ()
    holders = Symbol[n for (n, v) in _zip(names, inputs) if _jax_has_functions(v.T)]
    if given !== nothing
        links, _ = _jax_given_links(given.shared, names, given.trailing)
        # The method that fills in the arguments a call leaves out calls the function again.
        _any_of(l -> _any_of(n -> startswith(String(n), "argument "), (l.part, l.whole)), links) &&
            _jax_error("a call gives a function one array under two names, one of them a keyword, and leaves ",
                       "out an argument that has a default. JAX emission has no translation of that: write ",
                       "that argument out", _jax_where(ctx))
        back = Symbol[names[k] for k in given.shared.written if k <= length(names) && k != given.trailing]
        live = function_body ? names : ()
        names, inputs = Symbol[names..., map(_jax_hidden_name, given.shared.hidden)...], _PyVal[inputs..., given.hidden...]
    end
    saved = (ctx.locals, ctx.source_module, ctx.captures, ctx.host, ctx.unbound)
    ctx.unbound = Dict{Symbol,_JaxScope}()
    ctx.locals = Dict{Symbol,_PyVal}(_zip(names, inputs))
    _jax_slots_inputs!(ctx, inputs)
    ctx.source_module = mod
    ctx.captures = captures
    source = _local_functions_filled(_jax_without_loop_marks(source))
    ctx.host === nothing && (source = _local_functions_anonymous(source))
    source = _jax_current_functions(source, names, head -> _jax_call_callee(ctx, head),
                                    _jax_written_arguments(ctx); host = ctx.host !== nothing)
    ctx.host === nothing ||
        (source = _host_named_arguments(source, names, head -> _jax_call_callee(ctx, head), _jax_written_arguments(ctx)))
    ctx.host === nothing && (source = _jax_complete_writes(source, names,
        head -> _jax_call_callee(ctx, head); live = given !== nothing ? live : function_body ? names : read_later,
        links, back, holders,
        memo = _jax_written_arguments(ctx), returned = _jax_frame_facts(ctx),
        followed = _jax_followed_stores!(ctx.mod)))
    # A device source is a frame: its caller writebacks are recorded on it.
    frame = ctx.host === nothing ?
        _JaxFrame(ctx.scope, Symbol[names...], function_body, source, ctx.locals) : nothing
    # On the host a source is a frame of its own: its locals take fresh names.
    if ctx.host !== nothing
        ctx.host = _host_inside!(_HostState(), ctx.host)
        _host_note_names!(ctx, source, names)
    end
    frame === nothing || push!(_jax_frames(), frame)
    try
        v = _jax_expr(ctx, source)
        _jax_check_slot_shapes(ctx)
        if frame !== nothing && function_body
            frame.locals = ctx.locals
            _jax_last_body!(frame)
        end
        return v
    finally
        frame === nothing || pop!(_jax_frames())
        ctx.locals, ctx.source_module, ctx.captures, ctx.host, ctx.unbound = saved
    end
end

# A lazy branch recipe: its condition, and one function per arm. An arm that
# carries its own plan (a plate cell's arm, `then_spec`/`else_spec`) is that
# plan; otherwise the arm is its authored source. `a && b` and `a || b` are
# lazy branches whose second operand is an arm.
function _jax_branch(ctx::_JaxContext, p::Plan, recipe::Recipe, b::_KernelBranch, inputs)
    source = recipe.source
    names = _recipe_source_names(recipe)
    source isa Expr && source.head in (:if, :&&, :||) ||
        _jax_error("a branch whose source is not an `if`, `&&` or `||`", _jax_where(ctx))
    then_ex, else_ex = source.head === :if ? (source.args[2], source.args[3]) :
        source.head === :&& ? (source.args[2], false) : (true, source.args[2])
    env = Dict{Symbol,_PyVal}(_zip(names, inputs))
    mod = _jax_source_module(recipe.op)
    # The branch's source closes over the values its record captured (a
    # distribution's `prepared:standardized` child, say).
    captures = _jax_captures(b.call)
    condition = _jax_lane_decision(ctx, source)
    condition === nothing &&
        (condition = _jax_source_expr(ctx, source.args[1], names, inputs, mod, captures))
    # Each arm input is the branch's input of its name, for the stable rewrites.
    links = Dict{Symbol,Any}(n => (p, v) for (n, v) in _zip(names, recipe.inputs)
                             if count(==(n), names) == 1)
    arm(spec, ex) = spec isa Plan ? () -> _jax_arm_plan(ctx, spec, env, links) :
        () -> _jax_arm_expr(ctx, p, recipe, ex, names, inputs, mod, captures)
    _jax_conditional(ctx, condition, arm(b.then_spec, then_ex), arm(b.else_spec, else_ex))
end

# An arm written as an expression over the branch's arguments, through the
# stable rewrites with the branch's operands' definitions (`log1p(-p)` of
# `p = logistic(a)` before the branch), as native rewrites a leaf arm. It runs
# when its arm is emitted, so the rewrite reads only values computed before
# the branch.
function _jax_arm_expr(ctx::_JaxContext, p::Plan, recipe::Recipe, ex, names, inputs, mod,
                       captures)
    # A partitioned plate's decided branches take their arm before rewriting.
    ex = _jax_lane_prune(ex)
    stable = _simplify() && ex isa Expr && length(names) == length(recipe.inputs) ?
        _stable_rewrite(ctx, p, _stable_view(ex, names, mod), recipe.inputs, inputs;
                        alone = true) : nothing
    stable === nothing && return _jax_source_expr(ctx, ex, names, inputs, mod, captures)
    _jax_source_expr(ctx, stable.expr, stable.names, stable.values, stable.mod, captures)
end

# An arm's plan, its HAVE ports bound by name to the branch's arguments and
# linked to the branch's inputs (`links`, by name).
function _jax_arm_plan(ctx::_JaxContext, p::Plan, env::Dict{Symbol,_PyVal},
                       links::Dict{Symbol,Any} = Dict{Symbol,Any}())
    for v in p.have
        haskey(env, v.name) || _jax_error("a branch arm reads `", v.name,
                                          "`, which the branch does not pass", _jax_where(ctx))
        ctx.scope.values[canon_id(p.graph, v.id)] = env[v.name]
        haskey(links, v.name) && (ctx.scope.links[canon_id(p.graph, v.id)] = links[v.name])
    end
    _jax_arm_result(ctx, p)
end

function _jax_arm_result(ctx, p)
    recipe = ctx.recipe
    try
        _jax_plan!(ctx, p)
    finally
        ctx.recipe = recipe
    end
    _jax_lookup(ctx, p.graph, only(p.want))
end

# A nested function over plan `p`: its HAVE values are the parameters, its
# WANT values the result. `types` are the parameters' Julia types; a parameter
# with `extents[i]` true is padded and takes its length (or lengths) as an
# extra parameter after it. A WANT with an extent returns its length too.
# A parameter with `statics[i]` true is known while JAX traces (its caller
# passes it a value that is). A padded tuple parameter's `fields[i]` records
# which of its fields its lengths give (`_jax_padded_fields`).
# Returns the function name, the WANT values and which of them return a length.
function _jax_plan_function!(ctx::_JaxContext, hint, p::Plan, types;
                             extents = fill(false, length(p.have)),
                             statics = fill(false, length(p.have)),
                             links = fill(nothing, length(p.have)),
                             origins = fill(nothing, length(p.have)),
                             fields = fill(0, length(p.have)),
                             group_rows = fill(false, length(p.have)),
                             limits = fill(false, length(p.have)),
                             closed = nothing,
                             active_cells::Bool = false, guarded_axes = nothing,
                             row_widths::Bool = false, event_inputs = nothing,
                             record_axes = nothing, prefix = nothing, indexed_axes = nothing,
                             shadows = nothing, first_cell = nothing, tables = nothing)
    name = _jax_fresh(ctx, hint)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    row_widths && (inner.row_width_param = _jax_identifier(inner.used, :row_widths))
    names = String[]
    for (i, v) in enumerate(p.have)
        if closed !== nothing && closed[i] !== nothing
            inner.values[canon_id(p.graph, v.id)] = closed[i]
            continue
        end
        hint = get(inner.named_hints, v.name, v.name)
        param = _jax_identifier(inner.used, hint)
        push!(names, param)
        extent = ""
        if extents[i]
            extent = _jax_identifier(inner.used, Symbol(hint, :_n))
            push!(names, extent)
            if record_axes !== nothing && record_axes[i] !== nothing
                ctx.mod.helper_names[(:record_axis, inner, param, extent)] = record_axes[i]
            end
        end
        levels = group_rows[i] ? _jax_length_pair(extent) : ()
        limit = limits[i] ? _jax_identifier(inner.used, Symbol(hint, :_bound)) : ""
        limits[i] && push!(names, limit)
        inner.values[canon_id(p.graph, v.id)] = _PyVal(param, types[i], statics[i], extent, limit,
                                                       fields[i], origins[i], levels)
        shadows === nothing || _jax_register_cell_shadows!(ctx, inner, param, extent, shadows[i])
        tables === nothing || tables[i] === nothing || _jax_register_cell_table!(ctx, inner, param, tables[i])
        links[i] === nothing || (inner.links[canon_id(p.graph, v.id)] = links[i])
    end
    if prefix !== nothing
        inner.prefix_checks = _jax_prefix_checks(ctx, inner, p, prefix...)
    end
    active = active_cells ? _jax_identifier(inner.used, :active_cell) : ""
    active_cells && push!(names, active)
    indexed_axes === nothing || _jax_cell_record_inputs!(ctx, inner, p, indexed_axes, names, active)
    if guarded_axes !== nothing
        tables = Set{_PyVal}()
        selectors = Set{String}()
        for (port, mapped) in _zip(p.have, guarded_axes)
            v = inner.values[canon_id(p.graph, port.id)]
            v.T isa Type || continue
            if mapped && v.T <: Integer && v.T !== Bool
                push!(selectors, v.code)
            elseif !mapped && !v.static && !_jax_slots(v) &&
                   v.T <: Union{AbstractVector{<:AbstractFloat},AbstractVector{<:AbstractVector{<:AbstractFloat}}}
                push!(tables, v)
            end
        end
        inner.guarded_rows = _JaxGuardedCellRows(tables, selectors, active, Pair{String,String}[])
    end
    tables = event_inputs === nothing ? nothing : _jax_chain_step_tables!(inner, p, event_inputs)
    effects = _JAX_EFFECTS[]
    recipe = ctx.recipe
    if recipe isa Recipe && _is_authored_plate_op(recipe.op)
        inner.scalar_parameters = Set(Symbol(v.code) for v in values(inner.values)
                                      if v.T isa Type && v.T <: Real)
        active_cells && push!(inner.scalar_parameters, Symbol(active))
    end
    ctx.scope = inner
    # A matrix stacked in the cell leaves it in its storage layout
    # (`_jax_stacked_storage`), as every cell's matrix did before 0.2.2.
    function cell_wants()
        _jax_plan!(ctx, p; first_cell)
        first_cell === nothing || isempty(first_cell.used) ||
            pushfirst!(inner.lines, "    "^inner.indent * "nonlocal " *
                       join(sort!(collect(first_cell.used)), ", "))
        _PyVal[_jax_stacked_storage(ctx, _jax_lookup(ctx, p.graph, v), "returning it from the cell")
               for v in p.want]
    end
    wants = try
        active_cells ? _jax_with_guard(cell_wants, inner, active) : cell_wants()
    finally
        ctx.scope = outer
        ctx.recipe = recipe
    end
    if event_inputs !== nothing
        event_inputs.checked[] = !event_inputs.pure || _JAX_EFFECTS[] != effects + length(inner.scan_rows.direct_bounds)
        _jax_chain_step_reads!(ctx, inner, names, event_inputs, tables)
    end
    returned = String[]
    for w in wants
        _jax_translation_only(w) &&
            _jax_error("returning a callable or type from a plate or scan has no JAX translation",
                       _jax_where(ctx))
        push!(returned, w.code)
        isempty(w.extent) || push!(returned, w.extent)
    end
    # The widths of the cell's row reads are its last argument before the
    # activity flag, and only a cell that reads a row takes them.
    isempty(inner.row_widths) ||
        insert!(names, length(names) + (active_cells ? 0 : 1), inner.row_width_param)
    params = inner.guarded_rows === nothing ? names : vcat(names, first.(inner.guarded_rows.bindings))
    record_reads = get(ctx.mod.helper_names, (:cell_record_reads, inner), nothing)
    if record_reads !== nothing
        params = vcat(params, [name * "=None" for (name, _, _) in record_reads.reads])
    end
    params = vcat(params, String[t.name * "=None" for t in _jax_cell_tables(ctx, inner)])
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * join(params, ", ") * "):")
    append!(outer.lines, inner.lines)
    push!(outer.lines, "    "^inner.indent * "return " * (length(returned) == 1 ?
        returned[1] : "(" * join(returned, ", ") * ")"))
    name, wants, Bool[!isempty(w.extent) for w in wants], names, inner
end

# In the chain layout, map only the iterated operands. Shared operands stay in
# the closure (in particular a prepared integer used for a static shape).
const _JAX_SERIAL_MAP = """
def _rk_serial_map(f, in_axes=None, row_dtypes=None, broadcast=False, counts=None):
    def run(*args):
        axes = (0,) * len(args) if in_axes is None else in_axes
        def leaves(arg):
            return jax.tree.leaves(arg, is_leaf=lambda a: isinstance(a, _RKChainRows))
        sizes = [leaf.shape[0] for arg, axis in zip(args, axes) if axis == 0 for leaf in leaves(arg)]
        lengths = (None,) * len(args) if counts is None else counts
        logical = [n for n in lengths if n is not None]
        length = _rk_broadcast_length(*logical) if logical else None
        def arrays(result):
            # JAX stacks arrays. A row that the cell computes on demand is not one.
            return jax.tree.map(_rk_vcat_tail, result, is_leaf=lambda a: isinstance(a, _RKChainRow))
        def cell(i):
            def select(x, count):
                def index(a):
                    if not broadcast:
                        return a[i]
                    if count is not None:
                        return a[jnp.where(count == 1, 0, i)]
                    return a[0 if a.shape[0] == 1 else i]
                return jax.tree.map(index, x, is_leaf=lambda a: isinstance(a, _RKChainRows))
            values = tuple(select(x, n) if axis == 0 else x for x, n, axis in zip(args, lengths, axes))
            return arrays(f(*values, i < length) if logical else f(*values))
        rows = [a for x, axis in zip(args, axes) if axis == 0 for a in leaves(x)
                if isinstance(a, _RKChainRow)]
        if rows and row_dtypes is not None:
            width = max(sizes)
            count = rows[0].length if length is None else length
            return _rk_local_scan(lambda unused, xs: (None, cell(xs[0])), None,
                                  (jnp.arange(width),), count, row_dtypes)
        if broadcast:
            size, = np.broadcast_shapes(*[(n,) for n in sizes])
        elif any(n != sizes[0] for n in sizes):
            raise ValueError("plate arguments have different mapped sizes")
        else:
            size = sizes[0]
        if size == 0 and row_dtypes is not None:
            return jax.tree.map(lambda dt: jnp.zeros(0, dtype=dt), row_dtypes)
        if size == 0 and in_axes is None:
            # Map the empty operands directly. An index-based map would trace a
            # read of element zero even though there is no cell to execute.
            def empty_operand(a):
                if isinstance(a, _RKChainRows):
                    return jnp.empty((0, a.max_length) + a.values.shape[1:], dtype=a.values.dtype)
                # A one-entry operand of a broadcast has no entry here either.
                return _rk_row_values(a)[:0]
            empty = jax.tree.map(empty_operand, args, is_leaf=lambda a: isinstance(a, _RKChainRows))
            return jax.lax.map(lambda values: arrays(f(*values)), empty)
        if logical:
            return _rk_if_nonempty(length > 0, lambda: jax.lax.map(cell, jnp.arange(size)))
        return jax.lax.map(cell, jnp.arange(size))
    return run
"""
Base.include_dependency(joinpath(@__DIR__, "jax_chain_rows.py"))
const _JAX_CHAIN_ROWS = read(joinpath(@__DIR__, "jax_chain_rows.py"), String)
function _jax_mapper(ctx)
    ctx.mod.layout === :chains || return "jax.vmap"
    _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
    _jax_helper!(ctx, "_rk_serial_map", _JAX_SERIAL_MAP)
end

# Positions of plate cells' entries (`_JaxOrigin`): one per plate translated.
const _JAX_CELL_POSITIONS = Ref(0)

# A plate: the cell as a function, mapped over the batched arguments with
# `jax.vmap` (one mapped axis per broadcast dimension). Shared arguments
# (`Ref` operands, and scalars, which repeat) are not mapped. A ragged
# argument is mapped row by row with its lengths; a padded group vector maps
# its entries, and the plate's values are padded the same way.
_jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
            op::_HoistedPlateOp, inputs; compact = true, prefix_guards = nothing) =
    ctx.host === nothing ?
        _jax_recipe(ctx, p, recipe, op.plate, inputs; compact, prefix_guards) :
        _host_plate(ctx, recipe, op.plate, inputs; split = op.split)

function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
                     op::_AuthoredPlateOp{K,A}, inputs; compact = true, prefix_guards = nothing) where {K,A}
    inputs = [i in A ? v : _jax_stored_entries(ctx, v) for (i, v) in enumerate(inputs)]
    # Julia's broadcast domain `()` invokes the cell once and returns its
    # value directly, even when that value is an array. No mapped axis exists.
    zero_axis(i, v) = i in A || begin
        T = _jax_argument_type(v)
        T isa Type && (T <: Number || T <: Base.RefValue ||
                       T <: AbstractArray && ndims(T) == 0)
    end
    _all_of(identity, (zero_axis(i, v) for (i, v) in enumerate(inputs))) && return _jax_scalar_plate(ctx, op, inputs)
    ctx.host === nothing || return _host_plate(ctx, recipe, op, inputs)
    inputs = [_jax_slots_rows(ctx, v) for v in inputs]
    body = op.kernel.plan
    # A tuple of numbers is a plate axis too; it is mapped as a stacked array.
    inputs = [!(i in A) && _jax_numeric_tuple(v.T) ?
              _PyVal("jnp.stack(" * v.code * ")", Vector{eltype(v.T)}) : v
              for (i, v) in enumerate(inputs)]
    # Arrays whose cells fill their stored rows (an earlier plate's vector or
    # matrix cells, `_JAX_FULL_ROWS`) hold no padding: the cell reads one as
    # the dense array it is, so `size` and `length` of it are static.
    inputs = [_jax_full_rows(ctx, v) ? _jax_without_lengths(v) : v for v in inputs]
    mapped = Bool[!(i in A) && _jax_is_array(v.T) for (i, v) in enumerate(inputs)]
    _any_of(identity, mapped) || _jax_error("a plate without a batched array argument", _jax_where(ctx))
    _each(((v, m),) -> m && _jax_refuse_listed(ctx, v), _zip(inputs, mapped))
    ranks = _unique(_jax_rank(inputs[i].T) for i in eachindex(inputs) if mapped[i])
    length(ranks) == 1 || _jax_error("a plate over arrays of different ranks (",
        join(ranks, ", "), ") has no JAX translation yet", _jax_where(ctx))
    R = only(ranks)
    if R == 1 && compact
        result = _jax_compact_plate(ctx, p, recipe, body, inputs, mapped)
        result === nothing || return result
    end
    # Arguments whose cell value is padded: a ragged array's rows, and the
    # padded entries of an array of tuples (a shared cell plate's values).
    # Entries whose fields are all numbers have no lengths of their own, so
    # the extent of an array of them (a padded scan's stacked step outputs)
    # pads the array itself: the plate maps it as a padded group vector.
    ragged = Bool[!isempty(v.extent) && ((!_jax_outer_rows(v) && _jax_ragged(v.T)) || (_jax_is_array(v.T) &&
                  _jax_is_tuple(eltype(v.T)) && !_jax_number_fields(eltype(v.T))) || !mapped[i]) &&
                  !(mapped[i] && eltype(v.T) <: Number)
                  for (i, v) in enumerate(inputs)]
    _any_of(i -> ragged[i] && mapped[i] && !_jax_tuple_valued(inputs[i].T), eachindex(inputs)) && R != 1 &&
        _jax_error("a ragged plate of rank ", R, _jax_where(ctx))
    # A mapped padded group vector: the plate runs over its entries.
    axis_inputs = [_jax_group_rows(v) ? _PyVal(_jax_row_lengths(v), Vector{Int}, false, v.field_extents[1]) :
                   _jax_record_axis(v) for v in inputs]
    padded = [mapped[i] && (v.origin isa _JaxRecordLayout || _jax_group_rows(v) || !ragged[i]) &&
              !isempty(axis_inputs[i].extent) for (i, v) in enumerate(inputs)]
    cell_types = Any[mapped[i] ? eltype(v.T) : _jax_unref(v.T) for (i, v) in enumerate(inputs)]
    cell_extents = Bool[ragged[i] for i in eachindex(inputs)]
    # A tuple-valued plate's entries keep which fields have a length: a field
    # without one is `None` in the cell's lengths, and has no extent there.
    cell_fields = Int[!ragged[i] ? 0 : _jax_tuple_valued(v.T) ? _jax_padded_fields(v) :
                      mapped[i] && _jax_ragged(v.T) ? _jax_cell_axes(v) : _jax_padded_axes(v)
                      for (i, v) in enumerate(inputs)]
    # `jax.vmap` hands an argument it does not map (`in_axes` `None`) to the
    # cell unchanged, also under `jax.jit`: a Python or NumPy value stays
    # one, and a `StaticInt` of the prepared data stays static (measured with
    # JAX 0.12.0.1). So a shared argument known while tracing is known in the
    # cell too: a range, an allocation, a loop or a shape test on a prepared
    # integer (`sum(b * x[t] for t in 2:H)`, `fill(b, H)`) is static there as
    # it is outside the plate, also in a recipe that reads a parameter.
    cell_statics = Bool[!mapped[i] && v.static for (i, v) in enumerate(inputs)]
    # A lazy branch in the cell stays a `lax.cond`. Under `vmap`, JAX batches a
    # `lax.cond` whose condition differs between cells by evaluating both arms
    # and selecting; each lane's untaken arm reads its inputs through
    # `stop_gradient`, so a NaN or Inf it computes reaches neither the selected
    # value nor the gradient (measured with JAX 0.12.0.1: the batched jaxpr
    # selects `stop_gradient` inputs per arm; a vmapped `cond(x > 0, log(x), 0)`
    # at x = 0 has gradient 0, where `jnp.where` gives NaN).
    # An unmapped argument the cell reads unchanged is the plate's input, for
    # the stable rewrites (a law's `log(scale)` of a `scale = exp(u)` computed
    # outside the plate).
    cell_links = Any[!mapped[i] && !ragged[i] && cell_types[i] === v.T ? (p, recipe.inputs[i]) :
                     nothing for (i, v) in enumerate(inputs)]
    # A prepared integer array keeps its origin in the cell: shared, as the
    # array; mapped, as its entry at the cell's position, one position for
    # every argument the plate maps (`starts[i]:stops[i]` as `a:b` of a cell
    # over `starts` and `stops`). An index of a range has the range's ends.
    position = string("cell ", _JAX_CELL_POSITIONS[] += 1)
    cell_origins = Any[mapped[i] && v.origin isa _JaxRecordLayout ?
                       _JaxRecordLayout(v.origin.fields, "", 0) :
                       mapped[i] ? something(_jax_selected_origin(v, cell_types[i], position),
                                             _jax_range_ends(ctx, v), Some(nothing)) : v.origin
                       for (i, v) in enumerate(inputs)]
    masks = [_jax_padded_mask(v) for v in axis_inputs[padded]]
    masked = _any_of(identity, padded) && _all_of(m -> m !== nothing, masks)
    guard_each_cell = masked && (_any_of(v -> v.origin isa _JaxDenseRows, inputs[padded]) ||
                                 _any_of(v -> _jax_group_rows(v) || _jax_nested_rows(v.T), inputs))
    closed = Any[!mapped[i] ? _jax_closed_callable(v) : nothing for (i, v) in enumerate(inputs)]
    # A shared stacked matrix keeps its static row bound, which `vmap` passes
    # to the cell unchanged (`_jax_stacked_storage`).
    cell_limits = Bool[!mapped[i] && _jax_stacked_packed(v) for (i, v) in enumerate(inputs)]
    effects_before = _JAX_EFFECTS[]
    cell, wants, with_length, cell_params, cell_scope = _jax_plan_function!(ctx, _jax_body_hint(ctx, recipe, :cell), body, cell_types;
                                                                extents = cell_extents,
                                                                statics = cell_statics,
                                                                links = cell_links,
                                                                origins = cell_origins,
                                                                fields = cell_fields,
                                                                group_rows = [mapped[i] ? _jax_nested_rows(v.T) :
                                                                              _jax_group_rows(v)
                                                                              for (i, v) in enumerate(inputs)],
                                                                closed,
                                                                limits = cell_limits,
                                                                active_cells = masked,
                                                                guarded_axes = guard_each_cell && ctx.mod.layout !== :chains ? mapped : nothing,
                                                                prefix = prefix_guards === nothing ? nothing :
                                                                    (inputs, mapped, prefix_guards),
                                                                record_axes = R == 1 && ctx.mod.layout === :padded ?
                                                                    _jax_record_axes(ctx, body, inputs, mapped) : nothing,
                                                                indexed_axes = R == 1 && !guard_each_cell && ctx.mod.layout === :padded ? mapped : nothing,
                                                                row_widths = R == 1 && _jax_plate_layout() === :groups,
                                                                tables = R == 1 && ctx.host === nothing ?
                                                                    [mapped[i] ? get(ctx.mod.helper_names, (:matrix_port, ctx.scope, v.code), nothing) :
                                                                     nothing for (i, v) in enumerate(inputs)] : nothing,
                                                                shadows = _jax_cell_shadows(ctx, inputs, mapped, ragged,
                                                                                            cell_types, R))
    if guard_each_cell
        bindings = cell_scope.guarded_rows === nothing ? () : cell_scope.guarded_rows.bindings
        cell = _jax_slots_active_cell(ctx, cell, cell_params, bindings)
    end
    # A check cannot be run on padding unless its valid cells are known.
    # Pure cells without checks retain their existing translation.
    _any_of(identity, padded) && !masked && _JAX_EFFECTS[] != effects_before &&
        _jax_error("runtime checks in a padded plate whose valid axes are unknown",
                   _jax_where(ctx))
    want = only(wants)
    E = _jax_typeof(want)
    axes = String[]
    args = String[]
    # Tuple lengths are a structural tuple of columns, not a row array.
    # Selecting one field commutes with vmap; retain that field's own outer
    # expression when translating a cell's length back into this scope.
    field_lengths = Dict{String,Tuple{String,String}}()
    for (i, v) in enumerate(inputs)
        closed[i] === nothing || continue
        push!(axes, mapped[i] ? "0" : "None"); push!(args, v.code)
        if ragged[i]
            push!(axes, mapped[i] ? "0" : "None")
            push!(args, mapped[i] ? _jax_row_lengths(v) : v.extent)
            if _jax_tuple_valued(v.T)
                T = _jax_is_tuple(v.T) ? v.T : eltype(v.T)
                for k in 1:fieldcount(T)
                    extent = _jax_field_extent(v, k, fieldtype(T, k))
                    isempty(extent) && continue
                    field_lengths[cell_params[length(args)] * "[" * string(k - 1) * "]"] =
                        (extent, last(axes))
                end
            end
        end
        cell_limits[i] && (push!(axes, "None"); push!(args, v.limit))
    end
    # The widths of the cell's row reads: none for the plate as one batch.
    rows = [_jax_layout_row(ctx, read, cell_params, args, axes) for read in cell_scope.row_widths]
    if !isempty(cell_scope.row_widths)
        push!(axes, "None")
        push!(args, "(" * "None, "^length(cell_scope.row_widths) * ")")
    end
    rows_at = isempty(cell_scope.row_widths) ? nothing : length(args) - 1
    chain_counts = String[]
    chain_extent = ""
    if masked && ctx.mod.layout === :chains && R == 1 && !only(with_length) && _jax_chain_dtypes(E) !== nothing
        for (i, v) in enumerate(inputs)
            closed[i] === nothing || continue
            count = !mapped[i] ? "None" : padded[i] ? axis_inputs[i].extent : _py_atom(_jax_mapped_array(v)) * ".shape[0]"
            push!(chain_counts, count)
            ragged[i] && push!(chain_counts, mapped[i] ? count : "None")
        end
        # A packed row visits its logical entries in _rk_local_scan. A dense
        # operand with counts uses the same empty-domain guard inside the mapper.
        _jax_helper!(ctx, "_rk_if_nonempty", _JAX_IF_NONEMPTY)
        logical = unique(filter(!=("None"), chain_counts))
        # Runtime row lengths determine singleton broadcasting and the number
        # of visits. The cell's final argument is its activity at that index.
        chain_extent = _jax_broadcast_extent(ctx, logical)
        _jax_chain_check_axes!(ctx, logical, chain_extent; broadcast = true)
    elseif masked
        # Padding is storage, not a native cell. Include its activity in
        # runtime-check guards before batching those checks across lanes.
        # The mask spans the `R` mapped axes of the argument's stored array
        # (a scan's tuple step outputs: their first column), so each cell
        # receives one flag.
        masks = String["jnp.broadcast_to(" * mask * ", " * _py_atom(_jax_mapped_array(v)) *
                       ".shape[:" * string(R) * "])" for (v, mask) in _zip(axis_inputs[padded], masks)]
        push!(axes, "0")
        push!(args, foldl((a, b) -> "jnp.logical_and(" * a * ", " * b * ")", masks))
    end
    axes_text = "(" * join(axes, ", ") * (length(axes) == 1 ? ",)" : ")")
    # A plate over prepared ragged rows can run in the layout the prepared
    # data choose (`jax_layout.jl`); without one it is this `jax.vmap`.
    shapes = [_py_atom(_jax_mapped_array(v)) * ".shape[:" * string(R) * "]"
              for (i, v) in enumerate(inputs) if mapped[i]]
    call_args, widen = args, ""
    # Chain-counted rows broadcast their logical lengths, checked above in
    # subject order. Their storage capacities can be incompatible even when
    # each subject broadcasts correctly; validating those shapes while
    # tracing would also hide an earlier subject's failure.
    if length(shapes) > 1 && isempty(chain_counts)
        # Every authored plate uses Julia's broadcast domain. A mapped
        # singleton repeats on that domain, including an empty one. Broadcast
        # only the mapped axes; a cell's stored trailing dimensions stay put.
        shape = _jax_fresh(ctx, :cell_shape)
        _jax_emit!(ctx, shape * " = jnp.broadcast_shapes(" * join(shapes, ", ") * ")")
        if ctx.mod.layout !== :chains
            widen = _jax_helper!(ctx, "_rk_broadcast_cell_axis", _JAX_BROADCAST_CELL_AXIS)
            call_args = String[axis == "0" ? widen * "(" * arg * ", " * shape * ")" : arg
                               for (arg, axis) in _zip(args, axes)]
        end
        shapes = [shape]
    end
    # Keep the ordinary mapped value available for slices and whole-array
    # consumers. Only a scalar read by a scan on a common axis uses the cell.
    # Its operands must have the same broadcast domain as the mapped call.
    # A partitioned plate emits the same cell recipe on several subsets.
    # Its assembled result uses the original indices, not a subset's indices.
    if ctx.recipe === recipe && R == 1 &&
       (E <: Number || _jax_numeric_tuple(E) || _jax_numeric_namedtuple(E)) && !only(with_length) &&
       _all_of(i -> !mapped[i] || eltype(inputs[i].T) <: Number, eachindex(inputs)) &&
       !recipe.effectful && !_any_of(r -> r.effectful, body.recipes) && _JAX_EFFECTS[] == effects_before
        axis_ids = ValueId[canon_id(p.graph, v.id) for (v, maps) in _zip(recipe.inputs, mapped) if maps]
        record_reads = get(ctx.mod.helper_names, (:cell_record_reads, cell_scope), nothing)
        reads = record_reads === nothing ? Tuple{Int,Int}[] :
            [(table, selector) for (_, table, selector) in record_reads.reads]
        ctx.scope.plates[canon_id(p.graph, only(recipe.outputs).id)] =
            _JaxPlateCell(cell, call_args, axes .== "0", axis_ids, reads)
    end
    call = R == 1 ? _jax_layout_call(ctx, cell, axes_text, call_args,
                                     _jax_layout_arguments(ctx, inputs, mapped, ragged),
                                     rows_at, rows) : nothing
    record_plate = false
    if call === nothing && R == 1 && masked && !guard_each_cell && !only(with_length)
        call = _jax_record_plate_call(ctx, p, recipe, E, inputs, mapped, cell, call_args)
        record_plate = call !== nothing
    end
    if call === nothing
        call = cell
        mapper = _jax_mapper(ctx)
        for _ in 1:R
            dtypes = ctx.mod.layout === :chains && R == 1 && !only(with_length) ? _jax_chain_dtypes(E) : nothing
            kw = ctx.mod.layout === :chains ? ", broadcast=True" : ""
            dtypes === nothing || (kw *= ", row_dtypes=" * dtypes)
            isempty(chain_counts) || (kw *= ", counts=" * _jax_chain_tuple(chain_counts))
            call = mapper * "(" * call * ", in_axes=" * axes_text * kw * ")"
        end
        # `vmap` maps keyword arguments over their first axis.
        keywords = guard_each_cell ? String[] : [t.name * "=" * (call_args === args ? table : widen * "(" * table * ", " * only(shapes) * ")")
                    for t in _jax_cell_tables(ctx, cell_scope)
                    for table in (_jax_prepared_bound!(ctx, :matrix_table, t.key, t.key * "_lengths"),)]
        call *= "(" * join([call_args; keywords], ", ") * ")"
    end
    row_layouts = Dict{String,String}()
    if ctx.mod.layout === :chains && R == 1 && only(with_length)
        plan = _jax_chain_output(ctx, want, cell_scope, cell_params, args, axes, field_lengths, row_layouts)
        if plan !== nothing
            layouts, dtypes, guards = plan
            message = repr("DimensionMismatch: incompatible cell result lengths")
            report = ""
            if isempty(guards) || ctx.host !== nothing
                for layout in unique(guards)
                    _jax_call(ctx, _runtime_check, [_PyVal(layout * " is not None", Bool, true),
                        _PyVal(message, DimensionMismatch)])
                end
            else
                # A missing layout means some subject's result lengths are
                # incompatible. Julia can report an earlier subject's failure
                # first, so the collector checks the layout after every cell.
                # Like the static guard it replaces, this check depends only
                # on the prepared layout and is not counted as a suffix effect.
                report = ", report=lambda valid: " *
                         _jax_masked_check_expr(ctx, _PyVal("valid", Bool), message)
            end
            call = "_rk_collect_rows(" * join((cell, _jax_chain_tuple(args), axes_text,
                                                layouts, dtypes), ", ") * report * ")"
        else
            empty!(row_layouts)
        end
    end
    if masked && !guard_each_cell && !record_plate && isempty(chain_counts)
        condition = _jax_nonempty_condition(axis_inputs[padded])
        isempty(condition) || (call = _jax_if_nonempty(ctx, condition, "lambda: " * call))
    end
    # vmap traces its cell even with no mapped entries. An indexed read in
    # that body can then fail on an empty shared array although Julia runs
    # no cells. Shape tests are known to the backend while tracing; branch
    # before calling vmap, without reading or evaluating a cell. The common
    # broadcast shape above validates the mapped operands first.
    # Scan outputs with tuple-valued cells are stored column by column, and
    # a tuple-valued plate's values field by field; their first column (or
    # field) carries the mapped shape.
    empty = "0 in " * first(shapes)
    for shape in Iterators.drop(shapes, 1)
        empty *= " and " * shape * " == " * first(shapes)
    end
    function result_extent(extent::String, lengths)
        outer(e; shared::Bool = false) = _jax_outer_extent(e, cell_params, args, axes; field_lengths, shared)
        if haskey(row_layouts, extent)
            size_key = something(outer(extent), lengths)
            ctx.scope.chain_layouts[size_key] = row_layouts[extent]
            get!(ctx.scope.prepared_keys, size_key, row_layouts[extent])
            ctx.scope.flat_positions[size_key] = _JaxFlatRows(row_layouts[extent] * "[3]", 0)
            return size_key
        end
        if haskey(cell_scope.joined_lengths, extent)
            total = _jax_joined_cells_total!(ctx, cell_scope.joined_lengths[extent], lengths, outer,
                                             cell_scope, cell_params, args, axes)
            total === nothing || (ctx.scope.flat_positions[lengths] = total)
            return lengths
        end
        parts = get(ctx.mod.helper_names, (:broadcast_length, extent), nothing)
        # The prepared rows whose broadcast gives these rows' lengths. A
        # padded row sum's coordinates (`_jax_padded_row_key`) and a ragged
        # row sum's proof (`_jax_ragged_counts_proof`) read them.
        if ctx.mod.layout in (:padded, :groups)
            keys = _jax_row_length_keys(ctx, something(parts, [extent]), cell_scope, cell_params, args, axes;
                                        layouts = true)
            if keys !== nothing
                key = parts === nothing ? something(outer(extent), lengths) : lengths
                ctx.mod.helper_names[(:row_sources, ctx.scope, key)] = keys
            end
        end
        if parts !== nothing
            total = _jax_broadcast_total!(ctx, parts, cell_scope, cell_params, args, axes)
            total === nothing || (ctx.scope.flat_positions[lengths] = _JaxFlatRows(total, 0))
            return lengths
        end
        outer_length = something(outer(extent), lengths)
        # The next plate can trim a computed row when its length came from
        # an indexed prepared row, even though its values depend on parameters.
        if _jax_plate_layout() === :groups && haskey(cell_scope.selected_lengths, extent)
            key = _jax_layout_row(ctx, cell_scope.selected_lengths[extent], cell_params, args, axes)
            key === nothing || (ctx.mod.helper_names[(:layout_lengths, ctx.scope, outer_length)] = key)
        end
        outer_length
    end
    # A stored leaf carries the mapped shape; empty fields beside it need none.
    if _jax_is_tuple(E) && _jax_numeric_record(want) && _jax_record_leaf(want.code, E) !== nothing
        empty_value = _jax_empty_record(want, first(shapes))
        only(with_length) && (empty_value = "(" * empty_value * ", " *
            _jax_empty_record(want, first(shapes); lengths = true) * ")")
        call = "(" * empty_value * " if " * empty * " else " * call * ")"
        result = _jax_fresh(ctx, :plate_value)
        layout = _JaxRecordLayout(_PyVal[_jax_record_field(want, k) for k in 1:fieldcount(E)],
                                 _jax_extent(axis_inputs[padded]), _jax_padded_union(axis_inputs[padded]))
        if only(with_length)
            lengths = _jax_fresh(ctx, :plate_lengths)
            _jax_emit!(ctx, result * ", " * lengths * " = " * call)
            extents = _tuple(begin
                extent = _jax_field_extent(want, k, fieldtype(E, k))
                result_extent(extent, lengths * "[" * string(k - 1) * "]")
            end for k in 1:fieldcount(E))
            return [_PyVal(result, Array{E,R}, false, lengths, "", _jax_padded_fields(want),
                           layout, extents)]
        end
        _jax_emit!(ctx, result * " = " * call)
        return [_PyVal(result, Array{E,R}, false, "", "", 0, layout)]
    end
    # Array cells stack along a new leading axis, with their lengths or
    # packed shapes stacked alongside them.
    if E <: AbstractVector || E <: AbstractMatrix
        R == 1 || _jax_error("a plate of rank ", R, " whose cell returns an array", _jax_where(ctx))
        if eltype(E) <: Number
            rank = _jax_packed_matrix(want) ? 1 : ndims(E)
            empty_value = "jnp.zeros((" * join(fill("0", rank + 1), ", ") *
                          "), dtype=" * _jax_dtype(eltype(E)) * ")"
            lengths_shape = _jax_packed_matrix(want) ? "(0, 2)" : "(0,)"
            only(with_length) && (empty_value = "(" * empty_value *
                ", jnp.zeros(" * lengths_shape * ", dtype=" * _jax_dtype(Int) * "))")
            call = "(" * empty_value * " if " * empty * " else " * call * ")"
        end
        result = _jax_fresh(ctx, :plate_value)
        lengths = _jax_fresh(ctx, :plate_lengths)
        outer_count = _jax_extent(axis_inputs[padded])
        if only(with_length)
            _jax_emit!(ctx, result * ", " * lengths * " = " * call)
            # The cell's length in terms of the plate's arguments (an input's
            # lengths, or their gather by the plate index) keeps their link
            # to the input, whose flat positions a flattening reads.
            _jax_packed_matrix(want) || (lengths = result_extent(want.extent, lengths))
        else
            _jax_emit!(ctx, result * " = " * call)
            # A cell vector of tuples (a scan's step outputs) is the tuple of
            # its columns (`_jax_columns`), each stacked by the mapped call;
            # its first column carries the cells' shape.
            stored = _jax_columns(E) ? _py_atom(result) * "[0]" : result
            _jax_emit!(ctx, lengths * " = jnp.full((" * stored * ".shape[0],), " * stored *
                            ".shape[1])")
            # An unpadded cell vector's length (a matrix's first size) is its
            # stored size, the same in every cell under `vmap`: each cell
            # fills its rows.
            ctx.scope.flat_positions[lengths] = _JAX_FULL_ROWS
        end
        layout = only(with_length) && E <: AbstractMatrix ? _jax_matrix_cells(want) : nothing
        isempty(outer_count) || return [_jax_group_value(result, Vector{E}, outer_count, lengths, layout)]
        return [_PyVal(result, Vector{E}, false, lengths, "", 0, layout)]
    end
    E <: Number || _jax_error("a plate whose cell returns `", E, "` has no JAX translation yet",
                              _jax_where(ctx))
    call = "(jnp.zeros(" * first(shapes) * ", dtype=" * _jax_dtype(E) * ") if " *
           empty * " else " * call * ")"
    extent = isempty(chain_extent) ? _jax_extent(axis_inputs[padded]) : chain_extent
    [_PyVal(call, Array{E,R}, false, extent, "", _jax_padded_union(axis_inputs[padded]))]
end
# Resolve every operand of a cell broadcast to its own sequence of row
# lengths. An iterated row takes the lengths directly. A shared collection
# indexed by an iterated prepared integer takes the selected rows, including
# repeats. A length that depends on a numerical cell result cannot be prepared.
# With `layouts`, for a plate's row sources, which `_rk_prepare_row_layout`
# and `_rk_ragged_counts` read and which accept a prepared row layout as
# lengths, the rows of an operand can also be rows another plate computed or
# a prepared index selected (`_jax_padded_row_key`).
function _jax_row_length_keys(ctx, parts, cell_scope, params, args, axes; layouts::Bool = false)
    keys = String[]
    for entry in parts
        part = _field(String, entry)
        source, selector = get(cell_scope.selected_lengths, part, (part, ""))
        i = findfirst(==(source), params)
        i === nothing && return nothing
        lengths = get(ctx.scope.prepared_keys, args[i], nothing)
        lengths === nothing && layouts && (lengths = _jax_padded_row_key(ctx, args[i]))
        lengths === nothing && return nothing
        if isempty(selector)
            axes[i] == "0" || return nothing
            push!(keys, lengths, "")
        else
            j = findfirst(==(selector), params)
            axes[i] == "None" && j !== nothing && axes[j] == "0" || return nothing
            indices = get(ctx.scope.prepared_keys, args[j], nothing)
            indices === nothing && return nothing
            push!(keys, lengths, indices)
        end
    end
    keys
end
function _jax_broadcast_total!(ctx, parts, cell_scope, params, args, axes; kind = :broadcast_total)
    keys = _jax_row_length_keys(ctx, parts, cell_scope, params, args, axes)
    keys === nothing ? nothing : _jax_prepared_bound!(ctx, kind, keys...)
end
# The static total of a plate's joined cells (`vcat` of padded rows), whose
# lengths are `lengths`, from the plate's own operands: a row's from the
# prepared input it is a row of, or as `prepare_data` counts the rows a prepared
# index selects or a broadcast of rows gives. `outer` writes a cell's length as
# the plate's.
function _jax_joined_cells_total!(ctx, joined::_JaxJoinedLength, lengths, outer, cell_scope, params, args, axes)
    function total(row)
        parts = get(ctx.mod.helper_names, (:broadcast_length, row), nothing)
        if parts !== nothing || haskey(cell_scope.selected_lengths, row)
            bound = _jax_broadcast_total!(ctx, something(parts, [row]), cell_scope, params, args, axes)
            bound === nothing || return _JaxFlatRows(bound, 0)
        end
        source = outer(row)
        source === nothing ? nothing : _jax_flat_positions(ctx, source)
    end
    # A vector each cell receives whole has one length; one it receives as its
    # row of equal rows has their width.
    function width(n)
        m = match(r"^([A-Za-z_]\w*)\.shape\[0\]$", n)
        k = m === nothing ? nothing : findfirst(==(m[1]), params)
        k === nothing || axes[k] != "0" ? _jax_cell_width(ctx, n, outer, cell_scope, params, args, axes) :
            _py_atom(args[k]) * ".shape[1]"
    end
    widths = _vector(width, Union{Nothing,String}, joined.widths)
    _jax_joined_total(total, joined, widths, _py_atom(lengths) * ".shape[0]")
end
# The length `n` of an unpadded vector that a plate's cell computes, written in the cell's
# names, as the plate's code: every cell's vector has it. An expression of what the cells
# share is read as it is. One of a cell's own arguments too (`(v * t).shape[0]`) is read
# for one cell, from the shapes of its arguments alone.
const _JAX_CELL_WIDTH = """
def _rk_cell_width(width, axes, *args):
    one = lambda a: jax.ShapeDtypeStruct(jnp.shape(a)[1:], jnp.result_type(a))
    found = []
    def read(*cell):
        cell = iter(cell)
        found.append(width(*(a if axis is None else next(cell) for a, axis in zip(args, axes))))
    jax.eval_shape(read, *(jax.tree.map(one, a) for a, axis in zip(args, axes) if axis is not None))
    return found[0]
"""
function _jax_cell_width(ctx, n, outer, cell_scope, params, args, axes)
    # The names in `code`, without those of attributes and of keyword arguments.
    names(code) = _unique(m.match for m in eachmatch(r"(?<![.\w])[A-Za-z_]\w*(?!\w|=[^=])", code))
    # A name that the cell assigns once stands for its value. The module defines its helpers.
    known(name) = name in params || name in ("jnp", "max", "min") || startswith(name, "_rk_")
    for _ in 1:length(cell_scope.lines)
        unknown = findfirst(!known, names(n))
        unknown === nothing && break
        name = names(n)[unknown]
        pattern = Regex("^ *" * name * raw" = (.*)$")
        assigned = SubString{String}[]
        for line in cell_scope.lines
            m = match(pattern, line)
            m === nothing || push!(assigned, m[1])
        end
        length(assigned) == 1 && !occursin('\n', only(assigned)) || return nothing
        n = replace(n, Regex("(?<![.\\w])" * name * raw"(?!\w)") => "(" * only(assigned) * ")")
    end
    read = [k for (k, name) in pairs(params) if name in names(n)]
    all(k -> axes[k] in ("0", "None"), read) && all(known, names(n)) || return nothing
    isempty(read) && return n
    if all(k -> axes[k] == "None", read)
        width = outer(n; shared = true)
        width === nothing || return width
    end
    _jax_helper!(ctx, "_rk_cell_width", _JAX_CELL_WIDTH) * "(lambda " * join(params[read], ", ") * ": " * n *
        ", (" * join(axes[read], ", ") * ",), " * join(args[read], ", ") * ")"
end
# The stored array whose leading axes are a mapped plate argument's: the
# argument itself, or, for a vector of tuples (a Python tuple of stacked
# arrays, one per field), its first nonempty field's.
function _jax_mapped_array(v::_PyVal)
    if _jax_ragged(v.T) && _jax_number_fields(eltype(eltype(v.T)))
        return _py_atom(v.code) * "[0]"
    end
    E = _jax_is_array(v.T) ? eltype(v.T) : Any
    leaf = _jax_record_leaf(v.code, E)
    leaf === nothing ? v.code : first(leaf)
end

# Whether a scan step, its statements `lines` returning `wants`, only adds,
# subtracts and multiplies, and multiplies only values it reads, not ones it
# computes: `carry + a * x`. Such a step is finite on padding, as are its partial
# derivatives, so selecting its carry afterwards gives the value and the
# derivative a lazy branch gives, for less. Any other line (a call, a division,
# a power) is not recognised.
const _JAX_STEP_ATOM = raw"-?\w+(?:\.\d+)?(?:\[\d+\])?"
const _JAX_STEP_TERM = _JAX_STEP_ATOM * raw"(?: \* " * _JAX_STEP_ATOM * ")?"
const _JAX_STEP_LINE = Regex("^ *(\\w+) = (" * _JAX_STEP_TERM * raw"(?: [+-] " * _JAX_STEP_TERM * ")*)\$")
function _jax_polynomial_step(lines, wants)
    any(v -> occursin(r"[^\w\s.,()\[\]]|\w\(", v.code), wants) && return false
    computed = Set{SubString{String}}()
    for line in lines
        m = match(_JAX_STEP_LINE, line)
        m === nothing && return false
        for product in eachmatch(r"(\w+)(?:\[\d+\])? \* -?(\w+)", m[2])
            any(in(computed), product.captures) && return false
        end
        push!(computed, m[1])
    end
    true
end

# Empty mapped axes retain their dimensions without tracing a cell that may
# index empty shared storage. Recursion is over the fixed record schema only.
function _jax_empty_record(v::_PyVal, shape::AbstractString; lengths::Bool = false)
    lengths && isempty(v.extent) && return "None"
    T = v.T
    if _jax_packed_matrix(v)
        inner = lengths ? " + (2,)" : " + (0,)"
        return "jnp.zeros(" * shape * inner * ", dtype=" * _jax_dtype(lengths ? Int : eltype(T)) * ")"
    end
    if _jax_is_tuple(T)
        return _jax_tuple_code(_vector(
            k -> _PyVal(_jax_empty_record(_jax_record_field(v, k), shape; lengths), Any),
            _PyVal, 1:(fieldcount(T)::Int)))
    end
    if T <: AbstractVector{<:AbstractVector{<:Number}}
        if !lengths
            return "jnp.zeros(" * shape * " + (0, 0), dtype=" * _jax_dtype(eltype(eltype(T))) * ")"
        end
        count = "jnp.zeros(" * shape * ", dtype=" * _jax_dtype(Int) * ")"
        _jax_outer_rows(v) && return count
        rows = "jnp.zeros(" * shape * " + (0,), dtype=" * _jax_dtype(Int) * ")"
        return _jax_group_rows(v) ? "(" * count * ", " * rows * ")" : rows
    end
    inner = !lengths && T <: AbstractArray ?
        " + (" * join(fill("0", ndims(T)), ", ") * ",)" : ""
    dtype = lengths ? Int : T <: Number ? T : eltype(T)
    "jnp.zeros(" * shape * inner * ", dtype=" * _jax_dtype(dtype) * ")"
end
# A cell's extent expression `extent`, over its parameters `params`, as the
# plate's: each parameter replaced by its argument (`args`, mapped where `axes`
# is "0"), or `nothing` when it reads anything else or reads a mapped argument
# by more than its value (`row.shape`, `row[i]`). An extent that reads no mapped
# argument (the length of a row the cells share) is one length for every cell,
# not the plate's vector of them, and is `nothing` too, unless `shared` asks for
# it. No extent (a field that is not padded, beside one that is) stays none.
function _jax_outer_extent(extent::AbstractString, params, args, axes;
                           field_lengths = Dict{String,Tuple{String,String}}(), shared::Bool = false)
    isempty(extent) && return ""
    mapping = _dict_from(Dict{String,Tuple{String,String}}, _zip(params, _zip(args, axes)))
    out = IOBuffer()
    last = 1
    per_cell = false
    for m in eachmatch(r"(?<![.\w])[A-Za-z_]\w*", extent)
        print(out, SubString(extent, last, prevind(extent, m.offset)))
        last = m.offset + ncodeunits(m.match)
        if m.match == "jnp"
            print(out, m.match)
            continue
        end
        field = match(r"^\[[0-9]+\]", SubString(extent, last))
        key = field === nothing ? "" : m.match * field.match
        if haskey(field_lengths, key)
            arg, axis = field_lengths[key]
            last += ncodeunits(field.match)
        else
            haskey(mapping, m.match) || return nothing
            arg, axis = mapping[m.match]
        end
        next = last <= ncodeunits(extent) ? extent[last] : ' '
        axis == "0" && next in ('.', '[') && return nothing
        per_cell |= axis == "0"
        print(out, _py_atom(arg))
    end
    per_cell || shared || return nothing
    print(out, SubString(extent, last))
    String(take!(out))
end

_jax_numeric_namedtuple(@nospecialize(T)) = T isa Type && T <: NamedTuple && isconcretetype(T) &&
    fieldcount(T) > 0 && all(F -> F <: Number, fieldtypes(T))
# Records of numbers and numeric vectors, stacked field by field.
_jax_stacked_record(@nospecialize(T)) = _jax_is_tuple(T) && fieldcount(T) > 0 &&
    all(F -> F <: Number || F <: AbstractVector{<:Number} && isconcretetype(F), fieldtypes(T))
# An array of numeric tuples or a vector of records is held as the tuple
# of its columns, as `jax.lax.scan` stacks a step's outputs. Numeric columns
# keep the array's rank. A vector field stacks one row per element.
_jax_columns(@nospecialize(T)) = T isa Type && T <: AbstractArray &&
    (T <: AbstractVector && _jax_stacked_record(eltype(T)) || _jax_numeric_tuple(eltype(T)) ||
     _jax_position(eltype(T)))
# A record whose fields are numbers and such records, at any depth.
_jax_number_record(@nospecialize(E)) = _jax_is_tuple(E) && fieldcount(E) > 0 &&
    _all_of(F -> F <: Number || _jax_number_record(F), fieldtypes(E))
# A vector of records that hold records is held as a plate's such records are, with a
# layout (`_jax_element_layout`): the tuple of its fields, each one array of numbers or
# such a tuple in turn.
_jax_nested_records(@nospecialize(T)) = T isa Type && T <: AbstractVector && !_jax_columns(T) &&
    _jax_number_record(eltype(T))
# A data vector of other records, such as one with a vector inside a record that it holds:
# `prepare_data` returns the list of its rows, not columns. A module can read a row at a
# fixed index. What needs an array of rows is refused (`_jax_refuse_listed`).
struct _JaxListedRows end
_jax_listed_rows(@nospecialize(T)) = T isa Type && T <: AbstractVector && _jax_is_tuple(eltype(T)) &&
    !_jax_columns(T) && !_jax_nested_records(T)
_jax_refuse_listed(ctx, x::_PyVal) = x.origin isa _JaxListedRows && _jax_error(
    "the rows of the data input `", x.code, "`, a `", x.T, "`, are not stored by columns: in ",
    "columns, a row holds numbers, vectors of numbers, and records of numbers. Such rows can be ",
    "read in a statement that only `prepare_data` computes, or at a fixed index as in `rows[1]`, ",
    "but have no `length`, `end`, loop, comprehension or `plate` here. A vector inside a record ",
    "can be a field of the row itself", _jax_where(ctx))
# A vector of records some of whose fields are vectors. Prepared by
# `prepare_data`, each vector field's column is padded as a ragged value is
# and the record carries the tuple of those fields' lengths (`None` for a
# number field), as a plate's record values do.
_jax_record_lengths(@nospecialize(T)) = _jax_columns(T) && T <: AbstractVector &&
    any(F -> F <: AbstractVector, fieldtypes(eltype(T)))
# Whether `x`'s fields carry their own lengths in its extent.
_jax_field_lengths(x::_PyVal) = _jax_columns(x.T) && _jax_padded_fields(x) != 0
function _jax_column(x::_PyVal, k::Integer)
    F = _jax_column_types(eltype(x.T))[k]
    code = _py_atom(x.code) * "[" * string(k - 1) * "]"
    # A vector field whose rows have their own lengths: a padded row per
    # element, with that field's lengths.
    if _jax_field_lengths(x)
        lengths = _jax_field_extent(x, k, F)
        # The rows past a selection's own number of rows are padding.
        count = x.origin isa _JaxRecordLayout && ndims(x.T) == 1 ? x.origin.axis_extent : ""
        isempty(count) || isempty(lengths) || return _jax_group_value(code, Vector{F}, count, lengths)
        return _PyVal(code, Array{F,ndims(x.T)}, x.static, isempty(lengths) ? count : lengths)
    end
    # A vector field's rows all have the stacked width.
    _PyVal(code, Array{F,ndims(x.T)}, x.static, F <: Number ? x.extent :
           "jnp.full((" * code * ".shape[0],), " * code * ".shape[1])")
end
_jax_numeric_tuple(@nospecialize(T)) = T isa Type && T <: Tuple && isconcretetype(T) && fieldcount(T) > 0 &&
    isconcretetype(eltype(T)) && eltype(T) <: Number
_jax_unref(@nospecialize(T)) = T isa Type && T <: Base.RefValue ? eltype(T) : T
_jax_unref_val(v::_PyVal) = v

function _jax_scan_plate_read(ctx, x, i)
    cell = get(ctx.scope.scan_reads, x.code::String, nothing)
    i.T isa Type && i.T <: Integer && i.T !== Bool || return nothing
    guard = _jax_scan_row_guard(ctx.scope, x, i)
    (guard === nothing && cell === nothing) && return nothing
    at = _jax_minus_one(_jax_bind!(ctx, :cell_index, i))
    E = eltype(x.T)
    code = if cell !== nothing
        args = String[mapped ? _py_atom(arg) * "[" * at * "]" : arg
                      for (arg, mapped) in _zip(cell.args, cell.mapped)]
        # vmap turns scalar literals returned by a cell into array leaves too.
        "jax.tree_util.tree_map(jnp.asarray, " * cell.name * "(" * join(args, ", ") * "))"
    elseif E <: Number
        _py_atom(x.code) * "[" * at * "]"
    else
        stacked = _jax_scan_stacked_table!(ctx, x)
        stacked === nothing ?
            _jax_tuple_code(_vector(k -> _PyVal(_jax_column(x, k).code * "[" * at * "]", fieldtype(E, k)),
                                    _PyVal, 1:(fieldcount(E)::Int))) :
            "_rk_stacked_row(" * stacked * ", " * at * ")"
    end
    if guard !== nothing
        token = _jax_named_function(ctx, :scan_read; private = true)
        rows = ctx.scope.scan_rows
        checked = ctx.mod.layout === :chains && rows.padded && rows.direct_bounds === nothing
        tested = _jax_tested_index(ctx, i).code
        if checked
            # A read that stays in its original step must still check the
            # logical row. Keep its lexical branch mask with its fallback.
            length_code = isempty(x.extent) ? _py_atom(_jax_mapped_array(x)) * ".shape[0]" : x.extent
            valid = "((" * tested * " >= 1) & (" * tested * " <= " * length_code * "))"
            check = _jax_masked_check_expr(ctx, _PyVal(valid, Bool), repr("BoundsError: index outside subject row"))
            _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
            entry = "_rk_row_entry(" * join((x.code, i.code, length_code), ", ") * ")"
            code = "(" * check * ", " * entry * ")[1]"
        end
        step_held = all(g -> _jax_scope_within(ctx.scope, first(g)), _JAX_GUARDS) ?
            _jax_check_held(ctx, _PyVal(_jax_scan_index_valid(tested, _jax_scan_table_limit(x)), Bool)) :
            nothing
        push!(rows.reads, _JaxScanRowRead(token, x, i.code, guard, code, checked, step_held))
        # Keep its original evaluation site if the completed step has effects.
        entry = _jax_fresh(ctx, cell !== nothing ? :plate_entry : :table_entry)
        _jax_emit!(ctx, entry * " = " * token)
        value = _PyVal(entry, E)
        return cell === nothing ? _jax_with_origin(value, _jax_selected_origin(x, E, at)) : value
    end
    _jax_bind!(ctx, :plate_entry, _PyVal(code, E))
end

# A step that reads one row of a record table whose fields share a type reads
# it from the table's columns stacked into one array before the scan: one
# gather in each round, whose transpose is one scatter of adjacent fields.
# Read column by column, every field has its own gather and reverse scatter
# in every round, and under `vmap` each of them touches one entry per lane
# of a separate array.
const _JAX_STACKED_ROW = raw"""
def _rk_stacked_row(table, at):
    # Columns that could not be stacked keep their separate reads.
    if isinstance(table, tuple):
        return _rk_record_at(table, at)
    return tuple(table[at])
"""

# The name of `x`'s stacked columns, for a row read in the step of the scan
# that shares `x`: `nothing` for any other value or lowering.
function _jax_scan_stacked_table!(ctx, x)
    rows = ctx.scope.scan_rows
    (ctx.host !== nothing || rows === nothing || rows.stacked === nothing) && return nothing
    (x.code::String) in rows.tables && _jax_uniform_record(eltype(x.T)) || return nothing
    get!(() -> _jax_fresh(ctx, :table_rows), rows.stacked::Dict{String,String}, x.code::String)
end

# Stack, before the step is defined, each table whose rows the emitted step
# still reads. A read that became a scanned input needs no stacked table.
function _jax_scan_stack_tables!(ctx, inner, rows)
    (rows.stacked === nothing || isempty(rows.stacked)) && return
    words = Set(m.match for m in eachmatch(_JAX_HISTORY_TOKENS, join(inner.lines, "\n")))
    for (table, name) in sort!(collect(rows.stacked); by = last)
        name in words || continue
        _jax_helper!(ctx, "_rk_record_at", _JAX_RECORD_AT)
        _jax_helper!(ctx, "_rk_stacked_row", _JAX_STACKED_ROW)
        pack = _jax_helper!(ctx, "_rk_pack_record", _JAX_PACK_RECORD)
        push!(ctx.scope.used, name)
        _jax_emit!(ctx, name * " = " * pack * "(" * table * ")")
    end
end

const _JAX_TABLE_SCAN_STEP = raw"""
def _rk_table_scan_step(step):
    # A batched conditional on a table read broadcasts its predicate over
    # the table. Rebuild addressing, masks and scalar arithmetic from the
    # step inputs in reverse; factorizations and other costly results can
    # still be saved by JAX.
    replay = frozenset(("broadcast_in_dim", "squeeze", "reshape", "transpose", "stack", "unstack",
                        "stop_gradient", "gather", "dynamic_slice", "slice",
                        "select_n", "add", "sub", "mul", "neg", "eq",
                        "convert_element_type", "lt", "le"))

    def save(primitive, *args, **params):
        return primitive.name not in replay

    return jax.checkpoint(step, prevent_cse=False, policy=save)
"""

# A scan: the step as a function of the carry and one element of each
# sequence, run by `jax.lax.scan`. Shared operands are read by the step's
# closure.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe,
                     op::_AuthoredScanOp{K,A,I,H}, inputs) where {K,A,I,H}
    if H
        ctx.host === nothing ||
            _jax_error("a scan with `history` has no host translation yet", _jax_where(ctx))
        return _jax_history_scan(ctx, recipe, op, inputs)
    end
    ctx.host === nothing || return _host_scan(ctx, recipe, op, inputs)
    body = op.kernel.plan
    iterated = [i for i in 2:length(inputs) if !(i in A)]
    shared = [i for i in 2:length(inputs) if i in A]
    types = Any[inputs[1].T; [eltype(inputs[i].T) for i in iterated]; [inputs[i].T for i in shared]]
    # The step is called with (carry, xs); unpack xs and bind shared operands.
    step = _jax_fresh(ctx, _jax_body_hint(ctx, recipe, :step))
    carry = _jax_fresh(ctx, :carry)
    xs = _jax_fresh(ctx, :xs)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    push!(inner.used, carry, xs)
    have = body.have
    inner.values[canon_id(body.graph, have[1].id)] = _PyVal(carry, types[1])
    unpack = String[]
    padded_inputs = [i for i in iterated if !isempty(inputs[i].extent)]
    extent = isempty(padded_inputs) ? "" : inputs[first(padded_inputs)].extent
    scan_rows = _JaxScanRowInputs(Set{String}(), Dict{String,_PyVal}(), _JaxScanRowRead[];
                                  padded = !isempty(extent), stacked = Dict{String,String}())
    inner.scan_rows = scan_rows
    entry_position = string("scan ", _JAX_CELL_POSITIONS[] += 1)
    for (k, i) in enumerate(iterated)
        name = _jax_identifier(inner.used, have[1 + k].name)
        push!(unpack, name)
        scan_rows.sequences[name] = inputs[i]
        inner.values[canon_id(body.graph, have[1 + k].id)] =
            _jax_scan_element(ctx, name, inputs[i], entry_position)
    end
    sequence_ids = Set{ValueId}(canon_id(p.graph, recipe.inputs[i].id) for i in iterated)
    for (k, i) in enumerate(shared)
        _jax_scan_row_table(inputs[i]) && push!(scan_rows.tables, inputs[i].code)
        inner.values[canon_id(body.graph, have[1 + length(iterated) + k].id)] = inputs[i]
        cell = get(outer.plates, canon_id(p.graph, recipe.inputs[i].id), nothing)
        if cell !== nothing && !isdisjoint(sequence_ids, cell.axis_inputs)
            inner.scan_reads[inputs[i].code] = cell
        end
    end
    # A sequence padded past a data-dependent length (a group's range, run to
    # its static limit) is scanned to the limit: past the length the carry
    # stays as it was, and the outputs there are padding, which the result's
    # extent masks, as a padded group's loop does.
    position = isempty(extent) ? "" : _jax_identifier(inner.used, :position)
    isempty(position) || push!(unpack, position)
    fixed = _JaxFixedWork((1 + length(iterated)) .+ eachindex(shared), String[])
    recipe_saved = ctx.recipe
    effects_before = _JAX_EFFECTS[]
    static_before = _JAX_STATIC_EFFECTS[]
    ctx.scope = inner
    wants = try
        # JAX runs a padded step too, on entries past the sequence's end. Its
        # checks hold there, as native code never takes that step.
        isempty(position) ? _jax_plan!(ctx, body; fixed) :
            _jax_with_lane(() -> _jax_plan!(ctx, body), inner, position * " < " * extent)
        [_jax_lookup(ctx, body.graph, v) for v in body.want]
    finally
        ctx.scope = outer
        ctx.recipe = recipe_saved
    end
    pure = !recipe.effectful && !_any_of(r -> r.effectful, body.recipes) && _JAX_EFFECTS[] == effects_before
    width = _jax_scan_width(ctx, inputs, iterated)
    seqs = String[_jax_scan_sequence(inputs[i], width) for i in iterated]
    isempty(position) || push!(seqs, "jnp.arange(" * _py_atom(first(seqs)) * ".shape[0])")
    local_rows = ctx.mod.layout === :chains && !isempty(extent)
    lengths_key = pure && !isempty(padded_inputs) && first(iterated) == first(padded_inputs) ?
        _jax_subject_scan_lengths(ctx, inputs[first(iterated)]) : nothing
    subject_rows = lengths_key === nothing ? nothing : (lengths = lengths_key, reads = Tuple{Int,String}[])
    base_count = length(seqs)
    gathered = if local_rows && !isempty(scan_rows.reads)
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        sequence = v -> _jax_scan_sequence(_PyVal("_rk_row_values(" * v.code * ")", v.T), width)
        gather_rows = (g, table, index, mask, limit) -> g * "(jax.tree.map(_rk_row_values, " *
            table.code * "), " * join((index, mask, limit), ", ") * ")"
        _jax_scan_row_inputs!(ctx, inner, scan_rows, unpack, seqs, width, extent, pure; sequence, gather_rows)
    else
        _jax_scan_row_inputs!(ctx, inner, scan_rows, unpack, seqs, width, extent, pure; subject_rows,
                              position)
    end
    _jax_scan_stack_tables!(ctx, inner, scan_rows)
    subject_scan = subject_rows !== nothing && !isempty(subject_rows.reads)
    shared_names = String[]
    if subject_scan
        push!(shared_names, extent)
        for i in shared
            v = inputs[i]
            v.T isa Type && v.T <: Number && v.code in outer.used && push!(shared_names, v.code)
        end
        unique!(shared_names)
    end
    # Its checks are kept as authored, unless each is a shape check decided
    # while JAX traces, which the traced step holds only where it fails: a
    # replayed step runs a check again only after it passed (todo 0yvz74f).
    shapes_checked = !pure && !recipe.effectful && !_any_of(r -> r.effectful, body.recipes) &&
        _JAX_EFFECTS[] - effects_before == _JAX_STATIC_EFFECTS[] - static_before
    # JAX otherwise traces the step even for zero steps, including indexed
    # reads of an empty shared row. Numeric outputs have a known empty shape.
    E = _jax_typeof(wants[2])
    empty = E <: Number ? _jax_no_values(E, false) :
        _jax_numeric_namedtuple(E) || _jax_numeric_tuple(E) ?
        "(" * join((_jax_no_values(F, false) for F in fieldtypes(E)), ", ") * ",)" : nothing
    steps = width === nothing ? _jax_mapped_array(inputs[first(iterated)]) * ".shape[0]" : width
    _jax_emit_fixed!(outer, inner, fixed, empty === nothing ? nothing : _jax_nonempty("1", steps))
    if !subject_scan && _any_of(i -> _jax_columns(inputs[i].T), shared) && (pure || shapes_checked)
        decorator = _jax_helper!(ctx, "_rk_table_scan_step", _JAX_TABLE_SCAN_STEP)
        _jax_emit!(ctx, "@" * decorator)
    end
    step_args = join([carry; xs; shared_names], ", ")
    push!(outer.lines, "    "^outer.indent * "def " * step * "(" * step_args * "):")
    isempty(unpack) || push!(outer.lines, "    "^inner.indent * join(unpack, ", ") *
                            (length(unpack) == 1 ? "," : "") * " = " * xs)
    if !isempty(position) && (gathered || !_jax_polynomial_step(inner.lines, wants))
        # A padded step reads no entry of its row: its values are padding, and
        # a gathered row is missing. The step is a lazy branch, as native code
        # never takes it, so its arithmetic reaches neither the carry nor the
        # derivative (`a / x` on padding has an infinite one).
        advance = _jax_identifier(inner.used, :advance)
        indent = "    "^inner.indent
        push!(outer.lines, indent * "def " * advance * "():")
        append!(outer.lines, ("    " * line for line in inner.lines))
        push!(outer.lines, indent * "    return " * wants[1].code * ", " * wants[2].code)
        empty_output = _jax_empty_record(wants[2], "()")
        push!(outer.lines, indent * "return jax.lax.cond(" * position * " < " * extent * ", " *
                           advance * ", lambda: (" * carry * ", " * empty_output * "))")
    else
        next_carry = wants[1].code
        if !isempty(position)
            C = _jax_typeof(wants[1])
            live = position * " < " * extent
            # Any carry (a number, an array, the named numbers of several carried
            # values) keeps its previous value past the length, leaf by leaf.
            next_carry = C <: Number || _jax_is_array(C) ?
                "jnp.where(" * live * ", " * wants[1].code * ", " * carry * ")" :
                "jax.tree_util.tree_map(lambda new, old: jnp.where(" * live * ", new, old), " *
                wants[1].code * ", " * carry * ")"
        end
        append!(outer.lines, inner.lines)
        push!(outer.lines, "    "^inner.indent * "return " * next_carry * ", " * wants[2].code)
    end
    sequences = "(" * join(seqs, ", ") * (length(seqs) == 1 ? ",)" : ")")
    result = _jax_fresh(ctx, :scan_result)
    call = "jax.lax.scan(" * step * ", " * _jax_scan_init(ctx, inputs[1]).code * ", " *
           sequences * ")[1]"
    if subject_scan
        schedule = _jax_subject_scan_schedule!(ctx, lengths_key)
        names = unique(last.(subject_rows.reads))
        tables = _jax_chain_tuple(names)
        reads = _jax_chain_tuple(["(" * string(i) * ", " * string(findfirst(==(t), names) - 1) * ")"
                                  for (i, t) in subject_rows.reads])
        helper = _jax_helper!(ctx, "_rk_subject_scan", _JAX_SUBJECT_SCAN)
        decorate = _jax_helper!(ctx, "_rk_table_scan_step", _JAX_TABLE_SCAN_STEP)
        call = helper * "(" * join((step, _jax_scan_init(ctx, inputs[1]).code, sequences,
                                    _jax_chain_tuple(shared_names), schedule, tables, reads, decorate), ", ") * ")"
    end
    dtypes = ctx.mod.layout === :chains && !isempty(extent) ? _jax_chain_dtypes(E) : nothing
    if dtypes !== nothing
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        cols = [inputs[i].code for i in iterated]
        capacity = width === nothing ? _py_atom(first(cols)) * ".shape[0]" : width
        localcols = _jax_chain_tuple([cols; "jnp.arange(" * capacity * ")"; seqs[base_count+1:end]])
        localcall = "_rk_local_scan(" * join((step, _jax_scan_init(ctx, inputs[1]).code,
                                              localcols, extent, dtypes), ", ") * ")"
        call = "(" * localcall * " if any(isinstance(x, _RKChainRow) for x in " *
               _jax_chain_tuple(cols) * ") else " * call * ")"
    end
    if empty === nothing
        _jax_emit!(ctx, result * " = " * call)
    else
        _jax_emit_unless_empty!(ctx, result, call, empty, _jax_nonempty("1", steps))
    end
    if I
        if ctx.mod.layout === :chains && !isempty(extent)
            _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
            _jax_emit!(ctx, result * " = _rk_prepend(" * inputs[1].code * ", " * result * ")")
        else
            _jax_emit!(ctx, result * " = jnp.concatenate([jnp.atleast_1d(" * inputs[1].code *
                            "), " * result * "])")
        end
        isempty(extent) || (extent = _py_infix("+", [extent, "1"]))
    end
    # A step output of named numbers stacks field by field: the vector of
    # named tuples is the tuple of its columns, as `jax.lax.scan` returns it,
    # and a plate over it maps every column.
    E <: Number || (_jax_numeric_namedtuple(E) || _jax_numeric_tuple(E)) && !I ||
        E <: NamedTuple && _jax_stacked_record(E) && !I && isempty(extent) ||
        _jax_error("a scan whose step outputs `", E, "` has no JAX translation yet",
                   _jax_where(ctx))
    # Padded outputs carry the extent; a vector of named numbers is the tuple
    # of its columns, each padded alike.
    [_PyVal(result, Vector{E}, false, extent)]
end

# Padded sequences of one length may be stored with different widths (a
# window of one row beside another row of its length). A scan runs them to
# the narrowest, which holds every valid entry of each: its name, bound in
# the module, or `nothing` when the sequences share their lengths or are not
# all numerical vectors or ranges.
function _jax_scan_width(ctx::_JaxContext, inputs, iterated)
    extents = _unique(inputs[i].extent for i in iterated if !isempty(inputs[i].extent))
    length(extents) > 1 || return nothing
    all(i -> inputs[i].T isa Type && (inputs[i].T <: AbstractVector{<:Number} ||
                                      inputs[i].T <: AbstractUnitRange), iterated) || return nothing
    width = _jax_fresh(ctx, :scan_width)
    _jax_emit!(ctx, width * " = min(" *
        join((_py_atom(inputs[i].code) * ".shape[0]" for i in iterated), ", ") * ")")
    width
end
_jax_scan_sequence(v::_PyVal, width) =
    width === nothing ? v.code : _py_atom(v.code) * "[:" * width * "]"

# One element of a scan's sequence, as its step reads it. An index of
# `eachindex(x)`, `axes(x, d)` or `a:b` lies between the range's ends, static
# bounds: a loop or generator up to it runs to that bound, masked, and a read at
# it is checked once, while tracing.
function _jax_scan_element(ctx::_JaxContext, name::AbstractString, seq::_PyVal, position::String)
    E = eltype(seq.T)
    ends = _jax_range_ends(ctx, seq)
    ends === nothing &&
        return _jax_with_origin(_PyVal(name, E), _jax_selected_origin(seq, E, position))
    _PyVal(name, E, false, "", "max(" * ends.hi.code * ", 0)", 0, ends)
end

# A scan with `history` (its step reads the outputs written so far, `earlier`):
# `jax.lax.scan` over the sequences and the step index, carrying the step's
# carry and the result vector. That vector starts as `h₀` filled to the
# sequences' length, or as the leading entries followed by zeros; step `j`
# writes entry `offset + j` (`.at[].set`, stored as the vector's element
# type). Bounded-lag reads use a rolling carry; all other uses retain the
# full vector. Outputs are stacked by scan separately from that carry.
function _jax_history_scan(ctx::_JaxContext, recipe::Recipe,
                           op::_AuthoredScanOp{K,A,I,H}, inputs) where {K,A,I,H}
    body = op.kernel.plan
    history, args = inputs[end], inputs[1:end-1]
    iterated = [i for i in 2:length(args) if !(i in A)]
    shared = [i for i in 2:length(args) if i in A]
    isempty(iterated) && _jax_error("a history scan without a sequence", _jax_where(ctx))
    # A sequence padded past a data-dependent length (a ragged row in a plate
    # cell) is scanned to its static capacity. A step past the length is not
    # one of Julia's: a lazy branch skips its body and keeps the carry and the
    # history, so its reads of padding reach neither a value nor a derivative
    # (CONTRIBUTING.md, "Lazy branches"; a padded loop's steps,
    # `_jax_stepped_for`, are skipped the same way).
    padded_inputs = [i for i in iterated if !isempty(args[i].extent)]
    extent = isempty(padded_inputs) ? "" : args[first(padded_inputs)].extent
    HT = history.T
    E = HT isa Type && HT <: Number ? HT :
        HT isa Type && HT <: AbstractVector{<:Number} ? eltype(HT) :
        _jax_error("a scan `history` of type `", HT, "` has no JAX translation yet",
                   _jax_where(ctx))
    dtype = _jax_dtype(E)
    width = _jax_scan_width(ctx, args, iterated)
    steps = width === nothing ? _py_atom(args[iterated[1]].code) * ".shape[0]" : width
    # Storage has a trace-static capacity. Julia writes directly after the
    # live seeds, even when their length and the step count vary independently.
    seed_width = HT <: Number ? "0" : _py_atom(history.code) * ".shape[0]"
    offset = isempty(history.extent) ? seed_width : history.extent
    # The step sees the same vector as the caller, including as-yet unwritten
    # positions, but neither the seeds' nor the sequence's padding.
    result_extent = if isempty(extent) && isempty(history.extent)
        ""
    elseif HT <: Number
        extent
    else
        _py_infix("+", [offset, isempty(extent) ? steps : extent])
    end
    step = _jax_fresh(ctx, _jax_body_hint(ctx, recipe, :step))
    state = _jax_fresh(ctx, :state)
    xs = _jax_fresh(ctx, :xs)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    push!(inner.used, state, xs)
    carry = _jax_identifier(inner.used, :carry)
    earlier = _jax_identifier(inner.used, :earlier)
    position = _jax_identifier(inner.used, :position)
    history_token = _jax_identifier(inner.used, :history_value)
    layout = _JaxHistoryLayout(history_token, earlier, position, offset,
                               HT <: Number ? history.code : "0", Tuple{String,String,_JaxHistoryIndex}[])
    have = body.have
    inner.values[canon_id(body.graph, have[1].id)] = _PyVal(carry, args[1].T)
    unpack = String[]
    entry_position = string("scan ", _JAX_CELL_POSITIONS[] += 1)
    for (k, i) in enumerate(iterated)
        name = _jax_identifier(inner.used, have[1 + k].name)
        push!(unpack, name)
        inner.values[canon_id(body.graph, have[1 + k].id)] =
            _jax_history_element(ctx, name, args[i], layout, entry_position)
    end
    push!(unpack, position)
    for (k, i) in enumerate(shared)
        inner.values[canon_id(body.graph, have[1 + length(iterated) + k].id)] = args[i]
    end
    inner.values[canon_id(body.graph, have[end].id)] =
        _jax_with_origin(_PyVal(history_token, Vector{E}, false, result_extent), layout)
    # The step's body: the step itself, or for a padded sequence the function
    # its lazy branch runs while the step is within the length.
    live = isempty(extent) ? "" : _jax_identifier(inner.used, :live)
    fixed = _JaxFixedWork((1 + length(iterated)) .+ eachindex(shared), String[])
    run_name = isempty(extent) ? "" : _jax_identifier(inner.used, :step_body)
    recipe_saved = ctx.recipe
    ctx.scope = inner
    run = inner
    wants = try
        _jax_emit!(ctx, carry * ", " * earlier * " = " * state)
        _jax_emit!(ctx, join(unpack, ", ") * (length(unpack) == 1 ? "," : "") * " = " * xs)
        if isempty(extent)
            _jax_plan!(ctx, body; fixed)
        else
            _jax_emit!(ctx, live * " = " * _py_infix("<", [position, extent]))
            run = _JaxScope(inner)
            run.indent = inner.indent + 1
            ctx.scope = run
            _jax_with_guard(() -> _jax_plan!(ctx, body), run, live)
        end
        [_jax_lookup(ctx, body.graph, v) for v in body.want]
    finally
        ctx.scope = outer
        ctx.recipe = recipe_saved
    end
    _jax_typeof(wants[2]) <: Number || _jax_error("a history scan whose step outputs `",
        _jax_typeof(wants[2]), "` has no JAX translation yet", _jax_where(ctx))
    storage = _jax_history_layout!(ctx, layout, run, wants, steps, history, seed_width, dtype)
    wants = storage.wants
    _jax_emit_fixed!(outer, inner, fixed, steps)
    push!(outer.lines, "    "^outer.indent * "def " * step * "(" * state * ", " * xs * "):")
    append!(outer.lines, inner.lines)
    output = _jax_identifier(run.used, :output)
    at = _py_infix("+", [offset, position])
    at = "((" * at * ") % " * storage.width * " if " * storage.use_compact * " else " * at * ")"
    written = "(" * wants[1].code * ", " * earlier * ".at[" * at * "].set(" * output * ")), " * output
    if isempty(extent)
        push!(outer.lines, "    "^inner.indent * output * " = jnp.asarray(" * wants[2].code * ", dtype=" * dtype * ")")
        push!(outer.lines, "    "^inner.indent * "return " * written)
    else
        push!(outer.lines, "    "^inner.indent * "def " * run_name * "():")
        append!(outer.lines, run.lines)
        push!(outer.lines, "    "^run.indent * output * " = jnp.asarray(" * wants[2].code * ", dtype=" * dtype * ")")
        push!(outer.lines, "    "^run.indent * "return " * written)
        # A skipped step's output is padding, which the result's extent masks.
        push!(outer.lines, "    "^inner.indent * "return jax.lax.cond(" * live * ", " * run_name *
              ", lambda: ((" * carry * ", " * earlier * "), jnp.asarray(" * layout.fill *
              ", dtype=" * dtype * ")))")
    end
    seqs = String[[_jax_scan_sequence(args[i], width) for i in iterated]; "jnp.arange(" * steps * ")"]
    result = _jax_fresh(ctx, :scan_result)
    full = _jax_fresh(ctx, :history_result)
    init = _jax_scan_init(ctx, args[1]).code
    outputs = _jax_fresh(ctx, :scan_outputs)
    _jax_emit!(ctx, "(_, " * full * "), " * outputs * " = jax.lax.scan(" * step * ", (" * init *
                    ", " * storage.buffer * "), (" * join(seqs, ", ") * ")) if " * steps *
                    " else ((" * init * ", " * storage.buffer * "), jnp.zeros((0,), dtype=" * dtype * "))")
    compact_result = if HT <: Number
        outputs
    elseif isempty(history.extent)
        "jnp.concatenate([" * storage.seed * ", " * outputs * "])"
    else
        # Stack once, at the same logical offset as the writes to the ring.
        "jax.lax.dynamic_update_slice_in_dim(" * storage.initial * ", " * outputs *
            ", " * offset * ", axis=0)"
    end
    _jax_emit!(ctx, result * " = " * compact_result * " if " * storage.use_compact * " else " * full)
    [_PyVal(result, Vector{E}, false, result_extent)]
end

# --- module -------------------------------------------------------------------------

# The host-side helper that turns a ragged input (one array per group) into
# the padded array and lengths vector the functions take.
function _jax_pad_ragged_source(types)
    nested = any(_jax_nested_rows, types)
    option = nested ? ", *, nested=" * (all(_jax_nested_rows, types) ? "True" : "False") : ""
    nested_doc = nested ? "\n    For groups of vectors, nested=True returns (values, (group_lengths, row_lengths))." : ""
    leaves = _unique(_jax_nested_eltype(T) for T in types if _jax_nested_rows(T))
    dtype = length(leaves) == 1 ? _host_dtype(only(leaves)) : "None"
    select = nested ? "    if nested:\n        return _rk_pad_nested(arrays, " * dtype * ")\n" : ""
    source = """
def pad_ragged(arrays: list, rank=None$option) -> tuple:
    \"\"\"Pad arrays along their first axis and return the array and lengths.

    Each row repeats its last entry up to the longest length, so every padded
    slot holds a valid value; the functions mask padded entries by length.
    Pass the two results as the input and its `_lengths` input.
    Trailing dimensions must agree. For an empty list of matrix cells,
    pass `rank=2`; otherwise rank is inferred (or defaults to 1).$nested_doc
    \"\"\"
    import numpy as np
$(select)    rows = [np.asarray(a) for a in arrays]
    rank = rows[0].ndim if rank is None and rows else 1 if rank is None else rank
    tail = rows[0].shape[1:] if rows else (1,) * (rank - 1)
    if any(r.ndim != rank or r.shape[1:] != tail for r in rows):
        raise ValueError("ragged cells need their declared rank and common trailing dimensions")
    kinds = [r.dtype for r in rows if r.shape[0] > 0] or [r.dtype for r in rows]
    dtype = np.result_type(*kinds) if kinds else np.float64
    rows = [r.astype(dtype) for r in rows]
    lengths = np.asarray([r.shape[0] for r in rows], dtype=np.int64)
    width = max([1] + [int(n) for n in lengths])
    padded = np.stack([np.pad(r, ((0, width - r.shape[0]),) + ((0, 0),) * (rank - 1),
                             mode="edge") if r.shape[0] > 0
                       else np.zeros((width,) + tail, dtype=dtype) for r in rows]) if rows \
        else np.zeros((0, width) + tail, dtype=dtype)
    return padded, lengths
"""
    nested && (source = _JAX_PAD_NESTED * "\n" * source)
    replace(source, "np.float64" => "np." * _jax_float_name())
end

const _JAX_HEADER = """
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import jax.scipy.special as jsp
from jax.typing import ArrayLike

jax.config.update("jax_enable_x64", True)
"""
const _JAX_X64_LINE = "\njax.config.update(\"jax_enable_x64\", True)\n"
# Whether the module turns on JAX's 64-bit mode: for float64 values, and in a
# float32 module only for the float64 product of `fma`'s once-rounding helper.
# Without it the module's floats are float32 and its integers int32 even
# where a dtype is left to JAX.
_jax_needs_x64(mod::_JaxModule) =
    _jax_float_type() === Float64 || haskey(mod.helper_names, (:helper, "_rk_fma32"))

"""
    jax_source(spec::KernelSpec; have, want, types = nothing, name = :kernel,
               float_type = Float64, plate_layout = nothing) -> JAXSource
    jax_source(spec::KernelSpec; have, functions, types = nothing, constants = (;),
               doc = nothing, float_type = Float64, rejecting = (), runtime_checks = :raise,
               plate_layout = nothing) -> JAXSource
    jax_source(p::Plan; types = nothing, name = :kernel, doc = nothing,
               float_type = Float64, plate_layout = nothing) -> JAXSource

`static`, for each of them, names integer inputs that are fixed while JAX traces.

Translate the program that computes `want` from `have` into a Python module
whose function `name` takes the HAVE values, in order, and returns the WANT
value (a tuple for several WANTs), computed with `jax.numpy`. With
neither `want` nor `functions`, it uses the kernel's declared outputs. With
`functions`, a `NamedTuple` of function name => WANT, the module defines one
function per entry over the same HAVE values; a WANT is a value name, a tuple
of them (the function returns a tuple) or a `NamedTuple` of key => value name
(it returns a `dict`). `constants`, a `NamedTuple`, adds module-level
constants (numbers, strings, symbols, vectors, tuples, named tuples and
dictionaries of these).
`function_docs`, a `NamedTuple` of function name => text, gives functions
their docstrings; the others state what they compute. Module functions
annotate their parameters (`ArrayLike`) and results.

Choose `plate_layout = :chains` to run plate cells sequentially within an evaluation.
Choose `plate_layout = :rounds` to batch independent subjects at the same recurrence round.
With bound data, `prepare_data` packs variable-length vector rows by offset.
A scan directly consumed by a supported subject reduction can walk all real
events in one statically bounded scan. Row-local variable-length loops use
Equinox for reverse-mode differentiation. Apply `jax.vmap` to the generated
function or its gradient to batch independent parameter vectors.

`jax_source` reads the program in Julia's latest world, so it translates a
program whose helpers, `@traceable` functions or kernels were defined after
the calling function began, as when a function builds a program and
translates it: the caller needs no `Base.invokelatest`.

Where a numerical method cannot produce a value at a valid input (natively a
`ReactiveKernels.NumericalFailure`: an ODE solve that exceeds its per-output
budget or fails, a `ReactiveKernels.DistributionParameterFailure` for a
distribution argument computed from a trial point, or a failed runtime
check or factorization whose failure is a
`ReactiveKernels.FactorizationFailure`, such as
`rk_cholesky_lower(A, FactorizationFailure("…"))` of a matrix computed from the
function's arguments), a module function raises, as the native program throws,
except that the functions `rejecting` names (function names of `functions`,
each with one WANT value) answer `-inf`, as a log density outside the model's
support does. The failure is a
`jax.experimental.checkify` check, which JAX carries out of every `vmap`,
`scan`, `cond` and loop, so a plate cell's or scan step's failure rejects the
whole evaluation, under `jax.jit`, `jax.grad` and `jax.vmap` too; a gradient
there is unspecified. By default only a module with such a numerical failure
uses `checkify`. It also records ordinary runtime checks, so the first failure
in program order determines the result. For example, an invalid state passed
from a failed solve to a second solve still gives `-inf` in a density. A
`FactorizationFailure` check that reads only data (a matrix computed from bound
data or literals alone) is decided while the module traces or binds it, fails
at every point of the parameters alike, and raises there in every function.

By default (`runtime_checks = :raise`), ordinary runtime checks such as
the domain check for `sqrt` raise through a host callback. Even a callback
that never runs sends every compiled call through JAX's Python dispatch path.
Set `runtime_checks = :nan` to report these checks on the device in the
functions named by `rejecting`. Each failing `jax.vmap` lane returns NaN
if an ordinary check fails first, or `-inf` if a numerical method fails
first. Gradients at either failure are unspecified. Other module functions
still raise. Call `explain(f, *args, **kwargs)` with an uncompiled module
function or composition to raise the underlying error. For a scalar density
in `rejecting`, `checked_value_and_grad(f)(q, **data)` returns the value,
gradient and an Int32 status. Positive identifies an ordinary check for
`raise_failed(status)`, including a reverse-only failure, negative means
numerical rejection, and zero means no failed check. This mode reserves
these three names and requires at least one entry in `rejecting`.

Set `runtime_checks = :checkify` where your own JAX program calls module
functions inside `jax.lax.cond` or `jax.lax.while_loop` and maps over chains.
`jax.vmap` runs both arms of such a `cond`, and a callback then raises for a
chain that does not take the arm. In this mode a failed check of any module
function is a `jax.experimental.checkify` check of the calling program: map
`error, out = jax.vmap(checkify.checkify(step))(states)`, with `checkify`
inside the `vmap`, and call `error.throw()` on the host after the compiled
call. JAX refuses to compile a call without `checkify`; an eager call raises.
The functions `rejecting` names still answer `-inf` at a numerical failure.
`bind_gradient` wraps each chain itself and raises.

Set `runtime_checks = :debug_check` where the checks must not slow down a
compiled loop. A check, of a numerical failure too, is then a
`checkify.debug_check`: `jax.jit` and `jax.vmap` of a module function compile
as if there were none, and a failed check goes unnoticed. JAX's Python dispatch
path stays, once per compiled call. The same function
through `checkify.checkify` returns the first failure as `:checkify` does, and
around a gradient also that of a check only a derivative rule runs. It takes
no `rejecting`.

Every mode needs a JAX with `checkify.Error.has_error` and the checkify
derivative fixes for `custom_jvp` and `custom_vjp` when the module uses
`checkify` (numerical failures, or a runtime check in the modes `:nan` and
`:checkify`). No JAX release has them. [`jax_requirements`](@ref) gives the
commit of our fork that does. The module checks for `has_error` on import. See also
`benchmark/repro_jax_checkify_custom_vjp_control_flow.py`.
Other host callbacks are unaffected, including diffrax's Equinox runtime
errors and the Float32 ODE tolerance warning.

The module docstring starts with the generated line `Generated by
ReactiveKernels.jax_source; do not edit.` `doc` adds the author's description
of the program after it, separated by a blank line: a string, or a Julia
docstring such as `@doc TOY_KERNEL` (its Markdown text). A docstring written
above a `const` binding of a kernel belongs to the binding, not to the kernel
value `jax_source` receives, so the caller passes it. Docstrings keep their
text as written: backslashes and quotes are escaped in the Python source.

`types` gives each HAVE value's Julia type, as a `NamedTuple` by port name or
a tuple in HAVE order; by default the ports' declared types are used, and
they must be concrete. Value ranks follow from these types, so the module is
generic in array sizes: one module serves every size of the same program.
A tuple HAVE is passed as a Python tuple. A named-tuple HAVE is passed as a
`dict` by field name, `{"scale": 0.7, "w": w}` in any order, or as a tuple in
field order, `(0.7, w)`; so is a named tuple inside another record. A missing
or unknown name, or a tuple of another length, is a `ValueError` that lists
the fields. `jax.grad` with respect to such an input returns the form it was
given in. The module converts a record's numeric array
fields, at any depth, to JAX arrays on entry, as it converts an array input,
so the caller may pass NumPy arrays there that a loop reads by a traced
index. Other fields keep the value passed, except floats in a `Float32`
module (below).
A string, or an array of strings or other values that are not numbers
(labels, level names), among the prepared data (`data`) is host metadata:
`prepare_data` returns it, at the top level or as a record's field at any
depth, as a static value, a `StaticStr` or a read-only NumPy `StaticArray`.
`jax.jit` takes it as part of the prepared data's structure, not as a leaf,
so the prepared data are `jax.jit` arguments whether the functions read it
or not. The functions read it only while JAX traces; new numeric values reuse
a trace, and new metadata trace the functions again.

`static`, a name or a tuple of names, lists integer inputs that are Python
integers while JAX traces, so an array can take its length from them, as in
`vcat(x, zeros(n - length(x)))` with `static = :n`. `jax.jit` takes such an input
closed over or as one of its `static_argnames`, and `jax.vmap` does not batch it. A
traced value there is a `TypeError`. [`ProceduresJAX.jax_function`](@ref
ReactiveKernelsJAX.ProceduresJAX.jax_function) takes the same keyword.

`float_type` (`Float64`, the default, or `Float32`) is the dtype of every
float value the program does not type `Float32` itself: Julia's default
`Float64` values, the inputs and data among them, are `float32` in a module
emitted with `float_type = Float32`, for an accelerator whose float64 is slow.
Such a module casts its float inputs, a record input's float fields included,
to `float32`, `prepare_data` returns `float32` data, and the dtype metadata
says so. It does not turn on JAX's
64-bit mode (`jax_enable_x64`) unless it rounds an `fma` once, which takes
a float64 product. With that mode off, 64-bit integer dtypes become their
32-bit counterparts. Narrower integer dtypes keep their width and signedness.
Random draws keep their 64-bit keys: [`random_fold`](@ref) returns a JAX typed
key there, and the draws are the `Float64` module's in `Float32`.
A prepared 64-bit integer scalar that only arithmetic reads, traced in a
`Float64` module, stays a `StaticInt` here: a value outside int32 raises
`OverflowError` instead of wrapping.
The module's floats stay float32 where another module turned x64 on. Its results carry
float32 rounding: compare it with the `Float64` module of the same program at
a tolerance relative to `eps(Float32)` and the size of the value.

`plate_layout = :groups` (with `data`) emits a module whose caller chooses
how plates over prepared ragged rows run: `prepare_plate_layout(prepared,
groups, sequential)` in the module sorts each such plate's units by length and
splits them into groups, each run at its own longest length side by side or
one unit after another. Every layout returns the plate's values and ordinary
derivatives; `GROUPED_PLATES` names the plates. An ordinary `:padded` export
with eligible subject scans can time the padded and real-event walks with
`select_plate_layout(prepared, make_step, chains=[count])`. Untuned calls
use the real-event schedule where eligible.

The translation keeps the program's structure. A plate is `jax.vmap` of its
cell, a scan is `jax.lax.scan` of its step, a lazy branch is `jax.lax.cond`
of its arms, and nothing is unrolled per element. Arrays keep Julia's
dimension order, Julia's broadcasting rules are kept, and integer index data
stay 1-based. Gradients are `jax.grad` of a function. A construct without a
translation raises a [`JAXEmissionError`](@ref) naming its recipe.

A bounded `for` loop, generator, comprehension or slice over a range takes
a shape-bounded number of steps, so `jax.grad` reverses it. Static ends and a
stop that is a padded row's length have such a bound. So do ends that are entries of integer arrays
of the prepared data (`data`): for `starts[r]:stops[r]`, entries of two
arrays at one position (also a plate cell's entries of both), it is the
longest such range; for one end that is data, the largest stop less the least
start. `prepare_data` computes these bounds and returns them with the data,
under keys starting with `_rk_`. A range from or to an element of another
such range, or of a static range (`for j in i:n`), is bounded by that range's
ends. A step past a range's stop is a lazy branch (`jax.lax.cond`) that
leaves the loop's values unchanged and reads nothing, so Julia's values and
derivatives, empty ranges included, are kept; the work is the bound for
every range, so a long range among short ones costs each of them its length.
A `for` or `while` loop without a shape bound retains a runtime loop. JAX
cannot reverse that loop directly; an owned `derivative_rule` supplies the
authored reverse graph when one is available. Generators and slices still
need a capacity bound for their output storage. A range known to be empty
from shapes runs no JAX loop, so its body's empty-array reads are not traced.
"""
jax_source

Emission.emission(::JAXTarget, ::typeof(jax_source), spec::KernelSpec; have = _KERNEL_DEFAULT_BOUNDARY,
           want = nothing, functions = nothing, types = nothing,
           name = :kernel, constants = NamedTuple(), doc = nothing, data = nothing,
           definitions = nothing, definitions_module::Module = Main, keep = (),
           function_docs = NamedTuple(), float_type = Float64,
           source_regions = _JaxSourceRegion[], module_docstring = nothing,
           rejecting = (), runtime_checks = :raise,
           plate_layout = nothing, static = ()) = _translate_in_latest_world(JAXSource) do
    docstring = _jax_module_docstring(doc, module_docstring)
    functions === nothing && want === nothing && (want = Tuple(v.name for v in outputs(spec)))
    if functions === nothing
        functions = NamedTuple{(Symbol(name),)}((want,))
    else
        want === nothing || throw(ArgumentError("jax_source: pass `want` or `functions`, not both"))
    end
    functions isa NamedTuple && !isempty(functions) || throw(ArgumentError(
        "jax_source: `functions` must be a nonempty NamedTuple of function name => WANT"))
    rejecting = Tuple(Symbol.(rejecting))
    for fname in rejecting
        haskey(functions, fname) || throw(ArgumentError(
            "jax_source: `rejecting` names `$fname`, which is not one of `functions`"))
        functions[fname] isa Symbol || throw(ArgumentError(
            "jax_source: `rejecting` names `$fname`, whose WANT is not one value"))
    end
    # `runtime_checks` changes only the functions `rejecting` names, and a
    # `:nan` module defines its own diagnostic functions.
    runtime_checks === :nan && isempty(rejecting) && throw(ArgumentError(
        "jax_source: `runtime_checks = :nan` changes the functions `rejecting` names, and it names none"))
    runtime_checks === :debug_check && !isempty(rejecting) && throw(ArgumentError(
        "jax_source: the functions `rejecting` names answer `-inf` at a numerical failure, which " *
        "`runtime_checks = :debug_check` looks for only on request; use `:nan` or `:checkify`"))
    if runtime_checks === :nan
        for name in (:explain, :checked_value_and_grad, :raise_failed)
            haskey(functions, name) && throw(ArgumentError(
                "jax_source: a `runtime_checks = :nan` module defines `$name`, which is also one of `functions`"))
        end
    end
    plans = _jax_function_plans(spec, have, functions)
    _jax_with_float_type(float_type) do
        _jax_with_runtime_checks(runtime_checks) do
            _jax_with_plate_layout(plate_layout, data) do
                _jax_with_static_inputs(static, plans, types, data) do
                    _jax_module_source(plans, types, constants, docstring; data, definitions,
                                       definitions_module, keep, function_docs, source_regions, rejecting)
                end
            end
        end
    end
end

Emission.emission(::JAXTarget, ::typeof(jax_source), p::Plan; types = nothing, name = :kernel, constants = NamedTuple(),
           doc = nothing, data = nothing, definitions = nothing,
           definitions_module::Module = Main, keep = (), function_docs = NamedTuple(),
           float_type = Float64, plate_layout = nothing, static = ()) =
    _translate_in_latest_world(JAXSource) do
        _jax_with_float_type(float_type) do
            _jax_with_plate_layout(plate_layout, data) do
                plans = [Symbol(name) => (p, Tuple(v.name for v in p.want))]
                _jax_with_static_inputs(static, plans, types, data) do
                    _jax_module_source(plans,
                                       types, constants, _jax_module_docstring(doc, nothing);
                                       data, definitions, definitions_module, keep, function_docs)
                end
            end
        end
    end

# The module docstring: the generated line naming the generator, the author's
# description `doc` (a string, or docstring Markdown such as `@doc X`, as its
# text), then the generator's further `sections`, separated by blank lines.
function _jax_compose_docstring(generator::AbstractString, doc, sections::AbstractString...)
    # Leading blank lines go; a first line's indentation (a docstring's
    # indented signature) stays.
    authored = doc === nothing ? "" : replace(rstrip(string(doc)), r"\A(?:[ \t]*\n)+" => "")
    join(filter(!isempty, String[generator, authored, sections...]), "\n\n")
end

# `module_docstring` (internal) is a complete docstring a frontend composed
# with `_jax_compose_docstring` under its own generator line, with its own
# sections (ReactiveKernelsPPL's data names and statement docstrings).
function _jax_module_docstring(doc, module_docstring)
    module_docstring === nothing &&
        return _jax_compose_docstring("Generated by ReactiveKernels.jax_source; do not edit.", doc)
    doc === nothing || throw(ArgumentError(
        "jax_source: `module_docstring` is the complete module docstring; pass it or `doc`, not both"))
    String(module_docstring)
end

_jax_want_names(w::Symbol) = (w,)
_jax_want_names(w::Tuple) = w
# A `NamedTuple` WANT may nest (`(lv = (sigma = :x, level = :y), s = :s)`): the
# function returns nested `dict`s; its values are the leaves, in order.
_jax_want_names(w::NamedTuple) = Tuple(n for v in values(w) for n in _jax_want_names(v))
_jax_want_names(w) = throw(ArgumentError(
    "jax_source: a function's WANT is a value name, a tuple of names or a NamedTuple; got `$w`"))

# The plans of a module's functions (`functions`, function name => WANT) over
# one HAVE boundary, in one graph: the module's host preparation and its
# functions read every plan through the first one's graph, recipe ids and
# values (`_jax_prepare_split`, jax_host.jl). HAVE names that denote one value
# give each plan a graph of its own, which joins the names' fresh input slots
# (`_plan_alias_boundary`, planner.jl), so a later function read slots that no
# preparation computed (snag jax-two-cdar-wal-c0007744). Such a module plans
# the union of its WANTs once, and every function in that plan's graph over
# the same slots; each function still checks that the names agree.
function _jax_function_plans(spec::KernelSpec, have, functions)
    plans = [fname => (plan(spec; have, want = _jax_want_names(w)), w)
             for (fname, w) in pairs(functions)]
    g = first(plans).second[1].graph
    _all_of(entry -> entry.second[1].graph === g, plans) && return plans
    want = Tuple(_unique(n for w in values(functions) for n in _jax_want_names(w)))
    joint = plan(spec; have, want)
    [fname => (plan(joint.graph; have = joint.have, want = p.want), w)
     for (fname, (p, w)) in plans]
end

# With `data`, the module's data-only prefix is `prepare_data` (`jax_host.jl`);
# a recipe without a host translation is left to the JAX functions.
#
# `definitions`, an ordered collection of `name => expression`, computes data
# HAVE values on the host from the other data HAVE values, before the prefix:
# the module's `prepare_data` then takes the data those expressions read in
# place of the values they define (a binder's data-only definitions, which
# would otherwise be values only Julia computes). A definition that reads its
# own name refines the raw value the caller passes under that name, which the
# definitions before it read. A definition without a host
# translation, or one given as a `JAXEmissionError` (the reason it has none),
# stays a `prepare_data` input, named with that reason in the module constant
# `UNTRANSLATED`. The definitions' globals (a call head such as `plate`, a
# bare name no definition or data value binds) resolve in
# `definitions_module`: a binder passes the module it evaluates them in, so
# the module it emits does not depend on what its caller imported. `keep`
# names data-only values `prepare_data` also returns (the functions take them
# too), for a caller that reads them.
function _jax_module_source(plans, types, constants, docstring::String; data = nothing,
                            definitions = nothing, definitions_module::Module = Main,
                            keep = (), function_docs = NamedTuple(),
                            source_regions = _JaxSourceRegion[], rejecting = (), layout = _jax_plate_layout())
    if data === nothing
        definitions === nothing || isempty(definitions) || throw(ArgumentError(
            "jax_source: `definitions` compute data values, so they need `data`"))
        isempty(keep) || throw(ArgumentError(
            "jax_source: `keep` names values of `prepare_data`, so it needs `data`"))
        return _jax_module_text(plans, types, constants, docstring, nothing;
                                function_docs, source_regions, rejecting, layout)
    end
    data isa NamedTuple || data isa Tuple && all(d -> d isa Symbol, data) ||
        throw(ArgumentError("jax_source: `data` is a tuple of HAVE names or a NamedTuple " *
                            "of their values"))
    if !isempty(keep)
        p = first(plans).second[1]
        ports = data isa NamedTuple ? keys(data) : data
        bound = Value[v for v in p.have if v.name in ports]
        retained = Value[]
        for name in keep
            push!(retained, _jax_keep_value(p.graph, name))
        end
        # Retained metadata has its own data-only cut. The function cuts may
        # omit it, or select an inverse producer that reads a live parameter.
        # A `nothing` WANT shape marks this as a host cut, not a Python function.
        kept = try
            plan(p.graph; have = bound, want = retained)
        catch e
            e isa PlanningError || rethrow()
            throw(ArgumentError("jax_source: `keep` values must be computable from data alone: " *
                                sprint(showerror, e)))
        end
        plans = [plans; gensym(:keep) => (kept, nothing)]
    end
    # A definition of a data value replaces that `prepare_data` input; one of
    # another name is a host local the later definitions read.
    defs = definitions === nothing ? nothing :
        Pair{Symbol,Any}[Symbol(first(d)) => last(d) for d in definitions]
    excluded = Set{Int}()
    # Why each excluded recipe has no host translation: the module's comment
    # names it, and so does an error the functions then raise in that recipe.
    reasons = Dict{Int,JAXEmissionError}()
    # A definition given as a `JAXEmissionError` (its reason) is not translated.
    untranslated = Dict{Symbol,JAXEmissionError}(n => ex for (n, ex) in something(defs, ())
                                                 if ex isa JAXEmissionError)
    # Data-only recipes whose values the definitions give instead, as data
    # inputs of the program: each one's recipe has no host translation, and
    # the functions cannot compute it either, or a value `keep` names reads it
    # (`g = prep(labels)`, whose field `g.n` sizes a block).
    promoted = Set{Int}()
    defined = Set{Symbol}(first(d) for d in something(defs, ()))
    # A plate cell's data-only recipes the functions cannot compute, by plate
    # recipe id: `prepare_data` computes them for every cell
    # (`_jax_cell_split`, jax_host.jl). Those without a host translation
    # either, with the reason, by (plate, cell recipe).
    cells = Dict{Int,Set{Int}}()
    cell_reasons = Dict{Tuple{Int,Int},JAXEmissionError}()
    host_constants = Set{Int}()
    # The prepared integer scalars a use needs while tracing (`_JaxStaticScalars`).
    static_scalars = Set{String}()
    while true
        try
            return _jax_module_text(plans, types, constants, docstring,
                                    (data, excluded, defs, untranslated, keep, reasons,
                                     promoted, cells, cell_reasons, definitions_module, host_constants);
                                    function_docs, source_regions, rejecting, layout, static_scalars)
        catch e
            if e isa _JaxStaticScalars
                issubset(e.keys, static_scalars) && throw(something(e.error, e))
                union!(static_scalars, e.keys)
            elseif e isa _HostUnsupportedDefinition && !haskey(untranslated, e.name)
                untranslated[e.name] = e.error
            elseif e isa _HostUnsupported && !(e.recipe in excluded)
                push!(excluded, e.recipe)
                reasons[e.recipe] = e.error
            elseif e isa _JaxPromote && !issubset(e.recipes, promoted)
                # A cover downstream of the failing recipe is promoted only
                # when each of its recipes reads data alone.
                e.error === nothing ||
                    all(id -> _jax_reads_data_alone(plans, data isa NamedTuple ? keys(data) : data, id),
                        e.recipes) || throw(e.error)
                union!(promoted, e.recipes)
            elseif e isa _ConstantHostNeeded
                e.recipe in host_constants && throw(e.error)
                push!(host_constants, e.recipe)
            elseif e isa _KeepUnavailable
                more = setdiff(_jax_upstream_recipes(plans, e.name, excluded, defined), promoted)
                if isempty(more)
                    upstream = sort!(collect(_jax_upstream_recipes(plans, e.name, excluded, nothing)))
                    for id in upstream
                        haskey(reasons, id) || continue
                        throw(JAXEmissionError("the retained data value `$(e.name)` has no host " *
                            "translation: " * reasons[id].message))
                    end
                    throw(ArgumentError(
                        "jax_source: `keep` names `$(e.name)`, which is no data-only value of the program"))
                end
                union!(promoted, more)
            elseif e isa _CellHostNeeded
                # Each cell recipe is split off once; one that fails again is
                # the functions' error.
                (e.recipe in get(cells, e.plate, ()) ||
                 haskey(cell_reasons, (e.plate, e.recipe))) && throw(e.error)
                push!(get!(Set{Int}, cells, e.plate), e.recipe)
            elseif e isa _HostUnsupportedCell
                pending = get(cells, e.plate, Set{Int}())
                any(r -> r in pending, e.recipes) || throw(e.error)
                for r in e.recipes
                    delete!(pending, r)
                    cell_reasons[(e.plate, r)] = e.error
                end
            else
                rethrow()
            end
        end
    end
end

# Keep names refer to authored values, including structural-CSE aliases whose
# producer and prepared argument use a different name.
function _jax_keep_value(g::Graph, name::Symbol)
    found = [v for v in values(g.values) if v.name === name]
    isempty(found) && throw(ArgumentError("jax_source: unknown `keep` value `$name`"))
    only(found)
end

# Data-only recipes whose values all have definitions, promoted to inputs: a
# recipe left to the functions (`_HostUnsupported`) that they cannot compute
# either, or the recipes downstream of such a recipe that its values reach
# the results through (`_jax_definition_cover`). For those, `error` is the
# recipe's own failure, raised when one of them turns out to read more than
# data (`_jax_reads_data_alone`).
struct _JaxPromote <: Exception
    recipes::Vector{Int}
    error::Union{Nothing,JAXEmissionError}
end
_JaxPromote(recipe::Int) = _JaxPromote([recipe], nothing)
# A value `keep` names that no data-only recipe computes.
struct _KeepUnavailable <: Exception
    name::Symbol
end
_jax_promotable(defined, r::Recipe) = !isempty(r.outputs) && all(o -> o.name in defined, r.outputs)

# The recipes of `p` that still run once the `promoted` recipes' values
# (`values`) are inputs: not those, nor the recipes that only they read (the
# untranslated statement a cover replaces, `_jax_definition_cover`). A recipe
# the results did not read before is kept as it was.
function _jax_promoted_recipes(p::Plan, values::Vector{Value}, promoted)
    g = p.graph
    function read_by_results(recipes, inputs)
        needed = Set{ValueId}(canon_id(g, v.id) for v in p.want)
        for c in p.checks, a in c.args
            a isa Value && push!(needed, canon_id(g, a.id))
        end
        read = Set{Int}()
        for r in Iterators.reverse(recipes)
            any(o -> canon_id(g, o.id) in needed, r.outputs) || continue
            push!(read, r.id)
            _each(v -> (cid = canon_id(g, v.id); cid in inputs || push!(needed, cid)), r.inputs)
        end
        read
    end
    before = read_by_results(p.recipes, Set{ValueId}(canon_id(g, v.id) for v in p.have))
    kept = Recipe[r for r in p.recipes if !(r.id in promoted)]
    after = read_by_results(kept, Set{ValueId}(canon_id(g, v.id) for v in [p.have; values]))
    Recipe[r for r in kept if r.id in after || !(r.id in before)]
end

# The recipes of `p` downstream of recipe `r` whose values all have
# definitions, when every value `r` computes reaches the plan's results only
# through them: promoting them leaves `r` unread. A definition that calls a
# `@kernel` (`basis = fit_basis(x, g)`) splices the kernel's statements into
# the program, so a statement neither side translates (`fit = f(x, g)`) has a
# value of its own, read by the definition's (`basis = (scale, fit)`). Empty
# when a value of `r` reaches a result another way.
function _jax_definition_cover(p::Plan, r::Recipe, defined)
    g = p.graph
    readers = Dict{ValueId,Vector{Recipe}}()
    for q in p.recipes, v in q.inputs
        push!(get!(Vector{Recipe}, readers, canon_id(g, v.id)), q)
    end
    wanted = Set{ValueId}(canon_id(g, v.id) for v in p.want)
    cover = Int[]
    seen = Set{ValueId}()
    queue = ValueId[canon_id(g, o.id) for o in r.outputs]
    while !isempty(queue)
        id = pop!(queue)
        id in seen && continue
        push!(seen, id)
        id in wanted && return Int[]
        for q in get(readers, id, Recipe[])
            q.id == r.id && continue
            if _jax_promotable(defined, q)
                q.id in cover || push!(cover, q.id)
            else
                _each(o -> push!(queue, canon_id(g, o.id)), q.outputs)
            end
        end
    end
    cover
end

# Whether recipe `id` of `plans` reads data alone: every input it reads,
# directly or through the recipes producing it, is a HAVE named in `ports`.
# A definition's name can also be a spliced kernel's local name, so a cover
# (`_jax_definition_cover`) is promoted only when this holds.
function _jax_reads_data_alone(plans, ports, id::Int)
    found = false
    for (_, (p, _)) in plans
        g = p.graph
        start = findfirst(q -> q.id == id, p.recipes)
        start === nothing && continue
        found = true
        haves = Dict{ValueId,Symbol}(canon_id(g, v.id) => v.name for v in p.have)
        seen = Set{ValueId}()
        queue = ValueId[canon_id(g, v.id) for v in p.recipes[start].inputs]
        while !isempty(queue)
            cid = pop!(queue)
            cid in seen && continue
            push!(seen, cid)
            if haskey(haves, cid)
                haves[cid] in ports || return false
            else
                q = get(p.producer, cid, nothing)
                q === nothing && return false
                _each(v -> push!(queue, canon_id(g, v.id)), q.inputs)
            end
        end
    end
    found
end

# The `excluded` recipes upstream of the values named `name` in `plans` whose
# values all have definitions (`defined`), or all excluded upstream recipes
# when `defined === nothing` (to report the underlying host failure).
function _jax_upstream_recipes(plans, name::Symbol, excluded, defined)
    found = Set{Int}()
    for (_, (p, _)) in plans
        g = p.graph
        producer = Dict{ValueId,Recipe}()
        for r in p.recipes, o in r.outputs
            get!(producer, canon_id(g, o.id), r)
        end
        queue = [canon_id(g, _jax_keep_value(g, name).id)]
        seen = Set{ValueId}()
        while !isempty(queue)
            id = pop!(queue)
            id in seen && continue
            push!(seen, id)
            r = get(producer, id, nothing)
            r === nothing && continue
            r.id in excluded && (defined === nothing || _jax_promotable(defined, r)) && push!(found, r.id)
            _each(v -> push!(queue, canon_id(g, v.id)), r.inputs)
        end
    end
    found
end

const _JAX_HOST_HEADER = """
import numpy as np
import scipy.special as ssp
"""

# The prepared integer scalars an emission's uses needed while tracing
# (`_jax_static_scalar!`), or, when it failed (`error`) while some were traced
# and no use named them, all those: `_jax_module_source` emits the module
# again with them as `StaticInt`s, and the same failure then is the module's.
struct _JaxStaticScalars <: Exception
    keys::Set{String}
    error::Any
end
function _jax_module_text(plans, types, constants, docstring::String, prepare;
                          function_docs = NamedTuple(), source_regions = _JaxSourceRegion[],
                          rejecting = (), layout = :default, static_scalars = Set{String}(),
                          common_columns = nothing)
    mod = _JaxModule(layout)
    common_columns === nothing || (mod.helper_names[:common_matrix_columns] = common_columns)
    union!(mod.static_scalars, static_scalars)
    text = try
        _jax_module_text!(mod, plans, types, constants, docstring, prepare;
                          function_docs, source_regions, rejecting, layout)
    catch e
        # Some consumers need a trace-static column count, e.g. to allocate
        # a vector of that size. Choose storage by what the program can read,
        # never by inspecting widths in an example dataset.
        if common_columns === nothing && e isa JAXEmissionError &&
           haskey(mod.helper_names, (:helper, "_rk_matrix_rows"))
            return _jax_module_text(plans, types, constants, docstring, prepare;
                function_docs, source_regions, rejecting, layout, static_scalars,
                common_columns = e.message)
        end
        _jax_static_scalars_needed(mod, e)
        rethrow()
    end
    _jax_static_scalars_needed(mod, nothing)
    text
end
function _jax_static_scalars_needed(mod::_JaxModule, e)
    isempty(mod.scalar_demands) || throw(_JaxStaticScalars(copy(mod.scalar_demands), e))
    e isa JAXEmissionError && !isempty(mod.dynamic_scalars) &&
        throw(_JaxStaticScalars(union(mod.dynamic_scalars, mod.traced_entries), e))
    # `prepare_data` is emitted first: an integer it returns traced that no
    # function reads traced (a value `keep` names, one no function reads)
    # stays a `StaticInt`, as before.
    e === nothing && !issubset(mod.traced_entries, mod.dynamic_scalars) &&
        throw(_JaxStaticScalars(setdiff(mod.traced_entries, mod.dynamic_scalars), nothing))
    nothing
end
function _jax_module_text!(mod::_JaxModule, plans, types, constants, docstring::String, prepare;
                           function_docs, source_regions, rejecting, layout)
    append!(mod.regions, source_regions)
    union!(mod.used, ("jax", "jnp", "jsp", "np", "ssp", "scipy"), _JAX_PROCESS_SHARED_NAMES,
           _JAX_CHECKED_RULE_NAMES)
    if _jax_runtime_checks() === :nan
        union!(mod.used, ("checked_value_and_grad", "raise_failed"))
        _jax_module_helper!(mod, "explain", _JAX_EXPLAIN)
    end
    bodies = String[]
    functions = JAXFunction[]
    if prepare === nothing
        for (_, (plan, _)) in plans
            _jax_nested_results!(mod, plan, _jax_have_types(plan, types))
        end
        _jax_functions!(mod, bodies, functions, plans, types; function_docs, rejecting)
    else
        data, excluded, defs, untranslated, keep, reasons, promoted, cells, cell_reasons,
            mod.definitions_module, host_constants = prepare
        merge!(mod.host_reasons, reasons)
        merge!(mod.cell_reasons, cell_reasons)
        defs === nothing || union!(mod.host_definitions, (first(d) for d in defs))
        meta = _jax_prepared_functions!(mod, bodies, functions, plans, types, data, excluded,
                                        defs, untranslated; keep, function_docs, promoted, cells,
                                        rejecting, host_constants)
        constants = merge(constants, meta)
    end
    constant_lines = String[]
    for (key, value) in pairs(constants)
        cname = _jax_identifier(mod.used, key)
        push!(constant_lines, cname * " = " * _jax_py_literal(value))
    end
    if prepare === nothing
        ragged = [T for f in functions for (_, T) in f.inputs if _jax_ragged(T)]
        if layout === :chains && any(T -> !_jax_nested_rows(T), ragged)
            _jax_module_helper!(mod, "_RKChainRows", _JAX_CHAIN_ROWS)
            push!(mod.helpers, "def pack_ragged(arrays, rank=1, dtype=None):\n" *
                "    \"\"\"Return packed rows and their lengths for a module input.\"\"\"\n" *
                "    return _rk_pack_rows(arrays, dtype, rank)")
        end
        padded = layout === :chains ? filter(_jax_nested_rows, ragged) : ragged
        isempty(padded) || pushfirst!(mod.helpers, rstrip(_jax_pad_ragged_source(padded)))
    else
        layouts = _jax_layout_functions!(mod, bodies, functions, constant_lines)
        _jax_gradient_binding!(mod, bodies, functions, layouts)
    end
    lines = String[_jax_docstring(docstring, "")]
    header = rstrip(_jax_needs_x64(mod) ? _JAX_HEADER : replace(_JAX_HEADER, _JAX_X64_LINE => ""))
    # The host code: `prepare_data`, and static values the functions compute
    # with NumPy.
    host = prepare !== nothing || any(b -> occursin(r"(?<![.\w])(?:np|ssp|scipy)\.",
                                                    replace(b, _PY_STRING => "\"\"")),
                                      [mod.helpers; bodies])
    if host
        header = rstrip(_JAX_HOST_HEADER) * "\n" * header
        haskey(mod.helper_names, (:helper, "PreparedData")) && (header = "import collections.abc\n" * header)
        any(b -> occursin("scipy.linalg.", b), [mod.helpers; bodies]) &&
            (header = "import scipy.linalg\n" * header)
    end
    if _jax_checkified(mod) || _jax_runtime_checks() === :nan || haskey(mod.helper_names, (:helper, "_rk_ode_solve"))
        header = "from contextvars import ContextVar as _ContextVar\n" * header
    end
    push!(lines, header)
    isempty(constant_lines) || (push!(lines, ""); append!(lines, constant_lines))
    _jax_checkified(mod) && _jax_checkify_helpers!(mod)
    _jax_runtime_checks() === :debug_check &&
        replace!(mod.helpers, rstrip(_JAX_CHECK) => rstrip(_JAX_CHECK_ON_REQUEST))
    _jax_gather_checks!(mod, bodies)
    for block in [mod.helpers; bodies]
        push!(lines, "")
        push!(lines, "")
        push!(lines, block)
    end
    prepared = Dict{Symbol,String}(k[2] => v for (k, v) in mod.helper_names
                                   if k isa Tuple && length(k) == 2 && k[1] === :prepared_name)
    JAXSource(join(lines, "\n") * "\n", functions, prepared)
end

# A local or shared plate/scan input that carries no runtime Python
# representation. Close over it instead of emitting its placeholder string.
function _jax_closed_callable(v::_PyVal)
    _jax_translation_only(v) && return v
    if v.T isa Type && v.T <: Function && Base.issingletontype(v.T)
        return _PyVal(v.code, _JaxCallable(v.T.instance), true)
    end
    type = _jax_type_of_value(v)
    type === nothing ? nothing : _PyVal(v.code, _JaxCallable(type), true)
end

const _jax_binder_names! = Emission.binder_names!
const _jax_symbols_read! = Emission.symbols_read!

# `prepare_data` and the functions over its results; returns the metadata
# constants `INPUTS` (the functions' parameters) and `PREPARED` (each
# prepared input's dtype, rank and raggedness).
function _jax_prepared_functions!(mod::_JaxModule, bodies, functions, plans, types, data,
                                  excluded, defs = nothing,
                                  untranslated = Dict{Symbol,JAXEmissionError}(); keep = (),
                                  function_docs = NamedTuple(), promoted = Set{Int}(),
                                  cells = Dict{Int,Set{Int}}(), rejecting = (), host_constants = Set{Int}())
    ports = _symbol_set(data isa NamedTuple ? keys(data) : data)
    # A promoted recipe's values (`_JaxPromote`) are data inputs of every
    # function, which its definitions give: the recipe is not run.
    if !isempty(promoted)
        values = Value[]
        seen = Set{ValueId}()
        for (_, (p, _)) in plans, r in p.recipes
            r.id in promoted || continue
            for o in r.outputs
                cid = canon_id(p.graph, o.id)
                cid in seen && continue
                push!(seen, cid)
                push!(values, o)
            end
        end
        plans = [fname => (_partial_subplan(p, [p.have; values], p.want,
                                            _jax_promoted_recipes(p, values, promoted)), w)
                 for (fname, (p, w)) in plans]
        _push_each!(ports, (v.name for v in values))
    end
    p1 = first(plans).second[1]
    # Raw data enters host code, so its types need not be concrete (a column
    # with missing values); the functions' inputs must be.
    have_types = Dict{Symbol,Any}()
    for (k, v) in enumerate(p1.have)
        have_types[v.name] = data isa NamedTuple && haskey(data, v.name) ? typeof(data[v.name]) :
            types isa NamedTuple && haskey(types, v.name) ? types[v.name] :
            types isa Tuple && k <= length(types) ? types[k] : valtype(v)
    end
    split = _jax_prepare_split(plans, ports, excluded; have_types, keep, cells, host_constants,
                               layout = mod.layout, cell_reasons = mod.cell_reasons,
                               helper_names = mod.helper_names)
    mod.host_graph = split.plan.graph
    # A host prefix can replace a group of rows with their concatenation.
    # Remember which public results read that nested port in the program as it was before
    # the split, for the functions' own graph: the split works on a copy, with the same ids.
    if any(_jax_nested_rows, Base.values(have_types))
        for (_, (plan, _)) in plans
            _jax_nested_results!(mod, plan, (have_types[v.name] for v in plan.have); functions = split.plan.graph)
        end
    end
    for v in split.remaining
        _concrete_value_type(have_types[v.name]) || throw(ArgumentError(
            "jax_source: the HAVE value `$(v.name)` has type `$(have_types[v.name])`; pass a " *
            "concrete type with `types`"))
    end
    # The definitions the host computes, in order: those with a translation
    # that a data input reads, directly or through other definitions (one of
    # a value the program computes is read only once it is promoted).
    needed = Set{Symbol}(v.name for v in split.raw)
    if defs !== nothing
        by_name = Dict{Symbol,Any}(defs)
        queue = collect(needed)
        while !isempty(queue)
            nm = pop!(queue)
            haskey(untranslated, nm) && continue
            ex = get(by_name, nm, nothing)
            ex === nothing && continue
            for r in _jax_symbols_read!(Symbol[], ex)
                haskey(by_name, r) && !(r in needed) && (push!(needed, r); push!(queue, r))
            end
        end
    end
    computed = defs === nothing ? Pair{Symbol,Any}[] :
        Pair{Symbol,Any}[d for d in defs if !haskey(untranslated, first(d)) && first(d) in needed]
    defined = Set{Symbol}(first.(computed))
    # A definition that reads its own name refines the value the caller
    # passes under that name (`y => fill(y)`, a response whose missing entries
    # are `None`): that raw value stays a parameter, taken as the caller gives
    # it, and the definitions before the refinement read it.
    refined = Set{Symbol}(n for (n, ex) in computed if n in _jax_symbols_read!(Symbol[], ex))
    params = Any[v for v in split.raw if !_symbol_in(v.name, defined) || _symbol_in(v.name, refined)]
    raw_types = Any[_symbol_in(v.name, refined) ? Any : have_types[v.name::Symbol] for v in params]
    # A definition may read a raw value the caller passes that is no input of
    # the program (`_rkppl_value_r => :r`, when the program reads `r` only
    # through its bound copy): a parameter too, typed by its value in `data`.
    if data isa NamedTuple
        inputs = Set{Symbol}(v.name for v in p1.have)
        extra = Symbol[]
        for (_, ex) in computed
            _jax_symbols_read!(extra, ex)
        end
        for r in extra
            r in inputs || r in defined || !haskey(data, r) || any(v -> v.name === r, params) ||
                (push!(params, (; name = r)); push!(raw_types, typeof(data[r])))
        end
    end
    used = Set{String}()
    remaining_names = [_jax_param_name(used, v.name) for v in split.remaining]
    prepared_names = String[]
    for v in split.constants
        name = _jax_key_name(used, v.name)
        push!(used, name * "_lengths", name * "_flat")
        push!(prepared_names, name)
        mod.helper_names[(:prepared_name, v.name)] = name
    end
    for name in keep
        cid = canon_id(p1.graph, _jax_keep_value(p1.graph, name).id)
        index = findfirst(v -> canon_id(p1.graph, v.id) == cid, split.constants)
        index === nothing && continue
        mod.helper_names[(:prepared_name, name)] = prepared_names[index]
        # The caller reads a kept value outside the module's functions, where
        # its uses are unknown (RKPPL's `dimension(prepared)` sizes a vector),
        # so a kept integer scalar stays a `StaticInt`.
        push!(mod.static_scalars, prepared_names[index])
    end
    # The boundary values' types: those of one binding's values, when `data`
    # gives them; else those the translation infers. Plate cells' values that
    # only `prepare_data` computes (`_JaxCellPrefix`) take the translation's.
    native = nothing
    if data isa NamedTuple && !isempty(split.constants)
        g = split.plan.graph
        hosted = Set{ValueId}(canon_id(g, o.id) for r in split.prefix
                              if r.op isa _JaxCellPrefix for o in r.outputs)
        computed_natively = Value[v for v in split.constants if !(canon_id(g, v.id) in hosted)]
        native_plan = isempty(hosted) ? split.plan :
            _partial_subplan(split.plan, split.raw, computed_natively,
                             Recipe[r for r in split.prefix if !(r.op isa _JaxCellPrefix)])
        native = try
            values = isempty(computed_natively) ? () :
                _prepare_plan(native_plan)((data[v.name] for v in split.raw)...)
            found = Dict{ValueId,Any}(canon_id(g, v.id) => typeof(x) for (v, x) in
                _zip(computed_natively, _partial_prefix_values(computed_natively, values)))
            Any[get(found, canon_id(g, v.id), nothing) for v in split.constants]
        catch
            nothing
        end
    end
    lines, prepared_types, param_names = _jax_prepare_function!(mod, split, raw_types,
        prepared_names, native;
        params, definitions = Tuple{Symbol,Any,Any}[(n, ex, get(have_types, n, nothing)) for (n, ex) in computed],
        untranslated)
    push!(bodies, join(lines, "\n"))
    prepare_lines, prepare_body = lines, length(bodies)
    all_types = append!(Any[have_types[v.name] for v in split.remaining], prepared_types)
    all_names = [remaining_names; prepared_names]
    for (_, (rp, _)) in split.residuals
        _jax_cell_data!(mod, split, rp)
    end
    try
        _jax_functions!(mod, bodies, functions, split.residuals, Tuple(all_types);
                        names = all_names, function_docs, rejecting,
                        keyword_from = length(remaining_names))
    catch e
        e isa JAXEmissionError || rethrow()
        failure = _jax_constant_failure(mod, plans, excluded, e, split.plan.graph)
        failure === nothing || throw(failure)
        # A plate cell's data-only recipe the functions cannot compute:
        # `prepare_data` computes it for every cell instead.
        for (_, (rp, _)) in split.residuals
            failure = _jax_cell_failure(mod, split, rp, e)
            failure === nothing || throw(failure)
        end
        rethrow()
    end
    # Static bounds of prepared integer arrays that ranges over their entries
    # read (`_jax_trip_bound`): `prepare_data` computes and returns them too.
    # A plate can return several fields, only some of which a caller flattens.
    # Prepare a broadcast size only when an emitted function actually reads it.
    used_inputs = Set{String}(name for f in functions for (name, _) in f.inputs)
    all_bounds = _jax_prepared_bounds(mod)
    # A compact map's schedule can use row layouts that only the host reads.
    dependencies = Dict{String,Tuple{Vararg{String}}}(name => keys for (name, _, keys) in all_bounds)
    pending = collect(used_inputs)
    while !isempty(pending)
        for entry in get(dependencies, pop!(pending), ())
            key = _field(String, entry)
            key in used_inputs && continue
            push!(used_inputs, key)
            push!(pending, key)
        end
    end
    bounds = filter(b -> b[2] ∉ (:integer_sum, :integer_prod, :broadcast_total, :ragged_counts, :scan_index_bound, :scan_rows, :row_layout, :row_positions, :sign_groups, :row_groups, :partition_rows, :match_count, :padded_map_rows, :subject_scan, :record_rows, :requested_rows, :cell_verdict, :cell_index_bound, :mask_positions, :rest_positions, :matrix_table) ||
                         b[1]::String in used_inputs, all_bounds)
    if !isempty(bounds)
        bodies[prepare_body] = join(_jax_prepare_bounds_lines(mod, prepare_lines, bounds), "\n")
        types = Any[_jax_prepared_aux_type(kind) for (_, kind, _) in bounds]
        append!(prepared_names, (name for (name, _, _) in bounds))
        prepared_types = Any[prepared_types; types]
    end
    # Record the complete boundary once the functions have requested their
    # bounds. The raw keys and symbols follow the same final parameter order.
    pushfirst!(functions, JAXFunction("prepare_data",
        Pair{String,Any}[_named_type(n, T) for (n, T) in _zip(param_names, raw_types)],
        Pair{String,Any}[_named_type(n, T) for (n, T) in _zip(prepared_names, prepared_types)],
        Symbol[v.name for v in params]))
    bodies[prepare_body] = _jax_packed_return(mod, bodies[prepare_body],
                                              _jax_prepared_scalars(prepared_names, prepared_types))
    meta = (INPUTS = Tuple(first(io) for io in functions[2].inputs),
            PREPARED = _jax_inputs_metadata(prepared_names, prepared_types))
    defs === nothing && return meta
    # With definitions, `DATA` describes `prepare_data`'s own parameters, and
    # `UNTRANSLATED` the definitions it takes as inputs (none when every
    # definition has a host translation).
    merge(meta, (DATA = _jax_inputs_metadata(param_names, raw_types),
                 UNTRANSLATED = Dict{String,String}(String(n) => untranslated[n].message
                     for (n, _) in defs if haskey(untranslated, n) &&
                         any(v -> v.name === n, params))))
end

# Plans with the same boundary and compatible producer assignments can share
# one executable body. Different choices of a multi-output producer remain
# separate: choosing a cheaper cut for one entry must not change another.
function _jax_compatible_plans(a::Plan, b::Plan)
    a.graph === b.graph && a.have == b.have || return false
    # Host preparation can replace a recipe's operator and inputs while
    # retaining its graph id. Only the same executable recipe can be shared.
    all(!haskey(b.producer, id) || (b.producer[id].id == r.id &&
        b.producer[id].inputs == r.inputs && b.producer[id].op === r.op)
        for (id, r) in a.producer)
end

# A module function, emitted once every function's value is: in a module that
# has a numerical failure (`_rk_reject`), its value is `checkify`'s of the
# function `target` computing it, `-inf` where the failure happens for a
# function `rejecting` names (`_rk_rejecting`), else raising there
# (`_rk_raising`), or failing the caller's `checkify` (`_rk_carrying`,
# `_rk_carrying_rejecting`). `lines` is the function's own text (`def` line,
# docstring, body) and `target` empty, or `lines` is its `def` line and
# docstring and `target(args...)` its value.
struct _JaxEntry
    fname::Symbol
    lines::Vector{String}
    target::String
    args::Vector{String}
end
function _jax_entry_text(mod, e::_JaxEntry, rejecting)
    if !_jax_checkified(mod)
        isempty(e.target) && return join(e.lines, "\n")
        return join([e.lines[1:2]; "    return " * e.target * "(" * join(e.args, ", ") * ")"], "\n")
    end
    _jax_rejects(mod) || _jax_module_helper!(mod, "_rk_checkify_message", _JAX_CHECKIFY_BASE)
    carrying = _jax_runtime_checks() === :checkify
    in_band = _jax_runtime_checks() === :nan
    if carrying
        _jax_module_helper!(mod, "_rk_checkify_needed", _JAX_CHECKIFY_NEEDED)
        if !isempty(rejecting)
            _jax_module_helper!(mod, "_rk_first_failure", _JAX_FIRST_FAILURE)
            _jax_module_helper!(mod, "_rk_first_failure_rejects", _JAX_FIRST_REJECTS)
        end
        _jax_module_helper!(mod, "_rk_carrying", isempty(rejecting) ? _JAX_CARRYING :
            _JAX_CARRYING * "\n\n" * _JAX_CARRYING_REJECTING)
    else
        _jax_module_helper!(mod, "_rk_rejecting", _JAX_CHECKIFIED)
    end
    if in_band
        _jax_module_helper!(mod, "_rk_first_failure", _JAX_FIRST_FAILURE)
        _jax_module_helper!(mod, "_rk_in_band", _JAX_IN_BAND)
    end
    lines, target = e.lines, e.target
    body = String[]
    if isempty(target)
        # The function's own text becomes the private function computing its
        # value, without the docstring the module function keeps.
        name = match(r"^def ([A-Za-z_][A-Za-z0-9_]*)\(", lines[1])[1]
        target = _jax_private_identifier(mod.used, name)
        body = [join(["def " * target * chopprefix(lines[1], "def " * name); lines[3:end]], "\n"), "", ""]
    end
    via = e.fname in rejecting ?
        (carrying ? "_rk_carrying_rejecting" : in_band ? "_rk_in_band" : "_rk_rejecting") :
        (carrying ? "_rk_carrying" : "_rk_raising")
    called = [target; e.args]
    _jax_counts_solves(mod) && (pushfirst!(called, via); via = "_rk_counting_chains")
    join([body; lines[1:2]; "    return " * via * "(" * join(called, ", ") * ")"], "\n")
end

function _jax_nested_results!(mod, plan, types; functions = plan.graph)
    g = plan.graph
    inputs = Set{ValueId}(canon_id(g, v.id) for (v, T) in _zip(plan.have, types) if _jax_nested_rows(T))
    isempty(inputs) && return
    deps = _plate_dependencies(plan, inputs).values
    for v in plan.want
        id = canon_id(g, v.id)
        isempty(get(deps, id, ())) || (mod.helper_names[(:nested_result, functions, id)] = true)
    end
end

function _jax_functions!(mod, bodies, functions, plans, types;
                         names = nothing, keyword_from = nothing,
                         function_docs = NamedTuple(), rejecting = ())
    public_names = Dict(fname => _jax_identifier(mod.used, fname) for (fname, _) in plans)
    blocks = Union{String,_JaxEntry}[]
    groups = Vector{eltype(plans)}[]
    for entry in plans
        fname, (p, w) = entry
        _has_plate_cells(p) && (entry = fname => (_cell_row_plan(_jax_error, p, _jax_have_types(p, types)), w))
        index = findfirst(group -> all(_jax_compatible_plans(entry.second[1], e.second[1])
                                       for e in group), groups)
        index === nothing ? push!(groups, [entry]) : push!(groups[index], entry)
    end
    emitted = Dict{Symbol,JAXFunction}()
    for group in groups
        if length(group) == 1 && isempty(mod.regions)
            fname, (p, w) = only(group)
            lines, f = _jax_function!(mod, fname, p, types, w; names, keyword_from,
                name_override = public_names[fname],
                                      doc = get(function_docs, fname, nothing))
            shown = keyword_from === nothing ? f.inputs : f.inputs[1:keyword_from]
            args = String[first(io) for io in shown]
            keyword_from === nothing || push!(args, "**prepared")
            push!(blocks, _JaxEntry(fname, lines, "", args))
            emitted[fname::Symbol] = f
            continue
        end
        first_plan = first(group).second[1]
        g = first_plan.graph
        producer = merge((p.producer for (_, (p, _)) in group)...)
        selected = unique(Int[r.id for (_, (p, _)) in group for r in p.recipes])
        recipes = Dict(r.id => r for (_, (p, _)) in group for r in p.recipes)
        # A prepared cell prefix can replace inputs on the emitted recipe
        # without changing the original graph or its recipe id.
        order = _topo(g, selected, Set{ValueId}(canon_id(g, v.id) for v in first_plan.have); recipes)
        order === nothing && error("compatible JAX plans have no joint execution order")
        all_wants = _unique!(v -> canon_id(g, v.id), Value[v for (_, (q, _)) in group for v in q.want])
        # In the graph's order, which is the order of each entry's own checks.
        checks = sort!(unique(InputCheck[c for (_, (q, _)) in group for c in q.checks]);
                       by = c -> something(findfirst(==(c), g.checks), typemax(Int)), alg = MergeSort)
        p = Plan(g, first_plan.have, all_wants, Recipe[recipes[r] for r in order],
                 producer, 0.0, Recipe[], checks)
        # Its gathered row sums are one operation each, as `_jax_plan!`'s are;
        # the entries keep their checks. A fused recipe keeps its reader's id,
        # so the entries' selections still name it.
        fused = _gathered_sum_plan(p)
        fused === p || (p = Plan(g, p.have, p.want, fused.recipes, fused.producer, 0.0, Recipe[], checks))
        labels = _vector(first, Symbol, group)
        selections = Dict(fname => Set(r.id for r in q.recipes) for (fname, (q, _)) in group)
        demand = Dict(r.id => [fname for fname in labels if r.id in selections[fname]]
                      for r in p.recipes)
        check_demand = Dict(c => Symbol[fname::Symbol for (fname, (q, _)) in group if c in q.checks] for c in checks)
        available = Dict(canon_id(g, v.id) => labels for v in p.have)
        outputs = Dict{Symbol,Vector{_PyVal}}()
        selector = "_entry"
        input_names = names === nothing ? String.(getfield.(p.have, :name)) : names
        while selector in input_names
            selector *= "_"
        end
        emit = function(ctx)
            _jax_demanded_recipes!(ctx, p, demand, labels, selector, available; check_demand)
            for (fname, (q, w)) in group
                _jax_emit!(ctx, "if " * selector * " == " * repr(String(fname)) * ":")
                ctx.scope.indent += 1
                wants = _vector(v -> _jax_returned(ctx, _jax_lookup(ctx, g, v); arrays = true), _PyVal, q.want)
                outputs[fname::Symbol] = wants
                _jax_emit!(ctx, "return " * _jax_result_code(ctx, w, wants, q; public_arrays = true))
                ctx.scope.indent -= 1
            end
            nothing, _vector(v -> _jax_lookup(ctx, g, v), _PyVal, p.want)
        end
        lines, shared = _jax_function!(mod, :_model, p, types, first(group).second[2];
            names, keyword_from, emit, selector,
            doc = "Shared model computation. The generated entry wrappers select a static output.")
        push!(blocks, join(lines, "\n"))
        shown = keyword_from === nothing ? shared.inputs : shared.inputs[1:keyword_from]
        signature = String[pn * ": " * _jax_annotation(T) for (pn, T) in shown]
        args = String[first(io) for io in shown]
        if keyword_from !== nothing
            push!(signature, "**prepared: ArrayLike")
            push!(args, "**prepared")
        end
        for (fname, (q, w)) in group
            wants = outputs[fname::Symbol]
            name = public_names[fname]
            wrapper = ["def " * name * "(" * join(signature, ", ") * ") -> " *
                       _jax_return_annotation(w, wants) * ":",
                _jax_docstring(something(get(function_docs, fname, nothing), _jax_default_doc(w)), "    ")]
            push!(blocks, _JaxEntry(fname, wrapper, shared.name, [repr(String(fname)); args]))
            emitted[fname::Symbol] = JAXFunction(name, copy(shared.inputs),
                Pair{String,Any}[_named_type(String(v.name), x.T) for (v, x) in _zip(q.want, wants)])
        end
    end
    for b in blocks
        push!(bodies, b isa String ? b : _jax_entry_text(mod, b, rejecting))
    end
    if _jax_runtime_checks() === :nan
        _jax_checkified(mod) || _jax_module_helper!(mod, "_rk_checked_gradient", _JAX_UNCHECKED_GRADIENT)
        push!(bodies, "_RK_DENSITIES = (" * join([public_names[n] for n in rejecting], ", ") * ",)")
    end
    append!(functions, (emitted[fname::Symbol] for (fname, _) in plans))
end

# A float32 module casts its float inputs, so a caller's float64 NumPy arrays
# and scalars, strongly typed in JAX, do not turn its arithmetic float64.
function _jax_input_dtype(@nospecialize(T))
    E = T
    while E isa Type && E <: AbstractArray
        E = eltype(E)
    end
    E === Char && return ", dtype=jnp.uint32"
    _jax_float_type() === Float64 && return ""
    E isa Type && E <: AbstractFloat ? ", dtype=" * _jax_dtype(E) : ""
end
# A tuple or named-tuple input is a Python tuple in field order once its names
# are read (`_jax_named_entry!`), and a field read indexes it
# (`_jax_record_field`). The input rebuilt with each leaf
# converted as a top-level input of its type is, at any depth: a numeric array,
# since a caller's NumPy array cannot be indexed by a traced index, and in a
# `float_type = Float32` module a float, cast as a float input is. Other
# scalars, ragged fields and arrays of tuples keep the value the caller passed.
# `nothing` when the record has no such leaf.
function _jax_record_entry(code::AbstractString, @nospecialize(T))
    _jax_is_array(T) && return eltype(T) <: Union{Number,Char} ?
        "jnp.asarray(" * code * _jax_input_dtype(T) * ")" : nothing
    T isa Type && T <: AbstractFloat && return isempty(_jax_input_dtype(T)) ? nothing :
        "jnp.asarray(" * code * _jax_input_dtype(T) * ")"
    _jax_is_tuple(T) || return nothing
    reads = String[code * "[" * string(k - 1) * "]" for k in 1:(fieldcount(T)::Int)]
    fields = _vector(((r, F),) -> _jax_record_entry(r, F), Union{Nothing,String}, _zip(reads, fieldtypes(T)))
    all(isnothing, fields) && return nothing
    "(" * join((something(f, r) for (f, r) in _zip(fields, reads)), ", ") *
        (length(fields) == 1 ? ",)" : ")")
end
# A caller gives a named tuple as a dict by field name or as its values in field
# order, at any depth: `_rk_fields`, with which `prepare_data` reads one too,
# returns the tuple. `code` with the named tuples `depth` levels below it read
# so, or `nothing` when there is none. The levels are read outermost first, each
# rebinding the input, so a level's reads index the tuples of the ones above.
function _jax_named_entry!(mod, code::AbstractString, @nospecialize(T), depth::Int)
    _jax_is_tuple(T) || return nothing
    depth == 0 && return T <: NamedTuple ? _jax_named_fields!(mod, code, T) : nothing
    reads = String[code * "[" * string(k - 1) * "]" for k in 1:(fieldcount(T)::Int)]
    fields = _vector(((r, F),) -> _jax_named_entry!(mod, r, F, depth - 1), Union{Nothing,String}, _zip(reads, fieldtypes(T)))
    _all_of(isnothing, fields) && return nothing
    "(" * join((something(f, r) for (f, r) in _zip(fields, reads)), ", ") * (length(fields) == 1 ? ",)" : ")")
end
# The level of the deepest named tuple in `T`, or -1.
_jax_named_depth(@nospecialize(T)) = _jax_is_tuple(T) ?
    maximum(d -> d < 0 ? d : d + 1, map(_jax_named_depth, fieldtypes(T));
            init = T <: NamedTuple ? 0 : -1) : -1
# `code`, a named tuple of type `T` as its caller gives it, as the tuple of its
# fields.
function _jax_named_fields!(mod, code::AbstractString, @nospecialize(T))
    helper = _jax_module_helper!(mod, "_rk_fields", _JAX_FIELDS)
    helper * "(" * code * ", " * _jax_field_names_code(T) * ")"
end
# The Python tuple of a named tuple's field names.
function _jax_field_names_code(@nospecialize(T))
    # Julia escapes `$` in a string, Python does not.
    names = [replace(repr(String(n)), "\\\$" => "\$") for n in fieldnames(T)]
    "(" * join(names, ", ") * (length(names) == 1 ? ",)" : ")")
end
# The dtype a column of an input vector of tuples is cast to, or `None`.
_jax_column_dtype(@nospecialize(F)) = (d = _jax_input_dtype(F); isempty(d) ? "None" : chopprefix(d, ", dtype="))

const _JAX_COLUMNS = """
def _rk_columns(value, dtypes, convert=jnp.asarray):
    # A vector of tuples as the functions read it: the tuple of its columns,
    # as `prepare_data` returns it, each a JAX array, which a cell can index by
    # its traced index (a NumPy array cannot be).
    if not (isinstance(value, tuple) and len(value) == len(dtypes)) or \\
            any(isinstance(c, (tuple, list)) for c in value):
        raise TypeError("a vector of %d-tuples is passed as the tuple of its columns, "
                        "as prepare_data returns it" % len(dtypes))
    return tuple(convert(c, dtype=d) for c, d in zip(value, dtypes))
"""

const _JAX_NESTED_COLUMNS = """
def _rk_nested_columns(value, dtypes):
    # A vector of records that hold records as the functions read it: the tuple of its
    # fields, each one JAX array, or such a tuple where the field is a record.
    nested = isinstance(dtypes, tuple)
    if nested != isinstance(value, tuple) or nested and len(value) != len(dtypes) or isinstance(value, list):
        raise TypeError("a vector of records is passed as prepare_data returns it, "
                        "the tuple of its fields, each one array or such a tuple")
    if nested:
        return tuple(_rk_nested_columns(c, d) for c, d in zip(value, dtypes))
    return jnp.asarray(value, dtype=dtypes)
"""

# A value's dtype and rank, as module metadata describes an input.
_jax_dtype_name(::Type{<:AbstractArray{T}}) where {T} = _jax_dtype_name(T)
_jax_dtype_name(::Type{<:AbstractArray{<:AbstractArray{T}}}) where {T} = _jax_dtype_name(T)
_jax_dtype_name(::Type{Bool}) = "bool"
_jax_dtype_name(::Type{Char}) = "uint32"
const _JAX_INTEGER_DTYPES = Dict(T => lowercase(string(T)) for T in
    (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64))
_jax_dtype_name(T::Type{<:Integer}) = get(_JAX_INTEGER_DTYPES, T, "int64")
# Whether a prepared integer scalar can be traced: its dtype must survive in
# the module. Without x64 (a `float_type = Float32` module) JAX narrows a
# 64-bit value to 32 bits silently (2^33 + 5 becomes 5), so a 64-bit integer
# stays a `StaticInt` there: one int32 cannot hold raises `OverflowError`.
_jax_traceable_integer(@nospecialize(T)) = T === Bool ||
    T isa Type && haskey(_JAX_INTEGER_DTYPES, T) && (sizeof(T) < 8 || _jax_float_type() === Float64)
_jax_dtype_name(::Type{Float32}) = "float32"
_jax_dtype_name(::Type{ComplexF32}) = "complex64"
_jax_dtype_name(::Type{ComplexF64}) = _jax_float_name() == "float32" ? "complex64" : "complex128"
# Every other float is the module's float type (`jax_source`'s `float_type`).
_jax_dtype_name(::Type{<:AbstractFloat}) = _jax_float_name()
# Non-numeric values (level labels) cross as Python objects.
_jax_dtype_name(@nospecialize(T)) = "object"
_jax_meta_rank(@nospecialize(T)) = _stored_array(T) ? ndims(T) : 0
# `name => metadata` of each input. Without inputs the constant is `[]`, not `{}`.
_jax_inputs_metadata(names, types) = isempty(names) ? Any[] :
    Pair{String,Any}[_named_type(n, _jax_input_metadata(T)) for (n, T) in _zip(names, types)]
function _jax_input_metadata(@nospecialize(T))
    meta = (dtype = _record_array(T) ? "object" : _jax_dtype_name(T), ndim = _jax_meta_rank(T), ragged = _jax_ragged(T))
    _jax_nested_rows(T) ? merge(meta, (; ragged_depth = 2)) : meta
end

# One function `fname` over plan `p`, returning WANT `w` in its shape.
function _jax_function!(mod::_JaxModule, fname, p::Plan, types, w; reserve::Bool = true,
                        host::Bool = false, names = nothing, doc = nothing,
                        keyword_from::Union{Nothing,Int} = nothing,
                        emit = nothing, selector::Union{Nothing,String} = nothing,
                        name_override::Union{Nothing,AbstractString} = nothing,
                        active::Bool = false, traced_branches::Int = 0)
    argtypes = _jax_have_types(p, types)
    name = name_override === nothing ?
        (reserve ? _jax_identifier(mod.used, fname) : String(fname)) : name_override
    scope = _JaxScope()
    selector === nothing || push!(scope.used, selector)
    ctx = _JaxContext(mod, scope, nothing, Main, Dict{Symbol,_PyVal}(), nothing)
    host && (ctx.host = _HostState())
    ctx.traced_branches = traced_branches
    guard = active ? _jax_identifier(scope.used, :active) : nothing
    params = String[]
    inputs = Pair{String,Any}[]
    # Each input's Python local, beside its key in `inputs`. A prepared input
    # (after the first `keyword_from`) is read from `**prepared` by its key
    # (`_jax_key_name`) into a local, respelled when Python reserves the key.
    input_locals = String[]
    for (k, (v, T)) in enumerate(_zip(p.have, argtypes))
        keyed = names !== nothing && keyword_from !== nothing && k > keyword_from
        key = names === nothing ? _jax_identifier(scope.used, v.name) :
            keyed ? names[k] : (push!(scope.used, names[k]); names[k])
        param = keyed ? _jax_param_name(scope.used, key; stable = false) : key
        push!(params, param); push!(inputs, _named_type(key, T)); push!(input_locals, param)
        # A host input is a known value. A prepared integer scalar used only
        # in arithmetic is traced, as any other number of the data; one that a
        # use needs while tracing (a shape, a range, a branch) is a `StaticInt`
        # (`prepare_data`), an `int` under `jax.jit` too, so it is known while
        # tracing (`_jax_static_scalar!`). Positional inputs remain dynamic
        # even when this entry also receives prepared data.
        scalar = !host && keyed && _jax_traceable_integer(T) && !(key in mod.static_scalars)
        scalar && push!(mod.dynamic_scalars, key)
        fixed = !host && !keyed && v.name in _jax_static_inputs()
        static = host || fixed || keyed && T isa Type && T <: Integer && !scalar
        cells = keyed ? get(mod.helper_names, (:matrix_cells, key), nothing) : nothing
        _jax_with_function_guard(scope, guard) do
            for declaration in _authored_boundary_declarations(p.graph, v)
                _jax_authored_argument(ctx, declaration.type,
                    _PyVal(param, T, static, "", "", 0, cells); boundary = true)
            end
        end
        if host
            # Host inputs are NumPy arrays; a ragged input is a list of them.
            scope.values[canon_id(p.graph, v.id)] = _PyVal(param, T, true)
            if _jax_nested_rows(T)
                _jax_emit!(ctx, param * " = " * _host_input!(ctx, param, T))
            elseif _jax_ragged(T)
                _jax_emit!(ctx, param * " = [np.asarray(a) for a in " * param * "]")
            elseif _jax_is_array(T) && eltype(T) <: Number
                _jax_emit!(ctx, param * " = np.asarray(" * param * ")")
            end
            continue
        end
        fixed && _jax_emit!(ctx, param * " = " * _jax_helper!(ctx, "_rk_static_input", _jax_static_input()) *
            "(" * param * ", \"" * String(v.name) * "\")")
        extent = flat = ""
        record_lengths = names !== nothing && _jax_record_lengths(T)
        if record_lengths
            # A prepared vector of records whose vector fields are padded
            # (`prepare_data`'s `_rk_record_columns_np`): the tuple of those
            # fields' lengths.
            extent_key = key * "_lengths"
            extent = keyed ? _jax_param_name(scope.used, extent_key; stable = false) :
                (push!(scope.used, extent_key); extent_key)
            push!(params, extent); push!(inputs, _named_type(extent_key, Tuple))
            push!(input_locals, extent)
        elseif _jax_ragged(T)
            extent_key = names === nothing ? "" : key * "_lengths"
            extent = names === nothing ? _jax_identifier(scope.used, Symbol(v.name, :_lengths)) :
                keyed ? _jax_param_name(scope.used, extent_key; stable = false) :
                (push!(scope.used, extent_key); extent_key)
            length_type = _jax_nested_rows(T) ? Tuple{Vector{Int},Matrix{Int}} :
                          cells !== nothing ? Matrix{Int} : Vector{Int}
            push!(params, extent)
            push!(inputs, _named_type(names === nothing ? extent : extent_key, length_type))
            push!(input_locals, extent)
            if mod.layout === :chains && !_jax_nested_rows(T)
                _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
                scope.flat_positions[extent] = _JaxFlatRows("_rk_flat_count(" * param * ")", 0)
                keyed && (scope.prepared_keys[extent] = extent_key)
            elseif names !== nothing && !_jax_nested_rows(T)
                # A prepared ragged input's flat positions; their count, the
                # total length, is the static length of its flattening.
                flat_key = key * "_flat"
                flat = keyed ? _jax_param_name(scope.used, flat_key; stable = false) :
                    (push!(scope.used, flat_key); flat_key)
                push!(params, flat); push!(inputs, _named_type(flat_key, Vector{Int})); push!(input_locals, flat)
                scope.flat_positions[extent] = _JaxFlatRows(flat * ".shape[0]", 0, flat, param * ".shape[1]")
                if keyed && mod.layout === :padded && T <: AbstractVector{<:AbstractVector{<:Number}}
                    mod.helper_names[(:ragged_port, scope, param)] = key
                    _jax_shadow_input!(ctx, scope, param, key, 2)
                    _jax_shadow_input!(ctx, scope, extent, extent_key, 1)
                end
                keyed && (scope.prepared_keys[extent] = extent_key)
                keyed && mod.layout === :padded && cells !== nothing && eltype(eltype(T)) <: AbstractFloat &&
                    (mod.helper_names[(:matrix_port, scope, param)] = key)
            end
        end
        # A prepared integer array: ranges over its entries have static
        # bounds that `prepare_data` computes (`_jax_trip_bound`).
        prepared = keyword_from !== nothing && k > keyword_from &&
            _stored_array(T) && _jax_integer_data(T)
        keyed && _stored_array(T) && T <: AbstractVector{<:Real} && (scope.prepared_keys[param] = key)
        keyed && _stored_array(T) && T <: AbstractVector{<:Real} && _jax_shadow_input!(ctx, scope, param, key, 1)
        # Its origin names the array by its key in the prepared data, which
        # `prepare_data` reads to compute the bound.
        fields = record_lengths ? foldl((m, (j, F)) -> F <: AbstractVector ? m | 1 << (j - 1) : m,
                                        enumerate(fieldtypes(eltype(T))); init = 0) : 0
        # A prepared record's integer leaves are prepared integers too, each
        # classified by its own uses (`_JaxPreparedRecord`).
        origin = cells !== nothing ? cells :
            prepared ? _JaxOrigin(key, nothing, "0") : scalar ? _JaxPreparedScalar([key]) :
            !host && keyed && _jax_is_tuple(T) && _jax_integer_leaves(T) ?
            _JaxPreparedRecord(key, "", mod.static_scalars, mod.dynamic_scalars) :
            _jax_nested_records(T) ? _jax_element_layout(eltype(T)) :
            !host && keyed && _jax_listed_rows(T) ? _JaxListedRows() : nothing
        scope.values[canon_id(p.graph, v.id)] = _PyVal(param, T, static, extent, "", fields, origin)
        # Callers may pass NumPy arrays; JAX indexes only its own arrays by a
        # traced index.
        if _jax_is_array(T) && (eltype(T) <: Union{Number,Char} || _jax_ragged(T))
            dtype = _jax_nested_rows(T) ? ", dtype=" * _jax_dtype(_jax_nested_eltype(T)) :
                                         _jax_input_dtype(T)
            convert = mod.layout === :chains && _jax_ragged(T) && !_jax_nested_rows(T) ?
                      "_rk_device_rows" : "jnp.asarray"
            _jax_emit!(ctx, param * " = " * convert * "(" * param * dtype * ")")
            if !isempty(extent)
                convert = _jax_nested_rows(T) ? "tuple(jnp.asarray(n) for n in " * extent * ")" :
                                                "jnp.asarray(" * extent * ")"
                _jax_emit!(ctx, extent * " = " * convert)
            end
            !isempty(flat) &&
                _jax_emit!(ctx, flat * " = jnp.asarray(" * flat * ")")
        elseif _jax_columns(T)
            # A vector of tuples or of named numbers crosses as the tuple of its
            # columns (`_jax_columns`, `prepare_data`'s `_rk_columns_np`); a
            # cell indexes each column by its traced index, so each column is
            # converted as an array is.
            helper = _jax_helper!(ctx, "_rk_columns", _JAX_COLUMNS)
            dtypes = join((_jax_column_dtype(F) * ", " for F in _jax_column_types(eltype(T))))
            convert = record_lengths && mod.layout === :chains ? ", _rk_device_rows" : ""
            _jax_emit!(ctx, param * " = " * helper * "(" * param * ", (" * dtypes * ")" * convert * ")")
            record_lengths && _jax_emit!(ctx, extent * " = tuple(None if n is None else " *
                                              "jnp.asarray(n) for n in " * extent * ")")
        elseif _jax_nested_records(T)
            helper = _jax_helper!(ctx, "_rk_nested_columns", _JAX_NESTED_COLUMNS)
            _jax_emit!(ctx, param * " = " * helper * "(" * param * ", " *
                            _jax_nested_dtypes(_jax_column_dtype, eltype(T)) * ")")
        elseif _jax_is_tuple(T)
            # A tuple or named-tuple input: its named tuples may be given by
            # field name (prepared data are the tuples `prepare_data` returned),
            # and its array fields, nested records' included, are converted as a
            # top-level input is.
            for depth in 0:(keyed ? -1 : _jax_named_depth(T))
                record = _jax_named_entry!(mod, param, T, depth)
                record === nothing || _jax_emit!(ctx, param * " = " * record)
            end
            record = _jax_record_entry(param, T)
            record === nothing || _jax_emit!(ctx, param * " = " * record)
        elseif T isa Type && T <: AbstractFloat && !isempty(_jax_input_dtype(T))
            _jax_emit!(ctx, param * " = jnp.asarray(" * param * _jax_input_dtype(T) * ")")
        end
    end
    active && push!(params, guard)
    returned, wants = _jax_with_function_guard(scope, guard) do
        if emit === nothing
            _jax_plan!(ctx, p)
            values = _vector(v -> _jax_returned(ctx, _jax_lookup(ctx, p.graph, v); arrays = reserve && !host),
                             _PyVal, p.want)
            _jax_result_code(ctx, w, values, p; public_arrays = reserve && !host), values
        else
            emit(ctx)
        end
    end
    # A module function is annotated and documented; a helper is not. With
    # `keyword_from`, the inputs after the first `keyword_from` are the
    # prepared data, taken as `**prepared` (user GO `08jy2dh`): the signature
    # names only what the caller supplies, and the body reads its inputs.
    if reserve
        shown = keyword_from === nothing ? inputs : inputs[1:keyword_from]
        signature = [pn * ": " * (k <= length(p.have) && length(shown) == length(p.have) &&
                         p.have[k].name in _jax_static_inputs() ? "int" : _jax_annotation(T))
                     for (k, (pn, T)) in enumerate(shown)]
        selector === nothing || pushfirst!(signature, selector * ": str")
        keyword_from === nothing || push!(signature, "**prepared: ArrayLike")
        annotation = selector === nothing ? _jax_return_annotation(w, wants) : "Any"
        lines = String["def " * name * "(" * join(signature, ", ") * ") -> " * annotation * ":"]
        push!(lines, _jax_docstring(something(doc, _jax_default_doc(w)), "    "))
        if keyword_from !== nothing
            # The static bounds of prepared arrays the body reads (ranges over
            # their entries), which `prepare_data` returns with the data.
            body = join(scope.lines, "\n")
            schedules = Set{String}()
            optional_schedules = Set{String}()
            for (bn, kind, _) in _jax_prepared_bounds(mod)
                occursin(Regex("\\b" * bn * "\\b"), body) || continue
                push!(inputs, _named_type(bn, _jax_prepared_aux_type(kind))); push!(input_locals, bn)
                kind in (:row_layout, :row_positions, :map_rows, :padded_map_rows, :scan_rows, :subject_scan, :record_rows, :requested_rows, :partition_rows, :mask_positions, :rest_positions, :matrix_table) && push!(schedules, bn)
                kind in (:record_rows, :requested_rows) && push!(optional_schedules, bn)
            end
            for ((pn, _), local_name) in _zip(inputs[keyword_from+1:end], input_locals[keyword_from+1:end])
                value = "prepared[\"" * pn * "\"]"
                pn in optional_schedules && (value = "prepared.get(\"" * pn * "\")")
                # Closed-over host arrays have to support traced indexing as
                # well. StaticInt has no pytree leaves, so sizes stay static.
                pn in schedules && (value = "jax.tree.map(jnp.asarray, " * value * ")")
                push!(lines, "    " * local_name * " = " * value)
            end
            # The plates' layout (`prepare_plate_layout`), absent from `prepare_data`'s
            # own result: every plate then runs as one batch.
            occursin(r"\b_rk_plate_layout\b", body) &&
                push!(lines, "    _rk_plate_layout = prepared.get(\"_rk_plate_layout\", {})")
        end
    else
        lines = String["def " * name * "(" * join(params, ", ") * "):"]
    end
    append!(lines, scope.lines)
    returned === nothing || push!(lines, "    return " * returned)
    lines, JAXFunction(name, inputs,
                       Pair{String,Any}[_named_type(String(v.name), x.T) for (v, x) in _zip(p.want, wants)])
end

function _jax_result_code(ctx, w, wants, plan; public_arrays)
    w isa NamedTuple && return _jax_nested_dict(w, Iterators.Stateful(wants))
    if public_arrays
        wants = map(wants, plan.want) do v, output
            # A bare WANT carries no lengths. This includes a dynamic
            # window or logical selection even without any ragged inputs.
            _stored_array(v.T) && v.T <: AbstractArray{<:Number} && !isempty(v.extent) || return v
            padded = _jax_padded_axes(v)
            padded == 0 && _jax_error("a padded output without known axes; ",
                "request a named result to retain its lengths", _jax_where(ctx))
            axes = [string(i-1) for i in 1:ndims(v.T) if !iszero(padded & (1 << (i-1)))]
            key = (:nested_result, plan.graph, canon_id(plan.graph, output.id))
            selection = haskey(ctx.mod.helper_names, key) ? get(ctx.scope.selected_lengths, v.extent, ()) : ()
            check = _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
            helper = _jax_helper!(ctx, "_rk_result_array", """
def _rk_result_array(values, length, axes, lengths=None, index=None, count=None):
    if isinstance(length, jax.core.Tracer):
        valid = jnp.all(jnp.asarray([length == values.shape[d] for d in axes]))
        if isinstance(index, jax.core.Tracer):
            # Ignore inactive row slots when checking all selectable lengths.
            full = lengths == values.shape[axes[0]]
            if count is not None:
                full = full | (jnp.arange(lengths.shape[0]) >= count)
            valid = jnp.all(full)
        $check(valid,
               "The requested array has a data-dependent output size under JIT. "
               "Request a named result to return its storage and logical length.")
        return values
    return values[tuple(slice(int(length)) if d in axes else slice(None) for d in range(values.ndim))]
""")
            dims = "(" * join(axes, ", ") * ",)"
            _PyVal(helper * "(" * join((v.code, v.extent, dims, selection...), ", ") * ")", v.T)
        end
    end
    w isa Symbol ? only(wants).code : _jax_tuple_code(wants)
end

# Python annotations of a module function's parameters and result: numbers
# and arrays are JAX's `ArrayLike` (NumPy arrays and Python numbers too), a
# function's result is a `jax.Array`, or the `dict`/`tuple` it returns.
_jax_annotation(@nospecialize(T)) = T isa Type &&
    (T <: Number || _stored_array(T) && (eltype(T) <: Number || _jax_ragged(T))) ?
    "ArrayLike" : "Any"
_jax_annotation(::Type{Tuple{Vector{Int},Matrix{Int}}}) = "tuple[ArrayLike, ArrayLike]"
function _jax_return_annotation(w, wants)
    w isa NamedTuple && return "dict"
    w isa Symbol || return "tuple"
    _jax_packed_storage(only(wants)) && return "tuple"
    T = only(wants).T
    T isa Type && T <: NamedTuple ? "dict" : T isa Type && T <: Tuple ? "tuple" :
        _record_struct(T) ? "tuple" :
        T isa Type && (T <: Number || T <: AbstractArray) ? "jax.Array" : "Any"
end
_jax_default_doc(w::Symbol) = "Compute `" * string(w) * "` from the inputs."
_jax_default_doc(w::Tuple) = "Compute " * join(("`" * string(x) * "`" for x in w), ", ") *
    " from the inputs, as a tuple."
_jax_default_doc(w::NamedTuple) = "Compute a dict of " *
    join(("`" * string(k) * "`" for k in keys(w)), ", ") * " from the inputs."
# A Python docstring at `indent`, its text kept as written. Backslashes are
# escaped (an authored `\theta` is no tab, `\sigma` no invalid escape), and so
# is a quote that could close the string: one followed by another quote, or
# the text's last character.
function _jax_docstring(text::AbstractString, indent::AbstractString)
    body = replace(replace(rstrip(text), "\\" => "\\\\"), r"\"(?=\"|\z)" => "\\\"")
    replace(indent * "\"\"\"" * replace(body, "\n" => "\n" * indent) *
            (occursin('\n', body) ? "\n" * indent : "") * "\"\"\"", r"\n[ ]+\n" => "\n\n")
end

# A (nested) `NamedTuple` WANT as `dict`s of the values `wants` yields in order.
# A padded (ragged) value comes with its lengths, under `<key>_lengths`.
function _jax_nested_dict(w::NamedTuple, wants)
    entries = String[]
    for (k, v) in pairs(w)
        if v isa NamedTuple
            push!(entries, "\"" * string(k) * "\": " * _jax_nested_dict(v, wants))
            continue
        end
        x = popfirst!(wants)
        push!(entries, "\"" * string(k) * "\": " * x.code)
        isempty(x.extent) || push!(entries, "\"" * string(k) * "_lengths\": " * x.extent)
    end
    "{" * join(entries, ", ") * "}"
end

_jax_packed_storage(v::_PyVal) = _jax_packed_matrix(v) ||
    v.origin isa _JaxMatrixCells && v.origin.packed

# The same pair occupies one result slot even inside a tuple or dictionary.
# Retain the Julia type for JAXFunction.outputs, but consume the extent here:
# it is neither a separate _lengths key nor a length to trim a bare result by.
function _jax_packed_output(ctx, v)
    _jax_group_rows(v) && _jax_error("a packed matrix collection with a padded member count ",
        "needs an additional length to distinguish inactive members", _jax_where(ctx))
    values = v.code
    if ctx.mod.layout === :chains
        # A prepared matrix list may still be contiguous, and one selected
        # matrix may be a lazy row. Plate results are already arrays.
        _jax_helper!(ctx, "_RKChainRows", _JAX_CHAIN_ROWS)
        helper = _jax_helper!(ctx, "_rk_matrix_values", """
def _rk_matrix_values(x):
    if isinstance(x, _RKChainRows):
        return jax.vmap(lambda i: _rk_vcat_tail(x[i]))(jnp.arange(x.shape[0]))
    return _rk_vcat_tail(x)
""")
        values = helper * "(" * values * ")"
    end
    code = "(jnp.asarray(" * values * _jax_input_dtype(v.T) * "), jnp.asarray(" * v.extent * "))"
    _jax_with_origin(_PyVal(code, v.T), v.origin)
end

# Public numerical results are arrays, including constants and nested leaves.
# Helpers and host preparation keep static scalars usable as shapes and bounds.
# A returned named tuple is a `dict` keyed by its field names.
function _jax_returned(ctx::_JaxContext, v::_PyVal; arrays::Bool = false)
    v.T === Union{} && return v # an unconditional diagnostic has no returned fields
    arrays && (v = _jax_stacked_storage(ctx, v, "returning it as an output"))
    arrays && _jax_packed_storage(v) && return _jax_packed_output(ctx, v)
    # Keep the one-axis representation inside the program, but export
    # Julia's one-row matrix even when the row is empty.
    arrays && _jax_adjoint_vector(v.T) && (v = _jax_row_matrix(v))
    if ctx.host === nothing && _jax_eltype(v.T) === Char
        return _PyVal("jnp.asarray(" * v.code * ", dtype=jnp.uint32)", v.T, false,
                      v.extent, v.limit, v.padded, v.origin, v.field_extents)
    end
    arrays && _jax_qr_object(v) && _jax_error("an implicit QR factor as a public output; ",
        "return `F.R` or `Matrix(F.Q)`", _jax_where(ctx))
    arrays && _jax_optional_payload(v.T) !== nothing &&
        _jax_error("an optional numerical module output needs a fixed JAX result structure; ",
                   "consume it with `something` or `isnothing` inside the program", _jax_where(ctx))
    arrays && _jax_slots(v) && _jax_error("a reference-element buffer as a public JAX output; ",
        "consume its rows inside the program", _jax_where(ctx))
    _jax_translation_only(v) && _jax_error("returning a callable or reference as a module output ",
                                          "has no JAX translation", _jax_where(ctx))
    if arrays && v.T isa Type &&
            (v.T <: Number || _stored_array(v.T) && eltype(v.T) <: Number)
        code = v.T <: Union{Bool,Integer,AbstractFloat} ? _jax_cast_code(ctx, v, v.T) :
            "jnp.asarray(" * v.code * _jax_input_dtype(v.T) * ")"
        return _PyVal(code, v.T, false,
                      v.extent, v.limit, v.padded, v.origin, v.field_extents)
    elseif arrays && _jax_is_tuple(v.T)
        bound = _jax_bind!(ctx, :result, v)
        fields = _vector(_PyVal, 1:(fieldcount(v.T)::Int)) do i
            _jax_returned(ctx, _jax_tuple_element(ctx, bound, _PyVal(string(i), Int)); arrays = true)
        end
        code = v.T <: NamedTuple ?
            "{" * join((repr(string(n)) * ": " * x.code
                        for (n, x) in _zip(fieldnames(v.T), fields)), ", ") * "}" :
            _jax_tuple_code(fields)
        return _PyVal(code, v.T, false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
    end
    v.T isa Type && v.T <: NamedTuple && fieldcount(v.T) > 0 || return v
    bound = _jax_bind!(ctx, :result, v)
    names = fieldnames(v.T)
    _PyVal("{" * join(("\"" * string(n) * "\": " * _py_atom(bound.code) * "[" * string(i - 1) * "]"
                       for (i, n) in enumerate(names)), ", ") * "}", v.T)
end

# Module-level metadata as Python literals.
_jax_py_literal(x::Union{Bool,Integer,AbstractFloat,Nothing}) = _jax_scalar_meta(x)
_jax_scalar_meta(x::Bool) = x ? "True" : "False"
_jax_scalar_meta(x::Integer) = string(x)
_jax_scalar_meta(x::AbstractFloat) = _jax_scalar_text(x)
_jax_scalar_meta(::Nothing) = "None"
_jax_py_literal(x::Union{AbstractString,Symbol}) = repr(String(x))
# A vector of pairs is an ordered `dict`.
_jax_py_literal(x::AbstractVector{<:Pair}) =
    "{" * join((_jax_py_literal(k) * ": " * _jax_py_literal(v) for (k, v) in x), ", ") * "}"
_jax_py_literal(x::Union{AbstractVector,Tuple}) =
    (x isa Tuple ? "(" : "[") * join((_jax_py_literal(v) for v in x), ", ") *
    (x isa Tuple ? (length(x) == 1 ? ",)" : ")") : "]")
_jax_py_literal(x::NamedTuple) =
    "{" * join((repr(string(k)) * ": " * _jax_py_literal(v) for (k, v) in pairs(x)), ", ") * "}"
_jax_py_literal(x::AbstractDict) =
    "{" * join((_jax_py_literal(k) * ": " * _jax_py_literal(v) for (k, v) in x), ", ") * "}"
_jax_py_literal(x) = throw(ArgumentError("jax_source: no Python literal for a `$(typeof(x))` constant"))

_jax_have_types(p::Plan, types) =
    _translation_input_types(p, types, "jax_source"; concrete = _concrete_value_type)

Base.include_dependency(joinpath(@__DIR__, "jax_indexed.py"))
const _JAX_INDEXED = read(joinpath(@__DIR__, "jax_indexed.py"), String)
