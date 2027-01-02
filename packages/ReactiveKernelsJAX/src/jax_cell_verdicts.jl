# Checks a plate cell runs on prepared data alone, decided in `prepare_data`.
#
# A cell's bounds, dimension and domain checks (`_rk_check`) cost a device-to-
# host copy of their predicate on every call. When a check reads only
# prepared data (a row a prepared one-based index selects, a prepared index
# vector gathered at it, their lengths), `prepare_data` evaluates its
# predicate once over every cell, as `_rk_ragged_counts` proves row lengths,
# and returns a `StaticInt` verdict. The cell keeps the device check only
# when the verdict leaves it unproven, so invalid data still raise when the
# function runs, in program order, and datasets with different verdicts
# trace separately.
#
# The predicate reads each operand's *host shadow*: NumPy code over the
# prepared dict `P` that evaluates to the device value in every cell of the
# plate the scope maps (`_JaxShadow`). Prepared inputs, the arguments a
# padded plate maps or shares, and names bound to an expression of those
# (`_jax_shadow_alias!`) have one. A shadow evaluates exactly what the
# device evaluates: an index reads as JAX reads it (`_rk_host_take`), so a
# verdict that holds means the device check would hold in every cell.

# The host shadow of a device value: `code` over the prepared dict `P`. With
# `cells`, its leading axis runs over the cells of the plate whose scope
# registered it, and a cell's scalar is a `(C, 1)` array and its row a
# `(C, W)` array (padded as the device pads it); without, it is the value
# every cell shares, as the device stores it. `rank` is the rank a cell
# reads: a ragged table's padded storage counts as rank 2.
struct _JaxShadow
    code::String
    cells::Bool
    rank::Int
    _JaxShadow(code, cells, rank) =
        new(_field(String, code), _field(Bool, cells), _field(Int, rank))
end

const _JAX_HOST_SHADOW = """
def _rk_host_integer_arithmetic(operation, a, b):
    # Floating arithmetic is not an exact shadow: x*y-z can round to zero
    # in NumPy but become negative after device fusion. Keep its check.
    if np.asarray(a).dtype.kind not in "iu" or np.asarray(b).dtype.kind not in "iu":
        raise TypeError("floating arithmetic has no exact host shadow")
    value = operation(a, b)
    if np.asarray(value).dtype.kind not in "iu":
        raise TypeError("integer operands promoted to floating arithmetic")
    return value

def _rk_host_take(x, i, rows=False):
    # `x[i]` as JAX reads an array at traced indices: a negative index counts
    # from the end, and past either end reads the nearest entry. With `rows`,
    # `i` holds one index per plate cell, `(C, 1)`, and selects its row.
    x, i = np.asarray(x), np.asarray(i)
    if x.shape[0] == 0:
        raise IndexError("an index into an empty array")
    i = np.clip(np.where(i < 0, i + x.shape[0], i), 0, x.shape[0] - 1)
    return x[i[:, 0]] if rows else x[i]

def _rk_host_cells(x):
    # A mapped plate argument as its cells read it: one row per cell, so a
    # cell's scalar is `(C, 1)` and a cell's row is a row of the table.
    x = np.asarray(x)
    return x.reshape(x.shape[0], 1) if x.ndim == 1 else x

def _rk_host_broadcast_length(*lengths):
    n = np.asarray(lengths[0])
    for m in lengths[1:]:
        n = np.where(n == 1, m, n)
    return n

def _rk_host_fit(*lengths):
    # Where Julia broadcasts rows of these lengths: each is the common one or 1.
    n = _rk_host_broadcast_length(*lengths)
    return np.all(np.stack([(m == n) | (m == 1) for m in np.broadcast_arrays(*lengths)]), axis=0)

def _rk_host_live(values, lengths):
    # `values` with where their entries are live: positions below `lengths`
    # along the last axis, or all of them for a value without lengths.
    values = np.asarray(values)
    if lengths is None:
        return values, np.ones(values.shape, dtype=bool)
    live = np.arange(values.shape[-1]) < np.asarray(lengths)
    return np.broadcast_arrays(values, live)

def _rk_host_index_valid(index, lengths, bound, one):
    # Where the live entries of `index` are valid indices into `bound`
    # entries: one-based, or zero-based positions.
    index, live = _rk_host_live(index, lengths)
    index, live, bound = np.broadcast_arrays(index, live, np.asarray(bound))
    return np.where(live, (index >= one) & (index < bound + one), True)

def _rk_host_nonnegative(values, lengths):
    values, live = _rk_host_live(values, lengths)
    return np.where(live, np.logical_not(values < 0), True)
"""

const _JAX_CELL_VERDICT = """
def _rk_cell_verdict(test, prepared):
    # Whether a check a plate cell runs on prepared data alone holds for
    # these data: `test` reads its operands from `prepared` and returns where
    # it holds. 1 when it holds in every cell, so the cell runs without it;
    # 0 keeps the check, so invalid data still raise when the function runs,
    # in program order, not here.
    try:
        return StaticInt(int(bool(np.all(test(prepared)))))
    except (ValueError, IndexError, TypeError):
        return StaticInt(0)
"""

const _JAX_CELL_INDEX_BOUND = """
def _rk_cell_index_bound(rows, prepared):
    # The largest one-based index the live entries of a cell's prepared index
    # read hold (`rows(prepared)`: the indices, their row lengths and whether
    # they are one-based), 0 when there are none: the cell's check is proven
    # while tracing for an array at least that long. -1 when an index is
    # below one or cannot be read, so the cell keeps its check.
    try:
        index, lengths, one = rows(prepared)
        index, live = _rk_host_live(index, lengths)
        index = index[live] + (1 - one)
        if index.size == 0:
            return StaticInt(0)
        return StaticInt(int(index.max()) if index.min() >= 1 else -1)
    except (ValueError, IndexError, TypeError):
        return StaticInt(-1)
"""

# --- shadows ----------------------------------------------------------------

# Shadows exist where prepared inputs keep their prepared storage in the
# functions: the padded layout, on device. In `:groups` the row lengths alone have them:
# a layout selects cells and cuts their rows, and no length changes. What holds in every cell
# holds in those of a group.
_jax_shadows_apply(ctx) = ctx.host === nothing && ctx.mod.layout in (:padded, :groups)

function _jax_register_shadow!(ctx, scope, name::AbstractString, s::_JaxShadow)
    get!(() -> Dict{String,_JaxShadow}(), ctx.mod.helper_names, (:host_shadows, scope))[String(name)] = s
    ctx.mod.helper_names[(:host_shadows,)] = true
    nothing
end

# The shadow of the name `name` in the current scope. A plate cell's scope
# (`:shadow_cell`) maps its own cells: a value with cells registered outside
# it belongs to another plate's cells, so it has none here.
function _jax_shadow_name(ctx, name::AbstractString)
    crossed = false
    scope = ctx.scope
    while scope !== nothing
        names = get(ctx.mod.helper_names, (:host_shadows, scope), nothing)
        if names !== nothing && haskey(names, name)
            s = names[name]
            return crossed && s.cells ? nothing : s
        end
        haskey(ctx.mod.helper_names, (:shadow_cell, scope)) && (crossed = true)
        scope = scope.parent
    end
    nothing
end

# The shadow of the device expression `code`, or `nothing` when it is not an
# expression of shadowed names that `_jax_shadow_parse` reads. Its type is stated
# because shadows come from a table of values of any type (see `_jax_length_terms`).
function _jax_shadow(ctx, code::AbstractString)
    _jax_shadows_apply(ctx) && haskey(ctx.mod.helper_names, (:host_shadows,)) || return nothing
    tokens = _jax_shadow_tokens(code)
    tokens === nothing && return nothing
    at = Ref(1)
    s = _jax_shadow_sum(ctx, tokens, at)::Union{Nothing,_JaxShadow}
    s === nothing || at[] == length(tokens) + 1 ? s : nothing
end

# The same for `name[k]`, where a tuple has shadows of its own entries.
function _jax_shadow_entry(ctx, name::AbstractString, tokens, at)
    s = _jax_shadow_name(ctx, name)
    s === nothing && _jax_shadow_peek(tokens, at) == "[" && at[] + 2 <= length(tokens) &&
        all(isdigit, tokens[at[] + 1]) && tokens[at[] + 2] == "]" || return s
    s = _jax_shadow_name(ctx, name * "[" * tokens[at[] + 1] * "]")
    s === nothing || (at[] += 3)
    s
end

# A name bound to a shadowed expression shadows it too.
function _jax_shadow_alias!(ctx, name::AbstractString, v::_PyVal)
    v.static && return nothing
    s = _jax_shadow(ctx, v.code)
    s === nothing || _jax_register_shadow!(ctx, ctx.scope, name, s)
    nothing
end

# The tokens of an emitted expression the shadows read: names, integer
# literals and `+ - * ( ) [ ] , :`. Anything else (an attribute, a float, a
# comparison, a string) has no shadow.
function _jax_shadow_tokens(code::AbstractString)
    tokens = String[]
    i, n = firstindex(code), lastindex(code)
    while i <= n
        c = code[i]
        if c == ' '
            i = nextind(code, i)
        elseif c == '_' || isletter(c)
            j = i
            while j <= n && (code[j] == '_' || isletter(code[j]) || isdigit(code[j]))
                j = nextind(code, j)
            end
            push!(tokens, code[i:prevind(code, j)])
            i = j
        elseif isdigit(c)
            j = i
            while j <= n && isdigit(code[j])
                j = nextind(code, j)
            end
            j <= n && (code[j] == '.' || code[j] == 'e' || code[j] == 'j' || isletter(code[j])) &&
                return nothing
            push!(tokens, code[i:prevind(code, j)])
            i = j
        elseif c in "+-*()[],:"
            push!(tokens, string(c))
            i = nextind(code, i)
        else
            return nothing
        end
    end
    tokens
end

_jax_shadow_peek(tokens, at) = at[] <= length(tokens) ? tokens[at[]] : ""
_jax_shadow_take!(tokens, at) = (t = _jax_shadow_peek(tokens, at); at[] += 1; t)
_jax_shadow_identifier(t) = !isempty(t) && (t[1] == '_' || isletter(t[1]))

function _jax_shadow_sum(ctx, tokens, at)
    a = _jax_shadow_product(ctx, tokens, at)
    while a !== nothing && _jax_shadow_peek(tokens, at) in ("+", "-")
        op = _jax_shadow_take!(tokens, at)
        b = _jax_shadow_product(ctx, tokens, at)
        a = b === nothing ? nothing : _jax_shadow_infix(op, a, b)
    end
    a
end
function _jax_shadow_product(ctx, tokens, at)
    a = _jax_shadow_unary(ctx, tokens, at)
    while a !== nothing && _jax_shadow_peek(tokens, at) == "*"
        _jax_shadow_take!(tokens, at)
        b = _jax_shadow_unary(ctx, tokens, at)
        a = b === nothing ? nothing : _jax_shadow_infix("*", a, b)
    end
    a
end
function _jax_shadow_unary(ctx, tokens, at)
    _jax_shadow_peek(tokens, at) == "-" || return _jax_shadow_postfix(ctx, tokens, at)
    _jax_shadow_take!(tokens, at)
    a = _jax_shadow_unary(ctx, tokens, at)
    a === nothing ? nothing : _JaxShadow("(-" * a.code * ")", a.cells, a.rank)
end
# Elementwise arithmetic of numbers and rows; tables are not operands.
function _jax_shadow_infix(op, a::_JaxShadow, b::_JaxShadow)
    a.rank <= 1 && b.rank <= 1 || return nothing
    operation = op == "+" ? "np.add" : op == "-" ? "np.subtract" : "np.multiply"
    _JaxShadow("_rk_host_integer_arithmetic(" * operation * ", " * a.code * ", " * b.code * ")",
               a.cells || b.cells, max(a.rank, b.rank))
end
function _jax_shadow_postfix(ctx, tokens, at)
    a = _jax_shadow_atom(ctx, tokens, at)
    while a !== nothing && _jax_shadow_peek(tokens, at) == "["
        _jax_shadow_take!(tokens, at)
        i = _jax_shadow_sum(ctx, tokens, at)
        (i === nothing || _jax_shadow_take!(tokens, at) != "]") && return nothing
        a = _jax_shadow_index(a, i)
    end
    a
end
# `a[i]` on device: `i` zero-based, an index or an index row. A cell's
# number selects a row of a shared table, or an entry of a shared vector;
# a cell's row gathers a shared vector entry by entry. A cell's own array
# is not indexed here.
function _jax_shadow_index(a::_JaxShadow, i::_JaxShadow)
    a.cells && return nothing
    a.rank >= 1 || return nothing
    if !i.cells
        return _JaxShadow("_rk_host_take(" * a.code * ", " * i.code * ")", false, a.rank - 1 + i.rank)
    end
    i.rank == 0 && a.rank >= 2 &&
        return _JaxShadow("_rk_host_take(" * a.code * ", " * i.code * ", True)", true, a.rank - 1)
    a.rank == 1 && i.rank <= 1 &&
        return _JaxShadow("_rk_host_take(" * a.code * ", " * i.code * ")", true, i.rank)
    nothing
end
function _jax_shadow_atom(ctx, tokens, at)
    t = _jax_shadow_take!(tokens, at)
    if t == "("
        a = _jax_shadow_sum(ctx, tokens, at)
        (a === nothing || _jax_shadow_take!(tokens, at) != ")") && return nothing
        return _JaxShadow("(" * a.code * ")", a.cells, a.rank)
    end
    all(isdigit, t) && !isempty(t) && return _JaxShadow(t, false, 0)
    _jax_shadow_identifier(t) || return nothing
    _jax_shadow_peek(tokens, at) == "(" || return _jax_shadow_entry(ctx, t, tokens, at)
    _jax_shadow_take!(tokens, at)
    if t == "_rk_if_nonempty"
        # A row computed only when it has entries (`_rk_if_nonempty`): an
        # empty row's value is zeros, but its length reads none of them.
        _jax_shadow_identifier(_jax_shadow_take!(tokens, at)) || return nothing
        _jax_shadow_take!(tokens, at) == "," && _jax_shadow_take!(tokens, at) == "lambda" &&
            _jax_shadow_take!(tokens, at) == ":" || return nothing
        a = _jax_shadow_sum(ctx, tokens, at)
        (a === nothing || _jax_shadow_take!(tokens, at) != ")") && return nothing
        return a
    end
    t == "_rk_broadcast_length" || return nothing
    args = _JaxShadow[]
    while true
        a = _jax_shadow_sum(ctx, tokens, at)
        (a === nothing || a.rank != 0) && return nothing
        push!(args, a)
        sep = _jax_shadow_take!(tokens, at)
        sep == ")" && break
        sep == "," || return nothing
    end
    _JaxShadow("_rk_host_broadcast_length(" * join((a.code for a in args), ", ") * ")",
               any(a -> a.cells, args), 0)
end

# A prepared input of a function: `param` reads `P[key]`. A ragged input's
# padded table has rank 2, its lengths rank 1.
function _jax_shadow_input!(ctx, scope, param::AbstractString, key::AbstractString, rank::Int)
    _jax_shadows_apply(ctx) || return nothing
    _jax_register_shadow!(ctx, scope, param, _JaxShadow("P[" * repr(String(key)) * "]", false, rank))
end

# The shadows of a padded plate's cell arguments, `(value, lengths)` per
# input (`nothing` where it has none), in the plate's scope; `nothing` when
# no argument has one. A mapped argument's cells are its entries, or its
# rows with their lengths; a shared argument is the same value in the cell.
# Only a plate over a vector maps one cell axis here, and only arguments of
# the plate's enclosing scope, not of an outer plate's cells.
function _jax_cell_shadows(ctx, inputs, mapped, ragged, cell_types, R)
    _jax_shadows_apply(ctx) && R == 1 || return nothing
    shared(code) = (s = _jax_shadow(ctx, code); s === nothing || s.cells ? nothing : s)
    numeric(T) = T isa Type && T <: Real
    # A row's length in each cell, from the lengths of all rows.
    function row_length(extent)
        n = shared(extent)
        n !== nothing && n.rank == 1 ? _JaxShadow("_rk_host_cells(" * n.code * ")", true, 0) : nothing
    end
    shadows = _vector(Any, enumerate(inputs)) do (i, v)
        T = v.T
        T isa Type && T <: AbstractArray || return (nothing, nothing)
        _jax_group_rows(v) && return (nothing, nothing)
        if _jax_tuple_valued(T)
            # Of a cell's tuple of rows, only the lengths, one for each of its fields.
            mapped[i] && ragged[i] && _jax_is_tuple(eltype(T)) || return (nothing, nothing)
            lengths = _vector(Union{Nothing,_JaxShadow}, 1:(fieldcount(eltype(T))::Int)) do k
                extent = _jax_field_extent(v, k, fieldtype(eltype(T), k))
                isempty(extent) ? nothing : row_length(extent)
            end
            return (nothing, _all_of(isnothing, lengths) ? nothing : lengths)
        end
        v.origin isa _JaxRecordLayout && return (nothing, nothing)
        if !mapped[i]
            s = shared(v.code)
            extent = ragged[i] && !isempty(v.extent) ? shared(v.extent) : nothing
            return (s, extent)
        elseif !ragged[i]
            numeric(cell_types[i]) || return (nothing, nothing)
            s = shared(v.code)
            s !== nothing && s.rank == 1 || return (nothing, nothing)
            return (_JaxShadow("_rk_host_cells(" * s.code * ")", true, 0), nothing)
        else
            _jax_ragged(T) && cell_types[i] isa Type && cell_types[i] <: AbstractVector &&
                numeric(eltype(cell_types[i])) && _jax_row_lengths(v) == v.extent || return (nothing, nothing)
            # A row's lengths can be data when its entries are not (the
            # rows of a plate's values over prepared rows).
            s = shared(v.code)
            return (s !== nothing && s.rank == 2 ? _JaxShadow(s.code, true, 1) : nothing, row_length(v.extent))
        end
    end
    any(s -> s !== (nothing, nothing), shadows) ? shadows : nothing
end

# Register a cell's argument shadows (`_jax_cell_shadows`) for its
# parameter `param` and lengths parameter `extent` in its scope.
function _jax_register_cell_shadows!(ctx, scope, param, extent, shadow)
    ctx.mod.helper_names[(:shadow_cell, scope)] = true
    value, lengths = shadow
    value === nothing || _jax_register_shadow!(ctx, scope, param, value)
    (lengths === nothing || isempty(extent)) && return nothing
    lengths isa _JaxShadow && return _jax_register_shadow!(ctx, scope, extent, lengths)
    for (k, n) in enumerate(lengths)
        n === nothing || _jax_register_shadow!(ctx, scope, extent * "[" * string(k - 1) * "]", n)
    end
    nothing
end

# The lengths of the rows that a plate's cells return, for all cells, where the host knows the
# length `extent` in each cell. Read it before the plate's results get shadows of their own: a
# local of the cell can have the name of a result, and would be taken for it.
function _jax_returned_lengths(ctx, cell_scope, extent::AbstractString)
    _jax_shadows_apply(ctx) && !isempty(extent) || return nothing
    outer = ctx.scope
    ctx.scope = cell_scope
    n = try
        _jax_shadow(ctx, extent)
    finally
        ctx.scope = outer
    end
    n === nothing || n.rank != 0 ? nothing : _JaxShadow("np.reshape(" * n.code * ", -1)", false, 1)
end
function _jax_shadow_returned!(ctx, rows::AbstractString, shadow)
    shadow === nothing || !occursin(r"^\w+(\[\d+\])?$", rows) || _jax_shadow(ctx, rows) !== nothing ||
        _jax_register_shadow!(ctx, ctx.scope, rows, shadow)
    nothing
end

# --- verdicts ---------------------------------------------------------------

# The name of the prepared verdict of `kind` whose operands `test` reads
# (`lambda P: test` in `prepare_data`, `_jax_prepare_bounds_lines`).
function _jax_cell_verdict!(ctx, kind::Symbol, test::AbstractString)
    _jax_module_helper!(ctx.mod, "_rk_host_take", _JAX_HOST_SHADOW)
    key = (:prepared_bound, kind, (String(test),))
    haskey(ctx.mod.helper_names, key) && return ctx.mod.helper_names[key]
    taken = Set{String}(v for (k, v) in ctx.mod.helper_names if k isa Tuple && first(k) === :prepared_bound)
    base = "_rk_" * string(kind)
    name, n = base, 1
    while name in taken || name in ctx.mod.used
        n += 1
        name = base * "_" * string(n)
    end
    push!(ctx.mod.used, name)
    ctx.mod.helper_names[key] = name
end

# The host lengths of `v`'s live entries for a predicate over them: "None"
# for a value without padding, `nothing` when its lengths have no shadow.
function _jax_shadow_lengths(ctx, v::_PyVal, s::_JaxShadow)
    axes = _jax_padded_axes(v)
    axes == 0 && return "None"
    axes == 1 && s.rank == 1 && v.T isa Type && v.T <: AbstractVector || return nothing
    n = _jax_shadow(ctx, v.extent)
    n === nothing || n.rank != 0 ? nothing : n.code
end

# Run the statements emitted since `mark` (a cell's check) only when the
# prepared verdict `proof()` leaves it unproven; keep them as they are when
# it has none. Returns whether it has one.
function _jax_unless_cell_verdict!(ctx, mark::Int, proof)
    _jax_shadows_apply(ctx) && haskey(ctx.mod.helper_names, (:host_shadows,)) || return false
    length(ctx.scope.lines) > mark || return false
    p = proof()
    p === nothing && return false
    _jax_unless_proven!(ctx, mark, p, nothing)
    true
end

# A selected row's index check (`_jax_gather_result`): the indices `i` (one-
# based, or zero-based positions) are within `n`, the logical length of
# the array they read. A prepared length makes it a verdict; an array's
# static length compares with the largest prepared index while tracing.
function _jax_index_check_proof(ctx, i::_PyVal, one::Bool, n::AbstractString, static_n::Bool)
    s = _jax_shadow(ctx, i.code)
    s === nothing && return nothing
    lengths = _jax_shadow_lengths(ctx, i, s)
    lengths === nothing && return nothing
    flag = one ? "1" : "0"
    if static_n
        bound = _jax_cell_verdict!(ctx, :cell_index_bound,
                                   "(" * s.code * ", " * lengths * ", " * flag * ")")
        return "(0 <= " * bound * " <= " * n * ")"
    end
    b = _jax_shadow(ctx, n)
    b === nothing && return nothing
    _jax_cell_verdict!(ctx, :cell_verdict,
                       "_rk_host_index_valid(" * s.code * ", " * lengths * ", " * b.code * ", " * flag * ")")
end

# Array arithmetic's equal dimensions (`_jax_array_arithmetic`).
function _jax_equal_sizes_proof(ctx, a::_PyVal, b::_PyVal)
    a.static && b.static && return nothing
    sa, sb = _jax_shadow(ctx, a.code), _jax_shadow(ctx, b.code)
    (sa === nothing || sb === nothing) && return nothing
    _jax_cell_verdict!(ctx, :cell_verdict, "np.asarray(" * sa.code * ") == np.asarray(" * sb.code * ")")
end

# A row's length `n` that a read of its entries needs to be positive.
function _jax_nonempty_proof(ctx, n::_PyVal)
    s = _jax_shadow(ctx, n.code)
    s === nothing ? nothing : _jax_cell_verdict!(ctx, :cell_verdict, "np.asarray(" * s.code * ") > 0")
end

# Rows of several `lengths`, a verdict each or `nothing` where a length is not prepared data:
# whether they broadcast, and whether they are all equal, so that none repeats its one entry.
function _jax_host_lengths(ctx, lengths)
    codes = String[]
    for n in lengths
        s = _jax_shadow(ctx, n)
        s !== nothing && s.rank == 0 || return nothing
        push!(codes, "np.asarray(" * s.code * ")")
    end
    codes
end
function _jax_broadcast_proof(ctx, lengths)
    codes = _jax_host_lengths(ctx, lengths)
    codes === nothing ? nothing :
        _jax_cell_verdict!(ctx, :cell_verdict, "_rk_host_fit(" * join(codes, ", ") * ")")
end
function _jax_equal_lengths_proof(ctx, lengths)
    codes = _jax_host_lengths(ctx, lengths)
    codes === nothing ? nothing : _jax_cell_verdict!(ctx, :cell_verdict,
        "(" * join((first(codes) * " == " * n for n in codes[2:end]), ") & (") * ")")
end
# Check `valid`, which reads the lengths of rows. Where `proof` names its verdict and the code
# runs in every cell, a failed one raises while tracing, and the module has no check on the
# device. Under a condition the device checks what the verdict leaves unproven.
function _jax_check_lengths!(ctx, valid::AbstractString, proof, message::AbstractString)
    if proof !== nothing && isempty(_JAX_GUARDS) && isempty(_jax_lanes(ctx))
        _jax_call(ctx, _runtime_check, [_PyVal(proof, Bool, true), _PyVal(message, DimensionMismatch)])
        return nothing
    end
    mark = length(ctx.scope.lines)
    _jax_masked_check(ctx, _PyVal(valid, Bool), message)
    proof === nothing || _jax_unless_proven!(ctx, mark, proof, nothing)
    nothing
end

# A nonnegative operand of `sqrt`, `log`, `log2` or `log10`.
function _jax_nonnegative_proof(ctx, x::_PyVal)
    s = _jax_shadow(ctx, x.code)
    s === nothing && return nothing
    lengths = _jax_shadow_lengths(ctx, x, s)
    lengths === nothing && return nothing
    _jax_cell_verdict!(ctx, :cell_verdict, "_rk_host_nonnegative(" * s.code * ", " * lengths * ")")
end
