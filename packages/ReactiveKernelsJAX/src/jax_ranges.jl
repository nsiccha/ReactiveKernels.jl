# How far apart the ends of a range are, where the code says so: `(i - 2):(i + 2)` has
# five elements at every `i`, and `ptr[g]:(ptr[g + 1] - 1)` reads neighbouring entries of
# one array. Without this the static bound of such a range is the whole axis.

# A name bound to `i - 2` keeps the term and the offset (`_jax_bound_alias!`).
function _jax_record_integer_offset!(ctx::_JaxContext, name::AbstractString, v::_PyVal)
    v.T isa Type && v.T <: Integer && !v.static || return nothing
    m = match(r"^([A-Za-z_][A-Za-z0-9_]*) ([+-]) ([0-9]{1,9})$", v.code)
    m === nothing && return nothing
    ctx.mod.helper_names[(:integer_offset, ctx.scope, String(name))] =
        (String(m[1]), (m[2] == "-" ? -1 : 1) * parse(Int, m[3]))
    nothing
end
# The integer `code` as a parsed term and a literal offset, `nothing` where Julia's
# parser would group it otherwise than Python does.
function _jax_term_and_offset(ctx::_JaxContext, code::AbstractString)
    occursin(r"[&|^<>\"]", code) && return nothing
    _jax_term_and_offset(ctx, _jax_py_expr(code))
end
_jax_term_and_offset(ctx::_JaxContext, ::Nothing) = nothing
function _jax_term_and_offset(ctx::_JaxContext, ex)
    offset = 0
    while true
        term, step = _jax_integer_offset(ex)
        if step == 0 && term isa Symbol
            for scope in _jax_scope_chain(ctx.scope)
                known = get(ctx.mod.helper_names, (:integer_offset, scope, String(term)), nothing)
                known === nothing || (term = Symbol(known[1]); step = known[2]; break)
            end
        end
        term == ex && return term, offset
        ex, offset = term, offset + step
    end
end
# `hi - lo` where it is one number whatever the data are, else `nothing`.
function _jax_constant_difference(ctx::_JaxContext, lo::AbstractString, hi::AbstractString)
    a, b = _jax_term_and_offset(ctx, lo), _jax_term_and_offset(ctx, hi)
    a === nothing || b === nothing || a[1] isa Number || a[1] != b[1] ? nothing : b[2] - a[2]
end
# The number of elements of `lo:hi` where every value of its ends gives the same one.
function _jax_constant_width(ctx::_JaxContext, lo::_PyVal, hi::_PyVal)
    ctx.host === nothing || return nothing
    d = _jax_constant_difference(ctx, lo.code, hi.code)
    d === nothing ? nothing : max(d + 1, 0)
end
# The most elements `lo:hi` can have by its code: the constant width, also of a window
# cut at the ends of the axis, `max(1, i - 2):min(n, i + 2)`.
function _jax_greatest_width(ctx::_JaxContext, lo::_PyVal, hi::_PyVal)
    width = _jax_constant_width(ctx, lo, hi)
    (width !== nothing || ctx.host !== nothing) && return width
    # A maximum is at least each of its operands, a minimum at most each of them.
    parts(v, f) = (ex = occursin(r"[&|^<>\"]", v.code) ? nothing : _jax_py_expr(v.code);
        Meta.isexpr(ex, :call, 3) && ex.args[1] == f ? ex.args[2:3] : Any[ex])
    widths = Int[]
    for a in parts(lo, :(jnp.maximum)), b in parts(hi, :(jnp.minimum))
        p, q = _jax_term_and_offset(ctx, a), _jax_term_and_offset(ctx, b)
        p === nothing || q === nothing || p[1] isa Number || p[1] != q[1] ||
            push!(widths, max(q[2] - p[2] + 1, 0))
    end
    isempty(widths) ? nothing : minimum(widths)
end
# The range `lo:hi` of a constant number of elements: an array of that size, not padded.
function _jax_constant_range(ctx::_JaxContext, lo::_PyVal, hi::_PyVal)
    width = _jax_constant_width(ctx, lo, hi)
    width === nothing && return nothing
    lo = _jax_bind!(ctx, :first, lo)
    _PyVal(_py_infix("+", [lo.code, "jnp.arange(" * string(width) * ")"]), UnitRange{Int})
end

# Does an integer index advance by one position (in either direction)
# per step? Count occurrences of the iterator under + and -; a product
# may occur in the offset, never on the iterator. Even with wrapping,
# a translation or reflection of machine integers is one-to-one.
function _jax_index_occurrences(ctx, ex, var)
    ex === var && return 1
    ex isa Int && return 0
    if ex isa Symbol
        v = get(ctx.locals, ex, nothing)
        return v !== nothing && v.T === Int ? 0 : nothing
    end
    Meta.isexpr(ex, :call) || return nothing
    f = _jax_call_callee(ctx, ex.args[1])
    f in (+, -, *) || return nothing
    n = 0
    for arg in @view ex.args[2:end]
        k = _jax_index_occurrences(ctx, arg, var)
        k === nothing && return nothing
        n += k
    end
    f === (*) && n != 0 ? nothing : n
end

# Only look through eager expressions. In particular a conditional may
# skip the read and an assignment may change what a name denotes.
_jax_straight_element(ex) = !(ex isa Expr) ||
    (ex.head in (:call, :ref, :tuple) && all(_jax_straight_element, ex.args))

# A required read of distinct entries bounds a reduction even when neither
# endpoint does. Map one *more* step than fits: if the range is too long,
# at least one of these reads must raise, including on an empty axis. The
# ordinary guarded access reports it. Merely capping at the size loses it.
function _jax_read_capacity(ctx, ex, var, vars)
    ex isa Expr || return nothing
    args = ex.args
    if ex.head === :ref || ex.head === :call && _jax_call_callee(ctx, args[1]) === getindex
        first = ex.head === :ref ? 1 : 2
        name = args[first]
        x = name isa Symbol && !_any_of(v -> v === name, vars) ? get(ctx.locals, name, nothing) : nothing
        if x !== nothing && x.T isa Type && x.T <: Array{<:Number} &&
           ndims(x.T) == length(args) - first && !_jax_packed_matrix(x) &&
           !(x.origin isa _JaxHistoryLayout) && !_jax_slots(x)
            for d in 1:ndims(x.T)
                _jax_index_occurrences(ctx, args[first + d], var) === 1 &&
                    return _jax_dim_code(ctx, x, d)
            end
        end
    end
    for arg in args
        capacity = _jax_read_capacity(ctx, arg, var, vars)
        capacity === nothing || return capacity
    end
    nothing
end

# The largest `b[i + d] - a[i]` of prepared integer vectors `a` and `b`, for ends that
# are entries `d` positions apart.
const _JAX_SHIFTED_SPAN = """
def _rk_bound_shifted_span(first, last, shift):
    \"\"\"The largest `last[i + shift] - first[i]` of two prepared integer vectors, static:
    the steps of the longest range `first[i]:last[i + shift]`, less one (-1 without one).
    \"\"\"
    first, last = np.asarray(first), np.asarray(last)
    first, last = (first, last[shift:]) if shift > 0 else (first[-shift:], last)
    n = min(first.size, last.size)
    return StaticInt(int((last[:n] - first[:n]).max()) if n else -1)
"""
# The bound on `b - a` of two entries of prepared data, one position or a constant number of
# positions apart, or `nothing`.
function _jax_entry_span(ctx::_JaxContext, a::_JaxOrigin, b::_JaxOrigin)
    a.position !== nothing && b.position !== nothing && a.scale == b.scale &&
        _jax_static_sign(a.scale) > 0 || return nothing
    span = if a.position == b.position
        _jax_prepared_bound!(ctx, :span, a.key, b.key)
    else
        isempty(a.path) && isempty(b.path) || return nothing
        shift = _jax_constant_difference(ctx, a.position, b.position)
        shift === nothing && return nothing
        shift == 0 ? _jax_prepared_bound!(ctx, :span, a.key, b.key) :
            _jax_prepared_bound!(ctx, :shifted_span, a.key, b.key, string(shift))
    end
    _jax_offset(_jax_offset(_jax_scaled(a.scale, span), "+", b.offset), "-", a.offset)
end

# --- the values an index can have -----------------------------------------------------

# The ends of the entries of the range `seq` that a scan or a plate maps over, as static
# Python code: `eachindex(x)` and `axes(x, 1)` from 1, `a:b` from its first index. A
# padded range is stored as long as the longest, so its last end is that one's.
function _jax_range_ends(ctx::_JaxContext, seq::_PyVal)
    ctx.host === nothing && seq.T isa Type && seq.T <: AbstractUnitRange{<:Integer} || return nothing
    first = seq.origin isa _JaxScanRange ? seq.origin.first : seq.T <: Base.OneTo ? "1" : return nothing
    whole = match(r"^jnp\.arange\(1, ([A-Za-z_][A-Za-z0-9_.\[\]]*) \+ 1\)$", seq.code)
    count = whole === nothing ? _py_atom(seq.code) * ".shape[0]" : String(whole[1])
    last = first == "1" ? count : _py_infix("-", [_py_infix("+", [first, count]), "1"])
    _JaxBetween(_PyVal(first, Int, true), _PyVal(last, Int, true))
end

# `first(r)` or `last(r)` of a range, which Julia reads from the range and not from its
# entries: one without entries has both, as `last(1:0) == 0`. `nothing` where the module
# holds only the entries, as of a range in `prepare_data` that starts at a variable.
function _jax_range_end(ctx::_JaxContext, f, r::_PyVal)
    r.T isa Type && r.T <: AbstractUnitRange{Int} || return nothing
    if isempty(r.extent) && ctx.host === nothing
        ends = _jax_range_ends(ctx, r)
        return ends === nothing ? nothing : f === first ? ends.lo : ends.hi
    end
    start = r.T <: Base.OneTo ? "1" : r.origin isa _JaxScanRange ? r.origin.first : ""
    occursin(r"^-?[0-9]+$", start) || return nothing
    f === first && return _PyVal(start, Int, true)
    whole = match(r"^j?np\.arange\(1, (len\([A-Za-z_]\w*\)) \+ 1\)$", r.code)
    count = !isempty(r.extent) ? r.extent : whole === nothing ? _jax_dim_code(ctx, r, 1) : String(whole[1])
    _PyVal(start == "1" ? count : _py_infix("-", [_py_infix("+", [start, count]), "1"]), Int, isempty(r.extent))
end

# `r .+ k` and `r .- k` of a range with known ends and a known integer: a range, as in
# Julia, whose first index moves with it.
function _jax_shifted_range(ctx::_JaxContext, f, args::Vector{_PyVal})
    ctx.host === nothing && (f === (+) || f === (-)) && length(args) == 2 || return nothing
    r, k = f === (+) && args[1].T === Int ? reverse(args) : args
    ends = k.T === Int && _jax_known(ctx, k) && isempty(r.extent) ? _jax_range_ends(ctx, r) : nothing
    ends === nothing && return nothing
    op = f === (+) ? "+" : "-"
    _jax_with_origin(_PyVal(_py_infix(op, [r.code, k.code]), UnitRange{Int}),
                     _JaxScanRange(_jax_static_integer_op(op, ends.lo.code, k.code)))
end

# A static proof that the index `i`, an entry of the prepared data plus static integers,
# is between 1 and `n`: `prepare_data` returns the least and the greatest entry.
function _jax_entry_range_proof(ctx::_JaxContext, i::_PyVal, n::AbstractString)
    o = _jax_history_value(i).origin
    ctx.host === nothing && o isa _JaxOrigin && o.position !== nothing || return nothing
    "(1 <= " * _jax_entry_bound(ctx, o, false) * " and " * _jax_entry_bound(ctx, o, true) * " <= " * n * ")"
end

# --- arrays read at the index of a map -------------------------------------------------

# `x[i - 1]` in a map over `i` is a lookup in all of `x` for each element, and a scatter in
# its derivative. Mapped beside the index, `x` gives each element its entry. `x[i]` and
# `x[i - 2]` (the next and the previous entry) are `x` cut by one entry.
const _JAX_ENTRIES = """
def _rk_entries(x, start, stop):
    # The entries of `x` that the elements of a map read, from position `start` up to
    # `stop`. An element that reads past an end has a check that fails, or a branch that
    # does not read it, and gets another entry.
    if 0 <= start and stop <= x.shape[0]:
        return x[start:stop]
    at = jnp.arange(start, stop)
    if x.shape[0] == 0:
        return jnp.zeros(at.shape + x.shape[1:], dtype=x.dtype)
    return x[jnp.clip(at, 0, x.shape[0] - 1)]
"""
# Whether the Python code of `lines` names `name`.
_jax_names(lines, name) = any(l -> occursin(Regex("(?<![\\w.])" * name * "(?!\\w)"), l), lines)
# Replace these reads in the element `code` and in the lines of its scope `inner`, for an
# index from `axis.lo` to `axis.hi`. Gives the code, and each parameter with the array to
# map it over. Only arrays from outside the element are replaced.
function _jax_mapped_entries!(ctx::_JaxContext, inner::_JaxScope, index, axis, code)
    entries = Pair{String,String}[]
    ctx.host === nothing && ctx.mod.layout !== :chains || return code, entries
    names = Dict{Tuple{String,Int},String}()
    read = Regex("(?<![\\w.])([A-Za-z_]\\w*)\\[" * index * "((?: [+-] [0-9]{1,9})*)(\\]|, )")
    function entry(text)
        m = match(read, text)
        x = String(something(m[1]))
        shift = sum(k -> parse(Int, string(k[1], k[2])), eachmatch(r"([+-]) (\d+)", something(m[2])); init = 0)::Int
        x in ctx.scope.used && !_jax_binds(inner.lines, x) || return text
        name = get!(names, (x, shift)) do
            # Another name than the `name` around it, which would lose its type.
            entry_name = _jax_identifier(inner.used, Symbol(x, :_, index))::String
            moved(code, k) = k == 0 ? code : _jax_static_integer_op(k < 0 ? "-" : "+", code, string(abs(k)))
            start, stop = moved(axis.lo.code, shift), moved(axis.hi.code, shift + 1)
            whole = start == "0" && stop == x * ".shape[0]"
            push!(entries, entry_name => whole ? x : _jax_helper!(ctx, "_rk_entries", _JAX_ENTRIES)::String *
                "(" * x * ", " * start * ", " * stop * ")")
            entry_name
        end
        m[3] == "]" ? name : name * "["
    end
    replaced(line) = replace(line, read => entry)
    map!(replaced, inner.lines, inner.lines)
    replaced(code), entries
end
