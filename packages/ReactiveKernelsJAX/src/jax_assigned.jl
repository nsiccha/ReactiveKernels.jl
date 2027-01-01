# `A[...] = v` for an array of numbers `v`, in the shape in which `.at[...].set` stores it.
#
# Julia's `setindex_shape_check` compares the shape of `v` with the lengths of all indices, a
# number's length being one, and stops where they differ. JAX repeats an axis of `v` that has one
# entry, which only `A[...] .= v` does in Julia, and stops where Julia stores a vector into
# several columns. The shapes are known where JAX traces the module, so the check is no part of
# the compiled program.
const _JAX_ASSIGNED_EARLIER = raw"""
def _rk_assigned(v, a, at, one_index=False):
    # `v` in the shape of the entries `a[at]` that Julia's `A[...] = v` writes.
    import math
    want, have = jax.eval_shape(lambda a: a[at], a).shape, jnp.shape(v)
    if have == want:
        return v
    # Julia's comparison of `v` with the lengths of all indices.
    written = [math.prod(want)] if one_index else [
        len(range(n)[k]) if isinstance(k, slice) else math.prod(jnp.shape(k))
        for k, n in zip(at, a.shape)]
    given = list(have)
    while len(given) > 1 and len(written) > 1:
        if given[0] == written[0]:
            given, written = given[1:], written[1:]
        elif given[0] == 1:
            given = given[1:]
        elif written[0] == 1:
            written = written[1:]
        else:
            break
    if (len(given) == 1 or len(written) == 1) and math.prod(given) == math.prod(written):
        return jnp.reshape(v, want, order="F")
    raise ValueError(f"DimensionMismatch: an array of size {have} assigned to entries of size {want}")
"""
# From 1.14 on Julia leaves the numbers among the indices out, and of two shapes with more than
# one axis it skips only the last axes of length one.
const _JAX_ASSIGNED = VERSION < v"1.14-" ? _JAX_ASSIGNED_EARLIER : replace(_JAX_ASSIGNED_EARLIER,
    "with the lengths of all indices." => "with the lengths of the indices that are no numbers.",
    "for k, n in zip(at, a.shape)]" => "for k, n in zip(at, a.shape) if isinstance(k, slice) or jnp.ndim(k)]",
    r"    while len.*?            break\n"s => """
        if len(given) > 1 and len(written) > 1:
            axes = max(len(given), len(written))
            given, written = ([*n, *[1] * (axes - len(n))] for n in (given, written))
            if given == written:
                given = written = [math.prod(given)]
    """)
# The same for a NumPy array, written in place, which NumPy fills as JAX does.
const _HOST_ASSIGNED = replace(_JAX_ASSIGNED,
    "jax.eval_shape(lambda a: a[at], a).shape" => "np.shape(a[at])",
    "        len(range(n)[k]) if isinstance(k, slice) else math.prod(jnp.shape(k))\n        for" =>
        "        np.size(np.arange(n)[k]) for", "jnp.ndim(k)" => "np.ndim(k)")
# A store that the program reaches only under a condition on the data checks where it runs.
const _JAX_ASSIGNED_IF = raw"""
def _rk_assigned_if(skip, v, a, at, one_index=False):
    # `_rk_assigned` for a store that does not run where `skip` holds.
    try:
        return _rk_assigned(v, a, at, one_index)
    except ValueError as mismatch:
        _rk_check(skip, str(mismatch))
        return jnp.zeros(jax.eval_shape(lambda a: a[at], a).shape, jnp.result_type(v))
"""
# The same where storage is padded: `given` and `written` have the length of each axis of `v` and
# of the entries, `None` for one that is stored whole.
const _JAX_ASSIGNED_ROWS = raw"""
def _rk_assigned_rows(v, a, at, given, written, skip=False):
    # `v` in the storage of the entries `a[at]` that Julia's `A[...] = v` writes, where the lengths
    # `given` of `v` and `written` of the entries count.
    import math
    want = jax.eval_shape(lambda a: a[at], a).shape
    shape = want
    if jnp.ndim(v) != len(want):
        # A vector, or entries at one index: Julia compares the number of entries.
        v, shape = jnp.ravel(v, order="F"), (math.prod(want),)
    given = [n if m is None else m for n, m in zip(jnp.shape(v), given)]
    written = [n if m is None else m for n, m in zip(shape, written)]
    held = [jnp.asarray(m == n) for m, n in zip(given, written) if m is not n]
    if held:
        _rk_check(jnp.stack(held).all() | skip,
                  "DimensionMismatch: an array of another size than the entries it is assigned to")
    for axis, (have, n) in enumerate(zip(jnp.shape(v), shape)):
        if have > n:
            v = jax.lax.slice_in_dim(v, 0, n, axis=axis)
        elif have < n:
            v = jnp.pad(v, [(0, n - have if k == axis else 0) for k in range(jnp.ndim(v))])
    return jnp.reshape(v, want, order="F")
"""
# The length of each axis of `v` in code, `None` for one stored whole; `nothing` where it is not
# known which axes are padded.
function _jax_axis_extents(v::_PyVal)
    padded, rank = _jax_padded_axes(v), _jax_rank(v.T)
    isempty(v.extent) || padded != 0 || return nothing
    [padded & (1 << (d - 1)) == 0 ? "None" : v.extent for d in 1:rank]
end
# The position and the value of the store `lhs = stored` into the entries `indexed` of `target`.
# `position` is a `String`: a package that defines `isequal` for its own type and characters would
# discard the compiled search in an `AbstractString` (test_image_invalidation.jl).
function _jax_assigned(ctx::_JaxContext, target::_PyVal, position::String, lhs,
                       indexed::_PyVal, stored::_PyVal)
    E = _jax_eltype(target.T)
    E isa Type && E <: Number && !_jax_ragged(target.T) && !_jax_is_scalar(indexed.T) || return position, stored
    _jax_is_scalar(stored.T) && _jax_error("`", lhs, " = ...` stores one number into several entries, for ",
        "which Julia throws an ArgumentError; write `", lhs, " .= ...`", _jax_where(ctx))
    _jax_is_array(stored.T) && !_jax_ragged(stored.T) || return position, stored
    whole = isempty(stored.extent) && isempty(indexed.extent)
    # Rows padded to the same length are stored in one width.
    !whole && stored.extent == indexed.extent && _jax_padded_axes(stored) == _jax_padded_axes(indexed) &&
        _jax_rank(stored.T) == _jax_rank(indexed.T) && return position, stored
    s_ = ctx.host === nothing ? "jnp.s_" : "np.s_"
    at = s_ * position
    if occursin('(', position)
        at = _jax_fresh(ctx, :entries)
        _jax_emit!(ctx, at * " = " * s_ * position)
        position = "[" * at * "]"
    end
    arguments = String[stored.code, target.code, at]
    guarded = !isempty(_JAX_GUARDS) || !isempty(_jax_lanes(ctx))
    if whole
        length(lhs.args) == 2 && push!(arguments, "one_index=True")
        helper = _jax_helper!(ctx, "_rk_assigned", ctx.host === nothing ? _JAX_ASSIGNED : _HOST_ASSIGNED)
        # A function called under a condition does not see it: the shapes must agree there.
        if ctx.host === nothing && guarded && _all_of(g -> _jax_scope_within(ctx.scope, first(g)), _JAX_GUARDS)
            pushfirst!(arguments, _jax_check_held(ctx, _PyVal("False", Bool)))
            _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
            helper = _jax_helper!(ctx, "_rk_assigned_if", _JAX_ASSIGNED_IF)
            _JAX_EFFECTS[] += 1
        end
        return position, _PyVal(helper * "(" * join(arguments, ", ") * ")", stored.T)
    end
    given, written = _jax_axis_extents(stored), _jax_axis_extents(indexed)
    # A vector fills whole entries of any shape, and any whole array one index of a padded axis.
    alike = given !== nothing && written !== nothing && (length(given) == length(written) ||
        length(given) == 1 && isempty(indexed.extent) || length(written) == 1 && isempty(stored.extent))
    alike || _jax_error("`", lhs, " = ...` of padded rows whose axes are not those of the entries ",
                        "has no JAX translation", _jax_where(ctx))
    axes = 1:min(length(given), length(written))
    tuple(lengths) = "(" * join(lengths, ", ") * ",)"
    append!(arguments, (tuple(given[axes]), tuple(written[axes])))
    guarded && push!(arguments, "skip=" * _jax_check_held(ctx, _PyVal("False", Bool)))
    _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
    _JAX_EFFECTS[] += 1
    helper = _jax_helper!(ctx, "_rk_assigned_rows", _JAX_ASSIGNED_ROWS)
    position, _PyVal(helper * "(" * join(arguments, ", ") * ")", stored.T, false, indexed.extent, "",
                     _jax_padded_axes(indexed))
end

# The rows `v` that `rows[...] = v` stores at the positions `at` of the dense rows `a`: as many
# as the positions, and each as long as the others. `.set` would repeat one row, or one entry.
const _JAX_STORED_ROWS = raw"""
def _rk_stored_rows(v, a, at, padded=False):
    want = jax.eval_shape(lambda a: a[at], a).shape
    if jnp.shape(v)[1:] != want[1:]:
        raise ValueError("a store cannot replace a row by one of another length in JAX")
    if padded:
        # Their numbers have been compared, and what pads either is not stored.
        n = jnp.shape(v)[0]
        v = jnp.pad(v[:want[0]], [(0, max(want[0] - n, 0))] + [(0, 0)] * (jnp.ndim(v) - 1))
    if jnp.shape(v) != want:
        raise ValueError(f"DimensionMismatch: rows of size {jnp.shape(v)} assigned to rows of size {want}")
    return v
"""
# The stack of a literal's rows (`Base.vect`) by the name it has in this function.
function _jax_literal_stack(ctx::_JaxContext, name::AbstractString)
    scope = ctx.scope
    while scope !== nothing
        code = get(ctx.mod.helper_names, (:literal_rows, scope, name), nothing)
        code === nothing || return code::String
        scope = scope.parent
    end
    nothing
end
function _jax_stored_rows(ctx::_JaxContext, target::_PyVal, position::String,
                          indexed::_PyVal, stored::_PyVal, v::_PyVal)
    rows = _py_atom(target.code)
    given = v.extent
    if !isempty(given) && !(v.origin isa _JaxDenseRows)
        # Rows with lengths of their own. A literal of rows whose lengths JAX knows stacks as it is.
        literal = _jax_literal_stack(ctx, v.code)
        given = literal === nothing && _jax_group_rows(v) ? first(v.field_extents) : ""
        if literal === nothing
            lengths = _py_atom(_jax_row_lengths(v))
            same = lengths * " == " * rows * ".shape[1]"
            isempty(given) || (same = "(" * same * ") | (jnp.arange(" * lengths * ".shape[0]) >= " * given * ")")
            _jax_masked_check(ctx, _PyVal("jnp.all(" * same * ")", Bool),
                              repr("a store cannot replace a row by one of another length in JAX"))
        else
            stored = _jax_stored(ctx, _jax_eltype(target.T), _PyVal(literal, v.T))
        end
    end
    at = _jax_fresh(ctx, :entries)
    _jax_emit!(ctx, at * " = jnp.s_" * position)
    arguments = [stored.code, target.code, at]
    # Numbers that JAX knows stop the trace where they differ. A store that runs only under a
    # condition checks them where it runs.
    if !(isempty(given) && isempty(indexed.extent)) || !isempty(_JAX_GUARDS) || !isempty(_jax_lanes(ctx))
        n = isempty(given) ? "jnp.shape(" * stored.code * ")[0]" : given
        m = !isempty(indexed.extent) ? indexed.extent :
            _py_top_level_colon(chop(position; head = 1)) ? "len(range(" * rows * ".shape[0])[" * at * "])" :
            "jnp.shape(" * at * ")[0]"
        n == m || _jax_masked_check(ctx, _PyVal("(" * n * " == " * m * ")", Bool),
                                    repr("DimensionMismatch: another number of rows than the entries they are assigned to"))
        push!(arguments, "padded=True")
    end
    helper = _jax_helper!(ctx, "_rk_stored_rows", _JAX_STORED_ROWS)
    "[" * at * "]", _PyVal(helper * "(" * join(arguments, ", ") * ")", stored.T)
end
