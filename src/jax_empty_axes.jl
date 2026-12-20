# Scalar-indexed accesses in code that JAX traces where the module may never
# run it. JAX traces the body of a loop whose number of steps is data even
# when it takes no step, and both arms of a `jax.lax.cond`. A scalar index
# into an axis without entries raises `IndexError` while JAX traces (jax
# 0.12.1, whatever the indexing `mode`), although Julia never runs that
# access: `for i in 1:k; w[i] = 1.0; end` with `w` empty and `k == 0`.
#
# In such code an access to a plain device array is a Python conditional on
# the sizes of its scalar-indexed axes, decided while JAX traces the one shape
# it compiles for; the source names no size. Where those axes have entries
# the access is the one emitted elsewhere. Where one is empty, a check raises
# Julia's `BoundsError` wherever the access runs, and its value stands in for
# the access: a write leaves the array unchanged and a read is a zero of the
# read's shape. Every access that reaches that value raises, so the module
# never computes with it (CONTRIBUTING.md, "Lazy branches"). Code that runs
# wherever the module does keeps its plain access: an empty axis there fails
# while tracing, as Julia's access fails on every call.
#
# A padded array (a plate cell's row of a ragged table, a matrix padded per
# cell) has the same form without a check of its own. Its stored axis has no
# entries where every row is empty, and the access already has checks beside
# it that compare each index with the row's own length
# (`_jax_array_bounds!`). They raise wherever an access to an empty row runs,
# whether the stored axis has entries or not, so they stay as they are and
# only the traced access needs the stand-in.
#
# The check is no runtime-check effect (`_JAX_EFFECTS`, `_JAX_STATIC_EFFECTS`).
# A trace holds it only where an indexed axis is empty, and JAX failed to
# trace such an access before, so every module that traced before keeps its
# trace, and so does each structure an effect disables or refuses (an
# independent map, a chain or table scan, a pure plate cell). In a trace that
# holds it, every access reaching it raises the same error in whatever order
# rows or lanes reach it, as a shape check does. Like the access it stands
# for, it runs where the access's value is computed: a branch whose value is
# unused is not kept for it.

# The number of loop bodies being emitted whose steps are data, so that the
# module may run none of their steps wherever it runs the loop: a loop over a
# range with a data end (`_jax_sequential_range`), a step of a range with data
# ends (`_jax_stepped_for`, `_jax_indexed_values`) and a `while` loop whose
# first test is data. A traced branch arm counts through its context
# (`traced_branches`).
const _JAX_DATA_REACH = Ref(0)
function _jax_with_data_reach(f, data::Bool = true)
    data || return f()
    _JAX_DATA_REACH[] += 1
    try
        return f()
    finally
        _JAX_DATA_REACH[] -= 1
    end
end
# A module-level helper every call site shares is translated outside each
# caller's loops, as it is outside their guards (`_jax_shared_function`).
function _jax_without_data_reach(f)
    saved = _JAX_DATA_REACH[]
    _JAX_DATA_REACH[] = 0
    try
        return f()
    finally
        _JAX_DATA_REACH[] = saved
    end
end

# The condition an empty-axis check holds for where the code being emitted
# runs, as a throw's (`_jax_check_held`): the negation of the data guards it
# runs under, or `False` in a loop body under none. `nothing` where an access
# needs no empty-axis form: host code, which runs no step it does not take;
# code that runs wherever the module does; and code whose guards it cannot
# read, a helper translated under none of its callers' guards.
function _jax_empty_axis_held(ctx::_JaxContext)
    ctx.host === nothing || return nothing
    branched = ctx.traced_branches > 0
    branched || _JAX_DATA_REACH[] > 0 || return nothing
    isempty(_JAX_GUARDS) && return branched ? nothing : "False"
    all(g -> _jax_scope_within(ctx.scope, first(g)), _JAX_GUARDS) || return nothing
    _jax_check_held(ctx, nothing)
end

# An access with index parts whose values are `values` and kept dimensions
# `keeps` (`_jax_index_part`) that needs the empty-axis form: its
# scalar-indexed axes, its number of index parts and its check's condition
# (`nothing` for a padded array, whose index checks report it). `nothing` for
# an access in code that always runs, and for any but a plain or padded array
# read or written by scalar indices beside literal colons and written ranges
# (no ragged, static or record array, and no index array).
struct _JaxEmptyAxisAccess
    axes::Vector{Int}
    parts::Int
    held::Union{Nothing,String}
end
function _jax_empty_axis_access(ctx::_JaxContext, x::_PyVal, values, keeps)
    (x.static || !(x.T isa Type) || _jax_ragged(x.T) || !(eltype(x.T) <: Number)) &&
        return nothing
    axes = [d for d in eachindex(keeps) if keeps[d] == 0]
    isempty(axes) && return nothing
    all(d -> keeps[d] == 0 || values[d] === nothing, eachindex(keeps)) || return nothing
    held = _jax_empty_axis_held(ctx)
    held === nothing && return nothing
    _JaxEmptyAxisAccess(axes, length(keeps), isempty(x.extent) ? held : nothing)
end
# The access whose own check stands in for the index checks beside it on an
# empty axis (`_jax_array_bounds!`): none of a padded array's.
_jax_empty_axis_reports(::Nothing) = nothing
_jax_empty_axis_reports(access::_JaxEmptyAxisAccess) = access.held === nothing ? nothing : access

const _JAX_EMPTY_ACCESS = """
def _rk_empty_access(value: Any, valid: ArrayLike, message: str) -> Any:
    # An access to an axis without entries, which JAX cannot trace: `value`
    # stands in for it, and the module raises `message` wherever the access
    # runs (`valid` is false).
    _rk_check(valid, message)
    return value
"""

# Whether the scalar-indexed axes of `source` all have entries, which Python
# decides while JAX traces.
_jax_empty_axis_nonempty(source::AbstractString, access::_JaxEmptyAxisAccess) =
    length(access.axes) == access.parts ? source * ".size != 0" :
        join((source * ".shape[" * string(d - 1) * "] != 0" for d in access.axes), " and ")

# `code`, the access `access` to the array `source` (of Julia type `T`),
# where its scalar-indexed axes have entries; else `value`, behind the
# access's check where it has one.
function _jax_empty_axis_select(ctx::_JaxContext, source::AbstractString,
                                access::_JaxEmptyAxisAccess, @nospecialize(T),
                                code::AbstractString, value::AbstractString)
    nonempty = _jax_empty_axis_nonempty(source, access)
    access.held === nothing && return _py_conditional(code, nonempty, value)
    _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
    name = _jax_helper!(ctx, "_rk_empty_access", _JAX_EMPTY_ACCESS)
    message = repr("BoundsError: attempt to access an empty axis of " * string(T))
    _py_conditional(code, nonempty, name * "(" * value * ", " * access.held * ", " * message * ")")
end

# The zero standing in for a read `source[parts]` where a scalar-indexed axis
# is empty: the array's dtype, and the read's shape, which the same parts read
# from zeros with one entry along each scalar-indexed axis.
function _jax_empty_axis_zero(source::AbstractString, access::_JaxEmptyAxisAccess, parts)
    dtype = "dtype=" * source * ".dtype"
    length(access.axes) == access.parts && return "jnp.zeros((), " * dtype * ")"
    shape = [d in access.axes ? "1" : source * ".shape[" * string(d - 1) * "]"
             for d in eachindex(parts)]
    at = [d in access.axes ? "0" : parts[d] for d in eachindex(parts)]
    "jnp.zeros((" * join(shape, ", ") * ",), " * dtype * ")[" * join(at, ", ") * "]"
end

# A read `code` of `source` at `parts` taken before a branch whose arm reads
# it under a guard not defined there (`_jax_entry_before_branch`): the entry,
# or a zero where an indexed axis is empty, without the check, which stays
# in the arm (`_jax_empty_axis_hoisted`).
_jax_empty_axis_entry(source::AbstractString, access::_JaxEmptyAxisAccess, parts,
                      code::AbstractString) =
    _py_conditional(code, _jax_empty_axis_nonempty(source, access),
                    _jax_empty_axis_zero(source, access, parts))

# The read `hoisted` (a name bound before the branch) where the arm reads it:
# the name, behind the access's check (where it has one) where an indexed axis
# of `source` is empty. The arm then captures that number and no more.
function _jax_empty_axis_hoisted(ctx::_JaxContext, source::AbstractString,
                                 access::_JaxEmptyAxisAccess, @nospecialize(T), hoisted::_PyVal)
    access.held === nothing && return hoisted
    code = _jax_empty_axis_select(ctx, source, access, T, hoisted.code, hoisted.code)
    _PyVal(code, hoisted.T, false, hoisted.extent, hoisted.limit, hoisted.padded, hoisted.origin,
           hoisted.field_extents)
end

# The read `v` of `x` at `parts` in its empty-axis form where `access` asks
# for one; any other read (a guarded row, a masked gather) is `v`.
function _jax_empty_axis_read(ctx::_JaxContext, x::_PyVal, parts, v::_PyVal,
                              access::Union{Nothing,_JaxEmptyAxisAccess})
    access === nothing && return v
    v.code == _py_atom(x.code) * "[" * join(parts, ", ") * "]" || return v
    source = occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", x.code) ? x.code :
        _jax_bind!(ctx, :indexed, x).code
    read = source * "[" * join(parts, ", ") * "]"
    code = _jax_empty_axis_select(ctx, source, access, x.T, read,
                                  _jax_empty_axis_zero(source, access, parts))
    _PyVal(code, v.T, false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end

# The position of a write (`_jax_index` with `target`), carrying its
# empty-axis access where it has one, for `_jax_empty_axis_write`.
_jax_empty_axis_target(v::_PyVal, ::Nothing) = v
_jax_empty_axis_target(v::_PyVal, access::_JaxEmptyAxisAccess) =
    _PyVal(v.code, v.T, false, "", "", 0, access)

# The update `update` of `target` (`A.at[...].set(v)`) at the position
# `indexed`, in its empty-axis form where the position carries one.
function _jax_empty_axis_write(ctx::_JaxContext, target::_PyVal, indexed::_PyVal,
                               update::AbstractString)
    access = indexed.origin
    access isa _JaxEmptyAxisAccess || return update
    source = _py_atom(target.code)
    _jax_empty_axis_select(ctx, source, access, target.T, update, source)
end
