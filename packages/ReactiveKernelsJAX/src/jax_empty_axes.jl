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
# never computes with it (CONTRIBUTING.md, "Lazy branches").
#
# A caller may put a whole module function in an arm of its own `jax.lax.cond`,
# so code that runs wherever its function does needs the same. The index check
# beside an access reports the empty axis there, as no index is within one. The
# rest of the translation reads code as text, so the access stays plain until
# its function is complete (`_jax_note_access!`, `_jax_closed_lines`).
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
# takes no such form: host code, which runs no step it does not take; code that
# runs wherever its function does (`_jax_access_form`); and code whose guards it
# cannot read, a helper translated under none of its callers' guards.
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
# scalar-indexed axes, whether they exhaust the stored shape, and its check's
# condition (`nothing` when the access already has a check). A whole row has
# its own shape after the indexed axis, even though Julia writes one index.
struct _JaxEmptyAxisAccess
    axes::Vector{Int}
    scalar::Bool
    held::Union{Nothing,String}
    # Whether the access stays plain until its function is complete.
    noted::Bool
    # Those of `axes` that an index array reads.
    gathered::Vector{Int}
    # Whether nothing but the array's size decides its check (`_jax_end_check!`).
    ends::Bool
end
_JaxEmptyAxisAccess(axes, scalar, held, noted, gathered = Int[]; ends::Bool = false) =
    _JaxEmptyAxisAccess(axes, scalar, held, noted, gathered, ends)
# The form of such an access. `check` says what reports an empty axis beside it:
# an `:index` check, which may move before a branch, a check of the `:length`
# of padded storage, or `:none`. `ends` marks a read of the first or last entry,
# which an array with entries always has (`_jax_end_check!`).
function _jax_access_form(ctx::_JaxContext, axes::Vector{Int}, scalar::Bool, check::Symbol; ends::Bool = false)
    held = _jax_empty_axis_held(ctx)
    held === nothing || return _JaxEmptyAxisAccess(axes, scalar, check === :length ? nothing : held, false; ends)
    ctx.host === nothing && ctx.traced_branches == 0 && _JAX_DATA_REACH[] == 0 || return nothing
    check === :none || return _JaxEmptyAxisAccess(axes, scalar, nothing, true)
    isempty(_JAX_GUARDS) && return _JaxEmptyAxisAccess(axes, scalar, "False", true; ends)
    all(g -> _jax_scope_within(ctx.scope, first(g)), _JAX_GUARDS) || return nothing
    _JaxEmptyAxisAccess(axes, scalar, _jax_check_held(ctx, nothing), false; ends)
end

# Dense rows and ragged rows both index the leading axis. A table with
# rows but no columns still has valid row indices. The first and last of the
# dense rows (`ends`) need no check of their index beside this one.
function _jax_empty_row_access(ctx::_JaxContext, x::_PyVal; ends::Bool = false)
    !x.static && x.T isa Type && x.T <: AbstractVector{<:AbstractArray{<:Number}} || return nothing
    dense = x.origin isa _JaxDenseRows
    _jax_access_form(ctx, [1], false,
                     _jax_group_rows(x) || dense && !isempty(x.extent) ? :length :
                     dense && ends ? :none : :index; ends)
end

# Whether the index `i` of the rows `x` is written as `1`, `begin` or `end`.
# Another index of rows that a `map` in the kernel computes has a check. A
# padded table, such as the rows of the entries a mask selects, can have no row
# though it stores some. In an arm of the kernel, a row's check and so the
# refusal of other JAX on import are older than those of `first` and `last`, and stay.
_jax_end_position(ctx::_JaxContext, x::_PyVal, i::Union{Nothing,_PyVal}) =
    i !== nothing && isempty(x.extent) && i.code in ("1", _jax_dim_code(ctx, x, 1)) &&
        _jax_empty_axis_held(ctx) === nothing

# Scalar indices beside literal colons and written ranges, no index arrays.
function _jax_empty_axis_access(ctx::_JaxContext, x::_PyVal, values, keeps)
    x.origin isa _JaxDenseRows && length(keeps) == 1 && only(keeps) == 0 &&
        return _jax_empty_row_access(ctx, x; ends = _jax_end_position(ctx, x, only(values)))
    (x.static || !(x.T isa Type) || _jax_ragged(x.T) || !(eltype(x.T) <: Number)) &&
        return nothing
    axes = [d for d in eachindex(keeps) if keeps[d] == 0]
    isempty(axes) && return nothing
    all(d -> keeps[d] == 0 || values[d] === nothing, eachindex(keeps)) || return nothing
    _jax_access_form(ctx, axes, length(axes) == length(keeps), isempty(x.extent) ? :index : :length)
end
# A read of the plain array `x` at `parts` with an index array
# among them. JAX cannot trace one from an axis without entries either, unless
# the index array has none. The index check beside it reports the empty axis
# wherever the gather runs, so it needs only the stand-in, in an arm too. A
# mask's positions lie on the axis (`_jax_mask_part`), and a padded array's
# gather has a form of its own (`_jax_gather_result`).
function _jax_empty_gather_access(ctx::_JaxContext, x::_PyVal, parts, values, keeps)
    dense = x.origin isa _JaxDenseRows
    ctx.host === nothing && !x.static && x.T isa Type || return nothing
    dense || isempty(x.extent) && !_jax_ragged(x.T) && eltype(x.T) <: Number || return nothing
    index_array(d) = (i = values[d]; i !== nothing && _jax_is_array(i.T) && eltype(i.T) <: Integer)
    gathered = [d for d in eachindex(parts) if index_array(d) && parts[d] != values[d].code]
    isempty(gathered) && return nothing
    axes = [d for d in eachindex(parts) if keeps[d] == 0 || d in gathered]
    _JaxEmptyAxisAccess(axes, false, nothing, true, gathered)
end
# The gather `v` that is such a read.
function _jax_empty_gather_read(ctx::_JaxContext, x::_PyVal, parts, values, keeps, v::_PyVal)
    access = _jax_empty_gather_access(ctx, x, parts, values, keeps)
    access === nothing || _jax_note_read!(ctx, x, access, parts, v.code)
    v
end
# The write `v` to several dense rows. JAX traces it in a table without rows, but not its gradient.
_jax_empty_gather_target(ctx::_JaxContext, x::_PyVal, parts, values, keeps, v::_PyVal) =
    x.origin isa _JaxDenseRows ?
        _jax_empty_axis_target(v, _jax_empty_gather_access(ctx, x, parts, values, keeps)) : v
# The access whose own check stands in for the index checks beside it on an
# empty axis (`_jax_array_bounds!`): none of a padded array's.
_jax_empty_axis_reports(::Nothing) = nothing
_jax_empty_axis_reports(access::_JaxEmptyAxisAccess) =
    access.held === nothing ? nothing : access

const _JAX_EMPTY_ACCESS = """
def _rk_empty_access(value: Any, valid: ArrayLike, message: str) -> Any:
    # An access to an axis without entries, which JAX cannot trace: `value`
    # stands in for it, and the module raises `message` wherever the access
    # runs (`valid` is false).
    _rk_check(valid, message)
    return value
"""

# The check that `_rk_empty_access` calls. `:nan` and `:checkify` report one
# through `checkify`, which needs our JAX fork. `first`, `last` and the first
# or last row that the kernel computes reach theirs only where the array has no
# entries, which Python knows while JAX traces, so a module with no other check can run
# without the fork until then (`_JAX_WITHOUT_FORK`). Such an access therefore
# leaves the check out here, and `_jax_end_access_report!` adds it once every
# function is translated. Any other check has registered it by then.
_jax_end_check!(ctx::_JaxContext, access::_JaxEmptyAxisAccess) =
    access.ends && _jax_runtime_checks() in (:nan, :checkify) ? "_rk_check" :
        _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
_jax_checks_ends(mod) = haskey(mod.helper_names, :checks_ends)
function _jax_end_access_report!(mod)
    at = findfirst(==(rstrip(_JAX_EMPTY_ACCESS)), mod.helpers)
    at === nothing && return nothing
    if !haskey(mod.helper_names, (:helper, "_rk_check"))
        _jax_rejects(mod) || (mod.helper_names[:checks_ends] = true)
        _jax_module_helper!(mod, "_rk_check", _JAX_CHECK)
    end
    # `_rk_check` stands before the function that calls it.
    check = findfirst(==(rstrip(_JAX_CHECK)), mod.helpers)
    check === nothing || check < at || insert!(mod.helpers, at, popat!(mod.helpers, check))
    nothing
end

# Whether the scalar-indexed axes of `source` all have entries, which Python
# decides while JAX traces.
_jax_empty_axis_nonempty(source::AbstractString, access::_JaxEmptyAxisAccess) =
    access.scalar ? source * ".size != 0" :
        join((source * ".shape[" * string(d - 1) * "] != 0" for d in access.axes), " and ")
_jax_empty_axis_message(@nospecialize(T)) =
    repr("BoundsError: attempt to access an empty axis of " * string(T))

# `code`, the access `access` to the array `source` (of Julia type `T`),
# where its scalar-indexed axes have entries; else `value`, behind the
# access's check where it has one.
function _jax_empty_axis_select(ctx::_JaxContext, source::AbstractString,
                                access::_JaxEmptyAxisAccess, @nospecialize(T),
                                code::AbstractString, value::AbstractString)
    nonempty = _jax_empty_axis_nonempty(source, access)
    access.held === nothing && return _py_conditional(code, nonempty, value)
    _jax_end_check!(ctx, access)
    name = _jax_helper!(ctx, "_rk_empty_access", _JAX_EMPTY_ACCESS)
    message = _jax_empty_axis_message(T)
    _py_conditional(code, nonempty, name * "(" * value * ", " * access.held * ", " * message * ")")
end

# The zero standing in for a read `source[parts]` where a scalar-indexed axis
# is empty: the array's dtype, and the read's shape, which the same parts read
# from zeros with one entry along each indexed axis.
function _jax_empty_axis_zero(source::AbstractString, access::_JaxEmptyAxisAccess, parts; rows::Bool = false)
    dtype = "dtype=" * source * ".dtype"
    access.scalar && return "jnp.zeros((), " * dtype * ")"
    if length(parts) == 1 && !isempty(access.gathered)
        name = match(r"^([A-Za-z_]\w*) - 1$", only(parts))
        shape = name === nothing ? "jnp.shape(" * only(parts) * ")" : name[1] * ".shape"
        # Rows that an index array reads keep their own shape.
        rows && (shape *= " + " * source * ".shape[1:]")
        return "jnp.zeros(" * shape * ", " * dtype * ")"
    end
    length(parts) == 1 && return "jnp.zeros(" * source * ".shape[1:], " * dtype * ")"
    shape = [d in access.axes ? "1" : source * ".shape[" * string(d - 1) * "]"
             for d in eachindex(parts)]
    at = [d in access.gathered ? "0 * " * _py_atom(parts[d]) : d in access.axes ? "0" : parts[d]
          for d in eachindex(parts)]
    "jnp.zeros((" * join(shape, ", ") * ",), " * dtype * ")[" * join(at, ", ") * "]"
end

# Either the row or its length can be used alone. Check the read once in
# its arm and protect both expressions independently, so a nonempty table
# still gathers only what the original expression reads. A group already
# checks the index against its own row count in `_jax_ragged_index`.
function _jax_empty_ragged_row(ctx, x, parts, code, lengths, extent)
    access = _jax_empty_row_access(ctx, x)
    access === nothing && return code, extent
    source = _py_atom(x.code)
    if access.noted
        _jax_note_read!(ctx, x, access, parts, code)
        _jax_note_read!(ctx, _PyVal(lengths, Vector{Int}, false, x.extent), access, parts, extent)
        return code, extent
    end
    if access.held !== nothing
        check = _jax_helper!(ctx, "_rk_check", _JAX_CHECK)
        message = _jax_empty_axis_message(x.T)
        _jax_emit!(ctx, "if " * source * ".shape[0] == 0: " * check * "(" *
                   access.held * ", " * message * ")")
    end
    _jax_empty_axis_entry(source, access, parts, code),
        _jax_empty_axis_entry(_py_atom(lengths), access, parts, extent)
end

# A read whose check is separate: the entry or a zero where an indexed axis
# is empty. This also lets `_jax_entry_before_branch` take a read before a
# guard is defined and leave its check in the arm (`_jax_empty_axis_hoisted`).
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
    access.noted && (_jax_note_read!(ctx, x, access, parts, v.code); return v)
    v.code == _py_atom(x.code) * "[" * join(parts, ", ") * "]" || return v
    source = occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", x.code) ? x.code :
        _jax_bind!(ctx, :indexed, x).code
    read = source * "[" * join(parts, ", ") * "]"
    code = _jax_empty_axis_select(ctx, source, access, x.T, read,
                                  _jax_empty_axis_zero(source, access, parts))
    _PyVal(code, v.T, false, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end
# The entry of the vector `x` at the Python index `at`, for `first` and `last`,
# which check only the length of a padded vector (`_jax_nonempty_check!`), and
# for `findmax` and `findmin`, which have checked the length (`checked`).
function _jax_end_entry(ctx::_JaxContext, x::_PyVal, at::AbstractString; checked::Bool = false)
    v = _PyVal(_py_atom(x.code) * "[" * at * "]", eltype(x.T))
    (x.static || checked && !isempty(x.extent)) && return v
    access = !(eltype(x.T) <: Number) ? _jax_empty_row_access(ctx, x; ends = true) :
        _jax_access_form(ctx, [1], true, isempty(x.extent) && !checked ? :none : :length; ends = true)
    _jax_empty_axis_read(ctx, x, [at], v, access)
end

# The position of a write (`_jax_index` with `target`), carrying its
# empty-axis access where it has one, for `_jax_empty_axis_write`.
_jax_empty_axis_target(v::_PyVal, ::Nothing) = v
_jax_empty_axis_target(v::_PyVal, access::_JaxEmptyAxisAccess) =
    access.noted ? _PyVal(v.code, v.T, v.static, v.extent, v.limit, v.padded, access, v.field_extents) :
                   _PyVal(v.code, v.T, false, v.extent, "", v.padded, access)

# The update `update` of `target` (`A.at[...].set(v)`) at the position
# `indexed`, in its empty-axis form where the position carries one.
function _jax_empty_axis_write(ctx::_JaxContext, target::_PyVal, indexed::_PyVal,
                               update::AbstractString)
    access = indexed.origin
    access isa _JaxEmptyAxisAccess || return update
    source = _py_atom(target.code)
    if access.noted
        kept = source
        if access.held !== nothing
            _jax_end_check!(ctx, access)
            kept = _jax_helper!(ctx, "_rk_empty_access", _JAX_EMPTY_ACCESS) * "(" * source * ", " *
                   access.held * ", " * _jax_empty_axis_message(target.T) * ")"
        end
        _jax_note_access!(ctx, target, source, update,
                          ["(", update, " if " * _jax_empty_axis_nonempty(source, access) * " else " * kept * ")"];
                          checks = access.held !== nothing)
        return update
    end
    _jax_empty_axis_select(ctx, source, access, target.T, update, source)
end

# --- the largest and smallest entry of an array that may be empty --------------------

# A reduction of an array without entries, as `_rk_empty_access` is for an
# access. Any function may take the largest entry of an array, so this check
# has a name of its own: the module does not count it where the number of its
# checks decides how they are reported (`_jax_gather_checks!`,
# `_jax_failures`), and arrays with entries keep their JAX program.
const _JAX_EMPTY_REDUCTION = """
def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -> Any:
    # A reduction of an array without entries, which JAX cannot trace: `value`
    # stands in for it, and the module raises `message` wherever the
    # reduction runs (`valid` is false).
    _rk_check(valid, message)
    return value
"""
# The same where nothing can report it: in a module with `runtime_checks = :nan`
# or `:checkify` and no other check. A check would run its functions through
# `checkify`, which changes their programs for arrays with entries and needs
# our JAX fork, so there JAX's trace of an empty array stops, as `jnp.max` does.
const _JAX_EMPTY_REDUCTION_STOPS = """
def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -> Any:
    # A reduction of an array without entries, which JAX cannot trace. This
    # module has no runtime check, so nothing would report it later.
    raise ValueError(message)
"""
# Which of the two the module's helper is, once all its functions are
# translated: any of them may bring a check, in any order.
function _jax_empty_reduction_report!(mod)
    haskey(mod.helper_names, (:helper, "_rk_empty_reduction")) || return nothing
    if _jax_runtime_checks() in (:nan, :checkify) && !_jax_checkified(mod)
        replace!(mod.helpers, rstrip(_JAX_EMPTY_REDUCTION) => rstrip(_JAX_EMPTY_REDUCTION_STOPS))
    else
        _jax_module_helper!(mod, "_rk_check", _JAX_CHECK)
    end
    nothing
end
function _jax_empty_reduction!(ctx::_JaxContext, value::AbstractString, held::AbstractString,
                               message::AbstractString)
    name = _jax_helper!(ctx, "_rk_empty_reduction", _JAX_EMPTY_REDUCTION)
    name * "(" * value * ", " * held * ", " * repr(message) * ")"
end

# `reduce(operand)`, `jnp.max` or `jnp.min` of the entries of the plain device
# array `x`, in the form that JAX can trace without entries. As for a read,
# code that runs wherever its function does keeps the call until that is complete.
function _jax_extremum(ctx::_JaxContext, x::_PyVal, reduce::AbstractString, operand::AbstractString)
    code = reduce * "(" * operand * ")"
    !x.static && _jax_is_array(x.T) || return code
    access = _jax_access_form(ctx, Int[], true, :none)
    access === nothing && return code
    named = occursin(r"^[A-Za-z_]\w*$", operand)
    array = named ? operand : _jax_fresh(ctx, :entries)
    form = " if " * array * ".size != 0 else " *
        _jax_empty_reduction!(ctx, "jnp.zeros((), dtype=" * array * ".dtype)", access.held,
                              "reducing over an empty collection is not allowed") * ")"
    pieces = named ? ["(", code, form] :
        ["(lambda " * array * ": " * reduce * "(" * array * ")" * form * "(", operand, ")"]
    access.noted || return join(pieces)
    _jax_note_access!(ctx, x, operand, code, pieces; checks = true)
    code
end

# The position from one of an extreme entry of the vector `x`, from `code`, its
# position from zero, for `argmax` and `argmin`. An `x` without entries raises
# `message` where the code runs, and JAX cannot trace `code` for it.
function _jax_extreme_position(ctx::_JaxContext, x::_PyVal, code::AbstractString, message::AbstractString)
    access = ctx.traced_branches > 0 || x.static || !isempty(x.extent) ? nothing :
        _jax_access_form(ctx, Int[], true, :none)
    if access === nothing
        n = _jax_function_call(ctx, length, [x])
        _jax_call(ctx, _runtime_check, [_jax_call(ctx, >, [n, _jax_literal(0)]),
                                        _PyVal(repr(message), ArgumentError)])
        return ctx.traced_branches > 0 ? _py_conditional(code * " + 1", "len(" * x.code * ")", "1") : code * " + 1"
    end
    # The function can still raise, for `_jax_reduction_entries`.
    ctx.mod.trace_raises += 1
    pieces = ["(", code, " if len(" * x.code * ") != 0 else " *
              _jax_empty_reduction!(ctx, "0", access.held, message) * ")"]
    access.noted || return join(pieces) * " + 1"
    _jax_note_access!(ctx, x, x.code, code, pieces; checks = true)
    code * " + 1"
end

# --- accesses of code that runs wherever its function does --------------------------

# Note the read `code` of `x` at `parts`: its form in the complete function.
function _jax_note_read!(ctx::_JaxContext, x::_PyVal, access::_JaxEmptyAxisAccess, parts,
                         code::AbstractString)
    source = _py_atom(x.code)
    index = "[" * join(parts, ", ") * "]"
    code == source * index || return nothing
    named = occursin(r"^[A-Za-z_]\w*(?:\[\d+\])*$", source)
    array = named ? source : _jax_fresh(ctx, :indexed)
    zero = _jax_empty_axis_zero(array, access, parts; rows = x.origin isa _JaxDenseRows)
    if access.held !== nothing
        _jax_end_check!(ctx, access)
        zero = _jax_helper!(ctx, "_rk_empty_access", _JAX_EMPTY_ACCESS) * "(" * zero * ", " *
               access.held * ", " * _jax_empty_axis_message(x.T) * ")"
    end
    # In another function inside this one the name may be a tuple's.
    nonempty = length(parts) == 1 ? "len(" * array * ") != 0" : _jax_empty_axis_nonempty(array, access)
    form = " if " * nonempty * " else " * zero
    _jax_note_access!(ctx, x, source, code, named ? ["(", code, form, ")"] :
        ["(lambda " * array * ": " * array * index * form * ")(", source, ")"]; checks = access.held !== nothing)
end
# A row of a `:chains` module is no array, and has no size to ask for. A table of rows is one.
function _jax_note_access!(ctx::_JaxContext, x::_PyVal, source::AbstractString, code::AbstractString,
                           pieces::Vector{String}; checks::Bool = false)
    ctx.mod.layout === :chains && !isempty(x.extent) && !(x.origin isa _JaxDenseRows) && return nothing
    noted = ctx.scope.noted_accesses
    checks || !haskey(noted, code) || return nothing
    noted[code] = (; source = String(source), pieces)
    nothing
end

# The lines of the complete function whose outermost scope is `scope`, with each
# noted access in its form: `(x[0] if len(x) != 0 else jnp.zeros((), dtype=x.dtype))`.
function _jax_closed_lines(scope::_JaxScope, lines::Vector{String})
    isempty(scope.noted_accesses) && return lines
    # By the name or bracket they begin with, the longest first.
    starts = Dict{String,Vector{String}}()
    for code in keys(scope.noted_accesses)
        push!(get!(Vector{String}, starts, match(r"^\w+|^.", code).match), code)
    end
    foreach(codes -> sort!(codes; by = ncodeunits, rev = true), values(starts))
    String[_jax_with_forms(scope.noted_accesses, starts, line, typemax(Int)) for line in lines]
end
const _PY_ACCESS_START = Regex(_PY_QUOTED.pattern * raw"|(?<![\w.])(?:[A-Za-z_]\w*|\()")
# `text` with each noted access shorter than `below` in its form.
function _jax_with_forms(noted, starts, text::AbstractString, below::Int)
    out = IOBuffer()
    copied, from = 1, 1
    while (m = match(_PY_ACCESS_START, text, from)) !== nothing
        rest = SubString(text, m.offset)
        codes = get(starts, m.match, nothing)
        k = codes === nothing ? nothing :
            findfirst(code -> ncodeunits(code) < below && startswith(rest, code), codes)
        from = m.offset + ncodeunits(m.match)
        k === nothing && continue
        code = codes[k]
        (; source, pieces) = noted[code]
        after = SubString(rest, ncodeunits(code) + 1)
        # An arm of the function has given it its form already.
        startswith(after, " if " * source * ".s") && continue
        print(out, SubString(text, copied, prevind(text, m.offset)))
        foreach(piece -> print(out, _jax_with_forms(noted, starts, piece, ncodeunits(code))), pieces)
        copied = from = m.offset + ncodeunits(code)
    end
    copied == 1 && return String(text)
    print(out, SubString(text, copied))
    String(take!(out))
end
