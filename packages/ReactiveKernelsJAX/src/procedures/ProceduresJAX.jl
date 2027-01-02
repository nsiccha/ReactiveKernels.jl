"""
    ReactiveKernelsJAX.ProceduresJAX

A [`Procedure`](@ref ReactiveKernels.Procedures.Procedure) as one Python
function that JAX can `jit` and `vmap`: [`jax_function`](@ref), with the few
lines every such function needs in [`jax_prelude`](@ref).

JAX runs no statements. A branch is `jax.lax.cond` or `jax.lax.switch`, a
counted loop `jax.lax.fori_loop`, a `while` `jax.lax.while_loop` and a loop
whose passes are independent `jax.vmap`, each over the names the step threads,
so this printer does not use the walk of the targets that run one statement
after another. It reads what `Procedures` exports, and how the
passes of a loop touch an array.
"""
module ProceduresJAX

using ..Procedures
import ..Procedures: NOT_YET, PERHAPS, _after_replacing, _touching
import ..Procedures: first_blanks, waiting_phases, _count_site, _least_count
import ..ReactiveKernelsJAX: _JAX_ANY_ACTIVE, _any_of, _each, _sum_of, _symbol_haskey, _symbol_in, _unique, _vector, _zip
import ..ReactiveKernelsJAX: Emission, JAXTarget, jax_driver

export jax_function, jax_prelude, jax_static, jax_driver

const TAB = "    "
const CALLEES, CARRIED, STATE, PASS = "callees", "carried", "state", "iteration"
const PYTHON_KEYWORDS = split("""False None True and as assert async await break class continue def del elif
    else except finally for from global if import in is lambda nonlocal not or pass raise return try while
    with yield""")
# No name of a procedure takes one of these: Python's own, and what a printed
# function reads by name. The helpers of the prelude start with an
# underscore, which no spelling does.
const RESERVED = Set{String}([PYTHON_KEYWORDS; "jax"; "jnp"; "np"; "checkify"; "ValueError"; CALLEES; CARRIED; STATE; PASS])

const DTYPES = Dict{Type,String}(Bool => "bool_", Int8 => "int8", Int16 => "int16", Int32 => "int32",
    Int64 => "int64", UInt8 => "uint8", UInt16 => "uint16", UInt32 => "uint32", UInt64 => "uint64",
    Float16 => "float16", Float32 => "float32", Float64 => "float64",
    ComplexF32 => "complex64", ComplexF64 => "complex128")

"""
    jax_prelude(; x64 = true) -> String

The start of a Python module that holds functions printed by
[`jax_function`](@ref): the imports and a few helpers.

- `_read_slice(array, axis, position)` and `_replace_slice(array, axis,
  position, value)`: one slice read or replaced, with `axis` and `position`
  counted from zero. JAX traces a loop body that never runs and cannot trace
  an index into an axis without entries, so there the read is zeros and the
  replacement changes nothing. With several positions and the slices for
  them, stacked along `axis`, `_replace_slice` replaces them all.
- `_slices(array, axis, start, stop)` and `_replace_slices(array, axis, start,
  stop, values)`: the slices that the passes of a map have each for itself.
  Positions the array does not have and slices of another shape raise
  `ValueError`: both are known while JAX traces.
- `_static(value, name)`: a static input as a Python integer; a traced value
  is refused by name.
- `_check(valid, message, site)`: a check outside every branch and loop. A
  value JAX knows while it traces is decided at once and raises
  `ValueError(message)`; any other is carried as `_check_traced` carries it.
- `_check_traced(valid, message, site)`: `checkify.debug_check`. A function run
  through `jax.experimental.checkify.checkify` returns the first failure with
  its result; without it nothing reports the failure. `site` is the number of
  the failure in `error_sites(procedure)`, and the host reads it as
  `error.get_exception().kwargs["site"]`.
- `_check_passes(error)`: the error value of a map among other steps, with one
  entry for each pass, as one check of the function around the map. The host
  reads it back as `error.get_exception().kwargs["error"]`.
- `_start(body, first, state)`: the state that a loop starts with, where a pass
  makes an array before anything reads it: zeros of the shape a pass gives it, in
  place of `None`.
- `_seldom(condition, yes, no, operands...)`: the `jax.lax.cond` of a branch
  marked `:seldom`. A batch runs `yes` only where some lane takes it.

`x64` turns on JAX's 64-bit mode, which `Float64` and `Int64` values need.
"""
jax_prelude(; x64::Bool = true) = PRELUDE_IMPORTS * (x64 ? PRELUDE_X64 : "") * "\n\n" * STATIC_HELPER * PRELUDE_HELPERS

const PRELUDE_IMPORTS = """
    import functools

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import checkify
    """
const PRELUDE_X64 = "\njax.config.update(\"jax_enable_x64\", True)\n"
const STATIC_HELPER = """
    def _static(value, name):
        \"\"\"A static input: a Python integer while JAX traces, never a traced value.\"\"\"
        import operator
        if isinstance(value, jax.core.Tracer):
            raise TypeError(f"`{name}` is static: pass a Python integer, outside the traced "
                            "arguments of jax.jit (static_argnames) and the batch of jax.vmap")
        return operator.index(value)
    """
const PRELUDE_HELPERS = """


    def _check_traced(valid, message, site):
        \"\"\"A check carried to where the function runs. `checkify.checkify`
        reports its failure, numbered `site`; without it nothing does. A run that is
        not compiled gives a NumPy truth value, which `checkify` does not take.\"\"\"
        checkify.debug_check(jnp.asarray(valid), message.replace("{", "{{").replace("}", "}}"), site=jnp.int32(site))


    def _check(valid, message, site):
        \"\"\"A check outside every branch and loop: decided at once when JAX
        knows the value while it traces, carried otherwise.\"\"\"
        if isinstance(valid, jax.core.Tracer):
            _check_traced(valid, message, site)
        elif not valid:
            raise ValueError(message)


    def _check_passes(error):
        \"\"\"The failures of the passes of a map, as one check that holds the
        error value of every pass. It is a `check`, not a `debug_check`: a callee
        may have failed in a way its author does not let pass unreported.\"\"\"
        if jax.tree.leaves(error):
            # `Error.has_error`, which no JAX release has yet.
            failed = functools.reduce(jnp.logical_or, error._pred.values())
            checkify.check(jnp.logical_not(jnp.any(failed)), "{error}", error=error)


    def _read_slice(array, axis, position):
        \"\"\"The slice of `array` at `position` along `axis`, both counted from zero.
        JAX cannot trace an index into an axis without entries. No position is
        in range there, which the check before this call reports: the slice is zeros.\"\"\"
        if array.shape[axis] == 0:
            return jnp.zeros(array.shape[:axis] + array.shape[axis + 1:], array.dtype)
        return array[(slice(None),) * axis + (position,)]


    def _replace_slice(array, axis, position, value):
        \"\"\"`array` with the slice at `position` along `axis` replaced by `value`;
        `array` itself where the axis has no entries.\"\"\"
        if array.shape[axis] == 0:
            return array
        return array.at[(slice(None),) * axis + (position,)].set(value)


    def _no_slice(array, axis, dtype):
        \"\"\"The position and the slice of a pass that replaces none: behind the
        last slice, where `_replace_some_slices` writes nothing.\"\"\"
        shape = array.shape[:axis] + array.shape[axis + 1:]
        return jnp.asarray(array.shape[axis], dtype), jnp.zeros(shape, array.dtype)


    def _replace_some_slices(array, axis, positions, values):
        \"\"\"`array` with the slices at `positions` along `axis` replaced, but for
        the passes that replaced none.\"\"\"
        if array.shape[axis] == 0:
            return array
        return array.at[(slice(None),) * axis + (positions,)].set(values, mode="drop")


    def _add_to_slice(array, axis, position, value):
        \"\"\"`array` with `value` added to the slice at `position` along `axis`.
        After a map both have one entry for each pass, several of which may add
        to one slice; behind the last slice, where `_no_slice` is, nothing is added.\"\"\"
        if array.shape[axis] == 0:
            return array
        return array.at[(slice(None),) * axis + (position,)].add(value, mode="drop")


    def _passes(array, axis, start, stop):
        \"\"\"The index of the slices `start:stop` of `array` along `axis`.\"\"\"
        if start < stop and not (0 <= start and stop <= array.shape[axis]):
            raise ValueError($(repr(SLICE_RANGE.message)))
        return (slice(None),) * axis + (slice(start, max(start, stop)),)


    def _start(body, first, state):
        \"\"\"The state a loop starts with: `state`, with zeros in place of `None`.
        Such a value is made by every pass before it is read, so only its shape
        matters. That is the shape `body` gives it, which JAX finds without a run.\"\"\"
        def filled(given, made):
            if given is not None:
                return given
            return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), made)
        made = jax.eval_shape(body, first, state)
        return tuple(map(filled, state, made)) if isinstance(state, tuple) else filled(state, made)


    def _slices(array, axis, start, stop):
        \"\"\"The slices `start:stop` of `array` along `axis`, one for each pass of a map.\"\"\"
        return array[_passes(array, axis, start, stop)]


    def _replace_slices(array, axis, start, stop, values):
        \"\"\"`array` with the slices `start:stop` along `axis` replaced by `values`,
        which are the result where they are all it has.\"\"\"
        index = _passes(array, axis, start, stop)
        if values.shape != array.shape[:axis] + (max(stop - start, 0),) + array.shape[axis + 1:]:
            raise ValueError($(repr(SLICE_AXES.message)))
        return values if values.shape == array.shape else array.at[index].set(values)
    """ * "\n\n" * replace(rstrip(_JAX_ANY_ACTIVE), "_rk_any_active" => "_any_active") * """


    def _seldom(predicate, yes, no, *operands):
        \"\"\"`jax.lax.cond` for a branch that is seldom taken. A batch would run both
        arms for every lane; here `yes` runs only where some lane takes it.\"\"\"
        return jax.lax.cond(_any_active(predicate), lambda *x: jax.lax.cond(predicate, yes, no, *x), no, *operands)
    """

# A branch between truth values whose arms check nothing but reductions of
# arrays without entries. Only tracing tells whether an arm reaches one, as the
# array may be computed in the arm. So while both arms run, each kernel is a
# copy of itself (`_by_arms`) that raises `_NoEntries` there, and has caches of
# its own in JAX. An arm that ends has checked nothing, and either is selected.
const SELECTED_HELPER = """
_BOTH_ARMS = _ContextVar("both_arms", default=False)

class _NoEntries(Exception):
    pass

def _by_arms(kernel, kernel_in_both):
    return lambda *x, **named: (kernel_in_both if _BOTH_ARMS.get() else kernel)(*x, **named)

def _selected(condition, yes, no, *operands):
    \"\"\"`jnp.where` of the results of both arms, or `jax.lax.cond` where an arm
    reduces an array without entries, which is an error only if it is taken.\"\"\"
    token = _BOTH_ARMS.set(True)
    try:
        arms = yes(*operands), no(*operands)
    except _NoEntries:
        arms = None
    finally:
        _BOTH_ARMS.reset(token)
    if arms is None:
        return jax.lax.cond(condition, yes, no, *operands)
    return jax.tree.map(lambda a, b: jnp.where(condition, a, b), *arms)
"""
# These names in a module whose function `name` may have one of them: the
# function is defined last, and would take the place of the helper.
_beside(helper::AbstractString, name) = helper == String(name) ? helper * "_2" : String(helper)
selected_names(text::AbstractString, name) =
    replace(text, r"\b_(?:BOTH_ARMS|NoEntries|by_arms|selected)\b" => helper -> _beside(helper, name))

# --- names and constants ----------------------------------------------------------

# `numbered` counts the failure sites of the steps printed so far, in the
# order of `error_sites`; `site` is that count before the current step.
# `failing` counts what is printed that can fail while the function runs.
# `returns_error` says that the function returns the error value of its one map,
# whose Python name is then `error`. `total` holds the callees that neither
# check anything nor loop, and `reducing` those of them that check a reduction
# of an array without entries (`_selected` in `SELECTED_HELPER`).
mutable struct Printer
    const procedure::Procedure
    const names::Dict{Symbol,String}
    # Each callee's Python name. `String` values would be converted in
    # `setindex!`, with a method that CategoricalArrays extends.
    const functions::IdDict{Any,Any}
    const used::Set{String}
    numbered::Int
    site::Int
    failing::Int
    returns_error::Bool
    error::String
    const total::Vector{Callee}
    const reducing::Vector{Callee}
end

# Where a step is printed: inside a branch or loop JAX traces every value,
# and `unsized` holds the names whose value is a reserve without sizes, each
# with the name that was reserved. In the body of a map, a name in `own` stands
# for the slice that the pass has of an array, by the array's Python name, and
# a name in `written` is an array whose slice the pass returns, by the Python
# names of the position and the slice. `replaced` holds those of them that the
# steps before have replaced: a read then gives that slice back.
struct Scope
    traced::Bool
    unsized::Dict{Symbol,Symbol}
    own::Dict{Symbol,String}
    written::Dict{Symbol,Tuple{String,String}}
    replaced::Set{Symbol}
end
Scope() = Scope(false, Dict{Symbol,Symbol}(), Dict{Symbol,String}(), Dict{Symbol,Tuple{String,String}}(), Set{Symbol}())

_refuse(w::Printer, parts...) = throw(ProcedureError("procedure `", w.procedure.name, "`: ", parts...))

# A name's own spelling where that is a plain identifier, else its word
# characters behind a marker, as the Julia printer spells it.
function _spelling(name::Symbol)
    text = String(name)
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$", text) ? text : "v_" * replace(text, r"[^A-Za-z0-9_]" => "_")
end

function _fresh!(w::Printer, base::AbstractString)
    candidate, k = String(base), 1
    while candidate in w.used
        k += 1
        candidate = string(base, "_", k)
    end
    push!(w.used, candidate)
    candidate
end

_id(w::Printer, name::Symbol) = w.names[name]
_ids(w::Printer, names) = String[w.names[n] for n in names]
_emit(out, indent, parts...) = push!(out, string(indent, parts...))
# Several values after `return` or before `=`, and as one argument.
_listed(items) = isempty(items) ? "()" : join(items, ", ")
_packed(items) = length(items) == 1 ? only(items) : "(" * join(items, ", ") * ")"

function _quoted(text::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in text
        if c == '\\' || c == '"'
            print(io, '\\', c)
        elseif c == '\n'
            print(io, "\\n")
        elseif isprint(c)
            print(io, c)
        else
            print(io, "\\U", string(UInt32(c); base = 16, pad = 8))
        end
    end
    print(io, '"')
    String(take!(io))
end

function _dtype(w::Printer, @nospecialize(T))
    haskey(DTYPES, T) || _refuse(w, "JAX has no element type for ", T)
    "jnp." * DTYPES[T]
end

function _float(x::AbstractFloat)
    isnan(x) && return "jnp.nan"
    isinf(x) && return x > 0 ? "jnp.inf" : "-jnp.inf"
    x isa Float32 ? String(chopsuffix(replace(repr(x), "f" => "e"), "e0")) : repr(Float64(x))
end
# A constant of exactly its Julia type: a bare Python number would take the
# type of whatever it meets.
function _constant(w::Printer, value)
    value isa Bool && return value ? "True" : "False"
    text = value isa AbstractFloat ? _float(value) :
        value isa Complex ? string("complex(", _float(real(value)), ", ", _float(imag(value)), ")") : string(value)
    string(_dtype(w, typeof(value)), "(", text, ")")
end

# --- steps ------------------------------------------------------------------------

function _print!(w::Printer, out, indent, scope::Scope, block::Vector{Step}, live, known)
    for (s, l, k) in _zip(block, live, known)
        w.site = w.numbered
        w.numbered += length(sites(s))
        _print!(w, out, indent, scope, s, l, k)
    end
end

# A reserve without sizes cannot enter a carried tuple.
function _sized(w::Printer, scope::Scope, names, place)
    for n in names
        origin = get(scope.unsized, n, nothing)
        origin === nothing || _refuse(w, "the reserved `", origin, "` is carried by ", place,
            " and has no sizes; JAX needs `Reserve(:", origin, "; like = …)` or `Reserve(:", origin, "; size = …)`")
    end
end
_written!(scope::Scope, names) = _each(n -> delete!(scope.unsized, n), names)

# The first failure site of the current step.
function _check!(w::Printer, out, indent, scope::Scope, condition, site::ErrorSite)
    w.failing += 1
    _emit(out, indent, scope.traced ? "_check_traced(" : "_check(", condition, ", ", _quoted(site.message),
        ", site=", w.site + 1, ")")
end
# Shapes are known while JAX traces, so a check of them is plain Python.
function _require!(out, indent, failed, site::ErrorSite)
    _emit(out, indent, "if ", failed, ":")
    _emit(out, indent * TAB, "raise ValueError(", _quoted(site.message), ")")
end

function _print!(w::Printer, out, indent, scope::Scope, s::Call, live, known)
    if s.callee isa Mapped
        lengths = [_id(w, n) * ".shape[-1]" for (n, flag) in _zip(s.inputs, s.callee.mapped) if flag]
        length(lengths) > 1 && _require!(out, indent, "not " * join(lengths, " == "), MAPPED_LENGTHS)
        _require!(out, indent, first(lengths) * " < 1", MAPPED_EMPTY)
    end
    w.failing += 1
    _emit(out, indent, _listed(_ids(w, s.outputs)), " = ", w.functions[s.callee]::String, "(", join(_ids(w, s.inputs), ", "), ")")
    _written!(scope, s.outputs)
end

function _assign!(w::Printer, out, indent, scope::Scope, destinations, sources)
    origins = [get(scope.unsized, n, nothing) for n in sources]
    moves = [(d, n) for (d, n) in _zip(destinations, sources) if d !== n]
    isempty(moves) || _emit(out, indent, join(_ids(w, first.(moves)), ", "), " = ", join(_ids(w, last.(moves)), ", "))
    for (d, origin) in _zip(destinations, origins)
        origin === nothing ? delete!(scope.unsized, d) : (scope.unsized[d] = origin)
    end
end
# A parallel assignment is one Python statement. `Copy` asks for storage of
# its own, which every JAX value has.
_print!(w::Printer, out, indent, scope::Scope, s::Assign, live, known) =
    _assign!(w, out, indent, scope, s.destinations, s.sources)
_print!(w::Printer, out, indent, scope::Scope, s::Copy, live, known) =
    _assign!(w, out, indent, scope, (s.destination,), (s.source,))

function _print!(w::Printer, out, indent, scope::Scope, s::Literal, live, known)
    T = type_of(w.procedure, s.destination)
    # A size may read an integer literal, and JAX does not know a `jnp` number while it traces.
    text = _constant(w, convert(T, s.value))
    _emit(out, indent, _id(w, s.destination), " = ", T <: Integer && T !== Bool ? replace(text, "jnp." => "np.") : text)
    _written!(scope, (s.destination,))
end

# A value of type `T` to be written before it is read; `nothing` where an
# array in it has no sizes.
function _placeholder(w::Printer, @nospecialize(T))
    T <: Number && return _constant(w, zero(T))
    T <: Array && return nothing
    parts = _vector(F -> _placeholder(w, F), Union{Nothing,String}, fieldtypes(T))
    _any_of(isnothing, parts) && return nothing
    T <: Tuple && return "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    "{" * join((_quoted(String(n)) * ": " * part for (n, part) in _zip(fieldnames(T), parts)), ", ") * "}"
end

_size_entry(w::Printer, entry) = entry isa Int ? string(entry) :
    entry isa Pair ? string(_id(w, first(entry)), ".shape[", last(entry) - 1, "]") : _id(w, entry)

function _print!(w::Printer, out, indent, scope::Scope, s::Reserve, live, known)
    T = type_of(w.procedure, s.destination)
    origin = s.like === nothing ? nothing : get(scope.unsized, s.like, nothing)
    value = if T <: Number
        _constant(w, zero(T))
    elseif s.like !== nothing
        origin !== nothing ? nothing :
            T <: Array ? "jnp.zeros_like(" * _id(w, s.like) * ")" : "jax.tree.map(jnp.zeros_like, " * _id(w, s.like) * ")"
    elseif s.size !== nothing
        entries = [_size_entry(w, entry) for entry in s.size]
        string("jnp.zeros((", join(entries, ", "), length(entries) == 1 ? ",)" : ")", ", ", _dtype(w, eltype(T)), ")")
    else
        _placeholder(w, T)
    end
    _emit(out, indent, _id(w, s.destination), " = ", something(value, "None"))
    value === nothing ? (scope.unsized[s.destination] = something(origin, s.destination)) : _written!(scope, (s.destination,))
end

# The index of a slice step as JAX compares it, its range check, and its
# zero-based position. A narrow index is widened: a shape would not fit it.
function _position!(w::Printer, out, indent, scope::Scope, s::Union{ReadSlice,ReplaceSlice})
    index, origin = _id(w, s.index), s.origin
    sizeof(type_of(w.procedure, s.index)) < 4 && (index = "jnp.int32(" * index * ")")
    extent = string(_id(w, s.array), ".shape[", s.dimension - 1, "]")
    below = origin == 0 ? "$index < $extent" : origin == 1 ? "$index <= $extent" :
        origin > 0 ? "$index < $extent + $origin" : "$index < $extent - $(-origin)"
    _check!(w, out, indent, scope, "($index >= $origin) & ($below)", SLICE_RANGE)
    origin == 0 ? index : origin > 0 ? "$index - $origin" : "$index + $(-origin)"
end
# The shape of one slice of `array`, which has `rank` axes.
function _slice_shape(array, rank::Int, dimension::Int)
    dimension == 1 && return array * ".shape[1:]"
    dimension == rank && return array * ".shape[:-1]"
    string(array, ".shape[:", dimension - 1, "] + ", array, ".shape[", dimension, ":]")
end

function _print!(w::Printer, out, indent, scope::Scope, s::ReadSlice, live, known)
    haskey(scope.own, s.array) && return _assign!(w, out, indent, scope, (s.destination,), (s.array,))
    if s.array in scope.replaced
        _emit(out, indent, _id(w, s.destination), " = ", last(scope.written[s.array]))
        return _written!(scope, (s.destination,))
    end
    position = _position!(w, out, indent, scope, s)
    _emit(out, indent, _id(w, s.destination), " = _read_slice(", _id(w, s.array), ", ", s.dimension - 1, ", ", position, ")")
    _written!(scope, (s.destination,))
end

# `in_place` says where storage may be reused. A JAX array is a value, and
# XLA decides that for itself.
function _print!(w::Printer, out, indent, scope::Scope, s::ReplaceSlice, live, known)
    array, value = get(scope.own, s.array, _id(w, s.array)), _id(w, s.value)
    rank = ndims(type_of(w.procedure, s.array))
    position = haskey(scope.own, s.array) ? nothing : _position!(w, out, indent, scope, s)
    rank == 1 || _require!(out, indent, "jnp.shape($value) != " * _slice_shape(array, rank, s.dimension), SLICE_AXES)
    if position === nothing
        s.add || return _assign!(w, out, indent, scope, (s.array,), (s.value,))
        return _emit(out, indent, _id(w, s.array), " = ", _id(w, s.array), " + ", value)
    end
    if haskey(scope.written, s.array)
        push!(scope.replaced, s.array)
        return _emit(out, indent, join(scope.written[s.array], ", "), " = ", position, ", ", value)
    end
    _emit(out, indent, _id(w, s.destination), s.add ? " = _add_to_slice(" : " = _replace_slice(", array, ", ", s.dimension - 1, ", ", position, ", ", value, ")")
    _written!(scope, (s.destination,))
end

function _print!(w::Printer, out, indent, scope::Scope, s::Positive, live, known)
    count = _id(w, s.count)
    _check!(w, out, indent, scope, count * " >= 0", REPEAT_COUNT)
    _emit(out, indent, _id(w, s.destination), " = ", count, " > 0")
    _written!(scope, (s.destination,))
end

_print!(w::Printer, out, indent, scope::Scope, s::Check, live, known) =
    _check!(w, out, indent, scope, _id(w, s.condition), s.site)

# --- branches and loops -------------------------------------------------------------

# The names the statements printed for a block assign in the Python function
# that holds them. One of these that the block reads first has to come in as
# a parameter: Python reads a name a function assigns as its own local.
_bound(s::Step, live) = writes(s)
_bound(s::Union{If,Switch}, live) = joined(s, live)
_bound(s::Repeat, live) = s.next === nothing ? joined(s, live) : push!(joined(s, live), s.next)
_bound(s::While, live) = last(while_state(s, live))
function _bound(block::Vector{Step}, live)
    found = Set{Symbol}()
    foreach((s, l) -> union!(found, _bound(s, l)), block, live)
    found
end

function _inside(scope::Scope, parameters)
    inner = Scope(true, copy(scope.unsized), copy(scope.own), copy(scope.written), copy(scope.replaced))
    _written!(inner, parameters)
    inner
end

# The arms of a branch as Python functions of the same operands, each
# returning the names the branch joins: `label(k)` names the function of arm
# `k`, and an arm with no step is a lambda. For an array whose slice the pass
# of a map returns, an arm returns the position and the slice instead.
function _arms!(label, w::Printer, out, indent, scope::Scope, s::Union{If,Switch}, live, known, place)
    returned = filter(n -> haskey(scope.written, n), joined(s, live))
    results, arms = setdiff(joined(s, live), returned), blocks(s)
    tops = [isempty(arm) ? live.after : first(live.inner[k]).before for (k, arm) in enumerate(arms)]
    operands = sort!(collect(setdiff(union((intersect(_bound(arm, live.inner[k]), tops[k]) for (k, arm) in enumerate(arms))...), returned)))
    given = String[_ids(w, results); (part for n in returned for part in scope.written[n])...]
    everywhere = Set(returned)
    _sized(w, scope, operands, place)
    parameters = join(_ids(w, operands), ", ")
    functions = map(enumerate(arms)) do (k, arm)
        if isempty(arm) && isempty(returned)
            _sized(w, scope, setdiff(results, operands), place)
            return string("lambda", isempty(operands) ? "" : " ", parameters, ": ",
                isempty(results) ? "None" : _packed(_ids(w, results)))
        end
        name = _fresh!(w, label(k))
        _emit(out, indent, "def ", name, "(", parameters, "):")
        inner, lines = _inside(scope, operands), length(out)
        isempty(arm) || _print!(w, out, indent * TAB, inner, arm, live.inner[k], known.inner[k])
        intersect!(everywhere, inner.replaced)
        for n in returned
            _any_of(t -> first(t) isa ReplaceSlice, _touching(arm, n)) && continue
            step = first(t for block in arms for (t, _) in _touching(block, n) if t isa ReplaceSlice)
            T = type_of(w.procedure, step.index)
            _emit(out, indent * TAB, join(scope.written[n], ", "), " = _no_slice(", _id(w, n), ", ", step.dimension - 1, ", ",
                _dtype(w, sizeof(T) < 4 ? Int32 : T), ")")
        end
        _sized(w, inner, results, place)
        isempty(given) ? length(out) == lines && _emit(out, indent * TAB, "pass") :
            _emit(out, indent * TAB, "return ", _listed(given))
        name
    end
    union!(scope.replaced, everywhere)
    results, given, operands, functions
end

# Whether both arms of a branch may run and one result be selected. That is so
# for a truth value such as `a && b`, with arms that check nothing and do not
# loop. `jax.vmap` runs both arms of a `jax.lax.cond` too, and compiles longer:
# it gives every operand to every lane, and selects the operands as well, for a
# gradient that stays finite. No gradient passes through a truth value.
_total(w::Printer, block) = all(s -> _total(w, s), block)
_total(w::Printer, s::Step) = false
_total(w::Printer, s::Union{Assign,Copy,Literal}) = true
_total(w::Printer, s::Call) = any(c -> c === s.callee, w.total)
_total(w::Printer, s::If) = all(arm -> _total(w, arm), blocks(s))
_reduces(w::Printer, block) = any(s -> _reduces(w, s), block)
_reduces(w::Printer, s::Step) = false
_reduces(w::Printer, s::Call) = any(c -> c === s.callee, w.reducing)
_reduces(w::Printer, s::If) = any(arm -> _reduces(w, arm), blocks(s))
function _selects(w::Printer, scope::Scope, s::If, live)
    results = joined(s, live)
    !isempty(results) && !any(n -> haskey(scope.written, n), results) &&
        all(n -> type_of(w.procedure, n) === Bool, results) && _total(w, s)
end

function _print!(w::Printer, out, indent, scope::Scope, s::If, live, known)
    condition = _id(w, s.condition)
    results, given, operands, functions = _arms!(w, out, indent, scope, s, live, known, "the branch on `$(s.condition)`") do k
        (k == 1 ? "when_" : "unless_") * condition
    end
    if s.mark === :only_saves_work
        # The first arm may run where the condition is false, so it always does.
        _emit(out, indent, isempty(given) ? "" : _listed(given) * " = ", "(", functions[1], ")(", join(_ids(w, operands), ", "), ")")
        return _written!(scope, results)
    elseif s.mark === nothing && _selects(w, scope, s, live)
        if _reduces(w, s)
            helper = "_selected" in w.used ? "_selected_2" : "_selected"
            _emit(out, indent, _listed(given), " = ", helper, "(", join([condition; functions; _ids(w, operands)], ", "), ")")
            return _written!(scope, results)
        end
        values = [isempty(arm) ? _packed(given) : string(f, "(", join(_ids(w, operands), ", "), ")")
                  for (arm, f) in _zip(blocks(s), functions)]
        text = length(given) == 1 ? "jnp.where(" * join([condition; values], ", ") * ")" :
            "(jnp.where($condition, *arms) for arms in zip(" * join(values, ", ") * "))"
        _emit(out, indent, _listed(given), " = ", text)
        return _written!(scope, results)
    end
    call = (s.mark === :seldom ? "_seldom(" : "jax.lax.cond(") * join([condition; functions; _ids(w, operands)], ", ") * ")"
    _emit(out, indent, isempty(given) ? call : _listed(given) * " = " * call)
    _written!(scope, results)
end

# `jax.lax.switch` counts its branches from zero and takes the nearest one for
# a number that is none of them, so the range is checked first.
function _print!(w::Printer, out, indent, scope::Scope, s::Switch, live, known)
    selector = _id(w, s.selector)
    _check!(w, out, indent, scope, string("(", selector, " >= 1) & (", selector, " <= ", length(s.cases), ")"), SWITCH_RANGE)
    results, given, operands, functions = _arms!(w, out, indent, scope, s, live, known, "the switch on `$(s.selector)`") do k
        string("when_", selector, "_is_", k)
    end
    branches = "(" * join(functions, ", ") * (length(functions) == 1 ? ",)" : ")")
    call = "jax.lax.switch(" * join([selector * " - 1"; branches; _ids(w, operands)], ", ") * ")"
    _emit(out, indent, isempty(given) ? call : _listed(given) * " = " * call)
    _written!(scope, results)
end

_check_count!(w::Printer, out, indent, scope::Scope, s::Repeat) =
    _check!(w, out, indent, scope, string(_id(w, s.count), " >= ", _least_count(s)), _count_site(s))

function _print!(w::Printer, out, indent, scope::Scope, s::Repeat, live, known)
    s.until === nothing && s.next === nothing || return _print_left!(w, out, indent, scope, s, live, known)
    _is_map(s, known) && return _print_map!(w, out, indent, scope, s, live, known)
    carried, place = joined(s, live), "the loop over `$(s.count)`"
    # What only the passes make, in a loop that runs at least once, has no value yet.
    made = filter(n -> !(n in live.before), carried)
    _written!(scope, made)
    _sized(w, scope, carried, place)
    count, C = _id(w, s.count), type_of(w.procedure, s.count)
    _check_count!(w, out, indent, scope, s)
    name = _fresh!(w, "repeat_" * count)
    # The pass number is the index itself, unless the loop also carries the
    # index or the count is no `Int`: JAX numbers the passes of a loop whose
    # bounds it knows in its default integer type, whatever type they have.
    renamed = s.index !== nothing && (s.index in carried || C !== Int)
    pass = s.index === nothing ? "_" : renamed ? PASS : _id(w, s.index)
    state = length(carried) == 1 ? _id(w, only(carried)) : CARRIED
    _emit(out, indent, "def ", name, "(", pass, ", ", state, "):")
    length(carried) > 1 && _emit(out, indent * TAB, join(_ids(w, carried), ", "), " = ", CARRIED)
    renamed && _emit(out, indent * TAB, _id(w, s.index), " = ", C === Int ? PASS : string(_dtype(w, C), "(", PASS, ")"))
    inner = _inside(scope, carried)
    _print!(w, out, indent * TAB, inner, s.body, only(live.inner), only(known.inner))
    _sized(w, inner, carried, place)
    _emit(out, indent * TAB, "return ", _listed(_ids(w, carried)))
    # The count is read here, once. With an index the passes are numbered as
    # the procedure numbers them.
    start = s.first isa Symbol ? _id(w, s.first) : s.first
    lower = s.index !== nothing ? start : start isa Int ? start - 1 : start * " - 1"
    upper = s.index !== nothing ? count * " + 1" : count
    given = _vector(n -> n in made ? something(_placeholder(w, type_of(w.procedure, n)), "None") : _id(w, n), String, carried)
    entering = "None" in given ? string("_start(", name, ", ", lower, ", ", _packed(given), ")") : _packed(given)
    call = string("jax.lax.fori_loop(", lower, ", ", upper, ", ", name, ", ", entering, ")")
    _emit(out, indent, isempty(carried) ? call : _listed(_ids(w, carried)) * " = " * call)
    _written!(scope, carried)
end

# A counted loop that is left early, or that says which pass comes next: a
# `jax.lax.while_loop` whose state starts with the number of the pass. A pass
# at whose end `until` holds is not counted, so that number then stays.
function _print_left!(w::Printer, out, indent, scope::Scope, s::Repeat, live, known)
    carried, place = joined(s, live), "the loop over `$(s.count)`"
    _sized(w, scope, carried, place)
    count, C = _id(w, s.count), type_of(w.procedure, s.count)
    _check!(w, out, indent, scope, count * " >= 0", REPEAT_COUNT)
    name = _fresh!(w, "repeat_" * count)
    # `until` is in the state where the body assigns it, behind the pass number.
    held = s.until !== nothing && s.until in carried
    rest = held ? [s.until; filter(!=(s.until), carried)] : carried
    parameter = isempty(rest) ? PASS : STATE
    _emit(out, indent, "def ", name, "(", parameter, "):")
    isempty(rest) || _emit(out, indent * TAB, join([PASS; _ids(w, rest)], ", "), " = ", STATE)
    s.index === nothing || _emit(out, indent * TAB, _id(w, s.index), " = ", PASS)
    inner = _inside(scope, carried)
    _print!(w, out, indent * TAB, inner, s.body, only(live.inner), only(known.inner))
    _sized(w, inner, carried, place)
    advanced = s.until === nothing ? PASS * " + 1" : string("jnp.where(", _id(w, s.until), ", ", PASS, ", ", PASS, " + 1)")
    _emit(out, indent * TAB, "return ", join([advanced; _ids(w, rest)], ", "))
    # The count is read here, once, and the first pass has its type also where
    # it is a Python integer.
    start = s.first isa Int ? _constant(w, convert(C, s.first)) :
        s.first in known.before ? string(_dtype(w, C), "(", _id(w, s.first), ")") : _id(w, s.first)
    running = string(isempty(rest) ? PASS : STATE * "[0]", " <= ", count)
    s.until === nothing || (running = string("(", running, ") & jnp.logical_not(", held ? STATE * "[1]" : _id(w, s.until), ")"))
    # What the loop assigns: the next pass, and what it carries. The loop's own
    # value of `next` is the one that stays.
    targets = [s.next === nothing ? "_" : _id(w, s.next); [n === s.next ? "_" : _id(w, n) for n in rest]]
    receiving = all(==("_"), targets) ? "" : join(targets, ", ") * " = "
    call = string("lambda ", parameter, ": ", running, ", ", name, ", ", _packed([start; _ids(w, rest)]), ")")
    if s.until === nothing
        _emit(out, indent, receiving, "jax.lax.while_loop(", call)
    else
        _emit(out, indent, receiving, "jax.lax.while_loop(")
        _emit(out, indent * TAB, call)
    end
    _written!(scope, carried)
    s.next === nothing || _written!(scope, (s.next,))
end

# `test` maps the names entering the test to the loop's state, the names after
# it, and runs once before the loop: what it assigns is there with no pass.
# The body ends with the next test.
function _print!(w::Printer, out, indent, scope::Scope, s::While, live, known)
    entering, tested = while_state(s, live)
    place = "the `while` on `$(s.condition)`"
    state = s.condition in tested ? [s.condition; filter(!=(s.condition), tested)] : tested
    _sized(w, scope, entering, place)
    condition, arguments = _id(w, s.condition), join(_ids(w, entering), ", ")
    test = nothing
    if !isempty(s.test)
        test = _fresh!(w, "test_" * condition)
        _emit(out, indent, "def ", test, "(", arguments, "):")
        inner = _inside(scope, entering)
        _print!(w, out, indent * TAB, inner, s.test, live.inner[1], known.inner[1])
        _sized(w, inner, state, place)
        _emit(out, indent * TAB, "return ", _listed(_ids(w, state)))
    end
    name = _fresh!(w, "while_" * condition)
    parameter = length(state) == 1 ? _id(w, only(state)) : STATE
    _emit(out, indent, "def ", name, "(", parameter, "):")
    length(state) > 1 && _emit(out, indent * TAB, join(_ids(w, state), ", "), " = ", STATE)
    inner = _inside(scope, state)
    _print!(w, out, indent * TAB, inner, s.body, live.inner[2], known.inner[2])
    _sized(w, inner, entering, place)
    _emit(out, indent * TAB, "return ", test === nothing ? _listed(_ids(w, state)) : test * "(" * arguments * ")")
    predicate = string("lambda ", parameter, ": ",
        !(s.condition in state) || length(state) == 1 ? condition : STATE * "[0]")
    initial = test === nothing ? _packed(_ids(w, state)) : test * "(" * arguments * ")"
    call = string("jax.lax.while_loop(", predicate, ", ", name, ", ", initial, ")")
    _emit(out, indent, isempty(state) ? call : _listed(_ids(w, state)) * " = " * call)
    _written!(scope, state)
end

include("mapped_passes.jl")

# --- the function -----------------------------------------------------------------

# The Python expression of a callee, given the callable the caller passed for
# it. A mapped callee is passed the callable of what it maps.
_callable(w::Printer, ::Callee, passed) = passed
_callable(w::Printer, c::FunctionCallee, passed) = _refuse(w, "`", callee_name(c),
    "` is a Julia function (`FunctionCallee`), which JAX cannot call; make it an open call (`External`) ",
    "and pass its Python function")
_callable(w::Printer, c::Mapped, passed) = string("jax.vmap(", _callable(w, c.callee, passed), ", in_axes=(",
    join((flag ? "-1" : "None" for flag in c.mapped), ", "), length(c.mapped) == 1 ? ",)" : ")", ", out_axes=-1)")

_is_integer(@nospecialize(T)) = T <: Integer && T !== Bool

# How many sizes and numbers of independent passes are not known while JAX
# traces, given the static inputs.
function _unknown(p::Procedure, static)
    found = length(unknown_sizes(p, static))
    walk(block, known) = for (s, k) in _zip(block, known)
        found += s isa Repeat && s.independent && !(s.count in k.before)
        foreach(walk, blocks(s), k.inner)
    end
    walk(p.body, static_names(p, static))
    found
end

"""
    jax_static(procedure) -> Vector{Symbol}

The inputs that [`jax_function`](@ref) makes static where the caller does not
say: the integer inputs that a size, or the number of passes of a loop with
independent passes, is read from.
"""
function jax_static(p::Procedure)
    counts = Symbol[n for n in p.inputs if _is_integer(type_of(p, n))]
    least = _unknown(p, counts)
    filter(n -> _unknown(p, setdiff(counts, (n,))) > least, counts)
end

function _static_inputs(w::Printer, static, @nospecialize(results))
    p = w.procedure
    names = static === nothing ? jax_static(p) : static isa Symbol ? Symbol[static] : collect(Symbol, static)
    for n in names
        n in p.inputs || _refuse(w, "`static` names `", n, "`, which is not an input; the inputs are ", p.inputs)
        _is_integer(type_of(p, n)) || _refuse(w, "`static` names `", n, "`, which is ", type_of(p, n), ", not an integer")
    end
    for (step, n) in unknown_sizes(p, names; results)
        _refuse(w, "`", step, "` takes a size from `", n, "`, which JAX does not know while it traces; ",
            "a size is an integer input named in `static`, an integer literal, a copy of one, or in `jax_source` ",
            "an integer that a kernel computes from these and from the sizes of arrays")
    end
    Symbol[n for n in p.inputs if n in names]
end

"""
    jax_function(procedure; name = procedure.name, static = jax_static(procedure)) -> String

The Python source of one function `name(callees, inputs...)` that computes
`procedure` and that `jax.jit` and `jax.vmap` take. It uses the module that
[`jax_prelude`](@ref) starts.

`callees` holds one Python callable for each of `callees(procedure)`, in that
order; for a [`Mapped`](@ref ReactiveKernels.Procedures.Mapped) callee it is
the callable of what is mapped. Arrays are JAX arrays and numbers are JAX or
Python numbers. One output is returned bare, several as a tuple in the order
of the procedure's outputs.

A branch is `jax.lax.cond` or `jax.lax.switch`, and a loop `jax.lax.fori_loop`
or `jax.lax.while_loop`, over the names `joined` finds. A counted loop with
`until` or `next` is a `while_loop` whose state starts with the number of the
pass. Every array has a fixed shape: a name that a branch joins or a loop
threads has the same shape on every path, and a reserved one takes it from
`like` or `size`. `Copy` and `in_place` change nothing. A branch that only
gives a truth value, as `a && b` does, is `jnp.where` instead, if its arms
check nothing and call only kernels known to neither check nor loop. For a
kernel that takes the largest or smallest entry of an array, it is
`jax.lax.cond` where that array has no entries.

`static` names the integer inputs that are Python integers while JAX traces;
the default is what the procedure needs ([`jax_static`](@ref)). The sizes of a
`Reserve` and of an open call (`External(…; sizes)`) read only such an input,
an integer literal or a copy of one. `jax.jit` takes the static inputs as
`static_argnames` or closed over, and `jax.vmap` does not batch them.

A counted loop whose passes are independent is one `jax.vmap` over the passes
when JAX knows their number, and a loop in order when `static` leaves it out.
An array that every step touches at the loop's own index is mapped along that
axis. An array read at other indices is read as it was before the loop, and one
replaced at other indices is written once after the map. A pass therefore
replaces at most one slice of it, outside every inner loop, and after that reads
only this slice. In a branch the replacement is for the passes that take it:
those that skip it write nothing.
Two passes that replace the same slice break the promise the loop makes;
nothing reports that.

A check whose value JAX knows while it traces, outside every branch and loop,
raises `ValueError` with the message of its `ErrorSite`. So does every check
of a shape, wherever it stands. A check of a traced value is a
`checkify.debug_check`: `jax.experimental.checkify.checkify` returns the first
failure with the result, and without it nothing reports the failure.

The checks in the body of a map are functionalized inside the map, so a branch
that a pass does not take reports nothing. Where the map is the only step that
can fail, as in what `batched` makes, the function returns the error value
itself, before its results, as `checkify.checkify` of a function does:

    error, results = jax.jit(function)(...)
    error.throw()    # on the host

The error value has one entry for each pass, and its message names every pass
that failed by its index in the map, counted from zero. Do not put `checkify`
around such a function: JAX then refuses a loop whose passes end at different
times. The failures of a map among other steps that can fail are one check of
the function, which is run through `checkify`, with that limit. A batch with
calls made `at_once` is such a function: a loop inside one item then needs the
same number of passes for all items.

A callee whose own checks are `checkify` checks, as those of
`jax_source(…; runtime_checks = :checkify)`, needs nothing more in the body of a
map. Outside of one, JAX compiles the function only through `checkify`.
"""
jax_function(p::Procedure; name = p.name, static = nothing) = first(printed_function(p; name, static))

"""
    printed_function(procedure; name, static, bound = nothing, doc = "", total = [], reducing = [], keywords = [], results) -> (source, inputs, returns_error)

What [`jax_function`](@ref) prints, the Python names of the inputs, and whether
the function returns an error value before its results. `bound`
has the Python expression of each callee, in order, for a function that is to
find them in its module; it takes `callees` only if one of them reads it.
`total` holds the callees whose Python code neither checks anything nor loops,
and `reducing` those of them whose code checks a reduction of an array without
entries; the module then has `SELECTED_HELPER`, and their `bound` a `_by_arms`.
`keywords` are names that `bound` reads and that the function takes as keywords.
`results` says which results of a callee are integers that JAX knows while it
traces, as for [`static_names`](@ref ReactiveKernels.Procedures.static_names),
so that a size can be read from them.
"""
function printed_function(p::Procedure; name = p.name, static = nothing, bound = nothing, doc = "", total = Callee[], reducing = Callee[], keywords = String[],
                          @nospecialize(results = (callee, known) -> ()))
    text = String(name)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text) && !(text in RESERVED) || throw(ProcedureError(
        "procedure `", p.name, "`: `", text, "` is not a name a Python function can have"))
    w = Printer(p, Dict{Symbol,String}(), IdDict{Any,Any}(), union!(push!(copy(RESERVED), text), keywords), 0, 0, 0, false, "", collect(Callee, total), collect(Callee, reducing))
    static = _static_inputs(w, static, results)
    for v in p.variables
        spelled = _spelling(v.name)
        w.names[v.name] = _fresh!(w, spelled in RESERVED ? spelled * "_" : spelled)
    end
    for c in callees(p)
        spelled = _spelling(callee_name(c))
        w.functions[c] = _fresh!(w, spelled in w.used ? spelled * "_function" : spelled)
    end
    out, scope = String[], Scope()
    takes = bound === nothing || any(b -> startswith(b, CALLEES * "["), bound)
    _emit(out, "", "def ", text, "(", join([takes ? [CALLEES] : String[]; _ids(w, p.inputs); isempty(keywords) ? String[] : ["*"; keywords]], ", "), "):")
    isempty(doc) || _emit(out, TAB, "\"\"\"", doc, "\"\"\"")
    passed = String[w.functions[c]::String for c in callees(p)]
    if bound !== nothing
        foreach((f, b) -> _emit(out, TAB, f, " = ", b), passed, bound)
    elseif !isempty(passed)
        _emit(out, TAB, length(passed) == 1 ? "(" * only(passed) * ",)" : join(passed, ", "), " = ", CALLEES)
    end
    for c in callees(p)
        made = _callable(w, c, w.functions[c]::String)
        made == w.functions[c]::String || _emit(out, TAB, w.functions[c]::String, " = ", made)
    end
    for n in static
        _emit(out, TAB, _id(w, n), " = _static(", _id(w, n), ", ", _quoted(String(n)), ")")
    end
    # `results` are for sizes only. A loop over a count that a kernel returns stays a loop in order: a
    # map takes fewer bodies, and its failures are checks that JAX compiles only through `checkify`.
    known = static_names(p, static)
    w.returns_error = _returns_error(p, known)
    _print!(w, out, TAB, scope, p.body, liveness(p), known)
    _sized(w, scope, p.outputs, "the result")
    renamed = p.outputs == p.output_names ? "" : "  # " * _packed(String.(p.output_names))
    results = _ids(w, p.outputs)
    _emit(out, TAB, "return ", w.returns_error ? w.error * ", " * _packed(results) : _listed(results), renamed)
    join(out, "\n") * "\n", _ids(w, p.inputs), w.returns_error
end

include("driver.jl")

end
