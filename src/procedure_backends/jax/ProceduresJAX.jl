"""
    ReactiveKernels.ProceduresJAX

A [`Procedure`](@ref ReactiveKernels.Procedures.Procedure) as one Python
function that JAX can `jit` and `vmap`: [`jax_function`](@ref), with the few
lines every such function needs in [`jax_prelude`](@ref).

JAX runs no statements. A branch is `jax.lax.cond` or `jax.lax.switch`, a
counted loop `jax.lax.fori_loop` and a `while` `jax.lax.while_loop`, each over
the names the step threads, so this printer does not use the walk of the
targets that run one statement after another. It reads only what `Procedures` exports, and the
failure sites of the steps.
"""
module ProceduresJAX

using ..Procedures

export jax_function, jax_prelude

include("batched_form.jl")

# The failure sites of the steps themselves. The form does not export them.
const REPEAT_COUNT = Procedures.REPEAT_COUNT
const SLICE_RANGE = Procedures.SLICE_RANGE
const SLICE_AXES = Procedures.SLICE_AXES
const SWITCH_RANGE = Procedures.SWITCH_RANGE
const MAPPED_EMPTY = Procedures.MAPPED_EMPTY
const MAPPED_LENGTHS = Procedures.MAPPED_LENGTHS

const TAB = "    "
const CALLEES, CARRIED, STATE, PASS = "callees", "carried", "state", "iteration"
const PYTHON_KEYWORDS = split("""False None True and as assert async await break class continue def del elif
    else except finally for from global if import in is lambda nonlocal not or pass raise return try while
    with yield""")
# No name of a procedure takes one of these: Python's own, and what a printed
# function reads by name. The helpers of the prelude start with an
# underscore, which no spelling does.
const RESERVED = Set{String}([PYTHON_KEYWORDS; "jax"; "jnp"; "ValueError"; CALLEES; CARRIED; STATE; PASS])

const DTYPES = Dict{Type,String}(Bool => "bool_", Int8 => "int8", Int16 => "int16", Int32 => "int32",
    Int64 => "int64", UInt8 => "uint8", UInt16 => "uint16", UInt32 => "uint32", UInt64 => "uint64",
    Float16 => "float16", Float32 => "float32", Float64 => "float64",
    ComplexF32 => "complex64", ComplexF64 => "complex128")

"""
    jax_prelude(; x64 = true) -> String

The start of a Python module that holds functions printed by
[`jax_function`](@ref): the imports and five helpers.

- `_read_slice(array, axis, position)` and `_replace_slice(array, axis,
  position, value)`: one slice read or replaced, with `axis` and `position`
  counted from zero. JAX traces a loop body that never runs and cannot trace
  an index into an axis without entries, so there the read is zeros and the
  replacement changes nothing.
- `_static(value, name)`: a static input as a Python integer; a traced value
  is refused by name.
- `_check(valid, message)`: a check outside every branch and loop. A value
  JAX knows while it traces is decided at once and raises
  `ValueError(message)`; any other is carried as `_check_traced` carries it.
- `_check_traced(valid, message)`: `checkify.debug_check`. A function run
  through `jax.experimental.checkify.checkify` returns the first failure with
  its result; without it nothing reports the failure.

`x64` turns on JAX's 64-bit mode, which `Float64` and `Int64` values need.
"""
jax_prelude(; x64::Bool = true) = PRELUDE_IMPORTS * (x64 ? PRELUDE_X64 : "") * PRELUDE_HELPERS

const PRELUDE_IMPORTS = """
    import operator

    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify
    """
const PRELUDE_X64 = "\njax.config.update(\"jax_enable_x64\", True)\n"
const PRELUDE_HELPERS = """


    def _static(value, name):
        \"\"\"A static input: a Python integer while JAX traces, never a traced value.\"\"\"
        if isinstance(value, jax.core.Tracer):
            raise TypeError(f"`{name}` is static: pass a Python integer, outside the traced "
                            "arguments of jax.jit (static_argnames) and the batch of jax.vmap")
        return operator.index(value)


    def _check_traced(valid, message):
        \"\"\"A check carried to where the function runs. `checkify.checkify`
        reports its failure; without it nothing does.\"\"\"
        checkify.debug_check(valid, message.replace("{", "{{").replace("}", "}}"))


    def _check(valid, message):
        \"\"\"A check outside every branch and loop: decided at once when JAX
        knows the value while it traces, carried otherwise.\"\"\"
        if isinstance(valid, jax.core.Tracer):
            _check_traced(valid, message)
        elif not valid:
            raise ValueError(message)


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
    """

# --- names and constants ----------------------------------------------------------

struct Printer
    procedure::Procedure
    names::Dict{Symbol,String}
    functions::IdDict{Callee,String}
    used::Set{String}
end

# Where a step is printed: inside a branch or loop JAX traces every value,
# and `unsized` holds the names whose value is a reserve without sizes, each
# with the name that was reserved.
struct Scope
    traced::Bool
    unsized::Dict{Symbol,Symbol}
end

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
    for (s, l, k) in zip(block, live, known)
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
_written!(scope::Scope, names) = foreach(n -> delete!(scope.unsized, n), names)

function _check!(out, indent, scope::Scope, condition, site::ErrorSite)
    _emit(out, indent, scope.traced ? "_check_traced(" : "_check(", condition, ", ", _quoted(site.message), ")")
end
# Shapes are known while JAX traces, so a check of them is plain Python.
function _require!(out, indent, failed, site::ErrorSite)
    _emit(out, indent, "if ", failed, ":")
    _emit(out, indent * TAB, "raise ValueError(", _quoted(site.message), ")")
end

function _print!(w::Printer, out, indent, scope::Scope, s::Call, live, known)
    if s.callee isa Mapped
        lengths = [_id(w, n) * ".shape[-1]" for (n, flag) in zip(s.inputs, s.callee.mapped) if flag]
        length(lengths) > 1 && _require!(out, indent, "not " * join(lengths, " == "), MAPPED_LENGTHS)
        _require!(out, indent, first(lengths) * " < 1", MAPPED_EMPTY)
    end
    _emit(out, indent, _listed(_ids(w, s.outputs)), " = ", w.functions[s.callee], "(", join(_ids(w, s.inputs), ", "), ")")
    _written!(scope, s.outputs)
end

function _assign!(w::Printer, out, indent, scope::Scope, destinations, sources)
    origins = [get(scope.unsized, n, nothing) for n in sources]
    moves = [(d, n) for (d, n) in zip(destinations, sources) if d !== n]
    isempty(moves) || _emit(out, indent, join(_ids(w, first.(moves)), ", "), " = ", join(_ids(w, last.(moves)), ", "))
    for (d, origin) in zip(destinations, origins)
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
    _emit(out, indent, _id(w, s.destination), " = ", _constant(w, convert(T, s.value)))
    _written!(scope, (s.destination,))
end

# A value of type `T` to be written before it is read; `nothing` where an
# array in it has no sizes.
function _placeholder(w::Printer, @nospecialize(T))
    T <: Number && return _constant(w, zero(T))
    T <: Array && return nothing
    parts = [_placeholder(w, F) for F in fieldtypes(T)]
    any(isnothing, parts) && return nothing
    T <: Tuple && return "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    "{" * join((_quoted(String(n)) * ": " * part for (n, part) in zip(fieldnames(T), parts)), ", ") * "}"
end

function _size_entry(w::Printer, s::Reserve, entry, known::Known)
    entry isa Int && return string(entry)
    entry isa Pair && return string(_id(w, first(entry)), ".shape[", last(entry) - 1, "]")
    entry in known.before || _refuse(w, "the reserved `", s.destination, "` takes a size from `", entry,
        "`, which JAX does not know while it traces; a size is an integer input named in `static`, ",
        "an integer literal, or a copy of one")
    _id(w, entry)
end

function _print!(w::Printer, out, indent, scope::Scope, s::Reserve, live, known)
    T = type_of(w.procedure, s.destination)
    origin = s.like === nothing ? nothing : get(scope.unsized, s.like, nothing)
    value = if T <: Number
        _constant(w, zero(T))
    elseif s.like !== nothing
        origin !== nothing ? nothing :
            T <: Array ? "jnp.zeros_like(" * _id(w, s.like) * ")" : "jax.tree.map(jnp.zeros_like, " * _id(w, s.like) * ")"
    elseif s.size !== nothing
        entries = [_size_entry(w, s, entry, known) for entry in s.size]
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
    _check!(out, indent, scope, "($index >= $origin) & ($below)", SLICE_RANGE)
    origin == 0 ? index : origin > 0 ? "$index - $origin" : "$index + $(-origin)"
end
# The shape of one slice of `array`, which has `rank` axes.
function _slice_shape(array, rank::Int, dimension::Int)
    dimension == 1 && return array * ".shape[1:]"
    dimension == rank && return array * ".shape[:-1]"
    string(array, ".shape[:", dimension - 1, "] + ", array, ".shape[", dimension, ":]")
end

function _print!(w::Printer, out, indent, scope::Scope, s::ReadSlice, live, known)
    position = _position!(w, out, indent, scope, s)
    _emit(out, indent, _id(w, s.destination), " = _read_slice(", _id(w, s.array), ", ", s.dimension - 1, ", ", position, ")")
    _written!(scope, (s.destination,))
end

# `in_place` says where storage may be reused. A JAX array is a value, and
# XLA decides that for itself.
function _print!(w::Printer, out, indent, scope::Scope, s::ReplaceSlice, live, known)
    array, value = _id(w, s.array), _id(w, s.value)
    rank = ndims(type_of(w.procedure, s.array))
    position = _position!(w, out, indent, scope, s)
    rank == 1 || _require!(out, indent, "jnp.shape($value) != " * _slice_shape(array, rank, s.dimension), SLICE_AXES)
    _emit(out, indent, _id(w, s.destination), " = _replace_slice(", array, ", ", s.dimension - 1, ", ", position, ", ", value, ")")
    _written!(scope, (s.destination,))
end

function _print!(w::Printer, out, indent, scope::Scope, s::Positive, live, known)
    count = _id(w, s.count)
    _check!(out, indent, scope, count * " >= 0", REPEAT_COUNT)
    _emit(out, indent, _id(w, s.destination), " = ", count, " > 0")
    _written!(scope, (s.destination,))
end

_print!(w::Printer, out, indent, scope::Scope, s::Check, live, known) =
    _check!(out, indent, scope, _id(w, s.condition), s.site)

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

_inside(scope::Scope, parameters) = (inner = Scope(true, copy(scope.unsized)); _written!(inner, parameters); inner)

# The arms of a branch as Python functions of the same operands, each
# returning the names the branch joins: `label(k)` names the function of arm
# `k`, and an arm with no step is a lambda.
function _arms!(label, w::Printer, out, indent, scope::Scope, s::Union{If,Switch}, live, known, place)
    results, arms = joined(s, live), blocks(s)
    tops = [isempty(arm) ? live.after : first(live.inner[k]).before for (k, arm) in enumerate(arms)]
    operands = sort!(collect(union((intersect(_bound(arm, live.inner[k]), tops[k]) for (k, arm) in enumerate(arms))...)))
    _sized(w, scope, operands, place)
    parameters = join(_ids(w, operands), ", ")
    functions = map(enumerate(arms)) do (k, arm)
        if isempty(arm)
            _sized(w, scope, setdiff(results, operands), place)
            return string("lambda", isempty(operands) ? "" : " ", parameters, ": ",
                isempty(results) ? "None" : _packed(_ids(w, results)))
        end
        name = _fresh!(w, label(k))
        _emit(out, indent, "def ", name, "(", parameters, "):")
        inner, lines = _inside(scope, operands), length(out)
        _print!(w, out, indent * TAB, inner, arm, live.inner[k], known.inner[k])
        _sized(w, inner, results, place)
        isempty(results) ? length(out) == lines && _emit(out, indent * TAB, "pass") :
            _emit(out, indent * TAB, "return ", _listed(_ids(w, results)))
        name
    end
    results, operands, functions
end

function _print!(w::Printer, out, indent, scope::Scope, s::If, live, known)
    condition = _id(w, s.condition)
    results, operands, functions = _arms!(w, out, indent, scope, s, live, known, "the branch on `$(s.condition)`") do k
        (k == 1 ? "when_" : "unless_") * condition
    end
    call = "jax.lax.cond(" * join([condition; functions; _ids(w, operands)], ", ") * ")"
    _emit(out, indent, isempty(results) ? call : _listed(_ids(w, results)) * " = " * call)
    _written!(scope, results)
end

# `jax.lax.switch` counts its branches from zero and takes the nearest one for
# a number that is none of them, so the range is checked first.
function _print!(w::Printer, out, indent, scope::Scope, s::Switch, live, known)
    selector = _id(w, s.selector)
    _check!(out, indent, scope, string("(", selector, " >= 1) & (", selector, " <= ", length(s.cases), ")"), SWITCH_RANGE)
    results, operands, functions = _arms!(w, out, indent, scope, s, live, known, "the switch on `$(s.selector)`") do k
        string("when_", selector, "_is_", k)
    end
    branches = "(" * join(functions, ", ") * (length(functions) == 1 ? ",)" : ")")
    call = "jax.lax.switch(" * join([selector * " - 1"; branches; _ids(w, operands)], ", ") * ")"
    _emit(out, indent, isempty(results) ? call : _listed(_ids(w, results)) * " = " * call)
    _written!(scope, results)
end

# `static_names` for a switch, as `batched_form.jl` has it for a branch.
function _known_step(p::Procedure, s::Switch, state::Set{Symbol})
    before = copy(state)
    setdiff!(state, assigned(s))
    Known(before, [_known_block(p, case, copy(state)) for case in s.cases])
end

function _print!(w::Printer, out, indent, scope::Scope, s::Repeat, live, known)
    s.until === nothing && s.next === nothing || return _print_left!(w, out, indent, scope, s, live, known)
    carried, place = joined(s, live), "the loop over `$(s.count)`"
    _sized(w, scope, carried, place)
    count, C = _id(w, s.count), type_of(w.procedure, s.count)
    _check!(out, indent, scope, count * " >= 0", REPEAT_COUNT)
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
    call = string("jax.lax.fori_loop(", lower, ", ", upper, ", ", name, ", ", _packed(_ids(w, carried)), ")")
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
    _check!(out, indent, scope, count * " >= 0", REPEAT_COUNT)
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

# --- the function -----------------------------------------------------------------

# The Python expression of a callee, given the callable the caller passed for
# it. A mapped callee is passed the callable of what it maps.
_callable(w::Printer, ::Callee, passed) = passed
_callable(w::Printer, c::FunctionCallee, passed) = _refuse(w, "`", callee_name(c),
    "` is a Julia function (`FunctionCallee`), which JAX cannot call; make it an open call (`External`) ",
    "and pass its Python function")
_callable(w::Printer, c::Mapped, passed) = string("jax.vmap(", _callable(w, c.callee, passed), ", in_axes=(",
    join((flag ? "-1" : "None" for flag in c.mapped), ", "), length(c.mapped) == 1 ? ",)" : ")", ", out_axes=-1)")

function _static_inputs(w::Printer, static)
    names = static isa Symbol ? Symbol[static] : collect(Symbol, static)
    p = w.procedure
    for n in names
        n in p.inputs || _refuse(w, "`static` names `", n, "`, which is not an input; the inputs are ", p.inputs)
        is_size(type_of(p, n)) || _refuse(w, "`static` names `", n, "`, which is ", type_of(p, n), ", not an integer")
    end
    Symbol[n for n in p.inputs if n in names]
end

"""
    jax_function(procedure; name = procedure.name, static = ()) -> String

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
`like` or `size`. `Copy` and `in_place` change nothing.

`static` names the integer inputs that are Python integers while JAX traces.
A `size` reads only such an input, an integer literal or a copy of one, and
an open call that makes an array of a size needs that size static. `jax.jit`
takes them as `static_argnames` or closed over, and `jax.vmap` does not batch
them.

A check whose value JAX knows while it traces, outside every branch and loop,
raises `ValueError` with the message of its `ErrorSite`. So does every check
of a shape, wherever it stands. A check of a traced value is a
`checkify.debug_check`: `jax.experimental.checkify.checkify` returns the first
failure with the result, and without it nothing reports the failure.
"""
function jax_function(p::Procedure; name = p.name, static = ())
    text = String(name)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text) && !(text in RESERVED) || throw(ProcedureError(
        "procedure `", p.name, "`: `", text, "` is not a name a Python function can have"))
    w = Printer(p, Dict{Symbol,String}(), IdDict{Callee,String}(), push!(copy(RESERVED), text))
    static = _static_inputs(w, static)
    for v in p.variables
        spelled = _spelling(v.name)
        w.names[v.name] = _fresh!(w, spelled in RESERVED ? spelled * "_" : spelled)
    end
    for c in callees(p)
        spelled = _spelling(callee_name(c))
        w.functions[c] = _fresh!(w, spelled in w.used ? spelled * "_function" : spelled)
    end
    out, scope = String[], Scope(false, Dict{Symbol,Symbol}())
    _emit(out, "", "def ", text, "(", join([CALLEES; _ids(w, p.inputs)], ", "), "):")
    passed = [w.functions[c] for c in callees(p)]
    isempty(passed) || _emit(out, TAB, length(passed) == 1 ? "(" * only(passed) * ",)" : join(passed, ", "), " = ", CALLEES)
    for c in callees(p)
        made = _callable(w, c, w.functions[c])
        made == w.functions[c] || _emit(out, TAB, w.functions[c], " = ", made)
    end
    for n in static
        _emit(out, TAB, _id(w, n), " = _static(", _id(w, n), ", ", _quoted(String(n)), ")")
    end
    _print!(w, out, TAB, scope, p.body, liveness(p), static_names(p, static))
    _sized(w, scope, p.outputs, "the result")
    renamed = p.outputs == p.output_names ? "" : "  # " * _packed(String.(p.output_names))
    _emit(out, TAB, "return ", _listed(_ids(w, p.outputs)), renamed)
    join(out, "\n") * "\n"
end

end
