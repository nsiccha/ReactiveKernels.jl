# The loop that drives a cut method, as an ordinary Python function: it enters
# the method, makes the call the method waits for, and enters it again.

# What a driver reads by name, besides `RESERVED`.
const DRIVER_NAMES = ("enter", "supply", "kept", "typed", "sized", "waits", "contextlib", "int", "all", "isinstance")

# The value of a name on the first entry, which the method does not read. An
# array has its rank and no entries, and `key` is what a `UInt64` looks like.
function _blank(w::Printer, @nospecialize(T), key::Union{String,Nothing})
    T === UInt64 && key !== nothing && return key
    T <: Number && return string("np.", _dtype(w, T)[5:end], "(0)")
    T <: AbstractArray && return string("np.zeros(", _packed(fill("0", ndims(T))), ", ", _dtype(w, eltype(T)), ")")
    T <: Union{Tuple,NamedTuple} || _refuse(w, "a Python driver cannot make a value of type ", T, " for the first entry")
    parts = [_blank(w, F, key) for F in fieldtypes(T)]
    T <: Tuple && return _tuple_text(parts)
    "{" * join((_quoted(String(n)) * ": " * part for (n, part) in _zip(fieldnames(T), parts)), ", ") * "}"
end
_tuple_text(parts) = "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
_has_array(@nospecialize(T)) = T <: AbstractArray || T <: Union{Tuple,NamedTuple} && any(_has_array, fieldtypes(T))
_has_key(@nospecialize(T)) = T === UInt64 || T <: Union{Tuple,NamedTuple} && any(_has_key, fieldtypes(T))

# `value`, a Python expression without side effects, as JAX would trace it.
function _typed(w::Printer, value::String, @nospecialize(T))
    T <: Union{Number,AbstractArray} && return string("typed(", value, ", ", _dtype(w, T <: Number ? T : eltype(T)), ")")
    parts = [_typed(w, string(value, "[", T <: Tuple ? k - 1 : _quoted(String(n)), "]"), F)
        for (k, (n, F)) in enumerate(_zip(fieldnames(T), fieldtypes(T)))]
    T <: Tuple && return _tuple_text(parts)
    "{" * join((_quoted(String(n)) * ": " * part for (n, part) in _zip(fieldnames(T), parts)), ", ") * "}"
end

"""
    jax_driver(cut; name = Symbol(:run_, cut.procedure.name)) -> String

The Python source of [`run_cut`](@ref ReactiveKernels.Procedures.run_cut) for a
method cut at the calls of host functions: `name(enter, supply, inputs..., kept=None)`
takes the inputs of the original and returns its results. It uses the module that
[`jax_prelude`](@ref) starts, so it goes behind the printed method:

    jax_source(cut.procedure).text * "\\n\\n" * jax_driver(cut)

`enter(phase, ...)` runs the cut method once, usually `jax.jit` of its printed
function. `supply` has a Python function for each call by name, `{"slope": f}`,
which takes the arguments of the call and returns its result, or a tuple of
several. The loop runs outside of `jax.jit`, so these are ordinary Python
functions, and there is no `jax.pure_callback`.

JAX compiles for arrays of one size, and the arrays that the method keeps
between two entries have none before it made them. The first entries therefore
run under `jax.disable_jit`, until every such array has entries. `kept` saves
that in later runs: pass one dictionary to all runs with inputs of the same
sizes, and the driver keeps an array of the right size in it for each name. It
can also be filled by hand. That is needed where `enter` cannot run uncompiled,
as under `checkify`. A run in which such an array stays empty, because no entry
makes it or because it has no entries, is not compiled.

A name of type `UInt64`, also inside a tuple, may be the key of a JAX random number generator. The
first input of that type then says what a key looks like. Where that is wrong
for another name of the type, such as a plain number, give a value of the right
kind for it in `kept`.
"""
jax_driver

function Emission.emission(::JAXTarget, ::typeof(jax_driver), c::Cut; name = _spelling(Symbol(:run_, c.procedure.name)))
    p, text = c.procedure, String(name)
    w = Printer(p, Dict{Symbol,String}(), IdDict{Any,Any}(), union!(copy(RESERVED), DRIVER_NAMES), 0, 0, 0, false, "", Callee[], Callee[])
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text) && !(text in w.used) ||
        _refuse(w, "`", text, "` is not a name a Python function can have")
    push!(w.used, text)
    for n in _unique([p.inputs; p.outputs])
        spelled = _spelling(n)
        w.names[n] = _fresh!(w, spelled in w.used ? spelled * "_" : spelled)
    end
    out, phase, blanks = String[], _id(w, c.phase), first_blanks(c)
    convert_all(indent, names) = _each(n -> _emit(out, indent, _id(w, n), " = ", _typed(w, _id(w, n), type_of(p, n))), names)
    _emit(out, "", "def ", text, "(", join(["enter"; "supply"; _ids(w, c.inputs); "kept=None"], ", "), "):")
    _emit(out, TAB, "\"\"\"Compute ", join(("`$n`" for n in c.result_names), ", "), ". `enter` runs `", p.name,
        "` once, and `supply` has a function for ", join(("`$(call.callee.name)`" for call in c.calls), ", "), ".\"\"\"")
    _emit(out, TAB, "def typed(value, dtype):")
    _emit(out, TAB^2, "# What JAX would trace, for the entries that run uncompiled. A number stays")
    _emit(out, TAB^2, "# one that can be a static argument.")
    _emit(out, TAB^2, "if isinstance(value, jax.Array):")
    _emit(out, TAB^3, "return value")
    _emit(out, TAB^2, "value = np.asarray(value, dtype if isinstance(value, int) else None)")
    _emit(out, TAB^2, "# An empty list has no type of its own.")
    _emit(out, TAB^2, "value = value.astype(dtype, casting=\"same_kind\" if value.size else \"unsafe\")")
    _emit(out, TAB^2, "return jnp.asarray(value) if value.ndim else value[()]")
    _emit(out, "")
    _emit(out, TAB, "kept = {} if kept is None else kept")
    static = jax_static(p)
    convert_all(TAB, filter(n -> !(n in static), c.inputs))
    _emit(out, TAB, phase, " = np.int64(1)")
    # A key of a random number generator is stated as `UInt64` and has a type of
    # its own in JAX, so an input that may be one stands for every other.
    first_key = findfirst(n -> type_of(p, n) === UInt64, c.inputs)
    key = first_key === nothing ? nothing : _id(w, c.inputs[first_key])
    returned = filter(n -> _has_array(type_of(p, n)) || _has_key(type_of(p, n)), blanks)
    for n in blanks
        blank = _blank(w, type_of(p, n), key)
        _emit(out, TAB, _id(w, n), " = ", n in returned ? string("kept.get(", _quoted(_id(w, n)), ", ", blank, ")") : blank)
    end
    convert_all(TAB, filter(n -> _has_array(type_of(p, n)), blanks))
    arrays = _ids(w, filter(n -> _has_array(type_of(p, n)), blanks))
    _emit(out, TAB, "while True:")
    call = string(_listed(_ids(w, p.outputs)), " = enter(", join(_ids(w, p.inputs), ", "), ")")
    if isempty(arrays)
        _emit(out, TAB^2, call)
    else
        _emit(out, TAB^2, "# JAX compiles once every array has its size. Until then the method runs uncompiled.")
        _emit(out, TAB^2, "sized = all(np.size(a) > 0 for a in jax.tree.leaves(", _packed(arrays), "))")
        _emit(out, TAB^2, "with contextlib.nullcontext() if sized else jax.disable_jit():")
        _emit(out, TAB^3, call)
    end
    _emit(out, TAB^2, "waits = int(", phase, ")")
    _emit(out, TAB^2, "if waits == ", c.finished, ":")
    isempty(returned) || _emit(out, TAB^3, "kept.update(", join((a * "=" * a for a in _ids(w, returned)), ", "), ")")
    _emit(out, TAB^3, "return ", _listed(_ids(w, c.results)))
    for (j, (call, phases)) in enumerate(_zip(c.calls, waiting_phases(c)))
        test = length(phases) == 1 ? string("waits == ", only(phases)) : string("waits in (", join(phases, ", "), ")")
        indent = TAB^2
        if length(c.calls) > 1
            _emit(out, TAB^2, j == length(c.calls) ? "else:" : string(j == 1 ? "if " : "elif ", test, ":"))
            indent = TAB^3
        end
        _emit(out, indent, isempty(call.supplied) ? "" : _listed(_ids(w, call.supplied)) * " = ",
            "supply[", _quoted(String(call.callee.name)), "](", join(_ids(w, call.request), ", "), ")")
        convert_all(indent, call.supplied)
    end
    # The one module a driver needs that the prelude does not import.
    (isempty(arrays) ? "" : "import contextlib\n\n\n") * join(out, "\n") * "\n"
end
