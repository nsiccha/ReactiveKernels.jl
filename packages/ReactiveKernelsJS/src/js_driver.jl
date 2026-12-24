# The loop that drives a cut method, as a JavaScript function: it enters the
# method, makes the call the method waits for, and enters it again.

# The value of a name on the first entry, which the method does not read.
function _js_blank(p::Procedures.Procedure, @nospecialize(T))
    T === Bool && return "false"
    T <: Union{Integer,AbstractFloat} && return "0"
    T <: AbstractVector && return "[]"
    T <: AbstractMatrix && return "Object.assign([], { cols: 0 })"
    T <: Tuple && return "[" * join((_js_blank(p, F) for F in fieldtypes(T)), ", ") * "]"
    T <: NamedTuple && return "{ " * join((_js_property(n) * ": " * _js_blank(p, F) for (n, F) in _zip(fieldnames(T), fieldtypes(T))), ", ") * " }"
    throw(Procedures.ProcedureError("procedure `", p.name, "`: a JavaScript driver cannot make a value of type ", T, " for the first entry"))
end
# A reserved word is a property name like any other.
_js_member(object, name::Symbol) =
    occursin(r"^[A-Za-z_$][A-Za-z0-9_$]*$", String(name)) ? string(object, ".", name) : string(object, "[", _js_string_literal(name), "]")
_js_property(name::Symbol) = _js_identifier(name) == String(name) ? String(name) : _js_string_literal(name)

"""
    js_driver(cut; name = Symbol(:run_, cut.procedure.name)) -> String

The JavaScript source of [`run_cut`](@ref ReactiveKernels.Procedures.run_cut) for
a method cut at the calls of host functions: the exported function `name(enter, supply, inputs...)`
takes the inputs of the original and returns its results, one bare and several
as an object. It needs nothing else, so it can go behind the printed method:

    js_source(KernelSpec(cut.procedure)) * "\\n" * js_driver(cut)

`enter(phase, ...)` runs the cut method once and returns an object with its
outputs by name. The function that `js_source` exports does, and so can one
around a method compiled to WebAssembly. `supply` has a function for each call
by name, `{ slope: f }`, which takes the arguments of the call and returns its
result, or an array of several. Values have the form that `js_source` gives them.
"""
js_driver

function Emission.emission(::JSTarget, ::typeof(js_driver), c::Procedures.Cut; name = _js_identifier(Symbol(:run_, c.procedure.name)))
    p, text = c.procedure, String(name)
    _js_identifier(text) == text || throw(ArgumentError("js_driver: `$name` is not a JavaScript function name; pass another `name`"))
    taken, names = Set{String}(("enter", "supply", "Object", text)), Dict{Symbol,String}()
    for n in _unique([p.inputs; p.outputs])
        names[n] = _js_unique!(taken, n)
    end
    ids(list) = String[names[n] for n in list]
    # `{ x, y: y_1 }`, to build an object or to take one apart.
    object(fields, values) = "{ " * join((_js_property(f) == v ? v : _js_property(f) * ": " * v for (f, v) in _zip(fields, values)), ", ") * " }"
    phase, entry = names[c.phase], string("enter(", join(ids(p.inputs), ", "), ")")
    lines = String["export function $text(" * join(["enter"; "supply"; ids(c.inputs)], ", ") * ") {",
        "  let " * join([phase * " = 1"; [names[n] * " = " * _js_blank(p, Procedures.type_of(p, n)) for n in Procedures.first_blanks(c)]], ", ") * ";",
        "  for (;;) {",
        length(p.outputs) == 1 ? "    $phase = $entry;" : "    (" * object(p.output_names, ids(p.outputs)) * " = $entry);",
        "    if ($phase === $(c.finished)) return " *
            (length(c.results) == 1 ? names[only(c.results)] : object(c.result_names, ids(c.results))) * ";"]
    for (j, (call, phases)) in enumerate(_zip(c.calls, Procedures.waiting_phases(c)))
        test = join(("$phase === $k" for k in phases), " || ")
        chosen = length(c.calls) == 1 ? "" : j == length(c.calls) ? "else " : j == 1 ? "if ($test) " : "else if ($test) "
        given = ids(call.supplied)
        to = isempty(given) ? "" : length(given) == 1 ? only(given) * " = " : "[" * join(given, ", ") * "] = "
        push!(lines, "    " * chosen * to * _js_member("supply", call.callee.name) * "(" * join(ids(call.request), ", ") * ");")
    end
    join([lines; "  }"; "}"], "\n") * "\n"
end
