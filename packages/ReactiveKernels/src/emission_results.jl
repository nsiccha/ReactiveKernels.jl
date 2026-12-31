# What the public requests return and raise. These types stay in the core: its
# requests assert them (`emission_requests.jl`), and other packages name them in
# signatures and `catch` blocks. A target constructs them.

# --- JAX

"""
    JAXEmissionError(message)

A program, or a construct in one of its recipes, that [`jax_source`](@ref)
cannot translate to JAX. The message names the recipe and the construct.
"""
struct JAXEmissionError <: Exception
    message::String
end
Base.showerror(io::IO, e::JAXEmissionError) = print(io, "JAXEmissionError: ", e.message)

"""
    JAXFunction

One function of a [`JAXSource`](@ref) module: its Python `name`, its
parameters `inputs` and its results `outputs` (each `name => Julia type`).
"""
struct JAXFunction
    name::String
    inputs::Vector{Pair{String,Any}}
    outputs::Vector{Pair{String,Any}}
    # Only the emitted host preparation has raw data ports. Keep their symbols
    # with the function when a caller extends the module with more functions.
    data_symbols::Union{Nothing,Vector{Symbol}}
    JAXFunction(name, inputs, outputs, data_symbols) =
        new(_field(String, name), _field(Vector{Pair{String,Any}}, inputs),
            _field(Vector{Pair{String,Any}}, outputs),
            _field(Union{Nothing,Vector{Symbol}}, data_symbols))
end
JAXFunction(name, inputs, outputs) = JAXFunction(name, inputs, outputs, nothing)

"""
    JAXSource

The Python module [`jax_source`](@ref) emits: `text` is the module source and
`functions` the [`JAXFunction`](@ref)s it defines. `prepared` maps each value
`prepare_data` returns, by its name in the program, to its key in that
`dict` (a name that is no Python identifier, such as a submodel's
`b_g.z`, has another key). Use [`jax_data_inputs`](@ref) for the raw inputs
to `prepare_data`. `write(path, src)` saves the module and `print(src)` shows it.
"""
struct JAXSource
    text::String
    functions::Vector{JAXFunction}
    prepared::Dict{Symbol,String}
end
JAXSource(text::AbstractString, functions) = JAXSource(text, functions, Dict{Symbol,String}())
Base.print(io::IO, src::JAXSource) = print(io, src.text)
Base.show(io::IO, ::MIME"text/plain", src::JAXSource) = print(io, src.text)
Base.write(io::IO, src::JAXSource) = write(io, src.text)
Base.write(path::AbstractString, src::JAXSource) = write(path, src.text)

"""
    jax_data_inputs(src::JAXSource) -> Vector{Pair{String,Symbol}}

Return each Python keyword of `prepare_data(**raw)` paired with its original
Julia symbol, in the order of the preparation function's `inputs`. The vector
is empty if [`jax_source`](@ref) emitted no preparation or it takes no inputs.

For a Julia binding `data` indexed by symbol, build the Python arguments with
`Dict(key => data[name] for (key, name) in jax_data_inputs(src))`. This keeps
distinct inputs such as `Symbol("r.g")` and `:r_g` separate even when their
Python spellings would collide. Definitions listed in `UNTRANSLATED` are raw
inputs too. Values computed by the host appear in `src.prepared` when returned.
"""
function jax_data_inputs(src::JAXSource)
    for f in src.functions
        symbols = f.data_symbols
        symbols === nothing && continue
        return [first(f.inputs[i]) => symbols[i] for i in eachindex(f.inputs, symbols)]
    end
    Pair{String,Symbol}[]
end

# Every runtime check of a kernel calls one of these two helpers, and one of a
# method's own steps names its site by number.
_jax_text_checks(text::AbstractString) = occursin(r"\b_rk_(check|reject)\(|\bsite=\d+\)", text)
"""
    jax_has_checks(src::JAXSource) -> Bool

Whether a function of the module can report a failed check while it runs, such
as an index out of range. A check of a shape is made while JAX traces and does
not count.

A tool that calls the functions can run both arms of a branch and select one
result only if neither can fail.
"""
jax_has_checks(src::JAXSource) = _jax_text_checks(src.text)

# Recognize the import guard, since a saved module can quote an older pin.
const _JAX_CHECKIFY_GUARD = "if not hasattr(checkify.Error, \"has_error\"):"
const _JAX_FORK = "jax @ git+https://github.com/nsiccha/jax@25d5e1f6bcac5be69a49c5928c5b4e9958435177"
const _JAX_CHECKED_SCAN = "# Gradients of this checked subject scan need the JAX checkpoint fix."

# In older exports each call names a local function defined in the same
# block. Stop at a dedent: another function can reuse both local names.
function _jax_called_local(test, lines, call)
    for (i, line) in pairs(lines)
        m = match(call, line)
        m === nothing && continue
        indent, name = m.captures
        header = indent * "def " * name * "("
        for j in i-1:-1:1
            isempty(lines[j]) && continue
            startswith(lines[j], indent) || break
            startswith(lines[j], header) || continue
            k = j + 1
            while k < i && (isempty(lines[k]) || startswith(lines[k], indent * " "))
                k += 1
            end
            test(view(lines, j+1:k-1)) && return true
            break
        end
    end
    false
end
function _jax_checked_subject_scan(text)
    occursin(_JAX_CHECKED_SCAN, text) || occursin("jax.checkpoint(run_subject)", text) || return false
    code = replace(text, r"\"\"\".*?\"\"\""s => "")
    occursin("\n" * _JAX_CHECKED_SCAN * "\n", code) && return true
    # Saved modules have no marker. Follow the collector to its cell and
    # the local scan to its step. The helper definitions alone occur even
    # in modules that only gather rows. A layout report is outside the step.
    occursin("jax.debug.callback(check, ", code) || return false
    lines = split(replace(code, r"\"(?:[^\"\\]|\\.)*\"|#.*" => ""), '\n')
    _jax_called_local(lines, r"^( +).*\b_rk_collect_rows\((\w+),") do cell
        _jax_called_local(cell, r"^( +).*\b_rk_local_scan\((\w+),") do step
            any(line -> occursin(r"\b_rk_check\(", line), step)
        end
    end
end

"""
    jax_requirements(src::JAXSource) -> Vector{String}

The Python packages the module imports, as requirements `pip` takes, for the
`dependencies` of a `pyproject.toml` or a `requirements.txt`.

`jax` is a plain name for a module that runs on a released JAX. A module that
runs its functions through `checkify` refuses one: it can report a numerical
failure (an ODE solve, a factorization with a
`ReactiveKernels.FactorizationFailure`, a checked distribution argument), or it
has a runtime check and `runtime_checks = :nan` or `:checkify`. There the
requirement is a commit of our JAX fork, which needs `git` to install. It is
also the requirement of a module that needs the fork only for empty arrays, as
one whose only check is that of `first(x)`: that module imports on a released
JAX and refuses the empty array.

With default checks a subject can run a scan whose step checks a table
index. When JAX checkpoints that subject, its gradient needs the fork too.
The module still imports on released JAX. For older saved modules,
`jax_requirements` recognizes the generated cell's direct call to a local
scan with a check in its step. It does not follow indirect Python calls.
If the check runs through an indirect call, select the same fork in the
requirements file. The saved Python can stay as it is.

The list holds the packages ReactiveKernels itself writes imports for: `jax`,
`numpy`, `scipy`, `diffrax` and `equinox`. Add those your own translations import.
On a GPU with JAX 0.12.2 or later, `jax-triton` and `triton` make ODE solves and
loops with an early exit faster. The module runs without them.

    write("requirements.txt", join(jax_requirements(src), "\n"))
"""
jax_requirements(src::JAXSource) = _jax_text_requirements(src.text)
function _jax_text_requirements(text::AbstractString)
    imports(name) = occursin(Regex("^\\s*(?:import|from) \\Q$name\\E\\b", "m"), text)
    fork = occursin(_JAX_CHECKIFY_GUARD, text) || _jax_checked_subject_scan(text)
    [fork ? _JAX_FORK : "jax";
     filter(imports, ["numpy", "scipy", "diffrax", "equinox"])]
end

# --- C++

struct CppEmissionError <: Exception
    message::String
end
Base.showerror(io::IO, e::CppEmissionError) = print(io, "CppEmissionError: ", e.message)

# One HAVE input of the scalar/vector ABI. A numerical scalar `T` is the one C
# argument `cname`; a `Vector` of one is `const T* cname_data, int64_t cname_size`.
struct _CppEntryInput
    port::Symbol
    cname::String
    T::Any
end

"""
    CppEntry

The portable C++ entry of one cut, from one translation: `cpp_entry` returns
it. `entry.source` is the C++ source `cpp_source(...; runtime = :portable)`
writes for the same arguments, and `entry.name` the entry's C name.
`cpp_header(entry)`, `cpp_r_bindings(entry)` and `cpp_wasm_bindings(entry)`
write its header and bindings from the ABI layout the translation recorded,
so a cut is translated once for all of them.
"""
struct CppEntry
    name::Symbol
    source::String
    # The scalar/vector ABI, in argument order; empty for a record entry.
    inputs::Vector{_CppEntryInput}
    # The WANT's port and type, and the C names of the result parameters
    # (data, capacity, length; a scalar result uses only the first).
    want::Symbol
    result::Any
    result_names::NTuple{3,String}
    # Active port => derivative parameter, in the order `gradient` names them.
    gradient::Vector{Pair{Symbol,String}}
    # A record-ABI entry's `(; inputs, outputs, have, want)`: the input and
    # output record layouts and the HAVE and WANT port names of their top-level
    # fields, in order. `nothing` for the scalar/vector ABI.
    record::Any
    # The HAVE ports that are categorical labels or columns, which cross as
    # their labels (`cpp_labels.jl`): the R bindings take an R factor there.
    labels::Vector{Symbol}
end
CppEntry(name, source, inputs, want, result, result_names, gradient, record) =
    CppEntry(name, source, inputs, want, result, result_names, gradient, record, Symbol[])

Base.show(io::IO, e::CppEntry) = print(io, "CppEntry(:", e.name, ", ",
    e.record === nothing ? string(length(e.inputs), " inputs") : "record ABI",
    isempty(e.gradient) ? "" : ", gradient = (" * join(first.(e.gradient), ", ") * ")", ")")

"""
    CppDataSplit

What [`cpp_data_split`](@ref) returns, a [`DataSplit`](@ref ReactiveKernels.DataSplit).
"""
const CppDataSplit = DataSplit

# --- JavaScript

"""
    JSEmissionError(message)

`js_source` cannot translate a construct to JavaScript. The message names the
construct and where it was met.
"""
struct JSEmissionError <: Exception
    message::String
end
Base.showerror(io::IO, e::JSEmissionError) = print(io, "JSEmissionError: ", e.message)

"""
    CppBuildError(failure, output)

A build of [`cpp_library`](@ref) failed: `failure` says at which step, `output`
is what the programs printed.
"""
struct CppBuildError <: Exception
    failure::String
    output::String
end
Base.showerror(io::IO, e::CppBuildError) = print(io, "CppBuildError: ", e.failure, "\n", e.output)

"""
    JSRunError(message)

`js_run` could not execute a module: Node.js is missing, failed or timed out,
the module did not import, or it exports no function of the entry's name.
A call that throws inside the module is not a `JSRunError`; it is an
[`JSOutcome`](@ref ReactiveKernels.JSOutcome) with its error.
"""
struct JSRunError <: Exception
    message::String
end
Base.showerror(io::IO, e::JSRunError) = print(io, "JSRunError: ", e.message)

"""
    JSOutcome

The outcome of one call of a module's entry function by `js_run`.

- `value`: the returned WANT in the shape `prepare(spec; have, want)` returns
  for the same `want` (a value for a name or a one-name tuple, a `Tuple` for a
  tuple, a `NamedTuple` for a named one, nested as given), each value
  converted to the Julia type (or `storage_type`) `OUTPUTS` declares; `nothing` when
  the call threw.
- `error`: `nothing`, or the name of the error the call threw: the Julia
  exception type for a `JuliaError` (`"DomainError"`, …), else the JavaScript
  error's name (`"TypeError"`, …).
- `message`: the error's message (`""` without one).
- `julia_error`: whether the error was the module's `JuliaError`.
- `inputs_mutated`: whether the call changed any of the arrays it was given.
"""
struct JSOutcome
    value::Any
    error::Union{Nothing,String}
    message::String
    julia_error::Bool
    inputs_mutated::Bool
end

# --- WebGPU

"""
    WGSLEmissionError(message)

The code of one item has something WGSL has no form for. The message names it.
"""
struct WGSLEmissionError <: Exception
    message::String
end
Base.showerror(io::IO, e::WGSLEmissionError) = print(io, "WGSLEmissionError: ", e.message)

"""
    WGSLSource

What [`wgsl_source`](@ref) returns. `source.shader` is the WGSL text and
`string(source)` the JavaScript module that holds it.
"""
struct WGSLSource
    shader::String
    layout::String
    # The JavaScript that runs the shader, the same for every kernel.
    runner::String
end
Base.show(io::IO, s::WGSLSource) = print(io, "WGSLSource(", count(==('\n'), s.shader), " lines of WGSL)")
Base.print(io::IO, s::WGSLSource) =
    print(io, "const SHADER = `", _in_backticks(s.shader), "`;\nconst LAYOUT = ", s.layout, ";\n", s.runner)
# Text as it stands between the backticks of a JavaScript string.
_in_backticks(text) = replace(text, '\\' => "\\\\", '`' => "\\`", '$' => "\\\$")

"""
    WGSLPrecision

What [`wgsl_precision`](@ref) found. `results` has one entry for each result (for a
tuple or record, for each of its parts):

- `name`, and the largest `relative` and `absolute` error with the places where they
  are, `relative_at` and `absolute_at`: `(; item, index)`, the index in the result's
  array. A number below 1e-30 counts as 1e-30 in the relative error, since 32 bits end
  at 1e-38. An item that succeeds in 64 bits and fails in 32 has an error of `Inf`;
- `largest`, the size of the largest number in the result;
- `lost`: the steps at which its digits were lost, the worst first, as
  `(; step, relative, factor)`: a position in `steps`, the largest error of the result
  that comes from it, and by how much the step multiplied the error of its operands. A
  small factor says that the errors of many steps add up.

`steps` has one for each operation of the shader, in its order: its `code`, by the
names of the kernel; the kernel's `value` that it is part of, and the author's `line`,
where these are known; its largest `relative` and `absolute` error and the items where
they are; and `before`, the relative error of its operands there.

`failures` lists the items that do not succeed: `(; item, number, reason)`, with the
number that the shader gives and what is known of the reason.
"""
struct WGSLPrecision
    results::Vector{@NamedTuple{name::String, relative::Float64, relative_at::@NamedTuple{item::Int, index::Vector{Int}},
        absolute::Float64, absolute_at::@NamedTuple{item::Int, index::Vector{Int}}, largest::Float64,
        lost::Vector{@NamedTuple{step::Int, relative::Float64, factor::Float64}}}}
    steps::Vector{@NamedTuple{code::String, value::Union{Symbol,Nothing}, line::Union{String,Nothing}, relative::Float64, before::Float64,
        relative_item::Int, absolute::Float64, absolute_item::Int}}
    failures::Vector{@NamedTuple{item::Int, number::Int, reason::String}}
    items::Int
end
function Base.show(io::IO, r::WGSLPrecision)
    worst = maximum(x -> x.relative, r.results; init = 0.0)
    print(io, "WGSLPrecision(", length(r.results), " results of ", r.items, " item", r.items == 1 ? "" : "s", ", relative error up to ", _short(worst), ")")
end
_short(x) = x == 0 ? "0" : isfinite(x) ? string(round(x; sigdigits = 2)) : string(x)
function Base.show(io::IO, ::MIME"text/plain", r::WGSLPrecision)
    print(io, "32 bits against 64, for ", r.items, " item", r.items == 1 ? "" : "s", ":")
    where_(at) = string("item ", at.item, isempty(at.index) ? "" : string(" at [", join(at.index, ", "), "]"))
    for x in r.results
        failed = any(f -> f.item == x.relative_at.item, r.failures)
        print(io, "\n  ", x.name, ": ", failed ? string("item ", x.relative_at.item, " has none") : x.relative == 0 ? "no error" : string("relative error up to ", _short(x.relative), " (", where_(x.relative_at),
            "), absolute up to ", _short(x.absolute), " (", where_(x.absolute_at), "; the largest number is ", _short(x.largest), ")"))
        for (step, relative, factor) in first(x.lost, 3)
            s = r.steps[step]
            within = join(Iterators.filter(!isnothing, (s.value === nothing ? nothing : string("in `", s.value, "`"), s.line)), ", ")
            print(io, "\n    ", factor > 8 ? "loses digits at `" : "the errors of many steps add up, most at `", s.code, "`", isempty(within) ? "" : string(" (", within, ")"), ": ", _short(relative))
        end
    end
    for f in first(r.failures, 5)
        print(io, "\n  item ", f.item, " fails (", f.number, "): ", f.reason)
    end
    length(r.failures) > 5 && print(io, "\n  and ", length(r.failures) - 5, " more items fail")
end

"""
    WGSLRefusal

One step that [`wgsl_source`](@ref) refuses: `step`, the names of its results,
`source`, its code, `line`, where the code says it (`nothing` where it does not), and
the `message`.
"""
struct WGSLRefusal
    step::String
    source::String
    line::Union{Nothing,LineNumberNode}
    message::String
end
function Base.show(io::IO, r::WGSLRefusal)
    print(io, r.step)
    r.line === nothing || print(io, " (", r.line.file, ":", r.line.line, ")")
    print(io, ": ", r.message)
    isempty(r.source) || print(io, "\n    ", replace(r.source, "\n" => "\n    "))
end

"""
    WGSLRefusals

What [`wgsl_refusals`](@ref) returns: a vector of [`WGSLRefusal`](@ref)s in the order
of the steps. `steps` is the number of steps tried.
"""
struct WGSLRefusals <: AbstractVector{WGSLRefusal}
    refusals::Vector{WGSLRefusal}
    steps::Int
end
Base.size(r::WGSLRefusals) = size(r.refusals)
Base.getindex(r::WGSLRefusals, k::Int) = r.refusals[k]
function Base.show(io::IO, ::MIME"text/plain", r::WGSLRefusals)
    print(io, length(r), " refused, ", r.steps, " steps tried")
    foreach(x -> print(io, "\n\n", x), r.refusals)
end

# --- FlatPPL

# FlatPPL functions are embedded in a caller's program. Keep the names of
# the inputs in plan order so the same function can serve multiple queries.
struct FlatPPLSource
    name::String
    inputs::Vector{Symbol}
    text::String
    constants::Vector{Pair{String,Float64}}
    dims::Union{Tuple{},Tuple{Int},Tuple{Int,Int}}
end
Base.print(io::IO, src::FlatPPLSource) = print(io, src.text)
Base.show(io::IO, ::MIME"text/plain", src::FlatPPLSource) = print(io, src.text)

function (src::FlatPPLSource)(bindings)
    isempty(src.inputs) && return src.name
    args = map(src.inputs) do name
        haskey(bindings, name) || throw(ArgumentError("missing FlatPPL expression for $name"))
        ex = bindings[name]
        ex isa AbstractString || throw(ArgumentError("expected FlatPPL source text for $name"))
        ex
    end
    "$(src.name)($(join(args, ", ")))"
end
