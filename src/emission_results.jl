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

# The one place that names the JAX a module running through `checkify` needs.
# The import check of such a module (`_JAX_CHECKIFY_NEEDED`) quotes it.
const _JAX_FORK = "jax @ git+https://github.com/nsiccha/jax@d8e9d3cf8420675b93debd4d425b1028c0f96b7f"
"""
    jax_requirements(src::JAXSource) -> Vector{String}

The Python packages the module imports, as requirements `pip` takes, for the
`dependencies` of a `pyproject.toml` or a `requirements.txt`.

`jax` is a plain name for a module that runs on a released JAX. A module that
runs its functions through `checkify` refuses one: it can report a numerical
failure (an ODE solve, a factorization with a
`ReactiveKernels.FactorizationFailure`, a checked distribution argument), or it
has a runtime check and `runtime_checks = :nan` or `:checkify`. There the
requirement is a commit of our JAX fork, which needs `git` to install.

The list holds the packages ReactiveKernels itself writes imports for: `jax`,
`numpy`, `scipy`, `diffrax` and `equinox`. Add those your own translations import.

    write("requirements.txt", join(jax_requirements(src), "\n"))
"""
jax_requirements(src::JAXSource) = _jax_text_requirements(src.text)
function _jax_text_requirements(text::AbstractString)
    imports(name) = occursin(Regex("^\\s*(?:import|from) \\Q$name\\E\\b", "m"), text)
    [occursin(_JAX_FORK, text) ? _JAX_FORK : "jax";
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

The two cuts [`cpp_data_split`](@ref) returns:

- `data`: the kernel of the values computed once per data set, from the data
  inputs to `prepared`, or `nothing` when there is none.
- `varying`: the kernel of the requested `want`, whose inputs are the
  requested `have` followed by `prepared`.
- `prepared`: the names of those values, a `Vector{Symbol}`.
- `types`: a `NamedTuple` of input types, the ones given and those of
  `prepared`: the `types` of either kernel's `cpp_entry`.
"""
struct CppDataSplit
    data::Union{Nothing,KernelSpec}
    varying::KernelSpec
    prepared::Vector{Symbol}
    types::NamedTuple
end
Base.show(io::IO, s::CppDataSplit) =
    print(io, "CppDataSplit(prepared = (", join(s.prepared, ", "), "))")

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
