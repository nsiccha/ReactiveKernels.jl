# The C ABI of one portable C++ entry, recorded by the translation that writes
# its source. The header's prototypes are rendered from it, and so are the R
# and WebAssembly bindings (`cpp_r_bindings`, `cpp_wasm_bindings`): no binding
# generator reads the source or its header text.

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
end

Base.show(io::IO, e::CppEntry) = print(io, "CppEntry(:", e.name, ", ",
    e.record === nothing ? string(length(e.inputs), " inputs") : "record ABI",
    isempty(e.gradient) ? "" : ", gradient = (" * join(first.(e.gradient), ", ") * ")", ")")

_cpp_entry_element(T) = T <: Vector ? eltype(T) : T
# A gradient entry's helper reads the input by its parameter names.
function _cpp_gradient_argument(input::_CppEntryInput)
    names = input.T <: Vector ? [input.cname * "_data", input.cname * "_size"] : [input.cname]
    _CppGradientArgument(input.port, input.port, input.T, nothing, names, names)
end
_cpp_entry_params(input::_CppEntryInput) = input.T <: Vector ?
    ["const $(_cpp_type(eltype(input.T)))* $(input.cname)_data", "int64_t $(input.cname)_size"] :
    ["$(_cpp_type(input.T)) $(input.cname)"]
_cpp_entry_params(inputs::AbstractVector) = reduce(vcat, map(_cpp_entry_params, inputs); init = String[])

function _cpp_entry_prototype(name, inputs, result_T, (data, capacity, count))
    params = _cpp_entry_params(inputs)
    if result_T <: AbstractVector
        push!(params, "$(_cpp_type(eltype(result_T)))* $data", "int64_t $capacity", "int64_t* $count")
    else
        push!(params, "$(_cpp_type(result_T))* $data")
    end
    "int $name(" * join(params, ", ") * ")"
end

function _cpp_entry_gradient_prototype(name, inputs, result_T, value, derivatives)
    types = Dict(i.port => _cpp_entry_element(i.T) for i in inputs)
    params = [_cpp_entry_params(inputs); "$(_cpp_type(result_T))* $value";
              ["$(_cpp_type(types[port]))* $d" for (port, d) in derivatives]]
    "int $(name)_gradient(" * join(params, ", ") * ")"
end

"""
    cpp_entry(spec; have, want, types=nothing, name=:kernel, gradient=()) -> CppEntry

Translate one cut to its portable C++ entry once: `cpp_source(spec; have,
want, types, name, runtime = :portable, gradient)` is `cpp_entry(...).source`.
The returned [`CppEntry`](@ref) also carries the entry's ABI layout, from
which `cpp_header`, `cpp_r_bindings` and `cpp_wasm_bindings` write its header
and bindings without translating the cut again. Also accepts a `Plan`.
"""
function cpp_entry(spec::KernelSpec; have = _KERNEL_DEFAULT_BOUNDARY,
                   want = _KERNEL_DEFAULT_BOUNDARY, types = nothing, name = :kernel, gradient = ())
    p = want === _KERNEL_DEFAULT_BOUNDARY ? plan(spec; have) :
        plan(spec; have, want = _kernel_want_leaves(want))
    cpp_entry(p; types, name, gradient)
end
cpp_entry(p::Plan; types = nothing, name = :kernel, gradient = ()) =
    _translate_in_latest_world(() -> _cpp_source(p, types, name, :portable, gradient; entry = true), CppEntry)

cpp_header(entry::CppEntry) = cpp_header(entry.source)
