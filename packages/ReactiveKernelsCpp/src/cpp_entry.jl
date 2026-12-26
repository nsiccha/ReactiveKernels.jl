# The C ABI of one portable C++ entry, recorded by the translation that writes
# its source. The header's prototypes are rendered from it, and so are the R
# and WebAssembly bindings (`cpp_r_bindings`, `cpp_wasm_bindings`): no binding
# generator reads the source or its header text.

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

function _cpp_entry_signature(inputs, result_T, (data, capacity, count))
    params = _cpp_entry_params(inputs)
    if result_T <: AbstractVector
        push!(params, "$(_cpp_type(eltype(result_T)))* $data", "int64_t $capacity", "int64_t* $count")
    else
        push!(params, "$(_cpp_type(result_T))* $data")
    end
    params
end
_cpp_entry_prototype(name, inputs, result_T, names) =
    "int $name(" * join(_cpp_entry_signature(inputs, result_T, names), ", ") * ")"

# Caller-owned workspaces. Every portable entry `name` is also
# `name_ws(rk_cpp_workspace* rk_workspace, ...)`, which takes the arrays it
# allocates, and Enzyme's shadows of them in a gradient entry, from the
# caller's workspace and gives them back there (the runtime's
# `workspace_take`, `workspace_give`): a repeated call reuses the blocks the
# previous one freed instead of calling `malloc`. `name(...)` is
# `name_ws(NULL, ...)`, which allocates with `malloc` and frees with `free`.
# `name_workspace_new` and `name_workspace_free` make and free a workspace and
# every block it keeps; a workspace serves one call at a time.
const _CPP_WORKSPACE = "rk_cpp_workspace* rk_workspace"
_cpp_ws_prototype(name, params) = "int $(name)_ws(" * join([_CPP_WORKSPACE; params], ", ") * ")"
# The names a parameter list declares, in order, for a call forwarding them.
_cpp_param_names(params) = String[match(r"[A-Za-z_][A-Za-z0-9_]*$", p).match for p in params]
# `int name(params)`, defined as `name_ws(nullptr, params)`.
_cpp_forward_definition(name, params) = "extern \"C\" int $name(" * join(params, ", ") * ") {\n" *
    "  return $(name)_ws(" * join(["nullptr"; _cpp_param_names(params)], ", ") * ");\n}\n"
_cpp_workspace_prototypes(name) =
    "rk_cpp_workspace* $(name)_workspace_new(void);\nvoid $(name)_workspace_free($_CPP_WORKSPACE)"
_cpp_workspace_definitions(name) = """
    extern "C" rk_cpp_workspace* $(name)_workspace_new(void) { return rk_cpp::workspace_new(); }
    extern "C" void $(name)_workspace_free($_CPP_WORKSPACE) { rk_cpp::workspace_free(rk_workspace); }
    """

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
cpp_entry

function Emission.emission(::CppTarget, ::typeof(cpp_entry), spec::KernelSpec; have = _KERNEL_DEFAULT_BOUNDARY,
                   want = _KERNEL_DEFAULT_BOUNDARY, types = nothing, name = :kernel, gradient = ())
    p = want === _KERNEL_DEFAULT_BOUNDARY ? plan(spec; have) :
        plan(spec; have, want = _kernel_want_leaves(want))
    cpp_entry(p; types, name, gradient)
end
Emission.emission(::CppTarget, ::typeof(cpp_entry), p::Plan; types = nothing, name = :kernel, gradient = ()) =
    Emission.in_latest_world(() -> _cpp_source(p, types, name, :portable, gradient; entry = true), CppEntry)

Emission.emission(::CppTarget, ::typeof(cpp_header), entry::CppEntry) = cpp_header(entry.source)
