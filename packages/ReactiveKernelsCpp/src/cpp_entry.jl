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

# Array results in two steps. A caller that does not know the sizes of a result
# calls `name_hold`, which evaluates the entry once, writes the sizes and keeps
# the result in the workspace, and then `name_take`, which copies it into buffers
# of those sizes. The evaluation is a function of its own, `rk_name_value`, and
# so is what writes a result out, `rk_name_publish`: `name_ws` calls one after the
# other, `name_hold` and `name_take` one each.
_cpp_array_entry_names(name) = ("rk_$(name)_value", "rk_$(name)_publish", "rk_$(name)_held")

# `V` is the C++ type of the result, `value` its expression over the parameters
# `inputs`, and `publish` the lines that write `rk_result_value` out through the
# parameters `outs`. Returned are the two functions, the lines by which
# `name_ws` calls them, and the prototypes and definitions of the two steps.
# `arguments` are the entry's expressions for `inputs`, `body_arguments` those
# where `name_ws` calls. `name_hold` takes `hold_inputs` and `hold_outs` and
# publishes through `hold_published`.
function _cpp_array_entry(name, V, value, publish; inputs, arguments, body_arguments = arguments, outs,
                          hold_inputs, hold_outs, hold_published, checks, take_checks)
    evaluate, write, held = _cpp_array_entry_names(name)
    definition(head, lines) = "$head {\n" * join("  " .* lines, "\n") * "\n}\n"
    context = "rk_cpp::context& rk_context"
    functions = definition("static $V $evaluate(" * join([context; inputs], ", ") * ")",
                           _cpp_with_rule_slots(["return $value;"])) *
        definition("static void $write(" * join([context; "const $V& rk_result_value"; outs], ", ") * ")", publish)
    call = ["rk_cpp::context rk_context{0, nullptr, rk_workspace};",
        "const $V rk_result_value = $evaluate(" * join(["rk_context"; body_arguments], ", ") * ");",
        "if (!rk_context.error) $write(" * join(["rk_context"; "rk_result_value"; _cpp_param_names(outs)], ", ") * ");",
        "rk_cpp::release(rk_context);", "return rk_context.error;"]
    hold = "int $(name)_hold(" * join([_CPP_WORKSPACE; hold_inputs; hold_outs], ", ") * ")"
    take = "int $(name)_take(" * join([_CPP_WORKSPACE; outs], ", ") * ")"
    hold_definitions = "static char $held; // its address stands for the entry\n" *
        definition("extern \"C\" $hold", [checks...,
            "if (rk_workspace == nullptr) return 5;",
            "rk_cpp::drop_result(rk_workspace);",
            "rk_cpp::context rk_context{0, nullptr, rk_workspace};",
            "const $V rk_result_value = $evaluate(" * join(["rk_context"; arguments], ", ") * ");",
            "rk_cpp::hold_result(rk_context, &$held, rk_result_value);",
            "if (!rk_context.error) $write(" * join(["rk_context"; "rk_result_value"; hold_published], ", ") * ");",
            "rk_cpp::release(rk_context);",
            "if (rk_context.error) rk_cpp::drop_result(rk_workspace);",
            "return rk_context.error;"]) *
        definition("extern \"C\" $take", [take_checks...,
            "const $V* rk_result_value = rk_cpp::held_result<$V>(rk_workspace, &$held);",
            "if (rk_result_value == nullptr) return 1;",
            "rk_cpp::context rk_context{0, nullptr, rk_workspace};",
            "$write(" * join(["rk_context"; "*rk_result_value"; _cpp_param_names(outs)], ", ") * ");",
            "rk_cpp::release(rk_context);",
            "if (!rk_context.error) rk_cpp::drop_result(rk_workspace);",
            "return rk_context.error;"])
    (; functions, call, hold_prototypes = [hold, take], hold_definitions)
end

_cpp_hold_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_HOLD_RUNTIME_HPP
#define REACTIVEKERNELS_CPP_HOLD_RUNTIME_HPP
namespace rk_cpp {
// The first block of a held result: the entry it is of, and its value, whose
// handles point into the blocks listed after it, or into memory of the caller.
template<class V> struct held { const void* entry; V value; };
// Gives the blocks of the held result, if any, back to the workspace.
static inline void drop_result(workspace* ws) {
  while (ws->held) {
    unsigned char* block = static_cast<unsigned char*>(ws->held);
    ws->held = *reinterpret_cast<void**>(block + sizeof(size_t));
    workspace_give(block + workspace_header, ws);
  }
}
// Moves every block of the call from its owner list to the workspace's held
// result, with a copy of the handles in `value`.
template<class V> static void hold_result(context& ctx, const void* entry, const V& value) {
  static_assert(std::is_trivially_destructible<V>::value, "a held result requires trivial destruction");
  static_assert(alignof(held<V>) <= alignof(std::max_align_t), "held result alignment");
  if (ctx.error) return;
  void* first = workspace_take(ctx.ws, sizeof(held<V>));
  if (RK_CPP_UNLIKELY(!first)) { ctx.error = 5; return; }
  ::new (first) held<V>{entry, value};
  void** link = &ctx.ws->held;
  const auto append = [&link](void* p) {
    unsigned char* block = static_cast<unsigned char*>(p) - workspace_header;
    *link = block;
    link = reinterpret_cast<void**>(block + sizeof(size_t));
  };
  append(first);
  for (owner* block = ctx.first; block; block = block->next) append(block);
  *link = nullptr;
  ctx.first = nullptr;
}
// The value `entry` holds in the workspace, or null if it holds none there.
template<class V> static const V* held_result(const workspace* ws, const void* entry) {
  if (!ws || !ws->held) return nullptr;
  const unsigned char* first = static_cast<const unsigned char*>(ws->held) + workspace_header;
  const void* made_by;
  std::memcpy(&made_by, first, sizeof made_by);
  return made_by == entry ? &reinterpret_cast<const held<V>*>(first)->value : nullptr;
}
}
#endif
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
