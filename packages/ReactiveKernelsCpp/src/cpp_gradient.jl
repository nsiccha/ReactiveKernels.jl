# The value-and-gradient entry of a portable C++ cut (`cpp_source(...;
# gradient = ports)`). RK writes no derivative here: the entry asks the
# target's static Enzyme for the ordinary reverse derivative of the generated
# primal, with the named HAVE ports active (`enzyme_dup`) and every other
# argument constant (`enzyme_const`), as CONTRIBUTING "Derivative authority"
# requires. Compiling the source therefore needs the Enzyme plugin, as the
# maintained exporter (`benchmark/cpp_export/export.py`) runs it.
#
# ABI: `int name_gradient(<the primal's inputs>, T* value, <one derivative per
# active port, in the order `gradient` names them>)`. A vector port's
# derivative has the input's length, a scalar port's is one element. The status
# is the primal's or, where that is 0, the first error of a derivative rule's
# own passes. On a nonzero status the value is unchanged and every derivative
# is zero, written after Enzyme returns, so no partial derivative survives. A
# record-ABI primal (tuple or matrix inputs) passes its inputs as the pointer
# to its input record, `const name_inputs* rk_inputs`, and so does its entry.
#
# The entry calls the primal through a static helper that takes every scalar
# input by pointer: a C variadic call promotes `float` to `double` and `bool`
# to `int`, which static Enzyme refuses to cast back to the primal's argument.
# For a record primal the helper takes each numerical leaf of the record as
# its own argument (an array as its data pointer and extents) and passes them
# to the primal's body, which takes the same leaves (`_cpp_abi_input!`), so
# each leaf has its own activity: the active ports' data `enzyme_dup`, every
# other leaf `enzyme_const`, as for the scalar and vector ABI. A pointer to
# the caller's record would make Enzyme ask for a shadow of every array the
# record reaches, and a record the helper rebuilt would hold the active
# pointer beside the constant ones, which Enzyme proves constant only in a
# small record (snag `record-gradient-709eb418`).
# Enzyme recognizes `__enzyme_autodiff_rk_gradient` as its reverse-mode entry
# by prefix; the private name cannot clash with a caller's own declaration of
# `__enzyme_autodiff` in the same translation unit.
#
# Enzyme's ordinary derivative of `lgamma` (`lgammaf`) calls an external
# `digamma` (`digammaf`), which no C library provides. When the cut
# translates `loggamma`, the source defines them as internal functions kept
# for Enzyme, from RK's Boost translation of `SpecialFunctions.digamma`; a
# `Float32` one converts as SpecialFunctions does. They have internal linkage,
# so linking several RK sources, R's Rmath or a caller's own `digamma` into
# one module has no symbol clash, and llvm-cbe writes them as static C
# functions.

_cpp_gradient_ports(gradient::Symbol) = (gradient,)
function _cpp_gradient_ports(gradient)
    ports = Tuple(gradient)
    all(p -> p isa Symbol, ports) || throw(ArgumentError(
        "`gradient` names HAVE ports: a Symbol or a tuple of Symbols, got $(repr(gradient))"))
    allunique(ports) || throw(ArgumentError("`gradient` names a HAVE port twice: $(repr(gradient))"))
    ports
end

function _cpp_check_gradient_ports(p::Plan, ports, runtime)
    isempty(ports) && return ports
    runtime === :portable || throw(ArgumentError(
        "a gradient entry needs `runtime = :portable`: Enzyme through C++ exceptions is not established"))
    names = [v.name for v in p.have]
    for port in ports
        port in names || throw(ArgumentError(
            "`gradient` port `$port` is not a HAVE input; the inputs are $(join(names, ", "))"))
    end
    ports
end

_cpp_gradient_nested_check(ctx) = :value_and_gradient in ctx.features && _cpp_error(ctx,
    "a source with a gradient entry cannot call an ad_value_and_gradient_kernel: ",
    "Enzyme would differentiate a nested Enzyme call")

_cpp_gradient_float(T) = T === Float64 || T === Float32
_cpp_gradient_port_type(T) = _cpp_gradient_float(T) || (T <: Vector && _cpp_gradient_float(eltype(T)))
_cpp_gradient_port_error(ctx, port, T) = _cpp_error(ctx, "gradient port `", port, "` has type ", T,
    "; an active port is a Float64 or Float32 scalar or Vector")

# One argument group of the helper that static Enzyme differentiates: a
# numerical scalar, which the helper takes by pointer to the entry's local
# copy; an array, as its data pointer and its extents (`int64_t`); or, with
# `pointer` (its C++ type), a pointer the helper passes through unchanged and
# constant. `entry` are the C expressions the entry reads it by (the scalar;
# the data pointer, then each extent; the pointer), `helper` the helper's
# parameter names in the same order. `port` is the HAVE port the argument is,
# which `gradient` may name active, and `nothing` for a field inside a record
# port; `label` names the entry's local copy of a scalar. The leaves of a
# record entry's input record are its body's parameters in the same form
# (`_cpp_abi_input!`), `helper` their names.
struct _CppGradientArgument
    port::Union{Symbol,Nothing}
    label::Symbol
    T::Any
    pointer::Union{String,Nothing}
    entry::Vector{String}
    helper::Vector{String}
end

# `_cpp_gradient_argument(input)`: the argument of a `_CppEntryInput`
# (`cpp_entry.jl`) or `_CppPointerInput` (`cpp_value_and_gradient.jl`).

# `inputs` are the primal's `_CppEntryInput`s in ABI order, `ports` the active
# port names and `value` the primal's result parameter, whose name the entry
# reuses. A `_CppPointerInput` is passed as a pointer to its C++ value and is
# constant: an `ad_value_and_gradient` sub-kernel's tuple, record or borrowed
# array (`cpp_value_and_gradient.jl`). `linkage` prefixes the entry:
# `extern "C"` for a cut's public entry, `static` for a sub-kernel's. Returns
# the derivative parameters (port => C name, in `ports` order), the prototype
# and the definitions.
function _cpp_gradient_entry(ctx, name, inputs, ports, result_T, value;
                             linkage = "extern \"C\" ")
    arguments = map(_cpp_gradient_argument, inputs)
    params = _cpp_entry_params(inputs)
    # A cut's primal body is `name_ws`; a sub-kernel's function `name` takes
    # the workspace itself.
    callee = linkage == "static " ? name : "$(name)_ws"
    call(status) = ["*$status = $callee(" * join(["rk_workspace"; reduce(vcat, (a.pointer === nothing &&
        !(a.T <: Vector) ? "*" .* a.helper : a.helper for a in arguments); init = String[]); value], ", ") * ");"]
    _cpp_gradient_definition(ctx, name, arguments, ports, result_T, value, params, call; linkage)
end

# The gradient entry of a record-ABI primal `int name(const name_inputs*,
# name_outputs*)` with one scalar WANT: `int name_gradient(const name_inputs*
# rk_inputs, T* value, <derivatives>)`. `inputs` and `outputs` are the record
# layouts, `have` the HAVE port of each top-level input field and `leaves`
# the record body's parameters (`_cpp_abi_input!`), which are the helper's
# arguments: the helper calls the body with them, so it builds no input
# record. An active port is a top-level `Float64` or `Float32` scalar or
# vector field.
function _cpp_record_gradient_entry(ctx, name, inputs::_CppABI, outputs::_CppABI, have, leaves, ports, result_T, value)
    for ((_, layout), port) in _zip(inputs.fields, have)
        port in ports && !_cpp_gradient_port_type(layout.T) && _cpp_gradient_port_error(ctx, port, layout.T)
    end
    result = _cpp_name!(ctx, :gradient_outputs)
    (want, _), = outputs.fields
    # The helper takes a scalar by pointer, the body by value.
    arguments = _cpp_abi_body_arguments(a -> _cpp_abi_scalar(a.T) ? "*" .* a.helper : a.helper, leaves)
    call(status) = ["$(outputs.cname) $result{};";
        "*$status = $(_cpp_abi_body_name(name))(" * join(["rk_workspace"; arguments; "&$result"], ", ") * ");";
        "if (*$status == 0) *$value = $result.$want;"]
    _cpp_gradient_definition(ctx, name, leaves, ports, result_T, value,
        ["const $(inputs.cname)* rk_inputs"], call; guards = ["if (rk_inputs == nullptr) return 1;"])
end

# The entry and its Enzyme helper from the helper's `arguments`. `params` are
# the entry's input parameters, `call(status)` the helper's lines that call the
# primal and set `*status` (and the value), `guards` the entry's checks before
# it reads an argument.
function _cpp_gradient_definition(ctx, name, arguments, ports, result_T, value, params, call;
                                  linkage = "extern \"C\" ", guards = String[])
    _cpp_gradient_float(result_T) || _cpp_error(ctx,
        "a gradient entry needs one Float64 or Float32 scalar WANT; this one is ", result_T)
    for a in arguments
        a.port !== nothing && a.port in ports && (a.pointer !== nothing || !_cpp_gradient_port_type(a.T)) &&
            _cpp_gradient_port_error(ctx, a.port, a.T)
    end
    value_type = _cpp_type(result_T)
    status = _cpp_name!(ctx, :gradient_status)
    seed = _cpp_name!(ctx, :gradient_seed)
    index = _cpp_name!(ctx, :gradient_index)
    helper_name = "rk_$(name)_gradient_call"
    helper_params = String[] # the helper's: scalars by pointer
    activity = String[]      # the entry's Enzyme arguments
    locals = String[]        # copies of scalar inputs
    derivatives = Dict{Symbol,String}() # the entry's derivative parameters
    elements = Dict{Symbol,Any}()       # and their element types
    checks = String[]
    zero = String[]
    for a in arguments
        T, port = a.T, a.port
        active = port !== nothing && port in ports
        if a.pointer !== nothing
            push!(helper_params, "const $(a.pointer)* $(only(a.helper))")
            push!(activity, "enzyme_const, $(only(a.entry))")
        elseif T <: AbstractArray
            element = _cpp_type(eltype(T))
            data, extents = a.entry[1], a.entry[2:end]
            push!(helper_params, "const $element* $(a.helper[1])", ("int64_t " .* a.helper[2:end])...)
            if active
                size = only(extents)
                d = _cpp_name!(ctx, Symbol(port, :_gradient))
                derivatives[port], elements[port] = d, eltype(T)
                push!(checks, "if ($size > 0 && $d == nullptr) return 1;")
                push!(zero, "for (int64_t $index = 0; $index < $size; ++$index) $d[$index] = 0;")
                push!(activity, "enzyme_dup, $data, $d")
            else
                push!(activity, "enzyme_const, $data")
            end
            append!(activity, "enzyme_const, " .* extents)
        else
            scalar = _cpp_type(T)
            copy = _cpp_name!(ctx, Symbol(a.label, :_input))
            push!(helper_params, "const $scalar* $(only(a.helper))")
            push!(locals, "$scalar $copy = $(only(a.entry));")
            if active
                d = _cpp_name!(ctx, Symbol(port, :_gradient))
                derivatives[port], elements[port] = d, T
                push!(checks, "if ($d == nullptr) return 1;")
                push!(zero, "*$d = 0;")
                push!(activity, "enzyme_dup, &$copy, $d")
            else
                push!(activity, "enzyme_const, &$copy")
            end
        end
    end
    # The derivatives follow the order `gradient` names the ports in.
    ordered = Pair{Symbol,String}[port => derivatives[port] for port in ports]
    gradient_params = [params; "$value_type* $value"; ["$(_cpp_type(elements[port]))* $d" for (port, d) in ordered]]
    # The body is `name_gradient_ws`, which takes the caller's workspace, and
    # `name_gradient` passes it none (`cpp_entry.jl`); a sub-kernel's entry
    # takes its caller's.
    prototype = linkage == "static " ? "static int $(name)_gradient(" * join([_CPP_WORKSPACE; gradient_params], ", ") * ")" :
        _cpp_ws_prototype("$(name)_gradient", gradient_params)
    # The helper takes the workspace first, as a constant: it holds no
    # differentiable value, and Enzyme passes it to the workspace functions as
    # the primal's argument. The primal keeps it in the call's context beside
    # the owners of active arrays, which libEnzyme proves constant from
    # `f413cd6f` on, counting a call of the registered deallocator as a free
    # (Enzyme snag `custom-allocator-946dc904`), and from `105f4496` on where a
    # rule's struct tape is returned through memory. No derivative-rule adapter
    # reads the workspace through its context's shadow, which Enzyme leaves
    # without one (`cpp_rules.jl` reads `rk_context.ws` and
    # `rk_caller_context.ws`).
    #
    # The helper's value pointer is `__restrict`, which is true of its one
    # caller: the entry passes a local of its own and copies it out on
    # success, so the caller's pointer may point anywhere, into an input
    # included. Enzyme cannot tell from the code that a store through an
    # output pointer misses a constant input, so without the qualifier it
    # keeps a copy of a constant matrix the primal read before the store
    # (EpiNow2's GP basis; todo `0hj4rgk`, Enzyme decision `1ylh5yi`).
    helper = "static void $helper_name(" * join([_CPP_WORKSPACE; helper_params; "$value_type* __restrict $value"; "int* $status"], ", ") *
        ") {\n" * join("  " .* call(status), "\n") * "\n}\n"
    value_copy = _cpp_name!(ctx, :gradient_value)
    lines = String[]
    append!(lines, guards)
    push!(lines, "if ($value == nullptr) return 1;")
    append!(lines, checks)
    append!(lines, zero)
    append!(lines, locals)
    # A rule's own passes may fail where the primal does not, or after its status
    # is written. They leave the error in the workspace: the caller's, or one on
    # this entry's stack that holds nothing else. A rule's reverse may itself call
    # this entry with that workspace, so an error found before it stays there.
    reverses = :rule_reverse in ctx.features
    workspace = reverses ? _cpp_name!(ctx, :gradient_workspace) : "rk_workspace"
    if reverses
        own, earlier = _cpp_name!(ctx, :own_workspace), _cpp_name!(ctx, :earlier_error)
        push!(lines, "rk_cpp_workspace $own;", "$own.derivative_error = 0;", "$own.unkept = 1;",
              "rk_cpp_workspace* $workspace = rk_workspace == nullptr ? &$own : rk_workspace;",
              "const int $earlier = $workspace->derivative_error;",
              "$workspace->derivative_error = 0;")
    end
    push!(lines, "$value_type $value_copy = 0;", "$value_type $seed = 1;", "int $status = 0;")
    # `RK_CPP_ENZYME_POOL_ARGUMENTS` is empty unless the build asks for the
    # workspace's own Enzyme pool (`_cpp_enzyme_declarations`).
    push!(lines, "__enzyme_autodiff_rk_gradient((void*)$helper_name, RK_CPP_ENZYME_POOL_ARGUMENTS(rk_workspace) " *
        join(["enzyme_const, $workspace"; activity; "enzyme_dup, &$value_copy, &$seed"; "enzyme_const, &$status"], ", ") * ");")
    reverses && push!(lines, "if ($status == 0) $status = $workspace->derivative_error;",
                      "$workspace->derivative_error = $earlier;")
    push!(lines, "if ($status == 0) *$value = $value_copy;")
    push!(lines, "if ($status != 0) {")
    append!(lines, "  " .* zero)
    push!(lines, "}", "return $status;")
    definition = _cpp_enzyme_declarations() * helper *
        (linkage == "static " ? "" : linkage) * "$prototype {\n" * join("  " .* lines, "\n") * "\n}\n"
    linkage == "static " && return ordered, prototype, definition
    definition *= _cpp_forward_definition("$(name)_gradient", gradient_params)
    ordered, "int $(name)_gradient(" * join(gradient_params, ", ") * ");\n" * prototype, definition
end

_cpp_enzyme_declarations() = """
#ifndef RK_CPP_ENZYME_GRADIENT_DECLARATIONS
#define RK_CPP_ENZYME_GRADIENT_DECLARATIONS
extern "C" {
extern int enzyme_dup, enzyme_const;
void __enzyme_autodiff_rk_gradient(void*, ...);
}
// With RK_CPP_ENZYME_POOL, which export.py defines for the plugin's
// -enzyme-pool-allocations=caller (libEnzyme 58f5a678 or later), a gradient
// call hands Enzyme its workspace's own pool for the derivative's memory: made
// at the workspace's first gradient call, destroyed with the workspace. A call
// without a workspace passes none, and Enzyme uses malloc. Without the macro the
// source names no pool, and Enzyme's memory comes from malloc or, under the
// bare -enzyme-pool-allocations, from its per-thread pool.
#ifdef RK_CPP_ENZYME_POOL
extern "C" {
extern int enzyme_pool;
void* __enzyme_pool_create(void);
void __enzyme_pool_destroy(void*);
}
static inline void* rk_cpp_enzyme_pool(rk_cpp_workspace* ws) {
  if (!ws) return nullptr;
  if (!ws->derivative_pool) {
    ws->derivative_pool = __enzyme_pool_create();
    ws->derivative_pool_destroy = __enzyme_pool_destroy;
  }
  return ws->derivative_pool;
}
#define RK_CPP_ENZYME_POOL_ARGUMENTS(ws) enzyme_pool, rk_cpp_enzyme_pool(ws),
#else
#define RK_CPP_ENZYME_POOL_ARGUMENTS(ws)
#endif
#endif
"""

# The `digamma` Enzyme's derivative of each translated `lgamma` calls, after
# the Boost runtime it is computed with.
function _cpp_enzyme_digamma!(ctx)
    types = [T for T in (Float64, Float32) if Symbol(:loggamma_, T) in ctx.features]
    isempty(types) && return nothing
    get!(ctx.helpers.cache, :digamma_runtime) do
        push!(ctx.helpers.definitions, _cpp_digamma_runtime())
        true
    end
    for T in types
        haskey(ctx.helpers.cache, (:enzyme_digamma, T)) && continue
        ctx.helpers.cache[(:enzyme_digamma, T)] = true
        f, t, body = T === Float64 ? ("digamma", "double", "rk_cpp::digamma(x)") :
            ("digammaf", "float", "static_cast<float>(rk_cpp::digamma(static_cast<double>(x)))")
        guard = "RK_CPP_ENZYME_" * uppercase(f)
        push!(ctx.helpers.definitions, """
            #ifndef $guard
            #define $guard
            // Called by Enzyme's derivative of `lgamma$(T === Float32 ? "f" : "")`; internal, kept for Enzyme.
            extern "C" {
            __attribute__((used)) static $t $f($t x) { return $body; }
            }
            #endif
            """)
    end
    nothing
end
