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
# derivative has the input's length, a scalar port's is one element. The status is the primal's; on a nonzero status the
# value is unchanged (the primal publishes nothing) and every derivative is
# zero, written after Enzyme returns, so no partial derivative survives.
#
# The entry calls the primal through a static helper that takes every scalar
# input by pointer: a C variadic call promotes `float` to `double` and `bool`
# to `int`, which static Enzyme refuses to cast back to the primal's argument.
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

_cpp_gradient_float(T) = T === Float64 || T === Float32
_cpp_gradient_port_type(T) = _cpp_gradient_float(T) || (T <: Vector && _cpp_gradient_float(eltype(T)))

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
    _cpp_gradient_float(result_T) || _cpp_error(ctx,
        "a gradient entry needs one Float64 or Float32 scalar WANT; this one is ", result_T)
    for input in inputs
        input.port in ports && (input isa _CppPointerInput || !_cpp_gradient_port_type(input.T)) &&
            _cpp_error(ctx, "gradient port `", input.port, "` has type ", input.T,
                       "; an active port is a Float64 or Float32 scalar or Vector")
    end
    value_type = _cpp_type(result_T)
    status = _cpp_name!(ctx, :gradient_status)
    seed = _cpp_name!(ctx, :gradient_seed)
    index = _cpp_name!(ctx, :gradient_index)
    call = "rk_$(name)_gradient_call"
    helper_params = String[] # the helper's: scalars by pointer
    primal_args = String[]   # the helper's call of the primal
    activity = String[]      # the entry's Enzyme arguments
    locals = String[]        # copies of scalar inputs
    derivatives = Dict{Symbol,String}() # the entry's derivative parameters
    checks = String[]
    zero = String[]
    for input in inputs
        n, T, port = input.cname, input.T, input.port
        active = port in ports
        if input isa _CppPointerInput
            push!(helper_params, "const $(input.cpp_type)* $n")
            push!(primal_args, n)
            push!(activity, "enzyme_const, $n")
        elseif T <: Vector
            element = _cpp_type(eltype(T))
            data, size = n * "_data", n * "_size"
            push!(helper_params, "const $element* $data", "int64_t $size")
            push!(primal_args, data, size)
            if active
                d = _cpp_name!(ctx, Symbol(port, :_gradient))
                derivatives[port] = d
                push!(checks, "if ($size > 0 && $d == nullptr) return 1;")
                push!(zero, "for (int64_t $index = 0; $index < $size; ++$index) $d[$index] = 0;")
                push!(activity, "enzyme_dup, $data, $d", "enzyme_const, $size")
            else
                push!(activity, "enzyme_const, $data", "enzyme_const, $size")
            end
        else
            scalar = _cpp_type(T)
            copy = _cpp_name!(ctx, Symbol(port, :_input))
            push!(helper_params, "const $scalar* $n")
            push!(primal_args, "*$n")
            push!(locals, "$scalar $copy = $n;")
            if active
                d = _cpp_name!(ctx, Symbol(port, :_gradient))
                derivatives[port] = d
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
    prototype = _cpp_entry_gradient_prototype(name, inputs, result_T, value, ordered)
    linkage == "static " && (prototype = linkage * prototype)
    helper = "static void $call(" * join([helper_params; "$value_type* $value"; "int* $status"], ", ") *
        ") {\n  *$status = $name(" * join([primal_args; value], ", ") * ");\n}\n"
    lines = String[]
    push!(lines, "if ($value == nullptr) return 1;")
    append!(lines, checks)
    append!(lines, zero)
    append!(lines, locals)
    push!(lines, "$value_type $seed = 1;", "int $status = 0;")
    push!(lines, "__enzyme_autodiff_rk_gradient((void*)$call, " *
        join([activity; "enzyme_dup, $value, &$seed"; "enzyme_const, &$status"], ", ") * ");")
    push!(lines, "if ($status != 0) {")
    append!(lines, "  " .* zero)
    push!(lines, "}", "return $status;")
    definition = _cpp_enzyme_declarations() * helper *
        (linkage == "static " ? "" : linkage) * "$prototype {\n" * join("  " .* lines, "\n") * "\n}\n"
    ordered, prototype, definition
end

_cpp_enzyme_declarations() = """
#ifndef RK_CPP_ENZYME_GRADIENT_DECLARATIONS
#define RK_CPP_ENZYME_GRADIENT_DECLARATIONS
extern "C" {
extern int enzyme_dup, enzyme_const;
void __enzyme_autodiff_rk_gradient(void*, ...);
}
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
