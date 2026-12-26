# A call of an `ad_value_and_gradient_kernel` callable in a body that
# `cpp_source(runtime = :portable)` translates: the value of a scalar WANT of
# a sub-kernel and its gradient with respect to its active HAVE ports, as the
# sub-kernel's own static Enzyme entry computes them. RK writes no derivative
# (CONTRIBUTING "Derivative authority"): the sub-kernel becomes a function of
# its own, `static int name(<inputs>, T* value)` with its own context and
# status, and its entry (`_cpp_gradient_entry`) asks Enzyme for the ordinary
# reverse derivative, the active ports `enzyme_dup` and every other argument
# `enzyme_const`. Each active port has a shadow of its own, so an array passed
# to two of them gives each its own partial derivative. The caller calls that
# entry, so Enzyme differentiates the sub-kernel alone, also where the call
# sits in the caller's loops, and a nonzero status of the sub-kernel is the
# caller's. Both take the caller's workspace first (`rk_context.ws`).
#
# The sub-kernel's function takes an active port as the cut entry does (a
# vector as data and length, a scalar by value) and every other argument as a
# pointer to its borrowed representation (`_cpp_portable_type(T, false)`): a
# scalar, a view, or a tuple of them, which the call site converts from the
# caller's value without copying any array. The native backend is not
# translated. The primal and its gradient adapter form one content-addressed
# definition unit, shared when independently emitted entries are concatenated.
#
# The other derivative kernels (`ad_derivative_kernels.jl`) are refused: the
# entry above is Enzyme's reverse mode of one scalar result
# (`__enzyme_autodiff`), and no entry for its forward mode or for a seeded
# array result is generated.
function _cpp_derivative(ctx, g::ADDerivativeKernel, args)
    _cpp_error(ctx, "an ", _ad_kernel_constructor(g), " has no C++ translation: cpp_source ",
        "generates Enzyme's reverse entry of a scalar WANT (`__enzyme_autodiff`), which serves ",
        "ad_value_and_gradient_kernel, and no entry for ",
        g isa ADDerivativeKernel{:pullback} ? "the cotangent of an array result" :
            "forward mode (`__enzyme_fwddiff`)", "; jax_source translates it")
end
_cpp_derivative(ctx, g::ADValueAndGradientKernel, args) = _cpp_value_and_gradient(ctx, g, args)
function _cpp_value_and_gradient(ctx, g::ADValueAndGradientKernel, args)
    _cpp_is_portable(ctx) || _cpp_error(ctx, "ad_value_and_gradient_kernel needs `runtime = :portable`: ",
        "its derivative is static Enzyme's, and Enzyme through C++ exceptions is not established")
    spec, want = g.spec, g.want
    active = _ad_kernel_active_names(g)
    p = _owned_inputs(plan(spec; want))
    names = [v.name for v in p.have]
    length(args) == length(names) || _cpp_error(ctx, "ad_value_and_gradient_kernel(…; want = :", want,
        ") takes the kernel's ", length(names), " inputs (", join(names, ", "), "); got ", length(args))
    # The active ports in the order `active` names them.
    indices = Int[findfirst(==(name), names) for name in active]
    values = _CppValue[_cpp_value(ctx, a) for a in args]
    for (name, index) in _zip(active, indices)
        T = values[index].T
        _cpp_gradient_port_type(T) || _cpp_error(ctx, "the active argument `", name, "` has type ", T,
            "; ad_value_and_gradient_kernel in C++ differentiates a Float64 or Float32 scalar or Vector")
    end
    key = (:value_and_gradient, objectid(spec), want, active, Tuple(Any[v.T for v in values]))
    function_name, result_T = get!(ctx.helpers.cache, key) do
        _cpp_value_and_gradient_function!(ctx, p, values, indices, want)
    end
    value = _cpp_name!(ctx, :value_and_gradient_value)
    _cpp_line!(ctx, "$(_cpp_type(result_T)) $value{};")
    arguments = String[]
    for (i, v) in enumerate(values)
        if i in indices
            v.T <: AbstractVector ?
                push!(arguments, "rk_cpp::data_of($(v.code))", "rk_cpp::length($(v.code))") :
                push!(arguments, v.code)
        else
            borrowed = _cpp_name!(ctx, :value_and_gradient_argument)
            _cpp_line!(ctx, "const $(_cpp_portable_type(v.T, false)) $borrowed = $(v.code);")
            push!(arguments, "&" * borrowed)
        end
    end
    push!(arguments, "&" * value)
    gradients = map(indices) do index
        point = values[index]
        gradient = _cpp_name!(ctx, :value_and_gradient_gradient)
        if point.T <: AbstractVector
            E = _cpp_type(eltype(point.T))
            _cpp_line!(ctx, "auto $gradient = rk_cpp::filled<$E>(rk_cpp::length($(point.code)), $E{});")
            push!(arguments, "$gradient.data")
            _CppValue(gradient, Vector{eltype(point.T)}, true)
        else
            _cpp_line!(ctx, "$(_cpp_type(point.T)) $gradient{};")
            push!(arguments, "&" * gradient)
            _CppValue(gradient, point.T, false)
        end
    end
    status = _cpp_name!(ctx, :value_and_gradient_status)
    _cpp_line!(ctx, "int $status = $(function_name)_gradient(" * join(["rk_context.ws"; arguments], ", ") * ");")
    _cpp_guard!(ctx, "$status != 0", status, "")
    A = _ad_kernel_active(g)
    record = A isa Symbol ? only(gradients) :
        (t = _cpp_tuple(gradients); _CppValue(t.code, NamedTuple{A,t.T}, t.owned))
    _cpp_tuple([_CppValue(value, result_T, false), record])
end

# A constant input of a sub-kernel's entry that crosses as a pointer to its
# C++ value: a tuple, record or borrowed array, which `_cpp_gradient_entry`
# passes to Enzyme as `enzyme_const`.
struct _CppPointerInput
    port::Symbol
    cname::String
    T::Any
    cpp_type::String
end
_cpp_entry_params(input::_CppPointerInput) = ["const $(input.cpp_type)* $(input.cname)"]
_cpp_gradient_argument(input::_CppPointerInput) =
    _CppGradientArgument(input.port, input.port, input.T, input.cpp_type, [input.cname], [input.cname])

# The sub-kernel's function and its static Enzyme entry, among the helpers.
# Returns its name and its value's type.
function _cpp_value_and_gradient_function!(ctx, p, values, indices, want)
    name = "rk_helper"
    sub = _cpp_helper_context(ctx)
    # `sub` shares the caller's stack, which names where an error arose.
    push!(sub.stack, "ad_value_and_gradient_kernel(…; want = :$want)")
    params = String[]
    inputs = Any[]
    bindings = Dict{ValueId,Any}()
    for (i, (v, a)) in enumerate(_zip(p.have, values))
        n = _cpp_name!(sub, v.name)
        T = a.T
        if i in indices && T <: AbstractVector
            E = _cpp_type(eltype(T))
            push!(params, "const $E* $(n)_data", "int64_t $(n)_size")
            _cpp_guard!(sub, "$(n)_size < 0 || ($(n)_size != 0 && $(n)_data == nullptr)", 1, "")
            _cpp_line!(sub, "rk_cpp::view<$E> $n{$(n)_data, $(n)_size};")
            push!(inputs, _CppEntryInput(v.name, n, Vector{eltype(T)}))
            bindings[canon_id(p.graph, v.id)] = _CppValue(n, T, false)
        elseif i in indices
            push!(params, "$(_cpp_type(T)) $n")
            push!(inputs, _CppEntryInput(v.name, n, T))
            bindings[canon_id(p.graph, v.id)] = _CppValue(n, T)
        else
            type = _cpp_portable_type(T, false)
            pointer = _cpp_name!(sub, Symbol(v.name, :_pointer))
            push!(params, "const $type* $pointer")
            _cpp_line!(sub, "auto $n = *$pointer;")
            push!(inputs, _CppPointerInput(v.name, pointer, T, type))
            bindings[canon_id(p.graph, v.id)] = _CppValue(n, T, false)
        end
    end
    outs = _cpp_plan_body!(sub, p, bindings)
    result = only(outs)
    _cpp_is_bottom(result) && _cpp_error(sub, "the kernel never returns a value")
    _cpp_gradient_float(result.T) || _cpp_error(sub,
        "ad_value_and_gradient_kernel needs a Float64 or Float32 scalar WANT; this one is ", result.T)
    _cpp_line!(sub, "return $(result.code);")
    pop!(sub.stack)
    body = _cpp_wrap(sub, sub.lines, result.T; owned = result.owned)
    value = _cpp_name!(sub, :value)
    result_value = _cpp_name!(sub, :result_value)
    # The sub-kernel's arrays, and Enzyme's shadows of them, come from its
    # caller's workspace.
    lines = ["rk_cpp::context rk_context{0, nullptr, rk_workspace};",
             "auto $result_value = $body;",
             "if (!rk_context.error) *$value = $result_value;",
             "rk_cpp::release(rk_context);",
             "return rk_context.error;"]
    definition = "static int $name(" * join([_CPP_WORKSPACE; params; "$(_cpp_type(result.T))* $value"], ", ") *
        ") {\n" * join("  " .* _cpp_with_rule_slots(lines), "\n") * "\n}\n"
    _, _, entry = _cpp_gradient_entry(sub, name, inputs, Tuple(p.have[i].name for i in indices), result.T, value;
                                      linkage = "static ")
    name = _cpp_shared_helper!(sub, definition * entry,
        (name, name * "_gradient", "rk_" * name * "_gradient_call"))
    push!(ctx.features, :value_and_gradient)
    # Enzyme's derivative of the sub-kernel's `lgamma` calls `digamma`.
    _cpp_enzyme_digamma!(ctx)
    name, result.T
end
