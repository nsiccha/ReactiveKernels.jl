# `ad_value_and_gradient_kernel`: a sub-kernel's value and gradient as a
# callable that a kernel body calls, and that each backend lowers with its own
# AD. Natively the AD adapter of the cached kernel is built once, here, so a
# call does only what depends on its arguments; `cpp_source` and `jax_source`
# translate a call of the object from its kernel and port names
# (`cpp_value_and_gradient.jl`, `jax_value_and_gradient.jl`), and `js_source`
# refuses one. RK writes no derivative (CONTRIBUTING "Derivative authority").

"""
    ad_value_and_gradient_kernel(spec::KernelSpec, backend; active::Symbol, want::Symbol)

A callable `g` for the value of the scalar WANT port `want` of `spec` and its
gradient with respect to the HAVE port `active`: `g(args...)` takes the HAVE
values of `extract(spec; want)` positionally, in that view's order, and
returns `(value, gradient)`. Every argument but the active one is constant:
scalars, arrays, and tuples or named tuples of them, such as a record of
model data.

Define it once, as a constant, and call it in a kernel body; there it is a
graph construct that each backend lowers with its own automatic
differentiation, as `prepare_ad` does. RK writes no derivative:

- natively, `backend` (a DifferentiationInterface backend whose package is
  loaded, such as `AutoEnzyme()` after `using Enzyme`) differentiates the
  kernel `prepare(extract(spec; want))` runs. The adapter between them is
  built here; a call prepares nothing, so any number of threads may call `g`
  at once, and its result type is inferred. The active value is a
  floating-point scalar, array, tuple or named tuple;
- `jax_source` emits `jax.value_and_grad` of the sub-kernel's translation, a
  function of the active value;
- `cpp_source(runtime = :portable)` emits the sub-kernel as a function of its
  own with a static Enzyme entry, the active port `enzyme_dup` and every
  other argument `enzyme_const`, as `cpp_source(…; gradient)` does, and calls
  that entry. Enzyme differentiates only the sub-kernel, also inside the
  caller's loops, and a nonzero status of the sub-kernel is the caller's.
  Such a source compiles only with the Enzyme plugin;
- `js_source`, `cpp_source(runtime = :exceptions)` and a C++ source with a
  `gradient` entry of its own raise an error.

In `jax_source` and `cpp_source` the active value is one `Float64` or
`Float32` scalar or vector, and so is the WANT.

The prepared differentiation guide has a worked example, and the C++ gradient
entries guide describes the emitted functions.
"""
function ad_value_and_gradient_kernel(spec::KernelSpec,
                                      backend::DifferentiationInterface.AbstractADType;
                                      active::Symbol, want::Symbol)
    _ad_require_backend_packages(backend)
    _ad_validate_unique_haves(spec)
    view = extract(spec; want)
    length(view.want_names) == 1 || throw(ArgumentError(
        "ad_value_and_gradient_kernel needs one scalar WANT port; got " *
        string(Tuple(view.want_names))))
    kernel = _kernel_direct_kernel(view)
    selector = _ad_active_selector(kernel, active)
    _ad_validate_constant_boundary(kernel, selector)
    call, external_values = _ad_kernel_call(kernel, (), Val(selector))
    P = _ad_plan_position(kernel)
    ADValueAndGradientKernel{selector,P,typeof(backend),typeof(call),typeof(external_values)}(
        spec, active, want, backend, call, external_values, length(inputs(kernel)))
end

# What `ad_value_and_gradient_kernel` returns. `I` is the active port's
# position among the HAVE ports and `P` the plan port's (`_ad_plan_position`);
# `call` and `external_values` are the adapter `prepare_ad` builds
# (`_ad_kernel_call`), the hidden bound operands crossing as constants.
struct ADValueAndGradientKernel{I,P,B,C,E}
    spec::KernelSpec
    active::Symbol
    want::Symbol
    backend::B
    call::C
    external_values::E
    inputs::Int
end

function Base.show(io::IO, g::ADValueAndGradientKernel)
    print(io, "ad_value_and_gradient_kernel(", g.spec, ", ", g.backend,
          "; active = :", g.active, ", want = :", g.want, ")")
end

function (g::ADValueAndGradientKernel{I,P})(args::Vararg{Any,N}) where {I,P,N}
    N == g.inputs || throw(ArgumentError(
        "ad_value_and_gradient_kernel(…; want = :$(g.want)) takes the kernel's " *
        "$(g.inputs) HAVE values; got $N"))
    operands = (_ad_box_plan(args, Val(P))..., g.external_values...)
    point, contexts = _ad_arguments(Val(I), operands)
    _ad_differentiable_value(point) || throw(ArgumentError(
        "the active value :$(g.active) has type $(typeof(point)); expected " *
        "floating-point scalar, array, tuple, or NamedTuple storage"))
    call = _ad_value_and_gradient_kernel_call(g.call, Val(I), operands)
    value, gradient = DifferentiationInterface.value_and_gradient(
        call, g.backend, point, contexts...)
    value, _ad_restore_cotangent(point, gradient)
end

# `_ad_packed_operands_call` for operand types known when the call compiles.
# Past `_AD_UNPACKED_OPERANDS` inactive operands the wrapper's type is
# concrete here, so the call constructs it directly: inferred, and without
# allocating it on every call.
@generated function _ad_value_and_gradient_kernel_call(
        call::C, ::Val{I}, operands::A) where {C,I,A<:Tuple}
    packed = _ad_packed_ordinals(I, Tuple(A.parameters))
    isempty(packed) && return :call
    :(_ADPackedOperandsCall{$packed,C}(call))
end
