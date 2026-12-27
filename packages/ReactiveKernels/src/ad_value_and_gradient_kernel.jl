# `ad_value_and_gradient_kernel`: the reverse member for a scalar WANT of the
# derivative kernels (`ad_derivative_kernels.jl`). `cpp_source` and `jax_source`
# translate a call of the object from its kernel and port names
# (`cpp_value_and_gradient.jl`, `jax_value_and_gradient.jl`), and `js_source`
# refuses one. RK writes no derivative (CONTRIBUTING "Derivative authority").

"""
    ad_value_and_gradient_kernel(spec::KernelSpec, backend; active, want::Symbol)

A callable `g` for the value of the scalar WANT port `want` of `spec` and its
gradient with respect to the HAVE ports `active`: `g(args...)` takes the HAVE
values of `extract(spec; want)` positionally, in that view's order, and
returns `(value, gradient)`.

- `active = :q` differentiates in one input, and the gradient is shaped like it.
- `active = (:a, :b, :s)` differentiates in several inputs in one reverse
  sweep, and the gradient is a record with one field per input: `gradient.a`,
  `gradient.b`, `gradient.s`. An input passed twice, `g(x, x, s)`, gives each
  field its own partial derivative.

Every argument but the active ones is constant: scalars, arrays, and tuples or
named tuples of them, such as a record of model data.

Define it once, as a constant, and call it in a kernel body; there it is a
graph construct that each backend lowers with its own automatic
differentiation, as `prepare_ad` does. RK writes no derivative:

- natively, `backend` (a DifferentiationInterface backend whose package is
  loaded, such as `AutoEnzyme()` after `using Enzyme`) differentiates the
  kernel `prepare(extract(spec; want))` runs. The adapter between them is
  built here; a call prepares nothing, so any number of threads may call `g`
  at once, and its result type is inferred. An active value is a
  floating-point scalar, array, tuple or named tuple. Arrays of different
  lengths form a tuple;
- `jax_source` emits `jax.value_and_grad` of the sub-kernel's translation, a
  function of the active values;
- `cpp_source(runtime = :portable)` emits the sub-kernel as a function of its
  own with a static Enzyme entry, the active ports `enzyme_dup` and every
  other argument `enzyme_const`, as `cpp_source(…; gradient)` does, and calls
  that entry. Enzyme differentiates only the sub-kernel, also inside the
  caller's loops, and a nonzero status of the sub-kernel is the caller's.
  Such a source compiles only with the Enzyme plugin;
- `js_source`, the FlatPPL export, `cpp_source(runtime = :exceptions)` and a
  C++ source with a `gradient` entry of its own raise an error.

In `jax_source` an active value is a `Float64` or `Float32` scalar or array, or
a tuple or named tuple of them. In `cpp_source` it is a `Float64` or `Float32`
scalar or vector. The WANT is a `Float64` or `Float32` scalar in both.

The other members of the family return the value with a derivative along a
direction ([`ad_value_and_pushforward_kernel`](@ref)), a Jacobian
([`ad_value_and_jacobian_kernel`](@ref)) or a transposed Jacobian applied to a
cotangent ([`ad_value_and_pullback_kernel`](@ref)).

The prepared differentiation guide has worked examples, and the C++ gradient
entries guide describes the emitted functions.
"""
ad_value_and_gradient_kernel(spec::KernelSpec,
                             backend::DifferentiationInterface.AbstractADType;
                             active::Union{Symbol,Tuple{Vararg{Symbol}}}, want::Symbol) =
    _ad_derivative_kernel(:gradient, spec, backend, active, want)

function (g::ADDerivativeKernel{:gradient})(args::Vararg{Any,N}) where {N}
    N == g.inputs || _ad_kernel_arguments_error(g, N)
    _, point, contexts, call = _ad_kernel_operands(g, args)
    value, gradient = _ad_backend_call(DifferentiationInterface.value_and_gradient,
        call, g.backend, point, contexts...)
    value, _ad_kernel_result(g, point, gradient)
end
