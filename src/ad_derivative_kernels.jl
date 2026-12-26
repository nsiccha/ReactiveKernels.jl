# The derivative kernels: a sub-kernel's value together with one derivative of
# it, as a callable that a kernel body calls and that each backend lowers with
# its own AD. The members differ in the derivative alone:
#
#   ad_value_and_gradient_kernel      scalar WANT, reverse
#   ad_value_and_pushforward_kernel   any WANT, forward, along one direction
#   ad_value_and_jacobian_kernel      array WANT, forward, one active vector
#   ad_value_and_pullback_kernel      any WANT, reverse, for one cotangent
#
# They share the spelling: `active` is one HAVE port or a tuple of them, `want`
# one WANT port, a call takes the kernel's HAVE values in order and then the
# direction or cotangent of a member that has one, and it returns
# `(value, derivative)`. What belongs to the active inputs (a gradient, a
# direction, a pullback's cotangents) is bare for `active = :x` and a record
# with one field per input for a tuple, `active = (:x,)` included.
#
# Natively the AD adapter of the cached kernel is built once, by the
# constructor, so a call does only what depends on its arguments. RK writes no
# derivative (CONTRIBUTING "Derivative authority"): every member is a call of
# the backend. The translations are in `jax_value_and_gradient.jl` and
# `cpp_value_and_gradient.jl`; `js_source` and the FlatPPL export refuse a
# member by name.

# `M` names the member, `A` the active port or ports, `I` their positions among
# the HAVE ports and `P` the plan port's (`_ad_plan_position`); `call` and
# `external_values` are the adapter `prepare_ad` builds (`_ad_kernel_call`),
# the hidden bound operands crossing as constants. `call` is an
# `_ADConstantCall` when no active port reaches the WANT: that derivative is
# zero, and no backend runs.
struct ADDerivativeKernel{M,A,I,P,B,C,E}
    spec::KernelSpec
    want::Symbol
    backend::B
    call::C
    external_values::E
    inputs::Int
end
const ADValueAndGradientKernel = ADDerivativeKernel{:gradient}

_ad_kernel_active(::ADDerivativeKernel{M,A}) where {M,A} = A
_ad_kernel_active_names(g::ADDerivativeKernel) =
    (A = _ad_kernel_active(g); A isa Symbol ? (A,) : A)
_ad_kernel_constructor(::ADDerivativeKernel{M}) where {M} = _ad_kernel_constructor(M)
_ad_kernel_constructor(M::Symbol) = string("ad_value_and_", M, "_kernel")
# What a call takes after the kernel's HAVE values.
_ad_kernel_operand(::ADDerivativeKernel) = nothing
_ad_kernel_operand(::ADDerivativeKernel{:pushforward}) = "a direction"
_ad_kernel_operand(::ADDerivativeKernel{:pullback}) = "a cotangent of the WANT"

function Base.show(io::IO, g::ADDerivativeKernel)
    print(io, _ad_kernel_constructor(g), "(", g.spec, ", ", g.backend,
          "; active = ", repr(_ad_kernel_active(g)), ", want = :", g.want, ")")
end

function _ad_derivative_kernel(M::Symbol, spec::KernelSpec,
                               backend::DifferentiationInterface.AbstractADType,
                               active, want::Symbol)
    _ad_require_backend_packages(backend)
    _ad_validate_unique_haves(spec)
    view = extract(spec; want)
    length(view.want_names) == 1 || throw(ArgumentError(
        _ad_kernel_constructor(M) * " needs one WANT port; got " * string(Tuple(view.want_names))))
    kernel = _kernel_direct_kernel(view)
    selector = _ad_active_selector(kernel, active)
    _ad_validate_constant_boundary(kernel, selector)
    call, external_values = _ad_kernel_call(kernel, (), Val(selector))
    # A gradient leaves a WANT its active port does not reach to the backend,
    # whose zero it is.
    M === :gradient || isempty(_ad_constant_outputs(kernel, selector, (1,))) ||
        (call = _ADConstantCall{typeof(call)}(call))
    P = _ad_plan_position(kernel)
    ADDerivativeKernel{M,active,selector,P,typeof(backend),typeof(call),typeof(external_values)}(
        spec, want, backend, call, external_values, length(inputs(kernel)))
end

# --- a call's operands ----------------------------------------------------------

@noinline function _ad_kernel_arguments_error(g::ADDerivativeKernel, count)
    operand = _ad_kernel_operand(g)
    throw(ArgumentError(string(_ad_kernel_constructor(g), "(…; want = :", g.want,
        ") takes the kernel's ", g.inputs, " HAVE values",
        operand === nothing ? "" : " and then " * operand, "; got ", count)))
end
@noinline _ad_kernel_active_error(g::ADDerivativeKernel, value) = throw(ArgumentError(
    "the active value of $(repr(_ad_kernel_active(g))) has type $(typeof(value)); expected " *
    "floating-point scalar, array, tuple, or NamedTuple storage"))

# The active arguments: the one at `I`, or the tuple of those at `I`.
@generated _ad_active_arguments(args::Tuple, ::Val{I}) where {I} = I isa Int ?
    :(getfield(args, $I)) : Expr(:tuple, (:(getfield(args, $i)) for i in I)...)
@generated function _ad_replace_active(args::A, ::Val{I}, values) where {A<:Tuple,I}
    Expr(:tuple, (I isa Int ? (i == I ? :values : :(getfield(args, $i))) :
                  (k = findfirst(==(i), I); k === nothing ? :(getfield(args, $i)) :
                                                             :(getfield(values, $k)))
                  for i in 1:fieldcount(A))...)
end

# The active values with every array leaf in storage no other leaf shares. A
# backend builds the shadow of a structured point with the point's own
# aliasing, so `g(x, x)` with both inputs active would accumulate the two
# partial derivatives into one array and return their sum twice. A view is
# copied, so its derivative is an array of its own size and not a view of its
# parent's. A value's type says which leaves it has, so the comparisons are
# written out for it, and the result's type is known when the call compiles.
_ad_leaf_copy(x::Array) = copy(x)
_ad_leaf_copy(x::T) where {T<:AbstractArray} = deepcopy(x)::T
function _ad_separated_leaf!(lines, leaves, @nospecialize(T), value; views = true)
    T <: Tuple && return Expr(:tuple, (_ad_separated_leaf!(lines, leaves, fieldtype(T, i),
        :(getfield($value, $i)); views) for i in 1:fieldcount(T))...)
    T <: NamedTuple && return Expr(:call, NamedTuple{fieldnames(T)}, Expr(:tuple,
        (_ad_separated_leaf!(lines, leaves, fieldtype(T, i), :(getfield($value, $i)); views)
         for i in 1:fieldcount(T))...))
    T <: AbstractArray || return value
    leaf = Symbol(:leaf_, length(leaves) + 1)
    shared = foldr((other, rest) -> :(Base.mightalias($leaf, $other) || $rest), leaves; init = false)
    push!(lines, :($leaf = $value), views && T <: SubArray ? :($leaf = copy($leaf)) :
        isempty(leaves) ? nothing : :($leaf = $shared ? _ad_leaf_copy($leaf) : $leaf))
    push!(leaves, leaf)
    leaf
end
@generated function _ad_separate_leaves(x)
    lines, leaves = Any[], Symbol[]
    value = _ad_separated_leaf!(lines, leaves, x, :x)
    Expr(:block, lines..., value)
end
# The same for a point whose type a preparation depends on: only a leaf that
# shares memory with an earlier one is copied, a view with its parent.
@generated function _ad_separate_shared_leaves(x)
    lines, leaves = Any[], Symbol[]
    value = _ad_separated_leaf!(lines, leaves, x, :x; views = false)
    length(leaves) < 2 ? :x : Expr(:block, lines..., value)
end

# A call's active values, the point the backend differentiates at, the
# constant contexts and the callable for these operands. An array in the storage of
# a method's item becomes one of its own (`procedure_device_derivatives.jl`).
@inline function _ad_kernel_operands(g::ADDerivativeKernel{M,A,I,P}, given::Tuple) where {M,A,I,P}
    args = _ad_without_slot_arrays(given)
    active = _ad_separate_leaves(_ad_active_arguments(args, Val(I)))
    _ad_differentiable_value(active) || _ad_kernel_active_error(g, active)
    operands = (_ad_box_plan(_ad_replace_active(args, Val(I), active), Val(P))...,
                g.external_values...)
    point, contexts = _ad_arguments(Val(I), operands)
    active, point, contexts, _ad_derivative_kernel_call(g.call, Val(I), operands)
end

# `_ad_packed_operands_call` for operand types known when the call compiles.
# Past `_AD_UNPACKED_OPERANDS` inactive operands the wrapper's type is
# concrete here, so the call constructs it directly: inferred, and without
# allocating it on every call.
@generated function _ad_derivative_kernel_call(
        call::C, ::Val{I}, operands::A) where {C,I,A<:Tuple}
    packed = _ad_packed_ordinals(I, Tuple(A.parameters))
    isempty(packed) && return :call
    :(_ADPackedOperandsCall{$packed,C}(call))
end

# Every member's call of the backend: `derivative`, a function of
# DifferentiationInterface, on the adapter `call`. The type-stability check of a
# kernel that calls a member ends here, as `prepare_ad` ends at the program it
# hands to the backend. What the backend does to compile, look up and call a
# derivative is its own code, which a kernel's author cannot change, and Enzyme
# compiles through a call it dispatches on purpose: checked, it refused every
# kernel with a gradient in it at `type_stability = :error`. The constructor has
# checked the differentiated program, and a result whose type is not inferred
# is still reported where the member reads it.
@inline _ad_backend_call(derivative::D, call::C, operands::Vararg{Any,N}) where {D,C,N} =
    derivative(call, operands...)
_code_boundary_calls(::Type{typeof(_ad_backend_call)}, ci, statement) = ()

_ad_kernel_primal(call, point, contexts) =
    call(point, map(DifferentiationInterface.unwrap, contexts)...)

# What the backend returned for the active inputs: bare for one port, a record
# for a tuple of them.
_ad_kernel_result(::ADDerivativeKernel{M,A}, point, derivative) where {M,A} =
    _ad_name_active(Val(A), _ad_restore_cotangent(point, derivative))
_ad_name_active(::Val{A}, values) where {A} = A isa Symbol ? values : NamedTuple{A}(values)

# A direction or cotangent with the structure and the types of `value`, the
# value it belongs to: a backend pairs each value with a tangent of its type.
_ad_like_value(value::AbstractArray, tangent::AbstractArray, what) =
    size(value) != size(tangent) ? _ad_like_value_error(value, tangent, what) :
    tangent isa typeof(value) ? tangent : _ad_converted_tangent(value, tangent, what)
_ad_converted_tangent(value, tangent, what) = convert(typeof(value), tangent)
# No other array can be converted to a view of a parent.
_ad_converted_tangent(value::Union{SubArray,Base.ReshapedArray,PermutedDimsArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose},
    tangent, what) = throw(ArgumentError("$what cannot be paired with its value, which is a " *
        "$(nameof(typeof(value))) of another array; make the value an array of its own, as `copy(...)` does"))
_ad_like_value(value::T, tangent::Number, what) where {T<:Number} = convert(T, tangent)
_ad_like_value(value::Tuple{}, tangent::Tuple{}, what) = ()
_ad_like_value(value::Tuple, tangent::Tuple, what) =
    length(value) == length(tangent) ?
    map((v, t) -> _ad_like_value(v, t, what), value, tangent) :
    _ad_like_value_error(value, tangent, what)
_ad_like_value(value::NamedTuple{N}, tangent::NamedTuple{N}, what) where {N} =
    NamedTuple{N}(_ad_like_value(values(value), values(tangent), what))
_ad_like_value(value, tangent, what) = _ad_like_value_error(value, tangent, what)
@noinline _ad_like_value_error(value, tangent, what) = throw(ArgumentError(
    "$what must have the structure of its value ($(_ad_tangent_shape(value))); got " *
    _ad_tangent_shape(tangent)))

# The direction of a pushforward in the order of the active ports: bare for one
# port, a record naming every port, in any order, for a tuple.
_ad_kernel_direction(::Val{A}, active, direction) where {A} = A isa Symbol ?
    _ad_like_value(active, direction, "the direction of :$A") :
    _ad_named_direction(Val(A), active, direction)
function _ad_named_direction(::Val{A}, active::Tuple, direction::NamedTuple{N}) where {A,N}
    length(N) == length(A) && all(in(N), A) || _ad_direction_names_error(A, direction)
    _ad_like_value(active, values(NamedTuple{A}(direction)), "the direction of $A")
end
_ad_named_direction(::Val{A}, active, direction) where {A} = _ad_direction_names_error(A, direction)
@noinline _ad_direction_names_error(A, direction) = throw(ArgumentError(
    "the direction of an ad_value_and_pushforward_kernel with active = $A is a record with the " *
    "fields $(join(A, ", ")); got a $(typeof(direction))"))

# --- forward: a pushforward and a Jacobian ----------------------------------------

"""
    ad_value_and_pushforward_kernel(spec::KernelSpec, backend; active, want::Symbol)

A callable `g` for the value of the WANT port `want` of `spec` and its
derivative along one direction of the HAVE ports `active`:
`g(args..., direction)` takes the HAVE values of `extract(spec; want)` in
order and then the direction, and returns `(value, tangent)`.

- `active = :x` takes a direction shaped like `x`.
- `active = (:x, :s)` takes a record with one field per active input,
  `(; x = dx, s = ds)`, and the tangent is the sum of both contributions.

The WANT is a floating-point scalar, array, tuple or named tuple, and the
tangent has its structure. Every other argument is constant.

It is the forward member of the family of
[`ad_value_and_gradient_kernel`](@ref), and is defined and called like it. The
derivative is the backend's own forward mode: natively `backend` (`AutoEnzyme()`
runs Enzyme's), in `jax_source` `jax.jvp`. `cpp_source`, `js_source` and the
FlatPPL export raise an error.
"""
ad_value_and_pushforward_kernel(spec::KernelSpec,
                                backend::DifferentiationInterface.AbstractADType;
                                active::Union{Symbol,Tuple{Vararg{Symbol}}}, want::Symbol) =
    _ad_derivative_kernel(:pushforward, spec, backend, active, want)

function (g::ADDerivativeKernel{:pushforward,A})(args::Vararg{Any,N}) where {A,N}
    N == g.inputs + 1 || _ad_kernel_arguments_error(g, N)
    active, point, contexts, call = _ad_kernel_operands(g, Base.front(args))
    direction = _ad_kernel_direction(Val(A), active, only(_ad_without_slot_arrays((last(args),))))
    # The point's scalars are references in a tuple of active ports, and so
    # are the direction's.
    A isa Symbol || (direction = map(_ad_active_point_component, direction))
    _ad_kernel_pushforward(g.call, call, g.backend, point, direction, contexts)
end

function _ad_kernel_pushforward(adapter, call, backend, point, direction, contexts)
    value, tangents = _ad_backend_call(DifferentiationInterface.value_and_pushforward,
        call, backend, point, (direction,), contexts...)
    value, only(tangents)
end
function _ad_kernel_pushforward(::_ADConstantCall, call, backend, point, direction, contexts)
    value = _ad_kernel_primal(call, point, contexts)
    value, _ad_zero_tangent(value)
end

"""
    ad_value_and_jacobian_kernel(spec::KernelSpec, backend; active::Symbol, want::Symbol)

A callable `g` for the value of the array WANT port `want` of `spec` and its
Jacobian with respect to the HAVE port `active`, one floating-point vector:
`g(args...)` takes the HAVE values of `extract(spec; want)` in order and
returns `(value, jacobian)`. The Jacobian is a matrix with one row per entry
of the value, in `vec` order, and one column per entry of the active input.

It is a member of the family of [`ad_value_and_gradient_kernel`](@ref), and is
defined and called like it. The columns are the backend's forward derivatives
along the unit directions, so a call costs one forward sweep per entry of the
active input: natively one after another, in `jax_source` `jax.jacfwd`.
`cpp_source`, `js_source` and the FlatPPL export raise an error.
"""
function ad_value_and_jacobian_kernel(spec::KernelSpec,
                                      backend::DifferentiationInterface.AbstractADType;
                                      active::Union{Symbol,Tuple{Vararg{Symbol}}}, want::Symbol)
    active isa Symbol || throw(ArgumentError(
        "ad_value_and_jacobian_kernel differentiates in one vector, `active = :x`; got " *
        "active = $active. ad_value_and_pushforward_kernel takes several inputs"))
    _ad_derivative_kernel(:jacobian, spec, backend, active, want)
end

function (g::ADDerivativeKernel{:jacobian,A})(args::Vararg{Any,N}) where {A,N}
    N == g.inputs || _ad_kernel_arguments_error(g, N)
    active, point, contexts, call = _ad_kernel_operands(g, args)
    active isa AbstractVector || throw(ArgumentError(
        "ad_value_and_jacobian_kernel differentiates in one vector; the active value :$A has " *
        "type $(typeof(active))"))
    Base.require_one_based_indexing(active)
    _ad_kernel_jacobian(g.call, call, g.backend, point, contexts)
end

# DifferentiationInterface's own Jacobian picks how many directions run at once
# from the vector's length, which makes the call's type depend on data and
# dispatches it at run time. One direction at a time keeps every type known.
function _ad_kernel_jacobian(adapter, call, backend, point, contexts)
    isempty(point) && return _ad_kernel_zero_jacobian(call, point, contexts)
    direction = zero(point)
    direction[1] = true
    value, column = _ad_kernel_pushforward(adapter, call, backend, point, direction, contexts)
    _ad_jacobian_value(value)
    rows = length(value)
    jacobian = Matrix{eltype(value)}(undef, rows, length(point))
    copyto!(jacobian, 1, column, 1, rows)
    for k in 2:length(point)
        direction[k-1] = false
        direction[k] = true
        _, column = _ad_kernel_pushforward(adapter, call, backend, point, direction, contexts)
        copyto!(jacobian, (k - 1) * rows + 1, column, 1, rows)
    end
    value, jacobian
end
_ad_kernel_jacobian(::_ADConstantCall, call, backend, point, contexts) =
    _ad_kernel_zero_jacobian(call, point, contexts)
function _ad_kernel_zero_jacobian(call, point, contexts)
    value = _ad_kernel_primal(call, point, contexts)
    _ad_jacobian_value(value)
    value, zeros(eltype(value), length(value), length(point))
end
_ad_jacobian_value(::AbstractArray{<:AbstractFloat}) = nothing
@noinline _ad_jacobian_value(value) = throw(ArgumentError(
    "ad_value_and_jacobian_kernel needs a floating-point array WANT; got a $(typeof(value))" *
    (value isa Number ? ", whose derivative is a gradient (ad_value_and_gradient_kernel)" : "")))

# --- reverse with any result: a pullback --------------------------------------------

"""
    ad_value_and_pullback_kernel(spec::KernelSpec, backend; active, want::Symbol)

A callable `g` for the value of the WANT port `want` of `spec` and the
transposed Jacobian applied to one cotangent: `g(args..., cotangent)` takes
the HAVE values of `extract(spec; want)` in order and then a cotangent with
the structure of the WANT, and returns `(value, pulled)`. `pulled` is what
[`ad_value_and_gradient_kernel`](@ref) returns for the inner product of the
cotangent and the value: bare for `active = :x`, a record with one field per
input for a tuple.

It is the reverse member of that family for a WANT that is not one scalar (a
floating-point array, tuple or named tuple, or a scalar), and is defined and
called like it. The derivative is the backend's own reverse mode: natively
`backend` differentiates that inner product, and the value comes from one more
evaluation of the kernel; `jax_source` emits `jax.vjp`. `cpp_source`,
`js_source` and the FlatPPL export raise an error.
"""
ad_value_and_pullback_kernel(spec::KernelSpec,
                             backend::DifferentiationInterface.AbstractADType;
                             active::Union{Symbol,Tuple{Vararg{Symbol}}}, want::Symbol) =
    _ad_derivative_kernel(:pullback, spec, backend, active, want)

function (g::ADDerivativeKernel{:pullback})(args::Vararg{Any,N}) where {N}
    N == g.inputs + 1 || _ad_kernel_arguments_error(g, N)
    _, point, contexts, call = _ad_kernel_operands(g, Base.front(args))
    value = _ad_kernel_primal(call, point, contexts)
    cotangent = _ad_like_value(value, only(_ad_without_slot_arrays((last(args),))), "the cotangent of :$(g.want)")
    value, _ad_kernel_result(g, point,
        _ad_kernel_pullback(g.call, call, g.backend, point, cotangent, contexts))
end

_ad_kernel_pullback(adapter, call, backend, point, cotangent, contexts) =
    _ad_backend_call(DifferentiationInterface.gradient, _ADSeededCall{false,typeof(call)}(call),
        backend, point, _ad_seeded_contexts(contexts, cotangent)...)
_ad_kernel_pullback(::_ADConstantCall, call, backend, point, cotangent, contexts) =
    _ad_zero_cotangent(point)
