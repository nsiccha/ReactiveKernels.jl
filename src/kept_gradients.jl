# Gradients a non-allocating program keeps storage for
# ====================================================
#
# A kernel body calls an `ad_value_and_gradient_kernel` as it calls any
# function. That call prepares nothing, so any number of threads may make it at
# once, and it pays for that: the sub-kernel's arrays, their shadows and the
# gradient are new on every call. A program of `prepare_nonallocating` serves
# one caller at a time and has a slot for each step, so there the call is a step
# (`_KeptGradientStep`), and its slot keeps what repeated calls can share: the
# gradient `prepare_ad` prepares of the sub-kernel's own non-allocating program,
# and the array the derivative is written into. The derivative stays the
# backend's.
#
# The step computes what the plain call computes. It keeps nothing, and is the
# plain call, in three places: for argument types or a backend outside the rule
# (`_nonalloc_destination_op` below), inside a call that is itself
# differentiated, and in a loop where the derivative of an earlier iteration may
# still be read (`_body_buffers!`).

# `A` is the tuple type of the arguments, `V` and `D` the types of the value and
# of the derivative, and `S` that of the arguments' sizes (`_ad_shape`).
struct _KeptGradientStep{A<:Tuple,V,D,S,G<:ADValueAndGradientKernel}
    gradient::G
end
@inline (step::_KeptGradientStep)(args::Vararg{Any,N}) where {N} = step.gradient(args...)

# What a slot keeps. The type of a prepared gradient is known only once it is
# prepared, at the first call, so the slot holds it untyped, with a pointer to the
# compiled function that runs it on the typed fields (`_kept_pointer`). The
# program's call goes through that pointer and is not dispatched. The pointer is
# null until the first call prepares, and after a package image is loaded.
mutable struct _KeptGradient{A<:Tuple,V,D,S}
    evaluate::Any
    pointer::Ptr{Cvoid}
    # Other sizes than `shape`, and how many calls in a row have had them.
    times::Int
    shape::S
    other::S
    args::A
    value::V
    derivative::D
    _KeptGradient{A,V,D,S}() where {A,V,D,S} = new{A,V,D,S}(nothing, C_NULL, 0)
end
struct _KeptRun{E,K} end
@inline (::_KeptRun{E,K})(kept) where {E,K} = ((kept.evaluate::E)(kept::K); nothing)
@generated _kept_pointer(evaluate::E, kept::K) where {E,K} =
    :(@cfunction($(_KeptRun{E,K}()), Cvoid, (Any,)))
_nonalloc_slot(::_KeptGradientStep{A,V,D,S}, ::Type) where {A,V,D,S} =
    Ref{Union{Nothing,_KeptGradient{A,V,D,S}}}(nothing)
_nonalloc_slot_value(::Type{Union{Nothing,_KeptGradient{A,V,D,S}}}) where {A,V,D,S} = Tuple{V,D}
_nonalloc_fresh_step(::_KeptGradientStep) = true

# The derivative of one input: a number, or an array the step may write into.
_kept_derivative_leaf(T) = T <: Base.IEEEFloat || T <: Array{<:Base.IEEEFloat}
_kept_derivative_type(::Symbol, D) = _kept_derivative_leaf(D)
_kept_derivative_type(::Tuple, D) = D <: NamedTuple && all(_kept_derivative_leaf, fieldtypes(D))

# Reverse-mode Enzyme alone: `prepare_ad` differentiates a non-allocating
# program with it, and other backends keep their plain call.
_kept_gradient_backend(backend) = false
_kept_gradient_backend(backend::DifferentiationInterface.AutoEnzyme) =
    !(DifferentiationInterface.ADTypes.mode(backend) isa DifferentiationInterface.ADTypes.ForwardMode)

function _nonalloc_destination_op(g::ADDerivativeKernel{:gradient,A,I}, types) where {A,I}
    _kept_gradient_backend(g.backend) && length(types) == g.inputs &&
        all(T -> T isa DataType && isconcretetype(T), types) || return g
    # A view's derivative is an array of its own size, which the prepared
    # gradient of a view would not give.
    all(i -> _kept_derivative_leaf(types[i]), _ad_selector_indices(I)) || return g
    R = _static_type(g, types...)
    R isa DataType && isconcretetype(R) && R <: Tuple{Base.IEEEFloat,Any} || return g
    V, D = fieldtypes(R)
    _kept_derivative_type(A, D) || return g
    S = _static_type(_ad_shape, Tuple{types...})
    S isa DataType && isconcretetype(S) || return g
    _KeptGradientStep{Tuple{types...},V,D,S,typeof(g)}(g)
end

# --- a call --------------------------------------------------------------------

# The storage `ad_value_and_gradient!` writes the derivative `d` into. A number
# has none for one input, and a `Ref` beside others.
_kept_destination(d::Number) = nothing
_kept_destination(d::Array) = d
_kept_destination(d::NamedTuple) = map(x -> x isa Array ? x : Ref(x), values(d))

# A prepared gradient and the storage of its derivative. `clears`: the loaded
# Enzyme clears a non-finite adjoint in storage that is used again.
struct _KeptGradientCall{P,S}
    prepared::P
    destination::S
    clears::Bool
end
function (call::_KeptGradientCall)(kept::_KeptGradient)
    kept.value = first(ad_value_and_gradient!(call.prepared, call.destination, kept.args...))
    kept.derivative = _kept_read(kept.derivative, call.destination)
    _kept_finite!(kept, call.clears)
end
function (call::_KeptGradientCall{P,Nothing})(kept::_KeptGradient) where {P}
    kept.value, kept.derivative = ad_value_and_gradient(call.prepared, kept.args...)
    _kept_finite!(kept, call.clears)
end
# Registered Enzyme can keep a non-finite adjoint, and later derivatives would then
# be `NaN` too. The next call prepares a gradient anew there.
@inline function _kept_finite!(kept::_KeptGradient, clears::Bool)
    clears || isfinite(kept.value) && _kept_all_finite(kept.derivative) ||
        (kept.evaluate = nothing; kept.pointer = C_NULL)
    nothing
end
@inline _kept_all_finite(d::Number) = isfinite(d)
@inline _kept_all_finite(d::Array) = all(isfinite, d)
@inline _kept_all_finite(d::NamedTuple) = all(_kept_map(_kept_all_finite, values(d)))
# Answered by the Enzyme extension.
_backend_clears_adjoints(backend) = false
# The plain call, for a sub-kernel no gradient could be prepared of.
struct _KeptPlainCall{G}
    gradient::G
end
function (call::_KeptPlainCall)(kept::_KeptGradient)
    kept.value, kept.derivative = call.gradient(kept.args...)
    nothing
end
_kept_read(d::Array, destination) = d
@inline _kept_read(d::NamedTuple{N}, destination::Tuple) where {N} =
    NamedTuple{N}(map((x, y) -> x isa Array ? x : y[], values(d), destination))

# Whether the kept derivative may be written for `args`: it has the sizes of the
# active values, and no argument reads its memory, as when a caller passes the
# derivative it was given back in.
@inline _kept_fits(d::Number, x, args) = true
@inline _kept_fits(d::Array, x::Array, args) = size(d) == size(x) && !_replicated_alias(d, args)
@inline _kept_fits(d::NamedTuple, x::Tuple, args) = _kept_all_fit(values(d), x, args)
@inline _kept_all_fit(::Tuple{}, ::Tuple{}, args) = true
@inline _kept_all_fit(d::Tuple, x::Tuple, args) =
    _kept_fits(first(d), first(x), args) && _kept_all_fit(Base.tail(d), Base.tail(x), args)

_kept_new_derivative(::Type{D}, x::Number) where {D<:Number} = zero(D)
_kept_new_derivative(::Type{D}, x::Array) where {D<:Array} = similar(x)::D
_kept_new_derivative(::Type{D}, x::Tuple) where {D<:NamedTuple} =
    D(map(_kept_new_derivative, fieldtypes(D), x))

# Preparing for other sizes costs as much as hundreds of plain calls. A loop over
# rows of different lengths would do so in every pass, so other sizes have the
# plain call until this many calls in a row have had the same ones.
const _KEPT_OTHER_SIZES = 256
@noinline function _kept_moves!(kept::_KeptGradient, shape)
    kept.times = kept.times > 0 && _ad_same_shape(shape, kept.other) ? kept.times + 1 : 1
    kept.other = shape
    kept.times < _KEPT_OTHER_SIZES && return false
    kept.evaluate, kept.pointer = nothing, C_NULL
    true
end

# A new array for the derivative, and for new sizes the prepared gradient.
@noinline function _kept_renew!(kept::_KeptGradient{A,V,D}, g, active) where {A,V,D}
    evaluate = kept.evaluate
    if !(evaluate isa _KeptPlainCall)
        prepared = evaluate === nothing ? _kept_prepare(g, kept.args) : evaluate.prepared
        if prepared === nothing
            kept.shape = _ad_shape(kept.args)
            kept.evaluate = _KeptPlainCall(g)
        else
            kept.shape, kept.times = _ad_shape(kept.args), 0
            kept.derivative = _kept_new_derivative(D, active)
            kept.evaluate = _KeptGradientCall(prepared, _kept_destination(kept.derivative),
                _backend_clears_adjoints(g.backend))
        end
    end
    kept.pointer = _kept_pointer(kept.evaluate, kept)
    nothing
end
# `@cfunction` needs `_kept_renew!` defined before this.
@inline function _kept_gradient!(kept::_KeptGradient, g::ADDerivativeKernel{M,A,I},
                                 args::Tuple) where {M,A,I}
    active = _ad_active_arguments(args, Val(I))
    shape = _ad_shape(args)
    if kept.pointer !== C_NULL
        _ad_same_shape(shape, kept.shape) ? (kept.times = 0) : _kept_moves!(kept, shape) || return g(args...)
    end
    kept.args = args
    if kept.pointer === C_NULL || !_kept_fits(kept.derivative, active, args)
        # What it prepares has a type of its own at each call site.
        ccall(@cfunction(_kept_renew!, Cvoid, (Any, Any, Any)), Cvoid, (Any, Any, Any), kept, g, active)
    end
    ccall(kept.pointer, Cvoid, (Any,), kept)
    (kept.value, kept.derivative)
end

# The kernel runs first at the arguments of the call. If it throws there, that
# is the call's error, and the next call prepares. A sub-kernel that runs, and
# that the plain call may still differentiate, keeps its plain call when its
# preparation fails, with a warning.
function _kept_prepare(g::ADValueAndGradientKernel, args)
    kernel = prepare_nonallocating(extract(g.spec; want = g.want))
    kernel(args...)
    try
        prepare_ad(kernel, g.backend, args...; active = _ad_kernel_active(g))
    catch err
        err isa InterruptException && rethrow()
        @warn "no reusable gradient could be prepared for a call of an " *
              "ad_value_and_gradient_kernel inside a prepare_nonallocating program, so " *
              "that call allocates" kernel = g exception = err maxlog = 1
        nothing
    end
end
