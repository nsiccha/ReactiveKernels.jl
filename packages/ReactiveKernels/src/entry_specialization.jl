# The methods a caller enters a prepared program through only pass its arguments on.
# Julia compiles such a method for any `Function`, not for the one it is given, and
# without a type parameter for their number for any arguments at all. Wherever the call
# is not inlined, it then finds the program at run time and allocates, in every call.
# So each of these methods takes `args::Vararg{Any,N}`, and this mark, which Base sets
# on its own `allocated`, has Julia compile it for the types of the functions given.
_compile_for_functions!(method::Method) = (method.called = 0xff; nothing)

# The positional method, and for one with keywords its keyword method and their body.
function _entry_methods(@nospecialize(signature::Type))
    method = which(signature)
    isempty(Base.kwarg_decl(method)) && return Method[method]
    Method[method, which(Tuple{typeof(Core.kwcall),NamedTuple,signature.parameters...}),
           methods(Base.bodyfunction(method))...]
end

function _entry_signatures()
    kernels = (PreparedKernel, NonAllocatingKernel, _ShapedKernel, ReplicatedKernel,
        GraphReplicatedKernel, BorrowedBatchedKernel, _ScheduledBatchedKernel, _ReplicatedADKernel,
        _KernelSignatureCallable, _CompiledHelper,
        # Its method for more operands than `_PLATE_CALL_MAX_ARGUMENTS`.
        _KernelPreparedChild,
        (ADDerivativeKernel{mode} for mode in (:gradient, :pullback, :pushforward, :jacobian))...)
    writers = (_IntoWriter, _KernelSignatureCallable{<:_IntoWriter})
    batch_writers = (_IntoBatchWriter, _KernelSignatureCallable{<:_IntoBatchWriter})
    signatures = Any[Tuple{kernel,Vararg{Any}} for kernel in kernels]
    append!(signatures, Any[Tuple{writer,AbstractArray,Vararg{Any}} for writer in writers])
    append!(signatures, Any[Tuple{writer,Any,Vararg{Any}} for writer in batch_writers])
    # Each with its arguments before the kernel's own.
    for (prepared, leading, entries) in (
            (PreparedADKernel, (), (ad_gradient, ad_value_and_gradient, ad_value_gradient_and_retained)),
            (PreparedADKernel, (Any,), (ad_value_and_gradient!, ad_value_gradient_and_retained!)),
            (_ReplicatedADKernel, (), (ad_gradient, ad_value_and_gradient)),
            (PreparedADPullback, (Any,), (ad_pullback, ad_value_and_pullback)),
            (PreparedADPullback, (Any, Any), (ad_value_and_pullback!,)),
            (PreparedADPushforward, (Any,), (ad_pushforward, ad_value_and_pushforward)),
            (PreparedADHVP, (Any,), (ad_hvp, ad_gradient_and_hvp)),
            (PreparedADHVP, (Tuple, Any), (ad_hvp!,)),
            (PreparedADHVP, (Any, Tuple, Any), (ad_gradient_and_hvp!,)),
            (PreparedADThird, (Any,), (ad_third, ad_gradient_hvp_and_third)),
            (PreparedADThird, (Tuple, Any), (ad_third!,)),
            (PreparedADThird, (Any, Tuple, Tuple, Any), (ad_gradient_hvp_and_third!,)),
            (PreparedADAccumulator, (), (ad_accumulator_storage,)),
            (PreparedADAccumulator, (Any, Any, Real), (ad_accumulate!,)))
        append!(signatures, Any[Tuple{typeof(entry),prepared,leading...,Vararg{Any}} for entry in entries])
    end
    signatures
end

_mark_entries!() = foreach(signature -> foreach(_compile_for_functions!, _entry_methods(signature)),
    _entry_signatures())
