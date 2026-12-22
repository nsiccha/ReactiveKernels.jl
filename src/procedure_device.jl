# The device form of a method made of kernels. `ProceduresDevice` runs any array
# code; this file is the part that knows a kernel.

# A declared `Array` input takes the device's array of the same entries and rank.
(::_AuthoredInputCheck{Array{T,N}})(::ProceduresDevice.DeviceArray{T,N}) where {T,N} = nothing

# A prepared kernel as plain data: its generated code, and its bound data, which
# all slots read.
struct _DeviceKernel{F,C<:Tuple,O<:Tuple}
    native::F
    constants::C
    callables::O
end
_DeviceKernel(k::PreparedKernel) = _DeviceKernel(k.f, k.constants, k.callables)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_DeviceKernel, arguments...) =
    @inline k.native(map(c -> _of_all_slots(arena, c), k.constants), k.callables, arguments...)
# Inside a gradient, where the argument is an array that is only read, so are the data.
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_DeviceKernel, q::ProceduresDevice.Unstored) =
    @inline k.native(ProceduresDevice.unstored(map(c -> _of_all_slots(arena, c), k.constants)), k.callables, q)
@inline _of_all_slots(arena, x) = x
@inline _of_all_slots(arena, x::AbstractArray) = ProceduresDevice.SharedArray(arena, x)
@inline _of_all_slots(arena, x::AbstractRange) = x
@inline _of_all_slots(arena, x::Union{Tuple,NamedTuple}) = map(y -> _of_all_slots(arena, y), x)
ProceduresDevice.moved(to, k::_DeviceKernel) =
    _DeviceKernel(k.native, ProceduresDevice.moved(to, k.constants), k.callables)

# What stands for a callee inside a slot.
_device_binding(f) = f
_device_binding(k::PreparedKernel) = _DeviceKernel(k)
_device_binding(spec::KernelSpec) = _DeviceKernel(KernelCallee(spec).prepared)
ProceduresDevice.device_callee(c::KernelCallee, externals) = _DeviceKernel(c.prepared)
ProceduresDevice.device_callee(c::Union{Procedures.External,Procedures.FunctionCallee}, externals) =
    _device_binding(Procedures.callable(c, externals))

ProceduresDevice.DeviceGradient(spec::KernelSpec, data...) =
    ProceduresDevice.DeviceGradient(KernelCallee(spec).prepared, data...)
function ProceduresDevice.DeviceGradient(kernel::PreparedKernel, data...)
    isempty(data) || throw(Procedures.ProcedureError(
        "bind the data of a kernel to it (`bound`); `DeviceGradient` takes arrays beside it only for a function"))
    have, want = length(inputs(kernel)), length(outputs(kernel))
    have == want == 1 || throw(Procedures.ProcedureError(
        "the gradient inside a method needs a kernel with one input left and one number wanted, not ",
        have, " inputs and ", want, " outputs"))
    ProceduresDevice.DeviceGradient(_DeviceKernel(kernel), ())
end

"""
    prepare_nonallocating(procedure::Procedures.Procedure; externals = (;))

A procedure that runs for one item in storage it keeps and allocates nothing
once that storage is there. It needs no extension. See
[`ProceduresDevice.prepare_single`](@ref).
"""
prepare_nonallocating(p::Procedures.Procedure; externals::NamedTuple = NamedTuple()) =
    ProceduresDevice.prepare_single(p; externals)
