module ReactiveKernelsKernelAbstractionsExt

# A method for many slots as one kernel of KernelAbstractions, for arrays of any
# of its devices.

using KernelAbstractions
using KernelAbstractions: Adapt, synchronize
using ReactiveKernels.ProceduresDevice
import ReactiveKernels.ProceduresDevice: DeviceGradient, Shared, launch!
using ReactiveKernels: _DeviceKernel
using ReactiveKernels.Procedures: MappedFunction

Adapt.adapt_structure(to, c::DeviceGradient) = DeviceGradient(Adapt.adapt(to, c.density), Adapt.adapt(to, c.data))
Adapt.adapt_structure(to, k::_DeviceKernel) = _DeviceKernel(k.native, Adapt.adapt(to, k.constants), k.callables)
Adapt.adapt_structure(to, m::MappedFunction) = MappedFunction(Adapt.adapt(to, m.f), m.mapped)
Adapt.adapt_structure(to, s::Shared) = Shared(Adapt.adapt(to, s.array))

@kernel function over_slots!(numbers, f, callees, buffers, shadows, results, inputs, slots)
    slot = @index(Global, Linear)
    @inbounds numbers[slot] = run_slot!(f, callees, buffers, shadows, slot, slots, results, inputs)
end

ProceduresDevice.launch!(m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple) =
    launch_kernel!(m, numbers, results, inputs)
function launch_kernel!(m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple)
    ProceduresDevice.check_slots(m.slots, numbers, results, inputs)
    backend = get_backend(numbers)
    # Work the caller queued on the same arrays has to end first: another
    # library may own them and know nothing of this queue.
    synchronize(backend)
    over_slots!(backend)(numbers, m.f, m.callees, m.buffers, m.shadows, results, inputs, m.slots; ndrange = m.slots)
    synchronize(backend)
    numbers
end

end
