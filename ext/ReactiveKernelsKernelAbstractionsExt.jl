module ReactiveKernelsKernelAbstractionsExt

# A method for many slots as one kernel of KernelAbstractions, for arrays of any
# of its devices.

using KernelAbstractions
using KernelAbstractions: Adapt, synchronize
using ReactiveKernels.ProceduresDevice
import ReactiveKernels.ProceduresDevice: Both, DeviceCut, DeviceGradient, Shared, launch!
using ReactiveKernels: _DeviceKernel, _SlotGradient, _with_moved
using ReactiveKernels.Procedures: MappedFunction

Adapt.adapt_structure(to, c::DeviceGradient) = DeviceGradient(Adapt.adapt(to, c.density), Adapt.adapt(to, c.data))
Adapt.adapt_structure(to, k::_DeviceKernel) = _DeviceKernel(k.native, Adapt.adapt(to, k.constants),
    map(f -> _with_moved(x -> Adapt.adapt(to, x), f), k.callables))
Adapt.adapt_structure(to, g::_SlotGradient) = _with_moved(x -> Adapt.adapt(to, x), g)
Adapt.adapt_structure(to, m::MappedFunction) = MappedFunction(Adapt.adapt(to, m.f), m.mapped)
Adapt.adapt_structure(to, s::Shared) = Shared(Adapt.adapt(to, s.array))
Adapt.adapt_structure(to, b::Both) = Both(b.kept, Adapt.adapt(to, b.array))

@kernel function over_slots!(numbers, run, f, callees, buffers, shadows, results, inputs, slots, taken)
    slot = @index(Global, Linear)
    @inbounds numbers[slot] = run(f, callees, buffers, shadows, slot, slots, results, inputs, taken)
end
# Before version 0.10 a kernel on `CPU()` runs as ordinary code, in which a callee may
# throw where an earlier failure left it without entries. Every other backend
# compiles it as for a GPU, and so does `CPU()` since then: nothing is caught there.
_runner(backend) = run_slot!
_compiles(backend) = true
@static if pkgversion(KernelAbstractions) < v"0.10"
    _runner(::CPU) = ProceduresDevice.run_slot_caught!
    _compiles(::CPU) = false
end

ProceduresDevice.launch!(m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple) =
    launch!(get_backend(numbers), m, numbers, results, inputs)
ProceduresDevice.launch!(backend::Backend, d::DeviceCut, supply!::F, numbers::AbstractVector{Int}, results::Tuple, inputs::Tuple) where {F} =
    ProceduresDevice._launch_cut!((m, arrays...) -> launch!(backend, m, arrays...), d, supply!, numbers, results, inputs)
function ProceduresDevice.launch!(backend::Backend, m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple)
    _compiles(backend) && ProceduresDevice.check_compiles(m.callees)
    ProceduresDevice.check_slots(m.slots, numbers, results, inputs)
    # Work the caller queued on the same arrays has to end first: another
    # library may own them and know nothing of this queue.
    synchronize(backend)
    over_slots!(backend)(numbers, _runner(backend), m.f, m.callees, m.buffers, m.shadows, results, inputs, m.slots, m.taken; ndrange = m.slots)
    synchronize(backend)
    numbers
end

end
