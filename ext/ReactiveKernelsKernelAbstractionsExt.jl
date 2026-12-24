module ReactiveKernelsKernelAbstractionsExt

# A method for many slots as one kernel of KernelAbstractions, for arrays of any
# of its devices.

using KernelAbstractions
using KernelAbstractions: Adapt, synchronize
using ReactiveKernels.ProceduresDevice
import ReactiveKernels.ProceduresDevice: Both, DeviceCut, DeviceGradient, FlatLists, Shared, SlotLists, launch!
using ReactiveKernels: _DeviceKernel, _OwnResults
using ReactiveKernels.Procedures: MappedFunction

# Every field of these moves to the device, also one that is added later.
for T in (:DeviceGradient, :_DeviceKernel, :_OwnResults, :MappedFunction, :Shared, :FlatLists, :SlotLists, :Both)
    @eval Adapt.@adapt_structure $T
end

@kernel function over_slots!(numbers, run, f, callees, buffers, shadows, results, inputs, slots, taken)
    slot = @index(Global, Linear)
    @inbounds numbers[slot] = run(f, callees, buffers, shadows, slot, slots, results, inputs, taken)
end
# Before version 0.10 a kernel on `CPU()` runs as ordinary code, in which a callee may
# throw where an earlier failure left it without entries. Every other backend
# compiles it as for a GPU, and so does `CPU()` since then: nothing is caught there.
_runner(backend) = run_slot!
@static if pkgversion(KernelAbstractions) < v"0.10"
    _runner(::CPU) = ProceduresDevice.run_slot_caught!
end

ProceduresDevice.launch!(m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple) =
    launch!(get_backend(numbers), m, numbers, results, inputs)
ProceduresDevice.launch!(backend::Backend, d::DeviceCut, supply!::F, numbers::AbstractVector{Int}, results::Tuple, inputs::Tuple) where {F} =
    ProceduresDevice._launch_cut!((m, arrays...) -> launch!(backend, m, arrays...), d, supply!, numbers, results, inputs)
function ProceduresDevice.launch!(backend::Backend, m::DeviceMethod, numbers::AbstractArray{Int}, results::Tuple, inputs::Tuple)
    ProceduresDevice.check_slots(m.slots, numbers, results, inputs)
    # Work the caller queued on the same arrays has to end first: another
    # library may own them and know nothing of this queue.
    synchronize(backend)
    run = _runner(backend)
    # Without a `catch` there is no second run, with Julia's own arrays.
    callees = run === run_slot! ? m.callees : ProceduresDevice._or_on_julias(m)
    over_slots!(backend)(numbers, run, m.f, callees, m.buffers, m.shadows, results, inputs, m.slots, m.taken; ndrange = m.slots)
    synchronize(backend)
    numbers
end

end
