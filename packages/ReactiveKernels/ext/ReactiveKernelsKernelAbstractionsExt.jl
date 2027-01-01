module ReactiveKernelsKernelAbstractionsExt

# A method for many slots as one kernel of KernelAbstractions, for arrays of any
# of its devices.

using KernelAbstractions
using KernelAbstractions: Adapt, synchronize
using ReactiveKernels.ProceduresDevice
import ReactiveKernels.ProceduresDevice: Both, DeviceCut, DeviceGradient, FlatLists, Shared, SlotLists, THREW, launch!
using ReactiveKernels: DerivativeRule, ScalarDerivativeRule, _DeviceKernel, _InArena, _LoopInArena, _OwnResults, _PlainBranch, _SlotGradient, _TracedFunction, _with_moved, check_rules_compile
using ReactiveKernels.Procedures: MappedFunction

# Every field of these moves to the device, also one that is added later.
for T in (:DeviceGradient, :_DeviceKernel, :_OwnResults, :MappedFunction, :Shared, :Both)
    @eval Adapt.@adapt_structure $T
end
# The vectors that a list was packed from stay behind: a launch compares them before it starts.
Adapt.adapt_structure(to, l::FlatLists) = FlatLists(Adapt.adapt(to, l.entries), Adapt.adapt(to, l.ends))
Adapt.adapt_structure(to, l::SlotLists) = SlotLists(Adapt.adapt(to, l.lists), Adapt.adapt(to, l.before), Adapt.adapt(to, l.count))
# And of a kernel's callables the data of the derivatives and the rules in them.
Adapt.adapt_structure(to, f::Union{_InArena,_LoopInArena,_PlainBranch,_SlotGradient,_TracedFunction,DerivativeRule,ScalarDerivativeRule}) = _with_moved(x -> Adapt.adapt(to, x), f)

# The number of an item that has begun and not ended. `launch!` returns none of these.
const BEGUN = typemin(Int)
@kernel function over_slots!(numbers, run, f, callees, buffers, shadows, results, inputs, slots, taken)
    slot = @index(Global, Linear)
    # On a device, an error ends the item that throws it, and the others go on.
    @inbounds numbers[slot] = BEGUN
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
    ProceduresDevice._check_compared(m.checks, inputs, m.slots)
    # Work the caller queued on the same arrays has to end first: another
    # library may own them and know nothing of this queue.
    synchronize(backend)
    run = _runner(backend)
    run === run_slot! && (ProceduresDevice.check_compiles(m.callees); check_rules_compile(m.callees))
    # Without a `catch` there is no second run, with Julia's own arrays.
    callees = run === run_slot! ? m.callees : ProceduresDevice._or_on_julias(m)
    try
        over_slots!(backend)(numbers, run, m.f, callees, m.buffers, m.shadows, results, inputs, m.slots, m.taken; ndrange = m.slots)
        synchronize(backend)
    catch e
        # Without such a number, nothing says which item it was.
        _item_threw(e) && any(==(BEGUN), numbers) || rethrow()
        numbers .= ifelse.(numbers .== BEGUN, THREW, numbers)
    end
    numbers
end
# A device says after the launch that an item threw. CUDA and KernelAbstractions each have
# a type of their own for that, with this name. An error of any other type is thrown on.
_item_threw(e) = nameof(typeof(e)) === :KernelException

end
