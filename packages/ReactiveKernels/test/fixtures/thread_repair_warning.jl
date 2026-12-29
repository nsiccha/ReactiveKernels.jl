# Beside another thread a reverse gradient needs a repair that a registered Enzyme
# cannot report, and the core says so once per process
# (`test_threaded_reverse_repairs.jl`). Julia 1.12 starts with a second thread.
asks_for_thread_repair(log) = log.level == Base.CoreLogging.Warn &&
    log._module === Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt) &&
    occursin("concurrent_gc_safepoints", string(log.message))
const MAY_ASK_FOR_THREAD_REPAIR = !isdefined(Enzyme, :require_dogfood_repairs) &&
    Threads.nthreads(:default) + Threads.nthreads(:interactive) > 1
