# test_stable_rewrites.jl with the optional MutatingFunctions extension
# loaded, so its plate-output and inline-predictor kernels are also prepared
# with `prepare_nonallocating` (run_nonallocating_integration.jl; RK's runner
# never loads the extension, see test_nonallocating_core.jl).
using ReactiveKernels, MutatingFunctions, Test

@test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
include("test_stable_rewrites.jl")
