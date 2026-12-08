# test_stable_rewrites.jl with the optional MutatingFunctions extension
# loaded, so its plate-output and inline-predictor kernels are also prepared
# with `prepare_nonallocating` (run_nonallocating_integration.jl; RK's runner
# never loads the extension, see test_nonallocating_core.jl).
using ReactiveKernels, MutatingFunctions, Test

@test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
# One enclosing testset, as RK's runner gives the file, so a failing testset
# does not end the file before the later ones (the plate-output and
# inline-predictor kernels that need the extension come late).
@testset "stable rewrites with MutatingFunctions loaded" begin
    include("test_stable_rewrites.jl")
end
