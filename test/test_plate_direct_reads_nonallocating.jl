# test_plate_direct_reads.jl with the optional MutatingFunctions extension
# loaded, so its kernels are also prepared with `prepare_nonallocating`
# (run_nonallocating_integration.jl).
using ReactiveKernels, MutatingFunctions, Test

@test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
@testset "direct reads with MutatingFunctions loaded" begin
    include("test_plate_direct_reads.jl")
end
