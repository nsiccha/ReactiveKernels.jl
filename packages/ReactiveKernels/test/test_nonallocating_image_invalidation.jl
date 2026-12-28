using Test
include("image_invalidation.jl")

# ReactiveKernels caches compiled code in its package image. Loading the
# MutatingFunctions extension dropped 212 of those functions: it adds methods to
# `_nested_plate_result_type` and `prepare_nonallocating`, whose callers were
# compiled for the methods the package has without it. The extension's own
# workload then cached many of them again, and every process loaded both copies.
# `test_image_invalidation.jl` defines a stand-in for each such function, so it
# cannot see one that nobody listed. This loads the extension itself.
#
# It reads the Julia 1.10 log of dropped method instances, as
# `test_symbol_invalidation.jl` does.
if VERSION < v"1.11-"
    @testset "the MutatingFunctions extension drops no cached code" begin
        script = raw"""
            using ReactiveKernels
            # MutatingFunctions loads these two. What they drop is not the
            # extension's doing.
            using SparseArrays, Statistics
            const RK = ReactiveKernels
            struct GuardValue end
            guard_predicate(x::Int) = x > 0
            RK._any_of(guard_predicate, Any[1, 2])
            # A dropped caller is followed by its depth in the log; the callee
            # whose method table changed is not.
            dropped(log) = unique(log[i].def for i in 1:length(log)-1 if
                log[i+1] isa Integer && log[i] isa Core.MethodInstance &&
                log[i].def isa Method && log[i].def.module === RK)
            records = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            using MutatingFunctions
            loaded = length(records)
            guard_predicate(::GuardValue) = false
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            @assert Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
            # The log sees the package's own dropped functions at all.
            @assert !isempty(dropped(records[loaded+1:end]))
            foreach(println, dropped(records[1:loaded]))
            """
        out = read(`$(Base.julia_cmd()) --startup-file=no
                   --project=$(Base.active_project()) -e $script`, String)
        @test out == ""
    end

    # The extension's image holds the code that prepares a non-allocating
    # kernel, which the package's own image lacks. Distributions brings
    # DataStructures and FillArrays, whose methods dropped 354 of these
    # functions (snag loading-distribu-b0c5a0fa).
    @testset "other packages' methods drop no code from the extension's image" begin
        test_image_keeps_code("using ReactiveKernels, MutatingFunctions\n" * _PROBE_TOOLS * _IMAGE_PROBE, 29)
    end
end
