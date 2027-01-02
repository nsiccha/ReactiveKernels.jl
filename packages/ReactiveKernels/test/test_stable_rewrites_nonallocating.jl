# The test sets of test_stable_rewrites.jl that also prepare with
# `prepare_nonallocating` when the optional MutatingFunctions extension is
# loaded (run_nonallocating_integration.jl; the core suite runs the whole file
# without it), and one rewrite of `prepare` beside the extension.
using ReactiveKernels, MutatingFunctions, Test
include("run_files.jl")

@test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
@testset "stable rewrites with MutatingFunctions loaded" begin
    RunFiles.load(@__MODULE__, only(RunFiles.choose(
        ["test_stable_rewrites.jl:log(exp(u)) across statements",
         "test_stable_rewrites.jl:plate outputs and inline predictors",
         "test_stable_rewrites.jl:log of logistic through plates, calls and indices",
         "test_stable_rewrites.jl:the written logistic with dots",
         "test_stable_rewrites.jl:the written logistic of a whole number",
         "test_stable_rewrites.jl:a whole-number exponent beside a literal of 32 bits",
         "test_stable_rewrites.jl:the written logistic of a rational number",
         "test_stable_rewrites.jl:the written logistic of a tuple",
         "test_stable_rewrites.jl:errors in dotted logarithms",
         "test_stable_rewrites.jl:a block that ends by assigning a name"],
        ["test_stable_rewrites.jl"]; dir = @__DIR__)))
    # A write that another name for the array may see, between a value and its reader.
    RunFiles.load(@__MODULE__, only(RunFiles.choose(
        ["test_stable_shared_memory.jl:a write through a second name"],
        ["test_stable_shared_memory.jl"]; dir = @__DIR__)))
    # The names of a `let`, a loop or a `catch`.
    RunFiles.load(@__MODULE__, only(RunFiles.choose(
        ["test_stable_scopes.jl:a prepared kernel"], ["test_stable_scopes.jl"]; dir = @__DIR__)))
end
