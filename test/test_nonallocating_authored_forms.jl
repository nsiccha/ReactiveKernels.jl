# Two files of the default suite whose checks of `prepare_nonallocating` need the
# unregistered MutatingFunctions. Runs through `test/run_nonallocating_integration.jl`.
using MutatingFunctions, Test
# One enclosing testset, so that a failing one does not end the file before the later ones.
@testset "slurped names and dotted calls with MutatingFunctions loaded" begin
    include("test_slurped_names.jl")
    include("test_native_broadcast.jl")
end
