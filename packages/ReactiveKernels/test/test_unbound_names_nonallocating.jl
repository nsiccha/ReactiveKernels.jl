module UnboundNamesNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test

# `prepare_nonallocating` reports a name nothing defines as `prepare` does
# (`test_unbound_names.jl`).
@kernel arm(x::Vector{Float64}, taken::Bool) = begin
    z = x .+ 1
    y = taken ? nowhere(2 .* z) : sum(z)
end
@kernel complete(x::Vector{Float64}) = begin
    z = x .+ 1
    y = sum(z)
end

@testset "undefined names: nonallocating kernels" begin
    warning = (:warn, r"`nowhere` is not defined in module `.*`; the recipe `y = ")
    x = [1.0, 2.0]
    kernel = @test_logs warning match_mode = :any prepare_nonallocating(arm)
    @test kernel(x, false) == 5.0
    @test_throws UndefVarError kernel(x, true)

    ordinary = prepare(arm)
    g = kernel_graph(arm)
    for refuse in (() -> prepare_nonallocating(arm; unbound_names = :error),
                   () -> prepare_nonallocating(plan(arm); unbound_names = :error),
                   () -> prepare_nonallocating(g; have = Tuple(inputs(arm)),
                                               want = Tuple(outputs(arm)), unbound_names = :error),
                   () -> prepare_nonallocating(ordinary; unbound_names = :error),
                   () -> prepare_nonallocating(ordinary, x, false; unbound_names = :error),
                   () -> prepare_nonallocating(arm; bound = (; x), unbound_names = :error))
        @test_throws UnboundNameError refuse()
    end
    @test prepare_nonallocating(complete; unbound_names = :error)(x) == 5.0
end
end
