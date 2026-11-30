# Density-only readiness probe for the four Wren announcement models.
# Run in a consumer environment with ReactiveKernelsPPL, WrenCore, WrenDists,
# and LogExpFunctions. No sampling, data download, or timing comparison.
# Source: https://juliabayes.org/previews/PR70/news/posts/2026-12-01-announcing-wren/
module WrenAnnouncementProbe

using ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren, rkppl_source
using WrenCore: WrenCore, @wren
using WrenDists: Normal, Categorical
using LogExpFunctions: softmax
using Test

@wren function mnist_naive(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
end

@wren function mnist_batch(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @batch for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
end

@wren function mnist_manual(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @addloglikelihood sum(log, probabilities[y .+ C .* (0:(N-1))])
end

@wren function mnist_batch_tracked(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @batch for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
    @track accuracy = sum(map(argmax, eachcol(probabilities)) .== y) / N
end

const MODELS = (mnist_naive, mnist_batch, mnist_manual, mnist_batch_tracked)

function probe(n)
    X = reshape(sin.(collect(1.0:2n)), n, 2)
    y = [mod(i, 3) + 1 for i in 1:n]
    point = (; W = [0.3 -0.2; 0.1 0.4], b = [0.2, -0.1])
    reference = nothing
    for constructor in MODELS
        name = nameof(constructor)
        model = constructor(X, y, 3) | (; y)
        expected = WrenCore.logjoint(model, WrenCore.VarNamedTuple(; point...))
        @test isfinite(expected)
        reference === nothing ? (reference = expected) : (@test expected ≈ reference)
        println("WREN model=", name, " n=", n, " logjoint=", expected)
        stage = :source
        try
            source = rkppl_source(model)
            println("TRANSLATED SOURCE model=", name, " n=", n)
            Base.show_unquoted(stdout, source)
            println()
            stage = :lower
            plan = from_wren(model)
            stage = :build
            built = build_kernel(plan)
            query = prepare_query(built, plan, :sampler)
            u = unconstrain(built.layout, point)
            stage = :evaluate
            actual = Base.invokelatest(query, u) - logjac(built.layout, u)
            @test actual ≈ expected rtol=1e-10 atol=1e-10
            println("DENSITY_PASS model=", name, " n=", n, " logjoint=", actual)
        catch err
            err isa Test.TestSetException && rethrow()
            println("TRANSLATION_GAP model=", name, " n=", n,
                " stage=", stage, " exception=", typeof(err))
            showerror(stdout, err)
            println()
        end
        flush(stdout)
    end
end

@testset "Wren announcement density readiness" begin
    for n in (1, 4)
        probe(n)
    end
end

end
