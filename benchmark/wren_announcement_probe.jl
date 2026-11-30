# Density-only readiness probe for the four Wren announcement models.
# Run in a consumer environment with ReactiveKernelsPPL, WrenCore, WrenDists,
# and LogExpFunctions. No sampling, data download, or timing comparison.
# Source: https://juliabayes.org/previews/PR70/news/posts/2026-12-01-announcing-wren/
isdefined(@__MODULE__, :WrenAnnouncementModels) || include("wren_announcement_models.jl")

module WrenAnnouncementProbe

using ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren, rkppl_source
using WrenCore: WrenCore, @wren
using WrenDists: Normal, Categorical
using LogExpFunctions: softmax
using Test

using ..WrenAnnouncementModels: MODELS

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
