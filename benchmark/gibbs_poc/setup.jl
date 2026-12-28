# Materialize a local environment for the Gibbs proof of concept: develop the
# repo checkout and add the two sampling helpers used only by the demo drivers.
import Pkg
repo = dirname(dirname(@__DIR__))            # benchmark/gibbs_poc -> repo root
include(joinpath(repo, "deps", "source_dependencies.jl"))
Pkg.activate(@__DIR__)
Pkg.add(["Distributions", "StableRNGs"])
Pkg.develop([Pkg.PackageSpec(path = joinpath(repo, "packages", "ReactiveKernels")); rk_source_dependencies()])
Pkg.precompile()
println("gibbs_poc env ready at ", @__DIR__)
