# Local environment for the CGGibbs benchmark: develop the repo checkout and add
# the two non-stdlib helpers the driver uses directly.
import Pkg
repo = dirname(dirname(@__DIR__))            # benchmark/cggibbs -> repo root
include(joinpath(repo, "deps", "source_dependencies.jl"))
Pkg.activate(@__DIR__)
Pkg.develop([Pkg.PackageSpec(path = joinpath(repo, "packages", "ReactiveKernels")); rk_source_dependencies()])
Pkg.add(["StableRNGs", "LogExpFunctions"])
# The historical AdvancedHMC comparison is retired; the native driver needs
# neither that inference stack nor its comparison-only environment.
Pkg.precompile()
println("cggibbs env ready at ", @__DIR__)
