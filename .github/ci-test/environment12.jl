# ARGS: checkout. The packages that the search and `own_ways.jl` load, without Enzyme.
using Pkg
include(joinpath(ARGS[1], "deps", "source_dependencies.jl"))
top, beside = ARGS[1], ("ReactiveKernelsDistributionKernels", "ReactiveKernelsDerivatives")
Pkg.develop([PackageSpec(path = top); [PackageSpec(path = joinpath(top, "packages", n)) for n in beside]; rk_source_dependencies(; names = ("MutatingFunctions",))])
Pkg.add(["Test", "LinearAlgebra"])
Pkg.status()
