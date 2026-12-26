# The environment the test files load: this package with every test dependency, the
# packages beside it and the pinned sources, ReactiveKernelsPPL included.
using Pkg, TOML
include(joinpath(@__DIR__, "..", "..", "deps", "source_dependencies.jl"))
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
project = TOML.parsefile(joinpath(ROOT, "Project.toml"))
beside = ("ReactiveKernelsCompatibilityExamples", "ReactiveKernelsDistributionKernels",
          "ReactiveKernelsPPLExamples", "ReactiveKernelsDerivatives",
          "ReactiveKernelsJS", "ReactiveKernelsFlatPPL", "ReactiveKernelsCpp", "ReactiveKernelsWGSL", "ReactiveKernelsJAX")
Pkg.develop([PackageSpec(path = ROOT);
             [PackageSpec(path = joinpath(ROOT, "packages", name)) for name in beside if isdir(joinpath(ROOT, "packages", name))];
             rk_source_dependencies(; projects = (RK_SOURCE_PROJECTS..., RK_PACKAGES_PROJECT))])
present = Set(keys(Pkg.project().dependencies))
wanted = Set{String}(["Logging", "Profile", "REPL", "Random", "SHA", "OrdinaryDiffEqBDF",
                      "OrdinaryDiffEqLowOrderRK", "SciMLBase", "SciMLSensitivity", "DifferentiationInterface", "LogExpFunctions", "ADTypes", "Test"])
for table in ("deps", "weakdeps", "extras")
    union!(wanted, keys(get(project, table, Dict())))
end
Pkg.add(sort!(collect(setdiff(wanted, present))))
# Our Enzyme line at an exact commit, with the EnzymeCore beside it. With the registered
# Enzyme 0.13.233, 13 checks of test/test_runtime_helper_exports.jl fail, on main too.
include("own_enzyme.jl")
Pkg.status()
