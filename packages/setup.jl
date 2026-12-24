using Pkg
include(joinpath(@__DIR__, "..", "deps", "source_dependencies.jl"))

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const LOCAL_PACKAGE_PATHS = (
    REPOSITORY_ROOT,
    joinpath(@__DIR__, "ReactiveKernelsJAX"),
    joinpath(@__DIR__, "ReactiveKernelsCpp"),
    joinpath(@__DIR__, "ReactiveKernelsJS"),
    joinpath(@__DIR__, "ReactiveKernelsFlatPPL"),
    joinpath(@__DIR__, "ReactiveKernelsDerivatives"),
    joinpath(@__DIR__, "ReactiveKernelsDistributionKernels"),
    joinpath(@__DIR__, "ReactiveKernelsKernelExamples"),
    joinpath(@__DIR__, "ReactiveKernelsBatchingExamples"),
    joinpath(@__DIR__, "ReactiveKernelsPPLExamples"),
    joinpath(@__DIR__, "ReactiveKernelsCompatibilityExamples"),
)

# The unregistered source pins, MutatingFunctions included, come from
# `rk_source_dependencies`: Julia 1.10 ignores [sources], and Pkg.test builds
# its sandbox from the pruned parent manifest, so a package that is neither
# registered nor in this env fails with "expected package ... to be
# registered". ReactiveKernelsPPL, which RK's tests of `@rkppl` models load,
# and the FourierTools version needed to load its RK extension both come
# from this environment's [sources].
Pkg.develop([PackageSpec[PackageSpec(path = path) for path in LOCAL_PACKAGE_PATHS];
             rk_source_dependencies(; projects = (RK_SOURCE_PROJECTS..., RK_PACKAGES_PROJECT))])
Pkg.instantiate()
Pkg.precompile()
