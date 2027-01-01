using Pkg
# Pkg changes the active project, which without `--project=packages` is Julia's default
# environment, shared by every program of this user.
Base.samefile(dirname(something(Base.active_project(), "")), @__DIR__) || error(
    "packages/setup.jl changes the active project, which is $(Base.active_project()). To set up packages/, run\n",
    "    julia --startup-file=no --project=packages packages/setup.jl\nin the root of the repository.")
include(joinpath(@__DIR__, "..", "deps", "source_dependencies.jl"))

const LOCAL_PACKAGE_PATHS = (
    joinpath(@__DIR__, "ReactiveKernels"),
    joinpath(@__DIR__, "ReactiveKernelsJAX"),
    joinpath(@__DIR__, "ReactiveKernelsCpp"),
    joinpath(@__DIR__, "ReactiveKernelsJS"),
    joinpath(@__DIR__, "ReactiveKernelsFlatPPL"),
    joinpath(@__DIR__, "ReactiveKernelsWGSL"),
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
#
# From Julia 1.11 on, Pkg reads this environment's [sources] itself and refuses
# to develop by path a package that they name by URL, so those are left to it.
const PINNING_PROJECTS = (RK_SOURCE_PROJECTS..., RK_PACKAGES_PROJECT)
const DEVELOPED_PINS = setdiff(keys(rk_source_pins(PINNING_PROJECTS)),
    VERSION < v"1.11" ? () : keys(rk_source_pins((RK_PACKAGES_PROJECT,))))
Pkg.develop([PackageSpec[PackageSpec(path = path) for path in LOCAL_PACKAGE_PATHS];
             rk_source_dependencies(; projects = PINNING_PROJECTS, names = DEVELOPED_PINS)])
Pkg.instantiate()
Pkg.precompile()
