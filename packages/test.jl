using Pkg, Test

const EXAMPLE_PACKAGES = (
    "ReactiveKernelsJAX",
    "ReactiveKernelsCpp",
    "ReactiveKernelsJS",
    "ReactiveKernelsFlatPPL",
    "ReactiveKernelsWGSL",
    "ReactiveKernelsDerivatives",
    "ReactiveKernelsDistributionKernels",
    "ReactiveKernelsKernelExamples",
    "ReactiveKernelsBatchingExamples",
    "ReactiveKernelsPPLExamples",
    "ReactiveKernelsCompatibilityExamples",
)

# These choose files with `packages/ReactiveKernels/test/run_files.jl`.
const FILE_CHOOSING_PACKAGES = ("ReactiveKernelsJAX", "ReactiveKernelsCpp", "ReactiveKernelsFlatPPL", "ReactiveKernelsJS",
    "ReactiveKernelsWGSL", "ReactiveKernelsDerivatives", "ReactiveKernelsDistributionKernels", "ReactiveKernelsPPLExamples")

# No arguments test every package. Package names restrict the run to those
# packages, without the checks of all packages at the end, and `--exclude=<name>`
# removes one. With one package that can choose files, pass it file names
# (including `stable.jl:far out`), patterns, `--shard=i/n` and `--stop`.
# ReactiveKernelsPPL is tested in its own repository, nsiccha/ReactiveKernelsPPL.jl.
function selection(args)
    for_files(arg) = occursin(r"^(test_|\*|--shard=|--stop$)|\.jl(:|$)", arg)
    test_args = filter(for_files, args)
    others = filter(!for_files, args)
    excluded = [chopprefix(arg, "--exclude=") for arg in others if startswith(arg, "--exclude=")]
    named = [arg for arg in others if !startswith(arg, "--exclude=")]
    unknown = setdiff(vcat(excluded, named), EXAMPLE_PACKAGES)
    isempty(unknown) || error("unknown example packages: $(join(unknown, ", "))")
    isempty(test_args) || length(named) == 1 && only(named) in FILE_CHOOSING_PACKAGES ||
        error("$(join(test_args, " ")) needs the name of one package: $(join(FILE_CHOOSING_PACKAGES, ", ", " or "))")
    packages = [package for package in (isempty(named) ? EXAMPLE_PACKAGES : named)
                if package ∉ excluded]
    (; packages, test_args, all_checks = isempty(named))
end

@testset "Example packages" begin
    (; packages, test_args, all_checks) = selection(ARGS)
    @testset "$package" for package in packages
        Pkg.test(package; coverage = false, test_args)
    end
    # Load all extension triggers only after the package subprocesses finish.
    all_checks && include("test_backend_loading.jl")
    all_checks && include("test_piracies.jl")
end
