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

# No arguments test every package. Package names restrict the run to those
# packages and `--exclude=<name>` removes one. ReactiveKernelsPPL is tested in
# its own repository, nsiccha/ReactiveKernelsPPL.jl.
function selected_packages(args)
    excluded = [chopprefix(arg, "--exclude=") for arg in args if startswith(arg, "--exclude=")]
    named = [arg for arg in args if !startswith(arg, "--exclude=")]
    unknown = setdiff(vcat(excluded, named), EXAMPLE_PACKAGES)
    isempty(unknown) || error("unknown example packages: $(join(unknown, ", "))")
    return [package for package in (isempty(named) ? EXAMPLE_PACKAGES : named)
            if package ∉ excluded]
end

@testset "Example packages" begin
    @testset "$package" for package in selected_packages(ARGS)
        Pkg.test(package; coverage = false)
    end
    # Load all extension triggers only after the package subprocesses finish.
    isempty(ARGS) && include("test_backend_loading.jl")
    isempty(ARGS) && include("test_piracies.jl")
end
