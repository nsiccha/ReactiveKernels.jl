# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsWGSL test_wgsl_pairs.jl
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

const FILES = [
    "test_wgsl_package.jl",
    "test_wgsl.jl",
    "test_wgsl_list_aliases.jl",
    "test_wgsl_precision.jl",
    "test_wgsl_pairs.jl",
    "test_wgsl_specialfunctions.jl",
    "test_wgsl_providers.jl",
    "test_wgsl_rules.jl",
    "test_wgsl_gathered_sums.jl",
    "test_wgsl_evalpoly.jl",
]

let options = RunFiles.options(ARGS), chosen = RunFiles.shard(RunFiles.choose(ARGS, FILES; dir = @__DIR__), options.shard)
    RunFiles.report("queued", chosen)
    # A module for each file, because some define the same names.
    RunFiles.run("ReactiveKernelsWGSL", chosen; into = RunFiles.own_module, options.stop)
end
