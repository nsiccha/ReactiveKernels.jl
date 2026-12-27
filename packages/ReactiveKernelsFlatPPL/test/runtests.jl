# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsFlatPPL test_flatppl_work.jl
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

const FILES = [
    "test_flatppl_package.jl",
    "test_plan_rules.jl",
    "test_flatppl_source.jl",
    "test_flatppl_records.jl",
    "test_flatppl_work.jl",
    "test_flatppl_recursion.jl",
]

let options = RunFiles.options(ARGS), chosen = RunFiles.shard(RunFiles.choose(ARGS, FILES; dir = @__DIR__), options.shard)
    RunFiles.report("queued", chosen)
    RunFiles.run("ReactiveKernelsFlatPPL", chosen; options.stop)
end
