# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsDerivatives "stable.jl:far out"
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

const FILES = [
    "branches.jl",
    "calls.jl",
    "constant_arrays.jl",
    "checks.jl",
    "entries_of_ranges.jl",
    "loops.jl",
    "loop_heads.jl",
    "vectors.jl",
    "views.jl",
    "parts.jl",
    "repeated.jl",
    "columns.jl",
    "slices.jl",
    "plates.jl",
    "plate_columns.jl",
    "roots.jl",
    "rules.jl",
    "shorter.jl",
    "softplus.jl",
    "stable.jl",
    "axes.jl",
    "matrices.jl",
    "what_is_written.jl",
    "static.jl",
    "run_over.jl",
    "as_julia.jl",
    "declared_types.jl",
    "sums_of_parts.jl",
    "array_rules.jl",
    "plain_julia.jl",
    "behind_loops.jl",
    "beta_ends.jl",
    "own_writes.jl",
    "writes_among_operands.jl",
    "bare_lines.jl",
    "set_in_an_expression.jl",
    "dotted_chains.jl",
    # The last three: they add methods to functions of Julia's or of a package's and take them back, which Julia 1.10 does not wholly forget.
    "held_types.jl",
    "inside_julia.jl",
    "julias_names.jl",
]

# Each file has a module of its own. Several of them define a helper of the same name, such as `bytes`,
# and in one module a file would call the method of another one.
let options = RunFiles.options(ARGS), chosen = RunFiles.shard(RunFiles.choose(ARGS, FILES; dir = @__DIR__), options.shard)
    RunFiles.report("queued", chosen)
    RunFiles.run("ReactiveKernelsDerivatives", chosen; into = RunFiles.own_module, options.stop)
end
