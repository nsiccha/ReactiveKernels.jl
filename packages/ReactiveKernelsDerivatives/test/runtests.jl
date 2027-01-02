# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsDerivatives "stable.jl:far out"
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

const FILES = [
    "counting_bytes.jl",
    "branches.jl",
    "calls.jl",
    "constant_arrays.jl",
    "checks.jl",
    "entries_of_ranges.jl",
    "gathers.jl",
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
    "reductions.jl",
    "matrices.jl",
    "what_is_written.jl",
    "static.jl",
    "run_over.jl",
    "iterators.jl",
    "as_julia.jl",
    "declared_types.jl",
    "sums_of_parts.jl",
    "in_place.jl",
    "array_rules.jl",
    "plain_julia.jl",
    "behind_loops.jl",
    "beta_ends.jl",
    "entries_in_jax.jl",
    "own_writes.jl",
    "open_fields.jl",
    "fresh_destinations.jl",
    "writes_among_operands.jl",
    "bare_lines.jl",
    "bound_counts.jl",
    "set_in_an_expression.jl",
    "dotted_chains.jl",
    # The last three: they add methods to functions of Julia's or of a package's and take them back, which Julia 1.10 does not wholly forget.
    "held_types.jl",
    "inside_julia.jl",
    "julias_names.jl",
]

let here = "--here" in ARGS, args = filter(!=("--here"), ARGS)
    options = RunFiles.options(args)
    chosen = RunFiles.shard(RunFiles.choose(args, FILES; dir = @__DIR__), options.shard)
    here || RunFiles.report("queued", chosen)
    if options.shard[2] > 1
        # A compiler crash in a nightly shard must fail the job without losing
        # the later files. Each child gets just the remaining names, already sharded.
        bad = RunFiles.failures(chosen; options.stop) do arguments
            `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(@__FILE__) --here $arguments`
        end
        isempty(bad) || error("ReactiveKernelsDerivatives tests, failed files: " * join(bad, ", "))
    else
        # Several files define helpers such as `bytes` with different signatures.
        RunFiles.run("ReactiveKernelsDerivatives", chosen; into = RunFiles.own_module, options.stop)
    end
end
