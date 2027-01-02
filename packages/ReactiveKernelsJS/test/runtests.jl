# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsJS test_js_run.jl
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

# `test_js_ode.jl` needs the ODE solvers and `test_js_models.jl` the example models:
# ReactiveKernelsPPLExamples runs them.
const FILES = [
    "test_js_package.jl",
    "test_js_source.jl",
    "test_js_run.jl",
    "test_js_iterators.jl",
    "test_js_logsumexp.jl",
    "test_js_child_sum.jl",
    "test_js_functions.jl",
    "test_js_dotted_keywords.jl",
    "test_js_text.jl",
    "test_js_runtime_definitions.jl",
    "test_js_tuples_matrices.jl",
    "test_js_positions.jl",
    "test_js_matrix_gather.jl",
    "test_js_repeat_columns_dims.jl",
    "test_js_bool_arithmetic.jl",
    "test_js_bool_products.jl",
    "test_js_unary_operators.jl",
    "test_js_trig_domain.jl",
    "test_js_prepared.jl",
    "test_js_branch_partition.jl",
    "test_js_plate_inputs.jl",
    "test_js_nested_vectors.jl",
    "test_js_vector_copy.jl",
    "test_js_quantile.jl",
    "test_js_custom_structs.jl",
    "test_js_reshape.jl",
    "test_js_complex.jl",
    "test_js_names.jl",
    "test_js_unassigned_locals.jl",
    "test_js_evaluation.jl",
    "test_js_work.jl",
    "test_js_owned_inputs.jl",
]

let options = RunFiles.options(ARGS), chosen = RunFiles.shard(RunFiles.choose(ARGS, FILES; dir = @__DIR__), options.shard)
    RunFiles.report("queued", chosen)
    RunFiles.run("ReactiveKernelsJS", chosen; options.stop)
end
