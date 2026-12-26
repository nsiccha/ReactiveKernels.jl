using ReactiveKernels, ReactiveKernelsCpp, Test
import ReactiveKernelsCpp as C

twice(x) = error("no Julia source to read")
C.translate_call(ctx, ::typeof(twice), args) =
    (x = C.value(ctx, only(args)); C.Operand("(2.0 * " * x.code * ")", x.T))

@kernel doubled(x::Float64) = begin
    y = twice(x)
end

@testset "ReactiveKernelsCpp" begin
    @test occursin("(2.0 * ", cpp_source(doubled))
    @test cpp_entry(doubled) isa CppEntry
    @test_throws CppEmissionError C.refuse(C.Context(), "no")
end

# The generator's tests, each a module of its own. Names as arguments run those
# files only: `Pkg.test("ReactiveKernelsCpp"; test_args = ["test_cpp_loops"])`.
const FILES = (
    "test_cpp_source.jl",
    "test_cpp_plate_invariants.jl",
    "test_cpp_semantics.jl",
    "test_cpp_portable.jl",
    "test_cpp_view.jl",
    "test_cpp_matrix_view.jl",
    "test_cpp_view_writes.jl",
    "test_cpp_loop_storage.jl",
    "test_cpp_result_storage.jl",
    "test_cpp_field_ownership.jl",
    "test_cpp_broadcast.jl",
    "test_cpp_matrix_broadcast.jl",
    "test_cpp_cubes.jl",
    "test_cpp_slice_writes.jl",
    "test_cpp_bool_operators.jl",
    "test_cpp_bool_arithmetic.jl",
    "test_cpp_loop_sequences.jl",
    "test_cpp_array_loops.jl",
    "test_cpp_authored_errors.jl",
    "test_cpp_char.jl",
    "test_cpp_aggregate.jl",
    "test_cpp_nested_inputs.jl",
    "test_cpp_categorical_labels.jl",
    "test_cpp_nested_outputs.jl",
    "test_cpp_complex_abi.jl",
    "test_cpp_ifelse.jl",
    "test_cpp_comparisons.jl",
    "test_cpp_array_identity.jl",
    "test_cpp_unary_operators.jl",
    "test_cpp_log1mexp.jl",
    "test_cpp_logexp_functions.jl",
    "test_cpp_stable_rewrites.jl",
    "test_cpp_grouped_sum.jl",
    "test_cpp_gathered_row_sums.jl",
    "test_cpp_plate_partition.jl",
    "test_cpp_library_calls.jl",
    "test_cpp_transposed_values.jl",
    "test_cpp_linear_algebra.jl",
    "test_cpp_warnings.jl",
    "test_cpp_slices_unsigned.jl",
    "test_cpp_first_last.jl",
    "test_cpp_evalpoly.jl",
    "test_cpp_reshape.jl",
    "test_cpp_nested_arrays.jl",
    "test_cpp_nested_writes.jl",
    "test_cpp_nested_gathers.jl",
    "test_cpp_cumulative.jl",
    "test_cpp_chained_vectors.jl",
    "test_cpp_ordering.jl",
    "test_cpp_type_constants.jl",
    "test_cpp_axes.jl",
    "test_cpp_oneto.jl",
    "test_cpp_number_collections.jl",
    "test_cpp_collection_operations.jl",
    "test_cpp_positions.jl",
    "test_cpp_push.jl",
    "test_cpp_destructuring.jl",
    "test_cpp_lowered_helpers.jl",
    "test_cpp_tables.jl",
    "test_cpp_loop_idioms.jl",
    "test_cpp_summary_operations.jl",
    "test_cpp_vararg_sources.jl",
    "test_cpp_declarations.jl",
    "test_cpp_branch_locals.jl",
    "test_cpp_stable_names.jl",
    "test_cpp_called_functions.jl",
    "test_cpp_lowered_source.jl",
    "test_cpp_function_arguments.jl",
    "test_cpp_shared_helpers.jl",
    "test_cpp_temporary_records.jl",
    "test_cpp_error_functions.jl",
    "test_cpp_erfcx.jl",
    "test_cpp_integer_operands.jl",
    "test_cpp_int128.jl",
    "test_cpp_gamma_inc.jl",
    "test_cpp_besselix.jl",
    "test_cpp_branch_arm_calls.jl",
    "test_cpp_type_tests_vcat.jl",
    "test_cpp_nothing_arguments.jl",
    "test_cpp_findfirst_loops.jl",
    "test_procedure_cpp.jl",
    "test_cpp_ode.jl",
    "test_cpp_rule_adapters.jl",
    "test_cpp_matvec.jl",
    "test_cpp_products.jl",
    "test_cpp_scalar_rule_adapters.jl",
    "test_cpp_digamma.jl",
    "test_cpp_similar_logbeta.jl",
    "test_cpp_gradient_entry.jl",
    "test_cpp_gradient_status.jl",
    "test_cpp_data_split.jl",
    "test_cpp_bounds.jl",
    "test_cpp_bindings.jl",
    "test_cpp_library.jl",
    "test_cpp_workspace.jl",
)
const SELECTED = isempty(ARGS) ? collect(FILES) : [endswith(name, ".jl") ? name : name * ".jl" for name in ARGS]
let unknown = setdiff(SELECTED, FILES)
    isempty(unknown) || error("unknown test files: $(join(unknown, ", ")). Known: $(join(FILES, ", "))")
end

@testset "ReactiveKernelsCpp: $file" for file in SELECTED
    started = time_ns()
    println(stderr, "[ReactiveKernelsCpp tests] begin ", file)
    include(file)
    println(stderr, "[ReactiveKernelsCpp tests] finish ", file, " (", round((time_ns() - started) / 1.0e9; digits = 1), " s)")
end
