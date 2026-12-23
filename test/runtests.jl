using Pkg

const _REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const _ROOT_PROJECT = joinpath(_REPOSITORY_ROOT, "Project.toml")
const _ROOT_TEST_PACKAGE_PATHS = (
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsCompatibilityExamples"),
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsDistributionKernels"),
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsPPLExamples"),
)

# `Pkg.test` evaluates this file in a temporary test environment. Julia 1.10
# ignores the nested projects' `[sources]` entries, so materialize the local
# packages the suite loads before running it.
# A direct `julia --project=. test/runtests.jl` keeps using the explicitly
# prepared `packages/` environment and must not mutate the root Project.toml.
if !samefile(Base.active_project(), _ROOT_PROJECT)
    Pkg.develop([PackageSpec(path = path) for path in _ROOT_TEST_PACKAGE_PATHS])
end

using ReactiveKernels
using Test

# `RK_JAX_PLATE_GROUPS=<n>` emits every `jax_source` module that has data with
# plate layouts and runs it in `n` groups (`jax_python.jl`; negative: units one
# after another), a differential run of the suite's parity checks. Tests of
# the emitted text itself expect the default emission and fail in that run.
haskey(ENV, "RK_JAX_PLATE_GROUPS") &&
    task_local_storage(:reactivekernels_jax_plate_layout_default, :groups)

const _MATRIX_CORE_TESTS = (
    "test_runtests_selector.jl",
    "test_changelog.jl",
    "test_stateless.jl",
    "test_planning_frontier.jl",
    "test_prepare_into.jl",
    "test_planner_groundability.jl",
    "test_planner_cyclic_ad.jl",
    "test_planning_scaling.jl",
    "test_lower_with_ops.jl",
    "test_declared_output_types.jl",
    "test_declared_type_semantics.jl",
    "test_endpoint_port_types.jl",
    "test_declared_plate_clone_semantics.jl",
    "test_declared_plate_clone_ad.jl",
    "test_zero_axis_plate.jl",
    "test_zero_axis_plate_ad.jl",
    "test_partial_evaluation.jl",
    "test_bound_alias_values.jl",
    "test_alias_runtime_inputs.jl",
    "test_alias_runtime_emission.jl",
    "test_bound_recipe_ids.jl",
    "test_shared_preparation.jl",
    "test_wide_prepared_call.jl",
    "test_index_runs.jl",
    "test_indexed_invariants.jl",
    "test_duplicate_cells.jl",
    "test_nested_duplicate_cells.jl",
    "test_bound_statistics.jl",
    "test_bound_statistics_runtime.jl",
    "test_statistics_region_kept_arm.jl",
    "test_statistics_never_independent.jl",
    "test_deficient_group_statistics.jl",
    "test_least_squares_row_arm.jl",
    "test_inner_plate_partial_evaluation.jl",
    "test_nested_plate_partial_evaluation.jl",
    "test_branch_partition.jl",
    "test_bound_shared_guard.jl",
    "test_bound_partition_fusion.jl",
    "test_inner_plate_split.jl",
    "test_ad.jl",
    "test_prepare_progress.jl",
    "test_ad_exception.jl",
    "test_threaded_reverse_repairs.jl",
    "test_manual_derivative_rule_example.jl",
    "test_derivative_rules.jl",
    "test_shared_softplus.jl",
    "test_vector_tails.jl",
    "test_shared_expm1.jl",
    "test_vector_log.jl",
    "test_native_softmax.jl",
    "test_native_softmax_ad.jl",
    "test_native_fft.jl",
    "test_derivative_rule_multioutput.jl",
    "test_derivative_rule_joint_planning.jl",
    "test_derivative_rule_snapshots.jl",
    "test_derivative_rule_array_primal.jl",
    "test_expm_rule.jl",
    "test_stable_rewrites.jl",
    "test_stable_loop_scales.jl",
    "test_summed_plate_factors.jl",
    "test_summed_plate_ranges.jl",
    "test_symmetric_eigen_rules.jl",
    "test_cholesky.jl",
    "test_gaussian_projection.jl",
    "test_authoring.jl",
    "test_runtime_helpers.jl",
    "test_runtime_helper_exports.jl",
    "test_flatppl_source.jl",
    "test_nested_helper_inference.jl",
    "test_julia_syntax_bindings.jl",
    "test_symbol_invalidation.jl",
    "test_additive_endpoints.jl",
    "test_literal_broadcast.jl",
    "test_literal_broadcast_ad.jl",
    "test_streaming_helpers.jl",
    "test_globalref_composition.jl",
    "test_module_replacement.jl",
    "test_graph_constructors.jl",
    "test_runtime_definition.jl",
    "test_kernel_construction.jl",
    "test_source_world_age.jl",
    "test_execution_sources.jl",
    "test_graph_binding_copies.jl",
    "test_fresh_table_compilation.jl",
    "test_error_policy.jl",
    "test_docs_navigation.jl",
    "test_kernel_objects.jl",
    "test_kernel_object_let.jl",
    "test_kernel_object_arms.jl",
    "test_endpoint_lexical_scope.jl",
    "test_structured_child_calls.jl",
    "test_traceable_endpoints.jl",
    "test_inverse_edges.jl",
    "test_display.jl",
    "test_composed_names.jl",
    "test_compose_rename.jl",
    "test_record_input.jl",
    "test_graph_assembly_lookup.jl",
    "test_plate.jl",
    "test_plate_shared_branch_decision.jl",
    "test_authored_plate.jl",
    "test_plate_unread_entries.jl",
    "test_readonly_slices.jl",
    "test_plate_batching.jl",
    "test_plate_broadcast_parity.jl",
    "test_plate_broadcast_parity_ad.jl",
    "test_plate_entry_split.jl",
    "test_plate_fusion_reconvergence.jl",
    "test_nested_plate.jl",
    "test_plate_logsumexp_ties.jl",
    "test_cell_arrays.jl",
    "test_cell_fills.jl",
    "test_cell_window_rows.jl",
    "test_gathered_views.jl",
    "test_cell_helper_rows.jl",
    "test_cell_position_maps.jl",
    "test_cell_ragged_indices.jl",
    "test_cell_array_arithmetic.jl",
    "test_wide_nested_plate.jl",
    "test_readable_recipe_equivalence.jl",
    "test_native_type_queries.jl",
    "test_native_exemplar_rank.jl",
    "test_type_stability_audit.jl",
    "test_type_stability_warnings.jl",
    "test_shared_call_audit.jl",
    "test_type_stability.jl",
    "test_value_metadata.jl",
    "test_type_selected_branches.jl",
    "test_type_selected_plate_cells.jl",
    "test_cell_exemplar_types.jl",
    "test_nested_source_inference.jl",
    "test_authored_scan.jl",
    "test_scan_terminal_minima.jl",
    "test_scan_slice_demand.jl",
    "test_scan_range_argument.jl",
    "test_plate_fold_lift.jl",
    "test_plate_fold_reductions.jl",
    "test_plate_closures.jl",
    "test_plate_cell_destructuring.jl",
    "test_plate_shared_branch.jl",
    "test_plate_shared_value.jl",
    "test_plate_predicate_effects.jl",
    "test_plate_direct_reads.jl",
    "test_plate_reverse_direct_reads.jl",
    "test_plate_reverse_vector_sweep.jl",
    "test_plate_reverse_rebinding.jl",
    "test_plate_reverse_nested.jl",
    "test_plate_reverse_group_broadcast.jl",
    "test_plate_reverse_source_dispatch.jl",
    "test_plate_reverse_one_pass.jl",
    "test_plate_reverse_index_runs.jl",
    "test_plate_reverse_index_runs_ad.jl",
    "test_plate_reverse_tape_slot.jl",
    "test_plate_reverse_tape_slot_split.jl",
    "test_plate_reverse_scalar_rules.jl",
    "test_plate_reverse_single.jl",
    "test_nested_plate_shared_branch.jl",
    "test_empty_plate_invariants.jl",
    "test_plate_cell.jl",
    "test_product_cell_shapes.jl",
    "test_gather_column_shapes.jl",
    "test_scalar_cell_reads.jl",
    "test_partition_scalar_checks.jl",
    "test_selected_producer_rows.jl",
    "test_view_footprints.jl",
    "test_reshape_footprints.jl",
    "test_output_footprints.jl",
    "test_sparse_product_cells.jl",
    "test_cell_vec_reshape.jl",
    "test_cell_factor_shape_reads.jl",
    "test_cell_factor_data_cache.jl",
    "test_scan_cell_captures.jl",
    "test_scan_step_invariants.jl",
    "test_capture_vec_aliases.jl",
    "test_unread_cell_captures.jl",
    "test_plate_partition.jl",
    "test_locality_source_display.jl",
    "test_grouped_alias_declarations.jl",
    "test_plate_guard_type_proof.jl",
    "test_plate_guard_query_effects.jl",
    "test_plate_guard_program_scope.jl",
    "test_guarded_bound_statistics.jl",
    "test_weighted_declaration_proof.jl",
    "test_weighted_runtime_types.jl",
    "test_plate_program_markers.jl",
    "test_ad_split.jl",
    "test_type_stability_declarations.jl",
    "test_partition_guarded_plan.jl",
    "test_partition_prefix.jl",
    "test_partition_prefix_types.jl",
    "test_input_checks.jl",
    "test_authored_loops.jl",
    "test_scan_seed_order.jl",
    "test_jax_source.jl",
    "test_jax_packed_matrices.jl",
    "test_jax_padded_matrix_gathers.jl",
    "test_jax_packed_row_gathers.jl",
    "test_jax_padded_hcat.jl",
    "test_jax_padded_vcat.jl",
    "test_backend_arithmetic_parity.jl",
    "test_backend_declarations.jl",
    "test_backend_plan_rules.jl",
    "test_backend_zero_axis_plate.jl",
    "test_jax_mixed_cell_data.jl",
    "test_jax_world_age.jl",
    "test_jax_static_guards.jl",
    "test_jax_static_fields.jl",
    "test_jax_static_broadcast.jl",
    "test_jax_record_inputs.jl",
    "test_jax_prepared_scalar_types.jl",
    "test_jax_prepared_scalars.jl",
    "test_jax_record_scalars.jl",
    "test_jax_mixed_records.jl",
    "test_jax_plate_destructuring.jl",
    "test_jax_static_host_leaves.jl",
    "test_jax_char.jl",
    "test_jax_cholesky.jl",
    "test_jax_symmetric_eigen.jl",
    "test_jax_qr.jl",
    "test_jax_module_doc.jl",
    "test_jax_shared.jl",
    "test_jax_ode_unloaded.jl",
    "test_jax_named_helpers.jl",
    "test_jax_static_callee.jl",
    "test_jax_specialfunctions.jl",
    "test_jax_statistics.jl",
    "test_jax_search.jl",
    "test_jax_argmax.jl",
    "test_jax_permutations.jl",
    "test_jax_repeat.jl",
    "test_jax_scalar_rules.jl",
    "test_jax_rule_static_integers.jl",
    "test_jax_guarded_scalars.jl",
    "test_jax_guarded_log_scales.jl",
    "test_jax_shared_normalizers.jl",
    "test_jax_shared_softplus.jl",
    "test_jax_join.jl",
    "test_jax_allocations.jl",
    "test_jax_early_returns.jl",
    "test_jax_slot_buffers.jl",
    "test_jax_keep.jl",
    "test_jax_empty_plate.jl",
    "test_jax_lane_partition.jl",
    "test_jax_ragged_lanes.jl",
    "test_jax_row_scalar_lanes.jl",
    "test_jax_checked_row_sums.jl",
    "test_jax_ragged_vcat.jl",
    "test_jax_type_broadcast.jl",
    "test_jax_dot.jl",
    "test_jax_flat_provenance.jl",
    "test_jax_nested_inputs.jl",
    "test_jax_translations.jl",
    "test_jax_guarded_expm.jl",
    "test_jax_table_expm.jl",
    "test_jax_layout.jl",
    "test_jax_elementwise.jl",
    "test_jax_captured_records.jl",
    "test_jax_tuple_writes.jl",
    "test_named_tuple_assignments.jl",
    "test_jax_argument_writes.jl",
    "test_jax_type_checks.jl",
    "test_jax_zero_predicates.jl",
    "test_jax_host_arguments.jl",
    "test_jax_lambdas.jl",
    "test_traceable_keywords.jl",
    "test_jax_host_constructs.jl",
    "test_jax_host_collections.jl",
    "test_jax_host_records.jl",
    "test_jax_host_missing.jl",
    "test_jax_categorical_labels.jl",
    "test_jax_products.jl",
    "test_jax_row_products.jl",
    "test_jax_constant_preparation.jl",
    "test_jax_record_plates.jl",
    "test_jax_record_selection.jl",
    "test_jax_empty_records.jl",
    "test_jax_mapped_records.jl",
    "test_jax_vec_records.jl",
    "test_jax_fma.jl",
    "test_jax_shifts.jl",
    "test_jax_float_type.jl",
    "test_jax_random_float32.jl",
    "test_jax_static_conversions.jl",
    "test_jax_typed_stores.jl",
    "test_jax_outputs.jl",
    "test_jax_columns.jl",
    "test_jax_data_ranges.jl",
    "test_jax_oneto.jl",
    "test_jax_empty_axes.jl",
    "test_jax_scan_bounds.jl",
    "test_jax_scan_plate_reads.jl",
    "test_jax_chain_rows.jl",
    "test_jax_event_rounds.jl",
    "test_jax_prepared_indices.jl",
    "test_jax_index_arrays.jl",
    "test_jax_indexed_gather.jl",
    "test_jax_prepared_data.jl",
    "test_jax_shared_record_reads.jl",
    "test_jax_scan_row_inputs.jl",
    "test_jax_declared_subject_walk.jl",
    "test_jax_requested_records.jl",
    "test_jax_grouped_rowdot.jl",
    "test_jax_checks.jl",
    "test_jax_in_band_checks.jl",
    "test_jax_checkify_checks.jl",
    "test_jax_checked_rules.jl",
    "test_jax_history.jl",
    "test_jax_padded_fields.jl",
    "test_jax_full_cells.jl",
    "test_jax_scaled_lengths.jl",
    "test_jax_padded_loops.jl",
    "test_jax_names.jl",
    "test_jax_helper_names.jl",
    "test_jax_branch_forms.jl",
    "test_jax_branch_locals.jl",
    "test_jax_nested_source_ops.jl",
    "test_jax_source_control.jl",
    "test_jax_helper_values.jl",
    "test_jax_prepared_children.jl",
    "test_jax_loop_exits.jl",
    "test_jax_collection_loops.jl",
    "test_jax_independent_maps.jl",
    "test_jax_matrix_entries.jl",
    "test_jax_tuple_splats.jl",
    "test_jax_optional.jl",
    "test_jax_polynomial.jl",
    "test_jax_derivative_rules.jl",
    "test_jax_rule_guards.jl",
    "test_jax_rule_host.jl",
    "test_jax_value_ports.jl",
    "test_jax_comprehension_names.jl",
    "test_jax_collect_generator.jl",
    "test_jax_product_comprehensions.jl",
    "test_jax_filtered_generators.jl",
    "test_jax_eachindex.jl",
    "test_jax_get.jl",
    "test_jax_first_last.jl",
    "test_jax_padded_broadcasts.jl",
    "test_jax_plate_broadcast.jl",
    "test_jax_plate_cell.jl",
    "test_jax_row_matrices.jl",
    "test_julia_syntax_exports.jl",
    "test_jax_masks.jl",
    "test_jax_bool_arithmetic.jl",
    "test_jax_padded_ranges.jl",
    "test_jax_guarded_rows.jl",
    "test_jax_checked_conversions.jl",
    "test_jax_tuple_fold.jl",
    "test_cpp_source.jl",
    "test_cpp_plate_invariants.jl",
    "test_plate_invariant_hoisting.jl",
    "test_plate_hoist_redefinition.jl",
    "test_cpp_semantics.jl",
    "test_cpp_portable.jl",
    "test_loop_iterations.jl",
    "test_cpp_view.jl",
    "test_cpp_matrix_view.jl",
    "test_cpp_view_writes.jl",
    "test_cpp_loop_storage.jl",
    "test_cpp_result_storage.jl",
    "test_cpp_field_ownership.jl",
    "test_cpp_broadcast.jl",
    "test_cpp_matrix_broadcast.jl",
    "test_cpp_slice_writes.jl",
    "test_cpp_bool_operators.jl",
    "test_cpp_authored_errors.jl",
    "test_cpp_char.jl",
    "test_cpp_aggregate.jl",
    "test_cpp_nested_inputs.jl",
    "test_cpp_categorical_labels.jl",
    "test_cpp_nested_outputs.jl",
    "test_cpp_complex_abi.jl",
    "test_cpp_ifelse.jl",
    "test_cpp_comparisons.jl",
    "test_cpp_unary_operators.jl",
    "test_cpp_log1mexp.jl",
    "test_cpp_logexp_functions.jl",
    "test_cpp_stable_rewrites.jl",
    "test_cpp_grouped_sum.jl",
    "test_cpp_gathered_row_sums.jl",
    "test_cpp_library_calls.jl",
    "test_cpp_transposed_values.jl",
    "test_cpp_linear_algebra.jl",
    "test_try_factorizations.jl",
    "test_factorization_failure.jl",
    "test_cpp_fft.jl",
    "test_czt_compiler_records.jl",
    "test_exported_structs.jl",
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
    "test_cpp_base_operations.jl",
    "test_cpp_collection_operations.jl",
    "test_cpp_push.jl",
    "test_cpp_destructuring.jl",
    "test_cpp_lowered_helpers.jl",
    "test_cpp_tables.jl",
    "test_cpp_loop_idioms.jl",
    "test_cpp_summary_operations.jl",
    "test_cpp_vararg_sources.jl",
    "test_only_source.jl",
    "test_get_source.jl",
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
    "test_gamma_incomplete_rules.jl",
    "test_cpp_gamma_inc.jl",
    "test_cpp_besselix.jl",
    "test_logbesselix.jl",
    "test_cpp_branch_arm_calls.jl",
    "test_cpp_type_tests_vcat.jl",
    "test_cpp_nothing_arguments.jl",
    "test_cpp_findfirst_loops.jl",
    "test_kernel_object_values.jl",
    "test_cpp_ode.jl",
    "test_cpp_rule_adapters.jl",
    "test_cpp_matvec.jl",
    "test_jax_matvec.jl",
    "test_cpp_scalar_rule_adapters.jl",
    "test_cpp_digamma.jl",
    "test_cpp_similar_logbeta.jl",
    "test_random.jl",
    "test_cpp_gradient_entry.jl",
    "test_cpp_data_split.jl",
    "test_cpp_bounds.jl",
    "test_cpp_bindings.jl",
    "test_cpp_workspace.jl",
    "test_value_and_gradient.jl",
    "test_logrising.jl",
    "test_js_source.jl",
    "test_js_run.jl",
    "test_js_iterators.jl",
    "test_js_functions.jl",
    "test_js_tuples_matrices.jl",
    "test_js_bool_arithmetic.jl",
    "test_js_bool_products.jl",
    "test_js_unary_operators.jl",
    "test_js_trig_domain.jl",
    "test_js_prepared.jl",
    "test_js_branch_partition.jl",
    "test_js_plate_inputs.jl",
    "test_js_nested_vectors.jl",
    "test_js_vector_copy.jl",
    "test_js_custom_structs.jl",
    "test_js_reshape.jl",
    "test_js_complex.jl",
    "test_js_names.jl",
    "test_shaped_want.jl",
    "test_rk_repository_module.jl",
    "test_scan_columns.jl",
    "test_scan_endpoint_scope.jl",
    "test_replica.jl",
    "test_batched_signatures.jl",
    "test_alias_have_ports.jl",
    "test_alias_runtime_ad.jl",
    "test_precompiled_prepared.jl",
    "test_precompiled_source_companions.jl",
    "test_precompiled_construction.jl",
    "test_preparation_invalidation.jl",
    "test_image_invalidation.jl",
    "test_precompiled_guarded_plan.jl",
    "test_image_names.jl",
    "test_position_batching.jl",
    "test_position_nested_outputs.jl",
    "test_position_nested_output_ad.jl",
    "test_position_record_reverse.jl",
    "test_native_matrix_record_reverse.jl",
    "test_position_batching_reuse.jl",
    "test_reuse_with_mutating_functions.jl",
    "test_batched_destinations.jl",
    "test_native_scheduling.jl",
    "test_scheduled_prefix.jl",
    "test_position_batching_allocation_slices.jl",
    "test_position_lane_scratch.jl",
    "test_position_cell_lane_slots.jl",
    "test_position_shared_cells.jl",
    "test_position_mixed_gathers.jl",
    "test_gather_map_interchange.jl",
    "test_gather_capture_demand.jl",
    "test_position_lane_forms.jl",
    "test_position_cell_results.jl",
    "test_position_callee_lanes.jl",
    "test_position_nested_cell_tables.jl",
    "test_kernel_stateful.jl",
)

const _MATRIX_ACCEPTANCE_RUNTIME_TESTS = (
    "test_nonallocating_core.jl",
    "test_composition_cse.jl",
    "test_deterministic_ast.jl",
    "test_reactive.jl",
    "test_stateful.jl",
    "test_stateful_shared_dependencies.jl",
    "test_visualization.jl",
    "test_adversarial.jl",
    "test_benchmark_smoke.jl",
)

const _MATRIX_ACCEPTANCE_BENCHMARK_TESTS = ("test_handwritten_benchmarks.jl",)

const _MATRIX_ACCEPTANCE_SHARD_GROUPS = ("acceptance-runtime", "acceptance-benchmarks")
const _MATRIX_ACCEPTANCE_SHARDS = (
    _MATRIX_ACCEPTANCE_RUNTIME_TESTS,
    _MATRIX_ACCEPTANCE_BENCHMARK_TESTS,
)
const _MATRIX_ACCEPTANCE_TESTS = _MATRIX_ACCEPTANCE_RUNTIME_TESTS

const _FULL_TESTS = (_MATRIX_CORE_TESTS..., _MATRIX_ACCEPTANCE_TESTS...)

const _TEST_FILE_ORDER = (
    "test_package_boundary.jl",
    "test_ci_compiled_modules.jl",
    _FULL_TESTS...,
    "test_handwritten_benchmarks.jl",
)

const _TEST_GROUPS = (
    "core", "acceptance", _MATRIX_ACCEPTANCE_SHARD_GROUPS..., "ad", "benchmark",
)

function _test_group_files(selector::String)
    selector == "core" && return (
        "test_package_boundary.jl", "test_ci_compiled_modules.jl",
        _MATRIX_CORE_TESTS...,
    )
    selector == "acceptance" && return (
        _MATRIX_ACCEPTANCE_TESTS..., "test_handwritten_benchmarks.jl",
    )
    selector == "acceptance-runtime" && return _MATRIX_ACCEPTANCE_RUNTIME_TESTS
    selector == "acceptance-benchmarks" && return _MATRIX_ACCEPTANCE_BENCHMARK_TESTS
    selector == "ad" && return (
        "test_package_boundary.jl", "test_ci_compiled_modules.jl", "test_ad.jl",
    )
    selector == "benchmark" && return (
        "test_package_boundary.jl", "test_ci_compiled_modules.jl",
        "test_handwritten_benchmarks.jl",
    )
    nothing
end

function _test_file_selector(selector::String)
    basename(selector) == selector || return nothing
    file = endswith(selector, ".jl") ? selector : selector * ".jl"
    file in _TEST_FILE_ORDER ? file : nothing
end

function _select_test_files(selectors::AbstractVector{<:AbstractString})
    isempty(selectors) && return _TEST_FILE_ORDER

    requested = Set{String}()
    unknown = String[]
    for raw_selector in selectors
        selector = String(raw_selector)
        group = _test_group_files(selector)
        if group !== nothing
            union!(requested, group)
            continue
        end
        file = _test_file_selector(selector)
        if file === nothing
            push!(unknown, selector)
        else
            push!(requested, file)
        end
    end

    if !isempty(unknown)
        unknown = sort!(unique!(unknown))
        throw(ArgumentError(
            "unknown test selector(s): $(join(repr.(unknown), ", ")). " *
            "Known groups: $(join(_TEST_GROUPS, ", ")). " *
            "Known files: $(join(_TEST_FILE_ORDER, ", "))"))
    end

    Tuple(file for file in _TEST_FILE_ORDER if file in requested)
end

@assert isempty(intersect(Set(_MATRIX_CORE_TESTS), Set(_MATRIX_ACCEPTANCE_TESTS)))
@assert Tuple(Iterators.flatten(_MATRIX_ACCEPTANCE_SHARDS)) ==
    (_MATRIX_ACCEPTANCE_TESTS..., _MATRIX_ACCEPTANCE_BENCHMARK_TESTS...)
@assert all(
    isempty(intersect(Set(_MATRIX_ACCEPTANCE_SHARDS[i]),
                      Set(_MATRIX_ACCEPTANCE_SHARDS[j])))
    for i in eachindex(_MATRIX_ACCEPTANCE_SHARDS)
    for j in (i + 1):length(_MATRIX_ACCEPTANCE_SHARDS)
)
@assert all(isfile(joinpath(@__DIR__, file)) for file in _FULL_TESTS)
@assert _select_test_files(["core", "acceptance"]) == _TEST_FILE_ORDER
@assert _select_test_files(collect(_MATRIX_ACCEPTANCE_SHARD_GROUPS)) ==
    _test_group_files("acceptance")

const _SELECTED_TEST_FILES = _select_test_files(ARGS)

# The matrix core shard and the historical ad/benchmark groups own the package
# boundary assertion; it runs before any other test file loads code.
"test_package_boundary.jl" in _SELECTED_TEST_FILES &&
    include("test_package_boundary.jl")

@testset "ReactiveKernels" begin
    for file in filter(!=("test_package_boundary.jl"), _SELECTED_TEST_FILES)
        started = time_ns()
        println(stderr, "[ReactiveKernels tests] begin ", file)
        flush(stderr)
        try
            include(file)
        finally
            elapsed = round((time_ns() - started) / 1.0e9; digits=1)
            println(stderr, "[ReactiveKernels tests] finish ", file,
                    " (", elapsed, " s)")
            flush(stderr)
        end
    end
end
