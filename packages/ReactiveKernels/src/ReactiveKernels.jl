"""
    ReactiveKernels

A have/want computational-graph kernel layer. Build a graph of pure
computations, declare what values you `have` and what you `want`, and get a
specialized straight-line Julia kernel containing only the cheapest necessary
computation — with no graph traversal, dynamic dispatch, or planner overhead on
the hot path.

The core (`Value`, `Recipe`, `Graph`, `plan`, `prepare`) is stateless. The
`ReactiveState` layer on top adds incremental/reactive execution with
provenance-aware invalidation and frozen/checkpoint cut points, without changing
planner semantics.

See the design brief this package implements for the full rationale.
"""
module ReactiveKernels

# The next line lets a folder with the same source use an image that another folder compiled.
# It holds as long as no path of this package's own folder that is fixed at compile time changes
# what the package does: read a file at run time through `pkgdir`, never through `@__DIR__`.
# kb-image-reuse: folder-independent

using RuntimeGeneratedFunctions
import OutputSignatures
using InverseFunctions: inverse, NoInverse
using LinearAlgebra
import KrylovKit
using LogExpFunctions
using Random
import Random123
import DifferentiationInterface
import EnzymeCore
import Preferences
import Profile
import SHA
import Treebars
import DiffRules
import InteractiveUtils
using PrecompileTools: @setup_workload, @compile_workload
RuntimeGeneratedFunctions.init(@__MODULE__)

include("shared_storage.jl")
include("vector_logarithms.jl")
include("core.jl")
include("planner.jl")
include("construction_iteration.jl")
include("function_facts.jl")
include("simplify_setting.jl")
include("plate_effects.jl")
include("codegen.jl")
include("plate_folds.jl")
include("native_scheduling.jl")
include("shared_cell_calls.jl")
include("inverse_edges.jl")
include("partial_evaluation.jl")
include("bound_loops.jl")
include("bound_shapes.jl")
include("gather_maps.jl")
include("bound_vectorize.jl")
include("position_cells.jl")
include("bound_row_groups.jl")
include("index_runs.jl")
include("vector_tails.jl")
include("run_once.jl")
include("duplicate_cells.jl")
include("nested_duplicate_cells.jl")
include("summed_plate_factors.jl")
include("bound_statistics.jl")
include("plate_invariants.jl")
include("branch_regions.jl")
include("nonallocating.jl")
include("nonallocating_bodies.jl")
include("type_stability_audit.jl")
include("type_stability.jl")
include("unbound_names.jl")
include("graphops.jl")
include("scan_history.jl")
include("authored_loops.jl")
include("statement_writes.jl")
include("statement_draws.jl")
include("authoring.jl")
include("cell_checks.jl")
include("merge_definitions.jl")
include("runtime_helpers.jl")
include("prepare_into.jl")
include("value_metadata.jl")
include("cells.jl")
include("cell_windows.jl")
include("cell_sparse_products.jl")
include("cell_vec_reshapes.jl")
include("cell_helpers.jl")
include("cell_position_maps.jl")
include("cell_factors.jl")
include("plate_partition.jl")
include("cell_footprints.jl")
include("lane_sources.jl")
include("cell_row_plan.jl")
include("readonly_slices.jl")
include("inline_sources.jl")
include("plate_batching.jl")
include("cell_arrays.jl")
include("error_policy.jl")
include("ad.jl")
include("ad_workers.jl")
include("derivative_stability.jl")
include("ad_accumulation.jl")
include("ad_cost.jl")
include("shared_plate_programs.jl")
include("ad_derivative_kernels.jl")
include("ad_value_and_gradient_kernel.jl")
include("kept_values.jl")
include("kept_gradients.jl")
include("plate_reverse.jl")
include("owned_inputs.jl")
include("bound_blocks.jl")
include("reused_storage.jl")
include("derivative_rules.jl")
include("kernel_stateful.jl")
include("additive_endpoints.jl")
include("reactive.jl")
include("stateful.jl")
include("bound_results.jl")
include("indexed_invariants.jl")
include("stateful_cells.jl")
include("visualization.jl")
include("display.jl")
include("inspection.jl")
include("beta_continued_fraction.jl")
include("logrising.jl")
include("gamma_incomplete.jl")
include("bessel_modified.jl")
include("expm_rule.jl")
include("stable_writes.jl")
include("stable_rewrites.jl")
include("joined_loops.jl")
include("symmetric_eigen_rules.jl")
include("affine_logistic.jl")
include("shared_softplus.jl")
# On a source load, generators see only bindings and methods already defined.
# The composability check needs the operand and return types registered above.
# Both spread generators look up the stable division helpers even for a sum.
@_custom_generated _cell_broadcast_composable_generator function _cell_broadcast_composable(bc) end
@generated _spreads_operands(bc) = _spread_matrix(bc) && _spread_expr(bc, :bc) !== nothing
@inline @generated _spread_operands(bc) = _spread_expr(bc, :bc)
include("shared_expm1.jl")
include("vector_log.jl")
include("vector_cells.jl")
include("vector_broadcasts.jl")
include("numerical_failure.jl")
include("cholesky.jl")
include("dense_factorizations.jl")
include("matrix_free_eigen.jl")
include("identity_matrix.jl")
include("gaussian_projection.jl")
include("matvec_rule.jl")
include("native_ode.jl")
include("random.jl")
include("streaming.jl")
include("streaming_helpers.jl")
include("emission.jl")
include("local_functions.jl")
include("stable_recipes.jl")
include("collection_sources.jl")
include("records.jl")
include("order_statistics.jl")
include("fourier.jl")
include("lowered_source.jl")
include("procedures.jl")
include("compact_rows.jl")
include("data_split.jl")
include("emission_results.jl")
include("emission_requests.jl")
include(joinpath("procedure_backends", "device", "ProceduresDevice.jl"))
include("procedure_kernels.jl")
include("procedure_together.jl")
include("procedure_device.jl")
include("procedure_device_cells.jl")
include("procedure_device_julias.jl")
include("procedure_device_functions.jl")
include("procedure_device_derivatives.jl")
include("procedure_device_rules.jl")
include("procedure_partition.jl")

export Value, Recipe, Graph, Plan, PreparedKernel, PreparedADKernel, PreparedADPullback, ReplicatedKernel, NonAllocatingKernel, PlanningError
export TypeInstabilityError, UnboundNameError, DerivativeAllocationError
export PartitionLocalityError, PartitionSeparabilityError, partition_locality, plate_partition,
    partition_footprint, partition_footprint_kernel,
    partition_footprints, partition_footprints_kernel, partition_separability,
    partition_plan, partition_plan_kernel
export PreparedADOperator, PreparedADPushforward, PreparedADHVP, PreparedADThird
export value, value!, add!, plan, prepare, prepare_into, writes_directly, prepare_nonallocating, plate, scan, @plate, @scan
export partial_evaluation
export prepare_ad, prepare_workers, ad_gradient, ad_value_and_gradient, ad_value_and_gradient!,
    ad_value_and_gradient_kernel, ad_value_and_pushforward_kernel,
    ad_value_and_jacobian_kernel, ad_value_and_pullback_kernel
export ad_cost_profile, ADCostProfile, ADCostPart
export ad_split_report
export ad_derivative_report, ADDerivativeReport
export PreparedADAccumulator, prepare_ad_accumulator, ad_accumulator_storage, ad_accumulate!
export ad_value_gradient_and_retained, ad_value_gradient_and_retained!,
    ad_retains_primal_sweep
export prepare_ad_pullback, ad_pullback
export with_plate_reverse, plate_reverse_report, with_bound_statistics
export ScalarDerivativeRule, scalar_derivative_rule, derivative_cut
export DerivativeRule, derivative_rule, forward_cut, reverse_cut, reverse_residuals
export rk_expm, rk_symmetric_eigvals, rk_symmetric_eigvecs
export rk_affine_logistic
export rk_log1pexp, rk_log1pexp_nonpositive, rk_expm1, rk_logbesselix
export rk_cholesky_lower, rk_try_cholesky_lower, rk_try_triangular_solve
export seldom, only_saves_work
export rk_try_symmetric_eigen, rk_try_qr, rk_try_svd, rk_try_least_squares
export rk_try_largest_eigenvalue
export rk_ode_bdf_tol, rk_ode_rk45_tol
export random_fold, random_uniform, random_normal, random_bool, random_index,
    random_uniforms, random_normals, random_gamma, random_gammas
export has_forward_branch, has_reverse_branch, rule_inputs
export stage_primal, stage_reverse, stage_residuals
export ad_value_and_pullback, ad_value_and_pullback!
export prepare_ad_pushforward, ad_pushforward, ad_value_and_pushforward
export prepare_ad_hvp, ad_hvp, ad_hvp!, ad_gradient_and_hvp, ad_gradient_and_hvp!
export prepare_ad_third, ad_third, ad_third!, ad_gradient_hvp_and_third,
    ad_gradient_hvp_and_third!
export lower, lower_with_ops, lower_batched, replica, plate_body, plate_cell, scan_body, transform, compile, compile_helper
export prepare_batched, vectorize
export NativeScheduling
export batched_ports, scalar_kernel
export explain, code_expr, inputs, required_input_names, outputs, valtype
export compose, extract, PreparationCache, BindingCache, prepare!, canon_id, ValueId
export KernelSpec, KernelObjectSpec, KernelObjectValue, kernel_from_expr, @kernel, @node, @traceable, kernel_graph, kernel_revision, port
export jax_source, jax_data_inputs, jax_has_checks, jax_requirements, JAXSource, JAXFunction, JAXEmissionError, TraceableSource, register_source_provider!
export wgsl_source, wgsl_precision, WGSLSource, WGSLPrecision, WGSLEmissionError, wgsl_refusals, WGSLRefusal, WGSLRefusals
export cpp_source, cpp_header, CppEmissionError, cpp_entry, CppEntry, cpp_data_split, CppDataSplit, cpp_r_bindings,
    cpp_r_registration, cpp_wasm_bindings, cpp_wasm_runtime, cpp_library, cpp_library_tools, CppBuildError
export DAGVisualization, visualize, dot_source, save_visualization
export recipe_kind, recipe_inventory, calls_input, call_arguments, selected_recipe
export recipe_source, call_bindings, statement_writes
export KernelCallee
# Reactive layer
export ReactiveState, set!, get!, freeze!, unfreeze!, checkpoint, materialize!
export ReactiveProgram, CompiledReactiveState, ReactiveValue
export prepare_reactive, prepare_reactive_nonallocating, statevalue, touch!, mutate!, copy_group!
export reactive_program

_mark_source_call_recursion!()
_mark_prepared_call_recursion!()
include("entry_specialization.jl")
_mark_entries!()

include("deepcopy_code.jl")
include("precompile.jl")

end # module ReactiveKernels
