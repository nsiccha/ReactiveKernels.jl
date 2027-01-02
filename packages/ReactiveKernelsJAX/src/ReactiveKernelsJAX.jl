"""
    ReactiveKernelsJAX

The JAX back end of ReactiveKernels. Load it to call
[`jax_source`](@ref ReactiveKernels.jax_source), and use the names below to
give a function of your own a JAX translation. Everything not listed here is
private.

A translation is a method of one of these for your function `f`. `ctx` is a
`Context`, and each argument an `Operand`: a Python expression `code` that
stands for a value of the Julia type `T`.

- `translate_call(ctx::Context, f, args::Vector{Operand}) -> Operand`: a call
  of `f`, array-valued ones included. Return `source_call(ctx, f, args)` to
  translate `f`'s own Julia source.
- `elementwise(f)`: the name of the Python function that `f` is, for scalar
  calls and `f.(xs)`, or `name => source` for a helper `source` defines, or
  `nothing`.
- `elementwise_call(ctx, f, args)`: the same where the answer depends on the
  arguments, or `nothing`.
- `translate_positional(ctx, f, args)`: as `translate_call`, asked before the
  elementwise names and for callables that are types.
- `translate_keywords(ctx, f, args, kw)`: a call with keywords.
- `translate_lambda_call(ctx, f, positional)` and
  `translate_structural_call(ctx, f, positional)`: a call whose untranslated
  arguments are read, the first where one is a function literal, or `nothing`.

What a translation is written with:

- Calls: `call(ctx, f, args)` translates any call, `broadcast_call(ctx, f, args)`
  a broadcast, `source_call(ctx, f, args)` the source of `f`. For a pure helper
  with recorded or provided Julia source and arguments that satisfy `is_known`,
  `host_call(ctx, f, args)` runs the helper in Python and returns a host operand,
  even while JAX traces a device function.
- Results: `result(f, args, code)` is `code` with the type Julia infers for the
  call; `elementwise_result(f, args, code)` also keeps padded axes.
- Text: `arguments(args)` is the comma-separated code, `literal(x)` a number as an
  operand, `python_literal(x)` its text, `atom(code)` and `infix(op, codes)` add
  the parentheses that are needed, `dtype(T)` and `dtype_name(T)` name a dtype.
- Statements: `bind!(ctx, hint, v)` binds a value to a Python local, `emit!(ctx, line)`
  writes a line, `fresh(ctx, hint)` is an unused name, `helper!(ctx, name, source)`
  defines a function of the module once and returns its name, and `host_helper!`
  its NumPy twin.
- Questions: `is_array(T)`, `is_scalar(T)`, `is_ragged(T)`, `is_colon(v)`,
  `is_known(ctx, v)` (its value decides Python control flow), `element_type(T)`,
  `return_type(f, types)`, `function_of(v)`, `static_symbol(ctx, v)`.
- Tuples, types and rows: `tuple_element(ctx, x, i)`, `record_value(values, T)`,
  `type_value(T)`, `row_lengths(v)`, `length_pair(extent)`, `row_array(ctx, v)`.
- `refuse(message...)` stops with a `JAXEmissionError`; `location(ctx)` says in
  which recipe. `with_float_type(f, T)` runs `f` with the module's float type.
"""
module ReactiveKernelsJAX

# A folder with the same source can use an image that another folder compiled. No path of this
# package's own folder changes what it does: the files that it reads from there are read
# while it compiles and are declared as dependencies.
# kb-image-reuse: folder-independent

import ReactiveKernels
using ReactiveKernels: jax_source, jax_data_inputs, jax_has_checks, jax_requirements, JAXSource,
    JAXFunction, JAXEmissionError, jax_driver
# The printer also reads private parts of the core at the same revision.
using ReactiveKernels: ADDerivativeKernel, DerivativeRule, Emission, Graph, InputCheck,
    KernelCallee, KernelObjectSpec, KernelObjectValue, KernelSpec, NumericalFailure, Plan,
    PlanningError, PreparedKernel, Procedures, Recipe, ScalarDerivativeRule, Value, ValueId, add!,
    canon_id, extract, kernel_sourceop_form, kernel_sourceop_token, only_saves_work, outputs, plan,
    plate, prepare, random_fold, random_normal, random_uniform, rk_cholesky_lower, rk_ode_bdf_tol,
    rk_ode_rk45_tol, rk_try_cholesky_lower, rk_try_triangular_solve, seldom, valtype, value!,
    _AliasInputs, _AnyKey, _AnyTable, _ArrayFunction, _AuthoredCallCheck, _AuthoredInputCheck,
    _AuthoredPlateOp, _AuthoredScanOp, _CellProducer, _CellSelection, _CellSum, _CompiledHelper,
    _EXECUTION_PLAN, _GatheredRowSum, _HoistedPlateOp, _JAX_CHECKED_SCAN, _JAX_CHECKIFY_GUARD, _JAX_FORK,
    _KERNEL_DEFAULT_BOUNDARY, _KERNEL_PLATE_VALUE_PORT, _KERNEL_SPLIT_CHEAP, _KernelBranch,
    _KernelDestructureElement, _KernelObjectSkeleton, _KernelPreparedChild, _KernelRecord,
    _KernelReduction, _KernelSignatureCallable, _KernelSource, _KernelSourceOp, _KernelSplit,
    _LABEL_ORDERINGS, _NO_IDENTITY_MATRIX, _NO_KERNEL_SOURCE, _PartitionCells, _PartitionLabel,
    _PartitionLane, _PartitionLanes, _PartitionOps, _PartitionOrder, _PartitionTable,
    _PlateBatching, _RECORD_TRANSPARENT, _RK_STABLE_HELPERS, _RecordField, _RuleRegion,
    _RwNonNegative, _ShapedKernel, _StoreMemo, _TypeOperation, _ad_kernel_active, _ad_kernel_active_names,
    _ad_kernel_constructor, _ad_kernel_operand, _all_of, _any_of, _assigned_type,
    _assignment_children, _authored_argument_checks, _authored_boundary_declarations,
    _authored_check, _authored_names, _authored_plate_op, _authored_recipe_line, _binding_holder,
    _bound_shape_context, _bound_shape_type, _broadcast_operator_callee, _call_effect, _cell_gather_alone,
    _cell_row_plan, _check_arguments_known, _check_given, _cholesky_lower, _concrete_value_type,
    _dict_from,
    _display_text, _each, _emission_graph_copy, _emit_ready_checks!, _export_type, _field, _gathered_sum_plan,
    _global_isconst,
    _has_plate_cells, _has_source, _held_operands, _hoist_plan_plates, _holds_label, _identity_array_eltype,
    _input_check, _is_authored_plate_op, _items, _jax_text_checks, _join_first_cell_guards!,
    _kernel_assignment_head, _kernel_branch_unwrap, _kernel_collect_symbols!,
    _kernel_destructure_first, _kernel_endpoint_source_module, _kernel_free_ports,
    _kernel_literal_power, _kernel_mentions, _kernel_native_broadcasts, _kernel_object_name,
    _kernel_object_parameter_names, _kernel_object_skeleton, _kernel_object_value_endpoint,
    _kernel_operation_identity, _kernel_split_callee_name, _kernel_split_replace,
    _kernel_split_spec, _labeled_value, _literal_field, _local_functions_anonymous,
    _local_functions_filled, _lowered_control, _lowered_source, _nameof, _native_broadcasted, _native_exp,
    _native_hcat, _native_hvcat, _native_mul, _native_scalar_exp, _native_vcat,
    _nested_loop_iterations, _one_part_cell_form, _only_indexed, _owe_checks, _parentmodule, _partial_constants,
    _partial_prefix_type, _partial_prefix_values, _partial_source_op, _partial_split,
    _partial_split_parts, _partial_subplan, _partition_lanes_op, _partition_order,
    _plain_sum_recipe, _plate_array_fold, _plate_batching_positions,
    _plate_batching_reduce, _plate_dependencies, _plate_repeated_logsumexp, _pointwise_cell_form,
    _prepare_plan, _provided_source, _push_each!, _random_index_candidate, _random_signed_uniform,
    _readonly_gather, _recipe_line, _recipe_source_names, _record_array, _record_entries,
    _record_library_callee, _record_library_module, _record_method, _record_names, _record_struct,
    _recorded_sources, _rk_div_by_of, _rk_div_by_unit_of, _rk_exp_log_of, _rk_inv_of,
    _rk_log1m_sigmoid, _rk_log1p_neg_of, _rk_log1p_of, _rk_log_add_of, _rk_log_odds_of, _rk_log_of,
    _rk_log_one_minus_of, _rk_log_one_plus, _rk_log_one_plus_of, _rk_log_sigmoid, _rk_log_unit_of,
    _rk_logit_of, _rk_logsumexp, _rk_minus_one_of, _rk_one_minus_of, _rk_pow_of, _rk_sqrt_of,
    _row_recipe,
    _rule_activity, _rule_step_check, _rule_step_declared_type, _runtime_call, _runtime_check,
    _runtime_collect, _rw_float, _rw_said, _same_source, _scan_has_history, _scan_includes_init, _simplify,
    _slice, _source_captures, _source_first_cell_values, _source_native, _source_plate_split,
    _stable_generated_name, _stable_rewrite, _stable_spliced_body, _stable_view, _stage_return,
    _stored_array, _sum_of, _symbol_dict, _symbol_get, _symbol_haskey, _symbol_in, _symbol_set, _task_world,
    _tie_exact_logaddexp, _topo, _traceable_arguments, _traceable_keyword_source, _traceable_source,
    _traceable_tail_body, _translation_endless, _translation_input_types, _tuple,
    _type_operation_type, _unique, _unique!, _vector, _wanted_and_checked, _with_checks, _with_simplify, _zip
using LinearAlgebra
import LogExpFunctions, SHA

export jax_source, jax_data_inputs, jax_has_checks, jax_requirements, JAXSource, JAXFunction,
    JAXEmissionError, jax_driver

include("jax.jl")
include("jax_python_names.jl")
include("jax_globals.jl")
include("jax_plate_cell.jl")
include("jax_plate_partition.jl")
include("jax_records.jl")
include("jax_packed_matrices.jl")
include("jax_matrix_products.jl")
include("jax_matrix_free_eigen.jl")
include("jax_empty_axes.jl")
include("jax_assigned.jl")
include("jax_rounded_products.jl")
include("jax_checked_rules.jl")
include("jax_bounds.jl")
include("jax_shared_scalars.jl")
include("jax_chain_scan.jl")
include("jax_optional.jl")
include("jax_masked_factors.jl")
include("jax_polynomial.jl")
include("jax_tuple_broadcasts.jl")
include("jax_value_ports.jl")
include("jax_derivative_rules.jl")
include("jax_value_and_gradient.jl")
include("jax_buffers.jl")
include("jax_second_names.jl")
include("jax_local_functions.jl")
include("jax_regions.jl")
include("jax_history.jl")
include("jax_ranges.jl")
include("jax_scan_rows.jl")
include("jax_cell_verdicts.jl")
include("jax_grouped_rowdot.jl")
include("jax_host.jl")
include("jax_host_collections.jl")
include("jax_order.jl")
include("jax_positions.jl")
include("jax_lanes.jl")
include("jax_layout.jl")
include("jax_independent_maps.jl")
include("jax_fft.jl")
include("jax_ode.jl")
include("jax_random.jl")
include(joinpath("procedures", "ProceduresJAX.jl"))
include("procedure_jax_source.jl")

# What a translation is a method of.
const translate_call = _jax_function_call
const translate_positional = _jax_call_positional
const translate_keywords = _jax_call_keywords
const translate_lambda_call = _jax_lambda_call
const translate_structural_call = _jax_structural_call
const elementwise = _jax_elementwise
const elementwise_call = _jax_elementwise_call

# What it is given.
const Context = _JaxContext
const Operand = _PyVal

# What it is written with.
const call = _jax_call
const source_call = _jax_traceable_or_lowered
const host_call = _host_function_call
const broadcast_call = _jax_broadcast
const refuse = _jax_error
const location = _jax_where
const bind! = _jax_bind!
const emit! = _jax_emit!
const helper! = _jax_helper!
const host_helper! = _host_helper!
const result = _jax_result
const elementwise_result = _jax_elementwise_result
const arguments = _jax_args
const literal = _jax_literal
const python_literal = _jax_py_literal
const atom = _py_atom
const infix = _py_infix
const fresh = _jax_fresh
const is_array = _jax_is_array
const is_scalar = _jax_is_scalar
const is_colon = _jax_is_colon
const is_ragged = _jax_ragged
const is_known = _jax_known
const element_type = _jax_eltype
const return_type = _jax_return_type
const dtype = _jax_dtype
const dtype_name = _jax_dtype_name
const tuple_element = _jax_tuple_element
const record_value = _jax_record_value
const type_value = _jax_type_value
const function_of = _jax_function_of
const static_symbol = _jax_static_symbol
const row_lengths = _jax_row_lengths
const length_pair = _jax_length_pair
const row_array = _jax_row_array
const with_float_type = _jax_with_float_type

# Not part of the interface: names a package reaches once or twice. They may go
# with any version, and a use of one is a request for a declared function.
const SourceRegion = _JaxSourceRegion
const MatrixCells = _JaxMatrixCells
const expression = _jax_expr
const resolve = _jax_resolve
const inline_lambda = _jax_inline_lambda
const host_dtype = _host_dtype
const source_body = _jax_traceable_body
const index_values = _jax_index_values
const minus_one = _jax_minus_one
const is_packed_matrix = _jax_packed_matrix
const packed_vector = _jax_packed_vector
const known_symbols = _jax_symbols
const unwrapped_type = _jax_unref
const key_name = _jax_key_name
const input_metadata = _jax_input_metadata
const module_docstring = _jax_compose_docstring
const float_type = _jax_float_type
const PRELUDE = _JAX_PRELUDE
const INDEXED = _JAX_INDEXED
const CHECK = _JAX_CHECK
const CHAIN_ROWS = _JAX_CHAIN_ROWS

# `src/jax.jl` registers the target for this package's own precompilation. Julia
# keeps nothing of that in another module, so each session registers it again.
__init__() = Emission.register_target!(:jax, JAXTarget())

end
