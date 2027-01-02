"""
    ReactiveKernelsCpp

The C++ back end of ReactiveKernels. Load it to call
[`cpp_source`](@ref ReactiveKernels.cpp_source), `cpp_header`, `cpp_entry`,
`cpp_data_split`, `cpp_r_bindings`, `cpp_r_registration`,
`cpp_wasm_bindings`, `cpp_wasm_runtime`, `cpp_library` and `cpp_library_tools`, and use the names below to give a function of your own a
C++ translation. Everything not listed here is private.

- `translate_call(ctx, f, args)`: a method for your function `f` returns an
  `Operand` (the C++ expression `code` for a value of the Julia type `T`),
  or `nothing` to have `f`'s own Julia source translated.
- `call(ctx, f, args)` translates any call; `value(ctx, x)` reads an argument as
  an operand; `literal(ctx, x)` is a constant; `type_name(T)` is the C++ type.
- `line!(ctx, code)` writes a statement, `name!(ctx, hint)` returns an unused
  name, `store!(ctx, array, index, value)` writes one element.
- `guard!(ctx, condition, status, exception)` leaves with the status, or throws,
  unless the condition holds; `refuse(ctx, message...)` stops the translation
  with a `CppEmissionError`.
"""
module ReactiveKernelsCpp

# A folder with the same source can use an image that another folder compiled. No path of this
# package's own folder changes what it does: the files that it reads from there are read
# while it compiles and are declared as dependencies.
# kb-image-reuse: folder-independent

import ReactiveKernels
using ReactiveKernels: cpp_source, cpp_header, cpp_entry, cpp_data_split, cpp_r_bindings, cpp_r_registration, cpp_wasm_bindings, cpp_wasm_runtime, cpp_library, cpp_library_tools, CppEntry, CppDataSplit, CppEmissionError, CppBuildError
import LogExpFunctions, SHA
using LinearAlgebra: LinearAlgebra, Adjoint, LowerTriangular, Symmetric, Transpose, UpperTriangular,
    eigen, eigvals, qr, svd

# What the generator reads of the core, private names included: this list is all
# that ties the package to one version of the core.
using ReactiveKernels: ADDerivativeKernel, ADValueAndGradientKernel, canon_id, DataSplit,
    DerivativeRule, DistributionParameterFailure, Emission, FactorizationFailure, Graph,
    has_reverse_branch, KernelObjectSpec, KernelObjectValue, KernelSpec, NumericalFailure, outputs,
    Plan, plan, PreparedKernel, random_fold, random_uniform, Recipe, rk_cholesky_lower, rk_matmul,
    rk_matmul_left, rk_matmul_right, rk_matvec, rk_matvec_transpose, rk_ode_bdf_tol,
    rk_ode_rk45_tol, rk_triangle_transpose_vector, rk_triangle_vector, rk_try_cholesky_lower,
    rk_try_triangular_solve, rule_inputs, ScalarDerivativeRule, valtype, Value, ValueId,
    @_record_source, _ad_kernel_active, _ad_kernel_active_names, _ad_kernel_constructor,
    _AliasInputs, _array_literal_call, _assigned_type, _assignment_children,
    _authored_argument_checks, _authored_check, _AuthoredCallCheck, _AuthoredInputCheck,
    _AuthoredPlateOp, _AuthoredScanOp, _besselix_nonnegative, _BoundConstant, _CATEGORICAL_ARRAYS,
    _cell_row_plan, _CellProducer, _CellSelection, _CellSum, _check_arguments_known,
    _check_nonempty_cells,
    _cholesky_lower, _CppEntryInput, _data_split, _each, _emit_ready_checks!, _entry_or,
    _entry_or_call, _EXECUTION_PLAN, _export_type, _fourier_rule, _fourier_weight, _gamma_inc_pair, _gather_copy,
    _DistinctRows, _JoinedRows, _RowDots, _row_dots, _gathered_sum_plan, _GatheredRowSum, _grouped_sum, _has_plate_cells,
    _held_operands, _hoist_plan_plates, _HoistedPlateOp, _holds_label, _identity_array_eltype, _index_within,
    _input_check,
    _join_first_cell_guards!, _kernel_assignment_head, _KERNEL_DEFAULT_BOUNDARY,
    _kernel_destructure_first, _kernel_endpoint_source_module, _kernel_literal_power,
    _kernel_mentions_any, _kernel_native_broadcasts, _kernel_object_parameter_names,
    _kernel_object_value_endpoint, _kernel_tuple_pack, _kernel_want_leaves, _KernelBranch,
    _KernelDestructureElement, _KernelObjectSkeleton, _KernelPreparedChild, _KernelRecord,
    _KernelReduction, _KernelSource, _KernelSourceOp, _KernelSplit, _label_level, _LABEL_ORDERINGS,
    _label_struct, _labeled_value, _literal_field, _local_functions_filled, _lowered_source,
    _matmul_builtin, _matmul_left_builtin,
    _matmul_right_builtin, _matvec_builtin, _matvec_outer_builtin, _matvec_transpose_builtin,
    _median_of_floats, _median_of_integers, _native_broadcast_materialize, _native_broadcasted,
    _native_exp, _native_hcat, _native_mul, _native_vcat, _nested_loop_iterations,
    _NO_IDENTITY_MATRIX, _NO_KERNEL_SOURCE, _one_part_cell_form, _only_indexed, _partial_split,
    _owned_copy, _owned_copy_source, _owned_here, _owned_inputs,
    _partial_subplan, _partition_order, _PartitionCells, _PartitionLabel, _PartitionLane,
    _PartitionLanes, _PartitionOrder, _PartitionTable, _plate_contract_argument_type,
    _pointwise_cell_form, _provided_source, _quantile_of, _quantile_types, _quantiles_of,
    _random_index_candidate, _readonly_gather, _readonly_gather_runs, _recipe_source_names,
    _record_array, _record_entries, _record_library_callee, _record_method, _record_names,
    _record_struct, _RECORD_TRANSPARENT, _RecordField, _rk_logsumexp, _rounding_local, _row_recipe,
    _rule_step_check, _rule_step_declared_type, _RuleRegion, _runtime_check, _rw_float, _rw_reads!,
    _ScanHistory, _simplify, _source_first_cell_values, _source_plate_split,
    _split_input_type,
    _split_native_types, _split_property_destructuring, _stable_droppable, _stable_generated_name,
    _stable_producer, _stable_rewrite, _stable_spliced_body, _stable_view, _stage_return,
    _stored_array, _tie_exact_logaddexp, _traceable_arguments, _traceable_keyword_source,
    _traceable_source, _translation_endless, _triangle_outer_builtin,
    _triangle_transpose_vector_builtin, _triangle_vector_builtin, _type_operation_type,
    _TypeOperation, _zip, _any_of, _field, _push_each!, _runtime_call, _unique!

export cpp_source, cpp_header, cpp_entry, cpp_data_split, cpp_r_bindings, cpp_r_registration, cpp_wasm_bindings, cpp_wasm_runtime, cpp_library, cpp_library_tools, CppEntry, CppDataSplit, CppEmissionError, CppBuildError

include("cpp.jl")
include("ProceduresCpp.jl")

# What a translation is a method of.
const translate_call = _cpp_external_call

# What it is given.
const Context = _CppContext
const Operand = _CppValue

# What it is written with.
const call = _cpp_call
const refuse = _cpp_error
const line! = _cpp_line!
const name! = _cpp_name!
const literal = _cpp_literal
const value = _cpp_value
const guard! = _cpp_guard!
const store! = _cpp_store!
const type_name = _cpp_type

# Not part of the interface: names a package reaches once or twice. They may go
# with any version, and a use of one is a request for a declared function.
const lowered_call = _cpp_lowered_call
const operand_types = _cpp_argtypes
const throw! = _cpp_throw!
const exception = _cpp_exception
const string_literal = _cpp_string_literal
const crosses_abi = _cpp_crosses_abi
const gradient_ports = _cpp_gradient_ports

# Registered above for this package's own precompilation; Julia keeps nothing
# of that in another module, so each session registers it again.
__init__() = Emission.register_target!(:cpp, CppTarget())

end
