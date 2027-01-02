"""
    ReactiveKernelsJS

The JavaScript back end of ReactiveKernels. Load it to call
`ReactiveKernels.js_source`, `ReactiveKernels.js_run` and
`ReactiveKernels.js_driver`. A translation of a
function of your own is a method of `translate_call(ir::Context, f, args, T)`,
where `T` is the Julia type of the result. `default_node()` is the Node.js
`js_run` starts, or `nothing` where there is none.
"""
module ReactiveKernelsJS

# A folder with the same source can use an image that another folder compiled. No path of this
# package's own folder changes what it does: the files that it reads from there are read
# while it compiles and are declared as dependencies.
# kb-image-reuse: folder-independent

import ReactiveKernels
using ReactiveKernels: js_source, js_run, js_driver, JSEmissionError, JSRunError, JSOutcome
using LinearAlgebra, Random
# The core's package for generated functions, whose calls the printer recognizes.
using ReactiveKernels: RuntimeGeneratedFunctions
# What ties the printer to the core: beside the declared `Emission`, every core
# name its files read. A change to one of them is a change here too.
using ReactiveKernels: Emission, _first_places,
    ADDerivativeKernel, ADValueAndGradientKernel, Graph, InputCheck, KernelSpec, Plan,
    PreparedKernel, Procedures, Recipe, Value, ValueId, _AuthoredCallCheck,
    _AuthoredInputCheck, _AuthoredPlateOp, _AuthoredScanOp, _BoundConstant, _EXECUTION_PLAN,
    _HoistedPlateOp, _KERNEL_DEFAULT_BOUNDARY, _KernelDestructureElement, _KernelSource,
    _KernelSourceOp, _LSRegion, _LSScaleGuard, _LaneGather, _NO_KERNEL_SOURCE, _NoFoldInit, _ShapedKernel,
    _UninferredValue, _ad_kernel_constructor, _assigned_type, _authored_argument_checks,
    _authored_check, _check_arguments_known, _checked_plate_element!, _display_text, _emit_ready_checks!,
    _entry_or, _entry_or_call, _exact_signature, _hoist_plan_plates, _index_within,
    _input_check, _join_first_cell_guards!, _kernel_default_want_shape,
    _kernel_destructure_element, _kernel_want_leaves, _native_broadcast_materialize,
    _native_broadcasted, _native_exp, _native_hcat, _native_hvcat, _native_mul,
    _native_scalar_exp, _native_sum_add, _native_sum_value, _native_vcat,
    _owned_inputs, _owns_array_regions, _plate_array_fold, _readonly_gather, _readonly_gather_runs,
    _runtime_check, _rw_negatable, _RwNoMinus, _scan_result_type, _scan_step_argument_types, _simplify,
    _source_first_cell_values, _source_plate_split, _source_scan_split,
    _stable_generated_name, _stable_producer, _stable_recipe_op, _translation_endless,
    _translation_input_types,
    _TypedUnary, _uninferred_values!, _unique, _with_simplify, _zip, canon_id, plan, random_fold,
    random_index, random_uniform, rk_ode_bdf_tol, rk_ode_rk45_tol, valtype

export js_source, js_run, js_driver, JSEmissionError, JSRunError, JSOutcome

include("js.jl")
include("js_iterators.jl")
include("js_run.jl")
include("js_arrays.jl")
include("js_ode.jl")
include("js_linalg.jl")
include("js_functions.jl")
include("js_positions.jl")
include("js_calls.jl")
include("js_random.jl")
include("js_records.jl")
include("js_complex.jl")
include("js_driver.jl")

# What a translation is a method of.
const translate_call = _js_function_call

# What it is given.
const Context = _JsIR

# What it is written with.
const default_node = _js_default_node

# Registered in `js.jl` for this package's own precompilation; Julia keeps
# nothing of that in another module, so each session registers it again.
__init__() = Emission.register_target!(:js, JSTarget())

end
