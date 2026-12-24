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
  a broadcast, `source_call(ctx, f, args)` the source of `f`.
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

import ReactiveKernels
using ReactiveKernels: jax_source, jax_driver, jax_data_inputs, jax_has_checks, jax_requirements,
    JAXSource, JAXFunction, JAXEmissionError
using ReactiveKernels: JAXTarget

export jax_source, jax_driver, jax_data_inputs, jax_has_checks, jax_requirements,
    JAXSource, JAXFunction, JAXEmissionError

# The generator's files are still in the core, so each name is bound to the
# core's private function: a method added here is a method there. When the files
# move into this package, these names stay as they are.
const RK = ReactiveKernels

# What a translation is a method of.
const translate_call = RK._jax_function_call
const translate_positional = RK._jax_call_positional
const translate_keywords = RK._jax_call_keywords
const translate_lambda_call = RK._jax_lambda_call
const translate_structural_call = RK._jax_structural_call
const elementwise = RK._jax_elementwise
const elementwise_call = RK._jax_elementwise_call

# What it is given.
const Context = RK._JaxContext
const Operand = RK._PyVal

# What it is written with.
const call = RK._jax_call
const source_call = RK._jax_traceable_or_lowered
const broadcast_call = RK._jax_broadcast
const refuse = RK._jax_error
const location = RK._jax_where
const bind! = RK._jax_bind!
const emit! = RK._jax_emit!
const helper! = RK._jax_helper!
const host_helper! = RK._host_helper!
const result = RK._jax_result
const elementwise_result = RK._jax_elementwise_result
const arguments = RK._jax_args
const literal = RK._jax_literal
const python_literal = RK._jax_py_literal
const atom = RK._py_atom
const infix = RK._py_infix
const fresh = RK._jax_fresh
const is_array = RK._jax_is_array
const is_scalar = RK._jax_is_scalar
const is_colon = RK._jax_is_colon
const is_ragged = RK._jax_ragged
const is_known = RK._jax_known
const element_type = RK._jax_eltype
const return_type = RK._jax_return_type
const dtype = RK._jax_dtype
const dtype_name = RK._jax_dtype_name
const tuple_element = RK._jax_tuple_element
const record_value = RK._jax_record_value
const type_value = RK._jax_type_value
const function_of = RK._jax_function_of
const static_symbol = RK._jax_static_symbol
const row_lengths = RK._jax_row_lengths
const length_pair = RK._jax_length_pair
const row_array = RK._jax_row_array
const with_float_type = RK._jax_with_float_type

# Not part of the interface: names a package reaches once or twice. They may go
# with any version, and a use of one is a request for a declared function.
const SourceRegion = RK._JaxSourceRegion
const MatrixCells = RK._JaxMatrixCells
const expression = RK._jax_expr
const resolve = RK._jax_resolve
const inline_lambda = RK._jax_inline_lambda
const host_call = RK._host_function_call
const host_dtype = RK._host_dtype
const source_body = RK._jax_traceable_body
const index_values = RK._jax_index_values
const minus_one = RK._jax_minus_one
const is_packed_matrix = RK._jax_packed_matrix
const packed_vector = RK._jax_packed_vector
const known_symbols = RK._jax_symbols
const unwrapped_type = RK._jax_unref
const key_name = RK._jax_key_name
const input_metadata = RK._jax_input_metadata
const module_docstring = RK._jax_compose_docstring
const float_type = RK._jax_float_type
const PRELUDE = RK._JAX_PRELUDE
const INDEXED = RK._JAX_INDEXED
const CHECK = RK._JAX_CHECK
const CHAIN_ROWS = RK._JAX_CHAIN_ROWS

end
