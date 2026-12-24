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

import ReactiveKernels
using ReactiveKernels: cpp_source, cpp_header, cpp_entry, cpp_data_split, cpp_r_bindings, cpp_r_registration, cpp_wasm_bindings, cpp_wasm_runtime, cpp_library, cpp_library_tools, CppEntry, CppDataSplit, CppEmissionError, CppBuildError
using ReactiveKernels: CppTarget

export cpp_source, cpp_header, cpp_entry, cpp_data_split, cpp_r_bindings, cpp_r_registration, cpp_wasm_bindings, cpp_wasm_runtime, cpp_library, cpp_library_tools, CppEntry, CppDataSplit, CppEmissionError, CppBuildError

# The generator's files are still in the core, so each name is bound to the
# core's private function: a method added here is a method there. When the files
# move into this package, these names stay as they are.
const RK = ReactiveKernels

# What a translation is a method of.
const translate_call = RK._cpp_external_call

# What it is given.
const Context = RK._CppContext
const Operand = RK._CppValue

# What it is written with.
const call = RK._cpp_call
const refuse = RK._cpp_error
const line! = RK._cpp_line!
const name! = RK._cpp_name!
const literal = RK._cpp_literal
const value = RK._cpp_value
const guard! = RK._cpp_guard!
const store! = RK._cpp_store!
const type_name = RK._cpp_type

# Not part of the interface: names a package reaches once or twice. They may go
# with any version, and a use of one is a request for a declared function.
const lowered_call = RK._cpp_lowered_call
const operand_types = RK._cpp_argtypes
const throw! = RK._cpp_throw!
const exception = RK._cpp_exception
const string_literal = RK._cpp_string_literal
const crosses_abi = RK._cpp_crosses_abi
const gradient_ports = RK._cpp_gradient_ports

end
