# Changelog

## 0.1.4

- `cpp_source` now gives a function that writes into another statement's
  array its own copy. A plate cell gets a fresh copy on every iteration.
  Elsewhere a write to a borrowed input is still refused. This needs
  ReactiveKernels 0.2.362.

## 0.1.3

- `cpp_source` refuses a helper that calls itself until a value ends it, with an error
  that names the helper. It overflowed the stack, or did not return where an argument's
  type grows at every call. This needs ReactiveKernels 0.2.352.

## 0.1.2

- The C++ generator's files are in this package now: `cpp_source` and its
  siblings work once it is loaded. The declared names are the same. So are
  `ProceduresCpp` and the translations of AbstractFFTs, FourierTools,
  SpecialFunctions and Statistics. This needs ReactiveKernels 0.2.346.

## 0.1.1

- Exports `cpp_wasm_runtime`, `cpp_library`, `cpp_library_tools` and `CppBuildError`.
  Needs ReactiveKernels 0.2.308.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
