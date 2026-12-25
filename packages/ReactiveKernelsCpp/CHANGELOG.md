# Changelog

## 0.1.2

- The C++ generator's files are in this package now: `cpp_source` and its
  siblings work once it is loaded. The declared names are the same. So are
  `ProceduresCpp` and the translations of AbstractFFTs, FourierTools,
  SpecialFunctions and Statistics. This needs ReactiveKernels 0.2.338.

## 0.1.1

- Exports `cpp_wasm_runtime`, `cpp_library`, `cpp_library_tools` and `CppBuildError`.
  Needs ReactiveKernels 0.2.308.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
