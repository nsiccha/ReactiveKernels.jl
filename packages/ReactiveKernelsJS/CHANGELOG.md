# Changelog

## Unreleased

- `x = throw(e)` prints as a `throw` statement. Before, the module did not parse.
- A branch that gives a tuple in one arm and throws in the other prints. Before,
  `js_source` stopped with an `ArgumentError` about the empty type.
- `zeros(T, n)` and `ones(T, n)` print for `T` `Int` and `Bool`, not only `Float64`.
- A matrix column or row read through `view` can stand under a dot, as in
  `view(m, :, k) .+ 1`, and be stored into another matrix's column or row. A
  broadcast reads it from a copy taken before its loop. Both were refused.
- A part of a vector, `view(x, 2:n)`, can stand under a dot too, as in
  `view(x, 2:n) .+ 1`, and be asked `isempty`. Both were refused.

## 0.1.1

- The JavaScript generator's files are in this package now: `js_source`,
  `js_run` and `js_driver` work once it is loaded. The declared names are the
  same. Its extensions translate the functions of AbstractFFTs, FourierTools and
  SpecialFunctions. This needs ReactiveKernels 0.2.304.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
