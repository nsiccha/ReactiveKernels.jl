# Changelog

## 0.1.2

- A dotted call of a function that uses values around it translates, as in
  `sum((v -> v * a).(x))`. With ReactiveKernels 0.2.333 that is also a `plate` in an
  arm of a branch or in a loop.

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
