# Changelog

## 0.1.1

- New: `valid_in_arm(ctx, ::typeof(f)) = true` declares that an arm of a
  condition can use your `translate_call` translation of `f`. It receives 1 for
  every number where the arm is not selected, so its value and its derivatives
  must be finite there.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
