# Changelog

## 0.1.3

- Re-export modules to pick up fixes for shared arrays in `prepare_data`.
  The printer now preserves more writes and rejects some programs where
  another name would still see an old value or length. Copying numeric
  tuples into a new vector still allows the copy to be sorted.
  See the [ReactiveKernels release notes](../../CHANGELOG.md) for examples.

## 0.1.2

- The JAX printer, including `ProceduresJAX` and the translations for
  AbstractFFTs, FourierTools, SpecialFunctions and Statistics, lives here.
  Load this package before calling `jax_source` or `jax_driver` with
  ReactiveKernels 0.2.395 or later. The translation interface is unchanged.

## 0.1.1

- Exports `jax_driver`, `jax_has_checks` and `jax_requirements`. Needs ReactiveKernels
  0.2.308.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
