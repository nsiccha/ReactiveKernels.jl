# Changelog

## 0.1.6

- `jax_source` translates generators and comprehensions in a function built with
  `compile_helper`, such as `sum(2v for v in x)` and `[v * s for v in x]`. It refused
  them all. As in an `@kernel`, a filtered comprehension such as `[v for v in x if v > 0]`
  is still refused: its length depends on the values. Requires ReactiveKernels 0.2.400.
- **Fixed:** in an exported module, `map(f, x)` over an empty vector gives an empty
  vector, as in Julia and in a comprehension. It raised an error where `f` reduces
  another empty vector, as in `sum(map(v -> sum(w * v for w in x), x))`.

## 0.1.5

- **Fixed, wrong results.** Re-export modules that apply a function to a
  vector of arrays or use `pi` next to `Float32` data. A dotted call,
  `sum(f, rows)` or `count(f, rows)` gives `f` each whole row, including a
  matrix. Vector literals keep the lengths of unequal rows. For example,
  `sum(a -> sum(a)^2, rows)` squares each row sum once.
- Helpers, tuple fields and mixed literals such as `[pi, 1f0]` preserve
  single precision where Julia does. Export raises `JAXEmissionError`
  for arrays of irrational constants and for some branches and generator
  reductions that would lose the distinction between `pi` and `Float64(pi)`.
  Write a generator directly in its reduction instead of passing it to a
  helper that reduces it.
- In `prepare_data`, a store into `rows = [x[i:i+1] for i in 1:3]` can
  update a copied slice even when its source overlaps another slice.
  Views and repeated references to one array can still share storage.
  A JAX loop that replaces a fixed array with a literal slice of a
  different known size now fails at export.
- Export reuses the analysis of helpers that write their arguments when
  several paths through a chain of calls reach the same helper.

## 0.1.4

- `jax_source` translates a helper that writes an array it is given and returns the
  whole array, also where it returns early or passes on what another helper returned:
  after `v = fill!(out, x)` a later write through `v` or `out` is read through both. It
  was refused, because the names might share an array. A helper that returns its
  argument on one path and another array on the other is still refused.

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
