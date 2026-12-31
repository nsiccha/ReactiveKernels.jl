# Errors of registered Enzyme

This page lists gradients that stopped with an error with registered versions of Enzyme. Wrong derivatives are on [the page on faults](registered-enzyme.md).

## Plate cells that find their indices with a passed function

On Julia 1.10, the gradient of some plate cells throws with registered Enzyme 0.13.238 and 0.13.239. Their values are right, and no gradient came out wrong. Two errors occur:

- `EnzymeRuntimeActivityError`, where all of this holds: the kernel makes the rows of the plate itself, the data is bound, the array is computed, as `u[2:9]` or `2 .* u`, and the cell sums over it with a generator whose indices come from a function passed in the `bindings` of `kernel_from_expr`. An example is `sum(field[at(a, r, j)]^2 for j in slots(a, r); init = 0.0)` with `rows = eachindex(a)`, `field = u[2:9]` and `at` or `slots` passed. These gradients were right before ReactiveKernels 0.2.438, which computes only the entries that such a cell reads. With functions of the module instead, this example threw before as well. It is right with `field = view(u, 2:9)`.
- `AssertionError: Enzyme internal error addr13 load doesn't keep offset 0`, only where Julia runs with `--check-bounds=yes`, as `Pkg.test` runs it. With 0.2.438, 8 of 98 test runs stopped this way, five of the 49 cells in them, for example `sum(scale(v[a[r][j]]) for j in 1:2; init = 0.0)` with `scale` passed. Without the flag all eight were right, and with the code before 0.2.438 they were right with it too.

Version 0.13.238 was run on Julia 1.10.12 and 1.10.14, the second error only on 1.10.14, and version 0.13.239 on 1.10.14. Julia 1.12 and later were not run. The fault is in Enzyme: its `dogfood` line got all of these gradients right on Julia 1.10.12, at `09ef422c` with libEnzyme build `1db67a44`.

## A `BoundsError` in a gradient

In a separate run on Julia 1.12.7 with registered Enzyme 0.13.234, three of 30 cases stopped with a `BoundsError` while computing a gradient. All three were among the 12 cases using a prepared non-allocating kernel.
