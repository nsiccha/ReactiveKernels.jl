# Changelog

## 0.1.85

- `jax_source(procedure)` takes an array whose length another kernel of the method reads from an array.
  After `Call(:n, count, :x)` with `n = length(x)` in the kernel `count`, a later kernel can make
  `fill(false, n)`, and `Reserve(:y; size = [:n])` is accepted. Both were refused before. It holds for
  every integer that a kernel computes from the sizes of arrays, from integer literals and from inputs
  named in `static`. A number that depends on the entries of an array, such as `count(x .> 0)`, is
  refused as before.
  Loops do not change: one with `independent = true` is still a single `jax.vmap` only if `static` or
  a literal gives the number of its passes.

## 0.1.84

- **Fixed:** since 0.1.83 `jax_source` refused some gradients of `gradient_kernel` that it exported
  before. For a branch over single entries, such as `q[1] > 0 ? q[1] + q[2] : q[2]^2`, it said that
  `add_if!` "writes its argument `out` in place", though the argument is a new array. For a row and single
  entries of a matrix, such as `A[2, 2] * A[1, 2] - sum(abs2, A[1, :])`, it said that `add_at!` gets
  "one array under two names", though each entry has its own place.

## 0.1.83

- **Fixed, wrong values:** a plain function, one without `@traceable`, that writes into an array or
  returns it, where the array has a second name. In
  `a = copy(x); b = a; fill_up!(a, c); sum(b)` with a plain `fill_up!`, and in
  `b = same(a); raise!(a, c); sum(b)` with `same(a) = a`, `b` kept the old entries, and the
  value and gradient were wrong without an error. The same held where the function returns its argument
  on one path only, in a tuple or a record, as a view or an entry of a tuple, and for second names inside
  a plain function. Now `b` sees the new entries or the exporter reports that it cannot preserve
  the shared array. Regenerate affected modules.
- **Fixed, wrong values:** the same fault in a `@traceable` function with trailing arguments,
  `f(c, more...) = more[1]`, or with a default that the call leaves out, `f(a, c = 1.0) = a`, where a
  call splats its arguments, `f(t...)`, and where a function that another one returns gives back its
  argument, `f = make(c); b = f(a)`.
- **Fixed, wrong values:** functions of Julia that return an array they are given, as it is or inside
  another value, in a helper of either kind: `promote(a, x)[1]`, `Base.front((a, x))[1]`, `oftype(x, a)`,
  `Ref(a)[]`, `broadcast(identity, [a, x])`, `permutedims(a)` of a vector, `Symmetric(m)` and others. After
  a write into `a`, the result kept the old entries. It now has the new ones, or the export is refused.
  `[a, x][1]` and `last([x, a])` in a plain function had the same fault.
- **Fixed, wrong values:** a helper of either kind that returns a new list or tuple with the arrays it was
  given, `f(l) = copy(l)` or `f(t) = reverse(t)`, or an entry of one, `f(l) = copy(l)[1]`. In
  `b = f([a, x]); a .= 0.0; sum(b[1])` the sum had the old entries. The export is now refused. A helper
  that copies the numbers, `f(l) = copy(l[1])`, exports as before.
- **Known limitation:** a helper that returns a callback's result through a local variable, or calls
  the callback to make a shallow copy of a list, can still give stale values after a write.
- A plain function with a dotted store into its argument, `out .= c` or `out[1:2] .+= c`, now exports,
  and so does one that stores a single entry, `out[1] = c`.
- **Breaking:** if the exporter cannot read a method, as can happen with `@generated`, it assumes
  the method may write into or return any argument. A later read through another name may now
  stop export even when the method actually makes a copy.

## 0.1.82

- **Fixed:** a kernel that calls a derivative such as `ad_value_and_gradient_kernel` now
  checks the length of a live input even when `prepare_data` supplies or computes the
  expected length. Previously the call could return a value and a gradient for an input
  that failed the primal's `input_check!`. Plate cells use the same rule for keeping
  check arguments. Regenerate affected modules and run `prepare_data` again.

## 0.1.81

- **Fixed:** `jax_source` compares two static symbols or two static strings by text for
  `===` and `!==`. A symbol and a string with the same spelling remain distinct. Previously,
  `t.mode === :plain` could prevent a module from loading under Python's `-W error`, and
  equal strings built separately could compare unequal. Regenerate affected modules.

## 0.1.80

- **Fixed:** `jax_source` refused the kernel of a `Procedure` that calls a kernel built from an
  expression, `KernelSpec(expr)`, with a comprehension in it, such as `[f(x) for x in xs]`. The
  message was "constructing a generator over this iterator", or "a derivative region's argument
  count differs from its source plan" if `f` has a derivative rule. The called kernel alone had its
  module. Both now do. Needs ReactiveKernels 0.2.553.
- **Wrong value:** in a `@kernel` that a `Procedure` calls, a branch whose condition has a comprehension
  or a generator, such as `sum(x * x for x in w; init = 0.0) > a ? b : c`, could take the wrong arm. The
  module had the whole branch in the place of its condition. Where the branch gives a number, every number
  but zero counted as true. Where it gives an array, the module raised "Pred must be a scalar". Print the
  modules of such procedures again with `jax_source`. The module of the called kernel alone was right.
- **Fixed:** `jax_source` refused the kernel of a `Procedure` that calls a `@kernel` with a comprehension in
  an arm that does not read every argument of its branch, such as
  `a > 0 ? [a * x for x in w] : [x for x in w]`. The message was "`a` is not defined in module `Main`".

## 0.1.79

- **Fixed:** on Julia 1.10, loading a package that defines `isequal` for its own type and a
  `Symbol`, as NLopt does, could discard compiled code of `jax_source` after an export in 0.1.75.
  Julia now keeps that code. The generated JAX modules are unchanged.

## 0.1.78

- With `plate_layout = :chains` or `:rounds`, `reduce(vcat, rows[ks])` now joins the
  selected rows in order even when they have more or fewer entries than the full
  table. Bind the row data and indices with `data`. An invalid index reports
  `BoundsError` in all four layouts. Export again and rerun `prepare_data`.

## 0.1.77

- **Fixed, wrong gradients.** Export the module again for zero slopes of
  `hypot` at the origin and of `acosh` and `asech` at 1, as in `gradient_kernel`.
  Previously `hypot(x, 2x)` at zero gave `NaN`, and the two inverse hyperbolic
  functions gave infinite slopes. A single such entry could spoil the whole gradient.
  Calls to `hypot` with three or more floating-point arguments of the same type
  now translate as successive two-argument calls.

## 0.1.76

- **Fixed, wrong values:** in a plate inside a plate's cell, a row of one entry beside a longer
  row repeats its entry, as in Julia. The module took the length of the first row: `:groups`
  and `:padded` summed too few entries without an error, and `:chains` and `:rounds` stopped
  where such rows were joined. Export a module again to have this.
- **Fixed, wrong values:** rows that Julia refuses together raise its `DimensionMismatch` where
  their lengths are bound with `data = ...`: a plate over rows of other different lengths, and a
  `scan` over rows of different lengths. They gave a number in `:groups` and `:padded`.
  `prepare_data` decides this, and a call checks nothing.
- **Without bound lengths, rows that do not fit still give a number without an error**, as before:
  in a `scan`, and in a plate inside a plate's cell if the longest rows of both tables are equally
  long. Comparing them in a call would make every call slower. Bind the rows with `data = ...` to
  get the error. A dotted call over such rows, and a plate over them in a branch, still compare them
  in every call, as before.
- Without bound lengths, a plate inside a plate's cell also takes tables whose longest rows differ,
  such as `[[1.0], [2.0, 3.0, 4.0]]` beside `[[5.0, 6.0], [7.0]]`. JAX stopped there with an error
  about shapes. Rows that do not fit read as `NaN` in such tables. Whole numbers have no `NaN`.
- Without bound lengths, the one entry of a row is read from its padding, so pad your rows with
  the module's `pad_ragged`.
- With only one of the tables bound, `reduce(vcat, cells)` over the rows of such a plate has room
  for that table's rows. Rows of another length read as `NaN` there; whole numbers have no `NaN`.
- Correction to the 0.1.73 notes. The slower GPU solver for an ODE with `sqrt(abs(x))` also
  affected modules exported with 0.1.70 through 0.1.72. Export them again with 0.1.73 or later.

## 0.1.75

- A loop that replaces entries through an index, `out[index[k]] = x[k]`, is one operation on a GPU, as
  `out[index[k]] += x[k]` already is. So is one that replaces rows or columns of a matrix,
  `out[index[k], :] = x[k, :]`. If an index occurs more than once, the last step counts, in the value and
  in the gradient. Before, the GPU started every step on its own, and every step of the gradient. A CPU
  still runs the steps in order.
- **Fixed:** a loop without steps that adds to entries of one column, `out[index[k], j] += x[k]`, raised
  `BoundsError` if `j` is outside the matrix. Julia does not look at `j` then, and now the module does not either.
- **Fixed:** in a branch that does not run, a loop `out[index[k]] += x[k]` whose `index` and `x` have different lengths
  stopped the whole module with an error of JAX.
- **Fixed:** with `data = ...`, a function that stores into an array computed in its call, such as `f!(x .+ 1, v, i)` with
  `out[i] = v` in `f!`, gave a module that Python could not read.

## 0.1.74

- **Fixed:** a failed check in a selected read of a partitioned density reaches your `checkify`, and
  only in the chain where it failed. This concerns reads whose branch depends on the parameters, and
  units with unequal numbers of rows. With `runtime_checks = :checkify` such a module did not
  compile, with or without a gradient ("Cannot abstractly evaluate a checkify.check which was not
  functionalized"). With `:debug_check` the failure was lost without a message. It does not matter
  whether `checkify` is inside or outside the gradient. Without `checkify`, a `:debug_check` module
  still compiles as if it had no checks. Regenerate affected modules.

## 0.1.73

- **Fixed, wrong values:** `sqrt(a*a - b*b)` with `a == b` is 0, as in Julia. On CPU, JAX's
  compiler merges such a product with the sum that reads it and rounds once, which gave `NaN`
  or about `1e-8`. Each product now keeps its own rounding where `sqrt`, a logarithm, `asin`,
  `acos`, `atanh`, `acosh`, `logit`, `erfinv` or a fractional power reads the sum, also through
  names, plates, scans, helper functions and sums over an array such as `1 - sum(p .* p)`. The
  same holds for `Int(x)`, which could stop with a false `InexactError` for a sum that is a whole
  number in Julia. A module calls `_rk_rounded` there. The products inside `dot` and a matrix product are not
  kept apart, and JAX can add three or more entries in another order than Julia, so these sums
  can still differ in the last digit. Other sums are compiled as before. Export a module again
  to have this.
- **Fixed, slow since 0.1.66:** an ODE whose right-hand side has a `sqrt` without a domain
  check, such as `sqrt(abs(x))`, runs as one kernel on a GPU again. A module of 0.1.66 to
  0.1.69 gives the same numbers with the slower solver and a warning. Export it again.

## 0.1.72

- **Fixed, wrong value without an error:** `jax_source` computes the operands of a chain such as `a < b < c`
  in the order of the Julia that runs, and reads a name among them when Julia does. It matters where a later
  operand gives the name another value. In `n < (n = 9.0; 5.0) < 10.0`, Julia compares the new `n` with 5
  before 1.14, and the old one from 1.14 on. In `0.0 < m < (m = 50.0; 3.0) < 9.0`, it compares the new `m` with
  3 before 1.14, and the old one from 1.14 on. The module took the old value in both, on every version.

## 0.1.71

- **Fixed:** on Julia 1.10, loading a package such as CategoricalArrays or DataStructures after an export
  discarded up to 74 compiled functions of `jax_source`, since 0.1.66. Julia compiled them again when they
  were next needed. It is none now. ReactiveKernels 0.2.536 repairs the same fault in the core. The
  generated modules are unchanged.

## 0.1.70

- **Fixed, wrong values:** a slice with fixed ends of rows that a `plate` computes, as in
  `z[1:4]` of three rows, raises `BoundsError` for an end outside the rows. Before, the module
  computed with the rows that there are, also under `jax.jit`. In a plate's cell, `rows[1:4]` of
  a group with three rows counted the group's padding as a fourth. Regenerate affected modules.
- **Fixed, wrong values:** a slice whose ends are data, as in `a[1:k]` of prepared rows, `z[1:k]`
  of a plate's rows, or `A[:, 1:k]` of a matrix, raises `BoundsError` for an end outside the
  array, and is empty for a stop before its start. Before, a negative stop selected other
  entries and one too large was cut off. As before, JAX needs such ends as constants, or the
  module without `jax.jit`. Slices of a vector and of rows from `map` have no such limit.
- **Changed:** with `runtime_checks = :nan` or `:checkify`, a module with a slice whose ends are
  data, or with a slice of a group's rows, has a check and so needs our JAX fork. Fixed
  ends of other rows are checked while JAX traces, which needs no fork.
- **Fixed:** such a slice with a start or an end that is computed, as in `a[j:k]` or `a[1:k-1]`,
  works under `jax.jit` where `j` and `k` are constants. Before, JAX stopped.

## 0.1.69

- On Julia 1.14, `jax_source` follows the stricter rule that Julia has there for `A[...] = B`: a `B` with
  two or more axes must have the extents of the slice in the same order, apart from last axes of
  extent 1. Julia 1.14 raises a `DimensionMismatch` for a 1 × 6 matrix stored into a 2 × 3 slice, and
  so does the module. Before, it filled the slice. On earlier versions nothing changes.
- On Julia 1.14, a part that runs in Python on the host reads the splat of a field in `f.(p.a...; k = v)`
  before it computes `v`, as Julia does from 1.14 on.

## 0.1.68

- **Fixed:** `jax_source` wrote the value of a global that is not `const` into the module, so the
  module kept the old result after the global changed. Such a global is now an input. For
  `scaled(x) = SCALE * x` with `SCALE = 2.0`, call `kernel(x, SCALE=2.0)`. A module with `data` takes it
  in `prepare_data`. Numbers, arrays and tuples of them can be inputs. Declare the global `const` to
  keep its value in the module.
- **Changed:** export stops and names a global that is not `const` if it holds a string, a symbol or a
  struct of numbers, if a derivative rule reads it, or if its value decides a type, a method or the
  length of an array. An integer can also be named in `static`, and `prepare_data` fixes lengths itself.
- **Changed:** a loop with `1:N` for a global `N` that is not `const` has no reverse-mode gradient in a
  module without `data`. Name `N` in `static` or declare it `const`.

## 0.1.67

- **Fixed:** a write `rows[k] = v` to rows that the kernel computes, such as
  `rows = map(v -> v .* y, x)`, raises `BoundsError` for an index outside them. Before, the
  module wrote another row or none. This also holds for `rows[ks] = vs`, `rows[k] .= v`,
  `rows[k] += v` and `rows[k:k+1] = vs`. Regenerate affected modules.
- **Fixed:** a write to a range whose length is data, as in `rows[1:k] = vs`, `x[1:k] .= 0` or
  `add!(view(x, 1:k), c)`, works under `jax.jit`, where it stopped for every `k`, and raises
  `BoundsError` for an end outside the array. Without `jit`, such an end could write other entries.
  Columns of a matrix, as in `a[:, 1:k] .= 0`, still have both faults.
- **Fixed:** fewer rows than places, as in `rows[1:2] = [v]`, raise `DimensionMismatch`. Before, the
  module repeated the row. A row of another length than the others in such a list stops with a message.
- **Fixed:** a slice `rows[a:b]` of such rows whose ends are data, as in `rows[1:k]`, works
  under `jax.jit`, where it stopped for every `k`, and raises `BoundsError` for an end outside
  the rows. Without `jit`, a negative end read other rows and an end too large was cut off.
  The module reads as many rows as are stored, also for a small `k`, and in a loop once per step.
  Slices of rows that a `plate` computes still have both faults.
- A helper can receive a slice `rows[a:b]` or a gather `rows[ks]` of such rows.
  Before, the export was refused.
- **Fixed:** a write to rows that a mask selects, as those of `x[x .> 0]`, failed while JAX
  traced it, and so did `rows[ks[ks .> 0]]`.
- **Changed:** with `runtime_checks = :nan` or `:checkify`, a module with such a write or slice
  now has a check, so it needs our JAX fork and refuses other JAX on import. It needs neither
  if it only writes `rows[1]`, `rows[end]` or each row in a loop over `eachindex(rows)`, or only
  has slices with fixed ends, as in `rows[2:end]`. `rows[1]` and `rows[end]` need the fork
  only for a table without rows.

## 0.1.66

- **Fixed, wrong values:** a plate argument with one entry repeats over the cells of the
  others, as in `z = plate(a, b) do x, y; x .+ y[1]; end` with one row in `a` and three in
  `b`. If the cells took their rows from the argument with one entry, `reduce(vcat, z)`
  had the entries of the first cell only, and its sum and gradient were wrong without an
  error. A later plate over `z` stopped with an error about sizes. Beside an argument with a
  row for every cell, it read the entries of the first cell in all of them, without an error.
  A plate with cells `vcat(x, y)` where one of the two repeats stopped too. The same faults
  are gone where such rows are selected with `z[k]`, or one selected row stands beside
  several entries. Modules whose plate arguments all have the same number of entries compute
  what they did. Export the others again.
- **Fixed, wrong values:** a sum over the entries of each row, as in
  `plate(a, p) do x, t; sum(plate(e -> e * t, x)); end`, now raises an error if `a` has two rows
  and `p` three entries, as Julia does. With padded rows, which are the default, the module
  gave a number for more entries than rows and `NaN` for fewer.
- **Fixed:** the derivative of `sqrt` at 0 is 0, as in native Julia, also in `sqrt.(x)`.
  It was infinite, so a scale such as `s * sqrt(1 - rho^2)` at `rho = 1` made the whole
  gradient `NaN`. The value does not change, and `sqrt(-0.0)` is still `-0.0`. The slope of
  `x^0.5` at 0 stays infinite, as in Julia. Export a module again to have this.
- **Fixed:** the second derivative of `besseli(n, x)` and `besselix(n, x)` was `NaN` near
  `x = 0` for some orders `n`. All derivatives in `x` now come from the recurrence of the
  function.

## 0.1.65

- **Fixed:** on Julia 1.10, loading a package such as NLopt or CategoricalArrays after an export discarded
  up to 11 compiled functions of `jax_source`, since 0.1.54. Julia compiled them again when they were next
  needed. It is none now. ReactiveKernels 0.2.513 repairs the same fault in the core. The generated
  modules are unchanged.

## 0.1.64

- **Fixed:** on Julia 1.12 and later, `jax_source` refused a plain function that hands a new array to a
  function that fills it, such as `solve(x, f) = solve!(zeros(size(x)), x, f)`. It prints there now, as on
  Julia 1.10. On every version the array can also come from a qualified name, as in `Base.zeros(n)`.

## 0.1.63

- `jax_source` prints a call that writes into an array whose size is written out, such as
  `a = zeros(3); add!(a, c)` or `add!(view(a, 1:2), c)`. Before, only `zeros(length(x))` and other
  arrays were accepted there. A write into an array that a `Vector{Vector{Float64}}` holds is still refused.
- `LinearAlgebra.checksquare`, `tr` of a plain matrix and `I.λ` translate. With ReactiveKernelsDerivatives
  0.1.17, slopes of `A + s * I`, of products of two vectors in a loop, and of `Symmetric(A) * x` print too.

## 0.1.62

- **Fixed:** in a module from `jax_source` with `data`, an input check (`input_check!`) was
  left out without a message when `prepare_data` alone read the input, so data of a wrong
  size gave a wrong number. `prepare_data` now runs it if it has all that the check reads,
  and otherwise each function that uses what was prepared from the input does. Regenerate
  affected modules. An export with `data` now stops if such a check has no JAX translation,
  as it does without `data`.
- **Fixed:** a kernel called in a `scan` step failed in the module with a `NameError` if part of
  its work was the same in every step.
- The checks of a kernel that another one calls are in the module, also in a plate or scan
  (ReactiveKernels 0.2.505, which this version requires).

## 0.1.61

- `jax_source` prints a call that writes into a view without a name, such as `add!(view(a, :, k), c)`,
  also in a loop. Before, only `v = view(a, :, k); add!(v, c)` was printed. The array `a` and its other
  views have the new entries afterwards, as in Julia.
- A plain function, one without `@traceable`, can hand a new array of numbers to a function that fills
  it: `solve(x, f) = solve!(zeros(size(x)), x, f)`. Before, this was refused.
- `checkbounds` translates for ranges of indices, as in `checkbounds(a, 1:n, 2:3)`. A plain function with a
  loop can have `(a, b) = f(x)` and `for (i, x) in enumerate(xs)`.

## 0.1.60

- **Fixed:** `rows[k]` and `rows[ks]` of rows that the kernel computes, such as
  `rows = map(v -> v .* y, x)`, raise `BoundsError` for an index outside them. Before,
  the module read another row or gave zero. Where a mask selects the rows, as those of
  `x[x .> 0]`, the selected ones count. Writes `rows[k] = v` and slices `rows[1:k]`
  still have no such check. Regenerate affected modules.
- **Fixed:** with `s = x[x .> 0]`, a read `s[i]` in a `map`, a broadcast, a comprehension or
  `sum(f, eachindex(s))` over `eachindex(s)` or `axes(s, 1)` raised `BoundsError` though
  every index exists. This also holds where the indices have a name or a function gets them.
- **Fixed:** with `plate_layout = :chains`, a read of such selected rows failed while JAX
  traced it where `x` is empty, also in a branch that is not taken.
- **Changed:** with `runtime_checks = :nan` or `:checkify`, a module whose only read is
  `rows[ks]` now has a check, so it needs our JAX fork and refuses other JAX on import. A
  module whose only reads of rows are `rows[i]` in a loop, a `map`, a broadcast or a
  comprehension over `eachindex(rows)` has none any more and imports there. With
  `ids = eachindex(rows)` this holds too, except for a loop `for i in ids` where a mask
  selects the rows. That loop, `rows[ids]`, a `map` over `collect(ids)`, and a `map` over
  `1:length(rows)` where a mask selects the rows keep a check that always holds, and with
  it the need for the fork.
- **Fixed:** with `runtime_checks = :nan` or `:checkify`, a loop `for i in ks` over prepared
  indices that reads `x[i]` failed while JAX traced it, also for valid indices.
- **Fixed:** with `runtime_checks = :nan` and `plate_layout = :chains`, the module's
  `bind_gradient` failed where a subject's scan checks an index in its step.
- **Changed:** in such a module plain `jax.grad` of the density still fails, now with an
  error that names `checked_value_and_grad`. That and `bind_gradient` work.
- **Changed:** with `plate_layout = :chains`, a subject's scan that reads `rows[k]` of
  computed rows in its step now has such a check, unless the prepared indices prove that
  every row exists. With default checks its gradient then needs our JAX fork, which
  `jax_requirements` names. With `:nan` the entry above applies.

## 0.1.59

- **Fixed:** a matrix that a loop only adds to or copies into, as in `A[rows[k], 2] += v[k]`,
  `P[i, j] = Q[i, j]` or `P[i, i] = 1.0`, keeps its Julia type too. Before, a helper with a separate
  method for transposed vectors was refused for it after the loop.

## 0.1.58

- `jax_source` records when a subject checkpoint contains a scan with a
  runtime check in its step. With default checks, `jax_requirements` then
  selects a JAX that can compute the gradient. The module still imports on
  released JAX. Requires ReactiveKernels 0.2.496.

## 0.1.57

- **Fixed:** `jax_source` now knows the Julia type of an array that a function returns, wherever
  Julia can infer it, and keeps it when the array is written to: `P[i, j] = x`, `P .= x`, a helper
  that writes its argument, a branch, a loop. Before, a helper with a separate method for
  transposed vectors was refused for `fill(x, 2, 2)`, for a matrix after `P[1, 1] = x`, and for
  the result of a function that is selected by a function argument. A separate method for
  `transpose(A)` or `A'` is found in the same way.
  Export still stops where the type decides the method and is not known, for example if one
  arm of a branch leaves a matrix and the other a transposed vector. It also stops where JAX holds
  an array of another type than Julia, such as a `Matrix` for a view, and the two select
  different methods.

## 0.1.56

- **Fixed:** since 0.1.41 a `:nan` or `:checkify` module with `first(x)`,
  `last(x)` or the first or last row the kernel computes, such as `rows[1]`,
  refused every JAX release on import. A module that has no other check imports
  again and runs there for arrays with entries.
- **Changed:** such a module raises the `ImportError` that names our JAX fork
  when JAX traces one of these reads of an empty array, also in a branch that is
  not taken. `jax_has_checks` stays `true` and `jax_requirements` still names
  the fork, which the empty case needs.
- **Unchanged:** every other module that has a check still refuses on import. So
  do a checked custom derivative rule, also with only `first(x)` in it, a
  procedure, `rows[1]` in a branch of the kernel itself, and `rows[1]` of the rows
  of `x[x .> 0]`, which may be none.
- **Changed:** in a module with `first(x) + maximum(y)`, an empty `y` raises this
  `ImportError` on a JAX release. 0.1.40 raised the message about the empty maximum.

## 0.1.55

- **Fixed:** on Julia 1.10, loading a package that defines `similar` for its own element type, as
  CategoricalArrays does, discarded compiled code of `jax_source` again, and Julia compiled it again
  when it was next needed. After three small exports it was 957 functions. It is none now. The
  generated modules are unchanged.

## 0.1.54

- `jax_source` prints functions that add to entries of a new array, also nested and in a branch, as in
  `add!(add!(zero(q), a, 1), b, 2)` with `add!(out, v, i) = (out[i] += v; out)`. Before, the module
  was refused with "writes its argument `out` in place". Most gradients of `gradient_kernel` need it.
- A plain Julia function with `for` loops needs no `@traceable` any more. One with `while`, or with
  `break` or `return` in a loop, still does. Functions of Julia's own library are refused as before.
  Where such a loop does not translate, the error names the function and what stopped it. `@traceable`
  can still help there: it translates the function as you wrote it.
- A loop whose steps only add to one entry, `out[index[k]] += x[k]`, adds all terms in one operation on
  a GPU. For 10,000 terms this took 0.04 ms, the loop 84 ms. On a CPU the module keeps the loop,
  which is as fast there or faster. The sum of the terms can differ in the last digits on a GPU.
  Where every step has an entry of its own, as in `out[k] += x[k]`, it is one operation on a CPU too.
- **Fixed:** a kernel made by `gradient_kernel` from one with a plate over grouped rows was refused with
  "`whole_...` is not defined".
- **Fixed:** since 0.1.47 the export compiled one method anew for every further function that is
  called with an array.
- **Fixed:** a tuple with an entry that always throws, as in `ok ? (x, 1.0) : (throw(e), 1.0)`, stopped the
  export with "Tuple field type cannot be Union{}".

## 0.1.53

- **Fixed:** under `jax.jit`, the gradient of some modules failed with `UnexpectedTracerError`. They
  call a function that has a derivative rule of its own and runs a runtime check, in a branch that a
  parameter decides or, for a function of an array, in the cells of a plate. Censored and truncated
  distributions are such cases. The gradient without `jit` was right. Export these modules again.
- **Fixed:** where such a function and another statement both fail a check, the module reports the one
  that Julia reaches first.

## 0.1.52

- **Fixed:** `jax_source` used the value of another variable where Julia throws `UndefVarError`. After
  `let a`, `local a`, or above an assignment `a = ...` in the same function, `let`, loop or
  comprehension, `a` has no value yet. The module read an outer `a` or a global `a` there. Export
  now stops with "`a` may be read before it is assigned".
- **Changed:** a local without a value counts as unassigned after a loop that may take no step, such as
  `for i in eachindex(x)` or any `while`, also where Julia would have assigned it. Before, that
  exported only if an outer variable had the same name and type. Give the local a value before the loop.
- **Fixed:** `local b; let; b = x; end; b` and `let a; for i in 1:3; a = x[i]; end; a; end` export. A
  loop over a range with literal ends assigns its locals.

## 0.1.51

- **Fixed:** a `@plate for` loop that reads two arrays at its index, as in `y[i] * q[group[i]]`, failed
  without observations. The result is 0, as in Julia. `first(r)` and `last(r)` of a range without
  entries now give Julia's indices, as in `last(1:0) == 0`.

## 0.1.50

- **Fixed:** a tuple or named tuple that holds a type could select the wrong method. The type of
  `(Float64, x)` is `Tuple{DataType,Float64}` in Julia, and the module used the method for
  `Tuple{Type{Float64},Any}`. The same held for `p isa Tuple{Type{Float64},Any}`. Regenerate
  modules of programs that put a type into a tuple.
- **Fixed:** `p[1]`, `first(p)`, `last(p)`, `length(p)`, `p...` and `p[1](x)` of a tuple `p` that
  holds a type or a function export. So do `fieldtype(typeof(p), 1) === DataType` and
  `typeof(Float64) === DataType`.

## 0.1.49

- **Fixed:** in a plain Julia function, `jax_source` can now pass a numeric
  literal such as `[a b; c d]` to a helper with a separate method for
  transposed vectors. Concatenation and arithmetic also keep the concrete
  array type when Julia can infer it from the possible argument types.
  Export still stops if a matrix and a transposed vector could select
  different methods.

## 0.1.48

- **Fixed:** When Julia could not infer that a helper `g` returned a number,
  `jax_source` could lose the stable form of `x ./ exp(g(s))`, its sum,
  `log.(exp(g(s)))`, `log.(exp(g(s)) .+ exp.(y))` and `log1p.(exp(g(s)))`.
  Regenerate affected modules. When translating `g` identifies a scalar,
  a `Float64` numerator of `1e-300` at `g(s) = -800` now gives about
  `2.726e47` in the quotient.
  For a matrix, `exp` still computes the matrix exponential before broadcasting.

## 0.1.47

- **Fixed:** an array inside of a tuple, a named tuple or a record could select the wrong method.
  Where one method takes a `Vector` and another one any array, the module used the first also for
  a view. `jax_source` now stops with "which method of `f` a value selects depends on its Julia
  type", as it does for an array on its own. Declare the input as `Vector{Float64}`, or as a tuple
  or record type that names it, such as `Tuple{Vector{Float64},Float64}`.
- **Fixed:** the same held for the type of such an array: `typeof(v)`, `eltype(rows)` and the `V` of
  `f(v::V) where V` counted as `Vector{Float64}` also for a view, in the choice of a method, in
  `V <: Vector` and in `x isa V`. `jax_source` now stops where the answer depends on it. A type that
  is written in the program, such as `f(Vector{Float64}, x)`, is exact.
- **Fixed:** an input that is declared as `Vector{Float64}` or `Vector{Int}` and prepared by
  `prepare_data` can select a method for `Vector`. The export was refused.

## 0.1.46

- **Fixed:** in 0.1.45 every call of `jax_driver` failed with
  `MethodError: no method matching ReactiveKernelsJAX.ProceduresJAX.Printer`.

## 0.1.45

- **Fixed:** a branch that is not taken may read an empty array with a list of
  indices, `x[ids]`, or take its `maximum`, `minimum`, `argmax`, `argmin`,
  `findmax` or `findmin`, in the kernel or in your own `jax.lax.cond` around a
  module function. JAX stopped there while tracing, for example with
  `zero-size array to reduction operation max which has no identity`. If the
  code does run, the module raises as Julia does: `BoundsError` for the
  indices, and the error of an empty reduction for the others. One case still
  stops: with `runtime_checks = :nan` or `:checkify`, such an extremum in a
  module without any other check. A check would make that module need our JAX
  fork. With `:raise` and `:debug_check` it has one now, and `jax_has_checks`
  says so. A method that selects between truth values of such kernels branches
  where an array has no entries. Nonempty arrays give the same JAX program as
  before. Re-export affected modules with `jax_source`.

## 0.1.44

- `jax_source` translates a plate cell that is nothing but a call of a sibling method or of
  `inv`, as `sum(plate(y) do yi; scaled(yi) end)` in a method of a kernel object. ReactiveKernels
  0.2.477 accepts such methods.

## 0.1.43

- On Julia 1.14, `jax_source` now evaluates `Float64 isa DataType` as
  `true`, as Julia does. Export used to stop at the test because the
  bound `Type{Float64}` alone no longer implies `DataType`.
- On older Julia versions, `type_value` now keeps the original type object
  when two equal types give different answers to `isa`.

## 0.1.42

- **Fixed:** `cld`, and `div` and `rem` with `RoundUp` or `RoundNearest`, could give another whole
  number than Julia for floats: `cld(3, 0.3)` was 10 instead of 11. Export modules that use them
  again. With an infinite divisor, `mod`, `fld` and these functions now give what the Julia version
  that exports gives, such as `cld(1.0, Inf) == 0` from Julia 1.13 on.
- **Fixed:** the module of an input declared `AbstractVector{<:AbstractVector{Float64}}`, or with
  another bound that is an array type, rejected valid calls unless only `prepare_data` read the
  input. Export it again. Where the input reaches the compiled function, a bound that leaves the
  number of dimensions open, such as `<:AbstractArray{Float64}`, is refused at export.

## 0.1.41

- **Fixed:** you can put a module function in an arm of your own
  `jax.lax.cond` when an array it reads is empty. A read such as `x[1]`,
  `x[length(y)]`, `first(x)` or `X[1, :]`, or a write `x[1] = v`, stopped the
  whole program with `IndexError: index is out of bounds for axis 0 with
  size 0` while JAX traced it, also where the arm is not taken. If the
  function does run, the access now raises Julia's `BoundsError` like any
  failed runtime check. `first` and `last` in an `if` inside the kernel are
  fixed too. Re-export affected modules with `jax_source`.
- Nonempty arrays give the same JAX program as before in a module that already
  had a check. A module that has none but that of `first(x)` or `last(x)` of a
  vector, or of a row it computes, such as `rows[1]` after `rows = map(f, x)`,
  had no check in 0.1.40. Now `jax_has_checks` is `true` for it, with
  `runtime_checks = :nan` or `:checkify` it needs our JAX fork and runs through
  `checkify`, and a method branches on its truth values with `jax.lax.cond`.

## 0.1.40

- `jax_source` maps the independent steps of a loop with `jax.vmap` again when
  another method of a function that a step calls writes its argument. With
  `total(f, x) = sum(f, x)` and `total(::Mark, x, y) = (x[1] += y; y)`, a step
  that calls `total(v -> a * v, x)` was taken to write `x`, and the steps ran
  one after another. Values and gradients were right. Re-export a module to
  get the faster loop. A method no longer counts if it takes another number of
  arguments, or no function where the call passes `v -> ...`.
- A loop can call a helper that writes its argument with a `do` block, as in
  `scale_first!(w) do v ... end`. Export used to refuse this loop.

## 0.1.39

- Re-export JAX modules using `plate_layout = :chains` to reduce memory
  for gradients of sums over packed rows. Reverse mode rebuilds the gather
  indices for each row. The sums still use the longest row's width.

## 0.1.38

- Fixed a regression in 0.1.25: `jax_source` could refuse a call or an `isa`
  test on an array of arrays when only one answer was possible. For an array
  of arrays of vectors, a method for `AbstractArray{<:AbstractArray{<:Number}}`
  counted as a second candidate. A call that passes the array itself is still
  refused if its methods differ between a view and a `Vector`. An array inside
  a tuple is not checked: for a view, the module can silently use the method
  for a `Vector`.
- `jax_source` translates `round(x, mode)` of a `Float64` or `Float32` for
  `RoundToZero`, `RoundDown`, `RoundUp` and `RoundNearest`. On Julia 1.13,
  this is needed to export `div`, `fld` and `cld` computed in `Float32`, such
  as `div(7.5f0, 2)`.

## 0.1.37

- **Fixed:** on Julia 1.10, loading a package that defines `similar` for its own element type, as
  CategoricalArrays does, or `isequal` with a `Symbol`, as NLopt does, no longer discards the compiled
  code of `jax_source`. With ReactiveKernels 0.2.468 this also holds for the code that `jax_source` uses
  from there. The generated modules are unchanged.

## 0.1.36

- **Fixed:** With default runtime checks, a scalar gradient after a batched
  gradient could raise `UnexpectedTracerError` when a branch computed a matrix
  exponential. Regenerate affected Python modules with `jax_source`.

## 0.1.35

- Re-export JAX modules that call `rk_ode_rk45_tol` inside a branch.
  Floating-point inputs used only by the branch condition could dilute the
  sensitivity error estimate and change the step count and saved states.
  RK45 now excludes arguments and captures unused by the right-hand side.

## 0.1.34

- **Fixed** `jax_source` now translates `signed`, `unsigned`, `widemul` and mixed integer
  `fld` and `cld` on the device and in `prepare_data`. Earlier versions could raise an
  internal `MethodError` or name an unrelated Base function. When Julia's `widemul`
  result needs 128 bits, the export error names the call and both operand types.

## 0.1.33

- `jax_source` now translates `count(mask)` for Boolean arrays, including a
  computed mask such as `kept .> x`. An empty row contributes zero.
- `map(f, v, w)` now stops at the shorter vector when the lengths are fixed
  by the data. Previously JAX could report a size mismatch. If either vector
  is empty, the result is empty.

## 0.1.32

- **Fixed:** When a mask selects no rows of `m`, a NaN in the first row
  could make the gradient of `sum(m[mask, :] * [x, 1.0])` NaN. The product
  now contributes zero to the gradient. Empty broadcasts skip the element
  function even with several operands or a matrix with a zero dimension.
- A scan over ragged rows can start a floating-point state at an integer
  or a `Float32` literal. With `plate_layout = :chains`, `diff(h)`,
  `argmax(h)`, `argmin(h)` and slices such as `h[2:end]` now work on its
  history. An untaken `minimum` no longer fails when every row is empty.
- With `plate_layout = :chains`, `length(sqrt.(y .* x))` checks the domain
  even though it only uses the length. Gradients of checked broadcasts work
  with `runtime_checks = :nan` and `:checkify`. Computed rows can cross
  branches and loops, supply array assignments and broadcast as adjoints.
  Summing the adjoint of an empty row raises as in Julia.
- `vcat(4.0, y)` promotes a `Float32` row to `Float64` in a 64-bit module.
  Packed products of a `Float64` scalar and a `Float32` row also keep double
  precision. Regenerate the module and its prepared data to use these fixes.

## 0.1.31

- `jax_source` now recognizes the `Array` returned by `zeros` and `ones`
  when the dimensions come from data. This lets `prepare_data` select the
  vector method of `plan_czt` even when the vector length varies.

## 0.1.30

- **Fixed:** `jax_source` could silently pass the wrong value when a keyword reassigned
  a name that the same call read. In `f(k; by = (k = 2.0 * k; k))`, Julia passes the
  doubled value. In `f(2k; by = (k = 2.0 * k; k))`, it computes `2k` before the assignment.
  The module now follows Julia's order. Requires ReactiveKernels 0.2.460.
- **Fixed:** A reduction could use the wrong vector when `init` reassigned a name.
  With `v = [1, 2]`, `sum(init = (v = [2, 3]; 1), (a for a in v))` gives 6.
  Starting from the same `v`, `sum((a for a in v); init = (v = [2, 3]; 1))` gives 4.
  The generated module and `prepare_data` evaluate the iterator once and read
  the names captured by the filter and body after both arguments are ready.
- With the default runtime checks, a failed read in a map over a filtered
  vector is reported before a later error. When the filter selects nothing
  the read is skipped. The empty branch preserves the result's sharding.
- **Fixed:** `prepare_data` computes two kinds of helpers again that it has refused since 0.1.6: one that grows a
  vector, gives it a second name and grows it again (`w = v; push!(v, 7.0); length(w)`), and one that
  sorts or writes `collect(zip(a, b))`, which is a new vector.
- **Fixed, wrong value since 0.1.13:** where a branch replaces a number by `pi` or `ℯ` and the result
  meets a `Float32` number, as in `c = 2.0; if x[1] > 0; c = pi; end; c * x[1]`, the module computed in
  `Float64`, and Julia in `Float32`. `jax_source` refuses this again and names the way out,
  `c = Float32(pi)`. No value of a kernel with `Float64` inputs alone was wrong. There, only
  `fill(c, n)` of such a number is refused again: in Julia it is an array of the constant itself.
- `jax_source` now uses dense storage by default for `AbstractVector{Float64}` and
  `AbstractMatrix{Float64}` inputs. These declarations still allow views in Julia. Export
  refuses a type test or method choice that depends on the distinction. An open element
  type or rank still needs a concrete type in `types`.
- **Fixed:** a store `A[...] = x` of another length than the entries it writes gave wrong numbers in
  a `jax_source` module. With one number in `x`, `A[:, 2] = x` filled the whole column, and a matrix
  with one row or one column was repeated too, also in `prepare_data`. The module now raises a
  `DimensionMismatch`, as Julia throws one. Rows of ragged data count by their own lengths.
  `A[:, 2] = 1.0`, for which Julia throws an `ArgumentError`, is refused; `A[:, 2] .= 1.0` works.
- `jax_source` modules take the stores Julia takes: a vector into several columns (`A[:, 1:2] = x`),
  a matrix into a row, a column or a vector, and `A[mask] = x`. JAX stopped with an error about shapes.
- **Fixed:** a `jax_source` module gave a `NaN` gradient, without an error, or stopped, where a
  function is applied to a vector with no entries and has no value or slope at the number that
  fills its storage. This affected `map(p -> sqrt(x * p), y)` and `[x * log(p) for p in y]` where a
  row `y` of ragged data is empty or a mask selects nothing; `x * v[mask]` where the first entry
  of `v` is `NaN` or infinite; and, with `plate_layout = :chains`, `f.(v[mask])` and
  `x .* v[mask]`, also without `jax.jit` and under `jax.vmap`. The function now counts for no entry,
  as in Julia. `sum([w[1] * a for a in v[mask]])` no longer stops where `w` is empty too.
- **Fixed:** with `plate_layout = :chains`, a `jax_source` module stopped where a cell hands a
  row of ragged data to a function that reads all of it. These work now: `sum(p -> sqrt(x * p), y)`,
  `prod(f, y)`, `maximum(f, y)`, `count(f, y)`, `g.(y)` with a local function `g`, a dotted call with
  a `Ref` beside the row, `cumsum(y)`, `dot(y, z)`, `y' * z`, `y * z'`, `norm(y)`, `zero(y)`,
  `sum(y; dims = 1)`, `y[1:2]`, `view(y, 1:2)` and `c ? y : z`. Beside a whole vector, as in
  `g.(y, w)`, a row of one entry is repeated and other lengths raise an error, as in Julia.
- **Fixed:** a `jax_source` module gave a `NaN` gradient, or stopped, where a function reads
  `cumsum(y)` of a ragged row and has no value or slope at the sum that would follow if the row's last
  entry came again, as `sqrt.(x .* cumsum(y))` with `y = [3.0, -2.0]` beside a longer row; and
  where it reads `vcat(x, y)` with an empty row `y`, as `x ./ vcat(x, y)`.
- **Fixed:** a `jax_source` module gave a `NaN` gradient, or stopped with a false `DomainError`,
  where a function reads what a `scan` over a ragged row gives back, as in
  `h = scan(y; init = x) do s, p; s = 0.5s + abs(p) * x; (s, s); end; sum(x ./ h)`, and the row is
  shorter than another. With `include_init = true` and with `history` too.
- **Fixed:** with `plate_layout = :chains`, a `jax_source` module stopped with a false `DomainError`
  where a function uses a row of ragged data and a number of that row, as in
  `sum(map(p -> log(p - least), y))` with another `least` for each row `y`. It also read entries
  of the next row, which can be smaller than this row's `least`.
- **Fixed:** with `plate_layout = :chains`, a `jax_source` module stopped where a `scan` with
  `history` runs over a row of ragged data.
- With `plate_layout = :chains`, `jax_source` translates a dotted call that checks its argument
  (`sqrt.(x .* y)`) in a branch that depends on data. It was refused.
- **Fixed:** a `jax_source` module can run under `jax.vmap` where the cell of a plate selects by the
  parameters, as in `y[x .* y .> 1.0]`. JAX stopped with `Cannot lower jaxpr with verifier errors`.
- **Fixed:** `sum(f, x)` and `prod(f, x)` over no entries raise an error in a `jax_source` module
  where they do in Julia, as `sum(f(a) for a in x)` already did. The module gave 0 or 1. For a sum
  that may have no entries, write `sum(f, x; init = 0.0)`. `sum(abs2, x)` is 0 in Julia and stays so.
- **Fixed:** `jax_source` refuses `maximum`, `minimum`, `prod`, `dot`, `cumsum` and the transpose of a
  vector of rows (`Vector{Vector{Float64}}`). Julia compares or multiplies whole rows there. Most
  modules gave a wrong value from the numbers of all rows: `maximum(rows)` was the largest number.

## 0.1.29

- `jax_source` now emits `convert(Float32, flag ? x64 : x32)` for a choice
  between `Float64` and `Float32`, including a choice returned by a helper.
  The result has type `Float32` on either branch.

## 0.1.28

- **Fixed:** `jax_source` can prepare a comprehension in an `if` branch
  that introduces a local. It could stop with `Union{} does not have elements`
  or mistake a temporary inside the comprehension for a write to an outer
  variable. Requires ReactiveKernels 0.2.456.

## 0.1.27

- With the default `runtime_checks = :raise`, a compiled function and its
  gradient report the first failed check across a map. Previously, a bounds
  error inside a comprehension could hide an earlier domain error under
  `jax.jit`. Re-export affected modules with `jax_source`.

## 0.1.26

- Fixed a regression in 0.1.25 that could prevent export of a call on an
  unannotated array input. For example, `types = (v = Vector{Float64},)` now
  selects the vector method for `v` on device and in `prepare_data`.
  An explicit `AbstractVector` declaration still permits a view. Inferring
  dense storage alone cannot determine the Julia method.

## 0.1.25

- **Fixed wrong values in generated modules and `prepare_data`.** After
  `x = c > 0 ? 1 : 2.0`, `typeof(x) <: Integer` now follows the branch that
  chose `x`. An integer `ifelse` keeps that choice too, and loop variables
  over `Int32(1):Int32(3)` have type `Int32`. Previously, tests and method
  calls could silently use the promoted type, even on the first step of a
  loop. Re-export affected modules and prepare the data again.
- `jax_source` checks which Julia methods the possible types select. If
  different user methods apply, or a type test cannot be decided, export
  names the call or test in a `JAXEmissionError`. For example, a view
  satisfies `isa AbstractVector` when its rank is one, but dense storage
  alone cannot answer `isa Vector`.
- A device branch can choose between vector literals of different lengths.
  If a branch changes the element type of a carried array, export reports
  the incompatible types. Both cases used to fail when JAX traced the branch.

## 0.1.24

- **Fixed, wrong values and gradients:** When Julia selected a more specific
  method without `@traceable`, `jax_source` could use the body of a broader
  `@traceable` method. This affected calls without explicit keywords, including
  calls that use keyword defaults. Re-export affected modules and run
  `prepare_data` again.

## 0.1.23

- `jax_source` translates `rk_try_largest_eigenvalue` from ReactiveKernels
  0.2.452 using JAX's LOBPCG solver. The Julia product acts on each column
  of a small block of vectors. Each chain gets its own estimate and flag.

## 0.1.22

- `jax_source` takes a dotted chain of comparisons, as in `sum(w .* (0.0 .< w .< b))`,
  also with plain comparisons in it (`0.0 < b .< w`). It stopped with "`.<` is not
  defined in module `Main`". Needs ReactiveKernels 0.2.451.

## 0.1.21

- **Fixed:** `jax_source` translates `div`, `fld` and `cld` of a float and an
  integer, such as `div(7.0, 2)`, and `typeof(x) === typeof(y)`. It wrote
  `if (<type> is <type>):`, and Python could not load the module.
  A comparison that depends on the data, such as `typeof(x) === Float64`
  after `x = c > 0 ? 1 : 2.0`, is refused by name. So is one in or after a
  loop whose steps change the type of `x`, and one of two array types with the
  same element type and number of dimensions, such as
  `typeof(x) === Vector{Float64}`: `x` can be a view or a range in Julia.
- In a program that compares types, `jax_source` also refuses a call for which
  such an `x` selects one of several methods that a user or a package defines,
  an array whose element type depends on the data, a scan whose steps change the
  type of its carry, and a range whose entries are not `Int`s, such as
  `Int32(1):Int32(3)`. When checking a call would require enumerating more
  than 64 combinations of argument types, export stops with a diagnostic.
- `jax_source` refuses a program in which a type or a function would reach the
  module's text as such a placeholder. The message quotes the line.

## 0.1.20

- **Fixed, wrong values:** an `end` in a `getindex` or `view` call that stands in
  another array's brackets, as in `w[getindex(q, end - 1)]`, was taken as the last
  index of `q`. In Julia it is that of `w`. The module returned another entry or
  raised a bounds error. `w[q[end - 1]]` was right. The same holds for a tuple `w`,
  for which `w[end - 1]` was refused. Export such modules again.
- `jax_source` exports a plate cell that finds the entries it reads of another
  plate's array with a function of the module, as `values[coord(a, r, j)]`. It
  refused with "no JAX row translation for pointwise". The module computes the
  whole array, as it does where `coord` is passed in `bindings`, so entries that
  the cell does not read count too: one that throws, such as the `log` of a negative
  number, makes the module raise, and one with an infinite slope, such as the `sqrt`
  of 0, makes the gradient `NaN` there. The native cell computes only the entries it
  reads. Requires ReactiveKernels 0.2.445.

## 0.1.19

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- `jax_source` translates `maximum` and `minimum` with `init` over an array or
  a tuple, `maximum(abs, v; init = 0.0)`, as it did over a generator. No
  entries give `init`, also in a row of a ragged input, and the result has the
  type Julia gives `init` and the entries together. Earlier versions stopped
  with "keyword arguments init to `maximum` have no JAX translation".
- **Fixed:** re-export modules that take `maximum` or `minimum` of signed integers
  over a generator with an unsigned `init`. `maximum(n for n in [-1, 4]; init = UInt64(1))`
  was 18446744073709551615 without an error. The module now throws an
  `InexactError`, as Julia does, also for a negative `init` beside unsigned entries.

## 0.1.18

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- A Julia process that calls `jax_source` for many kernels now compiles the
  printer once. Before, every further kernel compiled much of it again, which
  took 0.6 to 0.8 s for a kernel of one operation and now takes a few hundredths
  of a second. The first call still compiles the printer. The modules it
  writes are unchanged.

## 0.1.17

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Re-export modules that broadcast over a tuple. `f.((a, b), c)` now calls
  `f` for each field and gives a tuple, as Julia does. Earlier versions could
  call `f` once with the whole tuple: `sum((v -> c).((1.0, 2.0))) + d` gave
  9.0 for `c = 7.0` and `d = 2.0`, where Julia gives 16.0. Others stopped, some
  with an error about `Union{}`.
- Beside an array, a tuple of numbers of one type or of arrays is the vector of
  its fields, also in `y .= (a, b)` and `y .+= (a, b)`.
- `all` and `any` accept a tuple of `Bool`s, as in `all((a, b) .> 0)`.
- `JAXEmissionError` names the broadcasts over tuples that have no translation:
  tuples of different lengths and named tuples, which Julia refuses too, and,
  beside an array, an empty tuple or fields of several types.

## 0.1.16

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- On Julia 1.12 and later, `jax_source` again copies a whole block or row into
  an array that a one-line helper makes, such as
  `new_matrix(x, m, n) = fill(x, m, n)`. It wrote the entries one by one there.
  It also sees again that a helper passes a value on unchanged, so a loop that
  selects on the sign of its data keeps its groups. On every Julia version
  this now includes helpers marked `@inline` and helpers that call `Base.fill`.
  Values are unchanged.
- On the prereleases of Julia 1.14, `jax_source` accepts an element type, as in
  `zeros(Int, n)`. It used to stop with a `JAXEmissionError`.

## 0.1.15

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- **Fixed, wrong value, without an error:** `jax_source` of a `plate_cell` or
  `plate_partition` that reads one row of a dotted call over array cells, such
  as `loc = norm2.(cells)`, applied the call to each number of that row's cell
  instead of to the cell. A cell that adds up `loc[i]` then got another number,
  and one that uses it as a number raised `JAXEmissionError`. Generate such
  modules again. Needs ReactiveKernels 0.2.434.

## 0.1.14

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- **Fixed:** re-export modules that compute with an integer input narrower than
  `Int64`, or with a `UInt64`. Beside a literal, a size or an integer of another
  type, such an input now has the value and the type that Julia gives. `1 - n` of
  the `UInt8` 200 was 57 instead of -199, and `n + 1` and `2 * n` of an `Int32`
  wrapped, all without an error. The fix covers arithmetic, bit operations,
  comparisons, `min`, `max`, `ifelse`, `div`, `rem`, `mod` and powers, also over
  arrays, dot and matrix products, `sum(x; init)`, `n in (3, 300)`, the arms of a
  branch, and vectors and matrices joined of such integers (`[n, 300]`,
  `vcat(x, 300)`). Where Julia throws an `InexactError`, as `vcat` of a `UInt8` and
  a negative `Int8` does, so does the module.
- **Fixed:** `cumsum` of a vector of integers narrower than 64 bits adds them as
  `Int` or `UInt`, as in Julia, where it wrapped.
- **Fixed:** `n / 2`, `log(n)` and `sqrt(n)` of an integer input of 32 bits or
  fewer are computed in `Float64`, as in Julia. JAX computed them in `Float32`.
- **Fixed:** an index of 8 or 16 bits into an array longer than its type can count
  no longer fails its bounds check, and `for i in 1:n` runs all its rounds where
  `n` is the largest value of its type. `for i in n:-1:1` accepts an unsigned `n`
  of 32 bits or fewer.

## 0.1.13

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Regenerate JAX modules that test the type of a branch result with `isa`.
  For `x = c > 0 ? 1 : 2.0`, `x isa Float64` used to be true even when
  Julia chose the integer. The test now follows the selected arm. If the
  possible types disagree and the choice is unavailable, `jax_source`
  reports the undecidable `isa` instead of guessing.

## 0.1.12

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- `jax_source` translates a dotted call with keywords, `f.(x; k = v)`. As in
  Julia, only `x` broadcasts, and `v` is computed once and goes whole to every
  call, also when it is an array. Earlier versions stopped with
  "the construct `parameters` has no JAX translation yet". A splat beside a
  keyword in a dotted call raises `JAXEmissionError`.
  Needs ReactiveKernels 0.2.426.

## 0.1.11

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- On Julia 1.13, `jax_source` again translates positional calls such as
  `p = Base.Fix1(f, x)` followed by `p(y)`, and likewise for `Base.Fix2`.
  It could stop at an empty keyword collection even when no keywords
  were supplied.

## 0.1.10

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Re-export modules that broadcast a function with an inner reduction.
  For empty `x`, `(v -> sum(w * v for w in x)).(x)` now returns an empty
  vector, as in Julia. Previously JAX raised while tracing the inner sum.
  A nonempty broadcast still runs the function, and `sum(f, x)` with
  this function still needs an entry or an initial value.

## 0.1.9

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Extensions can use `ReactiveKernelsJAX.host_call(ctx, f, args)` to run a
  Julia helper on values known while JAX traces, such as array dimensions.
  Calling a host helper from device code no longer assumes the caller has
  a host frame. This fixes export of correlation factors in ReactiveKernelsPPL.

## 0.1.8

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- `jax_source` now accepts a helper that writes into `z = x[at]` after
  another helper passed `x` to a callback. For a numeric vector `x` and
  a vector or range of indices `at`, the selection already makes a copy.
  A write into a shared row still reaches the original array.

## 0.1.7

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- `jax_source` translates generators and comprehensions in a function built with
  `compile_helper`, such as `sum(2v for v in x)` and `[v * s for v in x]`. It refused
  them all. As in an `@kernel`, a filtered comprehension such as `[v for v in x if v > 0]`
  is still refused: its length depends on the values. Requires ReactiveKernels 0.2.402.
- **Fixed:** in an exported module, `map(f, x)` over an empty vector gives an empty
  vector, as in Julia and in a comprehension. It raised an error where `f` reduces
  another empty vector, as in `sum(map(v -> sum(w * v for w in x), x))`.

## 0.1.6

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- **Fixed, wrong results and overwritten inputs.** Re-export modules that
  write through a slice in a loop, pass a list such as `[y, z]` to a helper
  that writes its rows, or write through an array returned by a callback.
  In `prepare_data` a slice taken on one pass stays a copy when the next
  pass writes it. A saved `zip` sees later changes to its arrays.
- `prepare_data` converts numeric rows on insertion into a typed list.
  On the device, replacing a row with a fixed slice of a different width
  updates its length. Dotted pipes such as `x .|> abs .|> sqrt` apply both
  functions. More operations with integers and `pi` keep Julia's `Float32`
  precision.
- Export raises `JAXEmissionError` when it cannot preserve a write, including
  some writes through a tuple, a view under unary `+`, or a callback inside
  a broadcast. Use the view directly to share storage or `copy` to separate
  it. A loop can make the order of writes explicit.
- Export reuses the analysis of writes in nested loops and callbacks.

## 0.1.5

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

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

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- `jax_source` translates a helper that writes an array it is given and returns the
  whole array, also where it returns early or passes on what another helper returned:
  after `v = fill!(out, x)` a later write through `v` or `out` is read through both. It
  was refused, because the names might share an array. A helper that returns its
  argument on one path and another array on the other is still refused.

## 0.1.3

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Re-export modules to pick up fixes for shared arrays in `prepare_data`.
  The printer now preserves more writes and rejects some programs where
  another name would still see an old value or length. Copying numeric
  tuples into a new vector still allows the copy to be sorted.
  See the [ReactiveKernels release notes](../ReactiveKernels/CHANGELOG.md) for examples.

## 0.1.2

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- The JAX printer, including `ProceduresJAX` and the translations for
  AbstractFFTs, FourierTools, SpecialFunctions and Statistics, lives here.
  Load this package before calling `jax_source` or `jax_driver` with
  ReactiveKernels 0.2.395 or later. The translation interface is unchanged.

## 0.1.1

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- Exports `jax_driver`, `jax_has_checks` and `jax_requirements`. Needs ReactiveKernels
  0.2.308.

## 0.1.0

**Broken, do not use. Use 0.1.20.** Re-export modules with `end` inside a
`getindex` or `view` call in another array’s brackets. See [0.1.20](#0120).

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
