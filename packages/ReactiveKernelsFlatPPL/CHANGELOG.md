# Changelog

## 0.1.34

- `flatppl_source` translates a kernel with a `sum(... ; init=0.0)` inside a
  `let` or in one arm of a branch on Julia 1.14 too. It refused such a kernel
  there with "a for loop" or "non-real arithmetic".

## 0.1.33

- `flatppl_source` runs an input check (`input_check!`) of an array that the kernel computes,
  such as one it gives to a kernel that it calls. A wrong size stops the export.

## 0.1.32

- A helper that fills a vector can sum over a range of its own for each
  entry, as in `for t in first[i]:last[i]`. Both ends must be bound integer
  vectors or shared numbers. The ranges can overlap, repeat or be empty.
- An inner loop of such a helper can hold another loop with its own sum,
  and an `if` without an `else` can guard an update.
- FlatPPL Rust now compiles the per-cell scans over `2:counts[i]` from 0.1.28
  for up to 65535 steps in total. Above 4095 it used to refuse the text.

## 0.1.31

- FlatPPL translates `LogExpFunctions.xlogy` in a conditional, including
  the endpoint terms of a beta log density. At `xlogy(0.0, 0.0)` the
  value is zero and the slope in the first argument is `-Inf`.

## 0.1.30

- `flatppl_source` translates a helper that fills a fresh real matrix
  with `y[i, j] = x[rows[i], j]` in two full loops. A single row selection
  preserves the order of the indices and any repeats.

## 0.1.29

- A plate can call a Julia helper on each cell's real vector when the
  vectors have one common positive length. A recurrence in the helper
  starts afresh in each cell. A helper can distinguish a packed view
  from a copy of that view when Julia selects a method.

## 0.1.28

- `flatppl_source` accepts per-cell scans such as `2:counts[i]` with a
  bound integer vector and a real scalar carry. Counts can differ and a
  cell can take no steps. Emit again to check the reads for changed data.

## 0.1.27

- `rk_cholesky_lower(K, ReactiveKernels.FactorizationFailure("no factor"))`
  translates for a covariance that depends on a trial value. Failure in
  any plate cell makes the whole real result NaN. Ordinary exceptions
  and this declaration on a fixed covariance still stop translation.
- A model that groups repeated data rows can now multiply the compact
  table by the corresponding rows of a weight matrix. Export used to
  stop at `_RowDots`.

## 0.1.26

- **New** A helper can take a completed plate of real vectors and call
  `reduce(hcat, columns)`. Each vector becomes one matrix column, including
  for a single cell. RK checks for equal positive lengths before padding.
- **Fixed** A broader recorded method could replace the method Julia selected
  when its body could not be translated. The exporter now checks the selected
  method using ReactiveKernels 0.2.455 or later.

## 0.1.25

- `flatppl_source` takes a dotted chain of comparisons, as in
  `ifelse.(0.0 .< x .< b, x, -x)`, also with plain comparisons in it (`0.0 < b .< x`). It
  stopped with "unknown binding `.<`". Needs ReactiveKernels 0.2.451.

## 0.1.24

- **Fixed** A helper that checks two vector lengths before filling a fresh
  vector can now translate. This includes the check that StanBlocks generates
  for two `vector[n]` arguments. Different lengths still stop translation.

## 0.1.23

- **New** A helper can allocate a `Vector{Float64}` and write one entry per
  iteration of a `for` loop. Independent entries use a map, a scalar
  accumulation in an inner loop keeps its order, and a read of an earlier
  entry uses a scan. The loop can start at two if the helper writes the first
  entry beforehand. A rejected fill names the helper and the statement.
- **Fixed** A helper called once per cell could ignore its argument and return
  a whole vector that the translator treated as one number per cell. That call
  is now refused.

## 0.1.22

- **New:** `x * a`, `a * x` and `x / a` of a whole real vector `x` and a number `a`
  translate, as `x .* a` and `x ./ a` did, and so does a product with several numbers, as
  `0.5 * x * a`. They stopped with `no recorded source for *`. A vector of integers or a matrix
  times a number is still refused, and so is an integer input as divisor that is not positive.
- **Fixed, wrong results.** A product or a sum of several numbers is computed from the left, as in
  Julia, so integers that come first stay integers: `2 * n * x[1]` in an arm of a conditional gave
  another value where `2n` overflows or is above 2^53. `0.1f0 * n * x[1]`, which Julia starts in
  single precision, is refused. It was computed in double precision.
- **Fixed, wrong results.** In a dotted call over a record, `g.(Ref(p), b)`, a function that returns
  `p.w .* y` with a vector `p.w`, or a field alone, is refused. The text paired the entries of `p.w`
  with those of `b` where there are equally many, or gave one number for all entries.
- **Fixed:** in a plate's cell, an integer can stand beside a vector of the cell, as in
  `sum(1 .- v .* v)` or `2 * v`. It stopped with `unaligned ragged inputs`; only `1.0 .- v .* v` worked.

## 0.1.21

- **Fixed:** a scan in plate cell `i` can use `2:length(column[i])`
  when the vectors in the shared column have the same length.
  A scalar read such as `counts[i]` still cannot set the scan length.

## 0.1.20

- **New:** in a plate built with `KernelSpec`, a comprehension over
  one shared integer axis can read the cell index and a shared column
  of real vectors. A weighted sum keeps the order of the comprehension.

## 0.1.19

- **New:** an inner plate over `1:(length(v) * k)` can fill a matrix
  for a row scan. Each series `v` can have a different positive length.
  The number of columns `k` comes from a shared array size or a literal.

## 0.1.18

- **Fixed:** in a plate with a scan, `vec(positions)[i]` reads the same
  integer vector as `positions[i]`. Each cell keeps its own positions.

## 0.1.17

- **New:** `flatppl_source` translates a helper of any number of arguments that first checks
  the sizes of its arrays, `size(x) == size(y) || throw(...)`, and then calls a scalar function
  for every entry, as in `apply.(Ref(tag), Ref(scope), args...)`. It stopped with
  `constructs a ... (a closure or a struct built field by field)`. The check leaves no text.
  Inputs whose sizes differ are refused, where Julia throws. For this, a helper can define a
  function and call it, `(v -> a * v).(x)` or `sum(v -> a * v, x)`, which can capture numbers and
  constants but, with a dot, no array. `Ref(x)` shares a number or a constant between the calls
  of a dotted call. A helper can read its trailing arguments `args...` as a tuple, `Val(f)` of a
  function selects a method, `size(x)` gives all lengths, and `==` compares tuples of numbers.
- **New:** `-x` of a whole real vector translates, as `.-x` did. It stopped with
  `no recorded source for -`.

## 0.1.16

- **New:** a plate can read `z[:, b]` at each column index `b`.
  For equal-length real vectors from a plate, `stack(v; dims=2)` puts
  the vectors in columns, in plate order. Use `dims=1` for rows.

## 0.1.15

- **New:** in a plate over `1:length(n)`, `prod(n[1:j-1])` gives the
  product before each position of a shared integer vector. The first is 1.
- **New:** `rem(a, b)` and `a % b` on integers keep the sign of `a`.
  When an inner plate makes equal-length real rows, `stack(rows; dims=1)`
  forms a matrix and `isempty(rows)` gives false. Plate axes must be nonempty.

## 0.1.14

- **Fixed:** `vcat(vcat.(a), d)` joins the singleton vectors made from
  real numbers in `a` to the vectors of `d`, even when their lengths differ.
  The same join used to require passing the singletons as data.

## 0.1.13

- **New:** `hmm_logdensity` and `hmm_log_weights_logdensity` in a plate
  can share one transition matrix across nonempty series of different
  lengths. Each series starts with the supplied initial weights.

## 0.1.12

- **Fixed:** `flatppl_source` translates `floatmin(Float64)` inside a conditional.
  The beta and beta-binomial log densities with a predicted mean and precision
  can again select their formula for very small shapes.

## 0.1.11

- **Fixed:** scans outside a plate, and ranges like `1:n`, translate again. Two changes that landed
  together had left `flatppl_source` with `type Context has no field step`.

## 0.1.10

- **New:** a plate cell with a scan can read its own vector of positions
  from a shared column of equal-length, nonempty integer vectors.

## 0.1.9

- `flatppl_source` now resolves a module used as a type parameter in a
  recorded helper. A tag such as `Scope{MyModule, false}()` selects the
  Julia method without adding an input to the FlatPPL program.

## 0.1.8

- **Fixed:** a standalone scan step can use `x[1:m]`, `x[1:(m + 1)]` and
  `x[1:prod(n)]` for a shared integer or whole integer vector known at
  compile time. FlatPPL previously rejected the size inside the step.

## 0.1.7

- **Fixed:** a scalar helper without arguments translates as its expression.
  FlatPPL rejected the generated function with an empty argument list.
- **New:** `flatppl_source` translates scans outside a plate that carry a vector, or a
  named tuple with vectors. They can iterate `eachrow(m)` or `eachcol(m)` and share
  matrices. This is how a hidden Markov model's forward algorithm is written.
- **New:** `logsumexp(m; dims = 1)` and `dims = 2` translate, and `sum(m; dims = 1)`
  beside `dims = 2`.
- **New:** `hmm_logdensity` and `hmm_log_weights_logdensity` translate with
  ReactiveKernelsDistributionKernels 0.1.54. They stopped with
  `lazy branch: non-scalar operand`.
- **New:** the output of a scan outside a plate can be a real number that its carry does
  not hold. It was refused with `scan output that is not a carried value`.
- **New:** `flatppl_source` translates three more forms for vectors of different lengths.
  - An inner plate can step through its cell's vector with `1:length(v)`, `eachindex(v)`
    or `2:length(v)`. Before, the cells needed vectors of one length.
  - `c[i]` can take the vectors of a vector of vectors in another order. The program
    computes the positions from the order, also if the order is sorted.
  - `vcat(c, d)` can join vectors of vectors.
- **New:** `flatppl_source` translates `prod` of a real vector or matrix, `prod(f, x)`
  and a product in each cell of a plate. It was refused with `no recorded source for prod`.
- **New:** `prod(n)` of an integer input can be a size, as in `1:prod(n)`. The text
  does not depend on its value. FlatPPL cannot take the product of a part of `n`, or of
  computed integers, as a size. That is refused, and `n[1] * n[2]` works.
- **New:** in cells of different lengths, a range such as `2:length(v)` can be an index
  of the cell's own vector or of a shared one, and `1:(length(v) - 1)` is such a range
  too. So `v[2:n] .- v[1:(n - 1)]` translates.
- **New:** a cell can use a size computed from integers that all cells share, as in
  `x[1:(m + 1)]`. FlatPPL refused the program written before.
- **Changed:** the first `flatppl_source` call of a Julia session takes about 4 s. It took
  45 s, nearly all of it to compile the translator.
- **Changed:** if a value has several `@recipe` producers, `flatppl_source` takes one whose
  scan reads its own outputs only if no other can be used. FlatPPL cannot write such a scan
  without a vector of values before the first step.
- **Fixed:** a check such as `all(!iszero, x)` is refused by name. It stopped with
  `type #iszero has no field n`.
- **Fixed:** in a scan, an index such as `x[n .* t]` with the step `t` could be accepted
  although it is outside `x`, if `n` has as many entries as the scan has steps. Julia
  stops with a `BoundsError` there.
- **Still refused:**
  - a range such as `2:length(v)` that is empty in a cell, an order that leaves a vector
    out or repeats one, and the positions of vectors of different lengths used as one
    array, as in `v .* (1:length(v))`. FlatPPL fixes array sizes when it compiles.
  - the hidden Markov laws in a plate or with a transition matrix for each step, and the
    laws that compute the emissions themselves, such as `normal_hmm_logdensity`.
  - `v[1:m]` with a number `m` of each cell. The message now gives the reason and the
    form to use instead.

## 0.1.6

- `flatppl_source` accepts a nonempty `Matrix{Int}` as an input. A plate can
  pair a vector of row numbers with a matrix of column numbers. In
  `x[vec(idx)]`, the positions follow Julia's column order and are checked
  against `x` at each binding.

## 0.1.5

- **Fixed:** `flatppl_source` refuses a helper that calls itself with argument types
  that grow at every call, with an error that names the helper. It did not return, or
  overflowed the stack. This needs ReactiveKernels 0.2.352.

## 0.1.4

- The FlatPPL generator's files are in this package now: `flatppl_source` and
  `flatppl_segments` work once it is loaded. The declared names are the same.
  Its extension translates the functions of SpecialFunctions. This needs
  ReactiveKernels 0.2.335.

## 0.1.3

- **Added:** `call(ctx, g, args)` translates a call of a function or of a
  prepared kernel `g` with the operands that a `translate_call` method received.
  A package can so give its function a graph that FlatPPL alone reads:
  `translate_call(ctx, ::typeof(f), args) = call(ctx, prepared, args)`. A source
  from `register_source_provider!` is read by `jax_source` and `cpp_source` too.

## 0.1.2

- New: `valid_in_arm(ctx, ::typeof(f)) = true` declares that an arm of a
  condition can use your `translate_call` translation of `f`. It receives 1 for
  every number where the arm is not selected, so its value and its derivatives
  must be finite there.

## 0.1.1

- **Added:** two functions for a package that writes a program's data.
  `input_parts(y)` returns the parts of a value that the program holds as a
  record, each as `name => value`, or `nothing` for any other value. `y` is what
  `translate_input` returned. `is_field_name(name)` tells whether FlatPPL can
  spell the name of a part. This needs ReactiveKernels 0.2.304.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
