# Changelog

All notable changes to ReactiveKernels.jl are documented here, newest first.
The nested packages under `packages/` keep their own versions and changelogs.
ReactiveKernelsPPL, formerly `packages/ReactiveKernelsPPL`, lives in its own
repository, [nsiccha/ReactiveKernelsPPL.jl](https://github.com/nsiccha/ReactiveKernelsPPL.jl),
with its changelog and [documentation](https://nsiccha.github.io/ReactiveKernelsPPL.jl/).
Its move changed no ReactiveKernels API (0.1.576 prepared for it), so it has
no version heading here.

Every landing that adds or changes public API (an export, a macro, a keyword,
a method, or documented behaviour a dependant can rely on) bumps the patch
digit in `Project.toml` and adds its entry under a new heading at the top of
this file. An entry that breaks something a dependant relies on says
**Breaking:** and what to change. The minor digit, the breaking one in
[semantic versioning](https://semver.org/) before 1.0, moved for the first
time with 0.2.0.
A package or app that calls that API states the version as its floor, for
example `[compat] ReactiveKernels = "0.1.2"`. An environment that pins an
older ReactiveKernels commit is then refused when it resolves, with
`Unsatisfiable requirements detected for package ReactiveKernels`, instead of
failing or silently behaving differently at run time. Changes before 0.1.2
are recorded in the git history only.

## 0.2.429

- **Breaking, and fixed:** a kernel that calls another kernel and reads two or more of its results
  checks the declared types of that kernel's inputs, as a call of which one result is read did.
  With `@kernel two(bank::Vector{Float64}) = …`, the calls `two(z).b`, `s = two(z)` and
  `(; kind, b) = two(z)` took a `z` of any type: `two` computed with it, and could write into the
  caller's array where an author's `copy` hands back its argument. They throw a `MethodError` now.
  A caller that hands over another type converts it, or the called kernel declares the type it
  takes, such as `AbstractVector{Float64}`.
- **With `bound` inputs too.** The check runs where one result is computed at preparation and
  another at the call, and where every argument that the called kernel reads is bound and one that
  it does not read is not. A bound argument of a wrong type is refused before the called kernel
  computes with it, so the caller's array is not written, but for the case in a plate below.
- **In a plate's cell too.** A call in a cell whose kernel does not read one of its arguments
  dropped the check of all of them. An empty plate makes no cell call; the enclosing kernel still
  checks its declared inputs. One case stays unchecked: the rows are bound, and another argument of
  the call is neither bound nor declared. There a cell that writes into what `copy` hands back can
  still change the bound array while the kernel is prepared.
- **One check per call:** a plate asks once per call for the types of an array that a step of the
  kernel makes, such as `v = 2 .* w` or `v = x[index]`, whether it holds the rows or is shared by
  the cells. It checked such an argument of a call in every cell, and lost the vector loop with it.
  A sum over such a plate runs the vector loop again.
- **Breaking:** in a cell, a called kernel that declares a `SubArray` refuses the part `v = x[index]`
  that a step chose, as a call outside a plate does: it is a copy. Write `view(x, index)` for a view.
  Where a declared view is given an array, the message says so.
- **An argument that only a check reads is computed.** A plan that dropped such a check can cost
  more now, by what computes that argument. Not so for an argument that the cells of a plate
  share, where its concrete type follows from the declared types of the kernel's inputs and
  satisfies the called kernel's declaration: that is decided when the kernel is prepared.
- **Breaking:** where a kernel has two ways to a value (`@recipe n = other(y, z)`) and the way that
  costs less calls a kernel whose argument cannot be computed from what is given, `prepare` throws a
  `PlanningError`, and the call throws where computing the argument throws. A kernel that calls such
  a kernel took that way without its check. A kernel that has the two ways itself threw before as
  well. Give the missing argument, or call the kernel of the other way.
- **Fixed: a program was used again for bound data of another type, and could be wrong for it.**
  Preparation decides from the types of the bound data, and a later binding of other types took the
  same program. With `w = [1, 2]` bound after `w = [1.0, 2.0]`, a cell with
  `eltype(w) <: Integer ? t * s : t - s` still took the arm for floating-point numbers. A sum over
  an output declared `Vector{Int}` used 2.5 where the conversion throws, `dot(w, cells)` with
  complex `w` lost its conjugation, and a called kernel's argument check could be left out. None of
  these threw an error.
- **Changed with it: a bound program is kept per type of the values it reads.** The first binding
  of a type prepares the program once more; `test_authored_plate.jl` had `1:4` and `[0.25, 3.0]`
  share one. That costs time once per new type, for kernels that shared one program before. A
  kernel with a plate that caches a column had a program per type already. Two structs from which
  the kernel first computes values of the same types still share one. Nothing changes at a call,
  for data of a type seen before, or for a `Vector` of another length. A tuple's length and a
  static array's size are part of their types. Where the bound values also choose how a plate is
  split or rewritten, each choice has a program per type, where it had one program. Nothing is
  evicted from a cache; `prepare(k; bound = …)` keeps the programs with the kernel's graph.
- **Fixed: a kernel prepared again with other bound data could sum over none of its rows, without
  an error.** It needs a bound sum of squared differences whose mean reads a parameter through a
  bound index, `ReactiveKernels._readonly_gather(a, idx)`, the form that ReactiveKernelsPPL writes
  for an index. The kernel is prepared first with an `idx` whose equal entries stand together in
  long runs, then with one where they do not and which has too few rows for least-squares
  statistics, such as a level per row. The second kernel kept the first one's loop over runs and
  had none. With cells `s + (y - mu)^2` it returned 16.0 for 1479.9584; other kernels stopped with
  an `UndefVarError`. A plain `prepare(k; bound = …)` keeps its programs too, so no cache of one's
  own was needed. Such a kernel reads its rows one by one now. By the source, this was possible
  since 0.1.586.
- **Fixed: a cell of a product with a bound sparse matrix computed with the first matrix.**
  `plate_cell` of a plate that reads `L * w` with a sparse `L` keeps the stored rows of `L` in its
  program. Binding another `L` to the same cell gave the numbers of the first, without an error, in
  the ordinary kernel; the non-allocating one was right. Such a cell is now prepared at each
  binding, which takes longer than taking a kept program.

## 0.2.428

- **Faster cells that choose their scale.** Where the cells of a plate divide by
  one number's exponential, `s = exp(t)`, the core computes `exp(-t)` once before
  the cells. It did not where the division stood behind more than one choice, as
  in `r / (s == 0 ? (y == m ? 1.0 : s) : s)`, or behind a choice in a branch of
  the cell: there each cell computed its own exponential. Now it is computed once
  behind any number of choices. What only an arm computes still runs only for the
  cells that take the arm.

## 0.2.427

- **Fixed, wrong value:** in a plate cell, `y = r .- a; sum(f, y)` passed over an author's own
  `sum(::typeof(f), ::Vector{Float64})`, or their own `mapreduce`, with `prepare_nonallocating`. The
  kernel added up `f` of each entry instead, and an empty row threw. Such a sum is now called as it is
  written, so its cell makes the vector `y`. So is a sum whose function has no known type when the
  kernel is prepared, such as a global that is not `const` or an entry of a `Vector{Function}`. Any
  other sum keeps the array that all cells share. A method that is added after the kernel was
  prepared is not seen. `prepare` was right.

## 0.2.426

- `ReactiveKernels.Emission` exports `dotted_keywords(refuse, ex)` for code
  generators. It splits a dotted call with keywords, `f.(x; k = v)`, into the
  arguments that broadcast and the keyword values that go whole to every call.
  ReactiveKernelsCpp 0.1.18 and ReactiveKernelsJAX 0.1.12 use it. Native
  kernels already ran these calls and do not change.

## 0.2.425

- **Fixed:** the text of `string(code_expr(kernel))` is Julia syntax again for a kernel that
  writes `x'`. The program had `'` on a generated name, which Julia prints as `var"#x#op1"'`
  and does not read back: the text gave a `ParseError`, or, as for `x' .+ y'`, another program
  without an error. The program now calls `Base.adjoint`, which `'` stands for, and computes
  what it did.
- **Fixed, wrong value, without an error:** in a module that defines a `'` of its own, a kernel
  prepared with `prepare` called Base's `adjoint` for `x'` instead of the module's function.

## 0.2.424

- `prepare_nonallocating`, and the samplers and gradients prepared through it,
  no longer warns that a plate over concretely typed arrays is not type stable
  when its cells index arrays ahead of work the rows share, as in

  ```julia
  loc = mu[s] .+ field[j]
  m = 1.0 * loc
  ls = log(sigma)
  ```

  The program runs the first cell's reads once ahead of its loop. It typed
  `mu[s]` there as `Any`, so `.+` over two numbers kept an untyped
  (`Ref{Any}`) cache slot, which the type-stability check reported at
  `_cache_apply_as!`. The numbers are now added directly, without a slot.
  Values and gradients are unchanged: the program already checked the slot's
  content against the type of the result.

## 0.2.423

- **Fixed, wrong value:** two calls that differ only in the type of a written number, such as `g(x, 1)`
  and `g(x, 1.0)`, are no longer taken for the same call. `g` may have a method for each.
  - `ReactiveKernels.@additive_endpoints`: where two recipes of the total had such fixed terms, the
    live part of one could be added to the fixed term of the other. In an example the two
    parts added up to 0.644 for a score of 2.144. Such recipes now have no fixed term in common.
  - `merge` and `compose` kept the definition of one kernel and ignored the other without a message,
    so the result depended on their order.
- **Breaking:** `merge` and `compose` now refuse two definitions of a name that differ in the type of a
  written number, also where both give the same value, as `x + 1` and `x + 1.0` do for a
  `Float64`. Write the number the same way in both, or name the later definition with `replace = (:y,)`.

## 0.2.422

- The check of each row's power in a summed `plate` can be printed as a WebGPU
  shader. See ReactiveKernelsWGSL 0.1.7. Native results are the same.

## 0.2.421

- **Fixed: a slope was `NaN` with the generated reverse pass of a plate.** This
  concerns `with_plate_reverse(f, true)` alone, which is off by default. A plate
  that reads `z[g]` and also has a shared active number, such as a scale, summed
  `z[j]` times its cotangent over all groups. A group that no row reads has the
  cotangent zero, and an infinite or `NaN` value of it made the shared number's
  slope `NaN`. Such a group now adds nothing, as in Enzyme's own reverse pass.
  Where `z` is differentiated too, a group that rows do read, with a cotangent
  of exactly zero, adds nothing either. That is the true slope wherever the
  plate's value is finite, and Enzyme's own reverse pass gives `NaN` there. With
  the shared number alone differentiated, each cell forms its own product, and
  the slope stays `NaN` in both.

## 0.2.420

- **Fixed, wrong value: the log density of a regression with bound data at a tiny scale,** where the
  coefficients meet the data exactly. With bound data the core keeps a least-squares fit in place of
  the rows. Its best coefficients were right to about 32 digits only, and dividing by the square of a
  tiny scale made that visible, without an error. With 434 rows, four coefficients and `s = 1e-60`, the
  log density was 59,054.15 where 59,560.50 is right. Kernels with `X * beta .+ alpha[g]` were wrong
  from about `s = 1e-12`, there also for data met up to rounding.
  - Binding now keeps coefficients that meet every row exactly as they are, and tests that in exact
    arithmetic. Any other fit has to be close enough to the best one for every scale; if it is not, the
    binding goes over its rows.
  - A fit with a matrix and groups is corrected from the original rows where its residual is small
    beside the terms, for example for responses around 1e8. Its values can then change in the last
    digits.
  - A kept sum of exactly 0 counts where binding has proven it: some coefficients meet every row of the
    data exactly, offsets and computed columns included. The rows themselves can round there. For `X * q`
    with `X = [z ones(n) x]`, a tiny `z` is lost in `(z + 1) - x`.
  - Where a fit leaves only the last digits of its terms, binding computes that rest as in threefold
    precision before it gives the fit up. That needs data that enter the fit unrounded.
  - Any other call that cannot use its kept sum now adds up the rows as the kernel writes them, for
    example at scales whose square is no normal number. Before, a kernel with `X * q`, groups or both
    added up rows formed from the fit's terms, and their order of addition differs: `(t + a) + b` for
    `t + (a + b)`. With several plates over such means, each decides by itself.
    Sums with weights per row that a call changes keep their own check, which this does not touch.
  - Binding such a fit takes one more pass over the rows.

## 0.2.419

- **Fixed, wrong value without an error:** where the start and the output times of an ODE solve
  (`rk_ode_rk45_tol`, `rk_ode_bdf_tol`) were both 32-bit numbers, the last output could belong to
  a later time. For `u' = -0.7u` from `0.1f0` with outputs at `[0.3f0, 0.7f0, 1.9f0]` it was 8 %
  too small. The other outputs of such solves can change in their last digits.
- **Fixed, wrong value:** these solves returned `NaN` at an output where the right-hand side is not
  finite, also where the solution is an ordinary number. The output before it was `NaN` too, and
  the one after it if that was the last. With `(t^2 - 1) / (t - 1)`, which is 0/0 at `t = 1` only,
  outputs at 0.5, 1 and 2 were all `NaN`. An output is now the state that the solver saved. That
  also takes two calls of the right-hand side less for each output. Not repaired: while Enzyme
  differentiates, the outputs are computed as before, so the gradient of such a solve can still
  be `NaN`. C++, JAX and JavaScript have solvers of their own.

## 0.2.418

- **Fixed, wrong value:** a summed plate took two calls that differ only in the type of a written
  number for the same call. With `g(z, ::Int) = z` and `g(z, ::Float64) = 2z`, the sum of
  `g(y, 1) * g(y, 1.0) - log(b)` over `[1.0, 3.0]` was 8.61 at `b = 2` where Julia gives 18.61. It now
  has Julia's value. Kernels with bound data were right.
- **Fixed, wrong value at the ends of the range:** a summed plate computes a factor that all cells
  share once, and uses it only while it is a normal number. A product on the way to it could lose its
  digits without notice: the sum of `y / b / b * c` was 0.375 where Julia gives 0.333, at
  `y = b = 3 * 2.0^535` and `c = 2.0^535`. Now each step is checked, and the plate's own loop runs
  where one is no normal number.

## 0.2.417

- **Faster first use of large models.** A program that is evaluated once is no
  longer compiled as one function: Julia's interpreter runs its steps, and only
  the operations and long loops it calls are compiled. This applies to the
  evaluation at the exemplar with which `prepare_ad` over a
  `NonAllocatingKernel` sizes its buffers, and to the first call of
  `partition_footprint` or `partition_footprints` for a kernel (the second call
  compiles the footprint kernel, as the first did before). For a model with 835
  parameters, the sizing evaluation took 1.1 s instead of 7.7 s. Kernels whose
  code a package image holds keep using that code.
- That evaluation at the exemplar now computes only the operations that have a
  buffer and what they read, not the kernel's value. If the program throws only
  in the rest, such as the sum of a log density, `prepare_ad` no longer warns
  that operations allocate on every gradient call, because none does for that
  reason. Values and gradients are unchanged.

## 0.2.416

- **Fixed: a sum over a plate could wrap around** where the cells are small whole numbers and their
  type is not known before the call, for example because a cell calls a function whose result Julia
  cannot infer. Three `Int8` cells 100, 50 and 100 gave `-6`; they give 250 now. Such a plate keeps
  its cells and Julia's `sum` adds them, which takes an array of the cells per call. A plate whose
  cell type Julia knows is computed as before; declaring the cell's type avoids the array.
- **A sum over cells of two number types works** where the two have no common zero, such as `Float32`
  in one arm and `Float64` in the other. It threw a `MethodError`. An empty plate of such cells still
  does, as `sum(Union{Float32,Float64}[])` does.

## 0.2.415

- **Fixed, wrong value:** a block inside a kernel's statement that ends by assigning a name gives the
  value of that assignment. Where nothing else read the name, the assignment was removed and its value
  with it.
  - An arm of an `if` could then give the value of the step before, without an error. With
    `y = if a > 0; z = a + 1.0; t = a; else …` and `z` read later, `y` was `a + 1.0` where Julia gives `a`.
  - `y = begin t = x end; e = exp.(y); sum(log.(e))` stopped with
    `MethodError: no method matching exp(::Nothing)`.

  With `simplify = false`, or where `t` is read later, the value was right.

## 0.2.414

- **Fixed:** a gradient written into the caller's array could overwrite other memory.
  `ad_value_and_gradient!`, `ad_value_and_pullback!`, `ad_hvp!`, `ad_gradient_and_hvp!`,
  `ad_third!` and `ad_gradient_hvp_and_third!` with one active array did not compare the
  length of a destination with that of the array. With Enzyme a shorter destination was
  written past its end without an error, and in a longer one the entries behind the
  gradient were set to zero.
- **Breaking:** a destination of another length now throws a `DimensionMismatch` before
  anything is written, as it already did with several active inputs. Pass an array with
  one entry for each entry of the active array, such as `similar(x)`.

## 0.2.413

- **Fixed, lost digits:** a cell of a summed plate in which an entry of the data and a number that
  all cells share stand in one sum, such as `x - s`, is left as written. The sum was taken as
  `sum(x) - n * s`, the difference of two large numbers. With 1,000 times in seconds since 1970
  the sum of `0.001 * (x - s)` had seven right digits, and with 10 times in nanoseconds it was 0.0
  where Julia gives 1.792. It now has Julia's value, for data passed at the call and for bound data.
  This costs time, with bound data too. For 1,000 rows, `b * (x - s)` takes 34 ns after 19, and
  185 after 117 with the slopes. A cell that divides by a shared number divides in every row again:
  `x - (s + y / b)` takes 99 ns after 32, and 300 after 181 with the slopes.
- A cell in which a square stands beside the entry is still taken apart if it would otherwise divide
  or call a function for what all cells share, as in the LogNormal density
  `-0.5 * ((log_y - m) / b)^2 - log(b) - log_y`. With an `m` for each row its code is
  what it was. With one `m` for all rows the generated code changes, and the last digit can change.

## 0.2.412

- **Fixed:** takes back both changes of 0.2.411, which broke `plate_cell` for
  cells that worked in 0.2.410:
  - A cell that reads another plate's value stopped with
    "type #f has no field f" or "type _AuthoredPlateOp has no field f" where
    that plate's body is only one call of a function, or only an inner plate,
    that takes something of the whole plate, as `f(a, t)` with `t` from `Ref(s)`.
  - For cells that call a function passed in the `bindings` of
    `kernel_from_expr`, some with `locality = :error` were refused, some failed
    when called or in the device form, and some read a whole array where they had
    read one entry.

  Such a function used to find indices makes the cell read the whole array again,
  as in 0.2.410, and `exp(v[end - r])` in a cell can again throw
  "UndefVarError: `end` not defined".

## 0.2.411

**Broken, do not use. Use 0.2.412**, which takes back both changes.

- **Fixed:** a plate cell that calls a function passed in the `bindings` of
  `kernel_from_expr` to find its indices, as `coord` and `slots` in
  `sum(w[j] * v[coord(a, r, j)] for j in slots(a, r); init = 0.0)`, reads only
  those entries of `v`. It read every entry, and so did `partition_footprint`
  and a cell prepared with `locality = :error`. The bound function is called
  also where the module has another one of its name. `jax_source` and
  `cpp_source` export such a cell as before: there it reads all of `v`.
- **Fixed:** a cell that indexes with `end` or `begin` inside a larger
  expression, such as `exp(v[end - r])`, could throw
  "UndefVarError: `end` not defined".

## 0.2.410

- On Julia 1.11 and later, a prepared pullback of a non-allocating kernel no
  longer copies its seed and its arguments on every call when ragged data has
  an empty row. The copies grew with the data: 20 kB per call for 700 numbers.
  The numbers were right. A step and a state of a stateful kernel whose arrays
  stand in containers no longer copy for the same reason.
- `ad_gradient`, `ad_value_and_gradient` and its forms, `ad_pushforward`,
  `ad_value_and_pushforward`, `ad_accumulate!` and `ad_accumulator_storage`
  know the types of their arguments where Julia does not inline the call.
  They were compiled for arguments of any type there, and allocated.

## 0.2.409

- Fixed a wrong result in `data_split` and preparation with bound inputs.
  When a row calls a method that may write into an argument, shared
  products and grouped sums keep every row. This includes `@traceable`
  methods added to Julia functions such as `sum`.
- Compact tables retain declared conversions on a plate's rows and on
  the stacked matrix, so a product uses the same precision as it does
  with all rows present.

## 0.2.408

- **Fixed:** `wgsl_source` accepts more calls of a child kernel that has a `scan` or a
  `plate`, or several results: in a branch of a plate cell, in a loop, in a function such as
  that of `map`, in a comprehension, and in a choice between two kernels inside an expression.
  Each threw a `WGSLEmissionError`, mostly "the function
  `ReactiveKernels._KernelPreparedChild{…}` stays a call". The child's code is now a part of
  the shader, and only the branch that is taken runs.
- With `prepare_nonallocating` and `prepare_device` the arrays of such a child take the storage
  of the item. In a loop, a function or a comprehension each call allocated them.
- **Fixed:** the first kernel of a process with a plate whose cell calls a child kernel with a
  plate has cells of a concrete type, as a later one had. Its result was a `Vector` of no
  known element type, which `wgsl_source` also refused.
- **Fixed:** `wgsl_source` accepts a choice between two arrays one of which is reshaped, such
  as `use ? 2 .* x[:, 1] : vec(sum(x; dims = 2))`. `reshape` and `vec` of an array in the
  storage of an item give such an array again, as those of an `Array` give an `Array`.

## 0.2.407

- `data_split` and native preparation with bound inputs can compute a
  matrix on distinct data rows and restore observation order after a
  varying product. Grouped sums share repeated row and group pairs.
  **Breaking:** Prepared fields for these products change. Use
  `compact_rows = false` on the split to retain the previous layout, or
  name the full matrix in `keep` or `want` to retain that matrix.

## 0.2.406

- On Julia 1.10, combining three matrix views in a `plate` could cause
  type-stability warnings when preparing a gradient. The check for a
  cell's argument types now uses the views' index types at compile time,
  so Julia can infer the result without a run-time call to `_promote_op`.

## 0.2.405

- **Fixed, wrong value and gradient, without an error:** `ad_value_and_gradient` and the other
  gradients of a `prepare_nonallocating` kernel, for a loop whose step reads the array of the pass
  before in another order than it fills the new one. Examples are `v = view(v, n:-1:1) .+ 1`,
  `m = transpose(m) .+ 1`, `m = m .+ m'` and arrays of a type of your own that read another one.
  From the second pass on, a cell read entries that the same step had already written. The
  kernel itself, and the gradient of one that is not prepared with `prepare_nonallocating`,
  were right. Where a step still reads the old array in this way, it now makes a new one.
  On Julia 1.12, registered Enzyme (0.13.233 and 0.13.234) still gives a wrong value and gradient
  for such a loop. It does so for the same loop in plain Julia, too. Julia 1.10 gives the right
  ones, and so does Enzyme's `dogfood` line with its repair `noinline_replaced_calls`.

## 0.2.404

- **Breaking:** Install ReactiveKernels from `packages/ReactiveKernels` in
  the same repository. Set `subdir = "packages/ReactiveKernels"` for Git
  sources and develop that directory for local checkouts. Point Julia at
  `--project=packages/ReactiveKernels` when working from the repository root.
  An edit confined to a code generator now leaves the core package's source
  tree unchanged, even when both packages advance to the same Git commit.
  The core's tests need a checkout of the whole repository.

## 0.2.403

- Julia 1.10 can now infer a constructor such as `M{1,2}(x, y)` when
  `kernel_from_expr` receives `M = SMatrix` in its bindings. Previously
  a scan using such a constructor could infer `Any`. If preparation
  warned about a non-concrete value, check any reverse gradients computed
  with that program. They could be wrong even when the value was correct.
  The warning now mentions this risk. If Enzyme's `make_zero` fails on a
  named tuple with a `Type{T}` field during gradient preparation, the
  Enzyme dogfood repair `make_zero_namedtuple_types` fixes that error.

## 0.2.402

- **Added:** `ReactiveKernels.Emission.written_generators(refuse, body, mod)`, for
  packages that translate kernels. In the code of a function built with
  `compile_helper`, it writes generators and comprehensions as Julia does, such as
  `[2x for x in xs]`. ReactiveKernelsCpp 0.1.14 and ReactiveKernelsJAX 0.1.7 use it to
  export such functions, which they refused.

## 0.2.401

- `wgsl_source` and the device form of a method accept a derivative rule whose only array has the
  type of its entries in a variable, as in `T[a, b]` with `T = eltype(x)`. Since 0.2.393 they
  accept such an array in a kernel or a `@traceable` function, but still refused such a rule.

## 0.2.400

- **Fixed:** in the C++ and JAX of nested loops, a body that assigns an outer loop's variable
  begins with what an inner loop's range assigned to it, as in
  `for v in x, u in (v = v + 1.0; 1:2); v += 1.0; s += v * u; end`. It began with what the
  loop had bound, which gave a wrong value.

## 0.2.399

- **Fixed:** a kernel reads a captured variable that hides another of the same
  name around it, as in `let a = c`, `for a in …` or `let a = 2a` inside a
  function that has another `a`, or a variable that a macro made. It read the
  module's global of that name, a wrong number without an error, or threw
  `UndefVarError`. A statement that reads two variables that are written alike
  is refused.
- **Fixed:** the same for a type parameter of the function around the kernel:
  `f(x::T) where {T} = @kernel …` read the module's `T`, or threw.
- **Fixed:** the default of an argument, as in `s = g(x)`, wrote into the
  caller's `x` where `g` writes into its argument and hides another `g`. It gets
  a copy, as any other `g` that is `@traceable` or whose own name ends in `!`.
  The writes of a plain function are still not seen.
- **Fixed:** `@kernel` threw `TypeError: in Type{...} expression, expected
  UnionAll` for a correct kernel with a function written in place, where the
  same text had been made before with a variable that is assigned more than once.
- **Fixed:** the reverse rule of `rk_symmetric_eigvecs` takes the mean of two finite entries
  without overflowing when only their sum is too large, as for two numbers near 1e308. Where their
  sum is finite the order of operations is unchanged.

## 0.2.398

- A `@traceable` function that a kernel has through `bindings`, as in
  `KernelSpec(…; bindings = (; f = scaled))`, makes its arrays in the item's storage in every
  call, as the same function does by its name in the module. `wgsl_source` refused a call with a
  number, an expression or one argument twice, such as `f(x, a, 8.0)`, and
  `prepare_nonallocating` allocated there. The same holds for a function whose source a provider
  gives (`register_source_provider!`). A call stays as it was where the same expression gives the
  function's name to something else, as in `sum(f(x, a, 8.0)) + sum(f -> 2f, x)`.

## 0.2.397

- **Fixed:** a `for` loop's variable counts as assigned also where a generator or a
  comprehension in the body assigns it, as in
  `for v in x; s += sum((v = v + 1.0; v * u) for u in 1:2); end`, or the range of an inner
  loop or the value of a `let` does. Each pass then starts with `v` as the loop bound it, as in
  Julia. The C++ of such a loop did not compile.

## 0.2.396

- **Fixed, wrong results.** ReactiveKernels did not see that an array is stored in a
  `Diagonal`, a `Symmetric`, a triangular matrix or an array type of your own, and filled the
  array again while it was in use. Affected were plate cells that return such an array in a
  batched or non-allocating kernel, a loop such as `v = Reversed(v) .+ 1` in a non-allocating
  kernel, results of `reuse = true` handed back in such an array, gradients for two active
  inputs that share memory, as `x` and `Diagonal(x)`, and pullbacks. A destination of
  `prepare_into` that is part of such an input is now refused, as a plain one was.
- **Fixed, changed inputs.** A non-allocating kernel or reactive state no longer keeps an
  array of the caller as its buffer where the first result of a step is that array. A product
  `A * x` can return `x` itself for a matrix type of a package.
- **Fixed:** in a non-allocating kernel, `any(isnan, x; dims = 2)` and other calls of `any`
  and `all` with a function and `dims` returned a `BitMatrix` at the first call and a
  `Matrix{Bool}` later. It is a `Matrix{Bool}` at every call, as in Julia.
- **Fixed, reactive states.** `freeze!`, `checkpoint`, `copy` and `copyto!` of a
  `CompiledReactiveState` share no array that a state fills again. A non-allocating state
  overwrote an array given to `freeze!` and the values of a checkpoint. `copy` shared arrays
  inside tuples, records and vectors, and `copyto!` wrote into the array that the destination
  was created with. The first `copyto!` into a state now makes arrays of its own, which later
  ones fill, also in tuples and records. Vectors of arrays and other objects are copied anew
  at every call. `copyto!` also gives the right values where a state was given arrays of the
  destination, `set!(a, x, get!(b, y))`, also inside an object or a function. A value frozen
  while it is a view, or a part of a vector of arrays, a `Dict` or another container, keeps
  its numbers, and so does what is computed from it. `freeze!(state, a, value)` can keep
  `value` itself, so do not write into it afterwards; an array of the state is copied. An
  object that holds a kernel, such as a model with its data, is shared, as the kernel is.
- **Fixed, wrong results** of `jax_source`. Export a module again to get this. In
  `prepare_data`, `t = B[:, 1]` was a view in a closure or a child kernel, and where `B` was
  reached through a record, a tuple or a loop's variable. So was `permutedims(B)` or
  `collect(B)` in a helper. `t` then changed with a later store into `B`. It is a copy now, as
  in Julia.
- **Fixed, wrong results** of `jax_source` with vectors of arrays in `prepare_data`. After
  `rows = [r, s]`, `rows[1] = r` or `push!(rows, r)`, a store through `rows[1][1] = v` did not
  always reach `r`, nor one into `r` reach `rows`. The same held for rows from `append!`,
  `vcat`, a comprehension or `fill(r, n)`, which has one array `n` times. Where the other name
  is read afterwards and NumPy keeps the two apart, the statement runs in the JAX functions
  instead, and `jax_source` refuses it with a `JAXEmissionError` where they cannot run it.
- **Fixed, wrong results** of `jax_source` with vectors that grow in `prepare_data`. After
  `w = rows[1]; push!(w, x)`, `rows` kept the shorter vector. So did a record, list or
  dictionary that holds `v` after `push!(v, x)`, `append!`, `filter!` or `unique!`, also for
  `q` in `for q in rows`, after `vcat([v], more)`, `map(i -> v, 1:n)` or
  `Dict(zip(names, [v, w]))`, and where a helper or a local function grows `v`. This is now a
  `JAXEmissionError` where the shorter vector is read afterwards. Grow the vector before you
  put it into the list, or put it back: `d[k] = w` after `w = d[k]; push!(w, x)`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: a store such as `v[1] = 0.0` did
  not reach the array of the same data in `Dict(zip(names, [v, w]))`,
  `collect(zip(names, [v, w]))`, `get!(d, k, v)`, `values(d)` or `g[1][1] = v`. Nor did
  `sort!(v)` or `reverse!(v)`, a local function `set!(t) = (v[1] = t)`, or `f(rows)` with
  `f = w -> for q in w; q .*= 2; end`. Where the other name is read afterwards, this is a
  `JAXEmissionError` now. So is `sort!(v)` or `v[1] = 0.0` after `v`, built with `push!`, was
  put into a list, a record or a dictionary.
- **Fixed, wrong results** of `jax_source` in `prepare_data` with functions such as
  `f = w -> begin w[1] = 0.0; sum(w) end`. What a call `f(v)` stores into `v`, or appends to
  it, now reaches every name of `v`. After `w = copy(w)` in the function, `f(v)` leaves `v` as
  it was. What a statement reads before the store has the numbers from before it, as in
  `f(v, 2 .* v)`, `v[1] + f(v)`, `(v[1], f(v))`, `v[1:2] .+= f(v)` and `v[1] + g(f, v)`, where
  `g` calls `f`. The same holds for functions that write into a keyword argument or into an
  array around them, also through another function, for `get!` or `delete!` inside a function,
  for a function that has the name of one in Julia, and for `k[1]` in `rows[k[1]][2] += f(k)`
  and `rows[k[1]][end] = f(k)`.
  A call that gives the function one array twice where NumPy has two, as `f(M, vec(M))` or
  `f([r, r])`, is a `JAXEmissionError`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: `max(a, b, c)`, `min` of three or
  more values and `log(b, x)`, also with dots. NumPy wrote the result into the third argument,
  or into `x`. In the JAX functions these calls raised an error. `log(2, x)` of `Float32`
  numbers is `Float32` now, as in Julia, and so is `c * x` after `c = pi`
  in the same function. Where a loop or a branch gives `c` another number, as in
  `c = y > 0 ? pi : 2.0`, `c * x` of `Float32` numbers was computed as `Float64`. It is a
  `JAXEmissionError` now, also in the JAX functions: write `c = Float32(pi)`.
- **Fixed, wrong results** of `jax_source`: in `a < f(v) < b`, Julia calls `f` before it reads
  `a`, and the module read `a` first. In the JAX functions, `sum(q for q in v; init = f(v))`
  took `v` from before the call of `f`, and `v[i:3] .= (i = 2; 0.0)` the new `i`.
  `v[2:3] .= (v = a; 0.0)` stored into the new `v`. It stores into the old one in
  `prepare_data` now, and is a `JAXEmissionError` in the JAX functions.
- **Fixed, wrong results** of `jax_source` in `prepare_data` with a local function that reads a
  vector which grows later, as `f = t -> maximum(v .- t); push!(v, 1.0); f(2.0)`, and with
  `push!(v, (v = a; 2.0))`. A local function that reads a vector of arrays, `rows[1] .* t`,
  no longer fails in Python after `push!(rows, r)`.
- **Fixed, wrong results** of `jax_source`: with `f = t -> g!(v) * t`, where the
  `@traceable` function `g!` writes into `v`, the store did not reach the `v` around `f`. It
  does now. Where `f` is given to another function, or called in a broadcast or `map` in the
  JAX functions, this is a `JAXEmissionError`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: after
  `let v = v; push!(v, 1.0); end` the outer `v` stayed shorter, and after `sort!(v)` in such a
  `let` unsorted. That is right now where `v` was built with `push!`. Of another vector `v`,
  growing it so is a `JAXEmissionError`. Where a name that grew once gets the array of another
  name, `push!(u, 1.0); u = w; u[2] = 7.0`, the store did not reach `w`. This is a
  `JAXEmissionError` too, where `w` is read afterwards.
- **Fixed, wrong results** of `jax_source` in `prepare_data` with a dotted call over a vector
  of arrays (0.2.368): `f.(rows)` left `rows` as it was where `f` writes into its argument, and
  after `y = identity.(rows)` or `y = view.(rows, Ref(1:2))` a store into `y[1]` did not reach
  `rows[1]`. Where the other name is read afterwards and NumPy keeps the two apart, both are a
  `JAXEmissionError` now. So is a call whose writing function is an argument or a local one, as
  `rows .|> f` or `g.(f, rows)`, also where `rows` is not read again.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: a loop such as
  `for q in v; f!(v); end` ran over the numbers from before `f!` wrote into `v`, also after
  `v = float(v)`, which is the same array, and `for q in vec(A)` over those from before a store
  into `A`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: in a loop such as
  `for i in 1:2; v[4] = 0.0; v = x[1:4]; end` the second pass stored into `x`, because a slice
  in NumPy shares the memory of its array. `v` gets a copy there now, as in Julia, also where a
  function returns the slice.
- **Fixed, wrong results** of `jax_source`: after `w = view(v, 1:3); u = +w`, `u` is `w` itself
  in Julia, and a store into `u` did not reach `v`. It does now, or the program is refused
  with a `JAXEmissionError`: leave out the `+`, or write `copy(w)`. The store is still lost
  where the source does not show that `w` is a view: where a condition chooses `w`, where it
  comes out of a tuple, a record or a list, and where it is the argument of a function.
- **Fixed, wrong results** of `jax_source` in `prepare_data` with calls that write into an
  argument without a name: `f!(collect(v))` and `f!([v[1:3]])` changed `v`, and where `w = v`,
  `f!(g(v))` of a function `g` that gives `v` back left `w` as it was. The first and the last
  give Julia's numbers now, the list of slices is a `JAXEmissionError`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: a function that is given a record
  and writes into an array of it, `f(o) = g!(o.v)` or `w = o.v; w[1] = 0.0`, left `o.v` of the
  caller as it was. This is a `JAXEmissionError` now, also where the caller does not read `o.v`
  again. Give the function the array itself.
- **Fixed, wrong results** of `jax_source`: after `o = R(v, 1.0)` for a struct `R`, a store into
  `v` did not reach `o.v`, nor one into `o.v` reach `v`. This is a `JAXEmissionError` now.
- **Fixed, wrong results** of `jax_source`: after `w = v |> vec` or another function that gives
  back its argument, and after `w = parent(view(v, 1:2))`, a store into `w` did not reach `v`.
  It does now, or the program is refused with a `JAXEmissionError`.
- **Fixed, wrong results** of `jax_source` in the JAX functions: a local function that writes
  into an array it is given whole by a broadcast, `f.(Ref(v), 1:3)`, left `v` as it was. This
  is a `JAXEmissionError` now, as for a `@traceable` function. Write into `v` in a loop. So is
  one that writes into each row, as `f.(rows)` or `rows .|> f`, which got the numbers of a row
  one by one.
- **Fixed, wrong results** of `jax_source` in `prepare_data` with comprehensions that store
  into an array around them, as `[begin c[1] += 1; c[1] * q end for q in x]`: each element had
  a copy of `c`. One that gives a variable around it another value, `n += 1`, is now a
  `JAXEmissionError`.
- **Fixed, wrong results** of `jax_source` in `prepare_data`: `sort!(rows[1])`,
  `filter!(f, st.v)` and the same of a view changed nothing. They are a `JAXEmissionError`
  now. Give the vector a name, or store the sorted copy back.
- **Fixed:** `jax_source` accepts a store into `B` after a helper returned `B[:, 1]`, which it
  refused as if that were a view.
- **Breaking:** `@kernel` refuses a statement that draws from one of Julia's random
  generators, as `e = randn()` or `rand(rng)`. All cells of a plate could get one number, and
  so could all calls with bound data. Take a key as an input and use `random_normal(key, i)`,
  `random_uniform(key, i)` or `random_index(key, i, n)` ([Random
  draws](https://nsiccha.github.io/ReactiveKernels.jl/dev/random)). `randn(Xoshiro(seed), n)`,
  with a generator made in the same statement from a seed, is accepted. A draw in a function
  that a statement calls is not found.
- **Breaking:** the refusal of writes into arrays that a statement did not make (0.2.305)
  covers default arguments, as `s = sum(x .+= 1)`, and `inv` definitions.

## 0.2.395

- **Breaking:** To call `jax_source` or `jax_driver`, add
  `packages/ReactiveKernelsJAX` at the same revision and load it with
  `using ReactiveKernelsJAX`. The requests, results and errors remain in
  ReactiveKernels. Reading a result still needs only the core.
- The procedure printer is now `ReactiveKernelsJAX.ProceduresJAX`. Packages
  that add translations use the names documented by `?ReactiveKernelsJAX`,
  such as `translate_call` and `elementwise`, in place of private core names.
- FlatPPL and JAX share the core's graph copy for emission. Neither back
  end loads the other.

## 0.2.394

- `Base.vect(a, b)` and `getindex(Float64, a, b)`, the calls that Julia makes of `[a, b]` and
  `Float64[a, b]`, make their array in the item's storage, as those do. `wgsl_source` refused a
  kernel with such a call, which generated code may write, and `prepare_nonallocating` of a
  `Procedure` allocated there.

## 0.2.393

- An array of numbers in brackets makes its entries in the item's storage also where the code
  asks for their type, as in `eltype(x)[]`, `typeof(a)[a, b]` or `T[a, b]` with `T = eltype(x)`,
  a `T` that `where` binds or a constant of the module. Only a type written by its name in Base,
  as in `Float64[a, b]`, did so: `wgsl_source` refused the others, and `prepare_nonallocating`
  of a `Procedure` allocated there. A variable that the same code also gives something other than
  a type stays as it was.

## 0.2.392

- `mapreduce`, `reduce`, `count` and `extrema` take `dims` in a kernel for a device, one
  axis or two, as `sum` does. So does `logsumexp` of LogExpFunctions, which is made of
  them: `wgsl_source` ended in a `MethodError` for `logsumexp(U; dims = 1)` of a matrix,
  and refused it for a view and for `U'`. The running value may be a tuple, as in
  `mapreduce(x -> (x, x^2), (p, r) -> p .+ r, U; dims = 1, init = (0.0, 0.0))`.

## 0.2.391

- **Fixed, changed input:** a prepared kernel no longer writes into its input through an array
  that a constructor of yours made and that keeps what it was given. Since 0.2.384 every array
  made with `undef`, and every `Vector{T}(...)`, counted as new. If a `@traceable` function then
  wrote into such an array, the input changed, with `prepare` and with `prepare_nonallocating`.
  There are two cases:
  - an array type of your own, as in `y = MyArray{Float64}(undef, x); y[1] = 0` with
    `MyArray{T}(::UndefInitializer, x) where {T} = MyArray{T}(x)`;
  - a constructor of your own for one of Julia's array types, as in
    `y = BitVector(undef, x, Keep()); y[1] = false` with
    `Base.BitVector(::UndefInitializer, x::BitVector, ::Keep) = x`.

  The same goes for `Vector{Float64}(x)` with a constructor of yours. The input is then copied.
  `Vector{Float64}(undef, n)` still copies no size where only Julia's own constructors can apply.
- **Known limit, not fixed:** if you define `Base.Vector(a::MyArray) = a.data`, which returns the
  array that `a` holds, a `@traceable` function that writes into `Vector(x)` still changes an
  input `x` whose type is not declared. This is older than 0.2.384. Declare the input's type, as
  in `x::MyArray`.

## 0.2.390

- On Julia 1.13, ReactiveKernels keeps the compiled code that `@kernel`,
  `prepare` and `prepare_ad` run when CategoricalArrays, DataStructures or
  Distributions is loaded, before or after it. The first gradient of a small
  kernel with a plate takes 19 to 23 CPU seconds with these packages loaded, as
  it does without them. Before, it took 40 to 44. Twelve small functions that
  ask for Enzyme's list of repairs are still compiled again. Values, gradients
  and generated code are unchanged. `test/test_preparation_invalidation.jl`
  now passes on Julia 1.13 as well as on 1.10.

## 0.2.389

- `wgsl_source` and the device form of a method (`prepare_device`) accept a
  call of a rule from `derivative_rule` or `scalar_derivative_rule` for its
  value, by itself, inside an expression and in a `plate`, a `scan` or a
  `@traceable` function. The rule can also be one that the kernel took from
  the code around it, or has through `bindings`. The value is computed by the code of the rule's
  primal, whose arrays now stand in the item's storage. A gradient in a slot
  still takes the derivative that the rule gives.
- On a device, a comprehension in a kernel can read an array that the kernel
  took from the code around it.

## 0.2.388

- With ReactiveKernelsWGSL 0.1.3, `wgsl_source` asks the providers registered
  with `register_source_provider!` for positional calls to named helpers.
  A package can supply the loop that fills an array even when its macro
  generates the helper and the caller cannot mark it `@traceable`.

## 0.2.387

- **Fixed, wrong type:** with `prepare_nonallocating`, `sum` and `prod` over a view of one
  entry give the type that Julia gives. `sum(view(b, i:i))` read the entry and returned it as
  it was: an `Int32` for a `Vector{Int32}`, where Julia and `prepare` give an `Int64`, and a
  `Bool` under `sum`, where they give an `Int`. Floats, and `maximum` and `minimum` of any
  type, are unchanged.
- **Fixed, wrong type:** a regression in 32 bits keeps its type when its data are bound. With
  32-bit data beside 32-bit parameters the kernel returned a `Float64` once the data were
  bound, and a `Float32` without bound data or with `bound_statistics = false`. The statistics
  of bound data compute a location's rows in `Float64` or wider. Such a kernel now keeps its
  own rows, so its bound data no longer make it faster. 64-bit parameters beside 32-bit
  data give `Float64` rows as written and use the statistics as before. So does a 64-bit
  literal in the location, as in `a .+ b .* x .+ 0.5`, where the types of `a` and `b` are
  declared. Where a declared type is left open (`a::Real`), the types are read when the
  kernel is called, and the literal is not seen then: called with 32-bit numbers, such a
  kernel computes its `Float64` rows itself. A live value that the kernel computes from
  inputs without a declared type, right in front of the location, is not read then
  either. Beside 32-bit numbers it keeps the rows also where it is a `Float64` itself;
  beside nothing but indices the statistics apply as before, also where it has 32 bits.
- **Faster:** `prepare_nonallocating` runs neighbouring elementwise statements over
  matrices of one size, and the sums over them, as one loop, as it does for vectors
  since 0.2.343. A density like `sum(abs2, (X .- a) .* b)` and its gradient now take
  as long for a matrix as for a vector with the same entries. The density took two to
  seven times as long before. The last digits of such a sum can change.
- `@plate for` over arrays of different types at the loop index, as in
  `r[i] = y[i] - effect[group[i]]`, is type stable. The check that each array has the
  loop's indices ran over all arrays at once, so every call allocated 32 bytes,
  `prepare(…; type_stability = :error)` refused the kernel, and `js_source` and
  `wgsl_source` had no translation for it. The arrays are now checked one at a time. The
  `DimensionMismatch` and its message are the same.
- **No bytes per call:** `prepare_nonallocating` keeps the array that `vec`, `reshape` or
  `dropdims` makes over a buffer of its own also in a branch that gives a value, where the
  arm names that array or a dotted call in the arm reads it, as in
  `t = if c; vec(sum(x; dims = 1)) .* y; else; z; end`. Each call made it anew there, 80
  bytes on Julia 1.10. It is still made anew where it is itself the value of the arm
  (`if c; vec(sum(x; dims = 1)); else; z; end`), and in the arms from an `elseif` on.
- **No bytes per call:** `prepare_nonallocating` reuses the arrays of a statement whose
  branch has an arm that never returns, as in
  `(c, w) = if v < 5; (nothing, v); else; error("…"); end`. The arm that throws gave the
  branch's value the type `Any`, so the names had no type that the body could be compiled
  with, and a loop with such a check made its arrays anew in every call. The arm now adds
  nothing to the type, for `throw`, `error` and a helper that always throws. A name that
  the arm sets itself, `stop = pair; stop(v)`, is not taken for a function of the module
  with that name.
- **No bytes per call:** `prepare_nonallocating` runs a loop that fills an array over
  reused buffers also where the loop has the mark that `@simd` leaves,
  `Expr(:loopinfo, Symbol("julia.simdloop"), nothing)`, as generated source writes it. Such
  a statement was called whole and made the array anew in every call, 8,128 bytes at 1,000
  entries. The mark stays in the code. The promise of `@simd ivdep` is not handed on: all
  passes share one reused buffer, so the compiler has to check memory itself.
- `jax_source` takes a loop with that mark, such as a gradient of
  ReactiveKernelsDerivatives. The module is that of the same loop without the mark. It was
  refused as "the construct `loopinfo`".
- `_lowered_source(f, types; loops = true)`, for packages that read the source of an ordinary
  function, reads a `for` back as a `for`, also where one `for` holds several loops, as in
  `for j in axes(X, 2), i in axes(X, 1)`, and where it is marked with `@simd`. Still refused
  are `while`, and a `for` with `break`, `outer` or a `return` inside it. So is a loop that is
  the only place to set a name that is read after it or in its next pass: set that name in
  front of the loop. Without the keyword nothing changes: `cpp_source`, `jax_source` and
  `flatppl_source` still refuse a helper whose loop has no recorded source.

## 0.2.386

- **Fixed, wrong results:** a prepared gradient runs the method that is defined now, as its
  kernel does. On Julia 1.12 and later, since 0.2.373, it could keep a function's old method
  after that function was redefined, without an error, and so could a gradient prepared
  after the redefinition. This concerned kernels with a plate or a composed broadcast. For
  example, after `location(m) = 2m` became `location(m) = 3m`, the kernel gave -210.2 and its
  gradient call the old -74.6. Julia 1.10 was right in the reported case.
- A plate or broadcast that was compiled before a function had a method for its values is
  compiled again once it has one. It could keep the slower form chosen without that method.

## 0.2.385

- Device procedures can read nested vectors of numbers as packed lists.
  An array of ranges keeps each range's endpoints, including those of an
  empty range.

## 0.2.384

- **Fixed:** a `@traceable` function that makes an array by its type, as in
  `Vector{Float64}(undef, n)`, no longer gets a copy of `n` where the type of `n` is not
  known at preparation. Nor does `Vector{Float64}(x)` get a copy of an array `x` of numbers.
  Since 0.2.366 such a copy could also take away the row form of the value: a matrix that
  ReactiveKernelsPPL assembles from the rows of a plate was computed whole for every
  partition, and `locality = :error` refused it.

## 0.2.383

- The compiled code of the JAX printer survives loading SparseArrays, StaticArrays,
  CategoricalArrays, DataStructures, JSON or ReactiveKernelMethods, and a package
  that compares its own type with a `Symbol`, as NLopt does. ReactiveKernelMethods
  compiles its NUTS code in advance, where its preference `nuts_workload` is on. The
  first JAX text of that sampler then takes 5.4 s instead of about 50 s with those
  five packages loaded, and 1.5 s without them. ReactiveKernels itself compiles no
  JAX text in advance, and the first one of a small kernel still takes 50 s. No
  generated text changes.
- The compiled code of the C++ printer also survives the methods that JSON and
  DataStructures add to `lastindex`, `append!`, `resize!`, `keys` and
  `IteratorSize`. In 0.2.287 it survived only those for `zip` and `foreach`.

## 0.2.382

- `writes_directly(write!)` tells whether a writer from `prepare_into` can
  fill a matching dense array in one pass without an intermediate array or
  a final copy. The query uses the prepared input types and runs no kernel.

## 0.2.381

- **Fixed, wrong results:** the slope of `rk_symmetric_eigvals(A)` and `rk_symmetric_eigvecs(A)`
  is right where only the upper triangle of `A` depends on what is differentiated. Both
  functions read only that triangle, but their rules gave the slope of a matrix whose two
  triangles move together. With `S = triu(X .* q) + X` for a symmetric 3 × 3 matrix `X`, the
  slope of a weighted sum of the eigenvalues was 10.5527 where differences give 11.0189, without an
  error. A direction in forward mode counts by its upper triangle as well.
  **Breaking** for code that reads the slope of `A` itself: it need no longer be symmetric. An
  entry above the diagonal has the slope of both places it stands for, twice the old number, and
  an entry below has zero, as JAX gives for `eigvals(Symmetric(A))`. With
  `A = [2.0 0.4; 0.4 1.0]`, `reverse_cut(rk_symmetric_eigvals, Val(1), A, [1.0, 3.0])` held
  `[2.7809 0.6247; 0.6247 1.2191]` and holds `[2.7809 1.2494; 0.0 1.2191]`. `(G + G') / 2` of
  the new slope `G` is the old one. A slope with respect to the parameters of a symmetric matrix,
  as a covariance, stays as it was.

## 0.2.380

- **Fixed:** `jax_requirements` and the import message of a checked module
  now name a JAX revision that accepts a batched `while_loop` with checks
  outside the loop. This lets a Gamma CDF converge separately for each row
  while the density still rejects invalid parameters. `jax_requirements`
  recognizes the import guard even when a saved module names an older revision.

## 0.2.379

- ReactiveKernelsFlatPPL 0.1.16 translates helpers that define functions of their own, as in
  `(v -> a * v).(x)`. It needs this version, whose reader of plain Julia helpers can hand such
  a function on. No other export changes.

## 0.2.378

- **Fixed:** `@kernel` now finds writes in the expression that supplies the
  function to call, including in dotted calls. For an input `x`, it refuses
  `scale_by(first(sort!(x)))(v)` just as it refuses `first(sort!(x))`.
  Use `scale_by(first(sort(x)))(v)` to sort a copy. The check also covers
  immediately called functions with no arguments, such as `(() -> sort!(x))()`.
  Inside a `@traceable` helper, native preparation now protects the input
  when the function expression gives it another name. For example,
  `(a = x; sum)(sort!(a))` could sort the caller's `x` in place.

## 0.2.377

- When a plate cell computes the indices for a selection such as
  `effect[groups[c]]`, the selection now uses those indices even if
  `effect` comes from an earlier broadcast. Preparing the broadcast could
  read the indices before assignment or use an earlier value.

## 0.2.376

- **Fixed:** `wgsl_source` can now emit a shader for a kernel built with
  ReactiveKernelsPPL's `KernelBuildCache` when a call takes a literal argument,
  as in `vcat(0.0, b)`. The device code could refer to an undefined name for
  the literal even on the first build with the cache.

## 0.2.375

- With MutatingFunctions loaded, `prepare_into` can write linked broadcasts
  such as `z = y .* w` followed by `g = z .+ y` into a caller's dense
  floating-point vector in one pass. The writer needs neither intermediate
  arrays nor a final copy. This also covers `g = y .+ zero(y)`.

## 0.2.374

- **Fixed, wrong results:** a sum over a plate keeps whole numbers in their cells. What all
  cells share is taken out of such a sum, `i + s` as the sum of `i` and `s` times the number
  of cells. Whole numbers wrap around, `0xff + 0x03` is `0x02`, so the sum of `i + s` over
  `UInt8[250, 3, 255]` with `s = 0x03` was 517 where Julia gives 261. The same holds for
  `i - s` and `i * s`, for `Int` beyond its range, and for sums that the rewrite would form,
  `a * i + a * j` as `a * (i + j)`. Large numbers went wrong without wrapping around: the sum
  of `1e-3 * (t - t0)` over three times in nanoseconds since 1970 was 0.0 where Julia gives
  0.222. Fixed-point numbers of a package, rational numbers and dates are whole numbers inside
  and stay in their cells as well: the sum of `i + s` over 100 entries `N0f8(0.9)` with
  `s = N0f8(0.2)` was 110.2 where Julia gives 9.8, and a sum over `(t - t0) / Second(1)` threw
  a `MethodError`. Such a plate runs its own loop now, which takes longer: up to a quarter for a
  binomial law with one shared number of trials, and twice the time for the gradient of
  `p * (n - k)` with 1,000 rows. Nothing changes where no whole number is moved, as in
  `a * i` or `i / a` with a floating-point `a`: Julia answers the question while it compiles.
- **Fixed, wrong results:** in a sum over a plate, whole literals that would wrap around are not
  multiplied with each other. `(x * 0x80) * 0x02` was computed as `x * (0x80 * 0x02)`, which is
  0, also for floating-point `x`.

## 0.2.373

- `jax_source` can now emit a kernel that uses the result of a dotted
  `@traceable` call more than once in a broadcast such as
  `w = f.(x)` followed by `ifelse.(x .> 0, w, w .* x)`. It could mistake
  the last argument for a write into `w` and run out of stack trying
  to order the arguments.

## 0.2.372

- `data_split` now prepares data-only matrices built from the fields of a
  named tuple unpacked with `(a, b) = record`. It also handles unused trailing
  fields in plain and named tuples. Previously the split could miss the
  matrix or fail while inspecting a generated function.

## 0.2.371

- With `--compiled-modules=no`, a helper can now write into its copy of a view
  or of an array in a named tuple. In 0.2.366 the code that made the copy could
  call a method too new for it. Julia raised a `MethodError` and `js_source`
  could fail to translate the helper.

## 0.2.370

- **Fixed, wrong results:** in modules from `jax_source`, a `prepare_data` loop
  over a matrix or higher-dimensional array now sees writes to entries it
  has yet to visit. NumPy could copy the entries before the loop began.
  Generate the module again to get the fix.

## 0.2.369

- **Fixed:** `wgsl_source` can emit a shader for a kernel with 31 or more
  inputs. On Julia 1.10 the device code for the call could still look up a
  method at run time or allocate an array of types, even for a kernel that
  only added its inputs.

## 0.2.368

- **Fixed, wrong results** of `prepare_data` of a `jax_source` module, without a message:
  - An entry read from a vector of arrays written as `rows = [a, b]` changed when the entry
    was replaced later: `e = rows[1]; rows[1] = c` left `e` equal to `c`. So did the row of
    a loop over `rows`, and an entry kept from one pass of a loop to the next. `e` is now
    the array that was read, as in Julia.
  - `collect(rows)` of a vector of arrays or records that comes from a comprehension was the
    same vector: replacing an entry of one replaced it in the other.
  - `view(rows, 1:2)` of a vector of arrays that comes from a comprehension or `push!` was a
    copy: replacing an entry of the view or of the vector did not reach the other. The same
    held for a view taken by a helper that stores through it.
  - `2 .* rows` and `rows .+ rows` of a vector of arrays that is an input or comes from a
    comprehension repeated or joined the vector. They now take its arrays one by one.
- **Fixed:** `prepare_data` computes these, which raised a Python error or were refused:
  `[a, b]` of arrays that differ in length, `sum.(rows)`, `length.(rows)` and other
  functions of each array of a vector, `-rows`, `2rows` and `rows / 2`, and `push!` onto a
  literal of tuples or named tuples. Export a module again to get the fixes.

## 0.2.367

- **Fixed, wrong results:** a sum over a plate whose cells share a factor throws where a line
  of a block in the cell throws, as the kernel does without `simplify`. In the cell
  `begin t = sqrt(yi * a); yi * b end` nothing reads `t`, and in
  `begin t = sqrt(yi * a); b * (yi > 0 ? t : 0.0) end` only some cells read it. The kernel
  computes the line for every cell and throws a `DomainError` for a negative `yi`. The sum
  computed it only where it was read, or not at all, and returned a number. The same holds
  for a line that all cells share, such as `t = sqrt(a)`, for a line that is read only behind
  a condition on shared values (`(s == 0 && t > 1) ? 1.0 : b`), and for a line that only
  gives a statement of the cell another name (`let t = x`), as an inlined recipe binds its
  arguments. A line that cannot throw costs nothing: Julia removes it. A statement of the
  cell itself that nothing reads is a recipe that nobody computes, with and without
  `simplify`; that is unchanged.
- **Fixed, wrong results:** a sum over a plate whose cells share a factor reads the new value
  of a name that an arm of the cell sets again. In
  the cell `begin t = yi; u = if yi > 0; t = 2.0 * yi; t * a else 0.0 end; b * (t + u) end`
  the sum went on with the first `t` behind the `if`: 1.5 where 1.875 is right, for
  `y = [0.5, 1.0]`, `a = 1.5`, `b = 0.25`. Such a cell keeps its own loop now.

## 0.2.366

- **Fixed, wrong results:** a native kernel leaves its inputs as they are where a
  function that it calls writes into an argument. `@kernel` refuses a write that a
  statement spells out (0.2.305). It does not see one in a `@traceable` helper, also
  through the helpers and kernels this calls, one into a later argument of a function
  whose name ends in `!`, one in the default of a kernel's argument, or one in a `Recipe`
  built by hand. Such a call changed the
  caller's array or bound data, and other statements read the old or the new values
  depending on their order. It now gets a copy. This covers `prepare`,
  `prepare_nonallocating`, `prepare_batched`, reactive state, derivative rules, an
  endpoint called on an object's value, procedures that are interpreted, prepared or run
  on a device, and the modules of `js_source`. `cpp_source` copies an array that another
  statement computes, and any array in a plate. Elsewhere it still refuses a write into an
  input. See [Inputs stay as they are](../../docs/src/inputs.md).
- **Fixed, wrong results:** in a plate or scan, such a call on an array that all cells
  share, or on a copy written by hand, `bump(copy(xs), v)`, went on from what the cell
  before had left. Each cell now starts from the original values, including in
  a `plate` inside a branch, loop or local function.
- **Fixed, wrong results:** a gradient of a `prepare_nonallocating` kernel changed from
  call to call where a `@traceable` helper writes into an array computed from bound data
  alone: every call wrote into the same array. Each call now starts from the array as it was.
- **Fixed, wrong results:** a derivative rule whose graph calls a function that writes
  into its argument gave another value on each call, and a wrong gradient. In a procedure,
  interpreted or prepared, a function that writes into its argument passed the changed value
  on to later steps, or to the next slice of a mapped call.
- **Fixed, wrong results:** a `prepare_nonallocating` kernel with `broadcast(f, i, Ref(x))`
  over a number, `f.(i, Ref(x))` in a loop, or `map(f, i)` in a helper kept the array that
  `f` returns as its own storage. Where that array was an input, the next call overwrote it.
- **Breaking:** a helper no longer returns results through an input of the kernel that is
  given as scratch space. Use `prepare_into` to fill an array of your own.
- A kernel without such a call lowers to the same program as before. The copy costs one
  allocation per call in `prepare`; `prepare_nonallocating` keeps its storage, except for
  an array of arrays or one whose length the call changes.

## 0.2.365

- `jax_source` translates a dotted call and a `map` over vectors that computed masks select, also
  beside rows of records: `f.(rows[keep], w[keep])`, `map(f, rows[keep], w[other])`. The module
  compares the numbers of selected entries when it runs. As in Julia, a dotted call repeats a
  single entry and raises an error where other numbers differ, and `map` stops at the shortest
  vector. Both were refused before, and so was `map` over two ragged rows of one cell.
- **Fixed:** a `jax_source` module flattens joined cells, `reduce(vcat, cells)`, where a cell
  computes the vector beside its row, as in `vcat(v .* t, y)`. The module took the length of the
  whole column `v` for the cell's, and stopped unless `t` was as long. `vcat(2 .* t, y)`, a named
  vector (`u = v .* t; vcat(u, y)`), a part (`vcat(t[1:1], y)`), a shared record's field
  (`vcat(o.p, y)`) and `vcat(zeros(2), y)` were refused and now work too.
- **Fixed:** a method for many items (`prepare_device`) and one without allocations
  (`prepare_nonallocating(procedure)`) gave a wrong number, without an error, where a child kernel
  asks for the type of an array, as in `x isa Vector`, and is called in a branch, a loop or a
  function. So did a kernel that asks by a name it captures, as in
  `let T = Vector{Float64}; @kernel k(x) = ... x isa T ...; end`. The kernel got an array of the
  method, which is no `Vector`. It now runs with Julia's own arrays, as others that ask already
  did, and a graphics card refuses it.
- **Fixed:** loading a package that compares a type of its own with `Symbol`, as NLopt does, no
  longer makes Julia compile the comparison of statements in `merge` again (since 0.2.347).

## 0.2.364

- **Fixed, wrong results:** in `jax_source`, `r = c ? rows[mask] : rows[other]` has its
  number of rows where `rows` holds records of numbers. The padding counted as rows, so
  `length(r)` and `for q in r` gave other values, without an error.
- **Fixed, wrong results:** in `jax_source`, `r = c ? rows[[2, 1]] : rows` keeps the lengths
  of each field where a row has several vectors. With as many rows as such fields, one
  field's lengths were read as another's.
- **Fixed:** in `jax_source`, these forms give Julia's value, where the module raised an
  unclear Python error: `c ? rows[mask] : rows` for records of numbers, and
  `c ? rows[[2, 1]] : rows` for records with vectors as fields.

## 0.2.363

- **Fixed:** `@kernel` used to accept `sort!(ifelse(flag, x, w))` and
  `append!(rows[k], z)` for an input `k::Int`. A call could change the caller's
  arrays and give a different answer the next time. The check for writes now
  follows integer indices, tuple entries, `getindex`, `first`, `last`, `only`,
  `ifelse`, `something`, `coalesce`, `oftype` and `convert`. Copy the selected
  array in the statement that changes it, as in `append!(copy(rows[k]), z)`.

## 0.2.362

- **Breaking:** the WebGPU back end is now a package of its own,
  `ReactiveKernelsWGSL` under `packages/`. Add it to your project and write
  `using ReactiveKernelsWGSL` before `wgsl_source`, `wgsl_precision` or
  `wgsl_refusals`. Without it, they stop with an error that says so.
  `ReactiveKernels.ProceduresWGSL` is `ReactiveKernelsWGSL`.
- A change to the WebGPU back end no longer makes ReactiveKernels compile again
  in a checkout. The generated shaders and JavaScript are unchanged.

## 0.2.361

- `jax_source` can batch a generator reduction such as
  `sum(x[i] * x[i + lag] for i in 1:n-lag; init = 0.0)` when the end is a
  runtime input. A required read of consecutive array entries bounds the
  work. The module checks active reads even if the range exceeds the array.
  Generator `maximum` and `minimum` also accept `init`.

## 0.2.360

- **Fixed:** `jax_source` keeps a size that only an `input_check!` reads,
  whether supplied as data or computed from it. When `prepare_data` split
  plate rows by branch or prepared values for a cell or a derivative call,
  the kernel could silently accept an input of the wrong length.

## 0.2.359

- **Fixed:** A helper can return its array argument on one branch and replace
  it on another. After the caller wrote into the result, `jax_source` could
  silently read the old entries through the original name. Regenerate affected
  modules, including those that run the helper in `prepare_data`.

## 0.2.358

- **Fixed:** `jax_source` writes the row and block copies of a `compile_helper` function as
  blocks again where the function takes a length from a function with a recorded source, as
  in `n = row_count(X)` of a `@traceable row_count`. It wrote one element at a time, each
  with its own bounds checks. One `@traceable` method of `Base.size` for a type of your own
  was enough to do that to every such helper of the session. The values were right.

## 0.2.357

- **Fixed, wrong results:** in `jax_source` with `data`, a helper that gives its argument
  another array on some paths and then writes into it, `if c; v = copy(v); end; v[1] = 9.0`,
  writes into the caller's array on the other paths, as in Julia. `prepare_data` lost the
  store without an error. This holds for an `if` with any arms, a loop, a `let`, `v += y`, a
  second name (`w = v`), and for stores by `v .= x`, `sort!(v)` and another helper.
- **Changed:** `jax_source` refuses such a store with a `JAXEmissionError` where NumPy may hold
  a copy of an array that Julia shares: after `v = c ? copy(v) : v`, after `v = l[1]` where `l`
  holds the caller's `v`, and in `b[1][1] = 9.0` after `b = copy(b)` in a branch. A store
  through a second name of an argument, `w = v; sort!(w)`, needs a caller that gives a local
  variable, as `sort!(v)` does: `h!(x[1:2])` is refused.

## 0.2.356

- **Changed, the type check of a kernel that calls a derivative:** a kernel with an
  `ad_value_and_gradient_kernel` in it, or another member of that family, is no longer refused
  with `type_stability = :error`, and no longer warns by default. The check went on into the
  code of the AD backend, and Enzyme compiles a derivative through a call that it dispatches at
  run time on purpose. It ends at the call of the backend now. The differentiated program is
  checked when the derivative kernel is made. The compiled derivative itself is checked by
  `prepare_ad` only, as before.
- **Fixed:** `prepare_nonallocating` of a batched kernel says that it takes none, and names
  `vectorize(kernel; batched, reuse = true)`. It asked for MutatingFunctions, also where that
  was loaded.

## 0.2.355

- `jax_source` accepts a helper that reads an array entry in a loop and
  passes it to a function along with the result of another function. It
  could report a write to the input array even when the entry was a number
  and neither function wrote anything.

## 0.2.354

- **Fixed:** a method for many items (`prepare_device`), or for one without
  allocations (`prepare_nonallocating(procedure)`), could return a gradient that lacks
  terms, without a failure, when one of its kernels calls an
  `ad_value_and_gradient_kernel`. With a newer Enzyme it stops with an
  `EnzymeRuntimeActivityError` instead. It happened when the density combines an active
  number, or a new array such as `[a, b]`, with an array of the method: Enzyme did not
  see the values that the density put in the method's storage.
  The other derivative kernels had the same defect, and so had a call in a branch in
  a cell of a plate.
- In such a method an `ad_value_and_gradient_kernel` with the backend `AutoEnzyme()`
  is now taken as `DeviceGradient` takes a gradient: inside the kernel, without
  allocations, and on a GPU. It can have several active inputs, numbers and tuples
  among them, and stand in a loop, a plate, a cell of a `plate_partition` or a child
  kernel. An open call takes one from `externals`. Before, it allocated and could not be
  compiled for a device. The density must not write into its inputs.
- The other derivative kernels still run as ordinary Julia in such a method. So does a
  gradient with another backend or a mode of its own, and one of a kernel that takes a
  derivative itself or has a `plate_partition`. `launch!` on a device refuses them and
  says what to use.
- **Fixed:** the terms of an array of the method inside another value, such as
  `Problem(data)`, a dictionary or a list with arrays of two types, could be missing from
  a derivative that got it as an argument, or it stopped with the same error. Julia now
  runs such a method with its own arrays, which it allocates, as the method says when it
  is shown. A device refuses it.
- `prepare_device` sets storage for derivatives aside when the method takes one
  inside. `derivatives = true` is no longer needed, and `derivatives = false` leaves
  the storage out.
- **Fixed:** a kernel prepared with bound data could give a wrong value and gradient when
  an arm of a branch over that data is a branch itself. With `x = exp(u)` in the cell and
  `c` bound, `c > 1 ? log(x) : (x > 2 ? x : 2x)` gave `u` where it should give `x`.
- **Fixed:** in such a method a sum over a generator that makes an array in a cell of a
  plate, `sum(a * w for w in [0.2, 0.8]; init = 0.0)`, stopped with a `MethodError`.
- **Fixed:** a kernel made by `plate_partition` can run on a GPU in such a method. Its
  loop kept the plan of the kernel, which a device cannot take.
- **Fixed:** a branch over bound data in a cell of a plate, `b > 1 ? 2a : a` with `b` bound,
  can run on a device in such a method. It did not compile there.
- **Fixed:** `prepare_nonallocating(procedure)` throws a `DimensionMismatch` when arrays of
  different sizes meet in a kernel, and an `ArgumentError` for an index out of range, as
  its documentation says. It threw an `ErrorException` that said only which call failed.

## 0.2.353

- `jax_source` translates a dotted call over a vector of records, `f.(rows, x)`:
  the module applies `f` to each row, in every plate layout. Numbers, `Ref`s and
  vectors may stand beside the rows. The module used to be written and then failed
  in JAX. A matrix or a tuple beside the rows is refused with an error, and so is a
  vector beside rows selected by a computed mask.
- `jax_source`: `f.(rows, x)` and `map(f, rows)` over records selected by a computed
  mask, `rows[mask]`, run. Where the records hold no vectors, the module read the number
  of selected rows as lengths inside each row and failed in JAX.
- `jax_source` translates `getfield(row, :b)` and `row[:b]` on a record, so
  `getfield.(rows, :b)` too. They were refused before.

## 0.2.352

- **Fixed:** `cpp_source`, `jax_source` and `flatppl_source` refuse a helper that
  calls itself until a value ends it, such as
  `f(x, n) = n == 0 ? x : f(2x, n - 1)`, with an error that names the helper. They
  overflowed the stack, or did not return where an argument's type grows at every
  call, as a tuple that collects values does. A recursion that its argument types
  end is still translated. The refusal comes after 50 calls inside one another
  whose argument types are equal or only grow.
- **Fixed:** the text of `jax_source` stays short for a `@traceable` helper that
  passes its trailing arguments on to itself, as `f(x, a, rest...) = f(x, rest...) + a`
  does. Each call repeated the whole list for every element, so ten arguments gave
  5.7 million characters.
- **Fixed, an error for a valid program:** `jax_source` translates a kernel again that
  gives a kernel object such as `d = lognormal(mu, sigma)` to a `@traceable` function
  and reads `d` afterwards, as in `log_median(d) * d.scale`. Since 0.2.316 it stopped
  with "passes `d` to a local function that writes into it", although nothing writes.
- **Fixed, an error for a valid program:** `jax_source` translates a dotted call of a
  function that a local value holds, such as `d.cdf.(x)` for `d = lognormal(mu, sigma)`
  or `o.f.(x)` for a named tuple `o`. It stopped with "`d` is not defined in module".
- **Fixed, an error for a valid program:** `jax_source` translates `reduce(vcat, z)`
  again where every cell of `z` joins one shared vector with a row of the data, as in
  `z = plate(b, Ref(s)) do y, t; vcat(t, y); end`. Since 0.2.329 it stopped with
  "flattening a ragged value whose lengths are not those of a prepared ragged input".
- **Fixed:** with `plate_layout = :chains`, a `jax_source` module can stack the
  rows that the cells of a nested plate compute. An example is
  `sites = plate(ks) do k; k .* t; end` inside `plate(ts) do t`. The call
  stopped with `TypeError: ... returned a value of type <class
  'model._RKChainRow'>`, because the module computes such a row on demand and
  JAX stacks only arrays. The other layouts were not affected.

## 0.2.351

- **Fixed:** a `jax_source` module runs an `input_check!` check where the native
  cut does: as soon as its arguments are known, so before the input is read. It ran
  these checks after every other statement, and an input of a wrong length was
  refused with `BoundsError: range exceeds array bounds` instead of the check's own
  message.
- **Fixed:** a `jax_source` module of several functions could skip runtime checks
  and return a wrong value for an input that a check refuses. Regenerate such a
  module. There were two causes:
  - Since 0.2.299, the one report of the checks in a straight run of code could
    stand after the `return` of every function, and never ran.
  - A check that two functions make in statements of their own, such as the bounds
    of `x[k]`, was made for the first of them only.

## 0.2.350

- **Fixed:** `jax_source` gave a wrong value without an error where a name keeps an array that
  a store has replaced in its list: `(p, q) = b; b[1] = y; p[1]`, and `e = b[1]` before a call
  of a helper that does `b[1] = y`. In Julia `p` and `e` keep the old array, and the module
  read them from `b` again. Now they keep it. Where the helper may also write into the old
  array, or a later store goes into it and the source does not show which names still have
  it, the program is refused. `prepare_data` translates some programs of this kind that it
  refused.

## 0.2.349

- **Fixed, wrong results:** in `jax_source`, a vector that is the value of an `if` has its
  length, also where the arms assign another local,
  `v = if c; n = 1; x[x .> 1]; else; n = 2; x; end`. The padding counted as entries, so
  `sum(v)` and `length(v)` gave other values, without an error.
- **Fixed, wrong results:** in `jax_source`, a vector of records that hold records keeps its
  number of rows when an `if`, a loop or a function hands it out. Where a branch or a step
  gives it another number of rows, the program is refused with a message. The padding
  counted as rows, or the module raised a Python error, such as for `length(r)`.

## 0.2.348

- `prepare` reports a name that a kernel's code uses and its module does not
  define, such as a misspelled function. Until now `prepare` succeeded without a
  word, and the first call threw `UndefVarError`. It now also warns, once per
  process for each name and place:

  ```
  `nowhere` is not defined in module `Main`; the recipe `y = nowhere(x + 1)` will
  throw unless it is defined before it runs.
  ```

  The check covers recipes, plate cells, scan steps, nested functions and child
  kernels, and needs no input types. What a prepared kernel computes does not
  change, and a name defined after `prepare` still works. To refuse such a kernel
  with an `UnboundNameError` instead, pass `unbound_names = :error` to `prepare`,
  `prepare!` or `prepare_nonallocating`, or set the preference
  `unbound_names = "error"` for a whole project. The ordinary functions a kernel
  calls are not read.

## 0.2.347

- **Fixed:** `merge` and `compose` read `@. exp(xs) + x` and `exp.(xs) .+ x` as one
  statement. Two kernels that give a name once in each spelling were refused as
  computing one value differently, and in 0.2.343 the message showed the same
  text for both. `@.` writes an operator between two operands as a call with a
  dot, `(+).(a, b)`, which Julia lowers to the same code as `a .+ b`.
- An operator with three or more operands stays two statements: `@. a + b + c` is
  one call of `+` with three operands and `a .+ b .+ c` calls it twice. The
  refusal now shows the first as it is recorded, `(+).(a, b, c)`, and says so.
- **Fixed:** `prepare_nonallocating` threw `deepcopy of Modules not supported`
  for a kernel whose block makes an array and raises a number to a power that
  is not a whole number written in place, such as a variable, as in
  `g = zeros(length(q)); p = q[1]^n; g[1] += p`. The
  program generated for such a block holds a module, and the copy that
  `prepare_nonallocating` reads to decide which arrays the block keeps now
  shares it.

## 0.2.346

- **Breaking:** the C++ back end is now a package of its own,
  `ReactiveKernelsCpp` under `packages/`. Add it to your project and write
  `using ReactiveKernelsCpp` before `cpp_source`, `cpp_header`, `cpp_entry`,
  `cpp_data_split`, `cpp_library`, `cpp_library_tools` or one of the `cpp_r_`
  and `cpp_wasm_` functions. Without it, they stop with an error that says so.
- **Breaking:** the private names of the C++ back end are gone from
  ReactiveKernels. Use the declared ones of `ReactiveKernelsCpp`, such as
  `translate_call` for `_cpp_external_call` and `Operand` for `_CppValue`.
  `ReactiveKernels.ProceduresCpp` is `ReactiveKernelsCpp.ProceduresCpp`.
  ReactiveKernelsPPL uses the declared names from its version 0.2.150 on; an
  earlier one does not load with this version.
- A change to the C++ back end no longer makes ReactiveKernels compile again in
  a checkout. The generated programs are unchanged.

## 0.2.345

- **Fixed:** a `float_type = Float32` module of `jax_source` that draws nothing takes a typed
  JAX key and hands it on, as a module that draws already did. It stopped with
  `Cannot convert_element_type from key<fry> to int32`, or refused the argument of a kernel
  that declares `key::Int64`. This concerns a method cut into one module for each step, where
  some steps only pass the stream on. What the module computes from integers does not change.

## 0.2.344

- **Fixed, wrong results:** in `jax_source`, a vector that an `if` or a loop gives another
  length has that length afterwards, `if c; v = v[v .> 1]; end` or
  `for k in 1:2; v = v[v .> k]; end`. The module kept the length from before beside the new
  entries, so `sum(v)`, `length(v)` and all that reads `v` gave other values, without an
  error. This also holds for a vector in a tuple or named tuple, for the rows of a matrix and
  for a list of vectors, and in a `while`, which kept no length at all. A vector of tuples
  is refused with a message.
- **Fixed, wrong results:** in `jax_source`, what is allocated with a count that an `if`
  changes, `if c; n = 9; end; ones(n)`, has the new length. It was cut to what the old count
  allowed. `if c; n = 7; else; n = 3; end; ones(n)` raised a Python error.
- **Added:** in `jax_source`, both arms of an `if` can assign a vector of another length to a
  local for the first time, and the arms can differ in how many entries they store.

## 0.2.343

Kernels that were slower than the same calculation in plain Julia, found by a
search through the whole repository, and results that differed from Julia's.
`test/test_native_speed.jl` now compares kernels with plain Julia loops.

- **Faster:** `prepare_nonallocating` runs neighbouring elementwise statements and
  the sums over them as one loop, without a buffer for a value that only this
  loop reads. The last digits of such a sum can change.
- **Faster:** a value that does not change from row to row is computed once: the
  exponential of a scale, a scale per group, the shared part of a law whose
  location reads its row's group, and a child kernel given to `mapreduce`, a fold
  or a search.
- **Faster:** plates over matrices, over Boolean columns, and ahead of a `scan`.
- **Changed:** a Boolean mask in front of a `plate_partition` or a `plate_cell` was
  taken for a list of rows, and the result was wrong. The mask makes a cell depend
  on all rows, so the request now stops with a `PartitionLocalityError`;
  `locality = :warn` computes the right value.
- **Changed:** a statement written with `@.` is recorded with its dots written out, so
  that `prepare_nonallocating` reads `@. y * log(p)` as `y .* log.(p)`. A message that
  quotes such a statement shows that form: `merge` names `exp.(xs) .+ x` where the
  kernel says `@. exp(xs) + x`, and `wgsl_refusals` lists the step that way.
- **Fixed:** `wgsl_source` writes the largest 32-bit number as `3.4028234e38f`. Julia's
  text for it, `3.4028235e38f`, lies above the number, and Chrome refuses a shader that
  holds it: "value cannot be represented as 'f32'". A kernel of 32-bit numbers that asks
  for `floatmax` printed such a shader.
- **Changed:** for `wgsl_source`, `floatmin` and `floatmax` of a number are those of
  32 bits, as every number is on the device. The 64-bit ones were refused as numbers
  that 32 bits cannot hold. The lowering of a summed plate whose cells share a factor
  asks for the smallest normal number, so such a plate needs this to print. A device
  takes a number below that one for 0, so the squares of a plate's cells are added up
  apart from a shared scale only where their sum is large enough for the lost ones not
  to show: from 2^-100 a cell on, and 2^-74 with `pairs = true`. `inv` of a complex
  number takes Julia's long way there, which does not square its parts.
- **Fixed:** these gave another value than Julia, or none.
  - A plate over `enumerate(x)` or `zip(a, b)` read its first element in every cell.
  - `plate(spec; batched, reduce)` with `:*`, `:max` or `:min` started from 0.
  - `p = logistic.(a .+ X * b)` and `@. y * log(p) + (1 - y) * log1p(-p)` gave `NaN`
    from a predictor of about 37 on.
  - `exp(x)^0` was not 1 where `x` is infinite or `NaN`.
  - `log.(1 .- exp(A))` and its relatives took the exponential of each entry of a
    matrix `A` instead of the matrix exponential.
  - Grouped rows were counted wrongly if their declared element type cannot hold the
    count.
  - One cell's read of a `reshape` did not check the length.
  - A Boolean mask in `touch!` marked entries 0 and 1 instead of the selected ones.
  - A condition with a side effect, such as one that counts its calls, ran once for
    a whole summed plate if it read only shared values. So did one that reads what
    the rows change, such as that count, and the total was wrong. Both run for each
    row again.
- **Fixed:** copies of a reactive state shared the arrays inside a tuple, a record or
  an array of arrays. A later change could overwrite a checkpoint, or the array given
  to `freeze!`.

## 0.2.342

- `Procedures.peeled_repeat` takes a loop without a first pass of its own: leave
  out `first`, and `body` runs for 1 to the count. Its steps then stand once in the
  procedure and in what is printed from it, and `finish` may read what they assign.
  A step of HMC printed as C++ or JAX calls its target at one place instead of two.
- `Procedures.Repeat(…; at_least_once = true)` is the loop behind it. A count of zero
  fails (`REPEAT_NONE`), so what every pass assigns has a value after the loop, on
  every target and through every transform.

## 0.2.341

- **Fixed:** `jax_source` translates a branch on the type of what a function argument or a
  local function returns, such as `B = f(M)` and then `if B isa AbstractMatrix`. It
  translated the arm that Julia does not run as well, and refused the function when that
  arm did not fit the value. This began with 0.2.316.
- **Fixed:** such a condition may also have a name (`matrix = B isa AbstractMatrix`), be
  negated (`!(B isa AbstractMatrix)`) or hold a call that writes into its argument. Only
  the arm that Julia runs is translated, in `prepare_data` too.

## 0.2.340

- **Fixed:** `jax_source` stopped with "is not defined in module" on a plate or statement
  whose own name is generated (`gensym`) and that has a part of data only, such as
  `sqrt(x[i])` beside a parameter. ReactiveKernelsPPL generates such a name for a plate's
  local that several observations read. Since 0.2.317, `prepare_data` computes these parts.

## 0.2.339

- **Fixed, wrong results** of `jax_source` with `plate_layout = :chains`: a vector indexed by
  a mask, `v[mask]`, read the entry before each one that the mask selects. If the mask
  selects the first entry, the module raised a `BoundsError`. The other layouts were right.
  Export a module again to get the fix.
- **Fixed:** with `plate_layout = :chains`, a mask of a row inside a plate, `y[mask]`, failed
  inside JAX with a `TypeError`.
- **Fixed, wrong results** of `jax_source`: a slice or a gather of a vector of records,
  `rows[1:end-1]` or `rows[[3, 1]]`, lost the lengths of a field that is a vector. In a
  shorter row, a sum over that field then counted its padding. Export a module again to get
  the fix. With `plate_layout = :chains` such a module failed inside JAX.
- **New:** such rows can be selected by a mask, and by a slice whose ends are known only when
  the module runs. The first was refused, the second failed inside JAX.
- **New:** `jax_source` takes a data vector of immutable structs, `rows::Vector{Obs}`, and of
  records that hold records, `rows::Vector{@NamedTuple{a::Int, inner::Obs}}`, at any depth.
  `prepare_data` takes the list of the rows, each a dict by field name or a tuple in field
  order. A call of the module failed inside JAX before, unless only `prepare_data` read the
  rows.
- **Changed:** where a data row has a vector inside another record, `length`, `end`, a loop, a
  comprehension and a `plate` over the rows are refused with an error that says what works.
  Such a module failed in Python with "'list' object has no attribute 'size'" or the like.
- **Changed:** `prepare_data` returns a vector of nested records by columns, as it does for
  flat ones. It returned the list of the rows. A single struct in the data may be given as a
  dict by field name, as a named tuple may.

## 0.2.338

- **Added:** a kernel called in a kernel's text takes the arguments that Julia's own
  call would: declared keywords (`child(x; s = 2)`, `child(x, s = 2)`, `child(x; s)`),
  omitted defaults of positional and keyword arguments, and splats. On a straight line
  the child's recipes still join the caller's graph, and an omitted default is a recipe
  of it. A splat of a value (`child(both...)`) applies the child prepared once, as a
  call in a lazy arm does. So does a call with a `do` block, as before, now also with
  keywords and omitted defaults. These calls were refused with "nested KernelSpec call
  arguments must be declared graph ports" or "require a positional-only boundary".
  A `KernelSpec` called directly takes keywords too: `spec(x; s = 2)` is
  `prepare(spec)(x; s = 2)`.
- **Changed:** a call that the child cannot take is refused where it is written, in every
  place of a statement, and the message names the kernel, the argument and the call to
  write: "`child(v = x)` gives the keyword `v`, but the kernel `child` takes `v` by
  position: write `child(x)`". In a lazy arm, a loop or a closure such a call was a
  `MethodError` when it ran.

## 0.2.337

- **Fixed:** `jax_source` of a kernel that calls `quantile`, or that gives a record
  with a local function, such as `o = (; f = w -> 2 * sum(w), n = 1)`, to a
  `@traceable` helper whose body has a string, such as
  `length(u) > 0 || error("empty input")`. Since 0.2.316 it ended with
  `type Set has no field helper_names`. It now translates the kernel, or refuses
  it with the message that it gives without the string.

## 0.2.336

- **New:** `jax_source` translates a local function that has a name of its own,
  `g(a, p) = a * p` or `function g(a, p) … end`, in a `@traceable` function or within a
  value of a kernel, `y = let … end`. It stopped with "`a` is not defined in module"; only
  `g = (a, p) -> a * p` was translated.
- **New:** `jax_source` and `cpp_source` translate default arguments and keywords of a
  local function, as in `g(a, p = 2a; q = p + 1) = a * p + q`. As in Julia, a default is
  computed at the call, from the arguments before it. A function with defaults that is
  used other than in a call after its definition, as in `map(g, x)`, is refused with an
  error that names its signature; write `map(a -> g(a), x)`.

## 0.2.335

- **Breaking:** FlatPPL is now a package of its own, `ReactiveKernelsFlatPPL`
  under `packages/`. Add it to your project and write
  `using ReactiveKernelsFlatPPL` before `flatppl_source` or `flatppl_segments`.
  Without it, both stop with an error that says so.
- **Breaking:** the private names of the FlatPPL back end are gone from
  ReactiveKernels. Use the declared ones of `ReactiveKernelsFlatPPL`:
  `translate_call` for `_flatppl_function_call`, `valid_in_arm` for
  `_flatppl_valid_in_arm`, `elementwise` for `_flatppl_elementwise` and
  `translate_input` for `_flatppl_input`.
- A change to the FlatPPL back end no longer makes ReactiveKernels compile again
  in a checkout. The generated programs are unchanged.

## 0.2.334

- **Fixed, an input was overwritten:** on Julia 1.11 and later, `prepare_into` refuses an
  output array that a dictionary or a set among the inputs holds, as it does on Julia
  1.10. With `t = Dict(:a => a)` as an input and `a` as the output, the call wrote its
  result into `a` without an error.
- **Fixed:** on Julia 1.11 and later, `prepare_workers` takes a kernel that holds a
  dictionary or a set. It stopped with "cannot isolate a captured Ptr{Nothing}".

## 0.2.333

- **New:** a `plate` can stand in an arm of a branch, behind `&&` or `||`, in a loop and in a
  function inside of a kernel: `a > 0 ? sum(plate(x) do v; v * a; end) : 0.0`. It runs only when
  that code runs. Before, such a kernel stopped with a `MethodError` when it was called, also
  for a `plate` in the condition of a branch. JAX, C++, JavaScript and shaders take it too.
  Only a shader refuses a `plate` in the cell of another one there. The documentation of
  `@kernel` says when an arm should be a kernel of its own instead.
- **Fixed:** a function written as `g(s) = sum(plate(x) do v; v * s; end)` inside of a kernel
  uses its own `s`. If the kernel had an input `s` too, it read that one and gave a wrong value
  without an error. The same holds for `g(p) = sum(p)` where `p` is also a `plate`. An `@node`
  in such a function is refused now, as it was in `function g(s) … end`.

## 0.2.332

- **Fixed:** `prepare_data` of a `jax_source` module takes an input declared as a
  vector of named tuples, `rows::Vector{@NamedTuple{a::Int, b::Float64}}`, as a list
  of rows: dicts by field name, or tuples in field order. It raised `KeyError` or
  `TypeError` for both. Columns given in place of the rows raise a `TypeError` that
  says so.
- **Fixed:** data-only code that `prepare_data` runs reads such a vector by row, also
  one that a plate or a scan with named outputs computed there. `rows[i].a`,
  `first(rows)` and a loop over a named scan's outputs could read a field in place of
  a row: a wrong number without a message, or an `IndexError`. Export a module again
  to get the fix.

## 0.2.331

- **Fixed, wrong results** of `jax_source`: a `Bool` matrix times a matrix with infinite or
  `NaN` entries gave `NaN` where Julia gives a number. Export a module again to get this.
  - `B * X` and `X * B` now leave out the entries of `X` that meet only `false`, as `B * x`
    of a vector already did. So do `x' * B`, `x * b'`, `dot(x, B, y)`, ragged rows and
    matrices, and `prepare_data`.
  - The gradient of `sum(sqrt.(B * X))` was `NaN` if a row of `B` is all `false`.
  - `X * b` and `b' * X` with a vector of flags stay `NaN` there, as in Julia. Julia 1.11 and
    1.12 themselves give `NaN` for some of the products of two matrices.
  - The check costs a CPU gradient of such a product about 10 % for one chain and 15 to 25 %
    for eight. On a GPU there is no difference.

## 0.2.330

- **Fixed:** `@kernel` takes a call with keywords on both sides of a `;`, such as
  `f(k = a, b; l = c)` or `sum(abs2, x, init = 0.0; dims = 1)`, as Julia does.
  It stopped with `syntax: invalid syntax ; l = c`.
- **Fixed:** in a local function of a kernel, `p = 2a` before the `;` is an optional
  positional argument, as in Julia. `g(p = 2a; q = 5.0) = …` stopped with
  `syntax: "; q = 5.0" is not a valid function argument name`. `g(p = 2a) = …` took
  `p` as a keyword, so that `g(b)` raised a `MethodError`.
  **Breaking** for a kernel that relied on it: write `g(b)` for `g(p = b)`, or
  declare the keyword, `g(; p = 2a) = …`.

## 0.2.329

- **Fixed:** a `jax_source` module can read the rows of a plate inside a cell when
  every row is as long as a row of that outer cell. An example is `sites[q][j]`
  with `sites = plate(ks) do k; k .* t; end` inside `plate(ts) do t`. The module
  passed one length for all rows where a read takes one per row, and the call
  raised `IndexError: tuple index out of range`. The same holds for such rows
  passed to another plate, and for rows as long as one shared row (`k .* ts[1]`).

## 0.2.328

- `prepare_nonallocating`: a row or column of an input vector, `permutedims(x)`,
  `reshape(x, 1, :)` or `reshape(x, :, 1)`, that several statements read allocates
  nothing when each of them is an elementary dotted expression or a product of dense
  arrays. The statements read the vector itself, also in a gradient. Before, only a row
  read by one statement did; any other allocated its header in every call.

## 0.2.327

- **Fixed:** a C++ gradient was `NaN` where an exponential overflowed that nothing read.
  With `b = exp.(x)` and `c = log.(b)`, `c` is computed from `x`, so that it stays finite.
  The C++ still filled `b`, and the reverse of that loop is `0 * Inf` for an entry above 709.
  `cpp_source` now leaves out such an `exp` or `logistic`, of a number or of each entry of an
  array, once no other statement reads it, as `prepare` does. The values are the same.
  Generate C++ sources again to get this.

## 0.2.326

- **Fixed, wrong results:** in `jax_source`, a store through a view at an index vector,
  `v = view(a, ix); v .+= 1` or `@views a[ix] .+= 1`, checks when the module runs that
  `ix` names no position twice, and raises where it does. In Julia both places of such a
  position are one entry. The module gave other values, without an error. The check is
  made where the store is, once before a loop, and not for an index that the source
  shows to have no repeats, as a range or `sortperm(x)`.
- **Fixed, wrong results:** in `jax_source`, more ways to get a second name of an array
  are known, where that name kept the old values without an error. `b = f(a)` of a helper
  that returns its argument gives `a` the stores into `b`. The kernel is refused where
  `b = get(list, k, c)`, a wrapper such as `Diagonal(a)`, `ntuple(k -> a, Val(2))`, a list
  that a helper builds and then changes, a record with one array in two fields, or a loop
  such as `for k in 2:n; r[k] = r[k-1]; end` leaves an array under a name that no statement
  can give the store.
- **Fixed, wrong results:** in `jax_source`, a list of arrays keeps the lengths of its rows
  after an `if` that replaces one of them or writes into one, `if c; r[1] = 5 .* x; end`.
  `sum(r[1])` then counted only as many entries as the list has rows, `length(r[2])` gave
  all lengths, and `sum(r[2])` raised a Python error.
- **Fixed:** in `jax_source`, a `while` loop that steps its own counter, `k += 1`, and in
  which a local function writes into column `k` translates again, as a `for` loop does. It
  was refused since 0.2.316.
- **Fixed, wrong results:** `jax_source` translates `fill(x, n)` of a vector as the list of
  `n` times that vector, for any `n` that an allocation takes. The module spread the entries
  of `x` over the places instead: a wrong value without an error where `n` is `length(x)`,
  and an error when it ran elsewhere. A function that calls itself is refused with a message,
  instead of a `StackOverflowError`.

## 0.2.325

- **New:** `flatppl_source` translates more plates whose cells read arrays.
  - Every cell can read a matrix of flags or integers that the kernel computes,
    such as `same = rows .== transpose(rows)`.
  - A cell can sum its own block of a packed parameter vector, scan over it,
    return it, or combine it with scalars and with vectors of the same length.
    Before, it could only read single positions of a block.
  - An inner plate can read its cell's vector by position, as in
    `plate(1:1) do e; v[e]; end`, for data and computed vectors, also in a condition
    and if the cells have vectors of different lengths.
- **Fixed, wrong results** of `flatppl_source`: an inner plate that read a tuple of its
  cell, or the `length` of its cell's integer vector, got the values of other cells if it
  had as many entries as the outer plate has cells. Such a tuple now translates, and the
  length of an integer vector is refused there. Write programs with such plates again.
- **Still refused:** an operation on whole blocks if the number of entries that the
  cells select does not follow from an array size, and a scan over blocks of
  different lengths. The error says so. See "FlatPPL vectors per cell".

## 0.2.324

- **Fixed:** the text of `code_expr`, `string(code_expr(kernel))`, is Julia syntax
  for four kinds of program whose text did not parse:
  - a program that checks the arguments of a composed kernel's call. The check
    printed the values the call computes, and a generated name such as
    `##value#1` began a comment. It now holds none of them, as the compiled
    program already did;
  - a program with a chained comparison, `0 <= x <= n`, whose operators printed as
    `Base.:<=`. A chain with an operator that is not Base's is called as a
    function of its own;
  - on Julia 1.10, a program with a pure method called in a lazy branch, which
    captured the method's kernel under a name with a space;
  - a program that holds a `KernelSpec`.
- A `Value` prints a name that Julia cannot read bare as `var"lp.scale"::Float64`.
  A `KernelSpec` prints as `KernelSpec(x, s -> lp; ports = 3, recipes = 4)`, and
  each kernel without inputs as `() -> lp`.

## 0.2.323

- **Fixed, speed:** on a GPU with JAX 0.12.2 or later, which has no Pallas Triton backend, a module
  of `jax_source` runs its `rk_ode_rk45_tol` solves one by one again, and a loop with an early exit
  in one kernel. The module writes its kernels as Triton functions, and the package
  [jax-triton](https://pypi.org/project/jax-triton/) runs them:
  `pip install jax-triton triton`. Without it the solves use Diffrax, with a warning, and the loops
  are XLA's. For 24 plate cells and 64 chains a gradient took 42 ms in Diffrax and takes 11 with
  2 states, 134 and 43 with 5 (RTX 5060 Ti), as fast as with JAX 0.12.1. Compiling takes longer:
  the first call of the 5-state gradient took 6 s and takes 31. A loop of 4,000 steps took 38 ms
  and takes 0.9. Export a module again to get this. Older versions of JAX keep Pallas.

## 0.2.322

- Fixed a wrong result without a message: a `plate` in a `begin` block read a name that the
  block sets from the kernel's inputs, where an input has the same name. In
  `total = begin k = 2.0; sum(plate(v -> v * k, x)) end`, written with a `do` block, it took
  the input `k`. So did `@node`. Without such an input the kernel stopped with an
  `UndefVarError` when it was called. Both work now, also under `let`, where a `plate` was a
  `MethodError`.
- `@kernel` refuses a block that it cannot take apart, for example one that writes into an
  array which the `plate` reads. The message names what needs a line of its own.
- A WebGPU shader can read what another one computed, without a way through JavaScript.
  `run({ …, leave: ["curve"] })` leaves the result `curve` on the device, and `run` or
  `keep` of any module on the same device takes it as an input, also as a shared one.
  Its numbers stand in the order of a Julia array with the items as its last axis, and
  the items of the two shaders need not match. It may be larger than one portion of the
  first run. `curve.destroy()` gives its memory back. For 147 MB on an NVIDIA RTX 5060
  Ti, two shaders took 35 ms in place of 350 ms.
- `wgsl_source` no longer gives each item storage for the inputs in `shared`, which it
  reads where they are. More items run at once: with a shared input of 147 MB, a
  shader took 24 ms in place of 184 ms. A page whose arrays are longer than in the
  example may now have to give `storage`: `failures` is -1 then.
- `wgsl_source` and the device form take lists of vectors of different lengths,
  `Vector{Vector{T}}`, as inputs: one list for all items or one for each. A page gives
  an array of arrays. A kernel can also make such a list with a comprehension or a
  `plate` that has a vector per cell, and join it with `reduce(vcat, cells)`, which
  copies nothing. `prepare_nonallocating` runs a
  method with such a kernel without allocation after the first call.
  `ProceduresDevice.SlotLists` gives `launch!` a list for each slot.
- `wgsl_source` names an input whose type a shader cannot take, in a
  `WGSLEmissionError`. Before, some were a `MethodError` from inside the package.
- `wgsl_precision(kernel, items; want)` tells how far the results of the WebGPU
  shader of a kernel or method are from those of 64 bits, and names the step where
  the digits are lost, such as `ka - ke`. It needs no browser and no graphics card.
- `wgsl_source(…; pairs = true)` computes with pairs of 32-bit numbers: about 14
  digits in place of 7, `exp`, `log`, `sin` and the other functions included. A model
  with two compartments took 18 ms in place of 10 ms on an NVIDIA card, and 2 s to
  compile. `wgsl_precision` has the same keyword.
- `isequal(x, -0.0)` in a WebGPU shader was answered as `isequal(x, 0.0)` in Chrome.
- `sin`, `cos` and `tan` in a WebGPU shader are right to seven digits on an NVIDIA
  card too. Its driver joined the steps that take whole turns off the angle, and
  `sin(39.0)` had a relative error of 7e-5.
- The JavaScript module of `wgsl_source` suits a page that runs the same shader
  again and again. `runner.keep(inputs)` names the inputs that stay on the device,
  so a later run sends only what has changed. `run` takes three more options:
  `results` names the results to read back, `signal` stops a run that a newer one
  replaces, and `milliseconds` is about how long the device computes without a pause.
  The runner keeps its buffers for the next run; `runner.release()` gives the
  device's memory back.
- A long run goes in portions of about 50 ms, so that no browser stops the shader and
  the display goes on. Before, everything that fitted into one buffer ran at once.
- Fixed: the module of a kernel with an input that is also a result, as with
  `want = (:z, :x)` for an input `x`, gave wrong numbers and no failure.
- `run` says when the device is lost, in an error named `DeviceLostError`.
- For 4,000 subjects at 481 times on an NVIDIA RTX 5060 Ti, a second run took 7.7 ms
  instead of 11.1 ms, and 3.0 ms when only the dose is sent and two numbers per
  subject are read back.
  Callers of `run` need no change.
- A WebGPU shader takes random draws: `random_uniform`, `random_normal`,
  `random_gamma`, `random_index`, `random_bool` and those that draw several give
  Julia's numbers for the same key, rounded to 32 bits. `random_fold` makes the key
  of a draw.
- The device form of a method, and so a WebGPU shader, takes `sort`, `sort!`,
  `sortperm`, `median` and `quantile`, products of matrices, also of views and
  reshaped arrays such as `reshape(view(x, 1:4), 2, 2)`, and with
  `LowerTriangular` and `UpperTriangular`, `stack(f(x) for x in xs)`, and a function
  chosen by a number and called at once, as in `(sin, cos)[k](x)`. One item can
  simulate a whole population and give percentiles across its subjects.
- Fixed: `wgsl_source` works on Julia 1.13. There it refused every kernel that makes an
  array or calls a function with keywords, with "the function `memorynew` stays a call".
  Julia handles the keywords of a call differently from 1.11 on.
- Fixed: an item of a shader that needed very much storage, such as an array of 3,000,000
  numbers beside 1,000 items, wrote into the storage of others and gave wrong numbers.
  The whole numbers of 32 bits had wrapped. It gives -1 now.
- Fixed: `x^y` in a shader with `NaN` for `x` or `y` gives what Julia gives, also
  `1.0^NaN == 1.0`. In 0.2.286 it ended the item.
- Fixed: the device form takes `x[r]` with a vector of positions, and `vec` or `reshape`
  of an array it made, with KernelAbstractions 0.10, which compiles for the processor as
  for a graphics card. Base builds an error message there that such a device cannot compile.
- Fixed: a method compiles for a graphics card in Julia when a kernel in it has a `plate`
  over two arrays, or a cell with a branch. On the processor both worked.
- `wgsl_source` refuses a kernel that throws whatever its inputs are. Before, it
  printed a shader in which every item failed.
- `wgsl_source` prints every `plate`: with a number, a tuple or a record per cell,
  a plate in a plate, one over two axes, and one that reads what another has made.
  Before, a plate printed only where its cells went into a sum.
- Arrays of tuples and records work in the device form of a method and in
  `wgsl_source`, from a comprehension, a `plate` or a `scan`. A page gives and gets
  one array for each field. `prepare_nonallocating` runs a method with such a kernel
  without allocation after the first call.
- `wgsl_refusals(kernel, inputs...)` lists every step of a kernel that
  `wgsl_source` refuses, with its code, the line where known, and the reason.
  `wgsl_source` itself stops at the first.
- Fixed: a method stopped with an error where a branch in a cell of a `plate` made an
  array, as `v > 0 ? sum([v, 2v]) : 0.0`.
- Fixed a wrong result without a message: `prepare_nonallocating(procedure)` copied an
  array of a kernel that went into a container for Julia's arrays, such as a
  `Vector{Vector{Float64}}`, a `Dict{Int,Vector{Float64}}` or a field declared as a
  `Vector`, also in a function that the kernel calls. A later write to the array did not
  show there. And `x isa Vector{Float64}` in a kernel's code was false for such an array.
  Julia now runs such a kernel with its own arrays, which it allocates, also where the
  number was right before. The method says so, and why, when it is shown after its first
  call. A shader refuses such a kernel with a message. A list written as `[a, b]` or as a
  comprehension was right and stays as it is.
- `cumsum`, `cumprod` and `accumulate`, also with `dims`, print as a shader, and
  `prepare_nonallocating` runs them without allocation.
- A plate over three or more arrays prints as a shader, and so does a comprehension
  over `zip`.
- `wgsl_refusals` tries a step that reads a view, a reshaped array or a list together
  with the steps that make it, so that these are not listed when they are no obstacle.
- In the device form, a plate gives back what a cell takes of an item's storage before
  the next cell. An item needs the storage of the largest cell and not of all cells: for
  a plate of 50 cells with vectors of 50 numbers, 150 numbers instead of 2,600. Where
  the code does not show what later cells read, the plate gives nothing back.
- Fixed: every item of a WebGPU shader failed when a loop kept an array from pass to
  pass, as `x = f(x)` does in a `Repeat`.
- Fixed: `cumsum`, `cumprod` and `accumulate` with `dims` below 1 fail in the device form,
  as in Julia. Before, they gave back the array as it was.
- `wgsl_source` prints a kernel in which a name may have no value yet, such as a plate
  over two axes that keeps a value along one. An item that reads it without one fails.
- An item of a shader that needs more storage than it has always gives -1. Before, it
  gave another number where that happened inside a kernel.
- An input declared with an abstract type, such as `AbstractVector{Vector{Int64}}`,
  is accepted in the device form as in native Julia. Before, it was a `MethodError`.
- A comprehension in a shader whose cells hold arrays without being vectors of numbers,
  such as a list of lists, is refused. Before, cells could read each other's entries.
- `DeviceGradient` takes vectors of a list and lists beside the parameters, and densities
  that make a list with a comprehension or a `plate`.
- `ProceduresDevice.OnArrays` no longer writes to the vectors of an example list.
- The guide has a page, [WebGPU on your device](../../docs/src/webgpu-timing.md),
  with a button that times one kernel in the reader's browser: as a shader, and
  as WebAssembly on one core and on all of them. The documentation build
  compiles the WebAssembly, with the wasi-sdk that `docs/Artifacts.toml` pins.
- A `for` or `while` that you write in a kernel gives its storage back after each pass, in
  every device form: `prepare_nonallocating`, `prepare_device` and WebGPU. An item needs
  the storage of about one pass, not of all of them. A loop over time steps with three
  numbers in its state took 3,003 numbers for 1,000 steps and now takes 9, and a shader made
  from an example with 10 steps is right for 1,000. What is read later stays, also through
  another name, a tuple or a view. A loop keeps everything, as before, where its code does
  not show what is read later: with a list or a `Ref` of arrays, with a name that only some
  passes give a value, or with a `try` or a function that has a name, as `f = v -> v / i`,
  in the same statement. So does a density whose gradient is taken, and a loop inside of a
  `@traceable` function, until that returns.
- `sum`, `prod`, `maximum`, `minimum`, `extrema` and `mapreduce` of a view, a reshaped array
  or `x'` compile for a graphics card, also when only a run tells how long the view is. The
  largest entry of an empty view ends its item and no other one. A reduction can also go
  along two axes at once, `sum(x; dims = (1, 2))`. On a processor the sum of a view
  takes less time than before, for a large view with gaps about a fifth of it.
- `launch!` on a processor, without a backend, was several times slower than
  `prepare_nonallocating` for each item. Now it takes about the same time, and 1.4 times
  that for a loop in a kernel which has 100 numbers to move and little else to do in each
  pass. A method that keeps values from launch to launch (`keep`) runs as before.
- A `@traceable` function that a kernel calls by its name makes its arrays in the item's
  storage, in the device form and in a WebGPU shader: with `zeros`, a comprehension or
  broadcasting, also in a `plate`, in `f.(x)` and in a `@traceable` function that it
  calls. What a call takes goes back when it returns, except for an array that it
  returns. Before, `prepare_nonallocating` allocated on every call and `wgsl_source`
  refused the kernel. For a function without `@traceable`, the refusal now says what to
  do. Where a method of a `@traceable` function has no such form and takes only a
  `Vector`, Julia runs the kernel with its own arrays, which it allocates.
- A `plate` with a vector per cell can be kept and summed in the same kernel without
  allocation, and in a WebGPU shader.
- `prepare_nonallocating(procedure)` takes a kernel that calls a function which is only for
  Julia's own arrays, as `f(v::Vector{Float64})` or `f(keep::BitVector)`. Julia runs such a
  kernel with its own arrays, which it allocates; the method says so when it is shown.
  A function in `externals` that is only for a `Vector`, such as a gradient prepared
  elsewhere, gets copies as with `OnArrays`, and nothing else is allocated. Before, both
  stopped with a `MethodError`.
- A WebGPU shader takes a reduction inside of another one, as `sum(v -> sum(x .* v), x)`
  or `maximum(v -> sum(x .* v), x)`, also with `do` and three deep. Before, `wgsl_source`
  refused it with "a value of the type `Any`".
- `maximum(abs, x)`, `maximum(abs2, x)`, `reduce(&, x)` and `reduce(|, x)` of no entries
  have Julia's result in the device form and in a shader. Before, the item failed.
- On a graphics card, an error that one item throws ends only that item. `launch!`
  gives it the number -9 in `numbers` (`ProceduresDevice.THREW`), and the other items
  have their results. Before, the launch ended with a `KernelException` that did not
  say which item it was. -9 can also stand for storage that ran out before the error.
  In a WebGPU shader an error has the same number now, in place of -5.
- Fixed: a method and `wgsl_source` stopped with a name that is `not defined` where all
  cells of a `plate` share the condition of a branch and one of its ways makes an array,
  as `a > 2 ? sum([v, 2v]) : v * a` for `v` in the cells.

## 0.2.321

- **Fixed, wrong digits** of `jax_source`: a `Float64` number beside a `Float32` value gives a
  `Float64`, as in Julia. JAX and NumPy give a Python number the type of the array beside it, so the
  module computed `0.1 * x[1]` of an `x::Vector{Float32}` in single precision, and the result was
  off in about the eighth digit. This holds for arithmetic, powers, comparisons, `max` and `clamp`,
  for `sum` and `prod` with a `Float64` `init`, and in `prepare_data`. As in Julia, `pi * x[1]` stays
  a `Float32`, `2pi * x[1]` is a `Float64`, and `pi isa Float64` is false.
  A program with such numbers now computes in double precision, which can take longer. Write
  `0.1f0 * x[1]` to stay in single precision. The numbers in modules without `Float32` values, and
  in those with `float_type = Float32`, do not change. Export a module again to get this.

## 0.2.320

- **Fixed:** `@kernel` finds more of the writes into an array that a statement did not
  make, which it refuses since 0.2.305. It accepted these, and a call changed the
  caller's array, or an array that another statement had made:
  - a write into an entry that a function takes by its index, as in
    `plate(eachindex(X)) do i; f!(X[i]) end`. It was found in `@plate for` and in
    other loops, and now is in a function that `plate`, `scan`, `map`, `sum`,
    `foreach` and their like call on `eachindex(X)`, `axes(X, 1)`, `a:b` or
    `enumerate(X)`;
  - `map(f!, X)` where generated code names `f!` by a `GlobalRef`, or puts in the
    function itself, and `f!(X[lastindex(X)])` or `f!(X[i + 1])` with `lastindex` or
    `+` named by a `GlobalRef` or as `Base.lastindex`.

  Make the array in the statement that writes into it, for example `f!(copy(X[i]))`.
- **Fixed:** `@kernel` accepts a statement that makes its own array in one branch and
  stops with `Base.error(…)` or `Base.throw(…)` in the other, as it does with `error(…)`.

## 0.2.319

- **Faster:** `prepare_nonallocating` of a `scan` whose step makes an array with
  a call on a line of its own, such as `c = copy(xs)` or `z = cumsum(c)`, where
  that line reads only shared values. The line runs once, before the first step,
  and made a new array at every call. It now fills the same one again. So does
  such a line in a first step that runs before the loop, as with `init = 0` and
  a `Float64` carry. The values a call returns do not change. If the scan
  collects such arrays, the next call can overwrite them, as it already could
  for a dotted call such as `c = 2 .* xs`. Copy a result before you pass it to a
  later call of the same kernel or keep it past one.

## 0.2.318

- **Fixed:** a statement of a `@kernel` can define a local function whose parameter
  has the name of a kernel input. After `g(c) = c + 1.0`, or the same as
  `function g(c) … end`, the statement no longer read the input `c`, so `g(c)`
  stopped with ``UndefVarError: `c` not defined``. **Where the module has a global
  `c`, the kernel used the global's value instead and returned a wrong result
  without an error.** Only the function's own body now takes the name as the
  parameter. The same holds for keyword and slurped parameters (`c...`), names
  after `where`, and `g = function (c) … end`.
- **Fixed:** a local function with a return type, `g(c)::Float64 = c + 1.0`, has its
  parameters to itself too. They were read as inputs of the statement, so a
  parameter named like the statement's result made the statement depend on itself.
- A return type of a local function may be a kernel input in both forms, as in
  Julia, where it is evaluated in the function's body. `function g(x)::T … end` was
  refused; a parameter's type (`x::T`) still is.

## 0.2.317

- **Fixed, wrong results** of `jax_source`, where the module gave a number and Julia another one
  or an error. Export a module again to get this.
  - A row number outside a list of rows raises. `x[4]` of three rows gave the numbers of
    another row, in the value and in the gradient.
  - A local with a declared type converts every value it is given: `k::Int = 0.5` raises, and
    `a::Float32 = x` rounds. So do the entries of `Int[a, b]` and of a typed comprehension.
  - `sum` and `prod` of a generator without elements raise, as `sum(x[i] for i in 1:0)` does in
    Julia. They gave 0 and 1. With `init` they give `init`.
  - `prepare_data` checks the number of axes of an input that it does not return. A vector given
    for a matrix of which it needs only `sum(M)` gave a number.
- **Fixed, an error for a valid program:** `reduce(vcat, cells)` over rows that an index selects
  (`x[i]` for `i` in `which`) raised unless they had as many entries as the whole input.
- `prepare_data` finds where the entries of joined rows are, also for rows whose lengths follow
  from several inputs. The module searched for them at every call.
- A branch on data runs only the arm that each cell takes also where the condition has a name,
  `censored = y <= lo`.
- `prepare_data` computes the data-only part of a statement or of a plate's cell that also reads
  a parameter, such as `loggamma.(y .+ 1)` in a Poisson likelihood. The functions computed it at
  every call. The part is one more input of theirs, `total_data1` for a statement `total = ...`,
  which `prepare_data` returns with the others.
- A plate over rows of different lengths that sums an inner plate runs only the entries that
  exist, also where the cell computes numbers of its row first, `mu = a + b * w`. Such a
  statement made every row as long as the longest.
- **Fixed:** with JAX 0.12.2, which removed Pallas' Triton backend, a module of `jax_source` ran
  every ODE solve in Diffrax without saying so. On a CPU, Float32 solves of `rk_ode_rk45_tol` run
  one by one again, which they need for very short steps. On a CUDA device the module now warns:
  solves there run in Diffrax, which is slower. JAX 0.12.1 still has the backend.
- **Faster** modules of `jax_source`. Export a module again to get this.
  - A loop that stores a recurrence, `y[t] = a * y[t - 1] + x[t]`, or a value that it carries,
    `s = a * s + x[t]; y[t] = s`, no longer carries the whole array. The time of its gradient grew
    with the square of the length: with 20,000 steps it took 61 ms and takes 0.05.
  - `prepare_data` lays out a list of data matrices for a plate that multiplies each of them,
    `X * beta`, if they have one number of columns. Every call looked up all their entries.
  - On a CPU, 16 or more Float64 solves of `rk_ode_rk45_tol` side by side (plate cells times
    vmapped chains) run one by one instead of in Diffrax's joint loop. For 64 solves with 4 states
    a value took 15.8 ms and takes 2.7, a gradient 17.6 and 4.9. With 5 cells and 64 chains, 2
    states, the gradient took 30 ms and takes 13. The last digits can change, and compiling takes
    longer. So systems with more than 300 numbers, states times (1 + states +
    inputs), stay in Diffrax, and `RK_JAX_ODE_KERNEL=off` keeps all of them there.

## 0.2.316

- **Fixed, wrong results:** in `jax_source`, more stores through a second name of
  an array reach it, where the other name kept the old values without an error.
  One array may be given to a `@traceable` function for two arguments, also as a
  view, a row of a list or a keyword: `f!(a, a)`, `v = view(a, :, 1); f!(v, a)`,
  `f!(a; v = a)`, and `f!(a)` where `f!(a; v = a)` is the definition. A store into
  what a local function returns reaches the array it came from,
  `f = k -> view(a, :, k); b = f(1); b .+= 1`. A loop over `zip(a, x)` whose body
  writes into `a` through another name of it takes each element as the passes
  before left it.
- **Fixed, wrong results:** in `jax_source`, a call that writes into an array and
  gives its result to the name it wrote through, `b = a; b = f!(b)`, hands the
  store on to the other names of the array. They took the result of the call.
- **Fixed, wrong results:** in `jax_source`, `b = dropdims(a; dims = 2)`, and
  `b = real(a)` and `b = conj(a)` of real numbers, are names of `a` that a store
  reaches.
- **Fixed, wrong results:** in `jax_source`, a local function that reads an array
  which an argument of its call writes reads what that argument leaves:
  `f = i -> a[1] + i; f(g!(a))`.
- **Fixed, wrong results:** in `jax_source`, a call gives the function the array as
  a later argument leaves it, `f(a, g!(a))`, `a .* 2 .+ g!(a)` and `a .+= g!(a)`; the
  index of `a[k[1]] += g!(k)` is the one before the call; and what
  a `@traceable` function wrote reaches the other names of the array where the call
  has it under another name, in a record or as an argument: `h = g!; h(a)`,
  `o.f(a)`, `apply(g!, a)`.
- **Fixed, wrong results:** in `jax_source`, `u = r[2]` stays a name of the array `a`
  of `r = [b, a]` when `r[2]` gets another array: `u .+= 1` reaches `a`.
- **Breaking:** `jax_source` refuses the reading of an array after a store that it
  cannot give to that name, where it gave the old values:
  - `map` with a function that writes into the rows of a list that holds one array
    twice, and a list that a store, a loop or a function made hold one array twice,
    `r[2:3] = r[1:2]` or `for k in 1:2; r[k] = a; end`, or a store at `r[end]` of
    `r = [a, a]`;
  - a local function that is given one array under two names and writes into it, or
    the entries of a list in turn where two of them may be one array
    (`[a, vec(a)]`, two views of one column);
  - a `@traceable` function that is given a list or a record which holds one array
    twice, and writes one of the two and reads the other;
  - a keyword argument that a function returns, `b = f(x; v = a); b .+= 1`;
  - a local function that writes into a field of its argument, `o -> (v = o.p;
    v .+= 1)`, where that field is read afterwards;
  - a call whose arguments may share an array but need not,
    `f!(a, flag ? a : copy(a))`;
  - an array that a function without a name of its own wrote, however the call has
    it: `g = f`, `o.f` of a record, also `o.f(o.p)`, `g = make(2.0)`, one that
    another function is given, or `(w -> …)(a)`.

  A few of these gave right values before, such as a `while` loop with a counter
  `k` of its own in which a local function writes into column `k`;
  `for k in 1:n` translates. Give the function a `copy`, or define it with
  `@traceable`; the message says which.
- In `jax_source`, `pairs` of a vector or of a list, writes into the rows that
  `zip` hands out, `zip(eachindex(a), x)`, `zip(1:n, x)` and `enumerate(2 .* x)`
  translate, and so does a local function that writes into a new array which
  `sum(k -> f(a[:, k]), 1:n)` gives it.
- In `jax_source`, a name that a loop's body declares `local` is another one than
  that outside the loop, also where stores are handed to the names of an array. A
  store that the outer name lacks, and that the body cannot give it, is refused:
  `b = a; for k in 1:2; local b = copy(a); a .+= 1; end; sum(b)`.

## 0.2.315

- **Fixed, wrong results:** the portable runtime of `cpp_source` could write a result over
  an array that a later statement still read. With `a = x .* 1.0`, `b = exp.(a)` and
  `c = log.(b)`, `c` is computed from `a`, as in Julia, so that it stays finite where
  `exp.(a)` does not. But `exp.(a)` had already replaced the entries of `a`, and `sum(c)`
  gave `sum(exp.(x))`, without an error. `log1p.(b)` and the other compositions that are
  computed in a stable form had the same fault, also in the cells of a plate and in a
  called kernel, and gradients were wrong with them. Such an array now keeps its entries.
  The default runtime was not affected.
  Generate portable sources again to get this.

## 0.2.314

- `flatppl_source` translates a plate over the rows of a cell that reads integers, such
  as counts in a `Vector{Vector{Int}}` beside one linear predictor per row. Before, it
  stopped with `unaligned ragged inputs`. One integer per cell, such as a number of
  trials, works too, and so do dotted calls such as `eta .* y`.
- A plate over the rows of a cell can read only data and scalars, for example counts with
  one rate per group. Before, it needed a computed vector in the cell.
- `flatppl_segments` packs integer vectors of which some are empty, with the start marker
  2 that real vectors already had. Before, it refused them. A vector of positions, as in
  `z[g]`, still needs an entry in every cell.

## 0.2.313

- **Faster:** a prepared cell (`plate_cell`, `plate_partition`) with bound data
  no longer repeats, at every evaluation, work that reads bound data alone.
  Preparation computes it once at every position, as it does for the whole
  kernel, and the cell reads its own position's value. This also holds for
  `prepare!` with a cache and for `prepare_nonallocating`. Preparing the cell
  therefore does more work than before. If that work throws at any position,
  the cell stays as it was, so an error of a position that the cell does not
  read is still not raised.

## 0.2.312

- **Fixed, wrong results** of `jax_source`. Export a module again to get this.
  `prepare_data` computed with another number than it was given where the kernel declares an
  integer or `Bool`. It cut 1.5 off to 1 in arrays and most scalars, used 1.5 for other
  scalars and for fields of records, and read 300 in an array of `UInt8` as 44. It now raises
  a `ValueError` that names the entry, `` `cfg.m` is 1.5, which Int64 does not hold ``. The
  text `"0"` for a `Bool`, which was true, raises as well. A single number or a list entry out
  of range, such as -1 for a `UInt8`, raised an `OverflowError` without a name and now raises
  this `ValueError`. Casts that keep the number remain: whole floats, other widths, and 0 or 1
  for a `Bool`.

## 0.2.311

- **Fixed:** a script can again give a variable the name of a kernel's input when
  Base or a loaded package exports that name, as in `schedule = ...` after a
  kernel of `schedule`. Since 0.2.305, on Julia 1.10 and 1.11, it could fail with
  "cannot assign a value to imported variable Base.schedule".

## 0.2.310

- **Added:** `flatppl_source` translates a local with a declared type, such as
  `z::Float64 = 2x`, in an `if` arm or a `let` of a kernel. The type holds for every
  assignment to that name, as in Julia. An integer becomes the same real number. A
  conversion that would change the value is refused, as before. The `logpdf` of the
  Gumbel law is written this way and now translates.

## 0.2.309

- **Fixed:** `prepare_nonallocating` did not return, or ended in a `StackOverflowError`,
  for a kernel that calls a `@traceable` function which calls itself with a larger
  argument type every time, such as
  `nest(x, acc, n) = n == 0 ? sum(x) : nest(x, (n, acc), n - 1)`. Past the first few calls
  the recursion now runs as written, and can allocate. The same holds after 32 calls that
  count up in a type (`Val(1)`, `Val(2)`, …). A recursion that takes a tuple apart still
  reuses the arrays of every call.

## 0.2.308

- **Added:** `rk_cholesky_lower(A, failure)` throws the exception `failure` where
  `A` has no factor. With a `ReactiveKernels.FactorizationFailure`, a sampler can
  reject a point at which a covariance loses its factor to rounding, instead of
  stopping the fit: ReactiveKernelsPPL's sampler targets answer `-Inf`, the
  `rejecting` functions of a `jax_source` module `-inf`, and the portable C++
  runtime returns status 11. `rk_cholesky_lower(A)` still throws a
  `PosDefException`, and a matrix that is not square is still an `ArgumentError`.
- **Added:** `jax_requirements(source)` lists the Python packages a `jax_source`
  module needs, as `pip` takes them. A module that can report a numerical failure
  through `checkify` refuses to import on a released JAX, and its first requirement
  is then the commit of our JAX fork that it runs on. The import error names the same requirement.
- **Added:** `cpp_wasm_runtime()` returns the JavaScript every module of
  `cpp_wasm_bindings` contains, without the layout of any entry. Its
  `bind(exports, entries)` takes the layout as data. The generated modules' `bind`
  takes it too, as an optional second argument.
- **Added:** `cpp_library(source)` compiles the text of `cpp_source` into a shared
  library and returns its path. A source with a gradient goes through Enzyme's pass,
  with the passes and optimization the documentation asks for. `cpp_library_tools()`
  finds clang, `opt` and Enzyme's plugin, and a failed build is a `CppBuildError` with
  the programs' output. See
  [Compile C++ entries into a library](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-library).
- **Fixed:** `merge` and `compose` refused two kernels that compute one name by the same
  statement if that statement calls a macro, such as `y = @. exp(x) + 1`. The macro call's
  line number counted as a difference.
- **Fixed:** error messages quote a statement with a macro call without its file and line
  in front of the call.
- The test suite builds its C++ gradients with it. 61 test files had spelled out the
  compiler calls, in variants that left out a pass or the last optimization.

## 0.2.307

- **Fixed:** a C++ gradient entry (`name_gradient`) returns a nonzero status, keeps
  the value and zeroes the derivatives when a `derivative_rule` fails in the
  gradient alone. It could return 0 with a gradient that lacked the rule's part, or
  with zeros for the value and the gradient. Three failures were not reported: the
  rule's reverse refuses its inputs, for example an index outside an array (status
  3); no memory (5); and an input without a cotangent that Enzyme does not see is
  constant, such as `ones(length(q))` computed by the program (1). Pass such an
  array to the program as an input. This holds as well beside a rule whose primal
  cannot fail, such as `tanh(x)`, and for a gradient that a rule's reverse calls.

## 0.2.306

- `flatppl_source` translates more calls in an arm of a condition: `logaddexp`,
  `logsumexp` of a vector and `promote` of scalars. With DistributionKernels
  0.1.46 this includes the check of a parameter that depends on the trial point.
  A plate can then select a checked law per row, or hold zero-inflated counts.
  The arm that is not selected adds no value and no NaN derivative.
- New: `ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(f)) = true`, privately
  `ReactiveKernels._flatppl_valid_in_arm`. A package declares with it that an
  arm can use its `translate_call` translation of `f`. That translation receives
  1 for every number where the arm is not selected. Without the declaration an
  arm still refuses it.
- `flatppl_source` translates the negative of an integer, as in `x[n + -k]`.

## 0.2.305

- **Breaking:** `@kernel` refuses a statement that writes into an array it did
  not make: another statement's, an input of the kernel, or one that comes from
  outside a scan step or a plate cell. A scan step that writes into its carry is
  one of them. A write into another statement's array could give a wrong number
  without a message, and a write into an input changed the caller's array in
  native Julia, while `cpp_source` refused it. In a step with `buf = copy(w)` and
  `s = begin buf[1] += item; sum(buf) end`, `buf` was made once for all steps, so
  the second step found the first one's change: `[4.0, 11.0]` where the loop
  gives `[4.0, 10.0]`. Plates did this too, and so do modules that `js_source`
  wrote; for scans, those of 0.2.300 and later. The message names the statement
  and the array.

  **What to change:** make the array and write into it in one statement, for
  example `s = begin buf = copy(w); buf[1] += item; sum(buf) end`.
  [Core constraints](../../CONTRIBUTING.md) now states the rule and which package
  generates code that writes.

  A write is `a[i] = v`, `a.x = v`, `a .= v` or a call `f!(a, …)`, on any path
  through the statement. A call `f!(x, a)` of your own that only reads `x` is
  refused too where `x` is not declared as a number: put it into a function whose
  name has no `!`. The guide's [first page](../../docs/src/index.md) names the writes that
  are not found, such as those of a function without `!` in its name.

## 0.2.304

- **Breaking:** the JavaScript back end is now a package of its own,
  `ReactiveKernelsJS` under `packages/`. Add it to your project and write
  `using ReactiveKernelsJS` before `js_source`, `js_run` or `js_driver`. Without
  it, they stop with an error that says so.
- **Breaking:** the private names of the JavaScript back end are gone from
  ReactiveKernels. Use the declared ones of `ReactiveKernelsJS`, such as
  `translate_call` for `_js_function_call` and `default_node` for
  `_js_default_node`.
- A change to the JavaScript back end no longer makes ReactiveKernels compile
  again in a checkout.
- `ReactiveKernels.jax_driver` prints the loop that drives a cut method in
  Python, as `js_driver` does in JavaScript.
  `ReactiveKernels.ProceduresJAX.jax_driver` is the same function.
- `ReactiveKernels.data_split(spec; data, have, want, types, keep)` splits a
  kernel around its data inputs, as `cpp_data_split` does, without asking a back
  end: it reads the Julia code of each statement. It returns a
  `ReactiveKernels.DataSplit`, and `CppDataSplit` is now another name for that type.
- `ReactiveKernels.Emission` declares what a back end answers when it judges such
  a split by rules of its own: `SplitJudge` and five functions, `split_input!`,
  `split_read!`, `split_prepares`, `split_bind!` and `split_type`.
- **Added:** `ReactiveKernelsFlatPPL.input_parts` and
  `ReactiveKernelsFlatPPL.is_field_name`, for a package that writes the data of
  a `flatppl_source` program. The first returns the parts of an input that the
  program holds as a record, or `nothing`. The second tells whether FlatPPL can
  spell the name of a part. No generated program changes.

## 0.2.303

- **Faster:** `cpp_source` writes these as plain C++ would be written.
  - Matrix products (`A * B`, `A' * B`, `A * B'`, `x' * A`) and a triangle times a
    vector (`LowerTriangular(A) * x`) call Eigen, as `A * x` did.
  - `x .^ 3` and `x .^ -2` multiply instead of calling `pow`.
  - `sum(x)` of 16 or more floats keeps eight running totals.
  - Comprehensions over one range or vector, slices `x[a:b]`, and `y .= f.(y, x)`
    skip a fill, a copy or a bounds check that nothing needs.
  - What a scan's steps share, such as `x[index]` of two inputs, is computed once
    ahead of the scan.
  - Dotted calls check the lengths of their operands once, ahead of the loop, and
    no longer at every entry.
- **Changed, by rounding:** `sum` and the products above can differ from 0.2.296 in
  the last digits, as they can from Julia. `x .^ 3` and `x .^ -2` now equal Julia's.
- **Changed, for builds:** a source with one of these products includes
  `<Eigen/Core>`, as one with `A * x` does. Without Eigen, define
  `RK_CPP_MATVEC_LOOP` for plain loops or `RK_CPP_MATVEC_BLAS` for a BLAS library.
- **Fixed, wrong results:** the C++ gradient of your own `derivative_rule` could be
  wrong, or crash, if only the rule's reverse reads one of its inputs, for example a
  count the value does not need, or an array of which the value needs only the size.
  The compiler passed an arbitrary value for it.

## 0.2.302

- **Fixed, wrong results** of `jax_source`. Export a module again to get this.
  - `Diagonal(w) * r` gave `NaN` where a weight of zero met an infinite entry of another row.
    Julia multiplies each entry by its own weight, and so does the module now.
  - `prepare_data` cut numbers off where Julia throws: `Int(0.5)`, `Int32(2e10)`, `Bool(2.0)`,
    and a store of 0.5 into an array of integers.
- Modules of `jax_source` are faster. Export a module again to get this.
  - Loops: `for t in 2:n` with independent steps, a step that reads or updates its own entry
    (`y[t] += v`), a step that writes with dots (`A[:, j] .= v`), and an array filled through
    a view run their steps side by side.
  - Generators: `sum(x[i] * y[i] for i in eachindex(x))` no longer looks up each entry.
  - Indices: a mask that is data is searched once, by `prepare_data`. `r = 2:n; x[r]` is a
    slice. Indices from `eachindex`, `axes` and `1:n` in a scan or plate are checked while JAX
    traces. `counts[f(x)] += v` computes `f(x)` once.
  - Rows: windows and groups given by a vector of offsets are as wide as the widest one, and
    a column of a matrix per cell is as long as its rows. Ragged cells that call `loggamma`,
    `sin`, `erf` and similar functions run side by side.
  - Scans: work that every step repeats runs once, before the scan.
  - Matrices: `Diagonal` scales rows or columns, and longer products are multiplied in the
    order that Julia chooses.
  - `prepare_data` translates `A .= x`, `A[:, j] .= x` and writes through views, so statements
    with them leave the JAX functions.
- The last digits can differ from older modules: products of three or more matrices follow
  Julia's order, and `prepare_data` computes `x^3` as `x * x * x`, as Julia does.

## 0.2.301

- `jax_source` and `cpp_source` of a loop whose body assigns the loop's own
  variable. In Julia each pass binds the variable anew, and
  `for i in a, j in b` binds both `i` and `j` anew in every pass. JAX kept an
  assigned `i` for the next `j`, so its numbers were wrong without an error;
  C++ did not compile, or was wrong too for a pattern such as
  `for (i, v) in enumerate(x), j in b`. Both now give the numbers of `prepare`,
  also with `break` and with inner ranges that read `i`.
- `jax_source` of a loop whose body declares a name `local` that another
  variable outside the loop has too: the outer one keeps its value. It took the
  value of the last pass, also in loops over data that is known before the
  kernel runs.
- A loop that does neither is printed as before.

## 0.2.300

- **Faster:** `js_source` modules no longer repeat work whose size grows with the
  data, and no longer build arrays only to read them once. Export a module again
  to get this. No call changes.
  - Work in a scan step that reads only shared values, such as `mu[rows]`, runs
    once before the loop. It ran at every step.
  - `reshape(x, m, n) * v` and `X' * v` read `x` and `X` where they are. A matrix
    is built only where something else reads one.
  - A `for` loop over a range, and `sum(f(i) for i in 1:n)`, create no array per
    pass.
  - Work on shared values inside a branch of a plate or scan, such as
    `x > 0 ? shape * log(rate) - rate * x : -Inf`, runs when a row first takes
    the branch, not for every row. A branch that no row takes still runs nothing
    and raises nothing.
  - Matrix products, `sum`, `maximum`, `minimum` and `dot` of matrices, and the
    checks of array inputs take fewer steps.
- **Faster:** `flatppl_source` text for two forms. Emit the text again to get this.
  - A scan whose step sums over its own history, such as
    `sum(phi[k] * earlier[p+t-k] for k in 1:p; init = 0.0)`, keeps only the
    values the sum reads. It carried the whole path through every step, so the
    work grew with the square of the number of steps.
  - Work on shared values inside a branch of a plate is written once, under one
    condition for all rows (`lany`). It was written once per row.

## 0.2.299

- The host reads the runtime checks of a `jax_source` module less often on a
  GPU. Each check was a conditional of its own, whose outcome the host read at
  every step of a loop. The checks in one straight run of a function's code are
  now one conditional. 64 gradient steps of a small density with seven checks
  (512 chains, RTX 5060 Ti) take 11.4 ms instead of 14.3 ms, and 9.5 ms without
  any checks. Results do not change. Checks of different functions are still
  read separately, so a program of many small functions gains little: a sampler's
  warm-up round went from 24 conditionals to 18, and its time did not change.
  If several of these checks fail, the error is now always that of the first
  one, as in Julia. Before, JAX reported them in no fixed order. The code
  between a failed check and the end of its run still computes. A check is
  reported before a call that can fail itself and before a loop whose number of
  steps depends on values. Without `jax.jit`, reading an element of an array
  without entries now raises JAX's `IndexError`, as it does under `jax.jit`, and
  no longer a `BoundsError`. A helper's `n < 50 || throw(...)` was a branch around
  its check, and is now only the check, gathered like the others. This holds for
  the default `runtime_checks = :raise`; the text of the other modes is the same
  as before. Export a module again to get this.

## 0.2.298

- **Fixed:** `jax_source(spec; data)` failed with a `MethodError` in
  `_host_function_call` where the data preparation calls a `@traceable` function with
  a variable number of arguments, `total(args::Vararg{Any,N}) where {N} = ...`. It
  failed since commit `2393c13a3` of 0.2.288.

## 0.2.297

- **Fixed:** a `js_source` module could return a wrong number, without an error,
  for a tuple, a predicate such as `<(d)` or a view that is stored in a variable.
  It read the values the tuple was built from again at each use, so a later
  assignment or store changed the tuple. This swap gave `[2.0, 2.0]` for
  `[1.0, 2.0]`:

  ```julia
  t = (x[1], x[2])
  x[1] = t[2]
  x[2] = t[1]
  ```
- **Fixed:** a `js_source` module raises the error of an operand that JavaScript
  would skip or that nothing reads. Before, it returned a value:
  - `ifelse(x > 0, log(x), 0.0)` gave `0.0` for `x = -1`. Julia computes both
    values and raises a `DomainError`. The same held for `&`, `|`,
    `something(a, b)` and the dotted forms. Write `x > 0 ? log(x) : 0.0` to
    compute one value only.
  - `x .+ sqrt(s)` gave an empty vector for an empty `x` and `s = -1`.
  - A helper that computes `log(x)` without using it, and `zero(log(x))`,
    ignored the error.
- Export a module again to get both fixes.
- A broadcast in a `js_source` module computes the numbers it reads once.
  `w ./ sum(w)` computed the sum again for every entry.

## 0.2.296

- **Added:** a function of a `jax_source` module takes a named-tuple input as a `dict` by
  field name, `f(x, {"scale": 0.7, "w": w})`, at any depth and in any order. Before, only
  a tuple in field order worked, `f(x, (0.7, w))`, and a dict stopped with `KeyError: 0`.
  The tuple still works. A named tuple that a module function returns is a dict, so it can
  now be passed back in.
- **Changed:** a missing or unknown field name, or a tuple of another length, is a
  `ValueError` that lists the fields. This is new for the functions, and for the named
  tuples `prepare_data` takes: it ignored an unknown name, and a missing one was a
  `KeyError`.

## 0.2.295

- `flatppl_source` translates one small vector per row, such as the mixture weights
  `vcat.(1 .- w, w)` or `vcat(1 - p, p)` within a plate. A helper of your own that
  returns a vector can be called with a dot as well, and so can a function of
  such rows, as in `sum.(rows)`.
- It also translates `copy(x)`, `Vector(x)` and `Array(x)` of an array. The values
  are those of `x`, and a helper that receives the copy is selected by its Julia
  type, for example `Vector` for the copy of a view.

## 0.2.294

- Requires RuntimeGeneratedFunctions 0.5.27; before, any 0.5 version was accepted.
  An environment that holds an older one is now refused when it resolves. With the
  older versions:
  - **Wrong values without an error, 0.5.19 to 0.5.26:** two kernels that differ only
    in literals that print alike shared one program. After a kernel with `x + 0.1f0`,
    the same kernel with `x + 0.1` returned the first one's value.
  - A kernel with an argument or a value named `id`, `argnames` or `cache_tag` did not
    compile, up to 0.5.26.
  - ReactiveKernels did not load, up to 0.5.12.

## 0.2.293

- **Fixed:** `prepare` did not return for a kernel that calls a function which calls
  itself with a larger argument type every time, such as
  `nest(x, acc, n) = n == 0 ? sum(x) : nest(x, (n, acc), n - 1)`. The type-stability check
  followed that recursion for ever. It now checks the first few calls, whose findings name
  the same source as any later one. A recursion that takes a tuple apart is still checked to
  its end.

## 0.2.292

- **Fixed, wrong results:** a local function of a `jax_source` module reads the variables
  around it when it is called, as in Julia. It used their values from where it was made,
  without an error: `c = x[1]; f = y -> y * c; c = 10 * x[2]; f(3.0)` read `x[1]`. The same
  held for an entry stored into an array it reads (`a[1] = 9.0`), for `a .= x`, for a store
  through another name of the array, and for `sum(f, x)`, `map(f, x)` and `f.(x)`.
  `prepare_data` had the fault for `a .= x`, another name and `map(f, x)`. Export a module
  again to get this.
  - Refused now, with the name of the variable, where the function cannot be given the new
    value: another variable of that name hides the one it reads, the call that receives the
    function writes the array it reads, or the function is part of another value
    (`Base.Fix2(f, 2.0)`). These gave the old value.
  - So is a local function that assigns a variable which the code around it assigns only
    later. It is one variable in Julia, and the module had two.
- A function written where it is called, `(y -> y * c)(3.0)`, has a translation.

## 0.2.291

- **Fixed, wrong results:** nine kinds of programs of `jax_source` gave other numbers than
  Julia, or a number where Julia throws. Export a module again to get this.
  - A count is an integer. `[sum(g[i] == k for i in eachindex(g)) for k in 1:K]` gave 0 or 1,
    and a sum of `Int8` wrapped around at 127.
  - `dot` and matrix products of two `Bool` arrays gave 0 or 1 instead of the count.
  - A loop over a ragged row whose local starts as `s = 0` cut the sum to an integer at every
    step. Over a vector JAX refused the module. The local now has the type the loop gives it.
  - `prepare_data` changed an array that Julia had copied: two columns swapped through
    `tmp = B[:, 1]` became equal. `permutedims`, `collect`, `Matrix(B)` and `Float64.(B)` are
    copies too.
  - `prepare_data` lost a store through a second name of an array, as in
    `v = view(B, :, j); v[i] = x`, which left `B` as it was.
  - `all` of an empty ragged row was false where another row has entries. `maximum`, `minimum`,
    `first` and `last` of an empty row, `dot` of rows of unequal length and a scan that reads
    its history before the start now raise, as in Julia.
  - `maximum` and `minimum` of a generator in `prepare_data` could lose a `NaN`.
  - `log(last(beta_inc(a, b, x)))` was `-Inf` far in the upper tail.
  - `false * x` is zero for an infinite or `NaN` `x`. `sum((y .== 0) .* log.(p))` was `NaN`
    where a masked `p` is zero, and so was its gradient.
- `jax_source` refuses a loop that asks for the type of a local (`s isa Int`) which the loop
  itself changes from an integer to a float.
- `prepare_data` code that writes to an array through a name that is a second name in only
  one branch, through an adjoint, or by `sort!` of a view is refused. It gave a wrong number.

## 0.2.290

- **Fixed, wrong results:** five kinds of programs of `cpp_source` gave other
  numbers than Julia.
  - A Bool times a float that is infinite or NaN gave NaN. As in Julia, `false * x`
    is now zero, so `sum((y .== 0) .* log.(p))` leaves out the entries where `p`
    is 0 and `y` is not. `false + -0.0` stays `-0.0`. Complex numbers follow the
    same rule.
  - `a * b * x` and `a + b + x` of numbers of several types used the widest type
    from the start. Each step now has the type of its two operands, so two `Int32`
    wrap before they meet an `Int64`, as in Julia.
  - A loop over `zip(y, ...)`, or over `enumerate(y)` with one name for the pair,
    did not see what its body wrote into `y`.
  - A loop over a vector of tuples or complex numbers read an entry again after its
    body had written it. Julia keeps the value it read first.
  - `b[f(s)] += v` called `f` twice, which showed where `f` changes `s`. It now calls
    it once.
- **Fixed:** in the default runtime of `cpp_source`, a loop whose body assigns the
  name of the array it runs over, as in `for v in y; y = y .+ 1.0; end`, read
  freed memory. The loop now reads a copy. It is refused where the body also
  writes entries of that array. The portable runtime was not affected.

## 0.2.289

- `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` of a matrix with
  `dims = 1` or `dims = 2` translate to JAX, C++, WebAssembly and JavaScript, and
  work in the device form of a method. The positions are `CartesianIndex`es, as in
  Julia: `getindex.(vec(at), 2)` and `B[at]` read them. `argmin`, `findmin` and
  `findmax` of a vector translate to JAX and C++ too, where they were refused.
- `prepare_nonallocating` keeps the storage of these six functions, positions
  included. Before, each call allocated their results.
- The device form takes `sum`, `prod`, `maximum` and `minimum` along `dims`.
- In the device form, an array that a kernel makes out of numbers alone stands in
  the arena too: `[a, b]`, `Float64[a, b]`, `[a b; c d]`, `zeros(n)`, `ones(n)`,
  `fill(a, n)`, `vcat(1, x)` and a dotted call over ranges. Each call allocated
  it before, although a method prepared with `prepare_nonallocating` should not,
  and `wgsl_source` refused such a kernel.
- A kernel that calls a kernel with a comprehension in it works in the device form
  and in `wgsl_source`. Both stopped with an `UndefVarError` before when the called
  kernel names its inputs differently.
- `wgsl_source` prints `vcat` of vectors with different element types, and names
  the problem where an item chooses between arrays of different types. Both
  stopped with an error about a missing field.
- `js_source` translates `vcat` with a `BitVector`, such as `vcat(x .> 0, y .> 0)`.
- `DeviceGradient` takes arrays, and tuples and named tuples of them, after the
  parameters, one value per item: `slope(q, control)`. They are constants of the
  derivative. A density that writes into one is refused.
- `prepare_device(…; keep = (; q = zeros(3)))` keeps named values in the items'
  storage from one launch to the next. `method.kept.q` stands for the value among
  the inputs and the results of `launch!`, `keep!` sets it and `kept` reads it.
- A method cut at a gradient (`cut_at`) copies less between the gradients: it
  keeps its arrays in the items' storage, and none that no later step reads. For
  an HMC transition with 100 parameters, a launch copies 3.2 kB per chain instead
  of 8.9 kB, and 40,000 chains on an RTX 5060 Ti take 71 ms instead of 121 ms.
- A `Shared` array inside a tuple that a method's kernels hand on stays shared.
  Before, every item got a copy.
- `launch!(backend, method, …)` runs on the KernelAbstractions backend you name.
  `launch!(CPU(), …)` runs the kernel of a GPU on the threads of the CPU.
- `storage_bound(procedure, inputs…)` works out the storage an item can need from
  the steps, for every branch of the method and any number of passes.
  `storage_needed` still measures one run.
- `random_uniforms`, `random_normals` and `random_gammas` draw into an item's
  storage in the device form, as a call of a method and inside a kernel. Before,
  they allocated a vector on every call, which a GPU refuses.
- The guide has a page on this form, "Methods for many items at once".
- **Fixed, wrong results:** `merge` and `compose` did not notice that a name has
  two computations when a kernel came from an object, as `extract(object; want = :y)`
  or `object.y` gives it. They used one and ignored the other. They refuse it now,
  as for any other kernel.
- **Fixed, wrong results:** a `scan` in a program of `prepare_nonallocating` could
  give other numbers than in `prepare`. Affected is a step that calls a
  `@traceable` helper with a loop in it, passes it an expression or a field of the
  state, as in `t = damped(s .* 0.5, n)` or `damped(s.a, n)`, and keeps the array
  it returns as the next state or as an output. The next step could then write over
  that array while it was still read. Versions 0.2.281 to 0.2.288 have this
  error, and earlier ones may have it too. A call with plain names, as in
  `damped(s, n)`, was right there.
- `cpp_source` translates arrays with three axes inside a kernel, in both
  runtimes: `zeros(m, n, k)`, comprehensions, `reshape`, broadcasts, reductions,
  and reading, replacing and adding to a slice along each axis. In the portable
  runtime a method may carry one, and an open call may return one beside other
  results. An input or result of the C++ function still has at most two axes.
- A kernel that stores into the array a call gives and uses the result, as in
  `(zeros(n) .= x) .+ 1`, runs natively. It threw an `UndefVarError` before.
- **Fixed, wrong results:** a slurped name in a kernel, such as `rest` in
  `a, rest... = x`, is a local variable of the kernel. Before, it was a global
  variable of a module: calls on several threads shared it, so one could read what
  another wrote. A name such as `values`, which Julia exports, could not be
  assigned.
- **Fixed, wrong results:** in the exception runtime of `cpp_source`, a Boolean
  read from a matrix the kernel owns (`old = A[i, j]`) keeps its value when that
  entry is written later. Before, it changed with the entry.
- **Fixed, wrong results:** in `cpp_source`, `A[:, j] .= sum(A)` computes the number
  once, before it stores an entry. Before, each entry computed it again and read entries already stored.
  An array on the right, as in `A[:, j] .+= cumsum(x)`, is computed once as well.
- `(; values) = x` in a block of a kernel works where Julia exports a function of
  that name. `prepare` refused it with a syntax error.
- In `prepare_nonallocating`, `zero(x)` of an array reuses one array, as
  `zero.(x)` did. So does a line of a scan's step that is a single call, such as
  `z = cumsum(state)`, `-state`, or `copy(state)` and `sort(state)` of a vector,
  which made a new array at every iteration.
- **Fixed, wrong results:** in `prepare_nonallocating`, a scan's step may put an
  array it computed, or its state, into an array of arrays, as in
  `fill(0.5 .* state, 1)`. Later iterations overwrote the arrays of earlier ones,
  in 0.2.280 and possibly before it.
- `cpp_source` translates a sum over several indices with a condition,
  `sum(x[i] * x[j] for i in 1:n, j in 1:n if i < j; init = 0.0)`.
- **Fixed, wrong results:** in `cpp_source`, in a sum over several indices such as
  `sum(i * j for i in 1:n, j in 1:i)`, the second range read the first index. In
  Julia it reads the variable `i` of the kernel, and so does C++ now. Such a sum
  also adds its terms in Julia's order, first index fastest, so its last digits
  agree with the native kernel's.
- The compiled code of the C++ printer survives loading packages that add
  methods to `zip` and `foreach`, such as JSON and DataStructures.

## 0.2.288

- **Fixed, wrong results:** a static Enzyme gradient of generated C++ was wrong, without an
  error or a status, where a branch only compares the result of a derivative rule. One such
  case is the normal log-CDF in `truncated.(family_by.(code, Normal(mu, 1.0), Gamma(2.0, mu)), lo, hi)`,
  which picks the formula for the interval by it. The gradient got the rule's derivative times
  the rule's value added, once for each such call. The values were right, and so were the
  gradients of a rule whose result enters the value. This holds for `cpp_source`, `cpp_entry` and
  `cpp_data_split` with rules that return a number. **Export such a gradient again to get this.**

## 0.2.287

- `flatppl_source` translates a plate that iterates a number beside its vectors
  when a cell makes a small vector or runs a scan, as in
  `plate(w, a) do p, s; r = [p]; s * r[1]; end`. Before, this stopped with
  `a plate whose cells need whole arrays must iterate over vectors`, unless the
  cell captured the number.
- It also translates a plate whose cells all return the same value, such as a
  constant log-Jacobian. Before, this stopped with
  `plate result has no matching axis`.

## 0.2.286

- JAX, C++, JavaScript and FlatPPL each have a package: `ReactiveKernelsJAX`,
  `ReactiveKernelsCpp`, `ReactiveKernelsJS` and `ReactiveKernelsFlatPPL`, under
  `packages/`. `jax_source`, `cpp_source`, `js_source`, `flatppl_source` and
  their relatives stay functions of ReactiveKernels. **For now they work without
  these packages**; a later version will need `using ReactiveKernelsJAX` before
  `jax_source`, and so on. You can already add that line.
- A package that translates functions of its own has declared names for it, such
  as `ReactiveKernelsJAX.translate_call` for the private `_jax_function_call`.
  A method added to one is a method of the other, so both work side by side.
  The private names go when a back end's files move into its package.
- `ReactiveKernels.Emission` declares what the back ends share and how one is
  asked for code. `Emission.has_target(:jax)` tells whether a back end is loaded.
- **Breaking:** an embedded operation without a body stops `cpp_source` with a
  `CppEmissionError` and `flatppl_source` with FlatPPL's own error. Both raised a
  `JAXEmissionError` before.
- **Breaking:** a keyword that a request does not have still raises a
  `MethodError`, but the error names `emission` and not, say, `jax_source`.

## 0.2.285

- **Fixed:** `cpp_source` and `jax_source` refused these kernels made by `plate_partition`,
  which run in Julia. All of them now translate.
  - One of the plates reads a computed scalar, or a fixed entry `z[1]` of a value that is
    computed by rows.
  - The cells gather from a value computed by rows with `_readonly_gather`, as
    ReactiveKernelsPPL writes it (only C++ refused this one).
  - The sorted tables that `cpp_data_split` prepares are inputs of the kernel, or fields of a
    record of data (only JAX refused this one). For prepared data, `prepare_data` checks that
    a table has each row once, and each label costs only its own rows.
- **Fixed:** `jax_source` refused a kernel that is called in one arm of a branch and
  concatenates arrays, as in `on ? tail(w) : 0.0` with `vcat(w, 0.0)` in `tail`.
- **Changed:** `ReactiveKernels.record_input` leaves out the recipes that compute a listed
  port. Before, the kernel could compute the port again and ignore the field, and so
  sorted the tables of a partition in every call. A cut of the new kernel that has
  neither the record nor that port can no longer compute the port.

## 0.2.284

- The runtime checks of a large `jax_source` module cost less on a GPU when
  the caller maps its functions over chains with `jax.vmap`. The compiler put
  the arithmetic that decides a check into the kernel that combines the
  chains' answers, which in a large program made a few very large kernels.
  The answers are now stored first. A sampler's warm-up round with 23 such
  checks (512 chains, 20 parameters, RTX 5060 Ti) compiles in half the time
  and runs in 0.6 times the time, with equal results. A small density with
  seven checks is as fast as before. Every check stays where it was and
  raises as before. Export a module again to get this.

## 0.2.283

- `ReactiveKernels.ProceduresJAX.jax_driver(cut)` prints the loop of `run_cut`
  in Python, and `ReactiveKernels.js_driver(cut)` in JavaScript. A method cut at
  the calls of host functions then runs without Julia: the loop enters the
  method, makes the call it waits for, and enters it again. In Python the loop
  is outside of `jax.jit`, so there is no callback.
- `batched(procedure; whole, at_once = (; fit = fits))` makes a call once for all
  items of a batch, with the callee that takes all of them, such as a model with
  its data and one matrix product. Loops and branches around such a call have to
  be the same for all items; otherwise the batch is refused, and the method is
  cut at the call instead. Values an item keeps between two such calls are
  copied, so a large table that a loop fills does not belong in such a batch.
  In JAX, a loop inside one item needs the same number of passes for all items.
- A printed JAX method that runs without `jax.jit` can check a NumPy number
  inside a branch or a loop. `checkify` refused it with a `TypeError`.

## 0.2.282

- **Fixed, wrong results:** five kinds of programs of `prepare_nonallocating` gave other
  numbers than `prepare`.
  - In `for i in a, j in b`, a body that assigns `i` changed it for the next `j`
    as well.
  - In `for x in y`, a body that assigns `y` could write over the array the loop
    still ran over.
  - A broadcast that reads a whole array, as `f.(q, Ref(q))` or `sum.(rows)`, could
    write over that array when it was the result of the last call.
  - `copy(q)` of an array of integers could write over another input of integers that
    was the result of the last call.
  - `stack` of entries that are one array, which a call such as `fill!(y, j)` changes
    between them, gave each entry as it was then. Julia's list holds the array itself.
- **Fixed:** an `@inbounds` around the call of a helper, as in `@inbounds r = pick(x, k)`,
  also switched off the check of `x[k]` in the helper. An index outside the array now
  throws, as in Julia.
- **Fixed:** a name that holds a vector after one branch and a matrix after the other
  threw a `MethodError` in some reads, as in `sum(vec(v))` or `z .+ reshape(v, 2, 3)`.
- In a program of `prepare_nonallocating`, a loop that assigns a name more than
  once keeps the storage of every array it can no longer read. Before, `x = A * x`
  after `x = points[:, k]`, or one name for the results of two kernel calls,
  allocated in every pass.
- A loop whose last array is the result, as in `x = x .- rate .* slope` followed by
  `x`, also keeps its storage. If a later pass reads an input that may be an earlier
  result, the program copies the array once at the end.
- Such a loop may declare names `local` and take tuples apart, as in
  `for (i, x) in enumerate(xs)`. Before, either one made the whole block allocate.
- A loop over rows of different lengths keeps more storage. A gradient or a kernel
  called there has its own for each of up to 64 sets of array sizes. A gradient has
  it for the first sizes at once and for others after 256 calls, which need not
  follow each other any more. A vector made there by a dotted call, a slice, a
  product, `zeros`, `copy` or a comprehension changes its length in place. Matrices
  of changing size and `vcat` still allocate.
- `permutedims(x)` of a computed vector takes the same step as
  `reshape(x, 1, length(x))`: its row reads the vector's own storage, and a warm call
  allocates nothing, also for a vector of bits such as `x .> 0`. Before, it allocated
  the header of the row in every call.
- `zeros(T, n)` and `ones(T, n)` with an element type, as in
  `ones(eltype(x), length(x))`, keep their array as `zeros(n)` does. Before, a
  program for `Float32` or for integers allocated it in every call. So the array
  now belongs to the program: copy it before passing it back in, like any result.
- An index in a loop or in an entry of a comprehension may use `end` and `begin` to
  read an array of a list, as in `stack(rows[end + 1 - k] for k in eachindex(rows))`,
  or to store, as in `x[end] = 0`. Before, either one made the whole block allocate.
- A loop reads an array of a list in place inside a larger expression, as in
  `x .+ rows[k]` or `A * rows[k]`. Before, that expression allocated its result.

## 0.2.281

- A kernel made by `plate_partition` now translates to C++ and WebAssembly, to
  JAX and to the device form of a method, with the label as a run-time argument.
  The rows of each label are sorted once per data set: `jax_source` does it in
  `prepare_data`, `cpp_data_split` in its data half, and `KernelCallee(spec;
  bound)` when it is bound. `plate_cell` translates to C++ as well.
- `DeviceGradient` takes a kernel with more inputs than the parameters, and a
  `KernelCallee`. The call gives them after the parameters, as numbers:
  `slope(q, step, label)`.
- `seldom(condition)`, and `If(condition, steps; mark = :seldom)` in a method,
  say that a branch is seldom taken. Under `jax.vmap` the module of `jax_source`
  then runs its first arm only if some lane takes it. An ordinary branch
  computes both arms for every lane. No result changes.
- `only_saves_work(condition)`, and `mark = :only_saves_work`, say that the first
  arm may run where the condition is false, because nobody reads its results
  there. `jax_source` then prints the arm without a branch. Every other target
  prints an ordinary branch and skips the work.
- The code that prints JAX stays compiled when JSON loads after this package, and
  most of it when DataStructures does. With both, the next text of the process
  took 30 s. It takes 6 s now, against 2 s without them.
- `wgsl_source(kernel, inputs...; shared, want)` prints a kernel, or a method in
  the structured form, as a WebGPU compute shader with the JavaScript module that
  runs it for many items at once. It is for simulation, without gradients, and
  computes with 32 bits. The guide "WebGPU shaders" shows both sides.
- `run_together(procedure)` finds the loops of a method whose passes a target may
  run together, and marks them. A loop that stores at positions a vector gives,
  as `mean[:, index[k]] = next`, runs in rounds: the first visit of every
  position, then the second. The result is that of the plain loop. In JAX on a
  GPU, 512 slots of 50 numbers took 0.5 to 1.1 ms instead of 10 to 12 ms.
  `loops_in_order(procedure)` names the loops that stay in order, with the reason.
- `jax_source` of a method writes a branch that only gives a truth value, as
  `a && b` does, as `jnp.where`, if its kernels neither check nor loop. Under
  `jax.vmap` a `jax.lax.cond` computes both sides as well, and compiles longer.
  `jax_has_checks(source)` says whether a module can report a failed check.
- C++ and JAX take a kernel written as a comprehension, `y = [f(x) for x in xs]`,
  where a method calls it. `cpp_source(KernelSpec(method))` refused it.
- `KernelCallee(spec; prepared, results)` takes a kernel that was prepared
  already, and the types of its results, so neither is worked out again.
- `call_arguments(recipe)` gives what an equation passes to an input it calls,
  as in `force = f(q, 2h)`: the values of the graph, and a kernel for each
  computed argument. With `calls_input` a tool can put its own kernel there.
- The first method of a process compiles less: its form, its printer and
  `KernelCallee` are in the package image, and a kernel with other argument
  names no longer compiles `extract` and `KernelCallee` again. That code stays
  in use when SparseArrays, StaticArrays or CategoricalArrays loads later.
- The device form of a method takes comprehensions: `prepare_device` and
  `prepare_nonallocating(procedure)` keep the storage of `[f(x) for x in xs]`,
  also inside a kernel that a step calls. Before, it was allocated on every
  call, which a GPU refuses.
- `prepare_nonallocating` keeps the storage of an `ad_value_and_gradient_kernel`
  that a program calls, also in a loop: the arrays of the sub-kernel, their
  shadows and the gradient. A warm call allocates nothing. The derivative is
  Enzyme's as before. Calls with other array sizes than the first allocate as
  before, until 256 in a row have had the same ones.
- It also keeps the storage of a kernel with several outputs, or with a plate or
  a scan, that a loop or a comprehension calls, unless a result may be one of its
  arguments; of a comprehension of arrays or records that it makes itself,
  `[(; value, slope) for …]`; and of `stack` of a list of arrays.
- It takes a statement with several results, `value, slope = g(x)`, which it
  refused, loops with `break` and `continue`, and stores of whole columns and
  ranges, `x[:, k] = v`.
- A slice of an array with three or more axes, `x[:, j, k]`, no longer allocates
  32 bytes per call there.
- **Fixed:** in `prepare_nonallocating`, a scan with named history columns,
  `history = (a = 0.0, b = 0.0)`, allocated 96 bytes per call.
- **Fixed:** a method prepared with `prepare_nonallocating(procedure)` or
  `prepare_device` allocated on every call when it had about 30 inputs or more.
  An input that the method writes before it reads it is no longer copied in, and
  a loop that carries many arrays compiles to less code.
- **Fixed:** `prepare_nonallocating(procedure)`, `prepare_single` and
  `prepare_device` compiled a method with a loop again each time it was prepared.
  For a NUTS step that took 7 s. The compiled code is used again now.
- **Fixed, wrong results:** a gradient whose caller passes one array for two
  active inputs, `ad_gradient(kernel, x, x)`, gave the sum of both derivatives
  for each. Inputs that share memory are now copied before the reverse pass.
  `ad_value_and_gradient_kernel` was right.
- **Fixed, wrong results:** in `jax_source`, in a plate over rows of different
  lengths, a row of one entry that is broadcast after a running sum or a store,
  `sum(cumsum(r) .+ o)`, read values stored after its end.
- **Fixed, wrong results:** in `jax_source`, a store that replaces a row of a
  vector of rows by one of another length kept the old length. It fails a
  runtime check now.
- **Fixed:** in `jax_source`, a loop that stores into the copy of a group of
  rows, `c = collect(rows)` and then `c[k] = …`, failed in Python.
- **Fixed, wrong results:** in `jax_source`, a store through a second name of an
  array reaches the array, and the other way round: `b = a; b .+= 1`,
  `v = view(a, :, 1); v .= x`, `v = r.field; v[1] = x`,
  `v = view(r.field, :, k); v .= x`, `for r in rows; r .*= 2; end`. Before, only
  the name that was written had the new values. A loop over `a` that writes into
  `a` takes each entry as the passes before left it. Five forms still keep the
  old values under the other name: one array given to a function for two
  arguments, the array a local function returns, a loop over `zip(a, b)` or
  `pairs(a)` that writes into `a`, and `map` with a function that writes into
  the rows of a list that holds one array twice.
- **Breaking:** in `jax_source`, reading the other name after such a store is an
  error where the names may share an array but need not, as after
  `b = flag ? a : c`, or where the store has no spelling through the other name:
  a row that `zip` or `map` hands out, an array held in two places of a list or
  a record, one that a local function wrote into, two views that a function
  returns, or scratch that a function fills by `d[i] = d[i-1] + x[i]` and that
  is read or handed on afterwards. Some of these gave right values before:
  read the name that was written, or write into a `copy`.
- **Breaking:** `jax_source` refuses a kernel statement that writes into one of
  its inputs, `x .+= 1`, when a later statement reads `x`. It used the old
  values there. Write into `copy(x)`.
- In `jax_source`, a store into a named view of a local matrix of known size, and
  one that replaces a row of a vector made by a comprehension, translate. Both
  were refused.
- **Fixed, wrong results:** in `js_source`, a dotted store converts each entry
  to the type its destination holds, and throws `DimensionMismatch` when the
  lengths do not fit. `b .= x ./ 2` stored fractions into a vector of integers,
  and `a .= x` could make `a` longer.
- **Fixed, wrong results:** in `js_source`, `v = vec(m)` shares the entries of
  the matrix `m`, so a store into either reaches the other. `v` was a copy.
- **Fixed:** `js_source` translates a plate whose cells the bound data split
  into groups again. Since 0.2.267 it stopped with `iterate`.
- **Fixed:** code that builds a kernel, compiled into the package or into a
  package that uses it, stays in use when a package compares its own type with
  a `Symbol`, as NLopt does. Since 0.2.271 a part of it was compiled again.
- **Fixed:** in the portable runtime of `cpp_source`, an array made in the call
  of another kernel, as in `fill_kernel(zeros(n), x)`, is filled in place again.
  Since 0.2.261 that kernel copied it first, which took twice the memory.

## 0.2.280

- `flatppl_source`: a derivative rule translates in a plain call, a dotted call
  or a plate cell if an operation of its graph has parts that read only some
  arguments, or is a sum. `rk_affine_logistic(lo, hi, u)`, the transform to an
  interval, translated only inside a branch.
- `flatppl_source`: `min(1, n)` is written as 1 and `max(1, n)` as `n` if `n` is
  the length of a vector or a size of a matrix, since no array is empty. FlatPPL
  could not compile `view(u, 1:min(1, length(u)))`, which starts an ordered vector.
- `flatppl_source`: a plate over the rows of a ragged cell can read a scalar that
  all cells share, such as one `sigma` for series of different lengths. It
  stopped with `unaligned ragged inputs`.

## 0.2.279

- `cpp_source` translates `maximum` and `minimum` over one dimension of a
  matrix of numbers, in both runtimes: `minimum(A; dims = 2)`,
  `maximum(f, A; dims = 1)`, and either with an `init` of the type of the
  values. `dims` is written as `1` or `2`, as for `sum`. They raised a
  `CppEmissionError` before; `jax_source` already translated the forms without
  `init`.

## 0.2.278

- The device form (`prepare_device`) takes a kernel that divides an array by an
  exponential, such as `(y .- mu) ./ exp(log_sigma)`. It stopped with a
  `MethodError` about `_place(::Type{Union{}}, …)` before.
- New optional package `packages/ReactiveKernelsDerivatives`, with its own
  changelog: `gradient_kernel` writes the gradient of a kernel without loops as
  another ordinary kernel. ReactiveKernels itself does not depend on it.

## 0.2.277

- KernelAbstractions 0.10 is accepted beside 0.9.34 and later 0.9 versions.
  Since 0.2.247 an environment that held 0.10 was refused when it resolved,
  also when it never loaded the extension.

## 0.2.276

- **Breaking:** `merge` and `compose` refuse two different computations of one
  name. If `model` computes `y = exp(x)` and `mine` computes `y = 1 + x`,
  `merge(model, mine)` kept one of them without a message, and which one could
  depend on the order of the arguments. It is now an `ArgumentError` that names
  the value, as a second assignment in one kernel has been since 0.2.0. Give
  one of the two its own name, pick the later one with `replace`, or declare
  one with `@recipe` as another way to compute the same value. Equal
  computations, and a value that is an input of the other kernel, merge as
  before.
- `merge(base, fragment; replace = (:y,))` computes `y` as `fragment` does, and
  everything in `base` that reads `y` reads the new value. `compose` takes the
  same keyword. An equal computation under another name, and what a called
  kernel derives from its own result, keep their values.

## 0.2.275

- `jax_source`: `floor`, `ceil`, `round` and `trunc` to an integer type raise
  an `InexactError` where the rounded value does not fit the type, as in Julia
  and as `Int(x)` does. `floor(Int, NaN)` gave 0 and `floor(Int, 1e19)` gave
  9223372036854775807. In a `Float32` module without JAX's 64-bit mode, a value
  beyond 32 bits raises too. Rounding an integer keeps every digit; it went
  through a float before.
- `jax_source`: a broadcast over the type, `floor.(Int, x)`, translates. The
  module it gave before was not valid Python.
- `jax_source`: a loop whose two bounds are run-time integers of different
  widths runs. With JAX's 64-bit mode on, a caller's int32 value beside an
  int64 bound stopped with a `TypeError` from `fori_loop`.
- `jax_source`: a `for` loop makes its runtime checks as it steps and reports
  the first one that failed after its last step, once. Each step reported its
  own before, which kept XLA from optimizing the loop: ten thousand steps with
  an index check took 480 us and take 60. The error is still the one Julia
  throws. `while` loops and scans still report at each step.

## 0.2.274

- **Breaking:** a method of a kernel object returns the value for its own
  arguments, whatever the other methods call. Before, all calls of one method,
  one inverse or one bound child could silently get the result of one of them:
  - Two methods with an argument `a`, one calling `moved(a)` and the other
    `moved(w)` with `w = 2a`, both returned `moved(a)`.
  - `extract(normal; want = (:logpdf, :quantile))` returned the supplied `x` as
    the quantile. An `x` is now the argument of the density alone, so a kernel
    that supplied only `p` and wanted both has to supply `x` as well.
  - A local variable of a method with the name of another method was taken for
    that method's result.

  Methods that make the same call, such as `standardized(x)`, still share it.
- **Breaking:** the declared return type of an inverse converts its result, as
  that of any other method does since 0.2.270. With
  `inv(reduced, z::Float64)::Float32 = z * factor`, `inv(reduced, z)` is a
  `Float32`; the type was ignored before. A value that does not fit throws an
  `InexactError`. Drop the return type of an inverse that relied on it being
  ignored.

## 0.2.273

- `flatppl_source` accepts a `NamedTuple`, a tuple, an immutable struct and a
  vector of structs as an input, also nested and with integer fields. Before,
  it refused them, and `jax_source` did not. The program holds the value as a
  record, so the kernel reads `table.x` as `port1.x`. A call with a record runs
  the method that Julia selects for the original type.
- New: `ReactiveKernels._flatppl_input(x)`. A package adds a method for its own
  type to give the form that a FlatPPL program reads, such as a `NamedTuple` of
  plain arrays.
- `flatppl_source` translates dotted calls in an ordinary Julia helper, such as
  `f(x, b) = sum(b .* x)`. Before, only a kernel or an `@traceable` helper could
  use them.
- Documentation: `register_source_provider!` also gives `flatppl_source` a
  kernel to translate in place of a package function.

## 0.2.272

- `jax_source` writes a broadcast of `zero`, `one`, `oneunit`, `inv`, `float`,
  `iszero`, `isone`, `deg2rad` or `rad2deg` as one array expression: `zero.(x)`
  is `jnp.zeros_like(x)`, as `zero(x)` is. Before, the module got a second
  function and the call was `jnp.vectorize(_zero)(x)`. `prepare_data` and the
  `:chains` plate layout do the same. The values are unchanged.

## 0.2.271

- The gradient of a `prepare_nonallocating` kernel no longer allocates for a
  matrix flattened with `vec`, or a vector reshaped to a matrix, in two cases
  that 0.2.262 left out: beside the unnamed result of another step, as in
  `X * b .+ vec(sum(W; dims = 2))`, and where the program declares types, as in
  `s::Vector{Float64} = vec(A)`. Each cost 144 B per gradient on Julia 1.10.
  A flattened matrix read only by one matrix product, by one `hcat`, or several
  times by one elementary dotted expression no longer allocates either.

## 0.2.270

- **Breaking:** the declared return type of a method in a kernel converts its
  result, as in Julia. With `moved::Float32`, `state()::Float64 = moved`
  returned a `Float32` before, and the lost type carried into later
  statements, branches, plate cells and scan steps on every target. A value
  that does not fit, such as `2.5` for a method that returns an `Int`, throws
  an `InexactError` natively and is an error in the generated modules. Drop the
  return type of a method that relied on it being ignored. The return type of
  an inverse, `inv(f, z)::T`, is still ignored.
- A call whose child returns a typed value reads that value directly. Before,
  `y = child(x)` kept a second step that only copied it, and
  `y::Float64 = child(x)` converted it again.
- Documentation: `flatppl_source` reads arrays in a branch and translates
  `rk_try_cholesky_lower` and `rk_try_triangular_solve`. Two statements said
  that it does not.

## 0.2.269

- `flatppl_source` translates a plate whose cell forms a matrix and factors it,
  as in `K = exp.(reshape(D[p, :], m, m) ./ (-len))` followed by
  `rk_try_cholesky_lower(K)` and `rk_try_triangular_solve(L, Y[p, :])`. The flag
  is one per cell. A cell can also combine a shared matrix with a number of its
  own, use a matrix row as a vector and form a vector or matrix from its
  numbers. All cells need matrices of one size, taken from an array, a literal
  or an integer that the cells share. Before, the call stopped with
  `reshape requires a real or integer vector` or `operation on selected rows`.
- A cell that returns a shared vector times its own number, as in
  `plate(a) do s; x .* s; end`, gives one vector per cell. If `x` had as many
  entries as there were cells, the text multiplied the two vectors entry by
  entry and so gave wrong values. Generate such a source again.
- A helper that takes only numbers and returns a matrix, as in
  `(L, ok) = pair_factor(r, s)`, translates. Within a tuple the matrix kept the
  helper's own argument names, which FlatPPL refused as unresolvable.

## 0.2.268

- `one(A)` of a square matrix is the identity matrix in `jax_source`, as in
  Julia, and `cpp_source` translates it too. The JAX module held the number
  `1.0` in its place: `sum(one(A))` gave 1 for every size, and
  `transpose(L) \ one(A)` failed when it ran. A matrix that is not square raises
  Julia's `DimensionMismatch`, and `one` of a vector is refused when the source
  is emitted.
- `cpp_source` translates `Matrix{T}(I, m, n)`, `Matrix(I, m, n)` and their
  forms with a tuple of sizes, as `jax_source` does.

## 0.2.267

- A `jax_source(...; float_type = Float32)` module that divides integers by a
  run-time number (`div(a, b)`), or converts an `Int` to `UInt32` or a `UInt64`
  to `Int`, runs without JAX's 64-bit mode. JAX raised an `OverflowError` while
  tracing it: the check held a 64-bit limit where JAX's integers have 32 bits.
- In that mode a conversion to `Int` of a float beyond 32 bits, `Int(3e9)`,
  raises the `InexactError` of the conversion. It gave 2147483647 before.
- With the 64-bit mode on, `div(a, b)` and `UInt32(n)` of a caller's `int32`
  values follow Julia. `div(0, -1)` raised a `DivideError` and `UInt32(7)` an
  `InexactError`, in a `Float64` module only for an input of no declared type.

## 0.2.266

- A generated JAX module's `PreparedData` can be read for the first time inside
  a `jax.lax.cond` branch or a `while_loop` body and again outside it. The first
  read's slices were kept and returned to later reads, which JAX refused with
  `UnexpectedTracerError`, or, for a function compiled ahead of time, with
  `Computation compiled for 136 inputs but called with 134`. The same holds for
  device arrays that two jitted functions close over. Generate a module again
  to get the repair.

## 0.2.265

- A sum of `normal(m, s).logpdf(y)` cells whose scale varies by row, such as
  `sigma .* w`, binds its least-squares statistics again when a cell calls the
  distribution in a branch, as in `s > 0 ? normal(m, s).logpdf(y) : -Inf`.
  Since 0.2.261 such a binding ran every row on each call. Values were right.
- Those statistics follow an assignment in a `let` to a name around it:
  `c = 1.0; let; c = 2.0; end` leaves `c` at 2. The fitted sum used 1, and so
  gave a wrong value.

## 0.2.264

- A typed local of a `scan` step fixes the element type of the result, as one
  of an eager recipe or a plate cell does: `moved::Float64 = carry + x` over
  integers gives a `Vector{Float64}`. The scan used the undeclared type before
  and converted each output back to it. The whole result, `out[end]`, slices,
  `include_init = true` and an empty sequence agree.
- A plate that reads a scan and is only summed converts its cell's typed
  locals. It ignored them when it ran in the scan's loop, so
  `cell::Float32 = o / 3` summed unrounded `Float64` values.

## 0.2.263

- A scan of which only one output or a slice is read (`out[end]`, `last(out)`,
  `out[k]`, `out[a:b]`) prepares when its step calls a child kernel, such as
  the `logpdf` of a distribution object, or when the step or a cell of its
  plate assigns a typed local. `prepare` threw "multiple type declarations"
  for such steps before.

## 0.2.262

- The gradient of a `prepare_nonallocating` kernel no longer allocates for a
  floating-point vector reshaped to a matrix beside another matrix, as in
  `z .+ reshape(g.(x), 1, :)`, inside nested dotted calls, or as a factor of a
  product, `z * reshape(g.(x), 1, :)`. Each such `reshape` cost 160 B per
  reverse sweep on Julia 1.10: an array header and its shadow. The same holds
  for `vec` of a matrix in such a dotted expression. `-`, `/`, `log`, `sqrt` and
  other elementary functions count, not only `+`, `*` and `exp`
  ([guide](../../docs/src/nonallocating.md)).

## 0.2.261

- `ReactiveKernels.Procedures` holds a method, such as a sampler step, as
  data: typed names and a list of steps (calls, assignments, slices, loops,
  branches), with all arithmetic in the kernels it calls. A form is checked
  when it is built, and `interpret` runs it step by step. The guide is
  [Methods as structured forms](../../docs/src/procedures.md).
- `KernelCallee(spec; have, want, bound)` makes a kernel something a step can
  call. `KernelSpec(procedure)` is a whole method as one kernel, also when it
  maps a kernel over a batch, so `prepare`, `jax_source`, `cpp_source`,
  `cpp_entry` and derivative kernels take it.
- `cut_at`, `batched` and `update_in_place` turn a form into another one: cut
  at open calls and entered again with their results, applied to a batch, and
  with replaced slices written into the array they replace.
- `cut_at(procedure, names...)` cuts at one or several open calls, also at one
  in the test of a `while`. `Cut` lists them in `calls`, and `waits_for` says
  which one a phase waits for. `run_cut`, `prepare_device` and `launch!` take
  one function for each name. A batch makes each call for the items that wait
  for it.
- `julia_function`, `ProceduresCpp.cpp_function` and
  `ProceduresJAX.jax_function` print a form without going through a kernel.
  In JAX a loop with `independent = true` is one `jax.vmap`. Its passes may
  replace a slice at an index of their own, also in a branch that some of them
  skip: all slices are read, computed and written together.
- `ReplaceSlice(…; add = true)` adds a value to a slice, on every target.
  Passes of an independent loop may add to the same slice, which JAX does
  with one operation after the map.
- `ReactiveKernels.ProceduresDevice` runs a method for many items in storage
  that is set aside first: a run allocates nothing and throws nothing.
  `prepare_device` and `launch!` do so on the CPU, and on a GPU with
  KernelAbstractions loaded. `DeviceGradient` takes a gradient with Enzyme
  inside the kernel; `prepare_device` of a cut method leaves it to a function
  that is called between the kernels, for all items at once. A value may be a
  tuple of numbers, arrays and further tuples: as an input, as a result, and
  kept between two entries of a cut.
- `prepare_nonallocating(procedure; externals)` is a method for one item in
  storage it keeps. It allocates nothing after the first call, takes any size
  and throws what the ordinary function throws.
- **Breaking:** a kernel with several results that another kernel calls gives
  a named tuple with one field for each result: `p = pair(x)` and then
  `p.squared`, also in a loop or a comprehension. `p[2]` and
  `(a, b) = pair(x)` work as before. A comparison with a plain tuple is now
  false, and a named tuple takes no broadcast (`p .* 2`) or range (`p[1:2]`).
  Where a tuple is needed, declare it: `p::Tuple{Float64,Float64} = pair(x)`.
  A branch whose other arm is a plain tuple, or a kernel with results of other
  names, still gives a tuple, and so does a kernel defined inside a function,
  which its caller calls as a function.
- `(; a, b) = child(x)` binds the results of a called kernel by name, in any
  order, and computes no result that nothing reads. `(; a, b) = f(x)` for an
  input `f` is recorded as a call of that input followed by two field reads.
- `ad_value_and_gradient_kernel` takes several active inputs,
  `active = (:a, :b)`, and returns their gradients as a named tuple from one
  sweep. `ad_value_and_pushforward_kernel`, `ad_value_and_jacobian_kernel` and
  `ad_value_and_pullback_kernel` are the same for a direction, a Jacobian and a
  cotangent, natively and in `jax_source`. A `derivative_rule` can call a
  prepared kernel, also one with bound values. An inactive input can be a
  kernel, in `jax_source` too where the calling kernel names it. The guide is
  [Derivatives inside a kernel](../../docs/src/derivative-kernels.md).
- `jax_source` translates a call of a kernel prepared for named or nested
  results, `prepare(child; want = (; total = :a, parts = (:b, :c)))`.
- `KernelSpec(definition; mod)` builds a comprehension that calls a kernel
  which takes several results from one call.
- `jax_source(procedure; externals, static)` is a method made of kernels as one
  Python module.
- `jax_source(...; static = :n)` names integer inputs that are Python integers
  while JAX traces, so `zeros(n - length(x))` translates. The errors about an
  array or a range of unknown length name the keyword.
- `jax_source(...; runtime_checks = :debug_check)` makes every runtime check a
  `checkify.debug_check`. The compiled program is then the one without checks,
  and the same function through `checkify.checkify` returns the first failure.
- In `jax_source`, the elements of a comprehension over one or several ranges
  may be vectors of one length, and tuples or named tuples of numbers, arrays
  and further such records, `terms = [f(i, j) for i in a, j in b]`. A generator
  reads an array with several axes, so `[t.value for t in terms]` is a matrix
  and `stack(t.slope for t in terms)` an array with three axes. Before,
  `map(xs) do x ... end` was the way, for vectors only. The elements may also
  be matrices or larger arrays, and `stack` takes a list of them.
- C++ takes `stack` of a generator, `stack(t.slope for t in terms)`.
- `jax_source` takes `collect(T, x)`, which stopped with an internal error.
- **Fixed, wrong results:** `jax_source` lost `A .= x` and `A .op= x` in a loop
  or a branch of a kernel. A loop with `a .+= x` left `a` as it was, without an
  error, since 0.1.622. `a = a .+ x` was not affected. `A[:, j] .+= x`, which
  was refused, now translates.
- **Fixed, wrong results:** `jax_source` also lost a write that an element of a
  comprehension, a generator or `map(e -> …, x)` makes to a local around it, as
  in `[(a[1] += e; e) for e in x]`. It now refuses it and names the local, as it
  did for a function with a name. Write such a kernel as a loop. The same holds
  for an entry written beside a new name, `(a[1], t) = v`.
- **Fixed, wrong results:** `jax_source` lost a store into the value of an
  expression that shares the memory of an array, such as
  `view(a, :, 1) .= x`, `reshape(a, 1, n) .= x` or `r.field .+= 1`. It now
  refuses it: write into the array itself, `a[:, 1] .= x`. It also refuses a
  helper that writes such an argument, `fill_in!(r.field, x)`, or an entry of a
  vector of vectors, `fill_in!(rows[1], x)`.
- Not fixed yet: `jax_source` loses a store through a second name of an array,
  `v = view(a, :, 1); v .= x` or `b = a; b .+= 1`, without an error when `a` is
  read afterwards. So does `@views f!(a[:, 1], x)` where `f!` writes its
  argument.
- Not fixed yet: in `jax_source`, in a plate over rows of different lengths, a
  row of one entry that is broadcast after a running sum or a store,
  `sum(cumsum(r) .+ o)`, gives wrong numbers without an error. So does a store
  that replaces a row by one of another length.
- **Fixed, wrong results:** in `jax_source`, a store at positions that are data,
  `a[lo[g]:hi[g]] .= x` or `a[rows[g]] .= x`, wrote one entry when there were no
  positions. With fewer positions than another row has, it could write a value
  of the padding at the last one.
- **Fixed, wrong results:** in `jax_source`, `collect` of a padded row or of
  records made from one, inside a plate over rows of different lengths, also
  counted the padding.
- **Fixed, wrong results:** `js_source` computed a number that a dotted store
  reads again for every entry, so `w ./= sum(w)` divided the later entries by
  another sum.
- **Fixed, wrong results:** in `jax_source`, a generator over records made from
  a padded row, such as `sum(y.a * y.b for y in ys)` after `ys = map(r) do v (;
  a = v, b = 2v) end` inside a plate over rows of different lengths, also
  counted the padding. The result was wrong without an error.
- Fixed: `jax_source` read the shorthand `(; t.slope)` for `(; slope = t.slope)`
  as a field `t`. `cpp_source` refused it and now translates it.
- `jax_source` translates `sort`, `sortperm` (with `rev` and `by`),
  `searchsortedfirst` and `searchsortedlast` of values the functions compute,
  and with Statistics loaded `median` and `quantile`. `cpp_source` translates
  `quantile` too.
- Fixed: `prepare(spec; bound)` of a branch that gives several results and
  whose condition is not bound threw `ArgumentError: Tuple contains 2 elements`.
- **Fixed, wrong results:** a kernel called in a loop, a branch or a
  comprehension wrote the caller's variable where a value inside it had the
  same name, if the called kernel declares the type of an input or a value.
  With `y = x .+ h` in the called kernel, the caller's own `y` was lost without
  an error, natively and in the generated modules. Versions since 0.1.442 are
  affected.
- Fixed: `ad_gradient` of a `replica` of a prepared derivative threw
  `UndefVarError: B`.
- `cpp_source` and `jax_source` translate `count_ones`, `count_zeros`,
  `trailing_ones` and `trailing_zeros` of integers.
- Fixed: `prepare_into` of a kernel that declares the types of its array inputs
  allocated its result on every call. It reuses its storage again.
- Public ways to read a kernel's structure: `selected_recipe(plan, value)`
  is the recipe a plan chose for a value, `calls_input(recipe)` tells a call of an
  input, and `ValueId`, the type `canon_id` returns, is exported. The fields
  `inputs`, `outputs` and `op` of a `Recipe` and `name` and `id` of a `Value`
  are part of the interface, and so is the order of `recipe_inventory`.

## 0.2.259

- `flatppl_source` translates `rk_try_cholesky_lower` and
  `rk_try_triangular_solve`, with a vector or matrix on the right-hand side,
  and `diag`, `L'`, `Matrix`, `LowerTriangular` and `UpperTriangular` of a
  square matrix. `rk_cholesky_lower` stays refused, because it throws.
- `(a, b) = f(x)` translates for a call that returns a tuple.
- If an input is a scalar integer, such as `J` in `u[1:J]`, `flatppl_source`
  writes its constants into the text and `src.constants` is empty. Before,
  FlatPPL could not compile such a program if a helper or a scan step read a
  constant.

## 0.2.258

- `rk_try_svd(A)` gives the thin singular value decomposition with descending
  singular values and one stated sign, the same in native Julia, `jax_source`,
  the portable `cpp_source` runtime and WebAssembly. An infinite or NaN entry
  gives `ok = false` and NaN factors instead of an error
  ([guide](../../docs/src/dense-linear-algebra.md#factors-with-stated-signs)).
- `rk_try_least_squares(A, b)` solves a least-squares problem from a QR
  factorization. `ok` is `false` where the solution is not determined, for
  example because a column depends on the earlier ones.
- `jax_source` and `cpp_source` translate `F = svd(A)` of a real matrix, read as
  `F.U`, `F.S` and `F.Vt`, with the signs of each library.

## 0.2.257

- `flatppl_source` translates the check of a distribution parameter that is
  computed from the trial point, for example a shape of
  `BetaBinomial(5, exp(a), b)`. Where Julia rejects the point (NaN, negative
  infinity or a forbidden zero), the target answers NaN. The source must show
  that the parameter is never a negative number, because Julia stops with an
  error there. Otherwise the translation is refused, as before.
- `flatppl_source` takes `fixed` and `nonnegative`, tuples of real input names.
  A check that reads a `fixed` input is settled with its value, and the text
  then belongs to that value. `nonnegative` inputs are guaranteed by the caller
  to be never negative.

## 0.2.256

- `flatppl_source` translates more of the calls that Bayesian models make:
  - `transpose` and `adjoint` of a real matrix, beside `permutedims`, and all
    three of a vector. `i .== transpose(i)` gives a matrix of flags.
  - A derivative rule whose operations select an arm, called in an arm. The
    log CDF of a normal is one, so censored and truncated normals translate, as
    does the log probability of an interval.
  - `erf`, `erfc`, `erfcx` and `logerfc`, with SpecialFunctions loaded. The text
    then also binds FlatPPL's `special-functions` module, as `<name>_special`.
  - `fill(s, n)` with a length from the inputs, also per cell.
  - A plate inside a cell that reads a whole vector of that cell.
  - A plate over `eachrow(m)` or `eachcol(m)`.
  - Broadcasts of a real matrix with integers, as in `1 .- m`, and plates over
    a reshaped index vector, as in `reshape(eachindex(x), 1, :)`.
  - Helpers that branch on `isa`, `typeof` and `<:`, convert with `oftype`, or
    hold whole vectors in a tuple.
  - `sum(f, x)` and `abs2`.
- `flatppl_source` writes a long part of the text once when several operations
  read it. Such a kernel gets further functions, named `<name>_shared<n>`, that
  take the parts as arguments. An interval-censored model shrinks from 915 to
  23 kB. Definitions of up to 4000 characters keep their form.

## 0.2.255

- `rk_try_symmetric_eigen(A)` and `rk_try_qr(A)` give the eigenvectors of a
  symmetric matrix and the thin QR factorization with one stated order and
  sign, the same in native Julia, `jax_source`, the portable `cpp_source`
  runtime and WebAssembly. An infinite or NaN entry gives `ok = false` and NaN
  factors instead of an error
  ([guide](../../docs/src/dense-linear-algebra.md#factors-with-stated-signs)).
  Native Enzyme has no rule for either LAPACK routine and raises an error.
- `qr` in `cpp_source` factors columns whose squares overflow or underflow, as
  native Julia does. Entries near `1e200` gave NaN there, and entries near
  `1e-200` gave factors whose product was not the matrix.

## 0.2.254

- A gradient in native Julia through `rk_try_cholesky_lower` no longer factors
  the matrix twice, and ReactiveKernels no longer declares part of that call
  inactive for Enzyme. Where a factorization fails on a pivot that is zero or
  NaN, Enzyme 0.13.228 therefore passes NaN to the matrix instead of zero, also
  when the kernel took another branch. That is a defect of Enzyme's Cholesky
  reverse (`benchmark/enzyme_failed_potrf_mwe.jl`). Values, failures on a
  negative pivot, `jax_source` and `cpp_source` are unchanged.

## 0.2.253

- `flatppl_source` translates the terms of more log densities:
  - A plate over a tuple of reals or integers has one cell per entry, as in
    `plate((a, b), m) do v, c ... end`.
  - `Val(:exp)` and other values whose type has one value select a method, in
    the source or as an input. `π`, `log(2)` and `Float32` bounds are
    constants.
  - A derivative rule translates as the calculation it differentiates. With
    SpecialFunctions loaded, `loggamma` and `logbeta` translate too, and
    `log1p`, `inv`, `floor` and `LogExpFunctions.logsumexp` always do. For a
    negative argument, where Julia can throw, `loggamma` answers NaN.
  - Helpers can return early, assign locals in both arms of an `if` statement
    and return tuples. Arms can reduce a whole vector under a scalar condition
    and combine integers with reals.
  - A check such as `n >= 0 || throw(...)` holds or fails during translation
    if the bound integers and flags decide it. A check that reads a real is
    refused, because FlatPPL has no exceptions.
  - `Vector{Bool}` and `BitVector` inputs supply one flag per cell.

  ReactiveKernelsPPL models with Student-t, Gamma, Beta, Cauchy, HalfNormal,
  Dirichlet, Poisson, NegativeBinomial2, BernoulliLogit and BinomialLogit
  terms now translate. A `BetaBinomial` term whose shapes depend on parameters
  is still refused: its check on the shapes throws.

## 0.2.252

- `jax_source` maps a hand-written loop with independent steps, such as
  `for i in 1:length(x); out[i] = f(x[i]); end`, over its steps with
  `jax.vmap` instead of running a `fori_loop`. Before, only loops over a
  padded row were mapped. The loop variable can be in either index of a
  matrix, the arrays can hold any real number type or `Bool`, and loops
  inside such a loop are mapped too. Running totals, recurrences and other
  dependent loops keep their order, and the module still reports the first
  failed check in the loop's order. See
  [Loops with independent steps](../../docs/src/jax-independent-loops.md).
- On a CPU, steps that contain a loop of their own run one after another, and
  only the inner loops are mapped. A mapped loop can need more memory than the
  loop did, because it holds the intermediate values of all steps at once.

## 0.2.251

- `jax_source` writes a matrix through one index, `A[i] = v` or `A[2:5] = v`,
  as Julia does: the index counts through the columns. The module contained
  invalid Python before. A write through one array of positions,
  `A[[2, 5]] = v`, is refused with a `JAXEmissionError` that names it.
- `jax_source` translates `sum(f, A; dims = d)`, and `prod`, `maximum` and
  `minimum` likewise. It raised an `ArgumentError` without a location. A padded
  array is refused by name.
- On Julia 1.10, a kernel can contain such a reduction, for example
  `sum(abs2, a .* m; dims = 1)`. Defining it raised
  `ArgumentError: ===: too few arguments`.

## 0.2.250

- A child kernel applied to elements in a kernel body, as in `child.(xs)`,
  `map(child, xs)` or `sum(child, xs)`, lowers as its call in a comprehension
  does: its recipes are inlined, or the child is prepared once when the caller
  is defined if it holds a plate or a scan. The other functions are
  `broadcast`, `prod`, `maximum`, `minimum`, `any`, `all` and `count`.
  Before, every element looked the child's prepared kernel up at run time.
  Native Enzyme reverse failed with `IllegalTypeAnalysisException`, an empty
  input gave a `Vector{Any}`, and `js_source` refused the call. The same holds
  in a `@traceable` function.
- A child kernel with keyword defaults can be called in a comprehension, a
  loop, a closure or a lazy arm. Defining the caller raised a `MethodError` for
  `_KernelPreparedChild`.
- `js_source` of two arrays built in one expression, such as
  `sum([2v for v in x]) + sum([v * v for v in x])`, gives a module that runs.
  It raised a `ReferenceError`: the first sum was computed inside the second
  array's loop and read after it.

## 0.2.249

- A solve with a triangular matrix allocates nothing once a
  `prepare_nonallocating` kernel is warm: `L \ z`, `transpose(L) \ z`,
  `L' \ z`, `X / L` and the same inside a larger expression, for a lower or
  upper matrix over dense storage.
- `L \ z` as a statement of its own in such a kernel gives the values of the
  ordinary kernel. It copied and `lu`-factored the triangular matrix on every
  call. Where `lu` exchanges rows, because entries below the diagonal are larger
  than those on it, the result lost accuracy: a relative error of 2e-3 instead
  of 4e-16 for one 20 × 20 matrix. Enzyme could not differentiate that
  factorization.
- Any `\` or `/` in a `prepare_nonallocating` or
  `prepare_reactive_nonallocating` kernel accepts operands of a new size, as
  other operations do. A solve that was a statement of its own raised a
  `DimensionMismatch`.

## 0.2.248

- `rk_try_cholesky_lower(A)` returns `(L, ok)` and
  `rk_try_triangular_solve(T, b)` returns `(x, ok)`: a Cholesky factorization
  and a triangular solve whose failure is a value a kernel reads instead of an
  error. `ok` and what the arrays hold after a failure (NaN in `L`'s lower
  triangle and in all of `x`) are the same natively, in `jax_source`, in the
  portable `cpp_source` runtime and in WebAssembly. Under `jax.vmap` a matrix
  that fails changes no other lane. A solve with a failed factor reports
  `false` too. Where they succeed they give the values and ordinary derivatives
  of `rk_cholesky_lower` and `\`, which keep throwing.

## 0.2.247

- `jax_source` loses no write that a `compile_helper` function makes to an
  array argument. With `bump(w, x)` built by `compile_helper` and writing
  `w[s] += x * s`, a caller that read `w` after `bump(w, x)` got the array as it
  was before the call. It now reads the written array, also after calls in a
  loop or a branch, through another helper, with defaults or keywords, and in
  `prepare_data`, as native execution and `@traceable` functions do.
- A loop in a `compile_helper` function that copies a row or block into an array
  the function allocated becomes one block copy in `jax_source`, as in a
  `@traceable` function. It wrote one element per step.

## 0.2.246

- A stable rewrite no longer reads through a typed local that rounds its
  value. With `v::Float32 = exp(a)` of a `Float64` `a`, `log(v)` returned `a`;
  it is now computed from the rounded `v`, as in Julia, natively and in
  `jax_source`, `cpp_source` and `js_source`. A local that keeps its value
  keeps the stable form: `v::Float64 = exp(a)`, or `v::Float32 = exp(a)` of a
  `Float32` `a`.
- A typed local that holds a `history =` scan is assigned the finished vector.
  The steps read back entries already converted to the local's type, and a
  history value that type could not hold raised an error.
- A typed local can hold a plate without axes, such as `plate(Ref(a))`, which
  returns its cell. `prepare` raised a `MethodError`.

## 0.2.245

- `flatppl_source` translates array reads inside a branch, such as
  `t > lag ? x[t - lag] : 0.0`, in scalar code, plates, scans and the terms of
  a sum. RK computes the integer conditions and positions from the bound
  inputs and refuses a position outside the array wherever its arm can be
  selected. The emitted read uses position one where the arm is not selected.
- A scan with `history=` can read any position of the prefix or an earlier
  output, so one scan can hold several series, for example a renewal model
  with several patches. Sums over `1:n` or `1:min(n, m)` of such reads
  translate too. A scan that computes positions this way carries its whole
  path, so its work grows with the square of the number of steps.
- A kernel can take a Julia function as an input, such as an infection rule
  `f(pressure, left, t)`. RK translates its body where the kernel calls it, so
  the source belongs to that function, and leaves it out of `src.inputs`. A
  function that holds captured values is refused. Use `compile_helper` for it.
- Arms also accept `isinf`, `isnan`, `isfinite`, `isodd`, `iseven`, integer
  arithmetic, an integer times a real, chained comparisons, tuples and sums
  over `1:n`. `permutedims(matrix)` translates.
- An integer that a scan carries no longer keeps the range of its seed.
  `x[k]` with such a carry `k` was accepted and could read outside `x`. It is
  now refused.

## 0.2.244

- `jax_source` emits `random_uniforms`, `random_normals` and
  `random_gammas` as one mapped draw over their counters. Before, a fill ran
  one loop step per draw, which on a GPU meant one device step after
  another: 1,000 normals took 20 ms there and now take 0.25 ms. The draws
  are the same. A batch of gamma fills on one CPU core can be slower than
  before, because it runs until its last draw is accepted.
- For a negative count the three fills throw an `ArgumentError` that names
  the fill. Portable C++ then returns status 1 (invalid input), where it
  returned 2, and JavaScript throws `JuliaError("ArgumentError", ...)`
  instead of a `RangeError`.

## 0.2.243

- `jax_source(...; float_type = Float32)` translates the random draws
  (`random_uniform`, `random_normal`, `random_bool`, `random_index`,
  `random_gamma`, their fills and `random_fold`) without JAX's 64-bit mode.
  Before, it refused them, and for `random_uniform` with a message about
  `Float64` keys that the caller had not passed. Folds, Bools and indices are
  the native ones, a uniform is the native `Float64` cut to 24 significant
  bits, and a normal agrees to `Float32` rounding. `random_fold` returns a JAX
  typed key in such a module. See
  [Random draws in 32 bits](../../docs/src/jax-random.md).

## 0.2.242

- `cpp_source` with `runtime = :portable` translates a helper that writes
  into an argument, or a copy of one, that is a new array only its call
  holds, such as `zeros(n)` or such a field of a record. It raised
  `CppEmissionError` (`` `s` is a view, or holds one, read after a write to
  its parent ``) where the helper also read a copy of another argument with
  the same element type. Portable C++ NUTS from ReactiveKernelMethods
  generates again. A helper called with one array twice still sees the write
  or is refused.
- That refusal names a local of a `@traceable` function. It raised a
  `MethodError` instead.

## 0.2.241

- `flatppl_source` now translates more array operations, with Julia's values
  and shapes:
  - Broadcasts and plates over matrices, columns and rows, such as `sd .* L`
    and `plate(x, reshape(x, 1, :))`. A vector is one column and an axis of
    length one repeats. Unequal axes that Julia rejects are still refused.
  - Matrix products `X * B`, `hcat` of vectors and matrices, `ones(n)`,
    `zeros(n)`, `reshape` with one colon and `vec` of any matrix.
  - Pointwise operations on vectors within a cell, with shared scalars or one
    scalar per cell, such as `phi .^ gaps[i]` and
    `dose[i] .* exp.(-k[i] .* t[i])`. A per-cell sum leaves out empty cells.
  - `vcat` of scalars and vectors within a cell.
  - `ifelse` in plates and broadcasts, `max`, dotted `^`, and
    `zero(eltype(x))` or `one(eltype(x))`.
- Still refused, now with their reason: a result per entry or a `vcat` within
  cells when a cell is empty, `for` and `while` loops, and
  `rk_cholesky_lower`.

## 0.2.240

- `flatppl_source` translates a kernel call inside a guard, such as
  `s > 0 ? normal(m, s).logpdf(x) : -Inf` in a plate. An arm can also
  call a prepared kernel or a Julia helper, use `elseif`, `ifelse`, `min`
  and integer literals such as `2 * x`, and assign local names before its
  value. RK protects each operation of the arm against unused inputs, as
  it does for a one-line arm. Array reads, repeated assignment and
  functions without a FlatPPL translation still fail.
- `flatppl_source` translates `sign` of a real and `floatmax(Float64)`.

## 0.2.239

- `flatppl_source` translates signed integer `div` with truncation toward
  zero and binary `min` on pairs of integers or pairs of reals. It checks
  divisors, integer overflow and index ranges at binding time.
- Initialized real sums over `1:n` keep their addition order. A plate can
  compute a moving weighted sum over the current series and an optional
  history vector. The emitted scan uses only the available lags.

## 0.2.238

- `jax_source(...; runtime_checks = :checkify)` leaves a failed runtime check
  to the caller's `jax.experimental.checkify`. Use it where your own JAX
  program calls module functions inside `jax.lax.cond` or
  `jax.lax.while_loop` under `jax.vmap`: JAX then runs both branches for
  every chain, and the default `:raise` can raise for a chain that never
  takes the branch. Wrap the program of one chain,
  `error, out = jax.vmap(checkify.checkify(step))(states)`, and call
  `error.throw()` after the compiled call. The default is unchanged. See
  [JAX runtime checks](../../docs/src/jax-runtime-checks.md).

## 0.2.237

- Accepts OutputSignatures 0.2 as well as 0.1.6 and later 0.1 versions, and
  pins 0.2.0. Before, an environment holding the current OutputSignatures did
  not resolve. ReactiveKernels calls none of the functions 0.2.0 removed.
- With OutputSignatures 0.1.12 or later, value metadata also describes
  `identity`, `copy`, `reverse`, `sort`, `diff`, `vec`, `permutedims`, `prod`,
  `count`, `any`, `all`, `dot`, `norm`, `diag`, `median` and `quantile` of
  standard arrays of machine reals.

## 0.2.236

- A batch prepared with `reuse = true` keeps its buffers when
  MutatingFunctions is loaded. From 0.2.199 to 0.2.235, loading that package
  first could make such a batch return a value inferred as `Any` and allocate
  on every call in proportion to its input. The results were right.

## 0.2.235

- With `branch_arms = :all`, the prepared Enzyme gradient keeps the same
  type when a summed plate gains its first row or rows start taking a
  different arm. Each binding uses generated reverse sweeps only for
  schedules checked at its own exemplar. Other calls use ordinary Enzyme
  differentiation, including a later call to a previously empty plate.

## 0.2.234

- `cpp_source` converts a kernel's own typed locals, as native Julia does.
  With `y::Float64 = n` and an integer `n`, C++ kept the integer, so `y * y`
  could overflow and a division by `s * s` could give `Inf`, without an error.
  `y::Int = x` of a `Float64` `x` that is no integer now raises the inexact
  conversion error (status 7 in the portable runtime). Locals inside a
  `let`, a loop or a helper were already converted.
- `flatppl_source` refuses a kernel's typed local that would change its
  value, such as `y::Int = x` of a `Float64` `x`. It emitted `x`. An integer
  held by a `Float64` local is still emitted as it is.
- `js_source` applies the stable rewrites across statements, as native
  preparation, `jax_source` and `cpp_source` do: with `v = exp(a)`,
  `log(v)` is `a`, where it was `Inf` for a large `a`.
- `prepare` reduces the converted cells of a plate held by a typed local.
  With `cells::Vector{Float64} = plate(...)` of integer cells, `sum(cells)`
  added the integers, which could overflow. Where the types of the plate's
  arguments are not declared, the reduction still reads the plate's own cells.
- Native code no longer reads memory it has not written when a typed local of
  another element type holds a plate or a scan, such as
  `cells::Vector{Int} = plate(...)` of `Float64` cells. It converted the new
  array before filling it, so a call could throw `InexactError` at random. The
  array now has the declared element type from the start.

## 0.2.233

- `partition_footprint` and `partition_footprints` report the same positions
  with `--check-bounds=yes`, which `Pkg.test` sets, as without it. Before,
  outputs that read different columns of one plate of reshaped views could each
  report the whole view there: too many positions, never too few.
- With either setting they now use the type of a cell's own array, such as an
  entry of a bound `Vector{Vector{Float64}}`, to see which method of a helper
  runs. A view that this method ignores is no longer reported.
- On Julia 1.12 and later they follow a helper that only returns
  `reshape(x, dims)`, as on Julia 1.10. Before, a reader of one column of such
  a block reported the whole block.

## 0.2.232

- `flatppl_source` now uses a package's `_flatppl_function_call` translation
  for scalar helpers inside broadcasts. For `f.(x)`, the hook receives a
  scalar argument even when `f(x)` has a separate whole-vector translation.

## 0.2.231

- `flatppl_source` translates a scan seeded by a real vector. It checks
  direct lags against the prefix, computes weighted sums over the available
  lags and can return the trajectory with or without the prefix.

## 0.2.230

- `flatppl_source` now translates support checks such as
  `x < 0 ? -Inf : -log_scale - x / scale` in scalar code and plate cells.
  Guarded arithmetic protects the derivative against unused operations
  such as `log(0.0)`. Guarded array reads remain unsupported.

## 0.2.229

- `flatppl_source` translates a plate of scans with one scalar seed per
  cell for each state field and a common nonempty step axis. A later plate
  can select a named output from each path. Vector results concatenate
  in cell order. Checked reads from packed arrays can use an offsets
  column with a final boundary beyond the last cell's starting offset.
  A scan using `history=` reports that unsupported feature directly.
- For generated scan arguments, the emitter also accepts explicit
  `getproperty` on named fields, `last` on a nonempty real vector and
  a scalar `Int` divided by a `Float64`.

## 0.2.228

- FlatPPL translates `A[r, cols]` with a scalar row and a vector of
  columns, `Base.vect` of computed `Float64` scalars and `cumsum` of
  a real vector. Within a plate, `length` counts the entries of each
  ragged cell. Regenerate the source and packed data together. In
  `flatppl_segments`, an empty real cell now has start marker 2 so
  its count is zero even though it occupies one padded position.

## 0.2.227

- `flatppl_source` reads `size(v, 1)` on real and integer vectors. Generated
  helpers can qualify a call with the module object itself, so a local
  argument named `size` leaves a qualified call to `Base.size` intact.

## 0.2.226

- `ReactiveKernels.js_source` translates a summed plate over a gather whose
  indices are bound. It raised `JSEmissionError` (`a _readonly_gather value
  is used at run time`), although the same kernel with live indices, or with
  the pointwise vector as its result, had a module.
- `js_source` translates a plate over a matrix column or row
  (`view(m, :, j)`, `view(m, i, :)`), read in place. It was refused unless a
  condition on bound data split the plate.

## 0.2.225

- `prepare_nonallocating` reuses every array a `@traceable` helper makes with
  `zeros`, `ones` or `copy`: several arrays returned in a tuple or named tuple,
  arrays made by another `@traceable` helper it calls, and arrays made inside a
  loop or a branch. Before, only a helper that made one array, filled it and
  returned it kept a buffer. An array still read in the next iteration, or
  passed to a function that may keep it, is made afresh on every call. No
  source change is needed.
- Fixes a gradient prepared from a nonallocating kernel with bound data. When a
  helper added to an array that depended on the bound data only, such as
  `out[i] = out[i] + D[i]`, every gradient call added to the previous call's
  array, so value and gradient grew from call to call.

## 0.2.224

- FlatPPL can translate a scan that carries several named real scalars
  and returns a trajectory of one of them. A plate can select a column
  from named step outputs.
- A scalar sum or product of an `Int` and a `Float64` has a real result.
  The integer input keeps its type for index checks.

## 0.2.223

- FlatPPL accepts real vector literals with computed scalar entries,
  including `Float64[1.0, sqrt(a), sqrt(b)]`.

## 0.2.222

- FlatPPL can add or multiply the entries gathered by each cell
  with a shared real scalar or a different scalar per cell.
- FlatPPL supports `A[rows, k]` for one column and unary `+` on real
  scalars, including inside a plate.

## 0.2.221

- FlatPPL preserves the single column of `sum(A; dims=2)` and
  supports `vec` of that result. Real addition accepts more than two
  arguments. A plate can gather from a shared real vector with one
  nonempty index vector per cell.

## 0.2.220

- `ReactiveKernels.js_source` translates a prepared kernel whose plate is
  split by a condition on bound data. It raised `JSEmissionError` (`getindex`
  of a `Base.RefValue{Int64}`), so whether a kernel had a JavaScript module
  depended on the values bound: with the default `branch_arms = :taken`, one
  whose rows took both arms had none.
- `js_source` translates `vcat` of numbers and vectors whose element types
  differ, such as `[x; 1]` for a `Vector{Float64}`, promoting them as Julia
  does. An integer literal converted to `Float64` (`limit::Float64 = 2`) no
  longer leaves its value out of the module.

## 0.2.219

- The prepared type no longer depends on which rows of the bound data a
  bound condition excludes. Binding computes the bound-only parts of a live
  branch's arms for every row, and one that failed anywhere, such as `c[y]`
  with `y == 0`, used to stay in its arm. In
  `x > 0 ? (y < 1 ? 0.0 : c[y] - x) : x` a single row with `y == 0` then gave
  the kernel another type, under `branch_arms = :all` too, and compiled its
  gradient again. A row that the bound conditions above such a part exclude
  never reads it, so the part is now cached with a placeholder in that row.
  This covers nested branches, the bound operands of a live `&&` or `||`
  condition, composed kernels, nested plates and scalar statements. Values,
  gradients and errors are unchanged. A row that only live conditions guard
  still keeps the failing part in its arm, where it throws if the arm is taken.

## 0.2.218

- With `branch_arms = :all`, a plate whose bound columns have exactly one
  row prepares the same program as for any other row count, so data that
  grows from no rows through one to several keeps one prepared type. Its
  live arguments may still broadcast over that row, whatever their shape.

## 0.2.217

- FlatPPL translates `x .^ 2` for `Float64` scalars and vectors, including
  squares inside fused broadcasts. Calls to `float` on `Float64` keep
  the original value.

## 0.2.216

- FlatPPL reads matrix dimensions with `size(A, d)` and keeps the
  selected axis in the target expression. Scalar powers with positive
  bases can use real exponents such as `size(A, 2) / 2`.
- Both `2pi` and `2π` bind the same constant. Eager selections can use
  literal Boolean flags.

## 0.2.215

- FlatPPL checks authored argument types on intermediate results. It
  supports mixed real scalar and vector `vcat`, literal squares in Julia
  helpers and scalar Boolean inputs for eager `ifelse`.
- Cell plates can select scalar blocks and gather from equal-length
  vectors combined with `.*` and `exp.`. Each operand keeps its own
  block offsets and selectors.

## 0.2.214

- FlatPPL can gather local indices from packed vector blocks, add aligned
  observations and reduce pointwise results within each cell. The integer
  form of `flatppl_segments` supplies the cell number for each row.
  Binding checks every index against its selected block.

## 0.2.213

- `partition_footprints(kernel, args...)` returns the footprint of each
  output of a kernel separately, in the order its WANTs were requested: a
  vector with one `partition_footprint` result per output.
  `partition_footprints_kernel(kernel)` is its prepared form. All outputs
  share one lowering and one compilation, where asking per output took a
  prepared kernel and a compiled footprint kernel each. Outputs that share
  a view, or a plate of views, keep their own positions. Outputs that
  depend on a `plate_cell` or `plate_partition` are still lowered one by
  one.

## 0.2.212

- `ReactiveKernels.flatppl_source` accepts `A[:, k]` and
  `getindex(A, :, k)` for a checked scalar column index. A Julia helper
  receiving the column selects its method for a copy. Passing
  `view(A, :, k)` still selects the method for a view.

## 0.2.211

- `ReactiveKernels.flatppl_source` checks the declared row count and
  width when a plan assembles selected rows into a matrix. Subsequent
  operations can read the matrix, including a view of one column.

## 0.2.210

- `ReactiveKernels.flatppl_source` checks the arguments of a typed
  child kernel inlined inside a `let` block. It can select between
  available real values using equality and inequality guards.
- A plate can multiply two independently selected matrix rows
  elementwise when the rows have equal widths.

## 0.2.209

- `ad_pullback`, `ad_value_and_pullback` and `ad_value_and_pullback!` on a
  prepared pullback check whether a seed, argument or destination shares
  memory with what the call reads or writes without allocating, at a cost
  linear in the number of bound data fields. Bound data with hundreds of
  fields made these checks allocate and grow quadratically: about 1 ms and
  780 KB per call at 336 fields.

## 0.2.208

- A strided real matrix, or its transpose or adjoint, times a strided vector of
  the same element type, and a row vector times a strided matrix, make Base's
  BLAS `gemv` call directly in prepared programs: in the native body and in a
  NonAllocatingKernel's product steps. Base reaches it through LinearAlgebra's
  `gemv!`, whose symmetric and Hermitian fallback is a call dispatched at run
  time. For views (not for a `Matrix` times a `Vector`), native Enzyme reverse
  compiled that call as `runtime_generic_augfwd` and `runtime_generic_rev` with
  a boxed `Char`, so the derivative check warned and `type_stability = :error`
  refused the program: for example, a sampled matrix times a plate cell's
  sampled vector, both views of the sampler's parameter vector. Values are
  Base's, bit for bit; operands BLAS cannot take (a stepped view's rows) are
  summed in Base's generic order.

## 0.2.207

- `ReactiveKernels.flatppl_source` supports scaling a real matrix
  supplied directly as a plan input. Elementwise plates can pair
  direct and reshaped matrices with matching row and column counts.
- Select a matrix column with `view(A, :, k)`. The emitter also handles
  products of several real factors and eager scalar range checks.
- **Breaking:** Generated FlatPPL signatures omit inputs used only for
  checks or unused by the plan. Keep supplying all original Julia inputs
  for validation and bind only `src.inputs` when calling the result.
  A constant result uses a value binding.

## 0.2.206

- A `jax_source` module now evaluates a derivative rule whose integer
  argument is a prepared integer known while tracing (a `StaticInt`), such as
  the trial or observed count of `loggamma(a + n) - loggamma(a)` or of a
  beta-binomial law with a traced shape. The call passes that integer to the
  rule as a JAX value; before, the rule's branch on it raised `cond branch
  outputs must have the same pytree structure`.

## 0.2.205

- `ReactiveKernels.flatppl_source` supports elementwise scaling of a
  packed real matrix by a real scalar. It uses the supplied length of
  a packed range directly when both endpoints share a checked offset,
  so the offset can remain in the data.

## 0.2.204

- `ReactiveKernels.flatppl_source` can reshape a real vector or a
  packed view into a matrix in Julia's column order. It checks both
  dimensions and retains the matrix shape through elementwise plates.

## 0.2.203

- `ReactiveKernels.flatppl_source` checks nested kernel argument
  types in plates and scans. A plate can also select complete rows from
  a matrix in group order. A scalar scan can read several aligned
  sequences. A plate can sum elementwise products, sums or differences
  of the same ragged vector while preserving empty cells.

## 0.2.202

- `ReactiveKernels.flatppl_source` supports real matrix-vector products,
  scalar tuples with literal field selection and slices with checked
  integer offsets. Whole-array calls use the corresponding Julia methods.
  Model packages can specialize `_flatppl_function_call` for their own
  operations.

## 0.2.201

- `ReactiveKernels.flatppl_source` translates a single deterministic kernel
  result into core FlatPPL function definitions. It supports captured scalar
  helpers, prepared calls, checked vector gathers, elementwise plates and
  scalar scans. `ReactiveKernels.flatppl_segments` packs unequal-length
  vectors for a per-cell sum.

## 0.2.200

- `ReactiveKernels.DistributionParameterFailure(message)` is a
  `NumericalFailure` for a distribution argument computed at a trial point.
  JAX rejecting functions return negative infinity. Portable C++ returns
  status 12 and the exception runtime throws
  `rk_cpp::distribution_parameter_failure`. JavaScript reports a
  `JuliaError` named `DistributionParameterFailure`.

## 0.2.199

- `ad_split_report() do ... end` returns the block's value and one report per
  completed AD preparation in the current task. Each report says whether RK
  split the program for native Enzyme, why, and how many pieces it emitted.

## 0.2.198

- `jax_source` now emits a `plate_cell` at a runtime one-based linear
  position. The selected cell uses the plate's broadcast domain and scalar
  body. A pointwise vector gather such as `x[group]` reads only the selected
  index, including when both inputs are prepared data. Unsupported row
  computations raise `JAXEmissionError`.

## 0.2.197

- `jax_source` translates descending loops such as `for i in length(x):-1:1`
  in kernels and `@traceable` helpers. A literal step of `-1` visits signed
  integer indices in Julia order, including in back substitution.

## 0.2.196

- `jax_source` resolves calls such as `T(c)` in lowered Julia helpers
  with a bound `where T` parameter. This lets kernels use
  `Bessels.besselk0(x)` and `Bessels.besselk1(x)` for positive `Float64`
  inputs. Guard zero in the kernel when the surrounding expression has
  a finite limit there.

## 0.2.195

- `partition_footprint` follows fixed slices such as `m[:, 2]` inside a
  plate that reshapes a packed view into each member matrix. Each member
  contributes its own positions, even when row counts differ or are zero.
  Dynamic columns, whole-matrix uses and eager copies stay conservative.

## 0.2.194

- `random_index(key, counter, n)` draws a uniform `Int64` in `1:n` for a
  positive runtime `Int64` count. Julia, C++, JAX and JavaScript give the
  same index. Retries leave other counters untouched. JavaScript vector
  reads now accept `BigInt` indices, including results of `random_fold`,
  and check their bounds at runtime.

## 0.2.193

- `plate_cell` and `plate_partition` preserve indexed reads in calls such as
  `combine(items[j], other[k])` when `kernel_from_expr` supplies `combine`
  through `bindings`. A producer that supports row selection runs only at
  the requested rows when all its readers use those rows.

## 0.2.192

- `plate_cell` and `plate_partition` recognize ordinary row helpers supplied
  through `bound`. A singleton function such as a wrapper around
  `[z[i] for i in indices]` gets the same row and footprint checks as a
  named call. Rebinding the helper or changing the types used to select its
  method cannot reuse the previous method's row program.

## 0.2.191

- Reading back a printed kernel now builds ports typed with `typeof(M.f)`
  and graph constructor arguments such as `Symbol("##selected#1")` without
  evaluating generated Julia code. The builder checks that the names refer
  to Julia's own `typeof` and `Symbol`.

## 0.2.190

- In `prepare_nonallocating`, plate cells can reuse storage for a dense
  array scaled by a number (`a * row`, `row * a`, `row / a` or `a \ row`)
  and for a broadcast through a callable input such as `f.(row)`.
  In particular, `row / a` now works for rows of different lengths,
  including empty rows, where it could throw a `DimensionMismatch`.
  After row lengths change, repeated gradients can reuse the new broadcast
  buffers without resizing the original buffers or their shadows.

## 0.2.189

- In `prepare_nonallocating`, a call through a HAVE port whose static type is
  a singleton function type (`f::typeof(g)`, or an exemplar or bound value
  `g`, as RKPPL types a captured callable) is the call `g(...)`: a registered
  `MutatingFunctions.apply!!` form of `g` keeps its cache slot as the call by
  name does, and a warm call allocates nothing for it. A call through any
  other port, such as a closure with captures, still runs as one operation.

## 0.2.188

- `prepare_workers(prepared, n)` makes independent value and gradient
  workers from a nonallocating kernel prepared with reverse `AutoEnzyme`.
  Workers share a snapshot of fixed arrays that both programs only read.

## 0.2.187

- `required_input_names(spec; have, want)` and `required_input_names(plan)`
  list the inputs to pass to a smaller cut. The tuple keeps direct results
  and inputs needed for shape, alias and nested call checks. An unused
  argument's own type declaration alone does not keep it in the list.

## 0.2.186

- `prepare_ad` now accepts `retain` on a `NonAllocatingKernel` with reverse
  `AutoEnzyme`. Gradient calls reuse the prepared buffers. Calls that return
  retained values take an owned snapshot from the same sweep.

## 0.2.185

- The nonallocating extension now requires MutatingFunctions 0.1.10.
  MutatingFunctions supplies matrix addition with `UniformScaling`, unary
  minus on dense arrays, matrix `permutedims` and copying a contiguous
  vector view. Loading ReactiveKernels no longer changes how those calls
  dispatch. Differentiated copies still leave a wrong-sized buffer intact.

## 0.2.184

- When a plate gradient packs a strided row of a new length for a SIMD
  loop, later cells reuse the new buffer. Since 0.2.175 each cell could
  allocate its own copy. The earlier buffer keeps its length.

## 0.2.183

- Python 3.12 can import `jax_source` modules that use `get(A, i, default)`
  on numeric arrays. The helper now names its return type as `jax.Array`.

## 0.2.182

- JAX modules exported with `runtime_checks = :nan` now offer
  `checked_value_and_grad(f)` for scalar functions named by `rejecting`.
  The result includes a check code per evaluation, so a compiled loop can
  retain a failure even when it discards the proposal. `raise_failed(code)`
  reports the diagnostic on the host without rerunning the function.
  **Breaking:** If a `:nan` export already uses either new name in
  `functions`, rename that entry to avoid shadowing the diagnostic helper.

## 0.2.181

- `partition_footprint` follows fixed slices such as `a .* M[:, 1]` through
  a reshape of a packed view. It counts only the selected column when
  the reshape shares storage. A copy still reads the full block.

## 0.2.180

- `plate_partition` and `plate_cell` now evaluate `f.(z[group])` at the
  selected rows when `f` is a kernel input, including a bound closure.
  Previously, strict locality rejected the broadcast through an input
  even when the same function worked by name.

## 0.2.179

- `jax_source` now returns packed matrices as `(values, shapes)`. Each matrix
  retains its column-major entries and both dimensions, including when one
  or both dimensions are zero. The pair occupies one slot in a tuple or
  one key in a named result.

## 0.2.178

- `jax_source` now translates a call when another recipe supplies the function
  or type directly. A function could produce invalid Python and a type could
  cause the exporter to reject the call.

## 0.2.177

- `jax_source` and `cpp_source` distinguish named tuple fields from assignments
  inside their values. A loop that builds `(f = x[i],)` no longer carries an
  unchanged local `f`. This lets JAX translate the loop even when `f` is a
  function.

## 0.2.176

- A `jax_source` module can now trace `id > 0 ? sum(R[id]) : fallback` when
  the table has no rows. JAX used to raise `IndexError` even when every cell
  took the fallback. This works for fixed-width and ragged numeric rows,
  including a read of just `length(R[id])`. A cell that takes the read on a
  table without rows raises `BoundsError`.

## 0.2.175

- Repeated gradients of a `prepare_nonallocating` kernel keep their prepared
  buffers at the same length, including inside ragged plates. A step that
  needs another length uses fresh storage. Resizing a buffer could leave
  Enzyme's shadow too short and corrupt memory on a later call. The extension
  now requires MutatingFunctions 0.1.9 or later.

## 0.2.174

- A summed plate that divides by `1.0 * exp(u)` now keeps a finite slope
  at tiny scales such as `u = -700`, including when the denominator is
  selected by a lazy branch. The stable rewrite computes the shared
  reciprocal as `exp(-u)` in the product's floating-point type. This also
  applies to explicit `inv(1.0 * exp(u))` and `inv(exp(u) * 1.0)`. Results
  at ordinary scales can change in the last digits. As with other stable
  rewrites, `simplify = false` keeps the literal arithmetic.

## 0.2.173

- A `let` or loop that binds the name of a module global no longer breaks other
  reads of that global in the same recipe or helper: `(let g = x; g end) + g`
  adds the global `g`. It raised `UndefVarError`. A nested function may now
  also have such a `let` block assign the name, `(let; g = v; g end) + g`;
  `compile_helper` refused it.
- `jax_source` translates a tuple or named tuple that holds a function or a
  type, `(f, b) = (abs, sum(xs))`, within a recipe, between recipes and in a
  plate cell. It returned a module that Python could not import.
- Loading CategoricalArrays after preparing a first model no longer makes Julia
  compile part of the plate lowering again.

## 0.2.172

- A native kernel that only sums a plate now accepts `break` and `continue`
  in a loop inside the cell. They stop or skip work within that row and
  leave the following rows unaffected. Previously, preparation raised
  `SimdError` when Julia expanded `@simd` on the outer loop.

## 0.2.171

- In `prepare_nonallocating`, a plate whose cells read strided rows of a shared
  matrix with a `@simd` loop (`A[b, :]`) chooses once per call between reading
  them in place and copying them into a buffer. Its gradient now reads rows
  under 48 entries in place, which took 0.82 to 0.92 of the time over rows of 16
  to 28 entries and about the same from 32. The value keeps its bound of 32.
  This needs rows whose length the sizes of the shared operands decide, in cells
  with no other buffers; other gradients still copy every such row. Where the
  choice changes, results can differ by rounding, since the loop sums in another
  order.

## 0.2.170

Runtime recipes and `compile_helper` now build typed comprehensions,
single-argument callbacks such as `(i::Int) -> w[i]` and callbacks with
explicit locals such as `local t::Float64` without evaluating Julia source.
The comprehension converts each element and the local converts each write.
The callback rejects a mismatched argument with a `MethodError`.

## 0.2.169

- `kernel_from_expr` and `KernelSpec` keep the identity of a type supplied
  through `bindings`. With `T = Float64`, Julia now infers `Float64` for
  `T(0.0)` and `T(xs[i])` in a plate over a vector of doubles. Previously
  these calls inferred `Any` and could trigger warnings during preparation
  of both the kernel and its reverse derivative.

## 0.2.168

- Generated graph constructors can take static arguments written with
  `Core.Expr`, `Core.QuoteNode` and `Core.GlobalRef`, including nested calls
  and tuples. These arguments no longer force Julia to evaluate the entire
  kernel definition. Each build reconstructs them from its own values.

## 0.2.167

- `cpp_source` and `cpp_entry` translate `DataAPI.levels(x)` for plain
  numerical vectors and portable text inputs. The entry computes the sorted
  distinct labels and their count from the data at run time. A categorical
  column still needs its pool supplied separately.
- C++ emission decides `isa` tests on fieldless dispatch tags at translation
  time, including a helper's default argument. The decision survives a
  single assignment, including the temporary Julia introduces for `||`.

## 0.2.166

- A typed `@kernel` input named `zero` now works in a summed plate. On Julia
  1.10 the generated loop tried to call the input vector as `zero(n)`.

## 0.2.165

- A `jax_source` module traces a guarded scalar index into a plate cell's row
  when every row is empty: `id > 0 ? r[id] : fallback`, `isempty(r) ? 0.0 :
  r[1]`, the same read in a loop whose number of steps is data, a write
  `w[id] = v`, and an entry or a column of a matrix per cell (`x[1, 2]`,
  `x[:, j]`). A table that the program computes has no columns then, and JAX,
  which traces both arms of a branch, raised `IndexError: index is out of
  bounds for axis 0 with size 0` although no cell takes the read (snag
  `emit-the-jax-mod-ccef7164`). An index that does run on an empty row raises
  `BoundsError`, as in Julia. Where the table has columns the trace is
  unchanged.

## 0.2.164

- `y / exp(u)` and `y / (c * exp(u))` keep their value where `exp(-u)`
  overflows but `exp(u)` is still nonzero (`u` from about -745 to -709.78 in
  Float64). A zero `y` gave `NaN` there and a small one `Inf`; they now give 0
  and the finite quotient, and a zero `y` has a finite derivative. The rewrite
  applies the exponential in two equal factors, `h = exp(-u / 2)` and
  `y * h * h`, in scalar and dotted calls and in plate cells that have their
  own scale, so those results may differ from 0.2.154's in the last digits. A
  plate whose cells share one scale runs in two copies, as one with a lazy
  denominator already did: where `exp(-u)` is finite its cells multiply by that
  one reciprocal as before, and elsewhere each cell applies the two factors.
  `cpp_source`, `jax_source` and `js_source` translate the same formula.

## 0.2.163

- A `jax_source` module no longer raises `BoundsError` for valid data where a
  plate cell loops over a range whose end or start is data, as in
  `for i in 1:n; t += r[i]; end`, and the cells take different numbers of
  steps. JAX runs such a loop's body for every cell until the longest loop ends,
  and the checks of a cell that had finished read one step past its own last.
  They now hold there, as those of `while` loops and scans do. An index that is
  out of range in a step the cell takes still raises.

## 0.2.162

- `cpp_source` and `cpp_entry` translate a destructuring assignment
  `(a, b) = f(x)` in a plain helper on Julia 1.11 and later too, and with it
  `logbeta` and `beta`. 0.2.141 added this, but it only took effect on Julia
  1.10: newer versions copy the iteration state between two names, and the
  helper was still refused with "call to `indexed_iterate` … has no C++
  translation". See [Functions and calls](../../docs/src/cpp-functions.md).

## 0.2.161

- Concatenating more than 32 operands, such as `hcat` of a design matrix's 33
  columns, `vcat`, a matrix literal or a vector literal, no longer dispatches
  at run time in prepared and non-allocating programs or in their gradients,
  so `type_stability = :error` accepts it and the default no longer warns.
  Julia leaves a splat of more than 32 operands a call dispatched at run time;
  the operands are now passed one by one. Results are unchanged (snag
  `rkbrmi-large-pro-61552a70`).

## 0.2.160

- A helper built by `compile_helper` that calls another such helper infers the
  same concrete type whichever of the two is inferred first. Before, the outer
  one inferred `Any` unless the inner one had been inferred already, and
  `prepare(...; type_stability = :error)` refused a kernel calling it. The same
  holds for a kernel with keywords or defaults that calls another one.
- A helper that only calls a bound `KernelSpec`, as in `child(x .* a)` or
  `child.(xs)`, holds that kernel prepared when the helper is built, so the
  call infers its type and no longer looks the kernel up on every call. A later
  edit of the child's graph does not change the helper. A helper that uses the
  kernel in any other way, such as `child(; want = :y)`, keeps the graph.
- Such a helper exports more: `js_source` translates it, where it refused the
  call for its `Any` result, and `jax_source`, `cpp_source` and `js_source`
  translate a called kernel with keywords or defaults, given or omitted.

## 0.2.159

- A plate cell calling a function input as `fn(z[i])` now tracks the
  selected row of `z`, including when the input has a generated name.
  If a bound singleton function provably ignores a view argument, the
  cell's footprint omits the rows of that view.

## 0.2.158

- `cpp_source` translates `Base.OneTo(n)` of an `Int64` as the unit range
  `1:n` (empty, with the stop 0, for a negative `n`), in loops, plates,
  `length`, `first`, `last` and indexing. A `Base.OneTo` HAVE, alone or inside
  a record, crosses the portable record ABI as a `UnitRange` does, by
  `rk_first` and `rk_last`; endpoints no `Base.OneTo` has (a first other than
  1, a negative last) return status 1. Both stopped with `CppEmissionError`.
- `jax_source` translates `Base.OneTo(n)` as `1:n` too: in loops, generators
  and comprehensions, as a plate's domain, and as a value. It stopped with
  `JAXEmissionError`; a `Base.OneTo` HAVE already translated.

## 0.2.157

- A comprehension whose entries read an array of number arrays, such as the rows
  a plate collects, fills one reused buffer in a `prepare_nonallocating` program
  and its gradient, as one that reads a matrix does:
  `m = [sum(rows[t - l + 1][l] * w[l] for l in 1:min(t, d)) for t in 1:n]`.
  The rows may differ in length. It previously ran Julia's `collect`, which
  allocated the result on every call, and its shadow on every gradient.
- The check that keeps a reused buffer apart from the inputs passes over
  undefined entries of an input array. It previously threw `UndefRefError` even
  when the program never read them.

## 0.2.156

- `js_source` translates the counter-based random draws (`random_fold`,
  `random_uniform`, `random_normal`, `random_bool`, `random_uniforms`,
  `random_normals`, `random_gamma`, `random_gammas`) by emitting Random123's
  Threefry2x32-20 block with its BSD license notice in 32-bit JavaScript
  operations. Folds, uniforms, Bools and central-region normals agree bit for
  bit with native Julia, `cpp_source` and `jax_source`; tail normals and Gamma
  draws agree to rounding. `random_fold` returns a signed 64-bit `BigInt`,
  random primitives, key-only `Int64` module inputs, and bound 64-bit `Int64`
  keys accept either an exact `Number` integer (`|x| <= 2^53`) or a 64-bit
  `BigInt`, and `js_run` encodes `BigInt` inputs and decodes `BigInt` outputs
  to `Int64`. Before, random draws raised `JSEmissionError`. See
  [Random draws](../../docs/src/random.md).

## 0.2.155

- `jax_source` works in Julia scripts that call documented helpers such as
  `random_normal` without loading `REPL`. The generated Python functions keep
  the original Julia docstring text, including the indentation of signatures.

## 0.2.154

- The generated plate reverse covers a plate whose cells compute shared work
  at their first cell. The native lowering keeps shared work that may throw,
  such as `log(sigma)`, inside the cell loop, computed once under the first
  cell's flag, when per-row work ahead of it has an effect or is not proven
  pure, so that the first cell's exceptions and effects keep their order
  (0.2.49). The generated reverse now computes that work at the first cell
  too, after the first cell's own work, sums its cotangent over the cells and
  sweeps it once after the loop. Such a plate reports `"rule"` in
  `plate_reverse_report` where it reported "cell loop does not end by
  accumulating the total", and takes the one-pass schedule where it applies.
  Its cells keep their order. A one-axis plate's checks of its operands'
  storage read the linear range its cells address, so its reverse reads
  operands directly and keeps the bounded quotient schedule, except for a
  quotient that reads the first cell's work, which divides exactly. Under
  the `"vector"` setting it reports "its sweep is not vector code: a cell
  computes shared work at its first cell".
- A plate that runs in two copies, chosen by whether the reciprocal of a lazy
  denominator's scale is finite, no longer throws `UndefVarError` in the copy
  where it is not when its cells carry a value from one cell to the next: shared
  work computed at the first cell, or work computed once per entry of one axis.
  The second copy now declares its own name for such a value above its loop. Its
  value and its gradient were both affected.

## 0.2.153

- `cpp_source` with `runtime = :exceptions` again returns C++ that compiles for
  a kernel calling a derivative rule whose graph assigns a local in the arms of
  a conditional, as the Chinese restaurant process and negative binomial
  densities of ReactiveKernelsDistributionKernels do. Since 0.2.97 the rule's
  functions kept internal tokens in place of those locals, which compilers
  reject. The portable runtime was right. A local of such a function that
  nothing reads is now `[[maybe_unused]]`, as elsewhere.

## 0.2.152

- In generated C++, a view sees a later write to its parent, as in Julia.
  `w = view(a, 1:2); a[1] = 100.0; sum(w)` read the old `a[1]` in the exception
  runtime, and `view(a, idx)` did in both, with no error. Now `view(v, a:b)`,
  `view(A, :, j)` and `view(A, a:b, j)` point into their parent in the
  exception runtime too, so helpers, closures, loops and conditionals that
  hold one see the write. `view(v, idx)` still copies its entries, and copies
  them again where it is read after a write to `v` or `idx`. Where that is not
  possible, as for one chosen by a conditional and read after the write,
  `cpp_source` raises a `CppEmissionError` that names the local or port;
  `copy(view(v, idx))` keeps the old entries. The exception runtime also refuses
  a view read after a loop or an arm assigned its parent's name another array,
  as it has freed the first. See [C++ views](../../docs/src/cpp-views.md).

## 0.2.151

- `compile_helper` accepts a lambda, `do` block or generator that assigns its
  own locals: `sum(map(x) do v; y = v^2; y + 1; end)`. Names follow Julia's
  scope rules, and a local hides an entry of `bindings`. The helper's own body
  may assign locals next to a nested function too, such as
  `s = sum(x); map(v -> v - s, x)`. Before, each raised `ArgumentError`. A
  recipe of a `KernelSpec` built from an expression accepts the same forms.
  `jax_source` and `cpp_source` translate the lambdas and `do` blocks, and still
  refuse a helper's generator.
- `jax_source` translates `map` of a helper's lambda, `do` block or named
  function over vectors. Before, it raised `JAXEmissionError`.
- `jax_source` keeps an assignment that a `let` block makes to a local around
  it: `y = v; let k = 3.0; y = k * y; end; y` is `3v`. Before, every kernel
  with such a block returned a wrong value in JAX, here `v`. `cpp_source` and
  native kernels were right.
- A nested function that assigns a variable of the scope around it, or reads
  one that is assigned again later or may have no value yet, still raises
  `ArgumentError`. The message now names the variable. See
  [Helpers supplied at runtime](../../docs/src/graphs.md).

## 0.2.150

- `cpp_source` translates a message written as a call, `string("got ", n, " rows")`,
  as the interpolation it equals, and `join` of a vector, a tuple or a
  generator with its delimiters. The size checks StanBlocks' `@deffun` writes
  into a function build their messages this way, so a function with one no
  longer stops with ``call to `string` ... has no C++ translation``. The
  exception runtime's text is Julia's; the portable runtime reports the status
  alone, after computing each value in order. See
  [C++ functions](../../docs/src/cpp-functions.md).

## 0.2.149

- `cpp_source` translates `findall(v)` of a Boolean vector and `findall(f, x)`
  of a numerical vector, unit range, vector of text or categorical column, in
  both runtimes: every position where the entry, or `f` of it, is `true`, in
  order, as a vector of `Int64`s. It raised `CppEmissionError` before. See
  [C++ summary operations](../../docs/src/cpp-summaries.md).

## 0.2.148

- `cpp_source` and `cpp_entry` translate `view(v, :)` of a vector in both C++
  runtimes, as `view(v, 1:length(v))`. A vector read as one row,
  `reshape(view(v, :), 1, length(v))`, translates too. Before, the `:` raised
  `CppEmissionError`. See [C++ arrays](../../docs/src/cpp-arrays.md).

## 0.2.147

- `cpp_source` and `cpp_entry` translate
  `ReactiveKernels._runtime_check(valid, failure)` in both C++ runtimes, for
  every exception type a `throw` translates. A false or `NaN`-comparing
  predicate gives `failure`'s status in `:portable` (1 for an `ArgumentError`,
  11 for a `ReactiveKernels.FactorizationFailure`) and throws its C++
  exception in `:exceptions`; a true one does nothing. Before, the call raised
  `CppEmissionError`. See [C++ source](../../docs/src/cpp.md).
- The exception runtime builds an exception with a literal message where it
  throws it. A check whose exception is passed to it, or to a helper, allocates
  nothing when it passes.

## 0.2.146

- `compile_helper` accepts a read-only `do` block wherever it accepts the same
  lambda: `sum(map(x) do v; v^2 + 1; end)` builds like
  `sum(map(v -> v^2 + 1, x))`. Before, it raised `ArgumentError`. A
  `KernelSpec` built from an expression accepts one in a recipe too.

## 0.2.145

- `cpp_source` translates a number read as the one-entry collection it is in
  Julia, in both runtimes: `length(x)`, `firstindex(x)` and `lastindex(x)` are
  1, `isempty(x)` is `false`, `eachindex(x)` is `1:1`, `size(x)` is `()`, and
  `x[1]`, `x[end]`, `x[]`, `first(x)`, `last(x)` and `copy(x)` are `x`.
  `sum` and `prod` of `x`, with a function or `init` too, `for e in x` and
  `sum(f(e) for e in x)` read that one entry. An index other than 1 is Julia's
  `BoundsError` (status 3 in `:portable`), as is a dimension below 1 in
  `size(x, d)`. So a generated program can read
  `max(length(lo[i]), length(loc[i]), 1)` whether `lo[i]` is a number or a
  vector. Before, `length(x)`, `x[1]`, `sum(x)` and a loop over a number
  emitted C++ that did not compile (snag `cpp-number-lengt-21bd5dba`).
  `x[1:1]` and `x[:]`, which Julia has no method for, are refused.

## 0.2.144

- A `UnitRange{UInt64}` input of portable C++ compiles with Clang, and an
  endpoint above `typemax(Int64)` is an inexact conversion (status 7). Before,
  Clang refused the generated source, and a GCC build read such an endpoint as
  a negative number. A record that returns a unit range of `Int32`, `UInt32`
  or `UInt64` also compiles with Clang now. See
  [Aggregate C records](../../docs/src/cpp-aggregate.md).

## 0.2.143

- `cpp_source` and `cpp_entry` give a power of two floats the type Julia
  gives it: a `Float32` to a `Float64`, also as `.^`, is a `Float64`. It took
  the type of the base, so `2.0f0^0.5` came back rounded to single precision
  with no error. An integer exponent still keeps the type of the base. A
  negative float to a NaN power is NaN, as in Julia, where the generated code
  reported a domain error. See
  [C++ summary operations](../../docs/src/cpp-summaries.md).

## 0.2.142

- `kernel_from_expr(definition; mod, bindings)` builds either a function graph or
  a pure object with named endpoints from a Julia expression, without installing
  definitions. Pass the object as a binding to splice `child(x).value()` into
  another graph. `KernelSpec(definition; mod, bindings)` still requires a
  function graph.

## 0.2.141

- `cpp_source` translates `similar(A)`, `similar(A, T)`, `similar(A, dims...)`
  and `similar(A, T, dims...)` of a numerical vector, range or matrix, with
  integer extents or one tuple of them: a new array, as
  `Array{T}(undef, dims...)` already was. It also translates SpecialFunctions'
  `logabsgamma` and `logabsbeta` of `Float64`, `Float32` or integer operands,
  and with them `logbeta` and `beta`, which call `logabsbeta`. Above 8 the
  larger operand keeps SpecialFunctions' own formula, so two large log-gammas
  never cancel. `similar` and `logbeta` raised `CppEmissionError` before
  (snag `cpp-source-simil-969733fe`). See
  [C++ special functions](../../docs/src/cpp-special-functions.md).
- `cpp_source` translates a splat `f(xs...)` whose `xs` is a tuple or named
  tuple: its values are arguments in place, and `xs` is evaluated once. A
  splatted vector is still refused, because its length is data. `promote` of
  real numbers translates too, and so does a destructuring assignment
  `(a, b) = f(x)` in a plain helper read from its lowered code.

## 0.2.140

- `cpp_source` and `cpp_entry` translate a power of two integers, such as
  `modes[1]^2`, `2^depth` or `v .^ 2`, in both C++ runtimes, with Julia's
  values: the result has the type of the base and wraps in it. A negative
  exponent of an integer base is Julia's `DomainError` (portable status 4),
  unless the base or its negation is one; a negative literal, as in `x^-2`,
  gives a float. Before, these raised `CppEmissionError`. A negative float to
  an odd integer power past 2^53 keeps its sign. See
  [C++ summary operations](../../docs/src/cpp-summaries.md).

## 0.2.139

- Binding data to a plate preserves the values and prepared kernels captured
  by a branch when its support check is precomputed. In particular, evaluating
  or differentiating a censored observation's `logcdf` no longer fails with
  `UndefVarError: prepared standardized not defined`.

## 0.2.138

- Generated portable C++ can compute a dotted vector directly in its only
  reader's `vcat` loop even past 128 entries. The limit still applies when
  the loop needs `cumsum`, to preserve Julia's pairwise rounding.

## 0.2.137

- `cpp_source` translates `axes(number)` as `()` and `axes(number, d)` as
  `1:1` for positive `d`. `Base.Broadcast.broadcast_shape` combines tuples
  of integer unit ranges at run time, expanding singleton axes and retaining
  trailing dimensions. Incompatible axes give status 1 in `:portable`.

## 0.2.136

- Generated C++ sums a `cumsum` past 128 entries, pairwise as Julia does, in a
  recursion with internal linkage that takes only the arrays it reads and
  writes, by value (`rk_cpp::cumsum_pairwise`). As an opaque call that could
  reach the portable runtime's context, it kept Enzyme from bounding a later
  loop over the sum's result, which then grew a cache on every gradient call,
  even where the recursion never ran, as in the fallback of a 0.2.134 step
  vector. For the simplex program of snag `cpp-1d-vector-op-1c364436`, the
  gradient with a workspace takes 5 %, 5 % and 6 % less time at K = 5, 20 and
  50 (186.2, 503.2 and 1164.6 instead of 196.2, 531.2 and 1238.2 ns), level
  with a hand-fused copy (188.2, 508.2 and 1159.1 ns); without the step
  vector's fusion, 5 %, 4 % and 7 % less. Values, statuses and gradients are
  unchanged, bit for bit. A test now checks that a fused step vector reports
  Julia's first error where a later entry fails with another. See
  [C++ vector chains](../../docs/src/cpp-vector-chains.md).

## 0.2.135

- `cpp_source` and `cpp_entry` translate `findfirst(f, v)` of a vector of
  text and of a categorical column too, as 0.2.127 does of a numerical vector:
  `f` of each entry in order until it is `true`, giving that position or
  `nothing`. Such inputs cross the portable runtime's record ABI; the
  exception runtime takes vectors of numbers. A categorical column's entries
  are its labels, so `findfirst(isequal(x), labels)` is the first position of
  `x` among them, and `findfirst(isequal(label), levels)` a label's position
  among given levels. So a factor coding such as
  `Int(findfirst(isequal(value), level_values))` in a plate cell translates
  over text levels too; `Int` of `nothing`, for a label the table lacks, is
  Julia's `MethodError` (status 10). An order passed as `f`, as in
  `findfirst(<(x), labels)`, is still refused.

## 0.2.134

- Generated portable C++ computes a dotted vector that only the next recipe
  reads inside that recipe's `vcat` loop, with no array of its own, and sums a
  `cumsum` of it there as a running sum (snag `cpp-1d-vector-op-1c364436`).
  This is the step vector `w` of the simplex transform
  `w = u ./ sqrt.(j .* (j .+ 1))`, `z = vcat(0, .-(cumsum(w) .+ j .* w))`. The
  loop runs where every array it reads has the vector's length, of at most 128
  entries, read without reporting an error (`rk_cpp::quiet_length`); there
  Julia's `cumsum` adds the entries one after another. Elsewhere the vector is
  computed first, as before. Values, errors and gradients are unchanged, bit
  for bit. For the snag's simplex program, the gradient with a workspace takes
  5 %, 7 % and 8 % less time at K = 5, 20 and 50 (195.7, 538.8 and 1251.2
  instead of 206.8, 580.8 and 1362.4 ns), and the density 6 %, 9 % and 7 %
  less. See [C++ vector chains](../../docs/src/cpp-vector-chains.md).

## 0.2.133

- `cpp_source` and `cpp_entry` translate a call to an `@traceable` method
  with a trailing Vararg formal (`args...`, `args::T...`,
  `args::Vararg{T,N} where {N}`), which they refused with
  `vararg source is not translated yet`. The leading formals bind one to one
  and the Vararg name reads the trailing arguments as one tuple, of the
  length the call gives, as `jax_source` binds it; `N` reads that length.
  The exception runtime still refuses a tuple holding an array, so a Vararg
  call with array arguments needs the portable runtime (`cpp_entry`).
- `sum(t)`, `sum(f, t)`, `sum(f, t; init)` and the same forms of `prod` of a
  tuple translate, with elements of different types (`sum(length, args;
  init = 0)` of a Vararg helper). The fold runs from the left as Julia's
  does: from `init` or the first term, small integers and `Bool` widened to
  `Int`, each step in the type `Base.add_sum` or `Base.mul_prod` gives.
  `sum` of an empty tuple without `init`, which Julia always throws for, is
  refused.
- `issorted(v)` of a vector of numbers or tuples translates, in the `isless`
  order `sort` uses (NaN last, `-0.0` before `0.0`).
- `sizehint!(v, n)` translates: it returns `v`, and a new vector
  (`sizehint!(T[], n)`) stays new, so a `push!` onto the name it is assigned
  to translates.

## 0.2.132

- `cpp_source` (both runtimes) translates `view(A, :, j)` and
  `view(A, a:b, j)` of a numerical matrix: a column or a run of one, which is
  contiguous in column-major storage, read as `view(v, a:b)` of a vector is
  (in place in the portable runtime, as a copy in the exception runtime) and
  read-only as it is. Every index is checked first, as Julia's `checkbounds`
  does: the column must lie in the matrix even when the run is empty (status
  3, or `std::out_of_range`). ReactiveKernelsPPL reads a column gather
  `A[idx, k]` through `view(A, :, k)`, which BayesianRegressionModels' grouped
  reads in a given row order (`groups(...; order = ...)`) emit; their C++
  sampler entry stopped with "a view of 2 indices is not translated yet".
  Other two-index views (a row, a block, positions or a mask), a
  zero-dimensional view at two integers and, in the exception runtime, a view
  of a Boolean matrix are refused by name.

## 0.2.131

- `cpp_source` (both runtimes) translates `evalpoly(x, p)` at a real `x`, as
  Base evaluates it: with a tuple of real coefficients, Base's own Horner
  expression, one `muladd` per coefficient, fixed by the tuple's type; with a
  numerical vector, a loop over its runtime length, where no coefficient is
  Julia's `BoundsError` (status 3). `muladd(x, y, z)` of real numbers
  translates as `x * y + z` of the operands promoted to one type, which C++,
  like Julia, may fuse. LogExpFunctions' `logcosh` evaluates its kernel as
  `evalpoly(x², p)` with twelve `Float64` coefficients, and RKPPL's LKJ
  density takes `logcosh` of every unconstrained coordinate, so the C++
  export of a model with a correlated group-level term, such as
  BayesianRegressionModels' `(1 + x | g)`, stopped with "call to `evalpoly`
  with types Any[Float64, NTuple{12, Float64}] has no C++ translation or
  captured source yet". A complex `x`, and a vector whose element type
  `muladd` would change, are refused by name.

## 0.2.130

- In a `prepare_nonallocating` plate whose cells return arrays, a cell that
  reads a strided row with a `@simd` loop, such as `coefficients[b, :]` of a
  matrix with more than one row summed by a helper's `@simd` loop, is faster.
  - **Results.** The plate stores each cell's result as the cell returns it,
    instead of copying it into an array of its own: the buffer the row is
    packed into is one no reader returns. The copy took 5-12% of the value
    and of the gradient.
  - **Short rows.** The value reads a row shorter than 32 entries in place and
    packs a longer one into the cell's reused buffer, choosing on each call by
    the row's length. The gradient packs every such row: holding both reads
    made it slower than packing alone.
  - Against 0.2.114, whose non-allocating code 0.2.121 keeps unchanged, for
    200 cells and rows of 16 to 256 entries on two CPUs, the value takes
    0.82-0.98 of the time and the gradient 0.84-0.99. Warm calls allocate as
    before. A row read in place may round its sum
    differently; gradients agree to rounding.

## 0.2.129

- `js_source` translates destructuring where it refused or crashed. Each case
  now emits, and Node gives native's values and errors:
  - In a plate cell, two or more names (`(a, b) = f(x)`, `(; a, b) = f(x)`)
    read the cell value's fields at their known positions. Before, it refused
    every such cell with "a field read with a runtime field index" (todo
    `1vr8g34`).
  - Outside a plate cell, `(a, b) = v` of a vector (an input or a call's
    value) reads its entries, an extra one dropped and a `BoundsError` when it
    is shorter, and a helper's `(a, b) = v` of an array reads them as Base's
    `indexed_iterate` does. Before, the former crashed inside the emitter with
    `BoundsError: attempt to access DataType at index [1]` and the latter was
    refused (todo `17pb79o`).
  - A kernel local named `f` or `args`, as in `(e, f) = pair(x)` or `f = 2x`.
    The generated call of a source record named its own arguments `f` and
    `args`; an authored `f` shared the record's slot, which `js_source` then
    could not read. They are now named as no source can spell a local,
    as its static parameters already were. Native code, `cpp_source` and
    `jax_source` were unaffected (todo `1r19i5c`).

## 0.2.128

- A kernel object interpolated into a definition, as in
  `:(score(arg) = $gain(arg).value())` or `:(score(arg) = $offset.shift(arg))`,
  contributes its endpoint graph just like a named object. A generator no
  longer needs a global name for the object to splice the endpoint.

## 0.2.127

- `cpp_source` translates `findfirst(f, x)` of a numerical vector or unit
  range in both runtimes: `f` is called entry by entry until it is `true`, in
  one loop over the data. The position or `nothing` it gives is tested against
  `nothing` (`===`, `!==`, `==`, `isnothing`, `isa`) at run time, and a
  conditional's arm that runs only for a position reads it as an `Int64`, as
  Julia's inference narrows it. A `nothing` read elsewhere is Julia's error
  there: an index is an `ArgumentError` (status 1), arithmetic, order and
  conversion are a `MethodError` (status 10), and `==` with a number is
  `false`. Other uses, `findfirst` of a matrix and of a runtime callable raise
  `CppEmissionError`.
- `continue` and `break` in a `for` loop over a tuple translate as Julia
  runs them: `continue` ends that element's iteration and `break` also skips
  the later elements. They raised `CppEmissionError` before.

## 0.2.126

- Generated portable C++ marks each branch that reports an error as unlikely
  (`RK_CPP_UNLIKELY`, defined with the runtime's other attributes), so clang
  inlines a program's called functions into its entry instead of counting
  every call after a few error checks as cold (snag
  `cpp-1d-vector-op-1c364436`). Values, errors and gradients are unchanged.
  For the snag's simplex transform at K = 5 the gradient with a workspace
  takes 19 % less time (205 instead of 253 ns) and 18 % fewer instructions;
  for its ordered transform, 6 % less time. The exception runtime throws, so
  clang already treats its error paths as cold. See
  [C++ vector chains](../../docs/src/cpp-vector-chains.md).

## 0.2.125

- Generated portable C++ computes a `cumsum` that a dotted `vcat` operand
  reads directly into that operand's part of the `vcat` result, instead of
  an array of its own (snag `cpp-1d-vector-op-1c364436`): in the simplex
  transform's `vcat(0.0, .-(cumsum(w) .+ j .* w))` the loop reads each sum
  where it then stores the entry. A sum of another element type than the
  result's keeps an array of its own. Values and errors stay Julia's. For the
  snag's simplex transform at K = 5 this removes 2 % of the density's
  instructions and 2 % of the gradient's with a workspace, and 4 % and 3 %
  without one. See [C++ vector chains](../../docs/src/cpp-vector-chains.md).

## 0.2.124

- Generated portable C++ allocates an array that a loop then writes entry by
  entry without filling it first (snag `cpp-1d-vector-op-1c364436`): the
  results of vector broadcasts and plates, of `vcat`, `cumsum` and gathers,
  and a range made a vector (`rk_cpp::uninitialized`). A workspace finds a
  block's size list with one count of leading zero bits under GCC and Clang,
  instead of a loop over the sizes. Values and statuses stay the same, bit for
  bit, with and without a workspace. For the snag's simplex transform at
  K = 5 this removes 15 % of the density's instructions and 13 % of the
  gradient's with a workspace, and 9 % and 8 % without one.

## 0.2.123

- Generated portable C++ writes a dotted expression's result over an array
  that only one name holds, where every remaining read of that name lies in
  the expression (snag `cpp-1d-vector-op-1c364436`): in `z .- logsumexp(z)`,
  `logsumexp(z)` runs before the loop, which then writes each entry where it
  read it. A plan recipe that calls a function hands such storage to the
  function's recorded source, as a call in a source body already did. For the
  snag's simplex transform at K = 5 this removes 5 % of the density's
  instructions and 5 % of the gradient's. See
  [C++ vector chains](../../docs/src/cpp-vector-chains.md).

## 0.2.122

- `cpp_source` translates `Char` literals passed between kernels, comparisons
  with `==` and `!=`, and membership in a tuple of characters. Error messages
  can use `repr` of a character or a 32- or 64-bit integer. The exception
  runtime preserves Julia's quoting and integer formatting; portable entries
  still report failures by status.

## 0.2.121

`cpp_source` keeps `Float32` arithmetic with irrational constants such as
`π` and `logtwo` in `Float32`, including inside a conditional. Comparisons
distinguish the exact constant from its nearest `Float32` or `Float64`.

## 0.2.120

- `cpp_source` and `cpp_entry` gather a vector of numerical vectors at a
  vector of integer positions or a Boolean mask in the portable runtime
  (`ys[idx]`, `ys[mask]`, `view(ys, idx)`), as Julia's `getindex` does: a new
  outer vector whose elements are the same inner vectors, repeats and any
  order included, and the bounds error (status 3) for a position outside
  `ys` or a mask of another length. Because the result holds the same inner
  vectors, a write into one of its elements raises `CppEmissionError`, as
  does a gather of a vector whose elements the body writes into (0.2.112).
  ReactiveKernelsPPL's per-cell selection of a ragged response (`y[idx]`)
  now translates. Before, these raised `a gather of a Vector{Vector{…}} is
  not translated yet`. The exception runtime still refuses nested arrays.

## 0.2.119

- `(; a, b) = f(x)` is a `@kernel` statement of its own, in a plate cell or
  outside one: it defines the ports `a` and `b` as `f(x).a` and `f(x).b`, with
  `f(x)` evaluated once, as `(a, b) = f(x)` defines them by position. One name,
  a typed name (`(; hi::Float64, lo) = f(x)`) and `@recipe` metadata work as
  for `(a, b) = f(x)`. Before, `@kernel` refused it with `kernel ports must be
  names or typed names such as x::Float64; got :($(Expr(:parameters, …)))`.
  The statement is the positional `(a, b) = let s = f(x); (s.a, s.b) end` (one
  name: `a = let s = f(x); s.a end`), so its one recipe computes every name.
  `cpp_source` and `jax_source` emit it. `js_source` emits it outside a plate
  cell, and with one name inside one; it refuses two or more names in a plate
  cell, as it refuses the positional `(a, b) = f(x)` there (todo `1vr8g34`). A
  name that is no property of the value raises Julia's error natively, and
  `cpp_source` refuses it by name (todo `15olkdc`).

## 0.2.118

- `cpp_source` and `cpp_entry` translate `x in v` and `x ∉ v` of a vector of
  numbers or text, in both runtimes. Each entry is compared with `==`, entry
  first, as Julia's `in` compares it: a NaN is in no vector, `0.0` is in
  `[-0.0]`, and an integer is in a vector of floats that holds it. A label of
  a categorical column, or the column itself, compares by its labels. A
  `Set` keeps its own translation.
- `all(f, v)`, `any(f, v)`, `sum(f, v)` and `prod(f, v)` also reduce a vector
  of text, as in `any(isequal("a"), v)` or `all(!isempty, v)`. Over no entries
  `sum` and `prod` raise Julia's empty-reduction error, as they do over
  numbers.
- `isempty` of text translates: true when it holds no bytes, as in Julia.
  `length`, `lastindex` and `eachindex` of text count or step through its
  characters, so they are refused with a `CppEmissionError`. Before, they
  emitted C++ that did not compile.

## 0.2.117

- `(; a, b) = x` written directly in a `@kernel` statement's block now binds
  `a = x.a` and `b = x.b` as locals, evaluating `x` once, as Julia does. Before,
  native `prepare` failed with `syntax: invalid assignment location
  "(((parameters (globalref … a) (globalref … b))),)"`, and `cpp_source`
  refused the target. The cause is Julia's macro hygiene (1.10 to 1.13), which
  RK runs on each recipe source: it binds the targets of `(a, b) = x` as locals
  but qualifies those of `(; a, b) = x`, and of `for (; a, b) in xs`, as
  globals of the module. RK now writes the plain assignments before that
  pass, with the rewrite `cpp_source` already applied to helper bodies; both
  share it (`_split_property_destructuring`). The same forms now work in both
  places: a target that declares its type (`(; a::Float64) = x`), a `let`
  binding, and a loop variable (`for (; a, b) in xs`, each target a new local
  per iteration). Before, `cpp_source` broke the `let` and loop forms in a
  helper's body. `cpp_source`, `jax_source` and `js_source` emit a kernel
  block that uses them. A name that is no property of the value raises
  Julia's error natively, and `cpp_source` refuses it by name (todo
  `052nxfj`, found while checking snag `rk-cpp-entry-rea-11131c42`).
  `(; a, b) = f(x)` as a kernel statement of its own, defining two ports, is
  still refused, as before.

## 0.2.116

- `cpp_source` (both runtimes) translates `first(v, n)` and `last(v, n)` of a
  numerical vector: a fresh vector of its first or last `min(n, length(v))`
  entries, with Julia's `ArgumentError` for a negative `n` (status 1 in the
  portable runtime). `n` is any integer value: an input, a length such as
  `length(steps)`, or arithmetic on either, and a ragged row in a plate cell
  counts its own length. BayesianRegressionModels' intrinsic second-order
  walk, `rw(t; order = 2, sum_to_zero = true)`, takes `first(transformed, n)`
  and `last(differences, n - 2)`; its C++ export stopped with "call to
  `first` with types Any[Vector{Float64}, Int64] has no C++ translation".
  Static Enzyme differentiates the entries taken (measured with an LLVM 21
  plugin of dogfood libEnzyme `d4ea6e59`). Of a range or a matrix the calls
  are refused by name.

## 0.2.115

- `cpp_entry` and `cpp_source` take a categorical column, a CategoricalArrays
  vector without missing labels, and its labels, as their labels: never the
  pool and codes CategoricalArrays stores, as an exported JAX module takes
  them (0.2.72). A column of numbers crosses the C ABI as a vector of those
  numbers, in both runtimes; a column of text crosses as a `Vector{String}`
  input record does; a label as its number. Pass the column's type in
  `types`. The value keeps it in the translation, so an authored argument
  such as `group::AbstractVector{CategoricalValue{Int64,UInt32}}` is checked
  as natively, where it was refused with `authored argument group requires
  ... but its C++ operand represents Vector{Int64}`. Guide:
  `docs/src/cpp-categorical.md`.
- In the entry, `==`, `!=`, `isequal`, `unwrap` and `String` of labels
  compare or give their text or number, as Julia does whichever pools they
  come from, and the column is measured, indexed, iterated, passed to a
  `@traceable` function and reduced with a function of each label, as in
  `sum(isequal(x), v)`. An order of labels (`<`, `isless`, `maximum`, `sort`
  and the like, also passed on as in `findfirst(<(x), v)`) is refused with a
  `CppEmissionError`, because Julia orders labels by the column's levels,
  which the entry does not hold. A call reading the pool (`levels`,
  `levelcode`), `===`, and other Base functions of a label, such as
  arithmetic, are refused too. Columns with missing labels, categorical
  matrices and labels other than numbers and text are refused.
- `CppEntry` records the categorical HAVE ports (`entry.labels`).
  `cpp_r_bindings` takes an R factor for such a port, its levels read as the
  labels (as numbers for a column of numbers), beside a vector of the
  labels. An R factor is its codes, so before, passing one gave the entry the
  codes.
- `cpp_source` and `cpp_entry` translate the one-argument `isequal(x)`, Julia's
  `Base.Fix2(isequal, x)`, as `==(x)` is translated: `sum(isequal(x), v)`
  counts `x`. It raised `call to isequal ... has no C++ translation`.
- `jax_source` also refuses sorting categorical labels (`sort`, `sortperm`,
  `issorted`, `searchsortedfirst` and the like), which follows the levels too.

## 0.2.114

- `cpp_source` and `cpp_entry` translate, in both runtimes, operations of
  summary helpers they refused: `repeat(x; inner = k, outer = m)` of a vector
  or unit range; comprehensions with nested `for` clauses or a filter,
  `[k for k in eachindex(a) for _ in b]` and `[v for v in x if v > 0]`, as
  their loops appending to a fresh vector of numbers; `fld`, `cld`, `mod` and
  `mod1` of integers, with Julia's signs and `DivideError`; Statistics'
  `median(x)` of a vector or matrix of numbers (NaN in, NaN out, Julia's
  order of signed zeros); `map(f, x)` of one array or range, also with an
  anonymous `f`; `getfield(r, :a)`, `getproperty(r, :a)` and
  `getfield(t, 2)` with the field written in the call, also broadcast
  (`getfield.(rows, :a)`); `Tuple(f(q) for q in t)` over a tuple whose length
  its type gives (`fieldnames(T)`); and gathers `rows[idx]` and `rows[mask]`
  of a vector of tuples or named tuples of numbers, also in a plate cell
  (snag `rk-cpp-entry-rea-19495b7a`).
- `sum(t)` and `prod(t)` of a tuple of numbers of one type, such as the
  `Tuple` of a generator above, fold its fields as Julia does instead of
  reaching the array reduction; of a tuple of mixed types they raise
  `CppEmissionError`.

## 0.2.113

- `cpp_source` translates `Int128` as an internal scalar of both runtimes, so
  a range of `Int64` labels can be formed without overflow and converted back
  with a checked `Int`, as a dense label table's range check does
  (`Int128(maximum(labels)) - Int128(minimum(labels)) + 1 <= 4 * length(labels) + 64`).
  `Int128(x)` of an `Int64`, `Int32`, `UInt64`, `UInt32` or `Bool`, Int128
  literals, `+`, `-` and `*` (wrapping), comparisons, `&`, `|`, `xor`, `abs`,
  `min` and `max` are translated. `Int(x)`, `Int32(x)`, `UInt64(x)`,
  `UInt32(x)` and `Bool(x)` of an Int128 are checked: a value outside the type
  is Julia's `InexactError`, status 7 of the portable runtime. The C++ type is
  GCC's and Clang's `__int128`, declared with `__extension__` so that
  `-Wall -pedantic` stays quiet; a compiler without it, such as MSVC, stops
  at an `#error`. The product is formed from 64-bit products, so a wasm32 link
  against wasi-libc alone needs no compiler-rt builtin. An Int128 does not
  cross the entry ABI and is not an element of an array or a table: such an
  input, output, `Vector{Int128}` or `Dict` key raises `CppEmissionError`
  naming the port or type (`cpp-tables.md`).

## 0.2.112

- `cpp_source` and `cpp_entry` translate writes into an element of a vector of
  numerical vectors that the vector alone holds, in the portable runtime: a
  local assigned once a comprehension whose element allocates a new vector
  each time (`[Vector{Int}(undef, counts[k]) for k in 1:n]`, `zeros`, `fill`,
  `copy`), whose body reads no element of it whole, nor the local itself
  before its last use. `rows[a][j] = r`, its updates (`+=`, …), slice stores
  (`rows[a][i:j] = v`) and broadcasts (`rows[a] .= v`, `rows[a][i:j] .*= c`)
  write that element in place, so a partition that counts each cell's rows
  and then fills the cells translates. Its other uses read or write entries
  (`rows[a][j]`) and extents (`length`, `size`, `axes`, `eachindex`,
  `firstindex`, `lastindex`, `isempty` of `rows` or `rows[a]`). Any other
  write into an element of an owned vector of vectors raises
  `CppEmissionError`, naming why: the element may be an input's row or
  storage another name holds, which Julia's write would reach too. Writes
  inside a nested function, generator or comprehension, and a range read
  `rows[i:j]` of such a local, are refused. Before, every write into a nested
  element raised `writing a borrowed input is not permitted`.

## 0.2.111

- `cpp_source` and `cpp_entry` read a plain helper that has no `@traceable`
  source and no provider's source from its lowered code as Julia source, and
  translate it as recorded source, as `jax_source` does: a function outside
  Julia and the ReactiveKernels packages, called with positional arguments,
  whose lowered code is straight-line or branches only forward. This replaces
  0.2.94's statement-by-statement path, which took only straight-line code and
  stopped at the first tuple or named tuple a helper built (`call to tuple ...
  has no C++ translation`) and at a callee named through its module (`call to
  getproperty with types Any[Module, Symbol]`). The methods a package
  generates per size with a top-level `@eval` loop, one-line forwards to
  another module's function (StanBlocks' `@deffun @juliacompat` methods, which
  call `jcall` through the interpolated module), and helpers with
  `a ? b : c`, `if`/`elseif` or an early return now translate, so a consumer no longer has to register their
  source to export a kernel to C++. Branches stay lazy. A helper with a loop
  or an exception handler still raises `CppEmissionError`, now naming the
  loop. Both backends take the same lowered code (`_lowered_control`). See
  [plain helpers](../../docs/src/cpp-functions.md#Dispatch-tags-and-plain-helpers)
  (snag `rk-cpp-entry-rea-14fab8a5`).
- A Vararg helper's trailing arguments read at a literal position
  (`args[2]`) are read as they are, without building their tuple. Where the
  helper reads them as one tuple that holds an array, the exception runtime
  raises `CppEmissionError` as it does for the literal `(x, a)`, since its
  tuples copy arrays that Julia's share; 0.2.94 copied them. Passing that
  tuple on to a function that never reads it, as StanBlocks' `jcall` passes
  its arguments to `_julia_result`, still translates in both runtimes.

## 0.2.110

- `cpp_source` and `cpp_entry` translate `ismissing(x)` as a constant decided
  by `x`'s type, as `isnothing(x)` is: `ismissing(v[k])` of a numerical or
  string vector is `false`. A test whose answer depends on the value raises
  `CppEmissionError`.
- A C++ `Dict` or `Set` may hold strings, and tuples with strings, as keys and
  values, in both runtimes. Keys compare by their UTF-8 bytes, as Julia's
  `isequal` compares strings, and sorted keys are in Julia's `isless` order.
  In the portable runtime a string is a view of an input label or a literal;
  a string computed there (`"c$(i)"`) is an error message only, and as a key
  or value it raises `CppEmissionError`.
- A portable message may interpolate any value, such as the vector of labels
  a check read (`"got $(labels)"`): the portable runtime reports an exception
  by its status and keeps the authored text. The exception runtime still
  prints only numbers, Booleans, strings and symbols.
- `hypot(x, y)` of two real numbers translates to `std::hypot` in the float
  type they promote to, as Julia's (`hypot(3, 4) === 5.0`), within an ulp of
  Julia's value.

The first three are the first steps of a row partition keyed by its cells'
labels, such as BRM's grouped reads, and `hypot` computes the factors of
BRM's second-order random walk (snag `cpp-source-ismis-3a1d029b`). The rest
of that partition still raises `CppEmissionError`: writing into an element of
a `Vector{Vector{Int}}` the body built, and `Int128` arithmetic.

## 0.2.109

- `cpp_source` and `cpp_entry` translate `*` of strings, which Julia joins:
  a message split over lines such as
  `throw(ArgumentError("a positive " * "value for $n entries"))`. Before, it
  was emitted as a numerical `rk_cpp::multiply<void>`, and the C++ did not
  compile. Literals are joined while translating; otherwise the exception
  runtime joins the operands, computed in order, and its message has Julia's
  text. The portable runtime reports the exception by its status, as for an
  interpolated message.
- An operator Julia has no method for, such as `"a" + "b"` or `:a * "b"`,
  raises `CppEmissionError` ("`+` of String, String has no method in Julia")
  instead of emitting C++ that does not compile.

## 0.2.108

- `jax_source` translates `first(v, n)` and `last(v, n)` of a vector: its
  first or last `min(n, length(v))` entries, with Julia's `ArgumentError` for
  a negative `n`. `n` may come from the shapes (`length(steps)`), a bound
  integer of the data or arithmetic on either, and a ragged row in a plate cell
  counts its own length, not its padding. BayesianRegressionModels'
  intrinsic second-order walk, `rw(t; order = 2, sum_to_zero = true)`, takes
  `first(transformed, n)` and `last(differences, n - 2)`; its JAX export
  stopped with "keyword arguments to `range` have no JAX translation", a call
  inside Base's definitions (snag `jax-source-of-fi-68fd3740`). The module
  writes no data length, so it serves data of any length.
- `jax_source` also translates what those definitions call, `range` with
  keywords over integers: `range(start; length)`, `range(; stop, length)`,
  `range(; length)`, `range(start; stop)` and the stepped forms with a
  `step`, as the range `start:stop` or `start:step:stop` that Julia builds. A
  start, a stop and a length together (a floating-point range) and a
  non-integer end are refused by name.

## 0.2.107

- A `prepare_nonallocating` gradient reads less memory and stores less.
  - **Gathers.** A gather by one index per axis (`x[I, 1]`, `W[I, :]`,
    `W[1, :]`) of a strided array is its own loop. Before, reverse-mode Enzyme
    kept the iteration state of each element in a cache grown by `realloc` on
    every gradient. On Enzyme's dogfood line its tape pool kept every such
    cache (Enzyme snag `tape-pool-keeps-3730f09f`), until a gradient waited
    forever at the pool's limit.
  - **Broadcasts.** A broadcast whose operands all have the result's axes
    reads each one at the result's own index. A row extruded along a matrix
    (`A .* v'`) is read once per column, and its adjoint is added once per
    column instead of once per entry.
  - **Results.** Values are unchanged; gradients agree to rounding.

## 0.2.106

- `jax_source`: no local of a function shares the name of a module-level
  helper it calls. A guarded helper's variant (one that takes its call's
  `active` mask) can be named while another helper is translated, such as
  `cnt` inside `twice` where a lazy branch calls `twice(w)`. It took a name
  the kernel already gave a local (`cnt_2 = cnt(w)` before the branch), and a
  later arm that called the variant called that array instead:
  `TypeError: 'ArrayImpl' object is not callable` on every input. A helper's
  name now avoids the locals of every function waiting for its translation,
  at the scope each call is in, as well as the module's names.

## 0.2.105

- 0.2.82 is reverted. A plate that runs as a call of its own again receives
  its least-squares location whole, instead of its data and coefficients
  separately, and rebuilds nothing. 0.2.82 made that change only because
  registered Enzyme 0.13.224 on Julia 1.13 raised `EnzymeRuntimeActivityError`
  for such a call. With the Enzyme dogfood line that ReactiveKernels is
  differentiated with, the gradient was right before 0.2.82, so the change
  worked around an Enzyme defect instead of fixing it there. Values and
  gradients are unchanged. With registered Enzyme on Julia 1.13 the error
  returns; the Enzyme dogfood line does not raise it.

## 0.2.104

- Generated portable C++ reads and writes the entries of the loops it writes
  over an array's own axis without checking each index (snag
  `cpp-1d-vector-op-1c364436`): broadcast and plate operands at the loop's
  index, vector broadcast, plate and `vcat` results, and `cumsum`, which checks
  once that its result is long enough. The axes are still checked first, and
  values and errors stay Julia's. A static Enzyme gradient of such a loop no
  longer stores error state for each entry: for the snag's ordered transform
  that removes 14 % to 27 % of the gradient's instructions (K = 5 to 50).
  Where one array alone spans a broadcast axis, both runtimes drop its test for
  an extent of 1. See [C++ broadcasts](../../docs/src/cpp-broadcasts.md).

## 0.2.103

- Generated C++ allocates fewer arrays for a chain of vector operations, in
  both runtimes (snag `cpp-1d-vector-op-1c364436`). `cumsum` writes its sums
  over an array that nothing else holds and nothing reads again, and `vcat`
  computes its last dotted operand straight into its result, so
  `cumsum(vcat(v, exp.(w)))` allocates one array instead of three. `cumsum` of
  up to 128 elements no longer calls a recursive function, whose derivative
  kept each call's values in allocated storage. Values, their rounding and the
  order of errors are unchanged. Regenerate the source to get it.

## 0.2.102

- `cpp_source` marks every local of the generated C++ that nothing reads
  `[[maybe_unused]]`. These are an authored local or a record held only for
  one field, an argument nothing uses, or a value only one arm of a branch
  reads. Before, GCC's `-Wall` reported such a local as unused, or set but
  unused, so a build with `-Werror` failed, as an R package's can. A local
  that is read is no longer marked. The generated code is otherwise
  unchanged, and with it what the function computes.

## 0.2.101

- Under `prepare_nonallocating`, a `@traceable` helper that fills a fresh
  `zeros`/`ones` array keeps its reused buffer, for the value and for its
  reverse-mode shadow, in two more cases. In the first, it returns the array
  from inside a branch (`if D.mode === Val(:a) … return out end`), or from each
  arm of an `if`/`elseif`/`else`. In the second, it makes the array under a
  static branch, here `if D.factor === Val(:fused)`, and fills it by calls
  that are not `@traceable`, such as a `fill!`-style helper and LAPACK's
  `potrf!` on views of it. Only the arm that the bundle's type selects is
  traced and run; the other arm never runs. A bundle's field is now read
  without a call when the bundle is a concrete immutable struct or
  `NamedTuple`, so `zeros(D.n)` of a field is buffered like `zeros(n)`. On the
  reporter's workload the warm gradient fell from 1,660,880 B to 87,824 B per
  call. What remains is allocated by the two callees that are not
  `@traceable`. Values and gradients are unchanged (todo `0vgqgxf`).
- Fixed: `prepare_ad` of a `prepare_nonallocating` kernel gave a zero gradient
  for an array of literal size, such as `zeros(40)`, that a call whose name
  ends in `!` then fills from the active input. The value was right. The
  reverse pass had taken the array for a constant. Such an array now carries
  its derivative.

## 0.2.100

- `jax_source` translates `Complex.(x)` of a real vector and `Complex(a, b)`
  and `Complex(a)` of real numbers, at a kernel's top level and in a plate's
  cells, as `jax.lax.complex`, which `Complex.(re, im)` and `complex.(x)`
  already used. `Complex.(x)` raised `no JAX dtype for Complex`, and
  `Complex(a, b)` `constructing a Complex has no JAX translation`.
- `jax_source` translates the three-argument `dot(x, A, y)` as
  `dot(x, A * y)`, the product by the rule of `*` for `A` (a `Diagonal`
  included). It emitted `jnp.vdot(x, A, y)`, which Python refuses.
- In `jax_source`, a matrix that a function of each row of a ragged vector of
  vectors returns with that row's length, such as `Diagonal.(rows)`, keeps
  that length along both of its axes. A plate's cell then factors it
  (`rk_cholesky_lower(C)`) and multiplies it (`C * row`) at its row's size.
  For rows of different lengths both raised an error in Python before.

## 0.2.99

- A literal prepared kernel (`prepare(spec; simplify = false)`) is entered
  natively through a call Julia never inlines, wherever it is called: by a
  kernel as a statement (`a = child(x, n)`), inside an expression
  (`child(x, n) + other(x, k)`) or as a plate's cell, and by any other code.
  A literal caller no longer splices its statements either. Enzyme then sums
  the derivative contributions inside it before its caller's, as the
  documentation says and as the JAX module's `jax.jit` of the child does.
  Inlined, a caller's term of a shared scalar input could fall between two of
  the child's terms that cancel and be lost: at `x = 2^62` the gradient of
  `left + right`, with `left = LITERAL(x, n)` and `right = STABLE(x, k)`, was
  0 where the two children's gradients add up to `k / x`. Registered Enzyme
  regrouped those additions (fast-math `reassoc`) and happened to keep the
  term; Enzyme dogfood, which differentiates without `reassoc`, lost it.
  Array inputs share their shadow with the caller, so their contributions are
  still added in the order of the reverse sweep. The call is slower where a
  loop calls a literal kernel per element: the gradient of a plate of 1000
  cells that each call a literal kernel `a * b + log(a)` took 4.2 µs instead
  of 1.2 µs, its value 2.8 µs instead of 2.3 µs.

## 0.2.98

- `js_source` names a helper translated from a keyword function's body after
  that function (`washout`, numbered `washout_2` where the module already uses
  the name), not after the method Julia lowers for it (`#washout#3418`, emitted
  as `washout_3418`). That number counts every function lowered before it in
  its package, so adding or removing a keyword function or closure ahead of it
  changed the text and the hash of every module calling it (snag
  `js-source-helper-9ded7ee1`). A module now depends only on its program.
- No local of a `js_source` function shares the name of a helper it calls. An
  input or helper argument named after a function the kernel calls by module
  (`P.square(square)`, an ODE right-hand side `P.decay` beside an input
  `decay`) shadowed the helper, and the module threw a `TypeError` when it
  ran; the local or the helper now takes the next free name.
- A module that calls a keyword helper, or had such a collision, changes its
  text once with this version: a receipt that pins a module's hash is
  regenerated against it.

## 0.2.97

- `cpp_source` and `cpp_entry` (both runtimes) translate three idioms of
  one-pass loops over a series that they refused:
  - a loop, block or statement under `@inbounds`, `@simd` or `@boundscheck`,
    as without the macro (`@inbounds for i in 2:length(x) … end` raised
    ``source construct `for` is not translated yet``); every index is still
    checked;
  - `isless(a, b)` of numbers, in Julia's order: `-0.0` before `0.0`, NaN
    after every other number, an integer and a float compared exactly;
  - a named tuple type called on a tuple, `NamedTuple{(:a, :b), NTuple{2,
    Float64}}((x[1], x[2]))` or `NamedTuple{(:a, :b)}((x, n))`: the record the
    literal `(a = x[1], b = x[2])` gives, numbers converted to the field types,
    and Julia's error for a tuple of another length.

## 0.2.96

- `cpp_source` and `cpp_entry` translate data preparation that builds lookup
  tables and orders records, in both runtimes:
  - `zip`, and loops and comprehensions that destructure tuples;
  - vectors of tuples of numbers, including `push!` onto them and their order
    (`sort`, `sort!`, `sortperm`, the `by` keyword, `unique`,
    `searchsortedfirst`, `searchsortedlast`);
  - `Dict` and `Set` of numbers and tuples of numbers.

  Keys compare as Julia's `isequal` does. A table's keys or values are read
  only sorted, as `sort!(collect(keys(d)))`: any other iteration raises
  `CppEmissionError`, because Julia's order follows its own hash function.
  The first-position lookup of 0.2.27 keeps its sorted lowering; a `Dict` it
  refused, such as one `get!` fills with other values than positions, is now
  a hash table.
- A local function that appends to the caller's vectors or fills its tables
  runs at each call, as Julia's shared variables require. Another local named
  function is translated as a closure.
- `(; a, b) = x`, `iszero`, `isone`, the one-operand comparisons `>(c)` and
  their kin, and `AbstractVector{<:Integer}` in a helper's argument type are
  translated.
- A module's `const` integer or Boolean, such as an enumeration's code, is
  written as its value. A floating-point `const` and a global that is not
  `const` stay refused: they remain runtime HAVE inputs.

See [C++ tables, tuples and local helpers](../../docs/src/cpp-tables.md).

## 0.2.95

- `jax_source` translates Base's `get(A, i, default)` of an array: the entry
  at the integer index `i`, or at a tuple of one index per axis, where it lies
  in the array, and `default` elsewhere. A ragged row in a plate cell counts
  its own length, not its padding. So the superposition cell
  `sum(w[j] * get(u, lag, 0.0) for j in eachindex(w); init = 0.0)` serves
  native runs and the JAX module. Before, the export stopped with
  "`eachindex` of DataType[IndexLinear, ...]", a call inside Base's definition
  (snag `jax-source-get-a-16e76e57`). An entry that is a number is selected
  after one gather, so a plate over many cells makes no copy of the array per
  cell, and an index outside adds nothing to the array's gradient. On data
  alone, `prepare_data` reads the entry.
- `jax_source` also translates what that definition calls,
  `checkbounds(Bool, A, i...)` with integer indices and
  `eachindex(IndexLinear(), A)` of an array of any rank, the form
  `get(f, A, i)` with a computed default, and `reduce(vcat, cells; init)` with
  a vector `init`, which is the result when there are no cells.

## 0.2.94

- `cpp_source` and `cpp_entry` translate a dispatch tag, a struct without
  fields constructed as `Tag()` (`Val{:+}()`, ReactiveKernelsPPL's
  `_SliceCols()`), which raised `CppEmissionError` ("call to `Val{:+}` with
  types Any[] has no C++ translation"). A tag alone in a statement is dropped,
  as Julia drops it.
- A plain package function with no C++ translation and no recorded or provided
  source is translated from its lowered code when that code has no branch and
  no loop, as `jax_source` does. StanBlocks' `jcall(Val{:f}(), scope, args...)`
  dispatcher, through which `@deffun` bodies call every function, is one.
  Helpers with branches or loops are still refused, with the same message.
- `cumsum(A; dims)` of a numerical matrix is translated: it adds along `dims`
  one entry after another, as Julia does, and copies for a larger `dims`.
- A `Symbol` that a run-time operation reads is its name: a vector of column
  names such as `[:x, :group]`, read at any position, passed to a `::Symbol`
  argument or interpolated into an error message, no longer raises "a
  compile-time value `x` reached a numerical operand".
- A `for` loop over a tuple whose elements may differ in type, such as the
  tuple of columns BayesianRegressionModels' ragged-row checks iterate, runs
  its body once per element. It emitted a C++ range loop over a `std::tuple`,
  which does not compile. A `break`, `continue` or `return` that leaves such
  a loop raises `CppEmissionError`.

## 0.2.93

- Under `prepare_nonallocating`, a `@traceable` helper that fills a fresh
  `zeros`/`ones` array by indexed stores keeps its reused buffer, for the value
  and for its reverse-mode shadow, in three more cases: it compares a bundle's
  `Val` field with a quoted symbol (`if D.mode === Val(:square)`), passes a bits
  type to a call (`floor(Int, t)`), or loops with `while`, which stays the
  runtime loop it is. Each of these made the helper run as a plain call that
  allocated its result and, under Enzyme, its shadow on every call. Values and
  gradients are unchanged (snag `rk-0-2-84-prepar-24c76dcb`).

## 0.2.92

- A WebAssembly module of the maintained exporter
  (`benchmark/cpp_export/export.py --target wasm32-wasip1 --link`) whose
  entries call Eigen, such as the target's default matrix-vector products
  (`--matvec eigen`, from 0.1.635), imports nothing when linked with libc, as
  one built with `--matvec loop` does, so a page instantiates it with `{}`.
  It imported WASI's `fd_write`, `fd_seek`, `fd_close` and `clock_time_get`
  for libc's stdio, through two failure paths that write to standard error:
  Eigen's assertions (libc's `__assert_fail`) and libc++abi's `operator new`,
  which Eigen calls where an allocation failed. The target now compiles with
  `EIGEN_NO_DEBUG` unless a `--define` names it, so `--define EIGEN_NO_DEBUG`
  is no longer needed; RK's runtime checks every size it passes Eigen and
  returns its status, so the assertions could not fail on its calls. The
  exporter also writes `operator-new.o`, a weak `operator new` that traps
  where `malloc` fails, and links it after `kernel.o`, so the module needs no
  `libc++abi.a`. The manifest of a linked module lists its imports as
  `link.imports` (snag `wasm-export-with-dedc2175`).

## 0.2.91

- `jax_source` translates a broadcast of a parametric type as Julia
  computes it again. `Diagonal.(rows)` of a padded vector of vectors gives
  each row's diagonal matrix, as in ReactiveKernelsPPL's
  `y[g] ~ MvNormal(m, Diagonal(v))` inside a plate, and a parametric struct's
  constructor broadcast over two vectors builds its records. Since 0.1.607
  both became complex numbers (`jax.lax.complex`), so that covariance was a
  singular matrix and the log density `-Inf`: the JAX rule for `Complex(x)`
  and `Complex(re, im)` was a method on `typeof(Complex)`, which is
  `UnionAll`, the type of every parametric type. It is a method on
  `Type{Complex}` now. `Complex.(re, im)` and `complex.(x)` translate as
  before (snag `jax-elementwise-53301184`).

## 0.2.90

- New exports `random_gamma(key, counter, shape)` and
  `random_gammas(key, start, n, shape)` draw from the Gamma distribution with
  shape `shape` and scale 1 inside kernels, as pure functions of a key, a
  counter and the shape, by Marsaglia and Tsang's method, in native Julia,
  `cpp_source` (both runtimes) and `jax_source`. One counter gives one draw:
  its attempts read the key `random_fold(key, counter)`. Scaled Gamma,
  InverseGamma (`b / random_gamma(key, counter, a)`) and chi-squared draws
  follow from it. A NaN shape gives NaN; a shape that is zero, negative or
  infinite throws a `DomainError` (snag `drawing-a-gamma-ccdff33f`).

## 0.2.89

- `cpp_source` and `cpp_entry` translate `(a, b, …) = value` as Julia binds
  it through `Base.indexed_iterate`, in a plate cell, in a kernel a cell
  calls, in a kernel body and in recorded source: a tuple's or named tuple's
  fields, and a vector's entries in order, with a `BoundsError` when the
  vector is shorter. A plate cell destructuring a call's result, as in
  `(ratio, total) = rates(k, v)`, was refused with `call to
  ReactiveKernels._KernelDestructureElement{1}() … has no C++ translation`,
  and a kernel body or recorded source destructuring a vector did not
  translate. A struct's own iteration is still refused, now by name.

## 0.2.88

- A float that a `jax_source(...; float_type = Float32)` module computes with
  no float operand but literals now has the module's float type: `ifelse` of
  two float literals under a condition JAX traces (`ifelse(isfinite(x), 0.0,
  NaN)`, also broadcast), and arithmetic of a literal with a `Bool` or an
  integer vector (`(x > 0) * 0.5`, `(x > 0) / 2`, `k .* 0.5`, `k .+ 0.5`).
  It was float64 under JAX's 64-bit mode, so as the value of a lazy branch's
  arm it raised `TypeError: cond branches must have equal output types`: a
  beta-binomial density was one such program. A `Float32` program's default
  module types such a literal as float32 too, and a Float64 module's literals
  are unchanged.
- In every `jax_source` module, a reduction of integer or `Bool` entries that
  reads an identity in place of padding or masked entries (a plate cell row's
  `sum(r)`, `sum(r .> 0)` or `prod(r)`, a padded matrix's `sum(m; dims = 1)`,
  `sum(k[i] for i in eachindex(k) if k[i] > 1)`) now gives an integer, as
  Julia's does. Its float identity (`0.0`, `1.0`, `±jnp.inf`) made the value
  a float, float64 under JAX's 64-bit mode, which a float32 module's lazy
  branch refused beside a float32 arm. Float entries read the same identity
  as before.

## 0.2.87

- `prepare_nonallocating` with `type_stability = :error` no longer refuses a
  plate whose cells return a record that holds arrays, such as
  `(; a = sum(scaled), row, b = 3 * sum(scaled), …, scaled)`, with a
  `TypeInstabilityError` that names ReactiveKernels' own
  `_lane_may_reference`. Such a record was refused from five fields when it
  held the cell's intermediate and from seven when it held only the row. The
  check whether a record holds a reused buffer of a known array type now keeps
  that type. Under the default `:warn` the same kernels no longer warn about
  it. Values are unchanged (snag `plate-cell-recor-79de1e13`).

## 0.2.86

- `jax_source` applies a generator's filter as Julia does:
  `sum(f(j) for j in J if c(j))` computes `f(j)` only where `c(j)` holds. A
  check in an element the filter skips, such as an index before the first
  dose in `sum(a[j] * x[t - q[j]] for j in eachindex(q) if t > q[j])`, no
  longer raises, and a skipped element adds nothing to the gradient, also
  where its derivative is infinite. This holds for `sum`, `prod`, `maximum`,
  `minimum`, `any`, `all` and filtered comprehensions, also under
  `runtime_checks = :nan`. Checks of the filter itself and of the elements it
  keeps still raise. See
  [JAX array operations and loops](../../docs/src/jax-array-loops.md).

## 0.2.85

- `cpp_source` and `cpp_entry` translate `push!(out, x)` onto a local vector
  of numbers, so a loop that collects or filters entries no longer needs its
  final length in advance. Values, errors and static Enzyme gradients are
  Julia's, also for empty input, and `n` appends take time proportional to
  `n`. The vector must be one the same function body made, and it may have
  one name only until its last `push!` has run. Other uses, such as `push!`
  onto an input or a second name for a vector that still grows, raise
  `CppEmissionError`: a C++ array value holds its own length, so the second
  name would miss later entries. See
  [C++ vectors that grow](../../docs/src/cpp-growth.md).

## 0.2.84

- `cpp_source` and `cpp_entry` gave wrong values, with no error, since 0.2.81
  for a read of a transposed matrix that keeps both axes and has a vector of
  positions or a Boolean vector among its indices (`B'[rows, :]`,
  `B'[:, cols]`, `B'[keep, :]`): the result had its rows and columns
  exchanged. It now has Julia's shape and entries. Reads that keep one axis
  (`B'[i, cols]`), and reads of a matrix that is not transposed, were right.
- `Matrix{E}(transpose(M))` with another element type than `M`'s converts the
  entries in generated C++. It kept them unconverted, which the portable
  runtime's C++ did not compile.

## 0.2.83

- `prepare_nonallocating` accepts a named tuple argument of more than 32 fields
  with `type_stability = :error`, and no longer warns about it under the
  default, where a helper that takes the named tuple fills `zeros`/`ones` or
  updates a copy. The check whether such an argument shares memory with a
  reused buffer read its `values`, which Julia builds with a call dispatched at
  run time for more than 32 fields; it now reads the fields in place. So does
  the check whether a plate cell's result, a named tuple or a tuple, holds a
  reused buffer. Results are unchanged, and neither check allocates for wide
  records any more (snag `namedtuple-over-fb8dab52`).

## 0.2.82

- On Julia 1.13, `Enzyme.autodiff` of a prepared kernel with several plates
  could raise `EnzymeRuntimeActivityError` where one of them sums a
  regression's squared residuals from bound statistics. Such a plate can run
  as a call of its own, and now receives its data and coefficients instead of
  a struct that holds both. `prepare_ad` was not affected.

## 0.2.81

- `cpp_source` and `cpp_entry` translate more ordinary array code, with
  Julia's values and errors and ordinary static Enzyme gradients:
  - a matrix read at a vector of integer positions on either axis
    (`B[rows, j]`, `B[rows, :]`, `B[rows, cols]`);
  - vectors and matrix axes read at a Boolean vector (`v[mask]`,
    `v[v .> 0]`, `B[keep, :]`);
  - `clamp(x, lo, hi)`;
  - `first(x)` and `last(x)` of a vector, matrix or unit range;
  - `Vector(x)`, `Array(x)` and `Matrix(A)`, also with an element type;
  - `vcat` with a matrix among its operands;
  - `reduce(vcat, rows)` of a vector of numerical vectors, in the portable
    runtime.

  Each raised `CppEmissionError` before. `push!` still does, and its message
  now names what to write instead. See [C++ arrays](../../docs/src/cpp-arrays.md)
  and [Base operations](../../docs/src/base-operations.md).

## 0.2.80

- `cpp_source` and `cpp_entry` translate a transposed vector or matrix that is
  a value of its own: named (`row = transpose(w); sum(x .* row)`), passed to a
  kernel, an `@traceable` helper or a function (`inner(x, transpose(w))`), or
  returned by one that is called. Only an operand of a product, a solve or a
  dotted call was translated before; naming the same expression raised ``a
  transposed vector is translated only as an operand of …`` (snag
  `cpp-named-transp-9d91c72e`). `size`, `axes`, `length`, `X[i, j]`, slices,
  `copy`, `collect` and the reductions read it, so a kernel that evaluates a
  basis at the rows of a matrix takes one point as `transpose(point)`, and
  `cpp_data_split` prepares that basis in its data kernel. The value shares its
  parent's storage, as in Julia: nothing is copied. An output, a tuple's
  element or the value of a conditional still needs a copy
  (`permutedims(x)`, `Matrix(transpose(M))`), which the error now says. See
  [C++ linear algebra](../../docs/src/cpp-linear-algebra.md).

## 0.2.79

- In array-valued plate cells, `prepare_nonallocating` now reads eligible
  dense rows in place and keeps a matching cell result directly when the
  cell has no reusable buffers. This avoids copying shared matrices during
  reverse differentiation of matrix-vector products. A cell can retain an
  input array that it returns. A strided row read by a detected `@simd` loop
  keeps its contiguous buffer when the cells can reuse one.

## 0.2.78

- In a `float_type = Float32` JAX module, a `rk_ode_rk45_tol` solve runs per
  lane on CPU too, as on CUDA since 0.2.64, so it takes a step shorter than
  float32's spacing at the current time. It failed there (`-inf` in a
  rejecting density) at a kink or a fast transient late in a long span where
  the Float64 module's solve was finite. Values and gradients of other Float32
  solves change by rounding. On a 24-subject density, a value with its gradient
  took 9 ms instead of 94 ms, and eight of them under `vmap` 57 ms instead of
  1.1 s; compiling that gradient took 15 s instead of 8 s. A right-hand
  side the per-lane solve does not run (listed under
  [JAX ODE solves](../../docs/src/jax-ode.md)), a module without
  `jax.experimental.pallas` and `RK_JAX_ODE_KERNEL=off` still use diffrax,
  which fails there. Float64 modules on CPU are unaffected.
- `jax.jacrev(jax.grad(f))` through a per-lane solve gives the second
  derivatives. It raised before, and `jax.jacfwd(jax.grad(f))` could take all
  of the host's memory; that now raises, as it does with diffrax. Second
  derivatives with respect to the solve's times raise.

## 0.2.77

- The R bindings `cpp_r_bindings` writes remember the names of the last named
  input list and where each input was, so a repeated call with the same names
  in the same order no longer searches them. EpiNow2's gradient entry reads
  168 inputs from a list of 203: its lookup drops from about 67,000
  instructions per call to 4,600, where an unnamed list takes 4,100 (snag
  `r-named-list-loo-5173f53f`). Other names, another order or another length
  are searched as before. Nested tuples and named tuples read from named
  lists gain the same way. Nothing changes for callers; regenerate the
  bindings to get it.

## 0.2.76

- On Julia 1.13, the gradient of a plate over a bound matrix product whose cell
  names its residual (`z = (yi - mi) / sigma; -0.5 * z * z - log(sigma)`) no
  longer raises `EnzymeRuntimeActivityError`. Since 0.2.63 such a plate checked
  its first cell in a separate call, which also computed `log(sigma)` twice per
  evaluation. The check is now proven unneeded and compiles to nothing.

## 0.2.75

- `jax_source`'s `prepare_data` compares the labels of a categorical column
  (CategoricalArrays) again: `findfirst(isequal(value), levels)`,
  `isequal(value, level)` and `value == level` of a plate over a
  `CategoricalVector` run on the labels a Python caller passes. Since 0.2.34,
  which translates immutable structs as the record of their fields, such a
  definition was refused or listed in `UNTRANSLATED`, because a
  `CategoricalValue` is an immutable struct whose fields, a pool and a code,
  never reach the module (snag `jax-source-isequ-9afa9fde`). An order of such
  labels (`<`, `isless`, `max`, `maximum`) is refused with a message that says
  why: Julia orders them by the array's levels, which the module does not hold.

## 0.2.74

- `js_source` translates `sum(term for i in range)` and
  `sum(term for i in range if condition)` written without `init` in a
  kernel's own body or plate cell. It stopped with "the value
  `ReactiveKernels._NoFoldInit()` ... is needed at run time". The module gives
  native Julia's value and type, and Base's answer where there is no term:
  zero for the range's own variable, an error for any other term
  (todo `1phewps`).

## 0.2.73

- The `plate_reverse` preference takes a third value, `"vector"`, and
  `with_plate_reverse(f, :vector)` sets it for the preparations `f` makes.
  `with_plate_reverse(f, setting; default = true)` sets it only where neither
  an enclosing `with_plate_reverse` scope nor the preference has chosen one,
  so a package can prefer a setting for its own preparations and leave its
  callers' choice in place.
  Under it a summed plate takes its generated reverse only where that
  reverse's sweep over the cells is vector code: the cells write no cotangent
  but that of their own row of an operand, follow no index-run, grouped or
  bounded-quotient schedule, and call only what leaves the loop vector code,
  an owned rule's cut only through its vector form. A row is an entry of a
  `Float64` vector, such as a design product, or one read through an index
  vector, such as `z[g]` or the rows of one arm of a branch on the data: the
  sweep copies those values to its tape and adds their cotangents back in
  order. It may also be the sum of such rows over a lazy `u .+ v`, as a design
  product plus per-row effects; a plate over any other lazy cell array
  (`u .* v`) keeps ordinary AD. A branch on
  a cell's own values, such as a guard against an infinite rate, is vector
  code where both its arms are: the sweep runs both arms and selects, each
  arm adding into its own copy of the adjoints it carries past the branch, so
  the arm not taken adds nothing. A call through a field of a callable the
  plate is given, as a kernel's branch calls its condition, is asked of the
  compiler with that field's value. Every other plate is differentiated by
  the backend, a preparation in which no plate takes a rule is the one
  prepared with the generated reverse disabled, and kernel preparation is
  that of `"off"`. `plate_reverse_report` run under the
  setting names why a plate's sweep is not vector code. The default stays
  `"off"`.
- The generated reverse reads a cell's plain-array operands directly when
  they span the plate (it read only broadcast-extruded operands so), and
  where the cells write no cotangent of their own that loop is a SIMD loop in
  which the vector softplus rules compute their cut inline. On a
  non-allocating kernel over 2,000 bound rows with two shared coefficients
  (registered Enzyme 0.13.223, one process, fastest of 2,000 calls), the
  value with gradient under `"vector"` against `"off"`: Bernoulli-logit
  5.8 µs against 31.1 µs, Binomial-logit 6.7 against 21.0, Poisson-log 1.7
  against 10.5.
- `rk_log1pexp_nonpositive(x)` (exported) is `log(1 + exp(x))` for an argument
  its caller knows is not positive, such as the `-abs(t)` a stable law
  computes as `ifelse(t > 0, -t, t)`. It has a generated derivative rule like
  `rk_log1pexp`'s and returns `rk_log1pexp`'s Float64 value and partial bit
  for bit at every `x <= 0`, tails and both zeros included, without its
  `abs`, `max` and sign select. The sign is not checked: a positive argument
  gets `log1p(exp(x))`, which is `Inf` above about 709. A summed plate's vector
  loop calls its vector twin, whose value is the vector softplus's, and the
  generated plate reverse reads that twin as its rule.

## 0.2.72

- `cpp_source` (both runtimes) and `js_source` translate Base's
  `get(A, i, default)` of an array: the entry at the integer index `i`, or at
  a tuple of one index per axis, where it lies in `A`, and `default`
  elsewhere. A ragged row ends at its own length. The superposition cell
  `sum(w[j] * get(u, t - s[j], 0.0) for j in eachindex(w); init = 0.0)`
  therefore serves native runs, C++ and JavaScript. Before, both stopped with
  "`get` ... has no translation" (todo `0w7vfg3`). The read is a branch, so a
  C++ gradient adds nothing to `A` for an index outside it, and the default
  receives the cotangent. `get(f, A, i)`, which computes its default only
  where it is needed, and the test `checkbounds(Bool, A, i...)` translate too.
  A `Bool` or array index is refused with a message that names `get`, as is a
  C++ default of another type than the entries.
- `js_source` translates what that cell and those reads need:
  `sum(term for i in range; init)` in a kernel's body, whose fold loop calls
  `Base.add_sum`, and the read `m[k]` of a matrix in column-major order.

## 0.2.71

- A `jax_source` module exported with `runtime_checks = :nan`, or one with a
  numerical failure, can again be differentiated where a
  `scalar_derivative_rule` runs a runtime check, such as the domain check of
  a `log` in its function or its partials. Since 0.2.0 gave `log` and
  `log1p` such checks, tracing the gradient raised `Cannot abstractly
  evaluate a checkify.check which was not functionalized`. A
  `derivative_rule` with a check failed the same way, its value included.
  The call of the rule now reports its failed check, so a batched gradient
  still needs no host callback, and a check that only the function runs is
  no longer forgotten where the call is differentiated. A check that only
  the derivative runs counts where the derivative is taken. Modules with
  only ordinary checks under the default `runtime_checks = :raise` are
  emitted as before.

## 0.2.70

- In a `prepare_nonallocating` program and its gradients, a comprehension whose
  entry sums a generator over a range, such as
  `[sum(P[t - l + 1, l] * w[l] for l in 1:min(t, d)) for t in 1:n]`, fills one
  reused buffer like any other comprehension. The sum is the loop ordinary
  preparation already runs for it (`_kernel_native_folds`):
  Base's left fold, its first term seeding the sum (small integers widen), a
  filter before the term, `init`, and Base's empty result or error. Nested
  sums, `collect` of such a generator and `cumsum`/`cumprod` of one are
  included. Before, the statement allocated its array and its shadow on every
  gradient (todo `03rvawl` on snag `cumprod-of-a-com-a332cb08`).
- An update's call with an argument of a union type takes the union of the
  types its members' signatures return, as Julia splits such a call (up to
  four signatures); a signature that never returns adds nothing. The sum
  above reads its accumulator, `Union{_NoFoldInit, T}`, so it is a `T`;
  inferred over the whole union it was the union, and the entry was refused.

## 0.2.69

- A program whose nested anonymous functions call one higher-order function
  at two levels now infers concretely, as the same program of native Julia
  closures does. A `let` block inside an anonymous call in a ReactiveKernelsPPL
  model (`mu = (x -> let t = 2.0; x + t end)(t)`, which calls
  `_apply_anonymous` twice), `sum(i -> sum(j -> t * i * j, 1:3), 1:4)` in a
  generated definition and such a body in `compile_helper` inferred `Any`:
  every lifted lambda runs in the one `_KernelSource` call method, so Julia's
  inference took the second call of the higher-order function from that
  method for possible unbounded recursion and widened it. `prepare` warned
  that the value was not concretely typed and static
  `AutoEnzyme(mode = Enzyme.Reverse)` failed with `EnzymeNoTypeError` (snag
  `rk-nested-constr-39073636`; it passed on 0.2.30, before definitions lifted
  their lambdas). Each lambda's body now has its own identity for those
  recursion limits, as each native closure has its own method: distinct
  bodies no longer limit each other, and calls within one body are limited
  as before. On Julia 1.10 the nested `sum` still infers `Any`, as native
  closures do there. The code each record call splices is unchanged.

## 0.2.68

- `ad_cost_profile` names what its `(outside generated code)` part holds.
  Each sample there records the innermost package function it ran in, RK's
  included (else Julia's own, else a native one), in the part's `callees`, so
  the display's
  `mostly in` column says whether the time is the RK or
  DifferentiationInterface driver, Enzyme's thunk (`enzyme_call`), the caller,
  or native code with no Julia frame above it. The part had no callees
  before.
- A gradient sample that ran inside the derivative Enzyme called but whose
  debug location names no statement now counts as `(other statements)`, the
  program's code outside its statements, instead of
  `(outside generated code)`. On Linux such samples came from a buffered
  helper's `log` calls, read as `_log @ log.jl` directly inside
  `enzyme_call`. A sample whose frames inside that call are all native
  (the thunk's own allocations) stays outside.
- Samples in macOS's `_platform_bzero`, which fills `zeros` there, count as
  memory management, as `memset` and `_platform_memset` already did.
- The docstrings of `ad_cost_profile` and `ADCostPart` say what
  `(outside generated code)` covers: a few microseconds of dispatch per call
  on Linux, and every sample the profiler resolved to no frame of the program
  or its derivative. A large or mostly-memory share there is time the
  profiler could not place, not a cost of the driver.

## 0.2.67

- `jax_source` translates rows of a packed matrix with all their columns,
  `z[idx, :]` for an integer vector `idx` and `z[i, :]` for one row, where
  `z` is a block reshaped in a plate cell or a product whose row and column
  counts may differ by cell. A gathered row sum over such a table,
  `vec(sum(PHI .* z[idx, :]; dims = 2))`, raised `JAXEmissionError:
  non-integer index into a packed matrix` (snag `jax-source-gathe-b11a6bba`:
  BayesianRegressionModels' grouped HSGP of a record member, whose
  coefficient table is a packed cell latent). Each index is checked against
  the cell's row count and raises Julia's `BoundsError`. The rows take the
  storage of `idx` times the largest column count `prepare_data` finds, or
  the block's stored entries without one. Modules that emitted before are
  unchanged: a read from data alone is still computed by `prepare_data`,
  rows of a list of data matrices still use the common-column storage, and a
  stacked matrix still reads its storage.

## 0.2.66

- A `prepare_ad_*` preparation (and so an RKPPL `prepare_sampler`, query or
  cell sampler) whose reverse-mode `AutoEnzyme` leaves `set_atomic_add` to
  Enzyme no longer fails for a program that starts or waits for a task, such
  as one calling `Threads.@spawn` (NNlib's `conv` in a Lux or Flux network,
  for example). Since 0.1.13 RK prepares such a mode with plain shadow
  updates, `set_atomic_add(mode, false)`, and the dogfood Enzyme refuses that
  setting for a function that runs work on other threads, with an
  `EnzymeAtomicAddError` the caller never asked for. The preparation now
  prepares that program again with the caller's own mode, Enzyme's default
  (atomic updates when Julia runs several default-pool threads), and stores
  it as the operator's `backend`. A program without tasks keeps plain updates.
  The preparation meets the refusal in its default derivative check or under
  `warm = true`. One at `type_stability_level = :rk` or `:values` without
  `warm` still evaluates nothing, so its first call raises the error: pass
  `warm = true` there. A caller's own `set_atomic_add(mode, false)` still meets
  Enzyme's refusal. Such a program now gets the derivative Enzyme itself gives
  it. One that takes a task's result with `fetch` needs an Enzyme with the
  dogfood repair `fetched_task_results`: without it, that result gets no
  derivative, and no error says so.

## 0.2.65

- Preparing a kernel with bound data (`prepare(...; bound = ...)`) whose
  branch arm splits into data-only and live parts, or whose plate total is
  lifted into a statement of its own (`total = sum(cells)`), no longer
  compiles comparisons of an untyped value with a `Symbol`. On Julia 1.10, a
  package that defines `==` or `isequal` between its own type and `Symbol`
  (as NLopt does for its status codes), loaded after such a model was
  prepared, discarded that compiled preparation code, and the next build
  compiled it again (snag `rk-partial-split-5644c482`).
  `test/test_symbol_invalidation.jl` now prepares such a kernel before it
  probes.

## 0.2.64

- In a `float_type = Float32` JAX module, a `rk_ode_rk45_tol` solve on
  CUDA (and with `RK_JAX_ODE_KERNEL=interpret`) can take a step shorter than
  float32's spacing at the current time, as a Float64 solve does: each lane
  holds a step's start as an unevaluated sum of two floats. Error control
  asks for such a step at a kink of the right-hand side or of a sensitivity's
  forcing, such as an infusion that stops at a parameter's time, or across a
  fast transient late in a long span. The solve failed there (`-inf` in a
  rejecting density) where the Float64 module's was finite. Float64 modules
  are unaffected. The diffrax solve (CPU by default) still holds the time in
  one float and still fails there.

## 0.2.63

- A plate that computes a shared value above its loop, past the cell's own
  work, because that work was pure and nonthrowing when the plate was
  prepared, now keeps the first cell's order when a method that work calls
  is redefined afterwards to have an effect or to throw. Julia compiles the
  plate with the new methods, so before, the shared value's error (say
  `log(t)` of a negative `t`) came before that work's effects or its own
  error at the first cell. Now, if the shared value throws, the first cell's
  work runs first, with its effects and errors, and the shared value's error
  follows, as in the plate as written. While the work stays pure, or the
  shared value cannot throw, the check folds away when Julia compiles the
  plate, and the plate compiles as before.

## 0.2.62

- The reverse gradient of a `prepare_nonallocating` kernel works again for a
  plate that no active input reaches and whose cell type is not declared, such
  as a cell that returns its operand. Since 0.2.28, two helpers that such a
  plate calls at run time returned tuples Julia could not infer: the call
  dispatched and allocated, and native Enzyme could refuse the gradient with
  `EnzymeMutabilityException`.

## 0.2.61

- The prepared gradient of a plate whose cells run `cumsum` or `cumprod` along
  `dims = 2` is faster with two or more cells. Every cell now runs its scans
  in the column loops that only a one-cell plate used before. Cells of equal
  size used the separate array steps. Four cells of 295 × 28 took 1.26 times
  a handwritten loop, down from 2.92.
- The derivative for a scalar that several such cells share can change in its
  last bits, because each cell's terms are now added up first. Measured
  against 256-bit arithmetic, it was closer to the exact derivative at 161 of
  180 points. Values and the other derivatives are unchanged.

## 0.2.60

- Building a runtime definition (`_kernel_eval_definition`, through which
  ReactiveKernelsPPL builds its models) whose recipes lift a read-only
  generator, building a staged positional call's graph, running a bound
  entry's data prefix, and deep-copying a prepared kernel no longer compile
  calls that another package's `similar` or `zip` methods invalidate, such as
  CategoricalArrays' `similar` for its element type and DataStructures' `zip`.
  Before, loading such a package after a model was built discarded this
  compiled construction code, and the next build compiled it again (snag
  `rk-constructor-s-72ec396e`). `test/test_preparation_invalidation.jl` now
  builds such a definition and copies a prepared kernel before it probes.

## 0.2.59

- A cell factor graph evaluates its bound data prefix (the values computed
  from bound data alone) through the frontend's data store again, the store
  RKPPL's `prepare_cell_factors` passes for a bound model without
  `partitioned`. From 0.2.44 that call threw `MethodError: no method matching
  _data_prefix!(::_DataValues, …)`: the prefix runner had gained two
  arguments that this caller did not pass.

## 0.2.58

- An authored plate that decides a lazy branch once per call on a named
  shared `Bool` (`positive::Bool = f(s)`, then `if positive`) keeps the first
  cell's order where the cell computes that value behind a statement of its
  own that may throw or has an effect, and the value's call or conversion may
  too. Since 0.2.51 the plate as written computes such a value at its first
  cell, after that statement, but the decision still called it above the
  cells: `f` ran ahead of the first cell's statement, and a value that is no
  `Bool` (`f(s) == 2`) raised its `InexactError` before it. Such a value is no
  longer decided; the cells decide at each cell, in the order they are
  written. An invariant of that kind ahead of a decided value now stays at
  the first cell too, behind the statement it follows.

## 0.2.57

- A reader prepared with `NativeScheduling` again runs a data-only prefix
  plate whose cells read a value computed at an earlier cell. Each scheduled
  chunk of the prefix runs the cell loop in a function of its own, which did
  not declare the values the loop carries from one cell to the next, so the
  second cell of a chunk raised `UndefVarError` for such a value. Since the
  unified plate-invariant hoisting (`a187908a`, during 0.2.49), a shared
  value of the cell that may run only after a gather that can throw is
  computed at the first cell, which made this the common case: every
  ReactiveKernelsPPL indexed plate that reads two data columns
  (`_ppl_linear_x = vec(x)`) failed with ``UndefVarError:
  `plate__ppl_linear_x#k` not defined`` (snag `plate-shared-cal-a6eada71`,
  Bruno's simulators and dense replays). A grid plate's value of one axis,
  recomputed only where that axis moves, failed the same way on a grid one
  cell long on that axis. The chunk now declares these values as a plate
  program does; results equal the serial reader's.

## 0.2.56

- In a `jax_source` module, a packed matrix (a cell's reshaped block or an
  entry of a list of data matrices) with one row or one column now
  broadcasts against a larger array, and the result has that array's shape.
  In `weights .* table[g, :]`, a 1×k `weights` that `prepare_data` computes
  per cell is repeated for each gathered row, as in Julia. The same holds
  for another packed matrix of other sizes, and for a vector or an adjoint
  vector that is longer than the block's one column or row. Before, each
  size of the other operand had to be one or the block's, and these
  broadcasts raised `DimensionMismatch` at run time (since 0.2.5). A
  data-only range beside gathered rows (0.1.701) therefore failed too. The
  result's storage is as wide as its widest operand's. A broadcast in which
  no operand has the result's shape, such as a one-row block against a
  column of another length, still raises an error at run time: its result
  has more entries than any operand stores.

## 0.2.55

- A plate cell that takes the logarithm of a shared exponential,
  `scale = exp(t)` then `log(scale)`, now gets `t` from the stable rewrites
  also where the plate calls its invariant exponentials as
  `_plate_invariant_exp`: a summed plate whose cells run one at a time, for
  example because the logarithm sits in one arm of a lazy branch. It was
  computed literally there, so it was `-Inf` once `exp(t)` underflowed, below
  `t` of about -745, and its gradient was `0 * Inf`.

## 0.2.54

- In a `prepare_nonallocating` program and its gradients, `collect` of a
  generator, `collect(1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d)`, and
  `collect(T, generator)` fill one reused buffer, as the comprehensions
  `[…]` and `T[…]` they are have done since 0.2.18, and `cumsum`/`cumprod` of
  one accumulate in its loops. Before, such a statement allocated its table
  and its shadow on every gradient and ran Base's `cumprod`, which native
  Enzyme differentiates at run time. This includes the models
  BayesianRegressionModels 0.3.39's RKBRMI emits, which write every
  comprehension this way (snag `cumprod-of-a-com-a332cb08`). Values, element
  types and errors are those of Julia's `collect`.

## 0.2.53

- In `prepare_nonallocating`, a `@traceable` helper or `@kernel` `begin … end`
  statement that fills `zeros`/`ones` by indexed stores keeps its owned buffer,
  for the value and its reverse shadow, when an argument is an immutable named
  tuple, tuple or struct of numbers and dense numeric arrays (index data passed
  whole), whether or not the body reads it. The body may read its fields by
  name (`zeros(D.n)`, `D.ro[g]`, `length(D.rows)`), and its loops and reads may
  be under `@inbounds`, which the update keeps where the helper has it. Before,
  any such argument or any `@inbounds` made the helper allocate its result on
  every call. A struct with its own `getproperty`, and a mutable struct, still
  run the helper as written.

## 0.2.52

- A lazy branch of a `jax_source` module whose arm also assigns a local now
  returns a literal value in the branch's float type, as a branch without
  such a local does since 0.2.27. Such a branch returns its value together
  with the locals it assigns, as one tuple, and the literal was not cast:
  in `if a == -Inf; -Inf; else; z = z + 1.0; a + z; end` the `-Inf` stayed a
  Python float, which is float64 under JAX's 64-bit mode, while the other
  arm's value was float32. A `float_type = Float32` module imported beside a
  float64 one (as ReactiveKernelMethods bundles are), or a `Float32`
  program's default module, raised `TypeError: cond branches must have equal
  output types` (snag `jax-cond-carried-df73fd18`, ReactiveKernelsPPL's
  `-Inf` guard of a truncated law whose `logcdf` assigns a local). The same
  holds for a local first assigned in both arms and for a tuple value with
  literal entries. Float64 modules are unchanged.

## 0.2.51

- `jax_source` and `cpp_source` translate immutable structs that a program or a
  package defines, as `js_source` does: a value is the record of its fields, so
  a kernel can construct one and apply it. An `AbstractMatrix` that stores a
  transform instead of entries works as `PHI * b` through the author's own
  `Base.:*`. `jax_source(...; data)` constructs it in `prepare_data`, and
  portable `cpp_source` has separate construction and application cuts, the
  second with `gradient`. Both raised an emission error before (snag
  `cpp-jax-custom-r-4b4bb9e2`). C++ reads methods from recorded source, so
  define them with `@traceable`; constructors need no annotation.
- **Breaking** for `jax_source` only: an input whose type is a package's
  immutable array struct, such as FillArrays' `Fill`, is now the tuple of its
  fields. It was taken for a dense array, whatever its `getindex` returned. Pass
  `collect(x)` to keep a dense input. Standard library wrappers and arrays with
  a fixed size, such as `SVector`, are unchanged.

## 0.2.50

- Cell footprints now omit the positions of a view passed to a Julia function
  that provably ignores it, including through a forwarding wrapper. Eager reads
  of other arguments, copies and possible reads in branches still count.

## 0.2.49

- The AbstractFFTs extension loads on Julia 1.14 again. The private
  inference methods used by `js_source` now name each Fourier transform
  with its module qualifier. Native FFT dispatch is unchanged.

## 0.2.48

- Binding decides a plate branch whose condition reads written numbers alone,
  such as the `1.0 > 0` of a law that checks its own scale, where the branch
  hides more than arithmetic on fixed values. Until now such a condition
  stayed in the rows, and the work behind it ran in every row: since
  ReactiveKernelsDistributionKernels 0.1.31, `student_t(nu, location, 1.0)`
  with bound or written `nu` computed its normalizer there. The branch also
  hid the density from the stable rewrites, so a positive vector with a
  Student-t prior lost its finite value and gradient beyond the overflow of
  `exp`. Other values agree with the previous ones to rounding.

## 0.2.47

- `jax_source` translates `sum(M; dims = 1)` and `sum(M; dims = 2)` for
  packed matrices whose row and column counts vary between plate cells.
  `vec(sum(M; dims = 2))` gives one sum per row of the cell's own matrix.

## 0.2.46

- `KernelSpec(definition; mod, bindings = (; child))` builds a stateless
  graph from an `Expr` supplied at runtime. Local children participate in
  graph expansion and each build has its own captures. The caller can
  prepare and differentiate the result immediately. Unsupported syntax
  raises `ArgumentError` without evaluating the definition.

## 0.2.45

- Summed Gaussian plates can use bound least-squares statistics for a
  computed coefficient vector written inline, as in `X * (s .* z)`, just as
  when the vector has a local name. This can change the last bits of totals
  and gradients for the inline form. Ineligible designs keep their rows.

## 0.2.44

- Pass the same `BindingCache()` as `binding_cache` to `prepare` for a child
  kernel and a plate that calls it. Matching data-only helper calls and
  gathers can reuse their results across preparations within one binding.
  Live arguments and repeated evaluations stay outside the cache.

## 0.2.43

- `compile_helper` preserves the identity of modules and types supplied in
  `bindings`. Julia can infer calls such as `scope.mean(x)` and `T(first(x))`
  during strict preparation and native reverse differentiation.

## 0.2.42

- Generated kernel definitions and plate branch graphs rebuilt by `prepare`
  now share graph assembly instructions. Each build supplies its own values
  and captures. Read-only lambdas and generators with simple bindings,
  including filters and nested comprehensions, can run in the world of the
  function that built the kernel. A lazy generator stays lazy. Julia still
  lowers scopes that require shared mutable bindings or exception handling.

## 0.2.41

- Native Julia position batches now collect a custom struct `T` into a
  `Vector{T}`, alone or alongside other results. Each position owns a snapshot
  of the object, including arrays held in its fields. Numeric, array, tuple
  and named-tuple results keep their existing layouts.

## 0.2.40

- `js_source` returns the results of all six vector Fourier transforms
  when only AbstractFFTs is loaded. Emitted modules bundle dsp-collection
  1.0.1 for FFTs, including those used by FourierTools chirp-z transforms.
  The public complex representation, scaling and error checks are unchanged.

## 0.2.39

- A deep copy of a graph now copies the weak references in its binding
  caches through `WeakRef`'s constructor, so the collector registers them,
  and each names the copy of its target. Julia's `deepcopy` makes a
  `WeakRef` that the collector neither registers nor clears
  ([JuliaLang/julia#62597](https://github.com/JuliaLang/julia/issues/62597)).
  A copy that shared its binding, such as a per-worker copy of a model bound
  with ReactiveKernelsPPL data, copied the binding's owner into an object
  only that reference reached. That object was freed while the copy still
  pointed at it, and a deep copy of the copy could die with SIGSEGV in
  `jl_object_id__cold`. A copied binding owner is now a new owner with no
  entries. The copied graph still holds its copied binding values, and its
  first lookup still takes the table afresh.

## 0.2.38

- Portable C++ entries now accept `Vector{String}` inputs. Each label is a
  borrowed byte pointer and byte count. One compiled kernel can count distinct
  groups or look up sorted ranks for different labels on every call. R callers
  pass a character vector and WebAssembly callers pass an array of JavaScript
  strings. String results remain unsupported.

## 0.2.37

- `compile_helper(def; mod, bindings)` builds a callable from a Julia
  function definition supplied at runtime. The builder can call it immediately
  with keywords or pass it as a callback. Each helper keeps its own bindings
  and reads globals from `mod` without defining a method there.

## 0.2.36

- Portable C++ gradient entries now pass the workspace to static Enzyme as
  a constant (`enzyme_const`). The runtime names `workspace_give` as the
  deallocator of `workspace_take` in one `__enzyme_allocation_like`
  registration. This requires libEnzyme `f413cd6f` or later. The build
  already required for called bodies (`8c0a239e`) includes this fix.
  On EpiNow2's 100-day model, values and gradients at all 16 points
  matched the previous registration bit for bit with no pool, a per-thread
  pool or a caller-owned pool. Repeated workspace calls made no allocations
  with either pool.

## 0.2.35

- A `js_source` module raises Julia's `DomainError` for `sin`, `cos` and
  `tan` of an infinite number, as the native kernel does. It translated them
  to `Math.sin`, `Math.cos` and `Math.tan`, which return `NaN` there, so the
  module returned `NaN` where native Julia throws. They now go through
  runtime helpers (`_rk_sin`, `_rk_cos`, `_rk_tan`) like `log` and `sqrt`.
  `NaN` still gives `NaN`, and finite arguments give the same values as
  before. A module that uses them changes its bytes once.

## 0.2.34

- `js_source` translates complex numbers and AbstractFFTs' transforms (snag
  `js-source-comple-36c0fac9`). A `ComplexF64` is the object `{ re, im }` as
  a value, a vector element, an input (checked like other inputs) and an
  output; `js_run` passes Julia's complex values and `Vector{ComplexF64}`s in
  and out. The operations are `cpp_source`'s set with Julia's formulas,
  powers and `inv` included, plus `im`, complex vectors from
  `zeros`/`ones`/`fill`/`similar`/`Vector{ComplexF64}(undef, n)`, their reads,
  writes (a real value converted) and broadcasts, and bound complex data.
  With AbstractFFTs loaded, `fft`, `ifft`, `bfft`, `rfft`, `irfft` and
  `brfft` of a vector translate to the module's own radix-2/Bluestein FFT,
  with `cpp_source`'s scaling and errors; with FourierTools 0.5.2 also
  loaded, a vector `plan_czt`/`czt` and `p * x` translate from FourierTools'
  code, a plan prepared from bound data included. These raised
  `JSEmissionError` before (`zeros with argument types (Type{ComplexF64},
  Int64) has no JavaScript translation`). Division by a complex number,
  complex elementary functions and `ComplexF32` still raise it.

## 0.2.33

- A lazy branch of a `jax_source` module whose value has several parts now
  returns each part in the branch's float type where one arm's part is a
  literal. `a > 0 ? (a + b, b) : (-Inf, b)`, and an optional number
  (`x > 0 ? x * y : nothing`, whose absent arm holds `0.0`), returned that
  literal as a Python float, which is float64 under JAX's 64-bit mode, while
  the other arm's part was float32: a `float_type = Float32` module imported
  beside a float64 one (as ReactiveKernelMethods bundles are), or a `Float32`
  program's default module, raised `TypeError: cond branches must have equal
  output types` (snag `translated-a-ker-df6482ad`, ReactiveKernelsPPL's guard
  of a truncated law). The literal is now cast to the branch's dtype, as a
  whole literal arm already was. Float64 modules are unchanged.

## 0.2.32

- Bound Gaussian totals with mean `X * beta` can reuse least-squares
  statistics for tall, narrow Float64 sparse matrices and lazy designs.
  Custom operators opt in through `ReactiveKernels.bound_design_product!`.
  Binding requests columns by multiplication within a workspace budget.
  Calls that need individual rows still use the operator's own product.
  Direct products, including dense ones, use the original computation at
  zero scale so the ordinary reverse result agrees with statistics off.
  See [Sparse matrices and lazy products](../../docs/src/bound-data.md#sparse-matrices-and-lazy-products).

## 0.2.31

- `cpp_source` and `cpp_entry` translate `plate` over matrices. The result
  keeps both runtime axes, including empty axes and single columns. Cells
  run in Julia's column-major order, with singleton expansion as in dotted
  calls. A matrix passed with `Ref` remains shared.

## 0.2.30

- Both C++ runtimes translate paired `enumerate` loops over numeric vectors
  and a local dictionary built with `get!(positions, key, i)` to record first
  positions. Subsequent `get` calls preserve Julia's key equality and the
  caller's integer default, including for empty inputs.

## 0.2.29

- Both `cpp_source` runtimes translate `sign(x)` for real scalars, preserving
  the input type, signed zeros and NaNs. This includes the far tail of the
  Normal log density supplied with a log scale in
  ReactiveKernelsDistributionKernels 0.1.36.

## 0.2.28

- Loading packages that add `Base` methods no longer discards
  ReactiveKernels' compiled construction and gradient-preparation code.
  SparseArrays, DataStructures, CategoricalArrays, FillArrays and
  BayesianRegressionModels define methods (`Base._any`/`_all`, `zip`,
  `iterate`, `similar`, `broadcasted`, `nameof`, `parentmodule`) that
  matched calls RK made on values inference could not type, so Julia
  recompiled those callers on first use. With StaticArrays,
  CategoricalArrays, DataStructures and FillArrays loaded, a two-parameter
  `@rkppl` model's first build and native Enzyme gradient now take 81.6 s
  of thread CPU instead of 134.9 s (Julia 1.10.12, registered Enzyme
  0.13.222); without them, 47.0 s instead of 53.8 s. Kernels, values and
  gradients are unchanged. `test/test_preparation_invalidation.jl` checks
  that none of these method shapes invalidates RK code (snag
  `rkbrmi-small-mod-28bf1629`).

## 0.2.27

- A summed Gaussian plate whose location reads a bound design matrix through a
  product (`X * beta`) takes least-squares statistics at binding only when the
  design's entries are stored in an array: a `Matrix`, or a view, adjoint or
  transpose of one. Any other design, such as a `SparseMatrixCSC` or a lazy
  operator that computes its own product, keeps the authored product, and
  binding decides that before it reads an entry or copies anything of the
  rows' size. Binding used to copy every design entry by entry, so an
  operator whose entries cannot be read failed to prepare, and one that
  computes them was densified (snag `bound-statistics-2b55a7be`).

## 0.2.26

- `jax_source` emits no domain check that the data branch it runs under
  already proves cannot fail, also where the operand is a sum, product or
  copy of the values that branch bounds. A law's `log(scale)` of
  `scale = 1.0 * s` in the arm of `s > 0 ? ... : -Inf`, which is how
  ReactiveKernelsPPL passes a law its `Float64` scale, kept its
  `DomainError: log of a negative real value` check, so on valid data a
  model's `jax.value_and_grad` traced one host callback per such law (snag
  `jax-cell-verdict-90a4ab91`). The same holds for `sqrt` and for the
  fractional-power check of `x ^ y`. Values, gradients and the error raised
  where no branch bounds the operand are unchanged.

## 0.2.25

- `cpp_data_split` no longer prepares the same array twice. An array that only
  passes a prepared value on was prepared as a copy of its own: with
  `keep = :basis`, a called kernel that declares `basis::Matrix{Float64}` where
  the caller declares `AbstractMatrix{Float64}` reads the basis through an
  `identity`, and `prepared` was `[:basis, Symbol("eta.basis")]`, with both
  entries carrying the same matrix (snag `cpp-data-split-k-b23471e7`). It is
  now `[:basis]`, and the varying kernel computes `eta.basis` from `basis`. The
  same holds without `keep`, where the call's argument check reads the basis
  too, when the varying kernel reads both the basis and such an array, and for
  a check that returns a prepared array: the varying
  kernel reads a prepared value as it reads any input, borrowed. A split that
  prepared no such pair is unchanged.

## 0.2.24

- A `prepare_nonallocating` kernel no longer allocates a row in every cell of a
  plate whose cells return arrays: in `field = plate(block) do b; row = A[b, :];
  f(row); end`, where `f` only reads `row`, a row that has no reused buffer, such
  as one of `transpose(A)`, is read in place, as in a `prepare` kernel (snag
  `nonalloc-nested-5cc35c96`). A row of a dense array is still copied into the
  one buffer the cells reuse, which allocates nothing and is faster when `f`
  reads the row several times; a dense array the cell itself computes now has
  that buffer too. Values do not change. `RK_READONLY_SLICES=0` restores the
  previous programs here too.
- `code_expr(kernel; cells = true)` returns `(; program, cells)`: the kernel's
  own expression and the programs a `prepare_nonallocating` kernel runs for the
  cells of such plates, which `code_expr(kernel)` only shows being called.

## 0.2.23

- `cumsum(v; dims = 1)` and `cumprod(v; dims = 1)` of a vector refill one
  vector in a `prepare_nonallocating` program, as `cumsum(v)` and `cumprod(v)`
  already did. Spelled with the keyword they allocated their result on every
  call, and twice that per gradient (snag `nonalloc-1d-cums-e804f1ed`): 2,560 B
  and 5,120 B for a `cumprod` of 300 entries, now 0 B for both. Values are
  unchanged. A gradient through a floating-point `cumsum`, in either spelling,
  still allocates 32 B for each node of Base's pairwise recursion: one node up
  to 128 entries, 7 nodes at 300. Enzyme keeps a value there that its reverse
  pass never reads; `benchmark/enzyme_recursive_prefix_tape.jl` shows it
  without ReactiveKernels.

## 0.2.22

- `cpp_source` translates LogExpFunctions' `logsumexp`, as `jax_source` does:
  of a vector, matrix, range or tuple of real numbers, and along a matrix's
  columns or rows (`dims = 1` or `dims = 2`). Before, every such call raised
  `CppEmissionError: call to logsumexp ... has no C++ translation or captured
  source yet` (snag `cpp-logsumexp-ve-4eed3801`). The emitted C++ of
  `log(sum(exp.(x)))` takes the same loop, which now adds the maximum to the
  `log1p` of the remaining terms: a value near zero keeps its digits
  (`[0.0, -40.0]` gives 4.2e-18, where it gave 0), and other values can differ
  from before in the last digits.

## 0.2.21

- `cpp_source` translates `cumsum` of a numerical vector in its default
  exception runtime too, with the accumulation the portable runtime has had
  since 0.1.644: Julia's pairwise floating-point sums and integer widening. A
  `dims` below 1 throws `std::invalid_argument`. It raised `CppEmissionError`
  before (snag `cpp-cumsum-excep-e7d6a438`). Portable sources are unchanged.

## 0.2.20

- `cpp_data_split(spec; data, have, want, types, keep)` splits a kernel around
  its data inputs for C++ export, as `jax_source(...; data)` does for JAX. It
  returns a `CppDataSplit`: the kernel `data`, which computes once per data
  set the arrays and reductions that depend on the data alone, and the kernel
  `varying`, which takes them as inputs. Values inside called kernels count,
  such as the basis matrix of a smooth, which an exported entry recomputed at
  every call before (snag `cpp-entry-data-v-c907db3a`). Both are ordinary
  kernels for `cpp_entry`, the bindings, `extract` and `prepare`. `keep` names
  further values to prepare.
- A portable C++ entry takes a `LowerTriangular`, `UpperTriangular` or
  `Symmetric` input, as the dense matrix it represents, which is how it
  already returned one. A data entry can so factor a matrix once for an entry
  that solves with the factor at every call.

## 0.2.19

- A cell or partition whose plate reads another plate's values needs a vector
  only at its own rows when that other plate reads it inside a `scan` step, as
  in `plate(units) do i; sum(scan(...) do carry, t; ... phi[i] ... end) end`.
  The same holds for a read in a branch that runs lazily. The vector was
  computed whole before, so `partition_footprint` reported its inputs as
  `:whole`, while `p = phi[i]` bound before the scan gave the rows alone (snag
  `scan-cell-footpr-26e12289`: a BayesianRegressionModels NLME fit was refused
  with "observation partition reads ... effect coordinates owned by another
  subject"). Values are unchanged. A read that never runs, such as one in a
  scan without steps, still raises nothing for an index without an entry, and
  one that runs still throws `BoundsError`. A vector that cannot be computed at
  rows is still computed whole there, and `locality = :error` accepts that.

## 0.2.18

- `prepare_nonallocating`, and gradients prepared from it, fill one reused
  buffer for a comprehension of numbers, `[f(h[min(c + j - 1, n)]) for c in
  1:n, j in 1:d]` or `Float64[f(v) for v in x]`, with ordinary loops. It was
  an opaque call that allocated its array, and the array's derivative storage,
  on every call. `cumsum` and `cumprod` with literal `dims` of a two-iterator
  floating-point comprehension accumulate in the same loops; before, they also
  kept Base's pass, which native Enzyme differentiates at run time (snag
  `cumprod-of-a-com-a332cb08`). A 150 by 39 running product allocates 144 B
  per gradient instead of 189,280 B, in the time of the same table gathered
  through an index matrix. A comprehension in a scan's step reuses its buffers
  as the step's other arrays do. Filtered comprehensions, those with a second
  `for`, and entries that are arrays or of several types keep Julia's own call.
- A `@traceable` helper whose `where` parameter has the name of a constant of
  its module (`T[...]` beside `const T = Float32`) keeps its ordinary call in a
  `prepare_nonallocating` program, which could read the constant instead.

## 0.2.17

- `jax_source` exports a kernel that calls another prepared kernel as a
  statement's whole right-hand side (`a = child(x, s)`), and a batched kernel
  of `plate(spec; batched)` as the only recipe (`y = batched(x, c)`) or inside
  an expression. Both raised `JAXEmissionError` ("the operation
  `PreparedKernel` has no JAX translation"). A batched kernel is a `jax.vmap`
  of its cell over the batched ports, summed, or collected with
  `reduce = nothing`; another reducer is still refused.
- A prepared child keeps its own `simplify` setting in the JAX module, as
  natively, also when it is called inside an expression. Before, it took the
  setting of the export around it.
- A literal child (`simplify = false`) is a `jax.jit`ed function, so the
  derivative contributions inside it are summed before its caller's. Where two
  of its terms cancel at a shared input, such as `loggamma(x + n) -
  loggamma(x)` at `x = 2^62`, the other child's derivative was lost when the
  literal child was called first (todo `1bc7bkl`).

## 0.2.16

- `jax_source` translates a plate whose cell returns a scan that has the same
  steps in every cell and a tuple per step, such as an `@rkppl` `@plate` cell
  whose `@scan` draws its innovations over a shared range (`for d in 2:D`).
  The module was emitted, but evaluating it raised `AttributeError: 'tuple'
  object has no attribute 'shape'` at the plate's row lengths (snag
  `jax-plate-cell-s-d6e3da93`). The plate holds the cells' steps column by
  column, and its row lengths are now read from the first column.

## 0.2.15

- `jax_source(...; plate_layout = :padded)` again sums ragged rows over their
  observed entries when a cell runs a domain check. The checks 0.2.0 added to
  `log`, `log1p` and similar calls had replaced the compact
  `_rk_padded_row_sums` and `_rk_ragged_lane_sum` by a nested map over a block
  of all rows by the longest row, so nearly every observation law lost the
  compact form (snag `jax-compact-padd-09a01522`). Values do not change. If
  several cells of a sum whose branches the data decide fail different checks,
  the one reported can be another than before.
- A branch that the data decide proves its checks again: `log(m)` in the arm
  of `m > 0` runs no check after a plate is split by that condition.

## 0.2.14

- FourierTools' chirp-z transform inside a kernel: `czt` and
  `plan_czt(...) * c` of a vector evaluate a Fourier sum on any uniform grid
  of angles in O((M+n) log(M+n)) work, in native Julia, `jax_source` and
  `cpp_source` (snag `general-chirp-z-17e23287`). Binding the grid retains the
  plan's factors; a phase or step that stays an input is differentiated. Load
  FourierTools 0.5.2 from
  [nsiccha/FourierTools.jl](https://github.com/nsiccha/FourierTools.jl)
  (branch `dogfood`): the registered 0.5.1 plan overwrites its own result.
  Native Enzyme reverse also needs Enzyme's `dogfood` repairs
  `fftw_complex_transforms` and `complex_power_derivatives`. New guide:
  [Uniform Fourier sums](../../docs/src/fourier-sums.md).
- `cpp_source(...; runtime=:portable)`: complex vectors and scalars, unit
  ranges and records holding them cross the C boundary. A complex array is two
  arrays, its real and its imaginary parts.
- `cpp_source`, `jax_source`: `cis` of a real number, and real and integer
  powers and `inv` of a complex one.

## 0.2.13

- A plate runs the work of a nested lazy branch once per call where that work
  reads the plate's shared arguments alone: at the first cell that takes the
  nested arm, as it already did for the arms of the cell's own branches. Until
  now it ran in every cell. `student_t`, `beta_prime` and `f_dist` test their
  own parameters since ReactiveKernelsDistributionKernels 0.1.31, so behind a
  support test in the cell (`s > 0 ? student_t(nu, 0.0, s).logpdf(y) : -Inf`,
  the form RKPPL writes) their normalizers had moved into the rows. Values
  are unchanged, an arm that no cell takes still evaluates nothing, and a
  shared value that throws does so at the same cell as before.

## 0.2.12

- A `jax_source` module with several `functions` emits when two requested
  `have` names denote one computed value, as two BayesianRegressionModels
  `cdar` walks over one time column give (`cdar_mu_t_t` and
  `cdar_shared_t_t`, both the rows' positions in the fitted steps). Since
  0.1.500 kept each name as an argument of its own, every function had its
  own copies of those arguments, so with bound data the module raised
  "the value `cdar_mu_t_t` is read before it is computed"
  (snag `jax-two-cdar-wal-c0007744`). The functions now share the arguments,
  `prepare_data` computes each name once, and each function still checks that
  the names agree. A module whose `have` names no such pair is emitted as
  before.

## 0.2.11

- `jax_source`: a scalar rule such as `logbeta` or `loggamma` whose operands
  every cell of a plate shares is computed once per evaluation, so once per
  chain under `vmap`, behind more guards than before. The guards and operands
  may read an arm's copy of an input (`scale = 1.0 * s` inside a support test)
  or a value the cell computes before the branch (`exp(log_s) > 0`). Before,
  only a guard on the cell's own inputs was recognized, and behind any other
  the rule and its derivative ran in every cell (snag
  `jax-student-t-nu-d2c544ea`). A call repeated under narrower guards reads
  the value already computed. A guard that only its arm may compute, such as
  one behind a domain check, still keeps the rule in its arm.

## 0.2.10

- `js_source` translates dotted calls that RK computes in a numerically stable
  form, such as `1 .- exp.(x)`, `1 .- logistic.(x)`, `log.(1 .+ exp.(x))`,
  `y ./ exp.(x)` or `exp.(x) .^ 2`, over vectors, matrices and the rows of a
  plate cell. These raised "the broadcast element type of `_rk_one_minus_of`
  is not concrete (Union{})" when the module was emitted, although
  `prepare(...; simplify = false)` and the scalar `1 - exp(x)` translated
  (snag `js-source-rwfn-b-ca8d18ba`). The module computes the same stable form
  as native Julia.
- The same holds for a dotted call of a kernel of a log-magnitude, such as a
  Student-t kernel at `exp.(x)`. The module computes the part that reads
  parameters alone once, before the loop, as the native program does.

## 0.2.9

- `cpp_source` translates `reshape(x, dims...)` to one or two dimensions, with
  at most one `:`, and `permutedims(A)` of a matrix or vector, in both
  runtimes. Both raised `CppEmissionError`. Sizes that do not match return
  status 1 (`std::invalid_argument` in the exception runtime).
- `vec(A)` of a matrix also translates in the exception runtime.
- The portable runtime shares the array's storage with its `reshape`, as Julia
  does. The exception runtime cannot, so there `reshape` and `vec` of a named
  array that the kernel computed raise `CppEmissionError`.

## 0.2.8

- `cpp_source` translates a function the source writes in place: `v -> a * v`,
  a call's `do` block or `function (v) … end`, passed to another kernel, an
  `@traceable` helper or a Base reduction, or kept in a local. These raised
  "source construct `->` is not translated yet" (snag
  `cpp-source-lambd-226c7464`). The values its body reads from around it stay
  runtime values, and gradient entries differentiate through them. A kernel
  also takes a function by name, as in `apply_each(abs, x)`.
- `cpp_source` translates `condition && return x`, and the same with `||`,
  `break`, `continue` or an assignment, wherever it is a statement. Outside an
  `@traceable` body this raised "non-Boolean control operand".

## 0.2.7

- `jax_source`: inside a plate cell, a matrix whose row and column counts
  both differ between cells can be transposed and can stand on either side
  of a product: `z * transpose(tau .* L[i])`, `A[i] * z`, `z' * z` and
  `v' * z`, with `z = reshape(block, (m, n))` and `L`, `A` lists of data
  matrices. Before, a transpose of such a data matrix made the module require
  one column count in every list of matrices, and `prepare_data` raised
  "ragged cells need their declared rank and common trailing dimensions" for
  any other list (snag `jax-source-rk-ja-6e00afd4`).
- `jax_source`: when an operation still needs one column count, such as
  `sum(M; dims = 1)`, `prepare_data` raises an error that names the argument,
  its column counts and the operation.
- `jax_source`: products with such a matrix on the left use the largest row
  and column counts that `prepare_data` finds, where the sizes come from
  prepared integers or a prepared list of matrices. `prepare_data` returns
  these as additional entries.
- A matrix stacked in a plate cell (0.2.2) can be transposed, or multiplied
  by another such matrix, without needing every cell's vectors to fill the
  stored width.

## 0.2.6

- `jax_source`: inside a plate cell, `vcat` joins ragged rows, numbers and
  fixed vectors in any order, such as `vcat(x, t .* y)` or `[x; t; y; 2.0]`.
  Only the last argument could be a ragged row; any other order raised
  "`vcat` with a padded (ragged) value before other values" when the module
  was emitted (snag `jax-source-refus-7517b40c`). The result holds the valid
  entries in Julia's order and its length is the sum of the parts', in the
  cell, in a later plate over the joined vectors and in each plate layout.
  Matrices padded along their rows join likewise. Ragged rows of records
  before other values still raise `JAXEmissionError`.
- `reduce(vcat, cells)` over such joined vectors counts every part. Before, a
  cell `vcat(fixed, x)` with a vector `fixed` raised "the cells' lengths do
  not add up to their input's total" when the module ran.

## 0.2.5

- `jax_source`: inside a plate cell, a matrix `z = reshape(block, (m, n))`
  now broadcasts with arrays that do not share its packed layout, such as
  `z .* transpose(s)`, `sqrt.(w) .* z` or a matrix of the same sizes, and
  multiplies a vector or matrix on its right, such as
  `z * transpose(tau .* L)`. These raised "mixing a packed matrix and an
  unpacked array" or "`*` on a packed matrix" when the module was emitted
  (snag `jax-packed-matri-36823ed7`). Row and column counts can both differ
  between cells, including zero. Sizes that do not match raise Julia's
  `DimensionMismatch` when the module runs. So does a one-row or one-column
  `z` beside a longer array, which Julia would repeat.
- A matrix stacked in a plate cell (0.2.2) multiplies a matrix on its right
  without needing every cell's vectors to fill the stored width.

## 0.2.4

- `ReactiveKernels.FactorizationFailure(message)`, a new
  `ReactiveKernels.NumericalFailure`: a matrix factorization that fails at the
  point although its inputs are valid, such as a covariance computed from
  parameters whose pivot is not positive in floating point. Pass it as the
  failure of `ReactiveKernels._cholesky_lower(A, failure)` or of a runtime
  check, where a caller now passes `ArgumentError`; native Julia throws it,
  and `showerror` prints the message. A sampler target that answers `-Inf`
  for a `NumericalFailure` (ReactiveKernelsPPL's) then rejects such a point
  instead of ending the fit (snag `rk-factorization-fa3a6450`).
- `jax_source`: a `NumericalFailure` passed to a runtime check (or thrown)
  that the traced program decides is a numerical failure, as a failed ODE
  solve is: the functions `rejecting` names answer `-inf`, and the others
  raise with its message. A check that reads only data raises while the
  module traces or binds it, as before.
- `cpp_source`: `FactorizationFailure` is status 11 in the portable runtime
  and `rk_cpp::factorization_failure` in the exception runtime, where it and
  `rk_cpp::ode_solve_failure` (status 9) now derive from
  `rk_cpp::numerical_failure`. The R and WebAssembly bindings name status 11
  "factorization failure".
- `js_source`: a `FactorizationFailure` throws a `JuliaError` named
  `FactorizationFailure` with its message, as for `ODESolveFailure`.
- `ReactiveKernels.NumericalFailure` moved from `src/native_ode.jl` to
  `src/numerical_failure.jl`; it is unchanged.

## 0.2.3

- `jax_source`: `collect(f(x) for x in xs)` in device code is the
  comprehension `[f(x) for x in xs]`, mapped with `jax.vmap` like it. It
  was refused with "a Python iterable or string operation needs values
  known while JAX traces" whenever the element depended on a traced value,
  for example a helper kernel in a plate cell that gathers one value per
  member of a vector of vectors (snag `jax-source-itera-5cb2ab69`). A
  generator over a range that ends at data, or with a filter, gets the
  comprehension's own error. Host preparation (`prepare_data`) is
  unchanged.

## 0.2.2

- Inside a plate cell, `jax_source` now translates `stack(rows; dims)` and
  `reduce(hcat, rows)` when the cell's vectors share a length that differs
  from another cell's, as Julia allows. Previously every vector had to fill
  the stored width, the longest vector of any cell, so a plate over records
  with `k = 3` and `k = 4` basis functions raised `stack: the vectors differ
  in length` when the module ran. The matrix keeps the cell's row and column
  counts in the packed matrix layout, so its size, sums, entries, columns and
  products with a vector read only the cell's entries. Operations without a
  packed translation, such as `sum(M; dims)`, `M[:, idx]`, `transpose(M)` or
  returning the matrix from the cell, read the stored layout as before and
  still need every cell's vectors to fill the stored width. Vectors of
  different lengths within one stack still raise `stack: the vectors differ
  in length`.
- `isempty(rows) ? zeros(0, length(w)) : stack(rows; dims = 1)` keeps both
  sizes when the stacked arm is such a packed matrix, and a product of the
  result with a vector returns one value per row of the selected arm.

## 0.2.1

- `jax_source`: `hcat` of a cell's columns padded along their rows (ragged
  vectors, products such as `W * beta` with a matrix whose row count differs
  by cell, or such matrices) keeps the cell's row count. The result counted
  the padding rows: sums and `size(L, 1)` inside the cell were wrong, and a
  plate returning the matrix reported the padded width as every cell's row
  count (snag `plate-hcat-drops-c3addaf7`). Columns with different row
  counts raise Julia's `DimensionMismatch` at run time. A row padded along
  its columns (`x'`) may be the last argument after unpadded values
  (`hcat(a, x')`); before another value, or beside columns padded along
  their rows, it is refused when the module is emitted.

## 0.2.0

**Breaking.** A `@kernel` body now reads as a Julia function body; forms that
Julia would read differently are refused when the kernel is defined, and each
refusal names the explicit spelling. This is the ReactiveKernels half of the
Julia-syntax sweep (decisions `0qvzfus` and `1c6l3c5`). Every dependant must
raise its compat bound to `"0.2"` (or `"0.1.674, 0.2"` once its kernels follow
the rules below; 0.1.674 accepts every spelling 0.2 requires).

- **Breaking:** a plain assignment to a name that an earlier statement
  assigns, or to an argument, is refused. Previously the second assignment
  silently became an alternative producer that planning might not select;
  Julia reads it as a new value. Declare an alternative producer with
  `@recipe`, which takes no options since 0.1.674:

  ```julia
  @kernel lognormal(location::Float64, scale::Float64) = begin
      log_scale::Float64 = log(scale)
      @recipe scale::Float64 = exp(log_scale)    # was: scale::Float64 = exp(log_scale)
      ...
  end
  ```

  The same holds for a second producer of a tuple output
  (`@recipe (y, dy::Float64) = sincos(x)`). An input written on its own
  line (`x` or `x::Float64`) has the same protection as a signature argument.
  Declare the input first. In a pure endpoint, give a new value its own
  name if the original name belongs to an owner port.
- **Breaking.** A final bare name computed by a plain assignment selects
  that value as the result. In 0.1 it added a positional input, hiding the
  computation. Write `return total` for the same result on both releases.
  To supply `total` as an input with an alternative producer, declare it
  above the producer and use `@recipe total = …`.
- **Breaking.** `return (y,)` returns a one-element tuple and `return y, y`
  keeps both entries. Use `return y` to get the value alone. Explicit
  selections such as `prepare(k; want = :y)` still work.
- **Breaking:** a statement that reads a name only a later statement defines
  is refused, as Julia's `UndefVarError` would be (decision `1c6l3c5`,
  "Require definition before use"). A name in the signature, on an input line
  above, or assigned above counts as defined. Move the definition up; for an
  inverse pair, define the transform from what is already defined first and
  declare its reverse with `@recipe`:

  ```julia
  σ::Float64 = exp(log_σ)          # log_σ is defined above
  @recipe log_σ::Float64 = log(σ)  # was written above `σ = exp(log_σ)`
  ```

  Planning still selects recipes by what is supplied and wanted; the written
  order only has to be one Julia would accept.
- **Breaking:** the same two rules hold inside a plate cell (`plate(rows) do r
  ... end`, or a `->` cell), a scan step, an `@plate for` body and an `@scan`
  loop body: a name assigned twice, an assignment to the cell's own argument,
  and a read of a name that a later statement of the body defines are refused.
  Previously such a body kept one of the two assignments: a cell
  `t = 2v; t = t + 1; t` returned `2v` where Julia returns `2v + 1`. An
  indexed write in an `@plate for` or `@scan` body (`out[i] = ...`) declares
  elements of an output, not a name, and is unaffected.
  These checks follow the Julia binding, including imported aliases of
  `plate` and `scan`. An unrelated function with the same name keeps its
  own behavior. Use a fresh name inside a cell or step when computing from
  an enclosing value. To carry an update between steps, use the carry
  argument and return the new carry from `scan`. A plate branch that
  builds recipes follows the same rules as the surrounding cell.
- **Breaking:** `jax_source` and `js_source` return `v'`, `transpose(v)` and
  `v' * M` as one-row matrices, including a 1×0 row for an empty vector.
  Return `vec(v' * M)` to request a vector. `js_run` also decodes a returned
  matrix transpose as a matrix.
- JavaScript supports `size(v')`, `length(v')`, `v'[1, j]`, `vec(v')` and
  `permutedims(v)`. `js_run` decodes string and symbol outputs using the
  declared type, including strings such as `"NaN"`.
- For a number `a`, JAX and JavaScript give `length(a) == 1` and the empty
  shape `size(a) == ()`. JAX reports that `big(1)` needs an arbitrary-precision
  integer. Use a fixed-width integer if the values fit or run it natively.
- **Breaking:** a bare JAX output such as `picked = x[mask]` or `x[lo:hi]`
  now has its Julia length in eager calls. Under `jax.jit`, a shorter
  data-dependent result raises an error. Use `want = (picked = :picked,)`
  to return padded storage and `picked_lengths` together.
- JAX checks one-based numeric array indices, mask lengths and slice bounds.
  Empty ranges stay empty.
- JAX checks the real domains of `log`, `log2`, `log10`, `log1p`, `asin`,
  `acos`, `acosh`, `atanh` and powers. With integer `n = 3`, `n ^ k` raises
  for `k = -2`, as in Julia. Write `float(n) ^ k` for a floating result or
  `n ^ -2` for the literal power. Integer `÷`, `rem` and `mod` check for zero
  divisors. Floating division by literal zero keeps Julia's infinities and NaN.

ReactiveKernelsDistributionKernels 0.1.32 and the example packages under
`packages/` accept ReactiveKernels 0.2. The integration environment requires
ReactiveKernelsPPL 0.1.417 or later in the 0.1 series for its ordered kernel
definitions and explicit alternative producers.

## 0.1.704

- Inside a plate, `jax_source` now checks the lengths of the vectors
  passed to `stack` or `reduce(hcat, vectors)` separately from the number
  of vectors in the group. Each vector must still fill the stored width.
  The resulting matrix keeps the group's row or column count, so padding
  does not contribute to its size or sum.
- A cell can use `isempty(rows) ? zeros(0, length(w)) : stack(rows; dims = 1)`
  and multiply the result by `w`. The two branches keep their own matrix
  sizes, including the column count when the group has no rows.

## 0.1.703

- `jax_source` can prepare a data-only range such as `1:prod(dims)` in a
  plate cell that also sums products with gathered rows. When the sum needs
  both a per-cell row count and a data-derived column count, `prepare_data`
  can build the data matrix too. The matrices can have different row counts
  and must share a column count for this layout. Scaling a table's columns
  by a transposed vector preserves the row count for a subsequent gather.
  The parameter table and its gradient stay in JAX. Flattening the row sums
  with `vec` also works when every group has zero rows.

## 0.1.702

- `jax_source` now supports a plate of scans whose initial history and
  input sequence vary in length independently. Each cell writes its first
  output immediately after its own seeds. History reads and the returned
  vector use the cell's combined length, including when either part is empty.

## 0.1.701

- `jax_source` now translates plate products such as
  `Z * transpose(scales .* L)` when the output rows and columns have
  separate padding lengths. Each matrix keeps its own dimensions for
  reductions, column reads and row gathers in later cells.

## 0.1.700

- A native plate used only for a total can now skip the temporary array
  when a reduction spells out `dims = :`. For example, `sum(cells; dims = :)`
  uses the same loop as `sum(cells)` when the compiler can prove that
  `cells` is a numeric array. Reducing a single axis still keeps that axis.
- `mean(identity, cells)` can use the same loop as `mean(cells)` once
  the compiler resolves the mapper to `Base.identity`. With Statistics
  loaded, JavaScript export also accepts this spelling for a vector
  plate of `Float64` cells. JavaScript still requires omitting `dims`.

## 0.1.699

- `jax_source` translates `B[idx, k]` and `B[idx, :]` inside a plate cell,
  where `B` is the cell's matrix and `idx` an integer vector such as the
  cell's own row indices. This holds whether the matrices cross padded along
  their rows or packed, with column counts that differ by cell. Each index
  is checked against the cell's row count, as Julia's `BoundsError`; the
  result has `idx`'s length, and cells whose matrices have no rows are
  supported.

## 0.1.698

- `jax_source` now exports positional assignments such as `(a, b) = row`
  and `(a, b) = f(row)` inside plate cells and the kernels they call.
  Both `prepare_data` and the generated JAX functions preserve the lengths
  of variable-length vectors in tuple fields.

## 0.1.697

- `cpp_source` and `cpp_entry` translate `hcat(a, b, …)` and `[a b]` for
  numerical scalars, vectors and matrices. The result keeps both dimensions
  at run time, including on empty inputs. Unequal row counts give portable
  status 1.

## 0.1.696

- `js_source` preserves runtime exceptions when Julia infers that a recipe
  never returns. This restores export of malformed matrix literals on
  Julia 1.13 and keeps the error inside the loop when a cell or step throws.

## 0.1.695

- On Julia 1.13, `js_source` can again export read-only custom matrices
  whose indexing methods call `checkbounds`. The generated JavaScript
  checks indices against the matrix dimensions at run time.

## 0.1.694

- `js_source` again translates package-defined exceptions in input checks
  to `JuliaError` with the Julia exception's name. Treating them as ordinary
  records could prevent export even for valid inputs.

## 0.1.693

- JAX `prepare_data` accepts lists of numerical matrices with different
  row and column counts for packed matrix operations. It keeps both sizes
  even for empty matrices. Positional `pad_ragged` and operations requiring
  rectangular storage still use a common column count.

## 0.1.692

- `jax_source` supports `M[:, j]` and `view(M, :, j)` on packed matrices
  inside plates. Each read checks the column against that matrix's width
  and returns a vector with its logical row count, including zero.

## 0.1.691

- `jax_data_inputs(src)` pairs each raw `prepare_data` keyword with its
  original Julia symbol in input order. Callers can bind scoped and generated
  names even when several inputs would have the same Python spelling.

## 0.1.690

- Differentiating a `prepare_nonallocating` kernel preserves the original
  order of gradient contributions from repeated gather indices and
  broadcast singletons. A row loop could lose a contribution or turn a
  finite gradient into infinity. Prepared gradients can read concatenated
  columns and sum shifted columns without copying them first. Keeping
  each scan separate can use more storage and take longer.

## 0.1.689

- Portable C++ entries can return complete nested numerical arrays alone or
  alongside other results. One query sizes the caller's descriptor tables
  and contiguous value buffers, including empty and ragged shapes.
  The R and WebAssembly bindings return lists and arrays that another entry
  can consume directly. Existing flat signatures are unchanged.

## 0.1.688

- With the default `branch_arms = :taken`, `prepare` can now select a
  single arm for a whole plate when a condition such as `y <= 2` reads a
  bound vector and a number written in the cell. The test must be safe to
  evaluate at binding, and every row must select the same arm. Each new
  binding checks its own rows. A different outcome can require another
  compiled program. Mixed and empty inputs keep their existing behavior,
  as does `branch_arms = :all`.

## 0.1.687

- C++ export now supports stable `sort(x)`, first-occurrence `unique(x)`
  and one-based `searchsortedfirst(x, value)` for real numerical vectors
  in kernels and called functions. These operations support runtime lengths,
  including zero. Static Enzyme reverse through sorting can crash even
  when the labels are constant with respect to the derivative.

## 0.1.686

- Indexed JAX density events now support gathers with a fill value. If any
  part of a requested slice lies outside the array, the entire slice takes
  the fill value and contributes zero gradient to the array. Indexed reads
  also support packed array layout constraints, padding and `argmax`.

## 0.1.685

- `prepare_ad` now passes strict type checks for non-allocating kernels
  with plates that take more than 32 operands and return an array per cell.
  The cache driver forwards those operands without runtime dispatch.

## 0.1.684

- `jax_source` keeps both dimensions of `reshape(block, (rows, cols))`
  inside a plate of padded numerical vectors. Each block keeps Julia's
  column-major order and can have its own shape. Size queries, scalar
  indexing, `vec`, scalar and equal-shape broadcasts and whole-array
  reductions use the valid entries. A single `:` infers the missing size.

## 0.1.683

- In a recipe, plate cell, scan step or `@traceable` method, a single-clause
  generator sum over a range can run as a loop without an explicit `init`.
  Building a kernel at run time no longer evaluates a closure for that sum.
  The first accepted term seeds the result, including Julia's widening of
  small integers. Empty sums retain Julia's behavior, including the difference
  between `sum(i for i in 1:0)` and `sum(x[i] for i in 1:0)`.
- C++ generator sums now skip rejected terms in a single-clause filter
  and preserve a lone negative zero.

**Breaking:** C++ used to return zero for an empty mapped generator without
`init`. It now reports an empty reduction (portable status 10). Supply
`init = 0.0` to request zero in this case.

## 0.1.682

- `js_source` now names generated locals in emission order. Repeated exports
  of the same kernel, including a normal `logccdf` call, keep the same module
  hash when Julia gives those locals fresh names.

## 0.1.681

- `prepare_ad_pullback` and `ad_pullback` now handle wide selections of
  scalar and array outputs with inactive ports in one native Enzyme
  reverse sweep. The seed and its inner product keep their concrete types
  even when the selection has 32 or more ports.

## 0.1.680

- `jax_source` resolves `float(promote_type(eltype(s), eltype(a)))` as a
  Julia type. Plain Julia helpers can fill a fresh numerical array with
  `w .= s .+ a` and read it again, including arrays allocated with
  `Vector{T}(undef, length(s))` or `similar(s, length(s))`. Invalid
  `float` and `promote_type` calls report the expression and recipe in
  a `JAXEmissionError`.

## 0.1.679

- `jax_source(...; rejecting = (:log_density,), runtime_checks = :nan)`
  lets a density report failed runtime checks without calling the host.
  Under `jax.vmap` only the failing chain returns NaN. A numerical failure
  that comes first still gives `-inf`. Call `module.explain` on the same
  inputs to raise the error. This mode requires a nonempty `rejecting`,
  reserves the name `explain` and uses the same JAX checkify support as
  modules with numerical failures when device checks are present.
- The default remains `runtime_checks = :raise`. In either mode, checks
  using checkify now reduce array predicates and plate cells to one
  Boolean per evaluation. This accepts array predicates and avoids a
  sort per check per chain. A numerical failure and an ordinary check
  with identical messages now retain their distinct meanings.

## 0.1.678

- JAX `prepare_data` can use a plate's integer positions to select fields
  of different types from a tuple, keeping the input order and duplicates.
  It also supports adding equally shaped numerical arrays with `sum`.
- JAX can batch independent writes to fresh rows over a padded range with
  `jax.vmap`. A loop that reads earlier rows or carries a running total
  keeps its sequential order.

## 0.1.677

- `prepare_nonallocating`: running sums and products along `dims = 2`
  (`cumsum`/`cumprod(A; dims = 2)`), `hcat`s and dotted calls of float
  matrices, each read only by the next, can share one loop over rows
  that fills only the last value's buffer. Of
  `U = cumprod(1 .- h[W]; dims = 2)`,
  `P = hcat(ones(n), cumprod(1 .- k .* U; dims = 2))` and
  `Wt = (a .* P) .* r`, only `Wt` takes a buffer, and each row's running
  products are carried along the row. The loop checks gather indices,
  `hcat` row counts and broadcast shapes. A possible write between steps,
  a second reader or a scalar call that could throw can prevent fusion.
  Shape and element type queries on a dotted intermediate keep its buffer.

## 0.1.676

- Positional calls to an `extract` view keep a separate argument for each
  distinct alias in `have`, even after a call that repeated one name. The
  cache could previously select a kernel with too few arguments.
- Reordering the same `bound` fields in an otherwise identical cached
  `prepare` or `prepare!` now reuses the prepared program. Each binding
  keeps its own values and the remaining inputs keep their `have` order.

## 0.1.675

`prepare_nonallocating` now fills the buffer for vector outer products
`x * transpose(y)` and `x * adjoint(y)` with Julia's elementwise product.
For dense vectors on Julia 1.10, the previous generic `mul!` called
`_generic_matmatmul!` dynamically, causing a warning by default and a
preparation error under `type_stability = :error`. The new path also
preserves signed zeros and reuses Boolean result buffers.

## 0.1.674

- `@recipe assignment`, without options, declares an alternative producer of
  a name that another statement or the signature also provides.
  ReactiveKernels 0.2 will require this spelling for every alternative
  producer, so code that uses it works with 0.1.674 and with 0.2. In 0.1.674
  a plain second assignment still declares an alternative, as before.
- `@additive_endpoints` splits an endpoint whose alternative producers are
  declared with `@recipe`. Previously a `@recipe` statement in the endpoint
  made the split fall back to the whole endpoint and a zero offset.
- `jax_source`: a ragged row stored padded and broadcast beside an unpadded
  array now takes Julia's broadcast length. A row of length one beside a
  matrix or a vector previously gave a different value from native, because
  padding entries entered the result. Lengths Julia cannot broadcast now raise
  Julia's `DimensionMismatch` when the module runs; previously they returned a
  number.

ReactiveKernels' own derivative-rule graphs, ReactiveKernelsDistributionKernels
0.1.30 and ReactiveKernelsPPLExamples declare every alternative producer with
`@recipe` and define each name above the statements that read it, the form
ReactiveKernels 0.2 will require. Both packages now require ReactiveKernels
0.1.674.

## 0.1.673

- In a plate branch that binding selects, a child kernel's work that depends
  only on bound data is now prepared once per binding whatever the child's
  other arguments are spelled as, as 0.1.556 describes. A child given a
  written number or a computed argument
  (`take ? offset(yi, a, 2.0) : a * yi` or `offset(yi, a, a * a + 1.0)`)
  computed that work in every selected row of every call; only a child whose
  arguments were all names was prepared. The arm still runs its own code
  unchanged, and a call in a lazy position (under `if`, `&&` or `||`) keeps
  its arguments there.

## 0.1.672

- Portable C++ inputs can contain nested numerical vectors, matrices and
  records, including ragged and empty arrays. Their C descriptors carry
  runtime extents; reconstruction borrows numerical buffers and creates
  call-owned handle arrays. Descriptor validation and output-record overlap
  checks recurse through the layout. Nested inputs can be constant beside
  active scalar/vector ports in ordinary static-Enzyme gradient entries;
  where their handles share call storage with owned arrays, as in a model's
  plates, static reverse needs libEnzyme `f9225657` or later. A row of a
  nested input returned as an array result is published as a borrowed input.
- Numerical `StepRange`, `StepRangeLen` and `LinRange` inputs use the same
  contiguous element-value descriptor as vector inputs. Bound Julia models
  keep their range-valued data; serialization supplies the C buffers.
- Generated R and JavaScript bindings pack recursive input descriptors. R
  uses lists for nested arrays; JavaScript uses arrays of elements and
  refreshes memory views after allocations that can grow Wasm memory.

## 0.1.671

- `prepare_ad`, `prepare_ad_pullback`, `prepare_ad_pushforward`,
  `prepare_ad_hvp` and `prepare_ad_third` take `progress = nothing`
  (`prepare_ad_accumulator` passes it on to `prepare_ad`). Given a Treebars
  node, the preparation shows its phases on it, each with its elapsed
  time: "build the program to differentiate", "check its type stability",
  and "prepare, compile and check the derivative". With native Enzyme, that last phase
  holds the derivative's compile, which takes minutes for a large program.
  A preparation that retries with plate-wise reverse sweeps shows the retry's
  phases under a "retry with plate-wise reverse sweeps" node. The default
  records nothing and changes no result. ReactiveKernels now depends on
  Treebars (0.1.14 or later, the release whose snapshot file stays current
  during a long native call).

## 0.1.670

- In a plate branch that binding selects, a computation whose inputs are all
  written numbers is now prepared once in every spelling, as 0.1.586
  describes. Two spellings were not covered:
  - a derivative rule written beside the arm's other work
    (`take ? a * yi + log_rule(2.0) : a * yi`) ran on every call;
  - a number the arm passes to an endpoint that computes with it
    (`take ? offset(yi, a, 2.0) : a * yi`) was used once per row of every
    call.
  Such a call is moved only when it is a scalar derivative rule or when Julia
  infers it foldable with a bits-type real result. A call that throws still
  throws when the arm runs, after the work written before it.

## 0.1.669

- `prepare_nonallocating`: a running sum or product along a literal axis
  (`cumsum`/`cumprod(A; dims)`) of a float matrix computes a dotted or
  gathered operand inside its own loop. `cumprod(1 .- h[W]; dims = 2)` is one
  loop that reads `h` through the index matrix `W`, with no buffer for `h[W]`
  or `1 .- h[W]`. A gather by one integer index array (`x[I]`, not a logical
  mask) that a dotted call reads is read through `I` by that call's loop
  instead of being copied first. Every index is still checked before anything
  is read, with the `BoundsError` of `x[I]`. Values are unchanged. A gradient
  adds the adjoints of gathered entries in another order, so it agrees with
  the unfused one to rounding.

## 0.1.668

- `cpp_source` no longer emits a `false;` or `true;` statement for a
  body-level early return written `c && return v` or `c || return v` that
  more of the body follows. GCC and Clang report such a statement under
  `-Wunused-value`, Clang even without `-Wall`. The short-circuit's own
  value is discarded there, so the side where the return does not run now
  continues as the missing arm of `if c; return v; end` does. This applies
  to `@traceable` methods, `TraceableSource` bodies and RK's own recorded
  helpers: a C++ export reaching the large-shape branch of the rising
  factorial behind `loggamma(a + m) - loggamma(a)`, such as a Poisson or
  negative binomial response, drew two such warnings. Where nothing
  follows, the short-circuit's value is still the result. `jax_source` and
  `js_source` output is unchanged.

## 0.1.667

- `jax_source`: the static prepared values `StaticInt`, `StaticStr` and
  `StaticArray` are defined once per Python process. The first emitted module
  to run their definitions keeps them in `sys.modules`, under a key derived
  from those definitions, and every later module takes them from there, also
  one run inside a function, as ReactiveKernelMethods runs each kernel's
  module. Results of separately emitted modules that hold equal prepared
  labels are then one pytree structure, so they meet in `jax.lax.cond`,
  `scan` and `while_loop` and share `jax.jit` traces. Before, each module
  defined the classes itself, and `cond` raised `TypeError: cond branch
  outputs must have the same pytree structure` (`left.StaticArray` against
  `right.StaticArray`). A module whose definitions differ, from a release that
  changes them, keeps classes of its own. Pickled prepared data name the
  module that defined the classes.

## 0.1.666

- Portable C++ hands a record's storage over field by field. A helper that
  returns a fresh array in a tuple, `(X, count)`, gives `X` to a caller that
  takes it by `copy(p[1])`, `p.rows`, destructuring, or a child kernel called
  with the whole tuple that reads only that field, as a resolved method's
  kernel calls its children. The PreWarmupHMC window update now keeps one
  copy, of its borrowed input, instead of two. A local read whole after
  element accesses, and an argument of a `@traceable` function that its
  recorded source translates, hand their storage over too. A field read
  twice or by two kernels, a record also read whole, and a read in a loop
  keep their copies (docs/src/cpp-workspace.md, "Storage within a call").
  That section moves there from docs/src/cpp-translations.md, which was at
  the guide word limit.

## 0.1.665

- `cpp_source` translates `SpecialFunctions.erfcx` of a `Float64`, `Float32`
  or integer operand, in both runtimes. Before, the call raised
  `CppEmissionError` ("call to `erfcx` ... has no C++ translation or captured
  source yet"), and so did every kernel that reaches it, among them the
  `logcdf` and `logccdf` of the `normal` and `lognormal` distribution kernels.
  The emitted source carries `Faddeeva_erfcx_re`, the Faddeeva Package
  function SpecialFunctions calls, from the unchanged copy vendored under
  `src/faddeeva/`, with its MIT license notice and three listed changes; its
  values agree with SpecialFunctions to rounding. Static Enzyme
  differentiates the emitted code, within about `1e-13` relative of
  `2x erfcx(x) - 2/sqrt(pi)`, also at `x = 0`.

## 0.1.664

- JavaScript export translates authored immutable constructors, fields and
  methods, including custom read-only matrices and extensions of Base methods.
  Records preserve shared array fields, constructor checks and lazy indexing;
  their bound numeric fields remain runtime data.
- Custom numeric and Boolean matrix outputs use the existing row-array format,
  materialized through their Julia `size` and `getindex` methods at the exported
  boundary. `OUTPUTS.storage_type` lets `js_run` decode these as dense matrices.
- Inlined control flow uses distinct labels within each JavaScript function,
  including when a property method is inlined inside an existing loop.

## 0.1.663

- The portable C++ record ABI copies an array result that reads an input only
  when an output buffer overlaps that input, so exchanging input buffers stays
  safe. Any other such result is published straight from the input, and one
  whose output buffer is the input it returns is left in place, unwritten.
  A state transition that passes a large unchanged input through to its
  output no longer allocates a snapshot of it on every call.

## 0.1.662

- The JavaScript bindings of `cpp_wasm_bindings` copy a typed array input
  in one step (`TypedArray.prototype.set`) when it can only hold values the
  input accepts: its own type (`Float64Array` for `Float64`, `BigInt64Array`
  for `Int64`, and so on), any typed array of numbers for `Float64` and
  `Float32`, or a narrower integer typed array for `Int32` and `UInt32`.
  Arrays, `Bool` inputs and other typed arrays are still checked element by
  element. Results and errors are unchanged; a large input, such as a record
  passed back to the entry that returned it, is copied at memory speed
  instead of one checked element at a time. Regenerate the bindings to use it.

## 0.1.661

- Deterministic `@scan` seeds follow their authored statement order, including
  interleaved carried arrays. A seed may read any already-filled seed by literal
  index, including another array's same or higher index. Reads before a seed's
  fill, including self references and cycles, fail with a targeted error.

## 0.1.660

- `jax_source` with `data`: a string, or an array of strings or other values
  that are not numbers (labels, level names), among the prepared data is
  host metadata. `prepare_data` returns it, at the top level or as a record's
  field at any depth, as a static `StaticStr` or read-only NumPy
  `StaticArray`, part of the prepared data's pytree structure rather than a
  leaf. The prepared data are then `jax.jit` arguments also when they hold
  such values: before, an object array there made `jax.jit` raise
  `Dtype object is not a valid JAX array type`, even where the functions
  never read it. Numeric leaves stay traced; new metadata trace again.

## 0.1.659

- C++ source export translates one-operand `*`, `+`, `&`, `|` and `xor` as
  Julia defines them: each returns its operand, and `+` of a `Bool` converts
  it to `Int64`. They were emitted as C++ prefix operators, so `*(n)`, `|(b)`,
  `xor(b)` and `(&)(n)` of an integer did not compile, `(&)(b)` of a `Bool`
  variable compiled to `true`, and `+(b)` of a `Bool` had C++ type `int`.
  The ordinary reverse derivative of `*(x)` is one. `+` and `*` of one
  complex number return it. A one-operand comparison or `/` is refused with
  an explanation instead of emitting invalid C++.

## 0.1.658

- JAX export keeps prepared-data provenance through kernel-body tuple
  destructuring: `(modes, offset) = basis` binds each name as `basis[1]` and
  `basis[2]` would, so a prepared integer array unpacked beside a changing
  control still bounds a range such as `1:prod(modes)`. Padded and static
  fields keep their extents and staticness the same way.

## 0.1.657

Planning a model whose likelihood reads many independent priors takes time
linear in the priors again. The planner selects every recipe that alone
produces a needed value and searches the rest in independent parts (0.1.599).
It counted a route the search never keeps as a second producer: a likelihood
term that can also be read back from its own pointwise record. The term then
counted as a choice, every prior it reads joined one search, and that search
tried every combination of the priors' equal routes: a `@brm` declaration
with twelve `Beta(2, 2)` priors visited more than 30 million search nodes.
The split now counts producers as the search keeps them, without dominated
ones and without one that needs the value it makes, so each prior is searched
alone (`test/test_planning_scaling.jl` "independent priors behind a term with
a read-back route"). Every plan keeps its cost. Priors that share a sampled
location or scale still share one search, which grows exponentially in their
number.

## 0.1.656

- `jax_source` translates a comprehension over several iterators,
  `[f(i, j) for i in a, j in b]`, as Julia's product of the iterators: an
  array with one axis per iterator, one `jax.vmap` per axis. It used to read
  the first iterator alone and fail with "`j` is not defined". Typed
  comprehensions and reductions over such a generator (`sum`, `prod`,
  `maximum`, `minimum`, `any`, `all`, with a filter or `init`) take the same
  form; a range ending at data masks its own axis in a reduction. A
  comprehension over several iterators whose range ends at data raises
  `JAXEmissionError` naming the construct.

## 0.1.655

- Non-allocating preparation gives a gather by an integer index array of any
  rank (`h[W]` for an index matrix `W`) a destination step that fills a
  buffer with the index array's shape. Before, such a gather left its whole
  statement, including a `cumsum`/`cumprod(…; dims)` around it, to one
  allocating call.
- `cumsum`/`cumprod` of a float matrix with a literal `dims` of 1 or 2 runs
  RK's own loop wherever its step computes, including when it seeds or
  reseeds its buffer. Native Enzyme reverse therefore no longer
  differentiates Base's type-unstable accumulate pass at run time. Values are
  Base's.
- A `sum`/`prod`/`minimum`/`maximum(…; dims)` step checks its buffer's shape
  without allocating. Base's `reduced_indices` boxed 80 B per call for
  `dims = 2`.

## 0.1.654

- C++ broadcasts read a transposed vector or matrix operand in place:
  `A .* v'`, `exp.(-2 .* (transpose(c) .+ lv))` and `A .+ transpose(B)`
  follow Julia's singleton expansion and `DimensionMismatch` for the
  transposed shape.
- C++ source export writes slices of owned vectors and matrices with `=`,
  `.=` and `.op=` (`P[:, t] = v`, `w[2:end] .= x`, `P[:, n] .*= 3`): indices
  are checked first, shapes and entry conversions raise Julia's errors, and a
  right-hand side sharing the destination's storage is read from a copy.
- C++ `maximum` and `minimum` accept a real `init`, folding from it with
  Julia's promoted result type; an empty collection gives `init`.
- A new guide, C++ broadcasts and slice writes (`docs/src/cpp-broadcasts.md`),
  holds the broadcasting section formerly in C++ arrays and the slice writes.
- Fixes `w .= x` into a whole vector when `x` is an array or a dotted call
  over one (`w .= v`, `w .= 2 .* v .+ 1`): 0.1.650 and 0.1.651 emitted C++
  that did not compile (an undeclared index `r`).

## 0.1.653

- An `input_check!` argument that only the check reads now stays in a native
  preparation. A plate whose cells stopped reading a bound operand (a range or
  record whose values they read as cached invariants) dropped the work only
  that operand needed, and with it a bound size the check named, so the
  prepared kernel ran without the check and accepted an input of the wrong
  length. Such a check now runs in the native kernel, as `input_check!`
  documents, and a cached bound preparation rebinds that size with the other
  constants.

## 0.1.652

- JavaScript export translates Julia's one-operand `*` of an `Int64` or
  `Float64` and one-operand `&`, `|` and `xor` of an `Int64` as the operand
  itself, as Julia defines them. They were refused before. `Bool` operands
  already followed Julia's methods: `+(::Bool)` and `-(::Bool)` are `Int64`.
- JAX export computes `+` and `-` of `Bool`s as Julia does, on `Int64`
  values: `true + true` is `2`, `true - false` is `1`, `-true` is `-1` and
  `+(true)` is `1`. Before, `+` of two bools was JAX's logical or, so
  `true + true` silently gave `1`, and `-` of a bool was a Python error.
  Scalars, `Vector{Bool}` arithmetic and broadcasts are covered.

## 0.1.651

- JavaScript export supports `Vector{T}(x)` for `Float64`, `Int64` and
  `Bool` elements, including numeric vector views and `Int64` ranges.
  The constructor converts elements into fresh storage using a runtime
  loop, including when source and destination types match. Numeric-to-Bool
  conversion accepts only zero and one and throws `InexactError` otherwise.
- JavaScript `first`/`last` reads supported vectors, including nested vectors
  and records, through the same checked indexing as `x[i]`.

## 0.1.650

- C++ broadcasts accept matrix operands alongside vectors and scalars. Each
  runtime axis follows Julia's singleton expansion and empty-axis semantics;
  incompatible axes fail before element evaluation. Fused operations retain
  column order, lazy branches, input ownership and atomic output publication.

## 0.1.649

- C++ source export supports scalar chained comparisons such as
  `lower <= value <= upper` in both runtimes. Shared operands are evaluated
  once, and later operands run only if the earlier comparisons succeed.
  The emitted control flow supports ordinary reverse differentiation.

## 0.1.648

- Lazy object endpoint calls preserve compatible explicit caller declarations,
  including an `Int64` input read by `Real` endpoints. The selected endpoint
  retains its own runtime checks, and typed caller locals still convert.

## 0.1.647

JAX export preserves prepared integer-array fields through records that also
contain changing arguments, including helper and nested kernel calls.
Data-only `sum` and `prod` results needed by ranges or sizes are computed by
`prepare_data`; arithmetic-only uses remain traced. Changing controls remain
ordinary differentiable inputs, and data-dependent iteration retains loops.

## 0.1.646

- The warning RK prints when it prepares a native Enzyme reverse gradient in
  a process with more than one thread, on an Enzyme that cannot report its
  repairs (0.1.642), now advises only moving Enzyme to the dogfood tip, which
  carries repair `concurrent_gc_safepoints`. It no longer suggests one-thread
  processes. It also says why a default Julia 1.12 or later process warns:
  that process starts an interactive thread and runs the main task there,
  and interactive threads count. When it warns is unchanged.

## 0.1.645

- JAX source batches independent copies from a dense matrix row or column
  into a fresh vector, including a temporary allocated inside an outer
  loop and consumed after the copy. Bounds checks and empty-loop behavior
  are preserved; unproven ownership keeps the sequential lowering.

## 0.1.644

Portable C++ plates, broadcasts and comprehensions can return nested arrays
and records containing arrays. Each cell retains its result's storage,
including interior views, and releases its other temporary arrays. Nested
kernel calls can pack multiple outputs. `stack` combines equally sized
vectors into matrix rows or columns, with runtime dimensions and extents.
Shared plate inputs can be matrices. Vector indexing and scalar indexed
writes accept trailing singleton axes, including `x[:, j]` when `j == 1`.
Portable `vec` of a dense matrix shares its column-major storage and write
permission, while `copy` remains independent.
Portable numerical-vector `cumsum` preserves Julia's pairwise floating-point
accumulation, integer widening and wrapping, and runtime `dims` behavior.

Nested array elements preserve aliases and are read-only when extracted.
Replacing an element containing arrays is refused until mutation escapes
can retain their storage; array-valued scan outputs remain unsupported.

**Breaking:** the exception runtime now refuses nested arrays because copying
its `std::vector` elements loses Julia's aliases. Use the portable runtime
for the supported nested results described above.

## 0.1.643

- JAX and both C++ runtimes translate `only(x)` of a numerical array through
  shared checked Julia source. Empty and multiple-element inputs keep Base's
  cardinality errors; an inactive call neither checks nor reads. Views and
  padded JAX rows use their logical lengths. Ordinary reverse AD follows the
  checked read; source is independent of data lengths.

## 0.1.642

Preparing a native Enzyme derivative that runs a reverse pass, in a process
with more than one thread, asks Enzyme for dogfood repair
`concurrent_gc_safepoints`. Threads in the interactive pool count. This covers
`prepare_ad` gradients, pullbacks and second-order operators, and the samplers
that prepare through it. Without the repair, such a gradient can use memory the
garbage collector freed while another thread allocates. On Julia 1.10 the
process crashes; on Julia 1.12 the gradient can be wrong with no error
(`reactivekernels-use` §7ao). Registered Enzyme still carries the defect: the
Enzyme-only reproducer of EnzymeAD/Enzyme.jl#4054 aborted with GC corruption
on 0.13.221 with Julia 1.10.12 and two threads, in 4 and 8 seconds.

Where Enzyme reports its dogfood repairs (dogfood from `a68104d`, which carries
this one since `72d5d25`), the check is silent. Registered Enzyme cannot report
its repairs: it gets one warning per process naming the repair, and the
gradient proceeds as before. The warning says to take gradients in a one-thread
process, or to move Enzyme to the dogfood tip. One-thread processes and
forward-mode operators are not checked. Values and gradients are unchanged.

## 0.1.641

- Endpoint calls sharing a caller port now reconcile overlapping argument
  types by their intersection. In particular, conditional Poisson/NB2
  log densities accept the shared `Real`/`Int` observation contract,
  including explicit integer inputs and plate cells. Disjoint endpoint
  argument types still fail at authoring; selected-call checks and lazy
  evaluation are preserved.

## 0.1.640

- `cpp_source` translates `LogExpFunctions.logistic`, `logit` and `logsubexp`
  for `Float32` and `Float64`, including mixed floating-point operands for
  `logsubexp`. Both C++ runtimes preserve the library's tail formulas,
  nonfinite values and domain errors. Ordinary static Enzyme reverse
  differentiates the emitted primal. Base `atanh` is translated with its
  domain checks as required by LogExpFunctions 1.x's `logit`.

## 0.1.639

- `ad_cost_profile` warns when its value or gradient pass ends with fewer
  running samples than `min_samples`, or fewer than 20 when no `min_samples`
  is given. The warning gives the count and the seconds sampled. A process
  that has compiled much code collects far fewer samples per second, because
  Julia's profiler stops the sampled thread while libunwind looks up each
  uncached frame in a list of every compiled object (JuliaLang/julia#65482). A
  long test run collected 52, then 1 gradient sample in a 0.5-second window.
  Such a profile was returned without comment, with parts that read as mostly
  zero.

## 0.1.638

Native `@kernel` and `@traceable` calls to AbstractFFTs' `fft`, `bfft`,
`ifft`, `rfft`, `brfft` and `irfft` select RK's existing Fourier derivative
graphs for dense Float32/Float64 vectors and their complex counterparts,
without an explicit dimensions argument. Generated Enzyme adapters run those
graphs' forward/reverse cuts; the native FFT backend computes the transforms.
Lengths stay runtime values. Other signatures keep AbstractFFTs dispatch.
No rules are attached to AbstractFFTs functions.

## 0.1.637

Portable C++ loops and generator sums can prove vector indices in bounds
over a runtime `Int64` unit range and omit repeated access comparisons.
Only stable vector bindings and known integer index operations enter the
proof. Overflow or an unproved range preserves the original checked path,
including lazy accesses, early exits and first-error ordering. A fixed
checked/unchecked specialization retains one emitted loop body independent
of data lengths. The ordinary static Enzyme derivative follows that body.

## 0.1.636

In a padded `jax_source` export, `prepare_data` decides the checks a plate's
cells run on prepared data alone, including the cells of `@rkppl` plate-body
locals: an index row a prepared row index selects, possibly gathered through
a prepared index vector or offset by a prepared number, checked against the
array it reads; the equal row lengths of array arithmetic; and a data row's
nonnegative `sqrt` operand. Valid data trace none of these `_rk_check`s, so the
compiled function carries no host callback for them.
`prepare_data` returns each verdict (`_rk_cell_verdict…`, a `StaticInt` 0 or 1)
or, for an index into an array whose length is known while tracing, the
largest index (`_rk_cell_index_bound…`, -1 when an index is below one).
Invalid data keep the check and still raise when the function runs, in
program order. Datasets with different verdicts or largest indices trace
separately.
Floating-point arithmetic keeps its runtime checks, since device fusion can
change the sign of a computed operand.

## 0.1.635

Portable C++ dense `Float64`/`Float32` matrix-vector products and their
transposed forms use an owned mathematical derivative graph. Generated
vector-result rule adapters select the active inputs' graph cuts and accept
matrix inputs and residuals. Immutable caller arrays retain their pointer
and dimensions for reverse; call-owned arrays, including offset views, are
snapshotted. Each rule releases its own temporary storage after publishing
its result and tape. Dimensions remain runtime inputs.

**Breaking:** these products now default to Eigen and require its headers
when compiling emitted C++. Define `RK_CPP_MATVEC_LOOP` to retain a build
without Eigen headers, or `RK_CPP_MATVEC_BLAS` to use native LP64 CBLAS with
an explicitly linked BLAS library. The maintainer exporter offers
`--matvec loop|eigen|blas`; its defaults are loops for plain C and Eigen for
WebAssembly. All three choices use the same generated mathematical reverse.
Native Julia multiplication continues to use its ordinary linear algebra.

## 0.1.634

JAX entries with prepared data keep positional integer and Boolean inputs
dynamic. Guards and branches on those inputs now trace under `jax.jit`,
including entries emitted together, while selected failing guards retain
their authored errors. Prepared shape values keep their existing handling;
changing a positional input does not require making it static.

## 0.1.633

On Julia 1.10, a native Enzyme gradient through `rk_ode_bdf_tol` or
`rk_ode_rk45_tol` whose RHS reads a constant that is not plain bits asks Enzyme
for dogfood repair `inference_recursion` before it computes anything. Such a
constant is, for example, an integer array in `args` (`(rates = rates, order =
[2, 1])`) or captured by a closure, a `Symbol` in a named tuple, or a closure
over only such values. Measured cold in a fresh process, registered Enzyme
0.13.221 raises `EnzymeRuntimeActivityError` for each of these through either
entry; an integer vector passed directly in `args` differentiated there, and
is checked as well. Where Enzyme reports its dogfood repairs (dogfood from
`a68104d`, which carries this one since `ae93676`), a missing repair throws
`Enzyme.DogfoodRepairMissing` naming it. Registered Enzyme cannot report its
repairs: it gets one warning per process naming the repair and the first
dogfood commit that carries it, and the gradient proceeds as before. Primal
calls, an RHS reading only plain-bits constants (an integer scalar, for
example), and Julia 1.11 and later are not checked. Values and gradients are
unchanged.

The 0.1.531 entry said `rk_ode_rk45_tol` differentiates an RHS reading an
integer array with either Enzyme. Measured cold, registered Enzyme 0.13.221
raises the same `EnzymeRuntimeActivityError` through it; that entry now says so.

## 0.1.632

On Julia 1.12 and later, an ordinary helper comprehension such as
`gather(z, indices) = [z[i] for i in indices]` is read as an element program
again (snag `rkppl-three-test-a6c9f114`), so the footprint of a cell,
partition or factor that calls it (`partition_footprint`,
`partition_footprint_kernel`) holds only its own rows' positions of `z`, as
on Julia 1.10. Julia 1.12 lowers a closure's captured-variable type as
`Core._typeof_captured_variable` rather than `Core.typeof`, which the helper
reader did not admit, so the call took the position-map path, which passes
`z` to the helper whole: values and the positions read at run time were
right, but the footprint was every position of `z`. Julia 1.10 is unchanged.

## 0.1.631

Independently emitted portable C++ entries now share identical private
helpers when their source strings are concatenated. Each helper has a local
name scope and a guarded, content-derived private name; a sub-kernel's
value-gradient primal and static Enzyme adapter form one definition unit,
as do a derivative rule's primal, reverse passes, tape and registrations.
Repeated model gradients across sampler entries therefore ask Enzyme to
differentiate one shared helper. Public entry names, headers and binding
layouts are unchanged, and each source remains independently compilable.
Registrations have internal linkage so separately compiled entries also link.
Different signatures, bodies, callees or AD activity retain distinct helpers;
runtime inputs and dimensions remain runtime values.

## 0.1.630

Type-stability warnings from the program's value and Julia-code audits fit
within 8 KiB per message. Long signatures, inferred types, finding lists and
call paths are explicitly summarized; the warning explains how to retrieve
the complete diagnostics through `type_stability = :error` and the caught
`TypeInstabilityError.messages`. Small diagnostics keep their full text.

Repeated preparation with fresh generated function types no longer repeats
the same Julia-code warning: its identity follows the failing source
statements and the source call path, rather than concrete call signatures.
Another source call path or finding still warns. Value warnings likewise
deduplicate by recipe and value scope rather than input types. Audit coverage
and defaults are unchanged, including dependency code at `:all`; strict
preparation still refuses every time with complete details.

## 0.1.629

A portable source that transforms (`rfft`, `irfft`, `fft`, `ifft`, `bfft`,
`brfft`) refers to no symbol of the C++ runtime. The pocketfft header it
carries calls its trapping fatal-error handler without constructing the
`std::runtime_error` a failure names, keeps a plan's factors in place instead
of in a `std::vector`, and allocates its plans with `malloc` and `free`. Before,
the source referred to `operator new` and `delete`, to `std::runtime_error`'s
constructor and to libstdc++'s `std::__throw_length_error`, which libc++ does
not export: a WebAssembly module had to link `libc++.a` and `libc++abi.a`, and
C written by the maintainer C exporter had to link libstdc++. Both now link
the C library (and libm) alone. The source's license notice lists the four
changes to pocketfft's header.

## 0.1.628

A `@traceable` method evaluated at run time into a module that a package
image defines is defined whatever `gensym` has counted to, and a `@kernel`
built at run time no longer draws a source operation's definition token that
a graph from a package image holds (snag `traceable-signat-1db73ef2`).
`gensym` counts from the start again in every process, while an image keeps
the names its own process drew. A `@traceable` that `Core.eval` or a source
file evaluated again writes into a precompiled module could draw the name of
the image's own signature constant and fail with `invalid redefinition of
constant <Module>.##traceable_signature#<n>`. A run-time kernel could draw
the token of an operation in an image's graph, and structural CSE then took
the two different computations for one: `merge` of such a kernel and an
image's kernel over the same input computed one value for both outputs.
Both names now carry the key of the process's value namespace, which sets
the images apart from each other and from run time as it does for `Value`
identities.

## 0.1.627

`jax_source` keeps an integer field of a prepared record static where a use
needs it while JAX traces, as it keeps a top-level prepared integer. A record
of the prepared data (an input `data` names, or a record `prepare_data`
computes from it) crosses to the functions with each integer field that sets
a size, a range, a loop bound or a branch as a `StaticInt` inside it, at any
depth, which `jax.jit` treats as static; a field read only in arithmetic stays
traced, so one jitted function serves every value of it. A field keeps that
classification wherever the record goes: into a `@traceable` helper, a nested
kernel call, or a record built from it. Before, every field of a record was
traced, and a size read from one inside a helper raised `JAXEmissionError`
("an array whose length depends on data has no JAX translation"), as
PreWarmupHMC's `carried` entry did, whose prior kernel reads the model's size
from its data record inside a `@traceable` helper (todo `0huewln`,
`test/test_jax_record_scalars.jl`). In a `float_type = Float32` module an
`Int` field is a `StaticInt` whatever its uses, as a top-level `Int` is, since
JAX without 64-bit mode would narrow it.

## 0.1.626

`cpp_source` translates AbstractFFTs' `rfft`, `irfft`, `brfft`, `fft`, `ifft`
and `bfft` as calls of derivative rules that the AbstractFFTs extension
authors once as graphs: each transform's tangent is the same transform and
its cotangent the adjoint transform. A C++ gradient through a transform now
runs the generated reverse instead of static Enzyme's reverse through
pocketfft's code (snag `cpp-fft-enzyme-c-7218cfd4`). On EpiNow2's Bluestein
Gaussian-process unit the gradient entry took 0.56 to 0.89 times as long and
the exported C shrank from 12.8 MB to 1.58 MB (1.09 MB to 167 kB with
`gzip -9`); values are unchanged (`benchmark/cpp_fft_enzyme/rules.md`).
Native Julia and `jax_source` keep their backends' own derivatives.

The C++ adapter of a `derivative_rule` takes a vector result of `Float64`,
`Float32`, `ComplexF64` or `ComplexF32` and complex vector inputs, which it
refused before. The result is computed by a registered stage function and
copied by a registered emit function into storage the caller allocates
(docs: manual derivative rules).

## 0.1.625

`cpp_source` translates Base operations helpers write in plain Julia, as
Julia computes them (snag `cpp-source-jax-s-3b9a0201`, from Hilbert-space GP
helpers): `maximum(f, x)`, `minimum(f, x)`, `all(f, x)`, `any(f, x)`,
`sum(f, x)` and `prod(f, x)` for a named function `f` or `!` of one (over no
entries, the error Julia throws, status 10 in the portable runtime, except
where Julia defines a value: `maximum` of `abs` or `abs2`, `sum` and `prod`
of `identity`, `abs` or `abs2`); `collect` and `repeat` of a vector or
range; `sum(A; dims)` and `prod(A; dims)` of a matrix over a literal
dimension; `Vector{T}(undef, n)` and `Matrix{T}(undef, m, n)`; `A .= x` and
`A .op= x` into an array a helper owns; `for j in a, i in b`, whose `break`
leaves the whole nest; `eps`, `floatmin`, `signbit`, `copysign`, `isequal`,
`abs2` of a real number, and `===` and `!==` of numbers (equal bits) or of
values of two types (`d === nothing` of a tuple `d`); types written
`T{P...}` (`d isa Tuple{Real,Real}`); interpolated exception messages, which
the exception runtime prints as Julia's `print` does (the portable runtime
returns the status only); and helpers that return `nothing`, whose call is a
statement wherever it is written (its value is the `nothing` 0.1.619 binds no
storage for). Before, each
raised `CppEmissionError` ("source construct `string` is not translated
yet", "call to `maximum` ... has no C++ translation", "source body returns
no numerical value"). `jax_source` translates `maximum`, `minimum` and
`prod` of `f` over an array, `all` and `any` of `isfinite`, `isnan`,
`isinf`, `signbit` and `!` of these, `signbit`, `isequal`, `eps`,
`copysign` of an integer, `for j in a, i in b`, and `A .= x` and `A .op= x`
into a local array of static shape or a fresh one
(`Matrix{T}(undef, m, n) .= x`). A global numerical constant a helper reads
stays a `cpp_source` refusal: numerical values remain runtime HAVE inputs.

## 0.1.624

`cpp_source` translates `loggamma`, `digamma`, `erf`, `erfc`, `gamma_inc` and
`log1mexp` of an integer operand, as Julia computes them: SpecialFunctions and
LogExpFunctions take any real operand and compute in `float(x)`, so
`loggamma(3)` is `loggamma(3.0)`. Each integer or `Bool` operand converts as
the `float` translation does (`static_cast<double>`). Before, an integer
operand raised `CppEmissionError` ("loggamma requires a floating point
operand"), also inside `rk_logbesselix(nu, x)` of an integer order, whose
series calls `loggamma(nu + 1)`: a periodic Hilbert-space GP basis's integer
harmonics `rk_logbesselix(h[j], 1 / rho^2)` translated only as `nu + 0.0`
(snag `cpp-source-porta-bb2478fd`). `Float32` operands of `digamma` and
`gamma_inc` stay refused, as before (`test/test_cpp_integer_operands.jl`,
`test/test_logbesselix.jl`).

## 0.1.623

`cpp_source` reads a field of a tuple that no local holds, such as a called
function's returned tuple read in place (`two(n)[1] * b`,
`doubled(two(n)[2])`, `named(n).ramp`), from a local holding that tuple, as
`t = two(n); t[1] * b` reads it. Before, an array field read this way was a
C++ reference into the call's temporary result, which C++ destroys at the end
of its statement: the portable entry compiled, then returned status 1 or 5
where native Julia returns the values.

## 0.1.622

A `cpp_source` or `cpp_entry` source that transforms (`rfft`, `irfft`, `fft`,
…) does no `long double` arithmetic. pocketfft divides the angle of its
twiddle factors in `long double`, although it computes the factors in `double`
for Float64 and Float32 transforms; on x86_64 that is the x87 80-bit format,
so the maintainer C exporter (`benchmark/cpp_export/export.py --cbe`) refused
every such source with `refusing to export optimized.ll: it uses long double
types`, naming pocketfft's `sincos_2pibyn` (snag `cpp-fft-cbe-long-312f9ae7`).
The inline header divides in `double`, and the exporter now writes the
source's `kernel.c`; that C does not compile yet, for a defect of llvm-cbe's
(todo `0aiokqj`). Where `long double` is `double` (Apple Silicon, MSVC) the
angle is the one pocketfft computes; on x86_64 Linux it differs from before in
its last bit for about a quarter of lengths, so a transform's result can
change by rounding. A WebAssembly module of such a source no longer needs
compiler-rt's builtins, which supplied the `long double` arithmetic there. The
third-party notice names this second change; `src/pocketfft/` still vendors
the header unchanged.

## 0.1.621

`jax_source` translates a local first assigned in the arms of a conditional and
read after it, as Julia defines it: an `if` opens no scope. When every arm that
completes assigns the local (an arm that throws need not), the branch returns
it beside the outer locals its arms assign; a branch decided while emitting
counts only the arm Julia takes. Before, the read raised `JAXEmissionError`
("`a` is not defined in module `Main`") where `cpp_source` accepted the same
helper (snag `jax-source-local-b84f3811`, from a Hilbert-space GP basis helper
that binds its centre and half-width in two arms). Reading a local that some
path leaves unassigned, where Julia raises `UndefVarError`, raises
`JAXEmissionError` naming that reason, also where a global of the same name
exists. Outside the local's scope, after a loop whose body it belongs to or in
the caller of a helper it belongs to, that name is still the global. A local an
arm assigns a padded row or assignment-slot vector is
refused by name, since its layout is built inside the arm
(`test/test_jax_branch_locals.jl`).

## 0.1.620

A `cpp_source` or `cpp_entry` source that transforms (`rfft`, `irfft`, `fft`,
…) no longer refers to `stderr`, `fprintf` or `abort`, which `R CMD check`'s
`checking compiled code` refuses in a package. The inlined pocketfft header's
fatal-error handler, which the portable runtime compiles
(`POCKETFFT_NO_EXCEPTIONS`), executes a trap instruction (`__builtin_trap`)
where pocketfft's own printed to `stderr` and called `abort()`. A failed
allocation inside pocketfft still ends the process, now without a message;
results are unchanged. Before, every such object referred to all three
symbols, with or without `-fno-exceptions`, on Linux, macOS and Windows (snag
`vendored-src-rk-19820afd`). The third-party notice says the header follows
with this one change; `src/pocketfft/` still vendors it unchanged.

## 0.1.619

`cpp_source` translates a recorded helper whose argument, keyword default or
local holds `nothing`, as `f(x; d = nothing)` or `g(x, nothing)`: the
`nothing` binds no C++ local, and `d isa Nothing`, `d === nothing`,
`d !== nothing`, `d == nothing` and `isnothing(d)` are decided while
translating, so each call emits only the arm it selects. Before, emission
succeeded and bound the formal as `auto rk_d = ;`, which the C++ compiler
rejected (snag `cpp-source-binds-ca8492fc`). Arithmetic on `nothing`, a tuple
holding it and any other read of its value now raise `CppEmissionError`
instead of emitting an empty operand.

## 0.1.618

`cpp_source` translates `axes`: `axes(x, d)` of a vector or matrix is the
range `1:size(x, d)`, its extent read at run time and a dimension below 1
`size`'s bounds error (status 3), and `axes(x)` is the tuple of those ranges.
A plate, scan or loop over `axes(v, 1)`, as a Hilbert-space GP's spectral
weights iterate their frequencies, emits C++ as `jax_source` already
translated it. Before, the call raised `CppEmissionError: call to axes ... has
no C++ translation or captured source yet`.

## 0.1.617

`cpp_source` computes numerically fragile compositions in the stable form
native preparation and `jax_source` compute, unless `simplify = false`:
`log(exp(u))` is emitted as `u`, `log(1 + exp(u))` as `log1pexp(u)`,
`log(exp(a) + exp(b))` as the tie-exact `logaddexp`, `exp(u)^2` as `exp(2u)`
and `log(sum(exp.(x)))` as a log-sum-exp loop. Before, it emitted the literal
arithmetic: `log(exp(u))` was -Inf below u = -745 and its static Enzyme
reverse NaN, where native Julia, JAX and JavaScript computed `u`.
ReactiveKernelMethods compiles this C++ into its wasm modules (snag
`cpp-source-skips-2a29579b`, `test/test_cpp_stable_rewrites.jl`). As in
`jax_source`, a recipe's rewrite reads the statements that compute its inputs,
and the arms of a lazy branch are rewritten; a recipe in a plate's cell reads
only that cell's statements. `jax_source` and `cpp_source` now share the
adapter that does this (`src/stable_recipes.jl`), and `jax_source`'s output is
unchanged. C++ also translates `convert(T, x)` of scalars, LogExpFunctions'
`loglogistic` and `log1mlogistic`, and the `where` parameters a recorded
source's method binds (`::Val{k}`), which the stable forms call.
`log1p(-logistic(u))` and `logit(logistic(u))` now emit; a `logistic(u)` the
program keeps still has no C++ translation.

Emitted C++ declares a local that nothing reads `[[maybe_unused]]`, so
`-Wall` does not report it under `-Wunused-variable`. A rewrite leaves such a
producer when it reads the producer's operand instead (`log(s)` of
`s = exp(u)` reads `u`; `s` is still computed). A call leaves such an argument
local when its translation reads only the argument's type, as `zero(x)` does
in `log1pexp`. An explicit `log1pexp` or `logaddexp` call drew this warning
before too.

## 0.1.616

`benchmark/cpp_export/export.py` writes artifacts that name no directory it
is given, so `vendor.py --verify-against` passes for a regeneration in a fresh
directory, or on another host with the same toolchain installation. Before, `translation-unit.ii` and the three
`.ll` files named the input's and the output's absolute paths (line markers,
`source_filename`, `ModuleID`), so their digests changed with the directory
and the verification reported `export.artifacts`; a header's `__FILE__`, as
in an `--isystem` directory, put its host path into `kernel.c` itself.
Preprocessing now runs in the input's directory and names the input by its
file name, and the later commands run in the output directory with its file
names. `--isystem` directories and the wasm32 `--sysroot` are reached through
a clang overlay, `include-overlay.json`, as `rk-isystem-1`, … and
`rk-sysroot`. `manifest.json` records each command's working directory
(`working_directories`) and the `--isystem` directories (`isystem`). An export
whose headers use no `__FILE__` keeps the same `kernel.c`. A provenance
recorded with an earlier `export.py` names that script's digest: vendor again
before verifying against it.

## 0.1.615

One recognizer for a row sum of gathered table rows,
`vec(sum(A .* table[k, :]; dims=2))`, `sum(table[k, :] .* A; dims=2)` or
`dropdims(…; dims=2)`: the plan rewrite that native programs already used
(0.1.608) now makes it one operation for `jax_source` and `cpp_source` too,
and each lowers that operation. `cpp_source` translates it as one loop over
the rows that reads each table row in place, with Julia's errors (an entry
outside the table is status 3, sizes that do not broadcast status 1), for
`Float32` and `Float64` matrices and a vector of integer positions, with the
portable runtime; before, every spelling raised `CppEmissionError`.
`jax_source` keeps its blocked translation for a prepared index whose groups
average at least 16 rows, now also when the product is on a line of its own
or the sum is `dropdims`, and no longer matches the source itself. Its
emitted text changes without changing the computation: the unused
`rows = table[k - 1, :]` line of a blocked sum is gone, an unblocked sum
gathers inside its one expression, and a source region whose rows only the
sum reads no longer returns them. Rows with a declared type
(`rows::Matrix{Float64} = table[k, :]`) now keep the literal gather in JAX,
since their conversion can change what the sum reads; before, they were read
in blocks without it. `js_source` is unchanged.

## 0.1.614

Emitted C++ no longer draws three warnings under `-Wall -pedantic`, the
flags CRAN checks an R package's `src/` with. An `if` or `while` statement on
a parenthesized condition, such as an `==` comparison, is written
`if (a == b)` rather than `if ((a == b))`, which Clang's
`-Wparentheses-equality` reads as a mistyped assignment. A source with a
Fourier transform reads the inline pocketfft header's `FORWARD` and `BACKWARD`
constants, which Clang's `-Wunused-const-variable` reported as unused. The
element of a `for` loop, generator or comprehension that the Julia code never
reads, as in `for _ in 1:n`, is declared `[[maybe_unused]]`; GCC and Clang
both reported it under `-Wunused-variable`. The emitted code computes what it
did before.

## 0.1.613

`rk_logbesselix(nu, x)` is `log(besselix(nu, x)) = log(I_nu(x)) - x`, the
logarithm of the exponentially scaled modified Bessel function of the first
kind, for an order `nu >= 0` and `x >= 0` (Stan's
`log_modified_bessel_first_kind(nu, x) - x`). It is computed in log space, so
it is finite, with a finite derivative in `x`, where `besselix(nu, x)`
underflows to 0: from order 71 at `x = 1/400` and order 59 at `x = 1/58^2`.
There `log(besselix(nu, x))` is `-Inf` and its derivative the NaN `0/0`, which
a periodic Hilbert-space GP weight `log(besselix(j, 1/rho^2))` passes to the
whole gradient at a long length scale (snag `hsgp-periodic-sq-692127c8`).
It is RK's own recorded arithmetic, the three regimes of `besselix`'s C++
translation in log space. Native Julia runs it and `jax_source` and
`cpp_source` translate it, so the backends compute the same value, and each
differentiates it in `x` by its own ordinary reverse pass; it has no derivative
rule. At the points above, (127, 1/400), (128, 0.3), (500, 50), (2000, 2700)
and (3, 1e-120), its value is within 3e-16 relative of a 512-bit series, and
its Enzyme derivative within 3e-16 of `nu/x + I_(nu+1)(x)/I_nu(x) - 1`. The
order has no derivative. At `x = 0` it is `0` for order 0 and `-Inf`
otherwise, at `x = Inf` it is `-Inf`, a NaN operand gives NaN, and a negative
or infinite order or a negative argument throws a `DomainError`, which
`cpp_source` reports as a math domain error. The method is defined when
SpecialFunctions is loaded.

`besselix`'s C++ translation shares these helpers. Its downward recurrence
(order below 25, argument above 30) now runs a loop of 25 steps, of which it
takes `ceil(25 - nu)`, where its trip count was a value, and its power series
adds the terms after the first before adding 1. Its values still agree with
SpecialFunctions to rounding.

## 0.1.612

`jax_source` translates a kernel whose loop is embedded in another kernel's
loop when the inner kernel calls a prepared child: a law's endpoint whose
lazy arm calls a sibling endpoint, or a child of two outputs, or holding a
plate, called under a lazy arm. The embedded operation is translated from its
generated body, which holds execution copies of the objects it embeds, and the
copy of a prepared kernel keeps no plan. Each copy is now replaced by the
object the operation's retained recipe source embeds, as `cpp_source` has done
since 0.1.468. Before, `jax_source` refused with `JAXEmissionError` ("a
prepared kernel of 0 inputs called with 2"). This is PreWarmupHMC's first-step
search over a chart's frame density, a resolved ReactiveKernelMethods method
whose model density is called under a lazy arm. One level deeper, such a body
spells a range with its callee qualified, `1:Base.length(x)`; that is now read
as a range too, where it was refused ("the loop range ... has no JAX
translation"). Where no recipe source reaches a copy (a source record a
derivative rule's primal cut calls without its operation), the refusal names
the kernel by its outputs, instead of as a prepared kernel of 0 inputs
(`test/test_jax_nested_source_ops.jl`).

## 0.1.611

`jax_source` translates anonymous functions (`i -> ...`, `(i,) -> ...`,
`(i::T) -> ...`, multi-argument, zero-argument, `function (args...) ... end`,
and desugared `do` blocks) passed to a `@kernel`, `@traceable`, source-provided
or plain helper — as well as inline or local-variable lambda broadcasts and
`map` — in both JAX device functions and host `prepare_data`.

- Captures of outer data, parameters and module globals are lifted as explicit
  helper parameters and remain runtime inputs; lambda parameters shadow outer
  names of the same spelling (`(a,) -> w[a]`), and body-local assignments
  (`t = ...`, `local a = ...`, conditionals) stay scoped to the lambda body.
- Helper deduplication keys on the lambda's parameter names/types, line-number-
  stripped body, defining module and capture representations, so two distinct
  lambdas with the same argument types emit separate helpers while structurally
  identical lambdas (including arrow vs `do`-block syntax) share one.
- Loops, plates and scans inside callees stay runtime `jax.lax.fori_loop` /
  `jax.vmap` / `jax.lax.scan` constructs rather than unrolling on data sizes.
- Unsupported lambda constructs (destructuring parameters, default/keyword/
  vararg parameters, `return` inside a lambda, rebinding or mutating outer
  locals, argument type mismatch, or returning/storing a lambda in an array,
  conditional, loop carry or function output) raise `JAXEmissionError` naming
  the construct without leaking `<lambda>` into emitted Python.
  (`test/test_jax_lambdas.jl`, `test/test_jax_host_constructs.jl`,
  `packages/ReactiveKernelsPPL/test/test_lambda_arguments.jl`.)

## 0.1.610

A `@kernel` object, such as the distribution law `lognormal` or `normal`,
called with values outside a kernel body is a value: `lognormal(1.0, 0.5)`, or
`gamma(; shape = 2.5, scale = 1.5)` for a named binding, returns the object's
`KernelObjectValue` of the parameters it was called with.
A function takes it as any value. The value holds its parameters alone, so it
is a plain record (`isbits` for numbers), and the object is its type:
`d.location` reads a parameter, `d.object` is the object `@kernel` defined,
and `KernelObjectValue{typeof(lognormal)}` selects a method. `d.cdf(x)` runs the
endpoint at the value's parameters: the endpoint's planned recipes, compiled
for the value's type as a `@traceable` method compiles `lognormal(a,
b).cdf(x)`, so the call is concretely typed, looks up no kernel at run time and
differentiates as ordinary code. Each `@kernel` object, method-bearing or a
specialization (`@kernel normal = location_scale(standard_normal)`), defines
that compiled call and its type's object where it is defined; a
specialization's values bind its parameters, not its bound kernel ports. Two
`@kernel` objects of one type that differ are refused where the second is
defined. A value of an object bound without `@kernel` refuses a native
endpoint call. A kernel recipe may construct a value and pass it to a
`@traceable` method or a method whose source a provider supplies:
`jax_source` and `cpp_source` translate the value as the
record of its parameters, read its parameters as fields, and translate an
endpoint call as a call of that endpoint's kernel. Before, such a call raised
`ArgumentError: kernel object :lognormal has 0 unbound kernel port(s), but
received 2`. Calling an object with kernels still binds its kernel-valued
ports, and `object(; have, want)` is still its graph view; a call mixing
kernels and values is refused. Julia compiles that call when the call is
first made, where it forbids reading compiled code, so the kernels it prepares
are checked at the `:values` level of `type_stability_level`; the `:rk` and
`:all` levels cannot apply there.

`cpp_source` gives a message a C++ type, so a conditional can select an
exception's message (`throw(DomainError(x, c ? "a" : "b"))`): `rk_cpp::message`
in the portable runtime and `std::string` with exceptions. Before, emission
raised `CppEmissionError: no C++ representation of String yet`.
## 0.1.609

`cpp_source` and `jax_source` translate AbstractFFTs' one-dimensional
transforms of a vector, with the new `ReactiveKernelsAbstractFFTsExt`:
`rfft(x)`, `irfft(X, d)`, `brfft(X, d)`, `fft(z)`, `ifft(z)` and `bfft(z)` of
Float64 or Float32 (complex for the inverses). C++ computes them in both
runtimes with pocketfft (BSD-3-Clause), whose header-only C++ branch
`src/pocketfft/` vendors unchanged at `2b80f5e8`. A source that transforms
carries the header inline after its license notice, so it compiles with no
include path; a source without a transform is unchanged. A WebAssembly module
of one links wasi-sdk's `libc++.a`, `libc++abi.a` and compiler-rt builtins. Every length costs
O(n log n), primes included, so a convolution written as
`irfft(rfft(a) .* rfft(b), N)` no longer needs the O(n^2) direct sum in C++.
JAX calls `jnp.fft`. The checks are native Julia's with FFTA: an empty
vector, or `d < 1`, is status 1 (DimensionMismatch), and an `X` whose length
is not `d >> 1 + 1` is status 10 (AssertionError).

`ComplexF64` and `ComplexF32` values are `std::complex` in C++, as scalars and
vector elements in both runtimes: `+`, `-`, `*`, division by a real number,
`==`, `!=`, `real`, `imag`, `conj`, `abs2`, `abs`, `Complex(re, im)`,
`complex`, conversions, `zero` and `one` follow Julia's formulas. Division by
a complex number and complex elementary functions raise `CppEmissionError`.
`jax_source` translates `real`, `imag`, `conj`, `abs2` and `Complex(re, im)`
of complex arrays; `abs2` of a complex number was `jnp.square` before.

A C++ gradient through a transform waits on static Enzyme, which stops in
pocketfft today (`benchmark/cpp_fft_enzyme/`). Guide:
`docs/src/cpp-fourier.md`; tests: `test/test_cpp_fft.jl`.

## 0.1.608

A native program reads rows of a table at an index in place when it multiplies
them by a matrix and sums each row: `vec(sum(A .* table[k, :]; dims=2))`, also
`sum(table[k, :] .* A; dims=2)`, `dropdims(…; dims=2)` or the product on a line
of its own, when nothing else reads the gathered rows or their product.
`prepare`, `prepare_nonallocating` and the kernels they call compute it as one
loop over the rows with the same values, bit for bit, and a non-allocating
program fills it into a buffer it reuses. Ordinary reverse mode differentiates
that loop, adding each row's cotangent into the table row it read. Before, the
program copied the gathered rows and their product on every call, and reverse
mode kept both: BayesianRegressionModels' grouped HSGP term (`hsgp(t; by = g)`)
is this shape. On 5,000 rows of 40 columns in 40 groups, Enzyme Reverse
through a non-allocating kernel went from 3.3 ms and 3.2 MB per gradient to
0.12 ms and 32 bytes, and its value from 0.27 ms and 1.6 MB to 0.07 ms and
16 bytes (snag `native-gradient-d1cad062`,
`test/test_nonallocating_gathered_row_sums.jl`).
The position residual's loop (`prepare_batched`) is the same, now row by row.
A value a plate cell reads at its own rows, other element or index types,
offset axes, a one-row matrix and mismatched sizes keep the literal operations;
source emitters (`jax_source`, `cpp_source`, `js_source`) are unchanged.

## 0.1.607

A non-allocating program types a lazy branch's value by Julia's inference of
the whole branch, narrowed by what its arms compute, instead of joining its two
arms. When the argument types decide the condition
(`typeof(past) <: AbstractMatrix ? f(past) : g(past)`), the arm they rule out
need not type for those arguments: its `Any` no longer widens the branch's
value, so the values read from it stay concretely typed and a plate over them
keeps a typed lane slot. Before, such a program warned that
`ReactiveKernels._lane_acquire` is not type stable, and
`type_stability = :error` refused it, although the kernel itself was type
stable. BayesianRegressionModels' multi-patch renewal models hit this through
the `renewal` operator, whose entry branches on the type of `past`
(`test/test_branch_regions_nonallocating.jl`).

## 0.1.606

`jax_source` with prepared data computes the data-only recipes of an
`ad_value_and_gradient_kernel` call's sub-kernel in `prepare_data`, as it
computes the program's own. A call `g(x, d)` whose constant argument `d` is
data runs the sub-kernel's recipes that read `d` alone (a range a data record
sizes, `r = 1:prod(d.modes)`) once per dataset; `jax.value_and_grad`
differentiates the rest of the sub-kernel, which reads their values as
constants. Before, the call translated its whole sub-kernel inside
`jax.value_and_grad`, where such a range raised `JAXEmissionError` ("a range
whose length depends on data has no JAX translation"). A call in a plate's
cell, a scan step, a branch arm or authored source is still translated whole.

A loop over a range value (`for i in r` where `r = 1:n`, or a range
`prepare_data` computed) runs over the range's elements, as a generator over
it does: one `jax.lax.fori_loop` over its positions, to its stored length.
Before, it raised `JAXEmissionError` ("the loop binding `i = r` iterates a
`UnitRange{Int64}`"). (`test/test_jax_collection_loops.jl`,
`test/test_value_and_gradient.jl`; snag `jax-source-data-fec7a3b9`.)

## 0.1.605

`cpp_source` translates calls with keyword arguments, `f(x; k = v)`: it binds
the keyword formals of the method the positional argument types select, as
Julia's keyword sorter does. A passed keyword is an argument of the translated
body; an omitted one runs its default in the method's scope, left to right;
a missing required keyword, an unknown keyword or a value of another declared
type raises `CppEmissionError`. This covers `@traceable` keyword methods, as
`jax_source` already did, including a call that omits an optional positional
argument. Before, any keyword call raised `CppEmissionError` ("source construct
`parameters` is not translated yet"). Splatted keyword arguments are not
translated.

`TraceableSource` takes the method's keyword formals as `keywords`, written as
after the `;` (`k`, `k::T`, `k = default`), so a source provider can hand over
a method with keyword formals: `jax_source` and `cpp_source` ask the providers
for a keyword call with its positional argument types and bind the declared
formals. A provided source without keyword formals still serves calls without
keywords; for a keyword call `jax_source` keeps translating it from lowered
code and `cpp_source` refuses it. Existing providers are unchanged.

## 0.1.604

`jax_source` translates a broadcast over numbers alone as the scalar call
Julia computes: `f.(a, b)` of numbers materializes as `f(a, b)`. A static
integer, such as a prepared integer that sizes an array, then stays static
through elementwise arithmetic as it does through the undotted spelling, so
`n .- 1`, `n .+ 1` or `(n .+ 1) .* 2` can size an array a loop fills. Before,
the dotted spelling made the result a traced value, and the allocation it
sized raised `JAXEmissionError` ("an array whose length depends on data").
BayesianRegressionModels' formulas write their arithmetic elementwise, so a
truncation point `D = delay_max + 1` reaches ReactiveKernels as
`delay_max .+ 1` (`test/test_jax_static_broadcast.jl`).

## 0.1.603

`cpp_source` decides a type test of types known while translating, as Julia's
compiler and `jax_source` do: `typeof(x) <: T`, `T >: S`, `x isa T`, `S === T`
of two types, and `!`, `&&` or `||` around such a test. A conditional whose
condition is one translates only the arm Julia runs, so
`typeof(x) <: Number ? 2.0 * x : sum(x)` emits for a scalar or a vector `x`;
the taken arm's locals are defined after it. Before, the `<:` raised
`CppEmissionError` ("source construct `<:` is not translated yet"). A local
holding a test's result stays a runtime `Bool`.

`cpp_source` translates `vcat(a, b, …)` and `[a; b]` of numerical scalars and
vectors (unit ranges included), the call a kernel body's `vcat` makes
(`_native_vcat`): a fresh vector of the summed length with each operand's
elements in order, converted to the promoted element type as Julia's `vcat`
converts them, a failing conversion being status 7. Before, the call raised
`CppEmissionError` ("has no C++ translation or captured source yet"). `vcat`
of matrices still raises it.

## 0.1.602

Planning compiles nothing again for a recipe's number of ports. The 0.1.599
planner collected a recipe's inputs and outputs with `foreach`, which compiles
once for every length of the tuple it walks, so preparing a kernel with many
bound ports compiled planner code for their count
(`test/test_wide_prepared_call.jl` "preparation compiles once for every port
count"). The planner walks them in loops, as the rest of it does.

## 0.1.601

`cpp_source` asks the source providers registered with
`register_source_provider!` for a call that has no C++ translation of its own
and no `@traceable` source, as `jax_source` does, and translates the
`TraceableSource` a provider returns as it translates an `@traceable` body. A
package that generates a method, or whose core does not load
ReactiveKernels, can so have its helpers emitted to C++ as it already could
to JAX. Before, such a call raised `CppEmissionError` ("has no C++
translation or captured source yet"). A recorded `@traceable` source still
comes first, and a provider's error, or an answer that is neither `nothing`
nor a `TraceableSource`, propagates out of `cpp_source` as it does out of
`jax_source`.

## 0.1.600

A gradient entry's workspace can hold Enzyme's pool for the derivative's own
memory. Under the new `RK_CPP_ENZYME_POOL` macro, which
`benchmark/cpp_export/export.py` defines for
`--enzyme-option=-enzyme-pool-allocations=caller` (libEnzyme `58f5a678` or
later), `name_gradient_ws` passes Enzyme `enzyme_pool, pool`. The workspace
makes the pool at its first gradient call, and `name_workspace_free` or a
clear destroys it; a call without a workspace passes none, and Enzyme uses
`malloc`. The exported C then needs only the C allocator, memory functions
and thread-local storage, not glibc's `malloc_usable_size` and
`__cxa_thread_atexit_impl` as the per-thread pool of the bare
`-enzyme-pool-allocations` does, so it builds with gcc and clang outside
Linux too. Without the macro the emitted source is the same call as before,
and gradients are bit-identical with either pool or none. A source without a
gradient entry needs no Enzyme symbol to link. Test: `test/test_cpp_workspace.jl`.

## 0.1.599

Planning one want over many guarded calls takes time linear in the calls
again. Since 0.1.586 a distribution's density takes more than one route, its
helpers called through typed formals. Such a guarded call checks its arguments
through a private boundary between the child's result and the caller's value.
`cpp_entry` of a gradient kernel over nine scalar priors then spent 220 s in
`plan`, and a kernel summing twelve `normal(...).logpdf` calls took 4 s where
0.1.585 took 0.02 s. Three changes, each keeping every plan's cost:

- The two identities around a call's boundary gain no automatic inverse edge.
  The reverses only closed cycles of cost 0 through the boundary, which the
  planner's greedy first selection failed on and its cost bound cannot cut. No
  plan could use them, because the check reads the call's arguments: planning
  a value inside a guarded call from the call's value was refused as cyclic
  and is now refused because nothing produces it.
- A needed value that one reachable recipe alone produces is produced by that
  recipe in every selection. `plan` selects such recipes first and searches
  what they need in independent parts, so one sum over many priors no longer
  tries every combination of their routes. When a part has no selection, or
  the parts' selections cannot run in one order, `plan` searches the whole
  query as before. Where selections tie in cost and length, a part may pick
  another of them than the whole search did.
- Selecting a plan's checks indexes the selection once instead of scanning it
  for every check, which was quadratic in the guarded calls.

The reporter's gradient kernel now plans in 0.5 s and emits the same C++
source. Tests: `test/test_inverse_edges.jl`, `test/test_planning_scaling.jl`.

## 0.1.598

`cpp_r_bindings` defines only the runtime functions its bindings call, each
under a guard of its own, so GCC and Clang compile the source without a
warning under `-Wall -pedantic`, the flags CRAN checks a package's C with.
It used to define the whole runtime, and each function a source did not call
drew `-Wunused-function` ("defined but not used"), which `R CMD check`
reports as a significant warning. Binding sources that share a translation
unit still find every function one of them calls.

`benchmark/cpp_export/llvm-cbe-warnings.patch` makes the C that `export.py`
writes compile without a warning under the same flags. On the EpiNow2
export GCC had warned 1,274 times, 262 of them "set but not used", and Clang
418,327 times, 414,597 of them "is used uninitialized"; both now give none,
with bit-identical values and machine code within 1% of its size.
`check_cbe_compat.sh` checks it with `cbe_warnings.ll`. Re-export with an
`llvm-cbe` that carries the patch to get such C.

## 0.1.597

A `PlanningError`'s missing frontier names the inputs a cut really lacks. A
spliced `@kernel` call's argument port (`weekly.day_of_week` for
`weekly = day_of_week_effect(…, day_of_week)`) is an alias of the caller's
argument, so it is available whenever that argument is in HAVE. The
diagnostic tested the port's own identity against HAVE, not its value's, and
listed every such port as `has no producer and is not in HAVE`, even with its
data given and bound; recipes reading it were reported unavailable as well.
The frontier is now computed over values as planning selects them, so its
`has no producer` lines are the inputs to add, such as `unconstrained` behind
a parameter a call's argument reads. Planning itself is unchanged.
Test: `test/test_planning_frontier.jl`.

## 0.1.596

`cpp_r_bindings` reads a named input list in one pass. Each binding now finds
the entry's inputs, and the fields of a nested tuple or named tuple, by binary
search in a sorted table of their names, once per name in the list. Bindings
from earlier versions scanned the list's names once per port. That cost grew
with the square of the input count: 40–45 µs per call for EpiNow2's 95-input
density, more than its gradient, against 3.5–8.3 µs now. The unnamed form in
the entry's order takes 2.5–6.7 µs. Results are unchanged. A list that lacks an
input is now refused before any input is converted, with the same message.
The runtime's `rk_r_inputs` replaces `rk_r_input`, `rk_r_member` and
`rk_r_list`. Regenerate the bindings to get it. Test: `test/test_cpp_bindings.jl`.

## 0.1.595

A portable C++ record entry's output record, and the value pointer of every
gradient entry's Enzyme helper, are now declared `__restrict`: the two output
pointers the differentiated code stores through. This states what Enzyme
cannot prove from the code, that storing the result overwrites no constant
input, so static Enzyme need not keep a copy of a constant matrix the program
read before. Clang optimizes the forward code on it too. The statement holds
for every caller. The gradient entry passes its helper a local of its own and
copies the value out on success, so the caller's value pointer may point
anywhere, as before. The record entry passes the caller's output record, so
it now refuses an input array that overlaps that record with status 1,
leaving the record unchanged; an output buffer that overlaps it was already
refused. ABI, values and gradients are otherwise unchanged.

With libEnzyme `8d0630fb`, an `ad_value_and_gradient_kernel` sub-kernel's
derivative in `test/test_value_and_gradient.jl` now allocates nothing of
Enzyme's own: four such derivatives called `malloc` 8 times before and none
after. EpiNow2's exported gradient gives the same values and gradients bit for
bit. Its copy of the GP basis remains until Enzyme's in-function rule also
covers arrays from the caller's workspace.

## 0.1.594

- `benchmark/cpp_export/vendor.py` no longer ships host paths. The manifest it
  vendors into `inst/<name>/` and the tool versions in `provenance.json`
  carried the export's absolute paths: its input, plugin and tool binaries,
  its include directories and its output, and clang's `InstalledDir`. Each
  path below a named root is now written `${NAME}/rest`. The roots are:
  - the export directory, `${export}`;
  - the directories of the manifest's input and plugin, `${input_dir}` and
    `${enzyme_plugin_dir}`;
  - each tool's directory as the commands name it, such as `${clang_dir}`,
    and its resolved binary's, such as `${clang_binary_dir}`;
  - one for each new `--root NAME=PATH`.

  Any other absolute path is refused, with the paths listed. `export.py`
  records each tool's `program` beside its `path` for this purpose. The vendored manifest is JSON written by `vendor.py`,
  not the export's bytes; the provenance still records that manifest's digest.
  With `--verify-against`, relocated tools still pass, since their versions
  are compared in this form.
- **Breaking:** an export run with `export.py --isystem DIR` needs
  `--root NAME=DIR` (or a parent of `DIR`) to vendor, for example
  `--root BH=<BH's installed directory>` for Boost headers. A provenance
  written by an earlier `vendor.py` records the raw tool versions, so verifying
  a regeneration against it reports `export.versions`: vendor again.

## 0.1.593

A nested plate cell whose value is a tuple or named tuple holding a number
beside an array, such as a scan's carried value with a vector of densities,
is now copied field by field with concrete types. Before, the copy went
through `deepcopy`, and the prepared program dispatched at run time on every
evaluation, with a type-stability warning naming `_replicated_snapshot` and
`runtime_generic_augfwd` calls in native Enzyme's reverse pass.

`jax_source` lets an integration translate a model call that takes an
anonymous function itself (`ReactiveKernels._jax_lambda_call`), for example
by translating the function's body in line on its translated arguments
(`ReactiveKernels._jax_inline_lambda`). Without such a translation, an
anonymous function in model code remains an emission error.
## 0.1.592

On Julia 1.12 and later, `cpp_source` translates a kernel's `for` loop again,
authored in the kernel or in a kernel it embeds. From 1.12 on, macro hygiene
returns the iteration of every `for` loop as a block, a single iteration
included (`for begin i = 1:n end`), where 1.10 and 1.11 return the assignment
`i = 1:n`. The C++ emitter translates a loop of one iteration and refused every
such loop with `unsupported loop iterator`. `compile` now gives each loop of one
iteration in a compiled program its assignment, so the C++ and JAX emitters and
the analyses that read a compiled body see the same loop on every Julia
version. A loop over several iterations (`for i in a, j in b`) keeps its block.
Test: `test/test_loop_iterations.jl`, which builds the block form by hand so it
runs on every Julia version.

## 0.1.591

The portable runtime that `cpp_source(...; runtime = :portable)` and
`cpp_entry` emit now includes `<algorithm>`, so emitted code calling
`std::max` compiles against libc++, LLVM's C++ standard library (macOS's, and
the one in wasi-sdk's wasm32 sysroot). ReactiveKernelsPPL's simplex transform
(`w ~ Dirichlet(alpha)`) calls it. GCC's libstdc++ also declares `std::max`
through `<cmath>`, so only builds against libstdc++ compiled such a source;
against libc++ it failed with "no member named 'max' in namespace 'std'".

## 0.1.590

`jax_source` translates Julia's integer shifts `x << n`, `x >> n` and
`x >>> n` of 8- to 64-bit signed and unsigned integers, scalar or broadcast
(`x .<< n`), with Julia's semantics as `cpp_source` gives them: a count at or
beyond the width of `x` shifts every bit out (`<<` and `>>>` give 0, `>>`
the sign), a negative count shifts the other way, and `>>>` shifts in zeros
whatever the sign. When both operands are known while tracing (a literal, a
size), the result is a Python integer, so it can size an array, as
`zeros((1 << depth) - 1)` of `depth = length(x)` does. Such a shift used to
fail with `JAXEmissionError: the function unwrap_unionall has loops or
branches`, from lowering Base's method.

## 0.1.589

`compose`, `merge` and nested kernel calls keep two builds of one `@kernel`
definition apart when they captured other values. A kernel built inside a
function, such as `lit(v) = @kernel begin value = v end`, is one definition
however often the function runs; composing `lit(2)` and `lit(3)` into one
caller used to share one computation between them, so both read 2, natively
and in `jax_source`, with no error. Builds over equal numbers, and one built
kernel read twice, still share one computation. A captured array or other
mutable value is compared by identity: two equal arrays stay two values.

## 0.1.588

- `cpp_source` translates the optional grouped sum (`_grouped_sum`), the
  second producer a port with a direct formula may have, as the sum of its
  rows plus its offset. Without bound data the planner may choose it for an
  entry: the fused Binomial form does once its C++ entry takes the binomial
  coefficient as an input (ReactiveKernelsPPL 0.1.385). It was refused with a
  `CppEmissionError` before.

## 0.1.587

A kernel that calls a callable object by its bare name, such as
`vg = g(q, data)` with `const g = ad_value_and_gradient_kernel(...)`, a
prepared kernel or a functor, now also works where another kernel calls it in
a lazy arm, a loop or a closure, as ReactiveKernelMethods' methods call model
kernels. The inlined arm calls the object itself. Before, it looked the name
up in the module that defines the object's type, and the caller was refused
with `endpoint :… cannot be evaluated in place under a branch arm, loop,
generator or closure (… :g is neither an endpoint port nor a Base/Core
global)`. The workaround was to splice the object, `$g(q, data)`.

A kernel spliced into a body, `$child(x)`, now lowers as the named call
`child(x)` does: a straight-line recipe splices the child's recipes, a lazy
arm, loop or closure inlines them, and a `@traceable` method prepares a child
with several outputs once, when it is defined. Before, the spliced call
prepared the child at its first call, and native Enzyme reverse over a kernel
reaching that call failed with `IllegalTypeAnalysisException` in
`parse_toplevel(::Base.TOML.Parser)`.

## 0.1.586

- A plate's checked loop calls a lazy branch whose arm holds a rebuilt branch
  on concrete types. With bound observations, preparation rebuilds a branch
  around the parts it computes from them and makes an arm it cuts there a
  function of its own; a branch inside that arm which was rebuilt in turn (a
  count law's density in the arm of a hurdle cell) was called there as one
  object, which entered the generated branch call a second time beneath the
  first. Julia's inference widens that recursion, so the cell's value was `Any`
  in the checked loop and each cell boxed it. The arm's function now holds the
  body of that call: the same condition, the same one arm, the same fallback
  for a condition that is no `Bool`.
- A plan leaves out a call's argument check where it proves the arguments:
  each is declared with a subtype of the formal's type, or a selected check of
  a call whose body holds this call asserts it. A typed local of an endpoint
  (`z::Float64 = standardized(x)` in a law's `logpdf`) is declared under the
  name the endpoint's body gives it (`logpdf__z`), as a typed local of any
  kernel is, so a call that takes it is proven too. An endpoint's call of a
  typed kernel with an owner value or such a local is guarded where the
  endpoint's own graph is built, where neither carries a declaration; its
  check ran in every cell of a plate over the object and kept the plate's
  checked loop, and a plan that proves the arguments now drops it. Like a
  caller's typed assignment of a call's result, such a local keeps its
  conversion from that result: a plan lists it as one recipe (`logpdf__z`),
  and the program shows the conversion. A check whose argument is not proven,
  such as a `Matrix{Float32}` that reaches a `Matrix{Float64}` formal through
  a middle kernel, still runs.

- When several requested outputs share only supplied inputs, the planner
  searches their independent recipe graphs separately. Preparing a density
  catalogue with a choice of Normal formulas at each independent site no
  longer explores combinations across sites. Recipes with shared computed
  inputs or multiple requested outputs are still costed together.

- A plate reduced by an additive fold is evaluated through the summed-plate
  passes in more spellings than `sum(p)`: `sum(p; init = 0.0)`,
  `sum(identity, p)`, `reduce(+, p)`, `mean(p)`, `dot(w, p)` with a dense
  array of `Float32` or `Float64` weights, `logsumexp(p)`, a sum over a
  matrix of cells and a sum of nested row sums. The cells are not
  materialized. With bound operands identical cells are grouped and counted,
  and `mean` divides by the original number of cells. Two selected totals of
  one plate are computed in one traversal. A streamed `logsumexp` carries the
  maximum and the remaining exponential mass, so tied cells keep their weights
  in the derivative, and a cell of zero mass leaves both unchanged.
  `foldl`, `reduce` with another operator, `sum(abs2, p)`, `prod`, `maximum`,
  a seed of another type than the cells (`init = 0` over `Float64` cells),
  `dot` with integer, complex or non-dense weights and a requested pointwise
  output keep the authored reduction over the materialized cells.
- The summed-plate factor pass decides a guard on shared values once per call
  wherever the cell writes it: inside an expression as before, as a statement
  of its own (`scale = s == 0 && x == mu ? 1.0 : s`) and as an eager `ifelse`
  with one shared operand. A shared
  condition is assumed only where every cell evaluates it. One written in a
  branch arm or behind another short-circuit operand was evaluated once
  before the loop: `xi > mu && (sqrt(s) > 1 && xi < 3)` raised `DomainError`
  for a negative `s` when no cell exceeded `mu`.
- A summed plate whose cells carry a written coefficient other than a sign
  (`-0.5 * ((y - mu) / s)^2 - log(s)` with a scalar `mu`) again takes what its
  cells share out of the sum: the scale's logarithm, the normalizing constant
  and a decided guard. Each cell's term keeps the coefficient, so the sum of
  unweighted squares, which can overflow where the weighted sum is finite, is
  never formed. Since 0.1.493 such a plate kept its whole loop for that
  reason, the shared terms included. A guard written as a statement of the
  cell is read again where the cell's lowering writes its literal arm in
  place of a call.
- `prepare_ad` holds an input constant unless the active inputs determine it:
  a parameter of a law can be differentiated with the observations held
  constant, and one natural parameter beside the other (a Beta law's `a`
  beside `b`, a Gamma law's shape beside its rate). Before, an input that
  was merely reachable from an active one through the law's recipes was
  refused (`inactive HAVE port … is transitively downstream of active
  port …`). A parameter beside its own logarithm is still refused, because
  either determines the other.
- A function can declare the part of its work that only some of its arguments
  decide, through a method of the internal `ReactiveKernels._rk_shared_part`;
  the laws that standardize by a log scale declare their reciprocal scale
  this way. In a plate whose cells all pass the same operands there, that
  part is computed once before the cells, and a summed plate takes it out of
  the sum where the call is a product with it. A call whose operands differ by
  cell, one in a lazy branch of the cell and one outside a plate run as
  written. A factor that the factor pass writes back into a cell with two
  parts is computed once and used only while it is a normal number; the
  plate's own loop runs otherwise. A LogNormal plate of two rows at their
  location with a scale of 1e-160 returned `NaN`.
- A difference of log-gammas whose arguments differ by a small whole count,
  `loggamma(a + m) - loggamma(a)`, is evaluated as the logarithm of a rising
  factorial where that is faster for both the value and its derivative
  (`Float64` shapes below 256 with counts through 32), also inside a branch
  arm that binding compiles. A shape of another number type keeps the
  difference as written, with its result type. For shapes of at least 256 a
  difference with a whole count of any size goes through the shared rising
  factorial, which keeps
  the increment where the two log-gammas cancel (0.1.431): at shape 2^60 the
  subtraction returns zero for a count of one, and the new value agrees with
  a 256-bit reference to 2e-15. The shared rising factorial that the count
  laws call multiplies through 32 factors below a shape of 256 and takes the
  two log-gammas beyond; from 256 on it multiplies through 64, and at a
  shape beyond the product's range a whole count through 64 takes a
  two-term series in place of the differenced Stirling expansion.
- Rows that share bound keys are grouped once per binding by one stable
  partition, read by gather runs, duplicate-row weighting (flat and nested)
  and the grouped and the mixed least-squares statistics. A plate whose only
  reader is its additive or log-sum-exp total is weighted by row multiplicity
  when its rows
  repeat in every bound vector the cell reads, in its gather indices and in
  the bound inputs of pure row-wise producers of its live operands. Any bound
  vector without offset axes is a key column, compared with `===` (labels,
  `missing`, static vectors; numeric row arrays by content where the cell
  only indexes them). A plate without gather runs under a sum is weighted
  when `(n - groups) * max(1, cell cost) >= groups`: from two rows per
  distinct row for a cell of one step, as before, and from fewer for a
  costlier cell. Under a log-sum-exp total it is weighted from two rows per
  distinct row, whatever its size and its cell, and below that when
  `5 * (n - groups) >= groups + 35` (from 175 rows at 1.25 rows per distinct
  row, from 36 rows at 1.5), where the exponentials it removes outweigh the
  fixed cost of the weighted form. A plate whose gathers have runs is
  weighted from two rows per distinct row, as before. A plate that bound
  least-squares statistics replace at the binding, as written and weighted
  alike, stays as written: its rows run only where the fit is refused, and
  weighted they would bind compacted columns and row counts that every call
  is handed without reading them (a regression of 1,192 rows, PosteriorDB
  `earnings-logearn_logheight_male`: nine bound constants against five, and
  65.3 ns per value with gradient against 62.5). A weighted plate keeps
  gather runs over consecutive representatives with one key; before,
  weighting dropped a plate's runs. Gather runs take any integer key type; a
  `Bool` index, an offset axis and a unit range keep the flat loop. Rows are
  never reordered, and a plate with an observable pointwise output keeps
  every row.
- `ReactiveKernels.kernel_input_port(object, output, operation)` returns the
  owner port from which a pure unary call to `operation` produces `output`,
  or `nothing`. The operation is matched by identity, in graph order, also on
  a specialized kernel object. A law states a link-space input as such a
  recipe.
- `ReactiveKernels.@additive_endpoints total (live, offset) (fixed_input, ...)
  @kernel definition` exposes two scalar projections of a kernel's `total`
  endpoint: `offset` holds the additive terms that read only the listed
  inputs, `live` the others. A law derives its `logkernel` and
  `lognormalizer` from its authored `logpdf` this way.
- `rk_expm1(x)` computes `exp(x) - 1` and shares one exponential between the
  value and the reverse derivative.
- In a plate branch that binding selects, a costly computation whose inputs
  are all written literals is prepared once, as work over bound data already
  was. A Student-t cell with written degrees of freedom and scale no longer
  evaluates its normalizer on every call.
- A bound Gaussian location can combine several coefficients gathered through
  one index with shared scalar or matrix coefficients. A shared scalar can be
  a fixed position of a live vector (`beta[1]`) or an element of a written
  tuple. Binding uses the rows when a group's local design loses rank or the
  local columns already explain a shared column.
- Planning prunes a recipe route when an alternative already has every input
  it needs, and bounds the work of comparing competing routes. The chosen
  plans are unchanged.
- With MutatingFunctions loaded, a prepared `cholesky` of a strided
  `Hermitian` matrix, real or complex, reuses its factor storage, as a
  `Symmetric` input did.
- `js_source` iterates plates over homogeneous tuple axes with the broadcast
  rules of native plates, applies the shared scalar rewrites to authored
  recipes, and keeps each prepared kernel's rewrite setting. `jax_source`
  applies those rewrites inside spliced endpoint calls.
- A gradient prepared for a kernel with bound values no longer costs more for
  an endpoint that a lazy branch arm calls in place. Such an endpoint is
  prepared once where its caller is defined, and it was read as bound data:
  its plan's arrays crossed the backend as hidden operands, the body rebuilt
  it from them on every call, and the tables that hold it were part of the
  differentiated callable, for every byte of which a reverse call pays
  whether or not the arm runs. The prepared endpoint now stays in the table
  and the callable reaches the backend as one reference. A regression model
  whose density keeps a formula of its own for one arm took 157 ns per
  gradient where its one-arm twin took 143, and takes the twin's time. The
  operands of a gradient call are unchanged.
- A scalar derivative rule over four inputs differentiates in reverse mode
  with Enzyme whichever inputs are active. The adapter selected the cut of the
  rule's graph from the activity pattern held as a value, which inference does
  not resolve for a rule type of that size: with the first input inactive the
  reverse pass ended in `fatal error in type inference (type bound)`. It now
  reads the pattern from the argument types, as the adapter of the vector
  rules does.
- A prepared derivative of a plate whose operations carry data (a law's
  derivative rule, a lazy branch with its arms) no longer pays a fixed cost
  per call for them. The differentiated call held its tables of constants and
  callables by value, a kilobyte or more for such a plate, and the backend's
  compiled derivative received them with every call: the gradient of a plate
  of one cell took about 70 ns where its arithmetic takes 6. The call now
  holds both tables behind one reference. Values and derivatives are
  unchanged.
- An authored plate, `plate(...) do`, decides a cell's lazy branch once per
  call also where the branch reads, as its whole condition, a `Bool` the cell
  names (`positive::Bool = s > 0`) and no batched argument decides. Until now
  it decided only a condition written over the plate's shared arguments
  themselves, so a cell that named its test kept the branch in every cell.
  The named value is computed where the plate computed it before: once, after
  the statements ahead of it that no batched argument decides, and only for a
  plate that has cells. The cells of an arm then run alone where every
  statement of that arm stays in its place and every statement of the cell
  still has a reader. An arm with work that no batched argument decides keeps
  the cells as written, which run that work at the first cell that takes the
  arm; so does an arm that does not read some statement of the cell, which
  the cell runs whichever arm is taken; and so does a value that is not a
  `Bool` when the plate runs. A value that only its own decision read is no
  such statement, so a cell with two such branches has both decided. Results, exceptions and the order of calls are those
  of the cell that keeps its branch. A condition that calls anything on the
  value (`!positive`) and a value some batched argument decides keep their
  branch in every cell. In an ordinary plate, a shared multiplication such
  as `2s` before the condition can be computed before the selected traversal.
- A summed plate whose cells run one at a time, because a cell calls a
  function the compiler does not inline, calls the exponentials among its
  invariants (the statements it runs once, above the row loop) and no longer
  compiles them inline. A call then stands before the row loop, where the
  compiler clears wide-register state once. Without one it did so before the
  cell's call in every row: a Student-t plate over a shared log scale had
  nine `vzeroupper` at the heads of its row loops, and has none. A plate
  whose cells are vector code keeps its exponentials inline.
- A non-allocating program (`prepare_nonallocating`, and the sampler RKPPL
  prepares) no longer stores a composed vector because a plate schedules a
  part of its cell by it. A plate that computes a part one lane decides once
  per change of that lane (`a - 1` of the Beta law given `a`) asks the lane
  whether it is an axis and whether its coordinate moved, and its loop
  function takes the lane under its own name. The reader count of 0.1.432
  took each of these for a read of the lane's entries, so a lane only the
  plate reads was stored first: one more pass and one buffer per call. They
  are counted as the shape queries they are, and both shapes of a Beta with a
  logit mean stay entries the plate computes, as in the allocating program.
- A non-allocating program negates a dense array into a buffer of its own:
  `-x`, `-A` and `-(X * b)` no longer allocate the negated copy on every
  call, with the same values (Julia defines the unary minus of an array as
  its elementwise negation). The negation of a view, of a structured array
  and of an array whose negation has another element type (`Bool`) is
  Julia's call, as before.

## 0.1.585

`cpp_source` translates a vector literal that is a value of its own in a
built graph: the call `Base.vect(x, y)` or `getindex(T, x, y)` Julia lowers
`[x, y]` and `T[x, y]` to, as the source forms translate (0.1.573). An
`@rkppl` program holds one where it binds a literal to a name, `v = [a, b]`,
or passes one to a kernel, `f([a, b], [K])`; `cpp_source` refused it before
with `call to vect ... has no C++ translation`.

## 0.1.584

`jax_source` converts the array fields of a tuple or named-tuple input on
entry, as it converts an array input. A caller may then pass NumPy arrays in
the record, such as a model's data as one `record_input` record, and a module
function reads them by a traced index (a loop's `control.w[i]`). Each numeric
array field, nested records' fields included, is converted with
`jnp.asarray`. Such a read used to raise `TracerArrayConversionError` unless
the caller converted the field. A `float_type = Float32` module also casts the
record's float fields, arrays and scalars, to `float32`, as it casts its float
inputs: a float64 NumPy scalar in the record, with x64 on, used to make a
loop's carry float64 and raise `TypeError`. Other scalar fields keep the value
passed.

## 0.1.583

`cpp_source` translates dense linear algebra, the calls `jax_source` already
translates. Products of real matrices and vectors (`M * N`,
`transpose(M) * v`, `M' * N`, `M * transpose(N)`, and products with a
`LowerTriangular` or `UpperTriangular` operand) and `Matrix(transpose(M))`
emit loops, and postfix `x'` is `adjoint(x)`; a matrix product used to raise
`CppEmissionError`. The portable runtime also translates `rk_cholesky_lower`
and PPL's covariance factor, `LowerTriangular` and `UpperTriangular` with
their solves `L \ b` and `L \ B` (transposed factors too), `Symmetric`,
`qr` read as `F.R` and `Matrix(F.Q)`, and `eigen` and `eigvals` of a
`Symmetric` matrix. These calls use Eigen, a header-only C++ library under
the Mozilla Public License 2.0: compiling such a source needs Eigen's headers,
and a WebAssembly module also links wasi's `noeh/libc++abi.a`. Values agree
with native Julia to rounding and failures return the status of Julia's
exception; eigenvector signs are Eigen's. An allocation failure inside Eigen
ends the process instead of returning status 5. Static Enzyme differentiates
the products and solves but not yet Eigen's Cholesky factorization (Enzyme
snag `static-enzyme-ei-246a6a7a`, reproduced by `benchmark/cpp_eigen_enzyme/`),
and the C exporter cannot yet export a source that includes Eigen. Guide:
`docs/src/cpp-linear-algebra.md`.

## 0.1.582

A portable `cpp_source` or `cpp_entry` translates a program in which two
called bodies, or two constant arguments, differ only in a number's type, such
as a literal `0` and a law's constant arm `0.0`. RK 0.1.578 found each called
body's C++ function by value with `isequal`, which holds for `0`, `false` and
`0.0`, so the body lowered second called the first one's function and took its
type. Emission then stopped with `CppEmissionError: conditional arms have
different types: Int64 and Float64`, or with `authored argument ... requires
Int64`: for example EpiNow2's `R_adj = cori_rt(infections, seeding_time,
gt_rev_pmf, 0)`, whose literal `0` met the normal law's `cdf` arm `0.0` in the
parametric delays. Bodies and constant arguments now share a function only
when they are equal in value and in the type of every literal. Every entry
that emitted before emits the same text.

## 0.1.581

`ReactiveKernels.record_input(spec, name => fields)` returns a fresh kernel
that takes some of its inputs as the fields of one named-tuple input `name`.
`fields` lists `field => port` pairs, or port names for fields named like
their ports. The record may carry more fields than the kernel reads, and
takes the place of the first listed port among the inputs. Each port reads
its field as a kernel body's `record.field` does, so native evaluation,
`ad_value_and_gradient_kernel` with respect to the other inputs, `cpp_source`
and `jax_source` treat the kernel as one written with those reads. Building
it evaluates no source. An unknown port, a port that is not an input, a port
or field listed twice, and a record name that is already a port are refused
with an `ArgumentError`. It is not exported, like `rename`.

## 0.1.580

A composed call's generated code names every value under the caller's name.
Where a declared local converts the child's result on assignment, or a child
with typed formals (every object endpoint) checks its arguments, the child's
result and the call's boundary are values of their own. They used to show as
a bare child name numbered per call (`logpdf_11`, `total_9`), as `__return__`,
and as a gensym (`var"#checked_call#160115"`). They are now named under the
caller's value: `var"lp.logpdf"`, `var"z.__return__"` and
`var"lp.checked_call"`. `code_expr`, `cpp_source` and `jax_source` show those
names, and they no longer depend on what the process built before
(`cpp_source` emits `rk_lp_checked_call`). Only names change: the conversion
and the argument check run as before.

## 0.1.579

Portable entries can reuse their memory across calls through a caller-owned
workspace. Each portable `cpp_source` or `cpp_entry` entry `name` is also
`name_ws(rk_cpp_workspace* workspace, ...)`, a gradient entry also
`name_gradient_ws`, and the header declares the opaque `rk_cpp_workspace`,
`name_workspace_new` and `name_workspace_free`. A call given a workspace takes
its arrays, its derivative rules' tapes and, in a gradient entry, Enzyme's
shadows of the arrays from the workspace and gives them back there, so a
repeated call whose inputs are no larger allocates nothing of its own. The
existing entries are `name_ws(NULL, ...)` and keep `malloc` and `free`.
Values, gradients and statuses are the same with and without a workspace, bit
for bit. The R and JavaScript bindings call the `_ws` forms with one workspace
per entry. With Enzyme's allocation pool as well, a repeated gradient of
EpiNow2's frozen sampler and GP models makes no allocation; the sampler's
gradient took about 0.97 times as long as with the pool alone, and 0.925 times
as long without the pool. Guide: `docs/src/cpp-workspace.md`.

`benchmark/cpp_export/export.py` now runs Enzyme as
`preserve-nvvm,enzyme,preserve-nvvm-end`, and the guides name that pipeline.
`preserve-nvvm` makes each function an Enzyme registration names external while
Enzyme reads it, and only the end pass restores its linkage. Before, exported C
defined a derivative rule's static adapter functions as strong symbols, and the
workspace's functions, whose names every source shares, would have made two
exported files fail to link into one library.

## 0.1.578

Portable `cpp_source` and `cpp_entry` emit each called body once. A called
`@traceable` function, kernel, recipe body, scan step or plate cell becomes one
`static` C++ function per argument signature, which every call of it calls.
Before, every call was lowered in place as a forced-inline lambda, so a body
called at k places appeared k times inside each copy of its caller, and the
source grew with the product of the call depths. PreWarmupHMC's online
warm-up step entry, which calls a density and its gradient from several places
of a sampler step, was one C++ function of 139,456 lines; its source is now
23,639 lines, its entry function 636, and its wasm32 `-O2` object builds in
14 s instead of 755 s on one loaded CPU, with values matching native as before.
An error check now follows only a statement that can set the status, where
every statement had one (4,233 checks there instead of 69,374). The exception
runtime is unchanged. Clang keeps some of these functions out of line, and a
gradient entry then needs a static libEnzyme with the fixes for two Enzyme
snags: `reverse-cache-si-a9d3a3c2` (`7d840bbb`; before it, a division by zero
when such a function's inner loop runs fewer iterations than clang's unroll
factor, or none) and `static-enzyme-se-cda84616` (before it, a segmentation
fault when such a function takes a constant matrix and allocates an array). See
`docs/src/cpp-gradient.md`.

## 0.1.577

A port whose declaration no value of an object endpoint argument's type
satisfies is refused when the kernel is defined again, as before 0.1.570.
`location::String` passed as `normal(location, scale)`'s `location::Float64`
raises `ArgumentError: kernel port :location is declared String, but an
object endpoint argument of type Float64 reads it, and no value has both
types`. Since 0.1.570 the kernel was defined, and the call failed only when it
ran. A declaration that overlaps the argument's type, such as
`s::Union{Float64,Missing}` read as `scale::Float64`, keeps its declaration
as in 0.1.570, and the call checks each value when it runs.

## 0.1.576

ReactiveKernelsPPL stays one of ReactiveKernels' own packages once it lives in
its own repository, nsiccha/ReactiveKernelsPPL.jl, and ReactiveKernels' tree no
longer has `packages/ReactiveKernelsPPL`. ReactiveKernels names it by its
UUID, beside the packages it reads from `packages/`, and knows each
package's extensions by Julia's identity of them (the extension's name and
`uuid5` of its package's UUID), so an extension ReactiveKernelsPPL declares
in its own repository counts too. `jax_source` keeps translating
ReactiveKernelsPPL's helpers in place, so a model emits the module text it
emits today, and `type_stability_level = :rk` keeps auditing their code.
The packages under `packages/` and the extensions they declare count as
before.

## 0.1.575

The maintained C++ exporter, `benchmark/cpp_export/export.py`, compiles its
wasm32 target (`--target wasm32-wasip1`) with WebAssembly's fixed-width SIMD:
its three Clang calls pass `-msimd128`, so the `default<O2>` after the Enzyme
pass vectorises the code, the derivative included, while the Enzyme pass
still receives scalar IR. The value entry of EpiNow2's London model at t = 761
takes 0.70 to 0.74 times as long in Node as without SIMD, with the same
accuracy. `--no-simd` compiles with `-mno-simd128` instead and writes the
module the exporter wrote before, byte for byte in that model's case.
`manifest.json` records `"simd128": true` or `false`. The C export (no
`--target`) is unchanged.

- **Breaking** for an engine without fixed-width SIMD, such as Safari before
  16.4: it refuses a module built with the default at `WebAssembly.compile`.
  Export with `--no-simd` for it. Chrome and Edge 91, Firefox 89, Safari 16.4
  and Node 16.4 or later run the module.

## 0.1.574

`jax_source` translates `logsumexp(x; dims = d)` over a known axis of an
unpadded array, keeping that axis of length one as LogExpFunctions does: a
traced value through the module's `_rk_logsumexp(x, axis)`, which shifts each
lane by its own maximum and keeps the derivative 0 where every entry of a lane
is `-Inf`, as the whole-array form does; a host or static value through
SciPy's. Before, the call was refused at emission ("keyword arguments to
`logsumexp` have no JAX translation"). ReactiveKernelsPPL 0.1.377's simplex
slices use it.

## 0.1.573

`cpp_source` translates Julia's typed vector literal `T[x, y, …]`, which it
refused before with a `CppEmissionError` saying that "a compile-time value
`Float64` reached a numerical operand". Each element is converted to `T` as
Julia's `getindex(T, x, y, …)` converts it, by the same checked conversion as
`T(x)`: an integer or `Bool` element of `Float64[…]` becomes a `Float64`, and
an element `T` cannot hold exactly, such as `2.5` in `Int64[…]`, is an
`InexactError`. `T[]` is an empty `Vector{T}`; the untyped `[]` and the typed
concatenations `T[a; b]` and `T[a b]` still raise `CppEmissionError`. The
untyped `[x, n]` now converts each element to the promoted type explicitly
too: an `Int64` beside a `Float64` was an implicit narrowing in a C++ braced
list, which clang refuses and GCC only warns about.

A plate over a tuple runs over the tuple's elements in C++, as Julia's
broadcast does. It passed the whole tuple to each cell before, which refused
with "authored argument `x` requires Float64, but its C++ operand represents
Tuple{Float64, Float64}". A tuple of numbers of one type now runs as a
vector of its elements; one of numbers of different types still raises
`CppEmissionError`.

With both, an `@rkppl` program with scalar priors of one family, such as
`a ~ Normal(0, 1); b ~ Normal(0, 2)`, emits C++. ReactiveKernelsPPL groups
their settings in typed vector literals (`Float64[0.0, 0.0]`) and runs one
prior plate over the parameters packed in a tuple, `(a, b)`.

A new guide, C++ arrays (`docs/src/cpp-arrays.md`), documents both. Slices,
comprehensions, views and static type queries move there from C++
translations, which was at the guides' 1500-word limit.

## 0.1.572

`benchmark/cpp_export/export.py` takes `--enzyme-option=OPTION`, which may be
repeated. Each one goes to the `opt` run that loads the Enzyme plugin, in the
order given, and `manifest.json` records the list as `enzyme_options`.
Without the option the export is unchanged. With libEnzyme `e1fb0f5d` or
later, `--enzyme-option=-enzyme-pool-allocations` lets a gradient entry that
is called many times take Enzyme's own caches and shadows from a per-thread
pool instead of `malloc` and `free`. The exported C then builds on Linux only
(C++ gradient entries guide).

## 0.1.571

A dependant can ask `prepare` for a plan's non-allocating program in place of
its ordinary one, wherever the ordinary program runs no plate as matrix
products. ReactiveKernelsPPL's sampler under `nonallocating = :auto` does so.
Whether a plate would batch is decided before the ordinary program is lowered:
its plates' batched forms are planned from the plan and the exemplars' types,
as the lowering plans them. Only where one of those plates has a batched form,
or a region (a statistics region, or a lazy branch over plate or scan
children) lowers arms of its own, is the program lowered to decide. In
neither case is the ordinary program compiled or checked, since
nothing runs it. Bindings of one bound template share the non-allocating
program, whether it was prepared this way or from their ordinary kernels
(`prepare_nonallocating`). The request is an internal keyword, and `prepare`'s
public behaviour is unchanged.

## 0.1.570

A port with its own declaration keeps it when an object endpoint's typed
argument reads it. `s::Union{Float64,Missing}` passed as `lognormal(0.0, s)`'s
`scale::Float64` used to fail at definition with `kernel port :s has type
Union{Missing, Float64}; cannot redeclare it as Float64`. The spliced call now
checks the value when it runs, as a composed kernel's typed formal does: a
`Float64` passes and `missing` raises `MethodError`, as Julia's call would. An
undeclared value still takes the argument's type, and an endpoint inlined under
a branch arm or in a loop still requires the types to agree. ReactiveKernelsPPL
declares a scalar data argument `Union{T,_AbsentNumber{T}}` (0.1.291), so a
model passing a data number straight to a typed distribution argument
(`y ~ Distributions.DirichletMultinomial(n, alpha)`) builds again.

## 0.1.569

A top-level lazy branch (`if`/`elseif`/`else`, `c ? a : b`) whose arm calls a
kernel holding a scan or a plate is lowered from its arms' own graphs, in
`prepare` and in `prepare_nonallocating`. The program runs the taken arm's
recipes inline, inside the branch, instead of calling the arm as one closure
that applies the child kernel prepared on its own. Only the taken arm runs, as
before. The arm's scans, plates and dotted calls, and the plates inside its
plates' cells, take the buffers they would take outside a branch. Before, each
call allocated the child's scan history and intermediate arrays afresh. An arm
may pass computed arguments to the child (`child(log.(x))`): they are bound to
locals of the arm first, as in `t = log.(x); child(t)`. On toy kernels whose
arms hold a 64-step scan, the non-allocating primal went from 1152 bytes to
none per call and the gradient from 3120 to 1584 bytes. The gradient of a
kernel with such a branch keeps that fixed allocation, whatever the input's
length and whichever arm runs. A hidden Markov law that selects its forward
pass by the number of states is one such kernel. Values and derivatives are
unchanged. Plate-cell branches and the JAX, C++ and partial-evaluation
lowerings keep the branch operation.

A gradient prepared from a non-allocating kernel (`prepare_ad`) reads each arm
of a conditional in its program from the state before it. One arm computing a
local from the active input and the other setting it to a constant made the
local read as free of the inputs, and a later step reading only that local was
folded to its value at the preparation point: a wrong value and a zero
derivative, with no error.

A non-allocating program keeps a scan history with named columns,
`history = (alpha = 0.0, scaled = 0.0)`, in one lane slot and refills its
columns on each call, as it already did for a one-column history. Before,
every call allocated the columns afresh: 5008 bytes per call for a three-state,
100-step hidden Markov probability law. A gradient prepared from it reads an
owned copy of the columns and refuses a call of another length.

## 0.1.568

A record entry's gradient (`cpp_source(...; runtime = :portable, gradient)`
or `cpp_entry` of a cut with a tuple or matrix input, since 0.1.564) compiles
under static Enzyme whatever the record's size. The function Enzyme
differentiates rebuilt the input record from its arguments and passed it to
the primal. When clang kept the primal out of line, as it does for a large
program, that record held the active port's pointer beside the constant data
pointers, and Enzyme stopped with `Mismatched activity` because it proves such
a record's constant fields constant only for a small record. With that error
turned off, the gradient was right but derivatives were added into the
caller's constant data. A test record holding a 130-tuple stopped this way
with the landed plugin (`cb5597b1`) and with the candidate from Enzyme snag
`static-enzyme-ty-c74d1b08`. EpiNow2's `@rkppl` sampler, whose record has 95
fields and 137 numerical leaves, stopped this way with that candidate, the
plugin that gets past its earlier type-analysis stop (snag
`record-gradient-709eb418`). The record entry's work is now a static function,
`static int rk_name_body(...)`, that takes each numerical field of the record
as a parameter of its own. The public entry passes it the caller's record
fields, and the gradient helper passes its own arguments, so the
differentiated code builds no input record. The C ABI, the header and the
bindings are unchanged. The source of every record entry, value-only
included, now holds that body beside its public entry.

## 0.1.567

The portable C++ runtime's small accessors (element reads and writes,
lengths, checked arithmetic and math) are declared `RK_CPP_ALWAYS_INLINE`,
which is `__attribute__((always_inline)) inline` on GCC and Clang and plain
`inline` elsewhere. An entry's closures are inlined into one function, and in
a function that large GCC stops inlining ordinary calls once its growth limit
(`--param large-function-growth`) is reached: at `-O2` every element access of
EpiNow2's density was an out-of-line call. A matrix times a vector in the
portable runtime calls the new `rk_cpp::matrix_vector`, which checks the
shapes once (status 1, as before) and reads the storage directly, four
columns per pass over the result and two rows a step. Each entry still adds its
terms column by column from zero, as LinearAlgebra's generic method does, so
the values are those of the element-by-element loop it replaces. The
exception runtime and a range operand keep that loop.

EpiNow2's value entry for London with the week effect (snag
`emitted-cpp-valu-97b4fb9a`; 132, 280 and 887 coordinates at t = 100, 230
and 761) took 3.1, 6.2 and 12.5 times as long as Stan's `bs_log_density`
under g++ -O2, the level an R package build gets, and 1.0 to 2.8 times under
g++ -O3 and Clang 21 -O2/-O3 (0.1.565; medians of three interleaved runs).
The 760 x 760 basis product alone was 88% of 0.1.564's g++ -O2 time at t = 761.
With this release it takes 0.88, 1.04 and 1.06 times Stan's under g++ -O2,
and 0.89 to 1.08 times at the other three levels; its densities are
bit-identical to those of 0.1.565's source at all four levels. In that source
the product's call site is the only body that changes; the others differ only
in the numbering of their locals.

## 0.1.566

- `prepare_nonallocating`, and so `prepare_sampler`'s default non-allocating
  sampler, reuses the array a `@kernel` statement makes with `zeros` or
  `ones` and fills by indexed stores, as it already did for a `@traceable`
  helper (0.1.356): a statement whose value is a `begin … end` block such as
  `reports = begin out = zeros(n); for day in 1:n; …; out[day] = total;
  end; out end`. The array and its Enzyme Reverse shadow no longer allocate on
  every call. In both places the size may now be a scalar expression
  (`zeros(length(x) + 1)`, `zeros(n > 0 ? n : 0)`), scalar statements may
  come before the array is made (`centre = 0.0; for t in 1:n; centre +=
  x[t]; end; centre /= n`), and the stores may use `/=`, a `const` number
  (`pi`, `NaN`), and any other function called on scalars only
  (`SpecialFunctions.besselix(j, a)`). A call that is passed an array, or a
  value whose type the update cannot infer, keeps the allocating call: an
  array a call can keep must not be a buffer the next call overwrites. A size
  that is not an integer fails as `zeros` does. A block outside this form (an
  array made inside a loop, a store into an array other than the result)
  keeps the allocating call.
- A non-allocating gradient over bound data no longer fails with `deepcopy of
  Modules not supported` when its program reads `^` for a power that is not a
  literal integer (`x^1.5`): the program it copies to load bound arrays
  directly is copied as other code is, sharing the modules it holds.

## 0.1.565

Code that `cpp_source(...; runtime = :portable)` emits allocates each
temporary array with one `malloc` and releases it with one `free`, instead of
two each: the array's bookkeeping header now sits in the same block, in front
of the elements. Emitted signatures, results, status codes and the release of
each loop iteration's temporaries are unchanged, and peak storage is the same
on 64-bit hosts (the 16-byte header replaces a separate 16-byte record). An
array whose size plus that header overflows `size_t` returns status 2, like
an array too large for its element count. On EpiNow2's exported model the
value call makes 19-41 `malloc` calls instead of 38-82, its gradient about
10% fewer allocator calls in all, and gradient time falls to a geometric mean
of 0.95 of before over 42 cases; values and gradients are bit-identical.

## 0.1.564

`cpp_source(...; runtime = :portable, gradient)` and `cpp_entry` write a
gradient entry for a cut whose inputs use the record ABI, a tuple or matrix
input: `int name_gradient(const name_inputs* rk_inputs, T* rk_result_data,
T* rk_<port>_gradient...)` takes the primal's input record. Before, such a cut
raised `CppEmissionError` ("record ABI … has no gradient entry yet"). An
`@rkppl` program whose data entry computes a matrix, such as a basis that a
coefficient vector multiplies, makes its sampler entry a record entry, so its
`gradient = :unconstrained` was refused: EpiNow2's product-form GP program
now emits its gradient entry (snag `cpp-source-gradi-ca37cee2`). Static Enzyme
differentiates a helper that takes each numerical field of the record as an
argument of its own, so each field has its port's activity and a constant
matrix gets no shadow. An active port is a top-level `Float64` or `Float32`
scalar or vector field, and the WANT one `Float64` or `Float32` scalar.
Several WANTs, or an active tuple, matrix or field inside one, still raise
`CppEmissionError`. `cpp_r_bindings` and `cpp_wasm_bindings` bind the record
gradient entry: R's `.Call` and the JavaScript `name_gradient` take the same
inputs as the value entry and return the value and the gradient by port name.
Scalar/vector gradient entries and every value-only source are unchanged by
this release.

## 0.1.563

`cpp_source` settles a loop nest in passes of its outermost loop. A loop whose
iterations may leave a local it carries borrowed was lowered again until that
local's ownership at its head was stable, and every pass lowered the loops
inside it again, each settling anew: a nest d deep whose every level carries
such a local took 2^(d+1) - 2 loop passes, 510 at depth 8 and 60 s of emission
at depth 16. Now each pass lowers each loop of the nest once, a loop inside
another first demoting the locals its earlier passes demoted: 2d passes, 16 at
depth 8 and 35 ms at depth 16. The emitted C++ is the same program, its
names numbered without the gaps the discarded passes left; every source the
`test_cpp_*` files emit is unchanged.

## 0.1.562

`cpp_source` lowers each arm of a conditional once. To declare a local that
the arms assign first before the conditional, it lowered the arms a first time
only to learn the local's type, so a conditional nested d deep was lowered
2^d times: 12 deep, 16,381 bodies and 53,245 minted C++ names for the 95 the
source keeps, and 16 deep 262,141 bodies in 21 s. Now the local's declaration and
names are settled when the source is assembled: 20 deep lowers 41 bodies in
milliseconds and mints only the names the source keeps. PreWarmupHMC's online
step entry (141,083 lines) mints 51,459 names instead of 2,740,719 and emits
in 327 s instead of 502 s on one loaded CPU. The emitted C++ declares the
same locals with the same types; names are numbered without the gaps the
discarded lowering left. Where the arms of a portable conditional disagree on
whether an array local owns its array, the local still borrows after the
conditional, and an arm that allocated keeps its array in a local of its own,
writable there, until it completes. A read of a local in an arm before the arm
assigns it now refuses with `local … is read before assignment`.

## 0.1.561

A plate that a data-bound branch splits into several arms no longer makes
its bound preparation specialize per binding. The arm programs are kept per
arms taken, and the lanes, the bound arguments gathered onto them, the lane
order and the plate's lane count are the binding's bound constants. So
`prepare!`, a plain `prepare(…; bound)` and RKPPL's `prepare_sampler(built,
other, u)` on a binding whose rows take the same arms, whichever rows and
however many, rebind the compiled residual and reuse its non-allocating and
differentiated programs. A binding whose rows take other arms prepares its
own program, as before; `branch_arms = :all` keeps one program whatever arms
the rows take. EpiNow2's bounded parameter vectors, whose transform splits on
finite and infinite bounds, keep one compiled sampler across days. On one host
at like load (one CPU), the first `prepare_sampler` on a new day's plan took
0.77–1.11 s, 0.05–0.09 s of it compiling, instead of at least 2.4–3.0 s, and
preparing one again on the same plan took 0.21–0.24 s instead of 1.8–2.3 s,
with bitwise equal values and gradients (snag `rkppl-prepare-sa-d2494734`).
The rest of a new day's first preparation is per-binding work, not compiling.

## 0.1.560

`js_source` translates a call to a prepared kernel whose plan was discarded:
an execution copy that a composed call splices into a branch arm, such as a
law's `standardized` child inside the `x == Inf ? … : …` arms of a
location-scale law's `cdf` and `logcdf`. Its call is translated from the
compiled body Julia runs, inlined where it is called, instead of raising
`JSEmissionError: … its source plan was discarded`. So an RKPPL response
`y .~ interval_censored.(TDist.(exp(a)), 1.7)`, which stopped translating once
DK 0.1.23 moved `standardized` into those arms, translates again, and so does
the Cauchy one.

## 0.1.559

`prepare_nonallocating` reuses storage for numeric vector literals and for
intermediate authored plates inside plate cells and eligible embedded
prepared kernels. Cells with matching axes reuse one buffer; changing axes
replaces it, and a result retaining an intermediate takes that buffer out of
the reusable slot. Preparations and their prepared gradients own separate
storage. Embedded kernels with custom source transformations preserve their
prepared bodies. Cell counts and shapes remain runtime data.

## 0.1.558

Bound least-squares statistics stay usable for a grouped design in which some
groups are deficient. A group whose columns are dependent (a column zero or
constant within the group, or a single observation) keeps its own rows, equal
design rows merged into one weighted residual term, while the other groups
keep their factors. Before, one such group refused the statistics of every
group. In a location such as `alpha[g] .+ b1 .* u .+ b2 .* f`, a group whose
local column is zero contributes no local direction, and a shared column that
is an exact multiple of the local column in every group (a group-level
covariate) folds into the group terms instead of refusing the fit. Grouped
factors are stored block first, and each block's triangle is unrolled for the
location's number of gathered terms; blocks and kept rows remain runtime
loops. Values and gradients agree with the per-row plate to rounding as
before. A dense design without independent columns, and a location whose
shared columns are all group-level, still keep the per-row plate.

## 0.1.557

In a kernel body, a child kernel called with no arguments (`child()`) in a
lazy arm, a loop or a closure is applied as on a straight line: a child
without HAVE ports is its value, and one with HAVE ports is refused when the
caller is defined (`nested KernelSpec call has 0 argument(s), but its default
HAVE boundary has 1 port(s)`). Those positions used to keep `child()` as
Julia's `extract(child)`, the graph view `spec()` is outside a kernel body:
the native kernel returned a `KernelSpec` or failed on one, `cpp_source`
evaluated the child and `jax_source` refused it. Outside a kernel body
`spec()` is still the graph view, and `cpp_source` now refuses a kernel that
reaches it called with no arguments, as `jax_source` does.

## 0.1.556

Bound preparation computes pure data-only terms inside parameter-dependent
branches once per binding and stores them in runtime constants. This includes
scalar distribution normalizers and normalizers shared by a plate whose
iteration domain comes from a live array. Rebinding recomputes these terms;
data values and plate lengths remain runtime values. Required guards and
runtime loops are retained. If a speculative term throws for the bound data,
it stays in its original branch, including when a live plate may be empty.

## 0.1.555

`cpp_source` translates a gather of a vector at a vector of integer positions:
`v[idx]` gives a fresh vector of `v[idx[k]]`, the positions repeated or in any
order, and `view(v, idx)` and the graph's read-only gather
(`_readonly_gather`, as ReactiveKernelsPPL reads `b[rows]`) read the same
entries read-only. A position outside `v` returns status 3, the bounds error,
where Julia throws a `BoundsError`. Before, each raised `CppEmissionError`
("vector indexing with Vector{Int64} is not translated", or "call to
`_readonly_gather` ... has no C++ translation"). An output of the record ABI
that is a unit range of integers, such as `1:n`, is now published as an output
vector of its elements, as a one-output entry already returned it; before, the
entry raised "unsupported aggregate ABI type UnitRange{Int64}". That refusal,
for any other type, now names the record field it belongs to. `all(v)` and
`any(v)` of a Boolean vector are translated, as Julia evaluates them, and as
ReactiveKernelsPPL's Dirichlet prior checks its concentration; before, they
raised `CppEmissionError`.

## 0.1.554

`cpp_source` names the C++ locals of one emission in time linear in their
number. A fresh name of a base (`rk_argument`, `rk_argument_2`, …) searched
for the base's least free number from 1, so minting k names of one base took
about k²/2 lookups: a portable entry that inlines many source calls, and mints
1.69M `rk_argument` names, ran for hours without emitting. The search now
starts at the number the base last got. The emitted source is unchanged, byte
for byte.

## 0.1.553

`ad_value_and_gradient_kernel(spec, backend; active, want)` returns a
callable for the value of the scalar WANT `want` and its gradient with
respect to the HAVE port `active`: `g(args...)` takes the HAVE values of
`extract(spec; want)` in order and returns `(value, gradient)`, every other
argument constant. Defined once as a constant, it is called in kernel bodies,
also inside loops, and each backend supplies the derivative with its own AD.
Natively the DifferentiationInterface `backend` differentiates the kernel
`prepare` runs; a call prepares nothing, so threads may share it, and its
result type is inferred, also when more than 16 inactive operands cross as
one packed constant; at `type_stability_level = :all` the check of a body
that calls it also audits the backend, whose first call Enzyme.jl's dogfood
line dispatches at run time. `jax_source` emits `jax.value_and_grad` of the
sub-kernel's translation. `cpp_source(runtime = :portable)` emits the
sub-kernel as a static function with a static Enzyme entry (the active port
`enzyme_dup`, the rest `enzyme_const`) and calls it; its status is the
caller's, and helper names start with the entry's name. `js_source`,
`runtime = :exceptions` and a source with its own `gradient` entry raise an
error. A kernel that allocates an array and then writes into it in a loop,
compiled at `-O2`, needs libEnzyme `cb5597b1` or later, for the
construct's sub-kernel as for a `gradient` entry; earlier builds can abort on the
array's frozen `{data, length}` pair (C++ gradient entries guide).

## 0.1.552

`cpp_source` translates `view(v, a:b)` of a vector, which a ReactiveKernelsPPL
declared array `b[1:K]` reads its coordinates through. The portable runtime
reads the elements in place; the exception runtime, whose vectors are
`std::vector`, copies them. The slice is read-only in both, so a write through
it raises `CppEmissionError`. A range outside `v` is the bounds error (status
3, or `std::out_of_range`) where Julia throws a `BoundsError`. A view by other
indices, or of a matrix, raises `CppEmissionError`.

An `input_check!` callback now runs in C++ when its package translates it
through `_cpp_external_call`, as ReactiveKernelsPPL does for its check of the
packed point. A plan with any other callback still raises `CppEmissionError`,
which now names the callback.

## 0.1.551

`cpp_r_bindings`, `cpp_r_registration` and `cpp_wasm_bindings` bind
record-ABI entries (tuple, named tuple or matrix inputs or results, or several
WANTs), which they refused with `ArgumentError`. In R a tuple or named tuple
is a list, named by field (`item_k` for a tuple) or in order, and a matrix an
R matrix; in JavaScript a tuple or named tuple is an object keyed by field or
an array in order, and a matrix `{ data, rows, cols }`. A binding returns the
WANT, or a list or object named by WANT for several WANTs, and accepts its
results back as inputs. The wasm shim checks the record layouts the
JavaScript addresses with static assertions.

Each bound function now remembers the sizes of its vector and matrix results
from its last successful call and allocates them, so a repeated call evaluates
the entry once. The first call, and one whose result outgrows them, query the
sizes first, as every call of a vector result did before. A vector result
whose length changed between the query and the call is no longer an error
when it fits.

## 0.1.550

A declared value that a plate's cells read entry by entry
(`mu::AbstractVector = f.(eta)`, as RKPPL declares a response's mean) fills a
buffer of its own in a non-allocating product where its broadcast is
materialized, as an undeclared one does. Since 0.1.442 converted typed local
assignments in kernels with plates, the declaration hid the broadcast from that
step, and each call allocated a fresh row-length vector, for the value and
again for its gradient. The declaration still converts the value as authored.

## 0.1.549

`cpp_source` keeps `&`, `|` and `xor` of two `Bool` operands a C++ `bool`,
in both runtimes. C++ promotes `bool & bool` to `int`, so such a value, a
`Bool` in Julia, failed to compile wherever its C++ type is deduced: under
`runtime=:portable`, storing it into a `Bool` vector, from a broadcast such as
`(a .> 0.5) .& (b .> 0.5)` or an indexed write `m[i] = x & y`, stopped the
compiler with `no matching function for call to 'store'`. The emitted
expression is now cast back to `bool`. Both operands are still evaluated, as
Julia's `&` and `|` do; a `Bool` combined with an integer keeps the integer
result, unchanged.

## 0.1.548

`cpp_entry(spec; have, want, types, name, gradient)` translates a cut once
with the portable runtime and returns a `CppEntry`: its `source` is the text
`cpp_source(...; runtime = :portable)` returns, and it records the entry's C
argument layout, from which `cpp_header` and three new generators write.
`cpp_r_bindings(entries)` writes C functions for R's `.Call`, one per entry
(`rk_r_name`, and `rk_r_name_gradient` for a gradient entry), each taking one
list of inputs named by HAVE port or in order, converting R values with range
checks, returning the WANT or `list(value, gradient)`, and raising an R error
that names the entry and the status on a nonzero status.
`cpp_r_registration(entries; package, rcpp)` registers them, by its own
`R_init_<package>` or by Rcpp attributes beside a package's existing
registration. `cpp_wasm_bindings(entries)` returns a C export shim for a
wasm32 module and an ES module whose `bind(instance.exports)` calls each
entry from JavaScript, throwing `RKEntryError` on a nonzero status. Entries
that use aggregate records have no bindings yet (`ArgumentError`).
`benchmark/cpp_export` gains `vendor.py` (copy an export and its bindings,
notices, licences and provenance into any R package, or verify a
regeneration), `tool_inventory.py` and `check_binary.py` (install and check a
built package with network and compilers blocked). See
`docs/src/cpp-bindings.md`. `cpp_source`'s output is unchanged.

## 0.1.547

`jax_source`'s host `prepare_data` translates `unique` of a vector whose
element type includes `Missing`, alone or beside real numbers or strings
(`Vector{Union{Missing,String}}`, `Vector{Union{Missing,Float64}}`). The raw
column crosses as a Python list with `None` for `missing`, and the result
keeps the first value of each `isequal` class in order, as Julia's does: one
`missing`, one NaN, `-0.0` apart from `0.0`, and integers compared exactly.
`Base.nonmissingtype(T)` of a type known while emitting (`eltype` of such a
column) now has a translation too; its own code split the `Union` with a `<:`
call that had none. A traceable helper that deduplicates a column with
missing labels, filters them out into
`Vector{Base.nonmissingtype(eltype(source))}()` and sorts the rest therefore
runs in `prepare_data`, which takes the raw column instead of derived level
codes. Previously the module listed such definitions in `UNTRANSLATED` and
took their values as inputs.

## 0.1.546

`cpp_source(spec; ..., runtime = :portable, gradient = :q)` also emits a
value-and-gradient entry, `int name_gradient(<inputs>, T* value, T*
q_gradient)`, beside the unchanged `name`. `gradient` names one HAVE port or
an ordered tuple of them; their derivatives follow in that order. The entry
returns the primal's status, writes the value and the derivatives, and on a
nonzero status leaves the value unchanged and every derivative zero. It asks
static Enzyme for the ordinary reverse derivative of the generated primal,
with the named ports active and everything else constant, so the source
compiles only with the Enzyme plugin (libEnzyme `d446e665` or later); the
maintained exporter's C needs none. When the kernel translates `loggamma`, the
source defines the `digamma` (and `digammaf`) that Enzyme's derivative of
`lgamma` calls, with internal linkage, from the Boost.Math translation of
`SpecialFunctions.digamma`. A consumer no longer writes its own
`__enzyme_autodiff` entry or `digamma`. The exception runtime and the
aggregate record ABI raise an error for `gradient`. See the C++ gradient
entries guide.

## 0.1.545

The maintained C++ exporter, `benchmark/cpp_export/export.py`, compiles for
WebAssembly. `--target wasm32-wasip1 --sysroot DIR` runs its pipeline (C++,
LLVM IR, Enzyme, `default<O2>`) for wasm32 against a wasi-sdk 34 sysroot and
writes the object `kernel.o` in place of llvm-cbe C, with the same IR, logs,
`kernel.h` and `manifest.json`. `--link NAME` also links the module `NAME`
with wasm-ld from that object and the caller's `--link-input` objects and
libraries, `--export` symbols and `--link-flag` arguments; the manifest
records each link input's SHA-256. The exporter refuses IR that declares or
calls `malloc`, `calloc`, `realloc` or `aligned_alloc` with another integer
width than the target's `size_t`, such as the `realloc(ptr, i64)` of Enzyme up
to `d446e665`, which a wasm32 link turns into traps, and names the Enzyme
plugin that introduced it. Without `--target`, the C export is byte-for-byte
unchanged. See `benchmark/cpp_export/README.md`.

## 0.1.544

`cpp_source` translates, in both runtimes, forms it refused before:

- Slices of vectors and matrices by colons and unit ranges (`a[:, j]`,
  `a[i, :]`, `a[2:end, 1:j]`, `a[:]`, `v[i:j]`): a fresh array holding a copy
  of the selected elements, with Julia's bounds checks (status 3).
- Comprehensions `[f(x) for x in xs]`, typed `T[...]` ones and two-iterator
  ones, which give a matrix, as runtime loops. A comprehension's kernel no
  longer needs a generated body: its recipe source is lowered, as
  `jax_source` lowers it. Filtered comprehensions and nested `for` clauses
  still raise `CppEmissionError`.
- `eltype(x)` and `typeof(x)`, which read the static type; `zero(a)` of a
  numerical vector or matrix; `size(v)` and `size(v, d)` of a vector.
- `UInt64` and `UInt32` scalars, inputs, outputs, vectors and literals.
  Arithmetic wraps as in Julia, signed-unsigned comparisons compare values,
  and `>>>`, `rem` (`a % b`, `x % T`), `unsigned` and `signed` are
  translated. `<<`, `>>`, `div`, `isodd`, `iseven`, `oftype`, `abs`, `min`,
  `max`, `ifelse`, `zero`, `one`, `inv` and `float` take unsigned operands.
  `div`, `rem`, `min` and `max` of a signed and an unsigned integer raise
  `CppEmissionError`; checked conversions such as `UInt64(a)` are an
  `InexactError` when the value does not fit. `random_fold`,
  `random_uniform` and the draws built on them take `UInt64` and `UInt32`
  keys and counters, read as their bits as natively.

Comparisons of a 64-bit integer with a float, or of a 32-bit integer with a
`Float32`, compare values in both runtimes, as Julia's do. Before, C++
rounded the integer to the float first, so `typemax(Int64) < 2.0^63` was
false and `typemax(Int64) == 2.0^63` true. Integer literals the float holds
exactly, such as the `0` in `x > 0`, keep the plain comparison.

## 0.1.543

The portable C++ runtime (`cpp_source(...; runtime=:portable)`) holds an array
it returns, or hands to a kernel that writes a copy, once instead of two or
three times. Values are unchanged.

- The record ABI publishes an array result the call allocated straight from
  that storage. It copies only a result that reads an input, before any
  output is written, so an output buffer may still reuse an input buffer.
- Storage that only one name holds is handed over at that name's last read.
  Such storage is a fresh allocation like `zeros(n)` or a `copy`, held by a
  computed argument, a local assigned once and read once, or a plan value one
  recipe reads. A kernel, authored source, `copy` or `identity` takes it, and
  `copy` of it returns the storage itself. A kernel that copies a fresh
  workspace before writing it in place, as a resolved method's segment does,
  now writes the caller's allocation.

A name read again, read in a loop or closure that its value comes from
outside of, or passed to a loop body, an ODE right-hand side or a branch keeps
its copy (`docs/src/cpp-translations.md`). On a toy kernel that fills
`zeros(n)` through a sub-kernel and returns it, the call's peak allocation
falls from 24 to 8 bytes per element.

## 0.1.542

New exports draw random numbers inside kernels as pure functions of a 64-bit
key and a 64-bit counter: `random_uniform(key, counter)` on (0, 1),
`random_normal`, `random_bool`, the vector fills `random_uniforms(key, start,
n)` and `random_normals`, and `random_fold(key, data)`, which derives a key
for a label such as a chain or a transition. Each draw is one Threefry2x32-20
block (Random123.jl natively, a new dependency); the normal is AS 241's
inverse distribution function of the uniform. `cpp_source` emits Random123's
block with its BSD notice in both runtimes, and `jax_source` calls JAX's
`threefry_2x32`, so both return the native folds, uniforms and Bools bit for
bit. C++ normals are bit for bit when compiled with `-ffp-contract=off`
(GCC and Clang fuse multiply-adds by default on targets that have them),
except where the math library's `log` and `sqrt` round differently; JAX
normals agree to rounding, since XLA fuses multiply-adds. A JAX fill's length must be known when JAX traces, a
`float_type = Float32` JAX module rejects the draws, and `js_source` does not
translate them yet. See the new guide page Random draws.

## 0.1.541

`cpp_source` derivative-rule calls in one generated C++ function write their
results to one slot per result type (`rk_rule_result_double`,
`rk_rule_result_float`), declared at the top of the function, instead of a
local per call. Static Enzyme hands the slot to the rule's reverse pass, so
where it differentiates the function in split mode (a portable export whose
caller reads the status) it keeps the slot on the heap until the reverse: one
`malloc` per gradient for the function, where it was one per call site. On
EpiNow2's count-normaliser density, with 28 rule calls in its split-mode
export, a gradient makes 25 fewer `malloc` calls, now fewer than without the
registrations, and takes 1 to 5% less time; values and gradients are
bit-identical. The generated functions' C ABI is unchanged.

## 0.1.540

Repairs of behaviour that regressed with 0.1.442, 0.1.443 and 0.1.448.

A value named `pop` or `inline` that depends on an earlier plate no longer
throws `UndefVarError: pop not defined`. The names that a plate loop's
`@inbounds` and `:meta` markers spell were taken for reads of that plate,
which then ran before the value was bound. RKPPL models that draw
`pop ~ design_effects(Xm, 2)` hit this.

A dotted literal power in a cell, such as `sum(eta[r2[k]] .^ 2)`, is read by
row again. Since 0.1.443 it keeps Julia's lowering
`broadcasted(literal_pow, ^, x, Val(n))`, whose `^` and `Val(n)` were taken
for row reads, so the cell had no row labels.

Bound least-squares statistics apply to RKPPL's Normal regressions again.
A residual written through unit coefficients, `1.0 * y + -1.0 * mu` (RKPPL's
`Float64` port adapters), is read as `y - mu`, which it equals exactly, so
`y .~ Normal.(a .+ b .* x, sigma)` takes the statistics again. Weighted
least squares again reads undeclared and abstractly declared cells
(`y::AbstractVector{Float64}`) at their run-time types: it binds a fit only
for native `Float64` arrays and otherwise runs the authored rows with their
checks.

The rows that a bound-statistics region keeps are prepared at binding, like a
plate outside a region. This is the arm that answers when a binding's
statistics are not usable or a call's scale is refused. A cell value computed
from bound data alone, such as RKPPL's `1.0 * y`, is cached per row, and its
checks are decided once instead of on every call. Every binding gets the
cache, so the prepared type still does not follow the bound values. A binding
with refused statistics then runs its rows as the same binding does without
statistics, except that a region's rows are not grouped where they repeat.

The plan does not try least-squares statistics for a location whose design
has dependent columns in every binding. These are two terms whose columns are
proportional whatever the data: a global intercept beside group intercepts
(`a .+ b .* x .+ z[group]`), or a slope beside the groups' slopes on the same
column (`b .* x .+ w[group] .* x`). Their statistics were refused at every
binding. Such a plate stays an ordinary plate: no fit at binding, and rows that
repeat are visited once per distinct row. `b .* x .+ z[group]` keeps its
statistics. A predictor read through a design matrix, and columns that only
some data make dependent, are decided by the binding as before.

A plate's runtime guard emits its type queries in plan order, as it already
emitted its terms. Their order no longer depends on value-ID hashes, so a
program built twice compiles once.

The generated plate reverse (`with_plate_reverse(true)`) takes its rule again
in these cases:

- a summed plate ending in `_plate_finish_total`, also where it sums the
  totals of plates nested in its cells;
- a one-argument `_native_exp`, differentiated as `exp`;
- an ordinary loop over a plate's owned cells, with an unrebound coordinate;
- a cell whose arithmetic keeps an `identity` call from a checked source
  boundary, both in the vectorized cell schedule and in a quotient's range
  proof.

The rule chooses its schedule (one pass or two, and its tape) by a branch
plate's unswitched arms. The per-cell branch kept beside them since 0.1.494,
which runs only where the condition is not proved invariant, no longer makes
a likelihood such as `y .~ Normal.(a .+ x .+ sd .* z[group], sigma)` tape
every entry of its gathered operand in one pass when there are more groups
than rows.

`plate_reverse_report` names the checked arm of a type-guarded plate
(`_PR_CHECKED_ARM`) and leaves that arm to the backend. That arm runs only for
argument types that a rule's `Float64` schedule never covers.

A gather through an existing view, such as `view(x, 2:n)[rows]`, keeps that
view as its parent instead of allocating a flattened index vector. A
partitioned plate's footprint kernel prunes unused density work inside the
conditional arms it keeps for row bookkeeping. Arms that write through aliases
stay whole.

Since 0.1.526 a plate inside another plate's cell takes the type-guarded loop
on the same proof as a top-level plate. Native Enzyme reverse over such a plate
whose outer cells run over tuple groups needs the Enzyme dogfood repair
`:return_type_results` (`Enzyme.require_dogfood_repairs`). Measured on Julia
1.10.12: earlier dogfood raised `EnzymeRuntimeActivityError` there, and dogfood
`93fe0bca` with libEnzyme `9b12ed29` passes.
`benchmark/repro_enzyme_nested_type_inference.jl` reproduces the case without
ReactiveKernels. The nested-plate tests count the loops of each type guard's
checked arm, the program as authored.

## 0.1.539

`cpp_source`'s checked conversion of a `Float64` or `Float32` to `Int64`,
`Int32` or `Bool` compares in the source type instead of `long double`.
Results are unchanged: the bounds are 0, 2 or powers of two, exact in either
type. Exported to C through LLVM on x86_64, the `long double` became
`x86_fp80`, which llvm-cbe writes with x87 constant bytes and rounds with
`truncf`. That C reported a spurious inexact conversion (portable status 7)
for an integer above 2^24 that `float` cannot hold, on every platform, and
for 0 where `long double` has 64 bits (Apple Silicon, MSVC).
`benchmark/cpp_export/export.py` now refuses IR that uses a long double type
and names its functions.

## 0.1.538

`cpp_source` derivative-rule adapters whose reverse reads two or more
`Float64`/`Float32` scalars return them to static Enzyme as a struct by value,
instead of one `malloc` in the augmented forward and one `free` in the
reverse on every rule call of every gradient. This covers
`rk_affine_logistic` and the incomplete-gamma tail rules. On a sum of
`rk_affine_logistic`, a gradient allocates nothing of the adapter's own and
runs 3.9 times as fast as with the heap tape at n = 1000, and about twice as
fast as ordinary Enzyme. In the portable runtime, a failed augmented forward
returns a zero struct, and its reverse returns at once, giving an exact zero
gradient. Rules with a vector or integer residual keep the heap tape, with
unchanged code.

- **Breaking:** compiling such an export with static Enzyme needs libEnzyme
  `d446e665` (native `dogfood` line) or later. Earlier builds stop `opt`
  (Enzyme snag `static-c-custom-1a9b45fd`; `9b12ed29` traps on two doubles
  and aborts on three). Rebuild the `LLVMEnzyme` plugin from `dogfood` at
  `d446e665` or later.

## 0.1.537

A dotted literal power such as `x .^ 2` allocates nothing under
`prepare_nonallocating`. Julia lowers it to `broadcasted(literal_pow, ^, x,
Val(2))`, and Base's `broadcastable` holds `^` and `Val(2)` in two mutable
`Ref`s that escaped into the step's broadcast: 16 B each time the power ran,
so inside a scan at every step. The program now holds each function or
literal `Val` operand of a broadcast in an immutable zero-dimensional array,
which broadcasts as `Ref` does. HmmGaussian and HmmExample in
ReactiveKernelsPPLExamples allocated 16 B per scan step and now allocate
nothing at any length. Values and gradients equal those of `prepare`, and the
stable rewrite of `exp(x)^k` still applies.

## 0.1.536

`cpp_source(...; runtime = :portable)` frees a loop iteration's temporary
arrays when the next iteration begins and after the loop, keeping the arrays
that locals assigned in the loop still hold. Peak storage of one call then
follows the arrays one iteration keeps live instead of growing with the
iteration count. This covers authored `while` and `for` loops, scans, plates,
generator reductions and broadcast element loops. Before, every array a loop
allocated stayed allocated until the call returned: a `while` loop rebinding a
1000-element vector held 8 MB after 1000 iterations, where it now holds three
such vectors (24 KB), and an emitted NUTS transition kept every visited leaf's
vectors. Values are unchanged, and each iteration still allocates its new
arrays.

## 0.1.535

`rk_affine_logistic(lo, hi, u)` takes bounds of any real type, integers
included, with the same `Float64` value and partials as the equal `Float64`
bounds. Since 0.1.442 its declared argument check refused an integer bound
(`MethodError` for `_AuthoredInputCheck{Float64, :lo}`), which broke
ReactiveKernelsPPL's interval transform for integer data bounds such as
`truncated(Normal(a, s), lo, hi)` with `lo = 0`.

## 0.1.534

Native Enzyme reverse differentiates a lower Cholesky factorization of a
constant matrix again, such as an `MvNormal` with a sampled mean and a
covariance given as data or as a literal (`Diagonal(ones(k))`). Since 0.1.503,
which delegated the factorization to `LinearAlgebra.cholesky!`, preparing such
a gradient with `AutoEnzyme(; mode = Enzyme.Reverse)` failed with
`EnzymeRuntimeActivityError` in `_copy_cholesky!`; values were unaffected.

## 0.1.533

`cpp_source` declares a local first assigned in the arms of a conditional
before that conditional, so a read after it resolves as in Julia, where `if`
opens no scope. Every arm that completes must assign it one type; an arm that
throws, or a statement arm that ends in `return`, `break` or `continue`, need
not. The arms then assign that storage, as they assign a local assigned before
the conditional. This holds for statement `if`/`elseif`/`else` chains,
conditional expressions, nested conditionals and conditionals in loop bodies.
In the portable runtime, an arm that keeps a borrowed vector and one that
allocates share a borrowed local. Such reads raised `CppEmissionError:
unresolved name`; ReactiveKernelMethods' portable NUTS transition assigns its
trajectory endpoints this way (snag `portable-c-if-ar-4082ee78`). A read after
the conditional of a local that some completing path leaves unassigned, where
Julia raises `UndefVarError`, raises `CppEmissionError` saying so. So does a
local assigned in the right operand of `&&` or `||`, and one the arms assign
different types. The exception runtime does not yet declare a local that one
arm borrows and another allocates.

Assigning a borrowed array, such as a vector argument, to a local that holds an
owned array now rebinds the local as in Julia: the local stores a copy, so the
input is never written through it. The emitted C++ assigned a borrowed view to
owned storage and did not compile in either runtime (the co-report on the same
snag; ReactiveKernelMethods' NUTS stores the caller's position and supplied
momentum in workspaces it allocated). The local's value then counts as
borrowed, so writing it raises `CppEmissionError` as writing the input does,
also after a conditional or loop on some path through which it may have been
assigned the input; assigning it an owned array makes it writable again. Each
such assignment allocates its copy, released when the call returns. In the
exception runtime, assigning an owned array to a local that holds a borrowed
one, which also did not compile, raises `CppEmissionError`.

A kernel called inside another that rebinds its array parameter now leaves the
caller's local alone, as Julia does. The emitted parameter was a reference to
the caller's local, so the caller read the helper's new value afterwards (in
both runtimes, already when the new value was owned). Such a parameter now
has storage of its own. In the exception runtime that storage copies an owned
vector, which Julia shares with the caller, so writing the parameter raises
`CppEmissionError`. The C++ locals documentation moved to the Locals section of
the C++ translations guide.

## 0.1.532

`cpp_source` rule adapters no longer allocate a tape when their reverse reads
at most one scalar. The augmented forward of a `derivative_rule` or
`scalar_derivative_rule` call returns its reverse's residuals to static Enzyme
as the tape, and Enzyme keeps a returned value in its own caches: a rule whose
reverse reads no residual now has no tape, and one whose reverse reads a
single `Float64` or `Float32` scalar returns it by value. Each call used to copy
its residuals into a heap block that the reverse freed, one `malloc`/`free`
pair per call per gradient (snag `cpp-rule-adapter-613f32ed`). Of the six
rules that snag names, `rk_log1pexp`, `logrising` and the `loggamma` of
ReactiveKernelsDistributionKernels read one scalar. On a sum of `rk_log1pexp`
over a vector the gradient now runs as fast as ordinary static Enzyme instead
of 1.6 to 2 times as slow (`benchmark/cpp_export/enzyme_custom_rules/README.md`).
Any other set of residuals, such as the three partials of `rk_affine_logistic`
and of each incomplete gamma tail, keeps the heap block: static Enzyme does
not yet accept a struct of scalars as the tape of a function returning `void`
(Enzyme snag `static-c-custom-1a9b45fd`). In the portable runtime a failed
augmented forward returns a zero tape, and its reverse returns at once on the
caller's error status, so the reverse never runs on that tape.

## 0.1.531

- `rk_ode_bdf_tol` and `rk_ode_rk45_tol` differentiate the floating values
  their RHS captures. Before, an RHS closure such as `(t, u) -> -p[1] .* u`
  evaluated correctly, but ordinary Enzyme Reverse gave its captured `p` a
  zero gradient (`0.0` where the analytic derivative is
  `-0.8243611679791535`): the library's forward sensitivities differentiate
  only the initial state and the parameter vector, and the adapter packed only
  `args` into that vector. It now packs every floating value the RHS reads,
  in `args` or in the fields of `f` (a closure's captured variables, nested
  closures, `Core.Box`es of reassigned variables, named tuples, arrays of
  such values, and structs whose type parameters are their fields' declared
  types), and rebuilds `f` and `args` from the packed values at each RHS
  evaluation, around dual numbers in the sensitivity solve. Values and
  gradients of RHS functions that capture nothing are unchanged. Captured
  floating data counts toward the gradient's dual solves, as `args` data does.
  `args` accepts the same values as captures.
- **Breaking** for code that differentiates an RHS capturing floating data
  in a type that cannot hold a dual number, such as a struct with a `Float64`
  field: its value is evaluated as before, but its gradient now throws
  `ArgumentError` instead of silently dropping that data's derivative. Pass
  those values in `args` as floating scalars, arrays, tuples or named tuples,
  or capture those values themselves. With registered Enzyme 0.13.221 the
  `rk_ode_rk45_tol` gradient raises Enzyme's `MixedReturnException` there
  instead.
- **Breaking** with registered Enzyme (0.13.221 measured) on Julia 1.10: an
  `rk_ode_bdf_tol` gradient whose RHS reads an integer array beside floating
  data, such as `args` holding `(rates = rates, order = [2, 1])` or a closure
  capturing such a table, raises `EnzymeRuntimeActivityError` (static
  activity: a `Vector{Int}` reloaded from a constant slot meets active
  data; Enzyme snag `registered-enzym-dfd26381`). 0.1.530 and earlier
  differentiated the `args` form. Enzyme's `dogfood` line differentiates both, measured at
  `8d569e33` with its declared libEnzyme build. Measured cold in a fresh
  process, `rk_ode_rk45_tol` raises the same error with registered Enzyme
  0.13.221 (an earlier statement here that it differentiates both with
  either Enzyme was wrong).

## 0.1.530

A plate whose cells return arrays prepares type stable when its cell program
has 32 or more steps. Each new shape of cell takes fresh tables over the cell
kernel's slots, and that slot tuple was built with Base's `map`, which infers
an abstract `Tuple` from 32 entries: the plate's driver then stored the tables
with a call dispatched at run time, and `prepare_nonallocating` with
`type_stability = :error` (as RKPPL's `prepare_sampler` and BRM's
`rk_logdensity_problem` run it) refused the program with a
`TypeInstabilityError` naming `_nested_plate_group`. Bruno's joint PK/QT model
with an area-exposure endpoint block was refused so (snag
`nested-plate-gro-76366d45`). The tables, a nested cell's slots, the reuse of
a tuple or NamedTuple cell result and the buffer check of a tuple slot are now
mapped one entry at a time, unrolled over the program's structure; values are
unchanged.

## 0.1.529

`prepare_nonallocating` refills the buffers of an authored `scan`'s step as
the scan advances. The arrays a step builds, such as a carry computed by a
dotted call, were allocated afresh at every step, so a scan allocated in
proportion to its length. HmmDrive0 in ReactiveKernelsPPLExamples allocated
213,408 B per warm call over 416 steps and now allocates 400 B at any length:
the model's five vector literals outside its scan. Values and gradients equal
those of `prepare`.

- Each array a step builds keeps one buffer across steps. The carry alternates
  between two, since a step reads the previous carry while it writes the next.
- A step whose value outlives its iteration still allocates at every step: an
  array output the scan collects, or a carry that holds its previous value
  beside the new one. So does every array of a step that contains another loop
  or a plate.
- `logsumexp(x; dims)` fills buffers of its own, by LogExpFunctions' own two
  stages: its one-pass reduction, then `first(r) + log1p(last(r))`. Its value
  is bit for bit the package's. A `vec` of a step's buffer reuses its header
  inside a scan, as it does outside one.
- A dotted literal power such as `x .^ 2` still allocates 16 B each time it
  runs, so inside a scan it allocates at every step (HmmExample and
  HmmGaussian: 16 B per step).
- The gradient of a non-allocating kernel (`prepare_ad`) runs the same steps.
  A step inside the scan that reads a value the scan assigns is never folded
  to one step's value, even when that value derives from constants only.

## 0.1.528

`jax_source` with `plate_layout = :padded` sums an observation plate over
per-subject rows as one map over the observed entries
(`_rk_padded_row_sums`) when it reads location or scale rows that another
plate computed and that it selects by its own indices: an earlier plate
computes `loc[i]` for every subject, and the observation plate, over another
column's indices (`for i in eachindex(g)`), reads `loc[i]`. Such a plate ran
as a map over every selected subject's padded row: the module gathered each
computed column into a block of selected subjects by longest row, mapped the
cell over it, and built the block's cotangent in the gradient. The row sum
now reads each such column from the value it was selected from, through the
prepared row indices, so neither the block nor its cotangent is built. The
rows of such a column are also resolved when the plate that computed them
reads another plate's computed rows whole (`m[i] = mu[i] .+ e[i]`), reads
the rows of its own cell locals (`c = …; m = mu[i] .+ c`), or passes them on
under other indices (`loc[i] = m[i]`); a ragged row sum's proof of its row
lengths reads them so too. Data whose selection is out of range still raise
`DimensionMismatch` when the function runs.

Where the selected subjects' longest response row was shorter than the
longest computed row (an observation plate over some of the subjects), the
map raised `ValueError: Incompatible shapes for broadcasting` in Python. The
row sum gives Julia's value and gradient for such data. Under
`plate_layout = :groups` such a plate is still mapped so, and still raises.
Otherwise the emitted values and gradients are unchanged.

## 0.1.527

A probability defined with its predictor written inline,
`p = logistic(a + b * x)`, read by `log(p)` and `log(1 - p)` in a plate cell
or a kernel, now gives the exact value where it gave `NaN` or `-Inf`: from a
predictor of about 37, `1 - p` rounds to zero. The same definition with the
predictor on a line of its own (`eta = a + b * x; p = logistic(eta)`) was
already exact, and the inline spelling now gets the same stable forms. The
written logistic `1 / (1 + exp(w))`, read by `log` and `log1p(-p)`, takes its
stable form for any exponent `w`, not only an inline `exp(-u)`:
`v = -u; p = 1 / (1 + exp(v))` and `1 / (1 + exp(2u))` were `-Inf` from about
`|u| = 750`. Values that were finite are unchanged.

`softmax(x; dims=1)` of a dense `Float64` or `Float32` matrix takes one
exponential pass over the whole output at every row count. Only 4-row
matrices took it before. Over 2 to 64 rows the value is 1.1 to 3 times
faster, and the reverse gradient takes the same time as before, apart from
a million entries in `Float64`, where it is up to 22 % slower, as the 4-row
shape already was (`benchmark/near_miss/softmax_rows.jl`). Values and
gradients are unchanged.

## 0.1.526

Native lowering composes nonescaping array expressions through concrete array
argument declarations without allocating the represented dense arrays. The
checks retain the authored types and report the original dense arguments on
failure. Queries and user-defined checks still observe the authored storage.
Checked fills retain a concrete representation when composed together, including
empty shapes; invalid dimensions still raise Base's original exception.

Plate composition recognizes numerical cell results and collected loop indices,
including gathers through those indices. Computed formal checks retain their
ordering while native array views supply element-type evidence for guarded
loops. These restore repeated-cell reductions and vectorized likelihood loops
without changing the ordinary Enzyme reverse path. Collected `eachindex`
iterators count as axes even for a zero-dimensional Cartesian iterator; if its
cell returns a collection, composition passes that collection as the cell value.

## 0.1.525

`jax_source` modules trace a scalar index into an empty axis in code the
module may never run: the body of a loop whose number of steps is data (a
range with a data end, a padded or prepared-end range, a `while` loop with a
data test), and an arm of a branch on data. JAX traces such a body even when
the loop takes no step, and both arms of a `jax.lax.cond`, and a scalar index
into an axis of size zero raised `IndexError` while tracing, although Julia
runs no such access. RKPPL's LKJ weight loop over an empty packed vector
under `jax.jit(jax.value_and_grad(...))` with a device-valued dimension
failed so (snag `jax-gradient-fix-0ed7a8f5`). There, a plain array read or
written by scalar indices is decided while JAX traces the one shape it
compiles for: where those axes have entries it is the access emitted before;
where one is empty, a write leaves the array unchanged, a read is a zero of
its shape, and either raises `BoundsError: attempt to access an empty axis`
wherever the module runs it, masked by the data guards it runs under, as a
traced `throw` is. A loop over an empty vector with a data end therefore
returns its initial carry, with an empty gradient, and one that takes a step
raises as Julia's does. Code that runs wherever the module runs keeps its
plain access, and so do padded, ragged and record arrays and gathers by index
arrays. A bare `throw` in such a loop body still raises while tracing.

## 0.1.524

`prepare_nonallocating` gives a concretely typed buffer to two kinds of step
that kept an untyped (`Ref{Any}`) cache slot, whose result the prepared
program then read back through dynamic dispatch:

- a dotted call that reads a type as a value, such as
  `log.(max.(x, floatmin(Float64)))` (DistributionKernels' Dirichlet log
  density) or `Float64.(c .>= r)`. The type was typed as `DataType` rather
  than `Type{Float64}`, so the broadcast's result type was not inferred;
- a dotted call in the first step of a `scan` that the native lowering runs
  before its loop (when the step changes the carry's type, or its output type
  is not inferred), reading the scan's carry or sequence element.

The non-allocating programs of nine ReactiveKernelsPPLExamples ports
(Covid19Imperial, DogsNonhierarchical, HierarchicalGP, HmmDrive0, HmmDrive1,
HmmExample, HmmGaussian, IohmmReg and NormalMixtureK) and of the sampler's
simplex-column and simplex-row models had such slots. The 0.1.519 check
warned about each of them by default and refused it under
`type_stability = :error`; they now read no value back untyped and pass it.
A scan's steps still allocate the arrays they build, as in an ordinary
`prepare` kernel.

## 0.1.523

`cpp_source` translates `LinearAlgebra.dot` of real vectors, a matrix times a
vector, `transpose(p) * m` and `p' * m` of a real vector (read through `vec`),
integer `<<`, `>>` and `div`, `isodd`, `iseven`, scalar `oftype`, and
`LogExpFunctions.log1pexp` and `logaddexp`, each with Julia's semantics, in
both runtimes where their types are supported (matrix inputs need
`runtime=:portable`). Previously each raised `CppEmissionError`, except
`m * p`, which emitted C++ that did not compile. So did vector sums,
differences, negation and scaling by a number: these now emit loops with a
length check (status 1). Other arithmetic with an array operand, such as a
matrix product, raises `CppEmissionError` instead. `logaddexp` follows
LogExpFunctions' dogfood branch, whose derivative at a finite tie is
(1/2, 1/2).

## 0.1.522

Portable `cpp_source` supports concrete numerical tuple and named-tuple inputs
and outputs, dense matrices, and multiple WANTs through generated C records.
`cpp_header` exposes the matching declarations; the maintained C exporter retains
them as `kernel.h`. Existing scalar/vector-only signatures are unchanged.
Aggregate output publication validates every destination and stages array values
before writing, permitting input-buffer reuse and preserving all outputs on failure.
Tuple fields retain array ownership independently. Matrix allocation, copy and
indexed writes share storage support with the ODE emitter and keep dimensions at runtime.
Ordinary Enzyme reverse through a record call, guards included, needs native
Enzyme `2d4e6132` or later; earlier builds stop with `Illegal updateAnalysis`.

## 0.1.521

A typed kernel reached through another kernel's call keeps its argument
check, in a plate cell or not. When `outer` calls `middle`, which passes a
computed value to `inner(x::Matrix{Float64})`, a value outside the declared
type now raises the same `MethodError` as a direct `inner` call, also for an
empty array and for each active cell of a plate. Previously that second splice
merged the call's checked result with `inner`'s own result, so the plan computed
it without the check and accepted, for example, a `Matrix{Float32}`. Accepted
values, derivatives and empty plates are unchanged.

## 0.1.520

On Julia 1.12 and later, a plate cell whose `if` condition takes no operand
or two or more operands is compiled again. Since 0.1.502, which asks the
compiler whether such a condition can be evaluated once instead of per cell,
inference of that query failed with Julia's internal error "invalid
`given_argtypes` for `mi`", so the query, the cell program calling it and
that program's gradient ran uninferred in Julia's interpreter. Values were
correct, but preparing a gradient could take hours: the ReactiveKernelsPPL
port of PosteriorDB `low_dim_gauss_mix` did not finish preparing in 84
minutes and now prepares in two to three. Julia 1.10 and 1.11 were not
affected.

## 0.1.519

`prepare_nonallocating` checks the non-allocating program as `prepare` checks
its own: the types of its values and, at `type_stability_level = :rk` and
`:all`, its code. It takes the same `type_stability` and
`type_stability_level` keywords and preferences, so it warns by default and
refuses under `type_stability = :error`. RKPPL's default non-allocating
`prepare_sampler` is checked through it. Before, only the ordinary program was
checked, although the non-allocating one reads its values back from its
caches: two untyped cache reads once made every HMM emission cell dispatch at
run time while `type_stability = "error"` passed (snag
`default-non-allo-a0c23dd8`, repaired in 0.1.181). A kernel prepared with
exemplars is checked over their types, the only ones it accepts. Concretely
typed programs are unchanged; one whose code dispatches at run time now warns
or refuses as `prepare` already did for its ordinary program.

The check found one such call in ReactiveKernels itself: a nested
non-allocating plate hashed its cell's buffer shapes with a fold that infers
`Any` over the cell's differently typed slots, so storing each cell's hash
dispatched at run time. That fold is now unrolled.

## 0.1.518

On Julia 1.13, AD preparation keeps its documented behavior when evaluating
the prepared program at the exemplar throws: it warns with the original
exception and its source frames, and the preparation continues. Before, the
diagnostic itself threw `MethodError: no method matching
stacktrace(::Vector{Base.StackTraces.StackFrame})`, which failed the
preparation and hid the original exception (for example an Enzyme compilation
error). Julia 1.10 to 1.12 were not affected.

## 0.1.517

Nonallocating nested plates retain each cell's nested array contents when
equal-shaped cells reuse intermediate buffers. Previously, a later cell
could overwrite an earlier cell's returned arrays, changing both values and
gradients, including densities prepared by ReactiveKernelsPPL. Repeated calls
reuse the independently owned arrays; AD caches also own their nested results.

## 0.1.516

Derivative warnings and refusals (`type_stability` at `:all`, `ad_allocations`)
name the callers of a function Enzyme differentiates on its own. Before, a
finding inside such a function called from several places listed source lines
only up to that function, so a refusal did not say which statement reached it.
Where the loaded Enzyme has the dogfood repair `derivative_report_call_sites`,
the message now lists the finding's call sites under its frames, nested, each
with its own source lines (an `@noinline` helper called from statements `u`
and `w` names `rk:u:1` and `rk:w:1`). Call sites Enzyme shares between sites
print once. With any other Enzyme the messages are unchanged. The
`ADDerivativeReport` docstring and the AD guide describe a finding's
`call_sites` and `Enzyme.call_chains`.

## 0.1.515

The type-stability audit follows a `Dict`'s lazy `get!` default callback.
At the default `type_stability_level = :all`, this reports dynamic dispatch
inside client functions reached through serial shared cells, even when their
return types are concrete. Previously Julia's `get!` boundary hid those calls.
Preparation still warns by default; `type_stability = :error` refuses them.
The `:rk` and `:values` scopes and runtime dictionary lookups are unchanged.

## 0.1.514

`jax_source` translates character literals, comparisons and fixed-tuple
membership using Julia's packed UTF-8 `UInt32` storage. `prepare_data` accepts
single-character strings or packed `np.uint32` values, including arrays, so
character data can pass through ordinary JAX compilation and batching while
remaining distinct from strings and integers in Julia comparisons.

## 0.1.513

`prepare_nonallocating` retains owned destination buffers for traced indexed
updates that call `LogExpFunctions.logcosh`. Stable LKJ row-scale loops can
therefore reuse their factor and log-diagonal storage. Requires
LogExpFunctions 0.3.6 or the already supported 1.x versions.

## 0.1.512

`prepare_ad(...; type_stability = :error)` keeps captured prepared children’s
planning metadata out of the numerical operand boundary, avoiding spurious
`Vector{Value}` findings in ordinary and nonallocating calls. The children’s
numerical captures, including scalar-only captures, remain runtime operands;
lazy endpoint branches keep their evaluation and derivative behavior.

## 0.1.511

A prepared integer or `Bool` scalar that a `jax_source` module's functions
read only in arithmetic (`q * n`, `log(n + 1)`, `k * x`) is now a traced
value of its dtype in `prepare_data`'s result, no longer a `StaticInt`. One
jitted function serves every value; before, each new value retraced and
recompiled. A scalar any of the module's functions needs while tracing (a
size, a range or loop bound, an index, a branch or comparison, a helper's
argument, a plate's extent) stays a `StaticInt` for all of them. So does a
value `keep` names, which the caller reads outside the functions (RKPPL's
`dimension(prepared)` and `parameters(prepared)`), and a 64-bit integer in a
`float_type = Float32` module, where JAX would narrow a traced value to 32
bits. **Breaking:** a traced key reads as a NumPy scalar (`np.int64`,
`np.int32`, `np.uint8`, `np.bool_`), not a `StaticInt`; `int(...)` reads
both. Your own code that needs one while JAX traces, such as a size inside
your `jax.jit` step, should read it from the raw data or name it in `keep`.

## 0.1.510

`cpp_source` broadcasts supported scalar calls over scalars and vectors in kernels
and recorded helpers, including fused dots, singleton expansion and `Ref` operands.
Lengths remain runtime values. Both runtimes preserve element evaluation order
and lazy guards; portable failures preserve caller outputs and release temporary
storage through the existing call context.

## 0.1.509

Child kernel and object-endpoint calls in a recipe's `begin` block now read
the local values at their authored call position. A call after a loop that
reassigns its arguments observes the updated values, and calls before and after
an assignment retain their separate reads. These calls use the existing
in-place source lowering, retaining runtime loops and lazy branches for native
execution and C++, JavaScript and JAX emission. A plate's outer graph block
continues to declare independently planned recipes.

## 0.1.508

A JAX gather by a `Bool` mask (`x[mask]`, `x[x .> c]`) no longer raises
`BoundsError: index outside selected row` when the mask selects a vector's
first entry. The selected-row check of 0.1.497 compared the mask's zero-based
positions as one-based indices; it now checks them against the row length
as zero-based positions. Integer index vectors keep their one-based check.

## 0.1.507

Kernel endpoint bodies now accept statement-level `@recipe` metadata. The
endpoint lowering preserves the statement parser's macro form, so `cost`,
`cse_key` and `effectful` reach the graph and planner as they do at kernel
top level.

## 0.1.506

`jax_source` preserves traceability when a nested expression converts a
constant to a concrete numeric type, including Float32 `oftype(x, -Inf)`
inside `ifelse`. Static conversions use host operations; conversions of
runtime values stay in JAX. This prevents a NumPy scalar constructor from
receiving a tracer during JIT compilation.

## 0.1.505

`cpp_source` translates authored `throw` of `ArgumentError`,
`DimensionMismatch`, `DomainError`, `OverflowError`, `ErrorException`, and
`AssertionError`, plus `error(message)`. Error guards retain lazy selection,
argument evaluation order and early loop exits. The portable runtime uses
its call-local status channel and leaves output buffers unchanged on failure;
status 10 identifies authored generic and assertion failures. The default
runtime throws standard C++ exceptions for an embedding wrapper to catch.

## 0.1.504

Native position batching accepts array-valued members, including ragged and
empty inner arrays. Outputs retain their outer axes and gain the trailing
position axis, so they can be supplied directly to a batched HAVE port.
Nested output storage owns its member arrays independently of inputs and other
positions, including with reusable buffers and native scheduling. The outer
shape and element type still agree across positions; inner shapes remain
runtime data.

## 0.1.503

`rk_cholesky_lower` delegates factorization to `LinearAlgebra.cholesky!`
on owned storage. Its Float64 lower-triangular result, zero upper storage,
lower-triangle input convention and invalid-pivot exceptions are unchanged.
The internal element-preserving matrix adapter also has a JAX translation,
for RKPPL's covariance and scale factorizations.

## 0.1.502

The native shared-branch optimization for authored plates no longer assumes
that a predicate over shared operands returns the same answer at every row.
Its compiled call selects the shared branch traversal only when Julia proves
the actual condition invariant and safe to move. A pure condition that can
throw may move from cell entry when the preceding input reads are proven
effect-free and nonthrowing; otherwise each cell evaluates it in place.
Alternating predicates and exceptions on later calls now match scalar Julia.
The proof follows the concrete call signature and is invalidated when a
relevant method changes. Per-cell branch expansion also preserves the original
argument reads before the condition.

## 0.1.501

`jax_source` folds `sum` and `prod` of a fixed-length tuple, with or without a
mapped function and `init`, in Julia's order from `init`: an empty tuple
(`sum((); init = 0.0)`, an empty trailing Vararg) gives `init` instead of
failing to emit, and small integers widen as Julia's `add_sum` and `mul_prod`
widen them instead of overflowing. `prod(f, t)` of such a tuple translates.

## 0.1.500

Distinct requested HAVE names retain their positional arguments when structural
common-subexpression elimination aliases them. Supplied aliases must be the same
object or have the same type and be `isequal`; conflicts identify both names.
Binding, preparation caches and batching retain the individual slots, while
named AD selectors refer to the shared mathematical input. The source graph is
unchanged. Binding any alias fixes the shared value for differentiation.
JavaScript, JAX and C++ emit runtime consistency checks for supported
numeric inputs.

**Breaking:** readers requested with multiple names for one graph value now
accept an argument for each distinct name, in requested order. Supply equal
values for those names, or request only the one input you intend to supply.

## 0.1.499

JavaScript matrix, vector, dot and outer products preserve Julia's scalar
Bool multiplication, including strong zeros for nonfinite values and signed
zeros. Strided Float64 matrix products retain Julia's prior promotion of a
`Vector{Bool}`; `BitVector` products retain generic Bool multiplication.
Ordinary numeric product loops are unchanged.

## 0.1.498

Graphs can retain data-prefix caches for individual binding owners without
keeping those owners alive. Discarding a graph releases its binding caches;
the shared, value-independent preparation cache keeps its existing behavior.

## 0.1.497

JAX integer and Bool constructors, broadcasts and array stores check exactness
and report `InexactError`, including signed/unsigned bounds. Selected padded
row gathers check active column indices against the row's logical length;
padding and inactive cells remain silent. `jax_source(spec)` without `want`
or `functions` selects the kernel's declared outputs.

## 0.1.496

Position-batched readers preserve default and keyword argument signatures
without checking whole batches against scalar declarations. Batched ports
retain the scalar kernel's per-position checks, while shared ports retain
their ordinary declaration checks. This covers `replica`, `vectorize`,
`prepare_batched`, borrowed and scheduled readers, and `prepare_into`.

## 0.1.495

JAX `first`, `last` and scalar indexing select whole records from a plate,
including nested records. Reads preserve each field's logical lengths;
`last` and `end` use the record table's logical axis when it is padded.

Vector literals with vector elements retain their Julia nesting for helper
dispatch. Their row lengths travel with the stacked values through plates,
so subsequent nested helpers and writes see the same structure as Julia.

## 0.1.494

`jax_source` keeps ragged lane sums when an inner observation plate reads
one scalar per outer row, including a scalar captured from that row. Bound
scalar columns can decide the lane branches alongside ragged data. Scalar
columns broadcast over outer rows without constraining inner row lengths;
an empty outer axis skips even an incompatible inner data row.

This also keeps censored ReactiveKernelsPPL observations on the lane path
with an ordinary scalar scale and the named upper bound `Inf`. Emitted
source and trace bodies remain bounded as row counts and row lengths grow.

## 0.1.493

Cell factoring uses the types of bound inputs when composing producer plates.
Weighted observations of joint cell latents now expose their gathered row
terms through intervening plates. The composition proof uses input types;
array lengths and values remain runtime data.

## 0.1.492

Nonallocating preparation retains the exact exponent type of a dotted literal
power when inferring its reusable buffers. These buffers no longer acquire an
`Any`-typed cache slot solely because inference saw `Val(::Int)` instead of the
literal's `Val{n}`. The emitted power call and its Julia dispatch are unchanged.

## 0.1.491

`jax_source` with `plate_layout = :padded` sums an observation plate over
per-subject rows as one map over the observed entries
(`_rk_padded_row_sums`), or one map per data branch pattern
(`_rk_ragged_lane_sum`), again in three cases that ran it as a map over every
subject's padded row instead since 0.1.443:

- a law call's authored-argument checks (`StudentT.(nu, loc, s)`). A static
  check (one decided while JAX traces, such as an argument's dtype) raises the
  same error in every row that reaches it, so it no longer keeps a plate in
  subject order; a check on the values still does;
- a scalar parameter in a dotted cell (`nu`), which ReactiveKernelsPPL passes
  as one value per row: each entry reads its row's;
- a plate over another column's indices (`for i in eachindex(Vc)`) that reads
  a ragged data column at them (`pk_lloq[i]`). `prepare_data` now gathers
  those rows, as `x[i]` does, where the functions gathered them before, so a
  censored term's branches are decided from data again.

The emitted values and gradients are unchanged.

## 0.1.490

Compiled reactive getters call shared dependency getters instead of copying
their ancestor expressions at every input occurrence. Repeated inputs and
reconvergent graphs no longer expand into an exponential getter body. Reads
retain lazy validity checks, frozen cut points, input evaluation order and
per-instance nonallocating buffers.

## 0.1.489

`cpp_source` generates static Enzyme reverse adapters for owned
`scalar_derivative_rule` and `derivative_rule` calls with scalar results.
The primal, augmented forward and reverse come from the rule's mathematical
graph. Incomplete-gamma rules carry their shape partial through the value's
loop instead of asking Enzyme to reverse that loop. Ordinary compilation
continues to call the primal. Forward AD continues to differentiate the primal;
no forward registration is emitted. Vector results remain unsupported.

SpecialFunctions' `digamma(::Float64)` translates through Boost.Math, including
its use in generated normalization rules. Such sources need Boost headers at
C++ compilation time; the emitted C retains the Boost license notice. The
C exporter runs Enzyme's `preserve-nvvm` pass before `enzyme`, so the generated
registrations take effect. Native gamma evaluation remains unchanged.

## 0.1.488

`compose(graphs...)` preserves structural-CSE equivalences when independent
fragments choose different canonical representatives. Opposite aliases no
longer form a cycle, and overlapping alias classes no longer lose an
equivalence through dictionary overwrite. Composition retains the original
value identities and producer alternatives without mutating its input graphs.

## 0.1.487

Rectangular collections of row values can be assembled with runtime width
and row count while retaining partition locality. The internal `_stack_rows`
operation exposes its numerical loop and a row method, so a partition reads
the selected producer cells before assembling them. Empty collections retain
their declared width. RKPPL uses this operation for matrix-valued definitions
written one row per plate cell.

## 0.1.486

`cpp_source` now emits a kernel whose loop calls another looping kernel,
including a law endpoint that calls a sibling endpoint inside a lazy branch.
This fixes EpiNow2's `gen_R` and `r` trajectory emission, which failed with
"the embedded prepared kernel for standardized is an execution copy whose
plan was discarded". Composed operations retain the source needed to recover
their embedded children; native execution copies still discard that metadata.
Nested loops keep their runtime bounds and branches keep their lazy behavior
in both C++ runtimes.

Typed integer rounding, `floor(T, x)` and `ceil(T, x)`, now uses the existing
rounding and checked integer-conversion operations. EpiNow2's growth trajectory
uses `floor(Int, x)`, which previously failed during emission with an argument
count error. Nonfinite or out-of-range results keep the integer-conversion
error (portable status 7).

## 0.1.485

JAX plates broadcast singleton axes of matching-rank mapped operands before
calling their cell with `vmap`. A one-element parameter vector multiplied by
an observation-length vector, such as `tau .* z[g]`, now repeats its element
as Julia does instead of failing with inconsistent mapped lengths. The same
mapping applies to matrix axes and record fields, and a scan reading a plate
cell uses those broadcast operands too. Empty broadcast domains retain their
shape without evaluating the cell; incompatible dimensions still raise.

## 0.1.484

`cpp_source` translates `rk_ode_rk45_tol` in both runtimes: Boost.odeint's
Dormand–Prince 5(4) solve with dense output, taking the steps Stan's
`ode_rk45_tol` takes. The emitted source includes
`<boost/numeric/odeint.hpp>` only when the kernel makes that call, so other
sources are unchanged and need no Boost headers. The right-hand side is a
recorded `@traceable` function, and state and output counts stay runtime
lengths. The result is the times-by-states matrix, which emitted code can now
read: `values[i, j]`, `values[k]`, `size`, `length`, `sum` and iteration.
Slices, writes, `copy` and a matrix WANT are not translated yet, and neither
is `rk_ode_bdf_tol`.

Values agree with native `DP5()` within the requested tolerances, and the two
runtimes agree with each other bit for bit. A failed solve throws
`rk_cpp::ode_solve_failure`, or returns the new status 9 in the portable
runtime; invalid arguments use the existing errors and statuses. The default
runtime makes Boost's `integrate_times` call. The portable runtime cannot,
because that call reports failure only by throwing: it carries the same loop
written over the same stepper.

On 2026-12-02, static Enzyme `71799732` and `1150858c` differentiate the
portable form with default options, and the differentiated code exports to C
through the patched llvm-cbe (`benchmark/cpp_export/ode_reverse.txt`). The
default runtime's gradient does not compile yet: Enzyme cannot deduce the type
of a copy inside Boost's stepper (Enzyme snag `static-plugin-ca-8de13dd2`).

## 0.1.483

A `@traceable` method can call a kernel-object endpoint, such as
`lognormal(a, b).logpdf(x)` or `standard_normal.logpdf(z)`, and a kernel its
module binds. The call is lowered where it is written, as in a lazy arm or a
loop of an `@kernel` body: the endpoint's recipes run at that position each
time the method reaches it. The native method, its `on_error = :ignore` twin
and the source recorded for `cpp_source`, `jax_source` and `js_source` all
carry that lowering. Before, the native method raised `ArgumentError: kernel
object :lognormal has 0 unbound kernel port(s), but received 2`, and the
source compilers reported a call without a translation. The object or kernel
is the one the module binds when the method is defined. Owner and endpoint
argument counts are checked at the definition, and each argument value must
have its port's declared type. A name the method binds keeps its own meaning.

Inside an `@kernel` body, a loop variable, generator variable, closure
parameter or `let` binding named as a kernel of the module is now that value.
`sum(square(x) for square in (sin, cos))` used to call the module's kernel
`square` on every iteration.

## 0.1.482

A positive scale with a restricted Student prior and a Normal likelihood now
keeps the native sampler value and ordinary reverse gradient finite when
`exp(u)` overflows. A guarded plate arm whose bound work has been cached keeps
its checked residual graph visible to stable rewrites. The pass follows local
definitions within that arm and rewrites division by a unit-scaled exponential,
including a lazy conditional denominator. The numerator still runs once before
the condition; inactive arms, local declarations and input checks stay in place.
The regression compares coordinates 710 and 800 to a BigFloat density and
analytic gradient, in both sampler allocation modes.


A Student-t or Cauchy kernel at an exponential reads its logarithm again in a
law RKPPL embeds in a plate cell: a half-Student prior on a positive vector,
`w .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)` with `w = exp.(u)`, computes
its kernel from `u` (`_rk_at_exp_std`), as RK 0.1.204 introduced, and no
longer through `exp` and `log1p`. Two things hid it from the stable rewrites:
the plate read `w`'s entries with Base's broadcast read (`_broadcast_getindex`
of `Broadcast.preprocess(nothing, broadcastable(w))`), which the pass now reads
through to the operand's entry in the same form, and the law computed its
parameters in each cell (`1.0 * nu`, RKPPL's Float64 port; literal location
and scale), which the parameter-only part computed once before the cells now
reads through.

## 0.1.481

Bound preparation accepts several names for one canonical graph value when
the supplied values have the same type and are `isequal`. The boundary binds
that value once, including aliases introduced by common-subexpression
elimination. Conflicting values still raise `ArgumentError`, on every binding
even when the prepared program is cached. This applies to `prepare`,
`prepare!` and direct `partial_evaluation`.

## 0.1.480

Cached bound preparation respects `RK_READONLY_SLICES` when exemplars
enable read-only slice lowering. Preparing the same graph with the setting
changed now selects the requested copying or in-place program instead of
reusing whichever was prepared first.

## 0.1.479

A partition plan holds a plate's row bookkeeping again when the plate's cells
fill a fresh output buffer. The authored plate loop finishes such a buffer with
`_plate_finish_output(marker, buffer)`, and the plan split read that call as
possibly returning the marker's storage. Writing the buffer then forced the
marker, and with it the label's lookup, its rows and their positions, into the
body of every call. A partition whose cells fill a buffer, such as a
whole-event `LogDensity` mixture, planned nothing, and `_pp_buffered_rows`
recomputed `_cell_canonical_rows` per call. The finish steps
(`_plate_finish_output`, `_plate_finish_total`) alias only the value the plate
filled, not their marker, so those rows are computed once per label, as RK
`94b5a3b4` intended.

## 0.1.478

The stable rewrites read a logarithm through a product with a literal one:
`log(1.0 * exp(u))` is computed as `u` and `log(1.0 * logistic(u))` as
`loglogistic(u)`, converted as the product converts (`_rk_log_unit_of`). This
is the form RKPPL gives a law's argument it does not know to be `Float64`
(`Normal.(0, s)` reads `1.0 * s`). Since RKPPL 0.1.289, which lowers a law
under `.~` to a guarded plate cell, that port hid `s = exp(a)` from the
`log(exp(u))` rule, and the native log density of `s = exp(a); y .~
Normal.(0, s)` was `-Inf` where `exp(a)` overflows, as at `a = 800`. It is
finite again. `jax_source` still translates such a law's term as written
(`docs/src/jax-runtime.md`, "Stable rewrites").

## 0.1.477

`partition_plan` and `partition_plan_kernel` return `nothing` for a partition
kernel whose body has nothing to plan: no statement varies with the label
alone, or none that the rest of the body reads. Such a body reads no plan,
and a caller that prepared it from exemplars typed its plan port `Nothing`.
Plan mode used to return the body itself, so the plan was the partition's
value. A call that then passed that plan to the kernel was refused with
`ArgumentError: this kernel was prepared from exemplar argument types (…,
Nothing) and was called with (…, Float64)`. Plan mode still runs the body and
returns `nothing` in place of its value, so computing the plan refuses a label
no cell has, or a key whose length is not its plate's, as before: in
`partition_plan`, and in ReactiveKernelsPPL's `prepare_partition`, which
computes every label's plan.

A differentiated call takes a `nothing` plan as it is, not boxed in a
reference, as its preparation did.

## 0.1.476

A product whose right operand is written inline keeps a cell's locality: a
column of `b = z * transpose(tau .* L)` read at a cell's rows computes `b` at
those rows only, as `Lt = transpose(tau .* L); b = z * Lt` always did. The
product reads its right operand whole, so the cell lowering outlines that
operand into a value of its own, and the product's row form then knows its
shape. Before, the inline operand left the product's shape unknown at rows:
`b` was computed whole, and `locality = :error` refused the cell
(`PartitionLocalityError`: "has a row form, but the value's full shape is not
known at rows"). A model with the product in a `@plate` cell, such as BRM's
correlated non-centred group effects, no longer has to name the factor.

## 0.1.475

A value that a number's producer reads whole is `:shared` in a cell's
locality report, also when a computation at the cell's rows reads that
number. In `s::Float64 = sum(B); eta = rb[g] .+ s` every cell reads all of
`s`, so the evaluation needs `B` whole, as the documented rule for `sum(x)`
says. Before, the number counted as legitimately whole only when it was
wanted or read in a non-row role, so `B` (and the values it reads) was
reported `:whole`, `:unshaped`, "the value's full shape is not known at rows",
and `locality = :error` refused the cell. Such a cell now prepares under
`:error`, and `:warn` names nothing. This includes a copy that a row
computation also reads: in `z = u[2:5]; total = sum(z); pool = z .- total / 4`,
`z` is now `:shared`, where it was refused.

A number that reads a value only at positions (`s::Float64 = a[1]`,
`exp(a[1])`, or `a[k]` with an integer `k`) does not need the value whole:
computed at rows, the value serves such a read. So a value with no row form
that is read that way, and at rows by another reader, is still refused, as
before. The number's type must be known, declared or inferred: an undeclared
`s = sum(B)` whose type is not known is still refused, as `s` `:untyped`.
What the cell computes is unchanged.

## 0.1.474

A cell or partition computes Base's undotted elementwise array arithmetic at
its rows: `-a`, `+a`, `s * a`, `a / s`, `s \ a` and `a + b + c`, beside the
`a + b` and `a - b` it already read that way, with `a` a dense standard array
(`Array`, or a `SubArray` of one) and `s` a standard number. An operand that
is a broadcast or another such call is computed at the rows too, so
`growth = 1 .- exp.(-((t ./ theta) .^ omega))` (PosteriorDB's loss-curve
model) prepares its per-observation partition with `locality = :error`.
Before, it was refused with `PartitionLocalityError: … its producer
-((t ./ theta) .^ omega) has no row form`, and `locality = :warn` computed the
whole curve for every partition: one label of a 100,000-point series cost
1.6 ms and 1.6 MB, against 0.13 µs and 160 bytes now at every length. As for
`a ± b`, the call must dispatch to Base's own method: a custom array or
number with its own arithmetic keeps no row form, and an abstractly typed
operand is checked at run time (`ArgumentError` when it is not dense). The
locality error now lists these forms.

## 0.1.473

`jax_source` no longer emits a runtime check that cannot fail, and a check no
longer costs a scan, map or replayed step the structure Julia's failure order
allows. A `sqrt` emits no domain check where its operand is nonnegative by
its form (an even literal power, `abs2` or `abs` of floating-point values,
`exp`, `sqrt`, and their sums, products, `max` and quotients by a positive
literal, as in `sqrt.(ks' .^ 2 .+ s .^ 2)`), or where a data-dependent branch
bounds it (`x > 0 ? sqrt(x) : …`, `sqrt(-x)` under `x < 0`), including the
sign groups of an independent loop, which emit as `_rk_sign_groups` again. A
scan step that runs other checks now also takes its guarded table reads as
scanned row inputs, checking each read's index where the step makes it, so
an earlier step's check still fails first; such a step no longer raises
`IndexError` on an empty table while JAX traces. A table scan step whose only
checks are array shape checks keeps its reverse-mode replay
(`_rk_table_scan_step`); a step with a check on data still does not.

## 0.1.472

`cpp_source` translates `SpecialFunctions.besselix(nu, x)`, the scaled
modified Bessel function of the first kind `exp(-x) I_nu(x)`, for a `Float64`
argument and a `Float64` or integer order, in both runtimes. It emits
ReactiveKernels' own algorithm, the one `jax_source` already uses: the power
series below order 25 up to an argument of 30, Debye's uniform expansion from
order 25, and that expansion followed by the downward recurrence otherwise.
The harmonics of a periodic Gaussian process basis need it.

The C++ standard library's `std::cyl_bessel_i` was measured first and does
not serve: it has no scaled form, so its value is infinite above an argument
of about 713; only libstdc++ provides it; and C generated from it needs the
C++ runtime.

Differentiated by Enzyme, the emitted code is within 1.1e-13 (value) and
1.8e-13 (slope in the argument) of 60-digit references at 252 points with
orders up to 250 and arguments from 0.001 to 100000, bit for bit the same as
a native LLVM library and as C built with GCC and Clang. The order is treated
as data. A negative or infinite order or argument is a math domain error, and
a NaN operand gives NaN (SpecialFunctions 2.9.2 returns 0.0 for a NaN
argument). `besseli` is refused with a message naming `besselix`. Native
execution and `jax_source` are unchanged.

## 0.1.471

A cell's locality report no longer names a value as a root of its own when it
is computed whole only because a reader of it is. The row analysis can first
place a value at rows for one reader (`b` for `rV = b[:, 2]`) and then drop it
because another reader (`rCL = b[:, 1]`) is computed whole behind a value with
no row form. Such a value, and everything dropped behind it, is now a
`:cascade` of that reader in `partition_locality`, and `PartitionLocalityError`
lists only the root. Before, each was reported as `:unshaped`, "has a row
form, but the value's full shape is not known at rows", although its shape was
known: a correlated group effect `b = z * M` read by two predictors produced
two such false roots beside the one real one (snag `partition-locali-a856f493`).
A value becomes a cascade only of a reader the same cell reports as computed
whole. A value dropped for any other reader (one at rows, the cell itself, a
number such as `s::Float64 = sum(B)`, or a reader outside the cell) stays
`:unshaped`, a root, so whether preparation succeeds is unchanged.

## 0.1.470

A plate whose whole output is passed to a declared `@kernel` argument keeps
that argument's check. Composing the plate into the callee's plate used to
drop the check, so a call such as `f(plate(xs) do x; 2x end)` with
`f(scores::Vector{Int})` returned a value for `xs::Vector{Float64}` where it
now throws `MethodError`, as it does without composition. The plate still
composes when the types its inputs' declarations infer prove the check passes.

Those inferred types also prove a producer plate's axis when the batched
operand has no declaration of its own, as `1:length(weights)` with
`weights::Vector{Float64}` (0.1.442 required a declaration on the operand
itself). Base's `UnitRange`, `Base.OneTo` and `StepRange` operands of a
primitive element type count as such evidence. A whole-event mixture law
(`bernoulli_product_mixture_logdensity` and its binomial and logit forms)
streams its component scores into `logsumexp` again instead of filling a
vector per event.

A plate cell that contains another plate and makes a declared call again
computes its shared work, such as the weights' logs of a mixture over events,
once before the cell loop rather than once per cell (0.1.442 had stopped this
for every cell with a check). Work moves out of the loop only when the
enclosing kernel's declarations prove the checks on the values it reads;
otherwise it stays in the cell, after the checks, and an argument a check
refuses still throws `MethodError` first.

## 0.1.469

`cpp_source` emits a law endpoint with lazy arms, such as a location-scale
law's `cdf`, called inside an authored loop:

```julia
total = begin
    acc = 0.0
    for t in 1:n
        acc += normal(mu, sigma).cdf(log(1.0 * t))
    end
    acc
end
```

Before, such a kernel raised `CppEmissionError` ("conditional arms have
different types: Float64 and Tuple{}"; "branch result types differ" with
ReactiveKernelsDistributionKernels before 0.1.23), while the same call as a
recipe of its own emitted and `jax_source` translated both. The call is
spliced into the loop's recipe with the endpoint's operations embedded as
objects, and the emitter read the recipe's generated body, in which a
prepared kernel inside a lazy arm (the law's `standardized` child) has no
plan. The body is now lowered with each such object taken from the recipe's
source. The emitted C++ text of a kernel that emitted before is unchanged.

One level deeper is not emitted yet: a kernel whose own loop makes such a
call, called inside another kernel's loop. `cpp_source` now refuses it by
name ("the embedded prepared kernel for `…` is an execution copy whose plan
was discarded") instead of reporting mismatched arm types. Calling the inner
kernel as a recipe of its own, outside the outer loop, emits.

## 0.1.468

A position-batched reader (`vectorize`, `prepare_batched`, `replica`, and
`replica` of a prepared derivative) hands a port declared as a concrete
non-`Array` array type that a slice of the stack is not, such as
`SVector{3,Float64}`, each slice through Julia's `convert(T, slice)`. From
0.1.442 the port's declaration refused every position, since a slice is an
`Array` or a view. Element types are never converted: a `Matrix{Int}` stack
for a `Vector{Float64}` port, or a `Float64` stack for an `SVector{3,Float32}`
port, stays refused, as the scalar kernel refuses such a vector. Tuple and
named-tuple ports convert their leaves the same way. Abstract, `Array` and
untyped ports read the same code as before.

## 0.1.467

`jax_source` emits a scalar derivative rule called under a condition that
depends on data, also when the rule's helpers run a runtime check: a square
root's domain check, a declared argument of another rule it calls, or a
prepared kernel's argument check such as the normal interval-mass rule's
`location::Float64`. Such a call raised `JAXEmissionError` ("a throw that
depends on data has no JAX translation", or "a runtime check in a helper
called under a condition that depends on data"), as did RKPPL's censored and
truncated laws with bounds from data (`truncated.(Normal.(mu, s), lo, hi)`,
`interval_censored.(Normal.(mu, s), hi)`). The call now uses a variant of the
rule's helpers that takes the call's activity as a last argument, `active`;
its checks fail only where the call runs, as natively, and a lane the
condition skips raises nothing. A rule whose helpers check nothing keeps the
helpers every call site shares, so a module that emitted before keeps its
text.

## 0.1.466

`cpp_source` translates `LogExpFunctions.log1mexp(x)`, `log(1 - exp(x))`, of a
`Float64` or `Float32` operand, in both runtimes. It emits the library's own
lazy choice between `log1p(-exp(x))` below `x = log(1/2)` and
`log(-expm1(x))` from there on, so differentiating the emitted code with
Enzyme differentiates only the selected form, and a positive operand reports
a domain error as Julia's `log` does. ReactiveKernelsDistributionKernels'
Weibull and exponential log CDFs call it from 0.1.23.

## 0.1.465

The two loops behind the incomplete gamma function are derivative rules:
`_rk_gamma_log_lower` (log P(a, z) by the series, for `z < a + 1`) and
`_rk_gamma_log_upper` (log Q(a, z) by the continued fraction, from there on),
each over the shape, the argument and the log-gamma normalization. A rule
returns its partials from the same pass as its value: the shape partial is
carried through the loop, and the partial in the argument is the gamma density
in closed form. Values are unchanged to the bit; the value cut is the loop that
was there.

Native Enzyme reverse through a rule takes 49 to 238 ns where differentiating
the loop took 507 to 1974 ns, and its shape partial is within 1e-14 of a
60-digit reference at integer shapes too, where reverse through the continued
fraction reached 6e-8. `jax_source` generates its `custom_jvp` adapter from
the same graph. `cpp_source` still emits a rule's value loop, which Enzyme
differentiates as before; the joint pass it will call once it generates rule
adapters takes 34 to 239 ns as emitted C++, against 133 to 1064 ns for static
Enzyme's reverse over the loop.

The C++ translation of `SpecialFunctions.gamma_inc` calls the two rules, with
unchanged results.

## 0.1.464

A kernel renamed with `ReactiveKernels.rename` has the recipes of the kernel
it renames. `rename` cloned them with the structural keys a nested call's
splice uses, and inside one graph those merged recipes the original keeps
apart: an authored call whose argument types the caller does not prove keeps
a checked boundary, and its merge with the inverse identity synthesized for
it joined the caller's value to the unchecked result, so the call's argument
checks were skipped. ReactiveKernelsPPL serves a model's cached build through
`rename`, while the model object is alive, so whether a build checked its
calls depended on garbage collection; `jax_source` of the same program
differed from one process state to another.

`jax_source` modules:

- check an authored argument once per scope, not before every statement of an
  inlined call's body;
- define `_rk_check(valid: ArrayLike, message: str) -> None` with annotations,
  as a documented module's functions are;
- translate an integer literal power such as `10^4`, whose lowering calls a
  function passed as a value;
- reduce an elementwise map of a row in a `plate_layout = :chains` cell
  (`sum(abs2, r .- m)`), which raised `TypeError` in Python;
- read a transposed vector as its matrix of one row in `sum`, `prod`,
  `maximum`, `minimum`, `diff` and `dropdims` over `dims`, keep it transposed
  in `cumsum`, compute a vector times a one-row matrix as Julia's outer
  product, and translate the `[a; b]` and `[a b]` literals;
- keep a `:chains` row broadcast's `sqrt` domain check inside its function,
  where it read the broadcast's element variable outside its lambda
  (`NameError: name 'x1' is not defined`);
- type a broadcast square root of an array in host preparation
  (`sqrt.(g.scale)` raised `ArgumentError: Union{} does not have elements`);
- translate `x isa AbstractVector{<:Real}`, building its `TypeVar` and
  `UnionAll` while emitting.

## 0.1.463

`jax_source` translates a gather by an integer index array of any rank. On the
device and in `prepare_data`, `V[I]` with `I::Matrix{Int}` has `I`'s shape, as
Julia's does; before, an index array of rank 2 or more raised
`JAXEmissionError: a gather by a rank-2 index array`. A number list that
`prepare_data` builds reads at an index matrix the same way, and a padded plate
row in the `:chains` layout reads the matrix's column-major vector, reshaped.

Indices that NumPy places otherwise than Julia now index each axis on its own,
as Julia does, in reads and in writes: several index arrays (`M[J, K]` reads
the product of `J` and `K`, where the module paired them) and an index array
that a slice separates from an integer index (`A[2, :, J]` keeps the slice's
axis first, where the module put `J`'s first). A write `A[2, :, J] = V` takes
`V` in Julia's shape. Both were wrong translations before, for index arrays of
rank 1 too: a value of another shape, or a NumPy shape error.

Still refused, by name: an index array of rank 2 or more into a ragged array,
and indices NumPy would place otherwise into a padded or ragged array.

## 0.1.462

`cpp_source` emits a law, or any method-bearing kernel, constructed and called
inside a lazy branch arm, such as
`x <= 0 ? 0.0 : normal(location, scale).cdf(log(x))`. Before, such a kernel
raised `CppEmissionError` ("branch result types differ", or "conditional arms
have different types: Float64 and Tuple{}" inside an endpoint), because the
emitter read the branch through records in which the callee's prepared child
had lost its plan. A branch recipe is now lowered from its recipe source, as
`jax_source` lowers it; the arms stay lazy. The emitted C++ text of a kernel
with branch recipes changes, its results do not: the EpiNow2 observation model
re-emitted with this version gives the same values and gradients, bit for bit.

## 0.1.461

`cpp_source` translates `SpecialFunctions.gamma_inc(a, z)` of two `Float64`
operands, in both runtimes. Before, the call raised `CppEmissionError`. No C or
C++ standard library function computes the regularized incomplete gamma
functions, and a library routine switches to a finite sum at integer and
half-integer shapes, which hides the shape from an AD compiler. The emitted
code therefore computes the pair with ReactiveKernels' own lower series and
upper continued fraction (`src/gamma_incomplete.jl`, moved here from
ReactiveKernelsDistributionKernels), as ordinary runtime loops that ordinary
Enzyme differentiates in the shape and the argument. The values agree with
SpecialFunctions to about 4e-14 and match it exactly at the edges (a zero or
infinite operand, NaN). A negative operand and the point (0, 0), where
SpecialFunctions throws `DomainError`, are math domain errors (status 4 in the
portable runtime). Near z = a the loops' trip count grows like sqrt(a). With
it the `cdf`, `ccdf`, `logcdf` and `logccdf` of the `gamma` distribution
kernel emit as C++. Native Julia, `jax_source` and `js_source` are unchanged.

## 0.1.460

The Enzyme adapters of rules made by `scalar_derivative_rule` and
`derivative_rule` return the cotangent of an `Active` input in that input's
type, and a `scalar_derivative_rule`'s forward tangent has the primal's type
(a `derivative_rule`'s forward tangent is its graph's tangent port, as
before). A graph may accept any real input while declaring its partials
`Float64`, as the shared softplus (`rk_log1pexp`) and log-rising-factorial
graphs do since 0.1.444. Reverse mode at an active `Float32` argument then
returned the `Float64` partial as its cotangent, and Enzyme refused it
(`ReverseRuleReturnError: Incorrect return type for reverse custom rule ...
expected : Tuple{Float32}`). Forward mode refused a scalar rule whose primal
keeps a `Float32` argument's type while its partials are `Float64`.
The adapters still multiply and sum in the partials' type, then convert the
result once. Derivatives whose types already match are returned unchanged.

## 0.1.459

`cpp_source` translates `SpecialFunctions.erf` and `SpecialFunctions.erfc` of a
`Float64` or `Float32` operand to the C++ standard library's `std::erf` and
`std::erfc`, in both runtimes. Before, either call raised `CppEmissionError`.
With it the `cdf` and `ccdf` of the `normal` and `lognormal` distribution
kernels emit as C++; ordinary Enzyme differentiates the emitted call with its
own rule for the library function, and the code exports as portable C.
`erfcx`, which the stable `logcdf` of those kernels uses, has no standard
library function and is still refused, as is the incomplete gamma function
`gamma_inc` behind the `gamma` CDF.

## 0.1.458

A pullback over an array, tuple or NamedTuple output, or over several WANT
ports, again passes its seed, and the box holding the sweep's port values when
it keeps them, after the wrapped call's own contexts, as it did before commit
`6316fe45d`. That commit had moved them ahead of those contexts only so that
static Enzyme `Reverse` accepted the layout on Julia 1.10. Enzyme's `dogfood`
line now differentiates the original layout, and from `dogfood` `82a88405` it
does so without a per-call copy of the `Constant` operands on Julia 1.10
(Enzyme snag `several-port-pul-46c52840`).

**Breaking:** with registered Enzyme (0.13.216 and 0.13.221 measured) on Julia
1.10, such a pullback over constant operands, for example design matrices or a
bound-operand pack, under plain `AutoEnzyme(; mode = Enzyme.Reverse)` raises
`EnzymeRuntimeActivityError` again, as before `6316fe45d`. Use Enzyme's
`dogfood` line from `82a88405`, or Julia 1.12, where registered Enzyme
differentiates it.

## 0.1.457

`cpp_source` emits one text for one plan, whatever ran earlier in the Julia
process. A name the program generates, such as the boundary of a composed call
whose typed arguments the caller does not prove, comes from Julia's
process-wide `gensym` counter, and the emitted C++ spelled that counter into
its identifiers: one model emitted in a fresh process and in a session that
had built other kernels first differed in such names
(`rk___checked_call_1254` versus `rk___checked_call_5092`), so the two sources
had different hashes. Generated names now drop the counter, as `jax_source`
names already did, and a repeated name is numbered in emission order
(`rk___checked_call`, `rk___checked_call_2`). The compiled functions are
unchanged.

## 0.1.456

`jax_source` keeps the event-scheduled subject walk (`_rk_subject_scan`,
`prepare_plate_layout(prepared, *, subject_walk="events")`) of a plate over
subject positions whose data tables are declared by their interface, such as
`AbstractVector{Vector{Int}}`, the declaration ReactiveKernelsPPL generates for
array data since RKPPL 0.1.290. The type of a value read from such a table is
now inferred from the concrete type of the bound data (`types`), which narrows
the declaration, so `prepare_data` again computes each subject's rows and data-only
index tables. Before, `eachindex` of the abstract declaration inferred `Any`,
those rows stayed in the plate's cell, and the module scanned with a plain
`jax.lax.scan` and defined no `prepare_plate_layout`.

## 0.1.455

`jax_source` translates `vcat` of vectors of vectors: the rows of every
argument in turn, as Julia joins collections. Single-entry rows beside longer
rows (`vcat(vcat.(x), rows)`) and two ragged collections (`vcat(rows, more)`)
become one ragged collection, its rows widened to the widest and its row
lengths joined, in every plate layout and on the host. Previously the first
failed in Python with a shape error and the second was refused at emission.

A function of each ragged row that gives a number (`sum.(rows)`,
`length.(rows)`) now gives a plain vector, one entry per row. It carried the
rows' lengths as if it were padded, so a reduction of it, such as
`sum(sum.(rows))`, masked valid entries and returned a wrong value. A
function giving each row a vector of another length (`row[2:end]`) keeps that
length per row.

## 0.1.454

A `jax_source` module accepts a prepared `Bool` or sized integer (`Int32`,
`UInt8`, ...) at a formal that declares that type, as the native kernel does.
`prepare_data` passes such a value as `StaticInt(value, dtype)`, which
converts it to the declared dtype as a prepared array is converted and keeps
that dtype as `declared_dtype`; the functions' declared-argument checks read
it. Before, every prepared integer scalar was a plain `StaticInt(value)`,
which reads as the default integer, so `authored argument requires Bool` (or
`Int32`, ...) was raised while JAX traced the function. A prepared `Int`
is still `StaticInt(value)`. A `PreparedData` edited by hand passes a
`Bool` or sized integer the same way, `StaticInt(True, "bool")`.

## 0.1.453

A value that a cell or partition query computes at one row keeps that row when
its entry is not a number. A gather from a vector holding one array per row
(`cells[index]`, one subject's observations per entry) read at one row gave
that entry's array itself, and the plate reading it took the array for its
own rows: a one-cell plate over a subject's five observations stopped with
`internal: a plate of one cell by construction has axes (Base.OneTo(5),)`.
Such an entry is now held as one cell, as an authored plate's own cell at one
row is. A value whose entries are numbers is computed as before.

## 0.1.452

`jax_source` reads a vector's adjoint or transpose as the matrix of one row
that Julia makes of it. A broadcast whose arrays are adjoint vectors alone
(`clamp.(transpose(x), transpose(lo), transpose(hi))`, `exp.(x')`, `2 .* x'`)
is stored with both axes, so its entries `X[i, j]`, `size(X)`, matrix products
and reductions over `dims` match Julia's. Before, the module typed it a matrix
and stored a vector, and those reads failed in Python (`IndexError: too many
indices`), in `prepare_data` and while JAX traced. An adjoint vector's own
entries (`x'[1, j]`, `x'[:, j]`), `size(x')`, `collect(x')` and `vcat` or
`hcat` of adjoint vectors read it the same way. A ragged row's adjoint alone
in a broadcast (`exp.(a .* row')` in a plate cell), refused before because
its padded axes were not recorded, is padded along its second axis. A
broadcast of an adjoint vector beside another array is emitted as before.

## 0.1.451

`jax_source` emits two reads differently; values and gradients are unchanged.

A scan step that reads one row of a record table whose fields share a type
reads it from the table's columns stacked into one array before the scan. Each
round then has one gather for the table and, in reverse, one scatter of
adjacent fields. Read column by column, as before, every field had a gather
and a reverse scatter of its own in every round, and under `vmap` each of
them touched one entry per lane of a separate array. A read that already
becomes a scanned input (a scan with a guarded read) is emitted as before.

An arm of a run-time branch that reads fixed entries of an array defined
before the branch (`k[1]`, `P[2, 1]`) reads them before it. Under `vmap`,
`jax.lax.cond` selects every value its arms capture once per lane, so an arm
that captured the array made each such read, and its reverse, as wide as the
array for every lane. The arms now capture the numbers. An array that an arm
itself builds or writes is read inside that arm.

## 0.1.450

A statement that is one whole column of a matrix, `r = P[:, t]`, costs no more
than the same read written inline. BRM names such a statement for each
predictor of a design matrix that several predictors share
(`pop_<target> = pop_<columns>[:, t]`). Through 0.1.441 Julia's indexing copied
the named column at each call, and native Enzyme Reverse kept a second vector
for the copy's cotangent: with two columns of one product named, a
non-allocating gradient at 80 rows allocated 2,976 B, against 32 B with the
columns read inline. Both spellings now allocate 32 B, whatever the number of
rows, with the same values and gradients.

- A statement that is one gather of a dense `Float32` or `Float64` array, with
  one index per dimension, each a position, a whole axis (`:`), a
  `UnitRange{Int}` or a `Vector{Int}`, and that is read only entry by entry,
  reads its source in place: `P[:, t]`, `A[i, :]`, `x[a:b]`, `A[a:b, k]` and
  `A[I, 1:2]`, beside the `x[I]` and `A[I, k]` of 0.1.430. It checks its
  bounds as Julia's indexing does. A gather that escapes keeps Julia's copy,
  and so does every other source or index: a mask, a stepped range, one index
  into a matrix, integers of another width, a view.
- From 0.1.442 to 0.1.449 a value read as an argument of a plate was stored
  again, instead of being read in place or computed entry by entry: the
  statements that finish the plate's loop read its axis marker through calls
  the composition did not know. The two-column kernel above allocated 4,336 B
  per value call at 80 rows, named or inline, and allocates the product's
  1,392 B again. The named gather of 0.1.430
  (`r = B[I, 2]; eta = .+(a, r, h)`, summed by a plate) allocated 1,504 B per
  value call and 4,400 B per Enzyme Reverse gradient at 80 rows, and allocates
  32 B and 1,456 B again, whatever the number of rows.

## 0.1.449

An emitted JAX module's `bind_gradient` accepts `compiler_options`, snapshots
them with the binding, and passes them to its outer `jax.jit` for each shape
and calibration candidate. Callers can opt into backend settings such as GPU
loop capture while ordinary bindings keep JAX's defaults.

## 0.1.448

Grouped plate sums and bound least-squares statistics remain available after
authored declaration checks. Their type proofs use enforced declarations and
actual operation results, including aliases and producer plates. An uncertain
proof retains the original checked computation; custom broadcasting and local
conversions keep their Julia behavior.

Native plate lowering can select a dimensional loop from runtime type evidence
while retaining a checked fallback. This preserves argument evaluation order,
empty domains and lazy branches without repeating bodies according to data
length. Each runtime variant owns its deferred preparation bindings, including
when several plates are extracted into separate programs. Guard-only evidence
adds no observable container type queries.

Declared-local type prediction follows Julia's typed assignment, including the
case where a value already satisfies an abstract declaration and `convert` is
not called. Such plate cells retain their concrete output element type instead
of unnecessarily allocating abstract-element arrays.

The value audit reads explicit source declarations and their actual assignment
conversions in both scalar kernels and plate cells. Inferred graph metadata is
not treated as a declaration. The full executable audit remains unchanged and
continues to report non-concrete calls inside an otherwise typed assignment.
A producer proved never to return has no assigned value; its dependent dead
values no longer cause spurious instability findings, including across
embedded prepared kernels.

## 0.1.447

`jax_source` emits owned scalar and vector derivative rules whose graphs
declare their inputs or locals, as every built-in law's rule (`log1pexp`,
`loggamma`, the log rising factorial) has since 0.1.443. Before, any program
calling such a rule failed with a `MethodError` from `getindex` while
emitting. A rule's declared inputs are checked where the module calls it,
as the native rule checks them, so an argument of another type raises in
Python where the native call raises `MethodError`; under a condition that
depends on data, only for the values that take the call. A declared local
converts its value as Julia's `local name::T` does. `floatmax(T)` of a type
(the log rising factorial's Float32 threshold) is translated as `floatmax(x)`
of a value was. The square root of a constant (`sqrt(2.0)`, `sqrt(2 / π)` in
the standard normal log-CDF) is checked while emitting rather than in the
module, so a rule using it can be called under a condition that depends on
data.

In a `float_type = Float32` module, a declared `Float64`, `Int64` or `UInt64`
argument accepts its 32-bit or its 64-bit array, as JAX stores it with 64-bit
mode off or on; an `Int64` count array was refused with 64-bit mode off. The
check no longer names a 64-bit dtype.

## 0.1.446

Cell-locality diagnostics preserve the block structure of authored source when
removing line numbers for display. Nested `do` expressions no longer prevent
`prepare_cell_query` from checking locality, and displaying a recipe leaves its
original source unchanged.

## 0.1.445

Inside a traced function, a `jax_source` module's `PreparedData` reads each
packed value of two or more dimensions with the row-major layout a jitted
function's argument has (`jax.experimental.layout.with_layout_constraint`).
Read as the reshape of a slice of its packed array, such a value's layout
was XLA's to choose, and under `vmap` over many chains XLA could choose
layouts for the computations reading it that made a batched gradient slower
than with the same data passed as a `dict`. Values, gradients and the
pytree's leaves are unchanged.

## 0.1.444

`cpp_source` verifies authored input and inlined-call declarations against its
concrete operand types, including unused formals and produced child arguments.
Compatible declarations no longer block emission after the native declaration
checks added in 0.1.443. Mismatches are refused without conversion; arbitrary
shape-check callbacks remain unsupported.
Source-local declarations convert assigned values as Julia does, including
typed `let` and loop bindings. Lexical shadowing, assignment-expression values,
and conversion errors retain their source semantics. A local that is not
definitely bound in the emitted scope, or is declared in a `while` condition,
is still refused rather than read from uninitialized C++ storage.
Primal cuts of owned derivative graphs retain their local declarations and
argument checks without losing the single-recipe inlining hint. The shared
softplus and log-rising-factorial graphs accept
their existing real inputs, including Float32 values and integer counts,
while keeping their Float64 result declarations and numerical helpers.

`cpp_source` preserves eager scalar `ifelse`, lazy `elseif` branches, typed
`float`, scalar `zero`, `one`, `floatmax` and `inv`, and numerical tuple
`first`/`last`. Tuple indexing no longer collides with an internal method
lookup variable. The owned log-rising-factorial algorithm records its
threshold literals in zero-argument source helpers, shared with the native
compatibility aliases, so source emission can read its existing numerical
algorithm without capturing model configuration. Runtime data and numerical
globals retain their existing input requirements.

The owned Float64 softplus primal uses smooth sign-specific expressions at
signed zero. Ordinary differentiation of emitted code now returns the correct
midpoint derivative while preserving its Float64 primal values; the generic
fallback and generated derivative adapters are unchanged.

## 0.1.443

- Dotted literal powers retain Julia's `Base.literal_pow` dispatch, including
  negative powers of integers, signed zero and caller-defined methods. An
  alias or a property-qualified `^` call keeps ordinary power dispatch.
  This also applies to nonallocating private update loops and emitted JAX
  and JavaScript programs. The caller-defined `..` operator remains ordinary.
- Optimized plate tiles check the cell vector axes for undotted `+` and `-`.
  A length-one cell vector no longer expands where Julia raises
  `DimensionMismatch`. Offset-axis cell vectors use the ordinary cell loop.
  JAX array arithmetic keeps Julia's logical shapes and refuses undefined
  vector-vector multiplication instead of computing a dot product.
  JAX real square roots preserve Julia's domain errors, including inside
  selected branches and dotted calls; NaN inputs remain NaN.
- An authored plate with only scalar operands evaluates the single cell of
  Julia's zero-axis broadcast domain. The same source can be rebound to array
  operands; summing the plate preserves the returned cell's Julia semantics.
- **Breaking:** explicitly declared `@kernel` arguments now constrain their
  values without conversion, including bound data and unused arguments of a
  selected inlined call. Use `::Real` or `::AbstractVector{Float64}` when the
  source should accept those wider types. Typed local assignments convert in
  plain kernels as well as kernels containing plates and scans. Inferred
  graph metadata does not become a source restriction. External emitted
  targets retain their representation limits, such as JavaScript's shared
  `Number` representation for Julia integers and floating-point values.

## 0.1.442

`cpp_source(spec; have, want, types, name)` emits C++17 source for a scalar
or vector query. Vector inputs use a pointer and runtime length; vector
outputs use caller-owned storage. Supported authored loops, scans, histories
and plates keep runtime iteration, and guarded branches remain lazy.
Unsupported source forms raise `CppEmissionError` with recipe context.
The default C++ runtime checks indices and numerical domains and throws
exceptions for the embedding wrapper to catch. Source emission is independent
of an external AD compiler or inference driver.
With `runtime=:portable`, the generated function returns an error status,
uses caller-owned results and releases its call-owned buffers on both success
and failure. Scalar-element arrays use reference-preserving handles; error
checks retain their authored order before the external compiler sees them.

## 0.1.441

A cell factor graph (`prepare_cell_factors`) reads a gather call that a
package declares with `_cell_gather_call`, such as ReactiveKernelsPPL's
in-place read `_ppl_cell_gather(mu, rows[g])` of a dotted cell's gather, as
the gather `mu[rows[g]]`, as a cell query has since 0.1.426. A factor term of
such a cell had no row labels, so the cell's sum stayed in the outer factor,
which read every coordinate of `mu` (todo 1pgzqtr).

A sum over a gather by a Boolean mask (`sum(exp.(mu[mask[g]]))`) is no
reduction: a mask selects entries, it labels no term. Its entries were taken
for row labels, one per entry of the source, and preparing the factor failed
with a `DimensionMismatch` or `BoundsError`. The sum stays in the outer factor.

`_cell_factor_graph(...; flatten = false)` keeps each cell as its cell
operation, and its result's `lost_rows` says whether flattening dropped the
row demand of a cell's gather of a computed value by an integer vector
(`m = mu[rows[g]]`). ReactiveKernelsPPL builds the outer factor of such a
cell with no factored sum unflattened.

## 0.1.440

- `_replicated_output!` again takes a plain `Ref` slot. From 0.1.393 it took
  only a borrowed batch's output slots, but RKPPL's recovery of conditional
  integer state passes a `Ref`, so every query that recovers integer columns
  raised `MethodError: no method matching
  _batch_buffer!(::Base.RefValue{Any}, ::Int64)`.
- `prepare` with exemplars keys its cached bound preparation by
  `RK_BATCHED_PLATES` as well. Since 0.1.322 a second preparation of one graph
  and binding under another setting reused the first one's program: a
  cell-loop reference prepared after the default sampler still ran its plate
  as matrix products, and the other way round.
- `jax_source`:
  - a ragged plate cell that reads an operand without array leaves, such as
    the `StaticInt` of an integer-literal scale, no longer raises
    `TypeError: 'StaticInt' object is not subscriptable` in the emitted
    `_rk_ragged_group` (since 0.1.394);
  - a data-only range in a plate cell, such as a scan's `2:H` of a prepared
    integer, stays in the cell again instead of crossing `prepare_data` as a
    prepared copy (since 0.1.389; 0.1.165 had it in the cell). Index tables a
    cell computes are still prepared;
  - the `bind_gradient`, `_rk_batched_gradient` and `_rk_pack_number`
    functions a module emits are annotated like its other functions.

## 0.1.439

The log rising factorial's product (the beta-binomial, negative binomial and
Dirichlet-multinomial counts at most 64) runs over a fixed 64 factors, a
factor at or past the count leaving the product unchanged. A `jax_source`
module therefore emits it as straight-line arithmetic, without its nested
`while_loop`s, which under `vmap` ran every row to the largest count of the
batch (todo `0vemo2h`). Natively the product still stops after the block of
sixteen factors that holds the count, at the same cost. Values agree with the
previous product to rounding, at most 6.8e-16 against a BigFloat reference
over counts 0 to 64. On one CPU core, a 45,000-row synthetic beta-binomial
gradient took 108 ms instead of 128 ms, and eight chains under `vmap` 0.93 s
instead of 2.88 s.

## 0.1.438

A `NonAllocatingKernel` differentiated with plain Enzyme gives the derivative
`prepare_ad` gives, with the kernel passed as `Enzyme.Const(k)` or through
`AutoEnzyme(; function_annotation = Enzyme.Const)`, in Reverse and Forward
mode. The kernel keeps the values its steps compute in buffers it owns, and a
backend that receives it as constant data treats them as holding no
derivatives: a value computed from an active argument and read back from a
buffer lost its derivative without an error. A program that keeps a composed
value two statements read, a matrix product or a plate of array cells gave
0.0 or a partial derivative (snag plain-enzyme-wit-f04ab36b). A call inside
differentiation now runs the same program over fresh slots, so each step
allocates its result there, as `prepare`'s program does, and nothing is
written into the kernel. Passed unannotated, a kernel that keeps buffers
raised `EnzymeMutabilityException`, since Enzyme could not prove it readonly;
it now differentiates unless a bound array of its program reaches a call
Enzyme cannot prove readonly, such as `gemv!`. The primal call is unchanged:
`EnzymeCore.within_autodiff()` is `false` outside differentiation.
`prepare_ad`, whose gradient owns its caches, is still the one that reuses
buffers.

## 0.1.437

A borrowed position reader (`vectorize(...; reuse = true)`) keeps a design
argument a shared call reads in its lane buffer again. A call that equal plate
cells share (one evaluation per distinct argument tuple) and that reads a
dotted call or a slice of its cell directly, such as `t = column[r]` or
`t = 2 .* column[r]` before `design(t)`, compares that argument by value alone
and, for a new design, stores and calls an owned copy of it. Since 0.1.417
such a value, and every value it was computed from, had an allocation of its
own in every cell, so equal subjects each paid a gathered row: a read of 256
subjects of 40 rows at 32 positions whose designs are all equal went from
151,680 to 3,872 bytes per call, two designs from 152,480 to 5,072, and 256
distinct designs from 491,136 to 456,080 (one owned copy each). Values are
unchanged, and so is a call reading a plate, a scan or a value computed from
such an argument (a view of it): those keep their own allocation as before.
Owning and scheduled readers and `bound=` have no lane slots and are not
affected.

## 0.1.436

In a cell factor (`prepare_cell_factors`), `length(x[I])` and `size(x[I])` of
a gather by an array of integers read `I` instead of the gathered value:
indexing by an array gives one entry per index. A factor term reads its rows
of a cell, but a shape read is a whole read, so every term computed the
cell's whole gather. An observed `@scan` bounded by `length(time)` with
`time = t[rows[g]]` (BRM's `AR1Normal`) gathered its series' times in every
term call, 8 bytes per row of the series, so one pass over a cell's terms
cost O(n²) (snag per-entry-scan-t-6139072c). A bound `length(m)` of a
parameter-dependent gather `m = mu[rows[g]]` read parameters, so its row
labels were not data and the sum stayed in the outer factor; it now gives one
term per entry, each reading its own and its lags' positions (todo `0cyznoy`).
Values are unchanged. A Boolean mask still gathers: its length is the number
of `true`s. A shape read made this way checks no index; as wherever a factor
reads a gather at its rows, the terms that read the gather's entries check
the indices they read.

## 0.1.435

`jax_source` emits no run-time bounds check for a tuple read at a computed
index whose range is known while tracing and lies within the tuple, such as
`t[j]` in `for j in 1:3` or `for j in 1:length(t)`. Where an end of that
range is a shape (`for j in 1:size(M, 2)`), the check is emitted under a
condition Python decides when JAX traces the module, so it runs only where
the range can leave the tuple. Values, gradients and the error a read past
the tuple raises are unchanged. On a GPU each executed check is a branch
whose predicate is copied to the host while the device waits, so such a check
in a loop body cost a transfer at every step of the loop.

## 0.1.434

`jax_source` with `definitions` emits a module when a data-only statement
that neither `prepare_data` nor the functions translate is read only through
a definition's value: the definition becomes the `prepare_data` input, named
with the statement's reason in `UNTRANSLATED`. A definition that calls a
`@kernel` splices the kernel's statements into the program, so such a
statement (a helper with loops, `fit = f(x, g)`) had a value of its own, and
`jax_source` raised `JAXEmissionError … The recipe reads data alone, and
prepare_data does not compute it on the host either` although the binder
holds the definition's value. BRM's group-projected HSGP basis
(`hsgp(...; orthogonal_to = ...)`) has such a statement, its fitted
projection; its module still stops at a later data-only recipe, a computed
index into a tuple of differently typed grouping factors. A statement whose
value also reaches the results another way, or a definition-named value that
reads a parameter (a kernel's local name can equal a definition's), still
raises that error (snag jax-data-only-hs-ce4e43d3).

## 0.1.433

A plate over a single composed value, `plate(z) do v … end` with `z` a dotted
expression over dense floating storage, again computes each entry of `z`
where it reads it in a non-allocating program. RK 0.1.432 counted the plate's
axis marker, which gives the plate's buffer only its container type and
shape, as a second reader of `z` and stored `z` first: one more pass per call,
and a different summation order that moved
`test_nonallocating_nested_products.jl`'s results by one ulp. A value two
statements read is still computed once, into a shared buffer (0.1.432).

## 0.1.432

In a non-allocating program (`prepare_nonallocating`, and the sampler RKPPL
prepares), a composed value that two or more statements read is computed once
per call, into a buffer its readers share. Before, each reader computed every
entry again. BRM's one-formula predictor
`eta = .+(a, b[g, 1], field, m, d)` is such a value: the inverse link
`mu = logistic.(eta)` reads it, and so does the stable form of the second
beta-binomial shape `(1 .- mu) .* phi`, which reads through `mu` to `eta`.
RK 0.1.430 computed that sum and its two gathers twice per row, so the
zero-allocation one-formula program ran slower than the split program that
stores its gathered rows. In the wren district pilot (45,031 rows, one thread,
loaded gordito, 300 alternating rounds in one process), the one-formula
gradient went from 1.022 to 0.964 times the split program's time and its value
call from 1.017 to 0.978. Allocation is unchanged, and so are log densities;
gradients agree to rounding. The pilot timing in the 0.1.430 entry was
measured before that release bounded the fusion of composed operands.

- Only values the program's own composition kept lazy are affected: a dotted
  call over dense `Float32`/`Float64` storage and total arithmetic. A value
  read by one statement stays an entry its reader computes, as does one of
  more than 32 operands.
- Ordinary `prepare` is unchanged; its composed values still allocate
  nothing and are computed by each reader.

## 0.1.431

The shared log rising factorial `log((a)_m) = loggamma(a + m) - loggamma(a)`
that the overdispersed count laws use keeps its increment at large shapes.
Past its product range (more than 64 factors, or a shape above 2^30) it took
the difference of two log-gammas, which loses the increment as the shape
grows: at a = 1e20 both log-gammas are about 4.5e21, and one rounding step
of them exceeds the whole increment. A shape of at least 256
now takes the difference of the two Stirling expansions, written so that
nothing cancels, for the value and for its slope in the shape: within about
1e-14 of the exact value from a = 256 up to 1e300, with fractional counts too.
`negative_binomial2` with a large dispersion now tends to the Poisson law
instead of drifting from it by about eps * phi * log(phi).

## 0.1.430

A group effect's per-row read that a model names as its own statement,
`ranef = b[g, 1]` as BRM emits it, costs no more than the same read written
inline, also beside a predictor term whose row count the program cannot prove,
such as BRM's HSGP smooth. Under a logit link the named spelling of such a
model used to copy row-length vectors at each call. At 50,000 rows a value
call allocated 1,600,224 B named and 1,200,176 B inline, and an Enzyme Reverse
gradient 3,203,872 B and 2,403,776 B. Both spellings now allocate 16 B per
value call and about 3.5 KB per gradient, whatever the number of rows, with the
same log densities. In BRM's wren district pilot (45,031 rows), the
one-formula program now allocates 0.01 MiB per gradient and takes the split
program's time.

- A statement that is one column gather of a dense `Float32` or `Float64`
  matrix at an integer vector, `A[I, k]`, and that is read only entry by entry,
  reads the column in place, as a gather `x[I]` already did. It checks its
  bounds as `A[I, k]` does. A gather that escapes keeps Julia's copy.
- The stable form of `1 .- logistic.(eta)` (0.1.409) composes with the other
  total arithmetic of a plate cell. So the second shape of a logit-mean Beta or
  beta-binomial, `(1 .- mu) .* phi`, is again an entry the plate computes,
  where it had been stored as a vector.
- A broadcast that is stored, such as `logistic.(eta)` over a composed `eta`,
  computes each entry of a shallow composed operand as it reads it, instead of
  storing the operand first. Beside a custom array, whose indexing may have
  effects, every operand is still stored first, in the written order.
- A shallow composed operand of another composed broadcast joins it as one
  fused dotted call. Kept as a nested recipe, its entry read could stop being
  inlined and then allocated twice at each row. An operand is shallow when its
  own dotted call nests at most two levels, such as `a .+ r .+ s` or
  `a .+ b .* x`. A deeper operand stays a recipe of its own, so a chain of
  statements that each read the one before keeps one recipe per statement.
  Fused whole, the 80-statement chain in the depth-bound test had an Enzyme
  reverse that had not compiled after 18 minutes with `--check-bounds=yes`.

## 0.1.429

`prepare_ad` over a `prepare_nonallocating` kernel differentiates a plate whose
cells return arrays and `reshape` inside the cell. Such a cell's reshape reuses
an array header that the exemplar call cached (headers are cached since
0.1.326), and the differentiated program ran the primal kernel's own cell
slots. Enzyme shadowed that cached header as an array of its own, not as a view
of its parent's shadow. The gradient, pushforward and Hessian-vector product
were therefore exactly zero in every coordinate that reaches the plate only
through such a cell, while the value was right. RKPPL's default sampler
(`nonallocating = :auto`) met this for a matrix parameter read in an
array-valued `@plate` cell, such as
`Etheta = vcat(reshape(exp.(eta[:, 1]), K - 1, K), ones(1, K))` stored per
cell. Its gradient in `eta` lacked the likelihood's part and kept only the
prior's.

The differentiated program now runs each such cell over a copy of the nested
plate's slot that it owns: its own result arrays and cell slots, with the cell's
reshapes computed on every call. It no longer shares the primal kernel's nested
slot, as the AD-owned cache contract already said. Gradients equal the ordinary
kernel's bit for bit on the reported kernels. Primal programs are unchanged.
The gradient allocates about 130 B more per such cell for the recomputed
reshape header and its shadow.

## 0.1.428

A batched, active or plated port may be named by any name `prepare` accepted
for it, an alias's included. After `b = a` in a kernel, or an RKPPL submodel
call `g` whose body returns a local `b`, the two names are one value, and a
prepared kernel's HAVE boundary holds it under the root's name (`:a`,
`Symbol("g.b")`). `vectorize`, `prepare_batched`, `replica`, `replica_graph`,
`plate` and `lower_batched` (`batched`), and `prepare_ad` (`active`) matched
only that name, so `vectorize(prepare(spec; have = (:unconstrained, :g, …),
bound); batched = (:unconstrained, :g))` raised `replica batched port :g is
not in the prepared HAVE boundary` although `prepare` had taken `:g` and the
scalar kernel read the supplied value. They now resolve an alias's name to its
port. `inputs` and `batched_ports` still report the root's name, and naming one
port twice through two of its names is an `ArgumentError`.

## 0.1.427

`jax_source` applies the stable rewrites to dotted calls. An emitted recipe
now reads `a .- b` and `f.(x)` at the lazy broadcast nodes the rules match, as
native preparation lowers them, so a vector program gets the stable forms a
scalar one already had: `(1 .- p) .* k` after `p = logistic.(eta)` is emitted
as `exp(-softplus(eta)) * k`, and `log.(exp.(u))`, `log1p.(-p)`,
`log.(1 .- p)`, `exp.(u) .- 1`, `y ./ exp.(u)`, a literal power or square
root of `exp.(u)` and `log(sum(exp.(u)))` likewise. Until now a module was
rewritten only where a composition was spelled with plain calls. The module
of a mean-precision Beta or BetaBinomial2 with a logit mean, such as RKPPL's
`BetaBinomial2.(n, logistic.(eta), phi)` that BRM emits, therefore computed
its second shape `(1 - mu) * phi` from the mean: its log density was `-Inf`
from `eta ≈ 37` and its gradient wrong, where the native sampler's have been
accurate since 0.1.409. The module now agrees with the native value and
gradient at `eta = ±700`. A value that is another under a new name
(`mu = m`) is read through to that value's definition. A dotted stable form
is emitted as elementwise code over its array operands, with no wrapper
vectorizing a scalar function. An emitted module changes only in a recipe
where a rule applies; `simplify = false` keeps the written form.

## 0.1.426

A plate body that reads a shared argument only through a gather call,
`f(v, q)` or `f(v, w[q])`, reads it at those positions, as it does through
`v[q]` and `v[w[q]]`. A cell query, a partition and their footprints then
compute the argument at the reading cell's rows, and the call reads that
window in place; before, the call counted as a read of the whole argument. A
package declares such a function with `_cell_gather_call`. ReactiveKernelsPPL
0.1.276 declares the in-place read of a dotted cell's gather: until then every
cell of `y[g] .~ Normal.(mu[rows[g]], sigma)` computed `mu` whole, its
footprint held every group's coordinates, and `partition_locality` listed `mu`
as shared, so `locality = :error` raised nothing. Values and gradients are
unchanged.

A cell's read through one Boolean mask per cell (`mu[mask[g]]`) is no longer
taken for a read at row positions: the cell query threw `BoundsError`. Such a
value is computed whole and `partition_locality` names it (`:untyped_index`),
so `locality = :error` raises `PartitionLocalityError`.

## 0.1.425

A `PreparedData` also packs a Python number that `prepare_data` passes
through, such as a scalar data input given as a Python float, at the dtype
`PREPARED` declares for it (the module's float type for float data). Reading it
still gives the Python number, rounded to that width; inside a function that
takes the prepared data as an argument it is a scalar of that dtype instead of
a weakly typed one, and it no longer adds an argument of its own to each call.
A number the declared dtype cannot hold, such as an integer outside `int64`,
stays its own leaf. `PreparedData(values, scalars)` takes the scalar dtypes as
a second positional argument and defaults to the module's.

## 0.1.424

**Breaking:** a `jax_source` module's `prepare_data` returns a `PreparedData`
instead of a dict, and so do its `prepare_plate_layout` and
`prepare_guarded_reads`. It reads like the dict did (`prepared["x"]`, `.get`,
`.items()`, `f(u, **prepared)`), and `dict(prepared)` gives that dict. As a JAX
pytree it is one flat array per dtype, so a jitted function that takes the
prepared data as one argument (`jax.jit(lambda u, d: f(u, **d))(u, prepared)`)
passes a few arrays instead of one per prepared value, each of which costs time
on every call. It cannot be changed in place: assigning an item raises
`TypeError`, and a prepared array is read-only. Build a new one with
`PreparedData({**prepared, name: value})`, or edit `dict(prepared)`.
`bind_gradient` packs a plain dict it is given.

## 0.1.423

`jax_source` has a grouped translation for a row-wise product with table rows
read at a prepared integer index, `vec(sum(A .* table[k, :]; dims=2))` or
`sum(table[k, :] .* A; dims=2)`. BRM's grouped HSGP term is written the first
way: every observation row reads its group's row of basis coefficients. The
literal translation gathers one table row per data row, and under `jax.vmap`
its reverse is an atomic scatter-add of every data row's products into the
table's few rows. When the index's groups average at least 16 rows,
`prepare_data` now groups the rows by the table row they read, in blocks of
16, and the compiled function reads each block's table row once; its reverse
adds one row of cotangents per block. Smaller groups and an empty index keep
the literal gather: `prepare_data` returns no extra arrays for them, and
their functions compile the same program as before. Values agree with the
literal product up to the order of each sum's terms, and an index outside
the table reads what the literal gather reads. An `A` that broadcasts
against the gathered rows, an index the functions compute, host emission and
native preparation keep their translation. There is no registered
derivative: forward mode, reverse mode and `jax.vmap` are JAX's own.

Measured on the emitted modules of three of Bruno's report fits against the
0.1.412 tree without the translation (RTX 5060 Ti, float64, `jax.vmap` of
`value_and_grad`, card alone, host load 36 to 77, both modules loaded from
the compile cache, 1,000 paired rounds in each load order, the two orders
averaged). The QTcF fit (2,497 rows in 52 groups, 64 basis functions) took
0.38 ms less of 10.0 ms per call at 64 chains, 1.46 ms less of 21.9 ms at 256
and 6.06 ms less of 67.5 ms at 1,024, which is 15,170 to 16,678 chain
gradients per second, and the same within 0.05 ms at one chain. The ALT and
NEUT fits (8 and 10 rows per group) compiled the same program as without it
at every width. The threshold of 16 rows is a tuned constant: whether
blocking groups of 8 to 15 rows pays has not been measured on emitted
modules.

## 0.1.422

A Hessian-vector product through a generated plate reverse no longer writes
past the end of a vector. With the generated summed-plate reverse on
(`with_plate_reverse`, preference `plate_reverse = "on"`), a non-allocating
kernel keeps the one-pass tape of each plate rule in a slot of its
preparation's cache table and reuses the vector at the next call when its
length fits. `prepare_ad_hvp`, a third-order operator and every operator of a
`SecondOrder` backend differentiate that rule with a second pass, which zeroes
and fills its own shadow of the tape over the same length.
DifferentiationInterface's Enzyme extension makes that shadow once per backend
preparation, while the slot is empty, and a Hessian-vector operator holds two
preparations: one for `ad_hvp` and `ad_gradient_and_hvp`, one for the in-place
`ad_hvp!` and `ad_gradient_and_hvp!`. A tape that a call through one of them
left in the slot was reused by a call through the other, whose shadow vector
still had no elements, and that call wrote one number per tape entry past its
end, into the next object on the heap. No bounds check sees such a write. The
process then died at a later allocation or collection (`GC error (probable
corruption)`, a segmentation fault in the collector, or a segmentation fault
while a `TypeError` raised by `new` was printed), or went on with a damaged
object.

These operators now allocate the tape at every call, and the outer pass
allocates its shadow beside it with the same length: two small vectors more
per product for each plate rule. Gradients, pullbacks and pushforwards of a
first-order backend keep their tape between calls as before.

## 0.1.421

- In a native summed plate, a cell that holds a softplus runs as vector code
  beside any call the compiler turns into vector code. Since 0.1.372 that
  needed every call of the cell to be in a fixed list. For a call the list
  does not name, preparation now asks the compiler: it compiles a sum over
  the call as the cell writes it, with a `Float64` for each name the call
  reads, once per process, and takes the call when that loop holds vectors as
  wide as a softplus loop's and calls nothing. So `z^2` and `z^3` (Julia
  compiles them as products), `sqrt(abs2(z) + 1)` (the compiler proves the
  argument is not negative and drops the domain check) and a straight-line
  function of the model's own are taken. `z^4` and `z^2.0` (calls of `pow`),
  a bare `sqrt(z)` (its domain check can throw) and Base's `log` are not, and
  their cells run as before. Only a cell with a softplus or a logarithm of a
  sum of exponentials asks. A question took 50 to 100 ms on a host at a load
  of 58 on 32 threads, 230 ms for an expression with two exponentials, and
  is answered from a table for the rest of the process.
- The softplus is the vector softplus however the cell writes it:
  `log1p(exp(x))`, `log(1 + exp(x))`, `log(logistic(x))`,
  `log1p(-logistic(x))`, `log(1 - logistic(x))`, `log(1 / (1 + exp(-x)))` and
  its complement, and `LogExpFunctions.loglogistic` and `log1mlogistic` called
  by name, where it had to be `log1pexp` or `rk_log1pexp`. The stable rewrites
  already computed each of these as a softplus, one cell at a time. A
  broadcast of `loglogistic` or `log1mlogistic` that a non-allocating program
  materializes by itself takes the vector softplus as well. `simplify = false`
  keeps a written-out softplus as written.
- A cell with a softplus and a logarithm of three or more exponentials
  (0.1.373) takes both vector forms. Each used to keep the other scalar.
- Values agree with the previous ones to the rounding of the vector softplus
  (one unit in the last place per cell). Its derivative is the owned rule's
  partial, as since 0.1.372, so the gradient of a cell that newly takes the
  vector softplus can differ from the previous one by the rounding of that
  partial. The plate of a logistic location-scale law with a shared scale is
  such a cell: its location derivatives move by at most `2 * eps() / scale`,
  which is more than their last place where the law's own subtraction
  cancels. At `scale = 3e5` the new and the previous gradient are 1.4e-10 and
  1.7e-10 from the exact one. A program prepared with bound data differs by
  the same rounding from the program without it where the cached data leaves
  a cell the compiler makes vector code of. That held for `log1pexp` since
  0.1.372 and now holds for the written-out forms.
- On 4,096 cells (AVX-512, Julia 1.10, CPU time per call), beside
  `log1pexp(v)`: `0.5 * z^2` from 43.0 to 9.9 µs, `sqrt(abs2(z) + 1)` from
  35.8 to 11.4 µs, a function of the model's from 47.2 to 10.5 µs, a
  three-term logarithm of exponentials from 84.8 to 26.8 µs. The eight
  written-out softplus forms take 9.4 to 10.1 µs, from 37 to 51 µs;
  `log1pexp(v) + 0.5 * abs2(z)` takes 10.0 µs.
  `benchmark/near_miss/core_spellings.jl` times each spelling.

## 0.1.420

The rows of a cell's sum over `vcat(a, b, ...)` are each operand's rows in
operand order (`_cell_factor_rows`, read by ReactiveKernelsPPL's
`prepare_cell_factors`), so the sum has one term per entry of every operand.
Before, the labels were the first operand's alone: such a sum got too few
terms, and the total its terms add up to missed the later operands' entries.
ReactiveKernelsPPL 0.1.274 builds on this for an observed `@scan`, whose
seeds and steps are concatenated.

## 0.1.419

A plate cell that passes a gather of a computed value to a called submodel
(`y[g] ~ ar1(mu[rows[g]], sigma, phi)`, the cell BRM emits for `AR1Normal`)
reads that value at the cell's rows also when it is computed through a matrix
product (`X * beta`, inline as `lh .+ X * beta` or as a submodel's returned
product, the shape of BRM's population effects), a `vcat` or a product over a
bound sparse factor. The proof that the gather's bound indices are in range
needs the value's full axes before anything runs, and it did not derive them
through those forms. Each cell then computed the value whole, its footprint
held every group's coordinates, and `locality = :error` raised nothing.
Values are unchanged.

## 0.1.418

`prepare_data` also decides the row-length checks and layout branch of a
ragged row sum (0.1.412) whose location rows an earlier plate computed. The
lengths of such rows are data when they are the broadcast of prepared rows,
as for a prediction on each subject's own time grid (`w .* t[s] .+ base[s]`),
but no prepared array holds them, so the sum kept its two checks and its
layout branch: four device-to-host copies per gradient call on a GPU. Read
whole or selected by a prepared one-based row index, including through a
plate that projects one row of a tuple-valued cell, their lengths are now
proven like prepared ones, under `plate_layout = :groups` too.
`prepare_data` returns the selected rows' layout (`_rk_row_layout_…`) next
to the verdict that reads it. Data that fail keep the checks and the branch,
so an invalid row still raises when the function runs, in program order.

## 0.1.417

- A borrowed position reader (`vectorize(...; reuse = true)`) gives each plate
  cell its own shared design again. Since 0.1.399 such a reader keeps the
  storage of its shared design values from one cell to the next, and a call
  that equal cells share (one evaluation per distinct argument tuple) compares
  its arguments by identity first. Where that call read a value its own cell
  had computed into kept storage (rows gathered as `column[rows]`, a dotted
  call, a plate inside the cell), every cell after the first received the first
  cell's result, whatever its own data: wrong values, with no error. A value
  such a call reads, directly or through other values of the cell, now has its
  own allocation in every cell, and a plate inside the cell whose cells the
  call reads keeps no per-cell buffers. The cell's other values keep their
  storage. Owning and scheduled readers and `bound=` were not affected. A
  dependant whose borrowed reader computes a design in a plate of its own
  states 0.1.417 as its floor.

## 0.1.416

- The opt-in generated reverse of summed plates (`with_plate_reverse`, the
  `plate_reverse` preference) again counts a cell's exponential as work its
  value and its slope share. Such work lets a plate take the one pass below
  128 cells, with a buffer per row, or with scalar cotangents only. The test
  for it named `exp`, and since 0.1.371 a native program calls the
  exponential of a number `_native_scalar_exp`, so no cell met it: a Poisson
  regression `y .~ Poisson.(exp.(a .+ b .* x))` was left to the backend at
  every size, and one with a group effect below 128 rows. The test now asks
  the predicate the stable rewrites use for every name of the exponential.
  `benchmark/near_miss/plate_reverse_shapes.jl` reports, for ten model shapes,
  which plates take a one-pass tape and the gradient time with the generated
  reverse on against off.

## 0.1.415

A JAX loop written inside a run-time branch takes no step for a `jax.vmap`
lane that takes the other arm. `jax.vmap` evaluates both arms of a branch
whose condition differs between chains or plate cells and selects. A loop with
an exit or a padded length, or a `while` loop, in the arm a lane does not take
used to iterate on that lane's operands anyway, to its own exit or to the end
of its range. The emitted loop now receives the condition its code runs under:
an enclosing branch, plate mask or padded step, or the one its helper was
called under. A lane where that is false keeps the loop's initial values,
which the branch discards. Selected values and derivatives are unchanged, as
is the guarded scan that reverse AD differentiates.

Measured on the emitted module of a 431-parameter transit-compartment model,
with the condition added to its ten series and time-step loop calls (RTX 5060
Ti, float64, card alone, host load 44 to 55, medians of 8 calls): the gradient
under `jax.vmap` took 0.37 s for one chain and 0.47 s for 64, from 4.0 s and
4.4 s, and the unbatched gradient 0.35 s, from 0.65 s, because the module's
own plate cells select between arms as well. One batched gradient took 3.3
million series steps before and 51 thousand after, with the same value and
gradient.

## 0.1.414

The `1 - logistic(x)` stable rewrite of 0.1.409 reaches a logit mean under
both samplers. A mean-precision Beta or beta-binomial whose mean is the
logistic of a scalar, as in every intercept-only model, was rewritten by the
ordinary sampler only; one whose mean is a vector, by the default
non-allocating sampler only; and one whose predictor adds a group effect
gathered per row, such as `logistic.(a .+ z[pos])`, by neither. Each now keeps
its density and gradient accurate to `eta = ±700` under either sampler, where
the written form is `-Inf` from `eta ≈ 37`. The rules read through a dotted
call materialized with Base's `materialize`, through a declaration to an array
type that leaves the element type free (RKPPL's `mu::AbstractVector`) and the
name it declares, and through a summand gathered from readable names. The
call they read through keeps its own call: only the dotted call inside it is
rewritten, so a materialized value stays materialized and a declaration still
converts. `simplify = false` keeps the written form.

## 0.1.413

- A single-use gathered row product in a native position batch (0.1.411) runs
  its fused loop however its statements are written. `rows = W[index, :]`
  whose only use is an elementwise product with one other array, whose only
  use is a sum over the second dimension, is one read of `W` row by row: the
  product may stand inside the sum or on a line of its own, and the n-by-1
  sum may be taken as it is, under `vec` or under `dropdims(…; dims=2)`. Only
  `vec(sum(X .* rows; dims=2))` and the bare sum in one statement after the
  gather did; the same computation with `scaled = X .* rows` on its own line,
  or with `dropdims`, gathered, multiplied and summed at every position. An
  intermediate with a declared type, a requested one, and one with a second
  reader keep the statements as written, as does a sum over another
  dimension.

## 0.1.412

`prepare_data` decides a ragged plate's row-length checks and its grouped
or expanded sum from the prepared lengths. Data that pass run the grouped
sum with no runtime check or branch, which removes device-to-host round trips
from every GPU evaluation. Other data keep the checks, so invalid rows still
raise when the function runs, in program order.

In a padded export, `prepare_data` likewise decides the bounds check of a
subject scan's table reads at a padded index, optionally guarded by a padded
tag: when every requested index lies within its subject's table rows, the
compiled function drops that check and its mid-program round trip.

## 0.1.411

- The vector logarithm of a summed native plate (0.1.373) takes a sum of
  exponentials however it is written: one `+` call of any number of terms,
  such as `log(exp(a) + exp(b) + exp(c))`, which Julia reads as a single
  three-argument call and which stayed scalar, and terms or partial sums
  multiplied by a nonnegative literal on either side, such as
  `log(0.3 * exp(a) + 0.7 * exp(b))`. Each sum and product is still evaluated
  where it is written, so values and dispatch are those of the source. A
  negative factor keeps the written logarithm and its `DomainError`.
- A single-use gathered row product in a native position batch,
  `rows = W[index, :]` read once by `sum(X .* rows; dims=2)`, runs its fused
  loop for every index that is a one-based vector of machine integers: a
  `Vector` of any such element type, a range, a view. Only `Vector{Int}` did.
  Any other index computed the gather, the product and the sum afresh at every
  position, which was slower and allocated more than the same two statements
  written apart. A `Bool` mask and wider integer types keep the literal
  operations.

## 0.1.410

A native scan computes the parts of its step that read only shared values
(closure captures and `Ref` operands, not the carry, a sequence element or the
`history` vector) once, before its first step, instead of at every step. A
step that reads `mu[rows][t]` now gathers `mu[rows]` once per scan, so one
value and one gradient cost time and memory linear in the scan's length
instead of quadratic. A subexpression of a larger step statement is split out
as `bound=` partial evaluation splits around bound data, never from a branch
arm, a short-circuit operand, a generator or a closure. An empty scan still
evaluates none of its step, and values and derivatives are unchanged.
`@rkppl` cell scans and submodel calls that read a model vector through a
gather (`mu[rows[g]][t]`, `y[g] ~ ar1(mu[rows[g]], sigma, phi)`) are linear
with no change to the model.

## 0.1.409

Stable rewrites at preparation compute `1 - logistic(x)` as `logistic(-x)`,
in the form `exp(-log1pexp(x))` whose reverse stays finite in both tails, and
`1 - exp(x)` as `-expm1(x)`, elementwise for dotted calls. A mean-precision
Beta or beta-binomial whose second shape is `(1 - logistic(eta)) * kappa`,
the form RKPPL emits for a logit mean and the natural spelling of a
user-written one, now keeps its density and gradient accurate to
`eta = ±700`; the written form cancels to zero from `eta ≈ 37`, where its log
density is `-Inf`. A rule now reads a definition's operand that the program
assigns more than once, as long as no statement in between assigns or mutates
it (a plate output), and an inline linear predictor (sums, differences and
products of such operands), so every rule reaches through them. A package's
own formulation of the logistic declared with `_metadata_function`, such as
RKPPL's inverse link, is matched as the logistic. `simplify = false` keeps the
written form.

## 0.1.408

The emitted JAX `select_plate_layout` confirms competing layouts in 12 rotating,
synchronized rounds by default and ranks their median latency per chain (or
projected calls). Reports retain pilot and confirmation samples and name the
score used. `confirmation_rounds=0` and a single effective layout preserve
pilot-only timing. Memory failures remain reported and skip larger widths;
timing callbacks are released between widths. Bound-gradient calibration
shares the timing loop and retains its existing selection policy.

## 0.1.407

Bound JAX gradients confirm overlapping layout timings in interleaved rounds.
`gradient.calibrate(positions)` reports the installed executable's layout
first, along with the reason for its selection and the confirmation samples.

## 0.1.406

The JAX gradient binder passes its snapshot of prepared arrays as executable
inputs. Bindings of the same density can reuse compilation when their prepared
shapes, dtypes, static layout metadata and target match. The layout examples
show how to keep those arrays as inputs when a sampler traces the density.

## 0.1.405

Staged graph assembly can splice a child kernel called with computed
arguments or inside a plate cell. The stored instructions describe only the
child's ports. Each replay splices the child's current graph and records the
call in that build's recipe sources.

## 0.1.404

- A guarded JAX plate cell that reads the row or entry of a shared table its
  own index selects now gathers it before the cell's activity guard. The
  batched gradient then adds one row per cell to the table's derivative,
  instead of building a whole-table derivative for every cell. An active
  cell's index past the table's last row raises a `BoundsError` instead of
  reading a clamped row, and a plate whose shared table has no rows traces.

## 0.1.403

- Prepared JAX modules can group the entries of a ragged plate by a
  data-dependent branch when each outer cell sums its inner plate. Changing
  the number of entries taking an arm can trigger JAX recompilation.

## 0.1.402

- Prepared JAX modules expose `bind_gradient` for batched values and gradients.
  A new batch shape runs the first feasible layout. Callers can bound compiled
  buffer bytes and explicitly calibrate a reusable binding on its device.

## 0.1.401

- Padded JAX exports with eligible subject scans can time the padded and
  real-event walks on the target device. `select_plate_layout` reports the
  schedule and returns the prepared data for the winning gradient batch.
  Timing rows retain every blocked warm call, median latency, elapsed setup
  through the first synchronized result, and total calibration time per row.

## 0.1.400

- A generated JAX plate can share a guarded scalar derivative rule and its
  selected partials across cells with the same unmapped operands. Each cell
  keeps its support test and its own contribution to the derivative.

## 0.1.399

- Native borrowed position readers reuse dense outputs at the two most recent
  nonempty batch widths and reuse lane storage for ordinary numeric
  scalar–array products. Serial readers also reuse storage for eligible
  shared design computations, including `stack` of dense numeric vectors
  along dimension one or two. `prepare_into(reader)` accepts caller-owned stacked
  outputs, including disjoint views of one matrix.

## 0.1.398

- Emitted JAX modules with eligible guarded scan reads expose
  `prepare_guarded_reads(prepared, mode)`. Drivers can select compact or dense
  reads. The layout tuner times both and returns the winning prepared data.

## 0.1.397

- In JAX's `plate_layout=:chains`, `vcat` can prefix a variable-length row,
  including an empty row. Indexed reads and gradients use the row's logical
  length.

## 0.1.396

- JAX exports accept grouped, sequential and round-based layouts for ragged plates.
  A grouped module can time the caller's compiled step on its device at the requested
  chain counts. Prepared input tables retain the integer type of the bound port.
- The padded layout can schedule an eligible subject recurrence over its real events,
  batch independent interval and offset records, and reduce eligible observation
  rows over the observations present. The generated function supports ordinary
  JAX forward and reverse differentiation.

## 0.1.395

Generated JAX functions accept groups of ragged numerical rows. The padded
values travel with one lengths argument containing the group counts and
the per-row lengths. `prepare_data` constructs both arrays from the raw input.
Plate cells can return those groups in tuple fields. Projecting a field
keeps its row count and each row's length.

## 0.1.394

- JAX data preparation preserves the rank of a shared table when the same
  plate also prepares per-cell rows. Shared ragged tables retain one length
  per input row.

## 0.1.393

- `jax_source` supports `eachindex(a, b, ...)` over one-based vectors in
  numerical kernels and data preparation. It checks all logical lengths,
  including the lengths of padded rows, before iterating. Comprehensions
  over these indices also work inside ordinary Julia helper functions.

## 0.1.392

- Indexed JAX event reads can differentiate a subset of packed coordinates against a shared reference point.

## 0.1.391

- Partitioned JAX reads can prepare distinct row coordinates for a unit
  even when the source table is larger than the request. The indexed
  reader reuses point-independent rows in their original observation order.

## 0.1.390

- JAX data preparation can group independent indexed updates by a prepared
  input's positive, negative and remaining entries. The generated function
  maps the selected numerical arm over each group and restores the input order.

## 0.1.389

- A JAX broadcast or plate over an empty padded row contributes zero to a
  masked sum and its gradient, including when a real entry would be used
  as a denominator or the argument of a logarithm.

## 0.1.388

- Regenerated JAX modules skip a guarded matrix exponential and its reverse
  pass when every lane in a `vmap` batch skips the call. Mixed batches keep
  the exponential available for each lane that selects it.

## 0.1.387

Graph generators can reuse compiled assembly instructions while supplying the
operands of the current expansion, including a child graph used in a plate.

## 0.1.386

- Ordinary runtime checks in `jax_source` evaluate the active lanes on the
  device and call Python on failure. Valid batched gradients can run through
  checked loop steps without a Python callback at every iteration.

## 0.1.385

- `jax_source` uses the device integer type for the padding and initial
  values of whole-array `minimum` and `maximum`. Float32 modules can
  reduce prepared integer rows with JAX's 64-bit mode on or off.

## 0.1.384

- Compare `kernel_revision(child)` before reusing a parent that spliced a supplied child. The revision tracks graph edits and public port bindings.

## 0.1.383

- `jax_source` translates `argmax(x)` on numeric vectors to a one-based
  integer index. Ties select the first maximum, including the first NaN.
  Positive zero sorts above negative zero. An empty vector raises when the
  reduction is evaluated.

## 0.1.382

- Exported JAX RK45 solves control local error in the state and its
  sensitivities to the initial state and floating-point RHS inputs.
  Gradients use those forward sensitivities to avoid cancellation near an
  equilibrium. Value-only calls also track them, which can increase their
  cost and step count.
  Regenerate an exported module to pick up the change.

## 0.1.381

- `jax_source` supports `reduce(vcat, cells)` when a cell broadcasts
  independently sized prepared rows. `prepare_data` counts the selected
  entries after singleton expansion, including repeated and empty rows.

## 0.1.380

- A scheduled prefix plate can capture more than 32 operands under
  `type_stability = :error`. Inline and threaded chunks pass those operands
  to the generated cell loop in one tuple. The audit follows the same call.

## 0.1.379

- Native Enzyme preparation checks each opt-in summed-plate rule at the
  exemplar. A skipped plate, an unchecked schedule or a rule Enzyme declines
  uses the ordinary inline derivative. Other plates can keep their checked
  schedules. If the exemplar throws during verification, all plates use
  ordinary differentiation. The visit recorder runs only during preparation.

## 0.1.378

- The generated reverse of a summed plate shares an accumulator when the
  value and a partial derivative sum the same term.
- A prepared rule keeps the exponent range of each bound operand in its
  tape slot. Live operands are checked at evaluation.
- When the range check permits it, a shared reciprocal moves outside the
  row loop, so a crossed Gaussian sweep accumulates its unscaled residual.
- A cell's `ifelse` selects the cotangent of the taken arm directly.
- The generated rule call is inlined into its callable. This restores the
  split reverse through a constant tape slot with registered Enzyme.

## 0.1.377

- A reader that `vectorize` or `prepare_batched` builds with
  `schedule = NativeScheduling(...)` prepares under `type_stability = :error`
  when its program has concretely typed inputs and a data-only prefix plate.
  The code audit (`type_stability_level = :rk` or `:all`) no longer reports
  the launcher that runs a prefix plate's cells across worker tasks. That
  launcher reads the call's worker budget from task-local storage and
  dispatches the cells at run time, once per call of the plate. The audit
  checks the cells it dispatches instead, with the operand types the
  prepared program passes, so at `:all` a client function those cells call
  is still reported. Under the default `type_stability = :warn` the same
  reader no longer logs that warning.
- The table through which a scheduled prefix's cells share a call's result
  is type stable, apart from one read of its untyped slot under its lock,
  which the audit lists as justified. A reduced prefix plate whose cells
  share a call no longer returns that call's table from its plate program,
  whose result type was not concrete.

## 0.1.376

- Indexed JAX events can reuse a data-dependent row lookup across draws.
  An observation grid that reads a single coefficient row for a station
  evaluates that row once and broadcasts it across the observations.
  Dynamic repeated indices use a direct lookup table.

## 0.1.375

- The opt-in generated reverse of summed plates (`with_plate_reverse`, the
  `plate_reverse` preference) takes its one pass on more programs, and where
  it engaged at a loss it no longer does. Measured through the public
  non-allocating sampler on Julia 1.13.1 with Enzyme dogfood, 2,000 rows:
  - A likelihood that a data-bound branch partitions (a count likelihood's
    zero and positive rows) reads its group effects through a composed
    gather. Each part now takes the grouped one pass with one buffer entry
    per group. A grouped Poisson gradient took 0.59 of ordinary Enzyme's time
    and 1.08 of a hand-written gradient's; before, the rule did not engage.
  - Several gathered operands, such as two crossed grouping factors, keep
    ordinary arithmetic under one range check. Before, every cell took the
    separate-exponent quotient: ten times ordinary Enzyme on a crossed
    Gaussian model, now 0.68.
  - Quotient partials use plain arithmetic while their products stay in the
    normal range, with the same bits, and the separate-exponent form outside
    it. A grouped negative-binomial gradient went from 1.09 to 0.80 of
    ordinary Enzyme.
  - A cell that selects with `ifelse` on a predicate over active values is
    differentiated. Before, the plate was refused.
  - The range check behind the shared reciprocal measures the binary
    exponents of the values a sweep reads and charges them against the
    `Float64` range. Before, any value outside 2⁻⁴⁰ to 2⁴⁰ selected the
    separate-exponent sweep. A grouped Gaussian whose response and scale are
    multiplied by 10¹³ or 10⁻¹³ now takes the time it takes at unit scale
    (1.08 and 0.97 µs against 1.00) instead of 38 µs.
  - The program chooses the schedule from operand types and sizes before the
    backend sees the call, and the one-pass reverse no longer depends on
    operands staying unchanged after the primal. Every prepared operator
    (`prepare_ad` and its relatives, over allocating and non-allocating
    kernels) evaluates once at its exemplar. If the backend refused a rule
    call there, the operator is prepared again with the plates inline, as
    without the generated reverse, so no later evaluation pays for a refused
    rule. A plate whose call cannot be checked this way keeps no rule: the
    one-shot forms (`ad_gradient(kernel, backend, ...)`) and a call at the
    operand limit differentiate the plate inline.

## 0.1.374

- Indexed JAX density events can read a value produced by
  `jax.lax.platform_dependent`. When the device selects one implementation
  for the whole batch, `vmap` can batch both the selected rows and their
  gradients. If a branch depends on the individual point, each lane still
  executes only its selected arm, including when a loop carry supplies the
  branch condition.

## 0.1.373

- In a native summed plate, a straight-line cell can use a vector logarithm
  for a sum of Float64 exponentials, including the shifted normalizer of a
  positional categorical likelihood. Preparation applies stable rewrites
  first, so a two-term log-add-exp retains its overflow-safe evaluation.
  The vector logarithm can differ from Base by a last-place rounding step.
  Ordinary reverse mode uses the Base logarithm and its reciprocal partial.

## 0.1.372

- A softplus in a loop the compiler can turn into vector code is computed
  with vector arithmetic. That covers a summed plate whose cell calls
  `rk_log1pexp` or `LogExpFunctions.log1pexp` on a `Float64` beside
  straight-line arithmetic only (`+`, `-`, `*`, `/`, `ifelse`, `max`, `min`,
  `abs`, comparisons, a scalar `exp`), and a broadcast of either that a
  prepared non-allocating program materializes by itself. On a CPU with
  AVX-512 the density of a Bernoulli-logit regression with 3,000 rows,
  `y .~ BernoulliLogit.(logit_p)`, takes about 6 µs where it took about
  38 µs under Julia 1.13 (10 µs from 42 µs under Julia 1.10), and binomial
  and ordered-logistic densities take between a quarter and two fifths of
  their time. Their gradients take about 30% less; the Bernoulli gradient
  takes the same. The swap applies
  where the running process compiles that loop into vectors of at least four
  doubles (AVX2 or AVX-512, where the softplus itself is 1.4 to 6 times
  faster); elsewhere a program runs the code it ran before. A softplus in such a loop can differ from `rk_log1pexp` in its last
  digit, so a density and the value returned with a gradient can differ by
  one unit in the last place per cell. Generated code shows the call as
  `ReactiveKernels._vector_rk_log1pexp(x)` or
  `ReactiveKernels._vector_log1pexp(x)`.
- Everything else runs as before: a plate that keeps its cells; a cell that
  runs a scan, reads an array by index, branches, or calls any other function
  (Base's `log`, say); a softplus fused into a larger broadcast;
  `sum(log1pexp, x)`; a hand-written `log1p(exp(x))`. One call that stays
  scalar keeps the whole loop scalar, and there the vector softplus would
  take twice as long as the one it replaces.
- New dependency: SLEEFPirates 0.6.46, for its `log1p`. It brings 13
  packages and adds about 0.75 s to loading ReactiveKernels. The standard
  library InteractiveUtils is now loaded too, to read the compiled loop's
  vector width.

## 0.1.371

- A summed plate whose cells call `exp` on a number runs as vector code.
  Julia compiles `exp` of a machine float as a call, and that call kept the
  plate's summed loop scalar. A native program now inlines Base's method
  where it calls `exp` on a `Float64` or `Float32`. The density of a Poisson
  regression with 3,000 rows, `y .~ Poisson.(exp.(log_lambda))`, takes about
  4 µs where it took about 13 µs. A total can differ in its last digits, because the
  vector loop adds the cells in another order. Ordinary Enzyme Reverse still
  applies its own rule for `exp`, so gradients are unchanged. Generated code
  shows a statement that is one scalar `exp` as
  `ReactiveKernels._native_scalar_exp(x)` where it showed `Base.exp(x)`.

## 0.1.370

- A program that a package image compiled is reused at run time when the
  package image is part of a system image (PackageCompiler's
  `create_sysimage`), as it already was when the package image is loaded on
  its own. Before, ReactiveKernels registered a package's programs only from
  a package callback, which Julia never runs for a package a system image
  holds, so every such program was compiled again on first use.
  `__init__` now also registers the programs of the packages already loaded
  when it runs.

## 0.1.369

- Indexed JAX density events evaluate events that contain runtime checks.
  Checks that read only data run once, through `_rk_check_event_data`. Checks
  that read the parameters run over the whole event at each selected read,
  including checks under a condition on the parameters.
- Selected rows can read Cholesky factors of a batch of matrices, cumulative
  sums and products at gathered positions, and a concatenation at a traced
  position. They read the entire output of a loop or a scatter.
- A selected read computes each distinct entry it requests once, such as a
  factor shared by many rows, and still never computes an entry it does not
  request. The derivative of a read under a condition keeps only the selected
  rows' residuals, without the data or dense zero cotangents for them. At 149
  stations of the clustered ODL model, one station's value and gradient take
  2.4 ms against 102 ms for the full density. Batches grow linearly.

## 0.1.368

- Preparing a program that calls `rk_ode_rk45_tol` reports no type-stability
  finding in the solver's code at the default `type_stability_level = :all`,
  so `prepare` with `type_stability = :error` no longer refuses it. The
  adapter passes DP5's default step-size controller unresolved, and the
  solver resolves it to the same settings, so every step and result is
  unchanged. Left to its default, OrdinaryDiffEqCore had resolved the
  controller against an untyped placeholder list in `_ode_init`.
  `rk_ode_bdf_tol` is unchanged.

## 0.1.367

- A `float_type = Float32` JAX module solves `rk_ode_rk45_tol` and
  `rk_ode_bdf_tol` in float32 whether JAX's 64-bit mode is on or off, with
  diffrax and in the per-lane CUDA kernel. Before, with 64-bit mode on (as in
  a process that loads a float64 module, such as a ReactiveKernelMethods
  bundle), the diffrax solve's times, state and solution were float64, so a
  lazy branch on the solution failed with `cond branches must have equal
  output types`, and the per-lane kernel's step-size control was float64.

## 0.1.366

- JAX kernels can gather matrix rows with a ragged integer index or a leading
  Boolean mask. Reductions and matrix products use each group's selected rows,
  including repeated indices and empty selections.

## 0.1.365

- Indexed JAX density events can read selected rows of a conditional when
  one arm broadcasts a scalar and the other computes an array. Batched
  values and gradients retain the requested row order and multiplicity.
  Indexed bounded-parameter Jacobians also retain JAX's softplus derivatives.

## 0.1.364

- A JAX ODE module warns once when an active Float32 solve requests a positive
  relative tolerance below Float32 epsilon. The message reports the tolerance
  and how to select Float64 or relax the target. The solver uses the requested
  relative and absolute tolerances.

## 0.1.363

- Scheduled reads use the same compiled worker for small and large batches.
  A single job runs on the calling task, including with `workers=1`.
  **Breaking:** `code_expr(reader)` for a scheduled reader returns a named
  tuple. Use `.worker` to inspect the generated chunk expression and
  `.prefix` for the shared expression (`nothing` when absent).

## 0.1.362

- JAX export supports dense real symmetric eigenpairs and eigenvalues, including
  the RK-owned spectral primitives. `Symmetric(A, :L)` reads the lower triangle
  and `Symmetric(A)` reads the upper triangle.

## 0.1.361

- `jax_source` translates the reduced factors `F.R` and `Matrix(F.Q)` of
  `F = qr(A)` for dense real matrices. A kernel can construct
  `LowerTriangular(A)` or `UpperTriangular(A)`, solve with either factor,
  and compute the Euclidean norm of a real vector.

## 0.1.360

The JAX exporter can trace indexed event values through pointwise operations, reshapes, gathers and reductions. ReactiveKernelsPPL uses this translation to evaluate the rows selected by a runtime partition label.

## 0.1.359

- JAX index expressions such as `row[2:end]` read the logical length of a
  padded numerical row. The same expression works for rows of different lengths.

## 0.1.358

- A bound Normal regression keeps its least-squares statistics in more shapes.
  Binding factors the shared design once with a pivoted QR. When a gathered
  coefficient stands beside shared columns, binding first projects those
  columns and the response off the gathered direction in each group. Each call
  then evaluates the residual sum from the retained statistics instead of from
  the rows. This now applies when the location is affine in the tracked
  coefficients and the scale or precision varies by row through data (`sigma
  .* w`, `sigma ./ sqrt.(p)`), when the coefficients are tuple projections or
  enter through `muladd`, and when one gathered coefficient (`alpha[g]`)
  stands beside scalar slopes or a bound matrix design. For a shared-scale
  regression such as `Normal.(a .+ b .* x, sigma)`, binding compares the
  estimated cost of QR evaluation with the cost of visiting the rows after
  duplicate-row grouping. If the scale guard fails during evaluation, the
  fallback retains that grouping. Grouped intercepts and slopes with a
  centered bound column can use QR from five observations per group when
  the fit is usable.
  Crossed indices, multiple gathered coefficients alongside shared columns,
  and a coefficient that enters nonlinearly or twice keep the authored row
  calculation, and a rebinding whose statistics are not valid falls back to
  it. Priors, Jacobians and input checks are unchanged. `js_source` emits the
  authored rows for such a regression.
- A prepared `vcat` can refill its vector buffer from numbers and dense
  vectors of the buffer's element type, as in `vcat(0.0, alpha)`, when the
  length matches and the inputs do not alias the buffer.
- When an embedded prepared kernel has discarded its source plan, `js_source`
  raises `JSEmissionError` and names the endpoint it could not translate.

## 0.1.357

- A plate cell value that is a lazy branch whose condition the cell's
  concrete operand types decide, such as Stan's scalar and array `+` written
  `typeof(x) <: Number ? x .+ y : x + y` (in the cell, or in a
  function-shaped kernel spliced into it), is lowered as the arm it takes.
  The arm's broadcast then keeps the lowering it has when written alone,
  such as a lazy broadcast its reader consumes, instead of a fresh array in
  every cell. Native Reverse gradients of such a cell allocate what the arm
  alone does: over 100 cells of five entries each, 80 B in one allocation
  instead of 42,560 B in 406 (snag `type-decided-bra-2686ef6f`). A condition
  is decided only when Julia reduces it to a constant for those types, so no
  effect or error is dropped; a condition read from the cell's data stays a
  lazy branch. Values and derivatives are unchanged.
- A short-circuit condition its first operand decides (`typeof(x) <: Number ||
  typeof(y) <: Number`, `typeof(x) <: Integer && …` for a float `x`) now counts
  as decided by concrete types, here and in the selected-row locality of
  0.1.49. Before, the deleted statement Julia leaves before its return kept it
  dynamic.

## 0.1.356

- `prepare_nonallocating` reuses the array a `@traceable` helper creates with
  `zeros` or `ones` (`zeros(Float64, K, K)`, `ones(n)`) and then fills by
  indexed stores. Those stores, and the stores of the `copy(A)` updates of
  0.1.337, may now use scalar locals (`i, j, w = 1, 2, 1.0`, or a temporary
  inside the loop), `if` branches, `+=`-style updates and scalar arithmetic
  such as `sqrt`, `exp`, `log`, `^` and comparisons. A changed size, or an argument that aliases the previous
  result, gets a fresh array. Native Enzyme Reverse through such a helper
  gives the ordinary program's gradient and allocates nothing for it.

## 0.1.355

- On a CUDA device, a `jax_source` module whose ODE right-hand side branches
  (a ternary or `if` in a `@traceable` function, which becomes a
  `jax.lax.cond`) or selects with an integer index compiles again. 0.1.353's
  per-lane kernel picked a branch with an int32 `select_n`, which Pallas'
  Triton lowering refuses, so such a module failed with `Failed to parse
  Triton module: … 'arith.select' op operand #0 must be bool-like`. It now
  selects with bool predicates only, as XLA lowers `select_n`. Pallas'
  interpreter accepts either, so the tests read the kernels' jaxprs for it.

## 0.1.354

- A finding of `ad_derivative_report` (and of the derivative check at
  preparation) in the program ReactiveKernels generates names the statement
  it is in: its `frames` hold `macro expansion` at `rk:<value>:1`, `<value>`
  being the value the statement assigns, the name `ad_cost_profile` reports
  (`(other statements)` for code between statements). Before, Enzyme's report
  dropped those statement scopes, whose line was 0, and such a finding named
  only the generated body (`RuntimeGeneratedFunctions.jl:243` above
  `codegen.jl:8664`), and Enzyme merged the calls of one function in
  different statements into one finding. Each scope now has line 1 (a line
  node without a file after its `push_loc` and after its `pop_loc`); the
  compiled code and its derivative are unchanged. This also corrects native
  debug info, so the frames of profile samples and backtraces too: on Julia
  1.10, code of the generated body itself (a call that is not inlined, a
  buffer Enzyme keeps) after a block's first statement read as that
  statement's, and from Julia 1.12 code between two statements read as the
  earlier one's. Code of a plate's loop outside its cells, such as the
  buffers Enzyme keeps for the loop, is in `(other statements)`, as in
  `ad_cost_profile`.

## 0.1.353

- On a CUDA device, a `jax_source` module integrates each `rk_ode_rk45_tol`
  solve per lane in one Pallas (Triton) kernel, instead of diffrax's
  batched while loop. Every vmapped call (plate cells, a sampler's chains)
  joins one kernel call; each lane steps with its own step sizes, and only
  the 32 lanes of a program wait for each other. The kernel takes diffrax's
  `Dopri5` steps (first step, tableau, PID control, dense output, per-output
  budget, retry of a non-finite trial, failure statuses), so values match the
  CPU module up to rounding. Gradients are forward-mode sensitivities carried
  through the kernel and contracted by a custom VJP: the derivative of the
  same discrete solve. On a density with a five-state solve in each of 24
  plate cells, a batched value and gradient of 64 chains took 45 ms instead
  of 431 ms on a shared RTX 5060 Ti. `rk_ode_bdf_tol` keeps diffrax's
  `Kvaerno5` on CUDA, with forward-mode sensitivities; so does a right-hand
  side the kernel cannot evaluate, with a warning. CPU modules are unchanged.
  `RK_JAX_ODE_KERNEL` (or the module's `RK_ODE_KERNEL`) is `auto`; `off` keeps
  diffrax on CUDA, `interpret` runs the CUDA path on any backend in Pallas'
  interpreter. The ODE section of the JAX guides is now its own page,
  "JAX ODE solves" (`docs/src/jax-ode.md`).

## 0.1.352

- The opt-in generated reverse of summed plates (`with_plate_reverse`, the
  `plate_reverse` preference) now runs on top of the optimized program.
  Enabling it no longer disables summed-plate factoring, bound least-squares
  statistics or product batching, so a prepared density is the same program
  with it on or off. A plate summed from bound statistics stays with the
  backend, and `plate_reverse_report` says so.
- A plate call takes a generated rule only where a one-pass schedule applies
  to its operands: a gather with fewer groups than cells, a joint value and
  slope cut, or an additive nested total. Every other call runs inline, as
  it does with the generated reverse disabled. The two-pass rule is no
  longer used. `plate_reverse_report` still answers `"rule"` when a rule
  exists for the plate; the call decides whether to take it.
- Measured on six natural PosteriorDB ports (public sampler, Julia 1.13.1,
  Enzyme dogfood 0.13.221, one thread, a loaded shared host), value and
  gradient with the generated reverse on divided by off, default settings:
  EarnHeight 0.94, NES1984 1.02, WellsDAAEC 1.03, Mesquite 0.98,
  KidscoreMomiq 1.02, RadonVariableInterceptNCMN 0.81. Before this change the
  first, second and fifth were 17.9, 16.5 and 7.2, because enabling it
  replaced their bound statistics with a per-row rule.

## 0.1.351

- Under Enzyme reverse mode, a derivative rule no longer copies the arrays
  held inside an unchanged input, such as a struct, tuple or view passed as
  `Const` data, when the loaded Enzyme carries the dogfood repair
  `overwritten_reachable_data` (Enzyme.jl dogfood `8a381501` with libEnzyme
  `05ce259c`). That repair makes `EnzymeRules.overwritten` cover the data
  behind the references an argument holds. The adapter reads such an input in
  place when its flag is unset and the rule's result is a bits value or an
  array of numbers whose memory overlaps none of the input's arrays. That
  check covers the arrays of a mutable struct such as a `Dict`, and costs
  one comparison per array, not per element. Before, every array inside a
  container was copied on each reverse call. For example, one weight read
  from a struct of 65,536 numbers took 524,464 B per gradient, where it now
  takes 128 B. A rule's pullback over a BRM GMRF footprint grew from
  105,440 B at 256 states to 1,190,928 B at 4,096 states, and now takes
  34,208 B at both. Without the repair, or in split mode, those arrays are
  still copied. So are they when the caller writes, after the rule's call, to
  memory Enzyme cannot show is apart from the input. A prepared RK program
  that stores the rule's result into its output buffers does this, so a BRM
  GMRF coefficient row read through a prepared query still copies the
  footprint: 15.5 MB per row Jacobian at 4,096 states.

## 0.1.350

- A tuple selector's derivative accepts a fixed-size immutable array port or
  field, such as a StaticArrays `SVector`, beside mutable arrays. It crosses
  the derivative as `Ref` storage like a scalar, so `ad_accumulator_storage`
  gives it a `Ref` that `ad_accumulate!` adds into, and a gradient returns
  the array type unchanged.

## 0.1.349

- A code finding of the type-stability check in a function the prepared
  program calls now lists the calls that reach it, outermost first, under the
  heading "The prepared program reaches it through these calls". Each call shows
  the signature the function is compiled and checked for, the program's value
  whose statement makes the call (``computing `mu` ``), and the argument types the
  call passes where that signature is wider, such as pass-through varargs
  compiled as `Vararg{Any}`. Its frames follow, innermost first. Each signature
  a function is compiled for is now its own finding. Before, such a finding
  named only the function's own frames, so it did not say which statement of the
  program called the function, or with which argument types. The warning's
  once-per-process key includes the calls.

## 0.1.348

- The native loop for non-strided matrix products checks the shared dimension
  directly. This removes a generic multiplication from the compiled derivative
  that made strict `prepare_ad` and `prepare_ad_hvp` refuse a valid row-gather
  product.

## 0.1.347

- With MutatingFunctions loaded, `prepare_into` automatically reuses private
  storage for eligible dense numerical computations, including matrix products
  and nested broadcasts. The writer copies the result into the caller's array.

## 0.1.346

- A program generator can reuse lowered graph construction instructions across
  fresh definitions in one evaluation module. Each evaluation builds its own
  graph from the current definition's recipe sources and helper bindings.

## 0.1.345

- `prepare_into` prepares an ordinary Julia kernel to fill a caller-supplied
  array. One writer can alternate destinations across calls. A supported final
  broadcast writes directly, and other kernels run once and copy their array
  result.

## 0.1.344

- JAX exports retry an adaptive ODE trial that overflows from a finite state.
  A recovered solve returns its values and differentiates through its accepted
  steps. The caller's tolerances and per-output step budget still apply.

## 0.1.343

- Concurrent kernel preparations can read their project preferences safely on
  first use. A preparation's keywords still override the project settings for
  its nested preparations.

## 0.1.342

- The generated reverse of a summed plate preserves finite quotients and
  seeded derivatives when a shared divisor is subnormal or an intermediate
  product would overflow. It checks the input range before reusing a shared
  reciprocal and otherwise evaluates the original division.

## 0.1.341

- A kernel prepared with `prepare_nonallocating` can reuse the factor matrix for
  `cholesky(Symmetric(A))` on strided Float32 or Float64 matrices and for
  `rk_cholesky_lower(A)` on strided real matrices. A change in size or an
  input that aliases the previous factor gets fresh storage. Both operations
  preserve the caller's covariance and use their ordinary triangle conventions.

## 0.1.340

- `jax_source` can flatten plate cells that prepend scalars to a prepared
  ragged row with `vcat`. Each scalar contributes one entry per cell,
  including cells whose ragged row is empty.

## 0.1.339

- For real vectors, `jax_source` now emits `x * transpose(y)` as a matrix
  with one row per entry of `x` and one column per entry of `y`.
  In a ragged plate cell, the scalar inner product `transpose(x) * x`
  sums only the valid entries.

## 0.1.338

- The log rising factorial and its shape derivative keep intermediate products
  finite in Float32 for the supported small-count product calculation.
  JavaScript can emit the shape derivative's digamma fallback through `tanpi`.

- The generated reverse of a summed plate now includes the derivative of a
  shared value first computed inside a lazy branch, including when the
  prepared program introduces an alias for its scalar input before the loop.

## 0.1.337

- `prepare_nonallocating` reuses the result of a dense numerical `copy(A)` in
  a `@traceable` helper that fills the copy with indexed stores and returns it.
  For example, a row replacement written as a loop over `eachindex(v)` keeps
  the original matrix intact even when `v` is a view into it. A changed shape
  or an input that aliases the previous destination gets a fresh result.

## 0.1.336

- `prepare_nonallocating` reuses the vector behind a dense row-vector
  product. Transposed and adjoint vectors multiplied by a dense matrix
  of the same BLAS element type now follow ordinary Julia's rounding.

## 0.1.335

- `ad_cost_profile` accepts `min_samples` and `max_sample_seconds` to spend
  additional sampling time on a value or gradient pass with few observations
  of the calling thread. The default keeps one fixed window per pass.

## 0.1.334

- The opt-in generated reverse of a summed plate can vectorize dense
  derivatives when each cell writes to distinct storage. For a grouped
  derivative, it also checks whether successive group indices address
  consecutive entries in the parameter and gradient buffers. It vectorizes
  verified spans and processes the remaining observations in order.

## 0.1.333

- `jax_source` preserves the dtype of signed and unsigned 8-, 16-, 32- and
  64-bit integers in scalar result casts, typed constructors, and prepared
  arrays. With JAX's 64-bit mode off, 64-bit device dtypes use 32 bits.
  Adding two `Int32` counters now works as the body of a JAX loop with an
  `int32` carry.

## 0.1.332

- A scheduled reader used in a package precompile workload retains its serial
  driver and generated call for the sample's input types. A fresh process can
  reuse them for small batches alongside the worker code for larger batches.

## 0.1.331

- `prepare_nonallocating` reuses buffers for mixed scalar and range indexing, dimensional reductions of strided views, and broadcasts that gather array entries. Rank-changing reshapes can reuse their headers when the prepared kernel owns the source buffer.

## 0.1.330

- Strict cell queries on Julia 1.12 and 1.13 recognize captured
  comprehensions and row-building loops, including helpers that read a
  shared array and compute only the requested trajectory's rows.

## 0.1.329

- Streaming a plate into `logsumexp` skips the first floating-point
  correction from an empty total. Subsequent cells compute a stable
  correction with a nonpositive exponent. This speeds up short support
  reductions inside a larger observation plate.

## 0.1.328

- When every row of a bound plate selects the same branch arm, subsequent
  bindings with the same arm and cell rewrites reuse its prepared program.
  Each binding evaluates its own guard and refreshes its bound values. This
  speeds up preparing a regression sampler with a new vector of response scales.

## 0.1.327

- `stage_reverse` and `reverse_cut` check the number of arguments supplied
  at the call. Enzyme Reverse can now use a valid residual tuple even when
  Julia cannot infer its length.

## 0.1.326

- Reading a nonempty batch with `NativeScheduling` in a package-image
  workload warms the scheduled prefix and position workers even on a
  single-threaded builder. An explicit `workers=1` warms the serial path.

## 0.1.325

- `prepare_nonallocating` also buffers `hcat` (as it did `vcat`),
  `permutedims` of a matrix, and `cumsum` / `cumprod` along a constant
  `dims`: each fills a cache it owns from the second call on, where it
  allocated a fresh array on every call. `permutedims` of a vector keeps
  allocating, because Base returns a reshape that shares the vector's memory.
- `end` and `begin` inside an index, a tuple value such as `(a, b)`, and a
  destructuring assignment `a, b = f(x)` or `z, _ = f(x)` in a `@traceable`
  body no longer send that body to the whole-statement fallback, so the
  buffered steps around them stay buffered.

## 0.1.324

- `jax_source` again names private helpers for prepared kernels after the
  captured endpoint or requested result. For example, a truncated Cauchy
  prior calls `_standardized` and `_standard_logccdf`, and their docstrings
  identify the quantities they compute.

## 0.1.323

- A binding prepared on exemplars (`prepare(graph; have, want, bound,
  exemplars)`, and an authored kernel's `prepare(spec; bound, exemplars)`)
  takes the graph's bound-preparation cache, as a binding without exemplars
  already did. The cache keys an entry on the exemplars' call signature as
  well, so a later binding of the same bound ports and signature runs only its
  data prefix and shares the first binding's compiled residual, typed for the
  same exemplars. Before, every such binding planned, partially evaluated,
  lowered and compiled afresh. Its kernel's values are unchanged.
- `prepare_nonallocating` of a kernel a bound template produced shares the
  non-allocating program of the template's earlier bindings, per exemplar
  signature, passes and settings, and gives each kernel its own copy of the
  unfilled step caches. `prepare_ad` over non-allocating kernels that share
  one step program keeps the differentiated program per active input and
  seeded-cache state: each binding seeds its own caches, concretizes them and
  computes its own folded values. Values and gradients equal a fresh
  preparation's bitwise.
- ReactiveKernelsPPL's `prepare_sampler` prepares on all three, so a sampler
  or SMC target on another binding of one build (cumulative `update_smc`
  data, say) costs that binding's data work: on a three-coefficient Bayesian
  regression (one thread, strato2) a new binding took about 5 ms, against
  170–280 ms before (snag `rkppl-smc-with-d-80655b87`).

## 0.1.322

- A summed plate nested in another plate's cell, such as the positions of a
  whole-event law, runs once per distinct row of its bind-time caches per
  lane of the enclosing plates, weighted by its row count, as a top-level
  summed plate over repeated bound rows does since 0.1.184. A cached row index
  into an array that is the same in every row (a `fill`, an `hcat` of fills,
  numbers and bound columns with equal rows) does not tell positions apart,
  so a species' all-zero sites of `hcat(fill(theta, n), never)` occupancy
  operands are one cell. Values agree with the plate's sum to rounding; no
  exception moves. `simplify = false` keeps every position.
- `size(x, d)` and `length(x)` of a live array built in a plate cell by
  `fill` with bind-time dimensions, or by `hcat`/`[a b]` of such arrays,
  numbers and bind-time arrays (through a check returning it), are bind-time
  values, so the work they feed is cached at binding.

## 0.1.321

- `jax_source`: a plate over a padded vector of tuples of numbers, such as
  the stacked step outputs of a scan inside a plate cell whose length comes
  from the data, maps that vector as a padded group vector: its cells are
  masked by its length. Before, the plate passed that single length to every
  cell as if each tuple had a length of its own, and `jax.vmap` raised
  `ValueError: vmap was requested to map its argument along axis 0, which
  implies that its rank should be at least 1, but is only 0` (RKPPL's
  `group_random_walk` and marginalized `@plate` cell filters). Tuples with an
  array or tuple field keep their per-entry lengths as before.

## 0.1.320

- A compiled reactive state invalidates per element where it can. With an
  index, `touch!(state, x, index)` and `mutate!(f, state, x, index)` say that
  only those elements of the HAVE array `x` changed (an integer or
  `CartesianIndex` of `x`, or a collection of them; checked before `f` runs).
  An authored plate that reads `x` only at its own cell (an iterated argument,
  with the plate's axes) then reruns just those cells, at once, through the
  native kernel of one cell that `plate_cell` lowers, and a `Float64` `sum`
  over the plate is updated by the cells' difference instead of summed again.
  Every other dependent of `x` is invalidated as before. A single-site move of
  `theta[j]` read through `sum(plate(theta, y) do ... end)` therefore costs
  one cell, not one per element.
  - The plate's values are bitwise those of a whole recomputation. The sum's
    running total is compensated (Neumaier) and summed whole again once as
    many cells have changed as the plate has, so it equals a fresh `sum` to
    within rounding, not bitwise.
  - A plate value already returned by `get!` is never overwritten (the next
    change copies the buffer first). A frozen plate or sum stays frozen; a
    value installed by `assign!` or `freeze!` recomputes from its recipe on
    the next change; `copy` and `copyto!` carry the incremental state.
  - Without an index, `touch!` and `mutate!` are unchanged. A plate's
    one-cell kernel is prepared on the first change that names its elements,
    so preparing a state costs what it did; a kernel that cannot be prepared
    warns once and leaves its plate to recompute whole.
  - Measured on a single-site MH move of `theta[j]` that reads the total
    (the Gen-home-turf benchmark's hand-authored arm; gordito, Julia 1.10.12,
    one CPU, host load about 45), median per move at J = 10 / 100 / 1,000 /
    10,000: typed ports 0.50 / 1.45 / 9.8 / 87 µs without the index and
    0.48 / 0.48 / 0.54 / 0.73 µs with it; untyped ports, as in the benchmark,
    1.3 / 2.1 / 10.8 / 131 µs and 1.1 / 1.9 / 2.1 / 1.8 µs. The total after
    20,000 moves is within 2e-16 of a fresh sum. Preparing the state took
    3.3–3.5 s cold and 1.0 s for a second program, as on 0.1.316; the first
    move that names elements prepares the one-cell kernel (about 4 s cold,
    1 s warm).
## 0.1.319

- A derivative rule that retains arrays for its reverse pass (a
  `derivative_rule`, and RK's own rules such as the one behind RKPPL's
  `NormalIDGLM`) no longer makes the check of the derivative native Enzyme
  compiles refuse the gradient under `type_stability = :error` at
  `type_stability_level = :all`. Retention snapshots those arrays with
  concretely typed code instead of Base's `deepcopy`, whose
  `@nospecialize` argument compiled to a boxed `jl_invoke` that the check
  counts as run-time dispatch, even where a program never takes that path
  (snag `rkppl-ark-dogfoo-72035cd9`: an AR(K) regression through
  `NormalIDGLM`). What is retained, borrowed or copied is unchanged.
  Residuals that hold a mutable container other than a dense array of bits
  values (a mutable struct, an array of arrays) still take `deepcopy`, which
  the check reports where Enzyme compiles the rule into the derivative.

## 0.1.318

- `rk_affine_logistic`'s derivative rule computes both sigmoid slopes, σ(u)
  and σ(-u), from one `exp(-abs(u))`. It evaluated `exp(-log1pexp(-u))` and
  `exp(-log1pexp(u))`, two `log1pexp` and two `exp` in every gradient call.
  The primal is unchanged. Both slopes are within 1.1 ulp of a 256-bit oracle
  (up to 6 ulp before), and a tail slope such as σ(-40) stays representable.
  Together with ReactiveKernelsPPL 0.1.221 this halves the gradient of an
  interval-bounded `@scan` (snag `ukdrivers-log1pe-1df47969`; numbers in that
  package's changelog).

## 0.1.317

- A primal-only `rk_log1pexp(x)` (a value without a derivative, such as a
  Bernoulli-logit density's value) skips work in both tails: it returns `x`
  for `x >= 34` without an `exp`, and `exp(x)` for `x < -37` without a
  `log1p`. The values are the same Float64 bits as before. A derivative still
  runs the joint value/partial recipe, unchanged. Logits far from zero, as at
  a sampler's random initial points, made the value pay one `exp` and one
  `log1p` per row where `LogExpFunctions.log1pexp` pays at most one `exp`.
- `ad_cost_profile` counts the time of a program RK compiled for a recipe's
  expression, such as a scalar derivative rule's `exp(-abs(x))`, towards the
  statement that calls the rule. Before, it counted it as `(other statements)`,
  which hid a rule's cost from the statement that called it.

## 0.1.316

- A compiled reactive state (`prepare_reactive`, and the recipes
  `prepare_reactive_nonallocating` does not reuse in place) runs an authored
  plate, a `plate_cell` value and a scan with the loop `prepare` emits for that
  recipe. Before, its getters called those operations' fallback methods, which
  ran each cell through the scalar kernel's own call and typed the result at
  run time: about 130 ns and 7 allocations per plate cell, and 3.6 µs and 74
  allocations for one `plate_cell` read, where `prepare` takes nanoseconds and
  allocates nothing. Values, invalidation, `freeze!` and `assign!` are
  unchanged; with concretely typed ports a cell read after `set!` of its index
  allocates nothing. Preparing the state now also prepares each such recipe,
  which costs about what `prepare` costs to compile its loop.

## 0.1.315

- A summed plate whose cells the compiler sums by contiguous index runs (a
  gathered operand such as RKPPL's `beta[county_idx]` over grouped data) reads
  the same once-per-call reciprocal scale `exp(-u)` as its flat loop. Before,
  only the flat loop read it, and the run-grouped loop, the one that runs on
  such data, computed `exp(-u)` in every cell. A Normal likelihood whose
  location keeps a shared term beside a gathered slope, such as
  `alpha .+ beta[county_idx] .* x`, divides by its scale in every cell, so
  its density cost more than its own gradient. Values and derivatives are
  unchanged: both forms compute `y * exp(-u)`.

## 0.1.314

- With Enzyme's dogfood repair `derivative_report_reachability` (dogfood
  `db46ba80` or later), the derivative check of `type_stability_level = :all`
  and `ad_derivative_report`'s `unstable` also count run-time dispatch and
  boxes in code the derivative runs without differentiating it (Enzyme's
  `sweep = :primal`), since that repair marks error-only code such as error
  message builders `throw_only`. Calls inside Julia's own functions there stay
  exempt, as in the primal check, which treats their bodies as leaves (logging
  machinery included). Without the repair, that code stays left to the primal
  check, as in 0.1.312.

## 0.1.313

- `jax_source` and `js_source` translate a program in Julia's latest world,
  so a function that defines a program's helpers, `@traceable` functions or
  kernels and then translates it gets the same module as a translation from
  the top level, with no `Base.invokelatest` around the call. Before, a
  helper defined after the calling function began read as a function with no
  method: `jax_source` raised `JAXEmissionError` ("the function `f` has no
  applicable Julia method for argument types (Float64)"), or listed a
  data-only definition calling it in `UNTRANSLATED`.

## 0.1.312

- A native-Enzyme gradient runs the derivative Enzyme compiles, not the
  prepared program's own code, and the type-stability check now covers it. At
  `type_stability_level = :all` (the default), every `prepare_ad*` with
  `AutoEnzyme` (or a `SecondOrder` with an `AutoEnzyme` part, so also
  `prepare_sampler` and `rk_logdensity_problem`) evaluates its operator once at
  the exemplar, compiling it as `warm = true` does, and reads Enzyme's report
  of the derivatives that evaluation ran. Calls the derivative dispatches at
  run time, calls Enzyme differentiates at run time, and boxes, on paths that
  return, are `type_stability` findings: warned once per process, or refused
  with `TypeInstabilityError` under `type_stability = :error`. `:rk` and
  `:values` still check the primal only.
- New setting `ad_allocations = :ignore | :warn | :error`, a keyword of every
  `prepare_ad*` and a preference of the same name, scoped like
  `type_stability`: it warns about or refuses (`DerivativeAllocationError`)
  allocations in that derivative, on Julia's heap or native (Enzyme's tape,
  which `@allocated` does not count). The default, `:ignore`, only lists them.
  A setting other than `:ignore` checks the derivative at every level.
- New `ad_derivative_report(f)` and `ad_derivative_report(prepared, args...)`
  return an `ADDerivativeReport`: every derivative Enzyme ran for the code, its
  findings with source lines, and the unstable calls and allocations among them.
- Reading the derivative needs Enzyme's dogfood repair `derivative_report`
  (dogfood 83ff174a or later). With any other Enzyme nothing changes, except
  that a preparation checked with `type_stability = :error` or with
  `ad_allocations` warns once per process that the derivative is not checked.

## 0.1.311

- `ad_cost_profile` now reports the time a program spends managing memory, so
  a gradient whose excess over its value is allocation, freeing or garbage
  collection is named as such instead of being booked on whichever statement
  ran it. Each `ADCostPart` gains `primal_memory_seconds` and
  `gradient_memory_seconds` (time allocating, freeing, zero-filling or
  copying in Julia's runtime or the C library, including native Enzyme's
  `malloc`/`free` of the reverse pass's tape) and `callees` (the functions,
  neither Julia's nor RK's own, that the statement's time is spent in, such
  as a model's helper). Every sample inside a garbage collection now counts
  as `(garbage collection)`, not as the statement whose allocation started
  the collection, which varied between runs and hosts. The display adds a
  memory-management summary line and the columns `memory` and `mostly in`
  (the largest callee, when it holds at least half of the part's gradient
  time).

## 0.1.310

- JAX source scans a padded sequence with `history` (a dose list per ragged
  row of a plate): a step past the row's length runs no body and keeps the
  carry and history, so its reads of padding reach neither a value nor a
  derivative. The result carries the row's length. Before, it was refused.
- A later plate selects one cell of an earlier plate's vector cells by index
  (`units[k]`). Before, it was refused as "a ragged array without its
  lengths".
- A vector slice between ends that are data (`x[(p + 1):(p + q)]`) or that the
  trace knows, read from a padded vector, translates, with Julia's
  `BoundsError` for a nonempty range outside the vector. Padded rows of one
  length stored with different widths broadcast and scan together.
- `prepare_data` passes a vector of records whose vector fields differ in
  length per record with those fields padded and `<name>_lengths`, the tuple
  of their lengths (`None` for a number field). Before, NumPy refused it.
- Fixed: a record a source region returns is read by its field names in the
  caller, and only in the entries that use it (`KeyError`).
- Fixed: NaN reverse-mode gradients, with correct values, when a data-sized
  allocation filled by a loop reached a function with no finite derivative at
  zero (`sqrt`, `log`) through a masked reduction. Every padded array a loop
  carries now leaves it repeating its last valid entry.

## 0.1.309

- Added `ad_cost_profile(value, value_and_gradient; seconds, threshold,
  allocations)` and `ad_cost_profile(prepared::PreparedADKernel, args...)`:
  where a prepared program's value and native gradient spend their time,
  split by the program's statements. It times warm calls of both and, unless
  `threshold` is given and the gradient ÷ value ratio does not exceed it, runs
  each under Julia's sampling profiler and `Profile.Allocs`, attributing every
  sample of the calling thread to the statement it ran. The result, an
  `ADCostProfile` of `ADCostPart`s, lists each statement's value and gradient
  time per call, their ratio, its samples and its Julia heap bytes; the parts
  add up to the whole. Statements are named after the assigned value (`mu`,
  `plate_<name>` for a plate cell's statement); `(other statements)`,
  `(outside generated code)` and `(garbage collection)` hold the rest.
- Every program RK compiles now runs each statement that assigns a value in a
  source scope named after it (`Expr(:meta, :push_loc, Symbol("rk:<name>"))`,
  the lowered form of a macro expansion), which is what lets a profile of the
  fused native Enzyme gradient name the statement each reverse-pass sample ran.
  Scopes are debug information only: values, gradients and warm times are
  unchanged (measured on a Linux fleet host, Julia 1.10.12, Enzyme dogfood with
  libEnzyme `5639cd2f`: an RKPPL Student-t model with a scan, bit-identical
  values and gradients, warm gradient 63.98 against 65.95 µs and 67.33 against
  67.76 µs in two alternating processes, and no change in preparation or
  first-gradient compile time). `code_expr` and every reader of a compiled
  program's source see it without the scopes. Stack traces of an error inside
  a prepared program now name the statement as a `macro expansion` frame in
  file `rk:<name>`.
- New dependency: the `Profile` standard library.

## 0.1.308

- Fixed: with `branch_arms = :all`, a plate cell with several lazy branches
  side by side whose conditions read bound data was split into one plate per
  combination of their arms, 2^k plates for k branches, also for combinations
  no lane can take. A law with a few dozen flag branches never finished
  preparing. Such a cell is now one plate whose loop decides each
  branch per lane: its program grows with the branches, and one program still
  serves every binding. A lone branch, with any branches nested in its arms,
  is still one plate per leaf arm, as before, and `:taken` is unchanged.
  Values and gradients are unchanged. Measured on a Linux fleet host
  (Julia 1.10.12): 24 independent branches prepare in 1.2 s as one plate;
  with 2 or 3 independent branches, density is faster at every size (3 branches
  over 2000 rows: 15.75 → 13.39 µs), gradients over 200 rows or more 5–11%
  slower (17.57 → 18.54 µs) and over 10 rows faster (0.16 → 0.10 µs), and
  the first gradient compiles in 0.2–0.4 s instead of 0.9–1.9 s.

## 0.1.307

- **Fix:** a rebuild of one program reuses the code compiled for the first
  build again when the program holds a lazy branch whose arms are calls, such
  as a censored location-scale observation (`censored(Normal(...); lower =
  ...)`, whose arms run the distribution's endpoints). Since `b78ce392`
  (0.1.206) an ordinary branch carries its arms' graphs, and a body that
  embedded the branch kept them, with the value ids of the build that made
  them. So every rebuild compiled its readers and their derivatives again:
  for BRM's `brm_nlme_model` of one specification built a second time in a
  process, about 40 s of preparation and 120 s of `check_protocol`. A law
  kernel that every build shares, whose child kernel's branch reads the
  observation, compiled again at every preparation, of the same build too:
  preparing re-keyed the shared branch's graphs. The embedded branch now
  leaves its graphs out; lowering still reads them from the plan. Values are
  unchanged.

## 0.1.306

- JAX source translates `vec` and `reshape` of a matrix (or any array of
  rank two or more) of records in device code, such as a plate's records
  over `collect(Iterators.product(a, b))`: `vec` is the vector of those
  records in Julia's column-major order, each field (nested fields too)
  flattened alike, so `map(vec(records)) do r; r.field end` reads it as it
  reads a vector of records, and `reshape` keeps that linear order. Records
  keep their fields' lengths. A padded array's `vec` takes its valid records
  first, as `vec` of a padded numerical array orders its entries; `reshape`
  of it raises `JAXEmissionError`, as for a padded numerical array. Before,
  the module raveled or reshaped the tuple of field arrays and failed in
  Python (`TypeError: ravel requires ndarray or scalar arguments`).

## 0.1.305

- `@traceable` takes `@inline` and `@noinline` on either side of it
  (`@traceable @inline f(x) = ...`, `@inline @traceable f(x) = ...`). The
  method keeps the hint and the recorded source omits it; before, the first
  spelling was refused at definition and `jax_source` refused the second.
- Fixed in JAX source since 0.1.296: `x === nothing`, `x !== nothing` and
  `isnothing(x)` of a data-only value that is `nothing` or a tuple or array
  were refused (`the function isnothing calls itself`). Host preparation
  compares such a value with Python's `is None` again.

## 0.1.304

- A device JAX helper's write to its array argument now also reaches the
  caller from inside a `for` or `while` loop, an `if` arm, or the right side
  of a `&&` or `||`, where the construct does not itself assign that local
  (`for i in eachindex(t); result[i] = step!(cells, weights); end`): the
  construct carries the local, as it carries one it assigns. A loop or
  branch carries each outer local its body passes to a function whose
  `@traceable` source may write that argument, by index or through a
  helper it calls. Before, these calls raised `JAXEmissionError`.
- **Fix:** the right side of a `&&` or `||` whose value is used ran
  unconditionally in JAX when it rebound a local, by an index write or a
  helper's write to its array argument (`t = x > 0 && step!(w, x) > 0`), so
  the module wrote `w` where Julia skips the right side, a different value
  and gradient. It now runs only where Julia's does.
- A write the emitter cannot see before translating the loop or branch (a
  helper called through a name bound inside its body, a provider's source)
  still raises `JAXEmissionError`.

## 0.1.303

- JAX source translates a splatted tuple or named tuple in a tuple literal
  or a call (`(a, rest(...)...)`, `tuple(a, rest...)`, `f(t...)`), in
  `@traceable` source as in plain lowered helpers: it passes the tuple's
  fields, whose count is its type's. A helper that recurses over a record's
  field names and splats each step's result (`NamedTuple{names}(...)` of
  per-field values) therefore emits, unrolled over the names, never over
  data. Splatting a vector, whose length is data, still raises
  `JAXEmissionError`.
- A device JAX function whose helper writes an array argument in place
  (`w[i] += x`, also through a helper it calls) now writes the caller's
  array, as Julia's does: the function returns each written array after its
  value, and the caller rebinds the local it passed, so later reads (another
  helper's, or a sequential update across calls) see the write. Before, the
  write was dropped silently and the emitted module computed a different
  value. Writes before a helper's own `w = copy(w)` reach the caller, later
  ones the copy. A write the caller cannot rebind (inside a loop or branch
  that does not assign that local, to a value another kernel statement
  reads, to an expression other than a local name or a new array, or to an
  argument the helper also rebinds inside a loop, branch or `let`) raises
  `JAXEmissionError`.

## 0.1.302

- JAX source translates device `for` loops, generators and comprehensions
  over a vector's elements, over `enumerate` (one-based positions) and over
  `zip` of vectors (to the shortest), with destructured targets. Each is the
  runtime loop over the positions, so emitted source does not grow with the
  data and `jax.grad` differentiates it; a padded row's elements take lazy
  steps to its length. Loop targets stay the loop's own.

## 0.1.301

- `jax_source` host preparation collects and sorts tuple records without
  coercing their fields, including `issorted`, `by` field projections,
  dictionary generators and broadcast lookups. Local named helpers preserve
  writes to captured collections. `all` and `any` with a predicate stop at
  the first deciding element; numerical array equality preserves shape and
  exact integer comparisons. Host loops and generated JAX bodies remain
  bounded as input lengths change. The guides describe host preparation on
  its own page, `docs/src/jax-host.md`.
- `jax_source` reads a submodel's fixed-shape output (an `LKJCholesky`
  factor's diagonal, since 0.1.291) from the submodel's result. The caller
  named a local of the submodel's body instead, a Python `NameError`.

## 0.1.300

- `js_source` translates one element of a range: `r[i]`, `r[begin]` and
  `r[end]` (so `lastindex(r)`) for `a:b`, `a:s:b` and a vector's index range
  (`eachindex(x)`, `axes(x, 1)`). The element is computed from the range's
  ends, without building the window it selects, and a position outside the
  range is Julia's `BoundsError` with Julia's message. Before, each of these
  raised `JSEmissionError`, and a helper had to slice first (`x[r][1]`), which
  copies the window and also checks its far end.

## 0.1.299

- `jax_source`: a `map` do-block whose elements are numerical arrays of one
  shape (a plate record's vector field, `map(records) do r; r.nested.y end`)
  is a vector of dense rows. `first`, `last`, indexing, `similar`, `eachindex`
  and loops read each row as the array it is. Before, a helper reading such a
  row raised `JAXEmissionError: a ragged array without its lengths`.
- `jax_source`: a `map` do-block over entries with lengths of their own (rows
  of a ragged vector, records whose fields are padded rows) maps each entry
  with its lengths and returns the lengths of padded results beside them.
  Before, a `map` over a ragged vector of vectors computed on the device read
  each row's padding as entries, so a reduction of the mapped values returned
  a wrong value; records with padded fields failed in Python.
- `jax_source` translates `for x in xs` over a vector's entries in device code
  as the loop over `eachindex(xs)` that reads `xs[k]` into `x`. The loop
  variable is local to the loop, as Julia's is.
- `jax_source` translates `similar(A)`, `similar(A, T)` and `similar(A, [T,]
  dims...)` of numerical arrays, `sum` of a vector of dense rows (Julia's `+` of
  the entries, refusing an empty collection as Julia does), and generators
  over dense rows. `sum` of a vector of rows with lengths of their own raises
  a `JAXEmissionError` instead of failing in Python.
- `jax_source`: `eachindex` of a ragged vector of vectors, or of a vector of
  records with padded fields, ranges over its entries. Before, a loop over it
  used the rows' lengths as its count and failed in Python.

## 0.1.298

- `js_source` reads, indexes and iterates a vector of records that a recipe
  or helper builds, such as `[k(d) for d in dose]` where a prepared kernel `k`
  returns a named tuple, or a helper returns a tuple or named tuple: `length`,
  `eachindex`, `x[i]`, `x[indices]`, `x[a:b]`, `@view x[a:b]`, `for`,
  comprehensions and generators with their filters and reductions, `count`,
  `any`, `all`, `isempty`, `filter`, `map`, `findfirst`,
  `sum(f, x)`, broadcasts, `copy`, `collect`, `push!` and `x[i] = r`. Field
  projections such as `[r.a for r in records]` and `getproperty.(records, :a)`
  give vectors of that field's type. These vectors remain internal values:
  `types=` inputs and constants keep the vector types listed in the guide.

## 0.1.297

- `jax_source` converts a value stored into an array (`A[i] = v`, `A[i, :] = row`,
  `A[i] += v`, and a row stored into a vector of vectors) to the array's
  element type, as Julia's `setindex!` does: a `Float64` value stored into a
  `Float32` array is rounded to float32 in the emitted code. JAX's
  `.at[i].set(v)` performed that cast implicitly, with a FutureWarning
  ("scatter inputs have incompatible types") that a later JAX release turns
  into an error. Stores whose value already has the array's dtype are
  unchanged.

## 0.1.296

- JAX source translates nearest-loop `break`, convergence `while` loops,
  acyclic lowered helper branches, `@simd`, static Boolean `Val` arguments,
  numerical array destructuring, chained comparisons and integer parity.
  Data-dependent iteration stays in runtime loops. Unbounded loops need an
  authored rule for reverse differentiation.
- Optional numerical scalars cross device branches with a presence flag;
  `something` and `isnothing` retain their native lazy behavior.
- Real-vector `evalpoly` uses a runtime Horner loop, including checked
  `c[1:n]` prefixes. Padded lengths survive conditional results and tuple
  destructuring; bounded `min`/`max` range ends retain their capacity proofs.
  Matrix allocations can carry one logical extent across padded axes.
- General `derivative_rule` calls emit authored JVP and activity-selected
  staged VJP adapters through JAX's `hijax.HiPrim` API (tested with 0.12.0.1).
  Padded array ports retain their logical lengths and exclude padding from
  cotangents. Runtime checks remain guarded under branches and batching.
- Derivative regions retain their source plans for backend emission. Native
  calls keep concrete execution tables and do not read the retained plans;
  embedded native copies omit that build-time metadata.

## 0.1.295

- `jax_source` translates empty `NamedTuple()` constructors in prepared
  recipes and helper bodies, including kernels with no inputs and nested
  numerical records. Empty records retain the same representation as `(;)`.
  Literal field-name tuples in type parameters also support the typed
  constructor spelling `NamedTuple{()}(())`.
- Numerical record plates retain empty fields and derive their mapped axes
  from the first stored numerical leaf, including when empty fields come first.
- Prepared type-constructor recipes use the existing JAX constructor
  translations, including numeric conversions.

## 0.1.294

- `jax_source(...; data = ())` prepares input-free recipes on the host when
  they have no device translation, including constant Cartesian products.
  Data preparation needs no dummy input; live numerical parameters remain
  function inputs, and device-supported constants still fold in the functions.

## 0.1.293

- JAX emission preserves structural `NamedTuple` field names obtained from
  type parameters or `keys(record)` through local bindings, tuple selection,
  and helper arguments and results, including host data preparation. Record
  values and array lengths remain runtime inputs, with ordinary reverse
  differentiation preserved.

## 0.1.292

- `js_source` lets an authored plate read concrete tuples and named tuples
  produced by an earlier plate, including records containing ragged vectors.
  Field projections retain runtime iteration and the producer's shared work.
- Plates read vector views directly from their parent and broadcast singleton
  views and ranges alongside other inputs, including empty inputs.
- Reshaping a vector or vector view into a matrix keeps shared storage and
  nonnegative runtime dimensions, so hierarchical latent matrices can be emitted too.
- Numeric-vector and vector-view `cumsum` and `cumprod` use cumulative loops.
- Matrix columns support a vector of row indices with checked runtime gathering.
- Borrowed graph gathers retain their parent through plates; ordinary helpers
  accept view arguments while preserving their loops and lazy reads.
- Bound numbers, ranges and numeric tuple/named-tuple fields stay in module data
  storage, including input-check arguments, instead of specializing function bodies.

## 0.1.291

- `@traceable` and `TraceableSource` accept body-level early returns, including
  guards before loops. Recorded source preserves their lazy continuations;
  native methods keep their authored control flow. Loop-crossing returns remain
  unsupported.
- JAX source supports `continue`, short-circuit conditional writes, and internal
  nested-vector buffers with fixed-width numerical rows and `isassigned` state.
  Prepared integer-data bounds size allocations such as
  `isempty(ids) ? 0 : maximum(ids)`, including inside ragged cells. Loops retain
  their bodies across changing data sizes. Unsupported row alias mutations,
  helper argument mutation, and direct public buffer outputs are diagnosed.
- Device loops can read homogeneous numerical tuples at computed integer
  indices, including source `ntuple` lambdas with an authored `Val` arity
  behind an early-return guard. Empty padded buffer cells are guarded before
  evaluation, preserving ordinary gradients of shared arguments; integer
  reductions of cell data request prepared bounds for their allocations.

## 0.1.290

- `jax_source` supports plate cells returning numerical tuples and named
  records with nested records and array fields over multiple mapped axes.
  Subsequent plates retain field lengths and the record array's own padding;
  empty axes skip cell execution. Mapping and ordinary JAX reverse differentiation
  keep bounded bodies as data sizes grow.

## 0.1.289

- `js_source` preserves Julia's `Float64` spelling in `string` and string
  interpolation, including error messages: integral floats retain `.0`,
  signed zero and infinities retain their Julia spelling, and scientific
  notation uses Julia's exponent thresholds. Integer counts stay integers.

## 0.1.288

- `jax_source` prepares Cartesian products of data-bound numerical ranges
  and arrays with runtime host iteration. Collected products retain Julia's
  shape, first-axis-fastest order and empty axes. Homogeneous numerical
  tuple arrays cross to JAX as one array per field with the same shape,
  for compiled plates, indexing and reductions; source bodies do not grow
  with supports.

## 0.1.287

- Accept keyword arguments in `@traceable` methods and translate their calls
  in JAX functions and host data preparation. Required and typed keywords,
  dependent defaults, shorthand calls and nested helpers retain Julia's
  semantics. Keyword values remain runtime helper arguments.
- Preserve `on_error = :ignore` through captured helper calls with keywords.

## 0.1.286

- JAX host preparation translates `findall(vector)`,
  `findall(predicate, vector)` and `Dict(zip(keys, values))`, including
  `eachindex` values and dictionary lookups inside data-only plates.
  Searches return one-based positions, zip remains reusable and stops at its
  shortest input (its zero-argument form remains infinite). Dictionaries
  preserve duplicate-key replacement and Julia's `isequal` key semantics.
  These operations retain runtime loops,
  including for empty inputs, and can supply standalone `prepare_data`
  definitions without Julia-computed intermediate values.

## 0.1.285

- `jax_source` keeps predicates and arithmetic over prepared integers static
  when argument names overlap backend names, such as `isfinite(n)`. Those
  calls use the existing NumPy translation instead of leaving a traced JAX
  value in a Python conditional. Lazy guards and ordinary gradients are
  preserved, including when prepared data are passed to a jitted function.

## 0.1.284

- Add the internal log rising-factorial numerical graph used by distribution
  kernels. Small integer offsets evaluate chunked products and their shape
  partial together; other offsets use the optional SpecialFunctions extension.
  The ordinary derivative adapters come from that one graph, and the product
  loops retain their runtime count.

## 0.1.283

- `jax_source` preserves padded length bounds through integer addition,
  subtraction and multiplication by input-shape expressions. A helper can
  allocate at `(1 + length(parameters)) * length(row)` when `row` is ragged;
  its capacity comes from the input shapes during JAX tracing. Signed
  arithmetic tracks both interval endpoints, and loops retain their runtime
  structure. One emitted module continues to accept different input sizes.
  Zero-capacity buffers skip the last-entry read when padding a loop result.

## 0.1.282

- `js_source` translates nested vectors of numbers and Booleans, including
  ragged and empty groups: literals, inputs, bound data, indexing, iteration,
  comprehensions and plate cells retain their nesting. `vec` preserves the
  vector and `reduce(vcat, rows)` concatenates one level with runtime loops.
  Prepared kernels can consume those vectors inside another kernel.
  `js_run` preserves the nested
  output types and applies its typed-array mode to numeric leaves.

## 0.1.281

- `js_source` translates nested tuple literals and tuple `length`, including
  calls in validation helpers. It also translates `fill!` of numerical and
  Bool vectors with supported element conversions, preserving aliases and
  converting the fill value once even when the destination is empty. The
  destination length remains a runtime value. Reads of reassigned locals
  retain their values, including the temporary reused by keyword sorters.
  These operations let BRM's
  type-stable fixed-domain HSGP basis emit with scalar or per-axis mode counts
  and retain its input checks.

## 0.1.280

- `jax_source`: the cells of a plate whose cells fill their stored rows (an
  earlier plate's vectors or matrices of one fixed shape, such as one 3×3
  propagator per step length) reach a later plate that maps them as dense
  arrays, without lengths, so `size` and `length` of one cell are static there.
  Before, each cell carried its stored size as a padded length, and a helper
  that checked a typed argument's dimension (StanBlocks' `@juliacompat`
  `matrix[3, 3]` check, `size(x, i)` with `i` the helper's argument) raised
  `JAXEmissionError: size of a padded value along a computed dimension`.
- `jax_source`: `size(x, d)` of a padded value (a ragged row in its cell) along
  a dimension `d` that is static while JAX traces, such as a helper's integer
  argument, is the row's length along its padded axis and the stored size
  along another, as for a literal dimension. It raised the same error before.

## 0.1.279

- `jax_source` takes `rejecting`, the names of module functions that answer
  `-inf` where a numerical method cannot produce a value at a valid input
  (natively a `ReactiveKernels.NumericalFailure`), as a log density outside
  the model's support does. An ODE solve's exceeded per-output budget and
  failed solve are such failures. The module emits them as
  `jax.experimental.checkify` checks, which leave every plate cell's `vmap`,
  scan step, branch and loop as values, and evaluates its functions through
  `checkify`: those `rejecting` names return `-inf` for the whole evaluation,
  also under `jax.jit`, `jax.grad` and `jax.vmap`, and the others raise, as
  before, with the same message. Invalid ODE inputs and every other runtime
  check still raise. The module's other runtime checks are then `checkify`
  checks too, so the first failure in program order decides, as natively: a
  check on a failed solve's state (a solve continuing from it) neither raises
  nor hides the failure. A module without such a failure is unchanged.
- Such a module needs a JAX whose `checkify` has `checkify.Error.has_error` and
  differentiates a `custom_vjp` (every diffrax solve) after a check. No JAX
  release has either: jax 0.12.0.1 gives a wrong or failing gradient there
  (`benchmark/repro_jax_checkify_custom_vjp_control_flow.py`). Branch
  `jax-v0.12.0.1-checkify` of `https://github.com/nsiccha/jax` carries both;
  without them, the module refuses to import with an `ImportError` naming it.
- A JAX ODE solve fails where its step size falls below 16 ulps of the latest
  time, or where it steps from a non-finite state or its error estimate is
  not finite, as the native solve stops as `DtLessThanMin` or `Unstable`.
  Before, a finite-time blow-up (`dy/dt = k y²`) rejected steps until
  diffrax's limit of 2³¹ − 1 steps, about 220 s an evaluation, and only then
  failed; it now fails at once. Values and gradients where the solve
  succeeds are unchanged.

## 0.1.278

- `jax_source`: host `prepare_data` translates more ordinary data-only Julia,
  with native-equal values, so a `@traceable` data helper keeps its natural
  spelling:
  - typed comprehensions `T[f(x) for x in xs]`, each element converted as
    Julia's `convert` does (`nothing`, or a non-integral value for an integer
    type, raises), and nested generators `[f(i, j) for j in a for i in b if c]`;
  - `push!` and `append!` onto any local vector (a literal such as `[0.0]`, a
    `vcat` or slice result, an input): it becomes a Python list, a fresh copy,
    so an input is never written; `sizehint!(v, n)` returns `v`;
  - `x[findfirst(p, x)]` and `x[findfirst(p, x)] = v`, raising
    `ArgumentError: invalid index: nothing of type Nothing` as Julia does;
  - `issorted(v)` and a scalar `isless(a, b)` in Julia's order (-0.0 before
    0.0, every NaN last, then `missing`); `isless` of numbers also in the JAX
    functions;
  - `Set`: `Set()`, `Set{T}()`, `Set(v)`, `in`, `push!`, `union!`, `delete!`,
    `length`, `isempty`, with Julia's `isequal` membership (-0.0 and 0.0 two
    keys, every NaN one). A set is not iterated: Julia iterates it in its hash
    order, so that raises `JAXEmissionError`;
  - `(; a, b) = nt` destructuring (also in the JAX functions), `view(x, r)`,
    `@view x[r]` and `@views`;
  - anonymous functions (`d -> d >= 0.0`), called where host code calls them:
    `filter(f, v)`, `filter!(f, v)` (shrinking a list in place), predicates.
    One reading locals of its own code is not passed to another helper.
- `jax_source`: a host helper that writes its argument in place (`rv[k] = x`,
  `push!(rv, x)`, `sort!(rv)`, also through a helper it calls) writes its
  caller's vector, as Julia's does, whether or not the caller reads the
  result: `merge_into!(scratch, a, b)` used to write a copy, so the caller's
  `scratch` was silently unchanged. The caller passes its own local (a copy of
  an input or constant first, a list when grown); a slice or other expression
  there raises `JAXEmissionError`.
- `jax_source`: after a branch or loop, a host local that is a list on one
  path and an array on another is read as an array, never as a Python list
  (`rv .* 2` of a list repeated it).

## 0.1.277

- `ReactiveKernels.jax_source` with `data` partitions a top-level plate by the
  branches of its cell whose condition reads only the plate's data (a
  censored row's `y <= lower`), also when they sit inside an arm of a
  parameter-dependent branch (RKPPL's support guard). `prepare_data` returns,
  for each pattern of those decisions, the 0-based positions of the cells that
  take it (`<value>_lanes_<k>`) and the order that restores the plate
  (`<value>_lane_order`); the functions run one `jax.vmap` per pattern over its
  cells, each translated with the pattern's conditions decided, so a cell
  evaluates only the arms it takes. Before, the plate was one `jax.vmap` whose
  batched `jax.lax.cond` evaluated both arms on every cell: a censored
  Student-t response ran its incomplete-beta continued fraction on every row,
  not only on the censored ones. The patterns follow the cell's source (every
  pattern has its plate, also when no cell takes it), so the module text does
  not depend on the data. Values and gradients are unchanged. A plate with
  more than eight patterns, a mapped argument that is not a vector of numbers,
  or a value that is not a vector of numbers stays one `jax.vmap`.

## 0.1.276

- `js_source` translates arithmetic on `Bool`s as Julia does it, with native
  values and types: a `Bool` operand of `+`, `-`, `*`, `/`, `^`, `min`/`max`,
  a comparison or another function of Julia's own, next to `Float64`s,
  `Int64`s or other `Bool`s, runs Julia's method for those operands,
  translated from its typed code. `(a .> x) .+ (b .> x)` gives `Int`s,
  `w .* (v .> x)` gives `Float64`s, `true * true` stays a `Bool`, and the
  zeros keep their signs: `false * -Inf` is `-0.0` and `false + -0.0` is
  `-0.0`, as natively. `Int(b)`, `Float64(b)`, `float(b)`, `convert`,
  `promote`, `zero`, `one` and `oneunit` take a `Bool` (`0` or `1`). `sum` of a
  `Bool` vector counts its `true`s, and `+`, `-`, `*` and `/` of `Bool`
  vectors translate like those of number vectors. Before, each was refused
  with "`+` with argument types (Bool, Bool) has no JavaScript translation".
- `js_source` reads the `BitVector` of a comparison broadcast (`x .> c`) like
  a `Vector{Bool}`: `sum(x .> c)`, `count(x .> c)`, `any`/`all` of it and
  `w .* (x .> c)` translate, with Julia's types (`Int` from `sum`). A
  `BitMatrix` is still refused.
- `float` of an `Int` is a `Float64` while translating, as natively. It used
  to keep the `Int` type, so a later `^` or `div` could take the integer path.

## 0.1.275

- `js_source` emits a `const` global array the code reads: a vector, or a
  matrix as an array of row arrays, of `Float64`, `Int64` or `Bool` becomes a
  module-level array (`const _rk_const_LEVELS = [50.0, 100.0];`) holding its
  value at emission, emitted once, which the module reads and writes as the
  kernel does the global. A broadcast over one (`scale .* LEVELS`, `2 .* LEVELS`,
  `x .+ GRID`) loops over it with Julia's length rules. Such a broadcast used
  to recurse until a bare `StackOverflowError`, and any other run-time use
  was refused with "pass it as a kernel input"; an array without a JavaScript
  value (a `Vector{String}`) is still refused by name, now also inside a
  broadcast. `jax_source` already emits these arrays as literals.
- A matrix bound at preparation is a frozen module constant of frozen rows,
  as a bound vector is; a run-time use of one was refused.
- A broadcast known while translating inside another (`x .+ (2 .* 3)`) is
  fused like any other; it was refused as having a non-concrete element type.

## 0.1.274

- `js_source` translates predicates over tuples, matrix literals, matrices
  built element by element and matrix slices, with native results and native
  errors:
  - `all(f, t)`, `any(f, t)` and `count(f, t)` of a tuple, and `all(t)`,
    `any(t)`, `count(t)` of a tuple of `Bool`s: `f` is called on each
    element with that element's own type, and `all`/`any` stop at the first
    element that decides them, as Julia does (`all(a -> length(a) == n,
    axes)`, `all(>=(1), rows)`); a function that may return something other
    than a `Bool` is refused by name;
  - matrix literals of numbers: `[a b; c d]`, `[a b]` and `Float64[a b; c d]`,
    in a plain helper (`hvcat`, `hcat`, `typed_hvcat`, `typed_hcat`) and in a
    kernel's recipe (RK's `_native_hvcat` and `_native_hcat`), in Julia's
    element type; a layout `hvcat` rejects raises Julia's error where the
    literal is;
  - `Matrix{T}(undef, m, n)` for `Float64`, `Int64` and `Bool`, and writes
    `m[i, j] = x`, `m[:, j] = v`, `m[i, :] = v`, converting to the element
    type and checking positions and lengths as Julia does;
  - `diag(m)`, and `extrema(v)` of a vector;
  - matrix slices `view(m, :, j)` and `view(m, i, :)`, checked where they
    are made: an element read and `length` read the matrix, and a function
    of the whole slice (`extrema`, `sum`, `minimum`, `maximum`, `collect`, …)
    reads it as it is when it is read; a write through a slice is refused;
  - a tuple of values of one type (pairs of bounds, axis vectors) read at a
    position computed at run time, where only tuples of numbers were;
  - a closure built on every pass of a loop (`all(v -> lo <= v <= hi,
    axes[j])` inside `for j in 1:d`), holding the values it captured on
    that pass.

  So the LKJ density of a Cholesky factor written as a matrix literal
  (`lkj_corr_cholesky(eta).logpdf([1.0 0.0; r sqrt(1 - r^2)])`) emits, and a
  type-stable Hilbert-space GP basis written with these operations emits and
  matches native (snag `js-source-all-pr-b15faf4f`).

## 0.1.273

- `js_source` translates the quantiles of RK's distribution laws:
  `standard_student_t`, `student_t`, `normal`, `lognormal`, `exponential`
  and `gamma`. It also translates the gamma law's `cdf`, `ccdf`, `logcdf`
  and `logccdf`, and direct calls of SpecialFunctions' `beta_inc`,
  `beta_inc_inv`, `gamma_inc` and `gamma_inc_inv`. Node agrees with native
  to about 1e-13 relative or better; far below 1e-15 the vendored code is
  the more accurate side.
- **`beta_inc` and `beta_inc_inv`** come from pinned stdlib-js `betainc`
  and `betaincinv` (Boost's `ibeta`), with Julia's argument checks and
  special cases. SpecialFunctions' code there is not concretely typed, so it
  cannot be translated.
- **`gamma_inc` and `gamma_inc_inv`** translate from SpecialFunctions' own
  Julia code. stdlib-js's `gammainc` is inaccurate above a shape of about
  1000.
- **Emitter coverage for that code:**
  - stepped ranges (`n:-1:1`, `a:s:b`), constant or computed at run time:
    iterated, with `length`, `first`, `last`, `step` and `isempty`;
  - `ntuple(f, Val(n))`, `cumprod` and `cumsum` of a tuple, `map` over a
    tuple, and `minmax`;
  - `findfirst` of a predicate over a tuple, with `something`;
  - `iszero` and `LazyString` exception messages;
  - splatting a tuple computed at run time.

## 0.1.272

- `jax_source`: a `for` loop to a padded row's length (`for t in 1:length(r)`
  over a ragged row in a plate cell, or `eachindex(r)`) runs no body past the
  row's end. It used to run the body at every step up to the padded width and
  select the carry with `jnp.where`, so a body that is not finite at a step
  Julia never runs (`log(length(r) - t + 1)`, say) gave the right value but
  `jax.grad` NaN. Each step is now a lazy branch, as a counted `while` to a
  padded length has been since 0.1.263 (`jax.lax.cond` per step; under
  `jax.vmap` the untaken arm's reads go through `stop_gradient`).
  CONTRIBUTING.md, "Lazy branches".
- After such a loop, and after a counted `while` to a padded length, an array
  padded by that length repeats its last valid entry in its padding, the
  padding every padded value holds. Before, an array written at the loop
  index got the body's values at the padded steps, which were valid only when
  the body was.

## 0.1.271

- `js_source` translates more of the Base a plain helper uses over a window
  of a series, with native results and native errors:
  - the comparison predicates `==(x)`, `!=(x)`, `<(x)`, `<=(x)`, `>(x)`,
    `>=(x)` and `isequal(x)`, wherever a predicate is taken: `count`, `any`,
    `all`, `filter`, a generator's condition, and `findfirst`/`findlast`;
  - `findfirst(p, v)` and `findlast(p, v)` of a vector or a range, and of a
    vector of `Bool`s, giving the position or `nothing`, and `isnothing`;
    a predicate that does not return a `Bool` is refused by name;
  - `sum(f, v)`, `maximum(f, v)` and `minimum(f, v)` of a vector or a range,
    `f` a function, a closure or a predicate (`sum(abs2, x .- y)`,
    `sum(isnan, x)`): a sum is pairwise as Julia's is, and an empty source
    gives Julia's result (`sum(abs2, Float64[])` is `0.0`) or its
    `MethodError`;
  - `x[a:b]`, a checked copy of the window (`BoundsError` out of bounds);
    `collect` of a range or a vector;
  - `merge` of named tuples (`merge(nt, (; a))`), later fields winning, in
    Julia's field order;
  - `abs2` and `isequal` of numbers.

## 0.1.270

- `js_source` translates Julia's irrational constants (`π`, `ℯ`,
  `MathConstants.γ`, and those of any package's `@irrational`, such as
  `IrrationalConstants.log2π`) through Julia's own methods for them, with the
  native values. Arithmetic rounds the constant to the float it promotes to
  (`log(tail * π)` multiplies by `Float64(π)`); a comparison rounds it up or
  down as Julia does, so `x < π` holds for `x == Float64(π)`, and `==` is
  false; `ℯ^x` is `exp(x)` and `sin(π)` is `0.0`. A call of three or more
  operands (`2 * π * r`) folds from the left, as Julia's method does. A
  constant times or over a vector or matrix (`π * v`, `A / ℯ`) is the
  broadcast Julia's method makes. A helper given `π` is specialized on it
  rather than taking it as a parameter. Native execution is unchanged.

## 0.1.269

- `js_source` translates matrix arithmetic on its row-array matrices: `*` of
  matrices, vectors, scalars and the transposes `m'`, `transpose(m)` and `v'`
  (chains such as `A * B * v` and RK's own recipe product included); `+` and
  `-` of matrices; `sum`, `prod`, `maximum` and `minimum` of a matrix, whole
  or with `dims = 1` or `2`; `vec` (a fresh vector in column order, where
  Julia's shares the matrix's memory); `permutedims`; `zeros`, `ones` and
  `fill(x, m, n)`; and broadcasts over matrices, columns and rows with Julia's
  shape rules, in place into a matrix too. `prod` of a vector translates.
  Errors are Julia's (`DimensionMismatch`, `ArgumentError`, `MethodError` for
  an empty `maximum`). `\`, factorizations and indexing a transposed matrix
  stay refused by name.
- `js_source`: a range of length one in a broadcast against a longer vector,
  `(1:1) .+ x`, is broadcast like a vector of length one. It read
  `start + i` before and returned wrong values silently.
- `js_run` decodes a `BitVector` or `BitMatrix` output (a comparison
  broadcast such as `x .> 0`) to that type.

## 0.1.268

- `js_source` emits prepared kernels, bound data included. The new
  `js_source(kernel; types, name)` takes a kernel as `prepare` returns it
  (a flat, tuple or shaped WANT), such as one prepared with
  `prepare(spec; have, want, bound)` or an RKPPL query from `prepare_query`:
  its module's function takes the kernel's remaining HAVE values and returns
  what the kernel returns. `types` defaults to the kernel's exemplar types.
  A recipe of another kernel may call such a kernel too
  (`probability = QUERY(unconstrained)`); the call becomes a module-level
  function translated from the kernel's plan, once per kernel and argument
  types, as `jax_source` translates one. In both, bound numbers are literals
  and bound vectors of `Float64`, `Int64` or `Bool` are frozen module
  constants, emitted once. Before, `js_source(kernel)` had no method, and a
  recipe calling a prepared kernel failed (up to 0.1.263 with "the
  expression `$(Expr(:static_parameter, 4))` as an operand has no
  JavaScript translation").
- A kernel's input checks (`input_check!`, such as ReactiveKernelsPPL's
  packed-length check of `unconstrained`) run at the entry of a `js_source`
  module's function, raising the native exception. Before, every module
  skipped them: a packed point of another length returned values where the
  native kernel raises `ContractValidationError`.
- `js_source` translates `vcat` of vectors and numbers of the result's
  element type (RKPPL's `vcat([e])` coefficients) and `*` of strings (the
  message a check builds). Native execution is unchanged.

## 0.1.267

- `ReactiveKernels.js_source` translates `rk_ode_rk45_tol`. The emitted module
  integrates with the Dormand–Prince 5(4) method of the vendored
  [`@reside-ic/dopri`](https://github.com/mrc-ide/dopri-js) 1.0.1 (MIT,
  pinned and bundled in `src/js_vendor/`, its licence in the bundle), copied
  into a module only when it integrates an ODE, and drives it as the native bridge drives OrdinaryDiffEq's `DP5()`:
  the same argument checks and exception types, one continuous solve on the
  normalized time span, outputs from the dense interpolant, at most
  `maxsteps` accepted steps between consecutive outputs, and a
  `JuliaError` named `ODESolveFailure` with `retcode` and `t` where native
  throws one: `MaxIters` for the budget, `Unstable` where the step size
  vanishes (as native's does after a blow-up or a NaN in the right-hand
  side). The library takes its own step sequence, so values agree with
  native to the solvers' accuracy, not to rounding: within the requested
  tolerance on smooth problems, and as close to the true solution as native
  is where the global error exceeds the tolerance. `rk_ode_bdf_tol` stays
  refused, now naming itself instead of an internal `isempty`.
- `js_source` modules take and return `Matrix{Float64}`, `Matrix{Int64}` and
  `Matrix{Bool}` as arrays of row arrays: `m[i][j]` is Julia's `m[i+1, j+1]`.
  A matrix without rows keeps its column count as a `cols` property of the
  outer array (`Object.assign([], { cols: 3 })` for `zeros(0, 3)`; `[]` is
  0×0). Inside a module `m[i, j]`, `m[:, j]`, `m[i, :]`, `size`, `axes`,
  `length`, `firstindex`, `lastindex` and `copy` translate. `js_run` passes
  and decodes matrices, with `Float64Array` rows under
  `vectors = :float64array`.
- `js_source` translates vector literals, `[a, b]` and `Float64[a, b]`, with
  Julia's promotions.

## 0.1.266

- `js_source` translates lazy iterators over a vector or a range: a
  comprehension with a condition (`[f(x) for x in v if p(x)]`), a generator
  over a filter or over another generator, and `Iterators.filter`, consumed by
  `collect`, `sum`, `maximum` and `minimum` (each also with `init`), `count`,
  `any`, `all` and `isempty`. Each is one loop that calls the functions in
  Julia's order. A reduction folds from the first element (or `init`) as
  Julia reduces an iterator, so a generator's `sum` is Julia's to the last
  bit, and an empty iterator gives Julia's result or its error. `argmin`,
  `argmax`, `findmin` and `findmax` of a vector (Julia's order: the first
  `NaN`, then `-0.0` before `0.0`) and `filter` of a vector translate too, and
  a helper may read a module's constant, such as `Iterators.filter`. Before,
  these raised `JSEmissionError` (`Base.Iterators.Filter … has no JavaScript
  translation`).

## 0.1.265

- `js_source` translates keyword calls of plain helpers, named tuples built
  and read in a recipe or helper, and destructuring. `f(x; a, b)` inlines
  `f`'s keyword sorter: inference decides its checks of the keyword names,
  defaults computed from other arguments are emitted, and the body function
  becomes a JavaScript function of the keyword values. A keyword `f` does not
  take, or a required one left out, throws Julia's `MethodError` or
  `UndefKeywordError` when the call runs, as natively. `(; a, b)` and
  `NamedTuple{names}(tuple)` build an object, and `x.name` reads it.
  `a, b = t` destructures a tuple or named tuple, and a generator over a range
  written in the source (`a, b, c = (zeros(n) for _ in 1:3)`). A call whose
  result inference knows to be a constant, and that has no effect and cannot
  throw, is that constant whatever its arguments: `LogExpFunctions.log1pexp`
  and `logistic` translate through their type-dependent thresholds. A local
  that holds values of several types is read with the type inference knows
  where it is read. Also translated: `Vector{T}(undef, n)` and `similar(x)`
  (filled with zeros), `x[index]` for a vector of indices (`BoundsError` before
  any element is read), and `@view x[a:b]` read by `sum`, `length` and
  indexing. Native execution is unchanged.

## 0.1.264

- `js_source` translates RK's distribution laws, so a browser module computes
  the same law the RK, RKPPL and BRM models compute. Examples:
  `standard_student_t(nu).cdf(z)`, `student_t(nu, location, scale).logpdf(x)`,
  and `normal`, `lognormal`, `exponential` and the `gamma` density from
  ReactiveKernelsDistributionKernels, in a recipe, a plate or a comprehension.
  Before, every law with a special function raised `JSEmissionError`.
- **Special functions:**
  - SpecialFunctions' `erf`, `erfc`, `erfcx`, `gamma`, `loggamma` and
    `logabsgamma` call C libraries or read a `Float64`'s bits. The module
    computes them with pinned stdlib-js implementations that RK carries in
    `src/js_vendor/`, copied into a module only when it uses them.
  - Their Julia special cases and `DomainError`s are kept.
  - Functions built on them, such as `logbeta`, `logerfc`, `log1pexp` and
    `log1mexp`, translate from their own Julia code.
- **Emitter coverage for the code under those laws:**
  - tuples: a read at a position known while translating or computed at run
    time, destructuring, and `first`/`last`;
  - a method's static parameters;
  - `evalpoly` with a coefficient tuple;
  - `promote`, and `oftype` with an irrational constant;
  - `isinteger`, `real`, `copysign`, and `iseven`/`isodd` of a `Float64`;
  - checked math (`sqrt`, `log`) of an `Int64`;
  - RK's guarded native calls.
- **Agreement:** Node agrees with native to about 1e-14 relative or better,
  far tails included.
- **Distributions.jl objects:** a law written with them (`cdf(TDist(nu), x)`)
  is refused with a `JSEmissionError` that names the RK spelling.
- **Not covered yet:** the Gamma CDF, which needs stepped ranges inside
  `gamma_inc`, and matrix laws such as `lkj_corr_cholesky`.

## 0.1.263

- `jax_source` translates a counted `while i < n` loop (or `<=`) whose `n`
  is a padded row's length, such as `length(t)` of a vector computed in a
  plate cell, as a `jax.lax.fori_loop` to the row's static limit whose steps
  are lazy branches (`jax.lax.cond`): a step past `n` runs no body and keeps
  the carry, so nothing the body would compute there reaches the value or the
  gradient. `jax.grad` reverses it. Before, only a static `n` was counted; this
  one emitted a `jax.lax.while_loop`, and `jax.grad` raised `Reverse-mode
  differentiation does not work for lax.while_loop or lax.fori_loop with
  dynamic start/stop values`. ReactiveKernelsPPL's stopping-ratio
  `interval_censored`, `censored` and `truncated` ordinal evidence over
  thresholds computed in a cell (`Ref(cuts)` of a cell local) reaches this
  loop through its stage survival. A `while` whose body assigns a name its
  limit reads is no longer counted, static limits included: it stays a
  `jax.lax.while_loop`, which reads the new limit at every step as Julia
  does. Native execution is unchanged.

## 0.1.262

- `jax_source` translates Statistics' `mean`, `var` and `std` through a new
  package extension, `ReactiveKernelsStatisticsExt` (weak dependency
  Statistics): `mean(x)`, `mean(f, x)`, `mean(x; dims)`, and `var`/`std`
  with `dims`, `corrected` (a literal) and `mean`. Each composes the existing
  `sum`, `length` and `size` translations, so padded rows reduce over their
  valid entries and `prepare_data` (host) calls take NumPy's spelling; an
  empty argument gives NaN, as in Julia. Before, a centred effect
  `s * (x - mean(x))`, such as a BayesianRegressionModels assignment exported
  with `jax_source(rk.model, rk_bound_plan(rk))`, failed with "the function
  `_mean` has loops or branches". Native execution is unchanged.

## 0.1.261

- A plate cell whose statements each read the one before, such as
  `m_k = m_{k-1} .+ b[k] .* x_k[rows[i]]` for k up to 140, with a later reader
  taking the last value entry by entry, now prepares and differentiates
  however long the chain is. Such statements compose into lazy recipes that
  hold each other, so their types used to nest as deeply as the chain was
  long. On a 140-statement cell, Julia's and Enzyme's type inference then
  overflowed the stack (`Internal error: stack overflow in type inference of
  _cell_broadcast_entry`, then `StackOverflowError`). Where it did not, the
  first ordinary Reverse gradient took superlinearly longer: on a toy cell of
  140 statements, 1322 s against 41 s now. A recipe nested more than 32 levels
  deep is now stored at its own statement, in one fresh array whose entries
  are read through its operands' recipes. The statements after it compose over
  that array. Values and gradients are unchanged.

## 0.1.260

- `jax_source` translates a kernel that captures a `NamedTuple` of data and
  reads it whole, for example by passing it to a `@traceable` helper
  (`metadata = (; weights, indices)`; `f(x, metadata)`). The record is the
  Python tuple of its fields, as a named-tuple HAVE already crosses, and a
  field read indexes it by position. Each array field is a typed module
  constant named after the record and the field (`METADATA_WEIGHTS`), keeping
  Julia's shape, axis order and element type (matrices and higher-rank integer
  arrays included); a record holding an array is itself a module constant
  (`METADATA`), and a record of literals stays a static literal (it can size
  an allocation). A field that is a function or a type raises
  `JAXEmissionError` naming the field. Before, any captured named tuple read
  whole raised `JAXEmissionError` (snag emit-an-rk-kerne-6bbd4365).
- Fix (`jax_source`, silent wrong value): a tuple assignment that writes
  arrays by index inside a loop or a branch (`loc[p], scale[p] = l, s`) now
  carries those arrays through `jax.lax.fori_loop` / `jax.lax.cond`, as a
  single `loc[p] = l` already did. Before, only a tuple target's bare names
  were carried, so the writes were dropped and the arrays kept their values
  from before the loop.

## 0.1.259

- `jax_source` translates a reduction of a tuple of numbers:
  `logsumexp((a, b))` (a mixture law's candidate log densities),
  `maximum`, `minimum`, `prod` and `sum` of such a tuple, its entries of
  mixed types too (`sum((x, n))`). The tuple becomes one array of its entries'
  promoted type (a float one for `logsumexp`), since `jax.numpy` reductions
  refuse a Python tuple; the emitted module raised `TypeError: max requires
  ndarray or scalar arguments, got <class 'tuple'>` on its first call before.
  `jax.grad` of a tuple's `logsumexp` is its softmax weights, and 0 when every
  entry is `-Inf`, as an array's is.

## 0.1.258

- `prepare(spec; have, want)` and `prepare!(cache, spec; have, want)` accept a
  shaped WANT, the WANT `js_source` and `jax_source` already accept: a
  `NamedTuple`, or a tuple holding a tuple or a `NamedTuple`, whose leaves are
  port names, nested as deep as wanted. The kernel returns that shape, each
  name replaced by its port's value: `want = (curve = :curve, count = :n)`
  returns `(curve = …, count = …)`, aliases included. A port named twice is
  computed once; bound data, a `PreparationCache` and an authored signature's
  defaults and keywords work as for a flat WANT. Before, such a WANT raised
  `ArgumentError: want entries must be port names or Value objects`; other
  entry points (`plan`, `extract`, `vectorize`, …) still take port names, and
  now say which ones accept a shape.
- `js_run` returns a one-name tuple WANT (`want = (:x,)`) as the bare value, as
  the native kernel of that WANT returns it; it gave a one-element tuple. Every
  WANT form now comes back exactly as `prepare(spec; have, want)` returns it.

## 0.1.257

- `ReactiveKernels.js_run(source, entry, cases; node, vectors, timeout)`
  (prototype, not exported) runs a `js_source` module in Node.js: it calls the
  function `entry` once per case, each a tuple of the HAVE values in `INPUTS`
  order, in one Node process, and returns one `JSOutcome` per case. A
  successful call's `value` has the shape and types the native kernel returns
  (a value, a `Tuple` or a `NamedTuple`); a call that throws gives its error's
  `name` and `message` and whether it was the module's `JuliaError`; every
  outcome reports whether the call changed the arrays it was given. A run that
  fails (no Node.js, a module that does not import, a missing entry, a crash or
  a timeout) throws `JSRunError`. `vectors = :float64array` passes numeric
  vectors as `Float64Array`s. Node.js is `node` (an executable or a `Cmd`),
  by default `ENV["RK_JS_NODE"]`, else `node` on the PATH.
- `js_source` modules also export `RETURNS`, the WANT's shape, and give each
  `OUTPUTS` entry its Julia `type`.

## 0.1.256

- `ReactiveKernels.js_source` translates a range written in a helper or a
  kernel, such as `for _ in 1:60`, `OneTo(3)`, `x .^ (0:4)`,
  `[f(k) for k in 1:5]`, `map(f, 1:4)` or `plate(1:4) do i ... end`. Such a
  range is known while translating, so it needs no kernel input, and its
  bounds are written as number literals. It used to raise `JSEmissionError:
  the value 1:60 of type UnitRange{Int64} is needed at run time`.
- A branch whose condition is known while translating (an `if` on a `const`
  flag, the entry test of a loop over `1:0`, `isempty` of a range a helper is
  called with) leaves out the code it never runs. It used to raise an internal
  `JSEmissionError` ("no label for a jump").

## 0.1.255

- `type_stability_level = :rk` audits the functions of exactly the packages of
  ReactiveKernels' repository (ReactiveKernels, ReactiveKernelsPPL, the other
  packages under `packages/`, and their extensions), identified by package
  UUID, the same test `jax_source` uses since 0.1.253. Before, it recursed into
  every package whose name starts with `ReactiveKernels`, including
  ReactiveKernelMethods' packages (ReactiveKernelsNUTSExamples,
  ReactiveKernelsStreamingStats, …), which are now leaves like any other
  consumer: a call into them must be dispatched statically and return a
  concrete type, and their bodies are audited at `:all`, the default.

## 0.1.254

- `ReactiveKernels.js_source(spec; have, want, types, name)` (prototype, not
  exported) emits a self-contained JavaScript (ES) module that computes a
  kernel's WANT values from its HAVE values in a browser or Node.js, with no
  server. Plain Julia helpers the kernel calls are translated from their typed
  code, branches, early returns and loops included, without `@traceable` or
  another annotation; ordinary recipes, broadcasts, `plate` and `scan`
  translate, the last two as loops over runtime lengths. Values are `Float64`,
  `Int64` and `Bool` scalars and vectors of them; indexing is checked, and
  `log`, `sqrt`, `^` and the like raise Julia's `DomainError`. The module
  exports the kernel function, `INPUTS`, `OUTPUTS` and `JuliaError`, whose
  `name` is the Julia exception type. A construct without a translation (a C
  call, `fma`, a matrix, a scan with `history`) raises `JSEmissionError`
  naming it and its call chain.

## 0.1.253

- `jax_source` treats the functions of every package of ReactiveKernels'
  repository (ReactiveKernels, ReactiveKernelsPPL,
  ReactiveKernelsDistributionKernels and the other packages under
  `packages/`) and of their extensions as its own by package UUID, wherever
  the package is installed. One model now emits one module text whether
  ReactiveKernelsPPL is developed under ReactiveKernels' root or added by URL
  with `repo-subdir` into a package tree of its own. Before, an installed
  ReactiveKernelsPPL's internal helpers, such as `_ppl_cell_latent_block` of
  a dotted ragged cell latent, were emitted as named private Python functions
  ("from its Julia definition") that evaluate every argument, while a
  developed checkout, and ReactiveKernels' own tests, translated them in
  place.

## 0.1.252

- A prepared vector of tuples (or of named numbers) crosses from
  `prepare_data` to a `jax_source` module's functions as the tuple of its
  columns, and the functions convert each column with `jnp.asarray`, as they
  already convert numeric arrays (a float32 module casts each float column).
  A plate cell then indexes it by its traced index whether the prepared data
  are host NumPy arrays (eager calls, `jax.jit` with the data closed over) or
  `jax.jit` arguments. Before, an `@rkppl` model with a dotted ragged cell
  latent (`e[g] .~ Normal.(…)`) raised `TracerArrayConversionError` in
  `log_density`, `log_likelihood`, `constrain` and `jax.grad` unless the
  prepared data were passed to `jax.jit` as arguments, wherever its per-cell
  dimensions were read inside the cell (since 0.1.240, when RKPPL is
  installed in a package tree of its own). A data definition that builds the
  vector with a comprehension (`[(minimum(r), maximum(r)) for r in R]`) was
  returned as a list of rows, which the functions cannot index by a traced
  index in any mode; `prepare_data` now returns its columns. A list of rows
  passed to the functions directly raises a `TypeError` naming the expected
  form.

## 0.1.251

- A failed solve of `rk_ode_rk45_tol` or `rk_ode_bdf_tol` throws the new
  `ReactiveKernels.ODESolveFailure(method, retcode, t)`, a subtype of the new
  abstract `ReactiveKernels.NumericalFailure`, instead of an untyped
  `ErrorException`. It covers what the method cannot do from valid inputs:
  an unsuccessful SciML return code (`retcode`, for example `:Unstable`) and
  `maxsteps` exceeded between two requested outputs (`retcode === :MaxIters`);
  `t` is the time, in the caller's units, the solver had reached. Invalid
  inputs keep throwing `ArgumentError` or `DomainError`, and a wrong RHS
  length `DimensionMismatch`. A density target can now answer `-Inf` for
  exactly this failure, as Stan rejects a proposal whose ODE solve fails,
  while other errors propagate, as ReactiveKernelsPPL's sampler targets now
  do. The message keeps its old text and adds the time:
  `native DP5 failed: Unstable at t = …`.
  **Breaking:** code that caught the failure as `ErrorException` catches
  `ReactiveKernels.ODESolveFailure` (or `ReactiveKernels.NumericalFailure`)
  instead. The gradient's solve throws the same exception. `jax_source`
  modules still raise at a failed solve.

## 0.1.250

- `prepare_ad` over a `NonAllocatingKernel` no longer fails when the program
  throws at the exemplar. Its seeding call (one primal evaluation that gives
  the operations their buffers) used to let the error escape, so an exemplar
  that is a valid type/shape but not a point where the program evaluates (an
  ODE that does not integrate there) failed the whole preparation. It now
  warns, naming the error, and continues: the operations that call did not
  reach allocate on every gradient call, as an untaken branch's do, and values
  and gradients are unchanged. `warm = true` likewise keeps its preparation
  when its gradient evaluation at the exemplar throws, with a warning. The
  check that the objective is a scalar, which calls the kernel at the
  exemplar when its declared type is not a `Number` and inference (not
  consulted for a `NonAllocatingKernel`) does not prove one, falls back to
  inference when that call throws; only an objective inference does not prove a `Number` is then
  refused, naming `name::Float64` as the declaration that avoids the call.
  An `InterruptException` is rethrown throughout. The docstrings say which
  values the exemplar decides.

## 0.1.249

- `jax_source` translates the native ODE bridges `rk_ode_rk45_tol` and
  `rk_ode_bdf_tol`, also in plate cells and through helpers such as
  BayesianRegressionModels' `ode_rk45`: one diffrax solve (`diffrax.Dopri5()`,
  and `diffrax.Kvaerno5()` for the stiff entry) with the caller's tolerances,
  the native per-output step budget and dense outputs, reverse-differentiated
  through the discrete solve so `jax.grad`'s accuracy follows the tolerances.
  Modules that solve an ODE import `diffrax`; others do not. Ragged output
  times, traced tolerances and runtime failures (invalid inputs, an exceeded
  budget, a failed solve) are handled as in the docs' "ODE solves" section.
- Without their solver packages, `rk_ode_rk45_tol` and `rk_ode_bdf_tol`
  throw an error naming the packages to load instead of a `MethodError`; their
  inferred result stays `Matrix{Float64}`, so `jax_source` translates code
  calling them without the Julia solvers loaded.
- JAX source slices a padded array that keeps each padded axis whole
  (`sol[:, j]` of a matrix padded along its rows): the slice is padded along
  those axes, where it was refused before.
- In a plain helper's lowered code, a splat of a tuple the code built
  (`g(f, x, args...)` through `Core._apply_iterate`) passes the tuple's
  elements as they were given, so a function among them stays a function
  instead of becoming a read of an untranslatable Python tuple.

## 0.1.248

- JAX source flattens a plate's cells that return vectors of one length fixed
  by the cell's own expression (`vcat(level[i], level[i] - fall[i])` of
  scalars, a vector literal, such a tuple field): `reduce(vcat, cells)` reads
  the stored rows in order (`jnp.reshape(cells, (-1,))`), with no masked
  gather or runtime check, also inside a helper. These cells used to raise
  `JAXEmissionError: flattening a ragged value whose lengths are not those of
  a prepared ragged input`, so a BRM `jax_source(...; values = (:mean_y,))`
  of such a kept value failed. Cells whose lengths come from neither a
  prepared ragged input nor the cell's own expression are still refused.

## 0.1.247

- The opt-in generated summed-plate reverse (`with_plate_reverse`) now covers a
  plate whose cells the compiler sums by contiguous index runs: a gathered
  operand whose index vector is sorted into runs of mean length at least 8
  (RKPPL's `z[group]` with rows sorted by group). The rule is generated from
  the plate's flat cell loop, and its cells are then scheduled by the same
  runs: the gathered read is taken once per run and the run's cotangent is
  added once. Such a plate used to keep the backend's reverse, reported as
  "an intermediate plate total needs a propagated adjoint". A dense shadow or
  overlapping storage keeps the per-cell loop, and an operand gathered through
  another index vector keeps its per-cell reads and writes inside the runs.
  Values and gradients are unchanged, apart from rounding.
  - On PosteriorDB's RadonVariableInterceptNCMN (919 rows in 85 counties),
    with Julia 1.13.1 and Enzyme dogfood `d37eb448`, the opted-in complete
    gradient's median paired time is 0.87 of default (seven rounds, range
    0.82–1.23; five wins) on a loaded shared host. The variability does not
    establish a consistent speedup. It allocates the one-pass buffer on each
    call (784 B), where default allocates nothing. Earlier dogfood measurements
    gave 0.58–0.67 on this model and 0.37 on a variable-slope Radon port;
    forced two-pass grouping gave 1.11 with zero allocations. Those results
    predate the backend's SIMD adjoint improvement. Schedule selection is
    unchanged.
- The Enzyme extension schedules by runs only where a rule can read the run
  metadata in its reverse pass: on Julia before 1.12, or when Enzyme reports
  dogfood repair `unchanged_custom_rule_roots` (dogfood `c036eb1`). Without
  the repair, the first gradient of such a plate that takes two passes
  segfaulted on Julia 1.13.1. There the plate keeps the backend's reverse and
  `plate_reverse_report` gives "an index-run reverse needs Enzyme dogfood
  repair `unchanged_custom_rule_roots`". The backend-only reproducer is
  `benchmark/repro_enzyme_unchanged_rule_roots.jl`.

## 0.1.246

- JAX source binds a comprehension straight to its target:
  `c = [f(k) for k in 1:K]` emits `c = jax.vmap(lambda k: ...)(jnp.arange(1, K + 1))`
  (guarded for an empty range as before). The element is a `lambda` when it
  is one expression and a nested function named after the target
  (`c_element`) when it has statements, as branch arms are. The range is bound
  only when a mask reads it, and no `element`/`indices`/`values` temporaries
  or `c = values` alias remain. Generators and `map` do-blocks share the rule.
- A spliced law or kernel operation (a `censored(Normal)` density, a
  location-scale family's endpoints) translates in place like authored code:
  its value is an expression instead of a `value_N` binding, so its one-expression
  `jax.lax.cond` arms are `lambda:` or `jnp.where`, its locals keep their
  names (`logcdf_z = jax.lax.cond(...)`), and a `let` result is not bound as
  `let_value`. An argument the body reads more than once is bound under the
  body's name for it. A prepared helper call is bound only when the helper runs
  a runtime check, so the check still runs where Julia's call does.
- A literal the authoring layer materialized under a generated port name
  (`normal(0, s)`'s location) is read as the literal (`amp != 0.0`), not bound
  as `location_binding = 0.0`.
- Values, `jax.grad`, `jax.jit` values and raised errors are unchanged; only
  local names and statement layout inside the generated functions change.

## 0.1.245

- `jax_source` translates `repeat`: `repeat(A, counts...)` (Julia's
  `outer`) and the `inner`/`outer` keywords, in Julia's axis order, counts
  past `A`'s rank adding trailing axes, and Julia's argument checks (no
  negative count; with `inner`, count lists naming every axis) raising with
  Julia's message. The JAX functions need static counts;
  `prepare_data` computes a repeat of data with counts of data, so a
  categorical model's per-term prior scales repeated once per category
  (`repeat([a, b], 1, k)`) emit one module for every category count. Before,
  the call failed with "keyword arguments to `repeat` have no JAX
  translation".

## 0.1.244

- A partition plan (`plate_partition(…; plan)`) holds the row bookkeeping of
  the windows several partition members read, also when those rows follow
  the shape of a value computed from the parameters (a product `z * F` with
  `F = transpose(tau .* L)`). That bookkeeping sits under the guard the
  members share, where a shape was not planned, so every planned call
  recomputed the reshape rows, their union, the range rows and the positions
  as fresh integer vectors and allocated what an unplanned call did. The plan
  now holds such a shape and the arm checks it against the value's shape on
  every call, as at the top level; a name the arm plans that a later member's
  guard reads is bound from the plan as well. The plan of such a partition
  therefore has other fields: a declared plan type (`plan = :port => T`) is
  the type of a plan this version's `partition_plan_kernel` computes.
  On a two-member kernel whose members read one row of that product each, a
  planned call allocates 560 instead of 1056 bytes (one cell per label) and
  592 instead of 832 (rows) on Julia 1.13.1; values and Enzyme gradients are
  unchanged.

## 0.1.243

- `jax_source` translates a derivative rule's functions and a function
  broadcast over an array when they run under a condition that depends on
  data and call a helper with recorded source (`@traceable`, `@_record_source`
  or a supplied source, each a named module-level function since 0.1.233).
  From 0.1.233 that raised "a function's active condition is outside its
  caller's scope": a censored Student-t likelihood's lower tail, for one, runs
  the incomplete-beta fraction rule under the censoring branch. These
  functions are shared by every call site, so they are now translated with no
  caller condition; one that contains a runtime check is still refused when
  called under such a condition.

## 0.1.242

- **Breaking:** `jax_source`'s `doc` keyword (kernel and `Plan` methods) no
  longer replaces the module docstring. The module docstring keeps its
  generated first line, `Generated by ReactiveKernels.jax_source; do not
  edit.`, and `doc`, the author's description of the program, follows it after
  a blank line. `doc` takes a string or a Julia docstring such as
  `@doc TOY_KERNEL`. A caller that passed `doc` to replace the generated line
  now gets both; no caller in this repository or its known consumers passed it.
- Emitted Python docstrings (module, functions, helpers and submodel regions)
  keep authored text as written: backslashes are escaped, so `\theta` is no
  longer read as a tab and `\sigma` no longer an invalid escape sequence, and
  so is a quote that would close the docstring early, such as a final `"`.

## 0.1.241

- A prepared pullback over a `NonAllocatingKernel` no longer gives wrong
  cotangents when a caller passes a value an earlier call returned back in.
  Such values are borrowed: they live in storage the preparation owns, and
  each call overwrites them. A seed, active point or argument that shares
  memory with that storage is now copied before the call. A destination of
  `ad_value_and_pullback!` that shares memory with the seed, the point,
  another argument or that storage receives the cotangent through an owned
  temporary; a returned value that overlaps it comes back as a copy. Disjoint
  calls are unchanged and take no copy.

## 0.1.240

- JAX source emits a plain authored helper (no `@traceable`, defined outside
  Julia and ReactiveKernels) as a named Python function with its method's
  argument names and Julia docstring, as recorded-source helpers already are,
  instead of inlining its lowered code. A broadcast of a named helper
  vectorizes that function itself (`jnp.vectorize(toy_mean)`) rather than a
  private positional wrapper. Helpers whose name starts with `_` and
  ReactiveKernels' own recorded helpers (the stable rewrites' `_rk_div_by_of`)
  stay private (`_div_by_of`). Lowered helper bodies compose single-use
  temporaries into expressions and bind assigned locals by their authored names.
- A named JAX function that returns one of its arguments' lengths unchanged
  (a retained tuple's field, `getfield(pair, 2)`, also `@traceable`) gives its
  caller that argument's own length expression, so a later
  `reduce(vcat, cells)` still finds the prepared flat positions.

## 0.1.239

- JAX source names only what a reader needs. A traced branch between two
  values already bound or literal is `jnp.where` (same value and derivative),
  other `jax.lax.cond` arms that are one expression are `lambda`s, and a
  condition decided while tracing is Python's own `if`, so a shape guard reads
  `if not (n == k): raise ValueError(...)` instead of two nested functions and
  a `value` binding. Consecutive statements needed by the same entries share
  one output-selection block, and checks every entry runs (the packed-length
  check) run once before the entries' returns.

## 0.1.238

- A prepared reverse Enzyme gradient whose active ports are all of the
  kernel's inputs (a tuple selector with no DI context) now writes into the
  caller's matching dense arrays and `Ref`s directly. This applies when Enzyme
  reports dogfood repair `structured_gradient_inplace`; registered Enzyme and
  older dogfood keep the copy path.
- `ad_value_and_gradient!` and `ad_value_and_pullback!` reject a mismatched
  structured destination before writing anything when they copy the
  cotangent: a tuple of another length, a named tuple with other keys, an
  array whose length differs from its cotangent's, or an unsupported
  destination. An array destination longer than its cotangent used to be
  filled only up to the cotangent's length, without error.

## 0.1.237

- JAX source computes `sortperm(v)` and `invperm(p)` of data in the host
  `prepare_data`, as it computes `sort` and `unique`. `sortperm` of a vector of
  numbers or strings orders as Julia's `isless` (-0.0 before 0.0, every NaN
  last) and keeps equal values in ascending position; `invperm` of a vector of
  integers raises `ArgumentError: argument is not a permutation` where Julia
  throws it. Keyword orders (`rev`, `by`, `lt`) still have no translation. In
  the JAX functions (a recipe that also reads a parameter) neither function
  has a translation, and the refusal now names it and says to compute it in a
  definition that reads data alone; `sortperm`'s used to name only a
  `NamedTuple`.

## 0.1.236

- `rk_cholesky_lower` stores each factor entry once, accumulating its sum in a
  scalar, instead of updating the factor in place. Values are unchanged and
  native Enzyme reverse no longer tapes the in-place reads: a per-row 3 x 3
  factor, solve and log-determinant per mixture component, differentiated
  through `prepare_sampler`, takes 465 instead of 527 microseconds per
  gradient. The returned factor's parent storage now has a zero strict upper
  triangle; it previously held `A`'s upper entries.

## 0.1.235

- Bound plates retain a shared scalar guard at runtime when its arms contain
  no work over bound inputs to prepare. The selected loop keeps shared work
  outside its cells; mixed and wholly bound arms retain their existing cached
  preparation. Changing an eligible guard or the observation count reuses the
  same emitted program.
- JAX export supports `all` and `any` with `iszero` or `!iszero` over built-in
  real numeric inputs, including empty and ragged arrays. Padding contributes
  the reduction's identity; other predicates retain the existing refusal.

## 0.1.234

- JAX emission translates `rk_cholesky_lower` with lower-triangle semantics,
  runtime square/positive-pivot checks, ordinary backend derivatives and
  empty or padded leading blocks. Lower-triangular solves, `diag(A)` and
  `diagm(v)` translate on device and in host preparation. Source loops and
  comprehensions over `axes(A, d)` retain the selected dimension instead of
  refusing matrix inputs.
- Prepared matrix-valued plate inputs retain their rank and row extents,
  including empty plates. Ragged packing pads the first axis and checks
  that trailing dimensions agree; raw `pad_ragged` accepts `rank=2` for
  an empty list of matrix cells.

## 0.1.233

- JAX source retains named, documented functions for source-backed helpers and
  shares compatible public entries through one computation body. Static entry
  selection preserves each entry's required work and checks. Helper boundaries
  carry runtime extents, ragged positions and integer bounds; helpers using scan
  history remain nested in the scan's lexical scope. Nested plate cells and
  scan steps take names from their authored values.

## 0.1.232

- The opt-in generated summed-plate reverse (`with_plate_reverse`) runs one
  pass over the cells for a plate with a gathered operand (`view(z, g)` with an
  index vector; RKPPL's `z[group]`), at least 128 cells, and fewer groups than
  cells (the operand's parent shorter than the plate). Its augmented primal
  computes the value and the unit-seed partials together, gathering the
  operand's partials per group into a buffer as long as its parent, and the
  reverse pass only scales them by the seed. Invariant terms of the cell
  density are summed once per plate rather than per cell, and a shared value's
  partial through the gathered read is one product per group. The schedule is
  chosen per call from the operands' sizes; every other plate (fewer cells, no
  gathered operand, only unit-range views such as a sampler's parameter block,
  or a parent at least as long as the plate) keeps two passes at its previous
  cost. A shadow read at more than one site on an execution path keeps per-cell
  accumulation. Gradients are unchanged up to rounding. The one-pass tape is
  one allocation per gradient (the buffer plus the scalar partials). On a
  grouped Gaussian model the rule's gradient goes from about 1.9 to about 1.45
  times a hand-written closed form at 2,000 cells, and to about 1.3 times at
  100,000 cells. The rule remains opt-in.

## 0.1.231

- JAX export keeps each retained tuple-plate field's ragged lengths tied to
  its prepared input. Flattening a projected field now drops padding and
  supports rebinding the emitted module to different row and cell counts.
  Empty tuple-valued plates skip indexed cell reads, as empty numeric plates do.

## 0.1.230

- JAX numerical functions return typed JAX arrays for constant terms and numeric
  leaves of tuple/dict results as well as computed values. Eager constant outputs
  follow `jax.default_device`, so device-placement checks also cover a zero log
  Jacobian. Host preparation and static shape/coordinate metadata remain host values.

## 0.1.229

- Partition plans retain constant row calculations used to size fresh scan
  outputs, including buffers selected by a conditional. Mutating an output no
  longer pulls its marker's row calculations into each gradient call. Aliases
  of existing storage and mutations in conditions stay in ordinary execution.

## 0.1.228

- JAX emission resolves `isa` checks when Julia argument types prove the answer,
  including the checks in lowered `oftype` calls. Plain callees can now use
  `oftype(float(x), NaN)` or `oftype(float(x), Inf)` in guarded branches.
  Partially overlapping abstract types still require an unsupported runtime
  type check; they are not folded to a false result.

## 0.1.227

- Preserve the reciprocal tail of `trigamma` in JAX emission at large positive
  inputs and return zero at positive infinity.
- Correct the JAX derivative of `besseli(n, x)` at `x = 0` for a runtime order
  `n = 0`; its exponential scale now matches the scaled function's sign
  convention at zero.

## 0.1.226

- Add `rk_log1pexp`, an owned scalar softplus callable whose stable value and
  partial share one exponential in a pure numerical graph. Its generated
  derivative adapters compose with ordinary AD and plate reductions.
- Bernoulli logit densities and the whole-vector Bernoulli GLM use the shared
  primitive. The probability-input route retains its lazy boundary handling.

## 0.1.225

- General derivative rules select their primal and active cotangents together
  before splitting forward and reverse stages. The split preserves the selected
  producers and shares their retained work; a primal requiring the unavailable
  reverse seed retains the existing independent staging. Declared recipe costs
  determine selection and do not guarantee the fastest runtime strategy.
- Enzyme's retained derivative values preserve snapshots across caller mutation,
  including views and nested containers that alias an input or returned value.
  Shared references remain shared within the snapshot. Flat scalar/array
  environments can retain direct array inputs without copying when the backend
  establishes that they remain unchanged and no mutable primal escapes.

## 0.1.224

- Bound Gaussian statistics choose between the collapsed sum and authored rows
  with a runtime guard. Changing bound values or row counts across the statistics
  threshold preserves prepared kernel, sampler and AD types when input types
  stay the same. Both paths retain reusable storage, including overlapping
  regions with intermediate plates and matrix products. Input checks keep their
  evaluation order, and declared conversions are preserved. AD preparation can
  initialize a concrete array cache step from an untaken branch without running
  that branch; later calls retain its lazy behavior and ordinary derivatives.

- Generated summed-plate reverse can be enabled when preparing AD for an
  already prepared kernel that uses native direct reads. A single plate now
  retains its boundary for AD and appears in `plate_reverse_report`, while
  ordinary native execution still inlines it. Enabling the rule during kernel
  preparation also preserves native direct reads, including when an unsupported
  derivative falls back to ordinary AD. Direct-read eligibility proves that each
  read uses the current cell index. Factored reductions with intermediate totals
  keep ordinary AD until their adjoints can be propagated; the report names that
  fallback. The generated rule remains opt-in and is not a general speedup.

## 0.1.223

- `jax_source`: a padded (ragged) row's length less a constant bounds what
  it sizes. `n = length(x)` of a row padded to width `L` has the static bound
  `L`, and `n - c` now has `L - c` (it had `L`), so a range or an array of
  length `n - c` pads to the width Julia's has when the row is longest.
  Before, `x[2:n] .- x[1:(n - 1)]` padded the two ranges to `L - 1` and `L`
  entries and failed in Python with `incompatible shapes for broadcasting`.
  Past its stop, a range to such a length repeats the stop, as padding
  repeats a row's last entry, so a gather by it pads with its own last entry
  and the differences' padding is the last valid difference.
- `jax_source` translates `diff(x)` of a vector and `diff(x; dims = d)` of an
  unpadded array along a literal axis. A padded row's differences have one
  valid entry fewer, and their padding repeats the last valid difference.
  Before, `diff` raised `JAXEmissionError` (keyword arguments to `diff` have
  no JAX translation), also in a data-only cell recipe.

## 0.1.222

- A partition of one cell per label (`plate_partition(…; single = true)`) and
  a plate computed at one row of a cell run their one cell once, checked to
  be one cell, instead of a loop over a one-cell domain; plates nested in the
  cell keep their loops. A matrix row product's entry (`_CellRowProduct`) sums
  over a counted range, and `_gather_copy(array, indices)` copies a gather
  with a counted loop (ReactiveKernelsPPL 0.1.171 gathers its compact
  overlay's constant base with it). Under Enzyme Reverse each loop entry
  allocated the caches its reverse pass reads through libc (`malloc`, and
  `realloc` per entry when the trip count is not known on entry), which a
  one-subject call paid per call. BRM's joint NLME toy's one-subject gradient
  made 79 such calls and now makes 22, about its share of the sweep's; the PK
  toy's made 6 and now none. Values and gradients are unchanged, bit for
  bit, on both toys.

## 0.1.221

- `jax_source` translates a plate over `eachrow(M)` or `eachcol(M)`: the
  plate maps the matrix's rows (or its transpose's) with `jax.vmap`, and each
  cell reads one slice, as natively. A categorical-logit response over one
  logit row per observation (ReactiveKernelsPPL 0.1.170) emits this plate.

## 0.1.220

- A guarded partition plan of a wide model is typed and computed while a
  package image is generated. 0.1.212 lifted a comprehension of a compiled
  body into a program of its own only when the locals its element reads, and
  the iteration variable, fit the 64 operands a program call takes; a model
  whose guarded bookkeeping reads more (109 and 175 in one real plan)
  kept the comprehension as a closure, and `prepare` of its partition
  (ReactiveKernelsPPL's `prepare_partition`, BayesianRegressionModels'
  `brm_nlme_model` with a grouping) still failed in a workload with
  `partition plan: the plan port … is untyped and evaluating its plan on the
  exemplars failed: Impossible to correctly handle OpaqueClosure inside
  @generated returned during precompile process.` Such an element now
  receives those locals as one tuple, which its program unpacks; plans, their
  types (also for a label without rows) and values are unchanged.

## 0.1.219

- A non-allocating program (`prepare_nonallocating`, and so ReactiveKernelsPPL's
  default sampler) keeps the tables of indexed work that nested plates reuse
  across an enclosing plate's cells (0.1.203) in buffers it owns, typed from
  the program's static types, and refills them on each call. Before, each
  density call allocated every table, and each gradient call every table and
  its derivative: the PosteriorDB capture model Mt's sampler took 6
  allocations (320 B) per density and 10 (608 B) per gradient, where it took
  2 (64 B) and 2 (96 B) without the tables; it takes 2 and 2 again (snag
  posteriordb-mt-c-01c1a87b). An ordinary prepared kernel still allocates its
  tables on each call.

## 0.1.218

- The opt-in generated summed-plate reverse (`with_plate_reverse`) is faster.
  Values and gradients are unchanged, apart from rounding.
  - A cell loop's invariant factors (the total's adjoint, literal partials,
    partials that read only shared values such as `1/σ`) apply once after the
    loop instead of in every cell.
  - Operands that span the plate are read directly rather than through
    broadcast extrusion.
  - Against 0.1.210's rule, opted-in gradients are 1.35–1.55× faster on a
    random-intercept Normal regression (2,000 and 100,000 rows) and up to
    1.2× faster on a fixed-effects one. They are now 1.08–1.28× faster than the
    default preparation on those models; 0.1.210's rule was 0.8× the default
    on the random-intercept one (Julia 1.10.12 and 1.13.1, Enzyme dogfood).
  - The default preparation is still faster on the PosteriorDB ports measured
    (the rule at 0.3–0.98× the default on Julia 1.13.1), and on small plates.
  - With registered Enzyme 0.13.219, the rule's allocating program
    (`nonallocating = false`) can raise `EnzymeMutabilityException` at an
    `.innerparm` store (reactivekernels-use §7aq); Enzyme dogfood
    differentiates it.

## 0.1.217

- `jax_source`: a `Bool` array index (`BitVector`, `Vector{Bool}`) selects
  the entries where it is true, as Julia's logical indexing does. Before, it
  was shifted as one-based positions (`x[mask - 1]`), so every element read
  the first or the last entry: `table[table[:, 2] .!= 1, 4]` in
  `prepare_data` returned the wrong amounts and length, silently whenever the
  shapes still agreed. The host uses NumPy boolean masks (lists keep their
  selected entries); device code gathers at the selected positions, padded to
  the mask's length with the count as its extent, and a masked write writes
  only the selected entries. A same-shape mask (`A[A .> 0]`) selects in
  column-major order. A single `Bool` index into an array raises
  `JAXEmissionError`, as Julia refuses it.

## 0.1.216

- The stable rewrites compute a symmetric law's standardized log kernel at a
  positive value's exponential from the value's logarithm. A half-Student or
  half-Cauchy prior on `exp(u)` (`student_t(nu, 0, s).logpdf(exp(u))`, an
  RKPPL `restricted.(StudentT.(nu, 0, s), 0, Inf)` prior on a positive
  parameter) is `-((nu + 1) / 2) * log1pexp(2(u - log(s)) - log(nu))`: no
  exponential, branch or logarithm of the scale, finite where `exp(u)`
  overflows, and in a plate its `log(nu)` and `log(s)` run once before the
  cells. A cell reads such a value through a lazy cell array of `exp.(u)`; a
  materialized one keeps its reads. A kernel opts in by declaring
  `_rk_log_abs_form` and its parameter part. A location that is not zero, a
  negative `nu` and non-real operands run the literal kernel.

## 0.1.215

- `jax_source` translates broadcasts of padded (ragged) rows padded by
  different lengths along the same axes, such as two per-row arguments of one
  plate cell broadcast into one matrix (`(vcat(x1, x_rest) .- centres) ./
  sqrt.(scales .^ 2 .+ vcat(s1, s_rest) .^ 2)`). The result is padded along
  those axes by Julia's broadcast length, the rows' common length or the
  other row's where one has length one, so `sum(cell; dims = 1)`, whole
  reductions and `vec` of it mask its padding; before, its padded axes were
  not recorded and those reductions raised; a vector broadcast of two such
  rows read the first row's length, wrong where the other row is the longer
  and the first has length one. Lengths Julia refuses to broadcast
  (`DimensionMismatch`) are not checked, as for a padded row broadcast
  against an unpadded array: a check would be a host callback in every
  evaluation. Rows padding different axes by different lengths (`x .* s'`)
  are still refused.

## 0.1.214

- `jax_source` bounds a range whose end is a prepared-data entry times a
  static integer, plus a static integer: `pk[1:2 * n[i]]` of two interleaved
  values per counted read, `1:(n[r] * 2 + 1)`, `(length(x) - 2 * n[r] + 1):length(x)`
  and `1:K * n[r]` of a prepared integer `K`. Its static number of steps is
  the same function of the array's largest entry (its least for a negative
  multiple, either where the multiple's sign is known only while tracing),
  and ends of one record with one positive multiple (`(2a - 1):(2b)`) take
  that multiple of the longest record's range. Before, a multiple lost the
  bound that `n[i] + c` keeps: an `@rkppl` cell's `v[1:2 * n[i]]` raised `a
  range whose length depends on data has no JAX translation`, and a
  `@kernel`'s `x[1:2 * n[r]]` emitted a slice JAX rejects when it traces.
  A padded row's length times a nonnegative integer literal
  (`1:2 * length(r)`) likewise keeps its static limit, scaled.

## 0.1.213

- Calling a `KernelSpec` on positional values, `spec(args...)`, prepares its
  default boundary once per graph version and keeps that kernel in the graph,
  as plain `prepare(spec; bound)` keeps its bound preparations. Later calls
  look it up, about 2 µs on top of the kernel's own call. Before, every call
  planned and lowered the kernel again: 1.0 ms per call of a five-input
  kernel whose held `prepare(spec)` took 0.36 µs. A change to the graph (such
  as `input_check!`) or another preparation setting (such as `simplify`)
  prepares afresh. A hot loop that holds `prepare(spec)` still skips the
  lookup.

## 0.1.212

- A partition plan whose row bookkeeping sits behind a condition on the
  label (cached by the plan since 0.1.170) is typed and computed while a
  package image is generated, as in a PrecompileTools workload. The plan
  body cached that bookkeeping in a comprehension, which
  `RuntimeGeneratedFunctions` compiles to an opaque closure, and Julia
  refuses to expand one while it generates an image: `prepare` of such a
  partition with an untyped plan port (ReactiveKernelsPPL's
  `prepare_partition`, BayesianRegressionModels' `brm_nlme_model` with a
  grouping) failed with `partition plan: the plan port … is untyped and
  evaluating its plan on the exemplars failed: Impossible to correctly
  handle OpaqueClosure inside @generated returned during precompile
  process.`, and a plan kernel called there failed the same way. `compile`
  now runs a comprehension or generator of a compiled body as a function of
  its own over the body's locals that its element reads, where the element
  assigns none of them; plans, their types (also for a label without rows)
  and values are unchanged.

## 0.1.211

- `jax_source` again translates a padded plate over a scan's tuple step
  outputs, such as an `@rkppl` `@plate` cell holding a stochastic `@scan`
  whose step count varies by cell. Since 0.1.199 (batched runtime checks) the
  plate's valid-cell mask read the step count and shape of the Python tuple of
  columns instead of its first column, so tracing the module raised
  `AttributeError: 'tuple' object has no attribute 'shape'`. The mask now
  spans the plate's mapped axes of the first column, as the empty-plate test
  already did.

## 0.1.210

- A summed plate whose rows are per-cell arrays runs once per distinct row
  too. 0.1.184 grouped rows whose bound operands are primitive numbers; a
  bound operand that holds one dense array of them per cell, such as one
  capture history per individual, now compares its rows by value as well. A
  capture-recapture likelihood over 237 histories of 3 occasions, 8 of them
  distinct, runs 8 cells (PosteriorDB Mt: ordinary Reverse gradient 6.8 to
  1.1 µs). Rows also compare only by the bound vectors the cell reads: a lane
  index whose bound gather preparation already cached still sets the domain
  but no longer makes every row distinct (PosteriorDB Mb, 31 distinct of 318
  histories: 16 to 1.9 µs). A gather still tells rows apart whether or not
  the cell uses its value, so every index is read as before. Values agree with
  the row-by-row sum to rounding, as before.

## 0.1.209

- `jax_source` keeps a data name that Python reserves, or that the module's
  code uses (`class`, `lambda`, `in`, `id`, `type`, `sum`, ...), at the
  module's data interface. `prepare_data`'s keywords and the dict it returns,
  the functions' `**prepared`, `DATA`, `INPUTS`, `PREPARED`, `UNTRANSLATED`
  and `JAXSource.prepared` all name it as the data does, as they already did
  every other identifier; only the Python local holding it is respelled
  (`class_`). No parameter can be named `class`, so `prepare_data` takes such
  inputs through `**data` (its signature ends `**data: ArrayLike`) and raises
  `TypeError` for a missing or unexpected one. Before, the interface used the
  respelled name (`DATA`, `INPUTS`, `PREPARED` and the parameter said `class_`
  while `UNTRANSLATED` said `class`), so `prepare_data(**raw)` with the
  binding's own names failed. A name that is no Python identifier (a
  submodel's `r.g`) is still `r_g`.
  **Breaking:** a caller that passed such an input as `class_=`, or
  positionally, passes it by its own name: `prepare_data(**raw)`.

## 0.1.208

- A bound preparation (`prepare(...; bound)`, `prepare!(cache, ...; bound)`,
  `prepare_ad(...; bound)`) evaluates a summed Gaussian observation plate over
  a bound response from least-squares statistics frozen at binding, when its
  location is linear in live values with bound coefficients: a bound matrix
  times a live vector (`X * beta`), live numbers, or live vectors gathered
  through one bound index (`alpha[g] .+ f .* beta[g]`), each times bound
  coefficients, plus bound offsets. The density and its ordinary reverse then
  cost time in the parameter count (K² for a dense design of K columns, a few
  operations per index value for gathered ones) instead of the row count.
  Values and gradients agree with the per-row plate to rounding, and are more
  accurate when the response is far from zero. A binding whose data do not fit
  (too few rows per parameter, non-finite entries) compiles today's program.
  Pointwise and per-cell queries keep the per-row plate. New keyword
  `bound_statistics` (default `true`) on every preparation entry that takes
  `simplify`, project preference `[ReactiveKernels] bound_statistics`, and
  `with_bound_statistics(f, enabled)` for the preparations `f` makes (a PPL
  sampler's, say): `bound_statistics = false` keeps the per-row plate.

## 0.1.207

- `with_plate_reverse` applies generated summed-plate reverse programs to
  non-allocating kernels after their cache activity and ownership rewrite.
  Reused primal buffers and AD-owned caches retain their existing ownership.
  `plate_reverse_report` accepts non-allocating kernels and reports static
  eligibility; backend operand annotations can still require ordinary AD.
- An authored plate's axis marker no longer prevents the generated reverse
  when the marker is used only by derivative-inert queries. Numerical alias
  reads and writes retain the conservative fallback; marker checks remain.
- The generated reverse adapter keeps single-lane calls statically dispatched
  by using separate local names in its batched-lane closure.

## 0.1.206

- `jax_source`: a branch whose condition is traced (`jax.lax.cond`) returns
  one JAX type from both arms. Julia's arm types are promoted (element by
  element for an `if` that also assigns locals), and an arm returning an
  integer known while tracing, such as a prepared integer (`StaticInt`),
  returns it as an array. Before, `s == 0 && y == m ? 1.0 : s` over a
  prepared integer `s` (a Gaussian's guarded scale in a plate cell) raised
  `cond branch outputs must have the same pytree structure`, and an
  integer arm beside a float arm raised `cond branches must have equal
  output types`.

## 0.1.205

- `@traceable` takes a trailing Vararg argument: `args...`, `args::T...`,
  `args::Vararg{T}` and `args::Vararg{T,N} where {N}`. Before, the
  `Vararg{...}` forms failed to define the method (`TypeError: in TypeVar, in
  upper bound, expected Type, got Vararg{Any, N}`), and `args...` recorded no
  source, so `jax_source` refused a body with loops. The recorded source reads
  the formal as the tuple of the trailing arguments, as the method does, in
  `jax_source`'s functions and `prepare_data` and in non-allocating
  preparation. In `jax_source`, a `where` count such as `N` reads as its
  value.
- `jax_source` translates `sum(f, t)` and `sum(f, t; init)` of a tuple `t`
  (such as those arguments, or a literal `(a, b, c)`), in the functions and
  in `prepare_data`: `f` of each element, added in order from `init`. The
  fold follows the tuple's fixed length. Before, it raised a
  `JAXEmissionError` ("this `sum` call").

## 0.1.204

- `jax_source` takes `float_type`, `Float64` (the default) or `Float32`: the
  dtype of every float value the program does not type `Float32` itself, for
  an accelerator whose float64 is slow. A `Float32` module casts its float
  inputs to `float32`, its `prepare_data` returns `float32` data, its dtype
  metadata says so, and it does not turn on JAX's 64-bit mode; its device
  integers are JAX's default integer (`int32` without that mode). An `fma`,
  which rounds once through a float64 product, still turns it on. It stays
  float32 where another module turned 64-bit mode on: integers a float is
  computed from alone (`log(k)`, `i / j`), NumPy-computed constants, `I(n)`,
  scan carries and the literal arms of traced branches take its float type.
  The `Float64` module of the same program is its reference, and is unchanged
  (snag jax-source-float-5e6b7604).
- A traced branch whose arm returns a static value (a literal, a NumPy
  constant) returns it in the branch's float dtype where that dtype is
  `float32`: `jax.lax.cond` refused a float64 literal arm beside a `float32`
  one, also in a `Float32` program's `Float64` module.

## 0.1.203

- Nested native plates reuse elementary scalar work on an invariant array
  across enclosing cells. For example, a whole-event Bernoulli mixture can
  compute `log(p[j,k])` and `log1p(-p[j,k])` once per matrix entry instead of
  once per observation. The same lowering handles logit expressions and
  invariant subexpressions inside event-dependent arithmetic. Tables and loops
  keep runtime sizes. Domain and storage checks retain the authored path for
  singular live inputs, unsupported arrays and effectful regions; empty and
  ragged domains retain their values, ordinary derivatives and access checks.

## 0.1.202

- `jax_source` generates scalar derivative-rule adapters from the same
  activity-selected mathematical graph as native AD. Joint cuts and repeated
  calls share their emitted helpers; inactive partials are not contracted.
- Add the shared incomplete-beta fraction value/partials graph used by
  distribution tails. First-order native and JAX gradients retain its partials
  instead of a reverse tape of 300 fraction iterations.

## 0.1.201

- `jax_source(...; data, definitions, definitions_module = Main)`: the
  definitions' globals, such as a call head `plate`, resolve in
  `definitions_module`. A binder passes the module it evaluates its
  definitions in, so the module it emits no longer depends on what the caller
  imported. Before, they always resolved in `Main`, so a definition calling a
  function the caller's `Main` did not see stayed a `prepare_data` input
  (`UNTRANSLATED`: "`f` is not defined in module `Main`"), and one `Main`
  defined differently was translated as that function. The default keeps the
  previous behaviour for direct callers.

## 0.1.200

- Summed-plate factoring also recognizes the direct array reads introduced
  in 0.1.194. In 0.1.196 only the broadcast-read loop was factored, so a
  shared-scale Normal plate with matching array axes retained its per-cell
  scale arithmetic, and a plate over one array was never factored. Both
  direct and broadcast-read loops now take their shared factors and terms
  out of the sum, with the same guarded fallback and ordinary reverse.

## 0.1.199

- `jax_source` combines a plate's runtime validity checks across its active
  lanes, including nested plates, before calling the host. Previously JAX
  scheduled one callback per cell, which dominated the hidden-Markov model's
  emission calculation. Inactive and padded lanes are masked, and an
  active invalid value still raises the check's error.
- A history scan whose reads have a provable bounded lag carries a rolling
  buffer and lets `lax.scan` stack its outputs separately. This includes
  previous-row recurrences with a data-sized row width, such as the HMM
  forward pass. This bounds the primal history carry; gradients of shared
  arrays can still carry full-sized buffers. Unknown history accesses keep
  the full buffer; seeds and reads of unwritten entries keep their values.
  Empty history scans skip their body, including its indexed reads.
  Prepared integer bounds survive history-index tracking, so scanned ranges
  can also bound nested loops.

## 0.1.198

- `jax_source` host preparation keeps helper function and type arguments in
  the translator instead of emitting them as invalid Python literals. This
  fixes data-only expressions such as `1 / sqrt(exp(x))`, including when `x`
  comes from a scan. Nested helpers retain their callable identities; closure
  captures and aggregate fields that hold numerical values remain runtime
  arguments. Native arithmetic and data-dependent iteration are unchanged.

## 0.1.197

- Strict plate-cell queries recognize ordinary array addition and subtraction
  through transparent helper functions on Julia 1.13. The row analysis follows
  a constant function binding loaded into a separate lowered-code statement,
  restoring helpers such as `add_arrays(a, b) = a + b`. Full-array shape checks,
  custom dispatch checks, and rejection of mutable bindings or extra helper
  work remain in effect.

## 0.1.196

- A summed plate takes shared work out of its sum (with the stable rewrites,
  `simplify = true`, the default). When a cell's value is `a + c * t`, with
  `a` and `c` reading only values its cells share, the cells sum `t` alone and
  the plate adds `n * a + c * sum(t)` once. A Normal observation plate with
  one scale (`y .~ Normal.(mu, sigma)`) now sums `(y - mu)^2` per cell and
  takes `-0.5 / sigma^2`, `log(sigma)` and `0.5 * log(2pi)` once per call;
  before, each cell divided by `sigma`, tested `sigma == 0` twice and
  subtracted the hoisted `log(sigma)`, and the ordinary reverse accumulated
  `sigma`'s derivative cell by cell, a serial chain that kept the reverse
  loop scalar (snag normal-plate-kee-8322185b). Laplace, Cauchy, logistic and
  Student-t plates with a shared scale take their additive terms out the same
  way; the Laplace scale leaves the sum too. Values and derivatives change in
  their last bits. The plate's own loop still runs, and gives its own values,
  when a law's guard on a shared value holds (`sigma == 0`), when a shared
  factor is zero, subnormal or not finite (a scale below about 1e-154 or above
  about 1e154), or when the factored sum is not finite (a residual above
  about 1e154). Where the density itself is not finite, the derivatives can
  differ: at a scale so small that a Cauchy cell's `z^2` overflows, the
  scale's derivative is NaN instead of the plate's own `-n / sigma`.
  `simplify = false` keeps the plate's own loop.

## 0.1.195

- Native plate lowering retains concrete result types through preceding
  plates and scalar aliases, including exemplar-prepared abstract inputs.
  Lazy branch arms reuse that evidence to move shared work outside the cell
  loop. In a Normal mixture with shared component scales, the outer support
  guard and scale logarithms now run once per nonempty call; the original divisions and
  ordinary reverse derivatives are preserved. Empty and inactive branches
  still skip their guarded work, and bound data retain runtime loops.

## 0.1.194

- A summed plate's cells read each batched array directly when every array
  they read has exactly the plate's axes; the plate checks this once per call
  and otherwise runs its loop as before. A plate over one batched array reads
  it directly always, since that array has the plate's axes. Base's broadcast
  read tests, at every read, whether each axis has length one, and native
  Enzyme's reverse loop kept that test in the address of every shadow load
  and store, so a summed plate's gradient did not vectorize: an `@rkppl`
  regression `mu = X * beta; y .~ Normal.(mu, sigma)` (N = 1192, K = 2) took
  1843–1932 ns per value and gradient against 770–797 ns for the hand loop,
  and now takes 778 ns (gordito, Julia 1.13.1, Enzyme 0.13.219). Values and
  gradients are unchanged, and nothing about shapes is fixed at preparation.
  The direct-read copy compiles the summed loop a second time. A cell loop
  with a nested plate or a scan, one carrying lane slots, cell tables, shared
  call tables or scheduled groups (a multi-dimensional plate), and the opt-in
  generated plate reverse keep their one loop as before (snag
  plate-reverse-lo-31fd6869).

## 0.1.193

- A partition reads a batched lane that views a vector at a range
  (`view(u, lo:hi)`, such as a packed parameter block) at the positions of that
  vector its rows hold, computed apart from the read, so a partition's plan
  computes them once per label. A compact overlay serves them from its active
  vector when its slot map is constant per label. Before, the lane was sliced
  on every call, which allocated a fresh index vector each time, also for a
  partition with no cells in that plate. Values and gradients are unchanged.

## 0.1.192

- Provide shared recurrence-window reduction planning for ReactiveKernelsPPL:
  a sum over literal backward offsets can read scalar lags without allocating
  a slice. Data-derived window widths and trajectory lengths remain runtime
  iteration.
- `jax_source` converts a numeric tuple to an array for `sum`, including
  fixed scan windows, so standalone JAX preserves their values and gradients.

## 0.1.191

- A non-allocating kernel keeps the type of a value it reads back from a step's
  buffer. A value checked by a branch whose other arm throws
  (`x = ok ? y : throw(...)`) took the type `Any` while the program was
  decomposed into buffer-filling steps, and the steps computed from it, such
  as the arms of a recorded helper's `n == 0 ? float.(s) : log.(s)`, kept
  untyped buffers, so their results reached the program as `Any`. Every plate
  cell reading them then dispatched at run time and allocated. Since 0.1.131,
  when DistributionKernels' hidden-Markov helpers record their sources,
  that included every emission cell of an exponential or normal HMM law whose
  scales are sampled: `prepare_sampler`'s default density of a two-stream
  exponential HMM over 416 steps took 60 µs and 6,673 allocations per call,
  against 15 µs and 27 for `nonallocating = false`; it now takes 14 µs and 16.
  A throwing arm no
  longer widens a branch's type, a decomposed value keeps the type the
  program's planning inferred for it when that is narrower, and a step whose
  buffer preparation still could not type (a kernel prepared without
  argument types, say) returns its result as the type its own call infers,
  while still reusing that buffer. Values are unchanged (snag
  default-non-allo-a0c23dd8).

## 0.1.190

- `prepare_nonallocating` reuses destinations for matrix products nested in
  broadcasts consumed by a reduction or plate, including materialized
  broadcast operands such as `A * (x .* s)`. These products now take the same
  cache steps as products assigned to their own statements. The outer
  broadcast keeps its existing lazy or materialized behavior, and destination
  guards still accommodate changing runtime shapes.

## 0.1.189

- `jax_source` translates `findfirst(predicate, vector)` in host data
  preparation, including captured predicates such as `isequal(label)`,
  `Base.Fix1` and `Base.Fix2`. Searches return the first one-based index or
  `nothing` and stop evaluating at the first match. Positional kernels that
  map group labels to their levels now prepare those indices in the emitted
  module. Previously unary `isequal` was incorrectly typed as `Bool`, so
  these searches emitted an unconditional `findfirst threw` error.

## 0.1.188

- The stable rewrites (0.1.117, on unless `simplify = false`) reach the
  preparations that compile their own programs. There,
  `log1pexp(-log(exp(u)))` was `Inf` at `u = -800` and its gradient `NaN` at
  `u = 710` and `800`; each now gives `prepare`'s finite value and
  derivative.
  - `plate(spec; have, want, batched)`. A recipe's source now runs in the
    generated loop, as in `lower`, and recipes that depend on the same batched
    ports recompute under one condition. A value hoisted above the loop stays
    computed once: a per-element statement reads it as it is, so `log(s)` per
    element of a shared `s = exp(u)` is computed as written there, where
    `prepare` reads `u` (computing `exp` per element instead measured 3.5×
    slower on a 10,000-element z-score loop). A composition among the hoisted
    statements, or among loop statements that depend on the same batched
    ports, is rewritten.
  - `vectorize` and `prepare_batched` (position batching). Each part of the
    position driver is rewritten; a per-position statement reads a value of
    the shared prefix as it is, as above.
  - `prepare_reactive` and `prepare_reactive_nonallocating`, for compositions
    inside one recipe's source. A composition across two state values is
    computed as written: each value is a slot that `freeze!` can set, so
    `w = log(v)` reads `v`, never what computed it. A recipe reused in place
    by `prepare_reactive_nonallocating` runs its own operation.
- New: `plate(spec; …)`, `vectorize`, `prepare_batched`, `prepare_reactive`
  and `prepare_reactive_nonallocating` take `simplify`, as `prepare` does;
  `nothing` (the default) reads an enclosing setting or the project
  preference. A `PreparedKernel` given to `vectorize` contributes its plan,
  not its setting. A rebound kernel's kept position drivers are kept per
  setting.
- The `prepare_reactive(graph; have, want)` docstring is attached to that
  method again (it documented an internal helper).

## 0.1.187

- The opt-in generated plate reverse (`with_plate_reverse`) keeps the
  backend's reverse for a plate program whose batched operand is a lazy cell
  array, such as `mu = z .+ w .* x` read by `y .~ Normal.(mu, sigma)`.
  Enzyme passes a lazy broadcast of arrays only as `Duplicated`, with a
  shadow of the same lazy structure, and the generated reverse could not add a
  cell's cotangent into it: preparing such a sampler with the rule on failed
  with `CanonicalIndexError: setindex! not defined for
  ReactiveKernels._CellBroadcast` (PosteriorDB UKDrivers). The program now
  falls back when the sampler is prepared, and `plate_reverse_report` names
  the reason, "batched operand `mu` is a lazy cell array, whose shadow the
  generated reverse does not write". The Enzyme adapter also never treats a
  lazy cell array as a covered batched operand. Gradients are unchanged
  wherever preparation succeeded before; the default preparation is
  unchanged.

## 0.1.186

- `jax_source` retains prepared integer bounds through ragged rows and scan
  elements. Loops inside a scan nested in a plate can use a scanned count,
  an indexed row entry, or a data-only cell computation as their end.
  When a computed integer needs a bound, its existing data-only recipe runs
  in `prepare_data`. Counts remain runtime data and loop bodies stay compact;
  the emitted primal supports ordinary `jax.grad`. Empty scans with numeric
  or numeric-tuple outputs skip the step, including its indexed reads.
  Scanning `eachindex(row)` or `axes(row, d)` keeps the row's valid length,
  so padded steps do not contribute to its results.

## 0.1.185

- `jax_source`: a `for` loop to a padded row's length, such as
  `for t in 1:length(r)` in a ragged plate's cell, leaves its outer arrays as
  Julia's loop does. The loop runs to the longest row's length. Before, its
  steps past the row's end changed an outer array whenever the body wrote it
  anywhere other than the row's own padding, so the value was silently
  wrong. Affected writes were at a fixed position (`y[1] += r[t]`), at the
  loop index into an array not of the row's length, inside a nested loop, or
  by rebinding the array or a tuple that holds one (`y = y .+ r[t]`). Those
  steps now keep each written entry and select a rebound array whole. A write
  at the loop index into an array of the row's length (`out[t] = f(r[t])`)
  still writes its padding, so padded values, and gradients through masked
  reductions over them, are unchanged.

## 0.1.184

- A summed plate whose rows repeat runs once per distinct row. When a plate's
  total is its only use and every operand that varies across its cells is
  bound data or a gather through a bound index (`a[group]`), binding groups
  the equal rows, and the plate evaluates one cell per group, times the
  group's row count, in the forward and the reverse pass. A Bernoulli-logit
  regression over 1179 rows of 10 distinct `(income, vote)` pairs then runs
  10 cells instead of 1179. The total agrees with the row-by-row sum to
  rounding. A plate whose rows repeat less than twice on average, a plate
  over no rows, a plate whose cells are read one by one, and every plate
  under `simplify = false` keep their own loop. A live operand whose
  declaration does not say it is a number counts as shared only when the
  preparation's `exemplars` prove it one, as the lowering infers it.

## 0.1.183

- An input check (`input_check!`) no longer slows a gradient. Enzyme treats
  the check as constant and never inlines it, so a gradient calls it as a
  compiled method. That method was not specialized on the check's arguments,
  because Julia does not specialize a vararg that is only passed on, so every
  gradient made a generic call through the boxed calling convention.
  ReactiveKernelsPPL registers a check on every program. On small
  PosteriorDB ports this made the default sampler gradient 10 to 14 ns
  (1.06x to 1.36x) slower than before the check. The check now specializes:
  on a toy hierarchical model, a checked gradient takes 58.7 ns against
  58.0 ns unchecked, where it took 65.0 against 57.6. Values, gradients and
  refusals are unchanged, and primal calls, which inlined the check already,
  are unaffected (snag `packed-point-inp-ce5df38b`).

## 0.1.182

- The opt-in generated summed-plate reverse (`with_plate_reverse`, or the
  preference `plate_reverse = "on"`) returns the backend's gradient on Julia
  1.13. Julia 1.13's `@simd` is hygienic and binds its range inside a block
  (`let; r = range; …`) where 1.10–1.12 bind it directly (`let r = range`),
  and the generated reverse recognized only the direct form. On 1.13 it found
  no cell loop in any plate program and kept each loop forward-only, so every
  plate that `plate_reverse_report` listed as `"rule"` returned a gradient
  without its cells' contributions, with no error: whole components were zero
  (snag plate-reverse-wr-8f83d36c, todo 1aput86). Julia 1.10–1.12 were not
  affected.
- A plate program holding any other loop that reads an active value now
  keeps the backend's reverse, and `plate_reverse_report` names the reason
  ("a loop over active values that is not a summed cell loop"). Before, the
  generated reverse ran such a loop forward only. On every Julia version
  this dropped the gradient of a plate whose rows come in runs of one group
  (rows sorted by a grouping index, runs of at least 8, summed run by run):
  the plate was listed as `"rule"` and its gradient had a relative error of
  about 1 (PosteriorDB RadonCounty and RadonVariableInterceptSlopeNCMN on
  Julia 1.10.12). A plain cell loop over an active array already took the
  backend's reverse when called; it now does so from preparation, and the
  report says so.

## 0.1.181

- `jax_source`: a loop or generator over no elements, such as
  `for r in 1:length(a)` or `sum(f(a[i]) for i in idx)` with empty data, runs
  no JAX loop or `vmap`: Python decides the static element count while JAX
  traces, and the loop's carry keeps its initial values. Before, JAX traced
  the body anyway and its gathers from the empty array raised `IndexError`.
  A nonempty range over an empty array still raises, as Julia's `BoundsError`.
- A step past the stop of a range whose ends are prepared-data entries (RK
  0.1.179) is a lazy branch (`jax.lax.cond`) that keeps the carry and reads
  nothing; a generator's is a zero the reduction masks. Before, such a step
  ran the body at the clamped stop and selected the old carry, so on an
  empty interval a non-finite derivative there (`log(x[t])` at an
  `x[t] = 0` Julia never reads) made `jax.grad` NaN.

## 0.1.180

- `jax_source`: `size` of a padded value, such as a ragged row in its plate
  cell, is its length along the axes its padding pads, as `length` is, and
  `size(x)` holds it too. Before, it was the padded width, the longest row's
  length, so a helper sized by `size(x, 1)` (a StanBlocks `@juliacompat`
  body's `vector[n]` argument) computed and returned that many entries with
  no length: a row's mean `sum(x) / size(x, 1)` was wrong, and a column
  derived from a shorter row was assembled with padding where Julia raises
  `DimensionMismatch`. A padded value whose padded axes are not known now
  raises for `size` instead.
- A tuple-valued plate cell's field without a length (a field computed from
  shared values, beside a padded one) has none in a later plate. Before,
  that plate read the `None` the cell's lengths hold for it as the field's
  length, so `reduce(hcat, ·)` of the field raised "the columns differ in
  length" although every column filled the width (snag
  jax-tuple-valued-1ead4c4c).
- A plate over a tuple-valued plate's values reads whether it has no cells
  from their first field. It read the values' `shape`, which their Python
  tuple does not have, so such a plate raised `AttributeError` whenever it
  mapped them first.

## 0.1.179

- `jax_source` translates loops, generators, comprehensions and slices over
  ranges whose ends are entries of integer arrays of the prepared data
  (`data`), such as a record's interval `starts[r]:stops[r]`, also as a
  plate cell's `a:b` over `starts` and `stops`, with shifted ends
  (`starts[r] + 1`) and with one static end. Before, the module refused them
  (`a loop whose first index depends on data`, or `whose trip count depends
  on data`). Such a range takes a static number of steps that `prepare_data`
  computes and returns with the data under `_rk_`-prefixed keys: the longest
  record's range when both ends are entries at one position, else the
  largest stop less the least start. Steps past a range's stop repeat its
  last element and leave the loop's values, arrays included, unchanged, so
  values (empty ranges included) are Julia's and `jax.grad` reverses the loop
  as a scan. The work is that bound for every range. A range from or to an
  element of such a range, or of a static range (`for j in i:n`), is bounded
  by that range's ends. A start that is a traced input still raises, now
  naming the prepared-data route.
- A comprehension over a range from a static start past 1 to a padded row's
  length (`[r[t] for t in 2:length(r)]` in a cell) has as many entries as
  its range; it counted from 1, so its sum and length read padding.
- A slice of a padded row up to its length (`r[1:length(r)]` in a cell) is a
  padded gather; it was refused (`slicing a padded group vector has no JAX
  translation`).

## 0.1.178

- `jax_source` translates `reduce(hcat, columns)` for a vector of numeric
  vectors or matrices, such as a plate's per-cell vectors: the matrix keeps
  Julia's orientation (column `k` is `columns[k]`; a matrix contributes its
  columns in turn), on the device and in host `prepare_data`, and
  differentiates as a transpose. Columns of different lengths raise when the
  module runs, as Julia's `DimensionMismatch` does; no columns raise while
  JAX traces, as Julia's empty `reduce` does. `stack` shares the same check,
  which now also rejects ragged rows of one length shorter than their padded
  width instead of returning the padding.
- `reduce(vcat, cells)` and `reduce(hcat, columns)` translate when a plain
  helper calls them, as they do in a kernel's own recipe; before, a helper's
  call fell through to Base's generic `reduce` and failed on `IndexStyle`.

## 0.1.177

- `jax_source` translates `fma` of `Float64` and `Float32` values, scalar and
  broadcast, in JAX and host `prepare_data`: it rounds `x * y + z` once,
  through a module helper (`_rk_fma`, `_rk_fma32`), and ordinary `jax.grad`
  gives its derivatives (`y`, `x`, `1`). JAX has no fused multiply-add, and
  XLA fuses `x * y + z` on CPU under `jax.jit` but not eagerly, so the helper
  forms the product exactly instead. Subnormal values follow the backend:
  XLA's CPU backend flushes them to zero, host NumPy keeps them. Integer `fma`
  and `muladd` are `x * y + z`, as written in source; XLA may fuse `muladd`,
  as Julia may. Before, emission failed with
  ``the function `have_fma` has no JAX translation`` (``muladd_float`` for
  `muladd`).

## 0.1.176

- `jax_source` translates immutable closures created inside plain helpers,
  fixed-argument `Base.afoldl`, terminal forward guards, and scalar `Ref(x)`
  broadcasting. Captured numerical values remain runtime inputs; array Ref
  payloads remain whole objects. The same implementation serves JAX and host
  `prepare_data`, retaining authored size checks and ordinary differentiation.

## 0.1.175

- `jax_source` preserves `Float32` in typed allocations, array literals and
  conversions, loop/history buffers and host `prepare_data` arrays. Prepared
  input metadata reports `float32` for those values. `Float64` keeps `float64`;
  `float` no longer widens `Float32` inputs.

## 0.1.174

- `jax_source(...; keep=...)` plans retained metadata from data alone, even
  when no emitted function uses it or a function chooses an inverse producer
  that reads parameters. Structural aliases share the prepared value. A
  missing host translation reports the underlying operation.
- Empty numeric plates skip their cell bodies during JAX tracing, including
  indexed reads into empty shared arrays. Fully empty ragged rows have zero
  padded width. Source remains independent of bound lengths.
- A helper with no applicable Julia method now raises a `JAXEmissionError`
  naming that call, rather than failing while inspecting the empty return
  type. The public BRM documentation reproductions and remaining capability
  boundaries are recorded under `benchmark/brm_docs_retained`.

## 0.1.173

- `jax_source` preserves the rank of `Array{T}(undef, dims)` when `dims` is a
  tuple literal, local or helper argument, and accepts multidimensional
  allocations with separate dimensions. Tuple shapes retain bounded ragged
  vector lengths. `Array{Int}` allocations keep integer elements in device code
  and host `prepare_data` instead of being treated as `Float64` buffers.

## 0.1.172

- `jax_source` emits valid Python when every input is host-prepared data.
  The generated functions take `(**prepared)` without a leading comma, so
  `prepared = prepare_data(x=...)` followed by `kernel(**prepared)` works
  even when there are no remaining positional inputs.

## 0.1.171

- Partition plans retain label-only row bookkeeping inside an outer conditional,
  including source calls with lexical `let` arguments. Preparation evaluates
  only the selected branch and stores its results; value and gradient calls
  keep the original guard and read those results. Plan types remain independent
  of branch occupancy. Active calculations, nested conditionals and writable
  scratch storage retain their ordinary execution. On a synthetic joint model,
  the one-subject gradient allocates about 28% less; paired subject calls were
  about 14% faster, or 10% after normalizing against each process's sweep.
  Values and ordinary Enzyme gradients matched the previous implementation.

## 0.1.170

- `jax_source` translates `join` and generators of values available while
  JAX traces, including joined dimension-error diagnostics in recorded and
  source-provider helpers. The emitted Python retains iteration, filters,
  Julia's product iteration order and optional final delimiters. The same
  translation supports concrete data values in host `prepare_data`.

## 0.1.169

- `jax_source`: a call of an authored kernel (a `KernelSpec`) with positional
  arguments is translated as Julia runs it, `prepare(spec)(args...)`: as that
  prepared kernel, a module-level function of its plan. A data-only
  definition calling a program-level `@kernel` (BRM's covariate anchors,
  `x_fit_mean = brm_covariate_mean(x_fit)`) is now computed by
  `prepare_data`, in a host function, so the module takes the raw data
  alone. It used to be an input of `prepare_data`, listed in `UNTRANSLATED`
  as "the function `KernelSpec(…)` has no JAX translation … or author it as
  a kernel", although it was one. A kernel with keyword arguments or
  defaults, or one called with no arguments (a graph view), raises a
  `JAXEmissionError` that says so (snag `jax-source-data-ee25db34`).
- `jax_source`: the error for a plain helper with loops or branches names
  `@traceable` as the way to translate it, besides authoring a kernel or a
  `ReactiveKernels._jax_function_call` method.

## 0.1.168

- `jax_source` translates explicit `string(...)` calls through the same path
  as string interpolation. Shape guards can build their diagnostic from
  names and dimensions in recorded or provider-supplied helpers, including
  host `prepare_data`; a failing guard retains its message. Symbol literals
  in plain lowered helpers use the same Python representation as recorded
  source.

## 0.1.167

- `jax_source` computes numerically fragile compositions in their stable
  form, as native preparation does by default (`simplify = false` keeps the
  literal arithmetic in both).
  An authored `log(exp(a))`, `log1p(exp(a))`, `log(exp(a) + exp(b))`,
  `log1p(-logistic(a))` and the rest of the stable rewrite table now translate to the
  stable forms native runs, whether the composition is one expression, spans
  statements (`v = exp(a)` followed by `log(v)`), or reaches into a lazy arm
  or a plate's cell. The module's value
  and `jax.grad` stay finite where `exp(a)` overflows: at a = 800,
  `log(exp(a))` was `Inf` with a `NaN` gradient, where native gives 800.
  The stable helpers translate from their own Julia methods, so both
  backends read one rule catalogue. `loglogistic` and `log1mlogistic`
  translate too (`jax.nn.log_sigmoid`, `-jax.nn.softplus`). One
  composition native rewrites is still translated as written: a law's term
  on a value computed outside the law (`Normal(0, s)`'s `log(s)` of
  `s = exp(a)`).
- `ReactiveKernels.@_record_source` records a method whose argument has no
  name (`f(::typeof(exp), x::Real)`, a method selected by an argument it
  never reads). It used to record nothing for such a method.
- `jax_source` translates a `@traceable` or `@_record_source` body that reads
  its method's `where` parameter (`exp(k * x)` of a `::Val{k}` argument): the
  parameter is the value the call binds. It used to raise ``k is not
  defined``.
- `jax_source` with `data`: a definition that reads its own name refines the
  raw value the caller passes under that name (`y => fill(y)`). That value
  stays a `prepare_data` parameter, taken as the caller gives it, and the
  definitions before the refinement read it. ReactiveKernelsPPL uses it for
  a response whose missing entries the caller passes as `None`.

## 0.1.166

- `jax_source` with `data`: `prepare_data` computes `axes(x)` of a data array
  (the tuple of its ranges) and `Base.Broadcast.broadcast_shape` of such
  tuples, so a data-only shape that a value's axes give, one per plate cell
  say, runs on the host. Both used to raise `JAXEmissionError` there (`axes`
  without a dimension; a function with branches). Device code is unchanged
  (snag `jax-source-of-a-30375424`).

## 0.1.165

- `jax_source`: a plate's cell knows a shared operand that is known while JAX
  traces (a prepared integer, a literal, a shape) as such, as the code
  outside the plate does. `jax.vmap` passes an operand it does not map to
  the cell unchanged, so a prepared integer `H` stays its `StaticInt` there,
  also under `jax.jit`. A cell recipe that reads a parameter beside `H` now
  translates: a range `2:H` (a generator `sum(b * x[t, j] for t in 2:H)`),
  an allocation `fill(b, H)` and a `@traceable` helper's loop to `H` raised
  `JAXEmissionError` (`a range whose length depends on data`, `an array whose
  length depends on data`, `a loop whose trip count depends on data`)
  because the cell took `H` as a traced value. A data-only cell recipe such
  as a scan's `2:H` translated since 0.1.154 by running in `prepare_data`;
  it now stays in the cell, so the module no longer prepares a copy of the
  range. A shape test on such an operand in a cell decides while tracing
  (snag `jax-source-refus-206a8219`).

## 0.1.164

- A plate cell whose value is one broadcast of 32 or more operands, such as
  an n-ary `.+` of many `x_k[i] .* beta[k]` terms, and which a nested plate or
  a vector likelihood reads entry by entry, is now type stable, so ordinary
  Enzyme Reverse differentiates it. The cell's composed broadcast mapped,
  instantiated, typed and read its operand tuple through Base, which stops
  specializing a tuple at 32 elements: preparation warned that the entry call
  is not type stable, and the gradient raised `EnzymeRuntimeActivityError`
  (33 operands) or aborted the process with a GC error (32 operands). It now
  uses the structural expansion a top-level wide broadcast already uses.
  Broadcasts of fewer than 32 operands are unchanged (snag
  `plate-cell-n-ary-3391765b`).

## 0.1.163

- With bound data, a gather that a plate cell or partition reads at its rows
  keeps its row form when a total-only plate downstream of that cell also
  reads it. Bound preparation gives a residual gather that feeds a
  total-only plate a run schedule (`_readonly_gather_runs`). It used to give
  one to every ancestor of that plate, including a gather that reaches it
  only through a plate cell. A cell runs its plate at its own rows, where no
  run schedule applies, and the rewritten gather had no row form. A cell
  prepared with `locality = :error` then raised `PartitionLocalityError`
  ("its producer `_readonly_gather_runs` has no row form"). RKPPL's
  `prepare_cell_factor_ad(…, :outer, …)` raised it for a nested model whose
  cell reads a per-subject gather, `mu[i]` with `mu = a .+ s .* z[subject]`,
  because the exemplar sums it evaluates at preparation are such a plate.
  This was BRM's sparse Laplace, `integrate = (:subject, :unit)`, in snag
  `cell-factor-ad-r-b4e2a0f4`. The run schedule now stops at a plate cell. A
  gather that also reaches the plate another way is read whole there, and
  keeps its runs.

## 0.1.162

- In a partition, a matrix value that several one-cell members ask for at
  their own rows is now one row per requested row, as a number already was
  (0.1.157). This covers a reshape of a parameter vector and its product with
  a matrix, BRM's `b = z * transpose(tau .* L)` group effects. A reshape's row
  at one row is the row itself (`_CellOneRow`), not a reshaped copy. Its
  product with a matrix is a row whose entries are summed where they are
  read, in the order of RK's own product loop. Neither allocates an array or
  its Enzyme shadow. ReactiveKernelsPPL's compact overlay is read at the
  requested rows without copying them.
  - BRM's `unit_cost.jl` PK toy: the one-subject gradient takes about half
    the time (1,248 → 624 B).
  - The joint PK/QT toy allocates about 30% less (6,016 → 4,272 B), with no
    clear change in time.
  - Values and gradients on both toys are bitwise equal to 0.1.157.
  - A product that the previous version left to BLAS for strided operands now
    sums in RK's order instead. On an RKPPL model with `b = z * F` this moved
    values by up to 3 ulp and gradients by up to 7 ulp (relative 9e-16).

## 0.1.161

- A native scan whose trajectory is read only through one element,
  `trajectory[k]`, `last(trajectory)` or `first(trajectory)`, runs the steps
  through `k` and keeps only that output: no trajectory is allocated. It
  extends the slice-only demand `trajectory[lo:hi]`. The value and the
  `BoundsError` of an index outside the trajectory are unchanged; every case
  the slice demand keeps materialized (a WANT or another reader, `history`,
  an effectful step, a non-concrete element type, a non-`Int` index, a
  sequence that is neither a vector nor a range) stays materialized.
- `sum(p)` or `logsumexp(p)` of an authored plate `p` written inside a larger
  expression (`scale^2 * sum(terms)`) now streams the plate's total, as the
  same fold written as its own statement did; the cells are no longer stored.
  The total is the statement form's, bit for bit; against reducing the stored
  cells as a vector, only the floating-point rounding of the reduction can
  differ, as for every streamed plate total. A plate folded by two different
  functions, by a fold statement with a declared type or the returned value,
  or inside a branch or loop keeps its expression as written.
- Together these make DistributionKernels' one-sided LogNormal `var()`
  (`lower_truncated_lognormal`, `upper_truncated_lognormal`) allocate nothing
  per call, where it allocated about 3–7 KB, and cut its time and its Enzyme
  Reverse gradient's by a third to a half (snag `dk-one-sided-log-c73f7aba`).

## 0.1.160

- New: `register_source_provider!(provider)` and `TraceableSource(argument_names,
  body, mod)`, so a package that generates a method (a macro that writes it
  into its caller's module) can hand `jax_source` the method's Julia source.
  `jax_source` asks each registered provider, `provider(f, argument_types)`,
  for a call that has no translation of its own and no `@traceable` source,
  and translates the body it returns as it translates an `@traceable` body:
  `jax.lax.fori_loop` for a `for` loop, `jax.lax.cond` for an `if`,
  `.at[i].set` for `A[i] = v`, and host Python in `prepare_data`. Before,
  such a method stopped `jax_source` with `JAXEmissionError: the function
  ... has loops or branches`. Register the provider once, from the
  `__init__` of the package's extension on ReactiveKernels. Native
  execution, `prepare` and the compiled paths never read the source (snag
  `register-generat-a22e2325`, decision `0os7s7u`).

## 0.1.159

- `jax_source`: a matrix padded along a ragged row, such as a mixture law's
  `cell = (x .- centres) ./ scales` for `x = vcat(x1, x_rest)` with `x_rest`
  one row of per-row features, now reduces in the JAX functions.
  `sum(cell; dims = 1)` (and `prod`, `maximum` and `minimum` over `dims`)
  raised `JAXEmissionError` (`sum over dims of a Matrix{Float64}`); it now
  sums the row's entries only. A whole-array `sum(cell)` or `sum(f, cell)`
  emitted but read the padding as entries, a wrong value whenever rows have
  different lengths, and `maximum(cell)` failed in Python; both now mask the
  padded axis. The translation records which axes of an array the padding
  covers (a broadcast keeps its operands', a transpose swaps them, an outer
  product `x * x'` and `I(n)` cover both), and `vec` of such a matrix puts its
  valid entries first. A reduction or `vec` of a padded array whose padded
  axes it does not record (a matrix product with a padded operand) now raises
  `JAXEmissionError` instead of reading the padding (snag
  `jax-source-sum-c-bcfa9d53`).

## 0.1.158

- Hessian-vector products and third-order derivatives (`prepare_ad_hvp`,
  `prepare_ad_third`, `prepare_ad_accumulator` at orders 1 and 2) work for a
  kernel with many inactive HAVE ports, under both reverse over forward and
  forward over reverse. From about 28 such ports they raised
  `EnzymeRuntimeActivityError` ("Constant memory is stored (or returned) to a
  differentiable variable"). Each inactive port crossed the backend as its own
  `Constant` context, and from 32 contexts DifferentiationInterface and
  Enzyme splat them through a heap tuple; inside a nested derivative that
  tuple stores the constant operands beside the active point. Past 16 plain
  inactive operands, they now cross as one `Constant` tuple, as the hidden
  bound operands already do. An RKPPL compact cell takes each shared value
  it reads as such a port, so BRM's sparse Laplace raised this for a model
  whose cells read 33 of them (snag `varyingsource3-b-82246291`). Kernels with
  at most 16 plain inactive operands differentiate exactly as before.

## 0.1.157

- A plate cell, and a partition with `single = true`, runs an authored plate
  that it reads at its one row as that plate's one cell. The value is held in a
  non-allocating one-element vector, instead of a plate computed over a
  one-row array. A vector it reads as a lane, computed as a number at that
  row, is read as one too.
- In a partition, a value asked for at several such rows (two one-cell
  members of one subject, each reading the subject's predictor at its own
  row) is one number per row asked for, instead of an array over their union.
  Each after the first is computed only when no earlier one has its row, so a
  row asked for twice is still computed once. The program does not depend on
  whether the rows agree. Values and gradients are unchanged: on BRM's
  `unit_cost.jl` toys (24 subjects) they are bitwise equal to the previous
  version for every subject, and the joint PK/QT model's local gradient went
  from 113 to 87 allocations (todo `1yggoad`).
- Fixed: a `vcat` read at one row converts each entry to the `vcat`'s element
  type. An integer literal beside floating-point operands gave a `Union` that
  native Enzyme Reverse refused.

## 0.1.156

- A plate that reads a bound value through an undeclared name for it
  (`t = s`, with `s::Float64` bound) now keeps that value's declared type
  when its preparation is copied and composed. Bound preparation used to
  type the plate's operand `t` as `Number`, so a graph built from the
  prepared recipes held `t::Number` beside `s::Float64`, and `merge` refused
  it with `cannot merge structural aliases for value :t: Number does not match
  Float64`. RKPPL builds its factor catalogue that way, so a selective SMC
  window whose fresh prior reads a data-valued scale through such a name
  (BRM's `log_rate_prior_scale = offset_scale`) failed to prepare (snag
  `selective-fresh-96f7fe96`).

## 0.1.155

- `ReactiveKernels.input_check!(spec, input, f, args...)` checks a HAVE input
  at the entry of every prepared cut of `spec` that takes it and reads it:
  native, each `vectorize` lane, the primal of every derivative operator, a
  non-allocating kernel and a `jax_source` module. The cut calls `f(args...)`,
  where a `Symbol` names a value of the kernel (the input, or a value computed
  from data such as a size) and anything else is passed as written. It runs
  before any recipe when its arguments are inputs or bound data, otherwise as
  soon as the cut has computed them; the cut computes them even when nothing
  it returns needs them, and a split plan keeps them on the side that reads
  the input. The check is not a recipe, so no read analysis (footprints,
  partitions, cells, activity) sees it: it must read the input's shape alone.
  A cut calls it as `ReactiveKernels._input_check(f, args...)`, which Enzyme
  treats as constant, so a gradient never differentiates the check or its
  error path; it prints that way in `code_expr`. A graph derived from the
  kernel keeps the check on the same value: the copies a cut's preparation
  makes, `plate_cell`, `plate_partition`, `compose`, `rename`, a call of the
  kernel inside another and a stateful kernel's child (`InputCheck`,
  `Graph.checks`, `Plan.checks`). Registering a check advances the graph's
  version, so plans and caches made before it are not reused.
  ReactiveKernelsPPL 0.1.153 uses it to refuse a packed point of another
  binding's length. Snag `rk-prepared-cut-0e0b98ed`, decision `05x3m7a`.

## 0.1.154

- `jax_source` with `data`: a recipe of a top-level plate's cell that reads
  only the plate's data and that the JAX functions cannot compute (a
  `@traceable` helper that builds a list with `push!`, sorts, or loops to a
  data length) now runs in `prepare_data`, as a loop over the cells, and the
  plate reads its values as inputs of its own, one per cell (a vector per
  cell is ragged). It used to be translated as JAX code and raised
  `JAXEmissionError` (`the function fpiseq has no JAX translation`, say),
  although the same recipes at the top level ran on the host. A recipe the
  functions can compute stays in the cell, so modules that emitted before are
  unchanged (snag `jax-source-cell-a3ec8540`).

## 0.1.153

- A prepared child called inside another prepared program, such as a lazy
  arm's call of a kernel that owns a plate or a scan, now infers concretely
  however cold the inference cache is. Its call re-entered the prepared-call
  methods (`_prepared_call`, an `_ArrayFunction`'s call,
  `_native_array_body_call` and the generated function's
  `generated_callfunc`), and Julia's inference limited each such recurring
  edge as possible unbounded recursion, so in a cold cache the caller
  inferred `Any`. Native preparation usually left the pieces inferred, but
  Enzyme infers in a cache of its own: DistributionKernels'
  `lower_truncated_lognormal`/`upper_truncated_lognormal` `var()` endpoint
  (a quadrature plate in a lazy arm) inferred `Any` there. An RKPPL sampler
  whose observation plate read that variance failed static
  `AutoEnzyme(mode = Enzyme.Reverse)` with `EnzymeRuntimeActivityError`, and
  one computing it in a plate cell failed with an `ArgumentError` about an
  array of `Any` (snags `native-lognormal-a666a8e1`,
  `native-truncated-9d7d9eda`). These methods now carry a
  `recursion_relation`, as the source-call methods have since nested source
  operations were made to infer (`41a1f4d30`): a call of a different prepared
  program, whose type does not contain its caller's, is well founded. The same program again keeps
  Julia's default limiting. Only the `generated_callfunc` methods of caches
  ReactiveKernels creates (its own, and a package image's) are marked.
  Emitted code is unchanged; the gradients are exact, as before at warm
  caches.

## 0.1.152

- Reverse AD over a tuple of active ports (`active = (:a, :b)`) holds each
  scalar field of a tuple or `NamedTuple` port as `Ref` storage, as it already
  held a scalar port. `ad_accumulator_storage` therefore gives such a field a
  `Ref`, and `ad_accumulate!` adds into it. Before, a `NamedTuple` port with a
  `Float64` field beside an array got immutable storage for that field, which
  an accumulating pass could neither reset nor add into (snag
  `rkppl-zero-cell-a7c54028`). `ad_gradient` and `ad_value_and_gradient`
  still return plain `Float64` fields.
- A pullback of one WANT port whose value is a tuple or `NamedTuple`
  (`ad_pullback`, `prepare_ad_pullback`) differentiates the seeded inner
  product, as for an array port. With reverse `AutoEnzyme` it threw
  `ArgumentError: broadcasting over dictionaries and NamedTuples is reserved`
  from DifferentiationInterface's Enzyme pullback.

## 0.1.151

- `jax_source(spec; data, definitions)` takes a data-only value of the
  program from its definition when the program's recipe of it has no
  translation on the host or in the functions, or when a value `keep` names
  reads it. The value is then an input of `prepare_data`, listed in
  `UNTRANSLATED`, and `prepare_data` computes what the program reads from it
  (its fields, a block's extent, a gather). Before, `g = prep(labels)` with
  `prep` untranslatable and read as `g.n` and `g.pos` raised
  ``ArgumentError: jax_source: `keep` names `_ppl_axis1_z`, which is no
  data-only value of the program``, or, without `keep`, `JAXEmissionError`
  ("`prepare_data` does not compute it on the host either"). A module that
  emitted before is unchanged unless its `UNTRANSLATED` named a definition
  that was no input (below).
- A named-tuple input of `prepare_data` is a `dict` by field name, or its
  values in field order; `prepare_data` reads each field as it reads a data
  input of that type.
- `UNTRANSLATED` lists only definitions `prepare_data` takes as inputs.
  Before, it also listed one that no input replaced, and a definition reading
  it gave the reason "`g` is not defined in module `Main`"; that reason now
  names the definition it reads and why that has no translation.
- `definitions` that no data input reads, directly or through another
  definition, are no longer computed in `prepare_data`.
- Snag `jax-source-refus-8c6ed1ec` (BRM `rkppl_model(:car_icar)` and
  `(:car_bym2)`).

## 0.1.150

- `jax_source`: a function broadcast over a padded vector of vectors
  (`Diagonal.(rows)` of a ragged plate's per-cell vectors) applies to each
  row, as Julia does, mapped over the rows with each row's length; it was
  vectorized over the numbers. `y[g] ~ MvNormal(m, Diagonal(fill(s^2, n)))`
  in a cell now translates.

## 0.1.149

- `jax_source`: a `throw` under a condition that depends on data translates
  as a runtime check, masked by its conditions, instead of refusing the
  module with "a throw that depends on data has no JAX translation". So the
  `mean()` of ReactiveKernelsDistributionKernels' one-sided LogNormal moment
  objects (`lower_truncated_lognormal`, `upper_truncated_lognormal`, and a
  LogNormal's own mean as the lower one at a bound of 0), whose scale guard
  is `scale >= 0 ? scale : throw(DomainError(...))`, now emits (snag
  `jax-source-refus-05f10f2c`). The module raises on exactly the values the
  native program throws on: a ternary or `if` whose other arm is the value is
  the check followed by that arm (no `jax.lax.cond`), `x > 0 || throw(...)`
  is a check of `x > 0`, and a throw in a vmapped cell holds for the lanes
  that do not take its arm. The right side of a traced `&&`/`||` is now
  masked by its left side, so a runtime check there no longer fails for
  lanes that never run it. An exception's message is its first string
  argument (`DomainError(x, "message")` used to raise with `x`); a throw or
  check in a helper called under its caller's data-dependent condition is
  still refused.
- `jax_source`: two-argument `hypot` is `jnp.hypot`, also with mixed argument
  types (`hypot(c + 2, 3)` used to be refused inside Base's `promote`).
- `jax_source`: a range whose ends are data with no static limit (a scan over
  `n:-1:2` with `n` computed from a parameter) is refused with a
  `JAXEmissionError` naming the recipe. It used to emit a `jnp.arange` of a
  traced value, a module that JAX rejected only when it traced it.
- The LogNormal variances (`var()` of the moment objects above) are still
  refused: a plate child spliced under a lazy arm (`_logmills_quadrature`)
  reaches the module without its plan, and the continued fraction's length is
  data.

## 0.1.148

- `jax_source`: `jax.grad` through a `logaddexp` whose two inputs are both
  `-Inf` is finite, as natively. A hidden-Markov law
  (`hmm_log_weights_logdensity` and its kin) whose transition weights have a
  state that no move reaches at some step (a `-Inf` weight; a left-to-right
  chain) had the right value and a gradient that was NaN in every entry
  (snag `jax-grad-of-the-3dac142a`). Both `logaddexp`s, ReactiveKernels'
  tie-exact one (mixture and log-sum-exp folds, the hidden-Markov forward
  pass) and `LogExpFunctions.logaddexp`, were `jnp.logaddexp`, whose
  derivative at a tie of two `-inf`s is NaN; reverse mode multiplies even
  the zero cotangent of such an absorbed term by it. Both are now the
  module's `_rk_logaddexp` helper, the tie-exact form written as JAX
  selections: the same values, non-finite inputs included, the (1/2, 1/2)
  derivative at a finite tie as before, and at an infinite tie, whose value
  is its first argument, (1, 0), as both give natively.
- `jax_source`: likewise `LogExpFunctions.logsumexp` of a traced vector whose
  entries are all `-Inf` (a hand-written forward pass over such a state):
  `jsp.logsumexp`'s derivative there is NaN. It is now the module's
  `_rk_logsumexp` helper, the maximum-shifted log-sum-exp: the same values,
  the softmax derivative at finite entries, and the maximum itself, with the
  derivative 0, when that is not finite, as native Enzyme gives. Host and
  static values, which are never differentiated, keep SciPy's `logsumexp`.

## 0.1.147

- `jax_source` keeps Julia's grouping when an operand after the first is an
  expression of the operator's own Python precedence level. Python's `*`, `/`
  and `@` share one level and associate left, so `a .* ((B ./ c) * w)` used
  to emit `a * B / c @ w`, which is `((a * B) / c) @ w`: a broadcast error
  (`operands could not be broadcast together`) when `B` is not square, a
  wrong value when it is. It now emits `a * (B / c @ w)`. `a + (b - c)` and
  `a * (b * c)` keep their parentheses too, since floating-point `+` and `*`
  are not associative (snag `jax-source-drops-410c82c2`).

## 0.1.146

- `jax_source`: `I(n)` (a `UniformScaling` called with a size) is the n×n
  identity, padded to its static bound when `n` is data; `Diagonal(v)` of a
  vector is the dense diagonal matrix; a matrix literal of numbers
  (`[a b; c d]`, `hvcat`) translates; and a plate whose cell returns a
  square matrix stacks the matrices, each cell's size its extent, as a cell
  returning a vector does.

## 0.1.145

- `jax_source` translates `cumsum(x; dims = d)` as `jnp.cumsum` along the
  static axis `d`. Before, any keyword `cumsum` raised `JAXEmissionError`
  ("keyword arguments to `cumsum` have no JAX translation"), so a recipe
  such as BRM's monotonic-effects table
  `cumsum(vcat(zeros(1, n), simplex_incr); dims = 1)` did not emit (snag
  `jax-source-simpl-249ccdc6`).
- Three constructs in a straight-line plain helper, translated from its
  lowered code, now emit as they do in source:
  - an index's `end` (`M[1:(end - 1), :]`, lowered to `lastindex`) is the
    static dimension size. Before, the module failed in Python with a
    `ConcretizationTypeError` while JAX traced it;
  - `size(x, d)` takes a dimension that another helper returns and that is
    static while JAX traces (`size(U, axis(o))`), past `x`'s rank 1 as for
    a literal dimension. Before, it raised `JAXEmissionError` ("`size` with
    a computed dimension");
  - a dotted literal power (`x .^ 2`) is the elementwise power. Before, the
    emitted module was not valid Python (`jnp.vectorize(...)(<callable>, ...)`).

## 0.1.144

- `jax_source(...; data)`: `prepare_data` translates `sort`, `sort!`,
  `unique`, `unique!`, `searchsortedfirst` and `searchsortedlast` of vectors
  of numbers or strings, in Julia's `isless` order (-0.0 before 0.0, every
  `NaN` last; `unique` keeps the first of each `isequal` class, in order;
  1-based searches). `sort!` and `unique!` rewrite a `push!` list in place;
  `unique!` of a NumPy array, whose length is fixed, has no host translation.
  Before, a data-only helper calling one of them had no host translation, and
  the JAX functions then refused it (snag `jax-host-sort-un-0edfe976`).
- The host's `isequal` tells -0.0 from 0.0, as Julia's does.
- A `push!` list that a helper, `return` or recipe ends with reaches its
  caller as the array it stands for, not as a Python list. `first`, `last`
  and the searches read a list in place: before, each read converted the
  whole list, so a loop testing `last(v)` while it grows `v` was quadratic.
- A data-only recipe without a host translation: the `prepare_data` comment
  that names it gives the reason, and when the JAX functions cannot compute it
  either, their `JAXEmissionError` names the host reason as well. Before, the
  error named only the functions' reason.

## 0.1.143

- `jax_source` keeps a tuple or `NamedTuple` local that a loop or a branch
  carries as a tuple. A loop in a recipe or a `@traceable` helper over such a
  local (`s = i <= n ? f(s) : s`) used to start its `fori_loop` from one array
  of the tuple, so the module failed in Python with `true_fun output is a
  <class 'tuple'> but false_fun output is a pytree leaf` or a carry-structure
  `TypeError`. Each element now enters with its own dtype, and past a ragged
  row's length each element keeps its value (snag
  `jax-source-tuple-6f1e9e4c`).

## 0.1.142

- `jax_source` translates `besselix(nu, x)` and `besseli(nu, x)`
  (SpecialFunctions) of any order, a data value or one the program computes
  included (snag `jax-source-perio-96f952a3`): a periodic Hilbert-space GP
  weights harmonic `j` by `besselix(j, 1 / rho^2)`. Any order but 0 and 1
  raised "`besselix` of an order other than a literal 0 or 1". A literal
  order 0 or 1 is still `jsp.i0e` and its kin. Any other order in the JAX
  functions is the module's `_rk_besselix` helper (JAX 0.12 has no
  general-order function): the power series, or the uniform expansion in
  large order followed by the downward recurrence, within about 4e-13 of
  SciPy relative for orders 0 to 1000; `jax.grad` in `x` is the recurrence
  identity, and a derivative in the order is NaN, as Julia's derivative rule
  gives. `prepare_data` and values known while emitting use SciPy's `ive` and
  `iv`. A negative integer order and, for an integer order, a negative `x`
  follow Julia; a negative non-integer order is NaN in the JAX functions.
- A package can register a scalar function's translation that reads the
  call's arguments, such as a literal order, with a method of
  `ReactiveKernels._jax_elementwise_call(ctx, f, args)`. It is applied to
  scalars and, broadcast, elementwise to arrays.
- A keyword call in a plain helper's lowered code, `Core.kwcall(NamedTuple{
  names}(values), f, args...)`, translates as the same call in source does:
  `vec(sum(lambda; dims = 2))` (the shape of BRM's `hsgp_sqrt_spd`) is
  `jnp.sum(..., keepdims=True)` raveled. It raised "a type applied to a
  computed parameter", which named no keyword call; a keyword call RK has no
  translation for now raises "keyword arguments to `f` have no JAX
  translation", naming the function (BRM's periodic basis helper
  `_brm_hsgp_basis_state(...; anchor, mask)`, snag
  `jax-source-perio-96f952a3`).

## 0.1.141

- A `vectorize` or `prepare_batched` reader with a `NativeScheduling` of two
  or more workers runs its data-only prefix plates again when a plate's cells
  read an array argument. From 0.1.114 each scheduled chunk of such a plate
  read the argument's broadcast preparation as an unbound name and the call
  failed with `UndefVarError: ##plate_prepared#k not defined` (inside a
  `TaskFailedException`), whatever the program. A one-thread process never
  enters the prefix, so it showed only with two or more threads.

## 0.1.140

- New: `plate_partition(…; single = true)` declares that every key holds each
  label exactly once, so a partition is one cell of each named plate (one
  subject's cell of a plate over subjects). The partition then runs that cell
  at one `Int` row, as `plate_cell` does, instead of over a vector of one row.
  A key that holds a label zero or several times throws `ArgumentError` at
  evaluation. Without `single`, partitions are unchanged.
- A plate cell, and a partition with `single = true`, computes the values it
  reads at its one row as numbers where it can, instead of one-element arrays
  with an Enzyme shadow each. A capture the cell reads outside every branch at
  one position per cell asks for that one row as an `Int`; a value of one
  element per row read there only by such reads or by other such values is a
  number: a pointwise expression, a product `A * w` with a vector `w`, a column
  `A[:, k]`, a direct gather `v[I]` or `A[I, k]` and a `vcat` of numbers and
  vectors. Values are equal; a product row `A[r, :] * w` is summed in column
  order, so values and gradients through it can differ from Base's product in
  the last bits. An authored plate computed at rows, and any value a plate
  reads as a lane, keep their one-row arrays. On an RKPPL partition sampler
  over one cell per subject (24 subjects, 10 observations each), one subject's
  local gradient went from 1.22–1.28 µs / 1,232 B to 0.45–0.47 µs / 592 B,
  6.2–6.4 to 2.3–2.4 times its share of a whole-model gradient, with bitwise
  equal values and gradients (todo `1yggoad`).

## 0.1.139

- `jax_source` follows a plain helper's lowered code through module-qualified
  calls (`M.f(x)`, lowered `getproperty(M, :f)`), `getglobal(M, name)` of a
  module and name known while emitting, `Val` tags (`Val(:f)`, `Val{:f}()`),
  Vararg methods and their splats (`f(args...)`, lowered
  `Core._apply_iterate`), and functions or types passed on as arguments.
  StanBlocks `@deffun @juliacompat` functions call each callee as
  `StanBlocks.jcall(Val{:f}(), _JuliaCallScope{M}(), args...)`, so one whose
  body is straight-line now translates to the arithmetic it reaches; before,
  every one raised `JAXEmissionError: the field read jcall on
  ReactiveKernels._JaxCallable{Module}(StanBlocks)` (snag
  `jax-source-stanb-06917e13`: BrunoPMX's `pk_generator`,
  `logistic_dose_response` and `biexponential_rates`). A `@deffun` whose body
  has a loop or an `if` stays a plain helper with loops or branches, which has
  no translation.

## 0.1.138

- `jax_source`: a gather through a ragged integer row is padded as the row is
  (snag `jax-ragged-index-b8420d16`). In a plate cell, `xs[rs[i]]`, `xs[r]` or
  `view(xs, r)` with `R::Vector{Vector{Int}}` lost the row's lengths, so the
  cell's reduction summed the padding entries, silently: the JAX value
  repeated each row's last index up to the longest row (2.093 where native
  gives 1.352), and an empty row added `x[end]`. Its gradient took the same
  extra terms. The gathered value now carries the row's lengths, and every
  reduction of it masks them.
- `sum(f, v)`, `dot(u, v)` and `u' * v` of a padded (ragged) row now mask its
  padding as `sum(v)` does; they summed it, also for a ragged input's own row.
- A row of a ragged value read through `getindex`/`view` in lowered code keeps
  its lengths, as `x[i]` in source does.
- A gather through a ragged row beside another kept dimension (`M[r, :]`)
  raises `JAXEmissionError`: its padding would sit on an inner axis that no
  reduction masks. Its JAX value used to sum the padding.

## 0.1.137

- `jax_source`: a scan whose step outputs a named tuple of numbers and
  numeric vectors (a K-state filter's `(lpd, w, m)`) translates. Each vector
  field stacks as the `(steps, K)` array of its rows, as `jax.lax.scan`
  stacks it; `steps[t].w`, `steps[end].m` and generators over the steps read
  it as native does. It raised "a scan whose step outputs … has no JAX
  translation yet".

## 0.1.136

- `jax_source`'s `prepare_data` writes an element of an array that a list or
  dictionary holds, `rows[i][j] = r` (snag `jax-host-nested-6a304948`); it
  raised `JAXEmissionError: the assignment target (rows[i])[counts[i]] has no
  host translation`. The write is in place: with no copy when the source built
  the list from allocations (`[Vector{Int}(undef, n[k]) for k in …]`, a
  count-then-fill partition), else after one copy of the list and its
  elements, so a source never writes its inputs.
- In `prepare_data`, an `if`, `elseif`, `&&` or `||` whose condition is
  decided while emitting (`eltype(x) <: Integer`, `length(t) > 0` of a tuple)
  translates its taken arm alone, as `? :` and the JAX functions already did.
  Both arms were translated, so an untaken arm with no method for these types
  (`Int128(maximum(x))` of strings) raised a raw `ErrorException: type
  TypeofBottom has no field parameters` from `jax_source`.

## 0.1.135

- `jax_source` translates `clamp` and `convert(T, x)` (snag
  `jax-source-clamp-af26e700`). `clamp` is a straight-line Base function whose
  lowered code converts its operands with `convert(promote_type(...), x)`,
  and that `convert` had no translation, so a recipe calling `clamp` (the
  `hsgp(...)` basis of a BRM model) raised `JAXEmissionError: the function
  convert has no JAX translation`. `convert(T, x)` is now `x` when `x` is a
  `T` already, and `T(x)` for a concrete float or integer `T`. `clamp` keeps
  Julia's definition, two `jnp.where` selections, so at a bound its
  derivative is the one Julia's `ifelse` gives (`jnp.clip` would halve it).
- A type that lowered code or a type-level call passes as a value (`Int` read
  as a global, a `where T` parameter, `promote_type(...)`) is now read as a
  type by the calls that take one. In a plain helper, `floor(Int, x)` emitted
  invalid Python (`jnp.floor(<callable>, x)`) and `ones(T, n)` was refused;
  both now translate.

## 0.1.134

- `jax_source(spec; data, definitions)`: a definition may read a raw data
  value that is no input of the program (a value the program reads only
  through a copy, `_rkppl_value_r => :r`). `prepare_data` takes it as a
  parameter, typed by its value in `data`. ReactiveKernelsPPL 0.1.142 uses
  this so `prepare_data` asks for authored names only.

## 0.1.133

- A scan with two or more outputs (two carried arrays, or a carried array and
  a sampled innovation) reads each trajectory out of its shared recurrence
  through a column plate. That plate's row is now named by the source, like
  the scan's seeds and steps, instead of with `gensym`'s process counter. An
  `@rkppl` declaration holding such a scan, in a `@plate` cell or at top
  level, bound again to the same data or at other sizes now gives an equal
  `kernel_expr`, as ReactiveKernelsPPL 0.1.136 states for what a model call
  generates. Built types, values and gradients are unchanged: two builds of
  one binding already shared their types. Snag `kernel-expr-scan-1a8411f4`.

## 0.1.132

- `jax_source`: the hidden-Markov laws of ReactiveKernelsDistributionKernels
  0.1.5 translate (`normal_hmm_log_weights_logdensity` and its siblings under
  `LogDensity`). The forward pass is a `jax.lax.scan` with `history`, and the
  folds over the states are `jax.lax.fori_loop`s, so one module serves every
  number of steps and states. What it takes, all generic:
  - a shape test decides while tracing. Prepared integers are `StaticInt`s,
    so the functions know them then; `size(x, d)` past `x`'s rank, or of a
    number, is 1; comparisons of integer literals fold, so a conditional on
    one takes its arm alone; `x in t` over a tuple of numbers is Python's
    `in` when both are known, else `jnp.isin`;
  - an index Julia requires to be 1 (past an array's rank, `v[i, 1, 1]`, or of
    a number, `s[1, 1, 1]`) is checked, while tracing when it is known then,
    else as a runtime check, and dropped;
  - `dropdims(x; dims = d)` translates.
- `@_record_source` accepts a leading `@inline`, which the method keeps.
- In `prepare_data`, `stack(rows; dims)` of a plate of vectors is `np.stack`.
  The plate is a list of arrays on the host, so a later `raw_basis[:, b]`
  raised `TypeError` (BRM's HSGP basis with `orthogonal_to`).
- RK's tie-exact `logaddexp` (mixture densities) translates as
  `jnp.logaddexp`, and integer `div` (lowered as `checked_sdiv_int`, as in an
  HSGP mode index) truncates toward zero as in Julia.
- A scan with `history` translates (a vector of leading entries or a number):
  `jax.lax.scan` carries the result vector and writes step `j`'s output at its
  entry; an index of `eachindex(x)` is bounded by the sequence's length, so a
  generator over `1:j-1` runs to that bound, masked. `j ± c` keeps a static
  bound. A ragged column's empty row keeps the column's element type when
  padded (an integer index column stayed float and could not index), and a
  ragged value a function returns in a `dict` comes with `<name>_lengths`.
- Generated module helpers drop the `_rk_` prefix (`_standardized`,
  `_isequal_np`), so a generated helper never takes a fixed helper's name: a
  module defined `_rk_isequal_np` twice and `prepare_data` recursed.

## 0.1.131

- A non-allocating program differentiates under native Enzyme reverse through
  a `vcat` of operands of different array types, such as a vector parameter
  stacked on a matrix parameter, `vcat(permutedims(c), D)`, or `vcat(c', D)`
  (snag `rkppl-vcat-of-pa-decf6725`). The `vcat` step filled its buffer
  through a loop over the operands, which the type-stability check reported
  ("The prepared program's entry call is not type stable", at
  `_vcat_destination_matches`) and native Enzyme reverse refused with
  `IllegalTypeAnalysisException` or `EnzymeNoTypeError`. The step now checks
  and copies its operands one inlined call per operand, and dense matrix
  operands fill a matrix buffer through the native body's `vcat` copy.
  Registered Enzyme (0.13.219) still refuses the step for a fresh `Matrix`
  row beside a reshaped view, as an ordered vector's row is: it cannot
  compile Base's `vcat` of them, the step's result for a buffer of another
  shape, even where that call never runs. The Enzyme dogfood line
  differentiates it.

## 0.1.130

- `jax_source(spec; data, definitions)`: `definitions`, an ordered collection
  of `name => expression`, computes data values in `prepare_data` from the
  other data values, in host NumPy, before the program's data-only prefix.
  `prepare_data` then takes the data those expressions read in place of the
  values they define. With `definitions`, the module also has `DATA` (its
  parameters' dtype, rank and raggedness) and `UNTRANSLATED`: each definition
  without a host translation, or given as a `JAXEmissionError` naming the
  reason, with that reason; such a definition stays a `prepare_data` input.
  ReactiveKernelsPPL 0.1.140 passes a binding's data-only definitions.
- `jax_source(spec; data, keep)`: `prepare_data` also returns the data-only
  values `keep` names (the functions take them too).
- A scan over a range whose end is data with a static bound (a group's
  length in a ragged plate cell, `for t in 2:length(y[g])`) runs to that
  bound. Past the group's length its carry keeps its value and its outputs
  are padding, which its extent masks; `last` of a padded vector reads the
  entry at its length, and `vcat` of values before a padded vector adds their
  lengths to its extent. Such a cell's scan raised `ConcretizationTypeError`
  in Python (a traced `jnp.arange` stop).
- `sum(x; init)` and `prod(x; init)` translate; `sinpi` and `cospi` translate,
  their argument reduced to `[-1, 1]` first. `sum`, `prod`, `maximum` and
  `minimum` with `dims = d` reduce that axis and keep it, as Julia does.
- A scan whose steps output a tuple of numbers translates, as one of named
  numbers already did; both are held as the tuple of their columns. Reading
  such a vector by element (`out[end].level`) reads every column at that
  index: the module read `out[out.shape[0] - 1][0]`, which fails in Python
  with `AttributeError`. A generator over a vector's elements (`sum(o.square
  for o in out)`, also over a plain or padded vector) is `jax.vmap` of the
  element over it, and `merge` of named tuples translates (a scan seeded by
  `merge(init, (b = 0.0,))`).
- Generated Python names drop the counters that differ between builds of one
  program (a gensym's `#<n>`, a value id's long numeric suffix), so one
  declaration emits one module text.
- `JAXSource` has a third field, `prepared`: each value `prepare_data`
  returns, by its program name, to its key (`JAXSource(text, functions)`
  still constructs one). With `definitions`, a definition of a name that is no
  data value is a host local of `prepare_data`, so the names a definition
  reads resolve to the program's definitions before any global function; and
  `DATA` and the `prepare_data` `JAXFunction` name its parameters as Python
  spells them. On the host, `plate(xs...) do … end` over data is a map.
- With `data`, a module's functions take `(unconstrained, **prepared)` and
  read the prepared inputs inside, so their signatures name what the caller
  supplies (user GO `08jy2dh`); positional prepared arguments are no longer
  accepted. A function's WANT may be a nested `NamedTuple`, returned as nested
  `dict`s.
- `jax_source(...; function_docs)`: a `NamedTuple` of function name => text
  gives functions their docstrings; every module function has one and
  annotates its parameters (`ArrayLike`) and result. Module-level helpers
  are private (`_rk_standardized`, was `rk_standardized`).
- `prepare_data` returns each integer scalar it prepares as a `StaticInt`, an
  `int` that `jax.jit` treats as static, so the functions jit with the
  prepared data as arguments (`jax.jit(f)(u, **prepared)`). A block end or a
  scan length was a traced argument there, and slicing by it raised
  `IndexError: Array slice indices must have static start/stop/step`.
- `jax_source` translates a derivative rule's primal cut again (DistributionKernels'
  `loggamma` and `logbeta`, so RKPPL's `NegativeBinomial2`, `BetaBinomial2`,
  `Gamma`-family and other densities that call them). Since 0.1.27 a lowering's
  callables table holds each operation's source record rather than the
  operation, and the emitter refused the record with `JAXEmissionError: a
  source part ... called without its operation`.
- `jax_source` translates the CDF-based evidence of the location-scale
  families: `censored`, `interval_censored` and `truncated` responses and
  truncated priors. Their lazy arms call a prepared endpoint
  (`standardized`) that the arm's source captures; the emitter did not pass a
  branch's captures, did not read the captures a generated body unpacks
  (`##captures#1 is not defined`), and had no translation for a prepared
  child called as a function, which now becomes a module-level function named
  after it (`_rk_standardized`).
- `prepare_data` keeps the write of a `get!` whose value the source discards
  (a statement `get!(d, k, v)`). It dropped the call, so RKPPL's level codes of
  a string or categorical grouping column were all 0 and the JAX log density
  read the wrong coefficients without an error.
- `view`, `Base.maybeview` and `getindex` called with values in a plain
  helper's lowered code translate as a gather, including a `:` (whole-axis)
  index: `reshape(view(v, :), 1, length(v))` (RKPPL's multivariate normal slice
  priors under `LKJCholesky`). A whole-axis slice of a ragged value raises a
  `JAXEmissionError`.

## 0.1.129

- `prepare_ad` over a `NonAllocatingKernel` differentiates a plate whose cells
  return arrays: it raised `MethodError: no method matching
  size(::_NestedPlateCache)`.
- `prepare_ad` over a `NonAllocatingKernel` differentiates a program whose
  exemplar call left a branch arm untaken: a step in that arm allocates, as
  the ordinary program does. It raised `ArgumentError: AD preparation over a
  non-allocating kernel requires every retained cache slot to be seeded`.
- A non-allocating kernel reads the buffer an authored plate or scan output
  keeps through a slot typed by that output's array type, so the program is
  concretely typed (it was a `Ref{Any}`).
- New: `recipe_inventory(::NonAllocatingKernel)`, as for a `PreparedKernel`.
- `ReactiveKernels._nonallocating_ad_default(backend)`,
  `ReactiveKernels._nonallocating_plan_supported(plan)` and
  `ReactiveKernels._runs_batched_plates(kernel)`, internal: whether
  ReactiveKernelsPPL's sampler prepares a non-allocating kernel by default for
  `backend` (the Enzyme extension declares it for reverse-mode `AutoEnzyme`),
  for `plan`, and for an ordinary program that runs a plate as matrix
  products. ReactiveKernelsPPL 0.1.133 reads them.

## 0.1.128

- A scan whose step keeps its types runs every step in its loop. A native scan
  ran its first step before the loop (peeled it) to type a result whose output
  type inference cannot fix, and to give the loop the carry type that step
  returns. When the step's inferred output type is concrete and it returns the
  seed's carry type, the peel did no work, and on Julia 1.10 Enzyme Reverse of
  the peeled loop cost 5–8% more than the same loop without it, for a cause
  Enzyme could not locate. Such a scan now starts its loop at the first index:
  in a plate cell, at top level, in a demand-driven slice, with `history =`, and
  when the scan operation runs outside a generated body. Values are unchanged.
  A scan whose carry changes type at its first step (an `Int` seed summing
  `Float64`s), whose output type is not concrete, or whose fused plate consumer
  sums cells that are not numbers keeps the peel. `code_expr` shows both forms;
  the types select one at compile time, and only it is compiled. On Julia
  1.10.12 with Enzyme dogfood `b5daa2ac`, the Reverse gradient of an ARMA(1,1)
  scan cell's generated function went from 1.05–1.11 to 0.96–1.01 times an
  inlined hand loop, and a 3-state HMM filter cell from 1.08–1.10 to 1.01–1.02
  times (historical benchmark).

## 0.1.127

- A plate whose cells multiply a vector of their own by a matrix every cell
  shares runs as matrix products over tiles of 256 cells, given exemplars
  (`prepare_sampler` passes them). Each cell's number is one entry of a vector
  over the tile and each cell's vector one row of a matrix, every statement
  runs once per tile, and `A * v` is one `V * transpose(A)` per tile, the
  native counterpart of the JAX target's `jax.vmap` of a plate. A
  random-Fourier-feature field of 1,444 cells × 38 channels took 4.4 ms per
  gradient against 31.0 ms for its cell loop (snag
  `plate-of-per-row-d1b4ed43`, decision `0tpji4i`).
- Batched: dotted calls over the cell's numbers and vectors and shared numbers
  and vectors; `A * v`; the products, sums, differences and quotients Julia
  defines between the cell's numbers, vectors and shared numbers; `sum(v)`
  and `sum(f, v)`; `y[i, :]`, `y[i]`, `y[i, j]` at the cell's integer and
  `v[k]` at a shared one; other functions of the cell's numbers. A statement
  without such a form, and any statement reading one, runs cell by cell inside
  each tile, so an `@rkppl` plate whose cells end in their observations'
  densities runs batched through `prepare_sampler`. A plate is batched when one
  statement is a shared matrix times a cell's vector and it holds no nested
  plate, scan, shared call or lane branch; its tiles run for 16 cells or more
  when the call's types are the exemplars' (elements, for the cells'
  arguments), its arguments span its one axis and each vector argument's
  vectors share a length. Anything else runs the cell loop.
- A partition (`plate_partition`), and a plate computed at the rows a cell query
  or partition reads, run those rows batched the same way.
- Values and gradients of a batched plate agree with the cell loop to
  rounding, not bit for bit. `RK_BATCHED_PLATES=0` keeps the cell loop, and
  `JULIA_DEBUG=ReactiveKernels` logs each plate planned batched. The
  non-allocating step, the opt-in plate reverse, one-cell queries, lane
  branches, nested plates and scans, and per-cell matrices keep the cell loop
  for now.
  "Plates of products run as matrix products" in the compiler guide has the
  rules.

## 0.1.126

- A plate cell's slice is read in place when its reader hands another argument
  to BLAS or a foreign call, or returns a fresh array. The read-only proof
  follows the slice through the callee's optimized code, but an authored cell
  call (any `@rkppl` or BRM cell `f(a, A[i, :])`) runs through a callable that
  takes its arguments as one vararg tuple, and the proof followed that whole
  tuple: every array argument counted as the slice, so a callee that only
  indexes its row and mixes its result with another argument
  (`correlation * raw`, a `gemv!` on `correlation`) kept a copy per cell. The
  proof now follows only the slice's element of a tuple the body reads element
  by element; a tuple used any other way is followed whole, as before. And it
  counted any array a call returned as derived from the slice, so a
  vector-valued cell (the result of `correlation * raw`) kept its copy too; a
  call's result is now derived only when the callee may return a value derived
  from the slice. The slice itself is held to the same rules as before: no
  write, store, return or foreign call.
- Preparation logs why a slice keeps its copy. With
  `JULIA_DEBUG=ReactiveKernels`, each refused slice is logged at the debug
  level (group `:readonly_slices`) with the reason, its reader and, when the
  read-only proof refused, each frame that refused and the statement of its
  optimized code it stopped at. See "Slices a cell only reads" in the compiler
  guide.

## 0.1.125

- A program that native Enzyme differentiates only with a repair on Enzyme's
  `dogfood` line can name that repair before its derivative is prepared
  (`_require_enzyme_repairs(backend, repairs, requester, floor)`; the Enzyme
  extension supplies it). On Julia 1.10, with an Enzyme backend (`AutoEnzyme`,
  or a `SecondOrder` holding one), it calls `Enzyme.require_dogfood_repairs`
  where Enzyme reports its repairs (dogfood from `a68104d`), which throws
  `Enzyme.DogfoodRepairMissing` naming each missing one. Where Enzyme cannot
  report them (a registered release, older dogfood) it warns once per requester,
  naming the floor, and lets the derivative be prepared. Other backends and
  Julia versions are not checked.
- `_reads_lazy_view_rows(kernel)` says whether a prepared program reads a lazy
  view (`_cell_lazy_view`) at a cell's rows through `_cell_source_rows`, that is,
  takes a `view` of the lazy array itself at those rows. On Julia 1.10 native
  Enzyme can need dogfood repair `const_slot_reloads` for that shape: in a large
  enough program it raises `EnzymeRuntimeActivityError` without it (snag
  `rk-partition-pat-8d339a5f`). The check finds the shape, not the size.

## 0.1.124

- A plate cell reads a slice in place when every call that reads it provably
  only reads it. A row, column or gather passed to a function (`row = A[i, :]`
  then `f(a, row)`, and any `@rkppl` cell `f(a, A[i, :])`, which RKPPL splits
  so) allocated a copy per cell, and native reverse its shadow, so a row read by
  an opaque function was the largest single item of a large field model's
  gradient. Preparation with `exemplars` (`prepare_sampler` and the partition
  and cell queries pass them) now proves from the callee's code that it writes
  nothing derived from the slice, does not return it, and cannot tell a view
  from a copy, and then emits `view`. On a toy model of that shape a gradient
  takes 0.41 to 0.54 of the time, and its bytes stop growing with the row; a
  partition's unit gradient, the path SVI runs, is read in place too. Values are
  the copy's bit for bit. Gradients can differ in the last bit where Enzyme's
  contracted derivative arithmetic (the dogfood default) fuses a multiply-add
  into the parent's shadow, and are identical under strict arithmetic. A callee
  the proof cannot follow keeps its copy, which costs what it cost: a dotted
  call or BLAS over the slice, `sum` or `prod` of it (Base may fold a view in
  another order), a closure capturing it, a callee with a `Vector` method beside
  its generic one. Scan steps, plates nested in a cell, a slice nested in a
  `@kernel` plate's call and a gather of several rows of a value a cell query
  computes only at its rows also keep their copies. `RK_READONLY_SLICES=0` keeps
  every copy, for comparison. See "Slices a cell only reads" in the compiler
  guide.

## 0.1.123

- `prepare_nonallocating`, and through it
  `prepare_sampler(...; nonallocating = true)`, now runs the stable rewrites
  `prepare` runs: a composition such as `log(exp(u))`, `log.(exp.(x))`,
  `log(1 / (1 + exp(-u)))` or a branch arm's `log(s)` of `s = exp(u)` is
  computed in its stable form, inside its buffered steps too. A non-allocating
  kernel's values and ordinary-Reverse gradients change where `exp` overflows
  or underflows, from `NaN` or an infinity to the finite value `prepare` gives,
  and by rounding elsewhere: they now agree with `prepare` bitwise on the four
  PosteriorDB models that differed.
- New: `prepare_nonallocating` takes `simplify`, as `prepare` does;
  `simplify = false` or the project's `simplify` preference keeps the literal
  program. A `PreparedKernel` argument contributes its plan, not its own
  setting.
- A rewritten dotted call (`log.(exp.(x))`) no longer allocates its inner
  function as a `Ref` on each call, in `prepare` too.

## 0.1.122

- A plate over no rows prepares the program the same plate over rows
  prepares, by default (no `branch_arms` setting needed). The pass that caches
  a plate cell's work over bound data per lane at preparation used to leave a
  plate with an empty bound domain as authored, so a binding with no rows (an
  RKPPL `@plate` whose data column is empty, such as a region without spectra)
  prepared another program, another sampler type and another compile than a
  binding with rows. It now rewrites an empty domain as it rewrites a nonempty
  one. It evaluates nothing: the cached per-cell values are empty, and a value
  every cell would share is a typed placeholder that no cell reads. Such a
  value now also has a placeholder when it is an array (a data column a cell
  reads whole gets an empty one of its type) or a tuple or named tuple of
  values that have one; with `branch_arms = :all`, 0.1.119 left the plate as
  authored for these. Values and gradients are unchanged, and a binding with
  rows prepares exactly the program it prepared before. A shared value of
  another type (a struct holding arrays) still keeps the authored plate.
  A branch whose condition no lane varies, such as the support guard of a
  written scale, is decided for a plate over no rows as for one over rows; a
  condition that throws there keeps the plate. A branch its lanes decide still
  prepares a program per arm pattern unless `branch_arms = :all` (0.1.119).

## 0.1.121

- The opt-in generated summed-plate reverse (`with_plate_reverse`, preference
  `plate_reverse = "on"`) no longer returns a wrong gradient. Before, a plate
  program reading an array that another plate filled in place
  (`_plate_similar_output`, then `buf[index] = value`), or an operand Enzyme
  differentiated but the generated reverse did not, got a zero cotangent with
  no error. On a downstream application SH v5 model 798 of 890 gradient coordinates were
  wrong. Its activity analysis now follows in-place writes, and any call
  whose active operands the generated reverse does not cover takes Enzyme's
  ordinary reverse, so a coverage gap costs speed, never correctness. Plate
  programs with more than 32 operands, and lazy cell-broadcast operands
  (`MixedDuplicated`), no longer fail.
- With the stable rewrites (0.1.117, on by default), plates where a rewrite
  fires take the generated reverse again: each `_rk_*_of` helper call is
  expanded into the method its operands select.
- Hoisted cell invariants are swept once after the loop, and a division by
  an invariant multiplies by its hoisted inverse: about 1.17x faster on a
  Gaussian random-intercept plate.

## 0.1.120

- A derivative rule whose data input is a structure (a record or tuple holding
  arrays) differentiates in a planned partition body of
  `_PARTITION_SEPARATE_MIN` or more statements, with either spelling of that
  input: `geometry = nothing`, or a cotangent port that returns `nothing`. The
  wrapper such a body calls its array statements through took its operands as
  one tuple, which hid the structure's constant activity from Enzyme. Reverse
  then failed with `no method matching _accumulate!(::Record, ::Nothing)` for
  the port spelling and `data-only input requires Const` for the declared one,
  and a body with fewer statements passed. The wrapper now has one positional
  method per operand count, and a statement with more than 64 operands stays
  inline. A child kernel prepared for a lazy arm forwarded its operands the same
  way and failed the same way with a rule in its body; it has the same methods
  (snag `derivativerule-r-0d7e245c`).

## 0.1.119

- New, opt-in: `branch_arms = :all`, a `prepare` keyword and the
  `[ReactiveKernels]` preference `branch_arms = "all"` in a project's
  `LocalPreferences.toml` (default `"taken"`, today's behaviour). With it, a
  plate cell's lazy branch whose condition reads bound data keeps one prepared
  program whichever arms the binding's lanes take. Every arm is a plate, over
  no lanes when none takes it, and a domain of no lanes is split too, so data
  whose lanes all take one arm, or that has none, prepares the program a mixed
  binding prepares: an RKPPL censored response with a bound scale keeps one
  sampler type whether its rows are all observed, all censored, mixed or
  absent. An arm without lanes evaluates nothing: it calls no plate program,
  its shared work stays behind the plate's nonempty guard, and its work over
  bound values, such as `log(s)` of a bound scale, is not run at preparation,
  so an invalid value on an arm no lane takes still never throws. An arm of one
  lane splits a nested branch as arms of more lanes or none do. Reassembling a
  pointwise vector whose lanes all took one arm skips the gather. A gradient
  differentiates a plate program over 64 cells or more through its call, so
  its loop vectorizes, and a smaller one inline. Values and gradients are
  unchanged.
- Its cost, measured on a Linux fleet host against 0.1.114: an RKPPL censored response
  over 10 rows, all observed, takes 48 ns per density and 171 ns per sampler
  gradient (31 and 82 ns by default), and over 200 rows 106 and 613 ns (60 and
  482 ns). Over 2000 rows it costs what the default does, and several Normal
  likelihoods over 2000 rows each take 28–33% less per gradient. Every arm is
  compiled: that model's first gradient over 200 rows took 29.5 s (14.7 s).
- This is 0.1.110's change (reverted in 0.1.111), now opt-in on the user's
  decision; by default nothing changes. A condition that reads bound numbers
  alone still selects its arm at preparation, and a bound singleton beside
  live arguments of unknown length (a plate of one row) still prepares its own
  program. With the generated plate reverse on as well (`with_plate_reverse`),
  an eligible program takes its rule either way.
- Fixed: a plate program no longer treats a named-tuple field's or a keyword's
  name as a variable. Since 0.1.113, a body with two or more plates whose cells
  built `(location = m, scale = s)` could raise ``UndefVarError: `location` not
  defined``, as an RKPPL `:observations` query over a ragged plate did.

## 0.1.118

- A number among the operands of a `vcat` that a plate cell or a cell query
  reads (`padded = vcat(frac, 0)`, `padded[row[i]]`) is that number, whichever
  integer it is. The cell took an `Int` for the position of one of the `vcat`'s
  inputs. A value no input holds, such as `0`, failed preparation with a
  `BoundsError`. A value an input holds, such as `1` in `vcat(frac, 1)`, gave
  **wrong values with no error**: that operand read the input again instead of
  the number, and a read past the `vcat`'s end returned a value instead of
  throwing. A cell's values disagreed with the whole program's from 0.1.16,
  when these forms were added, until now. Any other number type was already
  right, and the whole program is unaffected (snag
  `cell-vcat-litera-04f008d6`).

## 0.1.117

- Preparation computes numerically fragile compositions in their stable form:
  `log(exp(x))` as `x`, `log(logistic(x))` as `loglogistic(x)`, `log(1 + x)` as
  `log1p(x)`, `exp(x) - 1` as `expm1(x)`, `log(1 + exp(x))` as `log1pexp(x)`,
  `log(exp(a) + exp(b))` and `log(sum(exp.(x)))` as log-sum-exps,
  `y / exp(x)` as `y * exp(-x)`, and the rest of the table on the compiler page
  ("Stable rewrites"). The written form is finite only while its intermediate
  is representable, and its ordinary reverse forms `0 * Inf = NaN` at the edges:
  `log(exp(u))` at `u < -745` or `u > 709`. The stable form agrees with it to
  within rounding wherever it is finite, and stays finite, with a finite
  derivative, beyond. Errors, lazy branches and non-`Real` operands keep the
  written program, and result types are unchanged. The rewrite applies across
  statements, inside plate cells and inside a cell's lazy-branch arms. A
  sampled positive scale's `exp` and the law's `log(scale)` now meet as `u`,
  and `bernoulli(logistic(η))` is as exact as `bernoulli(; logit = η)`
  (`-20.000000002061153` at η = 20, y = false, where it gave `-20.00000002003398`,
  and `-40.0` at η = 40, where it gave `-Inf`). Results change in their last
  bits wherever a rule fires.
- `prepare`, `prepare!` and `prepare_ad(::KernelSpec, …)` take `simplify`:
  `false` compiles the literal arithmetic, and `nothing` (the default) takes
  the enclosing preparation's setting, else the project preference
  `[ReactiveKernels] simplify`, else `true`. Cached preparations are kept per
  setting.
- Not yet covered: `prepare_nonallocating`, the reactive compiler, the batched
  lowering and `jax_source`, values read per row from a gathered or zipped
  array, and `@traceable` helper bodies. Opaque functions are never rewritten.

## 0.1.116

- A generated reverse for summed plate programs, opt-in: with the
  `plate_reverse` preference set to `"on"`, or inside
  `with_plate_reverse(f)`, a prepared gradient differentiates each summed plate
  program with a reverse generated from the program's own code instead of the
  backend's reverse over its loop. The output adjoint of a sum reaches every
  cell unchanged, so the reverse is one pass over the cells: each cell runs
  forward and then its own reverse sweep, shared values' adjoints accumulate
  across cells, a batched operand's cotangent is added into its shadow at the
  cell (a gathered operand's shadow scatters it), and invariants hoisted above
  the loop are swept once after it. Partials come from DiffRules; lazy branches
  stay lazy. The primal is the program itself, unchanged. A plate the
  generator does not differentiate keeps the backend's reverse;
  `plate_reverse_report(kernel)` names, for each plate program, whether it took
  the generated reverse and otherwise why not.
- New dependency: DiffRules.

## 0.1.115

- A footprint (`partition_footprint`, a cell query's or a partition's) maps
  the reads of a view held in a typed local whose type inference cannot prove,
  such as `x::AbstractVector{Float64} = view(u, 8:15)` of an abstractly typed
  port in a kernel that owns a plate. Assigning the view converts it to the
  declared type; the footprint decides when it is evaluated whether that is the
  view itself (the view already has the type) or a copy, which reads every
  viewed position. Before, any such view counted as a copy, so every reader of
  it read the whole range: a ReactiveKernelsPPL dotted cell latent read every
  index's block in its cell once the cell also read a value computed from
  parameters (snag `dotted-cell-late-3789b8ea`). A declared type the view does
  not have (`head::Vector{Float64} = view(u, 2:4)`) still reads every viewed
  position. Values and gradients are unchanged (`test_view_footprints.jl`).

## 0.1.114

- A plate program (0.1.112) is now only the plate's cell work: its loop, the
  invariants above it and the preparation of the arguments the cells read.
  The body keeps the plate's setup and calls the program only when the domain
  has cells, so a plate over no rows calls none.
- A plate program is called with each operand as an argument of its own
  (`_PlateCall`) instead of one argument tuple per call. Gradients still
  differentiate the plate loops inline.
- On Julia 1.13 a lowered body holding plate programs compares equal to its
  `deepcopy`: a deep copy keeps each plate program, whose expression nothing
  changes once built. Julia 1.13 compares an expression's leaves that are not
  expressions by identity.

## 0.1.113

- A non-allocating kernel (`prepare_nonallocating`, and through it
  ReactiveKernelsPPL's `prepare_sampler(...; nonallocating = true)`) gives more
  array results a buffer of its own, with the same values:
  - the arrays a `@traceable` helper builds when its body is straight-line:
    assignments (`x = value`, `a, b = x, y`), calls run for their effect (an
    argument check) and a final expression. This includes a helper whose own
    result is a number or a tuple, such as a density;
  - each arm of an authored `if`/`elseif`, decomposed into steps that run only
    when that arm is taken;
  - a call with a registered `MutatingFunctions.apply!!` method whose result
    is a tuple holding an array, such as a transformed vector and its
    log-Jacobian. The slot is stored again only when the result's arrays
    change, since storing the tuple in it boxes it;
  - a broadcast that plate cells only index and that is not composed lazily,
    such as `log.(w)` read as `logw[z]`;
  - the gradient of `A + s * I`, which allocated the matrix and its shadow
    on every call.
- Fixed: in a non-allocating kernel, a `@traceable` helper's recorded source
  replaced a more specific plain method of the same function, such as a
  `Float64` specialization, so the kernel computed the generic method's
  result. The source now stands for a call only when its method is the one
  the call dispatches to. `_traceable_source` returns that method's signature
  as a fourth element.

## 0.1.112

- A prepared body with two or more top-level plates runs each plate's loop as
  a program of its own (`_PlateProgram`), which the body calls where the plate
  stood. Compiled into one function, the loops did not vectorize alike: LLVM
  vectorized the first and left the others scalar. An RKPPL model with Normal
  likelihoods over 2000 rows each, measured on a Linux fleet host (Julia 1.10.12), took
  0.22–0.30, 0.69–0.70, 0.96–1.60 and 1.13–1.21 ns per row and likelihood
  with 1, 2, 4 and 8 likelihoods; it now takes 0.20–0.25 at every count.
  Values, gradients, allocations and compile times are unchanged, and a body
  with one plate keeps its loop inline as before. `code_expr` prints each plate
  program in place as `(function (args...) … end)(args...)`. Ordinary AD
  differentiates the body with its plate loops inline: a reverse sweep
  vectorizes nothing, and registered Enzyme refuses a bound array passed beside
  an active value in a plate program's argument tuple. Only `prepare`d bodies
  do this, and only plates that keep no per-cell tables; a `passes` transform
  sees the plates inline.

## 0.1.111

- Reverts 0.1.110. A data-bound plate branch again prepares only the arms its
  lanes take, so a binding whose lanes all take one arm runs its unsplit plate
  again (an RKPPL censored Normal response with a bound scale and every row
  observed: density back to 0.47 µs from 3–4 µs at 2000 rows), and another
  pattern of taken arms again prepares, and compiles, its own program. The
  one-program behaviour returns once split arms keep that speed.

## 0.1.110

- A plate cell's lazy branch whose condition reads bound data keeps one
  prepared program whichever arms the binding's lanes take. Preparation splits
  such a plate into one plate per arm; it used to drop an arm that no lane
  takes and to leave a plate with no lanes unsplit, so data whose lanes all
  took one arm, or that had none, prepared another program and compiled again:
  an RKPPL censored response with a bound scale, for example, whose rows were
  all observed or all at their censoring bound. Every arm is now a plate, over
  no lanes when none takes it, and a domain of no lanes is split too. Such an
  arm evaluates nothing: its shared work stays behind the plate's nonempty
  guard, and its work over bound values, such as `log(s)` of a bound scale, is
  not run at preparation, so an invalid value on an arm no lane takes still
  never throws. An arm of one lane now splits a nested branch as arms of more
  lanes or none do. Values and gradients are unchanged.
- A binding whose lanes all take one arm now runs the program a mixed binding
  runs: the taken arm reads its live arguments through lane indices beside the
  other arm's empty plate, where it used to be one unsplit plate, and its
  first gradient also compiles the arm no lane takes. For an RKPPL censored
  Normal response with a bound scale and every row observed, measured on
  a Linux fleet host (Julia 1.10.12): density 0.47 → 3.2–4.3 µs and gradient
  4.1 → 6.0–8.2 µs at 2000 rows, and `prepare_sampler` with its first gradient
  in a fresh process 14–15 → 32–33 s at 200 rows. Those are what the same
  model with half its rows censored takes, before and after this change
  (13 µs, 32 µs; 31–36 s).
- A condition that reads bound numbers alone still selects its arm at
  preparation, and a bound singleton beside live arguments of unknown length
  (a plate of one row) still prepares its own program.

## 0.1.109

- A partition sum lowered under an owner guard reads a plate its group fills
  under that guard only after the fill. A group of guarded sums (0.1.90)
  places each statement under the guard of what it reads, and moved a name
  under a guard only when the guarded statement assigned it. A plate's buffer
  is allocated before its fill loop, and that loop writes it in place
  (`buffer[i] = v`), so a buffer allocated unguarded and filled under a guard
  stayed unguarded. Its readers then ran before the guarded block, reading
  rows that were never assigned. This hit the local partition derivative
  (`partition_value_and_gradient!(…; shared = false)`) of a model with a
  unit-owned non-centered completion beside a centered shared one, BRM's
  `mi(a) ~ Normal(mu_a, 1)` with `mi(b) ~ LogNormal(0.5, 0.3)`: its primal
  and derivative raised `UndefRefError` in `_cell_joined_rows` (snag
  `cell-joined-rows-1ab77c3c`). An in-place write (an indexed or property
  write, an updating or broadcast assignment, a mutating call) now binds the
  written name as an assignment does, so its readers follow the guarded fill.

## 0.1.108

- A program that calls a child kernel in a generator term, a loop or a lazy arm
  keeps one prepared type across builds. Such a call embeds objects in the
  compiled body: the child's source operations, spliced into the caller's
  source, and a child prepared when its caller is defined, either called under
  the arm or captured by an operation (an object's in-place endpoint such as
  `prepared standardized`). The body's content id reads every field of what it
  embeds, and some fields named the build: an operation's definition token and
  module, and a prepared child's plan, lowered recipes and value ids. A
  generator that evaluates every build in a fresh module, as
  BayesianRegressionModels does, therefore prepared another sampler type for
  every build of the same program and binding, and compiled it again: an downstream
  archive target's sampler, rebuilt with the same binding or another data
  value. The body now embeds an execution copy of each object, of the same
  type: an operation keeps its record, call identity and throw-stripped twin
  with one token and no module, and a prepared child keeps its compiled body
  and tables with an empty plan and recipes and canonical value ids. An object
  that reaches state a call could write (a `Ref`, a cache cell, a `Core.Box`)
  is embedded as before. The plan and `code_expr` keep the original objects. A
  Julia-owned closure (a generator or comprehension body) that holds such
  objects shares its type across builds the same way.

## 0.1.107

- A caller that keeps one `partition_plan` per label can make equal arrays of
  those plans one object: `_intern_partition_plan(pool, plan)` with a pool
  `_PartitionPlanPool()` per preparation (internal, `src/plate_partition.jl`).
  It replaces each array of plain bits that has the content of an array already
  in the pool by that array, through tuples, named tuples, views and broadcast
  extrusions, and keeps the plan's type and values. A plan's `partition_labels`
  is kept as it is, because the planned body compares a label's rows with its
  partition table's own rows by identity; its arrays become the ones the other
  fields share. ReactiveKernelsPPL 0.1.120 interns every plan set it prepares.

## 0.1.106

- A non-allocating kernel (`prepare_nonallocating`, and through it
  ReactiveKernelsPPL's `prepare_sampler(...; nonallocating = true)`) gives more
  array results a buffer of its own instead of allocating them on every call,
  with the same values:
  - `vcat` of vector literals of numbers beside vectors (`vcat([a], [b], v)`),
    the coefficient vector and scan trajectory ReactiveKernelsPPL writes;
  - the unary minus of an array inside a dotted call (`log1pexp.(-u)`), now
    part of the broadcast instead of a negated copy;
  - a `@traceable` helper whose body is one expression, decomposed over its
    arguments as `jax_source` translates it, and functions and constants a
    generated source names by `GlobalRef`;
  - a square dense matrix plus a `UniformScaling` (`K + sigma * I`).

  Its gradient no longer allocates for `vcat` of dense vectors or `copy` of a
  contiguous view: both copy element by element, where native Enzyme reverse
  recorded Base's loops on its tape on every call.
- On Julia 1.13, a non-allocating kernel holding a plate of kernel cells (a scan
  per column, for example) no longer copies itself to the heap on every call:
  832 B per call for a plate of three scans since 0.1.103. The plate now enters
  each cell's body directly. Julia 1.10 was not affected.

## 0.1.105

- Another binding of one program no longer compiles its partition footprint
  kernel again (`partition_footprint`, `partition_footprint_kernel`, and the
  footprints ReactiveKernelsPPL's `prepare_partition` and
  `prepare_partition_sampler` compute at preparation). The footprint lowering
  computed the positions of a read through bound data from this binding's data
  and wrote them into the generated body as a literal: a block's packed range
  when its start or end is a bound number (RKPPL's positions of every block
  after a data-sized one), and the positions of a gather by a bound index. A
  binding with other sizes then had another body and another compile. In one
  process binding an downstream model to four station networks, that body was the only
  model code each later binding compiled, in a preparation that spent 10 to 17 s
  compiling. The body
  now reads those numbers and indices from the kernel's constants table when the
  footprint runs, so every binding shares one body. Footprints are unchanged.
  A footprint restricted to a selection of positions (ReactiveKernelsPPL's
  `partition_footprint_kernel(q; shared = false)`) keeps its literal positions,
  projected onto the selection once, because its body holds the selection
  itself.

## 0.1.104

- `partition_footprint(kernel, args...)` of a kernel prepared from `exemplars`
  takes arguments of other types too (another label type, a view of the point):
  it returns the footprint of the same plan lowered from those arguments' types,
  preparing one footprint kernel per type. Before, such a call threw the
  kernel's exemplar-type `ArgumentError`. `partition_footprint_kernel(kernel)`
  and the kernel itself stay typed for their exemplars. ReactiveKernelsPPL
  0.1.114 prepares its partition kernels from exemplars and relies on this for
  labels of mixed types.

## 0.1.103

- A non-allocating kernel no longer has its own type per preparation.
  `prepare_nonallocating` compiled the kernel's constants, callables and caches
  into its generated body, with a token per preparation so that two kernels never
  shared a slot. Each preparation was then another type and another compile, and
  a bound number's value was a literal of that body. The body now holds code only,
  and each call passes it one reference to the kernel's tables and caches.
  Preparations of one program share one body and one type across the values of a
  bound number, so ReactiveKernelsPPL's `prepare_sampler(...; nonallocating = true)`
  keeps one type, as the ordinary sampler does since 0.1.95. Each kernel still
  owns its slots, and a `deepcopy` now owns its own; it used to share them with
  the original through the body.
- Another preparation of such a program no longer compiles its primal, which took
  1.1 s per preparation on 12 gather blocks and 8.4 s on 48. The density reads
  bound numbers at run time instead of as literals. Against the old body, in one
  process at one load, a gather or regression with a bound scale took 1.05 to 1.24
  times as long at 120 and 2000 rows, a gather with a sampled scale 1.02 to 1.06
  times, and bound priors, group plates and scans 0.58 to 1.02 times; every case
  stayed faster than the ordinary kernel. A plate
  of array cells, whose body Julia does not inline, costs 117 ns per call against
  67 ns.

## 0.1.102

- A partition sampler or query with a cached shared prefix (`partitioned=`)
  keeps a plate read through a type guard at each partition's rows. One example
  is a per-state field plate whose cells call an opaque helper over parameter
  arrays, read as `eltype(cells) <: Real ? cells : throw(...)` (the guard
  BayesianRegressionModels writes for an offset of a plate output). The split
  had decided the guard from the declared packed type `AbstractVector{Float64}`.
  Over that type the helper infers `Any`, so the guard kept no arm, and the
  plate, the guard and everything after them were lifted into the prefix. Every
  partition gradient then pulled back through all of the plate's cells. The
  split now decides this for a dense `Vector{Float64}` point, the type these
  queries are prepared with. Its prefix and residual keep the branch, so each
  point type they are prepared for proves its own arm. Values and gradients are
  unchanged. A unit's gradient now costs its own rows, not the whole plate.

## 0.1.101

- A read-only gather of a `Vector` by a `Vector{Int}` (`_readonly_gather`, which
  RKPPL's `theta[child[j]]` in a dotted plate cell reaches) no longer runs
  `Base.view`'s alias check, as a gather of a packed slice already did not. The
  result type is unchanged, and the gather still checks bounds. On a ragged
  nested plate over a computed parameter, such as a non-centered PosteriorDB
  Bones with `theta = 36 .* z`, value and gradient took 1.37 to 1.39 times the
  hand-written loop on Julia 1.12 and 1.13, and now take about the same as it.
  Julia 1.10 is unchanged, and so are values and gradients.

## 0.1.100

- `PartitionLocalityError` and the `locality = :warn` warning name the route for
  a value that reads only shared parameters: `partitioned` in the queries of
  ReactiveKernelsPPL 0.1.111, or `partitioned = :none` when partitions own no
  parameter. The refusal also says that `locality = :warn` computes such a value
  again for every cell or partition, instead of offering it as the only way on.

## 0.1.99

- Building one program twice in a process, as a generator does whenever it
  evaluates its definition again, gives the types the first build gave, so the
  second build compiles nothing more. `@kernel` named what the author left
  unnamed (a lifted cell invariant, a computed endpoint binding, a plate's
  computed argument) with `gensym`, whose counter moves on between builds, and
  those names reach types: a split recipe carries its ports in its type, an
  endpoint call its signature. Each build then had new types, and every reader
  of them compiled again. A generated name is now a function of the definition
  and of its position in the expansion, in the shape of a `gensym`. A source
  operation's provenance token is a field of its key instead of a type
  parameter. A bound plate's axes and a child snapshot's values no longer
  follow value-id order, which differs between builds.
- Two definitions of one source still stay two computations, and a binding
  from another program is still refused. Values and gradients are unchanged.

## 0.1.98

- A plate cell whose lazy branch is decided by bound data, such as a response
  density under `noise > 0 ? normal(mu, noise).logpdf(y) : -Inf` with `noise` and
  `y` bound, runs its arm's work over bound values at preparation instead of on
  every lane. `log(noise)` is one value of the binding, read at run time, and
  `log(y)` one value per lane, so a known scale costs no more per call than a
  sampled one. An arm's work over literals that the compiler does not fold, such
  as a written Student-t's `logbeta`, moves the same way. Gradients are unchanged,
  and values agree up to the rounding of a loop that now vectorizes. An invalid
  bound scale still takes the fallback arm without evaluating the other.
- This removes the per-row `log(scale)` that 0.1.95's entry describes. On its 12
  blocks of 2000 rows the gradient falls from 291 to 126 us and the density from
  203 to 57 us, in one process at one load.

## 0.1.97

- A range of scalars (`lo:hi`) inside a larger expression is no longer split
  out as a cached partial-evaluation value: constructing it costs no more
  than the arithmetic already kept inline. `view(A, lo:hi)` with `lo` and
  `hi` bound data therefore keeps its range-view row form, and partition
  footprints, shared-prefix read sets and cell shapes resolve its bound
  endpoints exactly as literal ones.
- `reshape(v, n, k)` with every dimension an input now has the same row form
  as `reshape(v, n, 2)`: a cell reads only the packed positions its own rows
  hold. A bare call of inputs alone used to be computed whole.
  ReactiveKernelsPPL 0.1.108 reads its packed blocks both ways.
- A plate operand inferred as `Union{}`, as the cell of an empty plate can be, no
  longer raises `Tuple field type cannot be Union{}` while typing the plate's
  output: the plate's region validates its axis, as for an unknown operand.

## 0.1.96

- A destructuring outside a plate whose right-hand side holds a data-only part or
  an index or sum boundary, such as `(s, q) = f(exp.(x), a)` under `bound = (; x)`
  or `(P, w) = f(t, modes[1])` in a model passed to `prepare_cell_factors`, no
  longer fails with `ArgumentError: Tuple contains 2 elements, must contain
  exactly 1 element`. It splits as a statement with one name does: the data-only
  part runs once per binding, a sum over gathered rows becomes a cell reduction,
  and the call still runs once per evaluation and binds every name.

## 0.1.95

- A bound number's value no longer changes a prepared derivative's type.
  `prepare_ad` rewrites the generated body when a bound value is a tuple or a
  record holding arrays, and that rewrite spelled every bound number in it: a
  scalar beside that value, and the value's own numeric leaves. Each value was
  then another generated function, so another type and a new compile of the
  whole derivative. Numbers, and pointer-free immutables that hold them (a range,
  a scale), now cross as hidden operands like the arrays do. Values and
  derivatives are unchanged. A leaf that holds pointers but no array (a `Ref`, a
  `String`) stays a literal of the rebuild.
- A program that took that rewrite no longer has those numbers folded into its
  compiled derivative, so its gradient computes what they had folded away. A
  bound response scale then computes `log(scale)` on every row in the gradient,
  as it already did in the primal and in every program without the rewrite. On
  12 blocks of 2000 rows a gradient took 113 us with the numbers in the body and
  271 us without them, at one load in one process. Bound prior numbers, which
  run above their loop, cost about 6 percent. Lifting that work out of the loop
  is tracked by snag `bound-response-s-9739d33d`.

## 0.1.94

- A cell or partition query of a tuple-valued plate whose readers read different
  entries runs each of the plate's statements only at rows where one of those
  entries is read, still once per row. A label that reads one entry neither
  computes nor reads what only another entry needs, so `partition_footprint` and
  `partition_separability` no longer report those coordinates for it. Values are
  unchanged.

## 0.1.93

- `prepare` with `bound=` data no longer fails with a `MethodError` (`Cannot
  convert` a tuple to `Int64`) when a data-only computation under two guards of
  a plate cell throws, such as `sqrt(d)` for a negative `d` in an arm of an
  inlined endpoint. The computation stays under both guards, as authored. The
  failure came from 0.1.88's typed sets for nested-arm speculation.

## 0.1.92

- In a partition over several plates lowered with one cell emitter, work that
  only some of the plates read runs when one of those plates has a cell with
  the label: a whole value shared by two plates that both have no cell for the
  label is neither computed nor read, as one only a single plate reads already
  was (0.1.90).

## 0.1.91

- `partition_plan_kernel(kernel)` and `partition_plan(kernel, …)` lower a
  label's plan from the argument types `kernel` was prepared with (its
  exemplars, `nothing` at the plan port), as `prepare` lowered the kernel. A
  kernel prepared from exemplars types its plan port by that lowering, while
  the plan kernel lowered without those types and could compute a plan with
  other fields, which the kernel then refused (`this kernel was prepared from
  exemplar argument types …`). RKPPL's `prepare_partition` and
  `prepare_partition_sampler` with `partitioned` (a shared prefix) failed this
  way on a joint vector observation cell, such as `y[i] ~ MvNormal(…)` in an
  `@plate for` loop. Kernels prepared without exemplars are unchanged.

## 0.1.90

- A partition sum that shares a computed value with the other sums of its
  partition (so they lower with one cell emitter) and has no cell with the
  label now computes and reads none of its own work: whole values only it
  reads, the rows of values only it reads, and its plate run under its
  nonempty-row guard, and the sum is zero otherwise, as for a partition sum
  lowered alone. Before, an empty sum in such a group still evaluated that
  work, so the label's footprint held coordinates only the sum's other labels
  read (`partition_separability` then refused them, for example RKPPL
  `prepare_partition` over several observations with one observation absent
  from a unit), and invalid values there (a negative `log` argument) failed the
  label. Values the sums share are still computed once, at the union of their
  rows, and row bookkeeping that reads only the label and bound data stays in a
  partition's plan. A partition sum with a separability rule also guards
  whole work that reads only scalars of the ruled port (`u[7]`).

## 0.1.89

- Composed cell broadcasts read direct row-slice operands in place, including
  rows of producer windows, without changing ordinary slice ownership or
  dispatch. Planned partitions retain only the selected rows of bound dense
  operands, preserving their view types and axes, so ordinary reverse calls
  do not allocate shadows of an unselected parent panel. Lazy cell-view
  construction stays visible to its readers across planned array operations.
  Contiguous window gathers check the window span once before their row loop.
  Shared-prefix splitting keeps parameter views in the residual when their
  readers need only selected rows, avoiding whole-block derivative frontiers.

## 0.1.88

- A plate nested in another plate's cell decides a lazy branch whose condition
  reads only a number that its cell received from the outer plate (an element
  of a `Vector{Float64}` or `BitVector` operand, for example) once per outer
  cell, as a top-level plate already does for a shared condition, instead of
  in every nested cell. RKPPL's support guards on a ragged observation group
  (valid cutpoints, positive discrimination) now leave the nested cell loop.
  Values, ordinary derivatives, laziness and empty-domain behaviour are
  unchanged.
- Binding a guarded arm of a nested cell whose speculation excludes nothing no
  longer fails with a `MethodError` (`_partial_split_recipes` and a
  `Set{Union{}}`) on Julia 1.13; RKPPL's group-indexed `Ref` cutpoints with a
  cumulative or stopping-ratio ordinal prepare again.

## 0.1.87

- A kernel prepared from a module that replaced another module at the same
  path (a REPL or test file `include`d again, `include_string`, re-evaluating
  a submodule of a package) runs its own module's functions. Before, it could
  run the code compiled for the replaced module, including a package image's
  program for it, so an edited definition silently kept its old behaviour.
  Kernels of the replaced module keep running that module's code.

## 0.1.86

- Position-batched readers read a slice that is directly an operand of a dotted
  call (`a .* x[k]`, `f.(x[k])`) in place inside the fused broadcast instead of
  copying it into a lane slot first, and a `vcat` of numbers and dense vectors
  in a position residual (`vcat(0.0, v[rows])`) fills a lane slot instead of
  allocating at every cell and position. A lane slice checks its indices once.
  Values, element types and errors are unchanged.

## 0.1.85

- A planned partition's array statement that takes a type or a function
  argument (for example the output allocation `similar(marker, T, axes)`)
  is compiled for that exact type or function behind the statement wrapper,
  instead of dispatching at run time. Preparing such a program no longer
  warns that `_partition_array_call` is not type stable. Values are unchanged.

## 0.1.84

- Fixed selections prepared by frontends can pass precomputed partition rows
  without allocating and scanning a key for every unselected plate cell.
  Partition domain checks and ordinary native evaluation are unchanged.

## 0.1.83

- Plate-cell and producer-window footprints follow visible gathers inside
  scalar generator sums with `init`, including views, data-only index helpers,
  nested sums and filters. Direct scalar captures also request only the needed
  rows of eligible producers, including copying packed-parameter slices.
  Shape-based views retain their storage identity. Index programs keep runtime
  loops, the authored callback and ordinary Reverse; unproved or lazy reads
  retain conservative footprints.

## 0.1.82

- Partial evaluation preserves fusion between live dotted subexpressions while
  retaining cached data-only operands. Position-batched borrowed readers of
  indexed ragged vector cells reuse their cell buffers without allocating a
  temporary vector per cell and position, including with bound data. Source
  that requires lexical captures keeps its existing closure path.

## 0.1.81

- Multi-worker `NativeScheduling` calls also schedule materialized data-only
  prefix plates within their worker budget. Equal cells share one result per
  call across workers; changed inputs are recomputed on later calls. Prefix
  tasks join before position workers begin. Scalar dependencies, reductions,
  scans and one-worker calls keep their native order.

## 0.1.80

- Lazy plate arms retain complete positional single-output child graphs over
  named ports. Their shared recipes can run once within the selected arm,
  including after binding its condition, while empty and untaken arms remain
  unevaluated.

## 0.1.79

- Bound preparation can reuse data-only prefix results in a frontend-owned
  binding store, including intermediate results and split data subexpressions.
  The shared compilation caches retain no binding's values. Ordinary core
  `prepare(...; bound)` calls keep their per-preparation behavior.

## 0.1.78

- `derivative_rule` accepts literal `nothing` entries in its `directions` and
  `cotangents` mappings to declare data-only inputs, including structured data.
  Every input must still be named, and both branches must agree on data-only
  positions. No dummy graph direction or cotangent output is needed. Forward
  cuts take directions only for differentiable inputs; reverse activity masks
  keep the original input positions and reject data-only bits. Enzyme skips
  directions for `Const` data and rejects active data; ChainRules pullbacks
  return `NoTangent()` at data positions.
- Batched reverse accumulation through generated vector rules no longer hits
  an ambiguous method at the end of the argument tuple.

## 0.1.77

- A cell or partition of a product over a bound sparse factor, `L * eta` with `L`
  a `SparseMatrixCSC` bound as data and `eta` a dense vector or matrix, reads
  `eta` only at the columns the rows store. It computes `eta` at those rows and
  its footprint holds them, instead of the whole operand; values equal the
  authored sparse product exactly, and the rows are indexed once, when the data
  is bound, so a cell costs its own stored entries. A dense factor's numeric zeros
  still remove no read. The product must be a statement of its own: inside a larger
  expression it still reads `eta` whole. Needs `SparseArrays` loaded, as a bound
  sparse matrix does.
- `partition_footprint` reads a view or a read nested in a larger expression at
  its literal positions, as in `tanh.(view(u, 2:3:8))` or `exp(u[3])`. It used to
  report the whole port, which hid every other precise read of it: one stacked LKJ
  edge made a stratified group effect's cells report every subject's coordinates.
  A shared-prefix split reads such a recipe the same way.

## 0.1.76

- Internal support for ReactiveKernelsPPL 0.1.84's handling of a sum whose
  summands read another sum (`_cell_factor_nesting`, `_cell_factor_sum_cell!`,
  `_CellFactorSumRead`). No public API changes.

## 0.1.75

- Cells that read one shared plate compute it once. A partition over several
  plates (`plate_partition`), or several `plate_cell`s at one position, that
  read the same plate at their cells (an `@plate for` cell observed twice)
  now compute that plate, and every value computed at rows, once at the union
  of the rows they read, as the whole kernel computes it once per cell.
  Earlier versions copied the shared plate into each reading cell and gave
  each cell its own row computations, so one unit's partition over two
  observations ran the shared cell body twice. A shared plate whose rows
  cannot be computed this way is still copied into each cell, so locality is
  unchanged.

## 0.1.74

- A dotted expression whose operand is a number computed from literals and named
  constants, `sigma .* (rho .* sqrt(2pi)) .^ (1 / 2)`, now has a row form, so a
  strict cell computes it at its rows. A parameter-free call that returns an
  array keeps no row form.
- A package can give its own function a row form with
  `_cell_row_method(::typeof(f)) = (; at, rows, dims)` (the compiler page,
  "Locality: named, not silent"). ReactiveKernelsPPL 0.1.83 requires it.

## 0.1.73

- A cell reads one element of a computed matrix at its row. `b[q, 2]` in a plate
  body, with `q` the element of a batched integer argument and every later index
  a literal position or `:`, now computes `b` at the rows `q` selects when `b`
  has a row form, as `v[q]` and `M[q, :]` already did. So does a top-level
  literal read such as `b[1, 2]`. `b = z * F` then reads only those rows of `z`,
  in strict cell queries and in cell factors, whose flattened bodies used to
  refuse this read.
- A scalar read keeps its row demand when binding data splits its expression.
  Binding hoists `paths[p]` out of `exp(a[p]) .* paths[p]` and leaves `exp(a[p])`
  as one closure, which read `a` whole. A cell factor prepared with `partitioned`
  refused it as a value of unknown type before ReactiveKernelsPPL 0.1.80, and
  computed `a` whole in every term from that release until this one.
- A footprint of a matrix port read as `X[q, :]` or `X[q, 2]` in a cell reports
  the positions of those rows. It used to report the rows' indices as linear
  positions, which missed the later columns.
- **Breaking:** under `locality = :error`, a matrix with no row form read this
  way is now refused by name, as `v[q]` of such a value already was. It used to
  count as read whole legitimately, and every cell computed it whole. Give it a
  row form, compute it from shared coordinates only and declare the others
  `partitioned`, or pass `locality = :warn`.

## 0.1.72

- Equal plate cells also share a value computed by a plate that reads data
  alone, in a position-batched reader's prefix and in `bound=` preparation. A
  design in a plate of its own ran once per cell, kept one copy per cell, and a
  plate reading it hashed the whole design for every cell. It now runs once per
  distinct input and keeps one copy. The plate's cell values are one object per
  equal group, as a moved cell value's already are. A plate the caller receives
  keeps one array per cell, and a plate of Base arithmetic keeps its loop.
- A shared call compares its arguments by identity first, then by value when
  their objects are new, so it hashes each distinct object at most once however
  many cells hold it. A call of a package's function now also shares equal values
  in different objects. Each subject's rows of a data column are different indices,
  so equal subjects hold equal values in fresh objects: such a call ran once per
  subject and now runs once per distinct input. An expression of Base's functions
  over a value equal cells usually hold as one object still compares by identity
  alone.
- A field read `x.name` bound to its own name in a plate cell no longer keys the
  whole record.

## 0.1.71

- A code finding of the type-stability check now names where its statement was
  written: under the statement, one `at name @ file:line` line per frame,
  innermost first, including the functions it was inlined from and the macro
  expansions between them. The warning and `TypeInstabilityError` print the same
  text. Before, an instability in a helper inlined into the prepared program was
  reported as "the prepared program's entry call" with only an SSA index and the
  statement. The warning's once-per-process key now includes the location, so
  the same statement written elsewhere warns again.

## 0.1.70

- Per-position helpers gain row forms for more shapes. A matrix is a position
  argument over its first axis (`x[g, d]`, with `axes(x, 1)` or
  `1:size(x, 1)`); a `zeros`/`ones` result may be read and written at its own
  row any number of times; a prologue may compute values from arguments passed
  whole (`L * reshape(z, k, :)`); and each arm of a branch may write the row, as
  long as every path writes it exactly once. `vec(x)` of a value with rows reads
  only the rows of `x` its positions lie in.
- A helper's row may hand a whole array to a closure it builds or to a helper
  with one applicable method, when that code only indexes it
  (`sum(w[t] * cs[ix[t]] for t in eachindex(ix))`). A row that reduces or
  iterates the array stays without a row form.
- A `view(A, lo:hi)` of an input that one reader reads whole and another at rows
  counts as an input, since it builds no elements. `A[lo:hi]` copies and stays a
  strict-locality violation.
- A cell's outlining also uses the strict split boundaries when the ordinary ones
  hold nothing, so `sd .* (z .- total / n)` has a row form on the cell-query path.

## 0.1.69

- **Breaking:** `plate_partition` refuses a key whose length differs from its
  plate's cell count, with an `ArgumentError` naming the key and both counts. A
  shorter key used to be accepted: the cells past its end belonged to no
  partition, so the labels no longer summed to the plate. A longer key used to
  raise a `BoundsError` only for a label holding a position past the end. A
  partition prepared with its label bound is not checked, because binding the
  label folds the rows the check reads.

## 0.1.68

- `plate_partition`'s `by` accepts the pairs its docstring promises: one
  `plate => key` pair or a collection of such pairs (a vector, a tuple, a
  generator), besides one name, a named tuple and a dictionary. A vector or
  tuple of pairs used to be read by position and refused as giving no key, and
  a single pair raised a `MethodError`. Any other `by`, such as a vector of
  names, raises an `ArgumentError` that names the accepted spellings, as does
  a `by` that gives no key for a named plate; a plate given two different keys
  raises an `ArgumentError` naming both.

## 0.1.67

- Footprints follow reads through views: a view contributes the parent
  positions its readers read, including views whose indices read the parent's
  shape. A typed local that converts a view into a copy still reads every
  viewed position. Inside a plate cell, a shared array read through views and
  argument-returning shape checks is read at the positions the cell's
  selections reach, so a strict cell that selects entries of its own block
  reports those positions only. Gathers inside one compound expression
  (`w .* v[I]`) count as reads of the gathered positions.
- A cell reads a field of existing storage at its rows: a named tuple's
  vector field, or a field of a concrete struct whose `getproperty` is
  Base's `getfield` fallback (`rows[i].weight1`). A computed property keeps
  its whole-value path.
- A package's argument-returning check with a validator
  (`_checked_alias_validator`) passes its argument's rows to a strict cell
  and validates the whole argument once from its type and axes. `view(v, I)`
  of a vector reads a cell window's rows as a gather does.

## 0.1.66

- Compute per-position helpers at a cell's rows. Comprehensions and `map` over
  `eachindex`, `axes(x, 1)`, `1:length`, `enumerate` or `zip`, and loops that
  build one row per position by a single `push!` or `out[g] =`, are proved from
  lowered code. Arrays a row only indexes elsewhere (`field[ix]`) are passed
  whole; cross-row or carried work, including a whole-array reduction in a
  row, keeps the existing locality checks.
- In a strict cell factor, an index into one cell's own value (`row[hour]` of
  `row = air[traj]`) reads that value instead of demanding its rows, so outer
  factors of per-trajectory rows agree with cell queries.

## 0.1.65

- `deepcopy` of a graph, plan, prepared or vectorized kernel (any object
  holding a generated program) now succeeds when a recipe's authored source,
  or a generated program that inlines it, holds a module as a literal value, as
  ReactiveKernelsPPL's rebuilt law arguments do (`Core.GlobalRef(<module>,
  :name)`). The copy owns its expressions and shares the modules in them, as
  it already shared a source operation's module. Previously the copy failed
  with `deepcopy of Modules not supported`.

## 0.1.64

- Apply an elementwise dotted call over an expanding gather by a cached index,
  `f.(x[k])`, before the gather: under `bound=` and in position readers'
  per-cell prefixes, a cell whose index reads every element of `x`'s first
  `m` and is longer than `m` evaluates `f.(view(x, 1:m))[k]`. Values are
  unchanged bit for bit and `f` runs on no element the authored form leaves
  unread; reverse-mode derivatives agree up to floating-point rounding where
  an index repeats. See "Elementwise calls over a data-indexed gather" in
  `docs/src/compiler.md` at revision `4d462ef4170948f2e77e3fa80cda5be5c2b6dc02`,
  before the documentation rewrite removed that page.

## 0.1.63

- Keep a shared-prefix cut's input types when preparing cell factors with
  `partitioned`. A cell's per-index reads of earlier plates (`loc[i]`) are
  then scalar reads, as without the cut, instead of a group sum whose rows are
  the cell's own position; genuinely gathered sums prepare strict summands.
  Factor discovery no longer takes a scalar position as a sum's row labels.

## 0.1.62

- Carry row demand through a selected array-valued producer cell, preserving
  both its outer index and the requested inner rows under strict locality.
  Locality reports and footprint kernels retain a prepared kernel's exemplar
  type evidence and call contract, preserving the ignored plan argument.

## 0.1.61

- Supply compact Gaussian marginal, conditional and replacement algebra for
  selective carried inference. Diagonal plus bounded-rank covariance keeps
  storage linear in dimension and supports ordinary native derivatives.

## 0.1.60

- Evaluate binary ordinary array addition and subtraction at requested rows
  when Base arithmetic over standard numeric arrays is proved, including
  transparent forwarding helpers. Preserve full-array shape checks and
  guard the original operand types before applying the local row form.
- Use typed row forms when discovering a scalar cell's sum factors, so
  gathered operands combined with ordinary addition retain their row labels.

## 0.1.59

- Treat the Boolean `!` operator as a pure endpoint call, rather than a
  mutating method whose name ends in `!`. This permits lazy support guards
  in composed distribution moment graphs.

## 0.1.58

- Support local packed-coordinate footprint projection in RKPPL cell queries.
  Footprint lowering can omit shared frontier ports and intersect constant
  reads before expanding them, avoiding shared-block enumeration per cell.
  Ordinary full structural footprints retain their existing semantics.

## 0.1.57

- Constructed RK object endpoints accept plate-local method arguments, as
  their constructor arguments already do. A call such as
  `normal(mu, sigma).logpdf(transformed)` may read `transformed` computed in
  that cell, retaining its graph, lazy branches and native reverse derivatives.
- Endpoint constructor and method arguments also recognize local assignments
  inside lazy branch blocks, preserving their evaluation within the guard.

## 0.1.56

- Derive finite scalar recurrences from recorded `@traceable` vector helpers
  for streaming consumers. Retain the original arithmetic, lazy branches,
  output conversion and ordinary derivatives without executing the helper
  during preparation or unrolling its data-dependent loop.

## 0.1.55

- Compose shared upstream plates into selected consumers with independent
  index ports. Each consumer evaluates only its selected cells, including
  different row selections, while whole-plate queries retain their boundary.

## 0.1.54

- Add `prepare_ad_accumulator`, `ad_accumulator_storage` and `ad_accumulate!`
  for additive gradients of scalar directional contractions. Directions can
  cover a subset of the active boundary while the result includes all mixed
  derivatives. Native reverse Enzyme writes into supplied cotangent storage
  without clearing or copying large shared operands between contributions.
- Preserve selected shared-prefix cuts when discovering cell sum factors.

## 0.1.53

- Recover row locality through ordinary per-index helper comprehensions and
  straight-line wrappers. Selected cells retain their gathered-coordinate
  reads, including scalar operations and array-valued element helpers, using
  runtime loops and ordinary native derivatives. Analysis executes no helper
  and retains locality checks for cross-row or unproved helper bodies.

## 0.1.52

- Discover cell sums through typed identity assignments that already satisfy
  their declaration, allowing earlier reduction plates to compose with their
  consuming cells. Assignments that can convert the value remain in the graph.
  Preserve a standard plate buffer's known rank when its element type is
  unknown, so chained plates can prove an abstract array declaration redundant.

## 0.1.51

- Carry exact exemplar argument types through selected-cell locality analysis,
  retaining narrower inferred types at abstract ports. Scalar plate collectors
  can then preserve locality through ordinary Julia helper calls.
- Preserve lazy guarded reads of captured arrays while constructing selected
  row windows. Inactive invalid indices request no rows; an active invalid
  read still raises its bounds error in the authored cell body.

## 0.1.50

- Keep repeated gathers from different columns of one source local to the
  requested cells. Gather shape analysis now retains each pattern of surviving
  axes instead of requiring identical trailing indices. Dotted predictors such
  as `B[I, 1] .* x .+ B[I, 2] .* z` preserve locality through packed views,
  reshapes and matrix products, including when data is bound.
- Preserve the row form of `view(A, I)` when binding precomputes an integer
  range into an input. The same integer-index checks as ordinary gathers apply.

## 0.1.49

- Preserve a visible lazy branch's selected shape and row form when concrete
  input types prove its condition. A scalar plate passed through a collector
  such as `eltype(cells) <: Number ? cells : reduce(vcat, cells)` retains
  strict selected-row locality through a following broadcast offset, with
  ordinary native Reverse derivatives. Analysis executes no condition or arm;
  runtime and effectful conditions retain their authored behavior.

## 0.1.48

- Preserve strict row locality when splitting shared partition prefixes.
  Row-capable gathers and broadcasts stay in the residual; opaque shared
  producers become cached inputs. Literal parameter slices remain eligible
  for the shared boundary. Preserve inferred numeric element types and ranks
  at the new boundary, including when a cached view becomes an owned copy.
- Include selected lowered-plan producers in AD activity reachability, so
  outlined active outputs retain their derivatives even when their recipes
  are absent from the source graph.
- Compute array-output pullbacks through the seeded inner product. Returned
  views over read-only array wrappers no longer require a writable output
  shadow; ordinary reverse and forward AD retain the same primal graph.


## 0.1.47

- Preserve field dependencies when factoring a cell that shares array-valued
  tuple outputs between observations. Literal reads of an unconverted tuple
  forward its individual fields; selecting an existing ragged input remains
  an input read. Strict factor queries retain local packed-coordinate reads
  and ordinary Reverse derivatives for censored ragged observations.
- Retain numeric element types through a shared transposed broadcast such as
  `transpose(scale .* L)`, so downstream scalar ratios remain recognizable
  as scalars during strict cell preparation. Matrix transposes still require
  the original whole shared operand and acquire no row-local implementation.

## 0.1.46

- Keep cell capture reads local through a scan's unchanged shared arguments.
  A scan reading `sigma[rows[i]]` inside subject cell `i` now computes
  row-wise sigma producers at that subject's rows, with the same structural
  footprint and ordinary native Reverse derivatives. Bound indices and known
  shapes must prove the reads valid, since an empty scan executes no steps.
  Unknown or invalid proofs retain whole captures; scan carry, history and
  iterated elements are not treated as unchanged cell indices. This repairs
  foreign sigma-effect reads in BRM's grouped AR1 likelihood without changing
  its model (`prepare-a-strict-3790e275`).

## 0.1.45

- Row forms for the grouped field BayesianRegressionModels emits for
  `hsgp(x; by = g)`: a reduction over the axes other than the first
  (`sum(X; dims = 2)`, also `prod`, `maximum`, `minimum`; alone, under `vec`
  or under `dropdims`) whose operand is an input or a broadcast operand, a
  gather `A[I, :]` reading whole rows of its source, and `transpose(w)` /
  `adjoint(w)` / `w'` of a vector as a broadcast operand or alone. A plate cell
  or partition reading `vec(sum(PHI .* scaled_z[g, :]; dims = 2))` with
  `scaled_z = z .* transpose(weights)` now computes the field at its rows
  only, with ordinary native Reverse derivatives and a row footprint, instead
  of refusing it under `locality = :error` (`PartitionLocalityError`, "its
  producer `vec(sum(PHI .* rows; dims = 2))` has no row form"; snag
  `run-brm-s-full-g-2dc0667a`). A `vec` that would interleave rows is refused
  as `:operands` when the operand's rank is known, else checked by the window.

## 0.1.44

- Keep cell footprints precise through retained lazy branches when bound
  index data proves both arms' capture reads in range. Direct matrix reads,
  named gathered columns and shared ragged index vectors use the existing
  row windows; structural supports union both arms while arithmetic stays
  lazy. Unknown or invalid index proofs retain conservative whole-capture
  reads, preserving inactive-error safety and ordinary derivatives.

## 0.1.43

- Preserve all row requests when separate cell expressions read a shared
  predictor through `vec` aliases of index arrays. Named summands followed
  by another gather now compute both row sets, including overlaps, repeated
  and empty rows. Values, ordinary Reverse derivatives and structural
  footprints retain the authored computation without traversing other rows.

## 0.1.42

- Provide the shared-prefix partition split used by ReactiveKernelsPPL.
  Structural reads of declared shared coordinates determine the cut;
  selected producers and multi-output ownership are preserved. Intermediates
  remain live inputs to the residual, allowing their cotangents to flow
  through a separate generic pullback.

## 0.1.41

- Add cold graph projection for incremental execution of authored finite
  `scan` providers. The generated transition calls their original concrete
  step kernels; pointwise work stays pointwise and whole-history operations
  are rejected. ReactiveKernelsPPL uses this to derive streaming transitions
  from ordinary provider graphs.

## 0.1.40

- Strict cells and partitions preserve ordinary scalar indexed expressions,
  including `w = exp.(a[1])` and `shift = a[2] .- a[1]`. Their vector
  producers compute the indexed rows alongside the observation's row demand.
  Shared type analysis retains array rank and recognizes inferred scalar
  shapes; partial evaluation preserves the source companions needed for
  subsequent row lowering. Footprints and native Reverse follow the same
  generated program, without author annotations.

## 0.1.39

- Preserve scalar vector reads when decomposing cell factors. Direct reads
  such as `eta[anchor[k]]` alongside sums retain row demand through the
  predictor, so outer values, coordinate footprints and derivatives do not
  traverse all latent levels. Bracket and `getindex` spellings, including
  literal indices, share the existing cell lowering and bounds checks.

## 0.1.38

- Track visible kernel inputs needed for output metadata as well as plate
  domains. Data-only array operands of concatenations and gathers can bind
  before shape analysis, preserving row-local composition when those arrays
  come from a tuple-valued helper. Shared plate captures retain their usual
  preparation staging; dependency analysis executes no recipes.

## 0.1.37

- Track which visible `KernelSpec` inputs determine authored-plate domains,
  including domains computed by earlier graph recipes. RKPPL can bind their
  data-only definitions before output-shape analysis. Dependency analysis
  executes no recipes, and authored plate loops remain runtime loops.

## 0.1.36

- A plan holds every value computed from the bound data and the label alone:
  the index bookkeeping and label-constant data (a data column's rows, a
  design block's rows and their `hcat`), computed once per label by pure
  operations (sources, plain functions, partition ops; plates, scans and
  cells stay in the body); never a value computed from an unbound port, its
  alias, a type the body computes, or a value the body writes into.
- `plate_partition(…; plan_constant = (:port, …))` names HAVE ports whose
  values are constant per label, which the plan may read; a lazy view of
  inputs serves its rows from its parts through its own
  `_cell_lazy_rows(op, inputs, rows, bind, constant)` method:
  ReactiveKernelsPPL's compact overlay reads its active vector at slots
  planned per label instead of a slot load and a branch per element.
- Planned partitions use ordinary Enzyme Reverse. Enzyme dogfood from
  `1280e6ee` repairs constant plan fields; grouped compact partitions on
  Julia 1.10 also need `a6458e9c` (snag `static-reverse-g-173719b3`).
  Registered 0.13.216 has the upstream activity-analysis defects; runtime
  activity is not an accepted remedy.
- Plan splitting preserves indexed/property writes, writes through aliases,
  mutating calls and repeated assignments in the evaluation body. Empty and
  nonempty plate portions share one plan type rather than exporting the
  final loop state (`nothing` or a `CartesianIndex`). Reusing a
  plan with another label throws `ArgumentError` instead of silently returning
  the original label's value.


## 0.1.35

- Propagate shape facts through a visible `KernelSpec`'s recipes, including
  authored plates, without executing its cells or opaque Julia helpers.
  RKPPL can preserve the row axis of a grouped plate output through a
  broadcast column, concatenated design, matrix product and offset, so a
  strict observation cell computes only its owning group. Numerical
  transfer rules remain in OutputSignatures; partial graph facts do not
  authorize numerical substitutions.

## 0.1.34

- Bound preparation caches shared data-only scalar work from nested plate
  cells, including pure expressions inside lazy branch arms. A speculative
  read that throws or produces a nonfinite floating-point value stays under
  its original loop and branch, so empty groups and inactive invalid inputs
  keep their values and ordinary derivatives. Both plate loops remain
  runtime loops, and array results retain their per-evaluation storage.

## 0.1.33

- Generated programs can compose an authored graph reconstructed by an
  explicitly registered structural constructor. The compiler resolves only
  that constructor's static syntax; ordinary calls remain ordinary calls.
  RKPPL uses this internal integration point to emit replayable caller-owned
  parameter geometry without adding global bindings or opaque runtime graph
  preparation. Nested graph recipes retain their normal locality analysis.

## 0.1.32

- Retain sum and eager-operand source boundaries for factored cell queries,
  separately from the boundaries used by ordinary partial evaluation. The
  cut pieces keep their authored error policy and use the existing graph,
  cell row lowering and derivative operators. Cell result types propagate
  from their scalar bodies when one cell supplies another cell's row index.
  ReactiveKernelsPPL 0.1.25 exposes the outer and summand queries.

## 0.1.31

- Authored source companions infer and execute when ReactiveKernels loads
  from source or a consumer prepares and warms a kernel during package
  precompilation on Julia 1.12+. The precompile wrapper type is defined before
  the source-call generator, and the generator reads a consumer's constant
  expression-cache binding as compiler metadata even when that binding is
  newer than its definition world. Strict type-stability checks remain
  enabled, and the generated numerical body is unchanged.


## 0.1.30

- Strict plate cells and partitions accept vector-valued products with an
  inline right operand, such as `PHI * (weights .* z)`, and multi-factor
  products such as `A * W * z`. When Julia infers a vector result, its full
  shape follows from the left factor's row axis; plate-computed weights keep
  the rank inferred from their batched inputs. Dotted readers can therefore
  consume only the requested rows without computing the whole product or
  evaluating its right operand to discover its shape. This fixes strict
  partition preparation for BRM HSGP predictors.


## 0.1.29

- An authored recipe's operation carries its source as a record instead of a
  closure (stage 3 of the operation-table migration, decision `0dgfkf5`).
  `_KernelSource` holds what runs: the captured values, the source compiled
  once as a runtime-generated function over them (its type carries the
  canonical source's id; the record's type the authored parameter names), or the native
  closure for a source Julia must own (a local function, a generator, an
  exception scope, a boxed capture). The recipe's operation (`_KernelSourceOp`)
  keeps the definition token, the form and the authoring module as values, not
  type parameters, and a prepared kernel's callables table holds the record,
  never the operation, so one program's fresh builds share one kernel type
  without execution copies: `_KernelSourceFunction`, `_ExecutableSourceFunction`,
  `src/execution_sources.jl`, the guarded and latest-world call modes and the
  per-process executable table are gone. A source's captured values sit in the
  constants table at its recipe's position and a capture reads as
  `getfield(__constants__[k], :c)`, so an inlined recipe's record leaves the
  callables table and a captured array crosses native AD as a hidden operand
  like bound data. `prepare_sampler`'s
  latest-world preparation and `_kernel_eval_definition`'s
  `latest_world_native_sources` are accepted and do nothing: a record is
  callable from any world. The record's call splices the companion's body
  itself, so a source embedding other sources (a plate cell calling an
  endpoint) nests one method over distinct record types, which inference
  treats as well founded; values, gradients, plans and recipes are unchanged.
- An exact call of a function or type bound `const` in its module is written
  by name in the generated body (`w = Base.sin(z)`, `n = Base.length(v)`), so
  the statement names exactly what runs and such an operation leaves the
  callables table; a kernel of inline sources and exact calls has an empty
  table. The nonallocating and derivative-rule lowerings, which key on the
  table, keep every call in it as before. A scan's hoisted step statements
  are found by their output locals, whatever their shape. A lazy branch at
  the top level runs its whole source in the body too (`c ? a : b` as an
  `if`); a plate cell's branch keeps its metadata at its position for the
  lane lowerings.
- A plate cell of one value that computes nothing only its sibling values
  read prepares again: 0.1.28 gave the cell a plan port (`plate_partition(…;
  plan)`) and the drop of its unread operands rebuilt the cell without that
  field (`_AuthoredPlateCellDraft` with four arguments), a `MethodError` at
  `prepare` (`test_plate_cell.jl`, RKPPL `test_cell_query.jl`).
## 0.1.28

- `plate_partition(…; plan = port)` / `plan = port => T`: a plan port holding
  the partition's integer bookkeeping (a label's positions, every pushed
  value's rows, gather and capture positions, the shapes it checks), computed
  once per label by `partition_plan(kernel, args...)` from the bound data and
  read by the body instead of recomputed on every call; a derivative carries
  none of it. `partition_plan_kernel(spec; have, want, bound)` prepares the
  kernel that computes a label's plan (its result's type declares the port);
  `partition_plan_kernel(kernel)` returns the plan kernel of a prepared
  partition. An untyped plan port is typed by evaluating the plan on
  `prepare`'s `exemplars`; a plan port that cannot be typed is refused naming
  the remedy. A plan holds index bookkeeping only: never a data column, a
  data value's alias, or a type the body computes. On registered Enzyme a
  planned partition's gradient needs runtime activity (the plan's constant
  row vectors meet the active vector in the body's views).
- A partition's windows carry the positions of a gather index's entries,
  computed apart from the gather (once per label with a plan); row takes are
  a positions step and a view.

## 0.1.27

- A kernel whose names end in a non-ASCII character (`p_α`) prepares again
  when its body is embedded in another lowering, an authored scan's step for
  one. 0.1.26 names an inline statement's locals after the authored names
  (`#p_α#op1`) and renumbers them on embedding, and that renumbering cut the
  name at a byte offset inside `α`: `prepare` threw `StringIndexError`
  (snag `inline-shifted-l-b520877e`).

## 0.1.26

- **Breaking:** the generated function takes two tables instead of the
  operation table `__ops__`: `function (__constants__, __callables__, ports...)`.
  Both have one entry per lowered recipe: `__constants__[k]` is the value of a
  bound constant (`prepare(…; bound)`), read as `x = __constants__[k]`, and
  `__callables__[k]` an operation the body still calls,
  `y = (__callables__[k])(x)`; every other entry is `nothing`. A recipe whose
  source runs in the body references neither: its statement is
  `lhs = let var"#x#opk" = x, …; <source> end` with locals named from the
  recipe's position, a literal statement its literal, an alias its argument,
  and a source with captures reads them from its authored closure in the
  callables table. `lower_with_ops` returns `(ast, constants, callables, recipes)`
  and the compiled function is called as `f(constants, callables, ports...)`;
  `lower` is unchanged. A prepared kernel holds `constants` and `callables`
  instead of `ops`, keeps only the callables its body references (a plate's
  or scan's operation whose loop is inlined is not among them), and a
  rebinding (`bound=` with the same graph and types) replaces the constants
  table alone. The nonallocating program's signature is
  `(__constants__, __callables__, __caches__, __cache_apply__, ports...)`,
  caches indexed like the callables. Values, gradients, plans, recipes,
  `recipe_inventory` and `explain` are unchanged; `code_expr` prints the code
  that runs. Measured on a downstream application model: the log-density
  kernel's type text 2.58 MB with the table, 536 KB in 0.1.23, 494 KB now
  (1130 of its 3660 table positions are empty; the 1747 closures kept are
  the plate cells' operations, which the plate loops still type through
  them), the bound-data prefix's 312 KB → 92 KB → 79 KB; the log density
  and the first native gradient are bitwise the table's. On the K=64
  synthetic program the prepared kernel's type text is 1.03 MB → 255 KB →
  228 KB with 648 of 1617 positions empty, and its density, gradient sum and
  gradient hash are identical.
- The display-only readable rewrite (`_readable_expr`, test-only) is gone:
  the generated code is the readable code (decision `06631v9`'s direction),
  and the tests read `code_expr` directly.

## 0.1.25

- A cell (`plate_cell`, `plate_partition`) of one value of a shared cell no
  longer computes what only the other values read. Values that share cell
  work come from one plate returning a tuple, read as `t[k]` (the cell RKPPL
  emits for an `@plate for` loop computing several observations' arguments);
  a query reading some entries already sliced the shared cell to them, but
  every value the cell captured was still computed, whole, with everything
  upstream of it. A drafted plate now takes only the shared operands its
  planned cell reads, and work nothing else reads leaves the plan. Before,
  `partition_locality` listed such a value as `:shared` (`:never_at_rows`),
  so `locality = :error` did not name it (snag `sibling-only-pla-2b3df69e`).
- `@plate for` with several outputs gives each output a plate over the loop
  statements it reads, exactly the call form written for that output alone:
  it captures, zips and checks only what those statements read. Before, each
  output's plate took every value the whole loop read, so a HAVE/WANT query
  of one output needed its sibling outputs' inputs, and a cell of one output
  computed the values only its siblings read.

## 0.1.24

- `plate_partition(spec, plates; by, index, name, locality)`: the cells of
  one or more authored plates whose key equals the label held by the HAVE
  port `index` (one subject's observations), summed, as ONE compiled pass:
  each plate loops once over the positions holding the label, and every
  value the partition's cells read at their rows is computed once per
  partition at the union of those rows. `by` gives each plate's key (one
  entry per cell, usually bound data); under `bound=` each label's positions
  are computed once per binding. A label no named plate has is refused by
  name; a plate without a cell of the label contributes nothing.
- Locality guarantee: a value a cell or partition reads at its rows but would
  compute whole is now named instead of computed silently. `plate_cell` and
  `plate_partition` take `locality = :error | :warn | :ignore`
  (`PartitionLocalityError` lists each such value with its producer's source,
  the reason and the reader that asked for rows; `:warn` names each once per
  process); `plate_cell` defaults to the project preference `cell_locality`
  (`"warn"` unless set), `plate_partition` to `:error`.
  `partition_locality(kernel)` reports the classification of every value a
  cell reads (`:rows`, `:input`, `:data`, `:scalar`, `:shared`,
  `:whole`).
- Two more producers are computed at a cell's rows: `view(A, lo:hi)` /
  `A[lo:hi]` and `reshape(v, n, k...)` with literal or scalar-input bounds and
  dimensions, the shapes ReactiveKernelsPPL unpacks packed parameter blocks
  with, so a block read at a cell's rows reads its own packed coordinates
  only.
- A cell's row window reads a vector of rows as one gather of its data at
  the rows' positions (the positions computed first); the previous
  row-by-row read made native Enzyme Reverse refuse a partition's gather of
  a product's rows (`EnzymeRuntimeActivityError`). A partition's windows
  hold their rows sorted and unique and a read finds its row by bisection,
  so a partition of r cells reading a value row by row costs O(r log r), not
  O(r²), and a value gathered at the rows of many cells is computed once per
  distinct row; a single cell's windows are unchanged.
- A plate body reading a row of a shared matrix, `M[q, :]` with `q` the
  element of a batched integer argument, captures that row as `v[q]` captures
  an element: a cell or partition reads only its own rows of the matrix.
- Locality names two more cases that were computed whole silently: a
  captured value whose index lane has no known type (`:untyped_index`), and a
  value pushed for one reader and dropped because another reader at rows
  cannot take it in its role (`:unshaped`, naming that reader). A literal
  range or reshape of a matrix (linear positions, not rows) is refused as
  `:operands`.
- `partition_footprint` reads a lane of one row as that row (extruded over
  the partition) instead of throwing, and a lowering nested in the footprint
  lowering (a plate body, an embedded kernel) no longer records or returns
  footprints of its own. `partition_footprint_kernel(kernel)` prepares the
  footprint kernel for a caller to hold; `partition_separability` takes a
  computed `footprint`.

## 0.1.23

- Each authored recipe's source runs in the generated body. A fused recipe
  used to be one entry of the operation table, a separately generated
  function of its source called as `lhs = __ops__[k](x, y)`; the body now
  carries the source itself,
  `lhs = let var"#opk" = __ops__[k], var"#x#opk" = x, …; <source> end`,
  with the recipe's authored closure in the slot for its captures
  (`getfield(__ops__[k], :c)`) and locals named from the slot, so one plan
  lowers to one expression. Literal statements (`shift::Float64 = -1.5`),
  aliases, fused sources with data-only split nodes and operations built
  without a throw-stripped twin inline too, as do a plate's cell recipes
  inside the plate loop and a scan's step statements. A branch, a
  reduction, a raw function, a bound constant, a plate, a scan, an embedded
  kernel, a source reading a module binding the module can reassign (its
  definition-time callee stays pinned), and a source outside the emitter's
  grammar keep their call through the slot. `RK_INLINE_SOURCES=0` keeps
  every call in the table for comparison. The plan, its recipes,
  `recipe_inventory` and `explain` are unchanged; `code_expr` prints the
  code that runs. On a downstream application model the log-density kernel's
  table type shrinks from 2.58 MB to 548 KB of type text and the bound-data
  prefix's from 312 KB to 94 KB; the log density and the K=64 synthetic
  program's density and gradient are bitwise equal to the table's.
- Lowering reads an operation's fields with one method instance for every
  operation type (`_source_parameter_names`, the source module, the
  type-stability audit's recipe type query through `Base._return_type`, the
  plate and scan predicates, partial evaluation's branch reads, the gather
  predicate), and the plate loop's recipe emitter has one closure type for
  every plate (its captures travel through a `Ref{Any}` cell). Measured side by
  side on a downstream application model, its `problem` stage (prepare, the
  audit, `prepare_ad`) compiles 6,691 method instances in 103.5 s instead
  of 7,677 in 111.3 s, and a K=64 synthetic program's prepare takes 34.7 s
  instead of 38.2 s (1,638 instead of 2,219 methods).
- The embedded-kernel splice keeps named-tuple field labels (`(g = …, a = a)`,
  `(; x)`) and keyword labels as syntax; it renamed them with the locals,
  which the generated source function used to hide.
- The `independent` reconvergent plate diamond's empty-sequence native
  Reverse gradient is pinned as an Enzyme boundary on Julia 1.10
  (`test_plate_fusion_reconvergence_ad.jl`, the
  `repro_enzyme_branch_allocation_phi.jl` class, decision `0ajp3qj`'s
  policy); it failed identically before this change.

## 0.1.22

- One cell of a plate (`plate_cell`; RKPPL's `prepare_cell_query` and cell
  samplers) computes at the rows it reads a value it reads at its own position
  through several batched arguments. The outputs of one `@plate for` loop are
  one plate each, over a domain of its own, and compose into the cell that
  reads them, so a value two statements of the loop read at the loop index,
  `log(c[i]) - log(xi[i])` and `(1 - c[i]) * scale`, is read through two
  domains. A plate gathered by a reader likewise reads a value through each
  of its batched arguments (`plate(d1, d2) do i, j; c[i] - c[j] end`).
  Earlier versions computed such a value whole in every cell, with everything
  upstream of it.
- A cell also computes at its rows a dotted value that reads an array at
  literal positions (`p .* e[1] .+ (1 .- p) .* e[2]`) when that array declares
  no type but holds numbers: an alias of a typed value (`e = lr`), a dotted
  value of typed arrays (`e = logistic.(lz) .* exp.(lr)` with
  `lr::AbstractVector{Float64}`, typed by its elements, which Base computes
  from its operands' elements), or an authored plate's value (typed from its
  cell). Earlier versions required the array's own declared type and computed
  such a value whole in every cell. Values are unchanged.

## 0.1.21

- One cell of a plate (`plate_cell`; RKPPL's `prepare_cell_query` and cell
  samplers) computes a column view `view(A, :, k)` at the rows it reads, as it
  computes the column read `A[:, k]`: alone and as an operand of a dotted
  expression, so a product `A = X * W` and its `hcat` design are computed at
  those rows too. RKPPL reads every column `P[:, j]` of a per-observation
  value through such a view, as in the columns of a BRM joint population
  effect for several responses. Earlier versions computed the view whole in
  every cell, and with it the product, the design and everything upstream.
  Values are unchanged.

## 0.1.20

- **Breaking:** the iterative-method compiler, the NUTS/HMC sampler
  examples and their tests, benchmarks and documentation pages are removed.
  They moved to a separate private package that depends on ReactiveKernels.
  Pure kernels, plates, scans, prepared AD, partial evaluation,
  `ReactiveState`, `prepare_reactive` and RKPPL are unchanged. What to
  change:
  - `compile_stateful`, `stateful_compiler_bindings`, `functionalize_stateful`,
    `stateful_snapshot`, `compile_state_transition`, `initial_transition_state`,
    `validated_compiled_transition`, `stateful_control_bounds`, the effect and
    observation ports (`pure_callable_port`, `effect_callable_port`,
    `effect_lowering_port`, `structured_state_port`,
    `total_functional_lowering`, `initial_transition_effects`,
    `transition_with_effects`, `drain_observations!`), `rng_provider`,
    `OrderedRNGReplay`, `prepare_transpiled`, `initial_transpiled_state`,
    `transpiled_endpoint`, `partial` and `PartialFunction` are no longer
    defined here.
  - The nested packages `ReactiveKernelsNUTSExamples`,
    `ReactiveKernelsStreamingStats` and `ReactiveKernelsHMCDiagnostics` are no
    longer part of this repository.
  - `ReactiveKernelsCompatibilityExamples` no longer has `ReactiveHMCExamples`
    or the ReactiveHMC artifacts: `CompatibilityArtifacts.all_artifacts()`
    returns the three ReactiveObjects graphs, and `reactivehmc_artifacts` is
    gone. `ReactiveKernelsKernelExamples` no longer has `HMCExample`.
  - The all-82 posteriordb benchmark measures primal and gradient only; its
    receipts keep their recorded HMC-throughput cells, which the validator
    checks where present and the docs no longer render. The motorcycle HSGP
    HMC driver and its receipts are removed.
  - `@kernel` no longer builds stateful free methods: a methodless body that
    updates a field of its first argument in place, or a `!!` name, raises an
    `ArgumentError`. A method-bearing object keeps its owner snapshot and pure
    endpoint templates only; `copy!!`, `KernelObject`, `KernelView`,
    `kernel_methods`, `kernel_recipe_ast`, `kernel_module`, `kernel_token`, the
    callee and type snapshots and the primitive effect registry are gone.
    Pure objects and their endpoints build and behave as before.
- `ReactiveKernels._compile(ast, context, native_context)` compiles a lowered
  body with its global names resolved in `context`; `compile(ast)` is that
  core with ReactiveKernels as the context, unchanged.
- A front end can build on method-bearing objects: `_KernelObjectSkeleton` is
  the supertype of the object `@kernel` binds, the pure object machinery reads
  an object only through `_kernel_pure_skeleton`, and
  `_kernel_object_definition` returns the parts and the pure-skeleton
  constructor of an object definition.

## 0.1.19

- One cell of a plate (`plate_cell`; RKPPL's `prepare_cell_query` and cell
  samplers) computes a gather straight from an inline `vcat`,
  `completed = vcat(observed, drawn)[order]`, at the rows it reads, as it
  computes the two-statement spelling `stacked = vcat(observed, drawn)` and
  `completed = stacked[order]`. Earlier versions computed that recipe whole in
  every cell, `vcat` included, so every cell read every drawn entry. The cell
  lowering now outlines a call written where a row form reads a named value
  (a gather's source or index, an operand of `vcat`, `hcat` or `*`, or a
  non-dotted operand of a dotted expression, as in
  `observed .+ mask .* vcat(free, grouped)[lookup]`) into a value of its own,
  along the recipe's strict subexpressions, and keeps it when the recipe is
  then computed at rows. Values are unchanged. `prepare_nonallocating` keeps
  such a recipe as written.
- A cell also computes at its rows a read-only gather
  (`ReactiveKernels._readonly_gather(A, I)`, the view RKPPL reads a bare
  gathered `@rkppl` definition through, such as
  `w = vcat(w_observed, y_mis)[w_order]` or `w = s[idx]`), as it computes
  `A[I]`. Earlier versions computed such a definition whole in every cell.

## 0.1.18

- A cell (`plate_cell`; RKPPL's `prepare_cell_query` and cell samplers)
  evaluates when a number it computes is read by two or more of its values
  computed at rows, such as `s = exp.(b)` read by `l1 = s .* x` and
  `l2 = s .+ w`. Since 0.1.16 a value with several readers is computed once,
  at all the rows they read, and each reader takes its own rows from that
  result. A number has no rows to take, so the cell raised
  `MethodError: no method matching _cell_take_rows(::Float64, ::Vector{Int64}, ::Int64)`
  (a rank-0 array failed the same way). Each reader now reads the number
  whole. BRM-emitted NLME programs raised it on a downstream application's
  whole model. Values of other cells are unchanged.

## 0.1.17

- A prepared kernel's call enters its generated body directly, with the
  operation table and one argument per HAVE port written out. It went through
  the `RuntimeGeneratedFunction` call method, which splats its arguments; past
  Julia's 32-element splat limit that splat is a call dispatched at run time.
  A program with 32 or more HAVE ports whose prepared callable is that
  generated function (one with no plate, no scan over its inputs and no
  embedded kernel holding either) therefore dispatched every call at run
  time, and `type_stability = :error` refused it, naming
  `Core._apply_iterate(Base.iterate, RuntimeGeneratedFunctions.generated_callfunc, …)`
  in "The prepared program's entry call". BRM-emitted simulator programs over
  37 and 39 data columns were refused that way. Values are unchanged.

## 0.1.16

- One cell of a plate (`plate_cell`; RKPPL's `prepare_cell_query` and compact
  cell samplers) computes more of the values it reads at its own rows instead
  of whole:
  - `vcat(a, b, ...)` of inputs and number literals, such as a completed
    covariate `observed .+ mask .* vcat(free, grouped)[lookup]` or a padded
    field `vcat(phi, 0.0)`: each operand is computed at the rows of it the
    cell reads, none for an operand it does not read. Matrices stack along
    their first axis, with their other dimensions checked as `vcat` checks
    them.
  - a typed alias `b::T = a` whose declaration converts no elements
    (`AbstractVector`, no declaration). A declaration that converts
    elements (`b::Vector{Float64} = a`) keeps `b` whole.
  - one source gathered by several index vectors in one expression
    (`exp.(t[r1]) .+ exp.(t[r2])`).
  - a shared value that a plate computed at rows reads through an index
    array (`sum(exp.(log_w[rows[k]]))`), as cells already read it.
- Each value computed at rows is computed once per cell, at all the rows its
  readers read. Earlier versions computed it, with everything upstream of it,
  once per set of rows read (a predictor gathered by two index vectors in two
  definitions ran twice).
- Measured on a downstream application's BRM program (223,941 coordinates, BRM
  0.2.63; a Linux fleet host, Julia 1.10.12, one thread, at the zero point): one cell's
  value reads 26,145 packed coordinates instead of 252,447, another 49,215
  instead of 724,502 and two more about 50,000 instead of 713,760; a warm
  value takes 0.36 ms instead of 4.1 ms and 0.50 ms instead of 17.1 ms, a
  warm compact cell gradient 9.9 ms instead of 30.2 ms and 23.0 ms instead
  of 74.1 ms. Preparing a cell costs more: its first compact gradient
  compiles in 133–140 s instead of 54–72 s, its first value in about 21 s
  instead of 8 s. A value an ordinary function computes (BRM's grouped-shares
  values and CAR fields there) is still computed whole in every cell, also as
  a `vcat` operand the cell reads no row of, since the `vcat` needs its length.

## 0.1.15

- **Breaking:** ReactiveKernels has no Reactant path. The Reactant extension
  (`ReactiveKernelsReactantExt`), the tensorized lowering, the
  `ReactiveKernelsReactantODESolvers` package and the `ReactantCore`
  dependency are removed. Kernels, plates, scans, prepared AD and RKPPL run
  natively as before. A program compiled through Reactant stays on 0.1.14.
  What to change:
  - `compile_ad_gradient` and `compile_ad_value_and_gradient` are removed;
    use `ad_gradient` and `ad_value_and_gradient[!]`.
  - `ReactiveKernels.traced` is removed; delete hand-written `traced`
    methods. `@traceable` still defines the native method and records its
    source.
  - `lower_with_ops` no longer takes `tensorized`.
  - `prepare_transpiled` no longer takes `backend` or `backend_options`, and
    `rng_provider(Val(:reactant))` is removed.
  - `jax_source` no longer recognizes `ReactantCore.@trace`; write plain
    `if` and `while`, which it translates the same way.
- A recipe that is exactly a call of a `@traceable` helper (`a = helper(x)`)
  keeps the helper bound when the kernel is defined, as a call of any other
  function does. On 0.1.14 and earlier such a call read the binding when the kernel was
  prepared, so rebinding a captured local helper between definition and
  preparation changed the result.

## 0.1.14

- The type-stability check's code audit (`type_stability_level = :rk` and the
  default `:all`) no longer reports the code that Julia's logging macros
  (`@debug`, `@info`, `@warn`, `@error`, `@logmsg`) write into a function's
  body, the record's message and fields included. That code is Julia's own,
  dispatches at run time by design, and runs only when its log statement is
  reached. A dependency that logs on a cold branch, such as SpecialFunctions'
  `beta_inc` with `@debug` on underflow (reached through a negative-binomial
  cdf), therefore no longer makes `type_stability = :error` refuse the
  program at `:all`. Other run-time dispatch in such a function is still
  reported.

## 0.1.13

- With an Enzyme that has `Enzyme.set_atomic_add` (EnzymeCore 0.8.27, the
  local Enzyme `dogfood` line), every `prepare_ad_*` preparation, and so every
  RKPPL sampler, query and cell sampler gradient, prepares a reverse-mode
  `AutoEnzyme` that leaves that setting to Enzyme (`AutoEnzyme()`,
  `AutoEnzyme(; mode = Enzyme.Reverse)`, the reverse part of a `SecondOrder`)
  with `set_atomic_add(mode, false)`. Its derivative then compiles plain
  shadow updates in a process with several default-pool threads, where Enzyme
  otherwise compiles each one as an atomic update. A prepared operator serves
  one caller at a time, so no other thread updates its shadows. A mode that
  sets the switch either way is kept, and the operator's `backend` field holds
  the backend it was prepared with. Measured on Julia 1.10.12 with 8 default
  threads: an RK `prepare_ad` Gaussian likelihood gradient (434 × 4) took
  1381 ns instead of 4394 ns, and an RKPPL `prepare_sampler` regression
  gradient 659 ns instead of 2114 ns. With registered Enzyme, which lacks the
  switch, nothing changes.

## 0.1.12

- With a reverse-over-forward backend,
  `SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse),
  AutoEnzyme(; mode = Enzyme.Forward))`, `prepare_ad_hvp` and
  `prepare_ad_third` hold memory linear in the number of active coordinates
  `n`. RK prepares the reverse gradient of the directional derivative
  `x -> Df(x)[v]` itself. On 0.1.11 and earlier they held
  DifferentiationInterface's own preparation, which also prepares a
  forward-mode gradient whose Enzyme preparation holds `n` one-hot vectors of
  length `n`: 8n² bytes per Hessian-vector preparation and 16n² per
  third-order one, 187 GiB at 158,343 coordinates.
- `ad_gradient_and_hvp` and `ad_gradient_and_hvp!` take the gradient from the
  outer reverse backend in one sweep. On 0.1.11 and earlier,
  DifferentiationInterface's `gradient_and_hvp` took it from the inner
  forward backend, ⌈n/16⌉ forward passes: 10.9 ms against 31 µs at 4,000
  coordinates.
- A tuple `active` selector works for reverse-over-forward Hessian-vector
  products: each direction and each result is a tuple of components. On
  0.1.11 and earlier it failed in DifferentiationInterface's `pick_batchsize`.

## 0.1.11

- On Julia 1.12 and later, a kernel body may read a name that two `using`s
  export as distinct constant bindings of one stored value (Julia defines
  the name, and plain code in the module reads it). On 0.1.10 and earlier
  `compile`, and with it `prepare`, threw `Constant binding was imported from
  multiple modules` from `Base.binding_module`. Julia 1.10 and 1.11 were
  unaffected.

## 0.1.10

- `prepare_ad_pullback`, `prepare_ad_pushforward`, the one-shot
  `ad_pullback` and `prepare_ad(...; retain)` accept WANT ports that no
  active HAVE port reaches: a port computed from bound data alone (which
  `bound` partial evaluation folds into a constant, such as a gather
  `loc[rows]` or `view(loc, rows)`), from inactive HAVE values alone, or an
  inactive HAVE port itself. Their derivative is zero: a pullback adds
  nothing for them, a pushforward returns a zero tangent, and their values
  come from the same sweep. When every selected port is such a port, the
  pullback is zero and the pushforward tangents are zero without a backend
  call, and a pullback's seed is still checked against the port values'
  shapes at preparation. On 0.1.9 and earlier such a port raised
  `EnzymeRuntimeActivityError` under plain Enzyme Reverse or Forward, alone
  or beside ports that read the point, and a bound view beside them failed
  with `MethodError: Cannot convert an object of type Vector{Float64} to an
  object of type SubArray`.

## 0.1.9

- A generated body that reads a name its module imported under another name
  (`import LogExpFunctions: cexpexp as _ppl_cexpexp`) reads that binding. On
  0.1.8 and earlier it read the owner's binding of the alias name instead:
  `LogExpFunctions._ppl_cexpexp`, which is undefined, so the first evaluation
  raised `UndefVarError`, or, where the owner defines a function under the
  alias name too, that other function.

## 0.1.8

- Requires OutputSignatures 0.1.6, whose rules describe the comparisons `<`,
  `<=`, `>`, `>=`, `==`, `!=` and `ifelse` over machine-real scalars and
  their broadcasts. Value metadata of a call or broadcast of these is
  therefore known: `ifelse.(a .> 0, a, b)` over scalars is a scalar. On 0.1.7
  and earlier such a call had no metadata.

## 0.1.7

- A package can state that its own scalar function computes a function
  OutputSignatures already describes, with a method of
  `ReactiveKernels._metadata_function(f)` (as it adds a JAX translation with
  `_jax_elementwise`): the call and broadcast metadata of `f` are then that
  function's. ReactiveKernelsPPL 0.1.3 states it for `_ppl_logistic`, its
  inverse logit, whose calls had no metadata on 0.1.6 and earlier.

## 0.1.6

- A plate cell that reads a row-wise value at several rows computes it at
  those rows only: `v[r]` with `r` one integer vector per cell, or
  `v[rows[k]]` through a shared index array (a total over a group of rows,
  RKPPL's `groups(g => cells)`). On 0.1.5 and earlier such a cell computed
  `v` and everything it reads for the whole domain.
- Values a cell reads at its rows are computed at those rows for more
  producers: column reads `A[:, k]`, `hcat` of row-aligned operands (a design
  matrix with a computed column), a product whose left factor is one of
  these, and dotted expressions with column reads, products `A * w` and
  literal-position reads `a[1]` among their operands. BRM's stratified group
  effects, scaled group blocks and completed-covariate designs are therefore
  computed at the queried row; on 0.1.5 and earlier each was computed whole in
  every cell query, compact cell gradients included.
- Native Enzyme Reverse through an `hcat` read at several rows of a cell
  fails in Enzyme (snag `native-reverse-t-6d51cae6`); its values are exact.

## 0.1.5

- A rebuild of one program reuses the code compiled for the first build: in
  the same process, when a program generator evaluates each build in a module
  of its own (BRM's lowering modules), and from a package image whose workload
  built the same program. On 0.1.4 and earlier a position reader (`vectorize`,
  `prepare_batched`, a `NativeScheduling` reader) of a rebuilt graph had new
  types, and its first read compiled the whole reader again; so did every
  executable of a program lowered in a fresh module, or holding a closure Julia
  lowers itself (a local function, a generator, an exception scope, a boxed
  cell, the `@trace` arms of a tensorized branch). A native function defined
  anew in each lowering module is still a different function, and code that
  calls it compiles again.
- Preparation's type-stability check, the position-reader constructors and a
  borrowed reader's `copy` compile once per process instead of once per
  prepared program.

## 0.1.4

- A per-row value that native lowering keeps as its arithmetic (a dotted
  broadcast or an `hcat` read only by indexing, such as
  `sigma = exp.(s0 .+ s1 .* x)`), indexed by an integer vector, a range, a
  colon or a mask, computes only the entries it selects. A group cell
  gathering its rows, `sigma[rows[g]]`, therefore computes those rows; it
  computed the whole value at every read, once per group, so a density cost
  a full pass over the rows per group (300 groups of 10 rows: 2.0 ms and
  7.3 MB per call, now 40 µs and 110 KB, beside 37 µs and 91 KB for the
  same rows gathered from a stored vector). Values are unchanged. Where the
  value combined a sampled scalar with a data column, ordinary Enzyme
  Reverse (registered 0.13.216) also refused the gradient with
  `EnzymeRuntimeActivityError`; it now differentiates it.

## 0.1.3

- Preparation checks the code of the prepared program, not only the types of
  its values. `type_stability_level` sets how far: `:values` infers the type of
  every value, as 0.1.2 did; `:rk` also audits the body ReactiveKernels
  generates and the functions of its packages, with every other function a
  leaf whose call must dispatch statically and return a concrete type; `:all`,
  the new default, also audits every function that code calls, a client
  helper's body included, except Julia's own Base, Core and standard libraries.
  A finding names its method and each non-concrete value or call dispatched at
  run time. A helper that dispatches at run time but asserts its result
  (`f(x) = (g(x))::Float64`) now warns, and so does a declared local
  (`mu::Vector{Float64} = f(x)`) over a helper whose result is not inferred.
  `prepare_ad*` audit the callable their backend differentiates.
- Preparation can refuse a type instability instead of warning once per
  process. With `type_stability = :error`, `prepare`, `prepare!` and every
  `prepare_ad*` throw a `TypeInstabilityError` whose `messages` name every
  finding, at every preparation. The default stays `:warn`.
- Both settings are keywords and ReactiveKernels preferences of the same name.
  A project sets them for every preparation it makes, including those that
  packages such as ReactiveKernelsPPL make for it, for example with
  `Preferences.set_preferences!(ReactiveKernels, "type_stability" => "error")`
  (`[ReactiveKernels] type_stability = "error"` in its `LocalPreferences.toml`,
  which `Pkg.test` carries into the test environment). The preferences are read
  at the first preparation of a Julia session; a new session picks up a change
  without recompiling anything. A call's keywords take precedence for that call
  and the preparations nested in it. Cached preparations are kept per setting,
  so a kernel prepared under `:warn` or a lower level is never returned to a
  stricter call. `Preferences` is a new dependency; `PrecompileTools` already
  loaded it.
- The typed-IR audit that held RK's own lowering to type-stable programs in the
  test suite (`test/type_stability_audit.jl`) moved to
  `src/type_stability_audit.jl`; the RK and RKPPL gates use it from there.

## 0.1.2

- A summed plate whose cells hold arrays adds them elementwise, as Julia's
  `sum` does: with `cells = plate(groups) do xs; b .* xs; end`,
  `total = sum(cells)` is `b .* sum(groups)`, and a cell `[b * u, b * v]` or
  a matrix cell `xs * xs'` sums the same way, also when the plate consumes a
  scan or runs by index runs. The fused total starts from the first cell; it
  was seeded with `zero(T)` for the cell type, which raised
  `MethodError: no method matching zero(::Type{Vector{Float64}})` before any
  cell ran. Cells of different lengths raise Julia's `DimensionMismatch`, and
  an empty plate fails as `sum(Vector{Float64}[])` does. Numeric cells keep
  their `zero(T)` start. Native values and ordinary Enzyme Reverse gradients.
