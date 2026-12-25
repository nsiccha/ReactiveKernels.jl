# Changelog

## Unreleased

- `gradient_kernel` takes plates, `plate(xs...) do … end` and `@plate for`: cells
  that compute with numbers, read outer numbers and arrays by an index of their own
  (`effect[group[i]]`), and share work, which runs only if the plate has a cell. A
  plate that no gradient flows through can be any plate.
- Plates whose cells decide a branch for themselves, read entries of matrices, run
  over rows of data of one or several lengths, or contain another plate. Only the
  side of the branch that is taken runs. A loop or a `scan` in a cell and cells that
  give an array are refused. In any plate, also in one without an array, which has a
  single cell, a statement with a loop cannot call a function with a loop.
- `sum(x)` of an array that a loop fills is added up in that loop, and the array is
  not made if nothing else reads it. The last digits of such a sum can change.
- A branch that all cells of such a plate share comes out of its loop: one loop for
  each side.
- A dotted call of a function in which each entry decides a branch, also where a side
  can throw, such as the log density of a normal law with a scale for each row.
- A called function that writes into an array it is given is refused, whatever its
  name. The function's own code is read for it, with all that it calls. One of Julia's
  or of its standard library is not read: it writes if its name ends in `!`, and only
  reads if Julia proves that or if it is on the package's list of functions that do,
  which has the usual ones for arrays, numbers, matrices and text. A call of any other
  is refused, and the message names it, as in "hands an array it is given to `filesize`,
  and it is not known that this only reads it". The same holds for a function that is
  not known, such as one out of a list, for the address of an array, and for an object
  of an own type that Julia's code is handed beside the array, as in `sum(Steps(x))`,
  since it may call a method of yours that writes. `h.a`, `f.(x)` with an own object
  `f`, and a closure over such an object are taken, `h |> f` and `f ∘ g` with one are not.
  So is a law of yours that holds only numbers, in `logpdf.(Ref(d), x)`,
  `map(logpdf, ds, x)` and `sum(Base.Fix1(logpdf, d), x)`: its methods get one number at a
  time there. One that holds an array is refused in these.
  A function that fills an array it has made itself, or a copy, is taken; one that does
  so by `r .= f.(x)`, `copyto!`, `mul!` or `sum!` only where no gradient flows through
  it, as over data. Refused without need are others of Julia's with a `!` into an own
  array while the given one is only read, such as `axpy!`, `map!`, `ldiv!` and
  `maximum!`, a function that puts the given array into a list, a `Ref`, a `Dict` or a
  field of its own and then only reads it, and one that logs the array with `@info`.
  Not found, and then the gradient can be wrong without an error, are five kinds of
  writes: by your own method for an own array type, such as a `getindex`, where Julia
  does not know the object's type, as in a field that is declared as `AbstractVector` or
  `Any` or has no type, or from `Base.invokelatest`; by an opaque closure; by `copyto!` with an index style before the array; by
  `Base.materialize!` with a style before the array; and by your own method of a function
  that Julia's code calls with the array and a law of yours, or a list of them, such as
  `Base.zip(::Vector{MyLaw}, ::Vector{Float64})`, which `map(logpdf, ds, x)` calls.
- The kernel of a gradient takes exactly the input types its gradient was written
  for, and throws for others. Before, a call with other element types ran a
  gradient written for different ones. An input declared for several types, such as
  `AbstractVector{Float64}`, is taken as `Vector{Float64}` unless `types` says
  otherwise.
- Branches: names assigned in an arm can be read after the branch, an `if` may
  have no `else`, and a check such as `x > 0 || throw(DomainError(x))` stays a
  check, also where only the gradient is asked for. Only the arm that is taken
  runs. A name that is not set in every arm, or has another type after each, is
  refused by name when it is read.
- A branch that gives one number runs once: its derivatives are computed beside it.
  Before, the arm ran a second time in the reverse.
- Gradients take less time: what the density or the reverse has computed already is
  not computed again, and `log1p.(exp.(x))`, `log1pexp`, `logaddexp`, `loglogistic`,
  `log1mlogistic` and `exp` over a vector run as vector code. The slope of
  `log1p(exp(x))` is finite for every `x`; it was `NaN` where `exp(x)` is infinite.
- `exp` of a number in a loop that fills an array, as in a mixture over the cells of a
  plate, takes less time under `prepare_nonallocating`: over 1,000 rows the gradient took
  about a sixth less with 16 parts and a twelfth less with 3. Under `prepare` nothing
  changes, and neither do the numbers: no digit differed in the cases tried.
- The slope of a composition that ReactiveKernels computes as one function follows that
  function. The slope of `log1p(-logistic(x))` was 2e-8 off at `x = 20`, 3% at 34 and
  infinite from 40 on, without an error and beside an exact value. So were those of
  `log(p) - log1p(-p)` with `p = logistic(x)`, and with `simplify = false` that of
  `log(1 - logistic(x))`. `log(logistic(x))`, `logit(logistic(x))`,
  `log(exp(x) + exp(y))` and `log(sum(exp.(x)))` gave `NaN` or `Inf` far out, where their
  value is finite. `logsumexp(x)` of a whole array is taken now. Where all entries of
  a `logsumexp` are `-Inf`, with or without `dims`, each hands on 0, as with Enzyme: the
  slopes were `NaN`, also where the density is finite, as with a state of a hidden Markov
  model that nothing leads to yet. An entry of `Inf` hands on 1. If there are two, both
  do, and with Enzyme only the first.
- `hcat` and `vcat` of numbers, vectors, rows and matrices, also of triangles, and also
  written `[a; b]` and `[a b]`, and `permutedims` of a vector or a matrix. `[a b; c d]`
  and `vcat(xs...)` are still refused, and so are `hcat` and `vcat` that give a sparse
  array. `permutedims` of a vector shows the memory of that vector, so a write into the
  vector after it is refused.
- `maximum` and `minimum` of an array and with `dims = 1` or `2`, also with a function,
  and `cumsum` of a vector and with `dims`. The slope of an extremum goes to its entry.
  Of several equal ones it is the first for `maximum` and the last for `minimum`, as with
  Enzyme. Of no entries, `maximum(abs, x)` and `maximum(abs2, x)` are 0, as in Julia; the
  others throw the error that Julia throws.
- A loop or a `scan` may run over `eachcol(A)` or `eachrow(A)`, also where the gradient
  flows through `A`, read `eachrow(A)[k]`, and run over the entries of such a row. Nothing
  is copied. A write into such a row, or into `A` while a row is there, is refused, and so
  is a branch that gives `eachrow(A)`.
- A plate may run over `eachcol(A)` or `eachrow(A)` of a matrix that the gradient flows
  through. A cell can compute elementwise with its column, read an entry of it, take its
  `sum`, `dot`, `maximum`, `minimum` or `logsumexp`, and call a law of it, as in
  `categorical_logit(column).logpdf(class)`, or with a dot a law of its entries, as in
  `normal(m, s).logpdf.(column)`. The steps run over the whole matrix at once,
  and where a cell decides a branch for itself, over one column after the other.
- The number of passes of a loop may come from the size of a `reshape(x, m, n)` whose
  entries depend on `active`. Only the numbers `m` and `n` say how many there are.
  A number of passes that depends on `active` is now refused also where the size stands
  in a tuple, as in `zeros((n, 1))` or `reshape(x, (:, 1))`.
- DiffRules 1.18.1 or later is required. With 1.16 and 1.17 the slope of `logistic(x)`
  loses its digits for a large `x`, and `loglogistic` and `log1mlogistic` have none.
  That DiffRules needs LogExpFunctions 1, so the package can no longer be installed
  beside LogExpFunctions 0.3, nor beside SpecialFunctions before 2.8.
- The slope of a quotient is right where the quotient divided once more is 0 or infinite:
  `log(w / exp(x))` had slope 0 instead of -1 at `x = 400`, without an error, and
  `w * (y / exp(x))` had `NaN` at `x = 720`. The same holds for `inv(x)`, and for a
  product below the line, as in `w / (3 * exp(x))`.
- Not right yet, where a step in between is 0 or infinite although the value is not:
  `log1p(-(1 / (1 + exp(-x))))` over an array has slope 0 instead of -2.7e-261 at
  `x = -600`, and `NaN` from -750 down, both as with Enzyme. `log(3 * logistic(x))` has
  `Inf` instead of 1 at -720, where Enzyme has `NaN`. `log(w / exp(x))` has `Inf` instead
  of 1 in `w` at `x = 720`, as with Enzyme. `sqrt(w / exp(x))`, whose value is 0 at
  `x = 800` for `w = 1e-300`, has slope 0 instead of 9.6e-25 in `w`, as with Enzyme.
- The gradient of `logistic(x)` can be printed as JavaScript, which has no `sech`. Its
  slope takes one exponential, and over an array of 1,000 numbers the gradient takes
  about 0.6 of the time.
- A loop that is written in several attempts, because a running value changes its type
  or starts to depend on the inputs, keeps apart two functions of the same name that
  the kernel closes over: one could be called in place of the other.
- A loop, a `zip`, a `scan` or a plate whose cells decide a branch may run over a part of
  an array, as in `theta = view(q, 3:length(q))` or `view(A, :, 2)`. A part chosen by a
  comparison of what the gradient flows through, such as `q[q .> 0]`, is refused as the
  range of a loop.
- An array made with `similar(x)` can be written into where the gradient flows through `x`,
  and a loop may run over it or over `zero(x)`. Both were refused. In the gradient both are
  `zeros` of the size of `x`, and `similar(x, n)` is `zeros` of the size `n`.
- `*(A)` of one matrix is `A` itself, as in Julia. A write into it afterwards was lost
  under the other name, and value and gradient were wrong.
- `logaddexp` of two numbers, as in the loop of a hidden Markov model, computes its
  exponential once for the value and both slopes. Before it was computed three times.
- **Changed:** the last digits of a gradient through a loop. Its sums are put together
  in another order, with fused products. In three kernels, with 3, 20 and 1,000
  steps, each entry is at most 64 units in the last place from the exact value, and
  Enzyme's are about as far off. Where large terms cancel, it can be more with either.
- **Changed:** `log1pexp` of one number beside its gradient, also written as
  `log1p(exp(x))` or `log(1 + exp(x))`, takes one exponential for the value and the slope.
  The value is no longer the one of `log1pexp` bit for bit. Between
  -80 and 80 it is at most 2 units in the last place from the exact value.
- Loops that call a function, such as `loggamma.(k .+ 1.0)` with whole numbers `k`,
  take about half the time: the numbers are converted in a loop of their own.
- A sum over no entries hands back 0 to all that its entries are computed from, also
  where a slope on the way is infinite, as in Enzyme; the gradient was `NaN`. Where
  the sum itself is multiplied by a number with an infinite slope, as in
  `sum(x) * (1 / q)` or `sum(x) * q^0.5` at `q == 0`, that slope is 0 too, and
  Enzyme's is `NaN`.
- Where the slope of a function is infinite or undefined at a single point and Enzyme
  gives 0 there, the slope here is 0 too: for `sqrt` at 0, `hypot` where all its
  operands are 0, `acosh` and `asech` at 1, `xlogx` at 0, `0^x` at `x = 0`, and `sqrt`,
  `acosh` and `pow` of NaNMath. So `sqrt(q[1])` at 0 has the slope 0 where the true one
  is infinite, and `sqrt(q[1])^2` at 0 has the slope 0 where the true one is 1. One such
  entry made the whole gradient `NaN` or infinite, as in `sum(sqrt.(q[1]^2 .* l))` where
  one `l` is 0. Where the slope of a root is summed, its last digits can change. With 10
  rows the choice takes 3 to 4 ns: the gradients of `sum(sqrt.(q[1]^2 .* x .^ 2))` and
  of the length of a vector took about a tenth longer there, and as long as before with
  1,000.
- The slope of `x^k` in `x` is 0 for `k = 0`, also at `x = 0`, where it was `NaN`.
- A call whose result nobody reads is refused if it could do something else, such
  as `push!`.
- Functions whose derivative ReactiveKernels owns (a `scalar_derivative_rule`),
  such as `rk_log1pexp` and the log-gamma function of the distributions: on
  numbers, with a dot over arrays, and as `sum(f, x)`.
- A function that the kernel calls and that has no derivative of its own is taken
  apart into the steps of its body, on numbers, on whole arrays and with a dot. So
  is a kernel called inside an expression or a branch, and a function that a value
  holds. The `logpdf`, `logcdf` and `logccdf` of the laws in
  ReactiveKernelsDistributionKernels work this way. A function that calls itself,
  writes into its arguments or hands out the bits of a number is refused by name. So
  is a tuple or a `Ref` beside an array under a dot. A number that the gradient flows
  through may be written into a text or an error, but not read back from it. On a
  Julia version later than 1.13, a function that gives whole numbers from what the
  gradient flows through is refused, unless it reads only a shape, such as `length`.
  On every version so is one that uses `unique`, or puts whole numbers into a `Set`
  or a `Dict`, takes a function out of an array, and on 1.11 to 1.13 one that uses
  `push!` on an array of them. Not found, and then given a gradient of 0, are the
  bits that a method of your own for one of Julia's functions, such as
  `Base.Float64(x::Mine)`, puts into a floating-point number, where Julia's code
  calls it, as `sum` does.
- Such a function can also be called in the cell of a plate, take keyword arguments
  (`f(x; by = s)`), and make a law itself, as in `normal(; m, s).logpdf(x)`. Keyword
  arguments of Julia's own functions and with a dot are refused by name.
- A loop can call a function that has a loop itself. If a gradient computes a power
  whose exponent is a variable, such as `x^k`, `prepare_nonallocating` may throw for
  now ("deepcopy of Modules"); `prepare` works and allocates.
- `eltype(x)` and `typeof(x)`, as in `zero(eltype(x))`, are taken where the
  gradient flows through `x`.

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
