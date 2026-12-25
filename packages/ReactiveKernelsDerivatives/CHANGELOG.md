# Changelog

## Unreleased

- `gradient_kernel` takes plates, `plate(xs...) do … end` and `@plate for`: cells
  that compute with numbers, read outer numbers and arrays by an index of their own
  (`effect[group[i]]`), and share work, which runs only if the plate has a cell. A
  plate that no gradient flows through can be any plate. In the others a cell's own
  lazy branch, an entry of a matrix, a plate inside a cell and rows are refused.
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
- `logaddexp` of two numbers, as in the loop of a hidden Markov model, computes its
  exponential once for the value and both slopes. Before it was computed three times.
- **Changed:** the last digits of a gradient through a loop. Its sums are put together
  in another order, with fused products. In three kernels of up to 1,000 steps each
  entry is at most 64 units in the last place from the exact value; Enzyme's are up
  to 66.
- **Changed:** `log1pexp` of one number beside its gradient, also written as
  `log1p(exp(x))` or `log(1 + exp(x))`, takes one exponential for the value and the slope.
  The value is no longer the one of `log1pexp` bit for bit. It is at most 2 units in
  the last place from the exact value.
- A loop may carry a vector from step to step, as the forward pass of a hidden Markov
  model does: as a new vector (`alpha = …`), written over (`alpha .= work`), or as the
  carry of a `scan`. It is refused where the loop stands in another loop and where a
  second name holds the same vector.
- Loops that call a function, such as `loggamma.(k .+ 1.0)` with whole numbers `k`,
  take about half the time: the numbers are converted in a loop of their own.
- A sum over no entries hands back 0 to all that its entries are computed from, also
  where a slope on the way is infinite, as in Enzyme; the gradient was `NaN`. Where
  the sum itself is multiplied by a number with an infinite slope, as in
  `sum(x) * (1 / q)` or `sum(x) * q^0.5` at `q == 0`, that slope is 0 too, and
  Enzyme's is `NaN`.
- A call whose result nobody reads is refused if it could do something else, such
  as `push!`.
- Functions whose derivative ReactiveKernels owns (a `scalar_derivative_rule`),
  such as `rk_log1pexp` and the log-gamma function of the distributions: on
  numbers, with a dot over arrays, and as `sum(f, x)`.

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
