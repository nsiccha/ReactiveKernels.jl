# Changelog

## 0.1.59

- **Fixed, wrong results:** `beta(a, b).logpdf(x)` was `-Inf` at `x = 0` and at
  `x = 1` for all shapes. For finite shapes it is now the limit from inside the
  interval: finite where the shape on that side is 1, so `beta(1, b)` has
  `log(b)` at 0, and `Inf` where that shape is below 1. With finite parameters
  in the law's domain, the density at every other `x` is what it was. Between
  the ends it is still wrong (`Inf` or `NaN`) for two shapes as large as
  2.555e305 or 1e306, where `logbeta` of SpecialFunctions 2.9.2 overflows. At the
  ends a formula of our own stands in for it.
  On the CPU tested, JAX 0.12.2.dev20261226 treated an `x` closer to 0 than
  2.2250738585072014e-308 as zero, on either side of it, so it returns the
  density of the end there. For such a negative `x` it returned `-Inf` before,
  which is right.
- **Faster with default bounds checks.** For a `plate` over observations bound
  with `prepare(...; bound)`, the Beta density takes `log(x)` and `log1p(-x)`
  at binding. The prepared program puts the shared normalization before
  the loop. With `--check-bounds=yes`, the loop over the bound Boolean mask
  still reads the stored logarithms but sets the normalization inside the
  loop. Previously the normalization was inside the loop in both modes,
  as were both logarithms for the form by log odds.
  This applies to observations from 2.2250738585072014e-308
  up to below 1 and both shapes from 1e-290 to 1e290. In the form by log odds it also
  needs a finite positive precision, finite log odds and `exp(-abs(logit_mu))` of at
  least 1e-290. Any other row computes its own logarithms, its own normalization or both.
  The gradient of `gradient_kernel` still takes the logarithms in every row.
- **Fixed:** `beta(; logit_mu, precision).logpdf(x)` was `NaN` inside the
  interval for `logit_mu = NaN`, and for infinite log odds with infinite
  precision. It is `-Inf`, as for shapes that are `NaN`.
- **Changed:** with an infinite shape the density at 0 and 1 was `-Inf`, and
  `NaN` everywhere between. It is `NaN` at the ends too, as in Distributions.
- **Fixed:** all slopes of `beta(a, b).logpdf(x)` at 0 and 1 were 0. For finite
  shapes they are now the limits of the slopes inside the interval, by `x`, `a`
  and `b`, as the docstring states. Rounding can turn a very small slope by a
  shape into 0 or give it the wrong sign, as the docstring shows.
- **Enzyme 0.13.235 on Julia 1.10.12** gave the right slope by `x` at both
  ends for all eight ordinary pairs tested. For the five pairs of shapes above
  2.5e305 it gave `Inf` instead of `-Inf` by `x` at `x = 1` and `NaN` by both
  shapes at both ends.
- **Changed:** the slopes of `beta(; logit_mu, precision).logpdf(x)` at 0 and 1 were
  0 too. They are not promised yet: at `x = 0` and `logit_mu = 0` the one by
  `logit_mu` is `NaN` for the precisions 1, 2 and 4 that were tested.

## 0.1.58

- `cpp_source` can now emit the scalar `HalfNormal` and `HalfCauchy` log
  densities used by ReactiveKernelsPPL. They use the same prepared Normal
  and Cauchy kernels as Julia, including the Cauchy tail correction.

## 0.1.57

- **Fixed:** `dirichlet(alpha).logpdf(x)` takes any `AbstractVector{Float64}`
  for `x`, as `categorical_logit` does for its logits. A plate over the columns
  of a matrix hands on views, which it refused with a `MethodError` since
  ReactiveKernels 0.1.442 checks declared arguments.
- **To do when you export it:** with `x` as an input, `cpp_source`, `js_source`
  and `jax_source` now need its type: `types = (; x = Vector{Float64})`.

## 0.1.56

- The log densities of `beta`, `beta_binomial`, `dirichlet` and
  `lkj_corr_cholesky` now return `-Inf` for nonpositive or NaN shape
  parameters. Previously a negative shape could give a finite density,
  produce `NaN` or throw a domain error.
- Dirichlet keeps positive observations below `floatmin(Float64)`. The
  two-dimensional LKJ normalizer keeps tiny positive shapes that used to
  round to zero.

## 0.1.55

- **Fixed:** the log density of `cauchy`, and of the half-Cauchy prior on a
  scale, was `-Inf` far out where the density is finite: from about
  `|z|` = 1.3e154 for the standardized value `z`, which a prior at `exp(u)`
  reaches from about `u` = 355. The law squared `z`, and the square overflowed.
  It now takes `2log|z|` for `log1p(z^2)` where the square overflows. Where the
  square is finite every value is bit for bit what it was.

## 0.1.54

- `ReactiveKernels.flatppl_source` writes `hmm_logdensity` and
  `hmm_log_weights_logdensity`, for one transition matrix, with
  ReactiveKernelsFlatPPL 0.1.7. For this each law has a second recipe, with one scan
  step per step of the series and the weights of the states in the carry. That of
  `hmm_logdensity` keeps the derivative with respect to a transition or initial
  weight that is zero. A derivative can exceed the range of `Float64` even for
  a finite log density. Prepared Julia kernels use the same passes as before.

## 0.1.53

- **Fixed:** the slope of three laws was wrong at single numbers, where a law holds
  a parameter at a limit of `Float64`: the negative binomial's in `log_r` was 0 at
  `log_r = 703.2177540083662` and where its penalty reaches the largest `Float64`,
  Weibull's in `log_k` was 1 at `log_k = 709.782712893384`, and a location-scale
  law's in `log_scale` missed a term at `log_scale = -1419.565425786768`. The values
  there and the slopes beside these numbers were right.

## 0.1.52

- `categorical_logit` and `categorical_logit_ref` compute their normalizer once
  for all observations that share the logits.
- `beta` from a mean logit and a precision computes its normalizer once for all
  observations that share them.
- `geometric(1.0).logpdf(0)` is 0 (it was NaN), and `lkj_corr_cholesky` of a
  1 x 1 factor is 0.
- The tails of `binomial` and its zero-inflated form keep a success probability
  below 1e-16: `binomial(10, 1e-17).ccdf(0)` is 1e-16 (it was 0).
- `standard_student_t(Inf).quantile(p)` is the normal quantile (it never
  returned).

## 0.1.51

- The FlatPPL form of a checked distribution parameter loads together with
  `ReactiveKernelsFlatPPL`. `flatppl_law` needs no back end, as before. This
  needs ReactiveKernels 0.2.335.

## 0.1.50

- `bernoulli` and `binomial` take `probit`, the standard normal quantile of
  `p`, in place of `p`. The log density and its gradient stay finite where the
  probability rounds to 0 or 1: an observed failure at `probit = 9` has log
  density -43.63, and from `p` it has `-Inf`.
- `ReactiveKernels.kernel_input_port(law, :p, DistributionKernelSources._normal_cdf)`
  finds that input, so a model compiler can bind a probit link's predictor
  to it.

## 0.1.49

- The gradient of `hmm_logdensity` with two hidden states takes about half
  the time. `normal_hmm_logdensity` and `exponential_hmm_logdensity` call it
  and gain the same amount. Reverse mode no longer stores the outcome of the
  check for lost weights at every step, and has nothing to undo for the scale
  of a step that keeps it. Values and gradients are unchanged.

## 0.1.48

- `hmm_logdensity`, and with it `normal_hmm_logdensity` and
  `exponential_hmm_logdensity`, evaluates two hidden states in one pass that
  stores no history and takes one `exp` per step. Values and gradients agree
  with the log-space law to rounding. Where a weight leaves the range of
  `Float64`, the log-space law still answers. One state, three or more states
  and the `log_weights` laws are unchanged.

## 0.1.47

- `ReactiveKernels.cpp_source` emits the densities that select a formula by a
  limit of `Float64`, where it refused them with `global numerical value ...
  must remain a runtime HAVE input`: Bernoulli and Binomial from `cloglog`,
  Gamma from its log rate, log scale or log mean, Beta and BetaBinomial from
  `logit_mu`, negative binomial from `log_r`, and the Gumbel log survival
  function. Values and derivatives in native Julia are unchanged.

## 0.1.46

- `ReactiveKernels.flatppl_source` translates the check of a parameter that
  depends on the trial point also in an arm of a condition, as when each row
  selects its own law. This needs ReactiveKernels 0.2.306.

## 0.1.45

- `ReactiveKernels.flatppl_source` translates the check of a parameter that
  depends on the trial point. The target answers NaN where Julia throws a
  `DistributionParameterFailure`. This needs ReactiveKernels 0.2.257.

## 0.1.44

- `flatppl_law` accepts selected mean and linked ports for negative
  binomial, Gamma and Beta responses. Gamma and Weibull also accept
  scale or log scale before shape. A Beta logit
  supplies both shapes without subtracting a rounded probability.

## 0.1.43

- `flatppl_law` accepts a `ports` tuple for a Poisson log rate or a
  Bernoulli or Binomial logit. The scalar constructor applies the inverse
  link once, including inside a broadcast.

## 0.1.42

- `flatppl_law` preserves the positive support of vector Exponential,
  ChiSquared, Gamma, InverseGamma, LogNormal and Weibull draws and the
  unit interval for Beta. The explicit broadcast keeps FlatPPL's
  posterior coordinate transform consistent with the scalar law.

## 0.1.41

- `ReactiveKernelsDistributionKernels.flatppl_law` formats a distribution
  kernel's positional arguments for use in a FlatPPL draw or density.
  It recognizes constructors by object identity and converts scales and
  count parameters where the target uses a different parameterization.

## 0.1.40

- Model adapters can use
  `DistributionKernelSources._checked_trial_distribution_parameter` for
  arguments computed from sampled variables. Failed positivity checks on
  nonfinite values or zero throw `ReactiveKernels.DistributionParameterFailure`.
  Finite negatives and failed ordinary constructor checks keep their
  `DomainError`. Requires ReactiveKernels 0.2.200.

## 0.1.39

- `binomial` at a logit and `negative_binomial2` compute the softplus of
  their never-positive argument (`-|logit|`, `-|log(mu / phi)|`) with
  ReactiveKernels' `rk_log1pexp_nonpositive`, which returns the same Float64
  value and partial there as `rk_log1pexp` with less arithmetic, so values
  and gradients are unchanged. Needs ReactiveKernels 0.2.73.

## 0.1.38

- Hidden Markov state posteriors normalize the smoothed probabilities at
  each step. This prevents row sums from drifting away from one on long
  sequences. Filtered log probabilities and path sampling are unchanged.

## 0.1.37

- For any finite nonnegative integer count, Poisson `logpdf` and `logkernel`
  return `-Inf` when the rate is positive infinity, whether supplied directly
  or obtained from `log_rate`. A finite log rate still contributes its log
  term when exponentiation underflows to zero.

## 0.1.36

- With ReactiveKernels 0.2.29 or later, `cpp_source` emits `normal.logpdf`
  from `have = (:x, :location, :log_scale)` in both runtimes, including
  portable gradients. The shared scale guard derives its limit from
  `floatmax(Float64)`. The reciprocal and the lazy tail formulas are unchanged.

## 0.1.35

- `chinese_restaurant_process(alpha, n)`, exported from
  `DistributionKernelSources` with its extracted
  `chinese_restaurant_process_logdensity(observed, alpha, n)`: the law of a
  random partition of `1:n` with concentration `alpha`, over a vector of
  cluster labels numbered in order of first appearance. Labels numbered in any
  other way have log density `-Inf`, another length than `n` throws
  `DimensionMismatch`, and an invalid `alpha` or `n` throws `DomainError`. The
  cost is linear in `n`.

## 0.1.34

- `beta_binomial` with no trials skips the rising factorials on every input
  route, and the logit route also skips deriving the shapes. At valid
  parameters the log density stays exactly 0 and its gradient exactly 0, and
  a zero-trial term does less work. Invalid parameters keep their
  values: an infinite shape, shape sum or precision, or a `NaN` mean logit,
  gives `NaN`, and a nonpositive precision or a count off its support gives
  `-Inf`. At those invalid parameters the gradient of a zero-trial term is
  now 0 instead of `NaN`.

## 0.1.33

- `binomial` at a logit no longer tests every row for zero trials. The
  product it guarded is already zero at every logit except `NaN`. A row
  without trials and with a `NaN` logit now gives `NaN`; before, it gave 0.
  All other values are unchanged. The probability and `cloglog` inputs are
  unchanged.

## 0.1.32

- Accepts ReactiveKernels 0.2 (compat `"0.1.674, 0.2"`). The law kernels use
  explicit `@recipe` declarations for alternative producers.

## 0.1.31

- `logpdf` returns `-Inf` with zero gradient for nonpositive or NaN values
  of the following parameters.
  - `gumbel`, `rayleigh` and `inverse_gamma` reject invalid scales.
  - `inverse_gaussian` rejects invalid means and shapes. A negative mean
    previously gave a finite log density at positive observations.
  - `weibull` rejects invalid scales, including negative `theta` values
    that previously raised `DomainError`.
  - `student_t` rejects invalid scales and degrees of freedom.
    `standard_student_t` also rejects invalid degrees of freedom.
  - `beta_prime` and `f_dist` check both shapes and both degrees of
    freedom, respectively.

  Negative log parameters remain valid. Standalone probability tails and
  quantiles are unchanged. A truncated density can still throw `DomainError`
  or return `NaN` when its normalizing probability uses invalid parameters.

  At an observation of `±Inf` or `NaN`, the zero gradient also needs
  Enzyme's select repairs `select_strong_zero`, `select_nonfinite_products`
  and `strong_zero_rules`. These are on Enzyme's dogfood line. With
  registered Enzyme 0.13.221, an invalid `nu` gives a `NaN` derivative in
  `chi_squared`'s observation slot at a `NaN` observation, and in
  `student_t`'s scale slot at an infinite or `NaN` observation.

## 0.1.30

- Every alternative producer in the law kernels is declared with `@recipe`,
  and each name is defined above the statements that read it: a scale law's
  link `@recipe scale = _exp_link(log_scale)` now follows
  `log_scale = log(scale)`, the statement that defines the name it reads.
  Values and derivatives are unchanged. This is the form ReactiveKernels 0.2
  requires; this release requires ReactiveKernels 0.1.674, the first to
  accept `@recipe` without options.

## 0.1.29

- `chi(nu)` rejects degrees of freedom outside `nu > 0`, as `chi_squared`
  and `gamma` do: its `logpdf` is `-Inf` with a zero slope for every
  `nu <= 0` and for a NaN `nu`. Before, its normalizer evaluated
  `loggamma(nu / 2)` unguarded, so every endpoint threw a `DomainError`
  where Γ(nu/2) is negative (`nu = -1`), and elsewhere the density was
  finite at `x > 0` (`nu = -3`), `+Inf` at `x = 0`, and NaN for a NaN `nu`.
  The tails and `quantile` now equal `chi_squared`'s at `x^2` for every
  `nu`, including the `DomainError` that `SpecialFunctions.gamma_inc`
  raises for both laws at `nu < 0` and `x > 0`.
- `inverse_gamma(shape, scale)` had the same unguarded `loggamma(shape)`:
  its density was finite at `shape = -1.5` and threw at `shape = -0.5`. Its
  `logpdf` is now `-Inf` with a zero slope for every `shape <= 0` and for a
  NaN `shape`, as `gamma`'s is, and its log tails are `gamma`'s at `1 / x`.
  A negative `scale` still throws from `log(scale)`.

## 0.1.28

- `negative_binomial2` accepts real observations. Nonnegative whole counts
  have the same log density as integer observations; fractional, negative and
  nonfinite observations return `-Inf`. This applies to both `mu` and `log_mu`
  and to the sum of the split `logkernel` and `lognormalizer` endpoints, without
  converting counts to integers. Its `cdf` and `ccdf` accept real boundaries,
  including counts through `floor(observed)` and handling infinite boundaries.

## 0.1.27

Requires ReactiveKernels 0.1.586.

- More laws take a parameter in link space, each as a recipe from a named
  port that `ReactiveKernels.kernel_input_port` finds: `gamma` gains `log_mu`
  and `log_scale`, with `mu` as a parameter of its own; `weibull` `log_k`;
  `negative_binomial2` and `inverse_gaussian` `log_mu`; `negative_binomial`
  `log_r`; `beta` and `beta_binomial` `logit_mu`, with `mu`, `precision` and
  `mu_complement`, the complement of the mean as the log odds supply it;
  `bernoulli` and `binomial` `cloglog`. `beta` and `beta_binomial` derive the
  mean, its complement and both shapes from the log odds without subtracting
  rounded values. Bound with `mu` and `mu_complement` together, they take the
  log odds as `log(mu) - log(mu_complement)`, which is finite where the mean
  has rounded to one; from `mu` alone the log odds are `logit(mu)`, as before.
  No port or endpoint is removed.
- A location-scale law given `log_scale` standardizes as `(x - location) *
  exp(-log_scale)` and no longer computes `scale`; values can differ from the
  division in the last places, and a log scale whose exponential overflows or
  underflows still gives the law's value. Observations in a plate that share
  the log scale share one reciprocal scale. `exponential` given `log_scale`
  alone and `gamma` given `log_rate` alone multiply by `exp(-log_scale)` and
  by `exp(log_rate)` in the same way, one exponential per call for
  observations that share the coordinate, and keep their own formulas for a
  coordinate whose exponential is not representable. `bernoulli`, `binomial`
  and the zero-inflated binomials derive `p` from a supplied `logit` with
  `LogExpFunctions.logistic`.
- A density given a log coordinate names its test of that coordinate as a
  value of its graph, which the reciprocal and the selection of the tail
  formula both read (the helper kernel `_representable_link` for the
  location-scale laws and `exponential`; `representable` in Gamma's). A plan
  from `log_scale` or `log_rate` lists that value as one recipe more. A plate
  whose cells share the coordinate holds the value before its cells and
  decides the selection once per call, a batched plate
  (`plate(spec; have, want, batched)`) as well as an authored one, so the
  cells of the ordinary formula hold no statement of the tails.
- The Gamma log density uses a scalar derivative rule in the log-rate tails.
  Native reverse mode preserves the unit-shape slope `-exp(log_rate)` at a
  finite positive observation even when the rate-observation product underflows.
  At large positive log rates, it also preserves finite observation gradients
  when the shape term divided by a subnormal observation overflows before
  the rate is subtracted.
  CPU JAX still gives a zero observation slope at log rate −740.
- A law given a parameter and that parameter's logarithm together reads both,
  as in 0.1.17 (Normal, Cauchy, Laplace, Logistic, Student-t, LogNormal,
  Exponential, Gamma with a rate): the route of the log coordinate states its
  cost, so it is taken only where the logarithm is supplied alone.
- `lognormal` gains the endpoints `logkernel` and `lognormalizer`. It,
  `poisson`, `binomial` and `negative_binomial2` derive both from their
  authored `logpdf` with `ReactiveKernels.@additive_endpoints` instead of
  writing them beside it.
- `beta_binomial` given `logit_mu` and `precision` is the same three rising
  factorials at every trial count and precision as given its shapes
  (0.1.18), from shapes of the smallest normal number on.
  `negative_binomial` given `log_r` takes the rising factorial of its shape
  as it does given `r` (0.1.19). It shifts the shape by one only where the
  shape is below the smallest normal number, so an ordinary shape costs the
  two log-gammas of a long count and no more.

## 0.1.26

- `lognormal(location, scale).logpdf(x)` has a zero derivative in `x`,
  `location` and `scale` at `x <= 0`, where it is the constant `-Inf`.
  Ordinary reverse differentiation gave infinite slopes there, although the
  value was right: `logpdf` passed `log(x) = -Inf` to the normal law, whose
  standardized value `(log(x) - location) / scale` then has an infinite slope
  in the location and scale. A mixture weighs a component's slope by that
  component's weight, which is zero where its density is, so a `MixtureModel`
  with a `LogNormal` component and an observation at or below zero had a NaN
  gradient in every parameter (`0 * Inf`). `logpdf` now evaluates the normal
  law at a finite placeholder `log(x) = 0` off the support and then selects
  `-Inf` at `x <= 0`, so nothing infinite reaches the derivative. Values are
  unchanged, including at zero scale.

  A `LogNormal` likelihood plate is slower: the selection reads each cell, so
  the plate is no longer taken out of its sum as `n * a + c * sum(t)`
  (`summed_plate_factors.jl`). Timed in one process with the previous law,
  rotating through both for nine rounds on a loaded host, density and gradient
  took 4-5% and 13-14% longer at n = 100 and 25-32% and 31-43% longer at
  n = 1000 (one run on this release's base, one on an earlier one). Taking the
  `-Inf` from arithmetic instead keeps that factoring but is wrong at zero
  scale: a zero-scale normal law is `+Inf` at its location, so `density - Inf`
  is NaN at location 0.

## 0.1.25

- The hidden Markov probability laws (`hmm_logdensity`,
  `normal_hmm_logdensity` and `exponential_hmm_logdensity`) weigh each
  forward step in probability space when there are more than two states.
  One- and two-state chains retain the log-space fold, which already uses
  at most K exponential/logarithm pairs per step and needs no scaling or
  second history column. Beside each log weight the probability-space forward
  scan keeps its scaled weight `exp(alpha - c)`, with the step's shift `c`
  fixed before the step (the previous step's largest log weight plus the
  step's largest log emission), and gives state j the term
  `c + log(sum_i transition[i, j] * scaled_i)`: K `exp` and K `log` per step,
  where the log-space fold took K(K - 1) `exp`/`log1p` pairs, and no
  transition weight is taken to the log scale. A destination whose shifted
  sum falls below 2^-1000 (an underflowed term may be missing) or is not
  finite, and every destination of a step whose shift is not finite, keeps
  the exact log-space fold over the logarithms of its weights.
  Values agree with the log-weights twins at the logarithms of the weights to
  rounding (no longer to the bit), and gradients to rounding. Where the
  probability-space sum is used, a zero transition weight can have a finite
  gradient; the log-space form multiplies the infinite slope of `log(0)` by
  a zero. A finite tie keeps
  the softmax derivative `(1/2, 1/2)`. A negative transition weight throws a
  `DomainError` as before. The log-weights twins and every state posterior
  are unchanged.
- The compat floor is ReactiveKernels 0.1.569. The probability laws choose
  between the two passes with a lazy branch, and that release lowers the
  branch's arms with the enclosing kernel's buffers. With an older
  ReactiveKernels, every call of these laws allocates.

## 0.1.24

- `multinomial(n, p)`, exported from `DistributionKernelSources` with its
  extracted `multinomial_logdensity(observed, n, p)`: the law of
  `Distributions.Multinomial(n, p)` over a vector of counts, multinomial
  coefficient included. `p` must be nonnegative and sum to one (an integer
  `p` is that many equally likely categories) and `n` nonnegative, else
  `DomainError`; counts that are not nonnegative integers or do not sum to
  `n` have log density `-Inf`, and counts of another length than `p` throw
  `DimensionMismatch`. A zero count takes a constant arm, so a zero
  probability observed zero times contributes `0 log(0) = 0` with a finite
  derivative. The count-only coefficient reads no probability, so many
  events sharing `p` keep it out of the probability-dependent cells.

## 0.1.23

- Every continuous law's probability tails (`cdf`, `ccdf`, `logcdf`,
  `logccdf`) have a zero derivative in `x` and in every parameter where they
  are constant: at an infinite `x`, and outside a law's support. Ordinary
  reverse differentiation gave a NaN there for `lognormal`, `normal`,
  `cauchy`, `laplace`, `logistic`, `student_t`, `gumbel`, `exponential`,
  `weibull`, `gamma`, `rayleigh` and `chi`, and an infinite slope for
  `gumbel` and `rayleigh` on a `-Inf` log tail, although each value was
  right. Each computed an infinite intermediate whose slope in a parameter
  is infinite, such as the standardized value `(x - location) / scale` at
  `x = ±Inf`, then multiplied that slope by the tail's zero density
  (`0 * Inf`). `lognormal` reached it by passing `log(x) = -Inf` to the
  normal law at `x <= 0`. Each endpoint now returns its constant from a lazy
  arm before that arithmetic: the `location_scale` laws at `x = ±Inf` (which
  also covers `lognormal` at `x <= 0` and `x = Inf`), `student_t` and
  `gumbel` by taking an infinite `x` as the same infinite standardized value,
  and `exponential`, `weibull`, `gamma`, `rayleigh` and `chi` at `x = Inf`
  (and `gamma`'s log tails at `x <= 0`). Values are unchanged. A discretized
  lognormal delay `cdf(d + 1) - cdf(d)` over `d = 0, 1, …` has a finite
  scale gradient.
- `weibull(k, theta).logcdf` and `exponential(scale).logcdf` keep their
  relative accuracy once the CDF rounds to one. They were `log(-expm1(-u))`,
  which returns `0.0` there (at `x = 400`, `k = 1`, `theta = 11`: `-1.11e-16`
  against `-1.61e-16`); `LogExpFunctions.log1mexp(-u)` returns about
  `-exp(-u)`. Requires ReactiveKernels 0.1.466, whose `cpp_source`
  translates `log1mexp`, so both endpoints still emit C++.

## 0.1.22

- The gamma log tails beyond the probability range (`gamma`, `chi` and
  `inverse_gamma` `logcdf` and `logccdf`) call ReactiveKernels' derivative
  rules for the lower series and the upper continued fraction. Values are
  unchanged to the bit; their derivatives come from the rule's own pass, which
  is faster under Enzyme reverse and exact to rounding at integer shapes.
  Requires ReactiveKernels 0.1.465.

## 0.1.21

- The lower series and upper continued fraction behind the gamma log tails
  (`_gamma_log_lower_series`, `_gamma_log_upper_cf`) now live in
  ReactiveKernels, which also uses them to emit `gamma_inc` as C++; this
  package imports them and its results are unchanged. Requires ReactiveKernels
  0.1.461, with which the `gamma` kernel's `cdf`, `ccdf`, `logcdf` and
  `logccdf` emit through `cpp_source`.

## 0.1.20

- `dirichlet_multinomial` reads the same recorded Stirling-threshold helper
  as the owned log-rising-factorial source. Its numerical threshold is
  unchanged. Requires ReactiveKernels 0.1.444, which also supports C++
  emission of the composed `negative_binomial2` density with runtime counts,
  means and precisions. Ordinary Enzyme differentiation of an active
  log-gamma call needs a `digamma` math-library symbol; an R host can bind
  that emitted symbol to Rmath's `Rf_digamma`. Primal acceptance is verified;
  the tested ordinary-Enzyme21 builds still fail NB2 precision-gradient
  acceptance. The backend-only reproducer is retained under
  `benchmark/cpp_export/nb2_reverse.txt` in the repository root.

## 0.1.19

- `negative_binomial(r, p)` and `dirichlet_multinomial(n, alpha)` keep their
  shape and concentration terms at a large shape. Both wrote the log rising
  factorial as the difference `loggamma(y + a) - loggamma(a)`, which loses
  its increment once `a` is large (absolute error about `eps * a * log a`):
  `negative_binomial` was 1e-3 off at `r = 1e12` and 4 nats off at
  `r = 1e15`, where the reverse pass also rounded the shape's slope to 0, and
  `dirichlet_multinomial` was 73 nats off at a total concentration of 1e16,
  with a positive log density. `negative_binomial` now calls `logrising`, as
  `negative_binomial2` does, and tends to the Poisson. `dirichlet_multinomial`
  takes `logrising` for its shared term, and for every cell once any
  concentration reaches 256; while all are below 256 its cells keep the
  difference with the retained `loggamma(alpha)`, which is accurate there. It
  tends to the multinomial.

## 0.1.18

- `beta_binomial`'s density keeps its dependence on the mean at a large
  precision. With more than 64 trials, or a precision `alpha + beta` above
  2^30, it was `logbeta(k + alpha, n - k + beta) - logbeta(alpha, beta)`: both
  terms are about `-(alpha + beta)` times the entropy of the mean, so their
  difference lost digits from a precision of about 1e9 on and was exactly 0
  from about 1e20, leaving `lchoose(n, k) > 0` for every row whatever the
  mean, with a gradient to match. A sampler or optimizer could climb into
  that region (a pilot of 45,000 rows read about 4e6 above its posterior
  there). For positive shapes the density is now the three log rising
  factorials at every trial count, which tend to the binomial density and
  its gradient. Its `cdf` and `ccdf` sum the same terms the same way.
  Nonpositive or NaN shapes keep the previous form. Requires ReactiveKernels
  0.1.431.

## 0.1.17

- **Breaking:** the fused whole-vector GLM objects `normal_id_glm`,
  `bernoulli_logit_glm`, `poisson_log_glm`, `binomial_logit_glm`,
  `neg_binomial_2_log_glm`, `categorical_logit_glm` and `ordered_logistic_glm`,
  their `*_GLM_KERNEL_SOURCE` and `*_GLM_SOURCE` strings and the
  `normal_id_glm_lpdf` derivative rule are removed. Write the per-observation
  law in a plate over the linear predictor, for example
  `plate(y, eta) do yi, ei; poisson(; log_rate = ei).logpdf(yi) end` with
  `eta = X * beta`, and sum it.

## 0.1.16

- `standard_student_t`'s density, and with it `student_t`, is a factor that
  reads only the degrees of freedom, `-(nu + 1) / 2`, times `log1p(z^2 / nu)`.
  The helper `_student_log1p(nu, z)` returns that logarithm and the law
  multiplies outside the call, so a summed plate whose cells share `nu` takes
  the factor out of its row sum and the reverse pass differentiates it once
  per call instead of once per row. `_student_log1p` computes
  `log1p(z^2 / nu)` as written wherever the quotient is finite and takes the
  form that never squares `z` only where the quotient overflows; no row
  branches on `abs(z) > sqrt(nu)` any more. Values agree with the previous
  kernel to rounding and the density stays finite where `z^2` overflows
  (`test_student_kernel.jl` checks the logarithm against an extended-precision
  reference to 4 eps on both sides of `sqrt(nu)`, zero, infinite and NaN
  arguments, infinite `nu`, the `DomainError` of a negative `nu`, and the
  ordinary reverse gradients of a summed plate). The ordinary reverse gradient
  of a Student-t regression over 2000 rows takes 48.3 to 22.1 µs at a linear
  location, 89.8 to 40.8 µs with an exp link and 47.3 to 24.4 µs with a
  gathered intercept (Julia 1.10.12, Enzyme `dogfood` 0.13.221, a Linux fleet
  host under a load of 20 to 50; Normal controls in the same runs moved by
  less than 6%).
- `_student_log_kernel` and `_student_log_kernel_at_log_abs` are removed. A
  caller writes `ifelse(nu == Inf, -0.5, -(nu + 1) / 2) * _student_log1p(nu, z)`
  and `_student_log1p_at_log_abs(l, nu)` with the same factor. The
  log-magnitude form at an exponential (`ReactiveKernels._rk_log_abs_form`)
  is registered for `_student_log1p`.

## 0.1.15

- `binomial`'s logit route (`logkernel` and `logpdf` at a supplied logit)
  evaluates one shared softplus and has no branch on the logit:
  `weight * logit - n * log1pexp(-abs(logit))`, with the weight `observed` at
  a nonpositive logit and `observed - n` at a positive one. Values agree with
  the previous two-arm form to rounding; zero and full counts, zero trials,
  infinite and NaN logits and the score on both sides of zero are unchanged
  (`test_binomial_logit_kernel.jl` checks them against an extended-precision
  reference). The ordinary reverse gradient of a Binomial-logit observation
  plate takes about a quarter less time: 34.3 to 25.3 µs for 2000 rows and
  five covariates (Julia 1.10.12, Enzyme `dogfood` 0.13.221, a Linux fleet
  host, both kernels timed in one process). The density takes the same time.

## 0.1.14

- `negative_binomial2` exposes `logkernel(observed)` and
  `lognormalizer(observed)`. Their sum is the full log density. The
  normalizer depends only on the observed count and the kernel uses the
  log rising factorial for the shape-dependent term.
- The prepared standard Normal log-CDF supports direct reverse
  differentiation with registered Enzyme on Julia 1.10.

## 0.1.13

- `beta_binomial.logpdf`, including `BetaBinomial2` responses, uses log rising
  factorials for up to 64 trials when positive shapes sum to at most 2^30.
  The value and shape partials share product recurrences, avoiding digamma
  calls in the small-count reverse pass. Larger counts and shapes retain
  the existing log-beta calculation. Requires ReactiveKernels 0.1.284.

## 0.1.12

- `rk_ordinal_stopping_logtail(t, eta, d, effects, row, k, link, upper)` is
  the stopping-ratio ordinal law's log tail, `log P(Y <= k)` or
  `log P(Y > k)`. The upper tail is the sum of the stages' log-CCDFs. The
  lower tail takes `log1mexp` of that sum once the survival is below 1/2,
  and otherwise log-sums the category masses, so a CDF below `floatmin` keeps
  its finite logarithm. `rk_ordinal_stopping_tail` is now its `exp`.
- The stopping-ratio helpers (`rk_ordinal_stopping_logpdf`, the tails) loop
  over every stage, `length(t)`, and mask the stages past the level. Their
  JAX translation is then a counted loop that `jax.grad` reverses; the loop
  to the observed level was a `while_loop`, which JAX differentiates forward
  only.

## 0.1.11

- Normal HMM emissions share one runtime nonzero-scale check across the
  emission plate, retaining the existing guarded Normal calculation whenever
  a scale is zero. Empty inputs, scale checks and ordinary gradients preserve
  their behavior. In a paired three-process comparison, the natural HMM's
  ordinary density takes 3–6% less time with unchanged allocations. Native and
  JAX emission retain runtime observation lengths. Requires ReactiveKernels
  0.1.235.

## 0.1.10

- Add guarded density adapters and authored constructor checks for discrete
  Distributions mappings in ReactiveKernelsPPL. The checks translate to JAX
  from the same source used by native execution.
- Poisson's shared observation port accepts real values. Its density returns
  `-Inf` for nonintegers and supports integer-valued observations beyond the
  machine integer range. CDF endpoints include counts up to `floor(observed)`
  and handle infinite bounds and NaN explicitly.

## 0.1.9

- The Student-t log kernel declares its form at `log|z|` to ReactiveKernels'
  stable rewrites, so a half-Student or half-Cauchy prior at `exp(u)` reads
  `u` directly. Requires ReactiveKernels 0.1.216.

## 0.1.8

- Bernoulli, Binomial and zero-inflated Binomial product-mixture laws accept
  a singleton position row in each parameter matrix independently. A `1 × K`
  matrix shares its row across all observations; an `N × K` matrix keeps one
  row per observation. All matrices still need one column per mixture weight.
  Empty events accept zero or one row and contribute `log(sum(weights))`.
- Binomial probability and logit routes expose their bound log coefficient
  under a data-only support guard, allowing nested preparation to cache it
  even when some components cannot produce the observed counts.

## 0.1.7

- Incomplete-beta and Student-t tails use ReactiveKernels' shared fraction
  value/partials graph. Reflection selects the fraction's arguments before
  its call, so batched JAX gradients avoid two reflected fraction evaluations
  and a reverse tape over the iterations. Endpoint guards remain lazy.
  Requires ReactiveKernels 0.1.202.

## 0.1.6

- Add `icar_rows_logdensity(phi, node1, node2)` and
  `icar_cols_logdensity(phi, node1, node2)`: independent unit-scale ICAR
  fields over one graph, the rows (field `k` is `phi[k, :]`) or the columns
  (field `k` is `phi[:, k]`) of a matrix. The density is the sum of
  `icar_logdensity` over the fields, computed in one plate over the edges
  with a plate over the fields inside each edge cell; no per-edge or
  per-field vector is filled.

## 0.1.5

- The hidden-Markov laws and their state-posterior twins' helpers record
  their sources (`ReactiveKernels.@_record_source`), so ReactiveKernels'
  `jax_source` (0.1.132) translates the laws. Native execution is unchanged;
  the helpers stay `@inline`. Requires ReactiveKernels 0.1.132.

## 0.1.4

- Add a state-posterior twin for each hidden Markov law, taking the law's own
  arguments: `hmm_state_posterior`, `normal_hmm_state_posterior` and
  `exponential_hmm_state_posterior`, and the log-weight twins
  `hmm_log_weights_state_posterior`, `normal_hmm_log_weights_state_posterior`
  and `exponential_hmm_log_weights_state_posterior`. Each returns the smoothed
  state probabilities (`probabilities[t, k]`), the filtered log probabilities
  (`log_filtered[t, k]`) and the `log_transition` weights the law reads.
  `hmm_state_posterior_name(law)` names a law's twin.
- Add `draw_hmm_states(rng, posterior)` and `draw_hmm_states!`: one exact draw
  of the state path from a twin's value (forward filtering, backward
  sampling), with `rng` as the only source of randomness.
- The laws and their twins share one forward-pass kernel and one log-emission
  kernel per family. Densities are unchanged.

## 0.1.3

- Add Gumbel, Rayleigh, Chi, Chi-squared, inverse-Gaussian, BetaPrime and F
  density/tail objects with shared parameter normalization. BetaPrime and F
  share log-domain beta tails that retain extreme odds without rounding away
  the smaller tail; inverse-Gaussian tails retain the scaled-normal difference.
- Add inverse-Gamma log tails, share Student-t normalization and log tails,
  and preserve Weibull's exact density limits at zero.

## 0.1.2

- Add lower- and upper-truncated LogNormal objects with zero-argument
  `mean()` and `var()` endpoints. Nonpositive lower bounds give ordinary
  moments. Stable tail arithmetic remains visible to binding and native AD.
- Add Gamma log-CDF and log-survival graphs with shared normalization and
  runtime series/continued-fraction loops. Preserve shape derivatives at
  shape one and the support boundary at zero.
- Add a DirichletMultinomial graph with shared concentration normalization
  and count-only coefficients evaluated at binding. Reject invalid counts
  and totals with `-Inf`, retaining dimension errors.
- Expose shared and data-only arithmetic in scalar family densities. Require
  RK 0.1.59 for Boolean negation in the new moment support guards.

## 0.1.1

- Add stable `logcdf` and `logccdf` endpoints for Normal, Cauchy, Laplace,
  Logistic, LogNormal, Exponential and Weibull. Normal and probit ordinal
  log tails use the scaled complementary error function through
  `SpecialFunctions.logerfc`, so positive masses remain representable in
  log space beyond probability-space underflow.
