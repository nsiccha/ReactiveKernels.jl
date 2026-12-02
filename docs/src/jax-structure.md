# JAX structure read-out

`jax_source(built, plan; structure = true)` adds the model's structure to its
module: for each observed statement, the value that feeds each parameter of its
distribution, and which elements of each parameter array each observation
reads. A consumer that adapts a reparametrization per model, such as an
initializer that fits a chart, reads these instead of a hand-written
description of the model. The read-out is computed from the program: indices
and weights are data-only definitions that `prepare_data` computes from the
bound data, so one module serves every data set.

```@example jax_structure
using ReactiveKernels, ReactiveKernelsPPL, Random

model = @rkppl begin
    mu_a ~ Normal(0, 1)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    beta ~ Normal(0, 1)
    a[1:J] .~ Normal.(mu_a, sigma_a)
    c[1:J] .~ Normal.(0, 1)
    centred = c .- sum(c) ./ length(c)
    mu = a[g] .+ beta .* x .+ centred[g]
    y .~ Normal.(mu, sigma_y)
end
rng = Xoshiro(1)
J, N = 4, 12
plan = model(; J, g = rand(rng, 1:J, N), x = randn(rng, N)) | (; y = randn(rng, N))
source = jax_source(build_kernel(plan), plan; structure = true)
filter(contains(r"^(def (observation_reads|structure_values)|STRUCTURE)"), split(source.text, '\n'))
```

Without `structure`, the module is unchanged.

## What the module adds

`STRUCTURE` is fixed by the program. Under `statements`, each observed
statement, keyed by its observed name, has its `family`, `link`, the name of
its `observations`, and its `roles`: `location` (the linear predictor, on the
link scale), `scale`, `trials` and so on. Each role says what `feeds` it: a
`parameter`, `data`, a `constant` (with its `value`) or a `computed` value
(with the parameters it `reads` and those it is `linear_in`). For each
parameter array it depends on, `arrays` lists the form of each read term.
Under `values`, each named value the read-out found linear in some parameter,
such as `mu` above, lists those parameters.

`observation_reads(prepared)` returns the terms' tables for the data that
`prepare_data` returned, nested as statement, role, array, list of terms:

| Form | Observation `i` reads |
| --- | --- |
| `index` | element `index[i]` (1-based, the array's column-major order) with weight `weight[i]` |
| `shared` | every element `j` with weight `rows[i] * columns[j]`: a scalar parameter, or a sum over an array |
| `matrix` | element `j` with weight `matrix[i, j]`, a data matrix the model multiplies |
| `everything` | every element: a dependence the read-out did not follow |

A weight that is not data, because it reads parameters (a noncentered
`sigma_a .* z[g]`, or a read inside `exp.(…)`), is `None`, and `STRUCTURE`
names the parameters it reads under `weight_reads`. The term still says which
element each observation reads. In the example, `c` is read by two terms: an
`index` with weight one, and a `shared` term with columns `-1/J`, the mean
taken over the array. As weights, the read is the identity minus one shared
direction. A table is an index or a weight per observation, or a matrix the
model already holds, so binding time grows linearly with the number of
observations. Add `parameters(prepared)[name]["start"]` to an element's
position, less one, for its packed position.

`structure_values(u, **prepared)` evaluates, at packed coordinates `u`, each
role's value under `statements` (the noise scale, the location per
observation; constants are in `STRUCTURE`) and each linear named value under
`values`. With [`cells`](jax-centering.md) it takes `(q, chart, **prepared)` like
every other function of a charted module, and gives the values at the model
point.

## What is followed

The read-out evaluates the model's definitions and predictor terms
abstractly. It follows broadcast arithmetic (`.+`, `.-`, `.*`, `./`, unary
minus), gathers by a data index, an array read elementwise at the
observations' length, sums and means of an array, products with a data
matrix, and elementwise functions such as `exp.` and `logistic.`, which keep
the index and drop the weight. A value is linear in a parameter when nothing
nonlinear in that parameter was applied to it. Anything else reads as
`everything` for an array and as a `shared` read without weights for a scalar,
which is exact for a scalar. Statements inside `@plate` loops, scans and
submodels are not followed yet.
