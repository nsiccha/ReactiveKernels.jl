# JAX partial centering

`jax_source(built, plan; cells)` emits a module whose log density takes the
partial centering of selected latents as an argument. A JAX sampler can adapt
the centering while it runs, for example pooled across chains on a GPU, and
one compiled function serves every centering. The chart is part of the RK
graph, so the location and log-scale it reads are computed once and shared
with the model's own terms. A chart composed in JAX around the
model-coordinate module repeats that work: on the model below with 200 groups,
its compiled value and gradient had twice the matrix products of the model's
own (`benchmark/jax_chart_sharing.jl`).

## Cells

`cells` has the grammar of
[`adaptive_centering_problem`](rkppl.md#Adaptive-partial-centering). Each entry
names a whole latent and gives its `location` and `log_scale`. The latent's
support transform must act on each coordinate alone: identity, positive or
bounded. The chart acts on its packed coordinates, so the endpoints are on that
scale: for `level .~ LogNormal.(mu, sd)` they are `mu` and `log(sd)`. Each is a `Real` constant or the name of a scalar or latent-shaped
value in the graph; append a missing one with `merge(model, quote … end)`.
`target` is the centering `t` the model authors for the latent: `0.0`, the
default, for a non-centred latent, and `1.0` for a centred one. A `source`
field is refused, because the centering is a runtime argument.

```@example jax_centering
using ReactiveKernels, ReactiveKernelsPPL, Random

model = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    log_tau ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    z_location = X * beta
    z_log_scale = log_tau
    effect = z_location .+ exp(log_tau) .* z
    y .~ Normal.(effect[g], sigma)
end
rng = Xoshiro(1)
J, K, N = 8, 3, 40
plan = model(; J, K, X = randn(rng, J, K), g = rand(rng, 1:J, N)) | (; y = randn(rng, N))
built = build_kernel(plan)
cells = (z = (location = :z_location, log_scale = :z_log_scale, target = 0.0),)
source = jax_source(built, plan; cells)
filter(contains(r"^(def [a-z]|CELLS)"), split(source.text, '\n'))
```

The result lists the signatures of the module's functions, without its
underscore helpers, and its `CELLS` constant. Without `cells`, `jax_source`
emits the same module as before, byte for byte.

## The chart

Write `ℓ` and `s` for a cell's location and log-scale at the model point, `t`
for its target and `c` for its chart value. Elementwise, the module's
coordinate `q` and the model's coordinate `m` are related by

- `q = c·ℓ + exp(c·s)·(m − t·ℓ)·exp(−t·s)`,
- `m = t·ℓ + exp(t·s)·(q − c·ℓ)·exp(−c·s)`.

The log density in the chart adds `(t − c)·s` to the model's for each element
of the cell; a scalar log-scale counts once per element. At `c = t`, `q = m`
and the functions give the model-coordinate module's values. Unselected
coordinates pass through unchanged. A location or log-scale never reads its
own cell, so the map is triangular.

## Functions

Each function takes `(q, chart, **prepared)`, or
`(q, discrete, chart, **prepared)` with integer parameters. `chart` is a dict
with one entry per cell, keyed by the cell's name (a submodel's latent by its
scoped name, `"lv.z"`): a Python float or 0-d array, such as `{"z": 0.3}`, or
an array of the latent's shape for one chart value per element. Pass it as
an argument of the jitted function: one compile then serves every chart value.
Python floats and float64 arrays share that compile; an array of another dtype
traces the function again. `prepare_data` is unchanged, because the chart is
never data.

| Function | Returns |
| --- | --- |
| `log_density` | The sampler target in chart coordinates |
| `log_prior`, `log_likelihood` | The model's, at the model point |
| `log_jacobian` | The model's support Jacobian plus the chart term `Σ (t − c)·s` |
| `constrain` | The constrained values at the model point, plus the requested `values` |
| `to_model` | The packed model coordinates, in the model-coordinate module's layout |
| `from_model` | `from_model(u, chart, **prepared)`: the chart coordinates of model coordinates `u`, the inverse of `to_model`; emitted when no cell reads another charted latent |
| `endpoints` | `{cell: {"location": ℓ, "log_scale": s}}` at the model point, scalars or latent-shaped arrays as authored |

`CELLS` lists the cells in level, then packed-coordinate order, each with its
`name`, `target` and `level` (from 1). A cell's packed positions are those of its
parameter in `PARAMETERS`, or in `parameters(prepared)` when sizes read data.
Draws in model coordinates come from `constrain(q, chart, **prepared)` or
`to_model`.

A location or log-scale may read another selected latent, as in a hierarchy
whose unit effects are centred about their group's effect. It then reads that
latent's model value. These reads order the cells into levels, and a level is
mapped after the levels it reads. Reads of a cell's own latent, cycles and
transforms that mix coordinates (simplex, ordered, Cholesky factors) are refused. `markov_chains` marks cannot be combined
with `cells` yet. A selected latent's packed coordinates are chart coordinates,
so a model whose generated program would still read them directly, rather than
through the latent's model value, is refused with an error naming the read.

## Re-charting a state

A sampler that changes the chart moves each state to the new chart at the same
model point. For a cell going from `c` to `c′`, with `ℓ` and `s` from
`endpoints(q, chart, **prepared)`, the new coordinates are
`q′ = c′·ℓ + exp(c′·s)·(q − c·ℓ)·exp(−c·s)`. Without nested cells this is
`from_model(to_model(q, chart), chart′)`.

The endpoints are taken at the model point, which re-charting keeps, so one
`endpoints` call serves every cell, nested ones included. The log density
changes by `Σ (c − c′)·s`, the negative log-determinant of the map. To move a
stored gradient without evaluating the density, pull it back with `jax.vjp`
through the inverse map together with its shift, with cotangent
`(gradient, -1.0)`. The shift is not constant: it depends on whatever the
log-scale reads, here `log_tau`. The map alone misses that term.

The consumer below implements the re-chart as `rechart` and checks it against
evaluation at the new chart. An array endpoint has the latent's shape, so
`rechart` flattens it in Julia's column-major order to match the packed block.
The consumer prepares data of other sizes than the Julia example, because the
module takes its sizes from the data.

```@example jax_centering
using Markdown # hide
path = joinpath(pkgdir(ReactiveKernels), "examples", "jax_centering.py") # hide
Markdown.parse("```python\n" * read(path, String) * "\n```") # hide
```

After `write("charted.py", source)`, run
`python examples/jax_centering.py charted.py` with a Python that has JAX. The
documentation build executes the Julia example; it displays the Python
consumer's source.
