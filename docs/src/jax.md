# JAX source

Julia's `jax_source` emits a Python module that runs a supported graph boundary with JAX.

Add `packages/ReactiveKernelsJAX` from the same revision as ReactiveKernels.
Load it before calling `jax_source` or `jax_driver`. The core alone can read
a `JAXSource` and report its inputs, runtime checks and Python requirements.

## Emitted function

```@example jax
using ReactiveKernels, ReactiveKernelsJAX

@kernel quadratic(x::Float64, scale::Float64) = begin
    value::Float64 = scale * x^2
    return value
end

source = jax_source(quadratic; have=(:x, :scale), want=:value)
print(source)
```

Annotations or `types` supply port ranks. Input order follows the selected boundary.
An `AbstractVector{Float64}` uses dense storage by default. Julia can still receive a view.
If a test such as `v isa Vector` could choose a different answer for that view, export stops.

After the generated first line, `doc` adds a description verbatim, including backslashes and quotes. Pass a string, or `@doc(NAME)` for the docstring of a `const NAME = …`. For probabilistic models, `jax_source(built, bound; doc)` places it before the generated `Data:` and `Model documentation:` lists.

Typed `Float32` values keep `float32`, also in `prepare_data`;
beside `Float64` numbers they give `Float64`. Other floats
take `jax_source`'s `float_type` (`Float64`, or `Float32` without JAX's 64-bit
mode), as metadata reports.

`fma` of `Float64` or `Float32` values, also broadcast, rounds once, as in
Julia; `jax.grad` gives `(y, x, 1)`. Integer `fma` and `muladd` are
`x * y + z`. See [subnormals](#Subnormal-numbers-on-CPU).

For `qr(A)`, `rk_cholesky_lower(A)` and `L \ b`, see
[factorizations and triangular solves](jax-translations.md#Factorizations-and-triangular-solves).
`diagm(v)` builds a diagonal matrix. Loops and comprehensions preserve `axes(A,d)`.
For lists of numerical matrices, `prepare_data` builds the blocks below with
independent row and column counts, including zeros. Rectangular operations
and `pad_ragged` need common widths. Use `pad_ragged([], rank=2)` for empty lists.

For varying dimensions, pass column-major blocks and shape pairs to a plate.
`M = reshape(block, (rows, cols))` checks the valid length. One `:` infers a
dimension. Helpers and subsequent plates retain `size`, `length`, scalar
indexing, `vec`, broadcasts, [products](jax-matrices.md#Broadcasts-and-products-of-a-reshaped-block)
and whole reductions. [Row and column sums](jax-matrices.md#Row-and-column-sums)
keep the reduced axis at length one.
`M[:, j]` and `view(M, :, j)` check `1 ≤ j ≤ cols` even for zero rows.
For shapes `(2,2)` and `(1,3)`, `M[:, 2]` selects block entries 3–4 and 2,
respectively. Padding contributes neither values nor derivatives.
[Packed matrix results](jax-matrices.md#Packed-results) return `(values, shapes)` even for empty matrices.

For a ragged row index `r`, `M[r, :]` and `view(M, r, :)` keep every column.
`sum(M[r, :] * b)` counts each selected row, including repeats. In
`M[r, :]' * w` the contraction uses only the valid rows. A ragged column
index beside a kept axis and two array indices including a ragged one
remain unsupported.

Plate cells and nested kernels support `(a, b) = row` and `(a, b) = f(row)`.
`(a,) = row` reads the first element.

Plate cells can return numerical tuples or named records, including nested
records, numeric arrays and [ragged row groups](jax-host.md#Groups-of-ragged-rows). Later plates can read those fields directly,
such as `r.prior + sum(r.pointwise.y)`. The emitted representation stacks each
leaf along the mapped axes and keeps ragged field lengths separate from the
record array's valid extent. Cartesian axes retain Julia's order, also through
`vec`/`reshape` of a record matrix (`vec`: valid records first), and empty
axes skip the cell body. These operations use ordinary JAX reverse differentiation.
Empty records written as `NamedTuple()`, `NamedTuple{()}(())` or `(;)` have the
same representation, including in nested results and kernels with no inputs.
Public named-record results use Python dictionaries, so an empty record is `{}`.
Record-valued plates can keep empty fields beside numerical leaves, including
in ragged cells. A plate of records with no numerical leaves remains unsupported.
A helper's `map` keeps each entry's shape and lengths: mapping records to a numerical field (`map(records) do r; r.nested.y end`) gives dense rows that indexing, `first`, `last`, `similar`, loops and `sum` read as arrays.

## Subnormal numbers on CPU

For nonzero `Float64` inputs below `floatmin(Float64)` in magnitude,
comparisons can silently fail. On the CPU tested with
JAX `0.12.2.dev20261226+d9060efac` and jaxlib
`0.12.2+nsiccha.zeta2`, both signs of `5e-324` and `1e-310` compared
equal to zero under `jax.jit` by default. For `beta(1.0, 2.0).logpdf(x)`,
the export gave `log(2)` at `-1e-310` instead of `-Inf`.
At `1e-310` the value agreed, but the first shape's derivative was
`-Inf` instead of −712.30.

Checking inputs misses products of normal numbers that become zero.
`JAX_CPU_FLUSH_SUBNORMALS=false` restored comparisons and products here,
but `log(5e-324)` gave −709.09 instead of −744.44.
See `benchmark/repro_jax_subnormal_branches.py`.

## Julia evaluation

Use Julia's result as the reference when testing the emitted module.

```@example jax
prepared = prepare(quadratic)
prepared(3.0, 2.0)
```

For a PPL model, `jax_source(built, bound)` exports the sampler boundary, data
preparation and coordinate metadata. Inspect `UNTRANSLATED` before passing raw
data. Definitions without a host translation still need prepared inputs.

For a top-level plate, `prepare_data` loops over cells to compute data-only
recipes that JAX cannot evaluate. Each value becomes a per-cell plate input.
It also resolves data-only conditions such as `y <= lower`, even when named
(`censored = y <= lower`) or nested inside a parameter's support guard.
For each pattern of decisions, it returns zero-based cell indices
(`<value>_lanes_<k>`) and the permutation that restores the original order
(`<value>_lane_order`). JAX runs a plate for each pattern in the source,
including empty groups. Each cell evaluates only its selected branches, as in
Julia. The same module handles every pattern.

A data-only positional call to a program-level `@kernel`
(`prepare(spec)(args...)`) runs in `prepare_data` as a host function of the
kernel's plan. Arguments can include anonymous functions or `do` blocks.
Parameter-dependent calls translate to JAX with captures as runtime inputs
(see [JAX helpers and submodels](jax-helpers.md#Helpers-with-loops-and-branches)).

A cell's vector argument arrives padded to the longest row. Broadcasting
into an array pads the same axes. `size`, `vec` and reductions, including
those over `dims`, use only valid entries. Padded sizes retain bounds
through `+`, `-` and `*`, as in `(1 + length(parameters)) * length(row)`.
JAX infers capacities from input shapes during tracing, so the emitted
source works for different sizes.

Ranges and arrays of equal valid lengths pad alike. A range repeats its
stop and a row repeats its last entry. `diff(x)` has one fewer valid entry
and repeats its last difference, if any. Empty and singleton rows have none.

Broadcasting two rows, as in `(x .- centres) ./ sqrt.(scales .^ 2 .+ s .^ 2)`,
uses Julia's result length for padding. Equal lengths stay unchanged.
A singleton expands to the other row's length. The module does not check
incompatible lengths that would raise Julia's `DimensionMismatch`. It rejects
different padding lengths on different axes (`x .* s'`).
`reduce(hcat, cells)` preserves Julia's columns for vectors and matrices.
Like `stack`, it raises at runtime unless every column fills the padded width.

For a response whose element type admits `missing`, pass `None` for each
missing entry to `prepare_data`. The module computes the presence mask,
so the same module handles every absence pattern.

Data-only `Iterators.product` over numerical ranges or arrays runs in
`prepare_data`, including host loops and `collect` (e.g.
`states = collect(Iterators.product(0:n, 0:m))`): support lengths remain
runtime data, first axis advances fastest, and empty axes and shapes are
preserved. Collected products of homogeneous numerical tuples cross to JAX as
one array per field with the same shape, independent of support lengths.

Input-free recipes (such as `states = collect(Iterators.product(0:1, 0:1))`)
also run in `prepare_data()` with `data = ()` or `data = NamedTuple()`,
including recipe chains with no dummy data input; pass the result via
`f(x, **prepared)`. Device-translatable constants stay in the functions and
numerical parameters stay runtime inputs.

Call `prepare_data(**raw)` with model names. Reserved or occupied names
(`class`, `lambda`, `id`) pass through `**data`. Invalid Python identifiers
like `r.g` become `r_g`. The returned mapping, `**prepared` and metadata
(`DATA`, `INPUTS`, `PREPARED`, `UNTRANSLATED`) share those names.

Pass read-only `PreparedData` as one argument (`jax.jit(lambda u, d: f(u, **d))(u, prepared)`) for one runtime array per dtype. Edit a `dict(prepared)` copy. JAX converts arrays on entry for traced indexing.

Pass `prepare_data` a vector of tuples, named tuples or structs as the
[list of its rows](jax-records.md).

Static prepared values (`StaticInt`, `StaticStr`, `StaticArray`) have one class per Python process, so results of separately emitted modules holding equal ones meet in `jax.lax.cond`, `scan` or `while_loop`.

A dotted cell latent, `v[i] .~ D.(args…)` with a length per index that data decide, has its dimensions, packed offsets, block table and argument entries computed in `prepare_data` when its arguments read data, scalar parameters or a shared array; an argument that reads a sampled array at the index, or an array of rank 2 or more at each index, raises `JAXEmissionError` for now.

Translation errors identify an unsupported operation instead of substituting a different computation. JAX compilation, device placement and differentiation belong to the Python consumer.

## Re-emitting a built model

Load Revise before the development packages. After emitter-method edits, run
`Revise.revise(edited_package; force=false)`, then `ReactiveKernelsPPL.jax_source(built, bound)`.
Retain both objects across edits. Rebuild them after construction or binding
changes. `benchmark/jax_emitter_iteration.jl` times repeated emission and
compares the module and bound inputs with a fresh process.

## Further JAX guides

- [JAX helpers and submodels](jax-helpers.md): shared submodel functions, helpers with loops and branches, [globals](jax-globals.md).
- [JAX host preparation](jax-host.md): data-only Julia in `prepare_data`; [integers](jax-data.md) in its data.
- [JAX translations](jax-translations.md): package-defined translations.
- [JAX runtime and derivatives](jax-runtime.md), [ODE solves](jax-ode.md): runtime checks, derivative rules, stable rewrites, ODE bridges.

The [Eight-schools example](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/eight-schools) explains the model and coordinate boundary that a PPL export must preserve.
