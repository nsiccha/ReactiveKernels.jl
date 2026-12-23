# JAX translations

Companion to [JAX source](jax.md): statistics reductions and package mappings; Base operations in helpers are in [Base operations](base-operations.md) and [Base operations in JAX helpers](jax-base-operations.md). The Julia that `prepare_data` runs is in [JAX host preparation](jax-host.md).

## Factorizations and triangular solves

For a dense `Float32` or `Float64` matrix `A`, use `F = qr(A)`, `R = F.R`
and `Q = Matrix(F.Q)`. Machine integers promote to floating point as in Julia.
The two projections share one unpivoted QR factorization. For an `m × n`
matrix, `Q` has `min(m, n)` orthonormal columns and `Q * R` reconstructs
`A`. On a tall matrix the explicit `Matrix` conversion selects thin Q from
Julia's implicit square operator. QR signs follow the numerical library.
For a full-column-rank matrix, make the diagonal of R positive by multiplying
each column of Q and the corresponding row of R by the sign of that diagonal
entry. JAX can differentiate both factors on tall, full-column-rank inputs.
On Julia 1.10.12, Enzyme 0.13.221 fails to differentiate the native signed
factor sum in `LinearAlgebra.getproperty`. A device cell with a padded matrix
of variable size cannot yet export its QR.

`rk_cholesky_lower(A)` reads only the lower triangle, including when unused
upper entries are nonfinite. It checks for square input and positive pivots,
with runtime checks masked by the enclosing branch or plate. Empty factors and
padded leading square blocks are supported. `diag(L)` reads the diagonal.
Data-only factorizations and solves run in `prepare_data`. Arithmetic follows
the module's `float_type`.

[Factorizations that report failure](dense-linear-algebra.md) return a Boolean
instead of running a check.

Use `LowerTriangular(A) \ b` or `UpperTriangular(A) \ b` with a square
matrix and a vector or matrix right-hand side. Only the selected triangle
contributes. For its inverse, solve against an
[identity matrix](dense-linear-algebra.md#Identity-matrices).
`norm(v)` computes a real vector's Euclidean norm with scaling
for large and small magnitudes.

## Symmetric eigendecomposition

`F = eigen(Symmetric(A))` exports one symmetric eigendecomposition of a dense
real matrix. `F.values` contains ascending eigenvalues and the columns of
`F.vectors` are orthonormal. Use `eigvals(Symmetric(A))` for eigenvalues alone.
The default and `:U` use the upper triangle, and `:L` uses the lower triangle.
When comparing Julia and JAX, compare reconstructed matrices or eigenspace
projectors because signs and bases within repeated eigenspaces can differ.
[`rk_try_symmetric_eigen(A)`](dense-linear-algebra.md#Factors-with-stated-signs)
fixes the signs. `F = svd(A)` is translated too, read as `F.U`, `F.S` and `F.Vt`.
The RK-owned `rk_symmetric_eigvals` and `rk_symmetric_eigvecs` use the upper
triangle and retain their authored derivative rules. A dynamically padded
matrix cannot be passed to the eigensolver because the padding would
contribute additional eigenvalues.

## Index of a vector maximum

Use `grid[argmax(signal)]` to select the grid entry at the first maximum of a
nonempty real vector. `argmax` returns a one-based integer index in both
device code and host preparation. The grid can be in any order. For example,
`signal = [1.0, 4.0, 4.0]` selects the second grid entry. As in Julia, the
first NaN wins and positive zero sorts above negative zero. An evaluated
`argmax` on an empty vector raises an error.

## Integer shifts

`x << n`, `x >> n`, `x >>> n` and their broadcasts follow Julia, as in
`cpp_source` (RK 0.1.590): a count at or beyond the width gives 0 (`>>`: the
sign), and a negative count shifts the other way. On operands known while
tracing the result is a Python integer, so it can size an array.

## Statistics reductions

With Statistics loaded (`ReactiveKernelsStatisticsExt`, RK 0.1.262), `mean(x)`, `mean(f, x)`, `var(x)` and `std(x)` translate, with the keywords `dims` (one integer known while JAX traces, or `:`), and for `var` and `std` also `corrected` (a literal `true` or `false`) and `mean`. Each is the core `sum`, `length` and `size` translation it composes, `sum(x) / length(x)` and `sum(abs2.(x .- m)) / (n - corrected)`, so a padded row or a `dims` reduction reads only its valid entries and `prepare_data` takes NumPy's spelling. Over `dims` the reduced axis keeps length one, as in Julia. An empty argument, or one entry with `corrected`, gives Julia's NaN. Before, Statistics' own methods, which branch, were refused as "the function `_mean` has loops or branches".

## Rows read at a prepared index

A row sum of gathered table rows, `vec(sum(A .* table[k, :]; dims=2))` in any
spelling the plan rewrite recognizes for every target
([rows read at an index](nonallocating.md#Rows-read-at-an-index)), such as
BRM's grouped HSGP term, has a grouped translation when `k` is prepared data.
When its groups average at least 16 rows, `prepare_data` groups the rows by
the table row they read, in blocks of 16. The compiled function reads each
block's table row once, multiplies it with the block's rows of `A` and returns
the sums in row order. Its reverse adds one row of cotangents per block
instead of one per row, which under `jax.vmap` over many chains replaces most
of an atomic scatter-add. Smaller groups keep the literal gather, and
`prepare_data` passes no extra arrays for them, so their functions compile the
same program as before. Values agree with the literal product up to the order
of each sum's terms; an index outside the table reads what the literal gather
reads. An `A` that broadcasts against the gathered rows, and an index the
functions compute, keep the literal translation.

## Package translations

A package extension can map its own callable during source emission. Julia execution is unchanged; ordinary `jax.grad` differentiates the emitted primal without a registered derivative rule.

Use `ReactiveKernels._jax_elementwise(::typeof(f))` for scalar calls and `f.(xs)`. Return a Python callable name, `name => source` defining a module-level helper, or `nothing` for fallback translation. This does **not** register ordinary array calls: Julia's `exp(A)` is a matrix exponential; `exp.(A)` applies scalar exponentials.

For a positional whole-function call, including an array-valued helper, define
`_jax_function_call(ctx::_JaxContext, ::typeof(my_function), args::Vector{_PyVal})`.
Qualify RK names with `ReactiveKernels`, as in the executable example below.

The annotations specialize RK's generic method. This positional hook follows scalar/elementwise mappings and precedes recorded/provider source and lowered code. It leaves keywords untouched.

Each argument has a Python expression `code` and Julia type `T`. Parenthesize operands. Return a `_PyVal` or call `_jax_traceable_or_lowered(ctx, f, args)` for source fallback.

`_jax_result(f, args, expression)` infers the native result type and rank from the call. Implement that result and shape with runtime expressions. It carries an input extent without deriving new lengths or padding axes. For shape-preserving elementwise calls, `_jax_elementwise_result(f, args, expression)` also preserves padded axes and packed shapes.

For changed shape or ragged structure, the full constructor is `_PyVal(code, T, static, extent, limit, padded)`. Short constructors default `static=false`, `extent=""`, `limit=""`, and `padded=0`.

| Field | Meaning |
| --- | --- |
| `static::Bool` | Known as a Python value while JAX traces; it can decide Python control flow. A JAX array is not static merely because its inputs are constants. |
| `extent::String` | Valid row length, packed matrix shape pair or collection of lengths or shapes. Empty without padding. |
| `limit::String` | Static upper-bound expression of a data-dependent integer, for loops and allocation; empty when absent. |
| `padded::Int` | Bitmask of padded axes (bit `k-1` for axis `k`), implicit for a vector; for a tuple, of its fields with a length. |

Use `_jax_function_call(ctx, reshape, _PyVal[block, shape])` with a padded vector and integer pair, or pass separate dimensions. Blocks of lengths four and three can represent `(2,2)` and `(1,3)`. Use the emitter's `size`, `vec`, broadcast and reduction translations. Reading `code.shape` sees only flat column-major storage. The matrix-exponential example requires dense input.

### Host preparation and helpers

The hook also serves `prepare_data`, where `ctx.host !== nothing`. RK rewrites `jnp.*` to `np.*`, `jsp.*` to `ssp.*` (SciPy special functions), and `jax.scipy.linalg.*` to `scipy.linalg.*`. `_jax_result` uses these host spellings for all-static operands too, keeping shape/literal arithmetic usable in Python guards. Branch on `ctx.host` if different host mathematics is needed. Leftover device-only constructs (`jax.lax`, `.at[...]`) cannot form host preparation: the recipe stays on device or is reported untranslated, according to the preparation boundary.

Define Python helpers with `_jax_helper!(ctx, name, source)` and use its **returned name**. It emits each name once; host mode emits a NumPy twin with an `_np` suffix. Names must be unique across the module. For all-static operands in device mode, use `_host_helper!(ctx, name, source)` when a host spelling exists: `_jax_result` cannot discover JAX calls inside separate helper bodies. `_jax_elementwise` pairs select automatically. Custom helpers must not mutate inputs; RK cannot enforce ownership on arbitrary Python text or translate independently written derivatives.

### Executable scalar and matrix example

This file defines owned helpers, mappings and kernels. The loop in `triple` requires its mapping for translation; matrix exponential demonstrates whole-array mathematics distinct from elementwise mapping.

```@example jax
using ReactiveKernels, Markdown # hide
translation_file = joinpath(pkgdir(ReactiveKernels), "examples", "jax_translations.jl") # hide
include(translation_file) # hide
Markdown.parse("```julia\n" * read(translation_file, String) * "\n```") # hide
```

Emit scalar and matrix device calls, and a data-only matrix exponential in host preparation:

```@example jax
ex = JAXTranslationExample
scalar_source = jax_source(ex.mapped; have=(:x,), want=:total, types=(x=Float64,))
matrix_source = jax_source(ex.mapped_product; have=(:A, :v), want=:total)
host_source = jax_source(ex.exponential; have=(:scale, :A), want=:total, data=(:A,))
print(host_source)
```

After `write("matrix_model.py", host_source)`, run `python examples/jax_translations.py matrix_model.py` with a Python that has JAX and SciPy. This consumer checks the result and gradient against SciPy and that preparation returns NumPy arrays:

```@example jax
python_file = joinpath(pkgdir(ReactiveKernels), "examples", "jax_translations.py") # hide
Markdown.parse("```python\n" * read(python_file, String) * "\n```") # hide
```

The repository's JAX tests execute these examples with `RK_JAX_PYTHON` enabled: direct and wrapped calls, matrix rank, changed sizes, host preparation, and ordinary gradients against native Julia. The documentation build executes the Julia examples; it displays the Python consumer's source.
