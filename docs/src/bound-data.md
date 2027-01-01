# Bound data

Prepare data-dependent work once while leaving parameters as runtime inputs.

## Preparation

This graph centers its observations before comparing them with a coefficient.
Binding `x` removes it from the prepared call's arguments.

```@example binding
using ReactiveKernels, Statistics

@kernel centered_error(x, coefficient) = begin
    center = mean(x)
    centered = x .- center
    residual = centered .- coefficient
    loss = sum(abs2, residual)
end
x = [1.0, 2.0, 4.0]
fixed = prepare(centered_error; bound=(; x), want=:loss)
ordinary = prepare(centered_error; want=:loss)
(; bound=fixed(0.5), ordinary=ordinary(x, 0.5),
   same_result=fixed(0.5) ≈ ordinary(x, 0.5))
```

Recipes that depend only on bound values can be evaluated during preparation.
The coefficient-dependent residual remains in the called program. Binding is a
preparation choice; it does not rewrite the authored model with array lengths
or data values.

In a `for` loop over `eachindex(y)`, preparation can compute `log(y[i])`
once for each observation. Each call then reads those numbers from an array.

```@example binding
@kernel lognormal_loop(y::Vector{Float64}, m::Float64) = begin
    lp::Float64 = begin
        total = 0.0
        for i in eachindex(y)
            total -= (log(y[i]) - m)^2 / 2
        end
        total
    end
end
fixed_loop = prepare(lognormal_loop; bound=(; y=x), want=:lp)
fixed_loop(0.5) ≈ prepare(lognormal_loop; want=:lp)(x, 0.5)
```

The array costs one number per observation, even for a loop in a branch
that no call takes. If a term throws during preparation, it stays in the
loop so the call reaches it only when the original loop would. A condition
inside the loop that depends on a parameter also keeps the terms it guards
in the loop. The last digits of a sum can change with the order of addition.

In a scan step, preparation can also compute a factorization that depends
only on bound data. If it would throw, the error waits until a call reaches
that step. A scan with zero steps can still return normally.

If a block contains a macro such as `@inbounds`, a generator expression,
a local function or a `try`, ReactiveKernels keeps the whole block in a
Julia closure to preserve its scoping rules. Work inside that block can
repeat even when its inputs are bound.

## Rebinding

Treat bound data as read-only for the lifetime of the prepared object.
Construct another preparation for changed data instead of mutating a captured
array and expecting folded results to update. After such a change a prepared
kernel may return the number for the old data, in a `for` loop as in dotted
code. A loop that reads a stored array checks its row count before entering the
loop, and throws a `DimensionMismatch` if that has changed.

```@example binding
new_x = [2.0, 3.0, 8.0]
new_fixed = prepare(centered_error; bound=(; x=new_x), want=:loss)
(; original=fixed(0.5), rebound=new_fixed(0.5),
   matches_unbound=new_fixed(0.5) ≈ ordinary(new_x, 0.5))
```

The new object owns its preparation state. Keep a separate object for each
binding when callers use several datasets concurrently.

## Requested outputs

An intermediate can remain named and requestable even when another query folds
or eliminates it.

```@example binding
preprocessing = prepare(centered_error;
    have=:x, bound=(; x), want=(:center, :centered))
preprocessing()
```

Expose preprocessing as graph values when it is part of the model. That makes
its dependencies inspectable and lets the planner select it without copying
the preprocessing code into another function.

With ordinary native `prepare`, you can edit the returned `centered` array
without changing later calls. The original `x` remains bound. See
[arrays returned to the caller](inputs.md#Arrays-returned-to-the-caller)
for views and borrowed results.

## Gaussian observation plates

A summed plate of Gaussian observations over a bound response adds
`a + c * (y[i] - mu[i])^2` per row, with the scale's terms `a` and `c` shared
by every row. When `mu` is linear in live values with bound coefficients (a
bound matrix times a live vector, live numbers, or live vectors gathered
through one bound index, each times bound coefficients, plus bound offsets),
the sum of squared residuals is a quadratic polynomial whose coefficients are
sums over the bound rows. A bound preparation computes least-squares
statistics of the rows once (a triangular factor of the design and the
least-squares solution carried at extended precision). Factored blocks then
cost time in their number of parameters instead of their number of rows,
in the value and in its ordinary reverse derivative. A group whose columns
are dependent keeps its own rows while the other groups keep their factors.
Equal design rows within that group share one weighted residual term; a
group with a zero or constant column, or a single observation, can therefore
still be cheap to evaluate. Retained rows and groups remain runtime loops.

```@example binding
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal

@kernel regression_density(X, y, beta, sigma) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total = sum(lp)
    return total
end
X = [ones(200) range(-1, 1; length=200)]
y = X * [0.5, 2.0] .+ 0.1 .* sin.(1:200)
collapsed = prepare(regression_density; bound=(; X, y))
per_row = prepare(regression_density; bound=(; X, y), bound_statistics=false)
beta = [0.4, 2.1]
(; collapsed=collapsed(beta, 0.3), per_row=per_row(beta, 0.3),
   same_result=collapsed(beta, 0.3) ≈ per_row(beta, 0.3),
   reads_statistics=occursin("_ls_rss", string(code_expr(collapsed))))
```

Values and derivatives agree with the per-row plate to rounding. Binding can
improve accuracy when a large common offset in the response and the location
would otherwise cost digits in each residual.

In two cases that rounding is visible:

- **Nearly dependent columns.** With an intercept beside the calendar years
  2024 to 2025, values and derivatives from the statistics keep about 11
  correct digits, and with two columns that differ by `1e-8` of their size
  about 7. `bound_statistics = false` reads the rows, which can keep up to
  two digits more.
- **A scale below about `1e-13` of the largest term of the mean.** With a few
  hundred rows, rounding can then change the log density by 0.01 or more.
  Binding rounds an offset or a computed column, such as `x / 3` in
  `a .+ (b / 3) .* x`, once per row, and the per-row plate rounds the mean in
  each call, so the two can differ. In general neither is more accurate.

The live vector can itself be computed. For example, `X * (s .* z)` and
`w = s .* z` followed by `X * w` use the same eligibility checks. Only the
design and observations are bound. The product `s .* z` still runs on each
call and participates in the reverse derivative.

A grouped location can combine group-specific intercepts and slopes with
shared coefficients. For example, `alpha[g] .+ f .* beta[g] .+ u .* gamma`
uses two local columns per group and one shared column. Binding projects the
shared column and response off the local design within each group, then
factors the remaining shared design. Shared coefficients may also come from
a matrix product, fixed positions such as `beta[1]` and `beta[2]`, or
elements of a tuple such as `(beta, -gamma)`. For
`beta[1] .+ beta[2] .* x .+ beta[3] .* z`, declaring `beta::Vector{Float64}`
lets a call use the statistics, while with `beta::Vector` each call
reads the rows. A gathered vector can itself be computed, as in
`alpha = m .+ s .* alpha_raw`.

Retained rows of a group with dependent columns count toward the cost of the
statistics. With one gathered term beside shared values, as in
`alpha[g] .+ X * beta`, a group whose gathered column is zero
contributes no local direction and its rows still enter the shared fit, and a
shared column that is an exact multiple of the gathered column in every group,
such as a group-level covariate beside group intercepts, folds into the group
terms. The shared columns that remain must have an independent fit after
projection; with several gathered terms beside shared values, so must every
observed group's local columns. Bindings that do not fit use the per-row
evaluation: a deficient dense design or remaining shared design, crossed
grouping indices, insufficient observations, nonfinite data, and scales that
fail the evaluation guard. Views, adjoints and transposes of an array are
read as the array is. Binding can also choose rows when evaluating them
costs less than reading the factors. With unchanged input types, crossing this
boundary keeps the same compiled program type, and rebindings that select the
same program can reuse its compiled callable across observation counts. The
plate's own loop also still runs where the factored sum is not used, for
example at a scale of zero.

Per-row and per-cell queries use the original plate. To keep that evaluation
for all bindings, pass `bound_statistics = false` to preparation or set it
under `[ReactiveKernels]` in the project's `LocalPreferences.toml`.

### Sparse matrices and lazy products

For `mu = X * beta` in the example above, a Float64 `SparseMatrixCSC`, its
adjoint or its transpose can supply columns by multiplication. Binding
applies the operator to each coordinate vector, factors the resulting
temporary matrix by pivoted QR and discards it. A successful evaluation
reads the small fit. A failed scale check or a nonfinite factored total
calls the original product once. The same applies if `beta` has the wrong
length, nonfinite coefficients or a type other than `Vector{Float64}`. The
fast path requires shared inputs such as `sigma` to be finite, nonzero
Float64 values available before the product.

To opt in a lazy `AbstractMatrix{Float64}`, define
`ReactiveKernels.bound_design_product!` for your type. Here the two columns
are an intercept and a predictor. Each orientation opts in separately.

```@example binding
struct Trend <: AbstractMatrix{Float64}
    predictor::Vector{Float64}
end
Base.size(t::Trend) = (length(t.predictor), 2)
function Base.:*(t::Trend, v::AbstractVector)
    length(v) == 2 || throw(DimensionMismatch("expected two coefficients"))
    v[1] .+ t.predictor .* v[2]
end
ReactiveKernels.bound_design_product!(out::Vector{Float64}, t::Trend,
                                      v::Vector{Float64}) = copyto!(out, t * v)

trend = prepare(regression_density; bound=(X=Trend(X[:, 2]), y=y))
trend(beta, 0.3) ≈ per_row(beta, 0.3)
```

The method must fill `out` with the same pure linear product as `X * v`
without indexing the design. The product must work on every coordinate
vector and produce a one-based Float64 vector. If your operator provides
`mul!(out, X, v)`, delegate to it to save a copy. RK reuses both buffers.
Leave `v` unchanged and retain neither buffer. Without this method a lazy
design keeps its original product and binding reads no entries.

For `n` rows and `k` columns, binding costs `k` products and O(nk²) work.
Repeated evaluations cost O(k²). The current heuristics require Float64
responses, 1 to 64 columns, `n ≥ k(k+1)` and at most 128 MiB of estimated
workspace for the columns, QR copy and work vectors. This estimate excludes
operator workspace. The fit also requires a condition number below 1,000
because applying a product and reconstructing its columns can round
differently. For a cheap product or few evaluations, compare the cost of
binding and evaluating together with `bound_statistics=false`.

[Bound regression](bound-regression.md) applies this pattern to a design
matrix and separates prediction from residual evaluation.
