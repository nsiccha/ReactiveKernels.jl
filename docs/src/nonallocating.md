# Reusable buffers

Use `prepare_nonallocating` when repeated direct calls should reuse kernel-owned intermediate storage. Load MutatingFunctions to activate the extension.

## Returned-value lifetime

This graph copies and reverses a vector. The prepared callable keeps the storage of both steps.

```@example buffers
using ReactiveKernels, MutatingFunctions

@kernel reverse_copy(x::Vector{Float64}) = begin
    copied::Vector{Float64} = copy(x)
    reversed::Vector{Float64} = reverse(copied)
    return reversed
end

run = prepare_nonallocating(reverse_copy)
input = [1.0, 2.0, 3.0]
borrowed = run(input)
saved = copy(borrowed)
next_result = run([4.0, 5.0, 6.0])
@assert input == [1.0, 2.0, 3.0]
@assert saved == reverse(input)
(; saved, next_result=copy(next_result), input_unchanged=input == [1.0, 2.0, 3.0])
```

Treat mutable results as borrowed. A later call can overwrite a kernel-owned
array. A result can also be an input, a field of an input or a view into it.
If the kernel computed `A = exp.(S)` once from bound data, writing into the
returned `A` or a view of it can change every later call that reads `A`.
Use `copy(borrowed)` for a writable array of numbers, to keep it across calls,
or to pass it back as an input. For nested arrays, copy the inner arrays you
intend to change as well.

When a kernel calls a program that reuses its output, it can save a copy for
work shared across plate cells, scan steps or batch positions. Some cases
can still silently read overwritten values. In particular, a child kernel
in a plate cell can call the same program again before reading its earlier
result. A scan step can do this too when it reads an entry and calls the
program in the same expression. A state built by `prepare_reactive` can
also retain an overwritten result between updates.

[Inputs stay unchanged](inputs.md).

A rank-changing `reshape` reuses a kernel-owned array's header until its shape or storage changes. Gradients allocate the header per call unless a single product or elementary broadcast reads the array, as in `z .+ reshape(v, 1, :)`. Input vectors allow multiple such reads. The same rules apply to `permutedims(v)`. Reshaped inputs retain Julia's aliasing.

Operations without an in-place form can allocate. After warmup, an authored `scan` reuses step arrays from broadcasts, comprehensions and column reductions like `logsumexp(x; dims = 1)`. A `vec` reuses its header. Two buffers alternate so each step can read the previous carry. Each call refills `history`, including named columns such as `history = (alpha = 0.0, scaled = 0.0)`.

A step allocates fresh arrays for collected values and carries that retain an earlier value, including named tuples that shift fields. All its arrays allocate if it contains a loop statement (a generator's `sum` is fine) or an array-valued plate. Other plates follow the usual rules. A first step outside the loop allocates their array once per call.

A top-level lazy branch (`if`, `elseif`, `else` or `c ? a : b`) runs only the selected arm. A child kernel such as `child(log.(x))` reuses scan, plate and broadcast buffers as usual. Julia infers the branch's result type. When argument types decide the condition, as in `typeof(x) <: AbstractMatrix ? f(x) : g(x)`, only the selected arm must type-check. Gradient allocations per call are independent of input length.

When one statement reads a dotted expression over dense floating-point arrays entry by entry, it computes each entry as needed. Multiple statements share one buffer filled once per call.

A gather `h[W]` fills a buffer shaped like the integer index array `W`, of any rank. Dotted calls and `cumsum` or `cumprod` with literal `dims` check every index and read directly through `W`. For floating-point matrices, RK computes dotted and gathered operands inside the scan loop, as in `cumprod(1 .- h[W]; dims = 2)`, not Base's type-unstable pass.

A comprehension of numbers over ranges or dense vectors, `[x[i] * w[j] for i in 1:n, j in 1:d]` or its `collect`, fills one reused buffer. Entries may `sum` generators over ranges and read plate rows, `rows[i][j]`. `cumsum` and `cumprod` accumulate in its loops. Filters, second `for`s and array or mixed entries allocate.

Arrays made by [`@traceable`](@ref) helpers are reused ([`prepare_nonallocating`](@ref)):

```@example buffers
@traceable function doubled(x)
    y = zeros(length(x))
    for i in 1:length(x)
        y[i] = 2.0 * x[i]
    end
    y
end
@traceable function scaled_parts(x)
    y = doubled(x)
    w = zeros(length(x))
    for i in 1:length(x)
        w[i] = exp(y[i])
        y[i] = y[i] * w[i]
    end
    (y, w)
end
@kernel parts_kernel(x::Vector{Float64}) = begin
    parts = scaled_parts(x)
end
x = [0.1, 0.2, 0.3]
parts_of = prepare_nonallocating(parts_kernel, x)
repeated(f::F, x) where {F} = (f(x); f(x); @allocated f(x))
@assert parts_of(x) == scaled_parts(x)
repeated(parts_of, x)
```

Helpers can also use `ones`, `copy`, or `fill(v, n)` with numeric `v`, and defaults such as `doubled(x, n = length(x))`.
Keywords, result conversions, and combining defaults with a declared result type still cause allocations.
So does an omitted argument whose default is an array or assigns a name.
So does `(m = sum(x); m > 0) ? m .* x : x`: set `m` on the line before.
In `g(x) + doubled(x)`, if `g(x)` still needs to run, `doubled(x)` allocates its array to preserve evaluation order.

[Loops reuse buffers](derivative-kernels.md) too.

Running sums and products along `dims = 2`, `hcat` and dotted calls on floating-point matrices can share one loop over rows. For example, `U = cumsum(x; dims = 2)` followed by `P = hcat(v, U) .* r` needs only `P`'s buffer. Extra readers, intervening writes, queries on dotted intermediates or scalar calls that might throw can prevent fusion.

With repeated indices, row order can lose a gradient term or overflow before cancellation. Differentiation visits each scan in column order. A scan that feeds another directly can run one column ahead and reuse two buffer columns. Gradient terms keep their order, but a plate cell first totals its terms for a shared scalar.

Each preparation owns reusable buffers for numeric vector literals and nested
plates, including eligible embedded kernels. Cell counts and shapes can change.
Consecutive cells reuse dense intermediate buffers when axes match and the
result retains no reference, even inside tuples or `Diagonal`. Otherwise they
allocate.

A final broadcast, gather or inner plate loop can fill each cell's dense
result directly. Equal-sized rows keep separate buffers.

## Caller-owned outputs

Pass the destination first on each call to a [`prepare_into`](@ref) writer.
MutatingFunctions joins these two broadcasts into one loop, which we check
before running the kernel.

```@example buffers
@kernel weighted_shift(x, weights) = begin
    weighted = x .* weights
    y = weighted .+ x
end
v = Vector{Float64}(undef, 2)
shift! = prepare_into(weighted_shift, v, v; want = :y)
@assert writes_directly(shift!)
a, b = [1., 2.], similar(v)
@assert shift!(b, a, [3., 4.]) === b
@assert b == [4., 10.]
shift!(a, b, [1., 2.])
(; a, b)
```

`true` from [`writes_directly`](@ref) guarantees one pass into a
disjoint dense `Array` with the result's axes and element type. Supply all
inputs explicitly at their prepared types, outside automatic differentiation.
A single broadcast can qualify too. In `x .- sum(x)`, the sum already needs
a pass.

One loop takes arithmetic, comparisons and `ifelse.` on vectors or on matrices,
also undotted (`x + y`, `c * x`). A mask on its own line (`low = x .< y`) or a
step with `exp.` prevents it.

With `false`, a writer can reuse private buffers and copy the result,
allocating zero bytes, given exemplars or concrete input declarations.
Overlapping calls use independent storage.

```@example buffers
@kernel matrix_update(A, x, c) = begin
    ax = A * x
    y = ax .- c
end
A = [1.0 2.0; 3.0 4.0]
x, c = [2.0, 1.0], [0.5, 2.0]
update! = prepare_into(matrix_update, A, x, c)
@assert !writes_directly(update!)
dst = similar(x)
@assert update!(dst, A, x, c) === dst
@assert dst == A * x .- c
dst
```

Opaque calls, lazy branches and other unsupported programs use the ordinary
prepared computation. Supply the result's axes and keep the destination
disjoint from runtime and bound inputs. Array element conversions follow
Julia's assignment rules. Position readers also accept
[trees of destinations](position-batching.md#Writing-into-a-result-matrix).

ForwardDiff can differentiate the pointwise writer. On Julia 1.10.12,
Enzyme 0.13.221 raises `EnzymeNoDerivativeError` in the storage-overlap
check in reverse mode
(`benchmark/enzyme_prepare_into_overlap.jl`).

## Rows read at an index

Both `prepare` and `prepare_nonallocating` fuse `vec(sum(A .* table[k, :]; dims=2))` and `sum(table[k, :] .* A; dims=2)` into one loop when only the sum needs the rows and product (RK 0.1.608+). Naming the product is fine. Reading each row in place and summing in column order preserves the exact bits. The latter program reuses the result buffer. Reverse mode adds each cotangent to its source row without storing gathered rows or products.

The loop accepts `Float32` or `Float64` matrices and contiguous views with machine-integer index vectors. Other types, offset axes, single-row matrices, size mismatches and plate cells reading their own rows retain the original operations and errors.

[JAX](jax-translations.md#Rows-read-at-a-prepared-index) processes prepared indices in blocks. [C++](cpp-broadcasts.md#Rows-read-at-an-index) emits one loop. Both still fuse the sum when another reader or output needs the gathered rows, keeping a gather for that reader. Native code keeps both original operations then. A declaration like `rows::Matrix{Float64} = table[k, :]` prevents fusion everywhere because conversion can change the values.

## Generated program

The generated expression shows the buffers.

```@example buffers
using Main.Tutorials
Tutorials.generated(run)
```

Preparation checks this program's types on its own, as `prepare` checks the ordinary program: the same `type_stability` and `type_stability_level` keywords and preferences warn about a value or call it cannot infer, or refuse the preparation.

Give each concurrent caller its own `prepare_nonallocating` object when
consuming borrowed results directly. The prepared AD APIs differentiate those
kernels with derivative storage they reuse. Plain Enzyme, including
`Enzyme.Const(kernel)`, gives the same derivatives: inside differentiation the
kernel runs over fresh buffers and allocates as a `prepare` kernel does.

On Julia 1.13.1 with Enzyme 0.13.221, a direct reverse call with an active
vector beside an inactive vector of vectors can raise
`EnzymeRuntimeActivityError` when the call packs its arguments into a tuple.
The same failure occurs without RK; see
`benchmark/enzyme_mixed_tuple_arguments.jl`. Enzyme dogfood with the
`constant_field_array_elements` repair (`347a2444` or later;
`Enzyme.has_dogfood_repair(:constant_field_array_elements)`) differentiates
these shapes without copying the inactive vectors. The prepared-gradient path
is checked separately against the ordinary kernel's reverse derivative.

A prepared reverse gradient reuses its buffers' derivative storage across calls. For Enzyme differentiation through a matrix product's buffer, use the `blas_overwritten_output` repair (dogfood `cb2b2b1e` or later). Registered Enzyme keeps a non-finite adjoint in that storage, so after one call whose gradient is not finite, later gradients from the same preparation can also be `NaN`. The non-allocating acceptance suite checks that a gradient after such a call equals the first one bit for bit.

The [bound-regression example](bound-regression.md) shows how to separate data-dependent work before deciding whether a repeated computation also needs reusable buffers.
