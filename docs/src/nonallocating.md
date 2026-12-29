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

Treat mutable results as borrowed. A later call can overwrite a kernel-owned array.
A result that only reads an input or field can alias caller-owned storage.
Copy a result if it must survive another call, including when that call takes it as input.

When a kernel calls a program that reuses its output, it can save a copy for
work shared across plate cells, scan steps or batch positions. Some cases
can still silently read overwritten values. In particular, a child kernel
in a plate cell can call the same program again before reading its earlier
result. A scan step can do this too when it reads an entry and calls the
program in the same expression. A state built by `prepare_reactive` can
also retain an overwritten result between updates.

[Inputs stay unchanged](inputs.md).

A rank-changing `reshape` of a kernel-owned array reuses its header until the shape or storage changes. Gradients allocate that header on every call, unless one product or elementary dotted expression reads the array: `z .+ reshape(v, 1, :)`. An input vector allows several such reads. `permutedims(v)` follows these rules. Reshaping an input keeps Julia's aliasing.

The program runs the same recipes as ordinary preparation and routes supported operations through reusable buffers. Operations without an in-place form can allocate. After the first call, the arrays an authored `scan`'s step builds, such as a carry computed by a dotted call, a comprehension or a column `logsumexp(x; dims = 1)`, allocate nothing at any step, and a `vec` of such an array reuses its header. The carry alternates between two buffers, because a step reads the previous carry while writing the next. A step whose value outlives its iteration allocates afresh at every step instead: an array the scan collects, or a carry that holds its previous value beside the new one, such as a named tuple whose fields shift. So does every array of a step with a loop statement (not a generator's `sum`), or a plate whose cells are arrays. Any other plate's array follows these rules; a first step run before the loop allocates it once per call. A scan's `history =` buffer, including one with named columns (`history = (alpha = 0.0, scaled = 0.0)`), is refilled, not allocated, on each call.

A top-level lazy branch (`if`/`elseif`/`else` or `c ? a : b`) whose arm calls a kernel holding a scan or a plate runs that arm's own recipes inside the branch, including when the arm passes the kernel computed arguments (`child(log.(x))`). The taken arm's scan, plates and dotted calls take the same buffers they would take outside a branch, and the other arm is not evaluated. The branch's value has the type Julia infers for the whole branch, so when the argument types decide the condition (`typeof(x) <: AbstractMatrix ? f(x) : g(x)`), only the arm Julia runs needs to type for them. A gradient prepared from such a kernel allocates a fixed amount per call, independent of the input's length.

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

A row-wise product of a matrix with rows of a table read at an index,
`vec(sum(A .* table[k, :]; dims=2))` or `sum(table[k, :] .* A; dims=2)`, the
product on a line of its own or not, is one loop in the programs `prepare` and
`prepare_nonallocating` compile when nothing else reads the gathered rows or
their product (RK 0.1.608). Each row reads its table row in place and adds its
products in column order, so the values equal the literal operations bit for
bit, and a `prepare_nonallocating` program fills them into a buffer it reuses.
Ordinary reverse mode differentiates that loop: it adds each row's cotangent
into the table row it read and keeps neither the gathered rows nor their
product. A `Float32` or
`Float64` `Matrix`, or a contiguous view of one, with an index vector of
machine integers takes the loop. Other types, offset axes, a one-row matrix and
mismatched sizes keep the literal operations and their errors, and so does a
value a plate cell reads at its own rows.

Every target recognizes this form: `jax_source` reads a prepared index's rows in blocks
([JAX translations](jax-translations.md#Rows-read-at-a-prepared-index)) and
`cpp_source` emits one loop ([C++ broadcasts](cpp-broadcasts.md#Rows-read-at-an-index)).
Those source emitters also fuse a sum whose gathered rows another value reads,
a source region's output included, keeping the gather for that reader; a
native program keeps the literal operations there. Rows with a declared type
(`rows::Matrix{Float64} = table[k, :]`) keep them on every target, since the
conversion can change what the sum reads.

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
