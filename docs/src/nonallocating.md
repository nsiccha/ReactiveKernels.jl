# Reusable buffers

Use `prepare_nonallocating` when repeated direct calls should reuse kernel-owned intermediate storage. Load MutatingFunctions to activate the extension. The documentation setup installs its pinned source dependency.

## Returned-value lifetime

The following graph copies and reverses an input vector. The prepared callable retains storage for operations with supported in-place forms.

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

Treat mutable results as borrowed. A later call can overwrite a kernel-owned array; a result that is only an input or field read can alias caller-owned storage. Copy a result if it must survive another call, also when that call takes it as an input.

A rank-changing `reshape` of a kernel-owned array reuses its header until the shape or storage changes. Gradients allocate that header on every call, except for an array read once, by a product or elementary dotted expression: `z .+ reshape(v, 1, :)`. `permutedims(v)` of a vector, also one of bits such as `x .> 0`, is the same row and follows the same rules; `transpose(v)` and `v'` have no header. Reshaping an input keeps Julia's aliasing.

The program runs the same recipes as ordinary preparation and routes supported operations through reusable buffers. Operations without an in-place form can still allocate. After the first call, the arrays an authored `scan`'s step builds, such as a carry computed by a dotted call, a comprehension or a column `logsumexp(x; dims = 1)`, allocate nothing at any step, and a `vec` of such an array reuses its header. The carry alternates between two buffers, because a step reads the previous carry while writing the next. A step whose value outlives its iteration allocates afresh at every step instead: an array the scan collects, or a carry that holds its previous value beside the new one, such as a named tuple whose fields shift. So does every array of a step with a loop statement (not a generator's `sum`), or a plate whose cells are arrays. Any other plate's array follows these rules; a first step run before the loop allocates it once per call. A scan's `history =` buffer, including one with named columns (`history = (alpha = 0.0, scaled = 0.0)`), is refilled, not allocated, on each call.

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

A loop follows its names in the order it runs. A name that is assigned again keeps no buffer from being used again, `local` names and loop variables such as `(i, x)` of `for (i, x) in enumerate(xs)` count as Julia counts them, and an array that a later pass still reads is a new one. The rows of a loop may have different lengths: a vector that a dotted call, a slice, a product, `zeros`, `copy` or a comprehension makes takes the length it needs in the memory of the longest one. A matrix that changes its size from pass to pass is made anew, and so is the result of `vcat`. If the loop's last array is the result and a later pass reads an input that may be an earlier result, the program returns a copy of it.

Running sums and products along `dims = 2`, `hcat` and dotted calls on floating-point matrices can share one loop over rows. For example, `U = cumsum(x; dims = 2)` followed by `P = hcat(v, U) .* r` needs only `P`'s buffer. Extra readers, intervening writes, queries on dotted intermediates or scalar calls that might throw can prevent fusion.

With repeated indices, row order can lose a gradient term or overflow before cancellation. Differentiation visits each scan in column order. A scan that feeds another directly can run one column ahead and reuse two buffer columns. Gradient terms keep their order, but a plate cell first totals its terms for a shared scalar.

Each preparation owns reusable buffers for numeric vector literals and nested
plates, including eligible embedded kernels. Cell counts and shapes can change.
Consecutive cells reuse dense intermediate buffers when axes match and the
result retains no reference, even through views or tuples. Otherwise they
allocate fresh storage.

A final broadcast, gather or inner plate loop can fill each cell's dense
result directly. Equal-sized rows keep separate buffers.

## Caller-owned outputs

Use [`prepare_into`](@ref) when the caller already owns the output storage.
Pass the destination first on every call. One writer can advance two
alternating arrays while the caller controls when each is overwritten.
For a native position reader, the destination can be a tree of arrays.
See [Writing into a result matrix](position-batching.md#Writing-into-a-result-matrix).

```@example buffers
@kernel center_vector(x) = begin
    y = x .- sum(x)
end

write_center! = prepare_into(center_vector)
a = [1.0, 2.0, 4.0]
b = similar(a)
@assert write_center!(b, a) === b
@assert b == [-6.0, -5.0, -3.0]
write_center!(a, b)
(; a, b)
```

The writer evaluates `sum(x)` once on the whole vector. A final numeric
broadcast such as `x .+ (h / 2) .* g` on dense vectors can fill the destination
directly. With MutatingFunctions, pass representative inputs to reuse
private scratch for straight-line dense numerical computations such as matrix
products and nested arithmetic broadcasts. Concrete declared input types also
supply this information. The writer copies the result into the destination
before releasing its scratch. An overlapping call uses independent storage.

```@example buffers
@kernel matrix_update(A, x, c) = begin
    ax = A * x
    y = ax .- c
end
A = [1.0 2.0; 3.0 4.0]
x, c = [2.0, 1.0], [0.5, 2.0]
update! = prepare_into(matrix_update, A, x, c)
dst = similar(x)
@assert update!(dst, A, x, c) === dst
@assert dst == A * x .- c
dst
```

Opaque calls, lazy branches and other unsupported programs use the ordinary
prepared computation. Supply the result's axes and keep the destination
disjoint from runtime and bound inputs. Array element conversions follow
Julia's assignment rules.

ForwardDiff can differentiate the pointwise writer. On Julia 1.10.12,
Enzyme 0.13.221 raises `EnzymeNoDerivativeError` in the storage-overlap
check when differentiating the same writer in reverse mode. A standalone
reproducer is in `benchmark/enzyme_prepare_into_overlap.jl`.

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
