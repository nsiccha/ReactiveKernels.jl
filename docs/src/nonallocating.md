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

Treat mutable results as borrowed. A later call can overwrite a kernel-owned array; a result that is only an input or field read can alias caller-owned storage. Copy a result if it must survive another call.

For a dense intermediate held in a kernel-owned buffer, a rank-changing `reshape` can also reuse the array header on repeated calls. Changing the requested shape or replacing the underlying storage creates a new header. Reshaping a caller's input preserves Julia's usual aliasing with that input.

The interface selects the same mathematical recipes as ordinary preparation. It routes supported operations through reusable buffers. Operations without an in-place form can still allocate, so the name alone does not establish an allocation count for an arbitrary graph. An authored `scan`'s step fills buffers of its own as the scan advances. After the first call, the arrays a step builds, such as a carry computed by a dotted call or a column `logsumexp(x; dims = 1)`, allocate nothing at any step, and a `vec` of such an array reuses its header. The carry alternates between two buffers, because a step reads the previous carry while it writes the next one. A step whose value outlives its iteration allocates afresh at every step instead: an array output that the scan collects, or a carry that holds its previous value beside the new one, such as a named tuple whose fields shift. So does every array of a step that contains another loop. A plate in a step, such as one that builds the next state from the previous one, takes its array the same way: one buffer, two that alternate for a carry, or a fresh array when the array outlives its iteration or the plate's cells are arrays, which could hold it. When the first step runs before the loop, its plate's array is allocated once per call. A scan's `history =` buffer, including one with named columns (`history = (alpha = 0.0, scaled = 0.0)`), is refilled on each call rather than allocated.

A top-level lazy branch (`if`/`elseif`/`else` or `c ? a : b`) whose arm calls a kernel holding a scan or a plate runs that arm's own recipes inside the branch, including when the arm passes the kernel computed arguments (`child(log.(x))`). The taken arm's scan, plates and dotted calls take the same buffers they would take outside a branch, and the other arm is not evaluated. The branch's value has the type Julia infers for the whole branch, so when the argument types decide the condition (`typeof(x) <: AbstractMatrix ? f(x) : g(x)`), only the arm Julia runs needs to type for them. A gradient prepared from such a kernel allocates a fixed amount per call, independent of the input's length.

When one statement reads a dotted expression over dense floating-point arrays entry by entry, it computes each entry as needed. Multiple statements share one buffer filled once per call.

A gather `h[W]` fills a buffer shaped like the integer index array `W`, of any rank. Dotted calls and `cumsum` or `cumprod` with literal `dims` check every index and read directly through `W`. For floating-point matrices, RK computes dotted and gathered operands inside the scan loop, as in `cumprod(1 .- h[W]; dims = 2)`. Base's pass along the second axis is type unstable and would require Enzyme to differentiate at runtime.

Running sums and products along `dims = 2`, `hcat` and dotted calls on floating-point matrices can share one loop over rows. For example, `U = cumsum(x; dims = 2)` followed by `P = hcat(v, U) .* r` needs only `P`'s buffer. Extra readers, intervening writes, queries on dotted intermediates or scalar calls that might throw can prevent fusion.

With repeated indices, row order can lose a gradient term or overflow before cancellation. Differentiation visits each scan in column order. When one scan feeds another directly, the first can run one column ahead and reuse two columns of its buffer. This preserves the order in which the reverse pass adds gradient terms.

An intermediate authored plate inside another plate's cell can reuse a dense
buffer owned by the kernel. Consecutive cells with matching axes reuse that
storage; a different shape replaces it. If a cell's result retains the buffer,
including through a view or tuple, the next cell allocates fresh storage.
Eligible plates inside embedded prepared kernels use the same mechanism.
Numeric vector literals also use reusable storage. Each preparation owns its
buffers independently; runtime cell counts and shapes remain changeable.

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
directly. With MutatingFunctions loaded, pass representative inputs to reuse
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

The plan rewrite that recognizes this form is the one every target lowers
(0.1.615 and later): `jax_source` reads a prepared index's rows in blocks
([JAX translations](jax-translations.md#Rows-read-at-a-prepared-index)) and
`cpp_source` emits one loop ([C++ arrays](cpp-arrays.md#Rows-read-at-an-index)).
Those source emitters also fuse a sum whose gathered rows another value reads,
a source region's output included, keeping the gather for that reader; a
native program keeps the literal operations there. Rows with a declared type
(`rows::Matrix{Float64} = table[k, :]`) keep them on every target, since the
conversion can change what the sum reads; before 0.1.615 `jax_source` read
those in blocks without it.

## Generated program

The generated expression makes the buffer boundary inspectable.

```@example buffers
using Main.Tutorials
Tutorials.generated(run)
```

This program reads values back from its buffers, so preparation checks its types on its own, as `prepare` checks the ordinary program: the same `type_stability` and `type_stability_level` keywords and preferences warn about a value or call it cannot infer, or refuse the preparation.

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
