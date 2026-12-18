# C++ arrays

This guide continues [C++ translations](cpp-translations.md): the forms that
make, read and describe vectors and matrices in `cpp_source`, each with
Julia's semantics.
Broadcasts, `reshape`, `vec`, `permutedims`, row-wise products with gathered
rows and writes into slices are in
[C++ broadcasts and slice writes](cpp-broadcasts.md).
`push!` onto a local vector is in [C++ vectors that grow](cpp-growth.md).

## Slices and comprehensions

From 0.1.544, indexing a vector or matrix with colons and unit ranges
(`a[:, j]`, `a[i, :]`, `a[2:end, 1:j]`, `a[:]`, `v[i:j]`) gives a fresh array
holding a copy of the selected elements, as Julia's `getindex` does: a vector
when one axis is kept, a matrix when two are. Writing it leaves the source
unchanged. Every index is checked before anything is read: an integer index
must lie in its axis even when the kept axis is empty, and an empty range may
lie anywhere, so `v[5:4]` is empty and `v[0:1]` is a `BoundsError` (status 3).

Trailing axes have extent one, as in Julia: `v[:, j]` copies the vector when
`j == 1`, and `v[i, j]` reads its `i`th element. A later scalar index other
than one is a bounds error, including when a kept axis is empty. `begin` and
`end` refer to their own index's axis; a single linear index uses the whole
array's length. Scalar indexed writes use the same trailing-axis checks.

A comprehension `[f(x) for x in xs]`, or the typed `T[f(x) for x in xs]`,
gives a fresh array of the sequence's shape; two iterators,
`[f(x, y) for x in xs, y in ys]`, give a matrix whose first axis follows the
first iterator. The element type is the element expression's, or `T`, also
for an empty comprehension. Each axis is a runtime loop over a vector, a
matrix or a unit range. A filtered comprehension, whose length depends on the
data, nested `for` clauses and more than two iterators raise
`CppEmissionError`.

A vector literal `[x, y]` gives a fresh vector of its elements, converted to
their promoted type as Julia converts them. The typed literal `T[x, y]`
(0.1.573 and later) converts each element to `T`: `Float64[x, n, true]` holds
three `Float64`s, and an element that `T` cannot hold exactly, such as `2.5`
in `Int64[…]`, is an `InexactError`, as for a checked conversion. `T[]` is an
empty `Vector{T}`, while the untyped `[]` has no element type and raises
`CppEmissionError`, as do the typed concatenations `T[a; b]` and `T[a b]`.
A literal that is a value of its own in a built graph, the call
`Base.vect(x, y)` or `getindex(T, x, y)` Julia lowers it to, translates the
same way (0.1.585 and later). An `@rkppl` program holds one where it binds a
literal to a name, `v = [a, b]`, or passes one to a kernel,
`f([a, b], [K])`; `cpp_source` refused such a call before.

`vcat(a, b, …)` and `[a; b]` (0.1.603+) append numerical scalars and vectors,
including unit ranges, into a fresh vector. With a matrix among the operands
(0.2.81 and later) the result is a matrix: a vector counts as one column and a
number as one entry, and column counts that differ are an error (status 1).

`reduce(vcat, rows)` of a vector of numerical vectors (0.2.81 and later) joins
their entries into one fresh vector, so it needs the portable runtime, which
holds [nested arrays](#Nested-results-and-stacking). No rows is an error
(status 10), as in Julia, which has no value for that reduction.

`hcat(a, b, …)` and `[a b]` (0.1.697+) join their columns into a fresh matrix.
Each matrix contributes its runtime width, each vector or scalar one column.
Row counts must match (status 1), even for zero columns.

Both use Julia's promoted element type. For example, `vcat(1:n, x)` with a
`Float64` vector produces `Float64`s. Converting a negative `Int64` to `UInt64`
raises `InexactError` (status 7).

`eltype(x)` and `typeof(x)` read only the static type of `x`, for example in
`zeros(eltype(v), length(v))`. `zero(a)` of a numerical vector or matrix is a
fresh array of zeros of its shape. `size(v)` of a vector is `(length(v),)`,
and `size(v, d)` is its length for `d == 1`, 1 for a later dimension, and an
error for `d < 1` (status 3, as for a matrix). `axes(x, d)` of a vector or
matrix is the range `1:size(x, d)`, its extent and its error `size`'s, and
`axes(x)` the tuple of those ranges (0.1.618 and later), so a plate, scan or
loop over `axes(v, 1)` iterates a vector's positions as over `eachindex(v)`.

A type test of types known while translating is a constant, as Julia's
compiler folds it for concrete argument types (0.1.603 and later):
`typeof(x) <: Number`, `T >: eltype(v)`, `x isa AbstractVector`,
`eltype(v) === Float64`, and `!`, `&&` or `||` around such a test. A
conditional whose condition is one runs only its selected arm, so the other
arm need not translate: `typeof(x) <: Number ? 2.0 * x : sum(x)` emits
`2.0 * x` for a scalar `x` and `sum(x)` for a vector, as `jax_source` does.
The taken arm's locals are defined after the conditional. Only the test
written in the condition is decided; a local holding its result is a runtime
`Bool`, and an `isa` whose answer depends on the value raises
`CppEmissionError`.

`nothing` has no C++ value (0.1.619 and later). A recorded helper's
argument, keyword default or local that holds `nothing` binds no C++ local,
and its tests `x isa Nothing`, `x === nothing`, `x !== nothing`,
`x == nothing` and `isnothing(x)` are constants for a `nothing` and for a
value alike. A helper `f(x; domain = nothing)` therefore emits, for each
call, only the arm that call selects. A tuple or named tuple may hold
`nothing` (0.2.14 and later): its other fields are read as usual, and the
same tests of the `nothing` read back from it are constants too. Arithmetic
on `nothing` or any other read of its value raises `CppEmissionError`.

`v[idx]` at a vector of integer positions copies `v[idx[k]]` in order, and
`all(v)` and `any(v)` of a Boolean vector are Julia's (0.1.555 and later).
A matrix takes such a vector on either axis or both, beside integers, ranges
and colons: `B[rows, j]`, `B[i, cols]`, `B[rows, :]` (0.2.81 and later). So
does a Boolean vector, which selects the entries where it is `true`:
`v[mask]`, `v[v .> 0]`, `B[keep, :]`. A mask must be as long as its axis
(status 3). A transposed matrix is read the same way (0.2.84 and later; earlier
versions exchanged the axes of a result that keeps both, as `B'[rows, :]`).
`view(v, a:b)` (0.1.552 and later) reads `v[a:b]` in place (portable runtime)
or as a copy (exception runtime); `view(v, idx)` reads `v[idx]`. Views are
read-only: writing through one raises `CppEmissionError`. A position outside
`v` is the bounds error (status 3, or `std::out_of_range`); an empty range
reads nothing. Matrix views, a view at a mask, a Boolean matrix as an index
and writes at a vector of positions or a mask raise `CppEmissionError`.

## Plates over arrays and tuples

With a matrix operand (0.2.31+), `plate` produces a matrix in column-major
order. Both axes [broadcast](cpp-broadcasts.md) at runtime. A vector varies
along rows, singleton axes repeat and empty axes run no cells. `Ref(A)`
passes the whole matrix to each cell.

A tuple of numbers of one type acts like a vector (0.1.573+). Mixed numeric
types in a tuple raise `CppEmissionError`.

## Nested results and stacking

In the portable runtime, plates, broadcasts and comprehensions can produce
vectors and records containing vectors or matrices. Their storage retains
each element's arrays, including a view into an array, while freeing that
iteration's other temporary arrays. Every cell still runs in a runtime loop.

`stack(rows)` and `stack(rows; dims=2)` place a vector of equally sized
vectors into a matrix's columns; `stack(rows; dims=1)` places them in its
rows. `dims` and all extents are runtime inputs. Empty inner vectors are
valid. An empty outer collection, unequal inner lengths, or a dimension
other than 1 or 2 returns status 1, corresponding to Julia's error.

In both runtimes, `cumsum` of a numerical vector uses Julia's pairwise
floating-point accumulation and integer widening and wrapping. Empty inputs
work. Runtime `dims=1` accumulates, larger dimensions copy converted elements,
and dimensions below 1 return status 1 or, in the exception runtime, throw
`std::invalid_argument`. `cumsum(A; dims)` of a numerical matrix (0.2.94 and
later) adds along columns (`dims=1`) or rows (`dims=2`) one entry after
another, as Julia does for a matrix, and copies the converted entries for a
larger `dims`; it requires `dims`, as Julia does.
[Chains of vector operations](cpp-workspace.md#storage-within-a-call)
reuse storage.

Nested array elements preserve aliases to their storage. Reading an element
yields a read-only view: writing through it raises `CppEmissionError`, as
writing through another borrowed view does, unless the vector alone holds
its elements (0.2.112 and later). That is a local assigned once a
comprehension whose element allocates a new numerical vector each time
(`Vector{T}(undef, n)`, `zeros`, `fill`, `copy`), whose body never reads one
of its elements whole, nor the local itself before its last use. Its other
uses read or write entries (`rows[a][j]`) and read extents (`length`, `size`,
`axes`, `eachindex`, `firstindex`, `lastindex` and `isempty` of `rows` or
`rows[a]`). Writes into its elements then translate: `rows[a][j] = v` and its
updates (`+=`, …), slice stores `rows[a][i:j] = v`, and broadcasts
`rows[a] .= v` and `rows[a][i:j] .op= v`. A partition that counts each
cell's rows and then fills every cell in place is one:

```julia
@kernel partition(labels::Vector{Int}, n::Int) = rows = begin
    counts = zeros(Int, n)
    for r in eachindex(labels)
        counts[labels[r]] += 1
    end
    rows = [Vector{Int}(undef, counts[k]) for k in 1:n]
    counts .= 0
    for r in eachindex(labels)
        a = labels[r]
        counts[a] += 1
        rows[a][counts[a]] = r
    end
    rows
end
```

Any other write into an element of such a vector raises `CppEmissionError`
and names why. The element may be an input's row, a local's array or an
element another name holds, and Julia's write reaches that name too, which
a stored copy would not. Writes inside a nested function, generator or
comprehension are refused, and so is a range read `rows[i:j]` of a vector
whose elements are written. The replacement of an element containing arrays
(`rows[a] = v`) also raises `CppEmissionError`: retaining allocations that
escape through arbitrary indexed writes is not implemented yet. The exception runtime rejects nested arrays because its `std::vector` elements
would copy arrays and lose those aliases. Array-valued scan outputs,
array-valued `sum`/`prod` results and arrays of rank greater than two remain
unsupported.
