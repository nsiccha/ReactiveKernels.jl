# C++ arrays

This guide continues [C++ translations](cpp-translations.md): the forms that
make, read and describe vectors and matrices in `cpp_source`, each with
Julia's semantics.

## Broadcasting

Matrix broadcasting (0.1.650+) fuses scalar/vector/matrix operands in column
order. Runtime axes follow Julia's singleton expansion and empty-axis semantics;
mismatches fail before element evaluation (status 1). Results are fresh;
`Ref` shares whole arrays.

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

`vcat(a, b, …)` and `[a; b]` of numerical scalars and vectors, unit ranges
included (0.1.603 and later), give a fresh vector of the operands' summed
length holding each operand's elements in order, converted to their promoted
element type as Julia's `vcat` converts them: `vcat(1:n, x)` of a `Float64`
vector holds `Float64`s, and a negative `Int64` beside a `UInt64` vector is an
`InexactError` (status 7). This is also the call a kernel body's `vcat` makes
(`_native_vcat`). `vcat` of matrices, Julia's row-wise concatenation, raises
`CppEmissionError`.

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
call, only the arm that call selects. Arithmetic on
`nothing`, a tuple holding it, or any other read of its value raises
`CppEmissionError`.

`v[idx]` at a vector of integer positions copies `v[idx[k]]` in order, and
`all(v)` and `any(v)` of a Boolean vector are Julia's (0.1.555 and later).
`view(v, a:b)` (0.1.552 and later) reads `v[a:b]` in place (portable runtime)
or as a copy (exception runtime); `view(v, idx)` reads `v[idx]`. Views are
read-only: writing through one raises `CppEmissionError`. A position outside
`v` is the bounds error (status 3, or `std::out_of_range`); an empty range
reads nothing. Matrix views and Boolean masks raise `CppEmissionError`.

## Rows read at an index

A row-wise product of a matrix with rows of a table read at an index,
`vec(sum(A .* table[k, :]; dims=2))`, `sum(table[k, :] .* A; dims=2)` or
`dropdims(…; dims=2)`, the product on a line of its own or not, is one runtime
loop over the rows (0.1.615 and later), the operation the plan rewrite makes of
it for every target ([native programs](nonallocating.md#Rows-read-at-an-index)).
Each row reads its table row in place and adds its products in column order
from zero, as the native loop does, so nothing rows × columns is allocated and
a result of two or more rows has the native values bit for bit. Every entry of
`k` is checked against the table's rows first, also when there are no
columns (the bounds error, status 3, or `std::out_of_range`); then `A`
broadcasts against the gathered rows, an extent of 1 repeating, and other
extents that differ are a `DimensionMismatch` (status 1, or
`std::invalid_argument`). `A` and `table` are `Float32` or `Float64`
matrices, so the portable runtime translates it, and `k` a vector of integer
positions. Ordinary reverse through the loop (static Enzyme) adds each row's
cotangent into the table row it read. Integer matrices, whose products wrap
in Julia, raise `CppEmissionError`, as does gathering `table[k, :]` on its
own, which a sum whose gathered rows another value reads needs.

## Plates over tuples

A plate runs over its vectors and, as Julia's broadcast does, over a tuple of
numbers of one type (0.1.573 and later): its cells read the tuple's elements in
order, lengths broadcast as a vector's do, and the result is a fresh vector. A
tuple of numbers of different types raises `CppEmissionError`.

## Nested results and stacking

In the portable runtime, plates, broadcasts and comprehensions can produce
vectors and records containing vectors or matrices. Their storage retains
each element's arrays, including a view into an array, while freeing that
iteration's other temporary arrays. Every cell still runs in a runtime loop.
A matrix passed with `Ref` is shared by the cells of a plate.

`stack(rows)` and `stack(rows; dims=2)` place a vector of equally sized
vectors into a matrix's columns; `stack(rows; dims=1)` places them in its
rows. `dims` and all extents are runtime inputs. Empty inner vectors are
valid. An empty outer collection, unequal inner lengths, or a dimension
other than 1 or 2 returns status 1, corresponding to Julia's error.

Portable `vec(A)` of a dense matrix reads the same storage in column order,
including an empty matrix. It shares the matrix's write permission: writes
to an owned matrix through either shape affect the other; borrowed inputs
remain read-only. `copy(vec(A))` has independent storage.

Portable numerical-vector `cumsum` uses Julia's pairwise floating-point
accumulation and integer widening and wrapping. Empty inputs work.
Runtime `dims=1` accumulates, larger dimensions copy converted elements,
and dimensions below 1 return status 1.

Nested array elements preserve aliases to their storage. Reading an element
currently yields a read-only view: writing through it raises
`CppEmissionError`, as writing through another borrowed view does. The
replacement of an element containing arrays also raises `CppEmissionError`:
retaining allocations that escape through arbitrary indexed writes is not
implemented yet. The exception runtime rejects nested arrays because its `std::vector` elements
would copy arrays and lose those aliases. Array-valued scan outputs,
array-valued `sum`/`prod` results and arrays of rank greater than two remain
unsupported.
