# C++ broadcasts and slice writes

This guide continues [C++ arrays](cpp-arrays.md): the dotted calls that
`cpp_source` fuses over vectors and matrices, row-wise products with rows read
at an index, reshaped arrays and transposed copies, and the writes of a value
or a broadcast into a slice of an owned array, each with Julia's semantics.

## Broadcasting

Matrix broadcasting (0.1.650+) fuses scalar/vector/matrix operands in column
order. Runtime axes follow Julia's singleton expansion and empty-axis semantics;
mismatches fail before element evaluation (status 1). Results are fresh;
`Ref` shares whole arrays.

From 0.2.104 the portable loops of a broadcast compare no bound at each entry:
operands read at the loop's index, and a vector result's entries, stay in
range by construction once the axes are checked, as in Julia's own broadcast.
The same holds for a plate's cells, a vertical `vcat` and `cumsum`, which
first checks once that its result has an entry for each of its input's. A
loop then carries no error state, which a static Enzyme derivative would
otherwise store for each entry. Where one array alone spans an axis, both
runtimes read it at the index itself, with no test for an extent of 1.

From 0.1.654 an operand may be a transposed vector, `v'` or `transpose(v)`
(one row of `length(v)` columns), or a transposed matrix, `A'` or
`transpose(A)` of a real matrix. Each is read in place, without a copy, with
the singleton expansion of its transposed shape: `A .* v'` scales column `j`
of `A` by `v[j]`, `exp.(-2 .* (transpose(c) .+ lv))` is the
`length(lv) × length(c)` matrix, and `A .+ transpose(B)` needs `B` of
`size(A)` transposed (or an axis of extent one). A mismatch is Julia's
`DimensionMismatch` (status 1). From 0.2.9 `reshape(v, 1, n)` and
`permutedims(v)` are one-row operands too
([below](#Reshaping-and-transposed-copies)).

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
in Julia, raise `CppEmissionError`. A sum whose gathered rows another value
reads copies them first, as `table[k, :]` on its own does.

## Reshaping and transposed copies

`reshape(x, m, n)`, `reshape(x, n)`, `reshape(x, size(M))` and one `:`
(`reshape(x, m, :)`) translate for a vector, a dense matrix or a unit range
(0.2.9 and later), and `vec(A)` for a dense matrix. Extents are runtime
`Int64` inputs and may be 0. Negative extents, and extents whose product is
not `length(x)`, return status 1. A `:` beside an extent of 0 is 0 for an
empty array, as in Julia 1.12; Julia through 1.11 throws a `DivideError`.

Julia's `reshape` and `vec` share the storage of their argument:

- The portable runtime shares it too. Writes to an owned array through either
  shape affect the other, and an input's reshape is read-only. `copy(vec(A))`
  has independent storage.
- The exception runtime cannot share storage. It translates `reshape` and
  `vec` of inputs and of temporaries such as `x .* 2`. For a named array that
  the kernel itself computed it raises `CppEmissionError`.

`permutedims(A)` of a matrix of numbers, and `permutedims(v)` of a vector (one
row), are fresh copies in both runtimes. The kernel may write them.

These raise `CppEmissionError`: three or more dimensions, `permutedims` with a
permutation, and `reshape` of `transpose(A)` (use
`reshape(permutedims(A), ...)`).

## Slice writes

From 0.1.654, `a[I...] = x`, `a[I...] .= x` and `a[I...] .op= x` (`.+=`,
`.*=`, …) write a slice of an owned vector or matrix when a colon or unit
range is among its one or two indices: `P[:, t] = v`, `R[i, :] .= v .+ i`,
`w[n+1:end] = v`, `B[2:3, 2:end] = M`, `M[2:k+1] = v[1:k]` (a linear range of
a matrix) and `P[:, n] .*= 3`. The steps run in Julia's order, and each error
is Julia's:

- The indices are checked first, as for a read (`BoundsError`, status 3),
  then the right-hand side is computed.
- `=` stores an array whose shape is the slice's, apart from axes of extent
  one: a vector, or a matrix of `length` entries, fills a one-index slice, and
  a `1 × 6` matrix fills a `2 × 3` block. A vector filling a two-axis block
  needs one entry per element. Any other shape is a `DimensionMismatch`
  (status 1). `=` of a number into a slice is Julia's `ArgumentError`
  (status 1), even into no entries; `.=` fills with it.
- `.=` broadcasts its right-hand side to the slice's shape: each operand's
  axis has the slice's extent or extent one (status 1 otherwise), so
  `M[1:2, :] .= [1.0, 2.0]` fills rows from a column. `.op=` reads the slice's
  old entries, as `a[I...] .= a[I...] .op x` does.
- Each entry is converted to the destination's element type as it is stored
  (`InexactError`, status 7, after the earlier stores).
- A right-hand side that shares the destination's storage, such as
  `w[2:end] = view(w, 1:length(w)-1)` or `P[:, t] .= P[:, t-1] .* 2`, is read
  from a copy taken before the first store, as Julia's unaliasing does. A
  fresh right-hand side (`zeros`, `copy`, a fused broadcast) is stored
  without one.

Writing a borrowed input, or into an array whose elements are arrays, raises
`CppEmissionError`, as for a scalar write. So does `.=` into one indexed entry,
`w[1] .= x`, and a slice with more than two indices. The value of
`a[I...] .= x` is a view of `a`, which is not translated; read `a` after the
write.
