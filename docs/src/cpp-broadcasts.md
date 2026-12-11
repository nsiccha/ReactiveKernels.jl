# C++ broadcasts and slice writes

This guide continues [C++ arrays](cpp-arrays.md): the dotted calls that
`cpp_source` fuses over vectors and matrices, and the writes of a value or a
broadcast into a slice of an owned array, each with Julia's semantics.

## Broadcasting

Matrix broadcasting (0.1.650+) fuses scalar/vector/matrix operands in column
order. Runtime axes follow Julia's singleton expansion and empty-axis semantics;
mismatches fail before element evaluation (status 1). Results are fresh;
`Ref` shares whole arrays.

From 0.1.652 an operand may be a transposed vector, `v'` or `transpose(v)`
(one row of `length(v)` columns), or a transposed matrix, `A'` or
`transpose(A)` of a real matrix. Each is read in place, without a copy, with
the singleton expansion of its transposed shape: `A .* v'` scales column `j`
of `A` by `v[j]`, `exp.(-2 .* (transpose(c) .+ lv))` is the
`length(lv) × length(c)` matrix, and `A .+ transpose(B)` needs `B` of
`size(A)` transposed (or an axis of extent one). A mismatch is Julia's
`DimensionMismatch` (status 1). `reshape(v, 1, n)` raises `CppEmissionError`.

## Slice writes

From 0.1.652, `a[I...] = x`, `a[I...] .= x` and `a[I...] .op= x` (`.+=`,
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
