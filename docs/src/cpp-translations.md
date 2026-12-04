# C++ translations

This guide continues [C++ source](cpp.md): calls of Base, LinearAlgebra and
LogExpFunctions functions that have no single C++ library counterpart. Each
is translated with Julia's semantics, in both runtimes where its types are
supported (ReactiveKernels 0.1.523 and later).

## LogExpFunctions

`LogExpFunctions.log1pexp` and `logaddexp` of floats emit the library's
piecewise forms with its thresholds as lazy choices, so only the selected
form runs and is differentiated. `logaddexp`
follows the library's maintained `dogfood` branch: a finite tie keeps the
difference of its operands, so differentiating the emitted code gives
(1/2, 1/2) there. Registered LogExpFunctions releases through 1.0.6 compute the
same values but give (1, 0) at a tie natively.

## Vectors and matrices

`LinearAlgebra.dot` of two real vectors, a matrix times a vector, and
`transpose(p) * m` or `p' * m` of a real vector `p` (read through `vec`; times
a vector it is a dot product) emit runtime loops. They accumulate in index
order from zero, as LinearAlgebra's generic methods do; native Julia calls
BLAS, so values agree to rounding. Base arithmetic with vector operands
follows Julia too: negation, scaling by a number (`a * x`, `x * a`, `x / a`),
and sums and differences of vectors. Mismatched lengths are a
`DimensionMismatch`. Other arithmetic with an array operand, such as a matrix
product or a transposed matrix, raises `CppEmissionError`; write elementwise
work with dotted operators. Matrix inputs need the portable runtime.

## Integers and conversions

Integer `<<` and `>>` of `Int64` or `Int32` keep Julia's semantics: a count
at or beyond the width shifts every bit out (`<<` gives zero, `>>` the sign),
and a negative count shifts the other way. Integer `div` truncates toward
zero; a zero divisor or the minimum divided by `-1` is Julia's `DivideError`,
a math domain error. `isodd` and `iseven` take integer or Boolean operands.
`oftype(x, y)` converts `y` to the type of the scalar `x` with `convert`'s
checked integer conversion; like `zero(x)`, it reads only the type of `x`.
