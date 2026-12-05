# C++ translations

This guide continues [C++ source](cpp.md): calls of Base, LinearAlgebra and
LogExpFunctions functions that have no single C++ library counterpart, and
local bindings. Each is translated with Julia's semantics, in both runtimes
where its types are supported (ReactiveKernels 0.1.523 and later).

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

## Locals

Typed local assignments perform the declared conversion. `let` and loop-local
bindings keep their scopes, and an assignment expression returns its original
right-hand side. Local declarations in a `while` condition are not translated
yet.

A conditional opens no scope, so a local first assigned in its arms is defined
after it (0.1.533 and later). When every arm that completes assigns it one
type, it is declared before the conditional. Reading it after a conditional
that leaves it unassigned on some path, where Julia raises `UndefVarError`, or
whose arms assign it different types, raises `CppEmissionError`.

Assigning an array to a local rebinds the local, as in Julia (0.1.533 and
later). A local that holds an owned array and is assigned a borrowed input
stores a copy, so the input is never written. Its value then counts as
borrowed: writing it raises `CppEmissionError`, as writing the input does,
also after a conditional or loop on some path through which it may have been
assigned the input. Each such assignment allocates its copy. The portable
runtime releases a copy made in a loop once no local assigned in the loop
holds it (0.1.536 and later), any other when the call returns. The exception runtime has no local for an array that is
owned on one path and borrowed on another, and refuses one.

A called kernel that rebinds its array parameter rebinds only its own: the
caller's local keeps its value. In the exception runtime the parameter then
copies an owned vector, which Julia shares with the caller, so writing it
raises `CppEmissionError`.
