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

## Random draws

`random_uniform`, `random_normal` and the other counter-based draws of
[Random draws](random.md) emit Random123's Threefry2x32 block with its BSD
license notice and return the native draws.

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
assigned the input. Each such assignment allocates its copy. The exception runtime has no local for an array that is
owned on one path and borrowed on another, and refuses one.

In the portable runtime an array lives until the call returns, except in a
loop (0.1.536 and later): `while` and `for` loops, scans, plates, generator
reductions and a broadcast's element loop mark the call's storage before
they start. When each iteration begins, and after the loop, they free what
was allocated since the mark unless a local assigned in the loop still holds
it, such as the new value of a rebound local or an alias of its previous
one. Peak storage then follows the arrays one iteration keeps live, not the
iteration count. Each iteration still allocates its new arrays, and a loop
whose code allocates nothing gets no mark.

The portable runtime also hands over storage that only one name holds at that
name's last read (0.1.543 and later), where a copy would be the only other
holder. Such storage is a fresh allocation, like `zeros(n)` or a `copy`. It
is held by a computed argument, by a local assigned once and read once in the
same loop body or function, or by a plan value one recipe input reads. A
kernel, authored source, `copy` or `identity` takes it, and so does a kernel
parameter read once outside any loop or closure. A `copy` of storage taken
this way is that storage: a kernel that copies a fresh workspace before
writing it writes the caller's allocation, and returns the same values with
one array fewer. Everything else keeps its copy, including a name read again
or read in a loop or closure its value comes from outside of, a value the
kernel also returns, and an argument of a loop body, an ODE right-hand side or
a branch, which may read it again. A declared-type check reads no runtime
value and does not count. The exception runtime copies as before.

A called kernel that rebinds its array parameter rebinds only its own: the
caller's local keeps its value. In the exception runtime the parameter then
copies an owned vector, which Julia shares with the caller, so writing it
raises `CppEmissionError`.
