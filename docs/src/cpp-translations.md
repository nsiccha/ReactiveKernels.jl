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

## Slices and comprehensions

From 0.1.544, indexing a vector or matrix with colons and unit ranges
(`a[:, j]`, `a[i, :]`, `a[2:end, 1:j]`, `a[:]`, `v[i:j]`) gives a fresh array
holding a copy of the selected elements, as Julia's `getindex` does: a vector
when one axis is kept, a matrix when two are. Writing it leaves the source
unchanged. Every index is checked before anything is read: an integer index
must lie in its axis even when the kept axis is empty, and an empty range may
lie anywhere, so `v[5:4]` is empty and `v[0:1]` is a `BoundsError` (status 3).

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
(0.1.570 and later) converts each element to `T`: `Float64[x, n, true]` holds
three `Float64`s, and an element that `T` cannot hold exactly, such as `2.5`
in `Int64[…]`, is an `InexactError`, as for a checked conversion. `T[]` is an
empty `Vector{T}`, while the untyped `[]` has no element type and raises
`CppEmissionError`, as do the typed concatenations `T[a; b]` and `T[a b]`.

`eltype(x)` and `typeof(x)` read only the static type of `x`, for example in
`zeros(eltype(v), length(v))`. `zero(a)` of a numerical vector or matrix is a
fresh array of zeros of its shape. `size(v)` of a vector is `(length(v),)`,
and `size(v, d)` is its length for `d == 1`, 1 for a later dimension, and an
error for `d < 1` (status 3, as for a matrix).

`v[idx]` at a vector of integer positions copies `v[idx[k]]` in order, and
`all(v)` and `any(v)` of a Boolean vector are Julia's (0.1.555 and later).
`view(v, a:b)` (0.1.552 and later) reads `v[a:b]` in place (portable runtime)
or as a copy (exception runtime); `view(v, idx)` reads `v[idx]`. Views are
read-only: writing through one raises `CppEmissionError`. A position outside
`v` is the bounds error (status 3, or `std::out_of_range`); an empty range
reads nothing. Matrix views and Boolean masks raise `CppEmissionError`.

## Input checks

An `input_check!` callback runs in C++ when its package translates it
(ReactiveKernels 0.1.552 and later): ReactiveKernelsPPL's check of the packed
point returns status 2 on a wrong length. Any other callback raises
`CppEmissionError` naming it, so no plan is emitted without its check.

## Integers and conversions

`UInt64` and `UInt32` are scalar types of both runtimes and both ABIs
(0.1.544 and later), as `uint64_t` and `uint32_t`; unsigned literals such as
`0x9e3779b97f4a7c15` keep their values. Integer arithmetic wraps as Julia's
does, also between signed and unsigned operands, whose result has Julia's
promoted type. Comparisons of a signed with an unsigned integer, or of an
integer with a float, compare their values (`-1 < 0x01` and
`typemax(Int64) < 2.0^63` are true), where C++ would first convert one
operand.

Integer `<<`, `>>` and `>>>` of `Int64`, `Int32`, `UInt64` or `UInt32` keep
Julia's semantics: a count at or beyond the width shifts every bit out (`<<`
and `>>>` give zero, `>>` the sign, which is zero for an unsigned integer),
and a negative count shifts the other way; `>>>` shifts in zeros whatever the
sign. Integer `div` and `rem` (also `a % b`) truncate toward zero; a zero
divisor, or for `div` the signed minimum divided by `-1`, is Julia's
`DivideError`, a math domain error, and `rem` of the minimum by `-1` is 0.
`div`, `rem`, `min` and `max` of a signed and an unsigned integer follow
rules of their own in Julia and raise `CppEmissionError`; convert the operands
to one type first. Checked conversions such as `UInt64(a)` or `Int64(u)` are
an `InexactError` when the value does not fit, while `x % T` (`rem(x, T)`),
`unsigned(x)` and `signed(x)` convert modulo the width of `T`, as in Julia.
`isodd` and `iseven` take integer or Boolean operands.
`&`, `|` and `xor` of two `Bool`s give a `bool`, as Julia's `Bool`, where
C++ would promote them to `int` (0.1.549 and later), so masks such as
`(a .> 0.5) .& (b .> 0.5)` are stored as `Bool` vectors in both runtimes;
both operands are evaluated, as in Julia.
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
