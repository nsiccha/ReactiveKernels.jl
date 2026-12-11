# C++ translations

These translations preserve Julia semantics in both runtimes
([C++ source](cpp.md)).

## LogExpFunctions

Float `log1pexp`/`logaddexp` retain library thresholds and lazy evaluation and
differentiation. `logaddexp` follows `dogfood`: finite ties retain the operand
difference, giving derivatives (1/2, 1/2). Registered releases through 1.0.6
give identical values but native tie derivatives (1, 0).

`logistic`, `logit` and `logsubexp` support Float32/Float64 (0.1.640+),
preserving library formulas, rounded tails and domains, with ordinary reverse.
`logit` follows loaded 0.3/1.x formulas; Base `atanh` keeps domain checks.
`logsubexp(x,y) = log(abs(exp(x)-exp(y)))` promotes mixed floats: either order
works. Finite/negative-infinite ties give `-Inf`; positive-infinite ties give `NaN`.

## Stable rewrites

Unless `simplify = false` (0.1.617 and later), recipes take native
preparation's stable form, also across statements but not plate cells, so
values and gradients stay finite: `log(exp(u))` is `u`.

## Vectors and matrices

`LinearAlgebra.dot` of two real vectors, and
`transpose(p) * m` or `p' * m` of a real vector `p` (read through `vec`; times
a vector it is a dot product) emit runtime loops. They accumulate in index
order from zero, as LinearAlgebra's generic methods do; native Julia calls
BLAS, so values agree to rounding. Dense `Float64`/`Float32` matrix-vector
products call Eigen, with native CBLAS and loop build options described in
[C++ linear algebra](cpp-linear-algebra.md). Base arithmetic with vector operands
follows Julia too: negation, scaling by a number (`a * x`, `x * a`, `x / a`),
and sums and differences of vectors. Mismatched lengths are a
`DimensionMismatch`. Matrix products, transposed matrices, factorizations and
solves are in [C++ linear algebra](cpp-linear-algebra.md), Fourier transforms and
complex numbers in [Fourier transforms](cpp-fourier.md). Other arithmetic
with an array operand raises `CppEmissionError`; write elementwise work with
dotted operators. Matrix inputs need the portable runtime.

## Slices and comprehensions

Slices, comprehensions, vector literals, views, static type queries and
gathered row sums are in [C++ arrays](cpp-arrays.md), other Base operations in
[helpers](base-operations.md).

## Input checks

An `input_check!` callback runs in C++ when its package translates it
(ReactiveKernels 0.1.552 and later): ReactiveKernelsPPL's check of the packed
point returns status 2 on a wrong length. Any other callback raises
`CppEmissionError` naming it, so no plan is emitted without its check.

## Generated methods

A method that a package generates, such as one its macro writes into the
caller's module, cannot carry `@traceable`. The package hands its source over
as a `TraceableSource` through a provider it registers with
`register_source_provider!` ([JAX helpers](jax-helpers.md) shows one), and
`cpp_source` translates that source as it translates an `@traceable` body. It
asks the providers for a call that has no C++ translation of its own and no
`@traceable` source, as `jax_source` does, so a recorded `@traceable` source
comes first. A package whose core does not load ReactiveKernels can supply
its helpers' sources this way from its ReactiveKernels extension. Native
execution still runs the original method.

## Keyword arguments

A call with keyword arguments, such as `basis(x; k = M, domain = (-L, L))`,
binds the keyword formals of the method its positional argument types select,
as Julia's keyword sorter does. Those formals come from an `@traceable`
method's signature, or from the `keywords` of a provider's `TraceableSource`,
for example `TraceableSource((:x,), body, mod; keywords = (:(k::Int),
:(domain = (-1.0, 1.0))))`. A passed keyword is an argument of the translated
body. An omitted one runs its default in the method's scope, left to right, so
a default may read the arguments and earlier keywords. A call that omits an
optional positional argument of an `@traceable` keyword method fills it in and
translates the call it forwards to. A missing required keyword, an unknown
keyword, a value of another declared type, or keywords passed to a source
that declares none raise `CppEmissionError`, as Julia refuses those calls.
Splatted keyword arguments (`f(x; kw...)`) are not translated.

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

[Nested results](cpp-arrays.md#nested-results-and-stacking) retain storage.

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

Element accesses of an array of numbers copy what they read, so a local
read whole once after accessing its elements, such as `X = copy(W)` written
row by row and then returned, still hands its storage over at that read
(0.1.666 and later). A record hands its storage over field by field: a tuple
literal holds its arrays' storage alone when each array is fresh or a local's
last read, and a name holding such a record, read only field by field with
each field read once, gives each field's storage to that field's reader. A
field read is `p[1]`, `p.rows`, a destructuring `(X, c) = p`, or a call that
passes `p` to a kernel reading only some of its fields, as a resolved
method's kernel calls its children. So a helper returning a fresh window in
a tuple, `(X, count)`, hands `X` to a caller's `copy(p[1])`. A field read
twice or by two kernels, a record that is also read whole, and a read in a
loop keep their copies. A call of a `@traceable` function takes storage like
an authored source when its argument types select a source that is lowered
as one call.

A called kernel that rebinds its array parameter rebinds only its own: the
caller's local keeps its value. In the exception runtime the parameter then
copies an owned vector, which Julia shares with the caller, so writing it
raises `CppEmissionError`.
