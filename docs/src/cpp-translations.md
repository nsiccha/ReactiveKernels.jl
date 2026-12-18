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

`logsumexp(x)` (0.2.22+) takes a vector, matrix, range or tuple of real
numbers, and `logsumexp(A; dims = 1)` or `dims = 2` a matrix's columns or
rows. As in the library, the maximum's own term stays out of the sum, so a
value near zero keeps its digits; a tie shares the softmax derivative.
A static gradient along `dims` needs libEnzyme `32c7df5a` or later at plain
`-O2`. Earlier builds stop with ``Assertion `LegalOr' failed`` (Enzyme snag
`type-analysis-ad-981b5f73`); compile with `-fno-vectorize` there.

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
For custom matrix operators, see [immutable structs](exported-structs.md).

For real vectors and [portable string labels](cpp-aggregate.md),
`unique(x)` preserves first-seen order and `sort(x)` is stable.
Both return fresh vectors using linear scratch space and O(n log n)
comparisons. They distinguish signed zeros and treat NaNs as equal.
Negative zero precedes positive zero and NaNs sort last. Strings compare
by UTF-8 bytes without normalization. Shorter prefixes sort first.

Given sorted `levels`, `searchsortedfirst(levels, value)` returns the
one-based insertion point by binary search. For an exact lookup, test
`k <= length(levels) && isequal(levels[k], value)`. This safely handles
empty vectors and values above the last level.

For unsorted numeric vectors, follow `d = Dict{eltype(x),Int}()` immediately
with `for (i, v) in enumerate(x); get!(d, v, i); end`. The compiler sorts
indices of a snapshot once. Each `get(d, key, default)` takes logarithmic
time and returns the first one-based position matching `isequal` or the
`Int64` default. The dictionary must stay local and supports only these
reads after construction; any other `Dict` is a hash table ([tables](cpp-tables.md)).

Static Enzyme reverse through sorting (including `unique` and this lookup) needs libEnzyme
`97e92095` or later. Earlier builds crash once the underlying sort
recurses, even if only a scalar used after constant labels is active
(Enzyme snag `differentiate-or-db797494`).
`benchmark/repro_cpp_order_reverse.cpp` reproduces it without Julia.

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

`Int128` is an internal scalar of both runtimes (0.2.112 and later), so a
range of `Int64` labels can be formed without overflow and converted back
with a checked `Int`:

```julia
dense = Int128(maximum(labels)) - Int128(minimum(labels)) + 1 <= 4 * length(labels) + 64
n = Int(Int128(maximum(labels)) - Int128(lo) + 1)   # InexactError beyond Int64
```

`Int128(x)` of an `Int64`, `Int32`, `UInt64`, `UInt32` or `Bool`, Int128
literals, `+`, `-` and `*` (wrapping, as in Julia), comparisons, `&`, `|`,
`xor`, `abs`, `min` and `max` are translated, and `Int(x)`, `Int32(x)`,
`UInt64(x)`, `UInt32(x)` and `Bool(x)` of an Int128 are checked: a value
outside the type is Julia's `InexactError`, status 7 of the portable
runtime. The C++ type is `__int128`, a GCC and Clang extension declared with
`__extension__`, so `-Wall -pedantic` stays quiet; MSVC has no 128-bit
integer, and a source that uses one stops there with `#error`. The product
is formed from 64-bit products, so a wasm32 link against wasi-libc alone
needs no compiler-rt builtin. An Int128 does not cross the entry ABI and is
not an element of an array or a table: an input, an output, a `Vector{Int128}`
or a `Dict` keyed by Int128 raises `CppEmissionError`, as do `/`, `div`,
`rem`, shifts and float operands of an Int128.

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

How long the portable runtime keeps an array, and when one name's storage
passes to another, is in [C++ workspaces](cpp-workspace.md#Storage-within-a-call).

A called kernel that rebinds its array parameter rebinds only its own: the
caller's local keeps its value. In the exception runtime the parameter then
copies an owned vector, which Julia shares with the caller, so writing it
raises `CppEmissionError`.
