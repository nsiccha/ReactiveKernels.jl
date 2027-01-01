# Base operations in helpers

Base operations that an `@traceable` helper writes in plain Julia, translated
as Julia computes them (0.1.625 and later). This page continues
[C++ translations](cpp-translations.md) and [JAX translations](jax-translations.md).
More for JAX: [Base operations in JAX helpers](jax-base-operations.md).

## Identity in a kernel

`a === b` asks whether two arrays are the same object. Assigning `b = a`
gives true. After `b = copy(a)`, `a !== b` holds even for empty arrays.
When the plan shares two identical child calls, both names refer to one result.

JavaScript compares array references. From ReactiveKernelsJS 0.1.6,
`js_run` preserves shared inputs and `Float64` identity distinguishes NaN
signs and payloads where the engine preserves them. `isequal` groups NaNs.

ReactiveKernelsCpp 0.1.6 translates provable cases such as aliases and
copies. Separate inputs can share storage without sharing identity, so C++
refuses that comparison. JAX refuses data-dependent identity.

## Checked singleton extraction

From 0.1.643, `only(x)` of a numerical array translates in JAX and both C++
runtimes, including calls inside helpers and views. It requires exactly one
logical element before reading it; empty and longer arrays retain Base's
cardinality errors. JAX raises `ValueError` (a callback error under JIT for a
traced condition); C++ raises `std::invalid_argument` or returns portable
status 1. Inactive branches do not perform the check or read. Ragged JAX rows
use their logical lengths, excluding padding. Ordinary backend AD differentiates
the checked read.

```@example singleton_source
using ReactiveKernels, ReactiveKernelsJAX, ReactiveKernelsCpp
@kernel scalar_coordinate(u::Vector{Float64}) = only(u)
f = prepare(scalar_coordinate)
python_source = jax_source(scalar_coordinate);
cpp_code = cpp_source(scalar_coordinate; runtime=:portable);
f([1.2]) # 1.2; f(Float64[]) and f([1.2, 2.3]) throw ArgumentError
```

## Reads outside an array

From 0.2.72, `cpp_source` (both runtimes) and `js_source` translate Base's
`get(A, i, default)` of a vector, matrix or range. It gives `A[i]` where the
index lies in `A` and `default` elsewhere. The index is one integer, which
counts a matrix's entries in column-major order, or a tuple of one integer per
axis. A ragged row ends at its own length. So one superposition cell serves
native runs and both modules:

```@example total_read
using ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsJS
@kernel superposed(units::Vector{Float64}, weights::Vector{Float64}, shifts::Vector{Int}) = begin
    cells = plate(1:length(units), Ref(units), Ref(weights), Ref(shifts)) do t, u, w, s
        sum(w[j] * get(u, t - s[j], 0.0) for j in eachindex(w); init = 0.0)
    end
    total = sum(cells)
end
cpp_code = cpp_source(superposed; want = :total, runtime = :portable);
javascript = ReactiveKernels.js_source(superposed; want = :total);
prepare(superposed; want = :total)([0.5, 0.3, 0.1], [2.0, 1.0], [0, 1])
```

The read is a branch. Outside `A` nothing is read, so a C++ gradient adds
nothing to `A` there and the default receives the cotangent. `get(f, A, i)`
calls `f` only outside `A`, and `checkbounds(Bool, A, i...)` is the test
alone. A `Bool` or array index is refused. In C++ the default has the type of
the entries: `get(x, i, 0)` of `Float64`s is refused, `get(x, i, 0.0)` is not.

## C++

`cpp_source` translates these in both runtimes:

- `maximum` and `minimum` on numerical vectors, matrices and unit ranges
  fold `max` or `min` in order, optionally mapping a function first. They
  propagate NaNs and order `-0.0` below `0.0`. Empty inputs raise an error
  (portable status 10, Julia 1.10 `MethodError`, 1.11+ `ArgumentError`), except
  that `maximum` of `abs` or `abs2` gives zero. A real `init` (0.1.654+)
  starts the fold and determines the
  result type together with the mapped element type. For example,
  `maximum(Float64[]; init = 0)` gives `0.0` in C++ and integer `0` in Julia.
- `all(f, x)` and `any(f, x)` short-circuit. `sum(f, x)` and `prod(f, x)` reduce
  `f.(x)` and raise the same empty-input error unless `f` is `identity`, `abs`
  or `abs2`. All four take a named function or its negation. From 0.2.118
  they also accept text vectors, as in `any(isequal("a"), v)` or
  `all(!isempty, v)`. For text, `isempty` tests for zero bytes. Character
  operations (`length`, `lastindex`, `eachindex`) raise `CppEmissionError`.
- `x in v` and `x ∉ v` on numerical or text vectors (0.2.118+) test
  `entry == x`. NaN never matches, `0.0 in [-0.0]` and `3 in [3.0]` hold.
  This excludes ranges and tuples. See [tables](cpp-tables.md) for sets.
- `clamp(x, lo, hi)` of numbers, and `clamp.(x, lo, hi)`, have the promoted
  type of the three and keep a NaN `x` (0.2.81 and later). `first(x)` and
  `last(x)` give the end entries of a vector, matrix or unit range; an empty
  array has none (status 3). `Vector(x)`, `Array(x)` and `Matrix(A)`, or with
  an element type `Vector{Float64}(x)`, give a fresh array of the entries; one
  the type cannot hold is an `InexactError` (status 7).
- `first(v, n)` and `last(v, n)` of a numerical vector (0.2.116 and later)
  give a fresh vector of its first or last `min(n, length(v))` entries, and a
  negative `n` is Julia's `ArgumentError` (status 1). `n` is any integer: an
  input, a length such as `length(steps)` or arithmetic on one, and a ragged
  row counts its own length. Of a range or a matrix they are refused.
- `push!(out, x)` lengthens a local vector of numbers, as a statement of its
  own (0.2.85 and later); [C++ vectors that grow](cpp-growth.md) says which
  vectors may grow. `append!`, `pop!` and other calls that change an
  array's length raise `CppEmissionError`. Write a comprehension or `vcat`, or
  allocate the final length with `zeros(T, n)` and write its entries.
- `collect(x)` and `repeat(x, m)` of a vector or a unit range build fresh
  vectors; a negative count is Julia's `ArgumentError`. `sum(A; dims = d)` and
  `prod(A; dims = d)` of a matrix, with `d` written as `1` or `2`, give its
  one-row or one-column matrix, each entry combined in index order from the
  operation's identity. [`any`, `argmin` and the like](reductions-along-a-dimension.md).
- `Vector{T}(undef, n)`, `Matrix{T}(undef, m, n)` and `Array{T,N}(undef, ...)`
  of numbers allocate fresh storage; Julia leaves its entries undefined, and
  here they are zeros. `A .= x` and `A .op= x` store into a local or fresh
  vector or matrix and return it: each operand must have the destination's
  extent or extent 1 (Julia's `DimensionMismatch`, status 1), a right-hand
  side that reads `A` reads its old entries, and a vector stored into a
  matrix is a column. An input is read-only, as for an indexed write. A
  broadcast into indexed entries (`A[1:2] .= 0`) is described in
  [C++ broadcasts](cpp-broadcasts.md).
- `for j in a, i in b` is Julia's loop nest: each pass binds both anew, and
  `break` leaves every level. A loop, block or statement under `@inbounds`, `@simd` or
  `@boundscheck` (0.2.97 and later) translates as it does without the macro:
  every index is still checked, and a `@simd` loop runs its iterations in
  order.
- `isless(a, b)` of numbers (0.2.97 and later) is Julia's order, the one
  `sort` uses: `-0.0` before `0.0`, NaN after every other number, and an
  integer and a float compared exactly.
- `NamedTuple{names, T}(t)` and `NamedTuple{names}(t)` of a tuple (0.2.97 and
  later) give the record the literal `(a = t[1], b = t[2])` gives, its numbers
  converted to the field types (`InexactError`, status 7, where one cannot
  hold the value). A tuple of another length throws Julia's error:
  `ArgumentError` (status 1) with field types, `ErrorException` (status 10)
  with names alone.
- `sign(x)` of a real scalar returns the same type as `x` and preserves
  `-0.0`, `0.0` and `NaN`.
- Keyword `repeat`, `map`, integer `fld`, `cld`, `mod` and `mod1`,
  Statistics' `median`, and the fields and folds of tuples (0.2.114 and later),
  `findfirst(f, x)` with its `nothing` (0.2.127 and later) and `findall` are in
  [C++ summary operations](cpp-summaries.md).
- `muladd(x, y, z)` of real numbers (0.2.131 and later) is `x * y + z`,
  which C++, like Julia, may fuse. `evalpoly(x, p)` at a real `x` is Base's
  Horner rule over a tuple or a vector; a complex `x`, or integer
  coefficients at a float `x`, is refused.
- `eps(T)`, `eps()`, `eps(x)` and `floatmin(T)` of `Float64` and `Float32`;
  `abs2` of a real number (`x * x`); `signbit`; `copysign(x, y)` of a float or signed integer `x`;
  `hypot(x, y)` of two real numbers (0.2.110 and later), in the float type
  they promote to, within an ulp of Julia's value; `isequal` of
  numbers (`isequal(0.0, -0.0)` is false, `isequal(NaN, NaN)` true); `a === b`
  and `a !== b` of numbers (equal bits), strings and `Symbol`s, and values of
  two types, never `===` (`d === nothing` of a tuple `d`; a `nothing` argument's own
  tests are in [C++ arrays](cpp-arrays.md)); and types written with parameters
  (`Tuple{Real,Real}` in a type test, `Matrix{Float64}(undef, ...)`).
- An interpolated message, `"need positive, got $x"`, evaluates its values in
  order; the exception runtime prints each number as Julia's `print` does (a
  float's shortest round-tripping digits, `1.0e-5`, `NaN`), and the portable
  runtime reports the exception by its status alone. A message joined with
  `*`, `"a positive " * "value for $n entries"`, is the same: literals are
  joined while translating, and the exception runtime joins the rest at run
  time (0.2.109+). A helper that returns
  `nothing` after its checks is called as a statement, also where its result
  is bound or in a conditional's arm, and its result is that `nothing`.
- A portable message may interpolate any value, such as the vector of labels
  a check read (`"got $(labels)"`, 0.2.110 and later): the message keeps its
  authored text, and the value is computed in order. The exception runtime,
  which prints its message, interpolates numbers, Booleans, strings and
  symbols, and refuses another value.

`cpp_source` refuses a helper that reads a global numerical value: numerical
values remain runtime HAVE inputs. The exception, from 0.2.96, is a module's `const`
integer or Boolean, such as an enumeration's code (`const NORTH = 1`), which
is written as its value. A floating-point `const` stays an input. `jax_source` makes a global that is not `const`
[an input of the module](jax-globals.md).
