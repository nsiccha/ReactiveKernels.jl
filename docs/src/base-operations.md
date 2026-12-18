# Base operations in helpers

Base operations that an `@traceable` helper writes in plain Julia, translated
as Julia computes them (0.1.625 and later). This page continues
[C++ translations](cpp-translations.md) and [JAX translations](jax-translations.md).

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
using ReactiveKernels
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
using ReactiveKernels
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

- `maximum(f, x)`, `minimum(f, x)`, `maximum(x)` and `minimum(x)` of a
  numerical vector, matrix or unit range combine `f` of each entry in order
  with `max` or `min`, which propagate a NaN and order `-0.0` below `0.0`. An
  empty collection raises Julia's message as an error (status 10; Julia throws
  a `MethodError`), except that `maximum` of `abs` or `abs2` is zero there.
  With a real `init` (0.1.654 and later), `maximum(x; init)`,
  `maximum(f, x; init)` and the `minimum` forms fold `max` or `min` from
  `init` over the entries, so an empty collection gives `init`. The result has
  the promoted type of `init` and `f`'s entries: `maximum(v; init = 0)` of a
  `Float64` vector is a `Float64`, also over no entries, where Julia returns
  `init` itself, the `Int64` `0`, and a typed C++ result holds `0.0`. `all(f, x)` and
  `any(f, x)` call `f` entry by entry until one decides the value, as Julia's
  short circuit does. `sum(f, x)` and `prod(f, x)` reduce `f.(x)`; over no
  entries they raise the same error unless `f` is `identity`, `abs` or `abs2`. `f` is a
  named function or `!` of one; an anonymous function is not translated yet.
- `clamp(x, lo, hi)` of numbers, and `clamp.(x, lo, hi)`, have the promoted
  type of the three and keep a NaN `x` (0.2.81 and later). `first(x)` and
  `last(x)` give the end entries of a vector, matrix or unit range; an empty
  array has none (status 3). `Vector(x)`, `Array(x)` and `Matrix(A)`, or with
  an element type `Vector{Float64}(x)`, give a fresh array of the entries; one
  the type cannot hold is an `InexactError` (status 7).
- `push!(out, x)` lengthens a local vector of numbers, as a statement of its
  own (0.2.85 and later); [C++ vectors that grow](cpp-growth.md) says which
  vectors may grow. `append!`, `pop!` and other calls that change an
  array's length raise `CppEmissionError`. Write a comprehension or `vcat`, or
  allocate the final length with `zeros(T, n)` and write its entries.
- `collect(x)` and `repeat(x, m)` of a vector or a unit range build fresh
  vectors; a negative count is Julia's `ArgumentError`. So do, from 0.2.108,
  `repeat(x; inner = k, outer = m)` with integer counts, either left out, and
  `map(f, x)` of one vector, matrix or unit range, `f` a named or anonymous
  function: the array of `f` of each entry, as the comprehension
  `[f(v) for v in x]` gives it. `sum(A; dims = d)` and
  `prod(A; dims = d)` of a matrix, with `d` written as `1` or `2`, give its
  one-row or one-column matrix, each entry combined in index order from the
  operation's identity.
- `Vector{T}(undef, n)`, `Matrix{T}(undef, m, n)` and `Array{T,N}(undef, ...)`
  of numbers allocate fresh storage; Julia leaves its entries undefined, and
  here they are zeros. `A .= x` and `A .op= x` store into a local or fresh
  vector or matrix and return it: each operand must have the destination's
  extent or extent 1 (Julia's `DimensionMismatch`, status 1), a right-hand
  side that reads `A` reads its old entries, and a vector stored into a
  matrix is a column. An input is read-only, as for an indexed write, and a
  broadcast into indexed entries (`A[1:2] .= 0`) raises `CppEmissionError`.
- `for j in a, i in b` is the loop nest Julia runs; a `break` leaves every
  level, as in Julia. A loop, block or statement under `@inbounds`, `@simd` or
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
- `fld`, `cld`, `mod` and `mod1` of two integers (0.2.108 and later), with
  Julia's signs: `mod(-1, 3)` is 2 and `mod1(3, 3)` is 3. A zero divisor, and
  `fld` or `cld` of the least integer by -1, are a `DivideError` (status 4,
  or `std::domain_error`); `mod(x, -1)` is 0. Of floats they stay refused.
- Statistics' `median(x)` of a vector or matrix of numbers (0.2.108 and later,
  with Statistics loaded): a float of the entries' type, or a `Float64` for
  integers. Any NaN entry gives NaN, the order is Julia's (`-0.0` before
  `0.0`), an even count gives `a / 2 + b / 2` of the two middle entries, and
  no entries is an `ArgumentError` (status 1). The copy is sorted whole.
- `getfield(r, :a)`, `getproperty(r, :a)` and `getfield(t, 2)` of a tuple or
  named tuple with the field written in the call (0.2.108 and later), also
  broadcast, `getfield.(rows, :a)`. `Tuple(f(q) for q in t)` over a tuple
  whose length its type gives, such as `fieldnames(T)` or `(x, y)`, is the
  tuple of `f` of each entry, `f` translated once per entry; its entries are
  numbers or records of numbers. `sum(t)` and `prod(t)` of a tuple of numbers
  of one type add or multiply its fields left to right, small integers as
  `Int`; of a tuple of mixed types they raise `CppEmissionError`.
- `eps(T)`, `eps()`, `eps(x)` and `floatmin(T)` of `Float64` and `Float32`;
  `abs2` of a real number (`x * x`); `signbit`; `copysign(x, y)` of a float or signed integer `x`; `isequal` of
  numbers (`isequal(0.0, -0.0)` is false, `isequal(NaN, NaN)` true); `a === b`
  and `a !== b` of numbers (equal bits) and of values of two types, which are
  never `===` (`d === nothing` of a tuple `d`; a `nothing` argument's own
  tests are in [C++ arrays](cpp-arrays.md)); and types written with parameters
  (`Tuple{Real,Real}` in a type test, `Matrix{Float64}(undef, ...)`).
- An interpolated message, `"need positive, got $x"`, evaluates its values in
  order; the exception runtime prints each number as Julia's `print` does (a
  float's shortest round-tripping digits, `1.0e-5`, `NaN`), and the portable
  runtime reports the exception by its status alone. A helper that returns
  `nothing` after its checks is called as a statement, also where its result
  is bound or in a conditional's arm, and its result is that `nothing`.

A global numerical value a helper reads stays a refusal: numerical values
remain runtime HAVE inputs. The exception, from 0.2.96, is a module's `const`
integer or Boolean, such as an enumeration's code (`const NORTH = 1`), which
Julia does not let change and which is written as its value. A floating-point
`const` stays an input.

## JAX

In `jax_source` device code, `maximum(f, x)`, `minimum(f, x)` and
`prod(f, x)` of an array reduce `f.(x)`, as `sum(f, x)` does. `all(p, x)` and
`any(p, x)` test every entry for a predicate that is total and pure over
numbers, `iszero`, `isfinite`, `isnan`, `isinf`, `signbit` or `!` of one;
another predicate is refused because Julia stops at the first entry that
decides the value. `signbit` and `isequal` of numbers translate
(`isequal(0.0, -0.0)` is false, `isequal(NaN, NaN)` true), as do `eps(x)` of
a float, `copysign(x, y)` of a signed integer `x` (a float `x` keeps its
lowered translation) and `for j in a, i in b`, Julia's loop nest. XLA flushes
subnormal floats to zero, so `eps` and the bits of a subnormal value can
differ from Julia's there. `A .= x` and `A .op= x` of a local array of static
shape, or of a fresh one (`Matrix{Float64}(undef, 2, 3) .= 0.5`), rebind `A`
functionally, as `A[i] = v` does, with entries converted to its element type
and a vector stored into a matrix as a column; `===` decides while tracing,
on static values only. A data-dependent length (`repeat(1:n, 2)`, `collect(1:n)`,
`Matrix{Float64}(undef, n, 2)`) keeps its stated refusal.

### Reads outside an array in JAX

From 0.2.95, `jax_source` translates the superposition cell
[above](#Reads-outside-an-array) too, with the same forms of `get` and
`checkbounds`. A ragged row counts its own length, not its padding. Where the
entry is a number, the module gathers one entry per cell and selects it or
`default`; an index outside adds nothing to the array's gradient. Where the
entry is a row or a record, and for `get(f, A, i)`, the read is a conditional.
Prefer `get` to `checkbounds(Bool, A, i) ? A[i] : default` in a plate cell:
`jax.vmap` copies the whole array for every cell of a conditional that reads
it.

`reduce(vcat, cells; init)` puts the vector `init` before the cells' entries
and gives `init` when there are no cells, where `reduce(vcat, cells)` raises
Julia's error.
