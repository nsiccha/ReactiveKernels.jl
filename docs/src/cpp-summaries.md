# C++ summary operations

From 0.2.114, `cpp_source` translates these operations in both runtimes, as
Julia computes them. Helpers that summarize data often use them. This page
continues [Base operations in helpers](base-operations.md).

- `repeat(x; inner = k, outer = m)` of a vector or a unit range, with integer
  counts, either left out, builds a fresh vector; a negative count is Julia's
  `ArgumentError`. So does `map(f, x)` of one vector, matrix or unit range,
  `f` a named or anonymous function: the array of `f` of each entry, as the
  comprehension `[f(v) for v in x]` gives it.
- `fld`, `cld`, `mod` and `mod1` of two integers (0.2.114 and later), with
  Julia's signs: `mod(-1, 3)` is 2 and `mod1(3, 3)` is 3. A zero divisor, and
  `fld` or `cld` of the least integer by -1, are a `DivideError` (status 4,
  or `std::domain_error`); `mod(x, -1)` is 0. Of floats they stay refused.
- `x^n` of an integer `x` and an integer `n` (0.2.140 and later), also as
  `.^`, keeps the type of `x`, and each product wraps in it: `Int32(2)^31` is
  `typemin(Int32)`. A negative `n` is a `DomainError` (status 4, or
  `std::domain_error`) unless `x` or `-x` is one. A negative exponent written
  as a literal gives a float instead, as in Julia: `2^-2` is 0.25, while
  `n = -2; 2^n` is the error. An integer to a float power stays refused.
- `x^y` of two floats has the wider of their types (0.2.143 and later), also
  as `.^`: `2.0f0^0.5` is a `Float64`. A float to an integer power keeps the
  type of `x`. A negative `x` to a fractional `y` is a `DomainError`.
- Statistics' `median(x)` of a vector or matrix of numbers (0.2.114 and later,
  with Statistics loaded): a float of the entries' type, or a `Float64` for
  integers. Any NaN entry gives NaN, the order is Julia's (`-0.0` before
  `0.0`), an even count gives `a / 2 + b / 2` of the two middle entries, and
  no entries is an `ArgumentError` (status 1). The copy is sorted whole.
  `quantile(x, p)` at a number or a vector of numbers (0.2.261 and later) is
  the same source for C++ and JAX; a NaN entry, no entries or a `p` outside
  `[0, 1]` is an `ArgumentError`.
- `maximum(A; dims = d)` and `minimum(A; dims = d)` of a matrix of numbers,
  also of a function of its entries, `maximum(f, A; dims = d)` (0.2.279 and
  later), with `d` written as `1` or `2`. The result is the matrix with one
  row or one column that Julia gives: `vec(minimum(A; dims = 2))` holds the
  lowest entry of each row. A NaN wins, and `-0.0` is below `0.0`. If the
  reduced dimension has no entries, that is an `ArgumentError` (status 1),
  except that `maximum` of `abs` or `abs2` is zero there. With an `init` of
  the values' type, `maximum(A; dims = 2, init = 0.0)`, the reduction starts
  from it, and a row without entries gives `init`. Julia stores the result in
  the type of `init`, so `init = 0` for a matrix of floats, an `InexactError`
  for most of them, is refused.
- `sum`, `prod`, `maximum` and `minimum` with `init`, of an array, a tuple or a
  number and of a function of its entries: `prod(v; init = 1.0)`,
  `maximum(abs, v; init = 0.0)` (`sum` and `prod` of an array need
  ReactiveKernelsCpp 0.1.21). The loop starts from `init` and takes the
  entries in order, as Julia's does, and no entries give `init`. The result
  has the type Julia gives `init` and the entries together, so
  `maximum(k; init = -Inf)` of integers is a `Float64`.
- `getfield(r, :a)`, `getproperty(r, :a)` and `getfield(t, 2)` of a tuple or
  named tuple with the field written in the call (0.2.114 and later), also
  broadcast, `getfield.(rows, :a)`. `Tuple(f(q) for q in t)` over a tuple
  whose length its type gives, such as `fieldnames(T)` or `(x, y)`, is the
  tuple of `f` of each entry, `f` translated once per entry; its entries are
  numbers or records of numbers. `sum(t)` and `prod(t)` of a tuple of numbers
  of one type add or multiply its fields left to right, small integers as
  `Int`; of a tuple of mixed types they raise `CppEmissionError`.
- `rows[idx]` at a vector of integer positions and `rows[mask]` at a Boolean
  vector, where `rows` is a vector of tuples or named tuples of numbers, copy
  each entry whole, also in a plate cell (`rows[groups[o]]`).
- `findfirst(f, x)` of a numerical vector or unit range (0.2.127 and later),
  and of a vector of text or a categorical column (0.2.135 and later), calls
  `f` entry by entry until it is `true`, and gives that entry's position or
  `nothing`. A test against `nothing` (`===`, `!==`, `==`, `isnothing`,
  `isa`) decides at run time, and a conditional's arm that runs only for a
  position reads it as an `Int64`, as Julia's inference narrows it:
  `z === nothing ? 0 : z` is an `Int64`. Elsewhere a `nothing` is decided
  where it is read: indexing a vector with it is Julia's `ArgumentError`
  (status 1), arithmetic, order and conversion are Julia's `MethodError`
  (status 10), and `==` with a number is `false`. Other uses of a position,
  such as `something(z, 0)`, a position of a matrix, a conditional whose arms
  are a position and another integer, a position stored in an `Int64` local
  outside such an arm (after `z === nothing && continue`, for example), and
  `findfirst` of a runtime callable, raise `CppEmissionError`.
- A number is a collection of one entry, itself, as in Julia (0.2.145 and
  later): `length(x)` is 1, `isempty(x)` is `false`, `size(x)` and `axes(x)`
  are `()`, and `x[1]`, `x[end]`, `x[]`, `first(x)`, `last(x)` and `copy(x)`
  are `x`. `sum` and `prod` of it and a loop over it read that entry. An index
  other than 1 is a `BoundsError` (status 3). A cell's
  extent `max(length(lo[i]), length(loc[i]), 1)` is therefore the same source
  whether `lo[i]` is a number or a vector.
- `findall(v)` of a Boolean vector, and `findall(f, x)` of the collections
  `findfirst` takes (0.2.149 and later), give every position where the entry,
  or `f` of it, is `true`, in order, as a fresh vector of `Int64`s, empty where
  there is none. As in Julia, `f` is called once for each entry before any
  position is stored. Of a matrix, with a runtime callable, or where the
  entries or the values of `f` are not Booleans, it raises `CppEmissionError`.

Filtered and nested comprehensions are in
[C++ vectors that grow](cpp-growth.md).
