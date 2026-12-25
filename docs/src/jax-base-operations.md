# Base operations in JAX helpers

Base operations that an `@traceable` helper writes in plain Julia, as
`jax_source` translates them into device code. This page continues
[Base operations in helpers](base-operations.md) and
[JAX translations](jax-translations.md).

## Reductions, tests and stores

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
and a vector stored into a matrix as a column. From 0.2.261 the same forms
write indexed entries, such as `A[:, j] .+= x`, and a dotted store in a loop, a
branch or a helper reaches the array after it: before, `jax_source` lost it
there without an error. A store into an expression that may share the memory
of an array, such as `view(A, :, j) .= x`, is refused: write `A[:, j] .= x`. From
0.2.262 a store through a second name, `v = view(A, :, j); v .= x` or
`b = A; b .+= 1`, reaches `A`, and one into `A` reaches `v`. Where the names may
share an array but need not (`b = flag ? A : C`), or no store spells the entry (a
list that holds one array twice, `rows = [A, A]`), a later read of the other name is
refused. So is one of an array that a local function (`f = w -> …`) wrote into. From
0.2.316 the same holds for one array given to a `@traceable` function for two of its
arguments (`f!(A, A)`, `v = view(A, :, 1); f!(v, A)`, or `f!(A)` of `f!(A; B = A)`), for the
array that a local function returns (`b = f(A); b .+= 1`), and for loops over
`zip(A, B)` and `pairs(A)` whose bodies write into `A`. A local function that is
given one array under two names and writes into it is refused: define it with
`@traceable`. A function counts as local however the call names it: `g = f`,
`o.f` of a record, `g = make(2.0)` where `make` returns a function, or one that
another function is given. What it does decides, so one that only reads its
arguments translates. So does one that writes into an array which nothing reads
afterwards: a buffer that the function calling it made, or the column `k` of `A`
in each pass of `for k in 1:n`, or of a `while` loop that only ever steps `k` up, or only
down (`k += 1`). A helper that gives such a function the entries of a
list in turn needs a list whose entries are arrays of their own, such as
`[copy(a), 2 .* a]` and not `[a, vec(a)]`. A `@traceable` function that a call names in
such a way hands back what it wrote. As in Julia, a function is given the array itself,
which a later argument may write into: `f(A, g!(A))`. A store through a view at an index
vector, `v = view(A, ix); v .+= 1`, needs an index without repeats: in Julia the two
places of a position that `ix` names twice are one entry, and the translated view has two.
From 0.2.320 the module checks an index that is an input, or that the kernel computes,
when it runs, and raises where a position comes twice. Before, it gave other values than
Julia, without an error. A view that is only read is not checked. From 0.2.320 a
wrapper such as `Diagonal(A)` is a second name of `A` too, which no statement can give a
store: read it before the store into `A`, or wrap `copy(A)`. A function that calls itself is
refused, as its translation has no end; write a loop.
`===` decides while tracing, on static values only. A data-dependent length (`repeat(1:n, 2)`, `collect(1:n)`,
`Matrix{Float64}(undef, n, 2)`) keeps its stated refusal.

## Local functions and variables that change

A local function reads the variables around it when it is called (RK 0.2.292): in
`f = y -> y * c; c = 2.0; f(3.0)` it reads the new `c`. Where `c` may have changed since `f`
was made, the module has the body of `f` at the place of the call. `JAXEmissionError` names
the variable where that is not possible: another `c` hides the one `f` reads, the call that
receives `f` writes the array it reads, or `f` is part of another value, as in
`Base.Fix2(f, 2.0)`. Make the function where it is used instead.

From RK 0.2.332 a local function may have a name of its own, `g(a, p) = a * p` or
`function g(a, p) … end`, with default arguments and keywords:

```julia
@traceable function shifted(x)
    g(a, p = 2a; q = p + 1) = a * p + q
    g(x[1]) + g(x[2], 3.0) + g(x[2]; q = 1.0)
end
```

As in Julia, a default is computed at the call, from the arguments before it and the
variables around the definition. `JAXEmissionError` names the signature of a function
that calls itself, whose name has a second definition or another value, or that is called
with `g(args...)`. It also names one with defaults or keywords that is used other than in
a call after its definition, as in `map(g, x)`. Write `map(a -> g(a), x)` there.

## Reads outside an array in JAX

From 0.2.95, `jax_source` translates the superposition cell of
[Reads outside an array](base-operations.md#Reads-outside-an-array) too,
with the same forms of `get` and `checkbounds`. A ragged row counts its own
length, not its padding. Where the
entry is a number, the module gathers one entry per cell and selects it or
`default`; an index outside adds nothing to the array's gradient. Where the
entry is a row or a record, and for `get(f, A, i)`, the read is a conditional.
Prefer `get` to `checkbounds(Bool, A, i) ? A[i] : default` in a plate cell:
`jax.vmap` copies the whole array for every cell of a conditional that reads
it.

`reduce(vcat, cells; init)` puts the vector `init` before the cells' entries
and gives `init` when there are no cells, where `reduce(vcat, cells)` raises
Julia's error.

## Leading and trailing entries in JAX

From 0.2.108, `jax_source` translates `first(v, n)` and `last(v, n)` of a
vector, Base's first and last `min(n, length(v))` entries, and Julia's
`ArgumentError` for a negative `n`. `n` comes from the shapes (`length(x)`),
from an integer of the bound data, or from arithmetic on them, and the module
writes no data length. A ragged row in a plate cell counts its own length.
Base's definitions call `range` with keywords, which translates over
integers: `range(start; length)`, `range(; stop, length)`, `range(; length)`,
`range(start; stop)` and the forms with a `step` give the range
`start:stop` or `start:step:stop` that Julia builds. A start, a stop and a
length together build a floating-point range, which is refused, as are
non-integer ends.

## Truth values in arithmetic

A sum of `Bool` or of small integers such as `Int8` is an integer, as in Julia,
and so is `dot` or a matrix product of two `Bool` arrays.

`false * x` is zero also where `x` is infinite or NaN (RK 0.2.291), so
`sum((y .== 0) .* log.(p))` leaves out the entries where `p` is zero. Their
gradient is zero too, as Enzyme computes it in Julia. That holds for an
expression written in the product. With `lp = log.(p)` as a statement of its own
the gradient at a masked zero is NaN in both.

## Shared arrays in `prepare_data`

Arrays are shared and copied as in Julia (RK 0.2.291). `tmp = B[:, 1]` is a copy,
so two columns can be swapped through it, and a store through `b = B` or
`v = view(B, :, j)` reaches `B`. NumPy copies where Julia shares for `vec(B)` of a
matrix and for a view by an index vector. A statement that stores through one of
those names and then reads the other runs in the JAX functions instead.

## Order statistics

`sort(x)` and `sortperm(x)` of a vector of numbers translate in the JAX
functions (RK 0.2.261), with `rev` and `by`, and so do
`searchsortedfirst(v, a)` and `searchsortedlast(v, a)`. The order is Julia's:
`-0.0` before `0.0`, NaN last, equal entries in their order. With `s = sort(x)`,
`(searchsortedfirst.(Ref(s), x) .+ searchsortedlast.(Ref(s), x)) ./ 2` are the
average ranks.

With Statistics loaded, `median(x)` and `quantile(x, p; alpha, beta)` of a
vector or a matrix translate too, where `p` is a number or a vector of them.
They throw where Statistics' own do (no entries, a NaN entry for `quantile`, a
probability outside `[0, 1]`), as [runtime checks](jax-runtime-checks.md).
JAX differentiates all of them: the gradient goes to the entries that the
result reads. A row stored with padding and an order over `dims` have no
translation.
