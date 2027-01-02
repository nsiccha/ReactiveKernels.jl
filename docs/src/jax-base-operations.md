# Base operations in JAX helpers

Base operations that an `@traceable` helper writes in plain Julia, as
`jax_source` translates them into device code. This page continues
[Base operations in helpers](base-operations.md) and
[JAX translations](jax-translations.md).

## Reductions, tests and stores

In `jax_source` device code, `maximum(f, x)`, `minimum(f, x)` and
`prod(f, x)` of an array reduce `f.(x)`, as `sum(f, x)` does. Over no entries
all four raise Julia's errors; `init` avoids them. `all(p, x)` and
`any(p, x)` test every entry for a predicate that is total and pure over
numbers, `iszero`, `isfinite`, `isnan`, `isinf`, `signbit` or `!` of one;
another predicate is refused because Julia stops at the first entry that
decides the value. `signbit` and `isequal` of numbers translate
(`isequal(0.0, -0.0)` is false, `isequal(NaN, NaN)` true), as do `eps(x)` of
a float, `copysign(x, y)` of a signed integer `x` (a float `x` keeps its
lowered translation) and `for j in a, i in b`, Julia's loop nest. XLA can
flush [subnormals](jax.md#Subnormal-numbers-on-CPU) to zero, changing `eps`
or the bits of a result. `A .= x` and `A .op= x` of a local array of static
shape, or of a fresh one (`Matrix{Float64}(undef, 2, 3) .= 0.5`), rebind `A`
functionally, as `A[i] = v` does, with entries converted to its element type
and a vector stored into a matrix as a column. From 0.2.261 the same forms
write indexed entries such as `A[:, j] .+= x`. Dotted stores in loops, branches and
helpers now reach the array. Replace `view(A, :, j) .= x`, which is refused, with
`A[:, j] .= x`.

From 0.2.262 a store through a second name (`v = view(A, :, j); v .= x` or
`b = A; b .+= 1`) reaches `A`, and one into `A` reaches `v`. A later read of the other
name can fail to export for uncertain sharing (`b = flag ? A : C`), duplicate entries
(`rows = [A, A]`) or writes by a local function (`f = w -> …`).
From ReactiveKernelsJAX 0.1.4 `v = fill!(out, x)` names `out` too.

From ReactiveKernelsJAX 0.1.76 the exporter follows arrays through plain Julia functions.
After `b = same(a); raise!(a, c)`, where `same(a) = a` and `raise!` writes into `a`,
`b` sees the new entries or export fails. **Regenerate affected modules.** Older exports
could silently give wrong values and gradients. If the exporter cannot read a method
(as can happen with `@generated`), it assumes the method may write into or return any
argument. This can prevent export even when the method makes a copy.
Two cases can still give stale values. One is a helper returning a callback's
result through a local name (`g(f, a) = begin y = f(a); y end`). The other is
`b = apply(copy, [a, x])[1]` with `@traceable apply(f, l) = f(l)`. Julia copies
the list, so `b` still shares the entries of `a`. The export can miss later writes to `a`.

After `rows[1] = y`, earlier bindings (`a = rows[1]` or `(a, b) = rows`) keep the old
array even if a helper replaced it (0.2.350). From 0.2.316 stores also reach both names
when a `@traceable` function receives one array twice (`f!(A, A)`, `v = view(A, :, 1); f!(v, A)`
or `f!(A)` for `f!(A; B = A)`), a local function returns it (`b = f(A); b .+= 1`),
or a loop over `zip(A, B)` or `pairs(A)` writes into `A`.

If a local function receives one array twice and writes into it, define it with
`@traceable`. This includes aliases (`g = f`), fields (`o.f`), returned functions
(`g = make(2.0)`) and callbacks. Read-only calls translate, as do writes without
later reads, for example to a caller's temporary buffer or column `k` in
`for k in 1:n` or a `while` loop with strictly increasing or decreasing `k`.
When a helper passes successive list entries to such a function for writing,
the exporter needs independent arrays such as
`[copy(a), 2 .* a]`. In `[a, vec(a)]` the entries share memory.
A `@traceable` function called indirectly still hands back its writes.
In `f(A, g!(A))`, `f` sees the changes to `A` made by `g!`.

For `v = view(A, ix); v .+= 1`, repeated indices would share one entry in Julia
and occupy separate entries in JAX. From 0.2.326 the module checks input and computed
indices at runtime and raises on repeats when writing through the view. Earlier
versions silently gave wrong values. From 0.2.326 wrappers like `Diagonal(A)`
also share `A`. Read the wrapper before writing to `A`, or wrap `copy(A)`.
Recursive calls cannot be translated. Write a loop.
`===` decides while tracing, on static values only. A data-dependent length (`repeat(1:n, 2)`, `collect(1:n)`,
`Matrix{Float64}(undef, n, 2)`) keeps its stated refusal.

## Local functions and variables that change

See [local functions in JAX](jax-local-functions.md).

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

Arrays are shared and copied as in Julia (RK 0.2.379). `tmp = B[:, 1]` is a copy,
and a store through `b = B` or `v = view(B, :, j)` reaches `B`. NumPy copies where
Julia shares for `vec(B)` of a matrix, a view by an index vector and `r` in
`rows = [r, s]`. A statement that stores through one name, as `rows[1][1] = 0.0`,
and then reads the other runs in the JAX functions, or is refused.

A helper may give its argument another array on some paths and then write into it,
`if c; v = copy(v); end; v[1] = 9.0` (RK 0.2.357): the caller's array gets the store
where the argument still is that array. If the new array may be the caller's own in Julia
and a copy in NumPy, as after `v = c ? copy(v) : v`, a store through `v` raises
`JAXEmissionError`. Write `if c; v = copy(v); end` instead.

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
