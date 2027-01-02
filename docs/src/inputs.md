# Inputs stay as they are

With the [author's responsibilities](#Responsibilities-of-the-author) met, a
prepared native kernel leaves its input arrays unchanged, including bound data.
`@kernel` refuses a statement that
[spells out such a write](index.md#A-statement-writes-only-into-its-own-arrays).
It does not see a write inside a function that the statement calls: in a
`@traceable` helper, also through the helpers and kernels this calls, or into a
later argument of a function whose name ends in `!`. When the kernel is prepared,
such a call gets a copy of that argument. So does one in the default of a kernel's
argument, `k(x, s = raise_first(x, 1.0))`, and one in a `Recipe` built by hand.
The caller's array and every other statement keep the value, so the order of
the statements does not change a result.

```@example inputs
using ReactiveKernels
@traceable function raise_first(x, by)
    x[1] = x[1] + by
    sum(x)
end
@kernel raised(x::Vector{Float64}) = begin
    after::Float64 = raise_first(x, 100.0)
    before::Float64 = sum(x)
    return before, after
end
values = [3.0, 1.0, 2.0]
totals = prepare(raised)(values)
@assert totals == (6.0, 106.0) && values == [3.0, 1.0, 2.0]
(; totals, values)
```

This holds for `prepare`, `prepare_nonallocating`, `prepare_batched`, reactive
state, derivative rules, an endpoint called on an object's value
(`law.cdf(x)`), procedures (also on a device) and the modules of `js_source`.
`cpp_source` copies an array that another statement computes, and any array in a
plate. It refuses such a call on an input elsewhere. `jax_source` refuses a call
where it cannot give this result.

Only a kernel with such a call pays for the copy, and `prepare_nonallocating`
keeps its storage between calls. It cannot keep that of an array of arrays, or of
one whose length the call changes. An array that a statement makes for this one
call is not copied again. In a plate or scan, each cell gets the array as it was.

This includes a `plate` in a branch, loop or local function. For example, when
three cells call `raise_first(values, v)` for `v` in `[1, 10, 100]`, the sums are
`[7, 16, 106]`. Each cell starts with the same three values.

## Arrays returned to the caller

If a kernel returns an input or a view of one, the result can still share your
array. This includes [bound inputs](bound-data.md), which stay fixed for the
life of the binding.

An ordinary native `prepare` call gives you separate storage for an array the
kernel computed from bound inputs and kept. For example, if it computed
`A = exp.(S)` once and returns both `A` and a column view, writing to the
column changes the returned matrix. The next call still sees the original
values. Returning the view alone can also copy the whole matrix to preserve
its parent and indices. A call returning only `A * q` can read the stored
matrix in place.

If a function that the kernel calls on bound inputs returns both a matrix and
a view of it, the two come back as separate arrays. Writing to one does not
change the other.

The same protection applies to arrays in lists, tuples, immutable records
and `Ref` cells. In a list with an abstract element type, such as `Any[A, A]`,
each entry can come back as an array of its own, and a `Ref` cell returned twice
as two cells. Other mutable objects, such as
a user-defined mutable struct, pass through as they are and can still expose
their fields.

ReactiveKernels takes it that Julia's functions make new arrays where they do so
for arrays of numbers, as in `A * q` or `2 .* A`. If a type of yours has a method
for such a call that returns an argument itself, copy the result before you write
to it.

With [`prepare_nonallocating`](nonallocating.md), the result is borrowed.
Copy an array before writing to it or passing it back as an input.

## Responsibilities of the author

- A function without `@traceable` and without `!` in its name must not write into
  its arguments: ReactiveKernels does not look into it. The same goes for a C
  function, and for a function that arrives in an input whose type does not name
  it, such as an entry of a `Vector{Function}`.
- If ReactiveKernels cannot inspect a helper, you are also responsible for
  writes through its result. A helper can **return** an input or a view of
  it without writing anything. For `g(x) = x`, the check can miss that
  `b = g(x); b[1] = v` writes into `x`.
  Even `copy` of a broadcast with no dimensions returns the scalar result,
  which can itself be the input array. With `w = Base.broadcasted(identity, Ref(x))`,
  `b = copy(w)` gives `b === x`, so `b[1] = 7` changes `x`.
- A direct call such as `float(x)` can return `x` or make a separate array.
  The check uses the declared type of `x` where that settles the question.
  With an untyped input or an intervening operation, check which array the
  result shares before writing into it.
- For ordinary arrays the check relies on Julia's `copy` and `similar` giving
  the new array its own storage. This holds whether you name that array or
  put it in a tuple. The check does not detect a replacement method such as
  `Base.copy(a::Array{Float64,4}) = a`. Such a method also changes the
  behaviour of other Julia code.
- A mutable object that is no array, such as a random number generator, is
  passed as it is, and a call can change its state.
- A kernel reads its helpers when it is prepared. If you redefine one so that it
  writes into its argument, prepare the kernel again. For the default of an
  argument, it reads them when it is defined.

To fill an array of your own, use [`prepare_into`](@ref).
