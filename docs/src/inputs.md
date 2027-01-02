# Inputs stay as they are

A kernel is a formula. A call of it leaves its input arrays unchanged, including
bound data, and no statement changes what another one reads. `@kernel` refuses a
statement that
[spells out a write](index.md#A-statement-writes-only-into-its-own-arrays) into
such an array. Preparation then looks into the functions that the statement calls,
and refuses a call that writes into what the kernel was given or into what another
statement computes:

```@example inputs
using ReactiveKernels
@traceable function raise_first(x, by)
    x[1] = x[1] + by
    sum(x)
end
@kernel raised(x::Vector{Float64}) = begin
    after::Float64 = raise_first(x, 100.0)
    return after
end
try
    prepare(raised)
catch err
    print(err.msg)
end
```

A call may write into an array that is made in the same statement. Pass a copy, or
a new array to fill:

```@example inputs
@kernel raised_copy(x::Vector{Float64}) = begin
    after::Float64 = raise_first(copy(x), 100.0)
    before::Float64 = sum(x)
    return before, after
end
values = [3.0, 1.0, 2.0]
totals = prepare(raised_copy)(values)
@assert totals == (6.0, 106.0) && values == [3.0, 1.0, 2.0]
(; totals, values)
```

`mul!(zeros(n), A, q)` and `sort!(copy(x))` are calls of this kind too. In a `plate`
or `scan`, `raise_first(copy(xs), v)` gives every cell a copy of its own.

A call is refused if its code proves the write. It stores into the input itself, into a
view of it or into one of its entries by

- `x[i] = v` or `x .= v` in a `@traceable` function, also in the functions it calls,
- one of Julia's own functions that changes an array, such as `sort!(x)`, or
- a call `f!(x, …)` of any other function, for its first argument.

For the last two, the type of `x` must say that it is an array. A store behind a
condition, `if scale; x ./= 2 end`, counts as well.

Where a call only may write, it gets a copy of the array instead, and the result is that
of the call on its own copy. This holds for a later argument of a function `f!` without
`@traceable`, for a list that holds both the input and new arrays, and where `x` is the
input on one path only, as after `if n > 1; x = copy(x) end`. In a row of a `plate`, where
types are not known, it also holds for `x[i] = v` with an `i` of a loop.

An array that another statement computes may be written into if nothing but this call
reads it, directly or through a view. A random number generator, a `Ref` or a `Dict` in an
input is no array, and a call may change it.

This holds for `prepare`, `prepare_nonallocating`, `prepare_batched`, reactive
state, derivative rules, `js_source` and `cpp_source`. In the step of a `scan` and in
the default of an argument, `k(x, s = raise_first(x, 1.0))`, the call is refused where
the kernel is defined.
`jax_source` refuses a call that it cannot translate.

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
and `Ref` cells. A list such as `Any[A, A]` still has two references to one
array. Lists with abstract element types need a run-time search for shared
arrays. Other mutable objects, such as a user-defined mutable struct, pass
through as they are and can still expose their fields.

With [`prepare_nonallocating`](nonallocating.md), the result is borrowed.
Copy an array before writing to it or passing it back as an input.

## Responsibilities of the author

- A function without `@traceable` and without `!` in its name must not write into
  its arguments: ReactiveKernels does not look into it. The same goes for a C
  function, and for a function that arrives in an input whose type does not name
  it, such as an entry of a `Vector{Function}`.
- Preparation does not look into a constructor, or into a method that you add to one
  of Julia's functions, even if it is marked `@traceable`. Neither may write into an
  array that the kernel was given.
- It does not check writes into an array given by `KernelSpec(...; bindings)`, or writes
  by a function that is an input of the kernel and is called in a branch inside a
  `plate`. Leave these out too.
- It also does not find a `@traceable` function that writes if it is passed with `...`,
  made inside a keyword argument, wrapped in more than four functions, or held in an
  object whose type says only `Function`. Such a function must not write into its
  arguments.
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
- A kernel reads its helpers when it is prepared, and those in the default of an
  argument when it is defined. If you redefine one so that it writes into its
  argument, a kernel prepared before does not notice.

To fill an array of your own, use [`prepare_into`](@ref).
