# Inputs stay as they are

A prepared native kernel does not write into the arrays it is given, bound data
included. `@kernel` refuses a statement that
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

An array returned by `prepare_nonallocating` may belong to the kernel itself.
Copy such a result before passing it back as an input. The next call can reuse
that storage.

Three things remain with the author:

- A function without `@traceable` and without `!` in its name must not write into
  its arguments: ReactiveKernels does not look into it. The same goes for a C
  function, and for a function that arrives in an input whose type does not name
  it, such as an entry of a `Vector{Function}`.
- A mutable object that is no array, such as a random number generator, is
  passed as it is, and a call can change its state.
- A kernel reads its helpers when it is prepared. If you redefine one so that it
  writes into its argument, prepare the kernel again. For the default of an
  argument, it reads them when it is defined.

To fill an array of your own, use [`prepare_into`](@ref).
