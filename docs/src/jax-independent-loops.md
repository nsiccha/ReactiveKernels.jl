# Loops with independent steps in JAX

Companion to [JAX array operations and loops](jax-array-loops.md).

A `for` loop that only fills its own entries of new arrays becomes one
`jax.vmap` over its steps, so a GPU computes them in parallel. Since 0.2.252
this holds for a loop over an array's length as well as for a padded row's:

```@example independent_loops
using ReactiveKernels, ReactiveKernelsJAX

@traceable function noisy(seed, x)
    m, n = size(x)
    out = zeros(m, n)
    kept = fill(false, m, n)
    for j in 1:n
        key = random_fold(seed, j)
        for i in 1:m
            out[i, j] = x[i, j] + random_normal(key, i - 1)
            kept[i, j] = random_bool(key, m + i)
        end
    end
    sum(out .* kept)
end

@kernel noisy_total(seed::Int64, x::Matrix{Float64}) = begin
    total = noisy(seed, x)
end

text = string(jax_source(noisy_total; have = (:seed, :x), want = :total))
@assert !occursin("fori_loop", text)
count(" = _rk_mapped_rows(", text) # the mapped loops
```

Here both loops are mapped, the inner ones within a step of the outer one. The
emitted module is the same for every length.

The emitter maps a loop when it can prove all of the following:

- The loop runs over `1:n`, `eachindex(x)` or `enumerate(x)`, to the last entry
  of the axis it writes. The array's allocation must show that length: `n`,
  `length(x)` or `size(out, 2)`, for example. Since 0.2.302 the loop may start
  later, as `2:n` does. The entries before it stay as they are.
- Every array it writes is a new vector or matrix of numbers or `Bool`, from
  `zeros`, `ones`, `fill`, `similar`, `copy` or `Array{T}(undef, ...)`. Nothing
  has read or shared the array before the loop.
- Each read and write has the loop variable in the same position of that array,
  such as `out[i]`, `out[i, 2]` or `out[k, i]`. A step may also update its own
  entries, as `out[i] += x` and `out[:, i] .= x` do (since 0.2.302). Several
  writes and writes under an `if` are fine. Entries that no step writes keep
  their initial values.
- The loop carries no other variable from one step to the next, and has no
  `break` or `return`.

Any other loop keeps its order, one step after another. That includes a
running total, a recurrence such as `out[i] = out[i - 1] + x[i]`, and an array
that a caller passes in. A write through an index vector has rules of its own.

A loop that only adds to one entry in each step, `out[group[i]] += x[i]`, may add
to an entry more than once. From ReactiveKernelsJAX 0.1.54 a GPU adds all terms
in one operation, so the last digits of a sum can differ there. A CPU adds them
in order, which is as fast there or faster.

A loop that only replaces one entry in each step, `out[index[i]] = x[i]`, may
write an entry more than once, and the last step counts. From ReactiveKernelsJAX
0.1.75 a GPU stores all entries in one operation with the same result, and the
same gradient: an overwritten `x[i]` has slope zero. This also holds for an entry
of one column or row, `out[index[i], j] = x[i]`, and for whole rows and columns,
`out[index[i], :] = x[i, :]`. What a step stores or adds may be an entry, a sum,
a difference or a product of entries. With any other function, such as
`out[index[i]] = exp(x[i])`, the loop keeps its order. Compute `y = exp.(x)`
before the loop and store `y[i]`.

Such a loop still need not carry an array it stores (since 0.2.317). For each
array that meets the first three points, it carries only the entries that a
step reads. A step may read a fixed number of steps back: `out[i - 1]`, or
`out[i - 2, k]` in a loop that starts at 3 or later. The loop may carry other
variables, as in `s = a * s + x[i]; out[i] = s`. An array that does not meet
them is carried whole, and then the time of the gradient grows with the square
of its length.

A step may fail a runtime check, such as `sqrt` of a negative number. The
module still reports the failure that the loop would meet first. If the steps
have several different checks of values, and one of them is inside a branch or
a helper function, a loop over an array's length keeps its order. One example
is a loop that calls `random_gamma`. Use `random_gammas` there. A loop over a
padded row is mapped even so, because its plate checks all cells together.

On a CPU, the steps of a mapped loop over an array's length run one after
another if a step contains a mapped loop or a loop whose number of steps
depends on data, such as a `while` loop or an ODE solve. The inner loops stay
mapped. The module decides this from `jax.default_backend()` when JAX traces
it. Side by side, such a `while` loop would repeat for every step until the
last one has finished, which took up to 11 times as long on one core. On a GPU
these loops are mapped too, and all measured cases ran at least 10 times
faster than in order.

Inside a plate over ragged vectors, padding repeats the last valid step
without writing, and an empty row takes no steps.
