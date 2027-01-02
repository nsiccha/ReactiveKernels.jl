# Loops and branches over bound data

What preparation computes once where [bound data](bound-data.md) meets a `for`
loop, a branch or a block, and what each call still computes.

## Loops

In a `for` loop over `eachindex(y)`, preparation can compute `log(y[i])`
once for each observation. Each call then reads those numbers from an array.

```@example loops
using ReactiveKernels

@kernel lognormal_loop(y::Vector{Float64}, m::Float64) = begin
    lp::Float64 = begin
        total = 0.0
        for i in eachindex(y)
            total -= (log(y[i]) - m)^2 / 2
        end
        total
    end
end
y = [1.0, 2.0, 4.0]
fixed_loop = prepare(lognormal_loop; bound=(; y), want=:lp)
fixed_loop(0.5) ≈ prepare(lognormal_loop; want=:lp)(y, 0.5)
```

The array costs one number per observation, even for a loop in a branch
that no call takes. If a term throws during preparation, it stays in the
loop so the call reaches it only when the original loop would. A condition
inside the loop that depends on a parameter also keeps the terms it guards
in the loop. The last digits of a sum can change with the order of addition.

## Branches

Outside a plate and the step of a scan, preparation also computes what an arm
of a branch reads from bound data alone, as in
`n >= 0 ? n * log(rate) - loggamma(n + 1.0) : -Inf`. If `n` is bound, it
computes `loggamma(n + 1.0)` once, and only if `n >= 0`. An error in that arm
waits until a call reaches it. If an arm calls a kernel with a computed
argument, as `part(exp(q), n)`, preparation takes out only whole statements of
that kernel that read bound data alone.

If the outermost condition reads bound data alone, preparation asks each
condition on bound data above such a value once, or again if an arm throws,
and a call reads the answers. So a call keeps to the arm chosen at binding,
even if a condition also reads a global `Ref` that changes later. If the
outermost condition throws, the branch stays in the call. Below a further
condition that reads a live value or throws, preparation can compute a value
that no call reads.

If the outermost condition reads a live value, a call asks the conditions of
`c ? a : b`, and the arms of a block keep their work.

## Blocks that stay whole

If a block contains a macro such as `@inbounds`, a generator expression,
a local function or a `try`, ReactiveKernels keeps the whole block in a
Julia closure to preserve its scoping rules. Work inside that block can
repeat even when its inputs are bound. The same holds for a statement such as
`c ? a : b`, unless the only such part is a generator that reads bound data
alone, which preparation takes out. A `sum` over a range counts as a loop.

With `on_error = :ignore`, `c ? a : b` outside a plate stays in the call as
written. Preparation still divides a block.
