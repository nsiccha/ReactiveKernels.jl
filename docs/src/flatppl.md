# FlatPPL source

`ReactiveKernels.flatppl_source` translates one deterministic result into
functions for a core FlatPPL program. It accepts a kernel specification
with optional `have` and `want` selections, or an existing `Plan`. The host
program supplies the distributions, observations and queries.

## Emit an indexed predictor

Here three rows refer to two group effects. The first and last rows use
the same effect. Supply a named tuple or dictionary of example inputs
keyed by their Julia names.

```@example flatppl
using ReactiveKernels
@kernel lookup(x, group) = y = x[group]
inputs = (x=[0.1, 0.2], group=[2, 1, 2])
src = ReactiveKernels.flatppl_source(lookup, inputs; name=:predict)
@assert src.dims == (3,)
print(src)
```

Insert `src.text` once in the FlatPPL program. Reserve `predict` and the
`predict_` prefix for this translation. To call the function, supply the
corresponding FlatPPL expressions as trusted strings. RK uses `src.inputs`
to put the arguments in plan order.

```@example flatppl
call = src((group="bound.group", x="point.x"))
@assert call == "predict(point.x, bound.group)"
println(call)
```

## Rebind the inputs

Supply `Float64` or `Int` scalars and nonempty vectors of those types.
Pass the actual index data so the emitter can check one-based bounds.
For real-valued draws it needs their types and shapes. Emit again on
each new binding. Changing the number of rows leaves this function
definition unchanged.

```@example flatppl
other = (x=[0.2, 0.4, 0.6], group=[1, 2, 3, 1, 2])
again = ReactiveKernels.flatppl_source(plan(lookup), other; name=:predict)
@assert again.text == src.text
again.dims
```

RK reads ordinary named scalar helpers from their Julia methods.
Helpers built with `compile_helper` can also capture real values. For each
`field => value` in `src.constants`, add a real field of that name and
value to the program's `bound` data record. Use the constants returned
for the current binding.

The emitter also supports scalar arithmetic, broadcasts, elementwise
plates and single-sequence scalar scans whose output equals the next
state. A step can gather the previous input with `x[t - 1]` if the
iteration starts at two. A plate can call a helper on indexed values.
It rejects lazy branches, recursive helpers and empty scans.
