# Reactive state

A prepared kernel computes everything at each call. A reactive state keeps the values of the last one: `set!` changes an input, and `get!` computes only what that change reaches. Use it when most inputs stay the same from step to step.

## An update in a loop

`set!(state, step.shift, s)` finds the port and its place in the state by name at every call. That can take longer than a small update itself. In a loop, take each handle once with [`statevalue`](@ref) and pass the handles to the function that does the updates:

```@example state
using ReactiveKernels

@kernel step(x::Vector{Float64}, shift::Float64) = begin
    moved = x .+ shift
    total = sum(moved)
    return total
end

state = prepare_reactive(step)([1.0, 2.0, 3.0], 0.0)
shift, total = statevalue(state, step.shift), statevalue(state, step.total)

function last_total(state, shift, total, shifts)
    for s in shifts
        set!(state, shift, s)
        get!(state, total)
    end
    return get!(state, total)
end
last_total(state, shift, total, 0.0:0.5:2.0)
```

A handle belongs to its program. Every state of that program accepts it, and a state of another program refuses it with an error.

With MutatingFunctions loaded, [`prepare_reactive_nonallocating`](@ref) also reuses the arrays of supported operations. The next change can then overwrite an array that `get!` returned, so copy one that you want to keep.
