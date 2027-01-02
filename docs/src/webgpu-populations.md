# WebGPU: populations, lists and records

[WebGPU shaders](webgpu.md) shows how a page runs a kernel for many items at once. An item can also be large: a whole population, subjects with different numbers of observations, or a table of records.

## A population in one item

An item can simulate a whole population: draw the random effects, compute each subject's curve and give percentiles across the subjects. With one item per posterior draw, a page gets the uncertainty of those percentiles:

```@example webgpu
using ReactiveKernels, ReactiveKernelsWGSL, Statistics

absorbed(dose, ka, ke, v, t) = dose * ka / v * t * exp(-min(ka, ke) * t) * phi(abs(ka - ke) * t)
phi(x) = x == 0 ? one(x) : -expm1(-x) / x

@kernel population(key::Int, typical::Vector{Float64}, L::Matrix{Float64},
                   dose::Float64, times::Vector{Float64}, n::Int) = begin
    effects = L * reshape(random_normals(key, 0, 3n), 3, n)
    cl = exp.(typical[1] .+ effects[1, :])
    v = exp.(typical[2] .+ effects[2, :])
    ka = exp.(typical[3] .+ effects[3, :])
    bands = stack(quantile([absorbed(dose, ka[i], cl[i] / v[i], v[i], t) for i in 1:n],
                           (0.05, 0.5, 0.95)) for t in times)
end

L = [0.3 0.0 0.0; 0.05 0.2 0.0; 0.1 0.0 0.4]
times = collect(0.0:0.5:24.0)
source = wgsl_source(population, 1, log.([5.0, 30.0, 1.1]), L, 100.0, times, 100;
                     want = :bands, shared = (:dose, :times, :n))
source isa WGSLSource
```

`bands` has a row for each percentile and a column for each time. Taking one time after the other keeps the memory of an item small: it holds one number per subject, not all curves.

For 1,000 draws of 100 subjects at 481 times, this took 160 ms on an NVIDIA RTX 5060 Ti, from the inputs in JavaScript to the results in JavaScript. The same kernel as WebAssembly took 490 ms with four workers. The largest relative difference between the two was 1.2e-5.

A graphics card runs thousands of items at once, so more and smaller items are faster. Two shaders one after the other took 25 ms for the same numbers: the first gives the rates of each draw's subjects, and the second takes them as a shared matrix, with one item per draw and time. [Numbers that the first shader leaves on the device](webgpu-chained.md) need no way through JavaScript.

[Random draws](random.md) are those of Julia for the same key, rounded to 32 bits: `random_uniform`, `random_normal`, `random_gamma`, `random_index`, `random_bool` and the functions that draw several. A key that a page gives has 32 bits: beyond 2,147,483,647 it wraps around, and the draws are others than in Julia. A key that `random_fold` gives has 64 bits. It can be the key of a draw or of another `random_fold`, be chosen by a branch, or be kept by a loop, but it cannot be a result or an entry of an array.

## Lists of different lengths

An input can be a list of vectors, `Vector{Vector{Int}}` or `Vector{Vector{Float64}}`, and the vectors may have different lengths, also none at all. A kernel can make such a list too, and join it:

```@example webgpu
@kernel by_subject(x::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
    parts::Vector{Vector{Float64}} = [x[r] ./ sum(x[r]) for r in rows]
    joined::Vector{Float64} = reduce(vcat, parts)
end

wgsl_source(by_subject, [0.3, 0.1, 0.2, 0.4], [[1, 2, 4], [3]];
            want = (:total, :joined), shared = (:rows,)) isa WGSLSource
```

The page gives a list as an array of arrays: `rows: [[1, 2, 4], [3]]` among the `inputs`, and `sizes: { total: [2], joined: [4] }`. With `shared`, all items read the one list.

Without it, `rows` has one list for each item, `[[[1, 2, 4], [3]], [[2], [4, 3, 1]]]` for two items, and their lengths may differ. Positions count from 1, as in the kernel.

An input can group these lists again. For `rows::Vector{Vector{Vector{Int}}}` shared by all items, give `rows: [[[1, 2], [3]], [[4]]]`. Then `rows[1]` in Julia has two vectors and `rows[2]` has one. Each level can have empty lists. Without `shared`, give one such array per item.

For `blocks::Vector{UnitRange{Int}}`, give the first and last positions of each range. The shared input `[1:2, 3:6]` is `blocks: { start: [1, 3], stop: [2, 6] }`. An empty range such as `4:3` has start 4 and stop 3. Without `shared`, concatenate each field across items in item order. If a change of endpoints changes the length of a result such as `y = x[blocks[k]]`, give the new length in `sizes`.

- **`sizes`:** give the sizes of the results when the lengths are not those of the example. All items have results of one size, and an item whose result has another size fails.
- **`storage`:** longer lists than in the example can need more memory, and then `failures` is -1. Make the example as long as the longest list, or give `run` the numbers that one item may hold at a time: `storage: { Float64: 200, Int64: 50 }`.
- **A list as a result** is refused, because the shader needs the size of a result before it runs. Return the list joined, `reduce(vcat, parts)`. This copies nothing within the item: the vectors stand one after the other already.

A `plate` with a vector per cell gives such a list too. Each cell can take several steps, and what they need in memory is free again for the next cell:

```@example webgpu
@kernel by_plate(x::Vector{Float64}, rows::Vector{Vector{Int}}, rates::Vector{Float64}) = begin
    parts::Vector{Vector{Float64}} = plate(rows, rates) do r, rate
        seen = x[r]
        decayed = seen .* exp(-rate)
        decayed ./ (1 + sum(decayed))
    end
    joined::Vector{Float64} = reduce(vcat, parts)
end

wgsl_source(by_plate, [0.3, 0.1, 0.2, 0.4], [[1, 2, 4], [3]], [0.1, 0.2];
            want = :joined, shared = (:rows,)) isa WGSLSource
```

A list that a kernel makes must have a vector of numbers in each cell. Only inputs can nest lists.

Both examples make a new vector for each entry. An entry can also be a vector from before, as in `[rate > 0 ? exp(-rate) .* x : x for rate in rates]`: the list gets a copy. So in Julia a write to `x` after that also changes the list, and in the shader it does not. Code that writes through a list of views, as `blocks[1] .= 0` after `blocks = [view(x, r) for r in rows]`, is refused. That check knows a list of views only by an entry that ends in `view(…)` or `@view …`: with `blocks = @views [x[r] for r in rows]` the write is lost without an error.

## Plates, scans and records

A `plate`, a `scan` and a comprehension can fill an array with numbers, tuples or records:

```@example webgpu
@kernel by_dose(rate::Float64, times::Vector{Float64}, doses::Vector{Float64}) = begin
    given = plate(eachindex(times)) do k
        dose = (at = times[k], amount = doses[k], large = doses[k] > 50.0)
    end
    left = plate(times) do t
        amount::Float64 = sum(g.at <= t ? g.amount * exp(-rate * (t - g.at)) : 0.0 for g in given)
    end
end

wgsl_source(by_dose, 0.1, [0.0, 12.0, 24.0], [100.0, 50.0, 50.0];
            want = (:given, :left), shared = (:times, :doses)) isa WGSLSource
```

A plate can stand in a plate, and one plate can read what another has made. The fields of a record may have different types, and a field can be a record itself.

## Functions of your own

Suppose `twice(x::Vector{Float64}) = 2 .* x` and `adjust(x) = x[1] > 1 ? twice(x) : 3 .* x`. The shader uses the same method of `twice` as Julia. It tests the condition for each item. The example input to `wgsl_source` can take either branch.

An item's storage gives the function an `AbstractVector`. For a positional call such as `twice(x)`, the printer can read the method Julia selected and translate it for that storage. If the method needs a Julia array and the printer cannot translate it, as with a `try` block, `wgsl_source` names the call. A branch where Julia itself throws still gives a failure for that item.

`@traceable` keeps the source of a function, including loops and comprehensions that make arrays. A kernel can call it by name, also for every entry as in `f.(x)` and `map(f, x)`.

```@example webgpu
@traceable function highest_mean(x, n)
    means = [(x[k] + x[k+1]) / 2 for k in 1:n-1]
    maximum(means)
end
@kernel smoothed(x::Vector{Float64}) = begin
    top::Float64 = highest_mean(x, length(x))
end
smoothed_source = wgsl_source(smoothed, [0.3, 0.1, 0.2])
nothing # hide
```

What a call takes goes back when it returns, except for an array that it returns. A loop in the function gives nothing back before that, so a long one stands better in the kernel.

Even with `@traceable`, the printer refuses a function that calls itself, also through a function it is given, as in `f(v -> f(w -> v * w, x), x)`, one with keyword arguments or with defaults for its arguments, an array that grows, as with `push!`, and a comprehension beside a macro other than `@inbounds` and `@simd`. On the processor, `prepare_nonallocating` runs these too, but Julia allocates their arrays. A function that inspects the type of its argument can see the item's storage if the printer leaves the function as written.

A [derivative rule](manual-derivative-rules.md) needs no mark: called for its value, it runs the code of its primal.
