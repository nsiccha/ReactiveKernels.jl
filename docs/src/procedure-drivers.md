# Cut methods and batches

[Methods as structured forms](procedures.md) introduces the transforms. This page shows two uses: a method that waits for functions of the host program, and a batch in which one call serves all items. The last section prints a method without a kernel.

## A host function in a loop

This descent asks for a slope before its loop and in it. `cut_at` makes a method that returns the arguments of the call and is entered again with its results.

```@example drivers
using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernelsJS, ReactiveKernelsJAX

@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
V, M = Vector{Float64}, Matrix{Float64}
move = KernelCallee(moved)
slope = External(:slope; inputs = (V,), outputs = (Float64, V))
descent = Procedure(:descent; inputs = [:x => V, :rate => Float64, :steps => Int], outputs = (:x, :value),
    body = [
        Call((:value, :g), slope, :x),
        Repeat(:steps, [
            Call(:x, move, (:x, :g, :rate)),
            Call((:value, :g), slope, :x)])])
cut = cut_at(descent, :slope)
downhill(x) = (sum(abs2, x) / 2, -x)
run_cut((given...) -> interpret(cut.procedure, given...), cut, downhill, [1.0, -2.0], 0.5, 3)
```

`run_cut` is a Julia loop: enter the method, make the call it waits for, enter again. `js_driver` prints that loop in JavaScript.

```@example drivers
print(ReactiveKernels.js_driver(cut))
```

It goes behind the module of the method, `js_source(KernelSpec(cut.procedure))`. Pass the function that this module exports as `enter`. `supply` holds one function for each name the method was cut at, `{ slope: f }`. A function takes the arguments of the call and returns its result, or an array of several.

`jax_driver` prints the loop in Python. It goes behind the text of `jax_source(cut.procedure)`. Pass `jax.jit` of that module's function as `enter`.

```@example drivers
print(ReactiveKernels.jax_driver(cut))
```

The loop runs outside of `jax.jit`: only the cut method is compiled, and there is no callback. JAX compiles for arrays of one size, so the first entries run uncompiled until the method has made every array it keeps. Pass one dictionary as `kept` to all runs of the same sizes, and later runs start with the arrays of the run before.

## A model that is called once for all items

A model with its data often has a version of its own for many positions, such as one matrix product in place of many. `at_once` names the call and gives that version.

```@example drivers
@kernel fit(q::Vector{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    rest = y .- X * q
    value = -sum(rest .* rest) / 2
    slope = transpose(X) * rest
end
@kernel fits(Q::Matrix{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    rests = y .- X * Q
    values = vec(sum(rests .* rests; dims = 1)) ./ -2
    slopes = transpose(X) * rests
end
data = (; X = [1.0 0.2; 0.5 -1.0; -0.3 0.8], y = [0.7, -0.2, 0.4])
model = KernelCallee(fit; want = (:value, :slope), bound = data, name = :fit)
models = KernelCallee(fits; want = (:values, :slopes), bound = data, name = :fits)
ascent = Procedure(:ascent; inputs = [:x => V, :rate => Float64, :steps => Int], outputs = (:x, :value),
    body = [
        Call((:value, :g), model, :x),
        Repeat(:steps, [
            Call(:x, move, (:x, :g, :rate)),
            Call((:value, :g), model, :x)])])
ascents = batched(ascent; whole = (:rate, :steps), at_once = (; fit = models))
```

The form has one call of `fits` where the method calls `fit`, and one loop over the items between two of them.

```@example drivers
starts = [0.1 -0.4 1.2; 0.3 0.6 -0.9]
together = interpret(ascents, 3, starts, 0.1, 4)
alone = [interpret(ascent, starts[:, k], 0.1, 4) for k in 1:3]
@assert together.x ≈ reduce(hcat, (a.x for a in alone)) && together.value ≈ [a.value for a in alone]
together
```

A printed JAX function has no bound data. For JAX, make the data inputs of the method and name them in `whole`. Run the function through `jax.experimental.checkify.checkify`. JAX then refuses a loop inside one item whose number of passes differs between items.

A result, or a value that an item keeps from before such a call to after it, needs an array for all items. Where no call returns that array, it is one more input `x_all`, which the caller provides and the method writes into. Each item takes its value out of the array and puts it back whole between two calls. That is cheap for a position or a gradient. A table of all draws would be copied at every step, so leave it out of a method that is batched this way.

The loops and branches around such a call have to be the same for all items, so what they count or test is named in `whole`. Where the items differ, as in a sampler whose trajectories end at different steps, `batched` refuses. Cut the method at the call instead: `launch!` then makes one call for each host function, with a mask of the items that wait for it. [Many runs at once](procedures.md#Many-runs-at-once,-without-allocation) describes `launch!`.

## Printing a method directly

Three printers read a form without going through a kernel. The callees are parameters of what they print.

- `julia_function(procedure)` is an ordinary Julia function.
- `ReactiveKernelsCpp.ProceduresCpp.cpp_function(procedure)` is a C++17 function on the types of the portable runtime. It throws nothing and returns through a status.
- After `using ReactiveKernelsJAX`, `ReactiveKernelsJAX.ProceduresJAX.jax_function(procedure)` is a Python function for `jax.jit` and `jax.vmap`.

```@example drivers
print(Base.remove_linenums!(julia_function(descent)))
```

`jax_source(procedure)` goes one step further for JAX. It writes the function, the kernels it calls and what they need as one Python module. An open call is filled from `externals = (; name = kernel)`, or stays a Python callable that the caller passes. `static` names the integer inputs that set the size of an array.

`error_sites(procedure)` numbers every failure a method can report, in the order of its text. A target that returns a status uses these numbers.
