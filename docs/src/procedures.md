# Methods as structured forms

A kernel is a graph of values. A sampler step or an optimiser iteration also has an order: it loops, branches, stops early and updates arrays. `ReactiveKernels.Procedures` holds such a method as data. A `Procedure` has typed names and a list of steps, and all of its arithmetic is in the kernels it calls. One form serves every target, and a change to a method, such as running it for many chains, is a function from one form to another.

Most users never write a `Procedure`. A front end builds it from a method's text.

## A method made of kernels

This leapfrog trajectory calls two kernels. `KernelCallee` turns a kernel into something a step can call: the inputs come in order, and each requested value is one output.

```@example methods
using ReactiveKernels, ReactiveKernels.Procedures

@kernel spring(q::Vector{Float64}, stiffness::Vector{Float64}) = begin
    force = -stiffness .* q
    energy = -sum(q .* force) / 2
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
@kernel halved(h::Float64) = begin
    half = h / 2
end

V = Vector{Float64}
target = KernelCallee(spring; want = (:energy, :force))
move = KernelCallee(moved)
trajectory = Procedure(:trajectory;
    inputs = [:q => V, :p => V, :stiffness => V, :h => Float64, :steps => Int],
    outputs = (:q, :p, :energy),
    body = [
        Call(:half, KernelCallee(halved), :h),
        Call((:energy, :force), target, (:q, :stiffness)),
        Repeat(:steps, [
            Call(:p, move, (:p, :force, :half)),
            Call(:q, move, (:q, :p, :h)),
            Call((:energy, :force), target, (:q, :stiffness)),
            Call(:p, move, (:p, :force, :half))])])
```

A form is checked when it is built. A name that is read before it is assigned, an argument of the wrong type or a call with the wrong number of outputs is a `ProcedureError` that names the step.

`interpret` runs the steps one by one. It is the reference for every target.

```@example methods
q, p, stiffness = [1.0, 0.0], [0.0, 0.5], [1.0, 4.0]
reference = interpret(trajectory, q, p, stiffness, 0.1, 5)
```

## A method as one kernel

`KernelSpec(procedure)` is the whole method as one kernel. Its inputs are the procedure's inputs, and its one output `result` is a named tuple when there are several results. `prepare`, `jax_source` and `cpp_source` take it like any other kernel.

```@example methods
run = prepare(KernelSpec(trajectory))
@assert run(q, p, stiffness, 0.1, 5) == reference
run(q, p, stiffness, 0.1, 5)
```

## Calls that are supplied later

An `External` is an open call: the form states its types, and whoever runs the method supplies the function or kernel by name.

```@example methods
slope = External(:slope; inputs = (V,), outputs = (Float64, V))
descent = Procedure(:descent; inputs = [:x => V, :rate => Float64, :steps => Int], outputs = (:x, :value),
    body = [
        Call((:value, :g), slope, :x),
        Repeat(:steps, [
            Call(:x, move, (:x, :g, :rate)),
            Call((:value, :g), slope, :x)])])
downhill(x) = (sum(abs2, x) / 2, -x)
interpret(descent, [1.0, -2.0], 0.5, 3; externals = (; slope = downhill))
```

A value that only open calls read may have another type on another target. State the type it has in native Julia, such as `UInt64` for the key of a random number generator. A printed JAX function hands on what it is given, so its caller passes a JAX key.

## A loop that makes its result

What only the passes of a loop assign cannot be read after it, as the count may be zero. `peeled_repeat` has steps for that case:

```@example methods
rounds = Procedure(:rounds; inputs = [:x => V, :g => V, :rate => Float64, :steps => Int], outputs = (:x, :value),
    body = peeled_repeat(:steps; captured = :count, positive = :any,
        body = [                               # every pass
            Call(:x, move, (:x, :g, :rate)),
            Call((:value, :g), slope, :x)],
        empty = [Literal(:value, NaN)]))       # a count of zero
interpret(rounds, [1.0, -2.0], [-1.0, 2.0], 0.5, 3; externals = (; slope = downhill))
```

Its `finish` holds steps for after the last pass. `Repeat(…; at_least_once = true)` is the loop alone and fails for a count of zero.

## Loops that can run together

A loop runs in order. `independent = true` states that no pass reads or replaces a slice that another pass replaces, so a target may run all passes at once. Here each slot of a batch moves the column that `which` names, and a slot that is not `active` is padding.

```@example methods
moving(independent) = Procedure(:moving;
    inputs = [:x => Matrix{Float64}, :step => Matrix{Float64}, :which => Vector{Int},
        :active => Vector{Bool}, :slots => Int, :h => Float64],
    outputs = :x,
    body = [Repeat(:slots, [
        ReadSlice(:go, :active, :k; dimension = 1),
        If(:go, [
            ReadSlice(:i, :which, :k; dimension = 1),
            ReadSlice(:column, :x, :i; dimension = 2),
            ReadSlice(:v, :step, :k; dimension = 2),
            Call(:column, move, (:column, :v, :h)),
            ReplaceSlice(:x, :x, :i, :column; dimension = 2)])]; index = :k, independent)])
batch = ([1.0 2.0 3.0], [1.0 1.0 1.0], [3, 1, 1], [true, true, false], 3, 0.5)
@assert interpret(moving(true), batch...) == interpret(moving(false), batch...)
interpret(moving(true), batch...)
```

In JAX such a loop is one `jax.vmap`, and every array is written once after it, without the slots that are skipped. The other targets run the passes in order.

`ReplaceSlice(…; add = true)` adds to a slice, as in `total[bin[k]] += value[k]`. Any number of passes may add to one slice, and JAX makes all additions with one operation. Their order is then the device's, so the last digits can differ. No other pass may read or replace that slice.

`interpret` checks the statement as it runs. Printed code does not.

`run_together(procedure)` works this out from the steps, so nobody has to state it. It also takes a loop that may visit one column several times. The passes then run in rounds: the first visit of every column, then the second, and so on. The result is that of the plain loop, except that `add = true` adds in another order, which can change the last digits. Where several passes fail, another one may be reported.

```@example methods
found = run_together(moving(false))
twice = ([1.0 2.0 3.0], [1.0 1.0 1.0], [3, 1, 3], [true, true, true], 3, 0.5)
@assert interpret(found, twice...) == interpret(moving(false), twice...)
@assert isempty(loops_in_order(moving(false)))
interpret(found, twice...)
```

`loops_in_order(procedure)` names each loop that has to run in order, and why: a pass reads a value of the pass before, say, or the loop writes the vector of positions.

- In JAX, name the number of passes in `static`. Otherwise every loop runs in order.
- JAX has no reverse-mode gradient of a method with rounds, because their number is known only when it runs. State `independent = true` where no column repeats.
- Finding the rounds compares every pass with every other one. That is cheap for thousands of passes, but not for a hundred thousand.

## Transforms

A transform takes a form and returns a form, so every target gets it. They apply in this order, and each is optional. `run_together` from the section above belongs after the first.

1. `cut_at(procedure, names...)` cuts a method at one open call or at several. The cut method returns the arguments of the call and is entered again with its results. A driver can then make the calls, for many chains at once or on another device. A cut at several names returns a phase that says which call it waits for, and a driver takes one function for each: `(; slope = f, scale = g)`.
2. `batched(procedure; whole)` applies a method to every item of a batch, stacked along a new last axis. Inputs named in `whole` are shared. All items have arrays of the same size.
3. `update_in_place(procedure)` writes replaced slices into the existing array, and adds the copies that keep the results the same. Use it for a method that fills a table in a loop: prepared without allocation on a CPU, a NUTS subtree in 1,000 dimensions then took 25 µs instead of 56 µs.

```@example methods
cut = cut_at(descent, :slope)
calls = Ref(0)
supplied(x) = (calls[] += 1; downhill(x))
enter(arguments...) = interpret(cut.procedure, arguments...)
result = run_cut(enter, cut, supplied, [1.0, -2.0], 0.5, 3)
@assert result == interpret(descent, [1.0, -2.0], 0.5, 3; externals = (; slope = downhill))
(; result, calls = calls[])
```

`test/procedure_table.txt` in the repository lists every order of these transforms against the targets. A test rebuilds it, so it states what holds today. An order that loses something is refused with the reason, such as a cut after `batched` without `at_once`.

[Cut methods and batches](procedure-drivers.md) prints such a driver for Python and JavaScript.

## Printing a method directly

Three printers read a form without going through a kernel. The callees are parameters of what they print.

- `julia_function(procedure)` is an ordinary Julia function.
- `ReactiveKernelsCpp.ProceduresCpp.cpp_function(procedure)` is a C++17 function on the types of the portable runtime. It throws nothing and returns through a status.
- `ReactiveKernels.ProceduresJAX.jax_function(procedure)` is a Python function for `jax.jit` and `jax.vmap`.

```@example methods
print(Base.remove_linenums!(julia_function(descent)))
```

`jax_source(procedure)` goes one step further for JAX. It writes the function, the kernels it calls and what they need as one Python module. An open call is filled from `externals = (; name = kernel)`, or stays a Python callable that the caller passes. `static` names the integer inputs that set the size of an array.

`error_sites(procedure)` numbers every failure a method can report, in the order of its text. A target that returns a status uses these numbers.

## One run in reused storage

`prepare_nonallocating(procedure; externals)` gives a method that keeps its storage. After the first call it allocates nothing until a size changes, and one preparation takes arrays of every size. That holds also where a name keeps an array of an earlier pass, as the candidate of a sampler does. A kernel that needs Julia's own arrays gets them and allocates: one that puts an array into a `Vector{Vector{Float64}}`, a `Dict` or a field declared as a `Vector`, also in a function that it calls, or one that calls a function only for a `Vector`, as `f(v::Vector{Float64})`. A list of arrays written as `[a, b]` or as a comprehension needs none. Neither does a question for the type of an array, as `x isa Vector` or `typeof(x) == typeof(y)`: the code gets the type that Julia has. One about an array of `Bool` does need them, for that can be a `Vector` or a `BitVector`, and so does one in a `try` that also has a function in it, one beside a list of views (`[view(x, 1:k) for k in 1:3]`), and one in a function that the kernel calls with keywords or hands to another function. A `catch` never gets an error that only this storage gives, as that of a function for a `Vector`: the method then runs again with Julia's own arrays. To find out, call the method once and show it, as the REPL does: `SingleMethod(step), which allocates Julia's own arrays: …` says why. A function that a kernel calls is not read for such questions unless it is `@traceable`, and gets an `AbstractVector` that is no `Vector`: with `kind(v::Vector) = 1` and `kind(v::AbstractVector) = 2`, `kind(2 .* x)` is 2 in such a method and 1 in Julia. Where the two methods give different values, call `kind(collect(2 .* x))`. The kernel `KernelSpec(procedure)` keeps no storage for the loops of a method, with either preparation.

```@example methods
repeatedly = prepare_nonallocating(trajectory)
short = repeatedly([1.0, 0.0], [0.0, 0.0], stiffness, 0.1, 5)
@assert short.q ≈ interpret(trajectory, [1.0, 0.0], [0.0, 0.0], stiffness, 0.1, 5).q
short.energy
```

The next call writes over the arrays it returned, so copy what must survive, and give each thread a method of its own, with its own copy of a function in `externals` that keeps storage. A failure throws what the ordinary function throws. An open call that wants an `Array`, such as a gradient prepared elsewhere, goes in as `OnArrays(f, examples...)`: it gets copies in arrays that the method keeps. A function that takes nothing else, as `f(q::Vector{Float64})`, is treated like that by itself, and the method says so when it is shown. The copies stand in the same arrays at every call: the function has to copy what it remembers of them, and what it writes into them reaches no other step. A function that takes any array and only calls one for a `Vector` needs `OnArrays`, or the whole method gets Julia's own arrays.

## Many runs at once, without allocation

`ReactiveKernels.ProceduresDevice` runs a method for many items in storage that is set aside first, on a CPU or as the kernel of a GPU. [Methods for many items at once](procedures-devices.md) shows how.

The [reference page](procedures-api.md) lists every step and function.
