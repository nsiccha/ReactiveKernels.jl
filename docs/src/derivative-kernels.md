# [Derivatives inside a kernel](@id derivative-kernels)

A kernel body can use a derivative of another kernel, as a sampler's transition uses the gradient of its target. Four callables return a sub-kernel's value together with one derivative of it. They are defined and called alike.

| Constructor | Active inputs | WANT | A call | Returns with the value |
| --- | --- | --- | --- | --- |
| `ad_value_and_gradient_kernel` | one or several | scalar | `g(args...)` | the gradient |
| `ad_value_and_pushforward_kernel` | one or several | scalar, array or tuple | `g(args..., direction)` | the derivative along the direction |
| `ad_value_and_jacobian_kernel` | one vector | array | `g(args...)` | the Jacobian |
| `ad_value_and_pullback_kernel` | one or several | scalar, array or tuple | `g(args..., cotangent)` | the transposed Jacobian applied to the cotangent |

`active = :x` names one input, and whatever belongs to it is bare. A tuple, `active = (:a, :b, :s)`, names several, and whatever belongs to them is a record with one field per input: the gradient, the direction of a pushforward and the result of a pullback.

```@example derivatives
using ReactiveKernels, DifferentiationInterface
import Enzyme

@kernel spring(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2
end
const spring_slope = ad_value_and_gradient_kernel(spring, AutoEnzyme();
    active=(:a, :b, :s), want=:energy)

@kernel spring_pair(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy, slope = spring_slope(a, b, s)
    pull_a = slope.a
    stiffness_slope = slope.s
end

pair = prepare(spring_pair; want=(:energy, :pull_a, :stiffness_slope))([1.0, 2.0], [3.0, 5.0], 2.0)
@assert pair == (13.0, [-4.0, -6.0], 6.5)
pair
```

One reverse sweep gives all the fields. An array passed to two active inputs gives each field its own partial derivative.

In a [structured method](procedures.md) a derivative is a step like any other. `KernelCallee(spring_pair; want=(:energy, :pull_a))` is a step that calls the kernel above, with one output per name. An open call can take a derivative kernel in one input directly: with `g` built for `active=:a`, the outputs of `KernelSpec(procedure; externals=(; slope=g))`'s call `slope` are the value and the gradient. For many items at once, also on a GPU, a gradient is [taken inside the method](procedures-devices.md#Gradients-inside-the-method).

```@example derivatives
@kernel moments(x::Vector{Float64}, weight::Float64) = begin
    result = [weight * (x[1] + x[2]), weight * x[1] * x[2], x[1]^2]
end
const moments_jacobian = ad_value_and_jacobian_kernel(moments, AutoEnzyme();
    active=:x, want=:result)
const moments_tangent = ad_value_and_pushforward_kernel(moments, AutoEnzyme();
    active=(:x, :weight), want=:result)
const moments_pullback = ad_value_and_pullback_kernel(moments, AutoEnzyme();
    active=:x, want=:result)

x, weight = [3.0, 2.0], 0.5
value, jacobian = moments_jacobian(x, weight)
_, tangent = moments_tangent(x, weight, (; x=[1.0, -1.0], weight=2.0))
_, pulled = moments_pullback(x, weight, [1.0, 0.0, 2.0])
@assert jacobian == [0.5 0.5; 1.0 1.5; 6.0 0.0]
@assert tangent == [10.0, 11.5, 6.0]
@assert pulled == jacobian' * [1.0, 0.0, 2.0]
(; value, jacobian, tangent, pulled)
```

A Jacobian has one row per entry of the value, in `vec` order, and one column per entry of the active vector. It costs one forward sweep per column, so for a long vector and a scalar result use the gradient.

An input that is not active can itself be a kernel, and the derivative goes through it. Prepare it with the names its results are read by:

```@example derivatives
@kernel parts_of(x) = begin
    total = x[1] + x[2]
    product = x[1] * x[2]
end
@kernel moments_with(x, weight, parts) = begin
    p = parts(x)
    result = [weight * p.total, weight * p.product, x[1]^2]
end
const moments_with_tangent = ad_value_and_pushforward_kernel(moments_with, AutoEnzyme();
    active=(:x, :weight), want=:result)
const parts = prepare(parts_of; want=(; total=:total, product=:product))

_, along = moments_with_tangent(x, weight, parts, (; x=[1.0, -1.0], weight=2.0))
@assert along == tangent
along
```

A generated module cannot take a kernel as an argument. There the calling kernel names one, as above with `parts` a constant, or gets it from `bindings` where [`KernelSpec`](@ref) builds it at run time.

Each target differentiates with its own automatic differentiation:

| Target | Gradient | Pushforward | Jacobian | Pullback |
| --- | --- | --- | --- | --- |
| Native Julia, `AutoEnzyme()` | Enzyme reverse | Enzyme forward | Enzyme forward, one unit direction per column | Enzyme reverse of the cotangent's inner product with the value, and one evaluation for the value |
| [`prepare_device`](procedures-devices.md) and `prepare_nonallocating` of a procedure, `AutoEnzyme()` | Enzyme reverse, in the item's storage | as native Julia, on ordinary arrays only | as native Julia, on ordinary arrays only | as native Julia, on ordinary arrays only |
| `jax_source` | `jax.value_and_grad` | `jax.jvp` | `jax.jacfwd` | `jax.vjp` |
| `cpp_source(runtime = :portable)` | static Enzyme reverse; active scalars and vectors | refused | refused | refused |
| `js_source`, FlatPPL | refused | refused | refused | refused |

A refusal names the constructor and what is missing. C++ has Enzyme's reverse entry of one scalar result, and no entry yet for forward mode or for the cotangent of an array. A `derivative_rule` without a forward branch has no forward derivative on any target, so a pushforward or Jacobian of a kernel that calls one raises the backend's own error.

JAX takes no gradient or pullback through a loop whose number of passes is data. Loop over the length of an array and branch on `k <= n` in the body, or use the pushforward. The number of passes may be the length of an array.

## In a loop, without allocating

A gradient kernel called in a loop makes the arrays of its sub-kernel, their shadows and the gradient anew each time. From 0.2.263 a program of [`prepare_nonallocating`](nonallocating.md) keeps them: the call runs the prepared gradient of the sub-kernel's own non-allocating program and writes into arrays the program owns.

```@example derivatives
using MutatingFunctions

const pull = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active=:a, want=:energy)
@kernel settle(points::Matrix{Float64}, anchor::Vector{Float64}, rate::Float64) = begin
    settled = begin
        settled = copy(points)
        for k in axes(points, 2)
            x = points[:, k]
            for trial in 1:20
                energy, slope = pull(x, anchor, 1.0)
                energy < 1e-3 && break
                x = x .- rate .* slope
            end
            settled[:, k] = x
        end
        settled
    end
end

kept = prepare_nonallocating(settle; want=:settled)
points, anchor = [1.0 0.0; 2.0 0.0], [3.0, 5.0]
bytes(f, args...) = (f(args...); f(args...); @allocated f(args...))
@assert bytes(kept, points, anchor, 0.5) == 0
@assert kept(points, anchor, 0.5) ≈ prepare(settle; want=:settled)(points, anchor, 0.5)
```

These rules hold for every loop, also one without a gradient. A buffer is used again once no later pass can read its array, also if the loop assigns a name twice, declares it `local` or runs over `(i, x) in enumerate(xs)`. If the last array is the result and a later pass reads an input that may be an earlier result, the program returns a copy.

The rows of a loop may have different lengths. A vector made by a dotted call, a slice, a product, `zeros`, `copy` or a comprehension then uses the memory of the longest one. A matrix whose size changes from pass to pass is made anew, and so is the result of `vcat`. The program keeps one prepared gradient for each set of array sizes, for up to 64 of them. The first sizes have one from the first call on. Preparing for others costs as much as hundreds of plain calls, so they have it after 256 calls and allocate until then. Calls of a loop over more than 64 sets of sizes allocate for the sets that found no room.

A kernel called in a loop or a comprehension keeps its storage in the same way, and so does a list of records, `[(; value, slope) for …]`, with the arrays of its entries. The derivative stays the backend's. Three calls stay as they are and allocate: one with a backend other than reverse-mode Enzyme, one in a program that is itself differentiated, and one whose earlier derivative the loop still reads.

## Functions that bring their own slope

A sub-kernel can call a function whose derivative its author supplies, such as a tabulated potential or an external solver. State the value and the slope in one [derivative graph](manual-derivative-rules.md) and call the rule built from it. Each backend then uses the supplied slope and does not differentiate the function.

```@example derivatives
half_square(a) = sum(abs2, a) / 2
half_square_and_slope(a) = (sum(abs2, a) / 2, 1.0 .* a)

function with_slope(value_op, value_and_slope_op)
    @kernel graph(x::Vector{Float64}, value_bar::Float64) = begin
        @recipe (cost=4) value::Float64 = value_op(x)
        @recipe (cost=5) (value, slope::Vector{Float64}) = value_and_slope_op(x)
        @recipe (cost=1) x_bar::Vector{Float64} = value_bar .* slope
        return value, x_bar
    end
    derivative_rule(graph; primal=:value, covector=:value_bar, cotangents=(x=:x_bar,))
end
const potential = with_slope(half_square, half_square_and_slope)

@kernel tied(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2 + potential(a)
end
const tied_slope = ad_value_and_gradient_kernel(tied, AutoEnzyme();
    active=(:a, :b), want=:energy)

tied_value = tied_slope([1.0, 2.0], [3.0, 5.0], 2.0)
@assert tied_value == (15.5, (a=[-3.0, -4.0], b=[4.0, 6.0]))
tied_value
```

The value alone takes the first recipe. A gradient takes the second, once. A function with an array result supplies its pullback in the same way: an array covector and the cotangents it gives.
