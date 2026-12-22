# Prepared differentiation

Use `prepare_ad` to differentiate a scalar objective as its active input changes. DifferentiationInterface connects the kernel to a loaded backend.

## Active input

Here Enzyme differentiates only the parameter vector.

```@example gradients
using ReactiveKernels, DifferentiationInterface
import Enzyme

@kernel objective(q::Vector{Float64}, data::Vector{Float64}, scale::Float64) = begin
    density::Float64 = sum(q .* data) - scale * sum(abs2, q)
    return density
end

q = [0.3, -0.4, 0.2]
data = [2.0, -1.0, 0.5]
scale = 1.25
backend = AutoEnzyme(; mode=Enzyme.Reverse)
ad = prepare_ad(objective, backend, q, data, scale;
    active=:q, want=:density)
gradient = ad_gradient(ad, q, data, scale)
reference = data - 2scale * q
@assert gradient ≈ reference
(; gradient, reference)
```

Supply inactive arguments on every call. Bind fixed data with `bound` to preprocess it once.

## Caller-owned output

The mutating interface fills storage supplied by the caller and returns the objective with that gradient. Copy borrowed results when retaining them across later calls.

```@example gradients
buffer = similar(q)
value, returned = ad_value_and_gradient!(ad, buffer, q, data, scale)
@assert returned === buffer
@assert buffer ≈ reference
(; value, gradient=copy(buffer), caller_owned=returned === buffer)
```

For output cotangents, prepare a pullback over one or several outputs. See the [reference](api.md) for pushforwards, Hessian-vector products, supported inputs and backends.

## Independent callers

With a nonallocating kernel and reverse Enzyme, create [`prepare_workers`](@ref) at the point where tasks take ownership. Each concurrent task gets one pair and its own gradient buffer, even if it changes threads.

```@example gradients
using MutatingFunctions
bound = prepare(objective; have=(:q, :data, :scale), want=:density, bound=(; data, scale))
k = prepare_nonallocating(bound, q)
p = prepare_ad(k, backend, q; active=:q)
workers = prepare_workers(p, 2)
w = first(workers)
v, g = ad_value_and_gradient!(w.prepared, similar(q), q)
@assert v ≈ w.kernel(q) && g ≈ reference
(; v, g)
```

Keep the source idle and fixed data unchanged through worker creation. Workers share a snapshot of proven read-only arrays. Uncertain storage stays private. Later independent deep copies can duplicate the shared arrays.

Supply example arguments to `prepare_nonallocating` for a fixed signature. Without one, workers keep private copies. Use pure functions without mutable global state and an Enzyme build that supports concurrent garbage collection.

## A sub-kernel's gradient in a kernel

A kernel body can use the value and gradient of another kernel, as a sampler's transition uses its target's. `ad_value_and_gradient_kernel` returns a callable for one scalar WANT and one active HAVE port, or [several](@ref derivative-kernels). Define it once as a constant, then call it with the sub-kernel's HAVE values in order; it returns `(value, gradient)`, and every other argument is constant.

```@example gradients
const density_gradient = ad_value_and_gradient_kernel(objective, backend;
    active=:q, want=:density)

@kernel ascent(q0::Vector{Float64}, data::Vector{Float64}, scale::Float64, steps::Int64) = begin
    moved = begin
        x = copy(q0)
        for step in 1:steps
            vg = density_gradient(x, data, scale)
            x = x .+ 0.1 .* vg[2]
        end
        x
    end
end

expected = let x = copy(q)
    for step in 1:3
        x = x .+ 0.1 .* ad_gradient(ad, x, data, scale)
    end
    x
end
@assert ascent(q, data, scale, 3) ≈ expected
(; moved=ascent(q, data, scale, 3), expected)
```

Natively the backend differentiates the kernel `prepare` runs. A call prepares nothing, so threads can share the callable, and its result type is inferred inside a body. The derivative is always the backend's own. Preparing a body that calls the callable checks, at `type_stability_level = :rk`, that its call into the backend is dispatched statically and returns a concrete type. The default `:all` also audits the backend's own code. Enzyme.jl's dogfood line compiles a derivative when it is first called and dispatches that path at run time, so with it `:all` reports findings inside Enzyme, warned once per process. `jax_source` emits `jax.value_and_grad` of the sub-kernel's translation; with prepared data, `prepare_data` computes the sub-kernel's recipes that read the call's data arguments alone (a range a data record sizes, such as `1:prod(d.modes)`), and the gradient differentiates the rest (RK 0.1.606). `cpp_source(runtime = :portable)` emits a static Enzyme entry for the sub-kernel ([C++ gradient entries](cpp-gradient.md)). `js_source` refuses the call.

## [Several inputs, directions and Jacobians](@id derivative-kernels)

Four callables return a sub-kernel's value together with one derivative of it. They are defined and called alike.

| Constructor | Active inputs | WANT | A call | Returns with the value |
| --- | --- | --- | --- | --- |
| `ad_value_and_gradient_kernel` | one or several | scalar | `g(args...)` | the gradient |
| `ad_value_and_pushforward_kernel` | one or several | scalar, array or tuple | `g(args..., direction)` | the derivative along the direction |
| `ad_value_and_jacobian_kernel` | one vector | array | `g(args...)` | the Jacobian |
| `ad_value_and_pullback_kernel` | one or several | scalar, array or tuple | `g(args..., cotangent)` | the transposed Jacobian applied to the cotangent |

`active = :x` names one input, and whatever belongs to it is bare. A tuple, `active = (:a, :b, :s)`, names several, and whatever belongs to them is a record with one field per input: the gradient, the direction of a pushforward and the result of a pullback.

```@example gradients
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

```@example gradients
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

Each target differentiates with its own automatic differentiation:

| Target | Gradient | Pushforward | Jacobian | Pullback |
| --- | --- | --- | --- | --- |
| Native Julia, `AutoEnzyme()` | Enzyme reverse | Enzyme forward | Enzyme forward, one unit direction per column | Enzyme reverse of the cotangent's inner product with the value, and one evaluation for the value |
| `jax_source` | `jax.value_and_grad` | `jax.jvp` | `jax.jacfwd` | `jax.vjp` |
| `cpp_source(runtime = :portable)` | static Enzyme reverse; active scalars and vectors | refused | refused | refused |
| `js_source`, FlatPPL | refused | refused | refused | refused |

A refusal names the constructor and what is missing. C++ has Enzyme's reverse entry of one scalar result, and no entry yet for forward mode or for the cotangent of an array. A `derivative_rule` without a forward branch has no forward derivative on any target, so a pushforward or Jacobian of a kernel that calls one raises the backend's own error.

### Functions that bring their own slope

A sub-kernel can call a function whose derivative its author supplies, such as a tabulated potential or an external solver. State the value and the slope in one [derivative graph](manual-derivative-rules.md) and call the rule built from it. Each backend then uses the supplied slope and does not differentiate the function.

```@example gradients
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

## Where the gradient's time goes

`ad_cost_profile(ad, q, data, scale)` times warm calls of the prepared program and of its gradient, then splits both by the program's statements under Julia's sampling profiler. Every program ReactiveKernels compiles runs each assigning statement in a source scope named after the value it assigns, and native Enzyme keeps those scopes in the reverse pass, so the parts add up to the measured gradient. Each part reports its value time, gradient time, their ratio, its Julia heap bytes, the share of its gradient time spent managing memory (allocating, freeing, zero-filling or copying, including native Enzyme's tape `malloc`/`free`) and the package function it spends its time in when it calls one. Garbage collection is reported as its own part, whichever statement's allocation started it. `(outside generated code)` is the code around the program: the driver of ReactiveKernels and DifferentiationInterface, Enzyme's thunk that calls the derivative, and the caller. On Linux it is a few microseconds of dispatch per call, and its `mostly in` column names the function its samples ran in. It also takes every sample whose stack the profiler resolved to no frame of the program or its derivative. A large part there, or one that is mostly memory management, is therefore time the profiler could not place, not a cost of the driver: profiles of one gradient on two hosts have differed by a factor of almost a hundred in this part, mostly in memory management, while the whole gradient took about as long on both. Compare the statements' memory shares between such profiles before reading the part as the driver's cost. With `threshold = 4.0` it profiles only a program whose gradient costs more than four times its value. The [differentiation reference](api.md) documents the result.

Read the sample counts beside the times. Julia samples all threads, so a short sampling window in a multithreaded process can yield few observations of the thread running the gradient. For example, `ad_cost_profile(ad, q, data, scale; seconds=0.2, min_samples=100, max_sample_seconds=2)` gives each pass an initial 0.2 seconds and extends a sparse pass up to two seconds. The result includes the actual counts if either pass falls short. The default uses one window per pass.

A process that has compiled much code, such as a long test run or a session that built many models, collects far fewer samples per second than a fresh one. Each sample stops the measured thread while Julia's profiler unwinds its stack, and on Linux the unwinder looks up each frame it has not cached in a list of every object the process has compiled ([JuliaLang/julia#65482](https://github.com/JuliaLang/julia/issues/65482)). A 0.5-second window that collects over 500 samples in a fresh process collected 52, and then a single gradient sample, at the end of a long test run. A pass that ends with fewer samples than `min_samples`, or fewer than 20 when no `min_samples` is given, warns with its count. Pass `min_samples` and `max_sample_seconds` there, or profile in a fresh process.

Warnings from the program's value and Julia-code audits are at most 8 KiB per
message (RK 0.1.630). Long details are explicitly summarized. Rebuilding the
same source call path with fresh generated function types does not repeat
the same Julia-code warning; another failing source or call path still warns.
For complete signatures, findings and source frames, prepare with
`type_stability = :error` and inspect the caught `TypeInstabilityError.messages`.
Strict preparation refuses every time. The audit still includes dependency
code at `:all`, including Enzyme's compiler paths.

## The derivative native Enzyme runs

Preparation checks the program's type stability. With native Enzyme and the default `type_stability_level = :all`, each `prepare_ad*` also evaluates its operator once at the exemplar. The derivative check requires Enzyme's dogfood repair `derivative_report`. Without it, the derivative goes unchecked.

- Runtime dispatch, runtime differentiation and boxed values trigger a warning once per process or a refusal with `type_stability = :error`.
- `ad_allocations` covers Julia heap allocations and native allocations such as Enzyme's tape, which `@allocated` misses. The default `:ignore` lists them. Use `:warn` for warnings or `:error` for refusal.

`ad_derivative_report(ad, q, data, scale)` returns findings with source lines. In generated code, look for a `macro expansion` at `rk:<value>:1` for the statement assigning that value, as in `ad_cost_profile`, or `rk:(other statements):1` between statements.

For a separately differentiated function such as `copyto!`, the source lines identify a unique call site. With the dogfood repair `derivative_report_call_sites`, findings with multiple callers list each site's source lines in `call_sites`. Warnings and refusals print them all. `Enzyme.call_chains(finding)` gives one complete chain per path.

## Large programs

Compiling the first native Enzyme gradient can take minutes. At 60,000 statements after Julia inlining, `prepare_ad*` tries to group consecutive statements in a non-allocating program into separately compiled functions.

Wrap the preparation or a constructor that calls it in [`ad_split_report`](@ref). It returns the block's value alongside one report per completed preparation in the current task.

```@example gradients
prepared, reports = ad_split_report() do
    prepare_ad(k, backend, q; active=:q)
end
@assert ad_gradient(prepared, q) ≈ reference
only(reports)
```

Compare `statements` with `threshold` when RK measured the body. Reusing an existing operator leaves `reports` empty.

| `status` | `reason` | What happened |
|---|---|---|
| `:ineligible` | e.g. `:below_threshold` or `:enzyme_build` | RK skipped grouping. |
| `:fallback` | `:too_few_groups` | RK could form at most one group. |
| `:fallback` | `:too_few_pieces` | Some groups stayed inline, leaving fewer than two calls. |
| `:split` | `:extracted` | RK emitted at least two separate calls. `pieces` gives the count. |

Splitting requires Enzyme dogfood with `forward_over_reverse_tape` and `batched_box_float_shadow`. On Julia 1.10, builds with `array_grow_callee_shadow_address` also need `reverse_only_array_shadows` because a guarded read in a separate function could lose its derivative. Other builds and backends keep the whole program.

## Progress during preparation

Pass a [Treebars](https://github.com/nsiccha/Treebars.jl) node to `prepare_ad(spec, backend, x; active = :x, want = :score, progress = node)` inside `with_progress(:state; description = "prepare the gradient") do node … end`. The node times each phase.

- "build the program to differentiate"
- "check its type stability"
- "prepare, compile and check the derivative". Native Enzyme compiles here at the default `type_stability_level = :all` even with `warm = false`.

`prepare_ad_pullback`, `prepare_ad_pushforward`, `prepare_ad_hvp` and `prepare_ad_third` support the same keyword and phases. Retries appear under "retry with plate-wise reverse sweeps". From Treebars 0.1.14, `snapshot_progress` keeps the snapshot file current during compilation. The default `progress = nothing` disables recording. Results are unchanged.

## Related guides

Derivative rules for an owned mathematical primitive belong to one [derivative graph](manual-derivative-rules.md). The native primal and the derivative use that graph's selected computations.

The [Eight-schools example](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/eight-schools) explains the density and coordinate boundary that a sampler differentiates.
