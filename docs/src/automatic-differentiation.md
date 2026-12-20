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

A kernel body can use the value and gradient of another kernel, as a sampler's transition uses its target's. `ad_value_and_gradient_kernel` returns a callable for one scalar WANT and one active HAVE port. Define it once as a constant, then call it with the sub-kernel's HAVE values in order; it returns `(value, gradient)`, and every other argument is constant.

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

Preparation checks that the prepared program is type stable. With native Enzyme, a gradient runs another program: the derivative Enzyme compiles from that code. At the default `type_stability_level = :all`, every native-Enzyme `prepare_ad*` also evaluates its operator once at the exemplar and reads Enzyme's report of the derivatives that evaluation ran. A call the derivative dispatches at run time, a call Enzyme differentiates at run time, and a boxed value are findings of `type_stability`: warned once per process, or refused with `type_stability = :error`. The derivative's allocations, on Julia's heap or native (Enzyme's tape, which `@allocated` does not count), are warned about with `ad_allocations = :warn` and refused with `ad_allocations = :error`; the default, `:ignore`, lists them only. `ad_derivative_report(ad, q, data, scale)` returns every finding with its source lines. A finding in the program ReactiveKernels generates names the statement it is in, by the value that statement assigns, as `ad_cost_profile` names it: its source lines hold a `macro expansion` at `rk:<value>:1`, and `rk:(other statements):1` for code between statements. A finding inside a function Enzyme differentiates on its own, such as `copyto!`, names its call site in its source lines only when that function has one call site in the derivative. With the Enzyme dogfood repair `derivative_report_call_sites`, a finding in a function called from several places also lists them as `call_sites`, each with its own source lines, and `Enzyme.call_chains(finding)` gives one complete chain per call path. Warnings and refusals print those call sites, so a finding in a helper that two statements call names both statements. Reading the derivative needs the Enzyme dogfood repair `derivative_report`; with another Enzyme the derivative is not checked.

## Progress during preparation

Preparing a native Enzyme gradient for a large program can take minutes, most of it in compiling the derivative. Pass a [Treebars](https://github.com/nsiccha/Treebars.jl) node as `progress` to see which step a preparation is in, for example the `node` of `with_progress(:state; description = "prepare the gradient") do node … end`, with `prepare_ad(spec, backend, x; active = :x, want = :score, progress = node)` inside. The node then shows these phases, each with its elapsed time:

- "build the program to differentiate";
- "check its type stability";
- "prepare, compile and check the derivative". With native Enzyme and the default `type_stability_level = :all`, the derivative compiles here even with `warm = false`.

`prepare_ad_pullback`, `prepare_ad_pushforward`, `prepare_ad_hvp` and `prepare_ad_third` take the same keyword and show the same phases. A preparation that retries with plate-wise reverse sweeps shows the retry's phases under a "retry with plate-wise reverse sweeps" node. A Treebars snapshot file (`snapshot_progress`) of the node stays current through the compile from Treebars 0.1.14. The default `progress = nothing` records nothing, and a preparation's result is the same either way.

## Large programs

Native Enzyme's compile time grows faster than the function it differentiates. With Enzyme's dogfood line from 8 December 2026 on (it carries the repairs `forward_over_reverse_tape` and `batched_box_float_shadow`), `prepare_ad` and its relatives differentiate a non-allocating program in pieces when it reaches 60,000 statements after Julia has inlined its calls: consecutive statements become functions of their own, each compiled separately. Nothing in the model changes and no option is needed. Smaller programs, and every program with another Enzyme or backend, are differentiated whole.

Derivative rules for an owned mathematical primitive belong to one [derivative graph](manual-derivative-rules.md). The native primal and the derivative use that graph's selected computations.

The [Eight-schools example](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/eight-schools) explains the density and coordinate boundary that a sampler differentiates.
