# Uniform Fourier sums

FourierTools' chirp-z transform evaluates a Fourier polynomial on a uniform
grid of angles. For coefficients `c`, starting angle `phase`, angular increment
`step` and output count `n`, the result is

```math
y_j = \sum_{k=1}^{M} c_k\exp\!\left(i(k-1)[\mathrm{phase}+(j-1)\mathrm{step}]\right),
\qquad j=1,\ldots,n.
```

The increment may be negative or zero, and `n` need not equal `M`. The
FFT convolution uses O((M+n) log(M+n)) work and O(M+n) storage. Empty
coefficients give a zero output; `n=0` gives an empty output.

Use FourierTools 0.5.2 from the `dogfood` branch of
[nsiccha/FourierTools.jl](https://github.com/nsiccha/FourierTools.jl). A plan
of the registered 0.5.1 owns its result array: applying it again overwrites
the previous result, and two tasks cannot share it.

```sh
julia --project -e 'using Pkg; Pkg.add(url="https://github.com/nsiccha/FourierTools.jl", rev="dogfood")'
```

Values and first derivatives with respect to the coefficients, phase and step
agree with the direct sum in native Julia, JAX and portable C++, including
empty and one-element inputs and a zero step. Values agree in JavaScript too.

## Put preparation in the graph

The starting point is a `plan_czt` call and its multiplication by coefficients.
The signs and centers below implement the sum above. `template` supplies the
coefficient type and count; its values are not transform coefficients.

```@example fouriersums
using ReactiveKernels, ReactiveKernelsJAX, ReactiveKernelsCpp, FourierTools, ReactiveKernelsJS

@kernel uniform_fourier(template::Vector{ComplexF64}, phase::Float64,
                        step::Float64, n::Int, c::Vector{ComplexF64}) = begin
    p = plan_czt(template, (1.0,), (1,), (n,);
                 a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    y = p * c
end

template = zeros(ComplexF64, 7)
c = complex.(sin.(Float64.(1:7)), cos.(Float64.(1:7)))
data = (;template, phase=0.7, step=-0.43, n=13)
apply = prepare(uniform_fourier; want=:y, bound=data)
y = apply(c)
reference = [sum(c[k]*cis((k-1)*(data.phase+(j-1)*data.step))
                 for k in eachindex(c)) for j in 1:data.n]
@assert y ≈ reference
(outputs=length(y), agrees_with_direct_sum=isapprox(y, reference))
```

Binding these inputs lets RK retain the numerical preparation. The plan's
factors stay read-only, and each call owns its working storage and result.
Applications may run concurrently. Changing the coefficients reuses the plan;
prepare again when the grid or coefficient count changes.

```@example fouriersums
saved = copy(y)
@assert apply(2c) ≈ 2saved
@assert y == saved
rebound = prepare(uniform_fourier; want=:y,
                  bound=(;data..., step=0.0, n=3))
@assert rebound(c) ≈ fill(sum(c[k]*cis((k-1)*data.phase)
                            for k in eachindex(c)), 3)
(retained_result_unchanged=y == saved, rebound_outputs=length(rebound(c)))
```

Keep `phase` or `step` as an input when it is a differentiation variable.
Binding it as data would remove its preparation from the differentiated call.
No numerical bound is substituted into emitted source; array extents and
the factor-construction loops remain runtime work.

## Native gradients

Native reverse differentiates through FFTW and through powers of unit-circle
phasors. Both need repairs from Enzyme's
[`dogfood` branch](https://github.com/nsiccha/Enzyme.jl/tree/dogfood), with
EnzymeCore from the same checkout and FFTW loaded. Without the second repair,
the phase and step derivatives are silently wrong where a phasor is exactly 1,
such as at a zero step. Calling
`Enzyme.require_dogfood_repairs(:fftw_complex_transforms, :complex_power_derivatives)`
first fails early instead.

Leave the phase and step unbound to differentiate them:

```@example fouriersums
active = prepare(uniform_fourier; want=:y, bound=(;template, n=data.n))
energy(phase, step, c) = sum(abs2, active(phase, step, c))
@assert energy(data.phase, data.step, c) ≈ sum(abs2, reference)
(energy=energy(data.phase, data.step, c),)
```

`Enzyme.gradient(Enzyme.Reverse, energy, data.phase, data.step, c)` then returns
the derivative for each argument. This page is built with the registered Enzyme,
which lacks both repairs, so it does not run that call.
[`benchmark/czt/check_native_ad.jl`](https://github.com/nsiccha/ReactiveKernels.jl/blob/main/benchmark/czt/check_native_ad.jl)
checks these derivatives against the direct sum.

Preparing a program that plans an FFT on every call prints a type-stability
warning naming `FFTW.destroy_deferred`, which FFTW runs when it creates a
plan. The gradients are unaffected.

## JAX preparation

The same graph emits a JAX module. Marking the four preparation inputs as data
places their work in `prepare_data`; the returned mapping includes the retained
plan `p`. Pass the mapping to `kernel` alongside each coefficient vector. Calling
`prepare_data` again constructs preparation for a different grid.

```@example fouriersums
python = jax_source(uniform_fourier; want=:y,
                    data=(:template,:phase,:step,:n))
(source_bytes=ncodeunits(python.text),)
```

If the angles are active, mark only the template and output count as data.
JAX then differentiates their chirp factors as part of the call. See
[JAX host preparation](jax-host.md) for the emitted module's calling convention.

## JavaScript modules

`js_source` translates the same graph to a JavaScript module (ReactiveKernels
0.2.34 and later). FourierTools' own Julia code for the vector plan translates,
with complex numbers as `{ re, im }` objects and the module's own FFT for the
two transforms of the convolution; the FFTW plans that native Julia builds
are `null` in the module, which never reads them.

```@example fouriersums
javascript = ReactiveKernels.js_source(uniform_fourier;
    have=(:template, :phase, :step, :n, :c), want=:y, name=:uniform_fourier,
    types=(; template=Vector{ComplexF64}, phase=Float64, step=Float64, n=Int,
           c=Vector{ComplexF64}))
(source_bytes=ncodeunits(javascript),)
```

The same applies to a kernel prepared with bound data, `prepare(...; bound)`:
like other bound data, its retained plan is module storage that the module
reads at run time.

## Retaining factors in C

Emit a preparation cut with WANT `p`, then an application cut with HAVE
`p` and `c`. A native plan's type supplies the application input type; no
native FFTW pointer crosses the C boundary.

```@example fouriersums
prepare_plan = prepare(uniform_fourier;
    have=(:template,:phase,:step,:n), want=:p)
native_plan = prepare_plan(template, data.phase, data.step, data.n)
preparation = cpp_source(uniform_fourier;
    have=(:template,:phase,:step,:n), want=:p,
    name=:prepare_fourier, runtime=:portable)
application = cpp_source(uniform_fourier;
    have=(:p,:c), want=:y, types=(typeof(native_plan),Vector{ComplexF64}),
    name=:apply_fourier, runtime=:portable)
(preparation_bytes=ncodeunits(preparation), application_bytes=ncodeunits(application))
```

Use each cut's `cpp_header` for its exact C records. Complex vectors have
separate real and imaginary arrays. The caller retains the preparation's
arrays and supplies them to the application record; each application copies
their components into its own complex working storage. This O(M+n) conversion
does not recompute the chirps or prepared convolution spectrum.

The caller also owns every output buffer. A failed capacity or overlap check
publishes no partial result. [Aggregate C records](cpp-aggregate.md) describes
buffer queries, capacities and the layout. The application cut contains no
phase or step input; differentiating those variables requires a cut that
includes preparation.

For [static C++ reverse](cpp-gradient.md), use an LLVM 21 Enzyme plugin
with the [return-buffer repair](https://github.com/nsiccha/Enzyme/commit/5d642acc01e58036dec1b52d443ae9683f95b1af)
from native `dogfood` commit `5d642acc`. This matters when Clang keeps
`plan_czt` in a separate function, for example when two exported gradients
share the same plan builder. The repair lets Enzyme differentiate the
initialization of the returned plan. It applies to the C++ plugin and
leaves the Julia requirements above unchanged.
