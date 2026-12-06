# C++ gradient entries

This guide continues [C++ source](cpp.md). `cpp_source(spec; have, want,
runtime = :portable, gradient = :q)` adds a value-and-gradient entry to the
emitted source (ReactiveKernels 0.1.546 and later). `gradient` names one HAVE
port or an ordered tuple of them, as `prepare_ad`'s `active` does.

```c
int name(<inputs>, double* rk_result_data);
int name_gradient(<inputs>, double* rk_result_data, double* rk_q_gradient);
```

The first function is the unchanged portable entry. The second takes the same
inputs, writes the value, and writes the derivative of the value with respect
to each named port, in the order `gradient` names them. A vector port's
derivative is a buffer of the input's length, a scalar port's a single
element. The WANT is one `Float64` or `Float32` scalar, and each named port
a `Float64` or `Float32` scalar or vector. `cpp_header` declares both entries.

The return value is the primal's status. On a nonzero status the value is
unchanged and every derivative is zero. A null value pointer, or a null
derivative buffer for a port with elements, returns status 1. Derivative
buffers must not overlap the inputs, the value or each other.

## How the derivative is computed

The entry calls static Enzyme on the generated primal: each named port is
active (`enzyme_dup`), every other argument is constant (`enzyme_const`), and
nothing else is annotated. This is the ordinary reverse derivative of the
authored program, with no runtime activity and no derivative written by
ReactiveKernels; derivative rules the kernel calls keep their registered
adapters. The call uses Enzyme's entry name `__enzyme_autodiff_rk_gradient`,
so a caller's own `__enzyme_autodiff` declaration in the same translation
unit does not conflict with it.

A source with a gradient entry therefore compiles only with the Enzyme
plugin: a plain compiler stops at the undefined Enzyme call. The maintained
exporter (`benchmark/cpp_export/export.py`) runs that pass, and the C it
writes needs no plugin. Static libEnzyme `d446e665` or later is required, as
for the derivative-rule adapters.

Enzyme's derivative of `lgamma` calls a `digamma` function (`digammaf` for
`float`) that no C library provides. When the kernel translates `loggamma`,
the source with a gradient entry defines them for Enzyme, computed as the
`SpecialFunctions.digamma` translation is, with Boost.Math, and a `Float32`
value through `Float64`. They have internal linkage: nothing named `digamma`
is exported, and a module can link several such sources, R's Rmath, or its
own `digamma` without a clash. Such a source needs the Boost headers.

To take `digamma` from elsewhere, predefine `RK_CPP_ENZYME_DIGAMMA`
(`RK_CPP_ENZYME_DIGAMMAF` for `float`) when compiling, which leaves the
definition out, and link one. A gradient then matches, bit for bit, a build
that links the same `digamma`, such as R's Rmath. Boost's and Rmath's differ
in the last bits: for EpiNow2's density at 354 points the values were
identical and 31 of 6663 gradient coordinates differed, by at most
1.1e-15 × (1 + |∂|).

## Limits

The entry needs the portable runtime; Enzyme through C++ exceptions is not
established. It covers the scalar and vector ABI: a kernel with tuple or
matrix inputs, or several WANTs, uses [aggregate records](cpp-aggregate.md),
which have no gradient entry yet, and `cpp_source` raises `CppEmissionError`.
