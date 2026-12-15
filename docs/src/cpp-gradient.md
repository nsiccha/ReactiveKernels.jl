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

## Record inputs

A cut with a tuple or matrix input uses [aggregate records](cpp-aggregate.md).
With one scalar WANT it has a gradient entry too (ReactiveKernels 0.1.564 and
later). The entry takes the input record, as the primal does, and writes the
value through a pointer:

```c
int name(const name_inputs* rk_inputs, name_outputs* rk_outputs);
int name_gradient(const name_inputs* rk_inputs, double* rk_result_data, double* rk_q_gradient);
```

Each named port is a top-level `Float64` or `Float32` scalar or vector field
of the record, and a vector port's derivative has that field's length. Every
other field is constant, a matrix or a tuple included. A data matrix times a
parameter vector is the typical case: a basis `Matrix` that a
[data entry](cpp-data-split.md) computes is an input of the density's entry. A
null input record also returns status 1.

## How the derivative is computed

The entry calls static Enzyme on the generated primal: each named port is
active (`enzyme_dup`), every other argument is constant (`enzyme_const`), and
nothing else is annotated. This is the ordinary reverse derivative of the
authored program, with no runtime activity and no derivative written by
ReactiveKernels; derivative rules the kernel calls keep their registered
adapters. For a record entry, the function Enzyme differentiates takes each
numerical field of the record as an argument of its own, an array as its data
pointer and extents, and passes them to the primal's body, which takes the
same fields as its parameters (the public entry passes it the fields of the
caller's record). Each field therefore has its port's activity, Enzyme makes
no shadow of a constant matrix, and no memory in the differentiated code
holds the active pointer beside constant ones. Enzyme proves such memory
constant only for a small record, so before ReactiveKernels 0.1.568 a large
program, such as EpiNow2's `@rkppl` sampler with 95 record fields, stopped
with `Mismatched activity` where the entry rebuilt the record. The
call uses Enzyme's entry name `__enzyme_autodiff_rk_gradient`, so a caller's own `__enzyme_autodiff` declaration in the same translation
unit does not conflict with it.

Since 0.1.595 the stored value and output record are `__restrict`, so Enzyme
need not copy a constant input it read.

Building a gradient entry requires the Enzyme plugin to resolve the
autodiff call. The maintained exporter (`benchmark/cpp_export/export.py`)
runs that pass. The C it writes needs no plugin.

Since ReactiveKernels 0.2.31, gradient entries pass the workspace as a
constant (`enzyme_const`), even when the caller supplies a null workspace.
The runtime registers its allocator and deallocator together. This requires
static libEnzyme `f413cd6f` or later. The build required for called bodies
(`8c0a239e`, below) includes this fix.

A program that calls the gradient entry many times, such as a sampler, can
let Enzyme reuse its memory. `export.py
--enzyme-option=-enzyme-pool-allocations=caller` (ReactiveKernels 0.1.600,
libEnzyme `58f5a678` or later) also defines `RK_CPP_ENZYME_POOL`, so each
workspace holds an Enzyme pool: made at its first gradient call, passed as
`enzyme_pool, pool` and destroyed by `name_workspace_free`. Enzyme takes its
caches and shadows from the pool, which keeps freed blocks for the next call;
a call without a workspace uses `malloc`. Gradients are unchanged, and the C
needs only the C allocator, memory functions and thread-local storage, so it
builds wherever the C does. A build running the plugin itself defines the
macro beside the option.

The bare `-enzyme-pool-allocations` (libEnzyme `e1fb0f5d` or later) keeps one
pool per thread instead; its C calls glibc's `malloc_usable_size` and
`__cxa_thread_atexit_impl`, so it builds on Linux only.

The program's own arrays and Enzyme's shadows of them can come from a
caller-owned workspace instead, through `name_gradient_ws` (ReactiveKernels
0.1.579 and later). With it and the pool, a repeated gradient call allocates
nothing. See [C++ workspaces](cpp-workspace.md).

A kernel that allocates an array and then writes into it in a loop, such as
`out = zeros(length(c))` filled from another array, needs libEnzyme `cb5597b1`
or later at `-O2`. When clang keeps the allocation's call out of line, as it
does in a large kernel, and vectorizes the loop, it freezes the array's
`{data, length}` pair. Earlier builds then abort in
`invertPointerM` with `cannot find deal with ptr that isnt arg`, or report
`Shadow of instruction is not phi`. Clang leaves no such freeze with
`-fno-vectorize`, which `export.py` passes for llvm-cbe's sake. A
backend-only reproducer is `benchmark/repro_enzyme_frozen_owned_pair.ll`.

A kernel that allocates arrays of different element types, such as `Float64`
values beside `Int64` indices, needs libEnzyme `8d0630fb` or later when clang
keeps the allocation's call out of line, as in EpiNow2's `@rkppl` sampler.
The portable runtime keeps each array of a call as
one block, a header that links it to the call's other blocks through a
`void*` field, then the elements (ReactiveKernels 0.1.565 and later). Earlier
builds merge the element types of every block reached through that list and
stop with `Illegal updateAnalysis` in `rk_cpp::filled<long>`. libEnzyme
`221d36ac` repairs only the layout of earlier ReactiveKernels versions, where
the header and the elements were two allocations (Enzyme snag
`static-enzyme-ty-c74d1b08`).

The portable runtime emits each called body as a function of its own
(ReactiveKernels 0.1.578 and later), which clang may keep out of line. Their
derivatives need libEnzyme `8c0a239e` or later, for four fixes. Before
`7d840bbb` (Enzyme snag `reverse-cache-si-a9d3a3c2`), Enzyme sizes a nested
loop's tape before the inner loop's guard, so an inner loop running fewer
iterations than clang's unroll factor, none included, stops the derivative
with a division by zero (SIGFPE). Before `9bd0b0ba`
(`static-enzyme-se-cda84616`), a function taking a constant matrix and
allocating an array crashes the derivative with a segmentation fault. A loop
filling an allocated array and reading its previous element only past the
first iteration stops with `Illegal updateAnalysis` before `2011d7dd`
(`static-enzyme-ty-b199f209`), and `Erased value with a use` before
`8c0a239e` (`static-c-dgemv-r-f67bf85d`). Each snag has a Julia-free
reproducer.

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

## A sub-kernel's gradient

A body that calls an `ad_value_and_gradient_kernel` callable, translated with
`runtime = :portable`, emits the sub-kernel as a function of its own with the
same kind of static Enzyme entry, and calls that entry where the body calls
the callable (ReactiveKernels 0.1.553 and later). The active port is
`enzyme_dup`, every other argument `enzyme_const`, so Enzyme differentiates
only the sub-kernel, also inside the caller's loops. The other arguments,
including a record of model data, cross by pointer without a copy. A nonzero
status of the sub-kernel becomes the caller's status.

From ReactiveKernels 0.1.631, identical private helpers have content-derived
names and guarded definitions: concatenated entries share their `static`
primal, gradient adapter and derivative-rule registrations. Public entry ABIs
are unchanged; each source also compiles independently. Such a
source compiles only with the Enzyme plugin, and `export.py` turns it into C
that compiles without one. A source with its own `gradient` entry cannot call
the callable: Enzyme would differentiate a nested Enzyme call. The active port
and the WANT are `Float64` or `Float32` scalars or vectors, as for the entry.

A constant record holding a matrix that the sub-kernel multiplies by the
active vector needs libEnzyme `8a4cb8fc` or later. Earlier builds add the
derivative with respect to the matrix into the caller's matrix, without a
diagnostic, and later calls read the changed matrix (Enzyme snag
`static-reverse-s-ca12c41c`). `benchmark/repro_enzyme_const_record_matrix_view.md`
reproduces it without Julia.

## Limits

The entry needs the portable runtime; Enzyme through C++ exceptions is not
established. Several WANTs, a WANT that is not a `Float64` or `Float32`
scalar, and an active port that is a matrix, a tuple or a field inside one
raise `CppEmissionError`.
