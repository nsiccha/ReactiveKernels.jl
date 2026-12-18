# C++ to Enzyme to C source experiment

`export.py` runs the maintainer-side compiler pipeline on a supplied C++
translation unit. That unit contains its primal and ordinary
`__enzyme_autodiff` boundary: `cpp_source(...; gradient = ...)` emits one
(the C++ gradient entries guide, `docs/src/cpp-gradient.md`), or the unit
supplies its own. The driver retains compiler logs, LLVM IR,
generated C, the preprocessed translation unit, exact commands, tool versions
and SHA-256 provenance. It requires
Python 3, matching Clang/opt/Enzyme versions, and llvm-cbe.

When the input includes `cpp_source`'s generated header blocks, the exporter
also writes `kernel.h` and records its digest in `manifest.json`. Compile the
caller as a separate C translation unit including this header, then link it
with `kernel.c`. Aggregate entries pass generated records by pointer; CBE's
internal struct names are not the public interface.

```sh
python3 benchmark/cpp_export/export.py model.cpp /scratch/new-export \
  --clang /usr/lib/llvm-21/bin/clang++ \
  --opt /usr/lib/llvm-21/bin/opt \
  --enzyme /path/to/LLVMEnzyme-21.so \
  --cbe /path/to/llvm-cbe
```

`--define NAME[=VALUE]` and `--isystem DIRECTORY` may be repeated. A unit that
includes an emitted ODE solve needs the Boost headers:
`--isystem /path/to/boost/include`.
Dense floating-point matrix-vector products default to the loop backend for
C export and Eigen for Wasm. Select explicitly with `--matvec loop`,
`--matvec eigen` (and `--isystem /path/to/eigen3`), or `--matvec blas` for
native CBLAS. The BLAS option needs CBLAS headers during preprocessing and an
LP64 BLAS library when linking the resulting native code (for example `-lblas`).
All three use RK's generated mathematical reverse adapter. The choice is
recorded as `matvec_backend` in the manifest. Direct C++ compilation defaults
to Eigen; define `RK_CPP_MATVEC_LOOP` or `RK_CPP_MATVEC_BLAS` to select another
backend. The C-export default preserves that path while Eigen's C export
has the limitations below.
A unit with an emitted Cholesky factor, triangular solve, QR or symmetric
eigendecomposition needs Eigen's headers: `--isystem /path/to/eigen3`. Only
`--target wasm32-wasip1` exports it so far: llvm-cbe writes calls of an
undefined `LLVM_PREFETCH` for Eigen's cache prefetches, so `kernel.c` does not
compile, and it stops at the x86 SIMD intrinsics of a QR or eigendecomposition
without `--define EIGEN_DONT_VECTORIZE` (RK `docs/src/cpp-linear-algebra.md`).
A module that links
it also needs the C++ ABI library, which defines the `operator new` that
Eigen's allocation-failure path calls:
`--link-input /path/to/wasi-sysroot-34.0/lib/wasm32-wasip1/noeh/libc++abi.a`
before libc.
The emitted solver carries its Boost copyright and license notice. The driver
retains `RK_CPP_THIRD_PARTY_NOTICE` comments through preprocessing and copies
them into `kernel.c`, so a source package keeps the notice with its code.

The artifacts name no directory the driver is given, so the same input and
tools give the same digests wherever the input, the output directory, an
`--isystem` directory or the `--sysroot` is. Preprocessing runs in the input's
directory and names the input by its file name; the later commands run in the
output directory and name their files there. The include directories are
reached through a clang overlay, `include-overlay.json`, as `rk-isystem-1`,
`rk-isystem-2`, … and `rk-sysroot`, which is also the path a header's
`__FILE__` gives. `manifest.json` records each command's working directory
(`working_directories`) and each `--isystem` directory (`isystem`). The
toolchain's own headers are part of its installation: `translation-unit.ii`
names their paths.

`--enzyme-option=OPTION` may be repeated too. Each one goes, in the order
given, to the `opt` run that loads the Enzyme plugin, and `manifest.json`
records the list as `enzyme_options`. Write it with `=`, because Enzyme's
options start with `-`. A plugin without the option stops the export at that
run. `--enzyme-option=-enzyme-pool-allocations` is the one to use for a
gradient that a program calls many times (C++ gradient entries guide).

The first experiments used Enzyme `8fc3136ca458fff85e35b261bbdbddd8d6924513`.
The current static-activity check uses native dogfood libEnzyme
`952fea4f5fd736bd1093cd3781d4f393fc1012b6` with LLVM 21.1.8. That build
includes the recurrence-cache repair and prevents reverse from writing
derivatives into constant data captured beside active pointers in C++ closures.
The AD request uses ordinary static activity. A mixed-activity error is a
backend limitation to report; disabling the error or enabling runtime activity
does not repair it. The exporter itself does not change request activity.

The C backend is llvm-cbe `a13fcf3b27079f4989902594b7c72f81f75c5357`
with LLVM 22.1.2 and the patches below. It accepts the older LLVM input in these
experiments. Disabling builtin lowering of `fmax`/`fmin` avoids llvm-cbe's
unsupported `llvm.maxnum` intrinsic while retaining standard library semantics.
The generated reverse IR receives ordinary LLVM `default<O2>` optimization
before export. This removes redundant `freeze` instructions, but not one whose
operand LLVM cannot prove defined, such as a loaded value or an argument.
Upstream llvm-cbe refuses those; `llvm-cbe-freeze.patch` exports them with
their LLVM meaning. Remaining unsupported LLVM instructions are still a backend
limitation; the driver does not erase them.

Upstream llvm-cbe also counts bits (`llvm.ctpop`, `llvm.ctlz`, `llvm.cttz`)
with one loop iteration per bit, and C compilers keep that loop. Enzyme calls
`ctpop` in every iteration of a loop that fills a reverse-pass cache; in the
forced-inline EpiNow2 gradient these loops doubled the run time of the
exported C. `llvm-cbe-bit-counts.patch` exports the counts for `i8`, `i16`,
`i32` and `i64` without a loop.

LLVM's loop vectorizer turns a loop that can leave early, such as a search
or a bounds check, into a vector loop that tests a mask of lanes, a vector of
`i1`: it casts the mask to an integer to ask whether any lane leaves, then
finds the first such lane with `llvm.experimental.cttz.elts`. Upstream llvm-cbe
refuses that intrinsic, and it computes the cast wrongly without a diagnostic:
it stores a vector of `i1` as one byte per element where LLVM uses one bit.
It also extends `true` to 1 instead of all ones and does not reduce a vector
truncated to `i1` to its low bit. `llvm-cbe-bool-vectors.patch` exports all of
these with their LLVM meaning. A mask whose lane count is not 8, 16, 32, 64 or
128 is cast to an integer of that many bits, `i2` for two lanes of `double`;
`llvm-cbe-int-widths.patch` exports that cast.

LLVM passes a struct that does not fit in registers through a pointer: a call
returns it into memory the caller names (`sret`), or reads a by-value argument
from there (`byval`). Upstream llvm-cbe writes the first as an assignment and
the second as a dereference, and takes the C type from the pointer, which has
none. Unless the pointer is a local variable of exactly the struct's type, no
C compiler accepts the result: `T x[2] = {f(), f()}` in C++ is enough when `T`
is larger than 16 bytes. `llvm-cbe-compat.patch` writes both through the type
the call names.

A `select` with one condition between two whole vectors is what the vectorizer
leaves where a guard decides whether a block of lanes is tested at all.
Upstream llvm-cbe writes it through its per-element helper, passing the single
condition where the helper takes a vector of them, which no C compiler
accepts. `llvm-cbe-compat.patch` writes it as C's conditional operator between
the two vector structs.

Upstream llvm-cbe also copies the whole aggregate for every `insertvalue`.
LLVM builds a structure, such as an Enzyme tape, with one `insertvalue` per
field, and GCC keeps each copy in its own stack slot: the static-activity
EpiNow2 negative binomial gradient needed a 7 MB frame and overflowed R's C
stack, while LLVM's own code for the same IR did not.
`llvm-cbe-aggregate-chains.patch` lets such a chain update one variable in
place.

Clang `-O2` folds ordinary comparisons into `llvm.is.fpclass`, a test of a
floating-point value's class (NaN, infinity, normal, subnormal or zero, by
sign) against a mask: the guard `x < 0 || isinf(x) && x > 0` of the RK gamma
log density becomes one such test. Upstream llvm-cbe aborts on it.
`llvm-cbe-fpclass.patch` exports it for `float` and `double` and fixed
vectors of them, reading the class from the IEEE encoding so that the result
does not depend on the floating-point environment or on `-ffast-math`.
Exporting the EpiNow2 observation gradient then met a second upstream defect:
a prototype without `static` for an internal function that is called directly
after an intrinsic LLVM erases, such as `llvm.lifetime.start`, which every C
compiler rejects. `llvm-cbe-lowered-prototypes.patch` prints prototypes only
for the calls an intrinsic is lowered to.

Clang writes every access to a C or C++ thread-local variable as a call of
`llvm.threadlocal.address`, on which upstream llvm-cbe aborts. Enzyme's
allocation pool (`--enzyme-option=-enzyme-pool-allocations`) keeps its
per-thread state in a `linkonce_odr` thread-local variable, which every
module may define and the linker keeps once. Upstream writes each
thread-local definition twice, a declaration without an initializer and then
the definition. GCC 15 compiles C23 by default, and in C23 it takes that
declaration as a definition too, so it rejects the C (`redefinition of
'__enzyme_pool1_state'`). Upstream also marks a `linkonce_odr` variable
`common`, which C compilers ignore on an initialized definition and Clang
also on a thread-local one, so two exported files that define the same such
variable, two pooled gradients for example, did not link.
`llvm-cbe-thread-locals.patch` writes the intrinsic as the variable's
address, defines each thread-local variable once, and defines a linkonce
variable weak, except one that is zero-initialized and not thread-local,
which stays common.

LLVM's loop optimisations compute trip counts in `i128`, so static Enzyme
gradients use 128-bit integers. Upstream llvm-cbe uses C's native 128-bit
types only under `__GNUC__` and `__LP64__`. On 64-bit Windows, where `long`
has 32 bits (LLP64), `__LP64__` is undefined, so MinGW's GCC, which R uses
there, took upstream's fallback, a struct of two words whose operations call
functions defined nowhere and do not compile. That fallback would also lay an
`i128` out with 8-byte alignment where LLVM gives it 16.
`llvm-cbe-int128.patch` selects the native types wherever the compiler
defines `__SIZEOF_INT128__` (GCC and Clang on every 64-bit target, Windows
included). It spells them `__int128`, not `mode(TI)`, because the header
defines `__attribute__` away under `_MSC_VER`, which Clang in MSVC mode also
sets. Any other compiler stops at an `#error` that names the requirement.

CRAN compiles a package's C with `-Wall -pedantic`, and `R CMD check` reports
some of the warnings as significant ("set but not used", "is used
uninitialized", "unused"). On the C of the EpiNow2 entries GCC warned 1,274
times, 262 of them "set but not used", and Clang 418,327 times, 414,597 of
them "is used uninitialized". `llvm-cbe-warnings.patch` writes C that GCC
and Clang compile without a warning under those flags, which computes the
same values in machine code within 1% of the size:

- The variable of a call result that nothing reads, memset's for example, is
  declared possibly unused. `memset`, `memcpy`, `memmove` and `memcmp` come
  from `<string.h>`, and `malloc`, `calloc`, `realloc`, `aligned_alloc`,
  `free`, `abort`, `exit` and `_Exit` come from `<stdlib.h>`, instead of
  declarations with LLVM's types, which Clang calls an incompatible
  redeclaration of a library function (including on Darwin, where `uint64_t`
  is `unsigned long long` while `size_t` is `unsigned long`, and where a
  bare `free` or `abort` would also clash with Windows `dllimport`).
  `defineTrap` omits its bare `extern void abort(void);` under `__GNUC__`
  and includes `<stdlib.h>` on other compilers.
- An instruction that nothing live uses and that has no effect is not
  written, including cyclic phi webs left without a live reader after
  llvm-cbe erases an `llvm.assume`: the comparison assumed, the values only
  that comparison read (such as an index an Enzyme gradient loads from its
  cache and assumes is not zero), and any dead phi cycle carrying them.
  A local used only as the destination of ordinary stores disappears too.
  Calls with effects still run even if they only supplied those stores.
- A phi that takes `undef` or `poison` on one edge leaves its temporary unset
  on that path. The temporary is initialized with itself, the idiom GCC and
  Clang take for a value left indeterminate on purpose, and its address is
  taken, so reading it is indeterminate rather than undefined in ISO C.
  Initializing it with zero instead silenced the warnings too, but doubled
  the machine code of the EpiNow2 gradient under both compilers: they could
  no longer choose the undefined value.
- A floating-point constant C cannot write as a number (an infinity, a NaN)
  is a union of its bits and its value, instead of bits read through a
  pointer of another type.
- An unaligned access, and an access to a local variable through another
  type, copies its bytes with `__builtin_memcpy`, instead of a packed struct
  or a pointer of the other type.
- A call through an opaque pointer recovers its function-pointer type with
  `memcpy` in an inline helper. This avoids ISO C's undefined object-to-function
  pointer cast, including the callback that frees a workspace's derivative
  pool. The supported targets give object and function pointers the same
  representation; a compile-time size check prevents an out-of-bounds copy
  on an ABI where their sizes differ. No cleanup call is removed.
- The address of a function used as a value converts to `void*` through
  `uintptr_t`: `((void*)(uintptr_t)&f)`. ISO C defines no conversion between
  a function pointer and an object pointer, but one between either and an
  integer. This covers a stored address, such as the pool's destructor that
  an Enzyme gradient with its own pool
  (`--enzyme-option=-enzyme-pool-allocations=caller`) keeps in its workspace,
  and an argument, an entry of a constant table, an alias, a `select` and a
  comparison. An externally visible function alias names the same code as
  its target. The exporter uses the compiler's `alias` attribute or, on
  Darwin, an assignment between the two Mach-O symbols.
- A boolean `and` or `or` casts its operands to `int`, and a branch on a
  comparison does not double its parentheses.
- A function that `llvm.used` or `llvm.compiler.used` keeps, as RK keeps
  digamma for Enzyme, is declared used, and a forced-inline helper that
  nothing calls is declared possibly unused.

llvm-cbe prints LLVM's phis as C variables with a temporary each: every
predecessor sets the temporary before its branch, and the phi's block copies
it into the phi's variable. LLVM's `-O2` pipeline turns the cache pointers of
an Enzyme tape into phis at every exit and loop of a gradient, so in EpiNow2's
two-program export 450,956 such copies made 45 MB of its 60 MB of C.
`llvm-cbe-phi-coalescing.patch` prints a phi without its temporary where it
can:

- A phi whose defined incoming values are all one value reads that value at
  the start of its block.
- A phi shares one variable with its incoming instructions when no two of
  them, nor of the values already sharing with any of them, are live at once
  (Boissinot et al., CGO 2009), keeping a two-statement `insertelement` or
  `insertvalue` separate from any value read only in its element/field
  update from a different base operand. When an `insertelement`,
  `insertvalue`, or zero-index `getelementptr` shares its variable with its
  base operand, the redundant whole-value self-assignment is omitted. On an
  edge where the phi takes a constant or an argument, the edge sets that
  variable.

The export's C then takes 30.8 MB (gzip -9 1.98 MB instead of 3.73 MB). GCC
compiles it in the same time with 15% less memory, to the same machine code
size, and it computes the same bits at every point checked.

llvm-cbe holds a vector of integers in a struct of unsigned C integers, and
upstream's helpers computed the signed vector operations on those: in
`<2 x i64>`, `sdiv` of -7 by 2 gave 9223372036854775804 where LLVM gives -3,
`srem` and `ashr` were as wrong, and so were the signed comparisons. A vector
`sext` zero-extended its elements, `sitofp` made a negative element a large
positive number, and `fptosi` converted a negative value to an unsigned
integer, which C leaves undefined. `llvm-cbe-signed-vectors.patch` reads each
element of these as the signed C integer of its width, as the scalar forms
do, and compares a vector of pointers as integers, as the scalar comparison
does.

An `i1` is stored as a byte containing 0 or 1. Its signed values are 0 and
-1, so `true` precedes `false` in a signed comparison. For scalars and
vectors, `llvm-cbe-signed-i1.patch` reverses the ordering predicate on the
stored bits. For `sitofp` it negates the bit as an integer before converting
it to floating point, preserving positive zero. For `fptosi` it converts to
a signed integer before taking the low bit, so a value such as -1.0 never
converts directly to an unsigned byte.

Upstream llvm-cbe printed a `double` or `float` constant without a fraction as
an integer. `-0.0` became `-0`, which C reads as the integer zero, so a
negative zero was returned, added, stored and selected as +0.0, and a
`double` such as `1.0` passed to a variadic function was an `int`. It printed
a `float` constant as the shortest decimal that reads back as that float but
without a suffix, so C read a double, and a `float` compared with it, which
the C compares in `double`, was compared with another value: `x == 0.1f` was
false for the float nearest 0.1. `llvm-cbe-fp-constants.patch` writes every
finite constant as a floating constant of its own type (`-0.0`, `1.0`,
`0.100000001f`). In EpiNow2's export it changes nothing but this text, and
the results are the same bits.

llvm-cbe writes the functions first and prints what they use before them: a
typedef for each call through a pointer, the structs, arrays and vectors, and
a helper for each vector operation. Upstream printed the typedefs in the hash
order of the calls' addresses and the rest in the order of the types'
addresses, so the order followed the exporter's heap, and the same
`optimized.ll` gave a different `kernel.c` from run to run: under
address-space randomization, with another malloc configuration, or with one
more environment variable. `vendor.py --verify-against` then reported a
regeneration as differing. `llvm-cbe-print-order.patch` prints each in the
order in which the functions first use it, so the C depends only on the
module. It moves lines and changes nothing else.

A `getelementptr` whose pointer or an index is a vector gives a vector of
pointers, each lane the address of that lane of the operands. `opt
-passes=default<O2>` makes such addresses where it forms two loads together,
as in pocketfft's real radix passes, so every source that transforms has them.
Upstream llvm-cbe exported only a scalar pointer with one vector index, and
wrote a vector of pointers as a cast of the whole vector, which no C compiler
accepts (`cannot convert to a pointer type`). `llvm-cbe-vector-gep.patch`
writes each lane as the scalar address of that lane of every vector operand,
struct fields and array indices included, and refuses a scalable vector.

For Clang C compilation or C23, apply the accompanying
`llvm-cbe-compat.patch` to that CBE revision, then `llvm-cbe-freeze.patch`,
`llvm-cbe-bit-counts.patch`, `llvm-cbe-int-widths.patch`,
`llvm-cbe-bool-vectors.patch`, `llvm-cbe-aggregate-chains.patch`,
`llvm-cbe-fpclass.patch`, `llvm-cbe-lowered-prototypes.patch`,
`llvm-cbe-thread-locals.patch`, `llvm-cbe-int128.patch`,
`llvm-cbe-warnings.patch`, `llvm-cbe-signed-vectors.patch`,
`llvm-cbe-signed-i1.patch`, `llvm-cbe-fp-constants.patch` and
`llvm-cbe-print-order.patch` in any order,
then `llvm-cbe-phi-coalescing.patch`, which needs the compat, freeze,
aggregate-chain and warnings patches, then `llvm-cbe-vector-gep.patch`, and
rebuild. The reduced
regression `check_cbe_compat.sh` checks allocation attributes, local inline
linkage, integer-to-boolean truncation, `freeze`, the bit counts, vectors of
`i1`, `insertvalue` chains, floating-point class tests, calls after lowered
intrinsics, structs passed through pointers, whole-vector selects,
thread-local and linkonce variables in two linked files and five threads,
128-bit integers, also with `__LP64__` undefined, signed operations on
scalar and vector `i1` and vectors of `i8` to `i64`, also under an
undefined-behaviour sanitizer, and the floating-point constants,
negative zero included, bit for bit,
against LLVM's own code, and the stack frame of a chain. It checks that
declarations come in the order the functions first use them, and that a
module gives the same C in every run, and that a `getelementptr` over vectors
of pointers or with vector indices gives the addresses LLVM's own code gives. It compiles the
128-bit integers for 64-bit Windows too, with MinGW's and MSVC's conventions.
It also checks that C holding each form `llvm-cbe-warnings.patch` changes
compiles without a warning under `-Wall -pedantic` on the host compilers and
for Clang's `arm64-apple-darwin`, `x86_64-apple-darwin`,
`x86_64-w64-windows-gnu` and `aarch64-linux-gnu` targets, and that phis read
their value or share a variable where they can and compute what LLVM computes,
also where sharing would be wrong.
Details, limits and
tested compilers are recorded in `llvm-cbe-compat.txt`.

Generated C must be compiled and numerically tested independently. CBE erases
pointer types and signedness in exported declarations; a small C adapter can
provide the intended typed ABI using declarations matching the raw generated
functions. `--define NAME=RAW_NAME` can rename entry points before LLVM emission
to leave their public names available for that adapter.

LLVM integers can have any width, and LLVM creates widths such as `i24` or
`i48` itself, for example for a bit field or a table of small constants. The
exporter computes an integer that is not 8, 16, 32, 64 or 128 bits wide
wrongly, without a diagnostic, unless `llvm-cbe-int-widths.patch` is applied
after `llvm-cbe-compat.patch`. With it such integers compute what LLVM
computes, and so do the integer intrinsics for absolute value, saturating
arithmetic, arithmetic with overflow, bit reversal and funnel shifts at every
width. `check_cbe_int_widths.sh` compares the exported C of a generated module
with LLVM's own code for it. What stays refused, and the evidence, is recorded
in `llvm-cbe-int-widths.txt`.

Source export does not establish cross-platform portability. In particular,
C++ standard-library layouts, exception handling, and runtime symbols cannot
be assumed portable after LLVM lowering. Keep runtime dimensions and numerical
configuration in the supplied inputs, preserve lazy/error behavior before AD,
and compare values, ordinary reverse gradients, storage ownership and error
paths after rebuilding the generated C with each target compiler.

The C keeps the data layout of the target Clang compiled for, the host: on
x86_64, 64-bit pointers and sizes, little-endian byte order and x86_64's field
offsets. A target with another layout, such as wasm32, needs IR compiled for
it: `--target`, [below](#webassembly), writes such a target's object instead
of C. `long double` differs even between
64-bit little-endian targets: binary64 on Apple Silicon and with MSVC, x87
extended precision on x86 Linux, binary128 on Linux aarch64. llvm-cbe writes
long double constants in the producer's byte layout and leaves the C function
suffix of its `trunc`, `fabs` and other helpers for these types unset; the
build tested called `truncf` and `fabsf`. The driver therefore refuses IR that
uses `x86_fp80`, `fp128` or `ppc_fp128`, naming the functions that do, and
`check_export_long_double.py` checks that refusal. `cpp_source` emits no
`long double` arithmetic from RK 0.1.539, except in a source that transforms
(`rfft`, `fft`, …) from 0.1.609 until 0.1.622, from which the inline header
divides pocketfft's twiddle angle in `double` rather than `long double`.

`aggregate.jl` exercises the portable record interface through this exporter:

```sh
RK_CPP_ENZYME_PLUGIN=/path/to/LLVMEnzyme-21.so \
RK_CPP_CBE=/path/to/llvm-cbe \
julia --project=/path/to/rk-consumer-env benchmark/cpp_export/aggregate.jl /new/artifact/directory
```

It uses the public deterministic fixtures in `test/fixtures/cpp_aggregate_*`,
compiles the caller and exported implementation separately as C11, and checks
nested tuples, named tuples, matrix storage, runtime extents, aliases, output
queries and failure atomicity. Ordinary Enzyme reverse through the aggregate
call is compared with native Julia's ordinary reverse for empty, singleton
and longer inputs, with active and inactive branches. `c-checks.txt` and the
exporter's manifest retain the outputs and tool provenance. This is a compiler
acceptance harness, not a downstream algorithm or performance benchmark.

For an independent primal check, append `--primal-only`. It still runs the
maintained exporter and all C ABI assertions, but makes no derivative claim.
The default requires both ordinary reverse routes and needs an Enzyme plugin
built from native `2d4e6132` or later. With `fb66e8f3`, the aggregate reverse
check stopped in type analysis at the output-record `ptrtoint`; the isolated
backend-only regression and exact replay commands are in
[repro_cpp_aggregate_pointer.md](../repro_cpp_aggregate_pointer.md). The
passing run with native `8778f07b` is recorded in
[aggregate_acceptance.md](aggregate_acceptance.md).

## WebAssembly

`--target wasm32-wasip1 --sysroot DIR` compiles the translation unit for
WebAssembly and writes the object `kernel.o` in place of C. It runs the
commands above with the target and the sysroot added: preprocessing, LLVM IR,
the Enzyme pass and `default<O2>`. Clang then generates `kernel.o` from
`optimized.ll`. The directory keeps the same IR, logs, `commands.json`,
`kernel.h` and `manifest.json`, which also names the target and the sysroot.
No llvm-cbe runs, so `--cbe` is refused, and the long double refusal, which
concerns C, does not apply. `kernel.o` keeps wasm32's own data layout:
32-bit pointers and `size_t`.

The target compiles with WebAssembly's fixed-width SIMD, whose 128-bit
instructions work on two doubles at once: the three Clang calls pass
`-msimd128`. Every function then carries the `simd128` target feature, so the
`default<O2>` after the Enzyme pass vectorises loops, the derivative's
included. The first two calls keep `-fno-vectorize -fno-slp-vectorize`, so
the Enzyme pass still receives scalar IR. The value entry of EpiNow2's London
model at t = 761, for example, takes 0.70 to 0.74 times as long in Node as
without SIMD, and agrees with the native library to within 1e-13 either way.
That model had one GP basis function a day, 760 in all, not EpiNow2's default
of 134; the default was not measured.
Such a module runs in Chrome and Edge 91 or later, Firefox 89, Safari 16.4
and Node 16.4. An engine without fixed-width SIMD refuses it at
`WebAssembly.compile` with a validation error; it never computes with it. For
such an engine, `--no-simd` compiles with `-mno-simd128` instead. The
manifest records the choice as `"simd128": true` or `false`. Relaxed SIMD
(`-mrelaxed-simd`), a later extension that Safari does not run, stays off
either way.

The sysroot is wasi-sdk 34's. It holds one libc++ per exception model, under
`include/wasm32-wasip1/noeh/c++/v1` and `include/wasm32-wasip1/eh/c++/v1`,
where Clang 21 does not look. The driver therefore passes `-nostdinc++`, the
`noeh` headers and `-fno-exceptions`; RK's emitted kernels throw nothing.

Enzyme grows its reverse-pass caches with `realloc`. Enzyme up to `d446e665`
declares it as `realloc(ptr, i64)` whatever the target, and wasm-ld turns
every call through that declaration into a trap, because wasm32's `realloc`
takes an `i32`. The driver refuses IR that declares or calls `malloc`,
`calloc`, `realloc` or `aligned_alloc` with an integer of another width than
the target's pointers. When the Enzyme pass introduced such a call, the
message names the plugin. Enzyme `bd648461` and later declare `realloc` with
wasm32's `size_t`.

`--link NAME` also links the module `NAME` in the output directory, with
`wasm-ld` or the linker that `--wasm-ld` names. The module has no entry point
(`--no-entry`): JavaScript calls its exports. Its inputs are `kernel.o`,
the driver's `operator-new.o` (below) and then each `--link-input` file, an
object or a library, in the order given:
where a math library and libc both define a function, the one named first
provides it. `--export
SYMBOL` exports a symbol, and `--link-flag` passes any other linker argument,
written with `=` because it starts with a dash. Apart from `operator-new.o`,
the driver chooses none of these: the caller compiles its own C, such as the
code that reads its data and calls the entry points, for the same target and
sysroot, and names every library, such as the math library, compiler-rt
builtins and wasi-libc. The manifest records each link input's path and SHA-256, checked again after the
link, the exports, the flags and the module's digest. wasm-ld prints nothing
on a clean link; the driver repeats any warning it gives. wasm-ld also writes
`NAME` into the module's `name` section, so the same inputs give the same
bytes only under the same `NAME`. The manifest's `link.imports` lists what
the module imports, each as `module.name`, in the module's order: a host
instantiates a module whose list is empty with `{}`.

Two parts of the target keep a module that calls Eigen, such as one with the
target's default matrix-vector products (`--matvec eigen`), free of imports
(RK 0.2.92); without either, it imports `fd_write`, `fd_seek`, `fd_close` and
`clock_time_get` from `wasi_snapshot_preview1`, for libc's stdio:

- The target compiles with `EIGEN_NO_DEBUG`, Eigen's switch for its
  assertions, unless a `--define` names it already. An assertion's failure
  handler, libc's `__assert_fail`, writes to standard error. RK's runtime
  checks every size it passes Eigen and returns the status of Julia's error,
  so the assertions cannot fail on its calls. A source that wants them back
  writes `#undef EIGEN_NO_DEBUG` before it includes Eigen.
- The driver writes `operator-new.cpp` and its object `operator-new.o`, a
  weak global `operator new` that allocates with `malloc` and traps where
  that fails. Eigen calls `operator new` only where an allocation failed, for
  a size no allocation can have; `noeh/libc++abi.a`'s writes a message to
  standard error there before it aborts. The module therefore needs no
  libc++abi for Eigen, and one given as a `--link-input` provides no
  `operator new`. A `--link-input` object that defines `operator new`
  replaces the driver's; a library member does not.

A module of RK's entries with Eigen's matrix-vector products and libc
imports nothing, as with `--matvec loop`.

```sh
python3 benchmark/cpp_export/export.py model.cpp /scratch/new-export \
  --clang /usr/lib/llvm-21/bin/clang++ \
  --opt /usr/lib/llvm-21/bin/opt \
  --enzyme /path/to/LLVMEnzyme-21.so \
  --target wasm32-wasip1 --sysroot /path/to/wasi-sysroot-34.0 \
  --link model.wasm --wasm-ld /usr/lib/llvm-21/bin/wasm-ld \
  --link-input caller.o --link-input /path/to/libopenlibm.a \
  --link-input /path/to/wasi-sysroot-34.0/lib/wasm32-wasip1/libc.a \
  --export model_gradient --export malloc --export free \
  --link-flag=-zstack-size=8388608
```

`check_export_wasm32.py` checks the size type test on LLVM IR text, the
reader of a module's imports on modules it writes, and the option
combinations the driver refuses. Given Clang, opt, an Enzyme plugin, the
sysroot, wasm-ld, llvm-objdump and Node, it also exports two toy gradients,
links them with wasi-libc, and compares their values and gradients in Node
with references: one whose loop grows Enzyme's cache with `realloc`, and a
61 × 61 column-major matrix-vector product. It exports them twice. With SIMD,
the IR the Enzyme pass reads and writes must hold no `<2 x double>`, and the
module must contain `f64x2` instructions; with `--no-simd`, the module must
contain no SIMD instruction. With `--eigen` naming Eigen's headers, it links
Eigen's matrix-vector products, in the shape RK emits them, with
`noeh/libc++abi.a` and libc: the module must import nothing and compute both
products. Two controls must import `fd_write`: an export that takes Eigen's
assertions back, and the default's `kernel.o` linked with libc++abi's
`operator new` in place of the driver's. Each manifest's `link.imports` must
equal what Node reads. With `--refused-enzyme` naming a plugin that declares
`realloc(ptr, i64)`, it checks that the export refuses it:

```sh
python3 benchmark/cpp_export/check_export_wasm32.py \
  --clang clang++-21 --opt opt-21 --enzyme /path/to/LLVMEnzyme-21.so \
  --sysroot /path/to/wasi-sysroot-34.0 --wasm-ld wasm-ld-21 \
  --objdump llvm-objdump-21 --node node --eigen /path/to/eigen3 \
  --refused-enzyme /path/to/LLVMEnzyme-21-d446e665.so
```
