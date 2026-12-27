# Aggregate C records

With `runtime=:portable`, a tuple, matrix, nested array, complex value,
`Vector{String}` input or multiple WANTs select a record interface:
`int name(const name_inputs* inputs, name_outputs* outputs)`.
Numerical scalar/vector-only calls keep the signatures in [C++ source](cpp.md). Use
`cpp_header(source)` for the matching C header, or
`cpp_header(spec; kwargs...)` with the same options as `cpp_source`. With one
scalar WANT, `gradient` adds an entry that takes the same input record
([C++ gradient entries](cpp-gradient.md#Record-inputs)). The default runtime
[returns one tuple](cpp-shared-arrays.md#Return-a-tuple) this way too.

```@example cppaggregate
using ReactiveKernels, ReactiveKernelsCpp

@kernel pair_export(pair::Tuple{Float64,Vector{Float64}}) = begin
    result = (pair[1] + sum(pair[2]), copy(pair[2]))
end
pair_source = cpp_source(pair_export; want=:result, name=:pair_value, runtime=:portable)
pair_header = cpp_header(pair_source)
print(pair_header)
```

Record fields follow HAVE/WANT order. Their names use an `rk_` prefix;
unsupported identifier characters become `_`, with numbered suffixes to resolve
collisions. Tuple fields are `item_1`, `item_2`, and so on. Named tuples retain
their names with the same `rk_` prefix. The emitted header is authoritative.
Empty tuples and `nothing` have a reserved byte that carries no Julia value.

`ComplexF32` and `ComplexF64` cross as a record with `rk_re` and `rk_im`
scalar fields. A vector of either type has the same two fields, each a real
vector record. Both component lengths must match; a mismatch returns status 1.
The call converts these components into its own temporary complex storage,
while retaining the input's read-only semantics. It makes no assumption about
the C caller's complex layout. Gradient entries still take active real scalar
or vector ports; author real and imaginary inputs separately when both are active.

A unit range inside a record, or supplied as a HAVE, crosses as `rk_first`
and `rk_last` endpoints. This permits a retained numerical preparation record
to be passed to another cut without expanding its ranges into arrays. The
endpoints have the range's element type: `Int64`, `Int32`, `UInt64` or
`UInt32`. A `UInt64` endpoint above `typemax(Int64)` is status 7 (0.2.144 and
later). A `Base.OneTo` crosses the same way (0.2.158 and later): its `rk_first`
is 1 and its `rk_last` is not negative, and other endpoints return status 1. A
top-level unit-range WANT keeps the vector result described below.

| Array record | Fields, in order |
| --- | --- |
| Input vector | `const T* data`, `int64_t length` |
| Input matrix | `const T* data`, `int64_t rows`, `int64_t cols` |
| Output vector | `T* data`, `int64_t capacity`, `int64_t length` |
| Output matrix | `T* data`, `int64_t capacity`, `int64_t rows`, `int64_t cols` |

Matrices are dense and column-major. An output unit range of integers, such
as `1:n`, is an output vector of its elements (ReactiveKernels 0.1.555 and
later), as a one-output entry returns it. Capacity counts elements. Initialize each
output array's data pointer and capacity; the call writes scalar values and
array dimensions on success. A null data pointer with zero capacity queries that
field's dimensions while still evaluating the graph. Other fields may supply
buffers in the same call. The input/output record pointers themselves must be
non-null, even when a record contains no numerical fields.

Input arrays can themselves contain dense vectors, matrices, tuples or named
tuples whose leaves are numerical. For example, a `Vector{Vector{Int64}}`
is a pointer to a contiguous array of `{const int64_t* data; int64_t length;}`
records, followed by its outer length. Each inner array keeps its own length,
so ragged rows, empty rows and an empty outer array use the same source.
Matrices of records use column-major descriptor storage. The call borrows
the numerical buffers and constructs its internal handles for the duration
of the call; callers keep every descriptor and numerical buffer alive until
it returns. Negative extents, overflowing extents and null pointers for
nonempty arrays return status 1 at every level.

For `Vector{String}`, the outer length counts labels. Each label has a
`const uint8_t* data` and an `int64_t length` in bytes. The call borrows
both the records and the bytes. Labels can share storage, contain zero
bytes or use a null pointer when empty. String results are unsupported.
Compare labels with other inputs or string literals. Portable interpolation
retains only the error message template, so the emitter rejects its use
as a search key or comparison operand.

```@example cppaggregate
@kernel group_count(g::Vector{String}) = n = length(sort(unique(g)))
entry = cpp_entry(group_count; have=(:g,), want=:n, name=:gc_labels)
print(cpp_header(entry))
```

This C call counts two groups in `["z", "a", "z"]`. Pointing
`labels[2].data` at `bytes + 2` gives three on the next call.

```c
const uint8_t bytes[] = {'z', 'a', 'b'};
gc_labels_inputs_rk_g_element labels[] = {{bytes, 1}, {bytes + 1, 1}, {bytes, 1}};
gc_labels_inputs inputs = {{labels, 3}};
gc_labels_outputs outputs;
int status = gc_labels(&inputs, &outputs);
/* On success, outputs.rk_n == 2. */
```

A categorical column of text crosses as this record too
([C++ categorical columns](cpp-categorical.md), 0.2.115).

Numerical `StepRange`, `StepRangeLen` and `LinRange` inputs use the input-vector
record too: pass their element values in a contiguous buffer. This is entry
serialization; the Julia model and its bound range remain unchanged. The R and
JavaScript bindings accept the same numerical sequences as for vector inputs.
Lengths and values remain runtime inputs, including ranges nested in records.

Nested array inputs are constant descriptor pointers for ordinary Enzyme reverse.
Active Float32/Float64 scalars or vectors can accompany them; the primal
reconstructs borrowed handles in runtime loops.
Static reverse needs libEnzyme `f9225657` or later where those handles share
the call's storage with arrays it allocates, as in a model's plates: earlier
builds stop with `Mismatched activity` at the handle store (`benchmark/cpp_rw`).

The caller owns every persistent buffer. All destinations are validated before
any output is published. A failed call leaves every scalar, dimension and buffer
unchanged. Output buffers may reuse input storage: an array result that reads
an input is copied before any output is written when an output buffer overlaps
that input, so exchanging two input buffers is safe. A result that reads an
input no output buffer overlaps is published straight from the input, and one
whose output buffer is the input it returns is left in place, unwritten
(0.1.663 and later). A row of a nested input counts as an input here
(0.1.672 and later). An array result the call allocated is published from that
storage without another copy (0.1.543 and later). Output buffers
must not overlap each other or the output record; conflicting destinations
cannot represent independent results and return status 1. This restriction does
not prohibit input aliases. Invalid capacities return status 6. The output
record itself must not overlap an input array, including nested numerical
buffers and descriptor arrays: the call writes the record
through a `__restrict` pointer, and an input that holds it returns status 1
(0.1.595 and later).

```@example cppaggregate
pair_host = raw"""
#include "pair.h"
int main(void) {
    double x[] = {1.0, 2.0};
    pair_value_inputs inputs = {{3.0, {x, 2}}};
    pair_value_outputs outputs = {0};
    outputs.rk_result.item_2.data = x;
    outputs.rk_result.item_2.capacity = 2;
    if (pair_value(&inputs, &outputs) != 0) return 1;
    return outputs.rk_result.item_1 == 6.0 &&
        outputs.rk_result.item_2.length == 2 && x[1] == 2.0 ? 0 : 2;
}
"""
mktempdir() do directory
    write(joinpath(directory, "pair.cpp"), pair_source)
    write(joinpath(directory, "pair.h"), pair_header)
    write(joinpath(directory, "host.c"), pair_host)
    compiler = Sys.which("c++")
    compiler === nothing && error("this example requires a C++17 compiler")
    cc = Sys.which("cc")
    cc === nothing && error("this example requires a C compiler")
    run(`$cc -std=c11 -I$directory -c $directory/host.c -o $directory/host.o`)
    run(`$compiler -std=c++17 -fno-exceptions $directory/pair.cpp $directory/host.o -o $directory/check`)
    run(`$directory/check`)
end
(; aggregate_record_checked=true)
```

## Nested results

From 0.1.689 a portable entry can return a whole nested array. For
`rows::Vector{Vector{Int64}}`, zero-initialize the output record and call
the entry once. On success, `rk_rows.length` counts rows and
`rk_rows.values.length` counts integers across all rows. For example,
`[Int[]]` needs one descriptor and zero integers. An empty outer array needs
neither. Other fields can return values in the same query.

For the next call set `rk_rows.data` to an array of the element type in
`cpp_header` and `rk_rows.capacity` to the number of descriptors it holds.
Set `rk_rows.values.data` and `rk_rows.values.capacity` to an integer buffer
and its capacity in elements. Empty buffers may remain null with capacity
zero. The entry treats the field as a query only when **all** its buffers
are null with zero capacity. A partial allocation with insufficient space
returns status 6.

On success each descriptor holds a read-only pointer into the supplied
values and its own length. A zero-length slice may have a null pointer.
For another entry, copy those pointer and length fields into its input
descriptors and keep the values alive. The generated C types have
entry-specific names. Reusing the buffers overwrites the preceding result.

This layout applies recursively to dense vectors and column-major matrices
containing arrays, tuples or named tuples with numerical leaves. Each array
field below the outer array gets a buffer in depth-first field order,
`values`, `values_2`, and so on. Intermediate buffers hold descriptors.
Each buffer length counts elements across all slices. Matrix descriptors
retain their individual row and column counts even when the product is zero.

## Storage and differentiation

Portable matrix storage supports `copy`, one- and two-index reads/writes,
`size`, and `zeros`, `ones`, or `fill` with runtime dimensions. Tuple fields
preserve their own array ownership; borrowed input fields remain read-only,
and `copy` creates writable call-owned storage. Copying an input array of
handles is shallow. Its inner numerical buffers remain borrowed.

Ordinary Enzyme reverse through the emitted record call, including its
output-overlap checks, needs native Enzyme `2d4e6132` or later. Earlier builds
stop in type analysis with `Illegal updateAnalysis` at the output record's
`ptrtoint`. With native dogfood `8778f07b` for LLVM 21, the maintained
exporter's ordinary reverse matches native Julia reverse for empty, singleton
and longer inputs on both branches
(`benchmark/cpp_export/aggregate_acceptance.md`). Keep the generated guards:
the derivative needs no activity annotations, runtime activity or custom rule.

