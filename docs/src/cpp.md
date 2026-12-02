# C++ source

Use `cpp_source` to emit a complete C++17 translation unit for one scalar or
vector query. Julia generates the source; a C++ compiler builds the resulting
numerical function. The source string includes its runtime helpers.

Immediate recipe closures carry an inlining attribute on GCC, Clang and
compatible frontends so their numerical bodies are visible together before
ordinary Enzyme differentiation. On other frontends the hint expands to nothing.
The exported ABI, runtime loops, bounds checks and error handling are preserved.

## Emit a recurrence

This graph produces a trajectory and its sum. The scan length comes from the
input vector on each call.

```@example cpp
using ReactiveKernels

@kernel exported_recurrence(x::Vector{Float64}, decay::Float64) = begin
    trajectory = scan(x; init=0.0) do previous, observation
        current = decay * previous + observation
        (current, current)
    end
    total = sum(trajectory)
    return total
end

scalar_source = cpp_source(exported_recurrence;
    have=(:x, :decay), want=:total, name=:recurrence_total)
vector_source = cpp_source(exported_recurrence;
    have=(:x, :decay), want=:trajectory, name=:recurrence_values)

native = prepare(exported_recurrence; want=:total)
@assert native([1.0, 2.0, 3.0], 0.5) == 7.75
(; native_total=native([1.0, 2.0, 3.0], 0.5),
   scalar_bytes=ncodeunits(scalar_source), vector_bytes=ncodeunits(vector_source))
```

Input annotations supply concrete types. For untyped ports, pass
`types=(; x=Vector{Float64}, decay=Float64)`, or a tuple of types in HAVE order.
An existing `Plan` can also be passed to `cpp_source`. `name` selects the C-linkage
function name and must be a valid C identifier.

The source text depends only on the plan and these arguments: the same plan
emits the same bytes in any Julia process, whatever was built there earlier, so
a hash of the source identifies it. Names the program generates are numbered in
the order they are emitted.

Declared argument types remain contracts, including unused arguments of a
selected child call. The emitter proves these checks from the concrete ABI
and operation types; `types=` does not override an authored declaration.
A mismatching type raises `CppEmissionError` rather than inserting a conversion.
Runtime-failing authored type checks and arbitrary `input_check!` callbacks
are not translated yet.
Typed local assignments perform the declared conversion. `let` and loop-local
bindings keep their scopes; an assignment expression returns its original right
hand side. Locals bound only inside separate statement branches, and declarations
in a `while` condition, remain unsupported.

## Call the compiled function

The following authored C++ host program declares the exported interfaces,
checks both queries and catches exceptions before returning to its caller.
It compiles the complete source strings above without editing them. This
example requires a C++17 compiler named `c++` on the build host.

```@example cpp
host_source = raw"""
#include <cstdint>
#include <exception>
extern "C" double recurrence_total(const double*, int64_t, double);
extern "C" int64_t recurrence_values(const double*, int64_t, double, double*, int64_t);
int main() {
    const double x[] = {1.0, 2.0, 3.0};
    try {
        if (recurrence_total(x, 3, 0.5) != 7.75) return 1;
        if (recurrence_total(nullptr, 0, 0.5) != 0.0) return 2;
        if (recurrence_values(x, 3, 0.5, nullptr, 0) != 3) return 3;
        double values[3];
        if (recurrence_values(x, 3, 0.5, values, 3) != 3) return 4;
        if (values[0] != 1.0 || values[1] != 2.5 || values[2] != 4.25) return 5;
        return 0;
    } catch (const std::exception&) {
        return 6;
    }
}
"""
compiler = Sys.which("c++")
compiler === nothing && error("this example requires a C++17 compiler")
mktempdir() do directory
    generated = joinpath(directory, "recurrence.cpp")
    host = joinpath(directory, "host.cpp")
    executable = joinpath(directory, "recurrence")
    write(generated, scalar_source * "\n" * vector_source)
    write(host, host_source)
    run(`$compiler -std=c++17 $generated $host -o $executable`)
    run(`$executable`)
end
(; compiled=true, scalar_and_vector_queries_agree=true)
```

The interface follows the selected HAVE order:

| Julia value | Exported interface |
| --- | --- |
| Scalar input | A scalar argument of its corresponding C++ type |
| `Vector{T}` input | `const T*` followed by its `int64_t` length |
| Scalar WANT | The function returns its scalar value |
| Vector WANT | Append `T*` output storage and `int64_t` capacity; the function returns the written length |

Scalar types are `Float64`, `Float32`, `Int64`, `Int32` and `Bool`. Vector inputs
use contiguous, one-based storage; their data is borrowed for the call.
The caller owns vector output storage. A null output pointer with zero capacity
queries the length without copying; it still evaluates the graph and can fail.

Input lengths, prior settings and numerical configuration stay runtime inputs.
Changing a vector's length changes the loop iterations, not the emitted source.
Expose captured or bound numerical data as HAVE inputs.

## Supported source and errors

The initial emitter reads recipe source recorded by `@kernel` and
`@traceable` helper bodies. Supported recipes can use scalar arithmetic and
math, unit-range `for` loops, `while` loops, lazy branches, numerical tuples,
fresh vector storage, explicit copies, reductions, plates and scans. Scans support scalar or numerical-tuple
carries and numerical history storage. Empty sequences execute no cell or step.
See [Sequential recurrences](scan.md) for the authored scan contract.

Construct and call a law or other method-bearing kernel inside a lazy branch
or loop: `acc += normal(mu, sigma).cdf(x[i])`. A kernel whose loop makes this
call can itself run inside another kernel's loop. Each
loop keeps its runtime bounds, and a lazy endpoint branch runs only its
selected arm.

`LogExpFunctions.log1mexp(x)`, `log(1 - exp(x))`, translates to the library's
own lazy choice between `log1p(-exp(x))` below `x = log(1/2)` and
`log(-expm1(x))` from there on, so it keeps its relative accuracy near
`x = 0` and far below it. Differentiating the emitted code differentiates only
the selected form.

Scalar `ifelse` evaluates its condition and both value operands in source order
before selecting a result. Its value operands must have the same supported
scalar numerical type. Unlike a lazy `if`, an invalid unused operand still
raises an error. Scalar `float` preserves `Float32` and converts integers to
`Float64`. Typed `floor(T, x)` and `ceil(T, x)` round then perform checked
integer conversion.
Scalar `zero`, `one` and `floatmax` use the operand's type while retaining
evaluation of an instance argument. Recorded helpers can provide fixed
algorithm literals; numerical model settings still belong in runtime HAVEs.

With SpecialFunctions loaded, `loggamma`, `erf` and `erfc` of a floating-point
operand translate to the C++ standard library's `lgamma`, `erf` and `erfc`.
`gamma_inc(a, z)` of two `Float64` operands has no library counterpart; it
emits ReactiveKernels' own lower series and upper continued fraction as
runtime loops. Static Enzyme uses generated adapters for the owned tail rules,
whose joint cuts carry the shape partial through the value loop. Its
values agree with SpecialFunctions to rounding rather than bit for bit, and a
negative operand or the point (0, 0) is a math domain error.

`besselix(nu, x)`, the scaled modified Bessel function `exp(-x) I_nu(x)`, of
a `Float64` argument and a `Float64` or integer order emits ReactiveKernels'
own algorithm as well: a power series, Debye's uniform expansion in large
order and a downward recurrence, the algorithm `jax_source` uses. The C++
standard library's `std::cyl_bessel_i` has no scaled form, so it overflows
above an argument of about 713, and it is not available in every standard
library. An AD compiler differentiates the emitted code in the argument; the
order is data. Values agree with SpecialFunctions to rounding. A negative or
infinite order or argument is a math domain error, and a NaN operand gives
NaN. `besseli` is not translated; where the unscaled value cannot overflow,
write `exp(x) * besselix(nu, x)`. Other SpecialFunctions functions, such as
`erfcx`, are not translated yet.

`digamma(::Float64)` translates through Boost.Math's
`<boost/math/special_functions/digamma.hpp>`. This includes calls in the
derivative graph of an owned normalization rule. The generated source needs
Boost headers on the C++ compiler's include path and carries their license
notice; the exported C retains that notice. Its special values and pole signs
follow SpecialFunctions. Negative infinity is a math domain error.

Owned scalar-result derivative rules emit their primal and graph-derived
static Enzyme reverse registrations in both runtimes. An explicit LLVM `opt`
pipeline must run `preserve-nvvm,enzyme`; running `enzyme` alone ignores the
registrations. The [derivative-rule guide](manual-derivative-rules.md) lists
the supported types and current limitations. Compilation without Enzyme
evaluates the primal as usual.

An external AD compiler can introduce additional math-library symbols. For
example, ordinary Enzyme reverse differentiation of an active `loggamma`
call emits `digamma`; an R host can bind it to Rmath's `Rf_digamma`. Source
emission does not bind that external symbol; this is separate from translating
a `digamma` call present in the authored graph.

Default runtime checks throw C++ exceptions for invalid input shapes, indices,
domains or result capacities. Catch these in a C++ host wrapper before crossing
a foreign-function boundary such as Julia `ccall` or R `.Call`. C linkage alone
does not catch exceptions. Checks inside an inactive branch remain inactive.

Unsupported source raises `CppEmissionError` with recipe context. Both runtimes
reject matrix or noncontiguous input layouts, multiple WANTs in one function,
runtime callable arguments, dynamic tuple-field indices, named-column scan
history and stepped ranges. Tuple indexing requires a literal field number.
The default runtime also rejects owned-array alias assignment, array-valued
tuple fields or scan carries, and Boolean scan history. Writes to borrowed
inputs are rejected. Native Julia support for an operation does not establish
support in this emitter.

## Portable status interface

Select `runtime=:portable` to return an integer status and write successful
results through output pointers. This mode still emits C++17 source. Its
runtime uses explicit error propagation and call-owned storage; the numerical
function does not throw C++ exceptions.

| WANT | Additional arguments | Return value |
| --- | --- | --- |
| Scalar `T` | `T* result` | Integer status |
| Vector with elements `T` | `T* result, int64_t capacity, int64_t* length` | Integer status |

A status of zero means success. On failure, output storage and the length
output are unchanged. The vector length query uses null result and zero
capacity with a valid length pointer. As in the default mode, it evaluates
the graph.

| Status | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Invalid input or incompatible shapes |
| 2 | Invalid allocation length |
| 3 | Index out of bounds |
| 4 | Math domain error |
| 5 | Native allocation failed |
| 6 | Insufficient output capacity |
| 7 | Inexact integer conversion |
| 8 | Range or allocation-size overflow |
| 9 | An [ODE solve](cpp-ode.md) failed |

This example checks an inactive invalid access, two selected errors, recovery
after a failed call, and the vector output interface. It compiles with C++
exceptions disabled.

```@example cpp
@kernel guarded_export(x::Vector{Float64}, active::Bool) = begin
    value = active ? log(x[1]) : 0.0
    return value
end
portable_scalar = cpp_source(guarded_export;
    want=:value, name=:guarded_value, runtime=:portable)
portable_vector = cpp_source(exported_recurrence;
    want=:trajectory, name=:portable_values, runtime=:portable)
portable_host = raw"""
#include <cstdint>
extern "C" int guarded_value(const double*, int64_t, bool, double*);
extern "C" int portable_values(const double*, int64_t, double, double*, int64_t, int64_t*);
int main() {
    double value = 99.0;
    if (guarded_value(nullptr, 0, false, &value) != 0 || value != 0.0) return 1;
    value = 99.0;
    if (guarded_value(nullptr, 0, true, &value) != 3 || value != 99.0) return 2;
    const double negative[] = {-1.0};
    if (guarded_value(negative, 1, true, &value) != 4 || value != 99.0) return 3;
    const double x[] = {1.0, 2.0, 3.0};
    if (guarded_value(x, 3, true, &value) != 0 || value != 0.0) return 4;
    int64_t length = -1;
    double values[] = {99.0, 99.0, 99.0};
    if (portable_values(x, 3, 0.5, values, 2, &length) != 6) return 5;
    if (length != -1 || values[0] != 99.0) return 6;
    if (portable_values(x, 3, 0.5, nullptr, 0, &length) != 0 || length != 3) return 7;
    if (portable_values(x, 3, 0.5, values, 3, &length) != 0) return 8;
    return values[0] == 1.0 && values[1] == 2.5 && values[2] == 4.25 ? 0 : 9;
}
"""
mktempdir() do directory
    generated = joinpath(directory, "portable.cpp")
    host = joinpath(directory, "host.cpp")
    executable = joinpath(directory, "portable")
    write(generated, portable_scalar * "\n" * portable_vector)
    write(host, portable_host)
    run(`$compiler -std=c++17 -fno-exceptions $generated $host -o $executable`)
    run(`$executable`)
end
(; portable_statuses_checked=true, outputs_preserved_on_error=true)
```

Portable local owned arrays preserve aliases; `copy` allocates independent
storage. Their allocations are released when the call returns, including an
error return. Temporaries are retained until then, so allocation-heavy loops
can increase peak memory. Scalar-element array scan carries are supported;
owned buffers of tuples or nested arrays are rejected because their object
lifetimes need additional lowering. Borrowed arrays remain read-only.

The status contract describes the emitted primal. It does not establish how
an external AD tool handles failure of its own shadow or tape allocations.

See [C++ ODE solves](cpp-ode.md) for `rk_ode_rk45_tol`.

`cpp_source` emits the primal computation. It does not compile a library,
produce gradients or establish support in an external Enzyme/LLVM-CBE pipeline.
Differentiate the emitted numerical function through the target's ordinary AD
integration, and verify its values, gradients, errors and ownership for the
intended graph. The [prepared differentiation guide](automatic-differentiation.md)
covers Julia's separate preparation interface.
