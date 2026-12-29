# C++ source

`cpp_source` emits a complete C++17 translation unit with runtime helpers.
The portable runtime supports tuples, matrices, nested arrays and multiple outputs.

Called bodies become `static` functions per argument signature. Enzyme closures
and small accessors carry GCC/Clang inlining hints. The
ABI, runtime loops, bounds checks and errors are preserved.

## Emit a recurrence

This graph produces a trajectory and its sum; each call's input vector determines
the scan length.

```@example cpp
using ReactiveKernels, ReactiveKernelsCpp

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
An input declared `AbstractVector{Float64}` is exported as `Vector{Float64}`
unless `types` says otherwise, and `AbstractMatrix{Float64}` as `Matrix{Float64}`.
A wider type, such as `Real`, has to be named in `types`.
An existing `Plan` can also be passed to `cpp_source`. `name` selects the C-linkage
function name and must be a valid C identifier that C++ and the headers of the
source leave free: `cpp_source` refuses `double`, `size_t` and `round`.

The same plan and arguments emit identical bytes across Julia processes,
independent of earlier emissions. Generated names follow emission order.

Declared argument types remain contracts, including unused arguments of a
selected child call. The emitter proves these checks from the concrete ABI
and operation types; `types=` does not override an authored declaration.
A mismatching type raises `CppEmissionError` rather than inserting a conversion.
Runtime-failing authored type checks and untranslated `input_check!`
callbacks refuse ([C++ translations](cpp-translations.md#Input-checks)).
Local bindings follow Julia's scopes and conversions; see
[C++ translations](cpp-translations.md#Locals).

## Call the compiled function

This host checks both queries and catches exceptions, compiling the unchanged
emissions with C++17 compiler `c++`.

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

Scalar types are `Float64`, `Float32`, `Int64`, `Int32`, `UInt64`, `UInt32`
and `Bool`. Vector inputs use contiguous, one-based storage, borrowed for the
call.
The caller owns vector output storage. A null output pointer with zero capacity
queries the length without copying; it still evaluates the graph and can fail.

Input lengths, prior settings and numerical configuration stay runtime inputs.
Changing a vector's length changes the loop iterations, not the emitted source.
Expose captured or bound numerical data as HAVE inputs.

## Supported source and errors

Source recorded by `@kernel` and `@traceable` supports scalar math,
[integer-range](cpp-functions.md#Ranges-with-a-step) `for` and `while` loops, lazy branches, numerical tuples, fresh vectors, copies,
reductions, plates and [scans](scan.md). Scans carry scalars or numerical tuples
with numerical history; empty sequences execute no cell or step.
Comparison chains (`lo<=x<=hi`) evaluate shared operands once and short-circuit.
A dotted chain, `lo.<=x.<=hi`, is `(lo.<=x) .& (x.<=hi)` and computes each
operand once, as in Julia (ReactiveKernelsCpp 0.1.25+).
A plain helper without recorded source is read from its lowered code
([plain helpers](cpp-functions.md#Dispatch-tags-and-plain-helpers)).

`(a, b, …) = value` binds what Julia binds through `Base.indexed_iterate`
(0.2.89+), in a plate cell, a kernel it calls, a kernel body or recorded
source: a tuple's or named tuple's fields, `(Q, R) = qr(A)`, and a vector's
entries in order. An extra element is dropped; a vector with fewer entries
throws a `BoundsError`, also when no later line reads the missing one. A
struct that defines its own `iterate` raises `CppEmissionError`: read its
fields by name instead.

Construct and call a law or other method-bearing kernel inside a lazy branch
or loop: `acc += normal(mu, sigma).cdf(x[i])`. A kernel whose loop makes this
call can itself run inside another kernel's loop. Each
loop keeps its runtime bounds, and a lazy endpoint branch runs only its
selected arm.

`LogExpFunctions.log1mexp(x)`, `log(1 - exp(x))`, preserves the library's lazy
choice: `log1p(-exp(x))` below `x = log(1/2)`, `log(-expm1(x))` otherwise.
This retains relative accuracy near and far below zero. AD differentiates only
the selected form.

[C++ translations](cpp-translations.md) covers `logaddexp`, `dot`, integer calls, locals and generated methods.

Scalar `ifelse` evaluates its condition and both value operands in source order
before selecting a result. Its value operands must have the same supported
scalar numerical type. Unlike a lazy `if`, an invalid unused operand still
raises an error. Scalar `float` preserves `Float32` and converts integers to
`Float64`, as special-function translations do. Typed `floor(T, x)` and
`ceil(T, x)` round then perform checked integer conversion.
Scalar `zero`, `one` and `floatmax` use the operand's type while retaining
evaluation of an instance argument. Recorded helpers can provide fixed
algorithm literals; numerical model settings still belong in runtime HAVEs.

[C++ special functions](cpp-special-functions.md) covers SpecialFunctions'
`loggamma`, `logbeta`, `digamma`, `erf`, `erfc`, `erfcx`, `gamma_inc` and
`besselix`.

Owned scalar-result rules emit graph-derived reverse registrations in both
runtimes. LLVM `opt` must run `preserve-nvvm,enzyme,preserve-nvvm-end`;
`enzyme` alone ignores them. Without Enzyme, compilation evaluates the primal. See the
[derivative-rule guide](manual-derivative-rules.md) for supported types.

Default checks throw C++ exceptions for invalid shapes, indices, domains or
capacities. A C++ wrapper must catch them before Julia `ccall` or R `.Call`;
C linkage cannot. Inactive checks remain inactive.

`CppEmissionError` identifies unsupported source and its recipe. Both runtimes
reject noncontiguous inputs, callables as inputs
([a function the source writes](cpp-functions.md) is translated), dynamic tuple indices,
named-column history and writes to borrowed inputs.
The exception runtime additionally rejects matrix/tuple inputs, matrix results,
multiple WANTs, locals holding both owned and borrowed arrays, array-valued
scan carries, Boolean scan history and
[sharing it cannot establish](cpp-shared-arrays.md).

## Portable status interface

Select `runtime=:portable` to return an integer status and write successful
results through output pointers. Its runtime uses explicit error propagation
and call-owned storage; the numerical function does not throw C++ exceptions.

| WANT | Additional arguments | Return value |
| --- | --- | --- |
| Scalar `T` | `T* result` | Integer status |
| Vector with elements `T` | `T* result, int64_t capacity, int64_t* length` | Integer status |

Failures preserve output storage and length.
The vector length query uses null result and zero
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
| 10 | Authored `ErrorException` or `AssertionError` |
| 11 | A matrix factorization failed at a valid input (`ReactiveKernels.FactorizationFailure`) |
| 12 | A distribution argument failed a trial check (`ReactiveKernels.DistributionParameterFailure`) |

Authored `throw` maps `ArgumentError`/`DimensionMismatch` to status 1,
`DomainError` to 4 and `OverflowError` to 8. `error(message)` uses 10.
`ReactiveKernels._runtime_check(valid, failure)` behaves like
`valid || throw(failure)`.
Statuses 9, 11 and 12 represent `ReactiveKernels.NumericalFailure`. A
log-density caller may answer `-Inf` where evaluation failed. In the default
runtime catch `rk_cpp::numerical_failure` for all three subclasses
(`rk_cpp::ode_solve_failure`, `rk_cpp::factorization_failure` and
`rk_cpp::distribution_parameter_failure`). Ordinary errors use standard C++
exceptions. Constructors take translated string messages. `DomainError`
also evaluates its value. Construction alone succeeds. Guards remain lazy.
The first failure stops subsequent work. Other exception constructors and
formatted `error` arguments remain unsupported.

Character literals can pass between kernels and helpers. Compare them with
`==` or `!=`, or test membership in a tuple, as in `direction in ('L', 'U')`.
This does not add `Char` to the entry's input or output types. In an error
message, `repr(direction)` includes the quotes and escapes Julia would print.
`repr` of a signed 32- or 64-bit integer prints decimal digits; for an unsigned
integer of either width it prints hexadecimal digits with a `0x` prefix and
leading zeros. Portable entries report only the status.

From 0.1.637, portable `Int64` unit-range loops, including generator sums, can
prove stable vector accesses in bounds once. Failed or overflowing proofs retain
per-access checks, preserving lazy branches, early exits and first-error order.
Loop lengths remain runtime inputs; emitted bodies stay fixed.

Portable tuple, matrix and nested array inputs or results, and multiple WANTs, use generated
[aggregate records](cpp-aggregate.md). `cpp_header(source)` supplies the C
declarations for both interfaces.

## Portable scalar/vector example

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

Portable local owned arrays preserve aliases; `copy` returns independent
storage. Their allocations are released when the call returns, also on
error, or kept for the next call in a [workspace](cpp-workspace.md). A loop
also frees, as each iteration begins, what it allocated that no local
assigned in it still holds (0.1.536 and later), so peak storage does not grow
with the iteration count ([details](cpp-workspace.md#Storage-within-a-call)).
Scalar-element array scan carries work. Portable arrays also hold
[numerical records and nested arrays](cpp-arrays.md#nested-results-and-stacking).
Borrowed arrays remain read-only.

The status contract covers the emitted primal, not an external AD tool's
failure to allocate its own shadows or tapes.

See [C++ ODE solves](cpp-ode.md) for `rk_ode_rk45_tol`.

`cpp_source` emits source, not a compiled library. Verify values, gradients,
errors and ownership through the intended Enzyme/LLVM-CBE pipeline.
See [prepared differentiation](automatic-differentiation.md) for Julia.
