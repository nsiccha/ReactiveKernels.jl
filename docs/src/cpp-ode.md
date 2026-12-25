# C++ ODE solves

This guide continues [C++ source](cpp.md): how emitted C++ solves the native
ODE bridge `rk_ode_rk45_tol`, with Boost.odeint in both runtimes.

## Emit a solve

A call of the native bridge
`rk_ode_rk45_tol(f, y0, t0, ts, reltol, abstol, maxsteps, args...)` is
translated in both runtimes. The emitted source then includes
`<boost/numeric/odeint.hpp>`, so compiling it needs the Boost headers on the
include path; they are header-only, and versions 1.87 and 1.90 are tested. A
source without such a call is unchanged and needs none. `rk_ode_bdf_tol` has
no C++ translation yet.

```@example cppode
using ReactiveKernels, ReactiveKernelsCpp

@traceable decay(t, y, rate) = [-rate * y[1]]

@kernel remaining(initial::Vector{Float64}, times::Vector{Float64}, rate::Float64) = begin
    values = rk_ode_rk45_tol(decay, initial, 0.0, times, 1e-8, 1e-8, 100000, rate)
    last_value = values[end, 1]
end

ode_source = cpp_source(remaining; want=:last_value, name=:remaining, runtime=:portable)
occursin("#include <boost/numeric/odeint.hpp>", ode_source)
```

Compile that source with the Boost headers named, for example
`c++ -std=c++17 -fno-exceptions -isystem /path/to/boost -c remaining.cpp`.
Keep the emitted Boost copyright and license notice when distributing source.
The maintainer C exporter preserves it in the generated C as well.

## The solver

The solve is Boost.odeint's Dormand–Prince 5(4) method with its error control
and dense output, driven as Stan's `ode_rk45_tol` drives it: a first step of
0.1, outputs from the interpolant, and at most `maxsteps` steps between two
consecutive outputs, counted from `t0`. Native Julia runs the same method as
OrdinaryDiffEq's `DP5()` with a step sequence of its own, so a value agrees
with native within the requested tolerances, not to rounding. The two C++
runtimes take the same steps and return the same numbers bit for bit. The
default runtime makes Boost's `integrate_times` call unchanged. That call
reports a failed solve only by throwing, so the portable runtime carries the
same loop written over the same stepper, with a status in place of each throw.

## Inputs and the result

- The right-hand side is a recorded `@traceable` function of `(t, y, args...)`
  that returns a state-length vector of real numbers. It may allocate, loop
  over the state and branch; `args` are whatever values the kernel passes. In
  the portable runtime, what one evaluation allocates is released when it
  returns. Native Julia's bridge also evaluates the right-hand side on dual
  numbers, so a function that serves both gives its storage the type of its
  inputs: a vector literal as above, or
  `fill(zero(rate * y[1]), length(y))` rather than `zeros(length(y))`.
- `y0` and `ts` are vectors of real numbers (a range is one) with runtime
  lengths, `t0` and the tolerances are real scalars, and `maxsteps` is an
  integer.
- The result is the times-by-states matrix. The body reads it as
  `values[i, j]` or `values[k]` (column order, `end` included), and through
  `size(values)`, `size(values, d)`, `length(values)`, `sum(values)` and
  iteration. Element writes and `copy` are supported. The portable runtime
  can return the matrix through an [aggregate record](cpp-aggregate.md).
  The exception runtime still requires a scalar or vector WANT. Slices such
  as `values[:, j]` copy their elements, as for any matrix
  ([C++ arrays](cpp-arrays.md#Slices-and-comprehensions)).

## Failures

| Condition | Default runtime | Portable status | Native Julia |
| --- | --- | --- | --- |
| Empty state or no output times; right-hand side of the wrong length | `std::invalid_argument` | 1 | `ArgumentError`, `DimensionMismatch` |
| Non-finite start, state or times; times not increasing after `t0`; a negative or non-finite tolerance, or both zero; a step limit below one | `std::domain_error` | 4 | `DomainError` |
| A domain error inside the right-hand side | `std::domain_error` | 4 | `DomainError` |
| Matrix index out of bounds | `std::out_of_range` | 3 | `BoundsError` |
| The step budget ran out, no step size was accepted, or the solution is not finite at an output | `rk_cpp::ode_solve_failure` | 9 | `ReactiveKernels.ODESolveFailure` |

Whether a solve at the edge of what the method can do succeeds can differ
between the two solvers. One known case: with `abstol = 0` and a state
component that starts at exactly zero, OrdinaryDiffEq's automatic first step
is not a number and native fails, while Boost's fixed first step solves it.
