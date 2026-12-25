# C++ special functions

This guide continues [C++ source](cpp.md): how emitted C++ computes the
SpecialFunctions functions it translates.

With SpecialFunctions loaded, `loggamma`, `erf` and `erfc` of a real
operand translate to the C++ standard library's `lgamma`, `erf` and `erfc`.
`gamma_inc(a, z)` of `Float64` or integer operands has no library counterpart; it
emits ReactiveKernels' own lower series and upper continued fraction as
runtime loops. Static Enzyme uses generated adapters for the owned tail rules,
whose joint cuts carry the shape partial through the value loop. Its
values agree with SpecialFunctions to rounding, and a
negative operand or the point (0, 0) is a math domain error.

`logabsgamma(x)` and `logabsbeta(a, b)` (0.2.141+) of `Float64`, `Float32` or
integer operands return Julia's pair of a value and a sign. `logbeta(a, b)`
and `beta(a, b)` translate from their own code, which calls `logabsbeta`;
`logbeta` is a math domain error where the beta function is negative. The
emitted C++ takes SpecialFunctions' own choice of formula: where the larger
operand exceeds 8 and both are positive, its expansion of
`loggamma(b) - loggamma(a + b)`, which keeps the digits that subtracting two
large log-gammas would lose, and a sum of log-gammas elsewhere. An AD
compiler differentiates the selected formula.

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
write `exp(x) * besselix(nu, x)`.

`erfcx(x)`, the scaled complementary error function `exp(x^2) erfc(x)`, of a
`Float64`, `Float32` or integer operand has no C++ standard library
counterpart either. It emits the function SpecialFunctions itself calls:
`Faddeeva_erfcx_re` of the Faddeeva Package (through openspecfun), whose
source ReactiveKernels vendors under `packages/ReactiveKernelsCpp/src/faddeeva/`. The emitted section
keeps the package's MIT license notice and lists its three changes: both
functions are `inline`, a NaN operand returns before an `int` conversion,
and the constant 1 that the package returns for `|x| < 4 eps` becomes
`1 - 2x/sqrt(pi)`, which has the same value and the correct derivative.
Values agree with SpecialFunctions to its own rounding; a `Float32` operand
is computed in `Float64`, as SpecialFunctions does. An AD compiler
differentiates the emitted code; static Enzyme's reverse agrees with the
closed form `2x erfcx(x) - 2/sqrt(pi)` to about `1e-13` relative wherever
that derivative is a normal `Float64`. With it, the `logcdf` and `logccdf` of
the `normal` and `lognormal` distribution kernels emit as C++. Other
SpecialFunctions functions, such as `logerfcx`, are not translated yet.

`digamma(::Float64)`, including calls in owned normalization rules, uses
Boost.Math's `<boost/math/special_functions/digamma.hpp>`. Compilation needs
Boost headers; emitted C++ and exported C retain their license notice.
Special values and pole signs follow SpecialFunctions; negative infinity
is a math domain error.

External AD can introduce math-library symbols: ordinary Enzyme reverse of
`loggamma` emits `digamma`, which an R host can bind to `Rf_digamma`.
Translating authored `digamma` calls does not bind this external symbol.
