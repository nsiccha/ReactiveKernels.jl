# Laws chosen by a condition

This guide continues [Probabilistic graphs](rkppl.md): a declaration whose law
a condition chooses.

`x ~ c ? A : B`, or `if`/`elseif`/`else` in the law's place, chooses the law
of `x` by a condition, usually one read from data. The laws must share a
support, which gives `x` its transform; `restricted(D, lo, hi)` states a law's
support, as it does elsewhere. Only the selected law is scored, so only it is
differentiated. Laws with different supports are refused, naming both.

```@example lawchoice
using ReactiveKernelsPPL

delay = @rkppl begin
    mean_delay ~ lognormal ? LogNormal(1.0, 0.5) : restricted(Normal(3.0, 1.0), 0, Inf)
    delays .~ Exponential.(mean_delay)
end
priors = map((true, false)) do lognormal
    chosen = delay(; lognormal) | (; delays=[1.2, 3.4])
    prepare_query(build_kernel(chosen), chosen, :prior)([0.5])
end
```

A computed condition, such as `fam == 1`, is a definition. When it reads data
alone, binding evaluates it once per data set. A condition is a `Bool`, and a
final `else` is required.

## One support

Supports are compared as written, through the definitions they read, so they
agree for every binding of the program, not only the one at hand:
`restricted(Normal(m, s), max(0, lo), hi)` has the support
`restricted(LogNormal(m, s), lo, hi)` has, because LogNormal's own support
clips `lo` at zero. A `restricted` or `truncated` around the whole conditional
applies to each law, so `restricted(c ? LogNormal(m, s) : Normal(m, s), lo, hi)`
is refused: the two supports differ when `lo` is negative. Each law keeps its
own density, so a `truncated` law is normalized and a `restricted` one is not.

## Where it applies

A scalar declaration's law may be chosen so, including an observed scalar and
a density factor on a definition. A `@plate` cell, a declared array, an
element of an ordered vector and a recurrence step are refused at lowering, as
is a choice of a law of integers. An observed vector,
`y .~ c ? Normal.(m, s) : Cauchy.(m, s)`, is not this construct: with
Distributions loaded, native evaluation scores the law the condition selects
through Distributions, and `cpp_source` refuses it, naming the Distributions
call. `prepare_prior` draws from the selected law.
`jax_source` and `cpp_source` emit the branch, so a C++ entry of the model
scores either law ([C++ of a probabilistic program](cpp-rkppl.md)).
