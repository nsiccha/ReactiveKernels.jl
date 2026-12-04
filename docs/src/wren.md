# Wren models

Load WrenCore and WrenDists beside ReactiveKernelsPPL to translate a [Wren](https://github.com/JuliaBayes/Wren.jl) model into an `@rkppl` program, or a program into a Wren model. Both languages state a model as Julia statements around `~`, so a translation maps statement to statement and leaves every other expression as written. For valid distribution parameters, the translated model has the same joint density at the same parameter values, under the same parameter names.

Translation retains Julia distribution-constructor validation. WrenDists 0.1.3 leaves categorical probability vectors unchecked: its density reads `log(p[y])`, even when another entry is negative or the vector does not sum to one. The translated categorical law rejects those invalid vectors. A timing comparison therefore includes validation work that this Wren baseline does not perform.

The four entry points are public and not exported: `from_wren`, `rkppl_source`, `to_wren` and `wren_source`. WrenCore and ReactiveKernelsPPL both export `condition`, so import one of the two packages by name.

## From Wren

`rkppl_source` returns the translated program as a Julia expression. `from_wren` binds that program to the model's arguments and observes what the Wren model observes: its `@observe` statements and its conditioned values.

```@example wren
using ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren, rkppl_source, to_wren, wren_source
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists

@wren function radon(J, county, floor_measure, log_radon)
    @iid alpha ~ WrenDists.Flat() size=J
    beta ~ WrenDists.Normal(0.0, 10.0)
    mu_alpha ~ WrenDists.Normal(0.0, 10.0)
    sigma_alpha ~ WrenDists.HalfNormal(0.0, 1.0)
    sigma_y ~ WrenDists.HalfNormal(0.0, 1.0)
    @observe @iid alpha ~ WrenDists.Normal(mu_alpha, sigma_alpha) size=J
    mu = alpha[county] .+ beta .* floor_measure
    @batch for i in eachindex(log_radon)
        @observe log_radon[i] ~ WrenDists.Normal(mu[i], sigma_y)
    end
    return nothing
end

county = [1, 2, 2, 3, 4, 4, 1]
floor_measure = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
log_radon = [0.3, 1.2, -0.4, 0.8, 1.9, 0.1, 0.6]
wren_model = radon(4, county, floor_measure, log_radon)
rkppl_source(wren_model)
```

The program reads as an `@rkppl` author would write it. A repeated draw is a declared array, the loop over observations is one dotted statement, and the intercepts have one declaration: Wren's flat prior followed by an observation of the same parameter states that parameter's density, which an `@rkppl` program states once.

The bound plan evaluates like any other. Its density at a point equals Wren's.

```@example wren
plan = from_wren(wren_model)
built = build_kernel(plan)
point = (; alpha=[0.1, -0.3, 0.5, 0.2], beta=0.4, mu_alpha=0.1, sigma_alpha=0.8, sigma_y=1.1)
u = unconstrain(built.layout, point)
density = prepare_query(built, plan, :sampler)
rkppl_value = density(u) - logjac(built.layout, u)
wren_value = WrenCore.logjoint(wren_model, WrenCore.VarNamedTuple(; point...))
(rkppl_value, wren_value)
```

`loops = :plate` keeps every loop as a `@plate` instead of writing dotted statements. A loop is also kept when a dotted statement would not mean the same: when its cells bind locals, read the index other than as `array[i]`, share an array whole, or when its range is not written over the array (`eachindex(y)`, `axes(y, 1)`, `1:length(y)`). A loop over `1:n` therefore stays a `@plate` over `1:n`, even where `n` equals the length of `y` in the given arguments. RKPPL 0.1.291 accepts data-derived endpoints, including `N` from `N, D = size(X)`, and retains them as runtime values. The observation scores exactly the selected entries. A longer response does not extend the authored range, and empty ranges contribute no observations.

```@example wren
rkppl_source(wren_model; loops=:plate)
```

## To Wren

`wren_source` returns the `@wren` function a program translates to, and `to_wren` the Wren model, called with the program's inputs. Both take a captured model, a binding or a bound plan. The inputs become the function's arguments and the observations become `@observe` statements.

```@example wren
program = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    theta[axes(y, 1)] .~ Normal.(mu, tau)
    y .~ Normal.(theta, sigma)
end

schools = program(; sigma=[15.0, 10.0, 16.0, 11.0]) | (; y=[28.0, 8.0, -3.0, 7.0])
wren_source(schools; name=:schools)
```

```@example wren
school_point = (; mu=4.0, tau=3.0, theta=[10.0, 6.0, 1.0, 5.0])
school_model = to_wren(schools; name=:schools)
WrenCore.logjoint(school_model, WrenCore.VarNamedTuple(; school_point...))
```

A dotted statement becomes a loop when its arguments are numbers and vectors, read element by element. A vector written inline, such as `a .+ b .* x`, is first bound to a name made of the observed array and the argument's WrenDists field (`y_μ`), because Wren batches a loop only over named vectors. Writing the loop needs the shape of each argument before the model runs. It is known for data, declared parameters and definitions over them. An argument computed by a function of parameters whose result shape is not known is refused; name it in a definition written with dotted operations.

The function's arguments are the inputs the program reads, in the order its statements first name them. `to_wren` defines the function in a module of its own, in which the names its body reads are those of the program's module; `logistic`, `logit`, `log1pexp`, `logsumexp`, `logaddexp` and `log1mexp` resolve to LogExpFunctions when that module does not bind them. `wren_source` qualifies distribution constructors with `WrenDists`; pass `dists = :WD` for another prefix or `dists = nothing` for none.

`rkppl_source` and `wren_source` return expressions without source lines, for reading. `from_wren` and `to_wren` return the models. WrenCore's `@batch` does not accept an expression whose macro calls carry no source line, so evaluate the printed text of a `wren_source`, or call `to_wren`.

`from_wren` reads every statement `to_wren` writes, with one exception: `independent(D.(…))` whose vector arguments are all definitions, because an `@rkppl` program sizes a declared array from data or from a declared array.

## Statements

| Wren | `@rkppl` |
| --- | --- |
| `x ~ D(a, b)` | `x ~ D(a, b)` |
| `@iid x ~ D(a, b) size=n` | `x[1:n] .~ D(a, b)` |
| `@observe y ~ D(a, b)`, or `model \| (; y)` | `y ~ D(a, b)`, observed |
| `@observe @iid y ~ D(a, b)` | `y .~ D(a, b)`, observed |
| `for i in R … end`, `@batch for i in R … end` | dotted statements, or `@plate for i in R … end` |
| `name = value`, `@track name = value` | `name = value` |
| top-level `@addloglikelihood value` | `score = value; score ~ LogDensity(Base.identity)`, with a fresh name |
| flat prior on `x`, then `@observe x ~ D(a, b)` | `x ~ D(a, b)`, or `x ~ restricted(D(a, b), lo, hi)` on a bounded flat prior |
| `x ~ independent(D.(a, b))` | `x[axes(a, 1)] .~ D.(a, b)`, a vector among `a`, `b` |
| `x ~ iid(D(a, b), n)` | `x[1:n] .~ D(a, b)` |
| `N, D = size(X)` | `(N, D) = size(X)` |
| `for i in R; if !ismissing(y[i]); @observe y[i] ~ D(…); end; end` | `y .~ D.(…)` or the `@plate` loop, observed with its missing entries |

An undotted constructor denotes one distribution. Constructors such as `Normal(m, s)` take number arguments in both languages. `@iid x ~ D(a, b) size=n` and `x[1:n] .~ D(a, b)` put every element under one distribution. A dotted constructor `D.(a, b)` builds one distribution per element from its arguments, and `from_wren` writes it wherever an argument is read per element. `to_wren` refuses an undotted scalar distribution constructor whose argument is not known to be a number, including inside a dotted `truncated` or `restricted` wrapper. From RKPPL 0.1.291, observed shared draws also retain the undotted constructor: `@observe @iid y ~ D(a, b)` becomes `y .~ D(a, b)`. `Categorical(p)` takes the whole vector `p` and stays undotted, shared or per column (`Categorical(P[:, i])` in a loop).

A Distributions.jl constructor in a Wren model keeps its name where `@rkppl` spells a distribution of its own by it. The WrenDists constructors `Normal`, `LogNormal`, `Cauchy`, `Laplace`, `Logistic`, `Exponential`, `Gamma`, `InverseGamma`, `Weibull`, `Beta`, `Uniform`, `Flat`, `Bernoulli`, `BernoulliLogit`, `Binomial`, `BinomialLogit`, `Categorical`, `NegativeBinomial`, `Poisson` and `PoissonLog` keep their names and arguments, with Wren's default arguments written out. `TDist(ν, μ, σ)` is `StudentT(ν, μ, σ)`. `HalfNormal(0, σ)` and `HalfCauchy(0, σ)` are `HalfNormal(σ)` and `HalfCauchy(σ)`; a half distribution with another location, and `HalfTDist`, is `truncated(D(…), 0, Inf)`. `PositiveFlat()` is `restricted(Flat(), 0, Inf)` and `TruncatedFlat(lo, hi)` is `restricted(Flat(), lo, hi)`. `Geometric(p)` (WrenDists 0.1.5) counts the failures before the first success, `NegativeBinomial(1, p)`. Towards Wren, a rate or probability written under a link (`Poisson.(exp.(eta))`, `Bernoulli.(logistic.(eta))`, `Binomial.(n, logistic.(eta))`) selects the WrenDists distribution on that scale.

## What is refused

A statement without a counterpart throws a `TranslationError` that names it. Nothing is dropped or approximated.

Additive likelihood terms currently translate from Wren at the top level. A term inside a loop is refused, as is translating a `LogDensity` statement back to Wren.

- From Wren: `if` and `while`, except the `if !ismissing(y[i])` around an observation in a loop, a return value other than `nothing`, submodels, distributions of arrays, a second density on a parameter whose prior is not flat, a loop inside a loop, and a parameter array that takes its size from its own argument.
- To Wren: `@scan`, submodel calls, joint draws (`b[1:K] ~ MvNormal(…)`, slices), arrays indexed by labels (`c[levels(g)]`), a latent sampled in a `@plate`, truncations other than at zero from below, an undotted constructor with an argument that is not a number, and models with marginalized arrays or scoped rewrites.
- From Wren, an observed array with `missing` entries outside `if !ismissing(y[i])`: Wren evaluates a density at every entry it observes, and that of `missing` is not defined.
- To Wren, the missing entries of an observed array whose arguments are not read entry by entry, such as a matrix under matrix arguments: Wren skips an entry only in a loop over the array.

Wren's `@batch` takes sampling statements only, so a `@plate` whose cells bind locals becomes a plain `for` loop.

## Integers

An unobserved integer, under `Bernoulli`, `Binomial`, `Categorical`, `Poisson` or `NegativeBinomial`, is latent integer state in both languages and translates as written. `BernoulliLogit(l)`, `BinomialLogit(n, l)` and `PoissonLog(l)` are declared on the probability or rate scale, `Bernoulli(logistic(l))`, `Binomial(n, logistic(l))` and `Poisson(exp(l))`. Evaluate such a plan with the integer values beside the real coordinates, as in [Integer parameters](integer-parameters.md). Both languages then state the same joint density at the same values. What an inference algorithm does with the integers is separate: an `@rkppl` program can sum a finite one out or update it by exact Gibbs draws, and a count, whose values have no upper bound, by neither unless it is `restricted` to a finite interval.

```@example wren
@wren function counts(x)
    lam ~ WrenDists.Gamma(2.0, 1.0)
    @iid c ~ WrenDists.Poisson(lam) size=length(x)
    for i in eachindex(x)
        @observe x[i] ~ WrenDists.Normal(c[i], 1.0)
    end
end

counts_model = counts([0.8, 2.3, 1.1])
counts_plan = from_wren(counts_model)
counts_built = build_kernel(counts_plan)
counts_point = (; lam = 1.7, c = [1, 2, 1])
counts_u = unconstrain(counts_built.layout, counts_point)
counts_density = prepare_query(counts_built, counts_plan, :sampler)
(rkppl_source(counts_model),
 counts_density(counts_u, (; c = counts_point.c)) -
     logjac(counts_built.layout, counts_u, (; c = counts_point.c)),
 WrenCore.logjoint(counts_model, WrenCore.VarNamedTuple(; counts_point...)))
```

## Missing entries

An `@rkppl` response, an array observed under a univariate law, skips the missing entries of an array that holds `missing`. A Wren model states the same by observing each entry under `if !ismissing(y[i])`, and the two translate into each other. Labels observed under a `Categorical` of given probabilities are not yet skipped by an `@rkppl` program. Towards Wren, every observation of an array whose type admits `missing` is written that way, in a plain loop, because Wren's `@batch` takes sampling statements only.

```@example wren
@wren function present(x, y)
    a ~ WrenDists.Normal()
    for i in eachindex(y)
        if !ismissing(y[i])
            @observe y[i] ~ WrenDists.Normal(a + x[i], 1.0)
        end
    end
end

present_model = present([0.2, -0.4, 1.1], [0.1, missing, 1.5])
rkppl_source(present_model)
```

```@example wren
wren_source(from_wren(present_model); name = :present)
```

```@docs
ReactiveKernelsPPL.from_wren
ReactiveKernelsPPL.rkppl_source
ReactiveKernelsPPL.to_wren
ReactiveKernelsPPL.wren_source
ReactiveKernelsPPL.TranslationError
```
