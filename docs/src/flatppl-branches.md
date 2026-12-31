# FlatPPL branches and guarded reads

A kernel can keep its support checks and its bounds checks when RK
translates it to FlatPPL. This page continues the
[FlatPPL source guide](flatppl.md).

## Guard a density

Keep support checks in the kernel, as in this exponential log density.

```@example flatppl_branches
using ReactiveKernels, ReactiveKernelsFlatPPL
@kernel exponential_score(x, scale) = begin
    log_scale = log(scale)
    score = x < 0 ? -Inf : -log_scale - x / scale
end
score = ReactiveKernels.flatppl_source(exponential_score, (x=0.0, scale=2.0))
print(score)
```

In scalar code and plate cells, nest branches and combine flags or
real comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) with `&&`, `||`, `&` or `|`.
Arms support real arithmetic (`+`, `-`, `*`, `/`, `^2`, `inv`), `log`, `log1p`,
`sqrt`, `exp`, `expm1`, `tanh`, `sin`, `cos`, `abs`, `floor`, binary `min` and
`max`, and integer `+`, `-`, `*` and `div`. An integer beside a real becomes a
real. Conditions can use `isinf`, `isnan`, `isfinite`, `isodd` and `iseven`.

FlatPPL evaluates both alternatives of `ifelse`. For `x <= 0 ? -Inf : log(x)`,
RK gives the unused logarithm a positive input, keeping its derivative
finite at zero. Supply valid arguments on the selected path.

An arm can call a kernel or Julia helper and assign locals first. Code after
an `if` statement can read a local that both arms assigned. RK protects every
operation. A local can have a declared type, as in `z::Float64 = x - mean`. An
integer then becomes a real. RK refuses a conversion that would change the value.

```@example flatppl_branches
@kernel gaussian(x::Float64, mean::Float64, sd::Float64) = begin
    z::Float64 = (x - mean) / sd
    value::Float64 = -0.5 * log(2π) - log(sd) - 0.5 * z^2
    return value
end
@kernel pointwise(x, mean, sd) = begin
    value = plate(x, mean) do xi, mi
        sd > 0 ? gaussian(xi, mi, sd) : -Inf
    end
end
data = (x=[0.1, 0.2], mean=[0.0, 0.5], sd=0.7)
guarded = ReactiveKernels.flatppl_source(pointwise, data; name=:guarded)
@assert guarded.dims == (2,)
print(guarded)
```

RK checks the called kernel's argument types for either selection.
Recursion remains unsupported. A [scan over a bound count](flatppl-cells.md#One-count-per-cell)
can take zero steps in a cell.

An arm can also call `logaddexp`, `logsumexp` and `LogExpFunctions.xlogy`.
For negative `y`, `xlogy(x, y)` gives NaN where Julia throws.
At either beta endpoint, `xlogy(shape - 1, 0.0)` is zero for shape one.
Its slope in that shape is `-Inf`.

A function that your package translates itself, with a method of
`ReactiveKernelsFlatPPL.translate_call`, is refused in an arm until you
declare that the translation is valid there, with
`ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(f)) = true`. RK then calls
it with 1 for every number where the arm is not selected. Declare this only if
the value and its derivatives are finite at 1.

## Use special functions and checks

With SpecialFunctions loaded, a density can call `loggamma`, `logbeta`, `erf`,
`erfc`, `erfcx` and `logerfc`. The error functions come from FlatPPL's
`special-functions` module, which the text then binds as `<name>_special`.
For `loggamma`, Julia throws where the gamma function is negative. The target
answers NaN for every negative argument instead. A
[derivative rule](manual-derivative-rules.md) translates as the calculation it
differentiates, because FlatPPL differentiates the emitted text itself.

```@example flatppl_branches
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
@kernel gamma_score(x, shape, rate) = begin
    score = x > 0 && shape > 0 ?
        shape * log(rate) - loggamma(shape) +
            (shape - 1) * log(x) - rate * x : -Inf
end
gamma_src = ReactiveKernels.flatppl_source(gamma_score, (x=0.4, shape=2.0, rate=1.5))
print(gamma_src)
```

FlatPPL has no exceptions. RK settles a check such as
`n >= 0 || throw(DomainError(n))` while translating when the bound integers
and flags decide it. A check that fails stops the translation, and one that
holds leaves no text. RK refuses a check that reads a real, because the target
could not raise the error.

A real input that is data can be named in `fixed`. RK then settles the checks
that read it, and the text belongs to that value.

Distribution parameters computed from the trial point have a check of their
own. Where the value is NaN, negative infinity or a forbidden zero, Julia
throws a `DistributionParameterFailure` and a sampler rejects the point. The
target answers NaN there. Any other negative value stops Julia with a
`DomainError`, so RK translates this check only if the source shows that the
value is never a negative number. It follows `exp`, `abs`, `sqrt` and squares
through sums, products, quotients and selections of such values. Name a real
input in `nonnegative` if you guarantee it, for example for a scale parameter.
The check can stand in an arm, as when each row selects its own law. It then
gives NaN only where Julia would reject the point.

```@example flatppl_branches
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    _checked_distribution_parameter, _checked_trial_distribution_parameter
@kernel shapes(a, b) = begin
    w = exp(a)
    alpha = _checked_trial_distribution_parameter(w / (1.0 + w), false)
    beta = _checked_distribution_parameter(b, false)
    total = alpha + beta
end
shapes_src = ReactiveKernels.flatppl_source(shapes, (a=0.3, b=2.0); want=:total, fixed=(:b,))
print(shapes_src)
```

A helper can also choose by the types of its arguments, as in
`a isa Number ? a .* r : r .- sum(a)`. The bound inputs fix the types, so only
the arm that Julia takes appears in the text.

## Guard an array read

An arm can read a vector or matrix at a computed position. Here a dose
starts to act after a lag, and earlier times read nothing.

```@example flatppl_branches
@kernel lagged(x, lag) = begin
    y = plate(eachindex(x)) do t
        t > lag ? x[t - lag] : 0.0
    end
end
lagged_src = ReactiveKernels.flatppl_source(lagged, (x=[1.0, 2.0, 4.0], lag=1); want=:y)
@assert lagged_src.dims == (3,)
print(lagged_src)
```

FlatPPL evaluates both alternatives, so the emitted read uses position one
where the arm is not selected and then discards that value. The source is
the same for every lag and length.

RK computes the integer conditions and positions from the inputs you bind.
It refuses a position outside the array in any cell that can select the
arm. A condition on real values counts as possibly true. An invalid
position in an arm that is never selected changes nothing.

```@example flatppl_branches
@kernel wrong(x, lag) = begin
    y = plate(eachindex(x)) do t
        t >= lag ? x[t - lag] : 0.0
    end
end
try
    ReactiveKernels.flatppl_source(wrong, (x=[1.0, 2.0, 4.0], lag=1); want=:y)
catch err
    showerror(stdout, err)
end
```

An arm can also hold a sum over `1:n`, whose terms are protected in the same
way. Bind the inputs again whenever the data change, because the proof holds
only for the integers you supplied. A matrix read takes one position that
varies by cell. The other one must be shared.

## Pass a function to a kernel

An input can be a Julia function, for example a rule that each fit chooses.
FlatPPL has no function values, so RK translates the body of the function at
each call. The source belongs to that function, and `src.inputs` lists only
the other inputs.

```@example flatppl_branches
@kernel responses(dose, rule) = begin
    y = plate(dose) do d
        d > 0.0 ? rule(d) : 0.0
    end
end
saturating(d) = d / (1.0 + d)
rule_src = ReactiveKernels.flatppl_source(responses, (dose=[0.0, 1.0], rule=saturating); want=:y)
@assert rule_src.inputs == [:dose]
print(rule_src)
```

RK refuses a function that holds captured values, because they would be
missing from the source. Make them inputs of the kernel, or build the function
with `ReactiveKernels.compile_helper`, whose captures become constants.

## Share a range across scan steps

A step can read `x[1:m]` when all steps share the positive integer `m`.
The same holds for `x[1:(m + 1)]` and `x[1:prod(n)]` with a whole integer
input vector `n`. Supply the integers as data that FlatPPL knows when it
compiles. RK checks the indices on each binding and builds the range once
where the scan is called.

```@example flatppl_branches
@kernel prefixes(m::Int, x::Vector{Float64}, z::Vector{Float64}) = begin
    out = scan(z; init=0.0) do carry, a
        y = carry * a + sum(x[1:m])
        (y, y)
    end
end
d = (; m=2, x=[0.3, 0.4, 0.5, 0.9], z=[1.0, 2.0, 0.4])
print(ReactiveKernels.flatppl_source(prefixes, d; want=:out))
```

An endpoint taken from the current step can change the number of entries
from one step to the next. FlatPPL needs a fixed size, even if the endpoints
happen to agree in one data set.

## Several series in one history

A scan with `history=` can hold several series in one vector. Compute each
position from the step number. RK checks for every step that the position
lies in the prefix or in an earlier output.

```@example flatppl_branches
@kernel patches(w, R, past) = begin
    H = size(past, 1)
    P = size(past, 2)
    G = length(w)
    seeds = vec(permutedims(past))
    path = scan(eachindex(R); init=0.0, history=seeds) do carry, cell, earlier
        t = div(cell - 1, P) + 1
        g = cell - (t - 1) * P
        force = sum(w[s] * earlier[(H + t - s - 1) * P + g]
                    for s in 1:min(G, H + t - 1); init=0.0)
        (0.0, R[cell] * force)
    end
    y = path[H * P + 1:end]
end
data = (w=[0.5, 0.3, 0.2], R=[1.1, 0.9, 1.2, 1.0], past=[1.0 2.0; 1.5 2.5])
patches_src = ReactiveKernels.flatppl_source(patches, data; want=:y)
@assert patches_src.dims == (4,)
print(patches_src)
```

The result alternates between the two series. A sum in such a step runs
over `1:n` or `1:min(n, m)`, starts at zero, and takes `n` from an array
size. Terms beyond `m` are masked before they read or multiply.

When the positions are computed this way, the scan carries the whole path
and shifts it at every step. The work therefore grows with the square of
the number of steps. A plain lag such as `earlier[h+t-k]` keeps only the
values it needs, also in a sum over `k in 1:n`: `h` is `length(past)`, or
`n` itself.

## Carry a vector through a scan

A scan outside a plate can carry a vector of `Float64`, or a named tuple with
such vectors, and iterate the rows or columns of a matrix. Each step gives one
number. The forward algorithm of a hidden Markov model is such a scan:

```@example flatppl_branches
using ReactiveKernelsDistributionKernels.DistributionKernelSources: logsumexp
@kernel forward(emissions::Matrix{Float64}, logA::Matrix{Float64}, start::Vector{Float64}) = begin
    totals = scan(eachrow(emissions); init=start) do weights, row
        next = vec(logsumexp(weights .+ logA; dims=1)) .+ row
        (next, logsumexp(next))
    end
    out = totals[size(emissions, 1)]
end
states = (emissions=[-1.0 -0.2; -0.3 -1.5; -0.7 -0.4], logA=log.([0.7 0.3; 0.2 0.8]), start=log.([0.5, 0.5]))
forward_src = ReactiveKernels.flatppl_source(forward, states; want=:out)
@assert forward_src.dims == ()
print(forward_src)
```

The carry keeps its length in every step. One text serves every number of steps
and states. `hmm_logdensity` and `hmm_log_weights_logdensity` of
ReactiveKernelsDistributionKernels translate in the same way. Julia runs another
recursion there, which stores its steps in a history. Use one transition matrix
for all steps.

In `hmm_logdensity`, an initial or transition weight of zero can have a large
derivative. For example, with initial weights `[1.0, 0.0]` and one row of log
emissions `[-701.0 0.0]`, the log density is `-701` and the derivative in the
second weight is `exp(701)`. At `-710` that derivative overflows `Float64`.
The log density stays finite, but other entries of the gradient can become
`NaN`. Check the whole gradient for finite values before using it.

## Start the law again for each series

Use a plate for several nonempty series with the same initial weights and
transition matrix. The series can have different lengths. In this example
each row holds the log emission weights of one observation across the states.

```@example flatppl_branches
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
@kernel series_scores(y::Vector{Vector{Float64}}, mu::Vector{Float64},
                      A::Matrix{Float64}, p::Vector{Float64}) = begin
    scores = plate(y) do v
        E = -0.5 .* (v .- transpose(mu)) .^ 2
        Laws.hmm_logdensity(E, A, p)
    end
end
series_data = (y=[[0.2, 0.4], [1.0]], mu=[0.0, 1.0],
               A=[0.7 0.3; 0.0 1.0], p=[0.5, 0.5])
scores_src = ReactiveKernels.flatppl_source(series_scores, series_data; want=:scores)
@assert scores_src.dims == (2,)
ReactiveKernels.flatppl_segments(series_data.y)
```

Pass this record as `y` in FlatPPL. One scan visits the rows in series order,
starts from `p` at each boundary and returns the last score of each series.
For log weights use `Laws.hmm_log_weights_logdensity(E, logA, logp)`.

You can also fill `E` one entry at a time. With `m = length(v)` and
`k = length(p)`, use an inner plate over `1:(m * k)`. At position `j`,
read observation `(j - 1) % m + 1` and state `(j - 1) ÷ m + 1`.
Pass `reshape(w, m, k)` to the law, where `w` holds the results of that
plate. This follows Julia’s column order.

If a graph has several `@recipe` producers for a value, RK takes the cheapest
one, as for a prepared kernel. A producer whose scan reads its own outputs
through `history=` without a vector before them is taken last, because FlatPPL
cannot write it.
