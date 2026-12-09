# C++ of a probabilistic program

This guide continues [C++ source](cpp.md) and
[Probabilistic graphs](rkppl.md): it emits portable C++ for a model built with
`@rkppl`, as `jax_source(built, plan)` emits a JAX module of it. One source
serves every data set of the program: the data stay run-time inputs, and so do
lengths and the number of coordinates.

## Emit the entries

`cpp_source(built, plan; want, name, runtime)` translates one entry of a
`build_kernel` output. `plan` is any binding of the program, `model(; data...)`
or the plan `bind_data` lowers it to (ReactiveKernelsPPL 0.1.357 and later
for the former); its values only type the inputs.

```@example cppppl
using ReactiveKernels, ReactiveKernelsPPL

model = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    rho ~ Uniform(lo, hi)
    b[1:K] .~ Normal.(0, 1)
    lnrm = log(sum(cases) / length(cases))
    eta = lnrm .+ rho .* x .+ sum(b)
    traj = exp.(eta)
    y .~ Normal.(eta, sigma)
end
bound = model(; x = [0.1, 0.4, 0.9], cases = [3.0, 5.0, 4.0], lo = 0.1, hi = 2.0,
    K = 2) | (; y = [1.2, 1.9, 2.4])
built = build_kernel(bound)
entries = (cpp_source(built, bound; name = :log_density),
           cpp_source(built, bound; want = :traj, name = :trajectory),
           cpp_source(built, bound; want = :data, name = :prepare))
source = join(entries, "\n")
foreach(entry -> print(cpp_header(entry)), entries)
```

`want` selects what an entry computes:

- `:sampler` (the default), the log density a sampler targets: prior,
  likelihood and the log Jacobian of the transforms; `:prior`, `:likelihood`
  and `:log_jacobian` give its terms;
- any value of the program by its name, such as the trajectory `traj` above;
- a tuple of those, or a named tuple whose names name the fields of the
  output record ([Aggregate C records](cpp-aggregate.md));
- `:data`, the data entry below.

Several entries concatenate into one translation unit, as `source` above:
each carries its own name, and the runtime they share is compiled once.
`cpp_header` reads one entry's declarations, so take them per entry.

## Inputs

An entry takes `unconstrained` first: the point a sampler moves, in the order
`coordinate_names(built.layout)` names its coordinates, coefficient blocks
first and then parameters in the order they are declared. The model's data
follow by the names the model reads them, in sorted order, and then the values
the data entry computes. Their types are the types the binding gave them: a
vector is a pointer and a length, an integer `K` an `int64_t`.

The declared array `b[1:K]` reads `K` when the entry runs, so a data set with
another `K`, or other lengths, calls the same compiled code. So does a simplex
of data length, `w ~ Dirichlet(alpha)`: its transform reads `length(alpha) - 1`
coordinates at every length, none at length 1, where it gives `[1.0]`
(ReactiveKernelsPPL 0.1.369 and later). The length of
`unconstrained` must be the number of coordinates for that data; another
length returns status 2, the length error, where native evaluation throws.
Per-element bounds, `p[1:length(lo)] .~ restricted.(Flat.(), lo, hi)`, must
have the array's size: another size returns status 1, the dimension error,
where native evaluation throws a `DimensionMismatch`. Entries picked by data
positions, `b[rows]` or `z[1:n]`, read those positions when the entry runs; a
position outside the array returns status 3, the bounds error (from
ReactiveKernelsPPL 0.1.357 and ReactiveKernels 0.1.555).

The transforms are Stan's: a lower bound `lo` gives `lo + exp(u)`, an upper
bound `hi - exp(u)`, an interval `lo + (hi - lo) * logistic(u)`, a positive
law `exp(u)`, and a simplex, `w ~ Dirichlet(alpha)` (ReactiveKernelsPPL
0.1.357 and later), the softmax of the isometric sum-to-zero map of its
`length(alpha) - 1` coordinates, as Stan 2.37 and later samples it
(`simplex_constrain`, ReactiveKernelsPPL 0.1.377 and later). Each comes with
its log Jacobian in `:sampler` and `:log_jacobian`. A point a Stan program
samples therefore maps onto `unconstrained` by its coordinate names. A
simplex's density calls `loggamma`, whose rules need the Boost headers
([C++ source](cpp.md)).

An ordered vector, `c ~ Ordered(Normal(0, 2), n)` (ReactiveKernelsPPL 0.1.371
and later), is Stan's ordered transform too: `c[1] = u[1]` and
`c[i] = c[i - 1] + exp(u[i])`, with the log Jacobian `sum(u[2:end])`. Its
length `n` is data the entry reads when it runs, so one source serves every
`n`, 0 and 1 included: cutpoints of an ordinal response,
`Ordered(Normal(0, 1), length(levels(y)) - 1)`, have one source for any number
of levels.

Scalar priors of one family, such as `a ~ Normal(0, 1)` and `b ~ Normal(0, 2)`,
share one prior: a plate over the parameters packed in a tuple, `(a, b)`, with
settings in typed vector literals, `Float64[0.0, 0.0]` and `Float64[1.0, 2.0]`.
Such a program translates from ReactiveKernels 0.1.573
([C++ arrays](cpp-arrays.md)).

A vector literal the program defines, `v = [a, b]` or `v = Float64[a, b]`, or
passes to a kernel, `f([a, b], [K])`, translates from ReactiveKernels 0.1.585
and ReactiveKernelsPPL 0.1.383, with the checks it reaches. Observation rows
are the broadcast of the lengths beside them, read when the entry runs: two
other lengths are status 1. A location is filled from a number or a vector.
An undotted constructor's argument that a kernel computes must be a number,
as in Julia.

## The data entry

What binding computes from the data alone, the model's data-only definitions
such as `lnrm`, and each likelihood's data-only normalizer, such as
`_ppl_lnorm_y_resp` (ReactiveKernelsPPL 0.1.385 and later), every other entry
takes as input. The entry `want = :data` computes them in C++: call it once
per data set, and pass its results to the entries that read the parameters.
A model with neither has no data entry, and `want = :data` is refused.
Positions the model computes from the data, such as `1:n` in `z[1:n]`, are
among these values: the data entry returns each as the vector of its
positions, as binding holds it, and the other entries take it so. A data
entry that computes more than one value returns them in a record
([Aggregate C records](cpp-aggregate.md)).

## Gradients

`gradient = :unconstrained` adds a value-and-gradient entry beside the value
entry (ReactiveKernelsPPL 0.1.360 and later), as
[C++ gradient entries](cpp-gradient.md) describes for `cpp_source(spec; …)`:

```@example cppppl
with_gradient = cpp_source(built, bound; name = :log_density, gradient = :unconstrained)
print(cpp_header(with_gradient))
```

`log_density_gradient` takes the inputs of `log_density`, writes the value,
and writes the derivative of the value with respect to `unconstrained` into a
buffer of its length. It returns the value entry's status; on a nonzero status,
such as status 2 for a point of the wrong length, the value is unchanged and
the derivative is zero. The data, and what the data entry computes from them,
stay constant, so naming one of them in `gradient`, or asking the data entry
for a gradient, is refused. The entry needs `runtime = :portable` and one
scalar `want`, such as `:sampler` or `:prior`. A matrix the data entry
computes, such as a basis that a parameter vector multiplies, makes the
entries take their inputs as a record; the gradient entry then takes that
record too (ReactiveKernels 0.1.564 and later).

ReactiveKernels writes no derivative here: static Enzyme differentiates the
entry's own code, so the source compiles only with the Enzyme plugin
(`clang++ -S -emit-llvm`, then `opt` with the plugin and
`-passes=preserve-nvvm,enzyme,preserve-nvvm-end`), libEnzyme `d446e665` or later. An entry
that allocates an array and fills it in a loop, as `eta` above, can need
`cb5597b1` or later at `-O2`. Since ReactiveKernels 0.1.578, which emits
each called body as a function, an entry needs two more Enzyme fixes;
[C++ gradient entries](cpp-gradient.md) names them and says when.
ReactiveKernelsPPL's `test_cpp_source.jl` compiles this model's entry, and a
law chosen by a condition, and checks both against native Enzyme gradients.

## R and WebAssembly bindings

`cpp_entry(built, plan; want, name, gradient)` translates the same entry and
returns it as a `CppEntry` (ReactiveKernelsPPL 0.1.364 and later). Its
`source` is the text `cpp_source` returns for those arguments, and the
[R and WebAssembly bindings](cpp-bindings.md) are written from it, as for a
kernel's entry. Translate each entry of a program once and bind them together:

```@example cppppl
model_entries = [cpp_entry(built, bound; want = :data, name = :prepare),
                 cpp_entry(built, bound; name = :log_density, gradient = :unconstrained),
                 cpp_entry(built, bound; want = :traj, name = :trajectory)]
r_bindings = cpp_r_bindings(model_entries)
print(cpp_r_registration(model_entries; package = "mypackage", rcpp = true))
```

An R function calls the data entry once per data set and passes what it
returns to the other entries under its name:

```text
data <- list(K = 2L, cases = c(3, 5, 4), hi = 2, lo = 0.1,
             x = c(0.1, 0.4, 0.9), y = c(1.2, 1.9, 2.4))
inputs <- c(list(unconstrained = u), data, list(lnrm = .rk_prepare(data)))
lp <- .rk_log_density(inputs)
g <- .rk_log_density_gradient(inputs)$gradient$unconstrained
```

A data entry that computes several values returns a named list, which `c`
joins to the inputs in the same way. `cpp_r_bindings(built, plan; kwargs...)`
and `cpp_wasm_bindings(built, plan; kwargs...)` bind one entry from these
arguments. A package with a gradient entry compiles the C that
`benchmark/cpp_export/export.py` writes and vendors it with `vendor.py`, as
the bindings guide describes. ReactiveKernelsPPL's `test_cpp_source.jl`
builds an R package from this model's value entries and checks them against
native evaluation.

## A cut of the program

`have` cuts the program, as `ReactiveKernels.cpp_source(built.spec; have, want)`
cuts any kernel, but the entry keeps taking the data by the model's names
(ReactiveKernelsPPL 0.1.390 and later). It names values of the program the
entry takes as given instead of computing them: a parameter, a definition, or
a submodel's value by its path, such as `Symbol("delays.delay_params")`. The
given values follow the data entry's values, in the order `have` names them,
each under the name `have` gives it and with the type the program declares for
it, or else the type of its value at the binding:

```@example cppppl
cut = cpp_source(built, bound; have = (:rho,), want = :traj, name = :trajectory_at)
print(cpp_header(cut))
```

`unconstrained` stays the first input, as in every entry. A cut that reads
none of its coordinates, such as `have = (:eta,)` here, leaves it unread, and
its length is then not checked. `prepare_query(built, plan, want; have)` is the
same cut natively, called with the given values after `u`:

```@example cppppl
trajectory_at = prepare_query(built, bound, (:traj,); have = (:rho,))
trajectory_at([0.1, 0.2, -0.3, 0.4], 0.5)
```

`have` refuses `unconstrained`, a datum and a value the data entry computes,
each by name, and the data entry takes no given values.

## The entries in Julia

`entry_data(plan)` is a binding's data as the entries take them, one named
tuple in the order `cpp_header` declares them after `unconstrained`, with what
binding computed and the normalizers last; `derived = false` leaves those out
(ReactiveKernelsPPL 0.1.380 and later). `entry_kernel(built, plan; want)` is
the cut `cpp_entry` translates, as a kernel of `unconstrained` and that
record:

```@example cppppl
data = entry_data(bound)
log_density = prepare(entry_kernel(built, bound))
log_density([0.1, 0.2, -0.3, 0.4], data)
```

The kernel reads each datum from the record by its name, so one kernel serves
every data set of the program. Differentiate it with respect to
`unconstrained` with `ReactiveKernels.ad_value_and_gradient_kernel`, or call it
from another kernel: that kernel's `cpp_source` translates the call, the data
crossing as one record ([Aggregate C records](cpp-aggregate.md)).
`want = :data` takes `entry_data(plan; derived = false)` and returns what
the data entry computes. With `have`, the cut above, the given values are
inputs of their own after the record: `entry_kernel(built, bound; have =
(:rho,), want = :traj)` is called with `u`, the record and `rho`. A program value named `data` is refused; pass another
`record` name. The kernel is built with
`ReactiveKernels.record_input(spec, name => fields)`, which takes any
kernel's inputs as the fields of one record.

## What is not translated yet

Each of these refuses with a `ContractValidationError` or a `CppEmissionError`
that names it: integer parameters, a response with missing entries, and a
definition whose computation reads a function with no C++ translation. ReactiveKernelsPPL gives its own operations C++
translations, as it gives them JAX ones, and adds a missing one when a model
needs it.
