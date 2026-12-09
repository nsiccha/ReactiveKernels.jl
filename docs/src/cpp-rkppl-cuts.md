# Cuts of a probabilistic program

This guide continues [C++ of a probabilistic program](cpp-rkppl.md). `have`
cuts a built program, as `ReactiveKernels.cpp_source(built.spec; have, want)`
cuts any kernel, but the entry keeps taking the data by the model's names
(ReactiveKernelsPPL 0.1.390 and later). A cut of `built.spec` takes each
scalar datum under its binding's internal port instead, such as
`_rkppl_value_lo`.

`have` names values of the program the entry takes as given instead of
computing them: a parameter, a definition, or a submodel's value by its path,
such as `Symbol("delays.delay_params")`. The given values follow the data
entry's values, in the order `have` names them, each under the name `have`
gives it and with the type the program declares for it, or else the type of
its value at the binding, an array dense:

```@example cppcuts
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
cut = cpp_source(built, bound; have = (:rho,), want = :traj, name = :trajectory_at)
print(cpp_header(cut))
```

`unconstrained` stays the first input, as in every entry. A cut that reads
none of its coordinates, such as `have = (:eta,)` here, leaves it unread, and
its length is then not checked.

## The same cut in Julia

`prepare_query(built, plan, want; have)` is the cut natively, called with the
given values after `u` and before any runtime `inputs`:

```@example cppcuts
trajectory_at = prepare_query(built, bound, (:traj,); have = (:rho,))
trajectory_at([0.1, 0.2, -0.3, 0.4], 0.5)
```

`entry_kernel(built, plan; have, want)` is the cut `cpp_entry` translates: it
takes `u`, the data record of `entry_data(plan)`, then the given values as
inputs of their own:

```@example cppcuts
at_rho = prepare(entry_kernel(built, bound; have = (:rho,), want = :traj))
at_rho([0.1, 0.2, -0.3, 0.4], entry_data(bound), 0.5)
```

`have` refuses, each by name, `unconstrained`, a datum, a value binding
computes from the data, a name the program does not define and a name given
twice; the data entry (`want = :data`) takes no given values.
