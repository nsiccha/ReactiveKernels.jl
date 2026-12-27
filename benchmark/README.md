# Benchmarks and research

These programs investigate compiler behavior and evaluation cost. They are not
run by the documentation build. Historical measurements describe the revision,
backend and workload recorded with them; rerun a driver before making a claim
about a current release.

## Retired comparison drivers

The Turing, DynamicPPL, Mooncake and AdvancedHMC comparison paths are retired.
Their launchers stop before installing dependencies or running a model. This
includes `fair_posteriordb_*`, `faithful_*`, `all80_posteriordb`,
`all_sides_gaussian_regression`, the Eight Schools and MNIST comparison
launchers, `sum_to_zero_comparison`, `eval_throughput_comparison`,
`brm_hsgp/compare.jl` and `cggibbs/cggibbs_vs_nuts.jl`. The PracticalBayes
launcher is also retired because its dependency stack includes Bijectors.
`all80_validate.jl` and `verify_rename.jl` use the retired all80 environment.

The source bodies, `all80-env/` and `brm_hsgp/Project.toml` record historical
experiments; they are not current installation recipes. Their old versions
must not be used as evidence about today's packages. The retained receipts and
their validators remain historical fixtures. Existing model and kernel code
is retained; this retirement does not replace a scientific model or claim a
new comparison result.

The maintained distribution environment now uses WrenDists in place of the
[archived ProbabilityMeasures package](https://github.com/JuliaBayes/ProbabilityMeasures.jl).
Its new v3 receipts identify WrenDists explicitly. The native Gibbs setup
continues to install only the helpers used by that driver. A dependency update
does not itself run or authorize a new sampling or benchmarking campaign.

| Area | Entry point |
| --- | --- |
| Concurrent in-place gradients | [Timing, worker stacks and optional Linux counters](gradient_workers/README.md) |
| Distribution kernels | [Setup and workloads](distributions/README.md) |
| Native differential equations | [BDF experiments](native_bdf/README.md) |
| Gaussian-process consumer | [Public motorcycle-data comparison](brm_hsgp/README.md) |
| Gibbs experiments | [Prototype](gibbs_poc/README.md) |
| Weak-component mixture inference | [Frozen SMC schedules and mode mass](smc_weak_component/README.md) |
| Sibling models of the benchmark shapes | [Near-miss probes](near_miss/README.md) |
| Documentation history | [Research separation](docs-history/README.md) |
| Preparation compiled per model | [First view of a new model](first_view_tables/README.md) |

Run a selected driver in the environment documented beside it. Write newly
generated receipts and figures to a scratch or output directory rather than
committing regenerable dumps. The small retained `receipts/` collection is an
input fixture for `packages/ReactiveKernels/test/test_benchmark_smoke.jl`, including its receipt chains.
It is not a current performance catalogue. Historical unreferenced dumps were
removed during the documentation rewrite.

Data must be public with a stated source or generated synthetically by the
program. Keep private application models and data out of this repository.
Recorded host descriptions use “a Linux fleet host”; environment-specific
absolute paths are redacted in historical fixtures.
