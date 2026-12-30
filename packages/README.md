# ReactiveKernels packages

The core lives in `packages/ReactiveKernels`. When installing it from Git,
specify that subdirectory. Add any code generators from the same commit.
Each package has its own source tree so an edit to one generator leaves
the core's tree unchanged.

The example packages depend on the core. The repository builds one
Documenter/VitePress site.

```text
ReactiveKernels
├── ReactiveKernelsDerivatives
├── ReactiveKernelsDistributionKernels
│   ├── ReactiveKernelsKernelExamples
│   └── ReactiveKernelsPPLExamples
├── ReactiveKernelsBatchingExamples
└── ReactiveKernelsCompatibilityExamples

docs → every package above
```

`ReactiveKernelsDistributionKernels` owns the reusable mathematical
`KernelSpec`s. The PPL *examples* package imports those specs and owns seven nested model
modules; it does not copy their formulas or flatten their colliding exports.
Despite its name it does not depend on ReactiveKernelsPPL: its models are
hand-written `@kernel` graphs.
The general kernel-example package owns the distribution gallery, bijectors,
and runnable core walkthrough. Batching remains a separate
package because its public boundary includes DifferentiationInterface cache
semantics. Compatibility examples are isolated from current authoring examples.

## Back ends

`ReactiveKernelsJAX`, `ReactiveKernelsCpp`, `ReactiveKernelsJS`,
`ReactiveKernelsWGSL` (WebGPU) and `ReactiveKernelsFlatPPL` each name one
language ReactiveKernels writes code for. All but the WebGPU one declare what a
package uses to add a translation of its own. Add the back end at the same revision as
the core and load it before asking for code. For example, `using ReactiveKernels,
ReactiveKernelsJAX` makes `jax_source` available. A package can put translations
in an extension that loads with the back end so an edit to the printer leaves
the rest of that package compiled.

## ReactiveKernelsDerivatives

An optional package, not an example: `gradient_kernel` writes the gradient of a
kernel without loops as another ordinary kernel, by reverse mode. It serves the
targets that have no automatic differentiation, such as JavaScript. The core does
not depend on it.

## ReactiveKernelsPPL

ReactiveKernelsPPL, the thin PPL compiler that turns `@rkppl` models into
fittable `@kernel` programs, used to live in this directory. It now has its
own repository,
[nsiccha/ReactiveKernelsPPL.jl](https://github.com/nsiccha/ReactiveKernelsPPL.jl),
with its full history, its tests and its documentation at
<https://nsiccha.github.io/ReactiveKernelsPPL.jl/>. Changes to it land there.

ReactiveKernels' own tests and benchmarks that use an `@rkppl` model as their
example input load ReactiveKernelsPPL from that repository at the commit
`[sources.ReactiveKernelsPPL]` in this directory's `Project.toml` pins. Move
the pin forward like any dependency pin.

## Setup

Julia 1.10 is still supported, so its package manager ignores `[sources]` and
does not provide the newer workspace mechanism. Materialize the local paths
explicitly before loading or testing them:

```sh
julia --startup-file=no --project=packages packages/setup.jl
julia --startup-file=no --project=packages packages/test.jl
julia --startup-file=no --project=docs docs/make.jl
```

`packages/test.jl` tests each package, checks that loading a back end drops no
compiled code of the core (`test_backend_loading.jl`), then checks for type piracy in
ReactiveKernels, its extensions and the local packages. Run just the
piracy check with `julia --project=packages packages/test_piracies.jl`.
Passing package names to `packages/test.jl` restricts the package tests to them and
skips the two checks after them. `--exclude=<name>` leaves out one package and keeps
the checks.
For a package listed in `FILE_CHOOSING_PACKAGES` in `packages/test.jl`, you can
choose files after the package name, for example
`packages/test.jl ReactiveKernelsPPLExamples test_lda_example.jl` or
`packages/test.jl ReactiveKernelsDerivatives roots.jl shorter.jl stable.jl`.
With `ReactiveKernelsDerivatives --shard=2/4`, the second file and every fourth
file after it run together. If a file ends the process, the shard fails and
the remaining files run in a new process unless you passed `--stop`.
See `packages/ReactiveKernels/test/run_files.jl` for the forms accepted by
`runtests.jl` and `run_nonallocating_integration.jl` in that directory.
A package failure still lets the other packages and the piracy check run.
The runner reports all failures at the end.

The C++ comparison tests also differentiate a Julia kernel with Enzyme.
At `NaN` the kernel takes a constant branch, so its gradient must be zero.
With the stock native library the discarded square can give a `NaN` gradient.
On Ubuntu 24.04 x86-64 the check passed on Julia 1.10.14 and 1.13.5 with
Enzyme and EnzymeCore from
[commit 671968b59](https://github.com/nsiccha/Enzyme.jl/blob/671968b59b9e4fbbe4e32fbfe7dc952e436e82c1/deps/dogfood-libenzyme/README.md#consumer-setup)
and its matching native library. To reproduce it, follow that commit's
installation steps in the test environment and check that
`Enzyme.has_dogfood_repair(:select_nonfinite_products)` returns `true` in
the Julia process running the test.

The checked-in `[sources]` entries become useful automatically on newer Julia
versions; `setup.jl` remains the Julia-1.10-compatible source of local path
development. CI runs the same path development explicitly rather than assuming
that `Pkg.test()` for the core runs other packages' tests. `setup.jl` also pins
the OutputSignatures numerical metadata API from `packages/ReactiveKernels/Project.toml` through
`deps/source_dependencies.jl`, in the same batched resolve as the local packages.
The exact source checkouts persist in `.rk-deps` beside the active environment.
This prevents a nested-package setup from resolving an older metadata interface.
`setup.jl` also pins
unregistered test-only dependencies (MutatingFunctions, from
`ReactiveKernelsPPLExamples/Project.toml`) by URL and revision, and develops
ReactiveKernelsPPL from an exact checkout of its pinned commit the same way:
`Pkg.test` builds its sandbox from the pruned parent manifest, so a test
extra that is neither registered nor pinned there fails to resolve.

From Julia 1.11 on, `setup.jl` leaves the packages that `packages/Project.toml`
names by URL (ReactiveKernelsPPL and FourierTools) to Pkg, which reads the same
pins from `[sources]` and refuses to develop those packages by path.
