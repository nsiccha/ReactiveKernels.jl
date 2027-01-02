# Documentation

The reader knows Julia and may know Stan or brms. The site teaches graph
authoring, preparation and model queries; statistical model construction owned
by other packages is linked from the relevant example.

## Pages

### Start

- `index.md`: install ReactiveKernels and evaluate a complete kernel on the first screen.

### Guides

- `graphs.md`: choose input and output ports and prepare the computation between them.
- `bound-data.md`: bind fixed data while keeping changing inputs explicit.
- `bound-loops-and-branches.md`: what a loop, a branch or a block computes once with bound data.
- `position-batching.md`: apply one scalar kernel to a collection of positions.
- `scan.md`: express a sequential recurrence with a carried state.
- `automatic-differentiation.md`: prepare gradients and pullbacks with explicit active inputs.
- `nonallocating.md`: reuse owned kernel buffers and understand returned-value lifetimes.
- `visualization.md`: inspect a live plan and export its graph or generated expression.
- `cpp.md`: emit C++17 source with a scalar or pointer-and-length interface.
- `jax.md`: emit a Python/JAX module and identify the execution boundary.
- `webgpu-timing.md`: time one kernel as a WebGPU shader and as WebAssembly on the reader's own device.
- `manual-derivative-rules.md`: derive an owned primitive's AD adapters from one mathematical graph.

### Examples

- `bound-regression.md`: separate data preparation, prediction and residual evaluation in one graph.

### Reference

- `api.md`: find exported core APIs grouped by task and type.
- `distribution-api.md`: find distribution kernels and their public construction surface.

Probabilistic models, their guides, examples and API reference moved with
ReactiveKernelsPPL to [its own site](https://nsiccha.github.io/ReactiveKernelsPPL.jl/);
the navigation bar links it.

## Build

Run `julia --project=docs -e 'using Pkg; Pkg.instantiate()'` to install the
dependencies recorded in the committed `docs/Manifest.toml`, then
`julia --project=docs docs/make.jl`. The build executes every runnable example, checks exported
docstrings, runs the documentation lint, and fails on warnings. It writes
figures, generated views and execution receipts into the build directory.
It does not fit statistical models or rerun performance benchmarks. For
`webgpu-timing.md` it compiles WebAssembly with the wasi-sdk that
`docs/Artifacts.toml` pins (Linux and macOS; about 190 MB, downloaded once).

Research history and reproduction commands live under `benchmark/`, outside
the site navigation. They are linked from an example's Reproduce footer when
needed. Generated assets are not committed. The shared DocsKit integration
will replace package-local infrastructure when it becomes available; this
rewrite does not copy another package's theme or widgets.
