# Julia-syntax audit

Probes that compare what a form means in model-facing code with what the same
expression means in plain Julia, on the same values. Each script writes one
table per group under `results/` (not tracked: regenerate them).

A row's class is one of

- `same`: the value equals Julia's;
- `encoded` (core only) means the target used a different representation
  and every field or entry matched. The table retains the raw result.
  JavaScript encodes tuples as arrays and unit ranges by their endpoints.
  JAX uses dictionaries for named tuples, packed UTF-8 integers for characters,
  strings for symbols and stacked rows for equal-length vectors of vectors.
- `refuse`: Julia rejects the form and so does the package;
- `unsupported`: Julia has a value and the package refuses;
- `ACCEPTS`: Julia rejects the form and the package returns a value;
- `DIFFERENT`: both return a value and they differ;
- `wide` (law arguments): the package scores Julia's broadcast of the laws
  against the left side of `.~`, which has more entries than the left side;
- `shape` (law arguments): the value's shape does not broadcast against the
  left side, and the package refuses.

## RKPPL

These need an environment with ReactiveKernels and ReactiveKernelsPPL.

| Script | What it places where |
|---|---|
| `run.jl <group>` | one definition `out = <expr>`, over data and sampled operands (groups: `arithmetic`, `comparison`, `integer`, `dotted`, `functions`, `functions_dotted`, `reductions`, `special`, or `all`) |
| `positions.jl <positions> [limit]` | the same forms as a law argument: `observation`, `named_observation`, `scalar_prior`, `array_prior`, `plate_cell`, `named_plate_cell` |
| `statements.jl` | whole statements: `~` and `.~`, plates, scans, statement order, a name the model's module binds itself |

## ReactiveKernels

| Script | What it compares |
|---|---|
| `core.jl <groups> [limit]` | one `@kernel` per form compared with plain Julia through native execution, `jax_source` and `js_source`. Pass `operators,functions,special,transpose` for the sweep or `pilot` for a small sample. |
| `core_quirks.jl` | statement order, a name assigned twice, the module's own functions, cells of `plate` and `@plate` |
| `core_padded.jl` | broadcasts of a ragged plate row against arrays in `jax_source` |

`core.jl` and `core_padded.jl` run the emitted JAX modules with the interpreter
`RK_JAX_PYTHON` names (default `kb-jax-python`), and `core.jl` runs the emitted
JavaScript with `node`.
