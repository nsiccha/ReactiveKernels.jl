# First view of a new model

A prepared kernel's type holds its whole operation table, and each new model
brings new operation types. A preparation method or closure specialized on such
a type therefore compiles again for every new model, and even a small wrapper
over a large table costs a noticeable fraction of a second of LLVM
optimization. These programs measure that cost on the path a simulation
application takes for its first view of a model: `prepare(graph; have, want)` of
a reader cut of a composed RKPPL graph, `vectorize(cut; batched, reuse = true,
schedule = NativeScheduling(chunk_size = 2))`, and the reader's first call.

- [`probe.jl`](probe.jl) builds `MODELS` structurally distinct models with `K`
  regression coefficients each, read in an `@plate` cell, in one process. Every
  model after the first measures only what compiles again per model. For the
  last model it records LLVM optimization time per emitted method instance and
  writes `model<M>-llvm-top.tsv`.
- [`control.jl`](control.jl) prepares and vectorizes three plate kernels with
  different cells and prints how many specializations the table and reader
  construction methods hold after each. Those methods exist before and after the
  change, so it runs on either tree.

Run both in an environment that develops `ReactiveKernels` and
`ReactiveKernelsPPL` from the tree under test:

```sh
julia --project=<env> -t 2 benchmark/first_view_tables/probe.jl 40 3 <outdir>
julia --project=<env> benchmark/first_view_tables/control.jl
```

## Recorded result (30 November 2026)

A Linux fleet host, 2 CPUs and 2 threads, Julia 1.10.12, host load about 40 on
32 CPUs. RK 0.1.436 (`c749c6a5b`) against the change that builds tables,
plate operations and readers without specializing on a model's types
(todo `181xtys`), two fresh processes per tree, alternating. K = 40 gives a
callables table of 100 entries. Every model's cut results were identical
between the trees.

| Per process | Before | After |
| --- | --- | --- |
| First model: prepare + vectorize + first call | 57.0, 50.2 s | 41.5, 35.4 s |
| A new model after one (models 2 and 3) | 17.8, 21.5, 16.9, 21.0 s | 7.9, 6.9, 6.1, 5.5 s |
| of which `vectorize` | 14.0, 16.7, 13.2, 17.1 s | 3.4, 3.0, 2.7, 2.5 s |
| LLVM optimization of model 3 | 5.73, 5.41 s | 2.36, 1.81 s |

Before the change, `_partial_fuse_broadcasts` (80 specializations, one per
split recipe) took 1.91 s of model 3's 5.27 s in its top 200 functions, the
prepared kernel's call 1.24 s and constructors 0.86 s. After it, the model's
own program, its prepared kernel (1.02 s) and generated bodies (0.34 s), is
most of the 1.81 s; 81 `Recipe` and 40 `_SharedCall` constructors, each
specialized on an operation's type, take 0.23 s together. `control.jl` before
the change: `_native_table` 5, 7, 9 specializations after the first, second and
third kernel, `_vectorize` 7, 12, 17, the `vectorize` keyword method 2, 4, 6;
after it, 1, 2 and 2 throughout.
