# Eigen matrix-vector ordinary reverse allocation reproducer

This backend-only case has no ReactiveKernels or EpiNow2 dependency. It
compares ordinary static Enzyme derivatives of `0.5 * sum((A*x)^2)` through
an Eigen mapped matrix-vector product and a column-major loop. The matrix is
constant, the vector active, and the result a fresh `calloc`. An independent
loop checks the gradient against `transpose(A) * (A*x)`.

Run with one compute token and one thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run.py /path/to/output \
  --enzyme /path/to/LLVMEnzyme-21.so --eigen /path/to/eigen3
```

The output directory keeps the commands, primal and differentiated LLVM,
compiler diagnostics, and allocation counts. Linux linker `--wrap` counts
cumulative requested bytes, including each full `realloc` request. These are
not peak or live memory measurements. The ordered process-CPU timings are
diagnostic averages over 200 calls, not interleaved benchmark estimates.

Observed on 2026-12-10 with clang/opt 21.1.8, generic x86-64, Eigen 5.0.1,
and native Enzyme `9c334988af4c242298c9182553ee98eea1463f09`: at `n=760`,
the Eigen derivative requested 13,160,712 bytes in 86 allocation/reallocation
calls; the loop requested 12,160 bytes in two calls. Gradients agreed with
the independent reference within 2.3e-17 at `n=100,230,760`.

Reported on Enzyme snag `static-c-dgemv-r-f67bf85d`, co-report
`c77ffaca-efc8-4458-9ea6-98beacddd704`. The separate BLAS candidate
`97f1467b` does not repair this Eigen case. Its follow-up remains upstream;
this reproducer intentionally keeps the ordinary derivative and has no
custom rule. RK's product adapters are generated separately from its owned
mathematical graph, as required by the repository's derivative contract.
