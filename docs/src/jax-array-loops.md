# JAX array operations and loops

Companion to [JAX helpers](jax-helpers.md): independent copies and array
reductions in emitted device code.

Independent contiguous copies can become array operations. In particular,
`q = zeros(size(X, 2)); for i in 1:size(X, 2); q[i] = X[b, i]; end`
copies a dense matrix row with one slice and array update. The analogous
column copy works too. The emitter proves that the destination is fresh and
cannot alias the source. It recognizes an allocation with no uses before the
copy, including one consumed afterwards or allocated afresh in an enclosing
loop. It also retains the existing proof for arrays kept private throughout
their function. The selected row or column is checked when the loop is
nonempty. Unproven ownership, dependent stores, and effectful index expressions
keep the sequential translation. This optimization does not apply to padded
ragged rows.

For other elementwise work, broadcasts and `map` express array parallelism;
`sum(x)` and `LinearAlgebra.dot(x, y)` express array reductions. A scalar
accumulator updated in an ordinary `for` loop currently retains its ordered
carry. Replacing such a floating-point fold with an array reduction can
change rounding, so choose the authored form that matches the algorithm.
Inspect the emitted source and measure the actual workload: eliminating a
copy loop alone does not establish a speedup for an entire sampler.
