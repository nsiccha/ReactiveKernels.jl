# Where concurrent gradients spend time

Run one and several independent callers in the **same Julia process**. Keep
the Julia thread count and the backend fixed. This matters when the backend
chooses different code for a single-threaded process.

From the repo root, use a Julia environment containing this checkout,
MutatingFunctions, DifferentiationInterface and Enzyme with the concurrent
garbage collection repair and matching native build. The example checks the
Enzyme dogfood build and sets BLAS to one thread. Use a dedicated process
without other work, profiling or nested threaded loops. Sampling clears the
process-wide Julia Profile buffer and restores its size and sampling interval.

```sh
julia --project --startup-file=no -t4 benchmark/gradient_workers/example.jl
julia --project --startup-file=no -t4 benchmark/gradient_workers/example.jl --perf
julia --project --startup-file=no -t4 benchmark/gradient_workers/runtests.jl
```

Replace `--project` with `--project=/path/to/env` for a separate environment.
The first command needs no system profiler. The tests exercise the optional
Linux counters when available. They check correctness and accounting without
requiring a speed difference or a minimum number of random samples.

## Compare worker preparation

Run `julia --project --startup-file=no -t4 benchmark/gradient_workers/shared_preparation.jl`
in the same environment. Both paths start with one warm prepared gradient.
The comparison reports the median of five group setup times and bytes allocated
in that trial. Fixed matrix bytes count distinct coefficient arrays across the
workers, excluding the source and work buffers. Four alternating windows report
aggregate gradients per second, overlap and wall time per call for each worker.
Each worker alternates two points and checks against ordinary matrix arithmetic.

## Bring a workload

Include [GradientWorkers.jl](GradientWorkers.jl) from the matching checkout.
The module reuses that checkout's statement and memory classification from
[`ad_cost_profile`](../../src/ad_cost.jl). Its prepared overload measures an
owning gradient. Thunks can preserve the in-place call, but the statement
profile selects the calling thread.

Use [example.jl](example.jl) as a template. Build one worker **per caller**
with its own preparation, inputs, scratch and destination. The harness relies
on that ownership. Pass the original primal kernel and the actual preparation
so both selected kernel types are visible. For a single active vector and
two independently checked reference pairs, a worker can look like this.

```julia
function worker(kernel, prepared, a, b, references)
    g = similar(a)
    call(i) = ad_value_and_gradient!(prepared, g, isodd(i) ? a : b)
    function check((y, dx), i)
        expected_y, expected_dx = references[isodd(i) ? 1 : 2]
        dx === g && y ≈ expected_y && dx ≈ expected_dx
    end
    (; kernel, prepared, call, check)
end
```

`GradientWorkers.measure(workers; seconds=1, batch=16, snapshot=()->missing, perf=false)`
accepts a vector of those workers. Each call index starts at one per window.
Use a concrete callable and the same wrapper as production. Keep validation
out of it. The harness checks both inputs before and after the experiment,
and the actual final borrowed result of each worker after every join, before
reuse. A false check or a thrown call fails the run. It does not check every
timed call. Do that separately if investigating intermittent errors.

## Interpret the results

- **`audit`** records both kernel types and four isolated warmed Julia heap
  measurements per worker. Inspect bytes and allocation counts even when
  both kernels are `NonAllocatingKernel`. Native allocations are invisible here.
- **`clean`** is the throughput measurement. A warm dispatch first exercises
  every static worker. The next interval includes dispatch, the loops and join.
  All workers use one deadline and count completed batches locally. Inspect
  each start and stop offset, calls and common `overlap_s`. A late worker still
  finishes one batch. Increase the window or reduce the batch if skew or
  overrun is appreciable. Repeat and alternate comparison order under similar load.
- Divide total calls by wall seconds and process CPU seconds by total calls.
  Both are reported, along with average CPUs, Julia collection time, collections,
  heap bytes and allocations (including scheduling). Process CPU includes
  runtime threads. Linux 64-bit worker CPU covers its loop. A wall versus
  worker CPU gap can include preemption or blocking. Busy waits also use CPU.
- **`profile`** runs again. Each `coverage` row gives the number of running
  samples inside that worker's loop and counts by
  `(statement, memory flag, callee, leaf symbol)`. Look for allocator, copy,
  pool, lock and retry functions. The flag is a stack heuristic. Inlined
  loads and stores may have no memory function. Compare shares only with
  enough samples on *each* worker. Check `full` for a truncated buffer.
  `sleeping` and `excluded` count sleeping samples and stacks without the
  loop frame on the same thread and task. `other` counts all unmatched tasks.
  A zero total means no coverage. Samples neither count events nor prove
  which shared resource caused a delay.
- **`counters`** with `perf=true` runs a separate window under Linux
  `perf stat` on those worker threads. It requests user-mode instructions,
  cycles and cache misses. Counts include dispatch, join and control overhead.
  Use its own calls for normalization. Check the raw output, per-event running
  percentage and any failure reason. Unavailable readings are `missing`.
  No privileges or configuration changes are required to run without counters.
  More instructions per call indicates more executed work. More cycles alone
  cannot establish a memory bottleneck.
- **`before` and `after`** are snapshots outside each timed interval.
  The example reads Enzyme's native and tracked tape pools. They describe
  retained storage. Stable size can hide turnover. Supply your own snapshot
  to read independent cumulative counters for waits, retries or pool operations
  if your runtime exposes them. Otherwise their counts remain unknown.

The synthetic control computes the same sum of squares and gradient with
and without an extra `copyto!`. Each copy of 32,768 Float64 values retains
262,144 extra bytes per worker and adds 262,144 logical bytes read and
262,144 written per call. Both variants can allocate zero Julia bytes.
These are known payload sizes. Neither these numbers nor cache misses
measure physical memory traffic.
