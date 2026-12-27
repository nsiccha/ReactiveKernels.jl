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
julia --project=<env> --startup-file=no -t4 benchmark/gradient_workers/example.jl
julia --project=<env> --startup-file=no -t4 benchmark/gradient_workers/example.jl --perf
julia --project=<env> --startup-file=no -t4 benchmark/gradient_workers/runtests.jl
```

`<env>` is an environment with the packages these scripts load.
The first command needs no system profiler. The tests exercise the optional
Linux counters when available. They check correctness and accounting without
requiring a speed difference or a minimum number of random samples.

## Compare worker preparation

Run `julia --project=<env> --startup-file=no -t4 benchmark/gradient_workers/shared_preparation.jl`
in the same environment. Both paths start with one warm prepared gradient.
The comparison reports the median of five group setup times and bytes allocated
in that trial. Fixed matrix bytes count distinct coefficient arrays across the
workers, excluding the source and work buffers. Four alternating windows report
aggregate gradients per second, overlap and wall time per call for each worker.
Each worker alternates two points and checks against ordinary matrix arithmetic.

## Bring a workload

Include [GradientWorkers.jl](GradientWorkers.jl) from the matching checkout.
The module reuses that checkout's statement and memory classification from
[`ad_cost_profile`](../../packages/ReactiveKernels/src/ad_cost.jl). Its prepared overload measures an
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

## Trace one warmed call

Use [traffic.jl](traffic.jl) to see which arrays a serial call reads and
writes, including accesses in generated reverse code. Run it separately from
timings. The trace changes execution speed and cache behavior. Keep the normal
CPU target and use a disposable, noninteractive process with one Julia
thread and serial BLAS. A timeout ends that process, including any other
work it owns.

The optional [C++ helper](traffic.cpp) uses [QBDI 0.12.0](https://github.com/QBDI/QBDI/releases/tag/v0.12.0)
on Linux x86-64 with glibc. It refuses AVX-512 hosts
because the tracer [cannot preserve those registers](https://qbdi.readthedocs.io/en/stable/architecture_support.html).
Use the Julia environment above. For example, from the repository root on
a compatible Ubuntu system with a C++17 compiler and `dpkg-deb`, build in
a temporary directory without installing anything system-wide.

```sh
(
  set -eu
  tmp=$(mktemp -d)
  curl -fsSL https://github.com/QBDI/QBDI/releases/download/v0.12.0/QBDI-0.12.0-ubuntu24.04-X86_64.deb -o "$tmp/q.deb"
  (cd "$tmp" && echo 'e33fa126fba283fd123b3fdd15876c6fb63d3f4173e25b90da5f304f3a47d357  q.deb' | sha256sum -c -)
  dpkg-deb -x "$tmp/q.deb" "$tmp/q"
  lib="$tmp/q/usr/lib/x86_64-linux-gnu"
  export RK_TRAFFIC_LIB="$tmp/traffic.so"
  c++ -std=c++17 -pthread -O2 -shared -fPIC -I"$tmp/q/usr/include" -L"$lib" \
      -Wl,-rpath,"$lib" benchmark/gradient_workers/traffic.cpp -o "$RK_TRAFFIC_LIB" -lQBDI
  julia --project=<env> --startup-file=no -t1 benchmark/gradient_workers/traffic.jl
  julia --project=<env> --startup-file=no -t1 benchmark/gradient_workers/test_traffic.jl
)
```

For another workload, set `RK_TRAFFIC_LIB` before including `traffic.jl`. It
includes `example.jl`. Pass a worker as above and name the disjoint, fixed
backing arrays you want to inspect. Use dense arrays of plain data and name
each allocation once, even if several views share it.

```julia
include("benchmark/gradient_workers/traffic.jl")
setup()
w = toy(1, 1024, true)
r = trace_call(w, (x=w.a, g=w.g, dst=w.dst))
```

The audit warms and checks both inputs and records Julia allocations without
tracing. The helper traces one `w.call(1)` after `w.call(2)`. The worker checks
the returned value, borrowed gradient and destination outside the trace.
Compare every gradient element against an independent or untraced reference.
If any check fails, discard the run even if the native trace returned success.
Use a synchronous call that does not resize or replace the named storage.

Rebuild the helper when updating the script. Older helpers could change
numerical results and the loader rejects them. For example, a 128-bit AVX
write clears the upper half of the same 256-bit register. QBDI 0.12 can
restore stale values there when execution crosses a branch. The helper
[disables selective floating-point saves](https://qbdi.readthedocs.io/en/stable/api_cpp.html#_CPPv4N4QBDI7Options24OPT_DISABLE_OPTIONAL_FPRE)
and starts the trace with the caller's rounding and subnormal settings.

The tracer itself allocates while it records memory accesses. If the measured
call is inside the same allocator, [re-entry can deadlock](https://qbdi.readthedocs.io/en/stable/intro.html#limitations)
even with zero Julia heap allocations. The recipe loads the helper once with
[`dlmopen`](https://man7.org/linux/man-pages/man3/dlmopen.3.html) in a separate
namespace so the tracer uses its own allocator. It will fail if it cannot
load in isolation.

Each native trace has a 120-second wall clock limit. Set
`RK_TRAFFIC_TIMEOUT_SECONDS` to a positive integer to change it. The limit
excludes setup, warmup and the Julia checks. A separate native thread can
stop a blocked trace even if the caller cannot run a Julia timer. On timeout
the process exits with status 124 without running cleanup. Discard that
run. A timeout leaves the counts unknown and does not identify the cause.
The [optional tests](test_traffic.jl) check a nested gradient, native
allocations, subnormal handling and a deliberately blocked child process.
They compile a small [AVX regression test](test_traffic.cpp) in a temporary
directory and run it on CPUs with AVX.

| Quantity | What it counts |
| --- | --- |
| Known copy payload | One read and one write of each of 1,024 eight-byte elements, or 8,192 bytes each way. |
| `distinct` | Bytes touched at least once per named array and direction. The trace uses two bits per payload byte for this check. |
| `by_buffer` | Bytes accessed by recorded instructions in each array, counting repeats and overlaps. |
| `observed` | All recorded data reads and writes in the callback, including stack, result handling, array headers, temporaries and library calls. The named arrays are already included. |

Compare the gradient with and without the extra copy. Then check the isolated
copy and two copies from the same source. Distinct source bytes stay fixed
while read volume grows. A library copy can access overlapping blocks even
within a single copy. The gradient itself already reads its output buffer,
so subtracting two distinct counts can hide a copy entirely.

A trace counts accesses on the executing thread. It excludes instruction
fetches, kernel work and other threads. Unknown sizes, oversized repeated
string operations and detected transfers to uninstrumented code invalidate
the trace. Instructions the tracer silently misses remain a coverage gap.
Treat a failed check or unsupported workload as unknown.

**Enzyme attribution.** The trace includes recorded reads and writes of
reverse storage, including reused tape. A tape holds values saved for the
backward pass. Pool sizes describe retained capacity. They cannot say how
often the tape was touched. Name known, stable backing arrays to isolate
their accesses. The remaining bytes mix several sources. Neither that
remainder nor the difference from a primal-only call identifies Enzyme's
share. Use the derivative report to locate relevant operations and controlled
comparisons to test individual changes.

### What reached main memory

Measure dynamic random-access memory (DRAM) separately on an isolated host
with documented memory-controller read and write events. Choose all relevant
channels and sockets. Use the processor's units and check whether the tool
already scaled them. For example, [Intel documents 64 bytes per event on
specific Core processors](https://www.intel.com/content/www/us/en/developer/articles/technical/monitoring-integrated-memory-controller-requests-in-the-2nd-3rd-and-4th-generation-intel.html).
Read counters immediately before and after a long, warmed, untraced batch.
For example, if the host monitor exposes cumulative bytes, pass a function
`controller_bytes()` returning `(; read, written)` to the existing snapshot
hook. Return `missing` in either field with incomplete coverage, lost counts
or ambiguous units. Use just the clean window and its completed call count.

```julia
function dram_per_call(w, controller_bytes)
    c = GradientWorkers.measure([w]; seconds=5, snapshot=controller_bytes).clean
    delta(a, b) = ismissing(a) || ismissing(b) || b < a ? missing : (b - a) / c.calls
    (; read=delta(c.before.read, c.after.read),
       written=delta(c.before.written, c.after.written), c.calls, c.wall_s)
end
```

Repeat with an equal-duration idle window and alternate variants. Report
background and variability. Controller counts include other activity and
writes can drain later. They give a window average, with no attribution to
a function. Leave DRAM bytes unknown without suitable events, access and
isolation. Cache misses have no general conversion to bytes read or written.
