# C++ workspaces

This guide continues [C++ source](cpp.md) and
[C++ gradient entries](cpp-gradient.md). A portable entry allocates its
arrays with `malloc` and frees them before it returns. A program that calls
it many times, such as a sampler, can hand it a workspace instead, which keeps
the freed memory for the next call (ReactiveKernels 0.1.579 and later).

## Entries

Each portable entry `name` is also `name_ws`, which takes a caller-owned
workspace as its first argument, and `name_workspace_new` and
`name_workspace_free` make and free one. `cpp_header` declares them beside
the entry, with the opaque type `rk_cpp_workspace`:

```@example cppworkspace
using ReactiveKernels, ReactiveKernelsCpp

@kernel pair_products(q::Vector{Float64}, s::Float64) = begin
    lp = begin
        v = 0.0
        for i in 1:length(q)
            c = [q[i] * s, q[i]]
            v += c[1] * c[2]
        end
        v
    end
end
source = cpp_source(pair_products; want = :lp, name = :pair_products, runtime = :portable)
print(cpp_header(source))
```

A call given a workspace takes the arrays it allocates, and the tapes of its
derivative rules, from the workspace, and gives them back there when it frees
them. The workspace keeps the blocks given back, one list per power-of-two
size, so a repeated call whose inputs are no larger allocates nothing; a call
with larger inputs allocates what it lacks once. `name(...)` is
`name_ws(NULL, ...)`, which allocates with `malloc` and frees with `free`.
Values and statuses are the same with and without a workspace, bit for bit.
A failed call also gives its blocks back.

A workspace serves one call at a time, so give each thread its own. It keeps
the blocks of its largest call until `name_workspace_free` frees them with the
workspace; freeing a null workspace does nothing, and `name_workspace_new`
returns null if it cannot allocate. The workspace is plain C++ over `malloc`
and `free`, so it builds wherever the entry does.

This host calls the entry a thousand times through one workspace and checks
each value against a call without one:

```@example cppworkspace
host = raw"""
#include "pair_products.h"
int main() {
    const double q[] = {0.5, -1.0, 2.0};
    double plain = 0.0, reused = 0.0;
    if (pair_products(q, 3, 1.5, &plain) != 0) return 1;
    rk_cpp_workspace* workspace = pair_products_workspace_new();
    if (workspace == nullptr) return 2;
    for (int call = 0; call < 1000; ++call)
        if (pair_products_ws(workspace, q, 3, 1.5, &reused) != 0 || reused != plain) return 3;
    pair_products_workspace_free(workspace);
    return plain == 1.5 * (0.25 + 1.0 + 4.0) ? 0 : 4;
}
"""
compiler = Sys.which("c++")
compiler === nothing && error("this example requires a C++17 compiler")
mktempdir() do directory
    write(joinpath(directory, "pair_products.cpp"), source)
    write(joinpath(directory, "pair_products.h"), cpp_header(source))
    write(joinpath(directory, "host.cpp"), host)
    executable = joinpath(directory, "host")
    run(`$compiler -std=c++17 -fno-exceptions $(joinpath(directory, "pair_products.cpp")) $(joinpath(directory, "host.cpp")) -o $executable`)
    run(`$executable`)
end
(; same_values = true)
```

## Gradients

Use `name_gradient_ws(workspace, ...)` to reuse storage for the primal's
arrays, derivative-rule tapes and Enzyme's shadows of the arrays.
`name_gradient(...)` passes a null workspace. Both entries produce the same
gradients bit for bit.

Since ReactiveKernels 0.2.36, both entries pass the workspace to Enzyme
as a constant (`enzyme_const`). The runtime registers `workspace_take` and
its deallocator `workspace_give` together in `__enzyme_allocation_like`.
Enzyme then returns shadow blocks to the same workspace and recognizes
the program's own calls to `workspace_give` as frees.

This requires libEnzyme `f413cd6f` or later. The build required for called
bodies in [C++ gradient entries](cpp-gradient.md) (`8c0a239e`) includes
that change. An entry that allocates an array and calls a derivative rule
with several partials can need `105f4496`, as that guide describes.

[`cpp_library`](cpp-library.md) builds such a source, and that page lists the
compiler calls and passes.

Enzyme's own caches are not the program's arrays: they come from `malloc`,
or from Enzyme's pool (see [C++ gradient entries](cpp-gradient.md)). With
`-enzyme-pool-allocations=caller`, the pool is the workspace's own: the first
gradient call makes it, and freeing or clearing the workspace destroys it.
With both, a repeated gradient call allocates nothing. Enzyme's per-thread
pool alone made the `@rkppl` sampler's gradient take 0.85 to 0.96 times as
long at 100, 230 and 761 days, equal bit for bit. On EpiNow2's frozen
models, with that pool (libEnzyme `e1fb0f5d`):

| Gradient | Pool | Allocations per call, before → with a workspace | Time with a workspace |
| --- | --- | --- | --- |
| `@rkppl` sampler, 42 cases | on | 31–189 → 0 | about 0.97 of the pool alone |
| `@rkppl` sampler, 42 cases | off | 219–829 → 171–628 | 0.925 |
| product-form GP | on | 10–14 → 0 | unchanged |

The workspace's own pool, on the `@rkppl` sampler at 100 days (16 points,
libEnzyme `a7114796`, GCC at `-O2`, on a loaded host, so read the ratios):

| Pool | Allocations per call, without → with a workspace | Time with a workspace, to no pool |
| --- | --- | --- |
| none | 864 → 714 | 1 |
| per thread | 150 → 0 | 0.88 |
| the workspace's own | 864 → 0 | 0.87 |

The three give the same values and gradients, bit for bit. A call without a
workspace has no pool of its own, so it allocates as without one.

The per-thread pool builds on Linux only; the workspace's own pool builds
wherever the exported C does. Each exported file defines Enzyme's
`__enzyme_pool_create` and `__enzyme_pool_destroy` as weak symbols, so two
such files link into one library. On macOS the C backend prints no weak
attribute, so there two files collide on them: link one exported file per
library.

## Bindings

The [R and JavaScript bindings](cpp-bindings.md) call each entry through its
`_ws` forms. Each entry has one workspace, made at its first call, shared by
its value and gradient bindings and kept while the library or module is
loaded. R calls `.Call` functions one at a time, and a WebAssembly module runs
one call at a time, so no workspace serves two calls at once. Where a
workspace cannot be made, the entry allocates with `malloc`.

## Storage within a call

Since ReactiveKernelsCpp 0.1.15, a portable plan can release an array
between steps, including inside one plate cell. For example, if `a` feeds
both `s = sum(a)` and `b = a .+ s`, the next step can reuse the block
that held `a`. A chain of such steps needs two vector blocks. Each step
finishes reading the old vector before its block goes back to the workspace.
A step that returns a number, such as `sum(v .+ s)`, can also release its
temporary vector before the next step.

The plan keeps its results and any block still reachable through a live
array, view or tuple. It waits while a function, transpose, deferred
expression, gathered view or nested array can hide a reference. Each plan
releases only blocks allocated since it began. Without a workspace, a
release frees the block. The call releases the remaining blocks on return.

Since 0.1.536, `while` and `for` loops, scans, plates, generator
reductions and a broadcast's element loop mark the call's storage before
they start. When each iteration begins, and after the loop, they free what
was allocated since the mark unless a local assigned in the loop still holds
it, such as the new value of a rebound local or an alias of its previous
one. Since ReactiveKernelsCpp 0.1.10 this also holds for a local that the body
of a generator or comprehension assigns. Each iteration still allocates
its new arrays. A loop whose code allocates nothing gets no mark.

[Nested results](cpp-arrays.md#nested-results-and-stacking) retain storage.

The portable runtime also hands over storage that only one name holds at that
name's last read (0.1.543 and later), where a copy would be the only other
holder. Such storage is a fresh allocation, like `zeros(n)` or a `copy`, and
since 0.2.103 also the numerical result of a dotted expression, a plate, a
comprehension, `vcat` or `hcat`. It is held by a computed argument, by a local assigned once and read once in the
same loop body or function, or by a plan value one recipe input reads. A
kernel, authored source, `copy` or `identity` takes it, and so does a kernel
parameter read once outside any loop or closure. A `copy` of storage taken
this way is that storage: a kernel that copies a fresh workspace before
writing it writes the caller's allocation, and returns the same values with
one array fewer. Everything else keeps its copy, including a name read again
or read in a loop or closure its value comes from outside of, a value the
kernel also returns, and an argument of a loop body, an ODE right-hand side or
a branch, which may read it again. A declared-type check reads no runtime
value and does not count. The exception runtime copies as before.

A chain of vector operations allocates less in both runtimes (0.2.103 and
later). `cumsum` writes its sums over an array handed to it this way when the
element type stays the same; the exception runtime does so only for an array
the call's own argument computes. `vcat` computes its last dotted operand
straight into its result when only names and literals follow it and it already
has the result's element type. `cumsum(vcat(v, exp.(w)))` then allocates one
array instead of three. Values and the order of errors stay Julia's.

Element accesses of an array of numbers copy what they read, so a local
read whole once after accessing its elements, such as `X = copy(W)` written
row by row and then returned, still hands its storage over at that read
(0.1.666 and later). A record hands its storage over field by field: a tuple
literal holds its arrays' storage alone when each array is fresh or a local's
last read, and a name holding such a record, read only field by field with
each field read once, gives each field's storage to that field's reader. A
field read is `p[1]`, `p.rows`, a destructuring `(X, c) = p`, or a call that
passes `p` to a kernel reading only some of its fields, as a resolved
method's kernel calls its children. So a helper returning a fresh window in
a tuple, `(X, count)`, hands `X` to a caller's `copy(p[1])`. A field read
twice or by two kernels, a record that is also read whole, and a read in a
loop keep their copies. A call of a `@traceable` function that its recorded
source translates takes storage like an authored source.
