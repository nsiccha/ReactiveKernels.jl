# ReactiveKernels

ReactiveKernels prepares reusable Julia computations from the values you have to the values you want.

Install from a source checkout; this shell command resolves its pinned dependencies:

```sh
git clone https://github.com/nsiccha/ReactiveKernels.jl.git
cd ReactiveKernels.jl
julia --project=packages/ReactiveKernels deps/source_dependencies.jl
julia --project=packages/ReactiveKernels
```

The prepared function evaluates the affine transformation at the supplied input, scale and offset:

```@example start
using ReactiveKernels

@kernel affine(x, scale, offset) = begin
    value = scale * x + offset
end
f = prepare(affine)
f(2.0, 3.0, 1.0)
```

Preparation chooses the computations needed for a requested output. Calling
`f` runs the prepared Julia function; the inputs remain ordinary runtime
values. The graph itself is pure. Optional state and buffer interfaces have
explicit ownership contracts.

[Graphs and queries](graphs.md) explains the input/output boundary.

## A statement writes only into its own arrays

A kernel computes a value once and shares it, and it runs a statement only where
the output needs it. A statement that changed another statement's array would
give a number that depends on that choice. `@kernel` therefore refuses a
statement that writes into an array it did not make: another statement's, an
input of the kernel, or one that a scan step or a plate cell receives. The same
holds for a default argument and for an `inv` definition. Make the array and
write into it in one statement:

```@example start
@kernel raised(w) = begin
    total = begin
        a = exp.(w)
        a[1] += 1.0
        sum(a)
    end
end
prepare(raised)([0.0, 0.0])
```

For example, `sort!(ifelse(flag, x, w))` changes the selected input. Use
`sort(ifelse(flag, x, w))`. When each entry of `rows` is an array, copy the
entry before changing it, as in `append!(copy(rows[k]), z)`. The check
recognizes `k::Int` as a single index. With an untyped `k` it can miss the
write, since `rows[k]` could also be a fresh slice.

A write is `a[i] = v`, `a.x = v`, `a .= v`, an update such as `+=` of an entry,
or a call `f!(a, …)`, on any path through the statement. The check reads the
statement and does not run it. It misses some writes: above all those of a
function whose name does not end in `!`, those of a function `f!` of yours into
a later argument, and those through a wrapper or container it does not know.
Preparation looks further and [refuses a call](inputs.md) in which it finds a write.
A function without `@traceable` that writes into its argument and has no `!` in its
name can still give a wrong number. The check also refuses some correct statements,
above all a call `f!(x, a)` that only reads `x`. Mark `f!` `@traceable` and call it in
a function whose name has no `!`.

The check follows tuple assignments, arguments passed with `...` and names
reassigned by a local function. For some calls the result depends on the
declared type. With `x::Vector{Float64}`, both `float(x)` and `permutedims(x)`
share storage with `x`. With `x::Vector{Int}`, `float(x)` makes a new array.
The check can miss a write if the type is unknown or the argument is an
intermediate expression.
If the write is safe only because `copy` or `similar` makes a new array, a
surrounding function must bind that name to Julia's function and keep it
fixed. The kernel checks the binding when it is defined.

A kernel written inside a function can use the function's local variables, and
an equation reads them each time it runs. An equation that is only a call, such
as `y = g(x)`, is the exception: it keeps the function that the local `g` held
when the kernel was built. So build the kernel after the last assignment of `g`.

A draw from one of Julia's random generators, such as `randn()`, is refused for
the same reason: all cells of a plate, or all calls with bound data, could get
the same number. Use a key and a counter instead ([random draws](random.md)). The
check does not find a draw in a function that the statement calls.

[Bound regression](bound-regression.md) uses one graph for preparation,
prediction and residual evaluation.

For probabilistic programs, the nested package
[ReactiveKernelsPPL](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/rkppl) adds parameter declarations, transformations and
log-density queries. ReactiveKernels prepares computations; it does not choose
an inference method for you.
