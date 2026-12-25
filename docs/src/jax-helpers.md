# JAX helpers

This guide continues [JAX source](jax.md). For sharing functions across `@rkppl` submodels, see ReactiveKernelsPPL's [JAX submodels](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/jax-submodels).

## Helpers with loops and branches

A helper becomes a named Python function with its method's argument names,
reused by calls with the same argument representation: from recorded source,
or, for a plain helper outside Julia and ReactiveKernels, from its lowered
code. Its Julia docstring accompanies the body; a broadcast vectorizes the
function itself. A leading underscore and ReactiveKernels' own helpers stay
private (`_name`). Arrays, captured numerical values and padded lengths are
normally explicit arguments; a helper carrying loop bounds or reading scan
history stays nested to preserve bounds and history analysis. Nested plate
cells and scan steps are named after the authored values they compute.

A helper translates from recorded source when available: `@traceable` records
it; trailing Vararg arguments (`args...`, `args::Vararg{T,N}`) read as a
tuple, folded by `sum`/`prod(f, t; init)` over their fixed length; `for`
becomes `jax.lax.fori_loop`, `if` becomes `jax.lax.cond`, and `A[i] = v`
becomes `A.at[i].set(v)`, converting `v` to `A`'s element type. Loops and
generators iterate elements, `enumerate` and `zip`. A one-expression
`jax.lax.cond` arm is a `lambda`; a branch between already-bound or literal
values (`s == 0 && x == m ? 1.0 : s`) is `jnp.where`, while any arm that
computes stays lazy. Trace-time conditions (shape or literal tests) become
Python's `if`, so `n == k || throw(...)` reads `if not (n == k): raise
ValueError(...)`. A conditional opens no scope, so a local first assigned in
its arms is defined after it (0.1.621 and later): every arm that completes
assigns it, and the branch returns it with the outer locals its arms assign.
Reading one that some path leaves unassigned, where Julia raises
`UndefVarError`, raises `JAXEmissionError`. An `if` or a loop can also give a
vector another length, `if c; v = v[v .> 1]; end`: the branch or the loop then
returns that length beside the entries. A list of vectors can get other rows
that way, and JAX has the gradient of all but a `while`. A vector of tuples, or
an array that is a matrix padded along another axis afterwards, raises
`JAXEmissionError`. Plain lowered helpers support
straight-line code, terminal forward branches, size guards, immutable closures
and `Base.afoldl`.
Broadcasting `Ref(x)` passes `x` whole. Captures stay runtime inputs; host
`prepare_data` uses the same translation.

For back substitution, use `for i in hi:-1:lo` with signed integer bounds
and a literal `-1`.

Independent copies can use [array operations](jax-array-loops.md).

JAX functions and `prepare_data` translate anonymous functions
(`i -> w[i]`, `(i,) -> w[i]`, `(i::Int) -> w[i]`, `function (i) ... end`
and `do` blocks) passed to `@kernel`, `@traceable`, source-provided or plain
helpers, broadcasts and `map`. [Captured data](jax-base-operations.md#Local-functions-and-variables-that-change), parameters and module globals
stay runtime inputs. Lambda parameters shadow outer names, assignments stay
local and structurally identical bodies share a helper.
Callee loops over data stay runtime loops, maps or scans. Destructuring,
default, keyword or vararg lambda parameters, `return` inside a lambda,
rebinding or mutating outer locals, and returning or storing a callable as a
runtime value raise `JAXEmissionError`.

One recipe can supply a singleton function or type (`f = abs`) for another
to call (`y = f(x)`). The exporter resolves `f` during translation.

`@traceable` methods also accept named keywords, including required and typed
keywords. Calls such as `weighted(xs; scale)` bind by name. Omitted defaults
are evaluated in the helper's module, in declaration order, and may read
positional arguments and earlier keywords. Supplied keywords skip their
defaults. Keyword values and data-derived sizes remain runtime arguments in
both host preparation and JAX functions.

A captured `NamedTuple` of data can be read whole (e.g. `metadata = (; weights = w, indices = idx)` passed to `weighted(x, metadata)`). It crosses as a Python tuple of its fields, indexed by position (`metadata.weights[1]`). Each array field becomes a typed module constant (`METADATA_WEIGHTS = jnp.asarray(..., dtype=jnp.float64)`) keeping Julia's shape, element type and one-based reads; a record holding arrays is itself a module constant (`METADATA = (METADATA_WEIGHTS, METADATA_INDICES)`), while a record of numbers stays a static literal that can size allocations. Function or type fields raise `JAXEmissionError`.

Field names from `keys(record)` or `record::NamedTuple{names}` stay structural through locals and helper calls (e.g. `getproperty(record, first(keys(record)))` in host preparation and JAX functions); numerical fields and array lengths remain runtime values.

For structs you define, see [immutable structs](exported-structs.md).

A helper writing an argument in place (`rv[k] = x`, or via a callee; host also `push!`, `sort!`) writes the caller's array whether read or not. Host preparation (RK 0.1.278) passes the caller's own local (copying inputs or constants, using a list when grown); slices or non-local expressions raise `JAXEmissionError`. Device functions (RK 0.1.303) also return written arrays for caller rebinding, including through loops and branches (0.1.304); un-rebindable writes raise `JAXEmissionError`.

A package-generated method (such as a macro-generated method in the caller's module) cannot carry `@traceable`. Instead, keep its `TraceableSource` (argument names, body, globals module) and register a provider once via `register_source_provider!` in the ReactiveKernels extension's `__init__`. When no built-in or `@traceable` translation applies, the emitter calls the provider with `(f, Tuple{argtypes...})`, expecting `nothing` or the matching `TraceableSource`.

The example below stands in for such a package. Its macro defines the method and keeps its source.

```@example jax
using ReactiveKernels

const GENERATED = Dict{Any,TraceableSource}()

macro generate(def)
    call, body = def.args
    names = Tuple(arg.args[1] for arg in call.args[2:end])
    source = TraceableSource(names, body, __module__)
    :($(esc(def)); GENERATED[$(esc(call.args[1]))] = $source)
end

@generate function decay_sum(x::Vector{Float64}, rate::Float64)
    total = zero(rate)
    for i in 1:3
        total = total + x[i] * exp(-i * rate)
    end
    if rate > 0
        total = total / rate
    end
    return total
end

provide_source(f, argument_types) = get(GENERATED, f, nothing)
register_source_provider!(provide_source)

@kernel decayed(x::Vector{Float64}, rate::Float64) = begin
    value = decay_sum(x, rate)
    return value
end

print(jax_source(decayed; have = (:x, :rate), want = :value))
```

Body-level returns, including `condition || return fallback(...)`, keep the continuation lazy. Returns inside loops remain unsupported. In device code, `continue` skips the iteration’s remaining statements and `break` exits the nearest loop. A vector loop (`for value in values`) binds a loop-local name. Bounded loops with early exits or padded lengths can stop at the active prefix and retain a guarded scan for reverse AD. Unbounded loops need an authored rule for reverse AD. Under `jax.vmap`, both skip lanes outside their branch. On CUDA, pure scalar recurrences using supported Float64 arithmetic can execute in one Pallas Triton kernel. Other bodies use ordinary JAX control flow. Host `prepare_data` supports the same exits. [`cpp_source`](cpp.md) asks the same providers. Native execution runs the original method.

`@inbounds` and `@simd` preserve the source loop. Chained comparisons evaluate a shared middle operand once and reach later operands only when earlier comparisons succeed. Plain helpers accept acyclic forward joins and static Boolean `Val` parameters. Helpers can destructure numerical arrays and use `firstindex`, `lastindex`, integer parity predicates, and floating-point `copysign`.

A numerical helper may return a scalar or `nothing`; consume that result inside the program with `something` or `isnothing`. Device branches carry a presence flag and the scalar, while host preparation keeps ordinary Python values. A numerical vector prefix `c[1:n]` carries its runtime length and checks bounds. `evalpoly(x, c)` for real vectors retains Horner's loop over that logical length, including a runtime prefix; unused coefficients contribute neither values nor derivatives.

Conditional arrays and tuple fields retain their logical lengths, including
when destructured. A bound such as `min(n, length(row) - 1)` keeps a runtime
range bounded by the row's capacity. Numerical matrix allocation can use a
bounded dimension, such as `Matrix{Float64}(undef, length(row), 2)`, and
several axes may share that logical extent. Independently padded dimensions
remain unsupported. Array lengths and loop bodies are never copied from a
sample dataset into emitted source.

A source `ntuple(j -> expression, Val(N))` records its authored field count, with runtime captures; a splatted tuple (`(a, rest(...)...)`, `f(t...)`) passes its fields, so recursion over a record's names unrolls over them. A homogeneous numerical tuple supports computed integer reads, such as in a loop, through a bounds-checked array view; the loop stays a runtime loop.

A device helper can allocate `Vector{Vector{Float64}}(undef, k)`, fill slots with fixed-width numerical rows, and use `isassigned(rows, i)` to skip earlier assignments. Sizes such as `isempty(ids) ? 0 : maximum(ids)` use bounds from prepared integer data (including ragged cells); allocation and iteration stay runtime array operations. Assignment state travels with storage through loops and branches; missing references and invalid indices raise on read (`isassigned` returns false).

Fixed-width rows accept fresh authored shapes (`[a, b, c]`, `zeros(3)`). Variable row shapes need a ragged representation, and mutating stored row aliases or a helper's buffer/row argument raises `JAXEmissionError`. Buffers are consumed inside the program by indexing or plates, not as direct public outputs.

## Prepared kernels a kernel calls

A prepared kernel that a kernel calls, as a statement's whole right-hand side
(`a = child(x, s)`) or inside an expression (`y = child(x, s) + other(x, s)`),
becomes a named Python function translated from its plan. It keeps its own
`simplify` setting, whatever the setting of the export around it, as a native
caller keeps it: the literal child of `prepare(spec; simplify = false)` is not
rewritten, and a simplifying child keeps its stable forms in a literal export.
A literal child's function is `jax.jit`ed, so JAX's reverse sums the
derivative contributions inside it before they meet the caller's, as Enzyme
does for the call a native caller keeps. A caller's later read of a shared
input then cannot fall between two of the child's terms that cancel, such as
`loggamma(x + n) - loggamma(x)` at `x = 2^62`, where `x + n == x`. Arguments
known while tracing (a literal size, a signed zero) stay static in that call.

A batched kernel, `plate(spec; have, want, batched)`, is a `jax.vmap` of its
scalar cell over the batched ports, the other ports passed whole, and the
cells' values summed (`reduce = :+`, the default) or returned as an array
(`reduce = nothing`). Another reducer raises `JAXEmissionError`. The cell keeps
its lazy branches, and the program and its gradient have the same size for
any number of cells.
