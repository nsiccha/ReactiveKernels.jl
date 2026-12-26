# Positions and truth values along a dimension

`any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` of a matrix take
`dims = 1` or `dims = 2` in a kernel. They give Julia's values in native Julia,
JAX, C++, WebAssembly and JavaScript, and in the device form of a method.

## The smallest entry of each row

Each row of `cost` holds the costs of one item's choices. An entry that is not a
finite number stands for a choice that is not allowed. The kernel picks each
row's cheapest choice and reads another matrix there.

```@example along
using ReactiveKernels, ReactiveKernelsJAX, ReactiveKernelsCpp
@kernel cheapest(cost::Matrix{Float64}, value::Matrix{Float64}) = begin
    allowed = vec(any(isfinite, cost; dims = 2))
    at = argmin(ifelse.(isfinite.(cost), cost, Inf); dims = 2)
    choice = getindex.(vec(at), 2)
    chosen = vec(value[at])
end
cost = [3.0 1.0 1.0; Inf 2.0 NaN; Inf Inf Inf]
value = [11.0 12.0 13.0; 21.0 22.0 23.0; 31.0 32.0 33.0]
prepare(cheapest; want = (:allowed, :choice, :chosen))(cost, value)
```

The last row has no allowed choice. `argmin` still gives a position there, the
first, so `allowed` says which rows to use.

The same kernel as a JAX module and as C++:

```@example along
python = jax_source(cheapest; want = :chosen);
cpp = cpp_source(cheapest; want = :chosen, runtime = :portable);
nothing # hide
```

## What the results are

The reduced dimension keeps length one, as in Julia: `vec` drops it.

`argmin(A; dims)` gives an array of positions, each a `CartesianIndex`. These
uses of it translate:

- `getindex.(at, 2)`: the column of each position, or with `1` the row;
- `B[at]`: the entry of `B` at each position;
- `vec(at)`, and one position, `at[3]`, with its numbers `at[3][2]`.

`findmin(A; dims)` gives the entries and their positions as a tuple.

The first of several equal entries is taken. `-0.0` is below `0.0`. A `NaN` is
taken before any number, by `argmin` as by `argmax`. A row without entries has
no smallest one, which is Julia's `ArgumentError`; `any` of it is `false` and
`all` is `true`.

A position in an array never has a derivative. The entries that `findmin` or
`B[at]` gives have one.

## Of a vector

`argmin(x)`, `argmax(x)` and the second value of `findmin(x)` and `findmax(x)`
are integers. `grid[argmax(signal)]` is the grid entry at the first maximum of a
vector of real numbers. The grid can be in any order: `signal = [1.0, 4.0, 4.0]`
picks its second entry. In JAX this works on the device and in `prepare_data`. An
empty vector is an error where the function runs.

## Without allocations

`prepare_nonallocating` keeps the storage of all six functions, the positions
included, so a call after the first allocates nothing:

```@example along
fast = prepare_nonallocating(cheapest, cost, value; want = :chosen)
fast(cost, value)
```

## What is refused

In JAX, C++ and JavaScript, `dims` is written in the call as an integer, and
`x` holds real numbers. A write at positions, `A[at] .= 0`, is refused in JAX,
C++ and JavaScript. Write with one integer for each dimension.
