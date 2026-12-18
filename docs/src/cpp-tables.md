# C++ tables, tuples and local helpers

Preparing data for a model often builds a lookup table, sorts records or
groups rows. From 0.2.96, `cpp_source` translates the usual Julia spelling of
that work in both runtimes: `zip`, loops that destructure tuples, vectors of
tuples and their order, `Dict` and `Set`. It also translates a local function
that appends to the caller's vectors, `(; a, b) = x`, a module's `const`
integer code, `iszero` and `>(c)`.

```@example tables
using ReactiveKernels

@traceable function totals(group, amount)
    sums = Dict{Int,Float64}()
    for (g, a) in zip(group, amount)
        sums[g] = get(sums, g, 0.0) + a
    end
    keys_in_order = sort!(collect(keys(sums)))
    [sums[g] for g in keys_in_order]
end

@kernel grouped(group::Vector{Int64}, amount::Vector{Float64}) = begin
    y = totals(group, amount)
end

source = cpp_source(grouped; want = :y, name = :grouped, runtime = :portable)
prepare(grouped)([2, 1, 2, 3], [1.0, 0.5, 2.0, 4.0]), occursin("rk_cpp::dict_set", source)
```

## Tuples and their order

`zip(a, b, …)` of vectors and unit ranges gives the tuples up to its shortest
part, as Julia's `Zip` does. A loop or a comprehension can destructure each
entry, also nested (`for (i, (a, b)) in …`), and `collect(zip(…))` or
`collect(enumerate(x))` is a vector of tuples. `push!` appends a tuple to such
a vector, converting each field to the element type.

A vector of tuples of numbers is ordered by Julia's `isless`: field by
field, NaN after every number and -0.0 before 0.0. `sort`, `sort!`,
`sortperm`, `unique`, `searchsortedfirst` and `searchsortedlast` all use this
order, and so does `issorted` (0.2.98 and later) of a vector of numbers or
tuples. The `by` keyword of `sort`, `sort!` and `sortperm` computes each key
once and sorts stably, as Julia's default algorithm does. `sort!` sorts a
vector of the body in place; `sort!(unique(v))` sorts the new vector.

## Vararg arguments

A call of an `@traceable` method whose last formal is a Vararg one
(`args...`, `args::T...`, `args::Vararg{T,N} where {N}`; 0.2.98 and later)
binds the leading formals one to one and the Vararg name to the trailing
arguments as one tuple, of the length the call gives, as `jax_source` does;
`N` reads that length. The body reads the tuple with `length(args)`,
`args[i]`, `for a in args`, and `sum` or `prod` (`sum(length, args; init =
0)`). Those fold a tuple from the left as Julia does: from `init` or the first
term, small integers and `Bool` widened to `Int`, each step in the type
`Base.add_sum` or `Base.mul_prod` gives. `sum` of an empty tuple without
`init`, which Julia always throws for, raises `CppEmissionError`. A call with
array arguments makes a tuple of arrays, which needs the portable runtime (see
the end of this page). `break` and `continue` in a loop over the tuple are not
translated yet, nor is `findfirst`, whose `nothing` has no C++ value.

## Dict and Set

A `Dict` or `Set` whose keys and values are numbers or tuples of numbers is a
hash table of the call. The translated operations are:

- `Dict{K,V}()`, `Set{T}()`;
- `Dict(pairs)`, `Set(values)` and their generator forms
  (`Dict(p => i for (i, p) in enumerate(v))`);
- `d[k]`, `d[k] = v`, `get`, `get!`, `haskey`, `length`, `isempty`;
- `x in s`, `push!(s, x)`;
- `getindex.(Ref(d), keys)`.

A `Dict{K,Int}` that an `enumerate` loop fills with first positions,
`get!(d, v, i)`, and that is then only read by `get`, keeps its sorted lookup
([C++ translations](cpp-translations.md)).

Keys compare as Julia's `isequal` does: all NaNs are one key, and -0.0 is a
different key from 0.0. A missing key is Julia's `KeyError`. The portable
runtime reports it as status 3; the exception runtime throws
`std::out_of_range`. A key must already have the table's key type (`d[1]` of a
`Dict{Float64,…}` is refused): Julia finds a key of another type by `isequal`
and `hash`, which the generated code does not reproduce.

Julia iterates a table in the order of its own hash function. The generated
code does not reproduce that order, so the only reading of the entries is a
sorted one: `sort!(collect(keys(d)))`, `sort(collect(values(d)))` or
`sort(collect(s))`. Any other loop over a table, or `keys`, `values`, `pairs`
or `first` of one, raises `CppEmissionError`.

A table, like a vector that grows ([C++ vectors that grow](cpp-growth.md)),
is filled only through the name that made it. A second name (`e = d`) is
refused, and a function the table is passed to may only read it.

## Local helpers that append

A local function that appends to vectors of the function around it, or fills
its tables, is translated by running its body at each call. Julia's local
function shares those variables with its scope, so the vectors grow where the
caller's do:

```@example tables
@traceable function split_by_sign(v)
    low = Float64[]
    high = Float64[]
    record!(x) = x < 0 ? push!(low, x) : push!(high, x)
    for x in v
        record!(x)
    end
    vcat(low, high)
end

@kernel signs(x::Vector{Float64}) = begin
    y = split_by_sign(x)
end

cpp_source(signs; want = :y, runtime = :portable) isa String, prepare(signs)([1.0, -2.0, 3.0])
```

The call evaluates its arguments first, in order. The body reads each name it
does not bind as that name is at the call, as Julia does. A call where a scope
around it binds such a name anew (a loop variable, a `let` or a `local` of the
same name) is refused, because the body would read the inner name. The body
may not `return`, call itself or assign a local of the scope around it. A
local function that appends to nothing it captures is an ordinary
function value, translated as a closure.

## Other forms

- In a helper's body, `(; a, b) = x` reads `x.a` and `x.b`, with `x`
  evaluated once.
- A module's `const` integer or Boolean (`const NORTH = 1`) is written as its
  value, since Julia does not let it change. A floating-point constant, and a
  global that is not `const`, stay runtime HAVE inputs.
- `iszero(x)` and `isone(x)` of a number are `x == 0` and `x == 1`.
- `>(c)`, `<=(c)` and the other one-operand comparisons are functions of
  their first operand, as in `all(>(0), k)`.
- A type parameter bound such as `AbstractVector{<:Integer}` in a helper's
  argument type is Julia's `where` type.

The exception runtime refuses a tuple that holds arrays, so a helper returning
`(; low, high)` of vectors needs the portable runtime, which
[`cpp_entry`](cpp-bindings.md) and the WebAssembly bindings use.
