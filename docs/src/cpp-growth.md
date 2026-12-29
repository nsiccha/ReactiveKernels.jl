# C++ vectors that grow

`push!(out, x)` appends to a vector of numbers that the same function body
made (0.2.85 and later), so a filter can be written as the usual loop:

```@example growing
using ReactiveKernels, ReactiveKernelsCpp

@traceable function positive(v)
    out = Float64[]
    for x in v
        x > 0 && push!(out, x)
    end
    out
end

@kernel kept(x::Vector{Float64}) = begin
    y = positive(x)
end

source = cpp_source(kept; want = :y, name = :kept, runtime = :portable)
prepare(kept)([1.5, -2.0, 0.5]), count("rk_cpp::push(rk_context", source)
```

From 0.2.96 the vector may also hold tuples of numbers
(`Tuple{Float64,Int}[]`), `push!` adds to a `Set` the body made, and a local
function of the body may do the appending ([C++ tables, tuples and local
helpers](cpp-tables.md)).

`out` may start as any new vector, such as `Float64[]`, `zeros(n)`, `copy(v)`,
a comprehension or a broadcast, also behind `sizehint!(Float64[], n)` (0.2.133
and later), which returns its vector and changes no value. The loop may read it, write its entries and
assign it another new vector. Each entry is converted to the element type (an
`InexactError`, status 7, where Julia throws one). In the portable runtime a
full vector moves to storage twice as large, so `n` appends take time
proportional to `n`; the old storage is freed with the call's, or by a loop
that frees its temporaries. Static Enzyme differentiates through the moves.

A comprehension of numbers with a filter or nested `for` clauses (0.2.114 and
later), `[v for v in x if v > 0]` or `[i for i in eachindex(a) for _ in b]`,
is these loops written out: the first clause outermost, each later clause's
sequence evaluated for every element of the earlier ones, each element
appended to a fresh vector. A clause of two iterators beside a filter or a
nested clause, and elements that are not numbers, raise `CppEmissionError`.

A sum needs no vector and takes several iterators beside a filter (0.2.289 and
later): `sum(x[i] * x[j] for i in 1:n, j in 1:n if i < j; init = 0.0)`. As in
Julia, no range reads another's index, and the first index runs fastest.
`prod`, `maximum` and `minimum` of a generator translate in the same way
(ReactiveKernelsCpp 0.1.21 and later), with or without `init`, and so does a
function beside the generator, `maximum(abs, (x - m for x in v); init = 0.0)`.
Without `init`, a generator that yields nothing raises an error (status 10)
where Julia does. `sum(x for x in v)` is then zero and `prod(x for x in v)` one.

## One name while it grows

A C++ array value holds its own length, so a second name would miss later
appends. Until the last statement with a `push!` onto it has run, the vector
may therefore have one name only. These raise `CppEmissionError`:

- `other = out`, `view(out, 1:2)` under a name, a tuple or a function that
  holds `out`, while a later `push!` can still lengthen it; assign a copy, or,
  in the portable runtime, take the second name after the loop;
- `push!` onto an input, a function's argument, or a vector that an anonymous
  function or a function passed as a value captures. A local function the
  body calls by name appends to the caller's vectors (0.2.96);
- `for x in out` around a `push!` onto `out`: Julia's loop would visit the new
  entries. A loop over `eachindex(out)` runs over the positions there were at
  its start, as in Julia;
- `push!` inside another expression (`length(push!(out, x))`), and `push!`
  onto a vector of vectors.
