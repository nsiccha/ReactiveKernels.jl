# C++ categorical columns

From ReactiveKernels 0.2.115, a HAVE of [`cpp_source`](cpp.md) or
`cpp_entry` may be a CategoricalArrays column without missing labels, or one
of its labels. The entry takes it as its labels, as a
[JAX module](exported-structs.md) does, never as the pool and the codes
CategoricalArrays stores:

- a column of numbers crosses as a vector of those numbers, in the
  scalar/vector signatures of both runtimes;
- a column of text crosses as a `Vector{String}` input does, in the
  [input record](cpp-aggregate.md) of the portable runtime;
- a label crosses as its number.

## Types and the C signature

Pass the column's own type in `types`:

```text
@kernel counted(theta::Float64, group::AbstractVector{CategoricalValue{Int64,UInt32}}, level) = ...
cpp_entry(counted; have = (:theta, :group, :level), want = :result,
          types = (; theta = Float64, group = typeof(group), level = Int64), name = :counted)
```

The value keeps that type in the translation, so the authored argument type
is checked as it is natively. The portable entry's prototype is

```text
int counted(double rk_theta, const int64_t* rk_group_data, int64_t rk_group_size,
            int64_t rk_level, double* rk_result_data);
```

and a C caller passes the labels, `unwrap.(group)`, as it would pass a
`Vector{Int64}`. Neither the column's length nor its labels reach the source.
`entry.labels` lists the categorical ports.

## What translates

`==`, `!=` and `isequal` of labels, also curried as in `sum(isequal(x), v)`,
compare their numbers or text, as Julia does whichever pools the operands
come from; `unwrap` and `String` give them. From 0.2.118, `in` and `∉`
compare a label with a vector's entries, and a value with the column's
labels, by `==` too. From 0.2.135, `findfirst(isequal(x), v)` gives a
label's position among given levels, or a value's first position among the
column's labels; from 0.2.149, `findall(isequal(x), v)` gives all of them.
The column is measured, indexed, iterated and reduced with a function of each
label like any vector, and a `@traceable` function reads it from its source.

An order of labels is refused with a `CppEmissionError`: `<`, `isless`,
`max`, `maximum`, `sort`, `searchsortedfirst` and the like, also when such a
function is passed on, as in `findfirst(<(x), v)`. Julia orders labels by the
column's levels, which the entry does not hold; compare their positions among
the levels instead, passed as an input of their own. A call that reads the
pool (`levels`, `levelcode`) is refused too, and so are `===` and any other
Base function of a label, such as arithmetic: `unwrap` the label to compute
with its number. Columns with missing labels, categorical matrices, and
labels other than numbers and text are refused when the entry is translated.

For a plain vector of numbers or a portable `Vector{String}`, the default
`DataAPI.levels(g)` returns the sorted distinct entries (0.2.161 and later).
The same compiled entry can read different numbers of groups. For example,
`length(levels(g))` gives 2 for `[5, 3, 5]` and 3 for `[5, 3, 4]`.
Use `unique(g)` when the labels should stay in first-seen order.

## Bindings

The [R bindings](cpp-bindings.md#R) take, for a categorical port, an R
factor or a vector of its labels. A factor's levels are its labels, read as
numbers for a column of numbers; a level that is not a number, or an `NA`,
is an R error naming the entry and the port. Passing a factor's integer
codes as numbers would compute with the wrong labels, so the bindings never
do. The JavaScript bindings take an array of the labels: numbers, or strings
for a column of text.
