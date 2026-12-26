# Immutable structs in JAX and C++

A kernel can construct a value of an immutable struct that your program or a
package defines, read its fields, pass it to helpers and apply it.
`jax_source` and `cpp_source` translate the value as the record of its fields
(0.2.51 and later). That includes an `AbstractMatrix` that stores a transform
instead of entries, so `PHI * b` costs what your own product costs.

```@example exportedstructs
using ReactiveKernels, ReactiveKernelsJAX, ReactiveKernelsCpp

struct RowScaled <: AbstractMatrix{Float64}
    scale::Float64
    values::Matrix{Float64}
end
@traceable Base.size(A::RowScaled) = size(A.values)
@traceable Base.getindex(A::RowScaled, i::Int, j::Int) = A.scale * A.values[i, j]
@traceable Base.:*(A::RowScaled, b::AbstractVector{Float64}) = A.scale .* (A.values * b)

@kernel scaled_fit(scale::Float64, values::Matrix{Float64}, b::Vector{Float64}) = begin
    PHI = RowScaled(scale, values)
    f = PHI * b
    y = sum(abs2, f)
end
prepare(scaled_fit; want=:y)(2.0, [1.0 0.0; 0.5 -1.0], [1.0, 3.0])
```

## Construct once, apply often

With `data`, `jax_source` puts a struct that depends on data alone into
`prepare_data`. The module's functions take it as prepared data, apply it and
differentiate through it.

```@example exportedstructs
jax = jax_source(scaled_fit; want=:y, data=(:scale, :values))
print(jax)
```

For C++, emit one entry for the construction and one for the application:

```@example exportedstructs
construct = cpp_source(scaled_fit; have=(:scale, :values), want=:PHI,
    name=:construct_phi, runtime=:portable)
apply = cpp_source(scaled_fit; have=(:PHI, :b), want=:y, gradient=:b,
    types=(; PHI=RowScaled, b=Vector{Float64}), name=:apply_phi, runtime=:portable)
print(cpp_header(apply))
```

Both C records name the struct's fields, with the `rk_` prefix of
[aggregate records](cpp-aggregate.md). In a JAX module, a struct that enters or
leaves a function is the tuple of its fields in declaration order. A vector of
structs in its data is given as [a list of rows](jax-records.md).

## Which method runs

A call runs the method Julia selects for the struct.

- A method you wrote, also one of a Base function such as `*`, is translated
  from its source. For C++ define it with `@traceable`, or supply the source
  through [a provider](cpp-translations.md#Generated-methods). JAX also
  translates a method without loops that is not recorded.
- A constructor needs no annotation unless it loops or branches on a value.
  Move such work into an `@traceable` helper that returns the struct.
- Julia's own array methods read a struct array through `size` and `getindex`.
  `sum(PHI)`, `PHI .* 2`, `PHI[:, 1]` and a product you did not define
  therefore run on the entries your two methods give.

## FlatPPL

`flatppl_source` reads the fields of a struct that is an input, and a package
can choose the form it reads. See [FlatPPL inputs with fields](flatppl-records.md).

## Limits

Arrays held in a struct need `runtime=:portable` in C++. Mutable structs,
writes to a struct array's entries, and library methods of struct arrays with
more than two dimensions raise an emission error. Arrays whose type fixes their
size, such as an `SVector`, and the wrappers of Julia's standard libraries keep
their own translations.

An element of a `CategoricalArray` is its label, a string or a number, not a
record. Pass `prepare_data` the labels, not the codes; it compares them with
`isequal` and `==`. An order of labels, such as `<` or `maximum`, is refused,
because it follows the array's levels, which the module does not hold: compare
the labels' positions among the levels.
