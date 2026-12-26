# Rows of records in JAX data

A kernel can take a table as a vector with one record per row. The record is a tuple, a
named tuple or an immutable struct, and its fields may be such records in turn
(RK 0.2.339).

```@example jaxrecords
using ReactiveKernels, ReactiveKernelsJAX

struct Dose
    amount::Float64
    time::Float64
end
struct Visit
    subject::Int
    dose::Dose
end
@kernel visits(rate::Float64, rows::Vector{Visit}) = begin
    left = plate(rows, Ref(rate)) do r, k
        r.dose.amount * exp(-k * r.dose.time)
    end
    total = sum(left)
end
jax = jax_source(visits; want = :total, data = (:rows,))
visits(0.5, [Visit(1, Dose(10.0, 0.0)), Visit(2, Dose(20.0, 2.0))])
```

Give `prepare_data` the list of rows. A row, and each record in it, is a dict by field name
or a tuple in field order. These `rows` are the two above, one in each form:

```text
[{"subject": 1, "dose": {"amount": 10.0, "time": 0.0}}, (2, (20.0, 2.0))]
```

With `prepared = module.prepare_data(rows=rows)`, the total is
`module.kernel(0.5, **prepared)`.

`prepare_data` returns the table by columns: the tuple of the fields, each one array, or
such a tuple where the field is a record. The generated functions take only that form, and
raise a `TypeError` for rows.

A dotted call applies its function to each row (RK 0.2.353), as `map` does. This total is the
one above:

```@example jaxrecords
@traceable amount_left(r, k) = r.dose.amount * exp(-k * r.dose.time)
@kernel dotted_visits(rate::Float64, rows::Vector{Visit}) = begin
    total = sum(amount_left.(rows, rate))
end
jax = jax_source(dotted_visits; want = :total, data = (:rows,))
dotted_visits(0.5, [Visit(1, Dose(10.0, 0.0)), Visit(2, Dose(20.0, 2.0))])
```

Beside the rows, numbers, `Ref`s and vectors may stand, of which one with a single entry
repeats. `jax_source` refuses a matrix or a tuple there. Computed masks may select the rows and
the vectors, `f.(rows[keep], w[keep])`. As in Julia, the module raises an error where they
select different numbers of entries and neither number is one.

A field may also be a vector of numbers with a length of its own in each row, unless it is
inside another record. Rows with a vector inside another record stay a list. A statement that
only `prepare_data` computes can read them in any way. The generated functions can read a row
at a fixed index, as in `rows[1]`; `jax_source` refuses `length`, `end`, a loop, a
comprehension and a `plate` over them. Make the vector a field of the row to use those.
