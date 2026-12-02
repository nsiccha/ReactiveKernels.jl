# JAX structure read-out

`jax_source(built, plan; structure = true)` describes observed statements'
distribution parameters and the parameter elements each observation reads.
Consumers can derive reparametrizations without manual model descriptions.
`prepare_data` computes indices and weights from bound data; one module serves
every data set.

```@example jax_structure
using ReactiveKernels, ReactiveKernelsPPL

model = @rkppl begin
    mu_a ~ Normal(0, 1)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    beta ~ Normal(0, 1)
    a[1:J] .~ Normal.(mu_a, sigma_a)
    c[1:J] .~ Normal.(0, 1)
    centred = c .- sum(c) ./ length(c)
    mu = a[g] .+ beta .* x .+ centred[g]
    y .~ Normal.(mu, sigma_y)
end
plan = model(; J = 2, g = [1, 2, 1], x = [0.0, 1.0, 2.0]) | (; y = [0.0, 5.0, 4.0])
source = jax_source(build_kernel(plan), plan; structure = true)
filter(contains(r"^(def (observation_reads|structure_values)|STRUCTURE)"), split(source.text, '\n'))
```

Without `structure`, the module is unchanged.

## Dictionary layout

Keys are Python strings. Entry points separate metadata, data-only tables
and values at a point.

### `STRUCTURE`: program metadata

| Access | Contents |
| --- | --- |
| `STRUCTURE["statements"]` | Dictionary keyed by observed statement name, such as `"y"` |
| `STRUCTURE["statements"][statement]` | Dictionary with `"family"`, `"link"`, `"observations"` and `"roles"` |
| `entry["family"]`, `entry["link"]` | Family and link names, such as `"Gaussian"` and `"identity"` for the Normal likelihood above; `None` when undescribed. A caller-owned law has its constructor name as family and `None` as link. |
| `entry["observations"]` | Name of the observed data value |
| `entry["roles"]` | Dictionary keyed by role: `"location"` (on the link scale), `"scale"`, `"trials"`, `"nu"`, or additional `"predictor_2"`, … roles present in that statement. Caller-owned laws use `"argument_<k>"` or keyword names; `"other"` covers parameters no other role reads and has no `"value"`. |
| `STRUCTURE["values"][name]` | `{"linear_in": [parameter_name, ...]}` for each retained named value found linear in some parameter |

For `role = entry["roles"][role_name]`:

| Field | Contents and presence |
| --- | --- |
| `"feeds"` | Always one of `"parameter"`, `"data"`, `"constant"`, `"computed"` |
| `"value"` | When available: a parameter or data **name**, a constant literal, or a computed name/expression string. Absent for `"other"` and unfollowed law arguments. |
| `"reads"` | List of parameter names the analysis found; present with parameter dependence when the analysis is available |
| `"linear_in"` | List of those parameters with no nonlinear operation applied to them; present alongside `"reads"`, possibly empty |
| `"arrays"` | Present alongside `"reads"`: dictionary from parameter name to a **list of term descriptors**, including scalar parameters |

A term descriptor always has `"form"`. Its other fields describe availability,
not numerical coefficients:

| `"form"` | Descriptor fields |
| --- | --- |
| `"index"` | `"weight": "data"` or `"none"` |
| `"shared"` | `"rows"` and `"columns"`, each `"data"` or `"none"` |
| `"matrix"` | `"weight": "data"` or `"none"` |
| `"everything"` | No coefficient fields |

`"weight_reads"`, when present, is a list of parameter names **on that term
descriptor**: `role["arrays"][parameter][term_number]["weight_reads"]`.
It is omitted when empty. A missing `"arrays"` or `"reads"` field is not an
empty dependency list: the role may be data, constant, or not analyzed.

### `observation_reads(prepared)`: data tables

Pass the `prepare_data` dictionary as one argument. The result is
`reads[statement][role_name][parameter_name]`: term dictionaries in descriptor
order, with **no** `"statements"`, `"roles"` or `"arrays"` wrapper.
Statements without tables have empty dictionaries; roles without tables are absent.

Let `N` be the statement's observation count and `P` the parameter's element
count. Here `i` and `j` are Python positions starting at zero:

| `"form"` | Runtime term keys and shapes | Contribution when coefficients are available |
| --- | --- | --- |
| `"index"` | `"form"`, `"index"`: integer array `(N,)`, `"weight"`: array `(N,)` or `None` | `weight[i] * parameter[index[i] - 1]` |
| `"shared"` | `"form"`; `"rows"`: array `(N,)` and `"columns"`: array `(P,)`, each **omitted** when its descriptor says `"none"` | `rows[i] * sum(columns[j] * parameter[j])` |
| `"matrix"` | `"form"`, `"matrix"`: array `(N, P)` | `sum(matrix[i, j] * parameter[j])` when the descriptor's `"weight"` is `"data"` |
| `"everything"` | Only `"form"` | Every element may be read; no coefficients provided |

Index **values** are 1-based positions in Julia's column-major array order,
between 1 and `P`. An array of one element that every observation reads has
the index 1 throughout.
For the example's identity-transformed blocks, the packed zero-based position
is `parameters(prepared)[name]["start"] + index[i] - 1`.

A parameter-dependent multiplier or nonlinear operation can make coefficients
unavailable. The read still identifies its elements. In particular, a matrix
term still carries `"matrix"` when its descriptor says `"weight": "none"`;
that matrix alone is not the full coefficient. `"weight_reads"` stays in
`STRUCTURE`, never in these runtime terms. In the example, `c` has an index
term plus a shared term with rows `-1/J` and columns `1`, expressing subtraction of its
mean without constructing a dense centering matrix.

### `structure_values(u, **prepared)`: values at a point

| Access | Contents |
| --- | --- |
| `result["statements"][statement][role_name]` | The role's numerical value; no intermediate `"roles"` key |
| `result["values"][name]` | The numerical value named under `STRUCTURE["values"]`; no `"linear_in"` wrapper |

Values keep their model shapes: a shared scale is a zero-rank JAX array,
an observation-varying location has length `N`, and group values keep their
group length. Constant roles are omitted; their literals are in `STRUCTURE`.
Nonconstant roles are included when their values are available in the graph.

With [`cells`](jax-centering.md), the signature is
`structure_values(q, chart, **prepared)`. It returns values at the corresponding
model point, in the same nesting and shapes.

## A consumer of the example

After `write("structured.py", source)`, run
`python examples/jax_structure.py structured.py` with a Python that has JAX.
It prints all three read-outs for this three-row binding and checks another
binding and point: read terms reconstruct `mu`, agreeing with its evaluated
value. Reconstruction assumes data-only coefficients and no additive data
offset; it cannot generally evaluate nonlinear roles.

The documentation build executes the Julia model and displays this consumer's
source. Run the Python command to execute its checks.

```@example jax_structure
using Markdown # hide
path = joinpath(pkgdir(ReactiveKernels), "examples", "jax_structure.py") # hide
Markdown.parse("```python\n" * read(path, String) * "\n```") # hide
```

## What is followed

The read-out evaluates the model's definitions and predictor terms
abstractly. It follows broadcast arithmetic (`.+`, `.-`, `.*`, `./`, unary
minus), gathers by a data index, an array read elementwise at the
observations' length, sums and means of an array, products with a data
matrix, and elementwise functions such as `exp.` and `logistic.`, which keep
the index and drop the weight. A value is linear in a parameter when nothing
nonlinear in that parameter was applied to it. Anything else reads as
`everything` for an array and as a `shared` read without weights for a scalar,
which is exact for a scalar. Statements inside `@plate` loops, scans and
submodels are not followed yet.

### Data the program computes

A definition reading only data is followed with its bound rank, whether
computed by a call, kernel function or plate. A computed design matrix reads
as a bound one does, including when a submodel returns the product:

```@example jax_structure
built = @rkppl begin
    sigma ~ HalfNormal(1)
    beta[1:2] .~ Normal.(0, 1)
    X = hcat(ones(length(x)), x)
    mu = X * beta
    y .~ Normal.(mu, sigma)
end
built_plan = built(; x = [0.0, 1.0, 2.0]) | (; y = [0.0, 5.0, 4.0])
built_source = jax_source(build_kernel(built_plan), built_plan; structure = true)
filter(contains(r"^rkppl_reads_\d+_\d+_matrix = "), strip.(split(built_source.text, '\n')))
```

`beta` has one `matrix` term, and the line shown is its table: the `(N, 2)`
matrix `X` that `prepare_data` computes from `x`.

Julia's `*` is followed as a number times a value, and as a data matrix times
a vector of parameters or a vector computed from them. A data weight per
coefficient goes into the matrix: `X * (w .* beta)` states the matrix whose
column `j` is `w[j]` times column `j` of `X`. In `PHI * (tau .* z)` the term
of `z` carries the matrix `PHI` with `"weight": "none"` and names `tau` under
`"weight_reads"`. A product of data, such as `X * w`, is the data value it
computes.

A `@kernel` call supplying its positional inputs and returning one value is
followed through its graph with the same rules. For example, `basis_product(x, z)`
whose body computes a data matrix `PHI` and returns `PHI * z` gives a
`matrix` term for `z`. This also works through nested kernel calls, including
a data-only basis computed with plates or returned as part of a tuple.
The read table computes the inner data value from the function's data
arguments; it does not store the value of the example binding.

If the function scales the coefficients by parameter-dependent weights,
the matrix is still available, but its descriptor has `"weight": "none"`
and lists those parameters under `"weight_reads"`, just as when the product
is written in the model. Repeated calls keep their own data arguments.
Calls with unsupported boundaries, and operations whose source cannot be
followed, retain the conservative read described below.

These read as `everything` for an array, and as a `shared` read without
`"rows"` for a scalar:

- a data matrix broadcast against an array, such as `X .* z`, which is no
  product with it;
- a product with data whose value this binding does not have, such as one
  computed from an input the binding leaves absent;
- a parameter-dependent operation inside a kernel whose source the rules
  do not follow, including a parameter-dependent plate or scan.

## Which statements are listed

Every observed statement is listed; its roles cover all density dependencies.

Caller-owned laws (`LogDensity` or distribution types) have their name as
`family` and `None` as `link`. Model-value arguments become positional or
keyword roles: `argument_2` below is `a[g]`; the function is not a role.
Dotted laws over bound vectors receive per-observation entries, followed like
built-in roles.

```@example jax_structure
normal_lpdf(y, mu) = -(y - mu)^2 / 2
owned = @rkppl begin
    mu_a ~ Normal(0, 1)
    a[1:J] .~ Normal.(mu_a, 1)
    y .~ LogDensity.(normal_lpdf, a[g])
end
owned_plan = owned(; J = 2, g = [1, 2, 1]) | (; y = [0.0, 5.0, 4.0])
owned_source = jax_source(build_kernel(owned_plan), owned_plan; structure = true)
only(filter(startswith("STRUCTURE"), split(owned_source.text, '\n')))
```

`other` covers density dependencies outside described roles: ordinal cutpoints,
zero-inflation probabilities, or non-argument reads. It has no `value` and is
unfollowed. Undescribed statements, including observed declarations
(`x ~ Normal(mu, 1)` with `x` bound), have `family` `None` and only `other`.
Statements inside `@plate` loops are listed with unfollowed reads.
