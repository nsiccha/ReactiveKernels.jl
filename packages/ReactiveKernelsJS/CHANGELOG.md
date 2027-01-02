# Changelog

## 0.1.23

- A kernel can take and return text in `js_source` and `js_run`: a `String` or a `Vector{String}`,
  also as bound data. `split`, `strip`, `lstrip`, `rstrip`, `occursin`, `contains`, `startswith`,
  `endswith`, `isempty`, `length`, `==` and `repr` of text translate, and `parse` and `tryparse` of a
  `Float64` or an `Int64`, with Julia's refusals and messages. So a helper that reads the numbers of
  `"1, 2.5, 4"` is written once. Positions in a text, a `Regex` and the order of two texts do not
  translate.
- `round`, `floor`, `ceil` and `trunc` translate with `digits` or `sigdigits`. They compute Julia's
  steps, so ties and results such as `round(2.675; digits = 2)` agree.
- After a test such as `x !== nothing && x > 0 || throw(…)`, a module can use `x`, which Julia still
  types as `Union{Nothing, Float64}` there. A call that has no method for `nothing` checks it and
  raises the `MethodError`. Before, `js_source` refused the call.
- **Fixed:** a text in a module with a control character, such as an escape or a bell, was another
  text in JavaScript or stopped the module from loading.

## 0.1.22

- With ReactiveKernels 0.2.558, `js_source` checks the operand of the
  minus in `log1p.(-logistic.(x))`. It accepts a vector and reports
  the unsupported negation of a tuple. Use `.-` for elementwise negation.

## 0.1.21

- On Julia 1.14, `js_source` exports `+` and `-` of `Bool`s again. Julia computes them there with
  its new operators `+%` and `-%`, which the export refused. It now translates `+%`, `-%` and `*%`
  of `Int64`s like `+`, `-` and `*`.
- On Julia 1.14, `js_source` again exports functions that it refused there: one that reads a local
  after a test of its type, such as `k = findfirst(p, v); k === nothing ? 0 : v[k]`, or that declares
  one (`y::Int = x`), the product of an irrational number and an array (`π * v`), and `getindex` of an
  array type of your own with a bounds check.
- On Julia 1.14, `reshape(v, rows, cols)` of a view with a negative extent raises an `ArgumentError`, as
  Julia does there. Before, it was a `DimensionMismatch`. A helper made from a function with keywords has
  the function's own name again, as on earlier versions.

## 0.1.20

- `js_source` translates broadcasts over a `BitMatrix`, the result of a comparison such as
  `M .> 1`, and reads its size and entries. A `BitMatrix` known while translating becomes a
  constant of the module, as other arrays do. With this, the gradient of the example model
  `bones_model` becomes a module.

## 0.1.19

- `js_source` translates more operations on matrices. With them the example models `bones_model`,
  `gpcm_latent_reg_irt` and `lda` become modules, with their data passed in the call or bound.
  - `repeat(x, m)` and `repeat(x, m, n)` of a vector, a range or a matrix, and `permutedims(1:n)`.
  - `plate(eachcol(M))` and `plate(eachrow(M))`. `logsumexp` of such a column or row translates too.
  - `logsumexp(M; dims)`, and `reduce(op, M; dims, init)` for `+`, `*`, `max` and `min`. Other
    operators stop, because Julia leaves the order of the calls open.
  - A matrix times a part of a vector, `A * view(x, a:b)`, and such a part read at several positions.
  - `M[I]` for a matrix `I` of positions, `similar(M)`, `similar(x, n)`, `M[:, j] .= x` and `x .= 2`.
  - `collect(0.0:n)` where the start is a whole number written in the source, `Int[f(k) for k in x]`,
    and a transposed vector or matrix computed from bound data.

## 0.1.18

- **Fixed:** the module from `js_source` could leave out a call whose value Julia knows ahead
  of time, such as a size check that returns `nothing`. It did so for a call with splatted
  arguments, `check(values...)`, and for `invoke`, without a message, so an input that
  Julia refuses gave a number. The first now runs in the module. The export refuses the second,
  which has no JavaScript translation. Export affected modules again.

## 0.1.17

- `js_run` gives a returned tuple or named tuple the native types. A kernel that ends in
  `return (; a, b)` has one output of a named tuple's type, and a matrix in it came back as a
  vector of rows, an integer as a `Float64`. An output with an element of a type that
  `js_run` does not know still comes back untyped as a whole. A value that does not fit its
  declared tuple type, such as one with a field too many, now throws a `JSRunError`, as for
  other outputs. It came back untyped before.

## 0.1.16

- `js_source` translates a vector read at a matrix of integers, `x[M]`, as in
  `sum(w .* q[M])`. As in Julia, the result is a new matrix of the shape of `M`, and a position outside
  `x` raises a `BoundsError`. `x[M']` and `x[p']` translate as well. It stopped before. A matrix of `Bool`
  selects entries instead, and still stops.

## 0.1.15

- **Fixed:** a module throws `UndefVarError` where Julia does, for a local that the path taken has not
  assigned: only one arm of an `if` assigns it, or only a loop that took no step. In
  `if x < 0; b = 1.0; end; b + x` the module used `1.0` for every `x`. Other forms gave
  `NaN` or `undefined`. Regenerate the modules of kernels with such a local.
- **Fixed:** `@isdefined(b)` of such a local is `false` where it has no value. It was always `true`.

## 0.1.14

- `js_source` now translates `LogExpFunctions.logsumexp(x)` for a `Vector{Float64}`.
  This lets both `categorical_logit` and `categorical_logit_ref` export their
  log probabilities. Export previously stopped at the reduction inside `logsumexp`.
- `sum` of a nonempty tuple or named tuple of `Float64` and `Int64` values
  now translates. In `condition ? sum(child(x)) : 0.0`, the child and its
  default arguments run only when the condition is true.

## 0.1.13

- `js_source` translates a dotted call with keywords, `f.(x; k = v)`. As in Julia, only `x` broadcasts,
  and `v` is computed once and goes whole to every call, also when it is an array. It was refused.
  Needs ReactiveKernels 0.2.460.
- `js_source` takes an input declared `AbstractVector{Float64}` as `Vector{Float64}`, and
  `AbstractMatrix{Float64}` as `Matrix{Float64}`, where `types` does not name it. It stopped before.
  A kernel can so take views in Julia, and its export needs no `types`. Where the element type
  or the number of dimensions is open, as in `Real` or `AbstractVector`, it still stops.

## 0.1.12

- `log1p.(-(1 ./ (1 .+ exp.(x))))` of a vector keeps its digits in a module as it does in the kernel, since
  ReactiveKernels 0.2.444: for `x = [-40.0]` it is -40.0 and was `-Inf`. This version needs that one.

## 0.1.11

- Regenerate JavaScript for kernels that unpack a helper's named tuple
  with `(a, b) = f(x)`. The kernel now reads the fields in declaration order.
  Earlier modules read missing array entries and could return `NaN`.

## 0.1.10

- `x = throw(e)` prints as a `throw` statement. Before, the module did not parse.
- A branch that gives a tuple in one arm and throws in the other prints. Before,
  `js_source` stopped with an `ArgumentError` about the empty type.
- `zeros(T, n)` and `ones(T, n)` print for `T` `Int` and `Bool`, not only `Float64`.
- A matrix column or row read through `view` can stand under a dot, as in
  `view(m, :, k) .+ 1`, and be stored into another matrix's column or row. A
  broadcast reads it from a copy taken before its loop. Both were refused.
- A part of a vector, `view(x, 2:n)`, can stand under a dot too, as in
  `view(x, 2:n) .+ 1`, and be asked `isempty`. Both were refused.

## 0.1.9

- **Added:** `js_source` translates every function that reads the entries of a vector
  also for a constant of the kernel's module and for a bound vector: `sum`, `maximum`
  and `minimum` of a generator or with a function, `count`, `any`, `all`, `findfirst`,
  `findlast`, `filter`, `argmax`, `findmax`, `isempty` and filtered comprehensions, such
  as `sum(a * x for x in WEIGHTS)`. It refused them for such vectors. The module holds
  the entries, and their number adds no code.

## 0.1.8

- **Fixed:** in a kernel built from an expression, `KernelSpec(expr; mod)` or
  `kernel_from_expr`, `js_source` translates a comprehension, a generator or a
  function argument that reads another value of its step, such as
  `[a * x for x in w]` and `map(x -> a * x, w)`. It refused each one with
  "`ReactiveKernels._KernelSource` … has no JavaScript translation".

## 0.1.7

- With `using Statistics`, `js_source` translates `quantile(x, p)` for a
  `Vector{Float64}` sample and a `Float64` probability or vector of probabilities.
  The default type-7 interpolation reads one sorted copy for all probabilities,
  in request order. `sort(x)` also translates on its own.

## 0.1.6

- `js_source` translates `!==` of arrays. `js_run` now preserves shared input
  arrays within a call, including repeated rows of a nested vector.
- `===` and `!==` of `Float64` values compare the sign and payload of NaNs
  when the JavaScript engine preserves those bits. `isequal` still treats all
  NaNs as equal.

## 0.1.5

- **Fixed, wrong results:** a function that writes into its argument, such as a
  `@traceable` helper, gets its own copy in a module, as it does in Julia. In a
  plate or scan all cells or steps shared one copy, and each went on from what
  the last one had left. This needs ReactiveKernels 0.2.366.
- A module may ask `isassigned(x, i)` and build a `NamedTuple` from a tuple.

## 0.1.4

- On Julia 1.13, loops over integer ranges again use a single counter and
  unfiltered sums of floating-point terms can keep a numeric accumulator.
- A folded `ArgumentError` gives `js_run` the same message as one constructed
  at run time. A refusal of a bare C call names the function on Julia 1.13.

## 0.1.3

- **Fixed:** `js_source` did not return for a helper that calls itself with
  argument types that grow at every call, as a tuple that collects values does. It
  now refuses with an error that names the helper, after 100 such calls. A helper
  that calls itself with the same types is still translated. This needs
  ReactiveKernels 0.2.352.

## 0.1.2

- A dotted call of a function that uses values around it translates, as in
  `sum((v -> v * a).(x))`. With ReactiveKernels 0.2.333 that is also a `plate` in an
  arm of a branch or in a loop.

## 0.1.1

- The JavaScript generator's files are in this package now: `js_source`,
  `js_run` and `js_driver` work once it is loaded. The declared names are the
  same. Its extensions translate the functions of AbstractFFTs, FourierTools and
  SpecialFunctions. This needs ReactiveKernels 0.2.304.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
