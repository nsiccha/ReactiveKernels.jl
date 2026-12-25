# Changelog

## Unreleased

- `gradient_kernel` takes plates, `plate(xs...) do … end` and `@plate for`: cells
  that compute with numbers, read outer numbers and arrays by an index of their own
  (`effect[group[i]]`), and share work, which runs only if the plate has a cell. A
  plate that no gradient flows through can be any plate.
- Plates whose cells decide a branch for themselves, read entries of matrices, run
  over rows of data of one or several lengths, or contain another plate. Only the
  side of the branch that is taken runs. A loop or a `scan` in a cell and cells that
  give an array are refused. In any plate, also in one without an array, which has a
  single cell, a statement with a loop cannot call a function with a loop.
- `sum(x)` of an array that a loop fills is added up in that loop, and the array is
  not made if nothing else reads it. The last digits of such a sum can change.
- A branch that all cells of such a plate share comes out of its loop: one loop for
  each side.
- A dotted call of a function in which each entry decides a branch, also where a side
  can throw, such as the log density of a normal law with a scale for each row.
  With one scale for all rows its logarithm is taken once, and the gradient makes no
  array anew in a call, whatever the number of rows.
  Such a step runs before the sizes are compared: with a negative scale and arrays of
  different sizes the error is that of the logarithm.
- The sum of a dotted call in which all entries share a branch, such as
  `sum(normal(m, s).logpdf.(y))` with one mean and one scale, is one loop, if nothing else
  reads the entries. The last digits of such a sum can change.
- A call of constants alone, such as `log(2π)`, `loggamma(8.0)` or the question whether the
  scale `0.8` is 0, is worked out when the gradient is written, if it runs a method of
  Julia's, or of a package whose function has a derivative here, on numbers of Julia's. A
  function or a number type of yours is asked each time, so that you can define it again,
  also inside one of Julia's such as `sin ∘ f`. A method of Julia's that you define again
  for Julia's own numbers, such as `log(::Float64)`, is not: the gradient keeps the value
  it was written with. A branch on such an answer keeps one side.
- A called function that writes into an array it is given is refused, whatever its
  name. The function's own code is read for it, with all that it calls. One of Julia's
  or of its standard library is not read: it writes if its name ends in `!`, and only
  reads if Julia proves that or if it is on the package's list of functions that do,
  which has the usual ones for arrays, numbers, matrices and text. A call of any other
  is refused, and the message names it, as in "hands an array it is given to `rand`,
  and it is not known that this only reads it". The same holds for a function that is
  not known, such as one out of a list, for the address of an array, and for an object
  of an own type that Julia's code is handed beside the array, as in `sum(Steps(x))`,
  since it may call a method of yours that writes. `h.a`, `f.(x)` with an own object
  `f`, and a closure over such an object are taken, `h |> f` and `f ∘ g` with one are not.
  So is a law of yours that holds only numbers, in `logpdf.(Ref(d), x)`,
  `map(logpdf, ds, x)` and `sum(Base.Fix1(logpdf, d), x)`: its methods get one number at a
  time there. One that holds an array is refused in these.
  A function that fills an array it has made itself, or a copy, is taken; one that does
  so by `r .= f.(x)`, `copyto!`, `mul!` or `sum!` only where no gradient flows through
  it, as over data. Refused without need are others of Julia's with a `!` into an own
  array while the given one is only read, such as `axpy!`, `map!`, `ldiv!` and
  `maximum!`, a function that puts the given array into a list, a `Ref`, a `Dict` or a
  field of its own and then only reads it, and one that logs the array with `@info`.
  Refused too is a helper that hands Julia's functions an object it is given, or reads out
  of one, where the object's type is not known and may be one of yours, as for a field
  that has no type, or one that is declared as `AbstractVector` in a module with an array
  type of its own: declare the field with its full type.
  Not found, and then the gradient can be wrong without an error, are three kinds of
  writes. One is by your own method of one of Julia's functions, such as `==`, into its
  other operand, where Julia's code calls it for an object of yours that a helper reads
  from a constant whose type does not name yours, as in `x in LIST` with a
  `LIST = Any[...]`. Another is by your own method of a function that Julia's code calls
  with the array and a function or a law of yours, such as
  `Base.mapreduce(::typeof(f), op, ::Vector{Float64})`, which `sum(f, x)` calls, or
  `Base.zip(::Vector{MyLaw}, ::Vector{Float64})`, which `map(logpdf, ds, x)` calls.
  The last is by a method of a type whose name the helper's code does
  not show, and which comes from another package than the helper: `sum(m.w)` with a field
  `w::AbstractVector{Float64}` that holds an array type of another package, whose
  `getindex` writes.
- Where it is not known of a function of yours as a whole whether it writes, its steps are
  asked one by one, with the types of their values. So a helper may do more with the log
  densities of a law than add them up, as in `sum(w .* normal(m, s).logpdf.(y))`.
- An array of a type of yours that holds an array is refused under a dot, in `for v in x`, in a
  plate, and at an index that Julia's code reads, as `x[1:2]`: any method of that type may be
  called there, and one that writes into the data would give a wrong gradient. The entry `x[k]`
  by your own `getindex` is taken if that only reads. Give these an `Array` instead, made before
  the gradient is called.
  - One of Julia's arrays that computes its entries from what you hold in it counts too: a view
    of such an array, and a range or an adjoint of numbers of yours that hold an array. A view
    of a list of objects of yours that hold an array is refused too, though it calls no method
    of yours.
  - An array type without memory, such as an `SVector` of `StaticArrays` or one of yours with
    numbers as fields, is taken in all these places but the loop. One that holds an address
    (`Ptr`) is not, and neither is `x[p]` with a `p` of yours.
  - Refused as well is one of Julia's functions that gets an array beside such a type of yours,
    as in `dot(p, q)`, `q - p` or `p' * q`, unless the call runs a method of yours itself. Julia's
    code may hand both to another method of yours: `p' * q` runs `dot(p, q)`, and the gradient
    had the slope of Julia's `dot` without an error. So is an object of Julia's that holds the
    two, such as an input `zip(p, y)`, if you have a method for it, such as an `iterate`.
  - A number of a type of yours is taken there, unless it holds an array or an address.
  - Refused as well is a dot that is run by your own `BroadcastStyle`, or by a method that you or
    a package have for `broadcasted`, for `broadcastable` of an array, or for Julia's
    `Broadcasted`, such as `axes(::Broadcasted{DefaultArrayStyle{1},<:Any,typeof(f)})`: it gets
    all the operands, and need not go entry by entry. `exp.(x)` for a `Fill` of `FillArrays` is
    one: write `exp.(Vector(x))`.
    That holds for `sum(f, x)` as well, which the gradient writes as `sum(f.(x))`: with a style
    of yours it was wrong without an error, also over data.
  - The style of a package is refused too. Two `ArrayPartition`s of `RecursiveArrayTools` with
    parts of different lengths gave a wrong slope. That of `StaticArrays` alone is taken to go
    entry by entry and to write into nothing it is given: beside numbers, arrays without memory
    and arrays that the kernel's own dots have made. `f.(s, Ref(y))` with an `SVector` `s` is not
    taken.
  - Not found is a `getindex` of yours for a `Vector` of your own numbers that writes into it
    after it has read. Under a dot with one of Julia's functions, as in `sum(x .* q)`, the slope
    is then wrong without an error, unless you have a `*` of your own for these numbers. A kernel
    must not call such a method: "a call must not change its inputs".
  - Not found either is a method of yours that gets the operands of a dot without a
    `Broadcasted`, such as `Base.Broadcast.combine_eltypes(::typeof(f), ::Tuple)`.
- A method of yours for a function of Julia's or of a package's, such as a `-`, a `dot` or a
  `sum(f, x)` for an array type or a number type of yours, is taken apart like any function of
  yours. Before, the gradient used the derivative of the function's own method, and was wrong
  without an error where yours computes something else. "Yours" is what is defined under the
  top module of the kernel. What another package defines counts as that package's, also if you
  wrote it.
- Where the gradient writes another call than you did, such as `dot(x, A * y)` for
  `dot(x, A, y)`, it is refused if you have a method for the call that it writes. Before, the
  value and the slope could be those of your method, where Julia does not run it.
- A call that always throws, such as one that says in its message which sizes do not fit, is not
  asked whether it writes, unless a `try` stands in the code around it.
- The kernel of a gradient takes exactly the input types its gradient was written
  for, and throws for others. Before, a call with other element types ran a
  gradient written for different ones. An input declared for several types, such as
  `AbstractVector{Float64}`, is taken as `Vector{Float64}` unless `types` says
  otherwise.
- Branches: names assigned in an arm can be read after the branch, an `if` may
  have no `else`, and a check such as `x > 0 || throw(DomainError(x))` stays a
  check, also where only the gradient is asked for. Only the arm that is taken
  runs. A name that is not set in every arm, or has another type after each, is
  refused by name when it is read.
- A branch that gives one number runs once: its derivatives are computed beside it.
  Before, the arm ran a second time in the reverse.
- Gradients take less time: what the density or the reverse has computed already is
  not computed again, and `log1p.(exp.(x))`, `log1pexp`, `logaddexp`, `loglogistic`,
  `log1mlogistic` and `exp` over a vector run as vector code. The slope of
  `log1p(exp(x))` is finite for every `x`; it was `NaN` where `exp(x)` is infinite.
- The slope of a composition that ReactiveKernels computes as one function follows that
  function. The slope of `log1p(-logistic(x))` was 2e-8 off at `x = 20`, 3% at 34 and
  infinite from 40 on, without an error and beside an exact value. So were those of
  `log(p) - log1p(-p)` with `p = logistic(x)`, and with `simplify = false` that of
  `log(1 - logistic(x))`. `log(logistic(x))`, `logit(logistic(x))`,
  `log(exp(x) + exp(y))` and `log(sum(exp.(x)))` gave `NaN` or `Inf` far out, where their
  value is finite. `logsumexp(x)` of a whole array is taken now.
- DiffRules 1.18.1 or later is required. With 1.16 and 1.17 the slope of `logistic(x)`
  loses its digits for a large `x`, and `loglogistic` and `log1mlogistic` have none.
  That DiffRules needs LogExpFunctions 1, so the package can no longer be installed
  beside LogExpFunctions 0.3, nor beside SpecialFunctions before 2.8.
- A loop that is written in several attempts, because a running value changes its type
  or starts to depend on the inputs, keeps apart two functions of the same name that
  the kernel closes over: one could be called in place of the other.
- `logaddexp` of two numbers, as in the loop of a hidden Markov model, computes its
  exponential once for the value and both slopes. Before it was computed three times.
- Loops that call a function, such as `loggamma.(k .+ 1.0)` with whole numbers `k`,
  take about half the time: the numbers are converted in a loop of their own.
- A sum over no entries hands back 0 to all that its entries are computed from, also
  where a slope on the way is infinite, as in Enzyme; the gradient was `NaN`. Where
  the sum itself is multiplied by a number with an infinite slope, as in
  `sum(x) * (1 / q)` or `sum(x) * q^0.5` at `q == 0`, that slope is 0 too, and
  Enzyme's is `NaN`.
- A call whose result nobody reads is refused if it could do something else, such
  as `push!`.
- Functions whose derivative ReactiveKernels owns (a `scalar_derivative_rule`),
  such as `rk_log1pexp` and the log-gamma function of the distributions: on
  numbers, with a dot over arrays, and as `sum(f, x)`.
- A function that the kernel calls and that has no derivative of its own is taken
  apart into the steps of its body, on numbers, on whole arrays and with a dot. So
  is a kernel called inside an expression or a branch, and a function that a value
  holds. The `logpdf`, `logcdf` and `logccdf` of the laws in
  ReactiveKernelsDistributionKernels work this way. A function that calls itself,
  writes into its arguments or hands out the bits of a number is refused by name. So
  is a tuple or a `Ref` beside an array under a dot. A number that the gradient flows
  through may be written into a text or an error, but not read back from it. On a
  Julia version later than 1.13, a function that gives whole numbers from what the
  gradient flows through is refused, unless it reads only a shape, such as `length`.
  On every version so is one that uses `unique`, or puts whole numbers into a `Set`
  or a `Dict`, takes a function out of an array, and on 1.11 to 1.13 one that uses
  `push!` on an array of them. Not found, and then given a gradient of 0, are the
  bits that a method of your own for one of Julia's functions, such as
  `Base.Float64(x::Mine)`, puts into a floating-point number, where Julia's code
  calls it, as `sum` does.
- Such a function can also be called in the cell of a plate, take keyword arguments
  (`f(x; by = s)`), and make a law itself, as in `normal(; m, s).logpdf(x)`. Keyword
  arguments of Julia's own functions and with a dot are refused by name.
- A loop can call a function that has a loop itself. If a gradient computes a power
  whose exponent is a variable, such as `x^k`, `prepare_nonallocating` may throw for
  now ("deepcopy of Modules"); `prepare` works and allocates.
- `eltype(x)` and `typeof(x)`, as in `zero(eltype(x))`, are taken where the
  gradient flows through `x`.

### Changed

- Refused now, where 0.1.0 gives the right gradient: an array type of yours, or of another
  package, that holds an array or an address, where Julia's code reads it. Examples with a
  type `MyArray` that holds the data `y`:
  - `sum(MyArray(y) .* q)` and `sum(MyArray(y)[1:2] .* q)`, with "reads a `MyArray` with Julia's
    code, which may call any method of that type";
  - `dot(MyArray(y), q)`, with "hands `dot` an array it is given beside a `MyArray`, whose
    methods may write into it".

  Pass a `Vector` as the data. `Vector(MyArray(y))` in the kernel is refused too. `x[k]` is
  taken as before.
- Refused now as well: a dot with an array type without memory that has a `BroadcastStyle` of
  yours or of a package other than `StaticArrays`, such as `p .* q[1]` with an `ArrayPartition`
  of `SVector`s. Write `Vector(p) .* q[1]`. So are `exp.(x)` with a `Fill` and `x .* q` with a
  `Zeros` of `FillArrays`. Write `exp.(Vector(x))` and `Vector(x) .* q`.
- Refused now as well: one of Julia's functions that gets an array beside an array type of yours
  without memory, as in `dot(p, q)`, `q - p`, `dot(q, A, p)`, `vcat(q, p)` or `y[p]`, where no
  method of yours is called by it itself. The message is "gets an array beside a `MyPair`". Write
  `q .- p`, or give the call `Array(p)`. `p .* q`, `p * q[1]` and `sum(p)` are taken as before, and
  so is an `SVector`. An input `zip(p, y)` for which you have a method, such as an `iterate`, is
  refused too: "reads a `Zip` that holds an array beside a `MyPair`". Give the kernel `p` and `y`.
- Refused now as well: a `-`, `+`, `*` or `/` of yours for a type of yours that no gradient can
  be written for as for a function of yours, such as one that ends in `[a, b]` or in
  `[f(v) for v in x]`. Where it gives the same as Julia's, the gradient was right before. Write
  its result with dots, as `2 .* (x .- p)`.
- Refused now as well: `f.(s, Ref(y))` and `f.(s, (y,))` with an `SVector` `s`, for which you
  write `f.(Vector(s), Ref(y))` instead. The message is "is run by the methods for
  `StaticArrayStyle`, which may write into an array it is given".

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
