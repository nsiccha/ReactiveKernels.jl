# Changelog

## 0.1.29

- **Faster first gradient:** the package now stores the code that it needs to build and prepare a
  gradient. Later gradients of a process gain less than the first. For `sum(x .* x)` the first takes
  - on Julia 1.10: 1.0 s instead of 48 s, and 2.4 s in a process that has loaded Enzyme too;
  - on Julia 1.12: 1.5 s instead of 141 s. With Enzyme it takes 23 to 34 s instead of 154 to 175 s,
    because Enzyme's methods make Julia drop stored code of ReactiveKernels there.
- This costs time and space once for each version and environment: compiling the package takes 1.6
  minutes on Julia 1.10, and 2.8 minutes instead of 19 s on Julia 1.12. Its stored file has 62 MiB
  (1.10) or 73 MiB (1.12) instead of 7 or 9. Loading it takes about half a second longer.
  - If you change the package's own source often, leave this out with
    `precompile_workload = false` under `[ReactiveKernelsDerivatives]` in `LocalPreferences.toml`.
- `gradient_kernel` refuses a kernel in which Julia's own code calls a `convert` of yours that
  writes into the data, also where the type stands inside another: `Mine[y]`, `collect(Mine, [y])`,
  `convert(Vector{Mine}, [y])`, `Some{Mine}(y)`, `Pair{Int,Mine}(1, y)` and tuples of it. Before,
  the slopes were wrong there, without an error. Such a `convert` breaks the rule that a function
  must not write into what it is given. One that only reads or wraps the array is taken there. It
  may still be refused in `convert.(Mine, [y])` and `map(Base.Fix1(convert, Mine), [y])`, and where
  Julia's `convert` calls your constructor.
- A conversion to a union with a type of yours, such as `convert(Union{Nothing,Mine}, y)`, is
  taken if your `convert` only reads. Before, every such conversion was refused.

## 0.1.28

- With `mean = a .+ b .* x` read by one plate whose cells have a branch, as in the
  log density of a normal law, the gradient now computes the mean of each row in the
  loop that uses it, and adds up the slopes of `a` and `b` there. It used to keep the
  means and their slopes in two arrays and to go over the rows once more for each sum.
  This is done for 64-bit means made of sums, differences, products and quotients, of
  at most four columns of data, that nothing else reads, and only if the cells are
  arithmetic alone. The arrays stay where a cell calls a function, such as `loggamma` in
  a Poisson law, `log` for a scale of its own, or `exp`. Where slopes nearly
  cancel, their last digits can differ from before. Needs ReactiveKernels 0.2.498, which
  prepares such a loop with bound data for reusable storage.
- `gradient_kernel` now takes the read by which the models of ReactiveKernelsPPL and
  BayesianRegressionModels get the effect of a group in every row,
  `ReactiveKernels._readonly_gather(effect, group)`. It was refused with "no reverse is written
  for `SubArray`", or with "a loop whose number of passes depends on an input" where a plate
  with an `if` read the result. `view(effect, group)` and `effect[group]` worked already.
- It also takes a column, a row or a block of a part of the input that is seen as a matrix, as in
  `view(reshape(view(q, 2:5), 2, 2), :, 1)`, and a plate with an `if` over such a column.
- The gradient of a kernel that sums over the rows or the columns of a matrix takes less time,
  as in `sum(sin, sum(abs2, X .- m; dims = 1))`.
  - The `cos` in its slope ran again for every entry of `X`; now it runs once for each column. With
    `prepare` the gradient makes one more small array for that, with one entry for each column
    or row. If a column has only one entry, this saves nothing and takes a little longer.
  - Where you wrote `sum(abs2, X .- m; dims)` or `sum(abs2, X; dims)`, the gradient no longer
    makes an array of the squares, which was as large as `X`. For such a gradient, `js_source`
    needs ReactiveKernelsJS 0.1.22 and `cpp_source` needs ReactiveKernelsCpp 0.1.42.
  - Your own lines stay as you wrote them, and arithmetic stays in the loop over the matrix. So does
    the slope of a function that you call inside such a loop, as the `cos` for `sum(sin.(u) .* B)`.
- A gradient through `logistic` or `tanh` of an array takes fewer instructions. For
  `sum((y .- logistic.(a .+ b .* x)) .^ 2)` with 10,000 rows it is 17.5 per row in place of
  83.4, and for `tanh.(q)` in place of `logistic` 103 in place of 177. LogExpFunctions'
  `logistic` and Julia's `cosh` branch, so their loops ran one entry at a time. The gradient
  now calls a `logistic` without a branch, which gives the same bits, and computes the slope
  of `tanh` from one `exp`, which can change its last digit. A method of yours for
  `logistic` still runs. Beside a method of yours for the dots of `exp`, `tanh.(q)` is now
  refused, as `logistic.(q)` was. C++ now takes a gradient with `tanh`, which was refused
  for the `cosh` in its slope. `log1pexp`, `loglogistic` and a Bernoulli likelihood with
  a logit are as before.
- The `logistic` of a model in ReactiveKernelsPPL gains too, which is a function of that
  package. For a growth curve with 10,000 rows, `Normal.(top .* logistic.(rate .* (t .- middle)), sigma)`,
  the gradient takes 31 instructions per row in place of 111. The value that comes with the
  gradient can differ there from the kernel's own in the last digit, as the two functions round
  differently. Any function for which a package defines `ReactiveKernels._metadata_function`
  to be LogExpFunctions' `logistic` is taken in this way.
- Loading a package such as OffsetArrays no longer stops `gradient_kernel` at these sums in a kernel
  with a plate, a `scan` or a called kernel: `sum(f, q)` such as `sum(abs2, q)`, and the `sum` of a
  matrix, of one of its rows or columns, or of `q'`, each of `Float64` or `Float32`. Since 0.1.24 this
  held for the `sum` of a plain vector alone. It also holds for the sums that the gradient itself adds, as for
  `q[1] .* X`. Still refused beside such a package are a sum over an axis as in
  `logsumexp(A; dims = 2)`, the sum of an `UpperTriangular`, and some `for` loops of your own, such as
  `for k in 1:length(rows)` with `rows = eachrow(A)`. A method of yours that Julia would run
  inside the sum is still refused, and the error now names the same method each time.

## 0.1.27

- A statement that depends on data alone may make an array with dots and then write into it,
  as in `x = 2 .* y; x[1] += 1`. `gradient_kernel` refused it with "writes into an array
  it is given".
- A loop may take its number of passes from a statement that also adds up the input of
  the gradient, if the number itself depends on data alone.
- The documentation of `gradient_kernel` says where an infinite or `NaN` multiplier behind a
  loop gives `NaN` for an entry that no pass reads, and how to write the loop instead.
- Where `gradient_kernel` refuses a function because it cannot read it, for a `while` loop, a `try` or a
  call of C, the error now says what to write instead: keep the function as it is inside a
  `scalar_derivative_rule`, or a `derivative_rule` for arrays, or call Julia's own function if one does the
  same. The latter also helps where a function with a whole number as its result "may hand out the bits of
  a number". Since 0.1.18 such a function is refused also if it has a `==` by which it equals one of
  Julia's, such as `sign` or `length`. Before, it was taken for that one.

## 0.1.26

- On Julia 1.14.0-rc2, `gradient_kernel` refused kernels that call `rk_cholesky_lower`,
  and some with a `scan`, with "its code could not be read (MethodError: Cannot
  `convert` an object of type ...)". It now reads that code as on earlier versions.

## 0.1.25

- **Fixed, wrong gradient without an error:** before Julia 1.14, `gradient_kernel` refuses a chain such as
  `(k += 1) < 2k - 1 < 9`, whose first operand sets or writes. Julia computes the second operand first there,
  and the gradient computed the first one first. Set the name on a line of its own. From 1.14 on Julia
  begins with the first operand, and the gradient takes the chain.

## 0.1.24

- A read at a range that keeps its own numbering, such as
  `view(A, Base.IdentityUnitRange(2:3), :)`, gave its slope to rows 1 and 2 of the matrix `A`
  in place of rows 2 and 3, without an error. With `part = view(x, Base.IdentityUnitRange(2:4))`
  the slope of `dot(view(A, :, 1), part)` by `A` was `x[1:3]` in place of `x[2:4]`, and a loop
  that reads `part[i]` added its slopes one place too far. The first two are right now, and such
  a loop is refused, as is a loop over the part itself, which stopped with a `BoundsError`.
  Ranges such as `2:3` and lists of positions were right.
- `gradient_kernel` keeps the order of `sum(D)` and `sum(identity, D)` for an active
  triangle or diagonal matrix. Summing a plain matrix with the same entries could
  change a cancellation, select the other branch and give a different slope.
  The gradient reads only the entries that are stored and adds them in Julia's order.
  Julia's own sum stays for `BigFloat`, for number and array types that are not Julia's, and
  where Julia may run a method of yours on the way. It walks the zeros too, so with such an
  array type or method the gradient of a large matrix can take longer than before.
- Loading a package such as OffsetArrays no longer stops `gradient_kernel` at `sum(q)` of a
  `Vector{Float64}` or `Vector{Float32}`, for example at the sum of a plate. In a kernel with
  a plate, a `scan` or a called kernel, `sum(f, q)` such as `sum(abs2, q)` and the sum of a row
  of a matrix are still refused while such a package is loaded.

## 0.1.23

- On Julia 1.14, `gradient_kernel` refuses again a kernel that hands one of Julia's
  functions a type of yours whose constructor writes into an array, such as
  `map(Wipes, (y,))`. On Julia 1.14.0-rc2 it returned a wrong value and a wrong slope.
  It also refuses again a conversion of data to a union with a type of yours, such as
  `convert(Union{Nothing,Mine}, y)`, whose own `convert` may write into the data.
- On Julia 1.14.0-rc2, `gradient_kernel` stopped with a `MethodError` on `t = f(y)` with
  a function or a type of yours and a data array. It now takes such a call as on
  earlier versions.
- On Julia 1.14, the products `s * A' * x`, `A' * x * s`, `s * x' * A` and `x' * A * s`
  of a number, a matrix and a vector follow the order that Julia has from 1.14 on. It
  shows only for small whole numbers that leave their range, such as `Int8`, where the
  value and the slope were those of the other order.

## 0.1.22

- `gradient_kernel` takes a plate over a tuple of numbers of one type, such as
  `plate((a, b), location, scale)`, as ReactiveKernelsPPL writes the priors of several
  parameters. It stopped with "a plate over a Tuple{Float64, Float64}". A tuple with
  numbers of several types is still refused.

## 0.1.21

- **Fixed, wrong value without an error:** `gradient_kernel` could be wrong where a helper reads
  a field declared with an abstract type, such as `w::AbstractVector{Float64}`, and the array in the
  field has a method that writes into an array the kernel reads. The gradient now looks at the
  type in such a field when it is called, and stops with a `GradientError` that names the call,
  or its line in the cell of a plate, and the type. It asks once for each type. An array or a number of
  a package can be refused where nothing is written: put one of Julia's there, such as
  `collect(w)`. Declaring the field with its full type, or with a type parameter of the struct,
  helps only where `gradient_kernel` accepts that type.
  Not found are an array that a helper takes out of a list or a dictionary, a string of a
  package's own type, and a method that is defined after a call with the same type was taken.
- **Fixed, wrong gradient without an error:** a helper calls Julia's `x in v`, the entries of `v` are
  of a type such as `Union{A{T},B{T}} where T`, and your own `==` writes into `x`. `gradient_kernel`
  now refuses the call, as it did for `Union{A{Float64},B{Float64}}`. It also refuses it where your
  method only reads.

## 0.1.20

- `gradient_kernel` no longer stops with `MethodError: no method matching parentmodule(...)`
  when a loaded package has a method for a union of types, as CategoricalArrays does for
  `Type{Union{Missing,CategoricalValue{T}}}`. The kernel did not have to use that package.

## 0.1.19

- `gradient_kernel` takes a vector read at a matrix of positions, `effect[group]` with
  `group::Matrix{Int}`, outside a plate. It stopped with "a read of Vector{Float64} at
  Matrix{Int64}". A position that occurs several times gets the sum of its slopes.
- With `prepare_nonallocating`, a gradient that reads data at a matrix of positions,
  `y[group]`, now reuses the storage of the result. It made a new matrix in every call.

## 0.1.18

- `gradient_kernel` now recognizes functions by identity. If a callable named
  `norm` compared equal to `sum`, the gradient could silently call
  `LinearAlgebra.norm` in its place and return both a wrong value and a wrong
  derivative.

## 0.1.17

- `jax_source` prints slopes that add a product of two vectors or matrices to a `Matrix`, such as those of
  `transpose(m) * w` for a matrix `m` that a loop carries, and of `Symmetric(A) * x`. Before, it stopped at the
  BLAS call. Slopes of `A + s * I` need ReactiveKernelsJAX 0.1.63.

## 0.1.16

- `gradient_kernel` can now follow `map(abs2, q)` and `map(*, q, q)` on a dense
  vector of floating-point numbers. It also follows left and right folds with
  `+`, `-` or `*` and no initial value, including a fold of squared entries.
  A sum can take its entries from `Iterators.map(abs2, q)`, `skipmissing(q)`
  or `Iterators.take(q, n)` for a named vector and an integer count of type `Int`.
  A map of distinct vectors can still be refused, since it stops at the shorter one.
- `gradient_kernel` accepts a write into a vector made at the call, such as
  `mul!(zeros(n), A, q)`, `copyto!(zeros(n), q)` and `map!(abs2, zeros(n), q)`.
  It also takes `softmax(q)` and `circshift(q, k)` on dense floating-point vectors.
  A call that writes into an input or a shared vector is still refused.
- `gradient_kernel` now takes a function written in the call itself, as in
  `sum(x -> x^2 * q[1], q)`, `maximum(x -> x^2, q)`, `map(1:3) do i; q[i] * i; end`
  and `sum(ntuple(i -> q[i]^2, 3))`. It takes one argument and may read values of the
  code around it. An `ntuple` has to stand in a `sum`, with the number of its parts in the text.
- The gradients that `gradient_kernel` makes for `q[1]`, `q[2:3]`, `effect[group]` and for plates
  and branches with such reads can be printed by `jax_source`. Needs ReactiveKernelsJAX 0.1.54.
- So can the gradients of loops and scans that carry a matrix from pass to pass. Needs
  ReactiveKernelsJAX 0.1.61.
- On Julia 1.12, `gradient_kernel` now accepts a helper that weights log densities,
  such as `weighted(y, m, s, w) = sum(w .* normal(m, s).logpdf.(y))` for vectors of
  observations and weights. It used to report that the helper wrote into its input.
- The guide of `gradient_kernel` now says for more cases that a value which the result
  does not use may be left out, and with it the error that it would throw. This can
  happen for an unread part of a tuple, of a named tuple or of a pair, and for an
  argument that a helper does not read. The behaviour is the same as before.
- `gradient_kernel` now accepts matrix sums such as `q * q' + y * y' + 2.0 * I`.
  The diagonal shift can come first, between matrices or last. The sum follows
  Julia's left-to-right order, including for four or more terms.
- `gradient_kernel` can now read a `for` loop in an ordinary helper without
  `@traceable` when ReactiveKernels can recover the loop from Julia's code.
  This includes the two helpers in the `kronecker_gp` example.
- `gradient_kernel` now accepts `reduce` with `+`, `*` or `max` and calls such as
  `mapreduce(abs2, +, q)` on a dense vector. It also joins a literal list of vectors,
  as in `stack([q, r])`, `reduce(hcat, [q, r])` or `reduce(vcat, [q, r])`.

## 0.1.15

- `gradient_kernel` now accepts `cholesky(Symmetric(K)).L \ v` and the corresponding
  solve with `.U` when `K` is data. It infers the type of the property from its
  literal name, so assigning the triangle to a separate variable is optional.
- When a getter on data can return several types, a branch on `typeof(h.weight)`
  now sees the type the getter returned. Assuming the type of the stored field
  could reverse the signs of both the value and the slope.

## 0.1.14

- The gradient of `sum(exp, y .* q[1])` now checks for an empty `y` once.
  Asking for the slope alone still gives an `ArgumentError` on empty input.
  With this smaller program Julia can inline the call with reusable storage.
  Portable C++ export of this gradient needs ReactiveKernelsCpp 0.1.28
  or later to translate the helper that throws the error.

## 0.1.13

- When two empty sums share a factor, `gradient_kernel` now keeps their
  contribution to its slope at zero. With `w = 1 / q[2]` at `q[2] == 0`,
  two empty plates using `w` could give a slope of `NaN` in `q[2]`.
  A use of `w` outside the sums still contributes its own slope.

## 0.1.12

- `gradient_kernel` takes a dotted chain of comparisons, as in `sum(q .* (0.0 .< q .< b))`,
  also with plain comparisons in it (`0.0 < b .< q`). It stopped with "a branch on a
  BitVector". Needs ReactiveKernels 0.2.451.

## 0.1.11

- **Fixed:** for an empty array, the gradient of a kernel that uses `sum(exp, x)` now reports an empty reduction instead of returning 0 beside the
  gradient, as Julia and the kernel do. The same holds for a function of yours and for any other `f` without a rule for an empty sum. The gradient
  throws an `ArgumentError`. Julia 1.10 throws a `MethodError` here, with the same text, and Julia 1.12 an `ArgumentError`. With `abs`, `abs2` or
  `identity` the empty sum still gives 0. Where you want 0 for no entries, write `sum(f.(x))` or `sum(f, x; init = 0.0)`.

## 0.1.10

- **Fixed, a slope that was `Inf` far out:** that of `log.(3 .* logistic.(x))` in `x` below -709, also with a parameter, data or
  a division in place of the 3, and that of `log.(w ./ exp.(x))` in `w` beyond 709 on either side. The same goes for one number.
  That of `a .* log.(w ./ y)` in `w` could be twice the right one, where a step in between was too small to hold all digits.
  Of the terms that a slope adds up, only those change that were 0 or not finite, or had a step in between that was or that was so
  small. So a sum of terms that nearly cancel can be off now where it was right because two errors cancelled.

## 0.1.9

- The slope of `log1p.(-(1 ./ (1 .+ exp.(-x))))` keeps its digits. It was 3.5 % off at 34, `-Inf` at 40, 300
  and 700, `NaN` at 800, and 0 at -600. This version needs ReactiveKernels 0.2.444.

## 0.1.8

- **Fixed, wrong gradient without an error:** a method of yours that puts the bits of a number into a floating-point number was not
  seen where Julia's own code calls it, and its slope counted as 0. With `Base.Float64(w::Wrapped) = Float64(reinterpret(Int32, w.x))`
  this was so for `round(Int, sum(Float64, ws))`, `Float64.(ws)`, `mapreduce(w -> Float64(w), +, ws)`, `count`, `foldl` and
  comprehensions, and where Julia converts such an object on its way into an array. Such a kernel is refused now, with the name of
  your function, as it was where that function calls the method itself. A method that computes with the number is taken as before.
  Where Julia does not know which type is constructed, each method that you have for such an object counts.
  The same goes for a conversion into a type of yours, also inside of another: `convert(Tuple{Mine}, xs)`, `Ref{Mine}(x)`.
  The check now also follows a function of yours that is passed as in `f(Val{as_bits}.parameters..., x)`, where Julia knows the list
  of parameters there. In the same way it reads the `size` of a static array, which stands in its type, and does not take it for bits.
  Still not found, with a gradient of 0, is such a method where Julia cannot work out which function its own code calls there.
  `gradient_kernel` can take longer for a kernel that calls functions of yours, as more code is read.

## 0.1.7

- For the version of ReactiveKernels that no longer uses the protected form of an array after a write that another name may see: the
  package now tells the core that `of_kind` gives a number. So a gradient that adds slopes into an array it has just made of such numbers
  keeps its protected division by an array of scales, `a ./ exp.(log_sigma)`. Without that a slope could be `NaN` at `exp(-800)`.

## 0.1.6

- A plate that the gradient writes as one loop, such as one whose cells have a condition, runs several rows at a time, as under `@simd`, also where
  each row writes a slope at its own position. All lengths are compared once in front of the loop, that of the slopes included, and the rows then
  read and write without a check of their own. The loop stays as it was where a row reads or writes at a position that it looks up, as in
  `effect[group[i]]`, where it reads a matrix, or where it reads a vector that is not among those the plate runs over. Arrays of different lengths
  give the same error as before. The rows may be added up in another order, so that value and slopes can differ in their last digits.
  For such a gradient `cpp_source` needs ReactiveKernelsCpp 0.1.19. An earlier one refuses it with "source construct `loopinfo` is not translated yet".
- With `prepare_nonallocating`, the gradient of a loop made one or two vectors anew in each call where the loop starts from a vector and a number that
  both have a slope, as in `gamma = v .+ sum(w)`. It makes none now. Value and slopes keep their digits.

## 0.1.5

- **Fixed:** value and slope were wrong without an error where a kernel calls a function that goes by the type of a matrix, and the gradient
  holds that matrix under another type than Julia does. It has `cholesky(S).L` as the transpose of the other triangle, and
  `LowerTriangular(A) .* 2`, `Diagonal(q) .* 2`, `q[1] * Symmetric(A)` and the like as a plain `Matrix`. So for a function of yours with a method
  for `LowerTriangular{Float64,Matrix{Float64}}` and one for `AbstractMatrix` it ran the second one, where the kernel runs the first. The same
  happened where such a function asks with `isa`, `typeof` or a `where`, also further inside, over data alone, and with Julia's `parent`, which
  reads what a `Symmetric` stores. This was so in 0.1.3 and 0.1.4. Such a gradient is refused now, and the function and both types are named.
  Where it is not known which type Julia has, the gradient is refused too. A function that does the same for both types is taken as before.
  Refused in the same way, where the two types differ, are functions of Julia's that see how a matrix is stored: `ismutable`, `sizeof`, `IndexStyle`,
  `Base.isstored` and the like, those that give other numbers for a triangle or a `Symmetric`, such as `cond(L, 1)` and the signs in `svd(S).U`, the
  state that `iterate(L)` gives in a function of yours, and `eachindex`, which counts a `Matrix` from 1 on and a triangle by row and column. With that
  one a loop such as `for i in eachindex(LowerTriangular(A) .* 2.0)` is refused, though it was right where it only reads the entries at `i`. With
  `collect(…)` around the matrix it is taken, and so is a loop over `eachindex` of one vector.
  A function that gets each entry, as in `sum(x -> x^2, D)`, `maximum(f, D)`, `reduce` and `mapreduce` with `D = LowerTriangular(A) .* 2.0`, is taken in
  a function of yours as before. `map(f, D)`, `f.(D)`, `filter(f, D)` and `findall(f, D)` are refused there, though they were right. `collect(D)` helps here too.
  A matrix inside of a tuple, a named tuple or a pair, or given by keyword, is looked at too. A name that is declared with a type has that one, as
  in `S::Matrix{Float64} = cholesky(K).L`, where Julia converts.
  This refuses some gradients that were right: Julia leaves open whether `LowerTriangular(A) .+ 1.0` is a triangle or a matrix, so a function
  that tells the two apart is refused there, also under a name that is declared as a `Matrix{Float64}`. `collect(LowerTriangular(A) .+ 1.0)` is taken.
  Not asked are functions that have a rule here, such as `logsumexp`: a method of yours for one of these and for such a type is still not seen.
- **Fixed:** value and slope were wrong without an error after `x = LowerTriangular(A) .* 2.0` and `w::M = x`, with `const M = Matrix{Float64}`, where an entry
  of `x` or of `w` is written: Julia makes a copy for `w`, and the gradient had one array. For `LowerTriangular(A) .+ 1.0` Julia makes none, and which
  one it is shows only in the run. So the write is refused where such an array has two names; `w::M = copy(x)` is taken. An array with one name is
  written into as before.
- `parent(x)` and `x.data` of a triangle or a `Symmetric` that a product or a sum gives are refused where a slope goes through them. Julia stores
  other numbers in the half that is not read, and not the same ones in every version.

## 0.1.4

- **Fixed:** a line that is one call and sets several names, `(a, b) = f(q)`, gave `a` the whole tuple where `b` was neither read nor asked
  for. Where what reads `a` takes a tuple too, as `length`, `first`, `last`, `sum` and a loop over `eachindex` do, value and slope were
  wrong without an error: `sum(q) * length(a)` with `f(q) = (2q, 1.0)`. The same happened with a call over data alone, also of Julia's own
  `findmax`, `findmin` and `extrema`: after `(m, i) = findmax(w)`, `sum(m) * q[2]` was 2.4 for 1.2 and its slope 4.0 for 2.0 with a largest
  entry of 2.0 at the second place and `q[2] = 0.6`. This was so in every version up to and with 0.1.3. A line that read both names stopped
  with a `KeyError`. Each name gets its own part now, where the call gives a tuple, a named tuple or a pair.
- A line with several names over data alone is taken in every other use too, where Julia knows the type of the tuple: with both names read,
  as in `(m, i) = findmax(w)`, for parts of different types, for a loop over data on the right, and for a tuple that is an input or a constant.
- Still refused is a line with several names where the right side gives an array, as in `(a, b) = 2 .* q` (write `a = q[1]` and
  `b = q[2]`), and such a call inside of the cell of a plate.

## 0.1.3

- `gradient_kernel` takes plates, `plate(xs...) do … end` and `@plate for`: cells
  that compute with numbers, read outer numbers and arrays by an index of their own
  (`effect[group[i]]`), and share work, which runs only if the plate has a cell. A
  plate that no gradient flows through can be any plate.
- Plates whose cells decide a branch for themselves, read entries of matrices, run
  over rows of data of one or several lengths, or contain another plate. Only the
  side of the branch that is taken runs. A loop or a `scan` in a cell and cells that
  give an array are refused. In any plate, also in one without an array, which has a
  single cell, a statement with a loop cannot call a function with a loop.
- A macro in a statement, such as `@.` or `@view`, is written out before the gradient is
  derived. `for v in x; @. x = 2x; … end` gave a wrong value and slope, and is refused now,
  as `x .= 2x` there is. So are operands that a later operand of the same call writes into,
  `x .* (x .= v)`, also where the later operand writes into a name that it sets itself, as in
  `sum(x; init = (y = 2q; y .= 1.0; y[1]))`, and a call where an operand by keyword writes into
  or sets what one by position reads, or the other way round.
- What an expression sets holds after it, and it runs once: `s += q[k += 1]` read `q[1]` each time and gave a wrong value
  and slope, as did a name set in what a `for` runs over or in the head of a `let` in a loop. A name set in the middle of a
  chain such as `1 < (k += 1) < 5`, in a `zip` that a `sum` runs over, or in the head of a `let` that binds it is refused now.
- A kernel that reads a variable which the code around it assigns more than once, in a branch alone or after the kernel is refused, with
  that reason. The gradient was given the box in which Julia keeps such a variable, so `(a isa Number ? 1.0 : 100.0) * q[1]` came out a hundred times too large.
- `v .= f.(x, Ref(v))` is refused: Julia writes into `v` entry by entry, so each entry reads the ones before it, and the entries were
  all computed from the old `v`, which gave a wrong value and slope. The same holds for `(v,)`, `[v]`, a view of `v` in a `Ref`,
  a keyword, `M .= M .+ sum.(eachrow(M))`, and before Julia 1.12 for `Symmetric(M, :L)`. `v = f.(x, Ref(v))` computes all entries first and is taken.
- `let (a, b) = v` and `local a, b = v` bind names of their own; the ones outside were overwritten. The `end` of `w[y[end] > 0 ? 1 : 2]`
  belongs to `y`, also where `w` is a tuple. A write `x[i] = v` is refused where `i` writes into an array that `v` reads, or the
  other way round, and `x .= v` where `v` sets the name `x`. So is one whose index changes the whole of `x`, as `x[(x .*= 2; 1)] = v`,
  a `zip` in which one part changes an array that a part before it runs over, and a call whose function is computed by an expression that sets or writes.
- A function of the author's under a dot takes an array that is a constant of the module, or
  that a macro has put into the source, as it takes one that is handed in. The function was given the whole array instead of an
  entry, and the result had too few entries if it did not read the array: `sum(f.(y[1:1], y))`
  with `const y` could give a wrong value and slope. A global array that is no constant is refused.
- A check of an input in a cell, such as the one the Student-t law makes of its
  standardized value. One that the types always pass is left out. Any other stays where
  it is written, and its cells run in a loop; so does a call on a line of its own that
  nobody reads and that can fail, such as `positive(yi)`.
- **Fixed:** cells over a range, and a function called with a dot over one, compute with
  the entries of the range. `i / q[1]` over `1:n` was computed as the new range `(1:n) ./ q[1]`,
  so it was `NaN` for `q[1] == 0`, where the kernel gives `Inf`, and `i + 0x03` over a range
  of `UInt8` that wraps could lose all its entries. So could `sum(-, r)` of a range, which
  was computed as `sum(.-r)`. A dot that you write over a range still gives a range. The sum
  of an array of `Float16` that a loop fills has the digits of `sum`.
- `sum(x)` of an array that a loop fills is added up in that loop, and the array is
  not made if nothing else reads it. The last digits of such a sum can change.
- A number that starts as an `Int` and becomes a `Float64` in a loop, `s = 1; for …; s += y[i] * q[1]; end`, is
  still an `Int` in Julia after no pass, and a `Float64` in the gradient. A later step that goes by the type,
  `s isa Int` or a function with a method for each, gave the wrong one of the two there. It is refused now.
- **Faster:** the slope of a single entry of a parameter vector, as `q[2]` in
  `q[1] .+ q[2] .* x`, is added up in the loop over the rows, and the array of their
  differences is not made if nothing else reads it. For a straight line with a fixed
  scale, written with arrays, the gradient takes 11 % less time with 10 rows, 32 % less
  with 100 and 47 % less with 10,000. The last digits of such a slope can change.
  With 100, 1,000 and 100,000 rows its mean error is 0.43, 0.53 and 0.74 `eps`, and 99 %
  of the cases are below 1.3, 1.7 and 2.0. It was 0.43, 0.53 and 0.81 before, and
  Enzyme's is 0.40, 0.49 and 4.9. That is with Julia 1.10, on a processor that was not noted.
  Another processor gives other numbers, and which of the two is closer depends on the processor
  and on the versions of Julia and Enzyme. For 3,000 other sets of 100 rows, the same ones each
  time, 99 % of the cases here are below about 1.00 in all five measurements, with Julia 1.10 as
  with 1.12. With Enzyme 0.13.233 they are below 1.73 on an AMD Ryzen 9 9950X with Julia 1.10.12
  and 1.03 there with 1.12.7. In the other three Enzyme is the more exact one: 0.85 on that
  processor and 0.79 on an Intel Ice Lake client processor, both with Julia 1.10.14 and `dogfood`
  0.13.228, and 0.75 on an Ice Lake server with Julia 1.12.7 and Enzyme 0.13.233.
- The value beside the gradient can differ from the kernel's own value in the last digits
  where it is a bare `sum(x)`, as in `lp = sum(x)`: it is now added up in the loop over the
  entries, the kernel's own value after that loop. From how many numbers on they can differ,
  and which is the more exact, depends on the processor and on what is added up. For a sum
  of products, as `sum(a .* b)`, they can differ at any length. On the processor we measured
  on and for entries that are roots, as in `sum(sqrt.(q))`, they differed in none of 3,000
  cases with 10 numbers and in 46 % with 100. The value beside the gradient is a little less
  exact there. With 100, 1,000 and 100,000 numbers its mean error is 0.36, 0.73 and 0.92
  `eps`, and 99 % of the cases are below 1.1, 2.2 and 3.2. For the kernel's own value the
  means are 0.31, 0.66 and 0.24, and the marks 0.9, 2.0 and 0.7. For Enzyme's they are
  0.34, 0.68 and 1.3, and 1.1, 2.2 and 4.2.
- **Faster:** a slope that is divided by a fixed power of two, as by the 4 of
  `(y .- mu) ./ 4`, is multiplied by its reciprocal, which gives the same number. Any other
  divisor stays one.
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
  reads the entries. The last digits of such a sum can change. In an arm of a branch, which
  holds no loop, it keeps its steps.
- A call of constants alone, such as `log(2π)`, `loggamma(8.0)` or the question whether the
  scale `0.8` is 0, is worked out when the gradient is written, if it runs a method of
  Julia's, or of a package whose function has a derivative here, on numbers of Julia's. A
  function or a number type of yours is asked each time, so that you can define it again,
  also inside one of Julia's such as `sin ∘ f`. A method of Julia's that you define again
  for Julia's own numbers, such as `log(::Float64)`, is not: the gradient keeps the value
  it was written with. A branch on such an answer keeps one side.
- A called function that writes into an array it is given is refused, whatever its
  name, and so is a statement that writes into another statement's array under a name
  that hides it, as after `v = same(w)`. The function's own code is read for it, with all that it calls. One of Julia's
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
  A called function with a loop may read an array that the kernel writes into afterwards. Where its slope needs the
  entries as they were, the kernel is refused.
  The check can miss a write by a method of yours for `sum(A; dims = 1)`, `maximum(A; dims = 1)` or the `mapreduce` inside
  them, even for a plain matrix `A`. It can also miss a write by your `Matrix{Float64}(L)` where you write `Matrix(L)` for a
  triangle `L` of `Float64`. Over data your method then changes them, as it does in Julia. A `sum(A)` or a
  `Matrix{Float64}(L)` that you write yourself is checked.
- A call must not change its inputs, as `CONTRIBUTING.md` says under "Pure kernels and generated
  writes". Where the check above does not see a write, the author is responsible, and the
  gradient can be wrong without an error. It does not see these:
  - Your method of one of Julia's functions, such as `==`, that writes into its other operand,
    where Julia's code calls it for an object of yours that a helper reads from a constant whose
    type does not name yours, as in `x in LIST` with a `LIST = Any[...]`.
  - Your method of a function that Julia's code calls with the array and a function or a law of
    yours: `Base.mapreduce(::typeof(f), op, ::Vector{Float64})`, which `sum(f, x)` calls, or
    `Base.zip(::Vector{MyLaw}, ::Vector{Float64})`, which `map(logpdf, ds, x)` calls.
  - A method of a type whose name the helper's code does not show, and which comes from another
    package than the helper: `sum(m.w)` with a field `w::AbstractVector{Float64}` that holds an
    array type of another package, whose `getindex` writes.
  - Your method for what Julia makes of an object that holds an array beside an object of yours,
    such as an input `zip(p, y)`: `iterate` of the `Generator` in `map(f, z)`, a method for a type
    itself (`Base.Generator(::typeof(f), ::Zip{…})`), `getindex` of a list of such objects
    (`Vector{Tuple{MyPair,Vector{Float64}}}`), or one for a `zip` with a `Vector` of your own
    numbers in it.
  - Your `getindex` for a `Vector` of your own numbers that writes into it after it has read, under
    a dot with one of Julia's functions, as in `sum(x .* q)`.
  - Your method that gets the operands of a dot without a `Broadcasted`, such as
    `Base.Broadcast.combine_eltypes(::typeof(f), ::Tuple)`.
  - A function under a dot over data alone that writes into an array it reads from a global
    constant, as in `sum(f.(y)) * q[1]` with `f(v) = (STORE[1] = v; 2v)`.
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
- A method of yours for a function of Julia's or of a package's, such as a `-`, a `dot` or a
  `sum(f, x)` for an array type or a number type of yours, is taken apart like any function of
  yours. Before, the gradient used the derivative of the function's own method, and was wrong
  without an error where yours computes something else. "Yours" is what is defined under the
  top module of the kernel. What another package defines counts as that package's, also if you
  wrote it, until the kernel calls code of that package: from there on it counts as yours.
- Where the gradient writes another call than you did, such as `dot(x, A * y)` for
  `dot(x, A, y)`, it is refused if you have a method for the call that it writes. Before, the
  value and the slope could be those of your method, where Julia does not run it.
- The other way round, a method of yours is not passed over where the gradient would write
  something else for the call. It follows your `mapreduce` for `sum(f, x)`, `maximum(f, x)` and
  `minimum(f, x)`, and runs your `eltype(x)`, your `identity(x)` and your `first` of a tuple. Over
  an axis, as in `sum(f, A; dims = 1)`, such a `mapreduce` is refused, and so is a loop that goes
  on by an `iterate`, a `zip` or an `enumerate` of yours: loop over `eachindex(x)` instead.
  A write such as `x[i] = v` or `x .= v` is refused where you have a `setindex!`, a `fill!`, a
  `copyto!` or dots of your own for it, as for a number type or an array type of yours. `x .+= v` with
  a `+` of yours follows that. No step takes the slope of Julia's `+` or `*` where yours runs, as in
  `sum((q[1], v))`. A method of yours for a `Broadcasted{<:Any,<:Any,typeof(f)}` was not seen.
- The gradient makes arrays for itself that your kernel does not have: for the slopes of single entries, for the
  numbers that the passes of a loop make, and, in a loop or a scan with vectors or matrices, one array with those
  of all passes. It is refused where you have a method for `getindex`, `setindex!`, `length`, `size` or `axes` that such
  an array would come to, as `Base.getindex(::Matrix{Float64}, ::Int, ::Int)`. It reads a column of a matrix in a loop through a
  view. Where you have a method for one of Julia's functions that can get such a view, or a `getindex` for such a
  matrix, it copies the column in each pass instead, which takes memory. In a kernel with a `scan`, or with a line that is
  one bare call, a method of any loaded package counts as yours there if it is for a view alone. Not so one that needs an
  object of a package of which your kernel has nothing, such as `write(::Writer, ::SubArray)` in ZipFile. That misses two
  methods of yours of which the first gives an object of your package inside of Julia's code, and the second takes it and the view.
- In such a kernel the methods that loaded packages have for Julia's own functions count as yours in other calls too, such as
  a `sum`. Not so one that needs an object of a package, where neither the call nor your kernel has one: with StructArrays and
  StaticArrays, which SciMLSensitivity loads, their method for `similar` does not count in a kernel of plain arrays. That misses
  two methods of a package of which the first takes the place of one of Julia's own and gives an object of the package, as one
  for `zero(::Type{Float32})` could, and the second needs that object.
  - **Limit:** all of them count where an operand of the call, or what your function gives in it, is not of Julia's own types, or
    where its type is not known. The kernel can then be refused though no such method runs, with the message that `sum` may
    come to a method of yours for `similar`.
- Where the gradient writes a call of your kernel in another form, a method of yours for one of the two forms ran in one of
  them alone, and the value or the slope could be wrong without an error. This is repaired in these cases:
  - `cholesky(K)` of a plain matrix, which it writes as `cholesky(Symmetric(K))`, beside a method of yours for `cholesky` of a
    `Symmetric` or for `Symmetric(::Matrix{Float64})`;
  - `logdet(cholesky(Diagonal(d)))`, which it writes as a sum of logarithms, beside a `sum` of yours for a vector;
  - `sum`, `maximum` and the like over an axis of a symmetric matrix, a triangle or a `Diagonal`, which it writes as those of a
    plain matrix, beside such a method of yours for either of the two;
  - `Matrix{Float64}(S)` of such a matrix, and `Matrix(L)` of a triangle or a `Diagonal` of `Float64`, which Julia computes
    as `Matrix{Float64}(L)`, beside a method of yours for `Matrix{Float64}(…)`.

  In these cases, if you have such a method, the call of your kernel stays over data, and is refused where a gradient flows
  through it. Two calls are refused though Julia need not run your method there: `sum(f, S; dims = 1)`, also over data,
  beside a `sum` or a `mapreduce` of yours for a plain matrix, and, with a gradient, `Matrix(S)` of a symmetric matrix
  beside a `Matrix{Float64}(S)` of yours, which it comes to from Julia 1.11 on.
- **Limit:** the search for methods of yours for Julia's functions, such as one for `Vector{Float64}`, is not complete. It looks
  in the steps of your kernel, in the calls that the gradient writes in place of them, and in what reads, writes and sizes
  the arrays above, and can miss one there: in `y' * S * q` with a symmetric matrix `S` it misses your `adjoint` of the
  vector `y`. It does not look in the rest of the gradient's own work, nor in places such as these:
  - where the gradient writes one of these calls over data in another form: `view(K, :, 1)[2]` as `K[2, 1]`, `zero(y)` as
    `zeros`, and `y[rows]` in a loop as one entry after the other;
  - where your method runs inside of Julia's own code for a call, over data or with a gradient. For a symmetric matrix `S`
    that is seen for your `getindex`, `iterate` or `parent` of `S` in `S .* y`, `sum(abs2, S)`, `S * y` and `Matrix(S)`, for
    your `adjoint` of `S` in `y' * S * q`, and on Julia 1.10 for your `copy` of a plain matrix in `Matrix(S)`.

  There your method can run where your kernel does not run it, be passed over where your kernel runs it, or run while the
  slope is that of Julia's method. The value or the slope can then be wrong without an error.
- With `prepare_nonallocating` a sum over a whole matrix, as the value or in a slope, can differ in its last digits from the one
  with `prepare`: by up to 1.4e-15 of the slope in a normal density over 2,200 entries.
- **Limit:** a `reshape` or a `vec` can take the header of an array in each call, in the kernel and in its gradient, also with
  `prepare_nonallocating`. With Julia 1.12 that is 48 and 32 bytes, whatever the size of the array.
- A method of yours for a function that only Julia's own code calls inside of a `sum`, a `maximum`,
  a `minimum`, a dot, a loop over a `zip` or an `enumerate`, or one of these over an axis, such as
  `Base._mapreduce(::typeof(half), …)` for `sum(half, q)`, is refused in most places where the call
  may come to it.
  The value or the slope was that of Julia's method before, without an error. Every method that you
  have for a function of Julia's counts, unless its argument types say that this call does not come
  to it: a method for `half` or for a `Vector{Mine}` refuses nothing in `sum(q)`. Between `+` and
  `max` it does not tell apart, so one for `maximum(q)` refuses `sum(q)` too. Still missed are
  such methods in a sum over a view, as a `getindex` of yours for the view in
  `sum(half.(view(q, 1:2)))`, in a sum along an axis that the gradient of a loop writes, and inside
  other functions of Julia's: `BLAS.dot(::Vector{Float64}, ::Vector{Float64})` in a `dot`,
  `evalpoly(::Float64, ::Tuple)` in an `exp`, or one that a product of matrices runs. The gradient
  can use such a function where your kernel does not name it. The value or the slope can then be
  wrong without an error.
- In a loop, the gradient reads a column or a block of a matrix through a view, where your kernel makes a copy. The copy stays
  beside a method of yours that would run for only one of the two. That now holds for a sum or a `logsumexp` over an axis, as in
  `sum(A[:, j:j]; dims = 1)` beside your `sum` with `dims` of a matrix or of a view, also where you wrote it for `Core.kwcall`
  itself; and for a product beside your `mul!`, as in `A * A[:, j:j]`, `A * A * A[:, j]` or `K[:, 1]' * K[:, j:j]`. Where the
  slope flows through a sum or a `logsumexp` of a matrix that runs a method of yours for `Core.kwcall`, the call is refused,
  also outside of a loop.

  **Limit:** some methods of yours for a function that a library calls by itself are still missed. Found so far are
  `LogExpFunctions._logsumexp` for a view, in `logsumexp(A[:, j:j]; dims = 1)`; `dot` for two vectors, or for a vector and a
  view of one, in a row times a column over data in a loop, as in `x' * A[:, j]`, where your kernel runs the first and the
  gradient the second; and, where the slope flows through the call, `mul!` for plain matrices in a product, and one for
  `Core.kwcall` and `reduce` of a matrix in that `logsumexp`. There are probably more. The value or the slope can then be
  wrong without an error. This was tried on Julia 1.10 and 1.12, and not on 1.11.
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
- `exp` of a number in a loop that fills an array, as in a mixture over the cells of a
  plate, takes less time under `prepare_nonallocating`: over 1,000 rows the gradient took
  about a sixth less with 16 parts and a twelfth less with 3. Under `prepare` nothing
  changes, and neither do the numbers: no digit differed in the cases tried.
- The slope of a composition that ReactiveKernels computes as one function follows that
  function. The slope of `log1p(-logistic(x))` was 2e-8 off at `x = 20`, 3% at 34 and
  infinite from 40 on, without an error and beside an exact value. So were those of
  `log(p) - log1p(-p)` with `p = logistic(x)`, and with `simplify = false` that of
  `log(1 - logistic(x))`. `log(logistic(x))`, `logit(logistic(x))`,
  `log(exp(x) + exp(y))` and `log(sum(exp.(x)))` gave `NaN` or `Inf` far out, where their
  value is finite. `logsumexp(x)` of a whole array is taken now. Where all entries of
  a `logsumexp` are `-Inf`, with or without `dims`, each hands on 0, as with Enzyme: the
  slopes were `NaN`, also where the density is finite, as with a state of a hidden Markov
  model that nothing leads to yet. An entry of `Inf` hands on 1. If there are two, both
  do, and with Enzyme only the first.
- `_student_log1p(nu, exp(x))`, a Student prior on a scale, had the value `Inf` and the slope
  `NaN` beside a finite kernel from `x = 710` on. It now follows the core's function of `x`.
  So does `_student_log1p(nu, (exp(x) - c) / s)` where `c` is written as 0; with a `c` that
  is an input, it is as before. `student_t(nu, 0.0, s).logpdf(exp(x))` is finite beside its
  gradient there, while the kernel alone gives `-Inf`.
- `hcat` and `vcat` of numbers, vectors, rows and matrices, also of triangles, and also
  written `[a; b]` and `[a b]`, and `permutedims` of a vector or a matrix. `[a b; c d]`
  and `vcat(xs...)` are still refused, and so are `hcat` and `vcat` that give a sparse
  array. `permutedims` of a vector shows the memory of that vector, so a write into the
  vector after it is refused.
- `maximum` and `minimum` of an array and with `dims = 1` or `2`, also with a function,
  and `cumsum` of a vector and with `dims`. The slope of an extremum goes to its entry.
  Of several equal ones it is the first for `maximum` and the last for `minimum`, as with
  Enzyme. Of `0.0` and `-0.0` it is the one that Julia gives, `0.0` for `maximum` and `-0.0` for
  `minimum`; Enzyme on Julia 1.12 can take the other one. Of no entries, `maximum(abs, x)` and `maximum(abs2, x)` are 0, as in Julia; the
  others throw the error that Julia throws.
- A loop or a `scan` may run over `eachcol(A)` or `eachrow(A)`, also where the gradient
  flows through `A`, also beside other sequences in one `scan`, read `eachrow(A)[k]`, and
  run over the entries of such a row. Nothing is copied. A write into such a row, or into
  `A` while a row is there, is refused, and so are a branch that gives `eachrow(A)` and a
  call that takes all rows at once, such as `sum.(eachrow(A))`.
- A plate may run over `eachcol(A)` or `eachrow(A)` of a matrix that the gradient flows
  through. A cell can compute elementwise with its column, read an entry of it, take its
  `sum`, `dot`, `maximum`, `minimum` or `logsumexp`, and call a law of it, as in
  `categorical_logit(column).logpdf(class)`, or with a dot a law of its entries, as in
  `normal(m, s).logpdf.(column)`. The steps run over the whole matrix at once,
  and where a cell decides a branch for itself, over one column after the other.
- The number of passes of a loop may come from the size of a `reshape(x, m, n)` whose
  entries depend on `active`. Only the numbers `m` and `n` say how many there are.
  A number of passes that depends on `active` is now refused also where the size stands
  in a tuple, as in `zeros((n, 1))` or `reshape(x, (:, 1))`.
- DiffRules 1.18.1 or later is required. With 1.16 and 1.17 the slope of `logistic(x)`
  loses its digits for a large `x`, and `loglogistic` and `log1mlogistic` have none.
  That DiffRules needs LogExpFunctions 1, so the package can no longer be installed
  beside LogExpFunctions 0.3, nor beside SpecialFunctions before 2.8.
- The slope of a quotient is right where the quotient divided once more is 0 or infinite:
  `log(w / exp(x))` had slope 0 instead of -1 at `x = 400`, without an error, and
  `w * (y / exp(x))` had `NaN` at `x = 720`. The same holds for `inv(x)`, and for a
  product below the line, as in `w / (3 * exp(x))`. It also holds where only a part is
  read, as `A[:, 1]` of `A = inv.(W .* q)`, whose logarithm had slope 0 at `q = 1e200`.
- Not right yet, where a step in between is 0 or infinite although the value is not:
  `log1p(-(1 / (1 + exp(-x))))` over an array has slope 0 instead of -2.7e-261 at
  `x = -600`, and `NaN` from -750 down, both as with Enzyme. `log(3 * logistic(x))` has
  `Inf` instead of 1 at -720, where Enzyme has `NaN`. `log(w / exp(x))` has `Inf` instead
  of 1 in `w` at `x = 720`, as with Enzyme. `sqrt(w / exp(x))`, whose value is 0 at
  `x = 800` for `w = 1e-300`, has slope 0 instead of 9.6e-25 in `w`, as with Enzyme.
  Through a `cholesky` `C`, `1.2e308 * logdet(C)` has `Inf` instead of 3e307 for a matrix with the entry 4, and `c * C.U[1, 1]`
  has 0 instead of 3.9e-31 for the entry 9.3e-302 and `c = 2.4e-181`, where the value is 0 too.
- **Limit:** where the sum of a loop is divided by 0 behind it, or multiplied by something infinite, all entries of the array
  that the loop reads can get the slope `NaN`, also those it does not read. With `rows` such a sum, `min(rows / c, 5.0) + q[1]`
  at `c = 0` had the slopes `[NaN, NaN]`, and with Enzyme `[1, 0]`. The value is right.
- Data of 32 bits beside parameters of 64 keep the digits of 64 bits on the way back.
  `sum(w .* (v .* q))` had the slope `w .* v` in 32 bits: off by up to 7e-8, and infinite
  where the product is beyond 3e38. The same went for quotients, sums, products with a
  matrix, and slopes that square the data, as that of `atan.(q, v)` does.
- A loop with parameters of 32 bits and data or numbers of 64 adds up the slopes in 64 bits.
  The slope in `mu` of `-((y[t] - mu) / sigma)^2 / 2` was 0 at `sigma = 1f-30` and
  `y[t] = 1e-80`, where 1e-20 for each pass is right, and infinite at `1f30` and `1e80`.
  A number of 32 bits that the loop hands from pass to pass, or reads from an array, keeps
  its slope in 32 bits.
- `loggamma(a + m) - loggamma(a)`, as in the negative binomial, has the slope of the one
  function that ReactiveKernels computes for it. It was the difference of two slopes, which
  was off by up to 0.2 percent at `a = 1e12` and 0 at `a = 1e16`. The value beside
  the gradient is that of the one function too. The kernel's own value is the plain
  difference, which loses digits for a large `a`, for a fractional `m` above 32, and where
  the sum or one of the calls has a name of its own. Not so yet where `loggamma(a)` serves
  many differences, as in a plate that shares `a` or in a loop behind it: there slope and
  value are still plain differences, also where the kernel's own value is not.
- A loop that adds up `-z^2 / 2` with `z = x / sigma`, as in a normal density, divides the
  slope in `sigma` once behind the loop, and no longer in each pass. Where the loop adds up
  nothing else, that slope is made from the value's own sum. A term with `z` below
  2.7e-162 (4.6e-23 in 32 bits) has the slope 0 in `sigma`, as it has the value 0; between
  that and 2.1e-154 (1.5e-19) the slope loses the digits the term has lost. For each
  pass and a factor of 1 that is at most 3.2e-154 (2.3e-19). A parameter that `sigma` is
  computed from loses that times the slope of `sigma` in it.
- The gradient of `logistic(x)` can be printed as JavaScript, which has no `sech`. Its
  slope takes one exponential, and over an array of 1,000 numbers the gradient takes
  about 0.6 of the time.
- A loop that is written in several attempts, because a running value changes its type
  or starts to depend on the inputs, keeps apart two functions of the same name that
  the kernel closes over: one could be called in place of the other.
- A loop, a `zip`, a `scan` or a plate whose cells decide a branch may run over a part of
  an array, as in `theta = view(q, 3:length(q))` or `view(A, :, 2)`. A part chosen by a
  comparison of what the gradient flows through, such as `q[q .> 0]`, is refused as the
  range of a loop.
- The gradient of a kernel that reads a whole row or column of a matrix it moves with prints as
  JavaScript again.
- A loop may run over `axes(W, 1)` of a matrix that it writes into, inside another loop.
- An array made with `similar(x)` can be written into where the gradient flows through `x`,
  and a loop may run over it or over `zero(x)`. Both were refused. In the gradient both are
  `zeros` of the size of `x`, and `similar(x, n)` is `zeros` of the size `n`.
- `*(A)` of one matrix is `A` itself, as in Julia. A write into it afterwards was lost
  under the other name, and value and gradient were wrong.
- `logaddexp` of two numbers, as in the loop of a hidden Markov model, computes its
  exponential once for the value and both slopes. Before it was computed three times.
- **Changed:** the last digits of a gradient through a loop. Its sums are put together
  in another order, with fused products. In three kernels, with 3, 20 and 1,000
  steps, each entry is at most 64 units in the last place from the exact value, and
  Enzyme's are about as far off. Where large terms cancel, it can be more with either.
- **Changed:** `log1pexp` of one number beside its gradient, also written as
  `log1p(exp(x))` or `log(1 + exp(x))`, takes one exponential for the value and the slope.
  The value is no longer the one of `log1pexp` bit for bit. Between
  -80 and 80 it is at most 2 units in the last place from the exact value.
- The slope of a weight `w` that is made before a loop and read in it as `w` and `1 - w`, as
  in a mixture, is one sum over the passes and no longer the difference of two. For two
  parts that are nearly alike the slope was up to 1.9e-10 off after 1,000 passes, and is now
  as exact as with `w` made in the loop: 3.7e-12 at most in the same 42 cases. The same
  holds where one of the two is read alone, as in `w + (1 - w) * y[t]`: that slope was `n`
  minus the sum of `y`, which loses digits where every `y[t]` is close to 1. A multiple such
  as `3 * w`, and `log(w)` and `log1p(-w)` made before the loop, still have a sum each, and
  lose digits as with Enzyme.
- A loop may carry a vector from step to step, as the forward pass of a hidden Markov
  model does: as a new vector (`alpha = …`), written over (`alpha .= work`), or as the
  carry of a `scan`. It is refused where the loop stands in another loop and where a
  second name holds the same vector.
  A vector that gets longer in a pass, as in `x = [x; y[t]]`, is refused; a window that
  moves on, `x = [x[2:end]; y[t]]`, is taken, and so is a part of a vector that a pass
  makes, unless the pass writes into some entries of that vector or an `if` in the pass
  gives it.
- A loop or a `scan` may carry a matrix that keeps its size, and a `scan` may give a vector
  in each step. A loop that carries a range or a sparse vector is refused, as such a vector
  computes in another way than its entries; `collect` makes a plain vector of it.
- `sum(x; init = c)` and `sum(f, x; init = c)` of a vector are taken, and add up from `c` on in
  the order of the entries, as in Julia.
- An entry that a loop writes and reads back in the same pass, as in a Cholesky factor that is
  filled row by row, is the number that was written.
- What a loop runs over and what it carries is as in Julia. Each pass of
  `for i in a, j in b` finds the `i` that `a` gives, also where the pass before has set it.
  A loop over the entries of `x` that writes into all of `x`, as in `x .= 2 .* x`, is
  refused, and so is a carried number whose type a pass changes, as with `c = 0xff` and
  then `c = c * 1.0`. An `Int` that becomes a `Float64`, as `s = 0` in a sum, is taken. So
  is a `scan` with such an `init`, unless its first output has another type than the next.
- The way back through a matrix times a vector takes less time for a small matrix, up to
  50 columns and 10,000 entries. The last digits of such a slope may differ from before.
- The same way back takes less time for a matrix of 32 bits beside parameters of 64, whatever
  the size. The last digits may differ here too.
- `A + x`, `A - x'` and `x + y'` of a matrix, a vector and a row throw where Julia throws. They were
  taken as `A .+ x` and so on, and gave a value and a slope. `x + 2.0` of an array and a number,
  for which Julia has no method, is refused.
- `cpp_source` with `runtime = :portable` takes more gradients. It refused each one that calls a
  function of this package, as most do, with an error that names the function, such as
  `add_at!`, and each one with `exp` of an array. It still refuses those whose function has a
  loop, such as the slope of a whole column, of a range of entries or of a grouped read `q[group]`.
  Without `runtime = :portable` it refuses most gradients, also that of `sum(abs2, q .- y)`.
- **Limit:** `jax_source` refuses a gradient that adds slopes into the entries of an array, as for `q[1]`, `q[group]` or a
  column of a matrix. It prints those of `sum(abs2, q .- y)` and `sum(abs2, X * q .- y)`. `js_source` prints all of these.
- Loops that call a function, such as `loggamma.(k .+ 1.0)` with whole numbers `k`,
  take about half the time: the numbers are converted in a loop of their own.
- A sum over no entries hands back 0 to all that its entries are computed from, also
  where a slope on the way is infinite, as in Enzyme; the gradient was `NaN`. Where
  the sum itself is multiplied by a number with an infinite slope, as in
  `sum(x) * (1 / q)` or `sum(x) * q^0.5` at `q == 0`, that slope is 0 too, and
  Enzyme's is `NaN`.
- **Limit:** beside the gradient the value of `sum(f, x)` over no entries is 0 for every `f`. For most functions Julia
  throws there, as it does not know the type of the sum: the gradient gives a number where the kernel throws.
- Where the slope of a function is infinite or undefined at a single point and Enzyme
  gives 0 there, the slope here is 0 too: for `sqrt` at 0, `hypot` where all its
  operands are 0, `acosh` and `asech` at 1, `xlogx` at 0, `0^x` at `x = 0`, and `sqrt`,
  `acosh` and `pow` of NaNMath. So `sqrt(q[1])` at 0 has the slope 0 where the true one
  is infinite, and `sqrt(q[1])^2` at 0 has the slope 0 where the true one is 1. One such
  entry made the whole gradient `NaN` or infinite, as in `sum(sqrt.(q[1]^2 .* l))` where
  one `l` is 0. Where the slope of a root is summed, its last digits can change. With 10
  rows the choice takes 3 to 4 ns: the gradients of `sum(sqrt.(q[1]^2 .* x .^ 2))` and
  of the length of a vector took about a tenth longer there, and as long as before with
  1,000. "Enzyme" is its development line here, `dogfood` 0.13.228: the released 0.13.233
  gives `NaN` at `x = 0` for `xlogx(x)` and for `x^k` with `k = 0`, and 1 for `hypot(x, 2x)`.
- The slope of `x^k` in `x` is 0 for `k = 0`, also at `x = 0`, where it was `NaN`.
- A call whose result nobody reads is refused if it could do something else, such
  as `push!`. One that can fail throws where the kernel throws, but an assignment that
  nobody reads does not: with `t = sqrt(q[1])` and `t` unused the gradient gives a
  number where the kernel throws.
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
- On Julia 1.12 and later a function that multiplies the log densities of all rows by an array,
  `weighted(y, m, s, w) = sum(w .* normal(m, s).logpdf.(y))`, is refused for now, with a message that says it writes into an
  array. Taken are `sum(normal(m, s).logpdf.(y))` in a function, the weighted sum in the kernel itself, and
  `sum(w .* row.(y, m, s))` with a function for one row, `row(y, m, s) = normal(m, s).logpdf(y)`.
- If you compare with Enzyme on Julia 1.12: the registered version (0.13.233) can give a wrong gradient there without an error for
  `maximum(c)` over the columns `c` of a matrix beside another term with `c`, as in `dot(c, a) + maximum(c)`, also without a kernel,
  and can crash (snag `registered-enzym-b182d925`). Enzyme's `dogfood` line does not in the cases tried, and on Julia 1.10 both are right.
  The gradient of this package is right on both.
- On Julia 1.11 and later `only(x)` of a number that the gradient flows through is refused, since Julia puts the number into a
  tuple there. Write `x` instead.
- On Julia 1.10 and 1.11 a call with dots, and a `sum(f, x)`, can be refused in a session in
  which `f` had a result of unknown type before and was changed since. A new session takes it.
- A loop can call a function that has a loop itself. If a gradient computes a power
  whose exponent is a variable, such as `x^k`, `prepare_nonallocating` may throw for
  now ("deepcopy of Modules"); `prepare` works and allocates.
- `eltype(x)` and `typeof(x)`, as in `zero(eltype(x))`, are taken where the
  gradient flows through `x`.
- **Fixed, wrong value and slope:** `diag(Z')` and `Diagonal(Z')` of complex data gave the
  conjugates of what Julia gives, and `diag(Hermitian(Z))` the imaginary parts that Julia
  leaves out. In a plate over `eachcol(A)`, a complex number of the cell beside its column
  was conjugated, and `dot` of a column with small whole numbers, such as `UInt8`, did not
  wrap around as Julia's does.
- `I(n)` is the diagonal matrix it is in Julia, and a triangle or a `Diagonal` times or
  divided by a number stays one, also a `UnitLowerTriangular`: `(2.0 * I(n)) * x` with an infinite entry, or a triangle divided by 0,
  gave `NaN` where Julia has 0 beside the diagonal. The solve `(L / k) \ y` is taken now.
  `A .+ s .* Matrix{Float64}(I, n, n)` gives the `NaN` that Julia gives for an infinite `s`,
  and with `Matrix{Float32}(I, n, n)` a whole number above 2^24 is rounded as in Julia.
- **Limit:** the gradient has a plain matrix where Julia keeps the type of a `Symmetric` in arithmetic, as in `2.0 * S`, `S + S`,
  `-S` and `S + I`, and that of a triangle or a `Diagonal` in a sum of two. If your kernel asks for the type, as in
  `K isa Symmetric`, or has a method of yours for it, value and slope can be wrong without an error: one kernel gave 1800
  for 18. `(D + D) * y` of a `Diagonal` `D` gives `NaN` in the other rows where an entry of `y` is infinite.
- `tril(A)` and `triu(A)` take a matrix that is not square. `cumsum` along an axis of a
  `Symmetric`, a `Diagonal` or a triangle is refused where Julia has none.
- `cholesky` takes a `Diagonal`, also inside `Symmetric` or `Hermitian`, with solves, `logdet`,
  `.L` and `.U`. It takes the square roots of the diagonal and makes no full matrix.
- `D \ y` for a `Diagonal` `D`, also one that the gradient flows through.

- `sum(f, x)` where the gradient flows through an `x` that is no array: a tuple of numbers or
  arrays, as in `sum(maximum, (q, x))`, a named tuple, a pair, a `zip` or an `enumerate`, as in
  `sum(f, zip(x, q))`. `f` has to be a function with a name, and its result over a `zip` or an
  `enumerate` a number of one type. A pair `a => b` can also be taken apart and handed to a function.
- A function of arrays that has its own reverse in ReactiveKernels: `rk_symmetric_eigvals`,
  `rk_symmetric_eigvecs`, and what you make with `derivative_rule` from a graph with a reverse
  in it. The gradient calls that reverse. It is refused in an input for which the graph has
  none, and with a dot. The gradient of the two eigenvalue functions is the core's rule, as with
  Enzyme. They read the upper triangle alone, and the slope is that of the entries they read, also
  where only one triangle depends on the parameters. With two equal eigenvalues it can be `NaN`.

### Changed

- Fixed: `sum(f, z)` and `f.(z)` over something that is no array, such as `zip(w, x)`,
  `enumerate(x)`, `pairs(x)` or a `Ref`, were written as the one call `f(z)`. So
  `sum(maximum, zip(w, x))` had the value and the slope of `maximum(zip(w, x))`, without an error.
  `sum(f, z)` is now the sum that Julia gives. `f.(z)` is refused, with "runs over what
  is in a `Zip`, which is no array": write `sum(f, zip(w, x))` for `sum(f.(zip(w, x)))`.
- Fixed: `x::T` inside an expression, as in `q[1]::Int + 1`, was read as `x`. Where `x` is no `T`
  Julia throws, and the gradient gave a value. It is refused now, and in an arm of a branch it
  throws if that arm runs. A type that the gradient does not know when it is written, as in
  `x::typeof(y)`, is still passed over.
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
- **Fixed:** a product of three or more factors with two or more arrays of whole numbers,
  such as `x' * X * c` with counts in a `Matrix{UInt8}` and a `Vector{UInt8}`, is taken in
  the order in which Julia takes it, and so is `dot(x, X, c)`. In another order the counts
  were multiplied with each other first, and that product wraps around in its small type:
  the gradient's value and slopes were then wrong without an error. Where Julia chooses the
  order by the sizes, as for three matrices, such a product is refused; write the brackets.
- **Fixed:** a type declared on an assignment inside a statement, as in
  `n::Float64 = 0; n = k * k; n * n`, holds for every assignment of the name in its scope, as in
  Julia, also for one before that line and in the other arm of a branch. Before, only that line
  converted its value: with `k = 100_000` the product `n * n` wrapped around, and the
  gradient's value and slope were wrong without an error. A `let` and a loop have names of
  their own, whose types end with them. A type declared for the variable of a loop is refused.
- A line that is one bare call, such as `lp = q + v` or `lp = sum(q)`, runs the method that you have for a type of yours, or for
  Julia's function. The gradient took the rule for Julia's own `+` and gave a wrong slope, `1` for a `+` that computes `2q`, where no
  line of the kernel was more than one call, in a kernel put together from those of several modules, and where a line calls a function, a kernel or a law of another package.
  Where the module of a line is not known, a package's method for one of Julia's functions counts as yours, so its code is read or the call is refused.
  Not found is such a method in the gradient of a gradient, where it stands in another package than the lines of the kernel: in a function, a kernel or a law
  that they call, or in a line that is one bare call. The first gradient is right there, and the slope of the second one can be wrong without an error.
- A method that is not Julia's can hand back the array it is given, such as a `getindex(x, ::All) = x` of yours or of a package. The gradient went by the
  name of the function and took the result for a new array: after `w = c[All()]` a write into `c` or into `w` did not show in the other one, and value and
  slope were wrong without an error. The same held for `copy`, `similar`, `collect`, `+` and others. Such a write is refused now. So is `x .= v` for a `v`
  with a `copy` that is not Julia's, whose entries the gradient took: Julia does not call it there.
- `sum(x .* r)` with a range `r` threw where the statement had written into entries of `x` before, and its slope was wrong for an `r` with such a `copy`.
- `x^2` in a function that a line calls took Julia's `^`, also where the module of the function has its own, and a method of yours for `Base.literal_pow`, which
  Julia calls for such a power, was not seen, in the lines of a kernel neither. Value and slope were wrong without an error. The `^` of a module is taken
  apart now like any function, and a power with such a method is refused.
- A loop in a kernel whose module has a `:` of its own counted with that one, and value and slope were wrong without an error, or the gradient threw.
  The same held for a loop that runs backwards where the module has a `+` or a `-` of its own.
- A method of yours for a function that only the gradient calls was not seen, as one for `Base.literal_pow` with `Val(5)` beside `x^6`, or one for `cosh`
  beside `sinh`, and the slope was wrong without an error. It is refused now, and so is one for the dots of such a function. For the dots of what a function
  calls, as `sin` in `f.(x)` with `f(x) = sin(x) * x`, the value was wrong as well, as for `x^n` with an `n` that is 2 and a method for `Base.literal_pow` with `Val(2)`, and for `y .^ 2` in a loop with one for the dots of `abs2`. `sum(x .^ 2)` of data with such a power was taken for the sum of the squares.
- `3 .* x .+ (x[1] = 2.0)` in a function that a line calls: Julia works the dots out after the write, and the gradient did before it, so value and slope were
  wrong without an error. It is refused now, as it was in a line of the kernel already.
- A method of yours for `Base.broadcasted` that gets dots inside of dots, as for `f.(x, g.(x))`, was not seen, and value and slope were wrong without an
  error. Such a call is refused now, and so is `f.(x, y)` without dots inside where you have such a method for `f`.
- A power of constants, `3.0^2`, runs the author's method for `literal_pow` in the
  gradient too, and `x^2` has the type that this method gives.
- `x .+= q` in a module that has a `+` of its own ran Julia's `+` in the gradient, and
  value and slope were wrong without an error. It is refused now.
- A write among the operands of an expression that goes through a second name set there,
  as in `3 .* x .+ (y = x; y[1] = 2.0; 1.0)`, was not seen as one into `x`, and value and
  slope were wrong without an error. It is refused now, and so is the same in an index.
- `2^-1` is a `Float64` in the gradient too, as Julia calls `literal_pow` for it, and a
  method of yours for the dots of a power is asked for also where the dot is over a number,
  as in `3.0 .^ 3`. Value and slope were wrong without an error. A whole number to a
  negative power that has a name, `1^n`, is refused.
- A method of yours for `diag` that Julia itself calls was not seen, as in `Diagonal(A)`, `diag(A)` with a method for `diag(A, 0)`, the
  `diag` of a triangle or a `Symmetric`, and `tr` of a view where Julia uses `sum(diag(A))`. Value and slope were those of Julia's `diag`,
  without an error. Where a gradient flows through `A`, it is refused now. The same line over data runs your method, as Julia does.
  Still wrong is a method of yours for `diag` of a `Symmetric` beside `Diagonal(B)` or `diag(B)` where `B` is `2.0 * S`, `S + S`, `-S` or
  `Diagonal(q) + S` of a `Symmetric` matrix `S`: the gradient has a plain matrix there.
- A method of yours for `Base.mapfoldl`, which Julia's `sum`, `maximum` and `minimum` come to
  for a block view, a `Diagonal`, a triangle or a `Symmetric`, was not seen, nor one for
  `Base.mapreduce` in `sum(x)` of an `x` that a loop fills, nor one for `^` in `x^n` with an
  `n` that has a name. Value and slope were wrong without an error. All are refused now.
- Three more forms gave a wrong value or slope without an error and are refused now: a write
  through a name that an operand before it sets, as in `muladd.(3 .* x, (z = x; 1.0), (z[1] = 2.0; 1.0))`;
  `sum((a, b))` beside a method of yours for the `sum(identity, …)`, `mapreduce` or `mapfoldl`
  of that tuple; `sum`, `maximum` and `minimum` with `dims` beside one for `mapreduce`.
- Whether a power that stands in the text can throw, and whether it always gives the same, is
  asked about Julia's `literal_pow` and the author's dots of it. A power of data that nobody
  reads was left out also where such a method throws.
- After a loop that made no pass, a number that started as an `Int` is still one in Julia. A
  method of yours for that `Int`, for a power that stands in the text, for a dot over the
  number or for the `mapreduce` of a `sum`, was not seen, and value and slope were wrong
  without an error. It is refused now.
- Your method for a function that Julia calls in its own ones, for Julia's numbers: with an
  `exp(::Float64)` of yours Julia's `cosh` gives something else, and with an `inv` so does `x^-1`,
  but the slope was the one of Julia's own. A step with a slope is refused now beside such a
  method. Beside one for `abs`, `inv`, `one`, `zero`, `iszero`, `isinteger`, a comparison and the
  like the whole gradient is refused, since the package runs these for what it writes: `0.5 * x`
  had the slope 0 beside an `isinteger` that is always true.
- `x^n` with a name for `n` has the last digit that Julia gives it, and before Julia 1.12 the sign
  of a zero for an `n` that is 1 or -1. The gradient computed `x^2` as `x * x` there, which Julia
  does only for a number in the text.

## 0.1.2

- `sum(f, z)` over a tuple, a named tuple, a pair, a string, a `zip` or an
  `enumerate` of data is right. It was computed as `f(z)`: a wrong value and a wrong gradient, without
  an error. A dot over such a value alone (`f.((w, x))`, `f.(Ref(w))`) is refused
  by name, as Julia runs over what is in it. So is a sum whose type Julia cannot
  tell from the types of its arguments, such as `sum(maximum, zip(w, x))`;
  `sum(last, zip(w, x))` is taken.

## 0.1.1

- The kernel of a gradient is also checked in WebGPU: `wgsl_source` prints it,
  and its results agree with Enzyme's 32-bit gradient.
- In a non-allocating kernel, the gradient of a matrix times a vector allocates
  nothing any more.

## 0.1.0

- `gradient_kernel(kernel; active, want)` returns a kernel's value and gradient as
  an ordinary kernel, by reverse mode, for densities without loops.
